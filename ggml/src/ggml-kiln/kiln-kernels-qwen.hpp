#pragma once

// Qwen4 / DeepSeek / Zaya split-killer GFX11 AMDGCN kernels for ggml-kiln:
// - argsort_f32:      parallel bitonic sort in 8 KiB LDS (ne0 <= 1024), deterministic lower-index tie-break;
//                     serves both GGML_OP_ARGSORT (ASC/DESC) and GGML_OP_TOP_K (DESC + -1 sentinel padding).
// - kda_conv_f32:     1D causal depthwise conv + SiLU + state update + optional snapshots (Gated DeltaNet).
// - kda_step_f32:     fused Gated DeltaNet recurrent step (128 threads/WG, coalesced state S[r + c*S_v],
//                     F32/F16/BF16 initial state, scalar or gated gk with dtp/ap, l2_clamp, last_state_only).
// - flash_attn_ext_f32: online FlashAttention-2 (64 threads/WG, 4608 B LDS, DK <= 576, DV <= 512,
//                     F16/F32 K/V, GQA, optional F16 mask, ALiBi slope, logit softcap, optional sinks).

#include <cstdint>
#include <string>
#include "kiln-kernels-pq4.hpp"

namespace ggml_kiln {

struct alignas(8) ka_argsort_t {
    uint64_t src_va;   // 0:  F32 [src_ne0, nrows]
    uint64_t dst_va;   // 8:  I32 [dst_ne0, nrows]
    uint32_t src_ne0;  // 16: source row width (<= 1024)
    uint32_t dst_ne0;  // 20: output row width (== src_ne0 for ARGSORT, top_k for TOP_K)
    uint32_t pad_n;    // 24: power-of-2 sort size in [2..1024], >= src_ne0
    uint32_t nb01;     // 28: src row stride bytes
    uint32_t nb1;      // 32: dst row stride bytes
    uint32_t desc;     // 36: 0=ASC, 1=DESC
};
static_assert(sizeof(ka_argsort_t) == 40, "ka_argsort_t size");

struct alignas(8) ka_kda_conv_t {
    uint64_t state_va; // 0:  F32 state slice for this stream (offset by qkv*cs*4)
    uint64_t x_va;     // 8:  F32 x for this stream [d_inner, n_tok]
    uint64_t w_va;     // 16: F32 w for this stream [d_conv, d_inner]
    uint64_t y_va;     // 24: F32 y output slice for this stream
    uint64_t snew_va;  // 32: F32 s_new output slice for this stream
    uint64_t snap_va;  // 40: F32 snap output slice for this stream (or 0)
    uint32_t d_conv;   // 48
    uint32_t d_inner;  // 52
    uint32_t n_t;      // 56: n_tok / n_seqs
    uint32_t n_snap;   // 60
    uint32_t st_stride;// 64: state row stride in floats (state->nb[1]/4)
    uint32_t n_r;      // 68: state->ne[0] (s_new/snap seq stride in floats)
    uint32_t pad0;     // 72
    uint32_t pad1;     // 76
};
static_assert(sizeof(ka_kda_conv_t) == 80, "ka_kda_conv_t size");

struct alignas(8) ka_kda_step_t {
    uint64_t s_va;         // 0:  initial state [S_v, S_k, H, B] (F32/F16/BF16)
    uint64_t q_va;         // 8:  F32 [S_k, H_k, T, B]
    uint64_t k_va;         // 16: F32 [S_k, H_k, T, B]
    uint64_t v_va;         // 24: F32 [S_v, H, T, B]
    uint64_t gk_va;        // 32: F32 [1 or S_k, H, T, B]
    uint64_t beta_va;      // 40: F32 [H, 1, T, B]
    uint64_t dtp_va;       // 48: optional F32 [S_k, H] (if gated)
    uint64_t ap_va;        // 56: optional F32 [H] (if gated)
    uint64_t dst_va;       // 64: F32 o_out followed by s_out
    uint32_t S_v;          // 72
    uint32_t S_k;          // 76 (<= 128)
    uint32_t H;            // 80
    uint32_t H_k;          // 84 (q->ne[1])
    uint32_t T;            // 88
    uint32_t s_type;       // 92: 0=F32, 1=F16, 2=BF16
    uint32_t flags;        // 96: bit0=l2_clamp, bit1=last_state_only, bit2=scalar_g, bit3=gated
    float    eps;          // 100
    float    scale;        // 104
    float    lower_bound;  // 108
    uint32_t q_nb1;        // 112
    uint32_t q_nb2;        // 116
    uint32_t q_nb3;        // 120
    uint32_t k_nb1;        // 124
    uint32_t k_nb2;        // 128
    uint32_t k_nb3;        // 132
    uint32_t v_nb1;        // 136
    uint32_t v_nb2;        // 140
    uint32_t v_nb3;        // 144
    uint32_t gk_nb1;       // 148
    uint32_t gk_nb2;       // 152
    uint32_t gk_nb3;       // 156
    uint32_t beta_nb0;     // 160
    uint32_t beta_nb2;     // 164
    uint32_t beta_nb3;     // 168
    uint32_t o_total_elems;// 172: S_v * H * T * B (offset in floats to s_out)
    uint64_t s_out_va;     // 176: optional direct state output VA (0 = dst_va + o_total_elems*4)
};
static_assert(sizeof(ka_kda_step_t) == 184, "ka_kda_step_t size");

struct alignas(8) ka_gated_delta_net_t {
    uint64_t q_va;               // 0x00: F32 [S_v, H_k, T, B_q]
    uint64_t k_va;               // 0x08: F32 [S_v, H_k, T, B_k]
    uint64_t v_va;               // 0x10: F32 [S_v, H, T, B]
    uint64_t g_va;               // 0x18: F32 [1 or S_v, H, T, B]
    uint64_t beta_va;            // 0x20: F32 [1, H, T, B]
    uint64_t state_va;           // 0x28: F32 [S_v, S_v, H, B]
    uint64_t dst_va;             // 0x30: F32 attn_out [S_v, H, T, B]
    uint64_t s_out_va;           // 0x38: F32 state_out base
    uint32_t S_v;                // 0x40: 16, 32, 64, 128
    uint32_t H;                  // 0x44
    uint32_t H_k;                // 0x48 (q->ne[1])
    uint32_t T;                  // 0x4c (n_tokens)
    uint32_t B;                  // 0x50 (n_seqs)
    uint32_t rq3;                // 0x54 (B / q->ne[3])
    uint32_t rk3;                // 0x58 (B / k->ne[3])
    uint32_t flags;              // 0x5c (bit0 = kda, bit1 = replay, bit2 = keep_committed)
    float    scale;              // 0x60 (1.0f / sqrtf(S_v))
    uint32_t K;                  // 0x64 (snapshot slots >= 1)
    uint32_t s_seq_stride_bytes; // 0x68
    uint32_t s_snap_lo;          // 0x6c
    uint32_t q_nb1;              // 0x70
    uint32_t q_nb2;              // 0x74
    uint32_t q_nb3;              // 0x78
    uint32_t k_nb1;              // 0x7c
    uint32_t k_nb2;              // 0x80
    uint32_t k_nb3;              // 0x84
    uint32_t v_nb1;              // 0x88
    uint32_t v_nb2;              // 0x8c
    uint32_t v_nb3;              // 0x90
    uint32_t g_nb1;              // 0x94
    uint32_t g_nb2;              // 0x98
    uint32_t g_nb3;              // 0x9c
    uint32_t b_nb1;              // 0xa0
    uint32_t b_nb2;              // 0xa4
    uint32_t b_nb3;              // 0xa8
    uint32_t s_snap_hi;          // 0xac
};
static_assert(sizeof(ka_gated_delta_net_t) == 176, "ka_gated_delta_net_t size");

struct alignas(8) ka_gated_delta_net_bg_t {
    ka_gated_delta_net_t base; // 0x00..0xaf (176 B)
    uint64_t dt_va;            // 0xb0: F32 [H] (flags bit 4: inline gdn_beta_gate)
    uint64_t a_va;             // 0xb8: F32 [H]
};
static_assert(sizeof(ka_gated_delta_net_bg_t) == 192, "ka_gated_delta_net_bg_t size");

struct alignas(8) ka_flash_attn_t {
    uint64_t q_va;         // 0:  F32 [DK, N_Q, H_Q, B]
    uint64_t k_va;         // 8:  F16/F32 [DK, N_KV, H_KV, B]
    uint64_t v_va;         // 16: F16/F32 [DV, N_KV, H_KV, B]
    uint64_t mask_va;      // 24: optional F16 [N_KV, N_Q, M2, M3] (0 if none)
    uint64_t sinks_va;     // 32: optional F32 [H_Q, ...] (0 if none)
    uint64_t dst_va;       // 40: F32 [DV, H_Q, N_Q, B]
    uint32_t DK;           // 48 (<= 576)
    uint32_t DV;           // 52 (<= 512)
    uint32_t N_Q;          // 56
    uint32_t N_KV;         // 60
    uint32_t H_Q;          // 64
    uint32_t gqa_ratio;    // 68: H_Q / H_KV
    uint32_t flags;        // 72: bit0=k_f16, bit1=v_f16, bit2=has_mask, bit3=has_sinks, bit4=has_softcap, bit5=has_alibi
    float    scale;        // 76
    float    softcap;      // 80
    float    inv_softcap;  // 84: 1.0f / softcap
    float    m0;           // 88: ALiBi base m0
    float    m1;           // 92: ALiBi base m1
    uint32_t n_head_log2;  // 96: ALiBi n_head_log2
    uint32_t q_nb1;        // 100
    uint32_t q_nb2;        // 104
    uint32_t q_nb3;        // 108
    uint32_t k_nb1;        // 112
    uint32_t k_nb2;        // 116
    uint32_t k_nb3;        // 120
    uint32_t v_nb1;        // 124
    uint32_t v_nb2;        // 128
    uint32_t v_nb3;        // 132
    uint32_t m_nb1;        // 136
    uint32_t m_nb2;        // 140
    uint32_t m_nb3;        // 144
    uint32_t m_ne2;        // 148
    uint32_t m_ne3;        // 152
    uint32_t dst_nb1;      // 156
    uint32_t dst_nb2;      // 160
    uint32_t dst_nb3;      // 164
    uint32_t sinks_nb0;    // 168
    uint32_t sinks_nb1;    // 172
    uint32_t sinks_ne1;    // 176
    uint32_t pad0;         // 180
    uint64_t bias_va;      // 184: optional F32 [n_bins, H_Q, N_Q*B] (0 if none)
    uint64_t bias_idxs_va; // 192: optional I32 [n_keys, N_Q*B] (0 if none)
    uint32_t bias_n_bins;  // 200
    uint32_t bias_nb1;     // 204
    uint32_t bias_nb2;     // 208
    uint32_t bias_idxs_nb1;// 212
};
static_assert(sizeof(ka_flash_attn_t) == 216, "ka_flash_attn_t size");

struct alignas(8) ka_dsv4_hc_pre_t {
    uint64_t x_va;     // 0x00: F32 [n_embd, hc, n_tokens]
    uint64_t w_va;     // 0x08: F32 [n_embd, hc, n_tokens] (gated) or [hc, n_tokens]
    uint64_t dst_va;   // 0x10: F32 [n_embd, n_tokens]
    uint32_t n_embd;   // 0x18
    uint32_t hc;       // 0x1c
    uint32_t gated;    // 0x20: 0 or 1
    float    scale;    // 0x24
    uint32_t nbx1;     // 0x28
    uint32_t nbx2;     // 0x2c
    uint32_t nbw0;     // 0x30
    uint32_t nbw1;     // 0x34
    uint32_t nbw2;     // 0x38
    uint32_t nbd1;     // 0x3c
};
static_assert(sizeof(ka_dsv4_hc_pre_t) == 64, "ka_dsv4_hc_pre_t size");

struct alignas(8) ka_dsv4_hc_post_t {
    uint64_t x_va;     // 0x00: F32 [n_embd, n_tokens]
    uint64_t r_va;     // 0x08: F32 [n_embd, hc, n_tokens]
    uint64_t p_va;     // 0x10: F32 [hc, n_tokens]
    uint64_t c_va;     // 0x18: optional F32 [hc, hc, n_tokens] (0 if null)
    uint64_t dst_va;   // 0x20: F32 [n_embd, hc, n_tokens]
    uint32_t n_embd;   // 0x28
    uint32_t hc;       // 0x2c
    uint32_t nbx1;     // 0x30
    uint32_t nbr1;     // 0x34
    uint32_t nbr2;     // 0x38
    uint32_t nbp0;     // 0x3c
    uint32_t nbp1;     // 0x40
    uint32_t nbc0;     // 0x44
    uint32_t nbc1;     // 0x48
    uint32_t nbc2;     // 0x4c
    uint32_t nbd1;     // 0x50
    uint32_t nbd2;     // 0x54
};
static_assert(sizeof(ka_dsv4_hc_post_t) == 88, "ka_dsv4_hc_post_t size");

struct alignas(8) ka_lightning_indexer_t {
    uint64_t q_va;     // 0x00: F32 [n_embd, n_head, n_tokens, n_stream]
    uint64_t k_va;     // 0x08: F16 or F32 [n_embd, 1, n_kv, n_stream]
    uint64_t w_va;     // 0x10: F32 [n_head, n_tokens, 1, n_stream]
    uint64_t m_va;     // 0x18: F16 [n_kv, n_tokens, 1, nem3]
    uint64_t dst_va;   // 0x20: F32 [n_kv, n_tokens, 1, n_stream]
    uint32_t n_embd;   // 0x28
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
    uint32_t pad0;     // 0x64
};
static_assert(sizeof(ka_lightning_indexer_t) == 104, "ka_lightning_indexer_t size");

struct alignas(8) ka_top_k_mask_t {
    uint64_t mask_va;     // 0x00
    uint64_t top_k_va;    // 0x08
    uint64_t score_va;    // 0x10 (0 if null)
    uint64_t blocks_va;   // 0x18 (0 if null)
    uint64_t extra_va;    // 0x20 (0 if null)
    uint64_t dst_va;      // 0x28
    uint32_t n_kv;        // 0x30
    uint32_t n_top;       // 0x34
    uint32_t n_blk;       // 0x38
    uint32_t n_pick;      // 0x3c
    uint32_t n_extra;     // 0x40
    uint32_t is_f16;      // 0x44: 0=F32, 1=F16
    uint32_t nbm1;        // 0x48 (0 if broadcast)
    uint32_t nbm2;        // 0x4c
    uint32_t nbm3;        // 0x50
    uint32_t nbt0;        // 0x54
    uint32_t nbt1;        // 0x58
    uint32_t nbt2;        // 0x5c
    uint32_t nbt3;        // 0x60
    uint32_t nbs0;        // 0x64
    uint32_t nbs1;        // 0x68
    uint32_t nbs2;        // 0x6c
    uint32_t nbs3;        // 0x70
    uint32_t nbb0;        // 0x74
    uint32_t nbb1;        // 0x78
    uint32_t nbe0;        // 0x7c
    uint32_t nbe1;        // 0x80
    uint32_t nbe2;        // 0x84
    uint32_t nbe3;        // 0x88
    uint32_t nbd1;        // 0x8c
    uint32_t nbd2;        // 0x90
    uint32_t nbd3;        // 0x94
};
static_assert(sizeof(ka_top_k_mask_t) == 152, "ka_top_k_mask_t size");

struct alignas(8) ka_top_k_rows_t {
    uint64_t top_k_va;    // 0x00: I32 [n_top, ne1, ne2, ne3]
    uint64_t score_va;    // 0x08: optional F32 [n_pick, ne1, ne2, ne3] (0 if null)
    uint64_t blocks_va;   // 0x10: optional I32 [n_blk, n_pick] (0 if null)
    uint64_t extra_va;    // 0x18: optional I32 [n_extra, ne1, ne2, ne3] (0 if null)
    uint64_t dst_va;      // 0x20: I32 / F16 / F32
    uint64_t scratch_va;  // 0x28: U32 [n_pick, n_groups] for grouped path (0 if ungrouped)
    uint32_t n_res;       // 0x30
    uint32_t n_kv;        // 0x34
    uint32_t n_group;     // 0x38
    uint32_t n_top;       // 0x3c
    uint32_t n_pick;      // 0x40
    uint32_t n_blk;       // 0x44
    uint32_t n_extra;     // 0x48
    uint32_t out_mode;    // 0x4c: 0=I32 list, 1=F16 mask, 2=F32 mask
    uint32_t ne1;         // 0x50
    uint32_t ne2;         // 0x54
    uint32_t n_grp1;      // 0x58
    uint32_t nbk1;        // 0x5c
    uint32_t nbk2;        // 0x60
    uint32_t nbk3;        // 0x64
    uint32_t nbs1;        // 0x68
    uint32_t nbs2;        // 0x6c
    uint32_t nbs3;        // 0x70
    uint32_t nbe1;        // 0x74
    uint32_t nbe2;        // 0x78
    uint32_t nbe3;        // 0x7c
    uint32_t nbd1;        // 0x80
    uint32_t nbd2;        // 0x84
    uint32_t nbd3;        // 0x88
    uint32_t nbb1;        // 0x8c
};
static_assert(sizeof(ka_top_k_rows_t) == 144, "ka_top_k_rows_t size");

struct alignas(8) ka_top_k_rows_dual_t {
    uint64_t top_k_va;    // 0x00: I32 [n_top, ne1, ne2, ne3]
    uint64_t score_va;    // 0x08: optional F32 [n_pick, ne1, ne2, ne3] (0 if null)
    uint64_t blocks_va;   // 0x10: I32 [4, n_pick] (n_blk == 4, 16B aligned rows)
    uint64_t extra_va;    // 0x18: optional I32 [n_extra, ne1, ne2, ne3] (0 if null)
    uint64_t dst_rows_va; // 0x20: I32 [n_res, n_groups]
    uint64_t dst_mask_va; // 0x28: F16 [n_res, n_groups * n_group]
    uint32_t n_res;       // 0x30 (multiple of 8)
    uint32_t n_kv;        // 0x34
    uint32_t n_group;     // 0x38 (2..8)
    uint32_t n_top;       // 0x3c
    uint32_t n_pick;      // 0x40
    uint32_t n_blk;       // 0x44 (== 4)
    uint32_t n_extra;     // 0x48
    uint32_t nbdm1;       // 0x4c: dst_mask->nb[1]
    uint32_t ne1;         // 0x50
    uint32_t ne2;         // 0x54
    uint32_t n_grp1;      // 0x58
    uint32_t nbk1;        // 0x5c
    uint32_t nbk2;        // 0x60
    uint32_t nbk3;        // 0x64
    uint32_t nbs1;        // 0x68
    uint32_t nbs2;        // 0x6c
    uint32_t nbs3;        // 0x70
    uint32_t nbe1;        // 0x74
    uint32_t nbe2;        // 0x78
    uint32_t nbe3;        // 0x7c
    uint32_t nbdr1;       // 0x80: dst_rows->nb[1]
    uint32_t nbdr2;       // 0x84: dst_rows->nb[2]
    uint32_t nbdr3;       // 0x88: dst_rows->nb[3]
    uint32_t nbdm2;       // 0x8c: dst_mask->nb[2]
    uint32_t nbdm3;       // 0x90: dst_mask->nb[3]
    uint32_t nbb1;        // 0x94: blocks->nb[1]
    uint32_t pad0;        // 0x98
    uint32_t pad1;        // 0x9c
};
static_assert(sizeof(ka_top_k_rows_dual_t) == 160, "ka_top_k_rows_dual_t size");


struct alignas(8) ka_topk_moe_t {
    uint64_t logits_va;   // 0:  F32 [n_experts, n_tokens]
    uint64_t ids_va;      // 8:  I32 [top_k, n_tokens]
    uint64_t weights_va;  // 16: F32 [top_k, n_tokens]
    uint32_t n_experts;   // 24: <= 256
    uint32_t top_k;       // 28: <= 16
    uint32_t flags;       // 32: bit0=do_norm, bit1=late_softmax, bit2=has_scale
    float    clamp_min;   // 36
    float    clamp_max;   // 40
    float    scale;       // 44
    uint32_t ids_nb1;     // 48: byte stride between tokens in ids
    uint32_t pad;         // 52
};
static_assert(sizeof(ka_topk_moe_t) == 56, "ka_topk_moe_t size");

struct alignas(8) ka_hc_combine_t {
    uint64_t r_va;        // 0:  F32 [n_embd, hc, nt]
    uint64_t y_va;        // 8:  F32 [n_embd, 1, nt]
    uint64_t inj_va;      // 16: F32 [hc, nt]
    uint64_t dst_va;      // 24: F32 [n_embd, hc, nt]
    uint32_t n_embd;      // 32
    uint32_t hc;          // 36
    float    s1;          // 40: scale before sigmoid
    float    s2;          // 44: scale after sigmoid
    uint32_t inj_nb1;     // 48: byte stride between tokens in inj (0 => hc * 4)
    uint32_t pad;         // 52
};

struct alignas(8) ka_hc_gate_mean_t {
    uint64_t xn_va;       // 0:  F32 [n_embd, hc, nt]
    uint64_t gl_va;       // 8:  F32 [n_embd, hc, nt]
    uint64_t w_va;        // 16: F32 [hc, nt]
    uint64_t dst_va;      // 24: F32 [n_embd, nt]
    uint32_t n_embd;      // 32
    uint32_t hc;          // 36
    uint32_t pad0;        // 40
    uint32_t pad1;        // 44
};
static_assert(sizeof(ka_hc_gate_mean_t) == 48, "ka_hc_gate_mean_t size");

struct alignas(8) ka_hc_combine_rms_norm_t {
    uint64_t r_va;        // 0:  F32 [2048, hc, nt]
    uint64_t y_va;        // 8:  F32 [2048, 1, nt]
    uint64_t inj_va;      // 16: F32 [hc, nt]
    uint64_t w_norm_va;   // 24: F32 [2048, hc or 1]
    uint64_t r_dst_va;    // 32: F32 [2048, hc, nt]
    uint64_t xn_dst_va;   // 40: F32 [2048, hc, nt]
    uint32_t hc;          // 48
    float    s1;          // 52: 1/hc
    float    s2;          // 56: 2.0f
    float    eps;         // 60
    uint32_t w_nb1;       // 64: stream stride bytes for w_norm (8192 or 0)
    uint32_t pad0;        // 68
    uint32_t q8_va_lo;    // 72: optional q8 output VA low 32 bits (bit 0 = pq128, 0 = skip)
    uint32_t q8_va_hi;    // 76: optional q8 output VA high 32 bits
};
static_assert(sizeof(ka_hc_combine_rms_norm_t) == 80, "ka_hc_combine_rms_norm_t size");

struct alignas(8) ka_hc_up_gate_mean_t {
    uint64_t w_up_va;     // 0:  Q8_0 [256, 4*n_embd]
    uint64_t lo_va;       // 8:  F32 [256, nt]
    uint64_t xn_va;       // 16: F32 [4*n_embd, nt]
    uint64_t w_va;        // 24: F32 [4, nt]
    uint64_t dst_va;      // 32: F32 [n_embd, nt]
    uint32_t n_embd;      // 40: multiple of 2
    uint32_t nb01;        // 44: w_up row stride (272)
    uint32_t lo_nb1;      // 48: lo token stride
    uint32_t xn_nb1;      // 52: xn token stride
    uint32_t dst_nb1;     // 56: dst token stride
    uint32_t w_nb1;       // 60: w token stride (16)
    uint64_t q8_va;       // 64: optional q8_1_fast output VA (0 = skip)
    uint32_t q8_nb1;      // 72: q8_1_fast / q8_pq128 token stride
    uint32_t pad0;        // 76
    uint64_t q8_1_va;     // 80: optional secondary q8_1_fast VA (0 = skip)
    uint32_t q8_1_nb1;    // 88: secondary q8_1_fast token stride
    uint32_t pad2;        // 92
};
static_assert(sizeof(ka_hc_up_gate_mean_t) == 96, "ka_hc_up_gate_mean_t size");

struct alignas(8) ka_dsv4_moe_wsum_add_mul_sig_t {
    uint64_t x_va;        // 0:  F32 [ne0, n_used, T]
    uint64_t w_va;        // 8:  F32 [n_used, T]
    uint64_t a_va;        // 16: F32 [ne0, T] (shexp)
    uint64_t b_va;        // 24: F32 [1 or ne0, T] (shexp gate logit)
    uint64_t dst_va;      // 32: F32 [ne0, T]
    uint32_t ne0;         // 40: multiple of 4
    uint32_t n_used;      // 44
    uint32_t x_nb1;       // 48
    uint32_t x_nb2;       // 52
    uint32_t w_nb1;       // 56
    uint32_t a_nb1;       // 60
    uint32_t b_nb0;       // 64: 0 if scalar broadcast, else 4
    uint32_t b_nb1;       // 68
    uint32_t dst_nb1;     // 72
    uint32_t pad;         // 76
};
static_assert(sizeof(ka_dsv4_moe_wsum_add_mul_sig_t) == 80, "ka_dsv4_moe_wsum_add_mul_sig_t size");

struct alignas(8) ka_moe_wsum_shexp_hc_rms_t {
    uint64_t mx_va;       // 0x00: F32 [2048, n_used, T]
    uint64_t mw_va;       // 0x08: F32 [n_used, T]
    uint64_t a_va;        // 0x10: F32 [2048, T] (shexp)
    uint64_t b_va;        // 0x18: F32 [1 or 2048, T] (shexp gate logit)
    uint64_t r_va;        // 0x20: F32 [2048, hc, T]
    uint64_t inj_va;      // 0x28: F32 [hc, T]
    uint64_t w_norm_va;   // 0x30: F32 [2048, hc or 1]
    uint64_t r_dst_va;    // 0x38: F32 [2048, hc, T]
    uint64_t xn_dst_va;   // 0x40: F32 [2048, hc, T]
    uint32_t n_used;      // 0x48
    uint32_t x_nb1;       // 0x4c
    uint32_t x_nb2;       // 0x50
    uint32_t w_nb1;       // 0x54
    uint32_t a_nb1;       // 0x58
    uint32_t b_nb0;       // 0x5c
    uint32_t b_nb1;       // 0x60
    uint32_t hc;          // 0x64
    float    s1;          // 0x68
    float    s2;          // 0x6c
    float    eps;         // 0x70
    uint32_t w_nb1_norm;  // 0x74
    uint32_t q8_va_lo;    // 0x78: optional q8 output VA low 32 bits (bit 0 = pq128, 0 = skip)
    uint32_t q8_va_hi;    // 0x7c: optional q8 output VA high 32 bits
};
static_assert(sizeof(ka_moe_wsum_shexp_hc_rms_t) == 128, "ka_moe_wsum_shexp_hc_rms_t size");

struct alignas(8) ka_rms_norm_mul_sig_d128_t {
    uint64_t x_va;        // 0x00: F32 [128, nrows]
    uint64_t w_va;        // 0x08: F32 [128, nrows or 1]
    uint64_t z_va;        // 0x10: F32 [128, nrows]
    uint64_t dst_va;      // 0x18: F32 [128, nrows]
    uint32_t x_nb1;       // 0x20
    uint32_t w_nb1;       // 0x24: 0 if broadcast
    uint32_t z_nb1;       // 0x28
    uint32_t dst_nb1;     // 0x2c
    float    eps;         // 0x30
    uint32_t pad0;        // 0x34
    uint32_t q8_va_lo;    // 0x38: optional q8 output VA low 32 bits (bit 0 = pq128, 0 = skip)
    uint32_t q8_va_hi;    // 0x3c: optional q8 output VA high 32 bits
};
static_assert(sizeof(ka_rms_norm_mul_sig_d128_t) == 64, "ka_rms_norm_mul_sig_d128_t size");

struct alignas(8) ka_gdn_conv_step4_silu_t {
    uint64_t states_va;    // 0:  conv_states_all base [3*C, n_cells]
    uint64_t rs_idx_va;    // 8:  I32[1] source cell index
    uint64_t x_va;         // 16: F32[C] new input (qkv_mixed)
    uint64_t w_va;         // 24: F32[4, C] conv_kernel
    uint64_t dst_cell_va;  // 32: conv_states_all + cell_offs (destination cell)
    uint64_t dst_va;       // 40: F32[C] conv_output_silu
    uint32_t C;            // 48: number of channels
    uint32_t state_nb1;    // 52: conv_states_all->nb[1]
    uint32_t w_nb1;        // 56: conv_kernel->nb[1] (16 B)
    uint32_t pad;          // 60
};


struct alignas(8) ka_moe_spec_mask_t {
    uint64_t src_va;      // 0:  F32 [n_expert, n_tok]
    uint64_t dst_va;      // 8:  F32 [n_expert, n_tok]
    uint32_t n_expert;    // 16: E (<= 512)
    uint32_t n_tok;       // 20: T (>= 1)
    uint32_t budget;      // 24: B (1 <= B < E)
    uint32_t n_protected; // 28: P (0 <= P <= T)
    uint32_t k_used;      // 32: K (1 <= K <= E)
    uint32_t pad_n;       // 36: next_pow2(E) in [2..512]
    uint32_t nb01;        // 40: src row stride bytes
    uint32_t nb1;         // 44: dst row stride bytes
};


struct alignas(8) ka_pool_1d_t {
    uint64_t src_va;   // 0:  F32 or F16 [iw, nrows]
    uint64_t dst_va;   // 8:  F32 [ow, nrows]
    uint32_t iw;       // 16: input width
    uint32_t ow;       // 20: output width
    uint32_t k0;       // 24: kernel width
    uint32_t s0;       // 28: stride
    int32_t  p0;       // 32: padding
    uint32_t nb01;     // 36: src row stride bytes
    uint32_t nb1;      // 40: dst row stride bytes
    uint32_t flags;    // 44: bit0=is_avg (0=MAX, 1=AVG), bit1=src_is_f16
};


struct alignas(8) ka_ssm_conv_tree_t {
    uint64_t src0_va;     // 0x00: F32 [ncs, nr, n_s]
    uint64_t src1_va;     // 0x08: F32/F16 [nc, nr]
    uint64_t dst_va;      // 0x10: F32 [nr, n_t, n_s]
    uint32_t nc;          // 0x18: d_conv (1..4)
    uint32_t nr;          // 0x1c: d_inner
    uint32_t nb01;        // 0x20
    uint32_t nb02;        // 0x24
    uint32_t nb11;        // 0x28
    uint32_t dst_nb1;     // 0x2c
    uint32_t dst_nb2;     // 0x30
    uint32_t flags;       // 0x34: bit0=f16 weights, bit1=silu
    uint64_t taps_va;     // 0x38: device/GTT VA of uint32_t taps[32]
};


struct alignas(8) ka_gdn_tree_t {
    ka_gated_delta_net_t base; // 0x00..0xaf (176 B)
    uint64_t meta_va;          // 0xb0: device/GTT VA of int8_t parents[32] (tree) or {u32 n_rep, pad[3], u8 rep_idx[16]} (replay)
    uint64_t pad_meta;         // 0xb8
};

struct alignas(8) ka_qwen_moe_route_spec_t {
    uint64_t logits_va;    // 0x00: F32 [E, T]
    uint64_t ids_va;       // 0x08: I32 [K, T]
    uint64_t weights_va;   // 0x10: F32 [K, T]
    uint64_t pad0_va;      // 0x18: reserved
    uint32_t E;            // 0x20: n_expert (<= 256)
    uint32_t K;            // 0x24: top_k (<= 16)
    uint32_t T;            // 0x28: n_tok (<= 64)
    uint32_t budget;       // 0x2c: expert union budget (<= 32)
    uint32_t n_protected;  // 0x30: protected prefix tokens (P * K <= 32)
    uint32_t ids_nb1;      // 0x34: ids row stride in bytes
    uint32_t logits_nb1;   // 0x38: logits row stride in bytes
    float    eps;          // 0x3c: clamp_min (if flags&2) or additive eps
    float    scale;        // 0x40: output weight scale
    uint32_t flags;        // 0x44: bit0=norm, bit1=clamp (else add eps)
    float    clamp_max;    // 0x48: clamp max (if flags&2)
    uint32_t pad1;         // 0x4c
};
static_assert(sizeof(ka_qwen_moe_route_spec_t) == 80, "ka_qwen_moe_route_spec_t size");

struct alignas(8) ka_router_q8_0_topk_moe_t {
    uint64_t w_va;       // 0x00: Q8_0 [K, N]
    uint64_t x_va;       // 0x08: F32 [K]
    uint64_t logits_va;  // 0x10: F32 [N]
    uint64_t ids_va;     // 0x18: I32 [top_k]
    uint64_t weights_va; // 0x20: F32 [top_k]
    uint64_t sync_va;    // 0x28: U32 [1] zero-initialized atomic counter
    uint32_t K_blk;      // 0x30: K / 32
    uint32_t N;          // 0x34: n_experts (<= 256)
    uint32_t nb01;       // 0x38: w row stride in bytes
    uint32_t top_k;      // 0x3c: top_k (<= 16)
    uint32_t flags;      // 0x40: bit0=norm, bit1=late_sm, bit2=scale
    float    clamp_min;  // 0x44
    float    clamp_max;  // 0x48
    float    scale;      // 0x4c
    uint32_t gx_last;    // 0x50: div_ceil(N, 4) - 1
    uint32_t pad0;       // 0x54
};
static_assert(sizeof(ka_router_q8_0_topk_moe_t) == 88, "ka_router_q8_0_topk_moe_t size");



struct alignas(8) ka_dsv4_hc_post_rms_t {
    uint64_t x_va;        // 0x00: F32 [2048, T]
    uint64_t r_va;        // 0x08: F32 [2048, hc, T]
    uint64_t p_va;        // 0x10: F32 [hc, T]
    uint64_t post_dst_va; // 0x18: F32 [2048, hc, T]
    uint64_t w_va;        // 0x20: F32 [2048, 1|hc]
    uint64_t norm_dst_va; // 0x28: F32 [2048, hc, T]
    uint64_t f16_dst_va;  // 0x30: optional F16 [2048, hc, T] (0 if disabled)
    float    eps;         // 0x38
    uint32_t hc;          // 0x3c
    uint32_t nbx1;        // 0x40
    uint32_t nbr1;        // 0x44
    uint32_t nbr2;        // 0x48
    uint32_t nbp0;        // 0x4c
    uint32_t nbp1;        // 0x50
    uint32_t nbd1;        // 0x54
    uint32_t nbd2;        // 0x58
    uint32_t nb_w1;       // 0x5c
    uint32_t nbn1;        // 0x60
    uint32_t nbn2;        // 0x64
    uint32_t f16_nb1;     // 0x68
    uint32_t f16_nb2;     // 0x6c
};
static_assert(sizeof(ka_dsv4_hc_post_rms_t) == 112, "ka_dsv4_hc_post_rms_t size");

struct alignas(8) ka_dsv4_hc_post_rms_shexp_t {
    ka_dsv4_hc_post_rms_t base; // 0x00..0x6f (112 B)
    uint64_t wg_va;             // 0x70: BF16 [2048]
    uint64_t cur_va;            // 0x78: F32  [2048, T]
    uint64_t sh_va;             // 0x80: F32  [2048, T]
    uint64_t moe_va;            // 0x88: F32  [2048, T]
    uint32_t cur_nb1;           // 0x90
    uint32_t sh_nb1;            // 0x94
    uint32_t moe_nb1;           // 0x98
    uint32_t pad0;              // 0x9c
};
static_assert(sizeof(ka_dsv4_hc_post_rms_shexp_t) == 160, "ka_dsv4_hc_post_rms_shexp_t size");


struct alignas(8) ka_dsv4_hc_comb_t {
    uint64_t mixes_va; // 0x00: F32 [24, n_tokens]
    uint64_t scale_va; // 0x08: F32 [>=3] (reads element 2 at 2*nbs0)
    uint64_t base_va;  // 0x10: F32 [24]
    uint64_t dst_va;   // 0x18: F32 [4, 4, n_tokens]
    uint32_t n_tokens; // 0x20
    uint32_t n_iter;   // 0x24
    float    eps;      // 0x28
    uint32_t nbm0;     // 0x2c
    uint32_t nbm1;     // 0x30
    uint32_t nbs0;     // 0x34
    uint32_t nbb0;     // 0x38
    uint32_t nbd0;     // 0x3c
    uint32_t nbd1;     // 0x40
    uint32_t nbd2;     // 0x44
};


struct alignas(8) ka_conv_2d_dw_t {
    uint64_t src_va;      // 0x00: F32 [src_w, src_h, channels, batch]
    uint64_t knl_va;      // 0x08: F32/F16/BF16 [knl_w, knl_h, 1, channels]
    uint64_t dst_va;      // 0x10: F32 [dst_w, dst_h, channels, batch]
    uint32_t src_w;       // 0x18
    uint32_t src_h;       // 0x1c
    uint32_t dst_w;       // 0x20
    uint32_t dst_h;       // 0x24
    uint32_t knl_w;       // 0x28
    uint32_t knl_h;       // 0x2c
    uint32_t channels;    // 0x30
    uint32_t batch;       // 0x34
    int32_t  stride_x;    // 0x38
    int32_t  stride_y;    // 0x3c
    int32_t  pad_x;       // 0x40
    int32_t  pad_y;       // 0x44
    int32_t  dil_x;       // 0x48
    int32_t  dil_y;       // 0x4c
    uint32_t knl_type;    // 0x50: 0=F32, 1=F16, 2=BF16
    uint32_t pad0;        // 0x54
};


inline void append_qwen_kernels(std::string & s, bool is_gfx12 = false) {
    static const bool no_q8_nt = (std::getenv("GGML_KILN_GFX12_NO_Q8_NT") != nullptr);
    const char * q8_nt = (is_gfx12 && !no_q8_nt) ? " th:TH_LOAD_NT" : "";
    // =========================================================================
    // argsort_f32: grid = { nrows, 1, 1 }, wg = { 512, 1, 1 }, lds = 8192
    //   sh_val[0..1023] at LDS offset 0..4095
    //   sh_idx[0..1023] at LDS offset 4096..8191
    // =========================================================================
    s += R"ASM(
.kernel argsort_f32
  .workgroup_id x
  .vgprs 20
  .sgprs 28
  .lds 8192
  .kernarg_size 40
  .max_workgroup_size 512
  .arg by_value 0 8
  .arg by_value 8 8
  .arg by_value 16 4
  .arg by_value 20 4
  .arg by_value 24 4
  .arg by_value 28 4
  .arg by_value 32 4
  .arg by_value 36 4

  s_load_b128 s[4:7],   s[0:1], 0x0       ; src, dst
  s_load_b128 s[8:11],  s[0:1], 0x10      ; src_ne0, dst_ne0, pad_n, nb01
  s_load_b64  s[12:13], s[0:1], 0x20      ; nb1, desc
  s_waitcnt lgkmcnt(0)

  ; src_row = src + wg_x * nb01
  s_mul_i32    s14, s2, s11
  s_mul_hi_u32 s15, s2, s11
  s_add_u32    s4,  s4, s14
  s_addc_u32   s5,  s5, s15

  ; dst_row = dst + wg_x * nb1
  s_mul_i32    s14, s2, s12
  s_mul_hi_u32 s15, s2, s12
  s_add_u32    s6,  s6, s14
  s_addc_u32   s7,  s7, s15

  ; sentinel_val = desc ? -inf (0xff800000) : +inf (0x7f800000) -> s16
  s_mov_b32    s16, 0x7f800000
  s_cmp_eq_u32 s13, 0
  s_cbranch_scc1 .Las_sent_ok
  s_mov_b32    s16, 0xff800000
.Las_sent_ok:

  ; Load two slots per thread: slot0 = tid, slot1 = tid + 512
  ; --- slot0 = v0 ---
  v_mov_b32_e32     v1, s16               ; val = sentinel
  v_mov_b32_e32     v2, 0x7fffffff        ; idx = sentinel
  v_cmp_gt_u32_e32  vcc_lo, s8, v0        ; v0 < src_ne0
  s_and_saveexec_b32 s17, vcc_lo
  s_cbranch_execz .Las_ld0_done
  v_lshlrev_b32_e32 v3, 2, v0
  global_load_b32   v1, v3, s[4:5]
  s_waitcnt vmcnt(0)
  v_mov_b32_e32     v2, v0
.Las_ld0_done:
  s_mov_b32 exec_lo, s17
  v_lshlrev_b32_e32 v3, 2, v0
  ds_store_b32      v3, v1
  ds_store_b32      v3, v2 offset:4096

  ; --- slot1 = v0 + 512 ---
  v_add_nc_u32_e32  v4, 512, v0
  v_mov_b32_e32     v1, s16
  v_mov_b32_e32     v2, 0x7fffffff
  v_cmp_gt_u32_e32  vcc_lo, s8, v4        ; v4 < src_ne0
  s_and_saveexec_b32 s17, vcc_lo
  s_cbranch_execz .Las_ld1_done
  v_lshlrev_b32_e32 v3, 2, v4
  global_load_b32   v1, v3, s[4:5]
  s_waitcnt vmcnt(0)
  v_mov_b32_e32     v2, v4
.Las_ld1_done:
  s_mov_b32 exec_lo, s17
  v_lshlrev_b32_e32 v3, 2, v4
  ds_store_b32      v3, v1
  ds_store_b32      v3, v2 offset:4096
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Bitonic sort over [0..pad_n-1]:
  ; s18 = half_n = pad_n >> 1
  ; s19 = k (2, 4, ..., pad_n)
  s_lshr_b32 s18, s10, 1
  s_mov_b32  s19, 2
.Las_kloop:
  s_cmp_le_u32 s19, s10
  s_cbranch_scc0 .Las_store

  ; s20 = j = k >> 1
  s_lshr_b32 s20, s19, 1
.Las_jloop:
  s_cmp_gt_u32 s20, 0
  s_cbranch_scc0 .Las_knext

  ; Active threads: tid < half_n
  v_cmp_gt_u32_e32 vcc_lo, s18, v0
  s_and_saveexec_b32 s17, vcc_lo
  s_cbranch_execz .Las_jbar

  ; off = tid & (j - 1); i = ((tid - off) << 1) | off; ixj = i + j
  s_sub_u32         s21, s20, 1           ; j - 1
  v_and_b32_e32     v5,  s21, v0          ; off
  v_sub_nc_u32_e32  v6,  v0,  v5          ; tid - off
  v_lshlrev_b32_e32 v6,  1,   v6
  v_or_b32_e32      v6,  v6,  v5          ; i
  v_add_nc_u32_e32  v7,  s20, v6          ; ixj = i + j

  v_lshlrev_b32_e32 v8,  2, v6            ; i * 4
  v_lshlrev_b32_e32 v9,  2, v7            ; ixj * 4
  ds_load_b32       v10, v8               ; va
  ds_load_b32       v11, v9               ; vb
  ds_load_b32       v12, v8 offset:4096   ; ia
  ds_load_b32       v13, v9 offset:4096   ; ib
  s_waitcnt lgkmcnt(0)

  ; Compute primary order predicate: want_b_before_a = (K(b) < K(a))
  ;   ASC (desc==0): vb < va || (vb == va && ib < ia)
  ;   DESC (desc==1): vb > va || (vb == va && ib < ia)
  ; Notice: tie-breaker is ALWAYS (ib < ia) for primary K(b) < K(a),
  ;         and for reverse sub-sequence ((i & k) != 0), we want K(a) < K(b)
  ;         so swap iff !(K(b) < K(a)) -> actually swap iff (K(a) < K(b))!
  ;         Since elements have distinct indices (except equal-idx sentinels),
  ;         K(a) != K(b) whenever ia != ib.
  ; Let s22 = mask where K(b) < K(a):
  v_cmp_eq_f32_e32  vcc_lo, v11, v10      ; vb == va
  s_mov_b32         s22, vcc_lo
  v_cmp_lt_u32_e32  vcc_lo, v13, v12      ; ib < ia
  s_and_b32         s22, s22, vcc_lo      ; eq_tie_b_lt_a

  s_cmp_eq_u32 s13, 0
  s_cbranch_scc0 .Las_cmp_desc
  v_cmp_lt_f32_e32  vcc_lo, v11, v10      ; vb < va (ASC)
  s_branch .Las_cmp_merge
.Las_cmp_desc:
  v_cmp_gt_f32_e32  vcc_lo, v11, v10      ; vb > va (DESC)
.Las_cmp_merge:
  s_or_b32          s22, s22, vcc_lo      ; s22 = (K(b) < K(a))

  ; Reverse half: rev = ((i & k) != 0) -> s23
  v_and_b32_e32     v14, s19, v6
  v_cmp_ne_u32_e32  vcc_lo, 0, v14
  s_mov_b32         s23, vcc_lo

  ; Avoid swapping two identical sentinels (ia == ib): ne_idx = (ia != ib) -> s24
  v_cmp_ne_u32_e32  vcc_lo, v12, v13
  s_mov_b32         s24, vcc_lo

  ; swap = ne_idx & (s22 ^ s23)
  s_xor_b32         s22, s22, s23
  s_and_b32         s22, s22, s24
  s_and_saveexec_b32 s25, s22
  s_cbranch_execz .Las_noswap
  ds_store_b32      v8, v11
  ds_store_b32      v9, v10
  ds_store_b32      v8, v13 offset:4096
  ds_store_b32      v9, v12 offset:4096
  s_waitcnt lgkmcnt(0)
.Las_noswap:
  s_mov_b32 exec_lo, s25

.Las_jbar:
  s_mov_b32 exec_lo, s17
  s_barrier
  s_lshr_b32 s20, s20, 1
  s_branch .Las_jloop

.Las_knext:
  s_lshl_b32 s19, s19, 1
  s_branch .Las_kloop

.Las_store:
  ; Write dst[slot] for slot = tid and tid + 512 (if slot < dst_ne0)
  ; If slot >= src_ne0 (TOP_K padding), write -1 (0xffffffff).
  v_cmp_gt_u32_e32  vcc_lo, s9, v0        ; v0 < dst_ne0
  s_and_saveexec_b32 s17, vcc_lo
  s_cbranch_execz .Las_st1
  v_lshlrev_b32_e32 v3, 2, v0
  ds_load_b32       v2, v3 offset:4096
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32     v15, -1
  v_cmp_gt_u32_e32  vcc_lo, s8, v0        ; v0 < src_ne0
  v_cndmask_b32_e32 v2, v15, v2, vcc_lo
  global_store_b32  v3, v2, s[6:7]
.Las_st1:
  s_mov_b32 exec_lo, s17

  v_add_nc_u32_e32  v4, 512, v0
  v_cmp_gt_u32_e32  vcc_lo, s9, v4        ; v4 < dst_ne0
  s_and_saveexec_b32 s17, vcc_lo
  s_cbranch_execz .Las_done
  v_lshlrev_b32_e32 v3, 2, v4
  ds_load_b32       v2, v3 offset:4096
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32     v15, -1
  v_cmp_gt_u32_e32  vcc_lo, s8, v4        ; v4 < src_ne0
  v_cndmask_b32_e32 v2, v15, v2, vcc_lo
  global_store_b32  v3, v2, s[6:7]
.Las_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // kda_conv_f32: grid = { ceil(d_inner/64), n_seqs, 1 }, wg = { 64, 1, 1 }
    //   Launched once per stream (qkv = 0..n_streams-1).
    // =========================================================================
    s += R"ASM(
.kernel kda_conv_f32
  .workgroup_id x y
  .vgprs 20
  .sgprs 36
  .kernarg_size 80
  .max_workgroup_size 64
  .arg by_value 0 8
  .arg by_value 8 8
  .arg by_value 16 8
  .arg by_value 24 8
  .arg by_value 32 8
  .arg by_value 40 8
  .arg by_value 48 4
  .arg by_value 52 4
  .arg by_value 56 4
  .arg by_value 60 4
  .arg by_value 64 4
  .arg by_value 68 4
  .arg by_value 72 4
  .arg by_value 76 4

  s_load_b128 s[4:7],   s[0:1], 0x0       ; state_va, x_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; w_va, y_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; snew_va, snap_va
  s_load_b128 s[16:19], s[0:1], 0x30      ; d_conv, d_inner, n_t, n_snap
  s_load_b64  s[20:21], s[0:1], 0x40      ; st_stride, n_r
  v_lshl_add_u32 v1, s2, 6, v0            ; ch = wg_x*64 + tid
  s_waitcnt lgkmcnt(0)

  v_cmp_gt_u32_e32 vcc_lo, s17, v1        ; ch < d_inner
  s_and_saveexec_b32 s22, vcc_lo
  s_cbranch_execz .Lkdac_done

  ; s23 = dm1 = d_conv - 1
  s_sub_u32 s23, s16, 1

  ; Advance base pointers for sequence s = wg_y (s3):
  ; state_s = state_va + s * st_stride * 4
  s_mul_i32    s24, s3, s20
  s_lshl_b32   s25, s24, 2
  s_lshr_b32   s26, s24, 30
  s_add_u32    s4,  s4, s25
  s_addc_u32   s5,  s5, s26

  ; x_s = x_va + s * n_t * d_inner * 4
  s_mul_i32    s24, s3, s18               ; s * n_t
  s_mul_i32    s27, s24, s17              ; s * n_t * d_inner
  s_mul_hi_u32 s28, s24, s17
  s_lshl_b32   s25, s27, 2
  s_lshr_b32   s26, s27, 30
  s_lshl_b32   s28, s28, 2
  s_or_b32     s26, s26, s28
  s_add_u32    s6,  s6, s25
  s_addc_u32   s7,  s7, s26
  ; y_s = y_va + s * n_t * d_inner * 4
  s_add_u32    s10, s10, s25
  s_addc_u32   s11, s11, s26

  ; snew_s = snew_va + s * n_r * 4
  s_mul_i32    s24, s3, s21
  s_lshl_b32   s25, s24, 2
  s_lshr_b32   s26, s24, 30
  s_add_u32    s12, s12, s25
  s_addc_u32   s13, s13, s26

  ; Per-channel offsets (in bytes):
  ; v2 = ch * dm1 * 4  (offset in state / snew / snap)
  ; v3 = ch * d_conv * 4 (offset in w)
  ; v4 = ch * 4        (offset in x / y)
  v_mul_lo_u32      v2, v1, s23
  v_lshlrev_b32_e32 v2, 2,  v2
  v_mul_lo_u32      v3, v1, s16
  v_lshlrev_b32_e32 v3, 2,  v3
  v_lshlrev_b32_e32 v4, 2,  v1
  s_lshl_b32        s29, s17, 2           ; d_inner * 4 (token stride in x & y)

  ; Fast register-sliding path for d_conv == 4 && n_snap == 0 (loads w[0..3] & state[0..2] once)
  s_cmp_eq_u32 s16, 4
  s_cbranch_scc0 .Lkdac_gen
  s_cmp_eq_u32 s19, 0
  s_cbranch_scc0 .Lkdac_gen

  global_load_b128  v[11:14], v3, s[8:9]  ; w0, w1, w2, w3
  global_load_b32   v15,      v2, s[4:5]
  global_load_b32   v16,      v2, s[4:5] offset:4
  global_load_b32   v17,      v2, s[4:5] offset:8
  s_waitcnt vmcnt(0)

  v_mov_b32_e32     v8, v4                ; moving byte offset in x and y
  s_mov_b32         s30, 0
.Lkdac_d4_loop:
  s_cmp_lt_u32 s30, s18
  s_cbranch_scc0 .Lkdac_d4_snew
  global_load_b32   v18, v8, s[6:7]       ; x_new
  s_waitcnt vmcnt(0)
  v_mul_f32_e32     v5,  v11, v15
  v_fmac_f32_e32    v5,  v12, v16
  v_fmac_f32_e32    v5,  v13, v17
  v_fmac_f32_e32    v5,  v14, v18
  v_mov_b32_e32     v15, v16
  v_mov_b32_e32     v16, v17
  v_mov_b32_e32     v17, v18
  v_mul_f32_e32     v10, 0xbfb8aa3b, v5
  v_exp_f32_e32     v10, v10
  v_add_f32_e32     v10, 0x3f800000, v10
  v_rcp_f32_e32     v10, v10
  v_mul_f32_e32     v10, v5, v10
  global_store_b32  v8,  v10, s[10:11]
  v_add_nc_u32_e32  v8,  s29, v8
  s_add_u32         s30, s30, 1
  s_branch .Lkdac_d4_loop

.Lkdac_d4_snew:
  global_store_b32  v2, v15, s[12:13]
  global_store_b32  v2, v16, s[12:13] offset:4
  global_store_b32  v2, v17, s[12:13] offset:8
  s_waitcnt vmcnt(0)
  s_branch .Lkdac_done

.Lkdac_gen:
  ; Loop t = 0 .. n_t - 1 (s30)
  s_mov_b32 s30, 0
.Lkdac_tloop:
  s_cmp_lt_u32 s30, s18
  s_cbranch_scc0 .Lkdac_snew

  v_mov_b32_e32 v5, 0                     ; sum = 0.0f
  s_mov_b32     s31, 0                    ; i = 0 .. d_conv - 1
.Lkdac_iloop:
  s_cmp_lt_u32 s31, s16
  s_cbranch_scc0 .Lkdac_silu

  ; Load w[ch*d_conv + i] -> v6
  s_lshl_b32        s24, s31, 2
  v_add_nc_u32_e32  v7,  s24, v3
  global_load_b32   v6,  v7, s[8:9]

  ; j = t + i (s25): if j < dm1 -> load state[ch*dm1 + j], else x[ch + (j - dm1)*d_inner]
  s_add_u32    s25, s30, s31
  s_cmp_lt_u32 s25, s23
  s_cbranch_scc0 .Lkdac_from_x
  s_lshl_b32        s24, s25, 2
  v_add_nc_u32_e32  v8,  s24, v2
  global_load_b32   v9,  v8, s[4:5]
  s_branch .Lkdac_mac
.Lkdac_from_x:
  s_sub_u32         s25, s25, s23         ; j - dm1
  s_mul_i32         s24, s25, s29         ; (j - dm1) * d_inner * 4
  v_add_nc_u32_e32  v8,  s24, v4
  global_load_b32   v9,  v8, s[6:7]
.Lkdac_mac:
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v5, v6, v9
  s_add_u32      s31, s31, 1
  s_branch .Lkdac_iloop

.Lkdac_silu:
  ; y = sum / (1 + exp(-sum))
  v_mul_f32_e32     v10, 0xbfb8aa3b, v5   ; -sum * log2(e)
  v_exp_f32_e32     v10, v10
  v_add_f32_e32     v10, 0x3f800000, v10
  v_rcp_f32_e32     v10, v10
  v_mul_f32_e32     v10, v5, v10
  s_mul_i32         s24, s30, s29         ; t * d_inner * 4
  v_add_nc_u32_e32  v8,  s24, v4
  global_store_b32  v8,  v10, s[10:11]

  s_add_u32 s30, s30, 1
  s_branch .Lkdac_tloop

.Lkdac_snew:
  ; Write s_new: for i = 0 .. dm1 - 1: s_new[ch*dm1 + i] = col(n_t + i)
  s_mov_b32 s31, 0
.Lkdac_snloop:
  s_cmp_lt_u32 s31, s23
  s_cbranch_scc0 .Lkdac_snap
  s_add_u32    s25, s18, s31              ; j = n_t + i
  s_cmp_lt_u32 s25, s23
  s_cbranch_scc0 .Lkdac_sn_x
  s_lshl_b32        s24, s25, 2
  v_add_nc_u32_e32  v8,  s24, v2
  global_load_b32   v9,  v8, s[4:5]
  s_branch .Lkdac_sn_st
.Lkdac_sn_x:
  s_sub_u32         s25, s25, s23
  s_mul_i32         s24, s25, s29
  v_add_nc_u32_e32  v8,  s24, v4
  global_load_b32   v9,  v8, s[6:7]
.Lkdac_sn_st:
  s_waitcnt vmcnt(0)
  s_lshl_b32        s24, s31, 2
  v_add_nc_u32_e32  v8,  s24, v2
  global_store_b32  v8,  v9, s[12:13]
  s_add_u32 s31, s31, 1
  s_branch .Lkdac_snloop

.Lkdac_snap:
  ; Optional snapshots (only when n_snap > 0)
  s_cmp_gt_u32 s19, 0
  s_cbranch_scc0 .Lkdac_done
  s_lshl_b32   s28, s21, 2                ; n_r * 4
  s_mov_b32    s30, 0                     ; t = 0 .. n_snap - 1
.Lkdac_sptloop:
  s_cmp_lt_u32 s30, s19
  s_cbranch_scc0 .Lkdac_done
  s_mul_i32    s27, s30, s28              ; t * n_r * 4
  s_mov_b32    s31, 0
.Lkdac_spiloop:
  s_cmp_lt_u32 s31, s23
  s_cbranch_scc0 .Lkdac_sptnext
  s_add_u32    s25, s30, 1
  s_add_u32    s25, s25, s31              ; j = t + 1 + i
  s_cmp_lt_u32 s25, s23
  s_cbranch_scc0 .Lkdac_sp_x
  s_lshl_b32        s24, s25, 2
  v_add_nc_u32_e32  v8,  s24, v2
  global_load_b32   v9,  v8, s[4:5]
  s_branch .Lkdac_sp_st
.Lkdac_sp_x:
  s_sub_u32         s25, s25, s23
  s_mul_i32         s24, s25, s29
  v_add_nc_u32_e32  v8,  s24, v4
  global_load_b32   v9,  v8, s[6:7]
.Lkdac_sp_st:
  s_waitcnt vmcnt(0)
  s_lshl_b32        s24, s31, 2
  s_add_u32         s24, s24, s27
  v_add_nc_u32_e32  v8,  s24, v2
  global_store_b32  v8,  v9, s[14:15]
  s_add_u32 s31, s31, 1
  s_branch .Lkdac_spiloop
.Lkdac_sptnext:
  s_add_u32 s30, s30, 1
  s_branch .Lkdac_sptloop

.Lkdac_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // kda_conv_tile16_f32: token-tiled d_conv==4, n_snap==0 causal depthwise conv + SiLU
    //   grid = { ceil(d_inner/64), ceil(n_t/16), n_seqs }, wg = { 64, 1, 1 }
    //   Uses identical ka_kda_conv_t (80 B). Saturates all 64 CUs & batches 8+8 global loads!
    // =========================================================================
    {
        s += R"ASM(
.kernel kda_conv_tile16_f32
  .workgroup_id x y z
  .vgprs 36
  .sgprs 40
  .kernarg_size 80
  .max_workgroup_size 64
  .arg by_value 0 80

  s_mov_b32   s22, s3                     ; t_tile = wg_y
  s_mov_b32   s23, s4                     ; seq    = wg_z
  s_load_b128 s[4:7],   s[0:1], 0x0       ; state_va, x_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; w_va, y_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; snew_va, snap_va
  s_load_b128 s[16:19], s[0:1], 0x30      ; d_conv(4), d_inner, n_t, n_snap(0)
  s_load_b64  s[20:21], s[0:1], 0x40      ; st_stride, n_r
  v_lshl_add_u32 v1, s2, 6, v0            ; ch = wg_x*64 + tid
  s_waitcnt lgkmcnt(0)

  v_cmp_gt_u32_e32 vcc_lo, s17, v1        ; ch < d_inner
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz .Lkdact_done

  s_lshl_b32 s24, s22, 4                  ; t0 = t_tile * 16
  s_cmp_lt_u32 s24, s18
  s_cbranch_scc0 .Lkdact_done
  s_sub_u32  s30, s18, s24
  s_min_u32  s30, s30, 16                 ; t_cnt (1..16)

  ; Advance pointers by seq = s23
  s_mul_i32    s25, s23, s20
  s_lshl_b32   s26, s25, 2
  s_lshr_b32   s27, s25, 30
  s_add_u32    s4,  s4, s26
  s_addc_u32   s5,  s5, s27

  s_mul_i32    s25, s23, s18
  s_mul_i32    s27, s25, s17
  s_mul_hi_u32 s28, s25, s17
  s_lshl_b32   s26, s27, 2
  s_lshr_b32   s27, s27, 30
  s_lshl_b32   s28, s28, 2
  s_or_b32     s27, s27, s28
  s_add_u32    s6,  s6,  s26
  s_addc_u32   s7,  s7,  s27
  s_add_u32    s10, s10, s26
  s_addc_u32   s11, s11, s27

  s_mul_i32    s25, s23, s21
  s_lshl_b32   s26, s25, 2
  s_lshr_b32   s27, s25, 30
  s_add_u32    s12, s12, s26
  s_addc_u32   s13, s13, s27

  s_lshl_b32        s29, s17, 2           ; row_stride = d_inner * 4
  v_mul_lo_u32      v2, v1, 12            ; ch * 3 * 4 (state/snew offset)
  v_lshlrev_b32_e32 v3, 4,  v1            ; ch * 4 * 4 (w offset)
  v_lshlrev_b32_e32 v4, 2,  v1            ; ch * 4     (x/y offset)

  ; Load w[0..3] -> v[11:14]
  global_load_b128  v[11:14], v3, s[8:9]

  ; Load lookback (t0-3, t0-2, t0-1) -> v15, v16, v17
  s_cmp_eq_u32 s22, 0
  s_cbranch_scc0 .Lkdact_lb_x
  global_load_b32   v15, v2, s[4:5]
  global_load_b32   v16, v2, s[4:5] offset:4
  global_load_b32   v17, v2, s[4:5] offset:8
  s_branch .Lkdact_tile_ptr

.Lkdact_lb_x:
  s_sub_u32    s25, s24, 3                ; t0 - 3 (>= 13)
  s_mul_i32    s26, s25, s29
  s_mul_hi_u32 s27, s25, s29
  s_add_u32    s32, s6,  s26
  s_addc_u32   s33, s7,  s27
  v_mov_b32_e32     v8, v4
  global_load_b32   v15, v8, s[32:33]
  v_add_nc_u32_e32  v8, s29, v8
  global_load_b32   v16, v8, s[32:33]
  v_add_nc_u32_e32  v8, s29, v8
  global_load_b32   v17, v8, s[32:33]

.Lkdact_tile_ptr:
  ; Advance x_s (s[6:7]) and y_s (s[10:11]) by t0 * row_stride
  s_mul_i32    s26, s24, s29
  s_mul_hi_u32 s27, s24, s29
  s_add_u32    s6,  s6,  s26
  s_addc_u32   s7,  s7,  s27
  s_add_u32    s10, s10, s26
  s_addc_u32   s11, s11, s27

  s_cmp_eq_u32 s30, 16
  s_cbranch_scc0 .Lkdact_tail

  ; Fast full-tile path (t_cnt == 16): overlap 8+8 batched global loads!
  v_mov_b32_e32 v8, v4
)ASM";
        for (int k = 0; k < 8; ++k) {
            char lb[128];
            std::snprintf(lb, sizeof(lb),
                "  global_load_b32 v%d, v8, s[6:7]\n"
                "  v_add_nc_u32_e32 v8, s29, v8\n",
                18 + k);
            s += lb;
        }
        s += "  s_waitcnt vmcnt(0)\n";
        for (int k = 0; k < 8; ++k) {
            char lb[128];
            std::snprintf(lb, sizeof(lb),
                "  global_load_b32 v%d, v8, s[6:7]\n"
                "  v_add_nc_u32_e32 v8, s29, v8\n",
                26 + k);
            s += lb;
        }
        s += "  v_mov_b32_e32 v9, v4\n";
        auto emit_tap = [&](int r0, int r1, int r2, int r3) {
            char tb[512];
            std::snprintf(tb, sizeof(tb),
                "  v_mul_f32_e32     v5,  v11, v%d\n"
                "  v_fmac_f32_e32    v5,  v12, v%d\n"
                "  v_fmac_f32_e32    v5,  v13, v%d\n"
                "  v_fmac_f32_e32    v5,  v14, v%d\n"
                "  v_mul_f32_e32     v10, 0xbfb8aa3b, v5\n"
                "  v_exp_f32_e32     v10, v10\n"
                "  v_add_f32_e32     v10, 0x3f800000, v10\n"
                "  v_rcp_f32_e32     v10, v10\n"
                "  v_mul_f32_e32     v10, v5,  v10\n"
                "  global_store_b32  v9,  v10, s[10:11]\n"
                "  v_add_nc_u32_e32  v9,  s29, v9\n",
                r0, r1, r2, r3);
            s += tb;
        };
        // First 8 outputs while second 8 loads are in flight!
        for (int k = 0; k < 8; ++k) {
            const int r0 = (k < 3) ? (15 + k) : (18 + k - 3);
            const int r1 = (k < 2) ? (16 + k) : (18 + k - 2);
            const int r2 = (k < 1) ? (17 + k) : (18 + k - 1);
            const int r3 = 18 + k;
            emit_tap(r0, r1, r2, r3);
        }
        s += "  s_waitcnt vmcnt(0)\n";
        // Second 8 outputs
        for (int k = 8; k < 16; ++k) {
            const int r0 = 18 + k - 3;
            const int r1 = 18 + k - 2;
            const int r2 = 18 + k - 1;
            const int r3 = 18 + k;
            emit_tap(r0, r1, r2, r3);
        }
        s += R"ASM(  ; Last tile writes snew = {x[13], x[14], x[15]} = {v31, v32, v33}
  s_add_u32 s31, s24, 16
  s_cmp_ge_u32 s31, s18
  s_cbranch_scc0 .Lkdact_done
  global_store_b32 v2, v31, s[12:13]
  global_store_b32 v2, v32, s[12:13] offset:4
  global_store_b32 v2, v33, s[12:13] offset:8
  s_branch .Lkdact_done

.Lkdact_tail:
  s_waitcnt vmcnt(0)
  v_mov_b32_e32 v8, v4
  s_mov_b32     s31, 0
.Lkdact_tloop:
  s_cmp_lt_u32 s31, s30
  s_cbranch_scc0 .Lkdact_tsnew
  global_load_b32   v18, v8, s[6:7]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32     v5,  v11, v15
  v_fmac_f32_e32    v5,  v12, v16
  v_fmac_f32_e32    v5,  v13, v17
  v_fmac_f32_e32    v5,  v14, v18
  v_mov_b32_e32     v15, v16
  v_mov_b32_e32     v16, v17
  v_mov_b32_e32     v17, v18
  v_mul_f32_e32     v10, 0xbfb8aa3b, v5
  v_exp_f32_e32     v10, v10
  v_add_f32_e32     v10, 0x3f800000, v10
  v_rcp_f32_e32     v10, v10
  v_mul_f32_e32     v10, v5, v10
  global_store_b32  v8,  v10, s[10:11]
  v_add_nc_u32_e32  v8,  s29, v8
  s_add_u32         s31, s31, 1
  s_branch .Lkdact_tloop

.Lkdact_tsnew:
  global_store_b32 v2, v15, s[12:13]
  global_store_b32 v2, v16, s[12:13] offset:4
  global_store_b32 v2, v17, s[12:13] offset:8

.Lkdact_done:
  s_endpgm
.end_kernel
)ASM";
    }

    // =========================================================================
    // kda_step_f32: grid = { H, B, 1 }, wg = { 128, 1, 1 }, lds = 2048
    //   LDS layout:
    //     0..511:     sh_eg[128]
    //     512..1023:  sh_kn[128]
    //     1024..1535: sh_qn[128]
    //     1536..1567: sh_red_q[4], sh_red_k[4] (32 bytes)
    // =========================================================================
    s += R"ASM(
.kernel kda_step_f32
  .workgroup_id x y
  .vgprs 48
  .sgprs 76
  .lds 2048
  .kernarg_size 184
  .max_workgroup_size 128
  .arg by_value 0 184

  s_load_b128 s[4:7],   s[0:1], 0x0       ; s_va, q_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; k_va, v_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; gk_va, beta_va
  s_load_b128 s[16:19], s[0:1], 0x30      ; dtp_va, ap_va
  s_load_b64  s[20:21], s[0:1], 0x40      ; dst_va (o_out)
  s_load_b128 s[24:27], s[0:1], 0x48      ; S_v, S_k, H, H_k
  s_load_b128 s[28:31], s[0:1], 0x58      ; T, s_type, flags, eps
  s_load_b64  s[32:33], s[0:1], 0x68      ; scale, lower_bound
  s_load_b128 s[36:39], s[0:1], 0x70      ; q_nb1, q_nb2, q_nb3, k_nb1
  s_load_b128 s[40:43], s[0:1], 0x80      ; k_nb2, k_nb3, v_nb1, v_nb2
  s_load_b128 s[44:47], s[0:1], 0x90      ; v_nb3, gk_nb1, gk_nb2, gk_nb3
  s_load_b128 s[48:51], s[0:1], 0xa0      ; beta_nb0, beta_nb2, beta_nb3, o_total_elems
  s_load_b64  s[22:23], s[0:1], 0xb0      ; s_out_va (optional direct state output)
  s_waitcnt lgkmcnt(0)

  ; s2 = h, s3 = b. Compute hk = h % H_k -> s52
  s_mov_b32 s52, s2
.Lkdas_hkmod:
  s_cmp_ge_u32 s52, s27
  s_cbranch_scc0 .Lkdas_hkdone
  s_sub_u32 s52, s52, s27
  s_branch .Lkdas_hkmod
.Lkdas_hkdone:

  ; Base pointers for this (h, b):
  ; s_out_base = (s_out_va != 0) ? s_out_va : (dst_va + o_total_elems * 4) -> s[54:55]
  s_or_b32     s56, s22, s23
  s_cmp_eq_u32 s56, 0
  s_cbranch_scc0 .Lkdas_use_sout
  s_lshl_b32   s56, s51, 2
  s_lshr_b32   s57, s51, 30
  s_add_u32    s54, s20, s56
  s_addc_u32   s55, s21, s57
  s_branch .Lkdas_sout_ok
.Lkdas_use_sout:
  s_mov_b32    s54, s22
  s_mov_b32    s55, s23
.Lkdas_sout_ok:

  ; state_elems = S_v * S_k -> s53; hb = b*H + h -> s58
  s_mul_i32    s53, s24, s25              ; S_v * S_k
  s_mul_i32    s58, s3,  s26
  s_add_u32    s58, s58, s2               ; hb = b*H + h

  ; sp_cur = s_va + hb * S_v * S_k * elem_bytes (elem_bytes = s_type==0 ? 4 : 2) -> s[4:5]
  s_mov_b32    s59, 4
  s_cmp_eq_u32 s29, 0
  s_cbranch_scc1 .Lkdas_sel_ok
  s_mov_b32    s59, 2
.Lkdas_sel_ok:
  s_mul_i32    s56, s58, s53
  s_mul_hi_u32 s57, s58, s53
  s_cmp_eq_u32 s59, 4
  s_cbranch_scc0 .Lkdas_s2b
  s_lshl_b32   s57, s57, 2
  s_lshr_b32   s60, s56, 30
  s_or_b32     s57, s57, s60
  s_lshl_b32   s56, s56, 2
  s_branch .Lkdas_sadd
.Lkdas_s2b:
  s_lshl_b32   s57, s57, 1
  s_lshr_b32   s60, s56, 31
  s_or_b32     s57, s57, s60
  s_lshl_b32   s56, s56, 1
.Lkdas_sadd:
  s_add_u32    s4,  s4, s56
  s_addc_u32   s5,  s5, s57

  ; Advance q, k, v, gk, beta by (h/hk, b) so loop only adds t * nb2:
  ; q += hk * q_nb1 + b * q_nb3
  s_mul_i32    s56, s52, s36
  s_mul_hi_u32 s57, s52, s36
  s_add_u32    s6,  s6, s56
  s_addc_u32   s7,  s7, s57
  s_mul_i32    s56, s3,  s38
  s_mul_hi_u32 s57, s3,  s38
  s_add_u32    s6,  s6, s56
  s_addc_u32   s7,  s7, s57

  ; k += hk * k_nb1 + b * k_nb3
  s_mul_i32    s56, s52, s39
  s_mul_hi_u32 s57, s52, s39
  s_add_u32    s8,  s8, s56
  s_addc_u32   s9,  s9, s57
  s_mul_i32    s56, s3,  s41
  s_mul_hi_u32 s57, s3,  s41
  s_add_u32    s8,  s8, s56
  s_addc_u32   s9,  s9, s57

  ; v += h * v_nb1 + b * v_nb3
  s_mul_i32    s56, s2,  s42
  s_mul_hi_u32 s57, s2,  s42
  s_add_u32    s10, s10, s56
  s_addc_u32   s11, s11, s57
  s_mul_i32    s56, s3,  s44
  s_mul_hi_u32 s57, s3,  s44
  s_add_u32    s10, s10, s56
  s_addc_u32   s11, s11, s57

  ; gk += h * gk_nb1 + b * gk_nb3
  s_mul_i32    s56, s2,  s45
  s_mul_hi_u32 s57, s2,  s45
  s_add_u32    s12, s12, s56
  s_addc_u32   s13, s13, s57
  s_mul_i32    s56, s3,  s47
  s_mul_hi_u32 s57, s3,  s47
  s_add_u32    s12, s12, s56
  s_addc_u32   s13, s13, s57

  ; beta += h * beta_nb0 + b * beta_nb3
  s_mul_i32    s56, s2,  s48
  s_mul_hi_u32 s57, s2,  s48
  s_add_u32    s14, s14, s56
  s_addc_u32   s15, s15, s57
  s_mul_i32    s56, s3,  s50
  s_mul_hi_u32 s57, s3,  s50
  s_add_u32    s14, s14, s56
  s_addc_u32   s15, s15, s57

  ; If gated (flags & 8): load ap[h] -> s61 and advance dtp_va += h * S_k * 4
  s_mov_b32    s61, 0
  s_and_b32    s56, s30, 8
  s_cmp_eq_u32 s56, 0
  s_cbranch_scc1 .Lkdas_no_gate_init
  s_lshl_b32   s56, s2, 2
  s_load_b32   s61, s[18:19], s56         ; ap[h]
  s_mul_i32    s56, s2, s25               ; h * S_k
  s_lshl_b32   s57, s56, 2
  s_lshr_b32   s60, s56, 30
  s_add_u32    s16, s16, s57
  s_addc_u32   s17, s17, s60
  s_waitcnt lgkmcnt(0)
.Lkdas_no_gate_init:

  ; cur_stype = s_type (s62), t = 0 (s63)
  s_mov_b32    s62, s29
  s_mov_b32    s63, 0
  v_and_b32_e32     v28, 31, v0           ; lane
  v_lshrrev_b32_e32 v29, 5,  v0           ; wave (0..3)
  v_lshlrev_b32_e32 v30, 2,  v0           ; tid * 4

.Lkdas_tloop:
  s_cmp_lt_u32 s63, s28
  s_cbranch_scc0 .Lkdas_done

  ; Load q[tid], k[tid] for tid < S_k; compute qq, kk
  v_mov_b32_e32 v1, 0                     ; q_val
  v_mov_b32_e32 v2, 0                     ; k_val
  v_cmp_gt_u32_e32 vcc_lo, s25, v0        ; tid < S_k
  s_and_saveexec_b32 s64, vcc_lo
  s_cbranch_execz .Lkdas_qk_zero
  global_load_b32 v1, v30, s[6:7]
  global_load_b32 v2, v30, s[8:9]
  s_waitcnt vmcnt(0)
.Lkdas_qk_zero:
  s_mov_b32 exec_lo, s64

  v_mul_f32_e32 v3, v1, v1                ; q^2
  v_mul_f32_e32 v4, v2, v2                ; k^2

  ; Intra-wave butterfly reduction of v3 (qq) and v4 (kk)
  ds_swizzle_b32 v5, v3 offset:0x401f
  ds_swizzle_b32 v6, v4 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v3, v3, v5
  v_add_f32_e32 v4, v4, v6
  ds_swizzle_b32 v5, v3 offset:0x201f
  ds_swizzle_b32 v6, v4 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v3, v3, v5
  v_add_f32_e32 v4, v4, v6
  ds_swizzle_b32 v5, v3 offset:0x101f
  ds_swizzle_b32 v6, v4 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v3, v3, v5
  v_add_f32_e32 v4, v4, v6
  ds_swizzle_b32 v5, v3 offset:0x081f
  ds_swizzle_b32 v6, v4 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v3, v3, v5
  v_add_f32_e32 v4, v4, v6
  ds_swizzle_b32 v5, v3 offset:0x041f
  ds_swizzle_b32 v6, v4 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v3, v3, v5
  v_add_f32_e32 v4, v4, v6

  ; Cross-wave combine via LDS offset 1536 (qq[0..3]) & 1552 (kk[0..3])
  v_cmp_eq_u32_e32 vcc_lo, 0, v28
  s_and_saveexec_b32 s64, vcc_lo
  s_cbranch_execz .Lkdas_after_qks
  v_lshlrev_b32_e32 v7, 2, v29
  ds_store_b32 v7, v3 offset:1536
  ds_store_b32 v7, v4 offset:1552
  s_waitcnt lgkmcnt(0)
.Lkdas_after_qks:
  s_mov_b32 exec_lo, s64
  s_barrier

  v_mov_b32_e32 v7, 0
  ds_load_b128  v[8:11],  v7 offset:1536  ; qq[0..3]
  ds_load_b128  v[12:15], v7 offset:1552  ; kk[0..3]
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v3, v8,  v9
  v_add_f32_e32 v8, v10, v11
  v_add_f32_e32 v3, v3,  v8               ; total qq
  v_add_f32_e32 v4, v12, v13
  v_add_f32_e32 v12, v14, v15
  v_add_f32_e32 v4, v4,  v12              ; total kk

  ; q_den, k_den according to l2_clamp (flags & 1)
  s_and_b32    s56, s30, 1
  s_cmp_eq_u32 s56, 0
  s_cbranch_scc1 .Lkdas_noclamp
  v_sqrt_f32_e32 v3, v3
  v_max_f32_e32  v3, s31, v3
  v_sqrt_f32_e32 v4, v4
  v_max_f32_e32  v4, s31, v4
  s_branch .Lkdas_den_ok
.Lkdas_noclamp:
  v_add_f32_e32  v3, s31, v3
  v_sqrt_f32_e32 v3, v3
  v_add_f32_e32  v4, s31, v4
  v_sqrt_f32_e32 v4, v4
.Lkdas_den_ok:
  v_rcp_f32_e32 v3, v3
  v_mul_f32_e32 v3, s32, v3               ; qs = scale / q_den
  v_rcp_f32_e32 v4, v4                    ; ks = 1 / k_den

  ; Store kn[tid] = k*ks, qn[tid] = q*qs, eg[tid] into LDS (for tid < S_k)
  v_cmp_gt_u32_e32 vcc_lo, s25, v0
  s_and_saveexec_b32 s64, vcc_lo
  s_cbranch_execz .Lkdas_after_eg

  v_mul_f32_e32 v1, v1, v3                ; qn
  v_mul_f32_e32 v2, v2, v4                ; kn
  ds_store_b32  v30, v2 offset:512        ; sh_kn[tid]
  ds_store_b32  v30, v1 offset:1024       ; sh_qn[tid]

  ; Compute eg[tid]:
  s_and_b32    s56, s30, 4                ; scalar_g?
  s_cmp_eq_u32 s56, 0
  s_cbranch_scc1 .Lkdas_vec_g
  s_load_b32   s57, s[12:13], 0x0
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v5, s57
  s_branch .Lkdas_exp_g
.Lkdas_vec_g:
  global_load_b32 v5, v30, s[12:13]       ; gp[tid]
  s_and_b32    s56, s30, 8                ; gated?
  s_cmp_eq_u32 s56, 0
  s_cbranch_scc1 .Lkdas_wait_g
  global_load_b32 v6, v30, s[16:17]       ; dtp[h*S_k + tid]
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v5, v5, v6                ; gp + dtp
  v_mul_f32_e32 v5, s61, v5               ; ap[h] * (gp + dtp)
  v_mul_f32_e32 v5, 0x3fb8aa3b, v5        ; * log2(e)
  v_exp_f32_e32 v5, v5
  v_add_f32_e32 v5, 0x3f800000, v5
  v_rcp_f32_e32 v5, v5
  v_mul_f32_e32 v5, s33, v5               ; lower_bound * sigmoid(...)
  s_branch .Lkdas_exp_g
.Lkdas_wait_g:
  s_waitcnt vmcnt(0)
.Lkdas_exp_g:
  v_mul_f32_e32 v5, 0x3fb8aa3b, v5
  v_exp_f32_e32 v5, v5                    ; eg[tid] = exp(...)
  ds_store_b32  v30, v5                   ; sh_eg[tid]
  s_waitcnt lgkmcnt(0)
.Lkdas_after_eg:
  s_mov_b32 exec_lo, s64
  s_barrier

  ; Load scalar beta and compute bt = 1 / (1 + exp(-beta)) -> v16 (uniform across threads)
  s_load_b32   s56, s[14:15], 0x0
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v16, s56
  v_mul_f32_e32 v16, 0xbfb8aa3b, v16      ; -beta * log2(e)
  v_exp_f32_e32 v16, v16
  v_add_f32_e32 v16, 0x3f800000, v16
  v_rcp_f32_e32 v16, v16                  ; bt

  ; Compute destination pointers for this step t:
  ; oo = dst_va + ((b*T + t)*H + h)*S_v*4 -> s[66:67]
  s_mul_i32    s56, s3,  s28              ; b * T
  s_add_u32    s56, s56, s63              ; b*T + t
  s_mul_i32    s56, s56, s26              ; (b*T + t) * H
  s_add_u32    s56, s56, s2               ; (b*T + t)*H + h
  s_mul_i32    s57, s56, s24              ; * S_v
  s_mul_hi_u32 s60, s56, s24
  s_lshl_b32   s60, s60, 2
  s_lshr_b32   s65, s57, 30
  s_or_b32     s60, s60, s65
  s_lshl_b32   s57, s57, 2
  s_add_u32    s66, s20, s57
  s_addc_u32   s67, s21, s60

  ; so = s_out_base + (last_state_only ? hb : ((b*T + t)*H + h)) * S_v * S_k * 4 -> s[68:69]
  s_and_b32    s65, s30, 2                ; last_state_only?
  s_cmp_eq_u32 s65, 0
  s_cbranch_scc1 .Lkdas_so_all
  s_mov_b32    s56, s58                   ; hb
.Lkdas_so_all:
  s_mul_i32    s57, s56, s53
  s_mul_hi_u32 s60, s56, s53
  s_lshl_b32   s60, s60, 2
  s_lshr_b32   s65, s57, 30
  s_or_b32     s60, s60, s65
  s_lshl_b32   s57, s57, 2
  s_add_u32    s68, s54, s57
  s_addc_u32   s69, s55, s60

  ; Process rows r = tid, tid+128, ... < S_v
  v_mov_b32_e32 v17, v0                   ; r
.Lkdas_rloop:
  v_cmp_gt_u32_e32 vcc_lo, s24, v17       ; r < S_v
  s_and_saveexec_b32 s64, vcc_lo
  s_cbranch_execz .Lkdas_rdone

  ; Load vp[r] -> v18
  v_lshlrev_b32_e32 v19, 2, v17           ; r * 4
  global_load_b32   v18, v19, s[10:11]

  ; Pass 1: kstate = sum_{c=0..S_k-1} sp_cur[r + c*S_v] * sh_eg[c] * sh_kn[c]
  v_mov_b32_e32 v20, 0                    ; kstate = 0
  s_mov_b32     s65, 0                    ; c = 0
  s_lshl_b32    s70, s24, 2               ; S_v * 4 (F32 col stride)
  s_cmp_eq_u32  s62, 0
  s_cbranch_scc0 .Lkdas_p1_f16init

  ; Fast F32 path: 8x pipelined global_load_b32 + ds_load_b128 (8x fewer vmcnt stalls!)
  s_and_b32         s72, s25, 0xfffffff8  ; S_k & ~7
  s_lshl_b32        s73, s70, 3           ; 8 * S_v * 4
  v_mov_b32_e32     v21, v19              ; off0 = r*4
  v_add_nc_u32_e32  v31, s70, v21         ; off1
  v_add_nc_u32_e32  v32, s70, v31         ; off2
  v_add_nc_u32_e32  v33, s70, v32         ; off3
  v_add_nc_u32_e32  v34, s70, v33         ; off4
  v_add_nc_u32_e32  v35, s70, v34         ; off5
  v_add_nc_u32_e32  v36, s70, v35         ; off6
  v_add_nc_u32_e32  v37, s70, v36         ; off7
.Lkdas_p1_f32_8:
  s_cmp_lt_u32 s65, s72
  s_cbranch_scc0 .Lkdas_p1_f32_tail
  s_lshl_b32        s56, s65, 2
  v_mov_b32_e32     v22, s56
  global_load_b32   v40, v21, s[4:5]
  global_load_b32   v41, v31, s[4:5]
  global_load_b32   v42, v32, s[4:5]
  global_load_b32   v43, v33, s[4:5]
  global_load_b32   v44, v34, s[4:5]
  global_load_b32   v45, v35, s[4:5]
  global_load_b32   v46, v36, s[4:5]
  global_load_b32   v47, v37, s[4:5]
  ds_load_b128      v[4:7],   v22               ; sh_eg[c..c+3]
  ds_load_b128      v[8:11],  v22 offset:512    ; sh_kn[c..c+3]
  ds_load_b128      v[12:15], v22 offset:16     ; sh_eg[c+4..c+7]
  ds_load_b128      v[23:26], v22 offset:528    ; sh_kn[c+4..c+7]
  s_waitcnt vmcnt(4) lgkmcnt(2)
  v_mul_f32_e32     v40, v40, v4
  v_fmac_f32_e32    v20, v40, v8
  v_mul_f32_e32     v41, v41, v5
  v_fmac_f32_e32    v20, v41, v9
  v_mul_f32_e32     v42, v42, v6
  v_fmac_f32_e32    v20, v42, v10
  v_mul_f32_e32     v43, v43, v7
  v_fmac_f32_e32    v20, v43, v11
  s_waitcnt vmcnt(0) lgkmcnt(0)
  v_mul_f32_e32     v44, v44, v12
  v_fmac_f32_e32    v20, v44, v23
  v_mul_f32_e32     v45, v45, v13
  v_fmac_f32_e32    v20, v45, v24
  v_mul_f32_e32     v46, v46, v14
  v_fmac_f32_e32    v20, v46, v25
  v_mul_f32_e32     v47, v47, v15
  v_fmac_f32_e32    v20, v47, v26
  v_add_nc_u32_e32  v21, s73, v21
  v_add_nc_u32_e32  v31, s73, v31
  v_add_nc_u32_e32  v32, s73, v32
  v_add_nc_u32_e32  v33, s73, v33
  v_add_nc_u32_e32  v34, s73, v34
  v_add_nc_u32_e32  v35, s73, v35
  v_add_nc_u32_e32  v36, s73, v36
  v_add_nc_u32_e32  v37, s73, v37
  s_add_u32         s65, s65, 8
  s_branch .Lkdas_p1_f32_8

.Lkdas_p1_f32_tail:
  s_cmp_lt_u32 s65, s25
  s_cbranch_scc0 .Lkdas_p1_end
  s_lshl_b32        s56, s65, 2
  v_mov_b32_e32     v22, s56
  ds_load_b32       v23, v22
  ds_load_b32       v24, v22 offset:512
  global_load_b32   v25, v21, s[4:5]
  s_waitcnt vmcnt(0) lgkmcnt(0)
  v_mul_f32_e32     v25, v25, v23
  v_fmac_f32_e32    v20, v25, v24
  v_add_nc_u32_e32  v21, s70, v21
  s_add_u32         s65, s65, 1
  s_branch .Lkdas_p1_f32_tail

.Lkdas_p1_f16init:
  s_lshl_b32        s70, s24, 1           ; S_v * 2 (F16/BF16 col stride)
  v_lshlrev_b32_e32 v21, 1, v17           ; cur byte off = r * 2
.Lkdas_p1_loop:
  s_cmp_lt_u32 s65, s25
  s_cbranch_scc0 .Lkdas_p1_end
  s_lshl_b32        s56, s65, 2
  v_mov_b32_e32     v22, s56
  ds_load_b32       v23, v22              ; sh_eg[c]
  ds_load_b32       v24, v22 offset:512   ; sh_kn[c]
  global_load_u16   v25, v21, s[4:5]
  s_waitcnt vmcnt(0)
  s_cmp_eq_u32 s62, 1
  s_cbranch_scc1 .Lkdas_p1_f16
  v_lshlrev_b32_e32 v25, 16, v25          ; BF16 -> F32
  s_branch .Lkdas_p1_mac
.Lkdas_p1_f16:
  v_cvt_f32_f16_e32 v25, v25
.Lkdas_p1_mac:
  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32     v25, v25, v23         ; s * eg
  v_fmac_f32_e32    v20, v25, v24         ; kstate += s*eg*kn
  v_add_nc_u32_e32  v21, s70, v21
  s_add_u32         s65, s65, 1
  s_branch .Lkdas_p1_loop

.Lkdas_p1_end:
  ; coef = bt * (vp[r] - kstate) -> v20
  v_sub_f32_e32     v20, v18, v20
  v_mul_f32_e32     v20, v16, v20

  ; Pass 2: ns = sp_cur[r + c*S_v]*eg[c] + coef*kn[c]; so[r + c*S_v] = ns; acc += ns*qn[c]
  v_mov_b32_e32 v26, 0                    ; acc = 0
  s_mov_b32     s65, 0                    ; c = 0
  s_lshl_b32    s71, s24, 2               ; S_v * 4 (so col stride)
  s_cmp_eq_u32  s62, 0
  s_cbranch_scc0 .Lkdas_p2_f16init

  ; Fast F32 Pass 2: 4x pipelined load/store + ds_load_b128 (so and sp_cur share identical offsets!)
  s_and_b32         s72, s25, 0xfffffffc  ; S_k & ~3
  s_lshl_b32        s73, s71, 2           ; 4 * S_v * 4
  v_mov_b32_e32     v21, v19              ; off0 = r*4
  v_add_nc_u32_e32  v31, s71, v21         ; off1
  v_add_nc_u32_e32  v32, s71, v31         ; off2
  v_add_nc_u32_e32  v33, s71, v32         ; off3
.Lkdas_p2_f32_4:
  s_cmp_lt_u32 s65, s72
  s_cbranch_scc0 .Lkdas_p2_f32_tail
  s_lshl_b32        s56, s65, 2
  v_mov_b32_e32     v22, s56
  global_load_b32   v40, v21, s[4:5]
  global_load_b32   v41, v31, s[4:5]
  global_load_b32   v42, v32, s[4:5]
  global_load_b32   v43, v33, s[4:5]
  ds_load_b128      v[4:7],   v22               ; sh_eg[c..c+3]
  ds_load_b128      v[8:11],  v22 offset:512    ; sh_kn[c..c+3]
  ds_load_b128      v[12:15], v22 offset:1024   ; sh_qn[c..c+3]
  s_waitcnt vmcnt(0) lgkmcnt(0)
  v_mul_f32_e32     v40, v40, v4
  v_fmac_f32_e32    v40, v20, v8
  global_store_b32  v21, v40, s[68:69]
  v_fmac_f32_e32    v26, v40, v12
  v_mul_f32_e32     v41, v41, v5
  v_fmac_f32_e32    v41, v20, v9
  global_store_b32  v31, v41, s[68:69]
  v_fmac_f32_e32    v26, v41, v13
  v_mul_f32_e32     v42, v42, v6
  v_fmac_f32_e32    v42, v20, v10
  global_store_b32  v32, v42, s[68:69]
  v_fmac_f32_e32    v26, v42, v14
  v_mul_f32_e32     v43, v43, v7
  v_fmac_f32_e32    v43, v20, v11
  global_store_b32  v33, v43, s[68:69]
  v_fmac_f32_e32    v26, v43, v15
  v_add_nc_u32_e32  v21, s73, v21
  v_add_nc_u32_e32  v31, s73, v31
  v_add_nc_u32_e32  v32, s73, v32
  v_add_nc_u32_e32  v33, s73, v33
  s_add_u32         s65, s65, 4
  s_branch .Lkdas_p2_f32_4

.Lkdas_p2_f32_tail:
  s_cmp_lt_u32 s65, s25
  s_cbranch_scc0 .Lkdas_p2_end
  s_lshl_b32        s56, s65, 2
  v_mov_b32_e32     v22, s56
  ds_load_b32       v23, v22
  ds_load_b32       v24, v22 offset:512
  ds_load_b32       v31, v22 offset:1024
  global_load_b32   v25, v21, s[4:5]
  s_waitcnt vmcnt(0) lgkmcnt(0)
  v_mul_f32_e32     v25, v25, v23
  v_fmac_f32_e32    v25, v20, v24
  global_store_b32  v21, v25, s[68:69]
  v_fmac_f32_e32    v26, v25, v31
  v_add_nc_u32_e32  v21, s71, v21
  s_add_u32         s65, s65, 1
  s_branch .Lkdas_p2_f32_tail

.Lkdas_p2_f16init:
  v_lshlrev_b32_e32 v21, 1, v17           ; sp_cur byte off = r * 2
  v_mov_b32_e32     v27, v19              ; so byte off = r * 4
.Lkdas_p2_loop:
  s_cmp_lt_u32 s65, s25
  s_cbranch_scc0 .Lkdas_p2_end
  s_lshl_b32        s56, s65, 2
  v_mov_b32_e32     v22, s56
  ds_load_b32       v23, v22              ; sh_eg[c]
  ds_load_b32       v24, v22 offset:512   ; sh_kn[c]
  ds_load_b32       v31, v22 offset:1024  ; sh_qn[c]
  global_load_u16   v25, v21, s[4:5]
  s_waitcnt vmcnt(0)
  s_cmp_eq_u32 s62, 1
  s_cbranch_scc1 .Lkdas_p2_f16
  v_lshlrev_b32_e32 v25, 16, v25
  s_branch .Lkdas_p2_upd
.Lkdas_p2_f16:
  v_cvt_f32_f16_e32 v25, v25
.Lkdas_p2_upd:
  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32     v25, v25, v23         ; s * eg
  v_fmac_f32_e32    v25, v20, v24         ; ns = s*eg + coef*kn
  global_store_b32  v27, v25, s[68:69]
  v_fmac_f32_e32    v26, v25, v31         ; acc += ns * qn
  v_add_nc_u32_e32  v21, s70, v21
  v_add_nc_u32_e32  v27, s71, v27
  s_add_u32         s65, s65, 1
  s_branch .Lkdas_p2_loop

.Lkdas_p2_end:
  global_store_b32  v19, v26, s[66:67]    ; oo[r] = acc

  s_mov_b32 exec_lo, s64
  v_add_nc_u32_e32 v17, 128, v17
  s_branch .Lkdas_rloop

.Lkdas_rdone:
  s_mov_b32 exec_lo, s64
  s_waitcnt vmcnt(0)
  s_barrier

  ; Advance sp_cur = so, cur_stype = F32 (0), and advance q,k,v,gk,beta by nb2
  s_mov_b32  s4,  s68
  s_mov_b32  s5,  s69
  s_mov_b32  s62, 0
  s_add_u32  s6,  s6,  s37
  s_addc_u32 s7,  s7,  0
  s_add_u32  s8,  s8,  s40
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, s43
  s_addc_u32 s11, s11, 0
  s_add_u32  s12, s12, s46
  s_addc_u32 s13, s13, 0
  s_add_u32  s14, s14, s49
  s_addc_u32 s15, s15, 0
  s_add_u32  s63, s63, 1
  s_branch .Lkdas_tloop

.Lkdas_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // kda_step_reg128_f32: register-resident F32 GDN/KDA kernel for S_v=S_k=128,
    //   scalar_g (flags & 4), !gated, and (T==1 || last_state_only).
    //   grid = { 8, H, B }, wg = { 32, 1, 1 } (1 wave32, zero s_barrier), lds = 1024
    //   Each lane holds 64 state floats in v[32..95] across all T tokens (zero DRAM
    //   state traffic inside the t-loop). Two half-waves share 16 rows (half=0: c=0..63,
    //   half=1: c=64..127) and reduce via a single ds_swizzle_b32 XOR-16.
    // =========================================================================
    {
        s += R"ASM(
.kernel kda_step_reg128_f32
  .workgroup_id x y z
  .vgprs 64
  .sgprs 76
  .lds 1536
  .kernarg_size 184
  .max_workgroup_size 128
  .arg by_value 0 184

  s_load_b128 s[8:11],  s[0:1], 0x0       ; s_va, q_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; k_va, v_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; gk_va, beta_va
  s_load_b64  s[20:21], s[0:1], 0x40      ; dst_va (o_out)
  s_load_b128 s[24:27], s[0:1], 0x48      ; S_v(128), S_k(128), H, H_k
  s_load_b128 s[28:31], s[0:1], 0x58      ; T, s_type(0), flags, eps
  s_load_b64  s[32:33], s[0:1], 0x68      ; scale, lower_bound
  s_load_b128 s[36:39], s[0:1], 0x70      ; q_nb1, q_nb2, q_nb3, k_nb1
  s_load_b128 s[40:43], s[0:1], 0x80      ; k_nb2, k_nb3, v_nb1, v_nb2
  s_load_b128 s[44:47], s[0:1], 0x90      ; v_nb3, gk_nb1, gk_nb2, gk_nb3
  s_load_b128 s[48:51], s[0:1], 0xa0      ; beta_nb0, beta_nb2, beta_nb3, o_total_elems
  s_load_b64  s[22:23], s[0:1], 0xb0      ; s_out_va
  s_load_b64  s[66:67], s[0:1], 0x30      ; s_final_va (reuses dtp_va when !gated)
  s_load_b64  s[70:71], s[0:1], 0x38      ; tree_parents_va (reuses ap_va when !gated && (flags&16))
  s_waitcnt lgkmcnt(0)

  ; s2 = blk (0..3), s3 = h, s4 = b. hk = h % H_k -> s52
  s_mov_b32 s52, s3
.Lkdar_hkmod:
  s_cmp_ge_u32 s52, s27
  s_cbranch_scc0 .Lkdar_hkdone
  s_sub_u32 s52, s52, s27
  s_branch .Lkdar_hkmod
.Lkdar_hkdone:

  ; s_out_base = (s_out_va != 0) ? s_out_va : (dst_va + o_total_elems * 4) -> s[54:55]
  s_or_b32     s60, s22, s23
  s_cmp_eq_u32 s60, 0
  s_cbranch_scc0 .Lkdar_use_sout
  s_lshl_b32   s60, s51, 2
  s_lshr_b32   s61, s51, 30
  s_add_u32    s54, s20, s60
  s_addc_u32   s55, s21, s61
  s_branch .Lkdar_sout_ok
.Lkdar_use_sout:
  s_mov_b32    s54, s22
  s_mov_b32    s55, s23
.Lkdar_sout_ok:

  ; hb = b*H + h -> s53; state_bytes = 128*128*4 = 65536 = (1 << 16)
  s_mul_i32    s53, s4,  s26
  s_add_u32    s53, s53, s3
  s_lshl_b32   s60, s53, 16
  s_lshr_b32   s61, s53, 16
  s_add_u32    s8,  s8,  s60              ; sp_cur = s_va + hb * 65536
  s_addc_u32   s9,  s9,  s61
  ; If s_final_va != 0, advance s_final_va += hb * 65536
  s_or_b32     s62, s66, s67
  s_cmp_eq_u32 s62, 0
  s_cbranch_scc1 .Lkdar_sfin_ok
  s_add_u32    s66, s66, s60
  s_addc_u32   s67, s67, s61
.Lkdar_sfin_ok:
  ; so = s_out_base + ((flags & 2) ? hb : (b*T*H + h)) * 65536
  s_and_b32    s62, s30, 2
  s_cmp_eq_u32 s62, 0
  s_cbranch_scc0 .Lkdar_so_last
  s_mul_i32    s62, s4,  s28              ; b * T
  s_mul_i32    s62, s62, s26              ; b * T * H
  s_add_u32    s62, s62, s3               ; b*T*H + h
  s_lshl_b32   s60, s62, 16
  s_lshr_b32   s61, s62, 16
.Lkdar_so_last:
  s_add_u32    s54, s54, s60              ; so = s_out_base + idx * 65536
  s_addc_u32   s55, s55, s61
  s_mov_b32    s68, s54                   ; save initial so[t=0] for tree parent reload
  s_mov_b32    s69, s55

  ; Advance q, k, v, gk, beta by (h/hk, b)
  s_mul_i32    s60, s52, s36
  s_mul_hi_u32 s61, s52, s36
  s_add_u32    s10, s10, s60
  s_addc_u32   s11, s11, s61
  s_mul_i32    s60, s4,  s38
  s_mul_hi_u32 s61, s4,  s38
  s_add_u32    s10, s10, s60
  s_addc_u32   s11, s11, s61

  s_mul_i32    s60, s52, s39
  s_mul_hi_u32 s61, s52, s39
  s_add_u32    s12, s12, s60
  s_addc_u32   s13, s13, s61
  s_mul_i32    s60, s4,  s41
  s_mul_hi_u32 s61, s4,  s41
  s_add_u32    s12, s12, s60
  s_addc_u32   s13, s13, s61

  s_mul_i32    s60, s3,  s42
  s_mul_hi_u32 s61, s3,  s42
  s_add_u32    s14, s14, s60
  s_addc_u32   s15, s15, s61
  s_mul_i32    s60, s4,  s44
  s_mul_hi_u32 s61, s4,  s44
  s_add_u32    s14, s14, s60
  s_addc_u32   s15, s15, s61

  s_mul_i32    s60, s3,  s45
  s_mul_hi_u32 s61, s3,  s45
  s_add_u32    s16, s16, s60
  s_addc_u32   s17, s17, s61
  s_mul_i32    s60, s4,  s47
  s_mul_hi_u32 s61, s4,  s47
  s_add_u32    s16, s16, s60
  s_addc_u32   s17, s17, s61

  s_mul_i32    s60, s3,  s48
  s_mul_hi_u32 s61, s3,  s48
  s_add_u32    s18, s18, s60
  s_addc_u32   s19, s19, s61
  s_mul_i32    s60, s4,  s50
  s_mul_hi_u32 s61, s4,  s50
  s_add_u32    s18, s18, s60
  s_addc_u32   s19, s19, s61

  ; Initial oo = dst_va + (b*T*H + h) * 512 -> s[56:57]; oo_step_t = H * 512 -> s58
  s_mul_i32    s60, s4,  s28              ; b * T
  s_mul_i32    s60, s60, s26              ; b * T * H
  s_add_u32    s60, s60, s3               ; b*T*H + h
  s_lshl_b32   s61, s60, 9
  s_lshr_b32   s62, s60, 23
  s_add_u32    s56, s20, s61
  s_addc_u32   s57, s21, s62
  s_lshl_b32   s58, s26, 9                ; H * 512

  ; 4 waves x 32 contiguous rows (128B full cache-line coalesced) x 32 cols/wave!
  v_and_b32_e32     v1,  31, v0           ; tx = lane (0..31)
  v_lshrrev_b32_e32 v2,  5,  v0           ; ty = wave_id (0..3)
  s_lshl_b32        s60, s2, 5            ; blk * 32
  v_add_nc_u32_e32  v3,  s60, v1          ; row = blk * 32 + tx
  v_lshlrev_b32_e32 v28, 2,  v0           ; tid * 4 (q/k & sh_kn/sh_qn off)
  v_lshlrev_b32_e32 v29, 2,  v3           ; row * 4 (v & oo byte off)
  v_lshlrev_b32_e32 v30, 7,  v2           ; ty * 128 (c0 * 4 in sh_kn / sh_qn)
  v_lshlrev_b32_e32 v31, 14, v2           ; ty * 16384 (32 cols * 512 B)
  v_add_nc_u32_e32  v31, v31, v29         ; initial S byte off = row*4 + ty*16384

  ; Issue initial S[row, c0 + 0..31] loads into v32..v63 (overlapped with t=0 q/k/v loads!)
  s_mov_b32         s61, 4096
  v_mov_b32_e32     v20, v31
)ASM";
        char buf[256];
        for (int g = 0; g < 4; ++g) {
            for (int m = 0; m < 8; ++m) {
                std::snprintf(buf, sizeof(buf),
                    "  global_load_b32   v%d, v20, s[8:9] offset:%d\n",
                    32 + g * 8 + m, m * 512);
                s += buf;
            }
            if (g < 3) {
                s += "  v_add_nc_u32_e32  v20, s61, v20\n";
            }
        }
        s += R"ASM(
  s_mov_b32 s59, 0                        ; t = 0
.Lkdar_tloop:
  s_cmp_lt_u32 s59, s28
  s_cbranch_scc0 .Lkdar_store_s

  ; Speculative tree mode (flags & 16): if t > 0 and parents[t] != t - 1, reload S from parent snapshot
  s_and_b32    s60, s30, 16
  s_cmp_eq_u32 s60, 0
  s_cbranch_scc1 .Lkdar_tree_ok
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .Lkdar_tree_ok
  s_lshl_b32   s60, s59, 2
  s_load_b32   s62, s[70:71], s60
  s_waitcnt    lgkmcnt(0)
  s_sub_u32    s60, s59, 1
  s_cmp_eq_i32 s62, s60
  s_cbranch_scc1 .Lkdar_tree_ok
  s_waitcnt_vscnt null, 0
  s_cmp_lt_i32 s62, 0
  s_cbranch_scc0 .Lkdar_tree_from_snap
  s_mov_b32    s64, s8
  s_mov_b32    s65, s9
  s_branch     .Lkdar_tree_reload
.Lkdar_tree_from_snap:
  s_mul_i32    s60, s62, s26              ; p * H
  s_lshl_b32   s64, s60, 16
  s_lshr_b32   s65, s60, 16
  s_add_u32    s64, s68, s64
  s_addc_u32   s65, s69, s65
.Lkdar_tree_reload:
  s_mov_b32         s61, 4096
  v_mov_b32_e32     v20, v31
)ASM";
        for (int g = 0; g < 4; ++g) {
            for (int m = 0; m < 8; ++m) {
                std::snprintf(buf, sizeof(buf),
                    "  global_load_b32   v%d, v20, s[64:65] offset:%d\n",
                    32 + g * 8 + m, m * 512);
                s += buf;
            }
            if (g < 3) {
                s += "  v_add_nc_u32_e32  v20, s61, v20\n";
            }
        }
        s += R"ASM(.Lkdar_tree_ok:
  ; Load q[tid], k[tid], v[row], scalar g, scalar beta
  global_load_b32   v4,  v28, s[10:11]
  global_load_b32   v5,  v28, s[12:13]
  global_load_b32   v12, v29, s[14:15]
  s_load_b32        s60, s[16:17], 0x0    ; g
  s_load_b32        s61, s[18:19], 0x0    ; beta
  s_waitcnt vmcnt(0) lgkmcnt(0)

  ; Reduce qq and kk across 128 threads (4 waves)
  v_mul_f32_e32  v13, v4, v4
  v_mul_f32_e32  v14, v5, v5

  ds_swizzle_b32 v15, v13 offset:0x401f
  ds_swizzle_b32 v16, v14 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v13, v13, v15
  v_add_f32_e32  v14, v14, v16
  ds_swizzle_b32 v15, v13 offset:0x201f
  ds_swizzle_b32 v16, v14 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v13, v13, v15
  v_add_f32_e32  v14, v14, v16
  ds_swizzle_b32 v15, v13 offset:0x101f
  ds_swizzle_b32 v16, v14 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v13, v13, v15
  v_add_f32_e32  v14, v14, v16
  ds_swizzle_b32 v15, v13 offset:0x081f
  ds_swizzle_b32 v16, v14 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v13, v13, v15
  v_add_f32_e32  v14, v14, v16
  ds_swizzle_b32 v15, v13 offset:0x041f
  ds_swizzle_b32 v16, v14 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v13, v13, v15
  v_add_f32_e32  v14, v14, v16

  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s64, vcc_lo
  s_cbranch_execz .Lkdar_norm_sk
  v_lshlrev_b32_e32 v20, 2, v2
  v_add_nc_u32_e32  v20, 1024, v20
  ds_store_b32      v20, v13
  ds_store_b32      v20, v14 offset:16
  s_waitcnt lgkmcnt(0)
.Lkdar_norm_sk:
  s_mov_b32 exec_lo, s64
  s_barrier

  v_mov_b32_e32 v20, 1024
  ds_load_b128  v[16:19], v20
  ds_load_b128  v[8:11],  v20 offset:16
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v16, v16, v17
  v_add_f32_e32 v18, v18, v19
  v_add_f32_e32 v13, v16, v18             ; qq
  v_add_f32_e32 v8,  v8,  v9
  v_add_f32_e32 v10, v10, v11
  v_add_f32_e32 v14, v8,  v10             ; kk

  s_and_b32    s62, s30, 1
  s_cmp_eq_u32 s62, 0
  s_cbranch_scc1 .Lkdar_noclamp
  v_sqrt_f32_e32 v13, v13
  v_max_f32_e32  v13, s31, v13
  v_sqrt_f32_e32 v14, v14
  v_max_f32_e32  v14, s31, v14
  s_branch .Lkdar_den_ok
.Lkdar_noclamp:
  v_add_f32_e32  v13, s31, v13
  v_sqrt_f32_e32 v13, v13
  v_add_f32_e32  v14, s31, v14
  v_sqrt_f32_e32 v14, v14
.Lkdar_den_ok:
  v_rcp_f32_e32  v13, v13
  v_mul_f32_e32  v13, s32, v13            ; qs = scale / q_den
  v_rcp_f32_e32  v14, v14                 ; ks = 1 / k_den

  v_mul_f32_e32  v4,  v4,  v13
  v_mul_f32_e32  v5,  v5,  v14
  ds_store_b32   v28, v5                  ; sh_kn[tid]
  ds_store_b32   v28, v4 offset:512       ; sh_qn[tid]

  ; eg = exp(g) -> v14, bt = sigmoid(beta) -> v15 (overlapped with LDS stores)
  v_mov_b32_e32  v14, s60
  v_mul_f32_e32  v14, 0x3fb8aa3b, v14
  v_exp_f32_e32  v14, v14
  v_mov_b32_e32  v15, s61
  v_mul_f32_e32  v15, 0xbfb8aa3b, v15
  v_exp_f32_e32  v15, v15
  v_add_f32_e32  v15, 0x3f800000, v15
  v_rcp_f32_e32  v15, v15
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Pass 1: dot_part = sum_{j=0..31} S[j] * sh_kn[c0 + j] -> v16 (double-buffered LDS)
  v_mov_b32_e32  v16, 0
  ds_load_b128   v[4:7], v30 offset:0
)ASM";
        for (int c = 0; c < 8; ++c) {
            const int cur_b = (c & 1) ? 8 : 4;
            const int nxt_b = (c & 1) ? 4 : 8;
            if (c < 7) {
                std::snprintf(buf, sizeof(buf),
                    "  ds_load_b128   v[%d:%d], v30 offset:%d\n"
                    "  s_waitcnt lgkmcnt(1)\n",
                    nxt_b, nxt_b + 3, (c + 1) * 16);
                s += buf;
            } else {
                s += "  s_waitcnt lgkmcnt(0)\n";
            }
            for (int m = 0; m < 4; ++m) {
                std::snprintf(buf, sizeof(buf),
                    "  v_fmac_f32_e32 v16, v%d, v%d\n",
                    32 + c * 4 + m, cur_b + m);
                s += buf;
            }
        }
        s += R"ASM(
  ; Combine 4 column tiles via sh_red[ty][tx], compute coef = bt * (v[row] - eg * sum)
  v_lshlrev_b32_e32 v20, 2,  v1
  v_add_nc_u32_e32  v21, 1024, v20        ; sh_red[0][tx]
  v_add_nc_u32_e32  v20, v21,  v30        ; sh_red[ty][tx]
  ds_store_b32      v20, v16
  s_waitcnt lgkmcnt(0)
  s_barrier

  ds_load_b32       v16, v21 offset:0
  ds_load_b32       v17, v21 offset:128
  ds_load_b32       v18, v21 offset:256
  ds_load_b32       v19, v21 offset:384
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32     v16, v16, v17
  v_add_f32_e32     v18, v18, v19
  v_add_f32_e32     v16, v16, v18
  v_mul_f32_e32     v16, v16, v14         ; kstate = eg * sum(S * kn)
  v_sub_f32_e32     v16, v12, v16
  v_mul_f32_e32     v16, v15, v16         ; coef = bt * (v - kstate)

  ; Pass 2: S[j] = S[j]*eg + coef*kn[j]; acc += S[j]*qn[j] (double-buffered LDS)
  v_mov_b32_e32  v18, 0
  ds_load_b128   v[4:7],  v30 offset:0
  ds_load_b128   v[8:11], v30 offset:512
)ASM";
        for (int c = 0; c < 8; ++c) {
            const int kn_b  = (c & 1) ? 20 : 4;
            const int qn_b  = (c & 1) ? 24 : 8;
            const int nkn_b = (c & 1) ? 4  : 20;
            const int nqn_b = (c & 1) ? 8  : 24;
            if (c < 7) {
                std::snprintf(buf, sizeof(buf),
                    "  ds_load_b128   v[%d:%d], v30 offset:%d\n"
                    "  ds_load_b128   v[%d:%d], v30 offset:%d\n"
                    "  s_waitcnt lgkmcnt(2)\n",
                    nkn_b, nkn_b + 3, (c + 1) * 16,
                    nqn_b, nqn_b + 3, 512 + (c + 1) * 16);
                s += buf;
            } else {
                s += "  s_waitcnt lgkmcnt(0)\n";
            }
            for (int m = 0; m < 4; ++m) {
                const int sr = 32 + c * 4 + m;
                std::snprintf(buf, sizeof(buf),
                    "  v_mul_f32_e32  v%d, v%d, v14\n"
                    "  v_fmac_f32_e32 v%d, v16, v%d\n"
                    "  v_fmac_f32_e32 v18, v%d, v%d\n",
                    sr, sr, sr, kn_b + m, sr, qn_b + m);
                s += buf;
            }
        }
        s += R"ASM(
  ; Ensure Pass 1 sh_red reads completed before overwriting sh_red
  s_barrier
  v_lshlrev_b32_e32 v20, 2,  v1
  v_add_nc_u32_e32  v21, 1024, v20
  v_add_nc_u32_e32  v20, v21,  v30
  ds_store_b32      v20, v18
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v2
  s_and_saveexec_b32 s64, vcc_lo
  s_cbranch_execz .Lkdar_ost_sk
  ds_load_b32       v16, v21 offset:0
  ds_load_b32       v17, v21 offset:128
  ds_load_b32       v18, v21 offset:256
  ds_load_b32       v19, v21 offset:384
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32     v16, v16, v17
  v_add_f32_e32     v18, v18, v19
  v_add_f32_e32     v18, v16, v18
  global_store_b32  v29, v18, s[56:57]
.Lkdar_ost_sk:
  s_mov_b32 exec_lo, s64

  ; If all_states ((flags & 2) == 0), store post-step S[row, c0 + 0..31] to so and advance so by H * 65536
  ; If t+1 == T and s_final_va != 0, write final state directly to s_final_va!
  s_and_b32    s60, s30, 2
  s_cmp_eq_u32 s60, 0
  s_cbranch_scc0 .Lkdar_no_all_s
  s_add_u32    s60, s59, 1
  s_cmp_eq_u32 s60, s28
  s_cbranch_scc0 .Lkdar_use_snap
  s_or_b32     s60, s66, s67
  s_cmp_eq_u32 s60, 0
  s_cbranch_scc1 .Lkdar_use_snap
  s_mov_b32    s54, s66
  s_mov_b32    s55, s67
.Lkdar_use_snap:
  s_mov_b32         s61, 4096
  v_mov_b32_e32     v20, v31
)ASM";
        for (int g = 0; g < 4; ++g) {
            for (int m = 0; m < 8; ++m) {
                std::snprintf(buf, sizeof(buf),
                    "  global_store_b32 v20, v%d, s[54:55] offset:%d\n",
                    32 + g * 8 + m, m * 512);
                s += buf;
            }
            if (g < 3) {
                s += "  v_add_nc_u32_e32  v20, s61, v20\n";
            }
        }
        s += R"ASM(
  s_lshl_b32   s60, s26, 16
  s_lshr_b32   s61, s26, 16
  s_add_u32    s54, s54, s60
  s_addc_u32   s55, s55, s61
.Lkdar_no_all_s:

  ; Advance q, k, v, gk, beta, oo for t+1
  s_add_u32  s10, s10, s37
  s_addc_u32 s11, s11, 0
  s_add_u32  s12, s12, s40
  s_addc_u32 s13, s13, 0
  s_add_u32  s14, s14, s43
  s_addc_u32 s15, s15, 0
  s_add_u32  s16, s16, s46
  s_addc_u32 s17, s17, 0
  s_add_u32  s18, s18, s49
  s_addc_u32 s19, s19, 0
  s_add_u32  s56, s56, s58
  s_addc_u32 s57, s57, 0
  s_add_u32  s59, s59, 1
  s_cmp_lt_u32 s59, s28
  s_cbranch_scc0 .Lkdar_store_s
  s_barrier
  s_branch .Lkdar_tloop

.Lkdar_store_s:
  ; When all_states ((flags & 2) == 0), every step including t=T-1 was already stored above.
  s_and_b32    s60, s30, 2
  s_cmp_eq_u32 s60, 0
  s_cbranch_scc1 .Lkdar_done
  ; Store final S[row, c0 + 0..31] to so (100% 128B coalesced!)
  s_mov_b32         s61, 4096
  v_mov_b32_e32     v20, v31
)ASM";
        for (int g = 0; g < 4; ++g) {
            for (int m = 0; m < 8; ++m) {
                std::snprintf(buf, sizeof(buf),
                    "  global_store_b32 v20, v%d, s[54:55] offset:%d\n",
                    32 + g * 8 + m, m * 512);
                s += buf;
            }
            if (g < 3) {
                s += "  v_add_nc_u32_e32  v20, s61, v20\n";
            }
        }
        s += R"ASM(
.Lkdar_done:
  s_waitcnt vmcnt(0)
  s_endpgm
.end_kernel
)ASM";
    }

    // kda_step_reg128_f16s: register-resident F16-state GDN/KDA kernel for S_v=S_k=128,
    //   scalar_g (flags & 4), !gated (supports both last_state_only and all-states
    //   via s_out_va and optional s_final_va; F16 state = 32768 bytes/head).
    //   grid = { 4, H, B }, wg = { 128, 1, 1 } (4 wave32s), lds = 1536
    //   Each lane holds 32 state floats in v[32..63] (32 contiguous rows x 32 cols/wave)
    //   across all T tokens (zero DRAM state traffic inside the t-loop).
    // =========================================================================
    {
        s += R"ASM(
.kernel kda_step_reg128_f16s
  .workgroup_id x y z
  .vgprs 64
  .sgprs 72
  .lds 1536
  .kernarg_size 184
  .max_workgroup_size 128
  .arg by_value 0 184

  s_load_b128 s[8:11],  s[0:1], 0x0       ; s_va, q_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; k_va, v_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; gk_va, beta_va
  s_load_b64  s[20:21], s[0:1], 0x40      ; dst_va (o_out)
  s_load_b128 s[24:27], s[0:1], 0x48      ; S_v(128), S_k(128), H, H_k
  s_load_b128 s[28:31], s[0:1], 0x58      ; T, s_type(0), flags, eps
  s_load_b64  s[32:33], s[0:1], 0x68      ; scale, lower_bound
  s_load_b128 s[36:39], s[0:1], 0x70      ; q_nb1, q_nb2, q_nb3, k_nb1
  s_load_b128 s[40:43], s[0:1], 0x80      ; k_nb2, k_nb3, v_nb1, v_nb2
  s_load_b128 s[44:47], s[0:1], 0x90      ; v_nb3, gk_nb1, gk_nb2, gk_nb3
  s_load_b128 s[48:51], s[0:1], 0xa0      ; beta_nb0, beta_nb2, beta_nb3, o_total_elems
  s_load_b64  s[22:23], s[0:1], 0xb0      ; s_out_va
  s_load_b64  s[66:67], s[0:1], 0x30      ; s_final_va (reuses dtp_va when !gated)
  s_waitcnt lgkmcnt(0)

  ; s2 = blk (0..3), s3 = h, s4 = b. hk = h % H_k -> s52
  s_mov_b32 s52, s3
.Lkdar16_hkmod:
  s_cmp_ge_u32 s52, s27
  s_cbranch_scc0 .Lkdar16_hkdone
  s_sub_u32 s52, s52, s27
  s_branch .Lkdar16_hkmod
.Lkdar16_hkdone:

  ; s_out_base = (s_out_va != 0) ? s_out_va : (dst_va + o_total_elems * 4) -> s[54:55]
  s_or_b32     s60, s22, s23
  s_cmp_eq_u32 s60, 0
  s_cbranch_scc0 .Lkdar16_use_sout
  s_lshl_b32   s60, s51, 2
  s_lshr_b32   s61, s51, 30
  s_add_u32    s54, s20, s60
  s_addc_u32   s55, s21, s61
  s_branch .Lkdar16_sout_ok
.Lkdar16_use_sout:
  s_mov_b32    s54, s22
  s_mov_b32    s55, s23
.Lkdar16_sout_ok:

  ; hb = b*H + h -> s53; state_bytes = 128*128*4 = 65536 = (1 << 16)
  s_mul_i32    s53, s4,  s26
  s_add_u32    s53, s53, s3
  s_lshl_b32   s60, s53, 15
  s_lshr_b32   s61, s53, 17
  s_add_u32    s8,  s8,  s60              ; sp_cur = s_va + hb * 65536
  s_addc_u32   s9,  s9,  s61
  ; If s_final_va != 0, advance s_final_va += hb * 65536
  s_or_b32     s62, s66, s67
  s_cmp_eq_u32 s62, 0
  s_cbranch_scc1 .Lkdar16_sfin_ok
  s_add_u32    s66, s66, s60
  s_addc_u32   s67, s67, s61
.Lkdar16_sfin_ok:
  ; so = s_out_base + ((flags & 2) ? hb : (b*T*H + h)) * 65536
  s_and_b32    s62, s30, 2
  s_cmp_eq_u32 s62, 0
  s_cbranch_scc0 .Lkdar16_so_last
  s_mul_i32    s62, s4,  s28              ; b * T
  s_mul_i32    s62, s62, s26              ; b * T * H
  s_add_u32    s62, s62, s3               ; b*T*H + h
  s_lshl_b32   s60, s62, 15
  s_lshr_b32   s61, s62, 17
.Lkdar16_so_last:
  s_add_u32    s54, s54, s60              ; so = s_out_base + idx * 65536
  s_addc_u32   s55, s55, s61

  ; Advance q, k, v, gk, beta by (h/hk, b)
  s_mul_i32    s60, s52, s36
  s_mul_hi_u32 s61, s52, s36
  s_add_u32    s10, s10, s60
  s_addc_u32   s11, s11, s61
  s_mul_i32    s60, s4,  s38
  s_mul_hi_u32 s61, s4,  s38
  s_add_u32    s10, s10, s60
  s_addc_u32   s11, s11, s61

  s_mul_i32    s60, s52, s39
  s_mul_hi_u32 s61, s52, s39
  s_add_u32    s12, s12, s60
  s_addc_u32   s13, s13, s61
  s_mul_i32    s60, s4,  s41
  s_mul_hi_u32 s61, s4,  s41
  s_add_u32    s12, s12, s60
  s_addc_u32   s13, s13, s61

  s_mul_i32    s60, s3,  s42
  s_mul_hi_u32 s61, s3,  s42
  s_add_u32    s14, s14, s60
  s_addc_u32   s15, s15, s61
  s_mul_i32    s60, s4,  s44
  s_mul_hi_u32 s61, s4,  s44
  s_add_u32    s14, s14, s60
  s_addc_u32   s15, s15, s61

  s_mul_i32    s60, s3,  s45
  s_mul_hi_u32 s61, s3,  s45
  s_add_u32    s16, s16, s60
  s_addc_u32   s17, s17, s61
  s_mul_i32    s60, s4,  s47
  s_mul_hi_u32 s61, s4,  s47
  s_add_u32    s16, s16, s60
  s_addc_u32   s17, s17, s61

  s_mul_i32    s60, s3,  s48
  s_mul_hi_u32 s61, s3,  s48
  s_add_u32    s18, s18, s60
  s_addc_u32   s19, s19, s61
  s_mul_i32    s60, s4,  s50
  s_mul_hi_u32 s61, s4,  s50
  s_add_u32    s18, s18, s60
  s_addc_u32   s19, s19, s61

  ; Initial oo = dst_va + (b*T*H + h) * 512 -> s[56:57]; oo_step_t = H * 512 -> s58
  s_mul_i32    s60, s4,  s28              ; b * T
  s_mul_i32    s60, s60, s26              ; b * T * H
  s_add_u32    s60, s60, s3               ; b*T*H + h
  s_lshl_b32   s61, s60, 9
  s_lshr_b32   s62, s60, 23
  s_add_u32    s56, s20, s61
  s_addc_u32   s57, s21, s62
  s_lshl_b32   s58, s26, 9                ; H * 512

  ; 4 waves x 32 contiguous rows (128B full cache-line coalesced) x 32 cols/wave!
  v_and_b32_e32     v1,  31, v0           ; tx = lane (0..31)
  v_lshrrev_b32_e32 v2,  5,  v0           ; ty = wave_id (0..3)
  s_lshl_b32        s60, s2, 5            ; blk * 32
  v_add_nc_u32_e32  v3,  s60, v1          ; row = blk * 32 + tx
  v_lshlrev_b32_e32 v28, 2,  v0           ; tid * 4 (q/k & sh_kn/sh_qn off)
  v_lshlrev_b32_e32 v29, 2,  v3           ; row * 4 (v & oo byte off)
  v_lshlrev_b32_e32 v30, 7,  v2           ; ty * 128 (c0 * 4 in sh_kn / sh_qn)
  v_lshlrev_b32_e32 v31, 13, v2           ; ty * 8192 (32 cols * 256 B)
  v_lshlrev_b32_e32 v20, 1,  v3           ; row * 2
  v_add_nc_u32_e32  v31, v31, v20         ; initial S byte off = row*2 + ty*8192

  ; Issue initial S[row, c0 + 0..31] loads into v32..v63 (overlapped with t=0 q/k/v loads!)
  s_mov_b32         s61, 2048
  v_mov_b32_e32     v20, v31
)ASM";
        char buf[256];
        for (int g = 0; g < 4; ++g) {
            for (int m = 0; m < 8; ++m) {
                std::snprintf(buf, sizeof(buf),
                    "  global_load_u16   v%d, v20, s[8:9] offset:%d\n",
                    32 + g * 8 + m, m * 256);
                s += buf;
            }
            if (g < 3) {
                s += "  v_add_nc_u32_e32  v20, s61, v20\n";
            }
        }
        s += R"ASM(
  s_mov_b32 s59, 0                        ; t = 0
.Lkdar16_tloop:
  s_cmp_lt_u32 s59, s28
  s_cbranch_scc0 .Lkdar16_store_s

  ; Load q[tid], k[tid], v[row], scalar g, scalar beta
  global_load_b32   v4,  v28, s[10:11]
  global_load_b32   v5,  v28, s[12:13]
  global_load_b32   v12, v29, s[14:15]
  s_load_b32        s60, s[16:17], 0x0    ; g
  s_load_b32        s61, s[18:19], 0x0    ; beta
  s_waitcnt vmcnt(0) lgkmcnt(0)
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc0 .Lkdar16_scvt_done
  v_cvt_f32_f16_e32 v32, v32
  v_cvt_f32_f16_e32 v33, v33
  v_cvt_f32_f16_e32 v34, v34
  v_cvt_f32_f16_e32 v35, v35
  v_cvt_f32_f16_e32 v36, v36
  v_cvt_f32_f16_e32 v37, v37
  v_cvt_f32_f16_e32 v38, v38
  v_cvt_f32_f16_e32 v39, v39
  v_cvt_f32_f16_e32 v40, v40
  v_cvt_f32_f16_e32 v41, v41
  v_cvt_f32_f16_e32 v42, v42
  v_cvt_f32_f16_e32 v43, v43
  v_cvt_f32_f16_e32 v44, v44
  v_cvt_f32_f16_e32 v45, v45
  v_cvt_f32_f16_e32 v46, v46
  v_cvt_f32_f16_e32 v47, v47
  v_cvt_f32_f16_e32 v48, v48
  v_cvt_f32_f16_e32 v49, v49
  v_cvt_f32_f16_e32 v50, v50
  v_cvt_f32_f16_e32 v51, v51
  v_cvt_f32_f16_e32 v52, v52
  v_cvt_f32_f16_e32 v53, v53
  v_cvt_f32_f16_e32 v54, v54
  v_cvt_f32_f16_e32 v55, v55
  v_cvt_f32_f16_e32 v56, v56
  v_cvt_f32_f16_e32 v57, v57
  v_cvt_f32_f16_e32 v58, v58
  v_cvt_f32_f16_e32 v59, v59
  v_cvt_f32_f16_e32 v60, v60
  v_cvt_f32_f16_e32 v61, v61
  v_cvt_f32_f16_e32 v62, v62
  v_cvt_f32_f16_e32 v63, v63
.Lkdar16_scvt_done:

  ; Reduce qq and kk across 128 threads (4 waves)
  v_mul_f32_e32  v13, v4, v4
  v_mul_f32_e32  v14, v5, v5

  ds_swizzle_b32 v15, v13 offset:0x401f
  ds_swizzle_b32 v16, v14 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v13, v13, v15
  v_add_f32_e32  v14, v14, v16
  ds_swizzle_b32 v15, v13 offset:0x201f
  ds_swizzle_b32 v16, v14 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v13, v13, v15
  v_add_f32_e32  v14, v14, v16
  ds_swizzle_b32 v15, v13 offset:0x101f
  ds_swizzle_b32 v16, v14 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v13, v13, v15
  v_add_f32_e32  v14, v14, v16
  ds_swizzle_b32 v15, v13 offset:0x081f
  ds_swizzle_b32 v16, v14 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v13, v13, v15
  v_add_f32_e32  v14, v14, v16
  ds_swizzle_b32 v15, v13 offset:0x041f
  ds_swizzle_b32 v16, v14 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v13, v13, v15
  v_add_f32_e32  v14, v14, v16

  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s64, vcc_lo
  s_cbranch_execz .Lkdar16_norm_sk
  v_lshlrev_b32_e32 v20, 2, v2
  v_add_nc_u32_e32  v20, 1024, v20
  ds_store_b32      v20, v13
  ds_store_b32      v20, v14 offset:16
  s_waitcnt lgkmcnt(0)
.Lkdar16_norm_sk:
  s_mov_b32 exec_lo, s64
  s_barrier

  v_mov_b32_e32 v20, 1024
  ds_load_b128  v[16:19], v20
  ds_load_b128  v[8:11],  v20 offset:16
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v16, v16, v17
  v_add_f32_e32 v18, v18, v19
  v_add_f32_e32 v13, v16, v18             ; qq
  v_add_f32_e32 v8,  v8,  v9
  v_add_f32_e32 v10, v10, v11
  v_add_f32_e32 v14, v8,  v10             ; kk

  s_and_b32    s62, s30, 1
  s_cmp_eq_u32 s62, 0
  s_cbranch_scc1 .Lkdar16_noclamp
  v_sqrt_f32_e32 v13, v13
  v_max_f32_e32  v13, s31, v13
  v_sqrt_f32_e32 v14, v14
  v_max_f32_e32  v14, s31, v14
  s_branch .Lkdar16_den_ok
.Lkdar16_noclamp:
  v_add_f32_e32  v13, s31, v13
  v_sqrt_f32_e32 v13, v13
  v_add_f32_e32  v14, s31, v14
  v_sqrt_f32_e32 v14, v14
.Lkdar16_den_ok:
  v_rcp_f32_e32  v13, v13
  v_mul_f32_e32  v13, s32, v13            ; qs = scale / q_den
  v_rcp_f32_e32  v14, v14                 ; ks = 1 / k_den

  v_mul_f32_e32  v4,  v4,  v13
  v_mul_f32_e32  v5,  v5,  v14
  ds_store_b32   v28, v5                  ; sh_kn[tid]
  ds_store_b32   v28, v4 offset:512       ; sh_qn[tid]

  ; eg = exp(g) -> v14, bt = sigmoid(beta) -> v15 (overlapped with LDS stores)
  v_mov_b32_e32  v14, s60
  v_mul_f32_e32  v14, 0x3fb8aa3b, v14
  v_exp_f32_e32  v14, v14
  v_mov_b32_e32  v15, s61
  v_mul_f32_e32  v15, 0xbfb8aa3b, v15
  v_exp_f32_e32  v15, v15
  v_add_f32_e32  v15, 0x3f800000, v15
  v_rcp_f32_e32  v15, v15
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Pass 1: dot_part = sum_{j=0..31} S[j] * sh_kn[c0 + j] -> v16 (double-buffered LDS)
  v_mov_b32_e32  v16, 0
  ds_load_b128   v[4:7], v30 offset:0
)ASM";
        for (int c = 0; c < 8; ++c) {
            const int cur_b = (c & 1) ? 8 : 4;
            const int nxt_b = (c & 1) ? 4 : 8;
            if (c < 7) {
                std::snprintf(buf, sizeof(buf),
                    "  ds_load_b128   v[%d:%d], v30 offset:%d\n"
                    "  s_waitcnt lgkmcnt(1)\n",
                    nxt_b, nxt_b + 3, (c + 1) * 16);
                s += buf;
            } else {
                s += "  s_waitcnt lgkmcnt(0)\n";
            }
            for (int m = 0; m < 4; ++m) {
                std::snprintf(buf, sizeof(buf),
                    "  v_fmac_f32_e32 v16, v%d, v%d\n",
                    32 + c * 4 + m, cur_b + m);
                s += buf;
            }
        }
        s += R"ASM(
  ; Combine 4 column tiles via sh_red[ty][tx], compute coef = bt * (v[row] - eg * sum)
  v_lshlrev_b32_e32 v20, 2,  v1
  v_add_nc_u32_e32  v21, 1024, v20        ; sh_red[0][tx]
  v_add_nc_u32_e32  v20, v21,  v30        ; sh_red[ty][tx]
  ds_store_b32      v20, v16
  s_waitcnt lgkmcnt(0)
  s_barrier

  ds_load_b32       v16, v21 offset:0
  ds_load_b32       v17, v21 offset:128
  ds_load_b32       v18, v21 offset:256
  ds_load_b32       v19, v21 offset:384
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32     v16, v16, v17
  v_add_f32_e32     v18, v18, v19
  v_add_f32_e32     v16, v16, v18
  v_mul_f32_e32     v16, v16, v14         ; kstate = eg * sum(S * kn)
  v_sub_f32_e32     v16, v12, v16
  v_mul_f32_e32     v16, v15, v16         ; coef = bt * (v - kstate)

  ; Pass 2: S[j] = S[j]*eg + coef*kn[j]; acc += S[j]*qn[j] (double-buffered LDS)
  v_mov_b32_e32  v18, 0
  ds_load_b128   v[4:7],  v30 offset:0
  ds_load_b128   v[8:11], v30 offset:512
)ASM";
        for (int c = 0; c < 8; ++c) {
            const int kn_b  = (c & 1) ? 20 : 4;
            const int qn_b  = (c & 1) ? 24 : 8;
            const int nkn_b = (c & 1) ? 4  : 20;
            const int nqn_b = (c & 1) ? 8  : 24;
            if (c < 7) {
                std::snprintf(buf, sizeof(buf),
                    "  ds_load_b128   v[%d:%d], v30 offset:%d\n"
                    "  ds_load_b128   v[%d:%d], v30 offset:%d\n"
                    "  s_waitcnt lgkmcnt(2)\n",
                    nkn_b, nkn_b + 3, (c + 1) * 16,
                    nqn_b, nqn_b + 3, 512 + (c + 1) * 16);
                s += buf;
            } else {
                s += "  s_waitcnt lgkmcnt(0)\n";
            }
            for (int m = 0; m < 4; ++m) {
                const int sr = 32 + c * 4 + m;
                std::snprintf(buf, sizeof(buf),
                    "  v_mul_f32_e32  v%d, v%d, v14\n"
                    "  v_fmac_f32_e32 v%d, v16, v%d\n"
                    "  v_fmac_f32_e32 v18, v%d, v%d\n",
                    sr, sr, sr, kn_b + m, sr, qn_b + m);
                s += buf;
            }
        }
        s += R"ASM(
  ; Ensure Pass 1 sh_red reads completed before overwriting sh_red
  s_barrier
  v_lshlrev_b32_e32 v20, 2,  v1
  v_add_nc_u32_e32  v21, 1024, v20
  v_add_nc_u32_e32  v20, v21,  v30
  ds_store_b32      v20, v18
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v2
  s_and_saveexec_b32 s64, vcc_lo
  s_cbranch_execz .Lkdar16_ost_sk
  ds_load_b32       v16, v21 offset:0
  ds_load_b32       v17, v21 offset:128
  ds_load_b32       v18, v21 offset:256
  ds_load_b32       v19, v21 offset:384
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32     v16, v16, v17
  v_add_f32_e32     v18, v18, v19
  v_add_f32_e32     v18, v16, v18
  global_store_b32  v29, v18, s[56:57]
.Lkdar16_ost_sk:
  s_mov_b32 exec_lo, s64

  ; If all_states ((flags & 2) == 0), store post-step S[row, c0 + 0..31] to so and advance so by H * 65536
  ; If t+1 == T and s_final_va != 0, write final state directly to s_final_va!
  s_and_b32    s60, s30, 2
  s_cmp_eq_u32 s60, 0
  s_cbranch_scc0 .Lkdar16_no_all_s
  s_add_u32    s60, s59, 1
  s_cmp_eq_u32 s60, s28
  s_cbranch_scc0 .Lkdar16_use_snap
  s_or_b32     s60, s66, s67
  s_cmp_eq_u32 s60, 0
  s_cbranch_scc1 .Lkdar16_use_snap
  s_mov_b32    s54, s66
  s_mov_b32    s55, s67
.Lkdar16_use_snap:
  s_mov_b32         s61, 2048
  v_mov_b32_e32     v20, v31
)ASM";
        for (int g = 0; g < 4; ++g) {
            for (int m = 0; m < 8; ++m) {
                std::snprintf(buf, sizeof(buf),
                    "  v_cvt_f16_f32_e32 v%d, v%d\n  global_store_b16 v20, v%d, s[54:55] offset:%d\n",
                    16 + (m & 3), 32 + g * 8 + m, 16 + (m & 3), m * 256);
                s += buf;
            }
            if (g < 3) {
                s += "  v_add_nc_u32_e32  v20, s61, v20\n";
            }
        }
        s += R"ASM(
  s_lshl_b32   s60, s26, 15
  s_lshr_b32   s61, s26, 17
  s_add_u32    s54, s54, s60
  s_addc_u32   s55, s55, s61
.Lkdar16_no_all_s:

  ; Advance q, k, v, gk, beta, oo for t+1
  s_add_u32  s10, s10, s37
  s_addc_u32 s11, s11, 0
  s_add_u32  s12, s12, s40
  s_addc_u32 s13, s13, 0
  s_add_u32  s14, s14, s43
  s_addc_u32 s15, s15, 0
  s_add_u32  s16, s16, s46
  s_addc_u32 s17, s17, 0
  s_add_u32  s18, s18, s49
  s_addc_u32 s19, s19, 0
  s_add_u32  s56, s56, s58
  s_addc_u32 s57, s57, 0
  s_add_u32  s59, s59, 1
  s_cmp_lt_u32 s59, s28
  s_cbranch_scc0 .Lkdar16_store_s
  s_barrier
  s_branch .Lkdar16_tloop

.Lkdar16_store_s:
  ; When all_states ((flags & 2) == 0), every step including t=T-1 was already stored above.
  s_and_b32    s60, s30, 2
  s_cmp_eq_u32 s60, 0
  s_cbranch_scc1 .Lkdar16_done
  ; Store final S[row, c0 + 0..31] to so (100% 128B coalesced!)
  s_mov_b32         s61, 2048
  v_mov_b32_e32     v20, v31
)ASM";
        for (int g = 0; g < 4; ++g) {
            for (int m = 0; m < 8; ++m) {
                std::snprintf(buf, sizeof(buf),
                    "  v_cvt_f16_f32_e32 v%d, v%d\n  global_store_b16 v20, v%d, s[54:55] offset:%d\n",
                    16 + (m & 3), 32 + g * 8 + m, 16 + (m & 3), m * 256);
                s += buf;
            }
            if (g < 3) {
                s += "  v_add_nc_u32_e32  v20, s61, v20\n";
            }
        }
        s += R"ASM(
.Lkdar16_done:
  s_waitcnt vmcnt(0)
  s_endpgm
.end_kernel
)ASM";
    }

    // =========================================================================
    // flash_attn_ext_f32: grid = { N_Q, H_Q, B }, wg = { 64, 1, 1 }, lds = 4608
    //   s2 = tq (0..N_Q-1), s3 = h (0..H_Q-1), s4 = b (0..B-1)
    //   LDS layout:
    //     0..2303:    sh_q[576] (F32)
    //     2304..4351: sh_o[512] (F32)
    //     4352..4359: sh_red[2] (2 wave32 dot partials)
    // =========================================================================
    s += R"ASM(
.kernel flash_attn_ext_f32
  .workgroup_id x y z
  .vgprs 24
  .sgprs 72
  .lds 4608
  .kernarg_size 216
  .max_workgroup_size 64
  .arg by_value 0 216

  s_load_b128 s[8:11],  s[0:1], 0x0       ; q_va, k_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; v_va, mask_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; sinks_va, dst_va
  s_load_b128 s[20:23], s[0:1], 0x30      ; DK, DV, N_Q, N_KV
  s_load_b128 s[24:27], s[0:1], 0x40      ; H_Q, gqa_ratio, flags, scale
  s_load_b128 s[28:31], s[0:1], 0x50      ; softcap, inv_softcap, m0, m1
  s_load_b128 s[32:35], s[0:1], 0x60      ; n_head_log2, q_nb1, q_nb2, q_nb3
  s_load_b128 s[36:39], s[0:1], 0x70      ; k_nb1, k_nb2, k_nb3, v_nb1
  s_load_b128 s[40:43], s[0:1], 0x80      ; v_nb2, v_nb3, m_nb1, m_nb2
  s_load_b128 s[44:47], s[0:1], 0x90      ; m_nb3, m_ne2, m_ne3, dst_nb1
  s_load_b128 s[48:51], s[0:1], 0xa0      ; dst_nb2, dst_nb3, sinks_nb0, sinks_nb1
  s_load_b64  s[52:53], s[0:1], 0xb0      ; sinks_ne1, pad0
  s_waitcnt lgkmcnt(0)

  ; Compute h_kv = h / gqa_ratio -> s54 (small subtract loop, gqa_ratio >= 1)
  s_mov_b32 s54, 0
  s_mov_b32 s55, s3
.Lfa_hkv_div:
  s_cmp_ge_u32 s55, s25
  s_cbranch_scc0 .Lfa_hkv_done
  s_sub_u32 s55, s55, s25
  s_add_u32 s54, s54, 1
  s_branch .Lfa_hkv_div
.Lfa_hkv_done:

  ; q_ptr = q_va + tq*q_nb1 + h*q_nb2 + b*q_nb3 -> s[8:9]
  s_mul_i32    s56, s2, s33
  s_mul_hi_u32 s57, s2, s33
  s_add_u32    s8,  s8, s56
  s_addc_u32   s9,  s9, s57
  s_mul_i32    s56, s3, s34
  s_mul_hi_u32 s57, s3, s34
  s_add_u32    s8,  s8, s56
  s_addc_u32   s9,  s9, s57
  s_mul_i32    s56, s4, s35
  s_mul_hi_u32 s57, s4, s35
  s_add_u32    s8,  s8, s56
  s_addc_u32   s9,  s9, s57

  ; k_base = k_va + h_kv*k_nb2 + b*k_nb3 -> s[10:11]
  s_mul_i32    s56, s54, s37
  s_mul_hi_u32 s57, s54, s37
  s_add_u32    s10, s10, s56
  s_addc_u32   s11, s11, s57
  s_mul_i32    s56, s4,  s38
  s_mul_hi_u32 s57, s4,  s38
  s_add_u32    s10, s10, s56
  s_addc_u32   s11, s11, s57

  ; v_base = v_va + h_kv*v_nb2 + b*v_nb3 -> s[12:13]
  s_mul_i32    s56, s54, s40
  s_mul_hi_u32 s57, s54, s40
  s_add_u32    s12, s12, s56
  s_addc_u32   s13, s13, s57
  s_mul_i32    s56, s4,  s41
  s_mul_hi_u32 s57, s4,  s41
  s_add_u32    s12, s12, s56
  s_addc_u32   s13, s13, s57

  ; dst_ptr = dst_va + h*dst_nb1 + tq*dst_nb2 + b*dst_nb3 -> s[18:19]
  s_mul_i32    s56, s3, s47
  s_mul_hi_u32 s57, s3, s47
  s_add_u32    s18, s18, s56
  s_addc_u32   s19, s19, s57
  s_mul_i32    s56, s2, s48
  s_mul_hi_u32 s57, s2, s48
  s_add_u32    s18, s18, s56
  s_addc_u32   s19, s19, s57
  s_mul_i32    s56, s4, s49
  s_mul_hi_u32 s57, s4, s49
  s_add_u32    s18, s18, s56
  s_addc_u32   s19, s19, s57

  ; mask_row = mask_va + tq*m_nb1 + (h % m_ne2)*m_nb2 + (b % m_ne3)*m_nb3 -> s[14:15]
  s_and_b32    s56, s26, 4                ; has_mask
  s_cmp_eq_u32 s56, 0
  s_cbranch_scc1 .Lfa_nomask_ptr
  s_mov_b32 s55, s3
.Lfa_m2mod:
  s_cmp_ge_u32 s55, s45
  s_cbranch_scc0 .Lfa_m2done
  s_sub_u32 s55, s55, s45
  s_branch .Lfa_m2mod
.Lfa_m2done:
  s_mov_b32 s58, s4
.Lfa_m3mod:
  s_cmp_ge_u32 s58, s46
  s_cbranch_scc0 .Lfa_m3done
  s_sub_u32 s58, s58, s46
  s_branch .Lfa_m3mod
.Lfa_m3done:
  s_mul_i32    s56, s2,  s42
  s_mul_hi_u32 s57, s2,  s42
  s_add_u32    s14, s14, s56
  s_addc_u32   s15, s15, s57
  s_mul_i32    s56, s55, s43
  s_mul_hi_u32 s57, s55, s43
  s_add_u32    s14, s14, s56
  s_addc_u32   s15, s15, s57
  s_mul_i32    s56, s58, s44
  s_mul_hi_u32 s57, s58, s44
  s_add_u32    s14, s14, s56
  s_addc_u32   s15, s15, s57
.Lfa_nomask_ptr:

  ; Compute ALiBi slope -> v20 (1.0f if !(flags & 32))
  v_mov_b32_e32 v20, 0x3f800000           ; slope = 1.0f
  s_and_b32    s56, s26, 32
  s_cmp_eq_u32 s56, 0
  s_cbranch_scc1 .Lfa_slope_ok
  ; slope = (h < n_head_log2) ? pow(m0, h+1) : pow(m1, 2*(h-n_head_log2)+1)
  s_cmp_lt_u32 s3, s32
  s_cbranch_scc0 .Lfa_alibi_hi
  s_add_u32         s55, s3, 1            ; exp = h + 1
  v_mov_b32_e32     v1,  s30              ; base = m0
  s_branch .Lfa_alibi_pow
.Lfa_alibi_hi:
  s_sub_u32         s55, s3, s32
  s_lshl_b32        s55, s55, 1
  s_add_u32         s55, s55, 1           ; exp = 2*(h - n_head_log2) + 1
  v_mov_b32_e32     v1,  s31              ; base = m1
.Lfa_alibi_pow:
  v_log_f32_e32     v1,  v1
  v_cvt_f32_u32_e32 v2,  s55
  v_mul_f32_e32     v1,  v1, v2
  v_exp_f32_e32     v20, v1
.Lfa_slope_ok:

  ; Load Q[0..DK-1] into sh_q[0..DK-1] (LDS 0..2303) and zero sh_o[0..DV-1] (LDS 2304..4351)
  v_mov_b32_e32 v1, v0
.Lfa_ldq:
  v_cmp_gt_u32_e32 vcc_lo, s20, v1
  s_and_saveexec_b32 s56, vcc_lo
  s_cbranch_execz .Lfa_ldq_done
  v_lshlrev_b32_e32 v2, 2, v1
  global_load_b32   v3, v2, s[8:9]
  s_waitcnt vmcnt(0)
  ds_store_b32      v2, v3
  s_mov_b32 exec_lo, s56
  v_add_nc_u32_e32  v1, 64, v1
  s_branch .Lfa_ldq
.Lfa_ldq_done:
  s_mov_b32 exec_lo, s56

  v_mov_b32_e32 v1, v0
  v_mov_b32_e32 v3, 0
.Lfa_zeroo:
  v_cmp_gt_u32_e32 vcc_lo, s21, v1
  s_and_saveexec_b32 s56, vcc_lo
  s_cbranch_execz .Lfa_zeroo_done
  v_lshlrev_b32_e32 v2, 2, v1
  ds_store_b32      v2, v3 offset:2304
  s_mov_b32 exec_lo, s56
  v_add_nc_u32_e32  v1, 64, v1
  s_branch .Lfa_zeroo
.Lfa_zeroo_done:
  s_mov_b32 exec_lo, s56
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Online softmax state (identical across all 64 lanes):
  ; v18 = M = -inf (0xff800000), v19 = S = 0.0f
  v_mov_b32_e32     v18, 0xff800000
  v_mov_b32_e32     v19, 0
  v_and_b32_e32     v21, 31, v0           ; lane
  v_lshrrev_b32_e32 v22, 5,  v0           ; wave (0 or 1)
  s_mov_b32         s60, 0                ; kv = 0 .. N_KV - 1

.Lfa_kvloop:
  s_cmp_lt_u32 s60, s23
  s_cbranch_scc0 .Lfa_after_kv

  ; Check mask[kv] first (uniform across WG): skip if == -inf
  v_mov_b32_e32 v17, 0                    ; mask_val = 0.0f
  s_and_b32     s56, s26, 4
  s_cmp_eq_u32  s56, 0
  s_cbranch_scc1 .Lfa_do_dot
  ; Load F16 mask[kv] via global_load_u16 (lane 0 or all lanes identically at off=kv*2)
  s_lshl_b32    s57, s60, 1
  v_mov_b32_e32 v2,  s57
  global_load_u16   v17, v2, s[14:15]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v17, v17
  v_mul_f32_e32     v17, v17, v20         ; slope * mask[kv]
  v_cmp_eq_u32_e32  vcc_lo, 0xff800000, v17 ; == -inf?
  s_cmp_lg_u32      vcc_lo, 0
  s_cbranch_scc1 .Lfa_kv_next

.Lfa_do_dot:
  ; Compute dot(sh_q, K[kv]) across DK using 64 threads
  v_mov_b32_e32 v4, 0                     ; partial dot
  v_mov_b32_e32 v1, v0                    ; d
  s_and_b32     s61, s26, 1               ; k_f16
.Lfa_dot_loop:
  v_cmp_gt_u32_e32 vcc_lo, s20, v1        ; d < DK
  s_and_saveexec_b32 s56, vcc_lo
  s_cbranch_execz .Lfa_dot_done
  v_lshlrev_b32_e32 v2, 2, v1
  ds_load_b32       v5, v2                ; sh_q[d]
  s_cmp_eq_u32 s61, 0
  s_cbranch_scc1 .Lfa_k_f32
  v_lshlrev_b32_e32 v3, 1, v1
  global_load_u16   v6, v3, s[10:11]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v6, v6
  s_branch .Lfa_k_mac
.Lfa_k_f32:
  global_load_b32   v6, v2, s[10:11]
  s_waitcnt vmcnt(0)
.Lfa_k_mac:
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32    v4, v5, v6
  s_mov_b32 exec_lo, s56
  v_add_nc_u32_e32  v1, 64, v1
  s_branch .Lfa_dot_loop
.Lfa_dot_done:
  s_mov_b32 exec_lo, s56

  ; Wave32 butterfly reduce v4 + 2-wave LDS combine at 4352
  ds_swizzle_b32 v5, v4 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v4, v4, v5
  ds_swizzle_b32 v5, v4 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v4, v4, v5
  ds_swizzle_b32 v5, v4 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v4, v4, v5
  ds_swizzle_b32 v5, v4 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v4, v4, v5
  ds_swizzle_b32 v5, v4 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v4, v4, v5

  v_cmp_eq_u32_e32 vcc_lo, 0, v21
  s_and_saveexec_b32 s56, vcc_lo
  s_cbranch_execz .Lfa_after_rs
  v_lshlrev_b32_e32 v2, 2, v22
  ds_store_b32 v2, v4 offset:4352
  s_waitcnt lgkmcnt(0)
.Lfa_after_rs:
  s_mov_b32 exec_lo, s56
  s_barrier

  v_mov_b32_e32 v2, 0
  ds_load_b64   v[4:5], v2 offset:4352
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v4, v4, v5                ; score = dot(Q, K[kv])
  v_mul_f32_e32 v4, s27, v4               ; score *= scale

  ; Optional logit_softcap (flags & 16): score = softcap * tanh(score / softcap)
  s_and_b32    s56, s26, 16
  s_cmp_eq_u32 s56, 0
  s_cbranch_scc1 .Lfa_no_softcap
  v_mul_f32_e32 v4, s29, v4               ; x = score * inv_softcap
  ; tanh(x) = (exp(2x) - 1) / (exp(2x) + 1) = 1 - 2 / (exp(2x) + 1); clamp x to [-10, 10]
  v_max_f32_e32 v4, 0xc1200000, v4
  v_min_f32_e32 v4, 0x41200000, v4
  v_mul_f32_e32 v5, 0x4038aa3b, v4        ; 2 * log2(e) * x
  v_exp_f32_e32 v5, v5                    ; exp(2x)
  v_add_f32_e32 v6, 0x3f800000, v5        ; exp(2x) + 1
  v_subrev_f32_e32 v5, 0x3f800000, v5     ; exp(2x) - 1
  v_rcp_f32_e32 v6, v6
  v_mul_f32_e32 v4, v5, v6                ; tanh(x)
  v_mul_f32_e32 v4, s28, v4               ; softcap * tanh(x)
.Lfa_no_softcap:

  v_add_f32_e32 v4, v4, v17               ; score += mask_val

  ; Online softmax:
  ; Mnew = max(M, score) -> v5
  ; ms = (M == -inf) ? 0.0f : exp(M - Mnew) -> v6
  ; p  = exp(score - Mnew) -> v7
  v_max_f32_e32 v5, v18, v4               ; Mnew
  v_sub_f32_e32 v6, v18, v5               ; M - Mnew
  v_mul_f32_e32 v6, 0x3fb8aa3b, v6
  v_exp_f32_e32 v6, v6                    ; ms
  v_mov_b32_e32 v8, 0
  v_cmp_eq_u32_e32 vcc_lo, 0xff800000, v18
  v_cndmask_b32_e32 v6, v6, v8, vcc_lo    ; ms = 0 if M == -inf
  v_sub_f32_e32 v7, v4, v5                ; score - Mnew
  v_mul_f32_e32 v7, 0x3fb8aa3b, v7
  v_exp_f32_e32 v7, v7                    ; p
  v_mul_f32_e32 v19, v19, v6              ; S * ms
  v_add_f32_e32 v19, v19, v7              ; S = S*ms + p
  v_mov_b32_e32 v18, v5                   ; M = Mnew

  ; Update sh_o[d] = sh_o[d] * ms + p * V[kv, d] for d = tid, tid+64, ... < DV
  v_mov_b32_e32 v1, v0
  s_and_b32     s61, s26, 2               ; v_f16
.Lfa_v_loop:
  v_cmp_gt_u32_e32 vcc_lo, s21, v1        ; d < DV
  s_and_saveexec_b32 s56, vcc_lo
  s_cbranch_execz .Lfa_v_done
  v_lshlrev_b32_e32 v2, 2, v1
  ds_load_b32       v8, v2 offset:2304    ; sh_o[d]
  s_cmp_eq_u32 s61, 0
  s_cbranch_scc1 .Lfa_v_f32
  v_lshlrev_b32_e32 v3, 1, v1
  global_load_u16   v9, v3, s[12:13]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v9, v9
  s_branch .Lfa_v_upd
.Lfa_v_f32:
  global_load_b32   v9, v2, s[12:13]
  s_waitcnt vmcnt(0)
.Lfa_v_upd:
  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32     v8, v8, v6            ; sh_o[d] * ms
  v_fmac_f32_e32    v8, v7, v9            ; + p * V[kv, d]
  ds_store_b32      v2, v8 offset:2304
  s_mov_b32 exec_lo, s56
  v_add_nc_u32_e32  v1, 64, v1
  s_branch .Lfa_v_loop
.Lfa_v_done:
  s_mov_b32 exec_lo, s56
  s_waitcnt lgkmcnt(0)

.Lfa_kv_next:
  s_add_u32  s10, s10, s36                ; k_ptr += k_nb1
  s_addc_u32 s11, s11, 0
  s_add_u32  s12, s12, s39                ; v_ptr += v_nb1
  s_addc_u32 s13, s13, 0
  s_add_u32  s60, s60, 1
  s_branch .Lfa_kvloop

.Lfa_after_kv:
  ; Optional sinks (flags & 8)
  s_and_b32    s56, s26, 8
  s_cmp_eq_u32 s56, 0
  s_cbranch_scc1 .Lfa_normalize
  ; Load sink = sinks[h*sinks_nb0 + (tq % sinks_ne1)*sinks_nb1]
  s_mov_b32 s55, s2
.Lfa_s1mod:
  s_cmp_ge_u32 s55, s52
  s_cbranch_scc0 .Lfa_s1done
  s_sub_u32 s55, s55, s52
  s_branch .Lfa_s1mod
.Lfa_s1done:
  s_mul_i32  s57, s3,  s50                ; h * sinks_nb0
  s_mul_i32  s58, s55, s51                ; si1 * sinks_nb1
  s_add_u32  s57, s57, s58
  s_load_b32 s59, s[16:17], s57           ; sink float
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v4, s59
  ; if sink > M: ms = exp(M - sink), vs = 1.0f; else ms = 1.0f, vs = exp(sink - M)
  v_max_f32_e32 v5, v18, v4               ; Mnew = max(M, sink)
  v_sub_f32_e32 v6, v18, v5
  v_mul_f32_e32 v6, 0x3fb8aa3b, v6
  v_exp_f32_e32 v6, v6                    ; ms
  v_mov_b32_e32 v8, 0
  v_cmp_eq_u32_e32 vcc_lo, 0xff800000, v18
  v_cndmask_b32_e32 v6, v6, v8, vcc_lo
  v_sub_f32_e32 v7, v4, v5
  v_mul_f32_e32 v7, 0x3fb8aa3b, v7
  v_exp_f32_e32 v7, v7                    ; vs
  v_mul_f32_e32 v19, v19, v6
  v_add_f32_e32 v19, v19, v7              ; S = S*ms + vs
  ; Scale sh_o by ms
  v_mov_b32_e32 v1, v0
.Lfa_sscale:
  v_cmp_gt_u32_e32 vcc_lo, s21, v1
  s_and_saveexec_b32 s56, vcc_lo
  s_cbranch_execz .Lfa_sscale_done
  v_lshlrev_b32_e32 v2, 2, v1
  ds_load_b32       v8, v2 offset:2304
  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32     v8, v8, v6
  ds_store_b32      v2, v8 offset:2304
  s_mov_b32 exec_lo, s56
  v_add_nc_u32_e32  v1, 64, v1
  s_branch .Lfa_sscale
.Lfa_sscale_done:
  s_mov_b32 exec_lo, s56
  s_waitcnt lgkmcnt(0)

.Lfa_normalize:
  ; S_inv = (S == 0.0f) ? 0.0f : 1.0f / S -> v6
  v_rcp_f32_e32 v6, v19
  v_mov_b32_e32 v8, 0
  v_cmp_eq_f32_e32 vcc_lo, 0, v19
  v_cndmask_b32_e32 v6, v6, v8, vcc_lo

  v_mov_b32_e32 v1, v0
.Lfa_st_loop:
  v_cmp_gt_u32_e32 vcc_lo, s21, v1
  s_and_saveexec_b32 s56, vcc_lo
  s_cbranch_execz .Lfa_done
  v_lshlrev_b32_e32 v2, 2, v1
  ds_load_b32       v8, v2 offset:2304
  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32     v8, v8, v6
  global_store_b32  v2, v8, s[18:19]
  s_mov_b32 exec_lo, s56
  v_add_nc_u32_e32  v1, 64, v1
  s_branch .Lfa_st_loop

.Lfa_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // flash_attn_w32_d128: 1-Wave32 register-resident FlashAttention-2
    //   Supports DK <= 128, DV <= 128, (DK % 4 == 0), (DV % 4 == 0),
    //   F16/F32 K/V, F16 mask (32-token coalesced prefetch + bitmask skip),
    //   ALiBi, logit_softcap, attention sinks.
    //   ZERO LDS, ZERO s_barrier! Overlapped K+V vector loads!
    //   grid = { N_Q, H_Q, B }, wg = { 32, 1, 1 }, lds = 0
    // =========================================================================
    s += R"ASM(
.kernel flash_attn_w32_d128
  .workgroup_id x y z
  .vgprs 32
  .sgprs 80
  .lds 0
  .kernarg_size 216
  .max_workgroup_size 32
  .arg by_value 0 216

  s_mov_b32   s75, exec_lo                ; save full wave32 exec mask
  s_load_b128 s[8:11],  s[0:1], 0x0       ; q_va, k_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; v_va, mask_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; sinks_va, dst_va
  s_load_b128 s[20:23], s[0:1], 0x30      ; DK, DV, N_Q, N_KV
  s_load_b128 s[24:27], s[0:1], 0x40      ; H_Q, gqa_ratio, flags, scale
  s_load_b128 s[28:31], s[0:1], 0x50      ; softcap, inv_softcap, m0, m1
  s_load_b128 s[32:35], s[0:1], 0x60      ; n_head_log2, q_nb1, q_nb2, q_nb3
  s_load_b128 s[36:39], s[0:1], 0x70      ; k_nb1, k_nb2, k_nb3, v_nb1
  s_load_b128 s[40:43], s[0:1], 0x80      ; v_nb2, v_nb3, m_nb1, m_nb2
  s_load_b128 s[44:47], s[0:1], 0x90      ; m_nb3, m_ne2, m_ne3, dst_nb1
  s_load_b128 s[48:51], s[0:1], 0xa0      ; dst_nb2, dst_nb3, sinks_nb0, sinks_nb1
  s_load_b64  s[52:53], s[0:1], 0xb0      ; sinks_ne1, pad0
  s_waitcnt lgkmcnt(0)

  ; h_kv = h / gqa_ratio -> s54
  s_mov_b32 s54, 0
  s_mov_b32 s55, s3
.Lfaw_hkv_div:
  s_cmp_ge_u32 s55, s25
  s_cbranch_scc0 .Lfaw_hkv_done
  s_sub_u32 s55, s55, s25
  s_add_u32 s54, s54, 1
  s_branch .Lfaw_hkv_div
.Lfaw_hkv_done:

  ; q_ptr = q_va + tq*q_nb1 + h*q_nb2 + b*q_nb3 -> s[8:9]
  s_mul_i32    s56, s2, s33
  s_mul_hi_u32 s57, s2, s33
  s_add_u32    s8,  s8, s56
  s_addc_u32   s9,  s9, s57
  s_mul_i32    s56, s3, s34
  s_mul_hi_u32 s57, s3, s34
  s_add_u32    s8,  s8, s56
  s_addc_u32   s9,  s9, s57
  s_mul_i32    s56, s4, s35
  s_mul_hi_u32 s57, s4, s35
  s_add_u32    s8,  s8, s56
  s_addc_u32   s9,  s9, s57

  ; k_base = k_va + h_kv*k_nb2 + b*k_nb3 -> s[10:11]
  s_mul_i32    s56, s54, s37
  s_mul_hi_u32 s57, s54, s37
  s_add_u32    s10, s10, s56
  s_addc_u32   s11, s11, s57
  s_mul_i32    s56, s4,  s38
  s_mul_hi_u32 s57, s4,  s38
  s_add_u32    s10, s10, s56
  s_addc_u32   s11, s11, s57

  ; v_base = v_va + h_kv*v_nb2 + b*v_nb3 -> s[12:13]
  s_mul_i32    s56, s54, s40
  s_mul_hi_u32 s57, s54, s40
  s_add_u32    s12, s12, s56
  s_addc_u32   s13, s13, s57
  s_mul_i32    s56, s4,  s41
  s_mul_hi_u32 s57, s4,  s41
  s_add_u32    s12, s12, s56
  s_addc_u32   s13, s13, s57

  ; dst_ptr = dst_va + h*dst_nb1 + tq*dst_nb2 + b*dst_nb3 -> s[18:19]
  s_mul_i32    s56, s3, s47
  s_mul_hi_u32 s57, s3, s47
  s_add_u32    s18, s18, s56
  s_addc_u32   s19, s19, s57
  s_mul_i32    s56, s2, s48
  s_mul_hi_u32 s57, s2, s48
  s_add_u32    s18, s18, s56
  s_addc_u32   s19, s19, s57
  s_mul_i32    s56, s4, s49
  s_mul_hi_u32 s57, s4, s49
  s_add_u32    s18, s18, s56
  s_addc_u32   s19, s19, s57

  ; mask_row = mask_va + tq*m_nb1 + (h % m_ne2)*m_nb2 + (b % m_ne3)*m_nb3 -> s[14:15]
  s_and_b32    s63, s26, 4                ; s63 = has_mask
  s_cmp_eq_u32 s63, 0
  s_cbranch_scc1 .Lfaw_nomask_ptr
  s_mov_b32 s55, s3
.Lfaw_m2mod:
  s_cmp_ge_u32 s55, s45
  s_cbranch_scc0 .Lfaw_m2done
  s_sub_u32 s55, s55, s45
  s_branch .Lfaw_m2mod
.Lfaw_m2done:
  s_mov_b32 s58, s4
.Lfaw_m3mod:
  s_cmp_ge_u32 s58, s46
  s_cbranch_scc0 .Lfaw_m3done
  s_sub_u32 s58, s58, s46
  s_branch .Lfaw_m3mod
.Lfaw_m3done:
  s_mul_i32    s56, s2,  s42
  s_mul_hi_u32 s57, s2,  s42
  s_add_u32    s14, s14, s56
  s_addc_u32   s15, s15, s57
  s_mul_i32    s56, s55, s43
  s_mul_hi_u32 s57, s55, s43
  s_add_u32    s14, s14, s56
  s_addc_u32   s15, s15, s57
  s_mul_i32    s56, s58, s44
  s_mul_hi_u32 s57, s58, s44
  s_add_u32    s14, s14, s56
  s_addc_u32   s15, s15, s57
.Lfaw_nomask_ptr:

  ; ALiBi slope -> v20
  v_mov_b32_e32 v20, 0x3f800000
  s_and_b32    s56, s26, 32
  s_cmp_eq_u32 s56, 0
  s_cbranch_scc1 .Lfaw_slope_ok
  s_cmp_lt_u32 s3, s32
  s_cbranch_scc0 .Lfaw_alibi_hi
  s_add_u32         s55, s3, 1
  v_mov_b32_e32     v1,  s30
  s_branch .Lfaw_alibi_pow
.Lfaw_alibi_hi:
  s_sub_u32         s55, s3, s32
  s_lshl_b32        s55, s55, 1
  s_add_u32         s55, s55, 1
  v_mov_b32_e32     v1,  s31
.Lfaw_alibi_pow:
  v_log_f32_e32     v1,  v1
  v_cvt_f32_u32_e32 v2,  s55
  v_mul_f32_e32     v1,  v1, v2
  v_exp_f32_e32     v20, v1
.Lfaw_slope_ok:

  ; Precompute lane offsets & DK/DV exec masks
  v_lshlrev_b32_e32 v1, 2, v0             ; d0 = lane * 4
  v_lshlrev_b32_e32 v2, 4, v0             ; f32_off = lane * 16
  v_lshlrev_b32_e32 v3, 3, v0             ; f16_off = lane * 8
  v_cmp_gt_u32_e32  vcc_lo, s20, v1       ; d0 < DK
  s_and_b32         s72, s75, vcc_lo      ; exec_dk
  v_cmp_gt_u32_e32  vcc_lo, s21, v1       ; d0 < DV
  s_and_b32         s73, s75, vcc_lo      ; exec_dv
  s_and_b32         s61, s26, 1           ; k_f16
  s_and_b32         s62, s26, 2           ; v_f16

  ; Load Q[d0..d0+3] into v[4:7], zero O in v[8:11]
  v_mov_b32_e32 v4,  0
  v_mov_b32_e32 v5,  0
  v_mov_b32_e32 v6,  0
  v_mov_b32_e32 v7,  0
  v_mov_b32_e32 v8,  0
  v_mov_b32_e32 v9,  0
  v_mov_b32_e32 v10, 0
  v_mov_b32_e32 v11, 0
  s_mov_b32 exec_lo, s72
  global_load_b128 v[4:7], v2, s[8:9]
  s_mov_b32 exec_lo, s75
  s_waitcnt vmcnt(0)

  ; Optional indexed relative bias pointers (flags & 64):
  ; Reuse dead s[8:9]=bias_row, s[42:43]=bias_idxs_row, s44=bias_n_bins
  s_and_b32    s56, s26, 64
  s_cmp_eq_u32 s56, 0
  s_cbranch_scc1 .Lfaw_nobias_ptr
  s_load_b64   s[8:9],   s[0:1], 0xb8     ; bias_va
  s_load_b64   s[42:43], s[0:1], 0xc0     ; bias_idxs_va
  s_load_b128  s[44:47], s[0:1], 0xc8     ; n_bins, bias_nb1, bias_nb2, idxs_nb1
  s_waitcnt lgkmcnt(0)
  s_mul_i32    s55, s4, s22               ; b * N_Q
  s_add_u32    s55, s55, s2               ; q_flat = b * N_Q + tq
  s_mul_i32    s56, s55, s46
  s_mul_hi_u32 s57, s55, s46
  s_add_u32    s8,  s8,  s56
  s_addc_u32   s9,  s9,  s57
  s_mul_i32    s56, s3,  s45
  s_mul_hi_u32 s57, s3,  s45
  s_add_u32    s8,  s8,  s56
  s_addc_u32   s9,  s9,  s57
  s_mul_i32    s56, s55, s47
  s_mul_hi_u32 s57, s55, s47
  s_add_u32    s42, s42, s56
  s_addc_u32   s43, s43, s57
.Lfaw_nobias_ptr:

  v_mov_b32_e32 v18, 0xff800000           ; M = -inf
  v_mov_b32_e32 v19, 0                    ; S = 0.0f
  s_mov_b32     s60, 0                    ; kv_base = 0

.Lfaw_chunk_loop:
  s_cmp_lt_u32 s60, s23
  s_cbranch_scc0 .Lfaw_after_kv

  ; Build 32-bit active_bits (s64) & per-lane mask_vals (v28) for [kv_base .. kv_base+31]
  s_cmp_eq_u32 s63, 0
  s_cbranch_scc0 .Lfaw_load_mask
  v_mov_b32_e32 v28, 0
  s_sub_u32    s74, s23, s60
  s_cmp_ge_u32 s74, 32
  s_cbranch_scc1 .Lfaw_full_chunk
  s_lshl_b32   s64, 1, s74
  s_sub_u32    s64, s64, 1
  s_branch .Lfaw_bit_loop
.Lfaw_full_chunk:
  s_mov_b32    s64, -1
  s_branch .Lfaw_bit_loop

.Lfaw_load_mask:
  v_add_nc_u32_e32  v29, s60, v0          ; kv_i = kv_base + lane
  v_mov_b32_e32     v28, 0xff800000       ; default -inf
  v_cmp_gt_u32_e32  vcc_lo, s23, v29
  s_and_saveexec_b32 s74, vcc_lo
  s_cbranch_execz .Lfaw_mask_done
  v_lshlrev_b32_e32 v30, 1, v29
  global_load_u16   v28, v30, s[14:15]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v28, v28
  v_mul_f32_e32     v28, v28, v20         ; slope * mask[kv_i]
  ; Optional indexed relative position bias (flags & 64): mask += bias[bias_idxs[kv_i]]
  s_and_b32    s56, s26, 64
  s_cmp_eq_u32 s56, 0
  s_cbranch_scc1 .Lfaw_mask_done
  v_cmp_ne_u32_e32 vcc_lo, 0xff800000, v28
  s_and_saveexec_b32 s56, vcc_lo
  s_cbranch_execz .Lfaw_bias_mask_skip
  v_lshlrev_b32_e32 v30, 2, v29
  global_load_b32   v30, v30, s[42:43]
  s_waitcnt vmcnt(0)
  v_cmp_gt_u32_e32  vcc_lo, s44, v30      ; unsigned: 0 <= bin < n_bins
  s_and_saveexec_b32 s57, vcc_lo
  s_cbranch_execz .Lfaw_bias_bin_skip
  v_lshlrev_b32_e32 v30, 2, v30
  global_load_b32   v30, v30, s[8:9]
  s_waitcnt vmcnt(0)
  v_add_f32_e32     v28, v28, v30
.Lfaw_bias_bin_skip:
  s_mov_b32 exec_lo, s57
.Lfaw_bias_mask_skip:
  s_mov_b32 exec_lo, s56
.Lfaw_mask_done:
  s_mov_b32 exec_lo, s74
  v_cmp_ne_u32_e32 vcc_lo, 0xff800000, v28
  s_and_b32 s64, s75, vcc_lo              ; active_bits

.Lfaw_bit_loop:
  s_cmp_eq_u32 s64, 0
  s_cbranch_scc1 .Lfaw_next_chunk

  s_ctz_i32_b32  s65, s64                 ; bit = lowest set bit (0..31)
  s_sub_u32      s74, s64, 1
  s_and_b32      s64, s64, s74            ; clear lowest set bit
  s_add_u32      s66, s60, s65            ; kv = kv_base + bit
  v_readlane_b32 s67, v28, s65            ; mask_val (f32)

  ; k_ptr = k_base + kv*k_nb1 -> s[68:69], v_ptr = v_base + kv*v_nb1 -> s[70:71]
  s_mul_i32    s56, s66, s36
  s_mul_hi_u32 s57, s66, s36
  s_add_u32    s68, s10, s56
  s_addc_u32   s69, s11, s57
  s_mul_i32    s56, s66, s39
  s_mul_hi_u32 s57, s66, s39
  s_add_u32    s70, s12, s56
  s_addc_u32   s71, s13, s57

  ; Issue K and V vector loads back-to-back before waiting!
  s_mov_b32 exec_lo, s72
  s_cmp_eq_u32 s61, 0
  s_cbranch_scc1 .Lfaw_k_ld_f32
  global_load_b64  v[12:13], v3, s[68:69]
  s_branch .Lfaw_v_ld
.Lfaw_k_ld_f32:
  global_load_b128 v[12:15], v2, s[68:69]
.Lfaw_v_ld:
  s_mov_b32 exec_lo, s73
  s_cmp_eq_u32 s62, 0
  s_cbranch_scc1 .Lfaw_v_ld_f32
  global_load_b64  v[24:25], v3, s[70:71]
  s_branch .Lfaw_kv_wait
.Lfaw_v_ld_f32:
  global_load_b128 v[24:27], v2, s[70:71]
.Lfaw_kv_wait:
  s_mov_b32 exec_lo, s75
  s_waitcnt vmcnt(0)

  ; Dot product Q . K[kv] across 4 elements/lane
  v_mov_b32_e32 v21, 0
  s_mov_b32 exec_lo, s72
  s_cmp_eq_u32 s61, 0
  s_cbranch_scc1 .Lfaw_k_mac
  v_lshrrev_b32_e32 v15, 16, v13
  v_cvt_f32_f16_e32 v14, v13
  v_lshrrev_b32_e32 v13, 16, v12
  v_cvt_f32_f16_e32 v12, v12
  v_cvt_f32_f16_e32 v13, v13
  v_cvt_f32_f16_e32 v15, v15
.Lfaw_k_mac:
  v_mul_f32_e32  v21, v4, v12
  v_fmac_f32_e32 v21, v5, v13
  v_fmac_f32_e32 v21, v6, v14
  v_fmac_f32_e32 v21, v7, v15
  s_mov_b32 exec_lo, s75

  ; Wave32 butterfly sum (0 LDS, 0 s_barrier!)
  ds_swizzle_b32 v22, v21 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v21, v21, v22
  ds_swizzle_b32 v22, v21 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v21, v21, v22
  ds_swizzle_b32 v22, v21 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v21, v21, v22
  ds_swizzle_b32 v22, v21 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v21, v21, v22
  ds_swizzle_b32 v22, v21 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v21, v21, v22

  v_mul_f32_e32 v21, s27, v21             ; score *= scale

  ; Optional logit_softcap (flags & 16)
  s_and_b32    s56, s26, 16
  s_cmp_eq_u32 s56, 0
  s_cbranch_scc1 .Lfaw_no_softcap
  v_mul_f32_e32    v21, s29, v21
  v_max_f32_e32    v21, 0xc1200000, v21
  v_min_f32_e32    v21, 0x41200000, v21
  v_mul_f32_e32    v22, 0x4038aa3b, v21
  v_exp_f32_e32    v22, v22
  v_add_f32_e32    v23, 0x3f800000, v22
  v_subrev_f32_e32 v22, 0x3f800000, v22
  v_rcp_f32_e32    v23, v23
  v_mul_f32_e32    v21, v22, v23
  v_mul_f32_e32    v21, s28, v21
.Lfaw_no_softcap:

  v_add_f32_e32 v21, s67, v21             ; score += mask_val

  ; Online softmax: M=v18, S=v19 -> Mnew=v31, ms=v22, p=v23
  v_max_f32_e32 v31, v18, v21
  v_sub_f32_e32 v22, v18, v31
  v_mul_f32_e32 v22, 0x3fb8aa3b, v22
  v_exp_f32_e32 v22, v22
  v_mov_b32_e32 v30, 0
  v_cmp_eq_u32_e32  vcc_lo, 0xff800000, v18
  v_cndmask_b32_e32 v22, v22, v30, vcc_lo ; ms = (M == -inf) ? 0 : exp(M - Mnew)
  v_sub_f32_e32 v23, v21, v31
  v_mul_f32_e32 v23, 0x3fb8aa3b, v23
  v_exp_f32_e32 v23, v23                  ; p = exp(score - Mnew)
  v_mul_f32_e32 v19, v19, v22
  v_add_f32_e32 v19, v19, v23             ; S = S*ms + p
  v_mov_b32_e32 v18, v31                  ; M = Mnew

  ; Unpack V & accumulate O[0..3] = O[0..3]*ms + p*V[0..3] in registers!
  s_mov_b32 exec_lo, s73
  s_cmp_eq_u32 s62, 0
  s_cbranch_scc1 .Lfaw_v_mac
  v_lshrrev_b32_e32 v27, 16, v25
  v_cvt_f32_f16_e32 v26, v25
  v_lshrrev_b32_e32 v25, 16, v24
  v_cvt_f32_f16_e32 v24, v24
  v_cvt_f32_f16_e32 v25, v25
  v_cvt_f32_f16_e32 v27, v27
.Lfaw_v_mac:
  v_mul_f32_e32  v8,  v8,  v22
  v_mul_f32_e32  v9,  v9,  v22
  v_mul_f32_e32  v10, v10, v22
  v_mul_f32_e32  v11, v11, v22
  v_fmac_f32_e32 v8,  v23, v24
  v_fmac_f32_e32 v9,  v23, v25
  v_fmac_f32_e32 v10, v23, v26
  v_fmac_f32_e32 v11, v23, v27
  s_mov_b32 exec_lo, s75
  s_branch .Lfaw_bit_loop

.Lfaw_next_chunk:
  s_add_u32 s60, s60, 32
  s_branch .Lfaw_chunk_loop

.Lfaw_after_kv:
  ; Optional sinks (flags & 8)
  s_and_b32    s56, s26, 8
  s_cmp_eq_u32 s56, 0
  s_cbranch_scc1 .Lfaw_normalize
  s_mov_b32 s55, s2
.Lfaw_s1mod:
  s_cmp_ge_u32 s55, s52
  s_cbranch_scc0 .Lfaw_s1done
  s_sub_u32 s55, s55, s52
  s_branch .Lfaw_s1mod
.Lfaw_s1done:
  s_mul_i32  s57, s3,  s50
  s_mul_i32  s58, s55, s51
  s_add_u32  s57, s57, s58
  s_load_b32 s59, s[16:17], s57
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v21, s59
  v_max_f32_e32 v31, v18, v21
  v_sub_f32_e32 v22, v18, v31
  v_mul_f32_e32 v22, 0x3fb8aa3b, v22
  v_exp_f32_e32 v22, v22
  v_mov_b32_e32 v30, 0
  v_cmp_eq_u32_e32  vcc_lo, 0xff800000, v18
  v_cndmask_b32_e32 v22, v22, v30, vcc_lo
  v_sub_f32_e32 v23, v21, v31
  v_mul_f32_e32 v23, 0x3fb8aa3b, v23
  v_exp_f32_e32 v23, v23
  v_mul_f32_e32 v19, v19, v22
  v_add_f32_e32 v19, v19, v23
  v_mul_f32_e32 v8,  v8,  v22
  v_mul_f32_e32 v9,  v9,  v22
  v_mul_f32_e32 v10, v10, v22
  v_mul_f32_e32 v11, v11, v22

.Lfaw_normalize:
  v_rcp_f32_e32    v22, v19
  v_mov_b32_e32    v30, 0
  v_cmp_eq_f32_e32 vcc_lo, 0, v19
  v_cndmask_b32_e32 v22, v22, v30, vcc_lo
  s_mov_b32 exec_lo, s73
  v_mul_f32_e32    v8,  v8,  v22
  v_mul_f32_e32    v9,  v9,  v22
  v_mul_f32_e32    v10, v10, v22
  v_mul_f32_e32    v11, v11, v22
  global_store_b128 v2, v[8:11], s[18:19]
  s_endpgm
.end_kernel

; =========================================================================
; flash_attn_w32_d256: 1-wave32 register-resident FlashAttention for DK,DV <= 256
;   (DK % 4 == 0, DV % 4 == 0). Holds Q[0..255] in v[4:7]+v[32:35] and
;   O[0..255] in v[8:11]+v[36:39] (8 elems/lane, 0 LDS, 0 s_barrier!).
;   grid = { N_Q, H_Q, B }, wg = { 32, 1, 1 }
; =========================================================================
.kernel flash_attn_w32_d256
  .workgroup_id x y z
  .vgprs 52
  .sgprs 84
  .lds 0
  .kernarg_size 216
  .max_workgroup_size 32
  .arg by_value 0 216

  s_mov_b32   s75, exec_lo
  s_load_b128 s[8:11],  s[0:1], 0x0       ; q_va, k_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; v_va, mask_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; sinks_va, dst_va
  s_load_b128 s[20:23], s[0:1], 0x30      ; DK, DV, N_Q, N_KV
  s_load_b128 s[24:27], s[0:1], 0x40      ; H_Q, gqa_ratio, flags, scale
  s_load_b128 s[28:31], s[0:1], 0x50      ; softcap, inv_softcap, m0, m1
  s_load_b128 s[32:35], s[0:1], 0x60      ; n_head_log2, q_nb1, q_nb2, q_nb3
  s_load_b128 s[36:39], s[0:1], 0x70      ; k_nb1, k_nb2, k_nb3, v_nb1
  s_load_b128 s[40:43], s[0:1], 0x80      ; v_nb2, v_nb3, m_nb1, m_nb2
  s_load_b128 s[44:47], s[0:1], 0x90      ; m_nb3, m_ne2, m_ne3, dst_nb1
  s_load_b128 s[48:51], s[0:1], 0xa0      ; dst_nb2, dst_nb3, sinks_nb0, sinks_nb1
  s_load_b64  s[52:53], s[0:1], 0xb0      ; sinks_ne1, pad0
  s_waitcnt lgkmcnt(0)

  s_mov_b32 s54, 0
  s_mov_b32 s55, s3
.Lfa2_hkv_div:
  s_cmp_ge_u32 s55, s25
  s_cbranch_scc0 .Lfa2_hkv_done
  s_sub_u32 s55, s55, s25
  s_add_u32 s54, s54, 1
  s_branch .Lfa2_hkv_div
.Lfa2_hkv_done:

  s_mul_i32    s56, s2, s33
  s_mul_hi_u32 s57, s2, s33
  s_add_u32    s8,  s8, s56
  s_addc_u32   s9,  s9, s57
  s_mul_i32    s56, s3, s34
  s_mul_hi_u32 s57, s3, s34
  s_add_u32    s8,  s8, s56
  s_addc_u32   s9,  s9, s57
  s_mul_i32    s56, s4, s35
  s_mul_hi_u32 s57, s4, s35
  s_add_u32    s8,  s8, s56
  s_addc_u32   s9,  s9, s57

  s_mul_i32    s56, s54, s37
  s_mul_hi_u32 s57, s54, s37
  s_add_u32    s10, s10, s56
  s_addc_u32   s11, s11, s57
  s_mul_i32    s56, s4,  s38
  s_mul_hi_u32 s57, s4,  s38
  s_add_u32    s10, s10, s56
  s_addc_u32   s11, s11, s57

  s_mul_i32    s56, s54, s40
  s_mul_hi_u32 s57, s54, s40
  s_add_u32    s12, s12, s56
  s_addc_u32   s13, s13, s57
  s_mul_i32    s56, s4,  s41
  s_mul_hi_u32 s57, s4,  s41
  s_add_u32    s12, s12, s56
  s_addc_u32   s13, s13, s57

  s_mul_i32    s56, s3, s47
  s_mul_hi_u32 s57, s3, s47
  s_add_u32    s18, s18, s56
  s_addc_u32   s19, s19, s57
  s_mul_i32    s56, s2, s48
  s_mul_hi_u32 s57, s2, s48
  s_add_u32    s18, s18, s56
  s_addc_u32   s19, s19, s57
  s_mul_i32    s56, s4, s49
  s_mul_hi_u32 s57, s4, s49
  s_add_u32    s18, s18, s56
  s_addc_u32   s19, s19, s57

  s_and_b32    s63, s26, 4
  s_cmp_eq_u32 s63, 0
  s_cbranch_scc1 .Lfa2_nomask_ptr
  s_mov_b32 s55, s3
.Lfa2_m2mod:
  s_cmp_ge_u32 s55, s45
  s_cbranch_scc0 .Lfa2_m2done
  s_sub_u32 s55, s55, s45
  s_branch .Lfa2_m2mod
.Lfa2_m2done:
  s_mov_b32 s58, s4
.Lfa2_m3mod:
  s_cmp_ge_u32 s58, s46
  s_cbranch_scc0 .Lfa2_m3done
  s_sub_u32 s58, s58, s46
  s_branch .Lfa2_m3mod
.Lfa2_m3done:
  s_mul_i32    s56, s2,  s42
  s_mul_hi_u32 s57, s2,  s42
  s_add_u32    s14, s14, s56
  s_addc_u32   s15, s15, s57
  s_mul_i32    s56, s55, s43
  s_mul_hi_u32 s57, s55, s43
  s_add_u32    s14, s14, s56
  s_addc_u32   s15, s15, s57
  s_mul_i32    s56, s58, s44
  s_mul_hi_u32 s57, s58, s44
  s_add_u32    s14, s14, s56
  s_addc_u32   s15, s15, s57
.Lfa2_nomask_ptr:

  v_mov_b32_e32 v20, 0x3f800000
  s_and_b32    s56, s26, 32
  s_cmp_eq_u32 s56, 0
  s_cbranch_scc1 .Lfa2_slope_ok
  s_cmp_lt_u32 s3, s32
  s_cbranch_scc0 .Lfa2_alibi_hi
  s_add_u32         s55, s3, 1
  v_mov_b32_e32     v1,  s30
  s_branch .Lfa2_alibi_pow
.Lfa2_alibi_hi:
  s_sub_u32         s55, s3, s32
  s_lshl_b32        s55, s55, 1
  s_add_u32         s55, s55, 1
  v_mov_b32_e32     v1,  s31
.Lfa2_alibi_pow:
  v_log_f32_e32     v1,  v1
  v_cvt_f32_u32_e32 v2,  s55
  v_mul_f32_e32     v1,  v1, v2
  v_exp_f32_e32     v20, v1
.Lfa2_slope_ok:

  ; Precompute lane offsets & DK/DV exec masks for low [0..127] & high [128..255]
  v_lshlrev_b32_e32 v1,  2, v0            ; d0 = lane * 4
  v_add_nc_u32_e32  v48, 128, v1          ; d1 = 128 + lane * 4
  v_lshlrev_b32_e32 v2,  4, v0            ; f32_off = lane * 16
  v_lshlrev_b32_e32 v3,  3, v0            ; f16_off = lane * 8
  v_cmp_gt_u32_e32  vcc_lo, s20, v1
  s_and_b32         s72, s75, vcc_lo      ; exec_dk0
  v_cmp_gt_u32_e32  vcc_lo, s21, v1
  s_and_b32         s73, s75, vcc_lo      ; exec_dv0
  v_cmp_gt_u32_e32  vcc_lo, s20, v48
  s_and_b32         s76, s75, vcc_lo      ; exec_dk1
  v_cmp_gt_u32_e32  vcc_lo, s21, v48
  s_and_b32         s77, s75, vcc_lo      ; exec_dv1
  s_and_b32         s61, s26, 1           ; k_f16
  s_and_b32         s62, s26, 2           ; v_f16

  ; Load Q into v[4:7] (0..127) and v[32:35] (128..255); zero O in v[8:11] + v[36:39]
  v_mov_b32_e32 v4,  0
  v_mov_b32_e32 v5,  0
  v_mov_b32_e32 v6,  0
  v_mov_b32_e32 v7,  0
  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v33, 0
  v_mov_b32_e32 v34, 0
  v_mov_b32_e32 v35, 0
  v_mov_b32_e32 v8,  0
  v_mov_b32_e32 v9,  0
  v_mov_b32_e32 v10, 0
  v_mov_b32_e32 v11, 0
  v_mov_b32_e32 v36, 0
  v_mov_b32_e32 v37, 0
  v_mov_b32_e32 v38, 0
  v_mov_b32_e32 v39, 0
  s_mov_b32 exec_lo, s72
  global_load_b128 v[4:7],   v2, s[8:9]
  s_mov_b32 exec_lo, s76
  global_load_b128 v[32:35], v2, s[8:9] offset:512
  s_mov_b32 exec_lo, s75
  s_waitcnt vmcnt(0)

  v_mov_b32_e32 v18, 0xff800000           ; M = -inf
  v_mov_b32_e32 v19, 0                    ; S = 0.0f
  s_mov_b32     s60, 0                    ; kv_base = 0

.Lfa2_chunk_loop:
  s_cmp_lt_u32 s60, s23
  s_cbranch_scc0 .Lfa2_after_kv

  s_cmp_eq_u32 s63, 0
  s_cbranch_scc0 .Lfa2_load_mask
  v_mov_b32_e32 v28, 0
  s_sub_u32    s74, s23, s60
  s_cmp_ge_u32 s74, 32
  s_cbranch_scc1 .Lfa2_full_chunk
  s_lshl_b32   s64, 1, s74
  s_sub_u32    s64, s64, 1
  s_branch .Lfa2_bit_loop
.Lfa2_full_chunk:
  s_mov_b32    s64, -1
  s_branch .Lfa2_bit_loop

.Lfa2_load_mask:
  v_add_nc_u32_e32  v29, s60, v0
  v_mov_b32_e32     v28, 0xff800000
  v_cmp_gt_u32_e32  vcc_lo, s23, v29
  s_and_saveexec_b32 s74, vcc_lo
  s_cbranch_execz .Lfa2_mask_done
  v_lshlrev_b32_e32 v30, 1, v29
  global_load_u16   v28, v30, s[14:15]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v28, v28
  v_mul_f32_e32     v28, v28, v20
.Lfa2_mask_done:
  s_mov_b32 exec_lo, s74
  v_cmp_ne_u32_e32 vcc_lo, 0xff800000, v28
  s_and_b32 s64, s75, vcc_lo

.Lfa2_bit_loop:
  s_cmp_eq_u32 s64, 0
  s_cbranch_scc1 .Lfa2_next_chunk

  s_ctz_i32_b32  s65, s64
  s_sub_u32      s74, s64, 1
  s_and_b32      s64, s64, s74
  s_add_u32      s66, s60, s65
  v_readlane_b32 s67, v28, s65

  s_mul_i32    s56, s66, s36
  s_mul_hi_u32 s57, s66, s36
  s_add_u32    s68, s10, s56
  s_addc_u32   s69, s11, s57
  s_mul_i32    s56, s66, s39
  s_mul_hi_u32 s57, s66, s39
  s_add_u32    s70, s12, s56
  s_addc_u32   s71, s13, s57

  ; Issue all 4 K & V vector loads back-to-back before waiting!
  s_cmp_eq_u32 s61, 0
  s_cbranch_scc1 .Lfa2_k_ld_f32
  s_mov_b32 exec_lo, s72
  global_load_b64  v[12:13], v3, s[68:69]
  s_mov_b32 exec_lo, s76
  global_load_b64  v[40:41], v3, s[68:69] offset:256
  s_branch .Lfa2_v_ld
.Lfa2_k_ld_f32:
  s_mov_b32 exec_lo, s72
  global_load_b128 v[12:15], v2, s[68:69]
  s_mov_b32 exec_lo, s76
  global_load_b128 v[40:43], v2, s[68:69] offset:512
.Lfa2_v_ld:
  s_cmp_eq_u32 s62, 0
  s_cbranch_scc1 .Lfa2_v_ld_f32
  s_mov_b32 exec_lo, s73
  global_load_b64  v[24:25], v3, s[70:71]
  s_mov_b32 exec_lo, s77
  global_load_b64  v[44:45], v3, s[70:71] offset:256
  s_branch .Lfa2_kv_wait
.Lfa2_v_ld_f32:
  s_mov_b32 exec_lo, s73
  global_load_b128 v[24:27], v2, s[70:71]
  s_mov_b32 exec_lo, s77
  global_load_b128 v[44:47], v2, s[70:71] offset:512
.Lfa2_kv_wait:
  s_mov_b32 exec_lo, s75
  s_waitcnt vmcnt(0)

  ; Dot product Q . K[kv] across 8 elements/lane
  v_mov_b32_e32 v21, 0
  s_mov_b32 exec_lo, s72
  s_cmp_eq_u32 s61, 0
  s_cbranch_scc1 .Lfa2_k0_mac
  v_lshrrev_b32_e32 v15, 16, v13
  v_cvt_f32_f16_e32 v14, v13
  v_lshrrev_b32_e32 v13, 16, v12
  v_cvt_f32_f16_e32 v12, v12
  v_cvt_f32_f16_e32 v13, v13
  v_cvt_f32_f16_e32 v15, v15
.Lfa2_k0_mac:
  v_mul_f32_e32  v21, v4, v12
  v_fmac_f32_e32 v21, v5, v13
  v_fmac_f32_e32 v21, v6, v14
  v_fmac_f32_e32 v21, v7, v15

  s_mov_b32 exec_lo, s76
  s_cmp_eq_u32 s61, 0
  s_cbranch_scc1 .Lfa2_k1_mac
  v_lshrrev_b32_e32 v43, 16, v41
  v_cvt_f32_f16_e32 v42, v41
  v_lshrrev_b32_e32 v41, 16, v40
  v_cvt_f32_f16_e32 v40, v40
  v_cvt_f32_f16_e32 v41, v41
  v_cvt_f32_f16_e32 v43, v43
.Lfa2_k1_mac:
  v_fmac_f32_e32 v21, v32, v40
  v_fmac_f32_e32 v21, v33, v41
  v_fmac_f32_e32 v21, v34, v42
  v_fmac_f32_e32 v21, v35, v43
  s_mov_b32 exec_lo, s75

  ; Wave32 butterfly sum (0 LDS, 0 s_barrier!)
  ds_swizzle_b32 v22, v21 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v21, v21, v22
  ds_swizzle_b32 v22, v21 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v21, v21, v22
  ds_swizzle_b32 v22, v21 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v21, v21, v22
  ds_swizzle_b32 v22, v21 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v21, v21, v22
  ds_swizzle_b32 v22, v21 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v21, v21, v22

  v_mul_f32_e32 v21, s27, v21

  s_and_b32    s56, s26, 16
  s_cmp_eq_u32 s56, 0
  s_cbranch_scc1 .Lfa2_no_softcap
  v_mul_f32_e32    v21, s29, v21
  v_max_f32_e32    v21, 0xc1200000, v21
  v_min_f32_e32    v21, 0x41200000, v21
  v_mul_f32_e32    v22, 0x4038aa3b, v21
  v_exp_f32_e32    v22, v22
  v_add_f32_e32    v23, 0x3f800000, v22
  v_subrev_f32_e32 v22, 0x3f800000, v22
  v_rcp_f32_e32    v23, v23
  v_mul_f32_e32    v21, v22, v23
  v_mul_f32_e32    v21, s28, v21
.Lfa2_no_softcap:

  v_add_f32_e32 v21, s67, v21

  v_max_f32_e32 v31, v18, v21
  v_sub_f32_e32 v22, v18, v31
  v_mul_f32_e32 v22, 0x3fb8aa3b, v22
  v_exp_f32_e32 v22, v22
  v_mov_b32_e32 v30, 0
  v_cmp_eq_u32_e32  vcc_lo, 0xff800000, v18
  v_cndmask_b32_e32 v22, v22, v30, vcc_lo
  v_sub_f32_e32 v23, v21, v31
  v_mul_f32_e32 v23, 0x3fb8aa3b, v23
  v_exp_f32_e32 v23, v23
  v_mul_f32_e32 v19, v19, v22
  v_add_f32_e32 v19, v19, v23
  v_mov_b32_e32 v18, v31

  s_mov_b32 exec_lo, s73
  s_cmp_eq_u32 s62, 0
  s_cbranch_scc1 .Lfa2_v0_mac
  v_lshrrev_b32_e32 v27, 16, v25
  v_cvt_f32_f16_e32 v26, v25
  v_lshrrev_b32_e32 v25, 16, v24
  v_cvt_f32_f16_e32 v24, v24
  v_cvt_f32_f16_e32 v25, v25
  v_cvt_f32_f16_e32 v27, v27
.Lfa2_v0_mac:
  v_mul_f32_e32  v8,  v8,  v22
  v_mul_f32_e32  v9,  v9,  v22
  v_mul_f32_e32  v10, v10, v22
  v_mul_f32_e32  v11, v11, v22
  v_fmac_f32_e32 v8,  v23, v24
  v_fmac_f32_e32 v9,  v23, v25
  v_fmac_f32_e32 v10, v23, v26
  v_fmac_f32_e32 v11, v23, v27

  s_mov_b32 exec_lo, s77
  s_cmp_eq_u32 s62, 0
  s_cbranch_scc1 .Lfa2_v1_mac
  v_lshrrev_b32_e32 v47, 16, v45
  v_cvt_f32_f16_e32 v46, v45
  v_lshrrev_b32_e32 v45, 16, v44
  v_cvt_f32_f16_e32 v44, v44
  v_cvt_f32_f16_e32 v45, v45
  v_cvt_f32_f16_e32 v47, v47
.Lfa2_v1_mac:
  v_mul_f32_e32  v36, v36, v22
  v_mul_f32_e32  v37, v37, v22
  v_mul_f32_e32  v38, v38, v22
  v_mul_f32_e32  v39, v39, v22
  v_fmac_f32_e32 v36, v23, v44
  v_fmac_f32_e32 v37, v23, v45
  v_fmac_f32_e32 v38, v23, v46
  v_fmac_f32_e32 v39, v23, v47

  s_mov_b32 exec_lo, s75
  s_branch .Lfa2_bit_loop

.Lfa2_next_chunk:
  s_add_u32 s60, s60, 32
  s_branch .Lfa2_chunk_loop

.Lfa2_after_kv:
  s_and_b32    s56, s26, 8
  s_cmp_eq_u32 s56, 0
  s_cbranch_scc1 .Lfa2_normalize
  s_mov_b32 s55, s2
.Lfa2_s1mod:
  s_cmp_ge_u32 s55, s52
  s_cbranch_scc0 .Lfa2_s1done
  s_sub_u32 s55, s55, s52
  s_branch .Lfa2_s1mod
.Lfa2_s1done:
  s_mul_i32  s57, s3,  s50
  s_mul_i32  s58, s55, s51
  s_add_u32  s57, s57, s58
  s_load_b32 s59, s[16:17], s57
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v21, s59
  v_max_f32_e32 v31, v18, v21
  v_sub_f32_e32 v22, v18, v31
  v_mul_f32_e32 v22, 0x3fb8aa3b, v22
  v_exp_f32_e32 v22, v22
  v_mov_b32_e32 v30, 0
  v_cmp_eq_u32_e32  vcc_lo, 0xff800000, v18
  v_cndmask_b32_e32 v22, v22, v30, vcc_lo
  v_sub_f32_e32 v23, v21, v31
  v_mul_f32_e32 v23, 0x3fb8aa3b, v23
  v_exp_f32_e32 v23, v23
  v_mul_f32_e32 v19, v19, v22
  v_add_f32_e32 v19, v19, v23
  v_mul_f32_e32 v8,  v8,  v22
  v_mul_f32_e32 v9,  v9,  v22
  v_mul_f32_e32 v10, v10, v22
  v_mul_f32_e32 v11, v11, v22
  v_mul_f32_e32 v36, v36, v22
  v_mul_f32_e32 v37, v37, v22
  v_mul_f32_e32 v38, v38, v22
  v_mul_f32_e32 v39, v39, v22

.Lfa2_normalize:
  v_rcp_f32_e32    v22, v19
  v_mov_b32_e32    v30, 0
  v_cmp_eq_f32_e32 vcc_lo, 0, v19
  v_cndmask_b32_e32 v22, v22, v30, vcc_lo
  s_mov_b32 exec_lo, s73
  v_mul_f32_e32    v8,  v8,  v22
  v_mul_f32_e32    v9,  v9,  v22
  v_mul_f32_e32    v10, v10, v22
  v_mul_f32_e32    v11, v11, v22
  global_store_b128 v2, v[8:11], s[18:19]
  s_mov_b32 exec_lo, s77
  v_mul_f32_e32    v36, v36, v22
  v_mul_f32_e32    v37, v37, v22
  v_mul_f32_e32    v38, v38, v22
  v_mul_f32_e32    v39, v39, v22
  global_store_b128 v2, v[36:39], s[18:19] offset:512
  s_endpgm
.end_kernel

; =========================================================================
; flash_attn_splitk_d256: Split-K FlashDecoding pass 1 (N_Q == 1, DK,DV <= 256)
;   Distributes N_KV across S splits: grid = { S, H_Q, B }, wg = { 32, 1, 1 }.
;   ka.N_Q = kv_per_split (multiple of 32), ka.pad0 = S, ka.dst_va = scratch_va.
;   Writes unnormalized (O[0..255], M, L) per split at stride 1040 bytes!
; =========================================================================
.kernel flash_attn_splitk_d256
  .workgroup_id x y z
  .vgprs 52
  .sgprs 84
  .lds 0
  .kernarg_size 216
  .max_workgroup_size 32
  .arg by_value 0 216

  s_mov_b32   s75, exec_lo
  s_load_b128 s[8:11],  s[0:1], 0x0       ; q_va, k_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; v_va, mask_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; sinks_va, scratch_va (dst_va)
  s_load_b128 s[20:23], s[0:1], 0x30      ; DK, DV, kv_per_split (N_Q), N_KV
  s_load_b128 s[24:27], s[0:1], 0x40      ; H_Q, gqa_ratio, flags, scale
  s_load_b128 s[28:31], s[0:1], 0x50      ; softcap, inv_softcap, m0, m1
  s_load_b128 s[32:35], s[0:1], 0x60      ; n_head_log2, q_nb1, q_nb2, q_nb3
  s_load_b128 s[36:39], s[0:1], 0x70      ; k_nb1, k_nb2, k_nb3, v_nb1
  s_load_b128 s[40:43], s[0:1], 0x80      ; v_nb2, v_nb3, m_nb1, m_nb2
  s_load_b128 s[44:47], s[0:1], 0x90      ; m_nb3, m_ne2, m_ne3, dst_nb1
  s_load_b128 s[48:51], s[0:1], 0xa0      ; dst_nb2, dst_nb3, sinks_nb0, sinks_nb1
  s_load_b64  s[52:53], s[0:1], 0xb0      ; sinks_ne1, S (pad0)
  s_waitcnt lgkmcnt(0)

  s_mov_b32 s54, 0
  s_mov_b32 s55, s3
.Lfas_hkv_div:
  s_cmp_ge_u32 s55, s25
  s_cbranch_scc0 .Lfas_hkv_done
  s_sub_u32 s55, s55, s25
  s_add_u32 s54, s54, 1
  s_branch .Lfas_hkv_div
.Lfas_hkv_done:

  ; q_ptr = q_va + h*q_nb2 + b*q_nb3 (tq = 0)
  s_mul_i32    s56, s3, s34
  s_mul_hi_u32 s57, s3, s34
  s_add_u32    s8,  s8, s56
  s_addc_u32   s9,  s9, s57
  s_mul_i32    s56, s4, s35
  s_mul_hi_u32 s57, s4, s35
  s_add_u32    s8,  s8, s56
  s_addc_u32   s9,  s9, s57

  ; k_base = k_va + h_kv*k_nb2 + b*k_nb3
  s_mul_i32    s56, s54, s37
  s_mul_hi_u32 s57, s54, s37
  s_add_u32    s10, s10, s56
  s_addc_u32   s11, s11, s57
  s_mul_i32    s56, s4,  s38
  s_mul_hi_u32 s57, s4,  s38
  s_add_u32    s10, s10, s56
  s_addc_u32   s11, s11, s57

  ; v_base = v_va + h_kv*v_nb2 + b*v_nb3
  s_mul_i32    s56, s54, s40
  s_mul_hi_u32 s57, s54, s40
  s_add_u32    s12, s12, s56
  s_addc_u32   s13, s13, s57
  s_mul_i32    s56, s4,  s41
  s_mul_hi_u32 s57, s4,  s41
  s_add_u32    s12, s12, s56
  s_addc_u32   s13, s13, s57

  ; scratch_ptr = scratch_va + ((b*H_Q + h)*S + split_id) * 1040 -> s[18:19]
  s_mul_i32    s56, s4,  s24
  s_add_u32    s56, s56, s3
  s_mul_i32    s56, s56, s53
  s_add_u32    s56, s56, s2
  s_mul_i32    s57, s56, 1040
  s_mul_hi_u32 s58, s56, 1040
  s_add_u32    s18, s18, s57
  s_addc_u32   s19, s19, s58

  ; mask_row = mask_va + (h % m_ne2)*m_nb2 + (b % m_ne3)*m_nb3 (tq = 0)
  s_and_b32    s63, s26, 4
  s_cmp_eq_u32 s63, 0
  s_cbranch_scc1 .Lfas_nomask_ptr
  s_mov_b32 s55, s3
.Lfas_m2mod:
  s_cmp_ge_u32 s55, s45
  s_cbranch_scc0 .Lfas_m2done
  s_sub_u32 s55, s55, s45
  s_branch .Lfas_m2mod
.Lfas_m2done:
  s_mov_b32 s58, s4
.Lfas_m3mod:
  s_cmp_ge_u32 s58, s46
  s_cbranch_scc0 .Lfas_m3done
  s_sub_u32 s58, s58, s46
  s_branch .Lfas_m3mod
.Lfas_m3done:
  s_mul_i32    s56, s55, s43
  s_mul_hi_u32 s57, s55, s43
  s_add_u32    s14, s14, s56
  s_addc_u32   s15, s15, s57
  s_mul_i32    s56, s58, s44
  s_mul_hi_u32 s57, s58, s44
  s_add_u32    s14, s14, s56
  s_addc_u32   s15, s15, s57
.Lfas_nomask_ptr:

  v_mov_b32_e32 v20, 0x3f800000
  s_and_b32    s56, s26, 32
  s_cmp_eq_u32 s56, 0
  s_cbranch_scc1 .Lfas_slope_ok
  s_cmp_lt_u32 s3, s32
  s_cbranch_scc0 .Lfas_alibi_hi
  s_add_u32         s55, s3, 1
  v_mov_b32_e32     v1,  s30
  s_branch .Lfas_alibi_pow
.Lfas_alibi_hi:
  s_sub_u32         s55, s3, s32
  s_lshl_b32        s55, s55, 1
  s_add_u32         s55, s55, 1
  v_mov_b32_e32     v1,  s31
.Lfas_alibi_pow:
  v_log_f32_e32     v1,  v1
  v_cvt_f32_u32_e32 v2,  s55
  v_mul_f32_e32     v1,  v1, v2
  v_exp_f32_e32     v20, v1
.Lfas_slope_ok:

  v_lshlrev_b32_e32 v1,  2, v0
  v_add_nc_u32_e32  v48, 128, v1
  v_lshlrev_b32_e32 v2,  4, v0
  v_lshlrev_b32_e32 v3,  3, v0
  v_cmp_gt_u32_e32  vcc_lo, s20, v1
  s_and_b32         s72, s75, vcc_lo
  v_cmp_gt_u32_e32  vcc_lo, s21, v1
  s_and_b32         s73, s75, vcc_lo
  v_cmp_gt_u32_e32  vcc_lo, s20, v48
  s_and_b32         s76, s75, vcc_lo
  v_cmp_gt_u32_e32  vcc_lo, s21, v48
  s_and_b32         s77, s75, vcc_lo
  s_and_b32         s61, s26, 1
  s_and_b32         s62, s26, 2

  v_mov_b32_e32 v4,  0
  v_mov_b32_e32 v5,  0
  v_mov_b32_e32 v6,  0
  v_mov_b32_e32 v7,  0
  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v33, 0
  v_mov_b32_e32 v34, 0
  v_mov_b32_e32 v35, 0
  v_mov_b32_e32 v8,  0
  v_mov_b32_e32 v9,  0
  v_mov_b32_e32 v10, 0
  v_mov_b32_e32 v11, 0
  v_mov_b32_e32 v36, 0
  v_mov_b32_e32 v37, 0
  v_mov_b32_e32 v38, 0
  v_mov_b32_e32 v39, 0
  s_mov_b32 exec_lo, s72
  global_load_b128 v[4:7],   v2, s[8:9]
  s_mov_b32 exec_lo, s76
  global_load_b128 v[32:35], v2, s[8:9] offset:512
  s_mov_b32 exec_lo, s75
  s_waitcnt vmcnt(0)

  v_mov_b32_e32 v18, 0xff800000           ; M = -inf
  v_mov_b32_e32 v19, 0                    ; L = 0.0f
  s_mul_i32     s60, s2,  s22             ; kv_base = split_id * kv_per_split
  s_add_u32     s78, s60, s22
  s_min_u32     s78, s78, s23             ; kv_end = min(N_KV, kv_base + kv_per_split)

.Lfas_chunk_loop:
  s_cmp_lt_u32 s60, s78
  s_cbranch_scc0 .Lfas_after_kv

  s_cmp_eq_u32 s63, 0
  s_cbranch_scc0 .Lfas_load_mask
  v_mov_b32_e32 v28, 0
  s_sub_u32    s74, s78, s60
  s_cmp_ge_u32 s74, 32
  s_cbranch_scc1 .Lfas_full_chunk
  s_lshl_b32   s64, 1, s74
  s_sub_u32    s64, s64, 1
  s_branch .Lfas_bit_loop
.Lfas_full_chunk:
  s_mov_b32    s64, -1
  s_branch .Lfas_bit_loop

.Lfas_load_mask:
  v_add_nc_u32_e32  v29, s60, v0
  v_mov_b32_e32     v28, 0xff800000
  v_cmp_gt_u32_e32  vcc_lo, s78, v29
  s_and_saveexec_b32 s74, vcc_lo
  s_cbranch_execz .Lfas_mask_done
  v_lshlrev_b32_e32 v30, 1, v29
  global_load_u16   v28, v30, s[14:15]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v28, v28
  v_mul_f32_e32     v28, v28, v20
.Lfas_mask_done:
  s_mov_b32 exec_lo, s74
  v_cmp_ne_u32_e32 vcc_lo, 0xff800000, v28
  s_and_b32 s64, s75, vcc_lo

.Lfas_bit_loop:
  s_cmp_eq_u32 s64, 0
  s_cbranch_scc1 .Lfas_next_chunk

  s_ctz_i32_b32  s65, s64
  s_sub_u32      s74, s64, 1
  s_and_b32      s64, s64, s74
  s_add_u32      s66, s60, s65
  v_readlane_b32 s67, v28, s65

  s_mul_i32    s56, s66, s36
  s_mul_hi_u32 s57, s66, s36
  s_add_u32    s68, s10, s56
  s_addc_u32   s69, s11, s57
  s_mul_i32    s56, s66, s39
  s_mul_hi_u32 s57, s66, s39
  s_add_u32    s70, s12, s56
  s_addc_u32   s71, s13, s57

  s_cmp_eq_u32 s61, 0
  s_cbranch_scc1 .Lfas_k_ld_f32
  s_mov_b32 exec_lo, s72
  global_load_b64  v[12:13], v3, s[68:69]
  s_mov_b32 exec_lo, s76
  global_load_b64  v[40:41], v3, s[68:69] offset:256
  s_branch .Lfas_v_ld
.Lfas_k_ld_f32:
  s_mov_b32 exec_lo, s72
  global_load_b128 v[12:15], v2, s[68:69]
  s_mov_b32 exec_lo, s76
  global_load_b128 v[40:43], v2, s[68:69] offset:512
.Lfas_v_ld:
  s_cmp_eq_u32 s62, 0
  s_cbranch_scc1 .Lfas_v_ld_f32
  s_mov_b32 exec_lo, s73
  global_load_b64  v[24:25], v3, s[70:71]
  s_mov_b32 exec_lo, s77
  global_load_b64  v[44:45], v3, s[70:71] offset:256
  s_branch .Lfas_kv_wait
.Lfas_v_ld_f32:
  s_mov_b32 exec_lo, s73
  global_load_b128 v[24:27], v2, s[70:71]
  s_mov_b32 exec_lo, s77
  global_load_b128 v[44:47], v2, s[70:71] offset:512
.Lfas_kv_wait:
  s_mov_b32 exec_lo, s75
  s_waitcnt vmcnt(0)

  v_mov_b32_e32 v21, 0
  s_mov_b32 exec_lo, s72
  s_cmp_eq_u32 s61, 0
  s_cbranch_scc1 .Lfas_k0_mac
  v_lshrrev_b32_e32 v15, 16, v13
  v_cvt_f32_f16_e32 v14, v13
  v_lshrrev_b32_e32 v13, 16, v12
  v_cvt_f32_f16_e32 v12, v12
  v_cvt_f32_f16_e32 v13, v13
  v_cvt_f32_f16_e32 v15, v15
.Lfas_k0_mac:
  v_mul_f32_e32  v21, v4, v12
  v_fmac_f32_e32 v21, v5, v13
  v_fmac_f32_e32 v21, v6, v14
  v_fmac_f32_e32 v21, v7, v15

  s_mov_b32 exec_lo, s76
  s_cmp_eq_u32 s61, 0
  s_cbranch_scc1 .Lfas_k1_mac
  v_lshrrev_b32_e32 v43, 16, v41
  v_cvt_f32_f16_e32 v42, v41
  v_lshrrev_b32_e32 v41, 16, v40
  v_cvt_f32_f16_e32 v40, v40
  v_cvt_f32_f16_e32 v41, v41
  v_cvt_f32_f16_e32 v43, v43
.Lfas_k1_mac:
  v_fmac_f32_e32 v21, v32, v40
  v_fmac_f32_e32 v21, v33, v41
  v_fmac_f32_e32 v21, v34, v42
  v_fmac_f32_e32 v21, v35, v43
  s_mov_b32 exec_lo, s75

  ds_swizzle_b32 v22, v21 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v21, v21, v22
  ds_swizzle_b32 v22, v21 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v21, v21, v22
  ds_swizzle_b32 v22, v21 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v21, v21, v22
  ds_swizzle_b32 v22, v21 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v21, v21, v22
  ds_swizzle_b32 v22, v21 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v21, v21, v22

  v_mul_f32_e32 v21, s27, v21

  s_and_b32    s56, s26, 16
  s_cmp_eq_u32 s56, 0
  s_cbranch_scc1 .Lfas_no_softcap
  v_mul_f32_e32    v21, s29, v21
  v_max_f32_e32    v21, 0xc1200000, v21
  v_min_f32_e32    v21, 0x41200000, v21
  v_mul_f32_e32    v22, 0x4038aa3b, v21
  v_exp_f32_e32    v22, v22
  v_add_f32_e32    v23, 0x3f800000, v22
  v_subrev_f32_e32 v22, 0x3f800000, v22
  v_rcp_f32_e32    v23, v23
  v_mul_f32_e32    v21, v22, v23
  v_mul_f32_e32    v21, s28, v21
.Lfas_no_softcap:

  v_add_f32_e32 v21, s67, v21

  v_max_f32_e32 v31, v18, v21
  v_sub_f32_e32 v22, v18, v31
  v_mul_f32_e32 v22, 0x3fb8aa3b, v22
  v_exp_f32_e32 v22, v22
  v_mov_b32_e32 v30, 0
  v_cmp_eq_u32_e32  vcc_lo, 0xff800000, v18
  v_cndmask_b32_e32 v22, v22, v30, vcc_lo
  v_sub_f32_e32 v23, v21, v31
  v_mul_f32_e32 v23, 0x3fb8aa3b, v23
  v_exp_f32_e32 v23, v23
  v_mul_f32_e32 v19, v19, v22
  v_add_f32_e32 v19, v19, v23
  v_mov_b32_e32 v18, v31

  s_mov_b32 exec_lo, s73
  s_cmp_eq_u32 s62, 0
  s_cbranch_scc1 .Lfas_v0_mac
  v_lshrrev_b32_e32 v27, 16, v25
  v_cvt_f32_f16_e32 v26, v25
  v_lshrrev_b32_e32 v25, 16, v24
  v_cvt_f32_f16_e32 v24, v24
  v_cvt_f32_f16_e32 v25, v25
  v_cvt_f32_f16_e32 v27, v27
.Lfas_v0_mac:
  v_mul_f32_e32  v8,  v8,  v22
  v_mul_f32_e32  v9,  v9,  v22
  v_mul_f32_e32  v10, v10, v22
  v_mul_f32_e32  v11, v11, v22
  v_fmac_f32_e32 v8,  v23, v24
  v_fmac_f32_e32 v9,  v23, v25
  v_fmac_f32_e32 v10, v23, v26
  v_fmac_f32_e32 v11, v23, v27

  s_mov_b32 exec_lo, s77
  s_cmp_eq_u32 s62, 0
  s_cbranch_scc1 .Lfas_v1_mac
  v_lshrrev_b32_e32 v47, 16, v45
  v_cvt_f32_f16_e32 v46, v45
  v_lshrrev_b32_e32 v45, 16, v44
  v_cvt_f32_f16_e32 v44, v44
  v_cvt_f32_f16_e32 v45, v45
  v_cvt_f32_f16_e32 v47, v47
.Lfas_v1_mac:
  v_mul_f32_e32  v36, v36, v22
  v_mul_f32_e32  v37, v37, v22
  v_mul_f32_e32  v38, v38, v22
  v_mul_f32_e32  v39, v39, v22
  v_fmac_f32_e32 v36, v23, v44
  v_fmac_f32_e32 v37, v23, v45
  v_fmac_f32_e32 v38, v23, v46
  v_fmac_f32_e32 v39, v23, v47

  s_mov_b32 exec_lo, s75
  s_branch .Lfas_bit_loop

.Lfas_next_chunk:
  s_add_u32 s60, s60, 32
  s_branch .Lfas_chunk_loop

.Lfas_after_kv:
  s_mov_b32 exec_lo, s73
  global_store_b128 v2, v[8:11],  s[18:19]
  s_mov_b32 exec_lo, s77
  global_store_b128 v2, v[36:39], s[18:19] offset:512
  s_mov_b32 exec_lo, s75
  v_cmp_eq_u32_e32  vcc_lo, 0, v0
  s_and_saveexec_b32 s74, vcc_lo
  s_cbranch_execz .Lfas_done
  v_mov_b32_e32 v30, 0
  global_store_b32 v30, v18, s[18:19] offset:1024
  global_store_b32 v30, v19, s[18:19] offset:1028
.Lfas_done:
  s_endpgm
.end_kernel

; =========================================================================
; flash_attn_splitk_reduce: Split-K FlashDecoding pass 2 (merge S partials)
;   grid = { 1, H_Q, B }, wg = { 32, 1, 1 }, lds = 0.
;   ka.q_va = scratch_va, ka.dst_va = dst_va, ka.sinks_va = sinks_va, ka.pad0 = S.
; =========================================================================
.kernel flash_attn_splitk_reduce
  .workgroup_id x y z
  .vgprs 48
  .sgprs 64
  .lds 0
  .kernarg_size 216
  .max_workgroup_size 32
  .arg by_value 0 216

  s_mov_b32   s57, exec_lo
  s_load_b64  s[8:9],   s[0:1], 0x0       ; scratch_va (q_va)
  s_load_b128 s[16:19], s[0:1], 0x20      ; sinks_va, dst_va
  s_load_b64  s[20:21], s[0:1], 0x30      ; DK, DV
  s_load_b128 s[24:27], s[0:1], 0x40      ; H_Q, gqa_ratio, flags, scale
  s_load_b128 s[44:47], s[0:1], 0x90      ; m_nb3, m_ne2, m_ne3, dst_nb1
  s_load_b128 s[48:51], s[0:1], 0xa0      ; dst_nb2, dst_nb3, sinks_nb0, sinks_nb1
  s_load_b64  s[52:53], s[0:1], 0xb0      ; sinks_ne1, S (pad0)
  s_waitcnt lgkmcnt(0)

  ; scratch_base = scratch_va + (b*H_Q + h)*S * 1040 -> s[8:9]
  s_mul_i32    s54, s4,  s24
  s_add_u32    s54, s54, s3
  s_mul_i32    s54, s54, s53
  s_mul_i32    s55, s54, 1040
  s_mul_hi_u32 s56, s54, 1040
  s_add_u32    s8,  s8,  s55
  s_addc_u32   s9,  s9,  s56

  ; dst_ptr = dst_va + h*dst_nb1 + b*dst_nb3 (tq = 0) -> s[18:19]
  s_mul_i32    s55, s3, s47
  s_mul_hi_u32 s56, s3, s47
  s_add_u32    s18, s18, s55
  s_addc_u32   s19, s19, s56
  s_mul_i32    s55, s4, s49
  s_mul_hi_u32 s56, s4, s49
  s_add_u32    s18, s18, s55
  s_addc_u32   s19, s19, s56

  v_lshlrev_b32_e32 v1,  2, v0            ; d0 = lane * 4
  v_add_nc_u32_e32  v3,  128, v1          ; d1 = 128 + lane * 4
  v_lshlrev_b32_e32 v2,  4, v0            ; f32_off = lane * 16
  v_cmp_gt_u32_e32  vcc_lo, s21, v1
  s_and_b32         s58, s57, vcc_lo      ; exec_dv0
  v_cmp_gt_u32_e32  vcc_lo, s21, v3
  s_and_b32         s59, s57, vcc_lo      ; exec_dv1

  v_mov_b32_e32 v8,  0
  v_mov_b32_e32 v9,  0
  v_mov_b32_e32 v10, 0
  v_mov_b32_e32 v11, 0
  v_mov_b32_e32 v36, 0
  v_mov_b32_e32 v37, 0
  v_mov_b32_e32 v38, 0
  v_mov_b32_e32 v39, 0
  v_mov_b32_e32 v18, 0xff800000           ; M = -inf
  v_mov_b32_e32 v19, 0                    ; L = 0.0f
  s_mov_b32     s54, 0                    ; split = 0

.Lfar_loop:
  s_cmp_lt_u32 s54, s53
  s_cbranch_scc0 .Lfar_after
  s_load_b64 s[60:61], s[8:9], 1024       ; s60 = M_s, s61 = L_s
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s60, 0xff800000
  s_cbranch_scc1 .Lfar_next
  s_cmp_eq_u32 s61, 0
  s_cbranch_scc1 .Lfar_next

  s_mov_b32 exec_lo, s58
  global_load_b128 v[24:27], v2, s[8:9]
  s_mov_b32 exec_lo, s59
  global_load_b128 v[44:47], v2, s[8:9] offset:512
  s_mov_b32 exec_lo, s57
  s_waitcnt vmcnt(0)

  v_mov_b32_e32 v21, s60
  v_mov_b32_e32 v20, s61
  v_max_f32_e32 v31, v18, v21
  v_sub_f32_e32 v22, v18, v31
  v_mul_f32_e32 v22, 0x3fb8aa3b, v22
  v_exp_f32_e32 v22, v22
  v_mov_b32_e32 v30, 0
  v_cmp_eq_u32_e32  vcc_lo, 0xff800000, v18
  v_cndmask_b32_e32 v22, v22, v30, vcc_lo
  v_sub_f32_e32 v23, v21, v31
  v_mul_f32_e32 v23, 0x3fb8aa3b, v23
  v_exp_f32_e32 v23, v23
  v_mul_f32_e32  v19, v19, v22
  v_fmac_f32_e32 v19, v20, v23
  v_mov_b32_e32  v18, v31

  s_mov_b32 exec_lo, s58
  v_mul_f32_e32  v8,  v8,  v22
  v_mul_f32_e32  v9,  v9,  v22
  v_mul_f32_e32  v10, v10, v22
  v_mul_f32_e32  v11, v11, v22
  v_fmac_f32_e32 v8,  v23, v24
  v_fmac_f32_e32 v9,  v23, v25
  v_fmac_f32_e32 v10, v23, v26
  v_fmac_f32_e32 v11, v23, v27

  s_mov_b32 exec_lo, s59
  v_mul_f32_e32  v36, v36, v22
  v_mul_f32_e32  v37, v37, v22
  v_mul_f32_e32  v38, v38, v22
  v_mul_f32_e32  v39, v39, v22
  v_fmac_f32_e32 v36, v23, v44
  v_fmac_f32_e32 v37, v23, v45
  v_fmac_f32_e32 v38, v23, v46
  v_fmac_f32_e32 v39, v23, v47
  s_mov_b32 exec_lo, s57

.Lfar_next:
  s_add_u32  s8,  s8,  1040
  s_addc_u32 s9,  s9,  0
  s_add_u32  s54, s54, 1
  s_branch .Lfar_loop

.Lfar_after:
  s_and_b32    s55, s26, 8
  s_cmp_eq_u32 s55, 0
  s_cbranch_scc1 .Lfar_normalize
  s_mul_i32  s55, s3, s50
  s_load_b32 s60, s[16:17], s55
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v21, s60
  v_max_f32_e32 v31, v18, v21
  v_sub_f32_e32 v22, v18, v31
  v_mul_f32_e32 v22, 0x3fb8aa3b, v22
  v_exp_f32_e32 v22, v22
  v_mov_b32_e32 v30, 0
  v_cmp_eq_u32_e32  vcc_lo, 0xff800000, v18
  v_cndmask_b32_e32 v22, v22, v30, vcc_lo
  v_sub_f32_e32 v23, v21, v31
  v_mul_f32_e32 v23, 0x3fb8aa3b, v23
  v_exp_f32_e32 v23, v23
  v_mul_f32_e32 v19, v19, v22
  v_add_f32_e32 v19, v19, v23
  v_mul_f32_e32 v8,  v8,  v22
  v_mul_f32_e32 v9,  v9,  v22
  v_mul_f32_e32 v10, v10, v22
  v_mul_f32_e32 v11, v11, v22
  v_mul_f32_e32 v36, v36, v22
  v_mul_f32_e32 v37, v37, v22
  v_mul_f32_e32 v38, v38, v22
  v_mul_f32_e32 v39, v39, v22

.Lfar_normalize:
  v_rcp_f32_e32    v22, v19
  v_mov_b32_e32    v30, 0
  v_cmp_eq_f32_e32 vcc_lo, 0, v19
  v_cndmask_b32_e32 v22, v22, v30, vcc_lo
  s_mov_b32 exec_lo, s58
  v_mul_f32_e32    v8,  v8,  v22
  v_mul_f32_e32    v9,  v9,  v22
  v_mul_f32_e32    v10, v10, v22
  v_mul_f32_e32    v11, v11, v22
  global_store_b128 v2, v[8:11], s[18:19]
  s_mov_b32 exec_lo, s59
  v_mul_f32_e32    v36, v36, v22
  v_mul_f32_e32    v37, v37, v22
  v_mul_f32_e32    v38, v38, v22
  v_mul_f32_e32    v39, v39, v22
  global_store_b128 v2, v[36:39], s[18:19] offset:512
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // topk_moe_f32: 1-wave32 (32 threads, ZERO s_barrier!) fused MoE router
    //   Replaces SOFT_MAX + ARGSORT + GET_ROWS + SUM_ROWS + CLAMP + DIV [+ SCALE]
    //   Supports n_experts <= 256 (8 per lane in v[1..8]), top_k <= 16.
    //   grid = { n_tokens, 1, 1 }, wg = { 32, 1, 1 }, lds = 64
    // =========================================================================
    s += R"ASM(
.kernel topk_moe_f32
  .workgroup_id x
  .vgprs 24
  .sgprs 28
  .lds 64
  .kernarg_size 56
  .max_workgroup_size 32
  .arg by_value 0 56

  s_load_b128 s[4:7],   s[0:1], 0x0       ; logits_va, ids_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; weights_va, n_experts(10), top_k(11)
  s_load_b128 s[12:15], s[0:1], 0x20      ; flags(12), clamp_min(13), clamp_max(14), scale(15)
  s_load_b32  s27,      s[0:1], 0x30      ; ids_nb1
  s_waitcnt lgkmcnt(0)

  ; Advance pointers for token t = wg_x (s2)
  s_mul_i32    s16, s2, s10
  s_lshl_b32   s17, s16, 2
  s_lshr_b32   s18, s16, 30
  s_add_u32    s4,  s4, s17
  s_addc_u32   s5,  s5, s18

  s_mul_i32    s17, s2, s27
  s_mul_hi_u32 s18, s2, s27
  s_add_u32    s6,  s6, s17
  s_addc_u32   s7,  s7, s18

  s_mul_i32    s16, s2, s11
  s_lshl_b32   s17, s16, 2
  s_lshr_b32   s18, s16, 30
  s_add_u32    s8,  s8, s17
  s_addc_u32   s9,  s9, s18

  v_mov_b32_e32 v20, 0xff800000           ; -inf
  v_mov_b32_e32 v21, 0                    ; 0.0f
  s_cmp_eq_u32  s10, 256
  s_cbranch_scc0 .Ltm_ld_gen
  v_lshlrev_b32_e32 v16, 2, v0
  global_load_b32 v1, v16, s[4:5]
  global_load_b32 v2, v16, s[4:5] offset:128
  global_load_b32 v3, v16, s[4:5] offset:256
  global_load_b32 v4, v16, s[4:5] offset:384
  global_load_b32 v5, v16, s[4:5] offset:512
  global_load_b32 v6, v16, s[4:5] offset:640
  global_load_b32 v7, v16, s[4:5] offset:768
  global_load_b32 v8, v16, s[4:5] offset:896
  s_branch .Ltm_ld_done
.Ltm_ld_gen:
)ASM";
    for (int j = 0; j < 8; ++j) {
        char buf[320];
        std::snprintf(buf, sizeof(buf),
            "  v_mov_b32_e32    v%d, 0xff800000\n"
            "  v_add_nc_u32_e32 v15, %d, v0\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s10, v15\n"
            "  s_and_saveexec_b32 s26, vcc_lo\n"
            "  s_cbranch_execz  .Ltm_ld_%d\n"
            "  v_lshlrev_b32_e32 v16, 2, v15\n"
            "  global_load_b32  v%d, v16, s[4:5]\n"
            ".Ltm_ld_%d:\n"
            "  s_mov_b32 exec_lo, s26\n",
            1 + j, j * 32, j, 1 + j, j);
        s += buf;
    }
    s += R"ASM(
.Ltm_ld_done:
  s_waitcnt vmcnt(0)

  ; Skip 256-way early softmax if (flags & 2) != 0 OR (flags & 3) == 1 (norm_w: softmax(top_k) is identical!)
  s_and_b32    s19, s12, 3
  s_cmp_eq_u32 s19, 0
  s_cbranch_scc0 .Ltm_topk_start

  ; Row max across v1..v8 then wave32
  v_max_f32_e32 v9, v1, v2
  v_max_f32_e32 v10, v3, v4
  v_max_f32_e32 v9, v9, v10
  v_max_f32_e32 v10, v5, v6
  v_max_f32_e32 v9, v9, v10
  v_max_f32_e32 v10, v7, v8
  v_max_f32_e32 v9, v9, v10
  ds_swizzle_b32 v10, v9 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v9, v9, v10
  ds_swizzle_b32 v10, v9 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v9, v9, v10
  ds_swizzle_b32 v10, v9 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v9, v9, v10
  ds_swizzle_b32 v10, v9 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v9, v9, v10
  ds_swizzle_b32 v10, v9 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v9, v9, v10

  ; Exp & sum
  v_mov_b32_e32 v10, 0
)ASM";
    for (int j = 0; j < 8; ++j) {
        char buf[320];
        std::snprintf(buf, sizeof(buf),
            "  v_cmp_ne_u32_e32 vcc_lo, 0xff800000, v%d\n"
            "  v_sub_f32_e32    v15, v%d, v9\n"
            "  v_mul_f32_e32    v15, 0x3fb8aa3b, v15\n"
            "  v_exp_f32_e32    v15, v15\n"
            "  v_cndmask_b32_e32 v%d, v21, v15, vcc_lo\n"
            "  v_add_f32_e32    v10, v10, v%d\n",
            1 + j, 1 + j, 1 + j, 1 + j);
        s += buf;
    }
    s += R"ASM(
  ds_swizzle_b32 v15, v10 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v15
  ds_swizzle_b32 v15, v10 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v15
  ds_swizzle_b32 v15, v10 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v15
  ds_swizzle_b32 v15, v10 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v15
  ds_swizzle_b32 v15, v10 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v15
  v_rcp_f32_e32 v10, v10
)ASM";
    for (int j = 0; j < 8; ++j) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
            "  v_mul_f32_e32    v%d, v%d, v10\n"
            "  v_add_nc_u32_e32 v15, %d, v0\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s10, v15\n"
            "  v_cndmask_b32_e32 v%d, v20, v%d, vcc_lo\n",
            1 + j, 1 + j, j * 32, 1 + j, 1 + j);
        s += buf;
    }
    s += R"ASM(
.Ltm_topk_start:
  ; Extract top_k elements (k = 0 .. top_k - 1)
  s_mov_b32     s20, 0
  v_mov_b32_e32 v19, 0                    ; running sum of top_k weights
.Ltm_kloop:
  s_cmp_lt_u32  s20, s11
  s_cbranch_scc0 .Ltm_finalize

  ; Local best across v1..v8
  v_mov_b32_e32 v11, v1
  v_mov_b32_e32 v12, v0
)ASM";
    for (int j = 1; j < 8; ++j) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
            "  v_add_nc_u32_e32 v15, %d, v0\n"
            "  v_cmp_gt_f32_e32 vcc_lo, v%d, v11\n"
            "  v_cndmask_b32_e32 v11, v11, v%d, vcc_lo\n"
            "  v_cndmask_b32_e32 v12, v12, v15, vcc_lo\n",
            j * 32, 1 + j, 1 + j);
        s += buf;
    }
    s += "  v_mov_b32_e32    v13, v11\n";
    static const char * kTmSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int step = 0; step < 5; ++step) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
            "  ds_swizzle_b32   v14, v13 offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_max_f32_e32    v13, v13, v14\n",
            kTmSwiz[step]);
        s += buf;
    }
    s +=
        "  v_cmp_eq_f32_e32 vcc_lo, v11, v13\n"
        "  s_ff1_i32_b32    s22, vcc_lo\n"
        "  s_max_i32        s22, s22, 0\n"
        "  v_readlane_b32   s23, v12, s22\n"
        "  v_mov_b32_e32    v11, v13\n"
        "  v_mov_b32_e32    v12, s23\n";
    // Mask out winning slot across v1..v8
    for (int j = 0; j < 8; ++j) {
        char buf[192];
        std::snprintf(buf, sizeof(buf),
            "  v_add_nc_u32_e32 v15, %d, v0\n"
            "  v_cmp_eq_u32_e32 vcc_lo, v15, v12\n"
            "  v_cndmask_b32_e32 v%d, v%d, v20, vcc_lo\n",
            j * 32, 1 + j, 1 + j);
        s += buf;
    }
    s += R"ASM(
  ; Lane 0 stores ids[k] and saves weight in LDS[k*4]
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s26, vcc_lo
  s_cbranch_execz .Ltm_knext
  s_lshl_b32       s24, s20, 2
  v_mov_b32_e32    v15, s24
  global_store_b32 v15, v12, s[6:7]
  ds_store_b32     v15, v11
  v_add_f32_e32    v19, v19, v11
.Ltm_knext:
  s_mov_b32 exec_lo, s26
  s_add_u32 s20, s20, 1
  s_branch .Ltm_kloop

.Ltm_finalize:
  s_waitcnt lgkmcnt(0)
  s_and_b32    s19, s12, 3
  s_cmp_eq_u32 s19, 1
  s_cbranch_scc0 .Ltm_fin_orig

  ; Fast late softmax(top_k) for norm_w == true (top_k <= 16): equivalent to softmax(256)+norm when sum clamp does not bind.
  v_mov_b32_e32 v11, 0
  v_cmp_gt_u32_e32 vcc_lo, s11, v0
  s_and_saveexec_b32 s26, vcc_lo
  v_lshlrev_b32_e32 v15, 2, v0
  ds_load_b32 v11, v15
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s25, v11
  v_subrev_f32_e32 v11, s25, v11
  v_mul_f32_e32 v11, 0x3fb8aa3b, v11
  v_exp_f32_e32 v11, v11
  s_mov_b32 exec_lo, s26
  v_mov_b32_e32 v13, v11
  ds_swizzle_b32 v14, v13 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v13, v13, v14
  ds_swizzle_b32 v14, v13 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v13, v13, v14
  ds_swizzle_b32 v14, v13 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v13, v13, v14
  ds_swizzle_b32 v14, v13 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v13, v13, v14
  v_rcp_f32_e32 v13, v13
  v_mul_f32_e32 v11, v11, v13
  v_cmp_gt_u32_e32 vcc_lo, s11, v0
  s_and_saveexec_b32 s26, vcc_lo
  s_cbranch_execz .Ltm_done
  s_branch .Ltm_nosum_norm

.Ltm_fin_orig:
  ; Broadcast top_k sum from lane 0 -> s25
  v_readfirstlane_b32 s25, v19

  ; Lanes 0..top_k-1 read LDS[lane*4], apply late_softmax / norm / scale, store weights
  v_cmp_gt_u32_e32 vcc_lo, s11, v0
  s_and_saveexec_b32 s26, vcc_lo
  s_cbranch_execz .Ltm_done
  v_lshlrev_b32_e32 v15, 2, v0
  ds_load_b32 v11, v15
  s_waitcnt lgkmcnt(0)

  ; Optional normalization (flags & 1): w /= clamp(sum, clamp_min, clamp_max)
  s_and_b32    s19, s12, 1
  s_cmp_eq_u32 s19, 0
  s_cbranch_scc1 .Ltm_nosum_norm
  v_mov_b32_e32 v13, s25
  v_max_f32_e32 v13, s13, v13             ; max(clamp_min, sum)
  v_min_f32_e32 v13, s14, v13             ; min(clamp_max, ...)
  v_rcp_f32_e32 v13, v13
  v_mul_f32_e32 v11, v11, v13
.Ltm_nosum_norm:

  ; Optional scale (flags & 4): w *= scale
  s_and_b32    s19, s12, 4
  s_cmp_eq_u32 s19, 0
  s_cbranch_scc1 .Ltm_st_w
  v_mul_f32_e32 v11, s15, v11
.Ltm_st_w:
  global_store_b32 v15, v11, s[8:9]
.Ltm_done:
  s_endpgm
.end_kernel

    ; =========================================================================
    ; router_q8_0_topk_moe_256: ka_router_q8_0_topk_moe_t (88 B, wg=256, gx=div_ceil(N,4), lds=64)
    ;   Fuses M=1 Q8_0 router matvec (N<=256) + topk_moe_f32 into ONE launch!
    ;   8 waves/WG (2 waves/row, 4 rows/WG -> 64 WGs = 12.8 waves/CU), 2x software-pipelined
    ;   vmcnt(3) K-loop, single s_barrier, coalesced 4-lane glc+dlc logits store, last WG runs topk_moe!
    ; =========================================================================
.kernel router_q8_0_topk_moe_256
  .workgroup_id x
  .vgprs 36
  .sgprs 64
  .lds 64
  .kernarg_size 88
  .max_workgroup_size 256
  .arg by_value 0 88

  s_load_b128 s[4:7],   s[0:1], 0x00      ; w_va(4:5), x_va(6:7)
  s_load_b128 s[8:11],  s[0:1], 0x10      ; logits_va(8:9), ids_va(10:11)
  s_load_b128 s[12:15], s[0:1], 0x20      ; weights_va(12:13), sync_va(14:15)
  s_load_b128 s[16:19], s[0:1], 0x30      ; K_blk(16), N(17), nb01(18), top_k(19)
  s_load_b128 s[20:23], s[0:1], 0x40      ; flags(20), clamp_min(21), clamp_max(22), scale(23)
  s_load_b32  s24,      s[0:1], 0x50      ; gx_last(24)
  v_lshrrev_b32_e32 v22, 5, v0            ; wave (0..7)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s48, v22
  s_waitcnt lgkmcnt(0)

  s_lshr_b32   s47, s48, 1                ; pair (0..3)
  s_and_b32    s46, s48, 1                ; half (0..1)
  s_lshl_b32   s49, s2, 2
  s_add_u32    s49, s49, s47              ; row = wg_x * 4 + pair
  s_cmp_ge_u32 s49, s17
  s_cbranch_scc1 .Lrtm_wait_bar

  s_mul_i32    s32, s49, s18
  s_mul_hi_u32 s33, s49, s18
  s_add_u32    s32, s4,  s32
  s_addc_u32   s33, s5,  s33              ; w_row_va

  v_mov_b32_e32     v1, 0
  v_and_b32_e32     v2, 7, v0             ; sub (0..7)
  v_lshrrev_b32_e32 v3, 3, v0             ; blk_in_wave (0..3)
  s_lshl_b32        s51, s46, 2           ; half * 4
  v_add_nc_u32_e32  v3, s51, v3           ; blk = half*4 + (lane>>3)
  v_mul_lo_u32      v6, v3, 34            ; d_off = blk * 34
  v_lshlrev_b32_e32 v7, 2, v2
  v_add_nc_u32_e32  v7, 2, v7
  v_add_nc_u32_e32  v7, v6, v7            ; q4_off = blk*34 + 2 + sub*4
  v_lshlrev_b32_e32 v5, 7, v3             ; blk * 128
  v_lshl_add_u32    v5, v2, 4, v5         ; x_off = blk*128 + sub*16

  ; Software-pipelined 2-stage K-loop (8 blocks/iter across 2 waves/row -> 4 iters for K=2048!)
  v_cmp_gt_u32_e32  vcc_lo, s16, v3
  s_and_saveexec_b32 s52, vcc_lo
  s_cbranch_execz   .Lrtm_empty_wave
  global_load_b128  v[12:15], v5, s[6:7]
  global_load_u16   v16, v6, s[32:33] slc
  global_load_b32   v17, v7, s[32:33] slc
  s_mov_b32         exec_lo, s52

.Lrtm_loop:
  ; Advance to next 8-block chunk -> prefetch B into v[24:29] while A computes!
  v_add_nc_u32_e32  v3, 8,    v3
  v_add_nc_u32_e32  v5, 1024, v5
  v_add_nc_u32_e32  v6, 272,  v6
  v_add_nc_u32_e32  v7, 272,  v7
  v_cmp_gt_u32_e32  vcc_lo, s16, v3
  s_and_saveexec_b32 s52, vcc_lo
  s_cbranch_execz   .Lrtm_tail_a
  global_load_b128  v[24:27], v5, s[6:7]
  global_load_u16   v28, v6, s[32:33] slc
  global_load_b32   v29, v7, s[32:33] slc
  s_mov_b32         exec_lo, s52
  s_waitcnt         vmcnt(3)
  ; Compute A (all lanes that issued A had blk_prev < s16; recover mask via blk < s16 + 8)
  s_add_u32         s50, s16, 8
  v_cmp_gt_u32_e32  vcc_lo, s50, v3
  s_and_saveexec_b32 s52, vcc_lo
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
  s_mov_b32         exec_lo, s52

  ; Advance to next 8-block chunk -> prefetch A into v[12:17] while B computes!
  v_add_nc_u32_e32  v3, 8,    v3
  v_add_nc_u32_e32  v5, 1024, v5
  v_add_nc_u32_e32  v6, 272,  v6
  v_add_nc_u32_e32  v7, 272,  v7
  v_cmp_gt_u32_e32  vcc_lo, s16, v3
  s_and_saveexec_b32 s52, vcc_lo
  s_cbranch_execz   .Lrtm_tail_b
  global_load_b128  v[12:15], v5, s[6:7]
  global_load_u16   v16, v6, s[32:33] slc
  global_load_b32   v17, v7, s[32:33] slc
  s_mov_b32         exec_lo, s52
  s_waitcnt         vmcnt(3)
  s_add_u32         s50, s16, 8
  v_cmp_gt_u32_e32  vcc_lo, s50, v3
  s_and_saveexec_b32 s52, vcc_lo
  v_cvt_f32_f16_e32 v28, v28
  v_bfe_i32         v18, v29, 0,  8
  v_cvt_f32_i32_e32 v18, v18
  v_mul_f32_e32     v19, v18, v24
  v_bfe_i32         v18, v29, 8,  8
  v_cvt_f32_i32_e32 v18, v18
  v_fmac_f32_e32    v19, v18, v25
  v_bfe_i32         v18, v29, 16, 8
  v_cvt_f32_i32_e32 v18, v18
  v_fmac_f32_e32    v19, v18, v26
  v_bfe_i32         v18, v29, 24, 8
  v_cvt_f32_i32_e32 v18, v18
  v_fmac_f32_e32    v19, v18, v27
  v_fmac_f32_e32    v1,  v28, v19
  s_mov_b32         exec_lo, s52
  s_branch          .Lrtm_loop

.Lrtm_tail_a:
  s_mov_b32         exec_lo, s52
  s_waitcnt         vmcnt(0)
  s_add_u32         s50, s16, 8
  v_cmp_gt_u32_e32  vcc_lo, s50, v3
  s_and_saveexec_b32 s52, vcc_lo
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
  s_mov_b32         exec_lo, s52
  s_branch          .Lrtm_red

.Lrtm_tail_b:
  s_mov_b32         exec_lo, s52
  s_waitcnt         vmcnt(0)
  s_add_u32         s50, s16, 8
  v_cmp_gt_u32_e32  vcc_lo, s50, v3
  s_and_saveexec_b32 s52, vcc_lo
  v_cvt_f32_f16_e32 v28, v28
  v_bfe_i32         v18, v29, 0,  8
  v_cvt_f32_i32_e32 v18, v18
  v_mul_f32_e32     v19, v18, v24
  v_bfe_i32         v18, v29, 8,  8
  v_cvt_f32_i32_e32 v18, v18
  v_fmac_f32_e32    v19, v18, v25
  v_bfe_i32         v18, v29, 16, 8
  v_cvt_f32_i32_e32 v18, v18
  v_fmac_f32_e32    v19, v18, v26
  v_bfe_i32         v18, v29, 24, 8
  v_cvt_f32_i32_e32 v18, v18
  v_fmac_f32_e32    v19, v18, v27
  v_fmac_f32_e32    v1,  v28, v19
  s_mov_b32         exec_lo, s52
  s_branch          .Lrtm_red

.Lrtm_empty_wave:
  s_mov_b32         exec_lo, s52

.Lrtm_red:
  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v15, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v15

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s52, vcc_lo
  s_lshl_b32       s53, s48, 2
  v_mov_b32_e32    v15, s53
  ds_store_b32     v15, v1
  s_mov_b32        exec_lo, s52
  s_waitcnt lgkmcnt(0)

.Lrtm_wait_bar:
  s_barrier
  s_cmp_eq_u32 s48, 0
  s_cbranch_scc0 .Lrtm_exit

  ; Wave 0 Lanes 0..3: sum 2 waves/row from LDS and emit 1 coalesced 16B glc+dlc logits store!
  v_cmp_gt_u32_e32 vcc_lo, 4, v0
  v_lshl_add_u32   v15, s2, 2, v0         ; row = wg_x * 4 + lane
  v_cmp_gt_u32_e64 s54, s17, v15
  s_and_b32        s54, s54, vcc_lo
  s_and_saveexec_b32 s52, s54
  s_cbranch_execz  .Lrtm_after_st
  v_lshlrev_b32_e32 v16, 3, v0            ; lane * 8
  ds_load_b64      v[12:13], v16
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32    v12, v12, v13
  v_lshlrev_b32_e32 v15, 2, v15           ; row * 4
  global_store_b32 v15, v12, s[8:9] glc dlc
.Lrtm_after_st:
  s_mov_b32        exec_lo, s52
  s_waitcnt_vscnt  null, 0

  ; Wave 0 Lane 0: atomic_add on sync_va[0]; last WG (old == gx_last) runs topk_moe!
  v_mov_b32_e32 v21, 0
  v_mov_b32_e32 v22, 1
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s52, vcc_lo
  global_atomic_add_u32 v23, v21, v22, s[14:15] glc
  s_waitcnt vmcnt(0)
  s_mov_b32 exec_lo, s52
  v_readfirstlane_b32 s53, v23
  s_cmp_eq_u32 s53, s24
  s_cbranch_scc0 .Lrtm_exit

  ; Reset counter to 0 for next graph replay
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s52, vcc_lo
  global_store_b32 v21, v21, s[14:15] glc dlc
  s_waitcnt_vscnt null, 0
  s_mov_b32 exec_lo, s52

  v_mov_b32_e32 v20, 0xff800000           ; -inf
)ASM";
    for (int j = 0; j < 8; ++j) {
        char buf[320];
        std::snprintf(buf, sizeof(buf),
            "  v_mov_b32_e32    v%d, 0xff800000\n"
            "  v_add_nc_u32_e32 v15, %d, v0\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s17, v15\n"
            "  s_and_saveexec_b32 s52, vcc_lo\n"
            "  s_cbranch_execz  .Lrtm_ld_%d\n"
            "  v_lshlrev_b32_e32 v16, 2, v15\n"
            "  global_load_b32  v%d, v16, s[8:9] glc dlc\n"
            ".Lrtm_ld_%d:\n"
            "  s_mov_b32 exec_lo, s52\n",
            1 + j, j * 32, j, 1 + j, j);
        s += buf;
    }
    s += R"ASM(  s_waitcnt vmcnt(0)

  ; Early softmax (if (flags & 2) == 0)
  s_and_b32    s54, s20, 2
  s_cmp_eq_u32 s54, 0
  s_cbranch_scc0 .Lrtm_topk_start

  v_max_f32_e32 v9,  v1, v2
  v_max_f32_e32 v10, v3, v4
  v_max_f32_e32 v9,  v9, v10
  v_max_f32_e32 v10, v5, v6
  v_max_f32_e32 v9,  v9, v10
  v_max_f32_e32 v10, v7, v8
  v_max_f32_e32 v9,  v9, v10
  v_max_f32_dpp v9, v9, v9 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v9, v9, v9 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v9, v9, v9 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v9, v9, v9 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v10, v9 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v9, v9, v10

  v_mov_b32_e32 v10, 0
)ASM";
    for (int j = 0; j < 8; ++j) {
        char buf[320];
        std::snprintf(buf, sizeof(buf),
            "  v_cmp_ne_u32_e32 vcc_lo, 0xff800000, v%d\n"
            "  v_sub_f32_e32    v15, v%d, v9\n"
            "  v_mul_f32_e32    v15, 0x3fb8aa3b, v15\n"
            "  v_exp_f32_e32    v15, v15\n"
            "  v_cndmask_b32_e32 v%d, v21, v15, vcc_lo\n"
            "  v_add_f32_e32    v10, v10, v%d\n",
            1 + j, 1 + j, 1 + j, 1 + j);
        s += buf;
    }
    s += R"ASM(  v_add_f32_dpp v10, v10, v10 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v10, v10, v10 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v10, v10, v10 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v10, v10, v10 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v15, v10 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v15
  v_rcp_f32_e32 v10, v10
)ASM";
    for (int j = 0; j < 8; ++j) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
            "  v_mul_f32_e32    v%d, v%d, v10\n"
            "  v_add_nc_u32_e32 v15, %d, v0\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s17, v15\n"
            "  v_cndmask_b32_e32 v%d, v20, v%d, vcc_lo\n",
            1 + j, 1 + j, j * 32, 1 + j, 1 + j);
        s += buf;
    }
    s += R"ASM(.Lrtm_topk_start:
  s_mov_b32     s55, 0
  v_mov_b32_e32 v19, 0
.Lrtm_kloop:
  s_cmp_lt_u32  s55, s19
  s_cbranch_scc0 .Lrtm_finalize

  v_mov_b32_e32 v11, v1
  v_mov_b32_e32 v12, v0
)ASM";
    for (int j = 1; j < 8; ++j) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
            "  v_add_nc_u32_e32 v15, %d, v0\n"
            "  v_cmp_gt_f32_e32 vcc_lo, v%d, v11\n"
            "  v_cndmask_b32_e32 v11, v11, v%d, vcc_lo\n"
            "  v_cndmask_b32_e32 v12, v12, v15, vcc_lo\n",
            j * 32, 1 + j, 1 + j);
        s += buf;
    }
    static const char * kRtmSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int step = 0; step < 5; ++step) {
        char buf[768];
        std::snprintf(buf, sizeof(buf),
            "  ds_swizzle_b32   v13, v11 offset:%s\n"
            "  ds_swizzle_b32   v14, v12 offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_cmp_gt_f32_e32 vcc_lo, v13, v11\n"
            "  s_mov_b32        s56, vcc_lo\n"
            "  v_cmp_eq_f32_e32 vcc_lo, v13, v11\n"
            "  s_mov_b32        s57, vcc_lo\n"
            "  v_cmp_lt_u32_e32 vcc_lo, v14, v12\n"
            "  s_and_b32        s57, s57, vcc_lo\n"
            "  s_or_b32         vcc_lo, s56, s57\n"
            "  v_cndmask_b32_e32 v11, v11, v13, vcc_lo\n"
            "  v_cndmask_b32_e32 v12, v12, v14, vcc_lo\n",
            kRtmSwiz[step], kRtmSwiz[step]);
        s += buf;
    }
    for (int j = 0; j < 8; ++j) {
        char buf[192];
        std::snprintf(buf, sizeof(buf),
            "  v_add_nc_u32_e32 v15, %d, v0\n"
            "  v_cmp_eq_u32_e32 vcc_lo, v15, v12\n"
            "  v_cndmask_b32_e32 v%d, v%d, v20, vcc_lo\n",
            j * 32, 1 + j, 1 + j);
        s += buf;
    }
    s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s52, vcc_lo
  s_cbranch_execz .Lrtm_knext
  s_lshl_b32       s58, s55, 2
  v_mov_b32_e32    v15, s58
  global_store_b32 v15, v12, s[10:11]
  ds_store_b32     v15, v11
  v_add_f32_e32    v19, v19, v11
  s_waitcnt lgkmcnt(0)
.Lrtm_knext:
  s_mov_b32 exec_lo, s52
  s_add_u32 s55, s55, 1
  s_branch .Lrtm_kloop

.Lrtm_finalize:
  v_readfirstlane_b32 s59, v19
  v_cmp_gt_u32_e32 vcc_lo, s19, v0
  s_and_saveexec_b32 s52, vcc_lo
  s_cbranch_execz .Lrtm_exit
  v_lshlrev_b32_e32 v15, 2, v0
  ds_load_b32 v11, v15
  s_waitcnt lgkmcnt(0)

  s_and_b32    s54, s20, 1
  s_cmp_eq_u32 s54, 0
  s_cbranch_scc1 .Lrtm_nosum_norm
  v_mov_b32_e32 v13, s59
  v_max_f32_e32 v13, s21, v13
  v_min_f32_e32 v13, s22, v13
  v_rcp_f32_e32 v13, v13
  v_mul_f32_e32 v11, v11, v13
.Lrtm_nosum_norm:

  s_and_b32    s54, s20, 4
  s_cmp_eq_u32 s54, 0
  s_cbranch_scc1 .Lrtm_st_w
  v_mul_f32_e32 v11, s23, v11
.Lrtm_st_w:
  global_store_b32 v15, v11, s[12:13]
.Lrtm_exit:
  s_endpgm
.end_kernel

    ; =========================================================================
    ; router_f32_topk_moe_256: ka_router_q8_0_topk_moe_t (88 B, wg=256, gx=div_ceil(N,4), lds=64)
    ;   Fuses M=1 F32 router matvec (N<=256, K%32==0, K_blk=K/32) + topk_moe_f32 into ONE launch!
    ;   8 waves/WG (2 waves/row, 4 rows/WG -> 64 WGs), 2x software-pipelined vec4 K-loop!
    ; =========================================================================
.kernel router_f32_topk_moe_256
  .workgroup_id x
  .vgprs 36
  .sgprs 64
  .lds 16
  .kernarg_size 88
  .max_workgroup_size 128
  .arg by_value 0 88

  s_load_b128 s[4:7],   s[0:1], 0x00      ; w_va(4:5), x_va(6:7)
  s_load_b128 s[8:11],  s[0:1], 0x10      ; logits_va(8:9), ids_va(10:11)
  s_load_b128 s[12:15], s[0:1], 0x20      ; weights_va(12:13), sync_va(14:15)
  s_load_b128 s[16:19], s[0:1], 0x30      ; K_blk=K/32(16), N(17), nb01(18), top_k(19)
  s_load_b128 s[20:23], s[0:1], 0x40      ; flags(20), clamp_min(21), clamp_max(22), scale(23)
  s_load_b32  s24,      s[0:1], 0x50      ; gx_last(24) = N - 1
  v_mov_b32_e32     v20, v0               ; orig_tid (0..127)
  v_lshrrev_b32_e32 v22, 5, v0            ; wave (0..3)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s48, v22
  s_waitcnt lgkmcnt(0)

  s_cmp_ge_u32 s2, s17
  s_cbranch_scc1 .Lrtmf_exit

  s_mul_i32    s32, s2, s18
  s_mul_hi_u32 s33, s2, s18
  s_add_u32    s32, s4, s32
  s_addc_u32   s33, s5, s33               ; w_row_va

  ; Fast K==2048 (K_blk==64) path: 1 row/WG (256 WGs!), 4 waves x 4 unrolled b128 chunks (ZERO loop, ZERO LDS X!)
  s_cmp_eq_u32 s16, 64
  s_cbranch_scc0 .Lrtmf_gen_k
  v_lshlrev_b32_e32 v3, 4, v20            ; off0 = tid * 16 (0..2032)
  v_add_nc_u32_e32  v4, 2048, v3          ; off1 = off0 + 2048 (2048..4080)
  s_add_u32    s34, s6,  4096
  s_addc_u32   s35, s7,  0                ; x_va + 4096
  s_add_u32    s36, s32, 4096
  s_addc_u32   s37, s33, 0                ; w_row_va + 4096

  ; Issue chunks 0 & 1 (4 loads in flight!)
  global_load_b128  v[12:15], v3, s[6:7]
  global_load_b128  v[16:19], v3, s[32:33] slc
  global_load_b128  v[24:27], v4, s[6:7]
  global_load_b128  v[28:31], v4, s[32:33] slc
  v_mov_b32_e32     v1, 0
  v_mov_b32_e32     v2, 0
  s_waitcnt         vmcnt(2)
  v_dual_fmac_f32   v1, v12, v16 :: v_dual_fmac_f32 v2, v13, v17
  v_dual_fmac_f32   v1, v14, v18 :: v_dual_fmac_f32 v2, v15, v19
  ; Issue chunk 2 overlapped with chunk 1 compute!
  global_load_b128  v[12:15], v3, s[34:35]
  global_load_b128  v[16:19], v3, s[36:37] slc
  s_waitcnt         vmcnt(2)
  v_dual_fmac_f32   v1, v24, v28 :: v_dual_fmac_f32 v2, v25, v29
  v_dual_fmac_f32   v1, v26, v30 :: v_dual_fmac_f32 v2, v27, v31
  ; Issue chunk 3 overlapped with chunk 2 compute!
  global_load_b128  v[24:27], v4, s[34:35]
  global_load_b128  v[28:31], v4, s[36:37] slc
  s_waitcnt         vmcnt(2)
  v_dual_fmac_f32   v1, v12, v16 :: v_dual_fmac_f32 v2, v13, v17
  v_dual_fmac_f32   v1, v14, v18 :: v_dual_fmac_f32 v2, v15, v19
  s_waitcnt         vmcnt(0)
  v_dual_fmac_f32   v1, v24, v28 :: v_dual_fmac_f32 v2, v25, v29
  v_dual_fmac_f32   v1, v26, v30 :: v_dual_fmac_f32 v2, v27, v31
  v_add_f32_e32     v1, v1, v2
  s_branch          .Lrtmf_red

.Lrtmf_gen_k:
  s_lshl_b32        s50, s16, 3           ; K_vec4 = K / 4 = K_blk * 8
  v_mov_b32_e32     v1, 0
  v_mov_b32_e32     v3, v20               ; idx4 = tid (128 vec4s = 512 floats/iter!)
  v_lshlrev_b32_e32 v5, 4, v3             ; byte_off = idx4 * 16

  v_cmp_gt_u32_e32  vcc_lo, s50, v3
  s_and_saveexec_b32 s52, vcc_lo
  s_cbranch_execz   .Lrtmf_empty_wave
  global_load_b128  v[12:15], v5, s[6:7]
  global_load_b128  v[16:19], v5, s[32:33] slc
  s_mov_b32         exec_lo, s52

.Lrtmf_loop:
  v_add_nc_u32_e32  v3, 128,  v3
  v_add_nc_u32_e32  v5, 2048, v5
  v_cmp_gt_u32_e32  vcc_lo, s50, v3
  s_and_saveexec_b32 s52, vcc_lo
  s_cbranch_execz   .Lrtmf_tail_a
  global_load_b128  v[24:27], v5, s[6:7]
  global_load_b128  v[28:31], v5, s[32:33] slc
  s_mov_b32         exec_lo, s52
  s_waitcnt         vmcnt(2)
  s_add_u32         s51, s50, 128
  v_cmp_gt_u32_e32  vcc_lo, s51, v3
  s_and_saveexec_b32 s52, vcc_lo
  v_fmac_f32_e32    v1, v12, v16
  v_fmac_f32_e32    v1, v13, v17
  v_fmac_f32_e32    v1, v14, v18
  v_fmac_f32_e32    v1, v15, v19
  s_mov_b32         exec_lo, s52

  v_add_nc_u32_e32  v3, 128,  v3
  v_add_nc_u32_e32  v5, 2048, v5
  v_cmp_gt_u32_e32  vcc_lo, s50, v3
  s_and_saveexec_b32 s52, vcc_lo
  s_cbranch_execz   .Lrtmf_tail_b
  global_load_b128  v[12:15], v5, s[6:7]
  global_load_b128  v[16:19], v5, s[32:33] slc
  s_mov_b32         exec_lo, s52
  s_waitcnt         vmcnt(2)
  s_add_u32         s51, s50, 128
  v_cmp_gt_u32_e32  vcc_lo, s51, v3
  s_and_saveexec_b32 s52, vcc_lo
  v_fmac_f32_e32    v1, v24, v28
  v_fmac_f32_e32    v1, v25, v29
  v_fmac_f32_e32    v1, v26, v30
  v_fmac_f32_e32    v1, v27, v31
  s_mov_b32         exec_lo, s52
  s_branch          .Lrtmf_loop

.Lrtmf_tail_a:
  s_mov_b32         exec_lo, s52
  s_waitcnt         vmcnt(0)
  s_add_u32         s51, s50, 128
  v_cmp_gt_u32_e32  vcc_lo, s51, v3
  s_and_saveexec_b32 s52, vcc_lo
  v_fmac_f32_e32    v1, v12, v16
  v_fmac_f32_e32    v1, v13, v17
  v_fmac_f32_e32    v1, v14, v18
  v_fmac_f32_e32    v1, v15, v19
  s_mov_b32         exec_lo, s52
  s_branch          .Lrtmf_red

.Lrtmf_tail_b:
  s_mov_b32         exec_lo, s52
  s_waitcnt         vmcnt(0)
  s_add_u32         s51, s50, 128
  v_cmp_gt_u32_e32  vcc_lo, s51, v3
  s_and_saveexec_b32 s52, vcc_lo
  v_fmac_f32_e32    v1, v24, v28
  v_fmac_f32_e32    v1, v25, v29
  v_fmac_f32_e32    v1, v26, v30
  v_fmac_f32_e32    v1, v27, v31
  s_mov_b32         exec_lo, s52
  s_branch          .Lrtmf_red

.Lrtmf_empty_wave:
  s_mov_b32         exec_lo, s52

.Lrtmf_red:
  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v15, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v15

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s52, vcc_lo
  s_lshl_b32       s53, s48, 2
  v_mov_b32_e32    v15, s53
  ds_store_b32     v15, v1
  s_mov_b32        exec_lo, s52
  s_waitcnt lgkmcnt(0)

.Lrtmf_wait_bar:
  s_barrier
  s_cmp_eq_u32 s48, 0
  s_cbranch_scc0 .Lrtmf_exit

  v_mov_b32_e32 v21, 0
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s52, vcc_lo
  ds_load_b128     v[12:15], v21
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32    v12, v12, v13
  v_add_f32_e32    v14, v14, v15
  v_add_f32_e32    v12, v12, v14
  s_lshl_b32       s53, s2, 2
  v_mov_b32_e32    v15, s53
  global_store_b32 v15, v12, s[8:9] glc dlc
  s_mov_b32        exec_lo, s52
  s_waitcnt_vscnt  null, 0

  v_mov_b32_e32 v21, 0
  v_mov_b32_e32 v22, 1
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s52, vcc_lo
  global_atomic_add_u32 v23, v21, v22, s[14:15] glc
  s_waitcnt vmcnt(0)
  s_mov_b32 exec_lo, s52
  v_readfirstlane_b32 s53, v23
  s_cmp_eq_u32 s53, s24
  s_cbranch_scc0 .Lrtmf_exit

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s52, vcc_lo
  global_store_b32 v21, v21, s[14:15] glc dlc
  s_waitcnt_vscnt null, 0
  s_mov_b32 exec_lo, s52

  v_mov_b32_e32 v20, 0xff800000
)ASM";
    for (int j = 0; j < 8; ++j) {
        char buf[320];
        std::snprintf(buf, sizeof(buf),
            "  v_mov_b32_e32    v%d, 0xff800000\n"
            "  v_add_nc_u32_e32 v15, %d, v0\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s17, v15\n"
            "  s_and_saveexec_b32 s52, vcc_lo\n"
            "  s_cbranch_execz  .Lrtmf_ld_%d\n"
            "  v_lshlrev_b32_e32 v16, 2, v15\n"
            "  global_load_b32  v%d, v16, s[8:9] glc dlc\n"
            ".Lrtmf_ld_%d:\n"
            "  s_mov_b32 exec_lo, s52\n",
            1 + j, j * 32, j, 1 + j, j);
        s += buf;
    }
    s += R"ASM(  s_waitcnt vmcnt(0)

  s_and_b32    s54, s20, 2
  s_cmp_eq_u32 s54, 0
  s_cbranch_scc0 .Lrtmf_topk_start

  v_max_f32_e32 v9,  v1, v2
  v_max_f32_e32 v10, v3, v4
  v_max_f32_e32 v9,  v9, v10
  v_max_f32_e32 v10, v5, v6
  v_max_f32_e32 v9,  v9, v10
  v_max_f32_e32 v10, v7, v8
  v_max_f32_e32 v9,  v9, v10
  v_max_f32_dpp v9, v9, v9 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v9, v9, v9 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v9, v9, v9 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v9, v9, v9 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v10, v9 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v9, v9, v10

  v_mov_b32_e32 v10, 0
)ASM";
    for (int j = 0; j < 8; ++j) {
        char buf[320];
        std::snprintf(buf, sizeof(buf),
            "  v_cmp_ne_u32_e32 vcc_lo, 0xff800000, v%d\n"
            "  v_sub_f32_e32    v15, v%d, v9\n"
            "  v_mul_f32_e32    v15, 0x3fb8aa3b, v15\n"
            "  v_exp_f32_e32    v15, v15\n"
            "  v_cndmask_b32_e32 v%d, v21, v15, vcc_lo\n"
            "  v_add_f32_e32    v10, v10, v%d\n",
            1 + j, 1 + j, 1 + j, 1 + j);
        s += buf;
    }
    s += R"ASM(  v_add_f32_dpp v10, v10, v10 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v10, v10, v10 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v10, v10, v10 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v10, v10, v10 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v15, v10 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v15
  v_rcp_f32_e32 v10, v10
)ASM";
    for (int j = 0; j < 8; ++j) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
            "  v_mul_f32_e32    v%d, v%d, v10\n"
            "  v_add_nc_u32_e32 v15, %d, v0\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s17, v15\n"
            "  v_cndmask_b32_e32 v%d, v20, v%d, vcc_lo\n",
            1 + j, 1 + j, j * 32, 1 + j, 1 + j);
        s += buf;
    }
    s += R"ASM(.Lrtmf_topk_start:
  s_mov_b32     s55, 0
  v_mov_b32_e32 v19, 0
.Lrtmf_kloop:
  s_cmp_lt_u32  s55, s19
  s_cbranch_scc0 .Lrtmf_finalize

  v_mov_b32_e32 v11, v1
  v_mov_b32_e32 v12, v0
)ASM";
    for (int j = 1; j < 8; ++j) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
            "  v_add_nc_u32_e32 v15, %d, v0\n"
            "  v_cmp_gt_f32_e32 vcc_lo, v%d, v11\n"
            "  v_cndmask_b32_e32 v11, v11, v%d, vcc_lo\n"
            "  v_cndmask_b32_e32 v12, v12, v15, vcc_lo\n",
            j * 32, 1 + j, 1 + j);
        s += buf;
    }
    for (int step = 0; step < 5; ++step) {
        char buf[768];
        std::snprintf(buf, sizeof(buf),
            "  ds_swizzle_b32   v13, v11 offset:%s\n"
            "  ds_swizzle_b32   v14, v12 offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_cmp_gt_f32_e32 vcc_lo, v13, v11\n"
            "  s_mov_b32        s56, vcc_lo\n"
            "  v_cmp_eq_f32_e32 vcc_lo, v13, v11\n"
            "  s_mov_b32        s57, vcc_lo\n"
            "  v_cmp_lt_u32_e32 vcc_lo, v14, v12\n"
            "  s_and_b32        s57, s57, vcc_lo\n"
            "  s_or_b32         vcc_lo, s56, s57\n"
            "  v_cndmask_b32_e32 v11, v11, v13, vcc_lo\n"
            "  v_cndmask_b32_e32 v12, v12, v14, vcc_lo\n",
            kRtmSwiz[step], kRtmSwiz[step]);
        s += buf;
    }
    for (int j = 0; j < 8; ++j) {
        char buf[192];
        std::snprintf(buf, sizeof(buf),
            "  v_add_nc_u32_e32 v15, %d, v0\n"
            "  v_cmp_eq_u32_e32 vcc_lo, v15, v12\n"
            "  v_cndmask_b32_e32 v%d, v%d, v20, vcc_lo\n",
            j * 32, 1 + j, 1 + j);
        s += buf;
    }
    s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s52, vcc_lo
  s_cbranch_execz .Lrtmf_knext
  s_lshl_b32       s58, s55, 2
  v_mov_b32_e32    v15, s58
  global_store_b32 v15, v12, s[10:11]
  ds_store_b32     v15, v11
  v_add_f32_e32    v19, v19, v11
  s_waitcnt lgkmcnt(0)
.Lrtmf_knext:
  s_mov_b32 exec_lo, s52
  s_add_u32 s55, s55, 1
  s_branch .Lrtmf_kloop

.Lrtmf_finalize:
  v_readfirstlane_b32 s59, v19
  v_cmp_gt_u32_e32 vcc_lo, s19, v0
  s_and_saveexec_b32 s52, vcc_lo
  s_cbranch_execz .Lrtmf_exit
  v_lshlrev_b32_e32 v15, 2, v0
  ds_load_b32 v11, v15
  s_waitcnt lgkmcnt(0)

  s_and_b32    s54, s20, 1
  s_cmp_eq_u32 s54, 0
  s_cbranch_scc1 .Lrtmf_nosum_norm
  v_mov_b32_e32 v13, s59
  v_max_f32_e32 v13, s21, v13
  v_min_f32_e32 v13, s22, v13
  v_rcp_f32_e32 v13, v13
  v_mul_f32_e32 v11, v11, v13
.Lrtmf_nosum_norm:

  s_and_b32    s54, s20, 4
  s_cmp_eq_u32 s54, 0
  s_cbranch_scc1 .Lrtmf_st_w
  v_mul_f32_e32 v11, s23, v11
.Lrtmf_st_w:
  global_store_b32 v15, v11, s[12:13]
.Lrtmf_exit:
  s_endpgm
.end_kernel

    ; =========================================================================
    ; hc_combine_f32: dst[i, h, t] = r[i, h, t] + y[i, 0, t] * (s2 * sigmoid(s1 * inj[h, t]))
    ;   Vectorized b128 (4 floats/thread, 256 floats/WG), loops over h=0..hc-1 reusing y!
    ;   grid = { ceil(n_embd/256), nt, 1 }, wg = { 64, 1, 1 }
    ; =========================================================================
.kernel hc_combine_f32
  .workgroup_id x y
  .vgprs 16
  .sgprs 32
  .kernarg_size 48
  .max_workgroup_size 64
  .arg by_value 0 48

  s_load_b128 s[4:7],   s[0:1], 0x0       ; r_va, y_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; inj_va, dst_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; n_embd(12), hc(13), s1(14), s2(15)
  v_lshl_add_u32 v1, s2, 6, v0
  v_lshlrev_b32_e32 v1, 2, v1             ; i = (wg_x*64 + tid) * 4
  s_waitcnt lgkmcnt(0)

  ; Advance pointers for token t = wg_y (s3)
  s_mul_i32    s16, s3,  s13              ; t * hc
  s_lshl_b32   s17, s16, 2
  s_lshr_b32   s18, s16, 30
  s_add_u32    s8,  s8,  s17              ; inj += t * hc * 4
  s_addc_u32   s9,  s9,  s18

  s_mul_i32    s17, s16, s12              ; t * hc * n_embd
  s_mul_hi_u32 s18, s16, s12
  s_lshl_b32   s18, s18, 2
  s_lshr_b32   s19, s17, 30
  s_or_b32     s18, s18, s19
  s_lshl_b32   s17, s17, 2
  s_add_u32    s4,  s4,  s17              ; r += t * hc * n_embd * 4
  s_addc_u32   s5,  s5,  s18
  s_add_u32    s10, s10, s17              ; dst += t * hc * n_embd * 4
  s_addc_u32   s11, s11, s18

  s_mul_i32    s17, s3,  s12              ; t * n_embd
  s_mul_hi_u32 s18, s3,  s12
  s_lshl_b32   s18, s18, 2
  s_lshr_b32   s19, s17, 30
  s_or_b32     s18, s18, s19
  s_lshl_b32   s17, s17, 2
  s_add_u32    s6,  s6,  s17              ; y += t * n_embd * 4
  s_addc_u32   s7,  s7,  s18

  s_lshl_b32   s24, s12, 2                ; stream byte stride = n_embd * 4

  ; Fast b128 path: i + 4 <= n_embd
  v_add_nc_u32_e32 v15, 4, v1
  v_cmp_ge_u32_e32 vcc_lo, s12, v15
  s_and_saveexec_b32 s21, vcc_lo
  s_cbranch_execz .Lhcc_tail_chk

  v_lshlrev_b32_e32 v2, 2, v1             ; i * 4
  global_load_b128  v[4:7], v2, s[6:7]    ; y[i..i+3] loaded ONCE for all hc streams!
  s_mov_b32         s26, s4
  s_mov_b32         s27, s5
  s_mov_b32         s28, s10
  s_mov_b32         s29, s11
  s_mov_b32         s20, 0
.Lhcc_lp4:
  s_cmp_lt_u32 s20, s13
  s_cbranch_scc0 .Lhcc_tail_chk
  s_lshl_b32       s22, s20, 2
  s_load_b32       s23, s[8:9], s22
  global_load_b128 v[8:11], v2, s[26:27]
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v3, s23
  v_mul_f32_e32 v3, s14, v3
  v_mul_f32_e32 v3, 0xbfb8aa3b, v3
  v_exp_f32_e32 v3, v3
  v_add_f32_e32 v3, 0x3f800000, v3
  v_rcp_f32_e32 v3, v3
  v_mul_f32_e32 v3, s15, v3
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v8,  v4, v3
  v_fmac_f32_e32 v9,  v5, v3
  v_fmac_f32_e32 v10, v6, v3
  v_fmac_f32_e32 v11, v7, v3
  global_store_b128 v2, v[8:11], s[28:29]
  s_add_u32  s26, s26, s24
  s_addc_u32 s27, s27, 0
  s_add_u32  s28, s28, s24
  s_addc_u32 s29, s29, 0
  s_add_u32  s20, s20, 1
  s_branch .Lhcc_lp4

.Lhcc_tail_chk:
  s_mov_b32 exec_lo, s21
  v_cmp_gt_u32_e32 vcc_lo, s12, v1
  v_cmp_lt_u32_e64 s22, s12, v15
  s_and_b32        s22, s22, vcc_lo
  s_and_saveexec_b32 s21, s22
  s_cbranch_execz  .Lhcc_done
.Lhcc_tail_el:
  v_cmp_gt_u32_e32 vcc_lo, s12, v1
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz  .Lhcc_done
  v_lshlrev_b32_e32 v2, 2, v1
  global_load_b32  v4, v2, s[6:7]
  s_mov_b32        s26, s4
  s_mov_b32        s27, s5
  s_mov_b32        s28, s10
  s_mov_b32        s29, s11
  s_mov_b32        s20, 0
.Lhcc_tlp:
  s_cmp_lt_u32 s20, s13
  s_cbranch_scc0 .Lhcc_tnx
  s_lshl_b32      s22, s20, 2
  s_load_b32      s23, s[8:9], s22
  global_load_b32 v8, v2, s[26:27]
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v3, s23
  v_mul_f32_e32 v3, s14, v3
  v_mul_f32_e32 v3, 0xbfb8aa3b, v3
  v_exp_f32_e32 v3, v3
  v_add_f32_e32 v3, 0x3f800000, v3
  v_rcp_f32_e32 v3, v3
  v_mul_f32_e32 v3, s15, v3
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v8, v4, v3
  global_store_b32 v2, v8, s[28:29]
  s_add_u32  s26, s26, s24
  s_addc_u32 s27, s27, 0
  s_add_u32  s28, s28, s24
  s_addc_u32 s29, s29, 0
  s_add_u32  s20, s20, 1
  s_branch .Lhcc_tlp
.Lhcc_tnx:
  s_mov_b32 exec_lo, s30
  v_add_nc_u32_e32 v1, 1, v1
  s_branch .Lhcc_tail_el
.Lhcc_done:
  s_endpgm
.end_kernel

    ; =========================================================================
    ; hc_gate_mean_f32: dst[i, t] = sum_{h=0..hc-1} w[h, t] * xn[i, h, t] * sigmoid(gl[i, h, t])
    ;   Vectorized b128 (4 floats/thread, 256 floats/WG) + scalar tail.
    ;   grid = { ceil(n_embd/256), nt, 1 }, wg = { 64, 1, 1 }
    ; =========================================================================
.kernel hc_gate_mean_f32
  .workgroup_id x y
  .vgprs 20
  .sgprs 32
  .kernarg_size 48
  .max_workgroup_size 64
  .arg by_value 0 48

  s_load_b128 s[4:7],   s[0:1], 0x0       ; xn_va, gl_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; w_va, dst_va
  s_load_b64  s[12:13], s[0:1], 0x20      ; n_embd(12), hc(13)
  v_lshl_add_u32 v1, s2, 6, v0
  v_lshlrev_b32_e32 v1, 2, v1             ; i = (wg_x*64 + tid) * 4
  s_waitcnt lgkmcnt(0)

  ; Advance pointers for token t = wg_y (s3)
  s_mul_i32    s14, s3,  s13              ; t * hc
  s_lshl_b32   s15, s14, 2
  s_lshr_b32   s16, s14, 30
  s_add_u32    s8,  s8,  s15              ; w += t * hc * 4
  s_addc_u32   s9,  s9,  s16

  s_mul_i32    s15, s14, s12              ; t * hc * n_embd
  s_mul_hi_u32 s16, s14, s12
  s_lshl_b32   s16, s16, 2
  s_lshr_b32   s17, s15, 30
  s_or_b32     s16, s16, s17
  s_lshl_b32   s15, s15, 2
  s_add_u32    s4,  s4,  s15
  s_addc_u32   s5,  s5,  s16
  s_add_u32    s6,  s6,  s15
  s_addc_u32   s7,  s7,  s16

  s_mul_i32    s15, s3,  s12              ; t * n_embd
  s_mul_hi_u32 s16, s3,  s12
  s_lshl_b32   s16, s16, 2
  s_lshr_b32   s17, s15, 30
  s_or_b32     s16, s16, s17
  s_lshl_b32   s15, s15, 2
  s_add_u32    s10, s10, s15
  s_addc_u32   s11, s11, s16

  s_lshl_b32   s18, s12, 2                ; n_embd * 4 (stream byte stride)

  ; Fast b128 path: i + 4 <= n_embd
  v_add_nc_u32_e32 v16, 4, v1
  v_cmp_ge_u32_e32 vcc_lo, s12, v16
  s_and_saveexec_b32 s21, vcc_lo
  s_cbranch_execz .Lhgm_tail_chk

  v_lshlrev_b32_e32 v2, 2, v1
  v_mov_b32_e32 v12, 0
  v_mov_b32_e32 v13, 0
  v_mov_b32_e32 v14, 0
  v_mov_b32_e32 v15, 0
  s_mov_b32     s24, s4
  s_mov_b32     s25, s5
  s_mov_b32     s26, s6
  s_mov_b32     s27, s7
  s_mov_b32     s20, 0
.Lhgm_lp4:
  s_cmp_lt_u32 s20, s13
  s_cbranch_scc0 .Lhgm_st4
  s_lshl_b32       s22, s20, 2
  s_load_b32       s23, s[8:9], s22
  global_load_b128 v[4:7],  v2, s[24:25]  ; xn[i..i+3]
  global_load_b128 v[8:11], v2, s[26:27]  ; gl[i..i+3]
  s_waitcnt vmcnt(0) lgkmcnt(0)
  v_mul_f32_e32   v8,  0xbfb8aa3b, v8
  v_mul_f32_e32   v9,  0xbfb8aa3b, v9
  v_mul_f32_e32   v10, 0xbfb8aa3b, v10
  v_mul_f32_e32   v11, 0xbfb8aa3b, v11
  v_exp_f32_e32   v8,  v8
  v_exp_f32_e32   v9,  v9
  v_exp_f32_e32   v10, v10
  v_exp_f32_e32   v11, v11
  v_add_f32_e32   v8,  0x3f800000, v8
  v_add_f32_e32   v9,  0x3f800000, v9
  v_add_f32_e32   v10, 0x3f800000, v10
  v_add_f32_e32   v11, 0x3f800000, v11
  v_rcp_f32_e32   v8,  v8
  v_rcp_f32_e32   v9,  v9
  v_rcp_f32_e32   v10, v10
  v_rcp_f32_e32   v11, v11
  v_mul_f32_e32   v4,  v4, v8
  v_mul_f32_e32   v5,  v5, v9
  v_mul_f32_e32   v6,  v6, v10
  v_mul_f32_e32   v7,  v7, v11
  v_fmac_f32_e32  v12, s23, v4
  v_fmac_f32_e32  v13, s23, v5
  v_fmac_f32_e32  v14, s23, v6
  v_fmac_f32_e32  v15, s23, v7
  s_add_u32  s24, s24, s18
  s_addc_u32 s25, s25, 0
  s_add_u32  s26, s26, s18
  s_addc_u32 s27, s27, 0
  s_add_u32  s20, s20, 1
  s_branch .Lhgm_lp4
.Lhgm_st4:
  global_store_b128 v2, v[12:15], s[10:11]

.Lhgm_tail_chk:
  s_mov_b32 exec_lo, s21
  v_cmp_gt_u32_e32 vcc_lo, s12, v1
  v_cmp_lt_u32_e64 s22, s12, v16
  s_and_b32        s22, s22, vcc_lo
  s_and_saveexec_b32 s21, s22
  s_cbranch_execz  .Lhgm_done
.Lhgm_tail_el:
  v_cmp_gt_u32_e32 vcc_lo, s12, v1
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz  .Lhgm_done
  v_lshlrev_b32_e32 v2, 2, v1
  v_mov_b32_e32 v3, 0
  s_mov_b32     s24, s4
  s_mov_b32     s25, s5
  s_mov_b32     s26, s6
  s_mov_b32     s27, s7
  s_mov_b32     s20, 0
.Lhgm_tlp:
  s_cmp_lt_u32 s20, s13
  s_cbranch_scc0 .Lhgm_tst
  s_lshl_b32      s22, s20, 2
  s_load_b32      s23, s[8:9], s22
  global_load_b32 v4, v2, s[24:25]
  global_load_b32 v5, v2, s[26:27]
  s_waitcnt vmcnt(0) lgkmcnt(0)
  v_mul_f32_e32   v5, 0xbfb8aa3b, v5
  v_exp_f32_e32   v5, v5
  v_add_f32_e32   v5, 0x3f800000, v5
  v_rcp_f32_e32   v5, v5
  v_mul_f32_e32   v4, v4, v5
  v_fmac_f32_e32  v3, s23, v4
  s_add_u32  s24, s24, s18
  s_addc_u32 s25, s25, 0
  s_add_u32  s26, s26, s18
  s_addc_u32 s27, s27, 0
  s_add_u32  s20, s20, 1
  s_branch .Lhgm_tlp
.Lhgm_tst:
  global_store_b32 v2, v3, s[10:11]
  s_mov_b32 exec_lo, s29
  v_add_nc_u32_e32 v1, 1, v1
  s_branch .Lhgm_tail_el
.Lhgm_done:
  s_endpgm
.end_kernel

    ; =========================================================================
    ; hc_combine_rms_norm_f32: fused HC_COMBINE + RMS_NORM + MUL for n_embd == 2048
    ;   r_dst[i, h, t]  = r[i, h, t] + y[i, t] * (s2 * sigmoid(s1 * inj[h, t]))
    ;   xn_dst[i, h, t] = rms_norm(r_dst[:, h, t], eps) * w_norm[i, h]
    ;   grid = { hc, nt, 1 }, wg = { 256, 1, 1 }, lds = 32
    ; =========================================================================
.kernel hc_combine_rms_norm_f32
  .workgroup_id x y
  .vgprs 32
  .sgprs 36
  .lds 32
  .kernarg_size 80
  .max_workgroup_size 256
  .arg by_value 0 80

  s_load_b128 s[4:7],   s[0:1], 0x0       ; r_va, y_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; inj_va, w_norm_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; r_dst_va, xn_dst_va
  s_load_b128 s[16:19], s[0:1], 0x30      ; hc, s1, s2, eps
  s_load_b32  s20,      s[0:1], 0x40      ; w_nb1
  s_waitcnt lgkmcnt(0)

  ; th = t * hc + h -> s24
  s_mul_i32    s24, s3,  s16
  s_add_u32    s24, s24, s2
  s_lshl_b32   s25, s24, 2
  s_load_b32   s26, s[8:9], s25           ; inj[h, t]

  ; r, r_dst, xn_dst += th * 8192
  s_lshl_b32   s28, s24, 13
  s_lshr_b32   s29, s24, 19
  s_add_u32    s4,  s4,  s28
  s_addc_u32   s5,  s5,  s29
  s_add_u32    s12, s12, s28
  s_addc_u32   s13, s13, s29
  s_add_u32    s14, s14, s28
  s_addc_u32   s15, s15, s29

  ; y += t * 8192
  s_lshl_b32   s28, s3,  13
  s_lshr_b32   s29, s3,  19
  s_add_u32    s6,  s6,  s28
  s_addc_u32   s7,  s7,  s29

  ; w_norm += h * w_nb1
  s_mul_i32    s28, s2,  s20
  s_mul_hi_u32 s29, s2,  s20
  s_add_u32    s10, s10, s28
  s_addc_u32   s11, s11, s29

  v_lshlrev_b32_e32 v3,  4, v0            ; tid * 16 (0..4080)
  v_add_nc_u32_e32  v14, 4096, v3
  global_load_b128  v[4:7],   v3,  s[4:5]   ; r[0..3]
  global_load_b128  v[8:11],  v14, s[4:5]   ; r[4..7]
  global_load_b128  v[16:19], v3,  s[6:7]   ; y[0..3]
  global_load_b128  v[20:23], v14, s[6:7]   ; y[4..7]
  global_load_b128  v[24:27], v3,  s[10:11] ; w_norm[0..3]
  global_load_b128  v[28:31], v14, s[10:11] ; w_norm[4..7]

  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v2, s26
  v_mul_f32_e32 v2, s17, v2
  v_mul_f32_e32 v2, 0xbfb8aa3b, v2
  v_exp_f32_e32 v2, v2
  v_add_f32_e32 v2, 0x3f800000, v2
  v_rcp_f32_e32 v2, v2
  v_mul_f32_e32 v2, s18, v2               ; w_h = s2 * sigmoid(s1 * inj)

  s_waitcnt vmcnt(2)                      ; r and y ready; w_norm still in flight
  v_fmac_f32_e32 v4,  v16, v2
  v_fmac_f32_e32 v5,  v17, v2
  v_fmac_f32_e32 v6,  v18, v2
  v_fmac_f32_e32 v7,  v19, v2
  v_fmac_f32_e32 v8,  v20, v2
  v_fmac_f32_e32 v9,  v21, v2
  v_fmac_f32_e32 v10, v22, v2
  v_fmac_f32_e32 v11, v23, v2

  v_mul_f32_e32  v1, v4,  v4
  v_fmac_f32_e32 v1, v5,  v5
  v_fmac_f32_e32 v1, v6,  v6
  v_fmac_f32_e32 v1, v7,  v7
  v_fmac_f32_e32 v1, v8,  v8
  v_fmac_f32_e32 v1, v9,  v9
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
  s_cbranch_execz .Lhcrn_sk
  v_lshrrev_b32_e32 v13, 5, v0
  v_lshlrev_b32_e32 v13, 2, v13
  ds_store_b32 v13, v1
  s_waitcnt lgkmcnt(0)
.Lhcrn_sk:
  s_mov_b32 exec_lo, s33
  s_barrier

  v_mov_b32_e32 v13, 0
  ds_load_b128 v[16:19], v13
  ds_load_b128 v[20:23], v13 offset:16
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v16, v16, v17
  v_add_f32_e32 v18, v18, v19
  v_add_f32_e32 v20, v20, v21
  v_add_f32_e32 v22, v22, v23
  v_add_f32_e32 v16, v16, v18
  v_add_f32_e32 v20, v20, v22
  v_add_f32_e32 v1,  v16, v20
  v_mul_f32_e32 v1,  0x3a000000, v1       ; * (1 / 2048.0f)
  v_add_f32_e32 v1,  s19, v1              ; + eps
  v_rsq_f32_e32 v15, v1                   ; inv_rms

  ; Store r_dst before normalizing v[4:11]
  global_store_b128 v3,  v[4:7],  s[12:13]
  global_store_b128 v14, v[8:11], s[12:13]

  s_waitcnt vmcnt(0)                      ; w_norm ready
  v_mul_f32_e32 v4,  v4,  v15
  v_mul_f32_e32 v5,  v5,  v15
  v_mul_f32_e32 v6,  v6,  v15
  v_mul_f32_e32 v7,  v7,  v15
  v_mul_f32_e32 v8,  v8,  v15
  v_mul_f32_e32 v9,  v9,  v15
  v_mul_f32_e32 v10, v10, v15
  v_mul_f32_e32 v11, v11, v15
  v_mul_f32_e32 v4,  v4,  v24
  v_mul_f32_e32 v5,  v5,  v25
  v_mul_f32_e32 v6,  v6,  v26
  v_mul_f32_e32 v7,  v7,  v27
  v_mul_f32_e32 v8,  v8,  v28
  v_mul_f32_e32 v9,  v9,  v29
  v_mul_f32_e32 v10, v10, v30
  v_mul_f32_e32 v11, v11, v31
  global_store_b128 v3,  v[4:7],  s[14:15]
  global_store_b128 v14, v[8:11], s[14:15]
  s_load_b64   s[22:23], s[0:1], 0x48     ; q8_va (bit 0 = q8_pq128 mode)
  s_waitcnt lgkmcnt(0)
  s_or_b32     s28, s22, s23
  s_cmp_eq_u32 s28, 0
  s_cbranch_scc1 .Lhcrn_done
  s_bitcmp1_b32 s22, 0
  s_cbranch_scc1 .Lhcrn_pq
  ; q8_va += th * 3072 (64 blocks * 48 bytes per stream)
  s_mul_i32    s28, s24, 3072
  s_mul_hi_u32 s29, s24, 3072
  s_add_u32    s22, s22, s28
  s_addc_u32   s23, s23, s29
  ; v_qoff0 = (v0 >> 3) * 48 + (v0 & 7) * 4 -> v22; v_qoff1 = v22 + 1536 -> v23
  v_lshrrev_b32_e32 v22, 3, v0
  v_mul_lo_u32      v22, v22, 48
  v_and_b32_e32     v23, 7, v0
  v_lshl_add_u32    v22, v23, 2, v22
  v_add_nc_u32_e32  v23, 1536, v22
  s_mov_b32 s26, 0x7fffffff
  s_mov_b32 s27, 0x3c010204
  s_mov_b32 s28, 0x42fe0000
  s_mov_b32 s29, -127
  s_mov_b32 s30, 127
  v_and_b32_e32 v16, s26, v4
  v_and_b32_e32 v17, s26, v5
  v_max_f32_e32 v16, v16, v17
  v_and_b32_e32 v17, s26, v6
  v_max_f32_e32 v16, v16, v17
  v_and_b32_e32 v17, s26, v7
  v_max_f32_e32 v16, v16, v17
  ds_swizzle_b32 v17, v16 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v16, v16, v17
  ds_swizzle_b32 v17, v16 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v16, v16, v17
  ds_swizzle_b32 v17, v16 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v16, v16, v17
  v_mul_f32_e32 v18, s27, v16
  v_rcp_f32_e32 v17, v16
  v_mul_f32_e32 v17, s28, v17
  v_cmp_lt_f32_e32 vcc_lo, 0, v16
  v_cndmask_b32_e32 v17, 0, v17, vcc_lo
  v_mul_f32_e32 v4,   v4,   v17
  v_mul_f32_e32 v5, v5, v17
  v_mul_f32_e32 v6, v6, v17
  v_mul_f32_e32 v7, v7, v17
  v_rndne_f32_e32 v4,   v4
  v_rndne_f32_e32 v5, v5
  v_rndne_f32_e32 v6, v6
  v_rndne_f32_e32 v7, v7
  v_cvt_i32_f32_e32 v4,   v4
  v_cvt_i32_f32_e32 v5, v5
  v_cvt_i32_f32_e32 v6, v6
  v_cvt_i32_f32_e32 v7, v7
  v_min_i32_e32 v4,   s30, v4
  v_min_i32_e32 v5, s30, v5
  v_min_i32_e32 v6, s30, v6
  v_min_i32_e32 v7, s30, v7
  v_max_i32_e32 v4,   s29, v4
  v_max_i32_e32 v5, s29, v5
  v_max_i32_e32 v6, s29, v6
  v_max_i32_e32 v7, s29, v7
  v_and_b32_e32 v19, 0xff, v4
  v_and_b32_e32 v20, 0xff, v5
  v_lshl_or_b32 v19, v20, 8,  v19
  v_and_b32_e32 v20, 0xff, v6
  v_lshl_or_b32 v19, v20, 16, v19
  v_and_b32_e32 v20, 0xff, v7
  v_lshl_or_b32 v19, v20, 24, v19
  global_store_b32 v22, v19, s[22:23]
  v_add_nc_u32_e32 v19, v4,   v5
  v_add_nc_u32_e32 v20, v6, v7
  v_add_nc_u32_e32 v19, v19,   v20
  ds_swizzle_b32 v20, v19 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32 v19, v19, v20
  ds_swizzle_b32 v20, v19 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32 v19, v19, v20
  v_cvt_f32_i32_e32 v19, v19
  v_mul_f32_e32 v19, v19, v18
  ds_swizzle_b32 v20, v19 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v21, v19, v20
  v_and_b32_e32 v16, 7, v0
  v_cmp_eq_u32_e32 vcc_lo, 0, v16
  s_and_saveexec_b32 s33, vcc_lo
  global_store_b128 v22, v[18:21], s[22:23] offset:32
  s_mov_b32 exec_lo, s33
  s_mov_b32 s26, 0x7fffffff
  s_mov_b32 s27, 0x3c010204
  s_mov_b32 s28, 0x42fe0000
  s_mov_b32 s29, -127
  s_mov_b32 s30, 127
  v_and_b32_e32 v16, s26, v8
  v_and_b32_e32 v17, s26, v9
  v_max_f32_e32 v16, v16, v17
  v_and_b32_e32 v17, s26, v10
  v_max_f32_e32 v16, v16, v17
  v_and_b32_e32 v17, s26, v11
  v_max_f32_e32 v16, v16, v17
  ds_swizzle_b32 v17, v16 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v16, v16, v17
  ds_swizzle_b32 v17, v16 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v16, v16, v17
  ds_swizzle_b32 v17, v16 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v16, v16, v17
  v_mul_f32_e32 v18, s27, v16
  v_rcp_f32_e32 v17, v16
  v_mul_f32_e32 v17, s28, v17
  v_cmp_lt_f32_e32 vcc_lo, 0, v16
  v_cndmask_b32_e32 v17, 0, v17, vcc_lo
  v_mul_f32_e32 v8,   v8,   v17
  v_mul_f32_e32 v9, v9, v17
  v_mul_f32_e32 v10, v10, v17
  v_mul_f32_e32 v11, v11, v17
  v_rndne_f32_e32 v8,   v8
  v_rndne_f32_e32 v9, v9
  v_rndne_f32_e32 v10, v10
  v_rndne_f32_e32 v11, v11
  v_cvt_i32_f32_e32 v8,   v8
  v_cvt_i32_f32_e32 v9, v9
  v_cvt_i32_f32_e32 v10, v10
  v_cvt_i32_f32_e32 v11, v11
  v_min_i32_e32 v8,   s30, v8
  v_min_i32_e32 v9, s30, v9
  v_min_i32_e32 v10, s30, v10
  v_min_i32_e32 v11, s30, v11
  v_max_i32_e32 v8,   s29, v8
  v_max_i32_e32 v9, s29, v9
  v_max_i32_e32 v10, s29, v10
  v_max_i32_e32 v11, s29, v11
  v_and_b32_e32 v19, 0xff, v8
  v_and_b32_e32 v20, 0xff, v9
  v_lshl_or_b32 v19, v20, 8,  v19
  v_and_b32_e32 v20, 0xff, v10
  v_lshl_or_b32 v19, v20, 16, v19
  v_and_b32_e32 v20, 0xff, v11
  v_lshl_or_b32 v19, v20, 24, v19
  global_store_b32 v23, v19, s[22:23]
  v_add_nc_u32_e32 v19, v8,   v9
  v_add_nc_u32_e32 v20, v10, v11
  v_add_nc_u32_e32 v19, v19,   v20
  ds_swizzle_b32 v20, v19 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32 v19, v19, v20
  ds_swizzle_b32 v20, v19 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32 v19, v19, v20
  v_cvt_f32_i32_e32 v19, v19
  v_mul_f32_e32 v19, v19, v18
  ds_swizzle_b32 v20, v19 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v21, v19, v20
  v_and_b32_e32 v16, 7, v0
  v_cmp_eq_u32_e32 vcc_lo, 0, v16
  s_and_saveexec_b32 s33, vcc_lo
  global_store_b128 v23, v[18:21], s[22:23] offset:32
  s_mov_b32 exec_lo, s33
  s_branch .Lhcrn_done
.Lhcrn_pq:
  s_and_b32    s22, s22, -2
  s_mul_i32    s28, s24, 2304             ; 16 blocks * 144 B per stream
  s_mul_hi_u32 s29, s24, 2304
  s_add_u32    s22, s22, s28
  s_addc_u32   s23, s23, s29
  v_and_b32_e32     v16, 31, v0           ; lane (0..31)
  v_lshrrev_b32_e32 v14, 5,  v0           ; wave (0..7)
  v_mul_lo_u32      v14, v14, 144
  v_lshl_add_u32    v14, v16, 2, v14      ; v_off0 = wave*144 + lane*4
  v_add_nc_u32_e32  v15, 1152, v14        ; v_off1 = (wave+8)*144 + lane*4
)ASM";
    emit_fwht128_q8_pq_contig(s, 4, 5, 6, 7, 18, 14, 16, 22, 26);
    emit_fwht128_q8_pq_contig(s, 8, 9, 10, 11, 18, 15, 16, 22, 26);
    s += R"ASM(.Lhcrn_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================

    // =========================================================================
    // hc_up_gate_mean_q4_K: fused MUL_MAT(w_up Q4_K [256, 4*n_embd], lo) +
    //   SIGMOID + MUL(xn) + RESHAPE + DSV4_MOE_WSUM (5 nodes -> 1 kernel!)
    //   Zero-LDS WG=128 (4 waves x 2 outputs = 8 outputs/WG), s_load_b128 headers.
    // =========================================================================
    s += R"ASM(
.kernel hc_up_gate_mean_q4_K
  .workgroup_id x y
  .vgprs 48
  .sgprs 64
  .lds 0
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  s_load_b128 s[8:11],  s[0:1], 0x0       ; w_up_va, lo_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; xn_va, w_va
  s_load_b64  s[30:31], s[0:1], 0x20      ; dst_va
  s_load_b128 s[16:19], s[0:1], 0x28      ; n_embd(16), nb01(17), lo_nb1(18), xn_nb1(19)
  s_load_b64  s[20:21], s[0:1], 0x38      ; dst_nb1(20), w_nb1(21)
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2,  3
  s_lshl_b32   s29, s29, 1
  s_add_u32    s28, s28, s29              ; j0
  s_cmp_ge_u32 s28, s16
  s_cbranch_scc1 .Lhcugmq4_exit

  ; lo_ptr -> s[34:35], load all 256 floats of lo into v[12:19] in Q4_K lane order!
  s_mul_i32    s32, s3, s18
  s_mul_hi_u32 s33, s3, s18
  s_add_u32    s34, s10, s32
  s_addc_u32   s35, s11, s33

  v_lshrrev_b32_e32 v27, 3,  v0           ; g = lane >> 3
  v_and_b32_e32     v26, 1,  v27
  v_lshlrev_b32_e32 v26, 4,  v26          ; sh = (g & 1) * 16
  v_and_b32_e32     v7,  7,  v0
  v_lshlrev_b32_e32 v7,  2,  v7
  v_lshlrev_b32_e32 v5,  6,  v27
  v_add_nc_u32_e32  v5,  v5, v7
  v_lshlrev_b32_e32 v5,  2,  v5           ; x_lo off
  global_load_b128  v[12:15], v5, s[34:35]
  global_load_b128  v[16:19], v5, s[34:35] offset:128

  ; w_ptr -> s[44:45], preload w[0..3] into s[40:43]
  s_mul_i32    s32, s3, s21
  s_mul_hi_u32 s33, s3, s21
  s_add_u32    s44, s14, s32
  s_addc_u32   s45, s15, s33
  s_load_b128  s[40:43], s[44:45], 0x0

  ; xn_ptr -> s[22:23]
  s_mul_i32    s32, s3, s19
  s_mul_hi_u32 s33, s3, s19
  s_add_u32    s22, s12, s32
  s_addc_u32   s23, s13, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s22, s22, s32
  s_addc_u32   s23, s23, s33

  ; dst_ptr -> s[30:31]
  s_mul_i32    s32, s3, s20
  s_mul_hi_u32 s33, s3, s20
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  ; 4 stream row pointers for j0 -> s[8:9], s[10:11], s[12:13], s[14:15]
  s_mul_i32    s32, s28, s17
  s_mul_hi_u32 s33, s28, s17
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
  s_mul_i32    s38, s16, s17
  s_mul_hi_u32 s39, s16, s17
  s_add_u32    s10, s8,  s38
  s_addc_u32   s11, s9,  s39
  s_add_u32    s12, s10, s38
  s_addc_u32   s13, s11, s39
  s_add_u32    s14, s12, s38
  s_addc_u32   s15, s13, s39

  v_lshlrev_b32_e32 v6, 2, v0
  v_add_nc_u32_e32  v6, 16, v6            ; qs_off = 16 + lane*4

  ; Issue ALL 8 qs loads (j0 + j0+1 across 4 streams) + pass 0 headers!
  s_load_b128      s[48:51], s[8:9],   0x0
  s_load_b128      s[52:55], s[10:11], 0x0
  s_load_b128      s[56:59], s[12:13], 0x0
  s_load_b128      s[60:63], s[14:15], 0x0
  global_load_b32  v20, v6, s[8:9]
  global_load_b32  v21, v6, s[10:11]
  global_load_b32  v22, v6, s[12:13]
  global_load_b32  v23, v6, s[14:15]
  global_load_b32  v24, v6, s[8:9]   offset:144
  global_load_b32  v25, v6, s[10:11] offset:144
  global_load_b32  v32, v6, s[12:13] offset:144
  global_load_b32  v33, v6, s[14:15] offset:144

  ; Wait for lo v[12:19] (8 qs loads remain in flight!) -> compute sum_lo(v34), sum_hi(v35)
  s_waitcnt vmcnt(8)
  v_add_f32_e32 v34, v12, v13
  v_add_f32_e32 v28, v14, v15
  v_add_f32_e32 v34, v34, v28
  v_add_f32_e32 v35, v16, v17
  v_add_f32_e32 v28, v18, v19
  v_add_f32_e32 v35, v35, v28
  s_waitcnt lgkmcnt(0)
)ASM";
    const int acc_reg[2][4] = { { 1, 2, 3, 4 }, { 8, 9, 10, 11 } };
    const int vq_reg[2][4]  = { { 20, 21, 22, 23 }, { 24, 25, 32, 33 } };
    const int wm_cnt[2][4]  = { { 7, 6, 5, 4 }, { 3, 2, 1, 0 } };
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1) {
            s += "  s_load_b128 s[48:51], s[8:9],   0x90\n"
                 "  s_load_b128 s[52:55], s[10:11], 0x90\n"
                 "  s_load_b128 s[56:59], s[12:13], 0x90\n"
                 "  s_load_b128 s[60:63], s[14:15], 0x90\n"
                 "  s_waitcnt lgkmcnt(0)\n";
        }
        for (int r = 0; r < 4; ++r) {
            int hs = 48 + r * 4;
            int vq = vq_reg[pass][r];
            int va = acc_reg[pass][r];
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
                "  v_mul_f32_e32     v28, v46, v12\n"
                "  v_bfe_u32         v46, v%d, 8,  4\n"
                "  v_cvt_f32_u32_e32 v46, v46\n"
                "  v_fmac_f32_e32    v28, v46, v13\n"
                "  v_bfe_u32         v46, v%d, 16, 4\n"
                "  v_cvt_f32_u32_e32 v46, v46\n"
                "  v_fmac_f32_e32    v28, v46, v14\n"
                "  v_bfe_u32         v46, v%d, 24, 4\n"
                "  v_cvt_f32_u32_e32 v46, v46\n"
                "  v_fmac_f32_e32    v28, v46, v15\n"
                "  v_bfe_u32         v46, v%d, 4,  4\n"
                "  v_cvt_f32_u32_e32 v46, v46\n"
                "  v_mul_f32_e32     v29, v46, v16\n"
                "  v_bfe_u32         v46, v%d, 12, 4\n"
                "  v_cvt_f32_u32_e32 v46, v46\n"
                "  v_fmac_f32_e32    v29, v46, v17\n"
                "  v_bfe_u32         v46, v%d, 20, 4\n"
                "  v_cvt_f32_u32_e32 v46, v46\n"
                "  v_fmac_f32_e32    v29, v46, v18\n"
                "  v_lshrrev_b32_e32 v46, 28,  v%d\n"
                "  v_cvt_f32_u32_e32 v46, v46\n"
                "  v_fmac_f32_e32    v29, v46, v19\n"
                "  v_mul_f32_e32     v%d, v42, v28\n"
                "  v_fmac_f32_e32    v%d, v44, v29\n"
                "  v_mul_f32_e32     v46, v43, v34\n"
                "  v_fmac_f32_e32    v46, v45, v35\n"
                "  v_sub_f32_e32     v%d, v%d, v46\n",
                wm_cnt[pass][r], hs, hs+1, hs+2, hs+3,
                vq, vq, vq, vq, vq, vq, vq, vq,
                va, va, va, va);
            s += rb;
        }
    }
    static const char * kSwQ4[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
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
            kSwQ4[step], kSwQ4[step], kSwQ4[step], kSwQ4[step],
            kSwQ4[step], kSwQ4[step], kSwQ4[step], kSwQ4[step]);
        s += sbuf;
    }
    s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lhcugmq4_exit

  s_lshl_b32        s25, s16, 2
  v_mov_b32_e32     v36, 0
  v_mov_b32_e32     v37, s25
  v_lshlrev_b32_e32 v38, 1, v37
  v_add_nc_u32_e32  v39, v38, v37
  global_load_b64   v[20:21], v36, s[22:23]
  global_load_b64   v[22:23], v37, s[22:23]
  global_load_b64   v[24:25], v38, s[22:23]
  global_load_b64   v[26:27], v39, s[22:23]

  v_mul_f32_e32 v1,  0xbfb8aa3b, v1
  v_mul_f32_e32 v2,  0xbfb8aa3b, v2
  v_mul_f32_e32 v3,  0xbfb8aa3b, v3
  v_mul_f32_e32 v4,  0xbfb8aa3b, v4
  v_mul_f32_e32 v8,  0xbfb8aa3b, v8
  v_mul_f32_e32 v9,  0xbfb8aa3b, v9
  v_mul_f32_e32 v10, 0xbfb8aa3b, v10
  v_mul_f32_e32 v11, 0xbfb8aa3b, v11
  v_exp_f32_e32 v1,  v1
  v_exp_f32_e32 v2,  v2
  v_exp_f32_e32 v3,  v3
  v_exp_f32_e32 v4,  v4
  v_exp_f32_e32 v8,  v8
  v_exp_f32_e32 v9,  v9
  v_exp_f32_e32 v10, v10
  v_exp_f32_e32 v11, v11
  v_add_f32_e32 v1,  0x3f800000, v1
  v_add_f32_e32 v2,  0x3f800000, v2
  v_add_f32_e32 v3,  0x3f800000, v3
  v_add_f32_e32 v4,  0x3f800000, v4
  v_add_f32_e32 v8,  0x3f800000, v8
  v_add_f32_e32 v9,  0x3f800000, v9
  v_add_f32_e32 v10, 0x3f800000, v10
  v_add_f32_e32 v11, 0x3f800000, v11
  v_rcp_f32_e32 v1,  v1
  v_rcp_f32_e32 v2,  v2
  v_rcp_f32_e32 v3,  v3
  v_rcp_f32_e32 v4,  v4
  v_rcp_f32_e32 v8,  v8
  v_rcp_f32_e32 v9,  v9
  v_rcp_f32_e32 v10, v10
  v_rcp_f32_e32 v11, v11
  v_mul_f32_e32 v1,  s40, v1
  v_mul_f32_e32 v2,  s41, v2
  v_mul_f32_e32 v3,  s42, v3
  v_mul_f32_e32 v4,  s43, v4
  v_mul_f32_e32 v8,  s40, v8
  v_mul_f32_e32 v9,  s41, v9
  v_mul_f32_e32 v10, s42, v10
  v_mul_f32_e32 v11, s43, v11

  s_waitcnt vmcnt(0)
  v_mul_f32_e32  v28, v1,  v20
  v_fmac_f32_e32 v28, v2,  v22
  v_fmac_f32_e32 v28, v3,  v24
  v_fmac_f32_e32 v28, v4,  v26
  v_mul_f32_e32  v29, v8,  v21
  v_fmac_f32_e32 v29, v9,  v23
  v_fmac_f32_e32 v29, v10, v25
  v_fmac_f32_e32 v29, v11, v27
  global_store_b64 v36, v[28:29], s[30:31]
.Lhcugmq4_exit:
  s_endpgm
.end_kernel
)ASM";

    // hc_up_gate_mean_q8_0: fused MUL_MAT(w_up Q8_0 [256, 4*n_embd], lo) +
    //   SIGMOID + MUL(xn) + RESHAPE + DSV4_MOE_WSUM (5 nodes -> 1 kernel!)
    //   Zero-LDS WG=128 (4 waves x 2 outputs = 8 outputs/WG).
    //   grid = { ceil(n_embd/8), nt, 1 }, wg = { 128, 1, 1 }, lds = 0.
    // =========================================================================
    s += R"ASM(
.kernel hc_up_gate_mean_q8_0
  .workgroup_id x y
  .vgprs 44
  .sgprs 56
  .lds 0
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  s_load_b128 s[8:11],  s[0:1], 0x0       ; w_up_va, lo_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; xn_va, w_va
  s_load_b64  s[30:31], s[0:1], 0x20      ; dst_va
  s_load_b128 s[16:19], s[0:1], 0x28      ; n_embd(16), nb01(17), lo_nb1(18), xn_nb1(19)
  s_load_b64  s[20:21], s[0:1], 0x38      ; dst_nb1(20), w_nb1(21)
  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id (0..3)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2,  3                ; wg_x * 8
  s_lshl_b32   s29, s29, 1                ; wave_id * 2
  s_add_u32    s28, s28, s29              ; j0
  s_cmp_ge_u32 s28, s16
  s_cbranch_scc1 .Lhcugm_exit

  ; lo_ptr = lo_va + m * lo_nb1 -> s[34:35]
  s_mul_i32    s32, s3, s18
  s_mul_hi_u32 s33, s3, s18
  s_add_u32    s34, s10, s32
  s_addc_u32   s35, s11, s33

  ; Issue ALL 256 floats of lo ONCE into v[12:19]
  v_lshlrev_b32_e32 v5, 4, v0
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_b128 v[16:19], v5, s[34:35] offset:512

  ; w_ptr = w_va + m * w_nb1 -> s[44:45], preload w[0..3] into s[40:43]
  s_mul_i32    s32, s3, s21
  s_mul_hi_u32 s33, s3, s21
  s_add_u32    s44, s14, s32
  s_addc_u32   s45, s15, s33
  s_load_b128  s[40:43], s[44:45], 0x0

  ; xn_ptr = xn_va + m * xn_nb1 + j0 * 4 -> s[22:23]
  s_mul_i32    s32, s3, s19
  s_mul_hi_u32 s33, s3, s19
  s_add_u32    s22, s12, s32
  s_addc_u32   s23, s13, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s22, s22, s32
  s_addc_u32   s23, s23, s33

  ; dst_ptr = dst_va + m * dst_nb1 + j0 * 4 -> s[30:31]
  s_mul_i32    s32, s3, s20
  s_mul_hi_u32 s33, s3, s20
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  ; row_base = w_up_va + j0 * nb01 -> s[36:37]
  s_mul_i32    s32, s28, s17
  s_mul_hi_u32 s33, s28, s17
  s_add_u32    s36, s8,  s32
  s_addc_u32   s37, s9,  s33

  ; stream_stride = n_embd * nb01 -> s[38:39]
  s_mul_i32    s38, s16, s17
  s_mul_hi_u32 s39, s16, s17

  ; Q8_0 byte offsets: d_off -> v6, q_off -> v7
  v_lshrrev_b32_e32 v36, 3, v0
  v_and_b32_e32     v37, 7, v0
  v_mul_lo_u32      v6,  v36, 34
  v_lshlrev_b32_e32 v7,  2, v37
  v_add_nc_u32_e32  v7,  2, v7
  v_add_nc_u32_e32  v7,  v6, v7
)ASM";
    // Software-pipelined 2-pass Q8_0: overlap pass=1 (j0+1) loads with pass=0 (j0) ALU
    s += R"ASM(  s_mov_b32    s8,  s36
  s_mov_b32    s9,  s37
  s_add_u32    s10, s8,  s38
  s_addc_u32   s11, s9,  s39
  s_add_u32    s12, s10, s38
  s_addc_u32   s13, s11, s39
  s_add_u32    s14, s12, s38
  s_addc_u32   s15, s13, s39
  s_add_u32    s48, s8,  s17
  s_addc_u32   s49, s9,  0
  s_add_u32    s50, s10, s17
  s_addc_u32   s51, s11, 0
  s_add_u32    s52, s12, s17
  s_addc_u32   s53, s13, 0
  s_add_u32    s54, s14, s17
  s_addc_u32   s55, s15, 0
  global_load_u16 v20, v6, s[8:9]
  global_load_b32 v21, v7, s[8:9]
  global_load_u16 v22, v6, s[8:9]   offset:136
  global_load_b32 v23, v7, s[8:9]   offset:136
  global_load_u16 v24, v6, s[10:11]
  global_load_b32 v25, v7, s[10:11]
  global_load_u16 v26, v6, s[10:11] offset:136
  global_load_b32 v27, v7, s[10:11] offset:136
  global_load_u16 v28, v6, s[12:13]
  global_load_b32 v29, v7, s[12:13]
  global_load_u16 v30, v6, s[12:13] offset:136
  global_load_b32 v31, v7, s[12:13] offset:136
  global_load_u16 v32, v6, s[14:15]
  global_load_b32 v33, v7, s[14:15]
  global_load_u16 v34, v6, s[14:15] offset:136
  global_load_b32 v35, v7, s[14:15] offset:136
)ASM";
    const int acc_base[2] = { 1, 8 };
    for (int pass = 0; pass < 2; ++pass) {
        for (int r = 0; r < 4; ++r) {
            int vd0 = 20 + r * 4;
            int vq0 = vd0 + 1;
            int vd1 = vd0 + 2;
            int vq1 = vd0 + 3;
            int va  = acc_base[pass] + r;
            int wcnt = (pass == 0) ? 12 : (12 - r * 4);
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
                wcnt,
                vd0, vq0, vq0, vq0, vq0, va,
                vd1, vq1, vq1, vq1, vq1, va);
            s += rbuf;
            if (pass == 0) {
                int sp = 48 + r * 2;
                char pbuf[256];
                std::snprintf(pbuf, sizeof(pbuf),
                    "  global_load_u16 v%d, v6, s[%d:%d]\n"
                    "  global_load_b32 v%d, v7, s[%d:%d]\n"
                    "  global_load_u16 v%d, v6, s[%d:%d] offset:136\n"
                    "  global_load_b32 v%d, v7, s[%d:%d] offset:136\n",
                    vd0, sp, sp + 1,
                    vq0, sp, sp + 1,
                    vd1, sp, sp + 1,
                    vq1, sp, sp + 1);
                s += pbuf;
            }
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
  s_cbranch_execz .Lhcugm_exit

  s_lshl_b32        s25, s16, 2           ; n_embd * 4
  v_mov_b32_e32     v36, 0
  v_mov_b32_e32     v37, s25
  v_lshlrev_b32_e32 v38, 1, v37
  v_add_nc_u32_e32  v39, v38, v37
  global_load_b64   v[20:21], v36, s[22:23] ; xn[j0..j1, c=0]
  global_load_b64   v[22:23], v37, s[22:23] ; xn[j0..j1, c=1]
  global_load_b64   v[24:25], v38, s[22:23] ; xn[j0..j1, c=2]
  global_load_b64   v[26:27], v39, s[22:23] ; xn[j0..j1, c=3]
  s_waitcnt lgkmcnt(0)                    ; w[0..3] in s[40:43]

  v_mul_f32_e32 v1,  0xbfb8aa3b, v1
  v_mul_f32_e32 v2,  0xbfb8aa3b, v2
  v_mul_f32_e32 v3,  0xbfb8aa3b, v3
  v_mul_f32_e32 v4,  0xbfb8aa3b, v4
  v_mul_f32_e32 v8,  0xbfb8aa3b, v8
  v_mul_f32_e32 v9,  0xbfb8aa3b, v9
  v_mul_f32_e32 v10, 0xbfb8aa3b, v10
  v_mul_f32_e32 v11, 0xbfb8aa3b, v11
  v_exp_f32_e32 v1,  v1
  v_exp_f32_e32 v2,  v2
  v_exp_f32_e32 v3,  v3
  v_exp_f32_e32 v4,  v4
  v_exp_f32_e32 v8,  v8
  v_exp_f32_e32 v9,  v9
  v_exp_f32_e32 v10, v10
  v_exp_f32_e32 v11, v11
  v_add_f32_e32 v1,  0x3f800000, v1
  v_add_f32_e32 v2,  0x3f800000, v2
  v_add_f32_e32 v3,  0x3f800000, v3
  v_add_f32_e32 v4,  0x3f800000, v4
  v_add_f32_e32 v8,  0x3f800000, v8
  v_add_f32_e32 v9,  0x3f800000, v9
  v_add_f32_e32 v10, 0x3f800000, v10
  v_add_f32_e32 v11, 0x3f800000, v11
  v_rcp_f32_e32 v1,  v1
  v_rcp_f32_e32 v2,  v2
  v_rcp_f32_e32 v3,  v3
  v_rcp_f32_e32 v4,  v4
  v_rcp_f32_e32 v8,  v8
  v_rcp_f32_e32 v9,  v9
  v_rcp_f32_e32 v10, v10
  v_rcp_f32_e32 v11, v11
  v_mul_f32_e32 v1,  s40, v1
  v_mul_f32_e32 v2,  s41, v2
  v_mul_f32_e32 v3,  s42, v3
  v_mul_f32_e32 v4,  s43, v4
  v_mul_f32_e32 v8,  s40, v8
  v_mul_f32_e32 v9,  s41, v9
  v_mul_f32_e32 v10, s42, v10
  v_mul_f32_e32 v11, s43, v11

  s_waitcnt vmcnt(0)
  v_mul_f32_e32  v28, v1,  v20
  v_fmac_f32_e32 v28, v2,  v22
  v_fmac_f32_e32 v28, v3,  v24
  v_fmac_f32_e32 v28, v4,  v26
  v_mul_f32_e32  v29, v8,  v21
  v_fmac_f32_e32 v29, v9,  v23
  v_fmac_f32_e32 v29, v10, v25
  v_fmac_f32_e32 v29, v11, v27
  global_store_b64 v36, v[28:29], s[30:31]
.Lhcugm_exit:
  s_endpgm
.end_kernel

; hc_up_gate_mean_bf16: fused MUL_MAT(w_up BF16 [256, 4*n_embd], lo) +
;   SIGMOID + MUL(xn) + RESHAPE + DSV4_MOE_WSUM (5 nodes -> 1 kernel!)
;   Zero-LDS WG=128 (4 waves x 2 outputs = 8 outputs/WG), 128-bit coalesced BF16 loads!
;   grid = { ceil(n_embd/8), nt, 1 }, wg = { 128, 1, 1 }, lds = 0.
.kernel hc_up_gate_mean_bf16
  .workgroup_id x y
  .vgprs 44
  .sgprs 56
  .lds 0
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  s_load_b128 s[8:11],  s[0:1], 0x0       ; w_up_va, lo_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; xn_va, w_va
  s_load_b64  s[30:31], s[0:1], 0x20      ; dst_va
  s_load_b128 s[16:19], s[0:1], 0x28      ; n_embd(16), nb01(17), lo_nb1(18), xn_nb1(19)
  s_load_b64  s[20:21], s[0:1], 0x38      ; dst_nb1(20), w_nb1(21)
  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id (0..3)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2,  3                ; wg_x * 8
  s_lshl_b32   s29, s29, 1                ; wave_id * 2
  s_add_u32    s28, s28, s29              ; j0
  s_cmp_ge_u32 s28, s16
  s_cbranch_scc1 .Lhcugmbf_exit

  ; lo_ptr = lo_va + m * lo_nb1 -> s[34:35]
  s_mul_i32    s32, s3, s18
  s_mul_hi_u32 s33, s3, s18
  s_add_u32    s34, s10, s32
  s_addc_u32   s35, s11, s33

  ; Issue ALL 256 floats of lo ONCE: lane t holds lo[8*t .. 8*t+7] in v[12:19]!
  v_lshlrev_b32_e32 v5, 5, v0             ; lane * 32 B (8 F32)
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_b128 v[16:19], v5, s[34:35] offset:16

  ; w_ptr = w_va + m * w_nb1 -> s[44:45], preload w[0..3] into s[40:43]
  s_mul_i32    s32, s3, s21
  s_mul_hi_u32 s33, s3, s21
  s_add_u32    s44, s14, s32
  s_addc_u32   s45, s15, s33
  s_load_b128  s[40:43], s[44:45], 0x0

  ; xn_ptr = xn_va + m * xn_nb1 + j0 * 4 -> s[22:23]
  s_mul_i32    s32, s3, s19
  s_mul_hi_u32 s33, s3, s19
  s_add_u32    s22, s12, s32
  s_addc_u32   s23, s13, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s22, s22, s32
  s_addc_u32   s23, s23, s33

  ; dst_ptr = dst_va + m * dst_nb1 + j0 * 4 -> s[30:31]
  s_mul_i32    s32, s3, s20
  s_mul_hi_u32 s33, s3, s20
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  ; row_base = w_up_va + j0 * nb01 -> s[36:37]
  s_mul_i32    s32, s28, s17
  s_mul_hi_u32 s33, s28, s17
  s_add_u32    s36, s8,  s32
  s_addc_u32   s37, s9,  s33

  ; stream_stride = n_embd * nb01 -> s[38:39]
  s_mul_i32    s38, s16, s17
  s_mul_hi_u32 s39, s16, s17

  ; BF16 byte offset: lane * 16 B (8 BF16 = 4 u32)
  v_lshlrev_b32_e32 v6, 4, v0
  s_mov_b32    s8,  s36
  s_mov_b32    s9,  s37
  s_add_u32    s10, s8,  s38
  s_addc_u32   s11, s9,  s39
  s_add_u32    s12, s10, s38
  s_addc_u32   s13, s11, s39
  s_add_u32    s14, s12, s38
  s_addc_u32   s15, s13, s39
  s_add_u32    s48, s8,  s17
  s_addc_u32   s49, s9,  0
  s_add_u32    s50, s10, s17
  s_addc_u32   s51, s11, 0
  s_add_u32    s52, s12, s17
  s_addc_u32   s53, s13, 0
  s_add_u32    s54, s14, s17
  s_addc_u32   s55, s15, 0
  global_load_b128 v[20:23], v6, s[8:9]
  global_load_b128 v[24:27], v6, s[10:11]
  global_load_b128 v[28:31], v6, s[12:13]
  global_load_b128 v[32:35], v6, s[14:15]
)ASM";
    {
        // Replace initial 4 loads with NT hint on GFX12 via helper emission below
        const std::string nt_str(q8_nt);
        if (!nt_str.empty()) {
            const std::string needle =
                "  global_load_b128 v[20:23], v6, s[8:9]\n"
                "  global_load_b128 v[24:27], v6, s[10:11]\n"
                "  global_load_b128 v[28:31], v6, s[12:13]\n"
                "  global_load_b128 v[32:35], v6, s[14:15]\n";
            const size_t pos = s.rfind(needle);
            if (pos != std::string::npos) {
                s.replace(pos, needle.size(),
                    "  global_load_b128 v[20:23], v6, s[8:9]" + nt_str + "\n"
                    "  global_load_b128 v[24:27], v6, s[10:11]" + nt_str + "\n"
                    "  global_load_b128 v[28:31], v6, s[12:13]" + nt_str + "\n"
                    "  global_load_b128 v[32:35], v6, s[14:15]" + nt_str + "\n");
            }
        }
        const int bf_acc_base[2] = { 1, 8 };
        for (int pass = 0; pass < 2; ++pass) {
            for (int r = 0; r < 4; ++r) {
                int vb  = 20 + r * 4;
                int va  = bf_acc_base[pass] + r;
                int wcnt = (pass == 0) ? 3 : (3 - r);
                char rbuf[1536];
                std::snprintf(rbuf, sizeof(rbuf),
                    "  s_waitcnt vmcnt(%d)\n"
                    "  v_lshlrev_b32_e32 v36, 16, v%d\n"
                    "  v_and_b32_e32     v37, 0xffff0000, v%d\n"
                    "  v_mul_f32_e32     v%d, v36, v12\n"
                    "  v_fmac_f32_e32    v%d, v37, v13\n"
                    "  v_lshlrev_b32_e32 v36, 16, v%d\n"
                    "  v_and_b32_e32     v37, 0xffff0000, v%d\n"
                    "  v_fmac_f32_e32    v%d, v36, v14\n"
                    "  v_fmac_f32_e32    v%d, v37, v15\n"
                    "  v_lshlrev_b32_e32 v36, 16, v%d\n"
                    "  v_and_b32_e32     v37, 0xffff0000, v%d\n"
                    "  v_fmac_f32_e32    v%d, v36, v16\n"
                    "  v_fmac_f32_e32    v%d, v37, v17\n"
                    "  v_lshlrev_b32_e32 v36, 16, v%d\n"
                    "  v_and_b32_e32     v37, 0xffff0000, v%d\n"
                    "  v_fmac_f32_e32    v%d, v36, v18\n"
                    "  v_fmac_f32_e32    v%d, v37, v19\n",
                    wcnt,
                    vb + 0, vb + 0, va, va,
                    vb + 1, vb + 1, va, va,
                    vb + 2, vb + 2, va, va,
                    vb + 3, vb + 3, va, va);
                s += rbuf;
                if (pass == 0) {
                    int ps = 48 + r * 2;
                    char pbuf[160];
                    std::snprintf(pbuf, sizeof(pbuf),
                        "  global_load_b128 v[%d:%d], v6, s[%d:%d]%s\n",
                        vb, vb + 3, ps, ps + 1, q8_nt);
                    s += pbuf;
                }
            }
        }
        const char * kBfSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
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
                kBfSwiz[step], kBfSwiz[step], kBfSwiz[step], kBfSwiz[step],
                kBfSwiz[step], kBfSwiz[step], kBfSwiz[step], kBfSwiz[step]);
            s += sbuf;
        }
    }
    s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lhcugmbf_exit

  s_lshl_b32        s25, s16, 2           ; n_embd * 4
  v_mov_b32_e32     v36, 0
  v_mov_b32_e32     v37, s25
  v_lshlrev_b32_e32 v38, 1, v37
  v_add_nc_u32_e32  v39, v38, v37
  global_load_b64   v[20:21], v36, s[22:23] ; xn[j0..j1, c=0]
  global_load_b64   v[22:23], v37, s[22:23] ; xn[j0..j1, c=1]
  global_load_b64   v[24:25], v38, s[22:23] ; xn[j0..j1, c=2]
  global_load_b64   v[26:27], v39, s[22:23] ; xn[j0..j1, c=3]
  s_waitcnt lgkmcnt(0)                    ; w[0..3] in s[40:43]

  v_mul_f32_e32 v1,  0xbfb8aa3b, v1
  v_mul_f32_e32 v2,  0xbfb8aa3b, v2
  v_mul_f32_e32 v3,  0xbfb8aa3b, v3
  v_mul_f32_e32 v4,  0xbfb8aa3b, v4
  v_mul_f32_e32 v8,  0xbfb8aa3b, v8
  v_mul_f32_e32 v9,  0xbfb8aa3b, v9
  v_mul_f32_e32 v10, 0xbfb8aa3b, v10
  v_mul_f32_e32 v11, 0xbfb8aa3b, v11
  v_exp_f32_e32 v1,  v1
  v_exp_f32_e32 v2,  v2
  v_exp_f32_e32 v3,  v3
  v_exp_f32_e32 v4,  v4
  v_exp_f32_e32 v8,  v8
  v_exp_f32_e32 v9,  v9
  v_exp_f32_e32 v10, v10
  v_exp_f32_e32 v11, v11
  v_add_f32_e32 v1,  0x3f800000, v1
  v_add_f32_e32 v2,  0x3f800000, v2
  v_add_f32_e32 v3,  0x3f800000, v3
  v_add_f32_e32 v4,  0x3f800000, v4
  v_add_f32_e32 v8,  0x3f800000, v8
  v_add_f32_e32 v9,  0x3f800000, v9
  v_add_f32_e32 v10, 0x3f800000, v10
  v_add_f32_e32 v11, 0x3f800000, v11
  v_rcp_f32_e32 v1,  v1
  v_rcp_f32_e32 v2,  v2
  v_rcp_f32_e32 v3,  v3
  v_rcp_f32_e32 v4,  v4
  v_rcp_f32_e32 v8,  v8
  v_rcp_f32_e32 v9,  v9
  v_rcp_f32_e32 v10, v10
  v_rcp_f32_e32 v11, v11
  v_mul_f32_e32 v1,  s40, v1
  v_mul_f32_e32 v2,  s41, v2
  v_mul_f32_e32 v3,  s42, v3
  v_mul_f32_e32 v4,  s43, v4
  v_mul_f32_e32 v8,  s40, v8
  v_mul_f32_e32 v9,  s41, v9
  v_mul_f32_e32 v10, s42, v10
  v_mul_f32_e32 v11, s43, v11

  s_waitcnt vmcnt(0)
  v_mul_f32_e32  v28, v1,  v20
  v_fmac_f32_e32 v28, v2,  v22
  v_fmac_f32_e32 v28, v3,  v24
  v_fmac_f32_e32 v28, v4,  v26
  v_mul_f32_e32  v29, v8,  v21
  v_fmac_f32_e32 v29, v9,  v23
  v_fmac_f32_e32 v29, v10, v25
  v_fmac_f32_e32 v29, v11, v27
  global_store_b64 v36, v[28:29], s[30:31]
.Lhcugmbf_exit:
  s_endpgm
.end_kernel

; hc_up_gate_mean_bf16_q8_16out: fused BF16 HC_UP_GATE_MEAN + inline q8_16 output!
;   WG=256 (8 waves x 2 outputs = 16 outputs = 1 q8_16 block/WG), lds=64 B, gx=n_embd/16, gy=nt.
;   Eliminates 80 quantize_q8_16_f32 launches + 80 barriers/tok on Q8Dense models!
.kernel hc_up_gate_mean_bf16_q8_16out
  .workgroup_id x y
  .vgprs 44
  .sgprs 56
  .lds 64
  .kernarg_size 80
  .max_workgroup_size 256
  .arg by_value 0 80

  s_load_b128 s[8:11],  s[0:1], 0x0       ; w_up_va, lo_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; xn_va, w_va
  s_load_b64  s[30:31], s[0:1], 0x20      ; dst_va
  s_load_b128 s[16:19], s[0:1], 0x28      ; n_embd(16), nb01(17), lo_nb1(18), xn_nb1(19)
  s_load_b64  s[20:21], s[0:1], 0x38      ; dst_nb1(20), w_nb1(21)
  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id (0..7)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s27, v1             ; wave_id (SGPR)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2,  4                ; wg_x * 16
  s_lshl_b32   s29, s27, 1                ; wave_id * 2
  s_add_u32    s28, s28, s29              ; j0

  s_mul_i32    s32, s3, s18
  s_mul_hi_u32 s33, s3, s18
  s_add_u32    s34, s10, s32
  s_addc_u32   s35, s11, s33

  v_lshlrev_b32_e32 v5, 5, v0             ; lane * 32 B (8 F32)
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_b128 v[16:19], v5, s[34:35] offset:16

  s_mul_i32    s32, s3, s21
  s_mul_hi_u32 s33, s3, s21
  s_add_u32    s44, s14, s32
  s_addc_u32   s45, s15, s33
  s_load_b128  s[40:43], s[44:45], 0x0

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
  s_add_u32    s36, s8,  s32
  s_addc_u32   s37, s9,  s33

  s_mul_i32    s38, s16, s17
  s_mul_hi_u32 s39, s16, s17

  v_lshlrev_b32_e32 v6, 4, v0
  s_mov_b32    s8,  s36
  s_mov_b32    s9,  s37
  s_add_u32    s10, s8,  s38
  s_addc_u32   s11, s9,  s39
  s_add_u32    s12, s10, s38
  s_addc_u32   s13, s11, s39
  s_add_u32    s14, s12, s38
  s_addc_u32   s15, s13, s39
  s_add_u32    s48, s8,  s17
  s_addc_u32   s49, s9,  0
  s_add_u32    s50, s10, s17
  s_addc_u32   s51, s11, 0
  s_add_u32    s52, s12, s17
  s_addc_u32   s53, s13, 0
  s_add_u32    s54, s14, s17
  s_addc_u32   s55, s15, 0
)ASM";
    {
        const std::string nt_str(q8_nt);
        s += "  global_load_b128 v[20:23], v6, s[8:9]" + nt_str + "\n"
             "  global_load_b128 v[24:27], v6, s[10:11]" + nt_str + "\n"
             "  global_load_b128 v[28:31], v6, s[12:13]" + nt_str + "\n"
             "  global_load_b128 v[32:35], v6, s[14:15]" + nt_str + "\n";
        const int bf_acc_base[2] = { 1, 8 };
        for (int pass = 0; pass < 2; ++pass) {
            for (int r = 0; r < 4; ++r) {
                int vb  = 20 + r * 4;
                int va  = bf_acc_base[pass] + r;
                int wcnt = (pass == 0) ? 3 : (3 - r);
                char rbuf[1536];
                std::snprintf(rbuf, sizeof(rbuf),
                    "  s_waitcnt vmcnt(%d)\n"
                    "  v_lshlrev_b32_e32 v36, 16, v%d\n"
                    "  v_and_b32_e32     v37, 0xffff0000, v%d\n"
                    "  v_mul_f32_e32     v%d, v36, v12\n"
                    "  v_fmac_f32_e32    v%d, v37, v13\n"
                    "  v_lshlrev_b32_e32 v36, 16, v%d\n"
                    "  v_and_b32_e32     v37, 0xffff0000, v%d\n"
                    "  v_fmac_f32_e32    v%d, v36, v14\n"
                    "  v_fmac_f32_e32    v%d, v37, v15\n"
                    "  v_lshlrev_b32_e32 v36, 16, v%d\n"
                    "  v_and_b32_e32     v37, 0xffff0000, v%d\n"
                    "  v_fmac_f32_e32    v%d, v36, v16\n"
                    "  v_fmac_f32_e32    v%d, v37, v17\n"
                    "  v_lshlrev_b32_e32 v36, 16, v%d\n"
                    "  v_and_b32_e32     v37, 0xffff0000, v%d\n"
                    "  v_fmac_f32_e32    v%d, v36, v18\n"
                    "  v_fmac_f32_e32    v%d, v37, v19\n",
                    wcnt,
                    vb + 0, vb + 0, va, va,
                    vb + 1, vb + 1, va, va,
                    vb + 2, vb + 2, va, va,
                    vb + 3, vb + 3, va, va);
                s += rbuf;
                if (pass == 0) {
                    int ps = 48 + r * 2;
                    char pbuf[160];
                    std::snprintf(pbuf, sizeof(pbuf),
                        "  global_load_b128 v[%d:%d], v6, s[%d:%d]%s\n",
                        vb, vb + 3, ps, ps + 1, q8_nt);
                    s += pbuf;
                }
            }
        }
        const char * kBfSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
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
                kBfSwiz[step], kBfSwiz[step], kBfSwiz[step], kBfSwiz[step],
                kBfSwiz[step], kBfSwiz[step], kBfSwiz[step], kBfSwiz[step]);
            s += sbuf;
        }
    }
    s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lhcugmbfq_bar

  s_lshl_b32        s25, s16, 2
  v_mov_b32_e32     v36, 0
  v_mov_b32_e32     v37, s25
  v_lshlrev_b32_e32 v38, 1, v37
  v_add_nc_u32_e32  v39, v38, v37
  global_load_b64   v[20:21], v36, s[22:23]
  global_load_b64   v[22:23], v37, s[22:23]
  global_load_b64   v[24:25], v38, s[22:23]
  global_load_b64   v[26:27], v39, s[22:23]
  s_waitcnt lgkmcnt(0)

  v_mul_f32_e32 v1,  0xbfb8aa3b, v1
  v_mul_f32_e32 v2,  0xbfb8aa3b, v2
  v_mul_f32_e32 v3,  0xbfb8aa3b, v3
  v_mul_f32_e32 v4,  0xbfb8aa3b, v4
  v_mul_f32_e32 v8,  0xbfb8aa3b, v8
  v_mul_f32_e32 v9,  0xbfb8aa3b, v9
  v_mul_f32_e32 v10, 0xbfb8aa3b, v10
  v_mul_f32_e32 v11, 0xbfb8aa3b, v11
  v_exp_f32_e32 v1,  v1
  v_exp_f32_e32 v2,  v2
  v_exp_f32_e32 v3,  v3
  v_exp_f32_e32 v4,  v4
  v_exp_f32_e32 v8,  v8
  v_exp_f32_e32 v9,  v9
  v_exp_f32_e32 v10, v10
  v_exp_f32_e32 v11, v11
  v_add_f32_e32 v1,  0x3f800000, v1
  v_add_f32_e32 v2,  0x3f800000, v2
  v_add_f32_e32 v3,  0x3f800000, v3
  v_add_f32_e32 v4,  0x3f800000, v4
  v_add_f32_e32 v8,  0x3f800000, v8
  v_add_f32_e32 v9,  0x3f800000, v9
  v_add_f32_e32 v10, 0x3f800000, v10
  v_add_f32_e32 v11, 0x3f800000, v11
  v_rcp_f32_e32 v1,  v1
  v_rcp_f32_e32 v2,  v2
  v_rcp_f32_e32 v3,  v3
  v_rcp_f32_e32 v4,  v4
  v_rcp_f32_e32 v8,  v8
  v_rcp_f32_e32 v9,  v9
  v_rcp_f32_e32 v10, v10
  v_rcp_f32_e32 v11, v11
  v_mul_f32_e32 v1,  s40, v1
  v_mul_f32_e32 v2,  s41, v2
  v_mul_f32_e32 v3,  s42, v3
  v_mul_f32_e32 v4,  s43, v4
  v_mul_f32_e32 v8,  s40, v8
  v_mul_f32_e32 v9,  s41, v9
  v_mul_f32_e32 v10, s42, v10
  v_mul_f32_e32 v11, s43, v11

  s_waitcnt vmcnt(0)
  v_mul_f32_e32  v28, v1,  v20
  v_fmac_f32_e32 v28, v2,  v22
  v_fmac_f32_e32 v28, v3,  v24
  v_fmac_f32_e32 v28, v4,  v26
  v_mul_f32_e32  v29, v8,  v21
  v_fmac_f32_e32 v29, v9,  v23
  v_fmac_f32_e32 v29, v10, v25
  v_fmac_f32_e32 v29, v11, v27
  global_store_b64 v36, v[28:29], s[30:31]
  v_mov_b32_e32     v37, s27
  v_lshlrev_b32_e32 v37, 3, v37
  ds_store_b64      v37, v[28:29]
.Lhcugmbfq_bar:
  s_mov_b32 exec_lo, s24
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_cmp_eq_u32 s27, 0
  s_cbranch_scc0 .Lhcugmbfq_exit
  s_load_b64   s[46:47], s[0:1], 0x40     ; q8_va
  s_load_b32   s48,      s[0:1], 0x48     ; q8_nb1
  s_waitcnt lgkmcnt(0)
  s_or_b32     s49, s46, s47
  s_cmp_eq_u32 s49, 0
  s_cbranch_scc1 .Lhcugmbfq_exit

  ; q8_ptr = q8_va + gy * q8_nb1 + wg_x * 24
  s_mul_i32    s32, s3, s48
  s_mul_hi_u32 s33, s3, s48
  s_add_u32    s46, s46, s32
  s_addc_u32   s47, s47, s33
  s_mul_i32    s32, s2, 24
  s_mul_hi_u32 s33, s2, 24
  s_add_u32    s46, s46, s32
  s_addc_u32   s47, s47, s33

  v_cmp_gt_u32_e32 vcc_lo, 16, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lhcugmbfq_exit

  v_lshlrev_b32_e32 v3, 2, v0
  ds_load_b32       v4, v3
  s_waitcnt lgkmcnt(0)

  v_and_b32_e32     v5, 0x7fffffff, v4
  v_mov_b32_e32     v6, v4
  ds_swizzle_b32    v7, v5 offset:0x201f
  ds_swizzle_b32    v8, v6 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32     v5, v5, v7
  v_add_f32_e32     v6, v6, v8
  ds_swizzle_b32    v7, v5 offset:0x101f
  ds_swizzle_b32    v8, v6 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32     v5, v5, v7
  v_add_f32_e32     v6, v6, v8
  ds_swizzle_b32    v7, v5 offset:0x081f
  ds_swizzle_b32    v8, v6 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32     v5, v5, v7
  v_add_f32_e32     v6, v6, v8
  ds_swizzle_b32    v7, v5 offset:0x041f
  ds_swizzle_b32    v8, v6 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32     v5, v5, v7
  v_add_f32_e32     v6, v6, v8

  v_rcp_f32_e32     v7, v5
  v_mul_f32_e32     v7, 0x42fe0000, v7
  v_cmp_lt_f32_e32  vcc_lo, 0, v5
  v_cndmask_b32_e32 v7, 0, v7, vcc_lo
  v_mul_f32_e32     v12, 0x3c010204, v5
  v_mul_f32_e32     v13, 0x3e800000, v6

  v_mul_f32_e32     v8, v4, v7
  v_rndne_f32_e32   v8, v8
  v_cvt_i32_f32_e32 v8, v8
  v_min_i32_e32     v8, 127, v8
  v_max_i32_e32     v8, -127, v8
  v_and_b32_e32     v8, 0xff, v8

  ds_swizzle_b32    v9,  v8 offset:0x041f
  ds_swizzle_b32    v10, v8 offset:0x081f
  ds_swizzle_b32    v11, v8 offset:0x0c1f
  s_waitcnt lgkmcnt(0)

  v_and_b32_e32     v15, 3, v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v15
  s_and_saveexec_b32 s25, vcc_lo
  v_lshl_or_b32     v8, v9,  8,  v8
  v_lshl_or_b32     v8, v10, 16, v8
  v_lshl_or_b32     v8, v11, 24, v8
  global_store_b32  v0, v8,  s[46:47]
  s_mov_b32 exec_lo, s25

  v_cmp_eq_u32_e32  vcc_lo, 0, v0
  s_and_saveexec_b32 s25, vcc_lo
  global_store_b64  v0, v[12:13], s[46:47] offset:16
  s_mov_b32 exec_lo, s25
.Lhcugmbfq_exit:
  s_endpgm
.end_kernel

.kernel hc_up_gate_mean_q8_0_m3
  .workgroup_id x y
  .vgprs 64
  .sgprs 64
  .lds 0
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  s_load_b128 s[8:11],  s[0:1], 0x0       ; w_up_va, lo_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; xn_va, w_va
  s_load_b64  s[30:31], s[0:1], 0x20      ; dst_va
  s_load_b128 s[16:19], s[0:1], 0x28      ; n_embd(16), nb01(17), lo_nb1(18), xn_nb1(19)
  s_load_b64  s[20:21], s[0:1], 0x38      ; dst_nb1(20), w_nb1(21)
  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id (0..3)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 2                 ; wg_x * 4
  s_add_u32    s28, s28, s29              ; j = wg_x*4 + wave_id
  s_cmp_ge_u32 s28, s16
  s_cbranch_scc1 .Lhcugm3_exit

  ; Preload lo[m=0,1,2] (256 floats each -> v[16:23], v[24:31], v[32:39])
  s_add_u32    s52, s10, s18
  s_addc_u32   s53, s11, 0
  s_add_u32    s54, s52, s18
  s_addc_u32   s55, s53, 0
  v_lshlrev_b32_e32 v13, 4, v0
  global_load_b128 v[16:19], v13, s[10:11]
  global_load_b128 v[20:23], v13, s[10:11] offset:512
  global_load_b128 v[24:27], v13, s[52:53]
  global_load_b128 v[28:31], v13, s[52:53] offset:512
  global_load_b128 v[32:35], v13, s[54:55]
  global_load_b128 v[36:39], v13, s[54:55] offset:512

  ; Preload w[m=0,1,2] -> s[40:43], s[44:47], s[48:51]
  s_add_u32    s52, s14, s21
  s_addc_u32   s53, s15, 0
  s_add_u32    s54, s52, s21
  s_addc_u32   s55, s53, 0
  s_load_b128  s[40:43], s[14:15], 0x0
  s_load_b128  s[44:47], s[52:53], 0x0
  s_load_b128  s[48:51], s[54:55], 0x0

  ; xn_ptr (m=0) -> s[22:23], dst_ptr (m=0) -> s[30:31]
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s22, s12, s32
  s_addc_u32   s23, s13, s33
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  ; w_up stream pointers (s[8:9], s[10:11], s[12:13], s[14:15])
  s_mul_i32    s32, s28, s17
  s_mul_hi_u32 s33, s28, s17
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
  s_mul_i32    s38, s16, s17
  s_mul_hi_u32 s39, s16, s17
  s_add_u32    s10, s8,  s38
  s_addc_u32   s11, s9,  s39
  s_add_u32    s12, s10, s38
  s_addc_u32   s13, s11, s39
  s_add_u32    s14, s12, s38
  s_addc_u32   s15, s13, s39

  ; Q8_0 byte offsets: d_off -> v14, q_off -> v15
  v_lshrrev_b32_e32 v56, 3, v0
  v_and_b32_e32     v57, 7, v0
  v_mul_lo_u32      v14, v56, 34
  v_lshlrev_b32_e32 v15, 2, v57
  v_add_nc_u32_e32  v15, 2, v15
  v_add_nc_u32_e32  v15, v14, v15

  ; Load all 4 streams x 2 Q8_0 chunks ONCE into v[40:55]
  global_load_u16 v40, v14, s[8:9]
  global_load_b32 v41, v15, s[8:9]
  global_load_u16 v42, v14, s[8:9]   offset:136
  global_load_b32 v43, v15, s[8:9]   offset:136
  global_load_u16 v44, v14, s[10:11]
  global_load_b32 v45, v15, s[10:11]
  global_load_u16 v46, v14, s[10:11] offset:136
  global_load_b32 v47, v15, s[10:11] offset:136
  global_load_u16 v48, v14, s[12:13]
  global_load_b32 v49, v15, s[12:13]
  global_load_u16 v50, v14, s[12:13] offset:136
  global_load_b32 v51, v15, s[12:13] offset:136
  global_load_u16 v52, v14, s[14:15]
  global_load_b32 v53, v15, s[14:15]
  global_load_u16 v54, v14, s[14:15] offset:136
  global_load_b32 v55, v15, s[14:15] offset:136
)ASM";
    for (int r = 0; r < 4; ++r) {
        const int vd0 = 40 + r * 4;
        const int vq0 = vd0 + 1;
        const int vd1 = vd0 + 2;
        const int vq1 = vd0 + 3;
        const int a0  = 1 + r;
        const int a1  = 5 + r;
        const int a2  = 9 + r;
        const int wc  = 12 - r * 4;
        char rbuf[3072];
        std::snprintf(rbuf, sizeof(rbuf),
            "  s_waitcnt vmcnt(%d)\n"
            "  v_cvt_f32_f16_e32 v60, v%d\n"
            "  v_bfe_i32         v56, v%d, 0,  8\n"
            "  v_cvt_f32_i32_e32 v56, v56\n"
            "  v_mul_f32_e32     v56, v56, v60\n"
            "  v_bfe_i32         v57, v%d, 8,  8\n"
            "  v_cvt_f32_i32_e32 v57, v57\n"
            "  v_mul_f32_e32     v57, v57, v60\n"
            "  v_bfe_i32         v58, v%d, 16, 8\n"
            "  v_cvt_f32_i32_e32 v58, v58\n"
            "  v_mul_f32_e32     v58, v58, v60\n"
            "  v_bfe_i32         v59, v%d, 24, 8\n"
            "  v_cvt_f32_i32_e32 v59, v59\n"
            "  v_mul_f32_e32     v59, v59, v60\n"
            "  v_mul_f32_e32     v%d, v56, v16\n"
            "  v_fmac_f32_e32    v%d, v57, v17\n"
            "  v_fmac_f32_e32    v%d, v58, v18\n"
            "  v_fmac_f32_e32    v%d, v59, v19\n"
            "  v_mul_f32_e32     v%d, v56, v24\n"
            "  v_fmac_f32_e32    v%d, v57, v25\n"
            "  v_fmac_f32_e32    v%d, v58, v26\n"
            "  v_fmac_f32_e32    v%d, v59, v27\n"
            "  v_mul_f32_e32     v%d, v56, v32\n"
            "  v_fmac_f32_e32    v%d, v57, v33\n"
            "  v_fmac_f32_e32    v%d, v58, v34\n"
            "  v_fmac_f32_e32    v%d, v59, v35\n"
            "  v_cvt_f32_f16_e32 v60, v%d\n"
            "  v_bfe_i32         v56, v%d, 0,  8\n"
            "  v_cvt_f32_i32_e32 v56, v56\n"
            "  v_mul_f32_e32     v56, v56, v60\n"
            "  v_bfe_i32         v57, v%d, 8,  8\n"
            "  v_cvt_f32_i32_e32 v57, v57\n"
            "  v_mul_f32_e32     v57, v57, v60\n"
            "  v_bfe_i32         v58, v%d, 16, 8\n"
            "  v_cvt_f32_i32_e32 v58, v58\n"
            "  v_mul_f32_e32     v58, v58, v60\n"
            "  v_bfe_i32         v59, v%d, 24, 8\n"
            "  v_cvt_f32_i32_e32 v59, v59\n"
            "  v_mul_f32_e32     v59, v59, v60\n"
            "  v_fmac_f32_e32    v%d, v56, v20\n"
            "  v_fmac_f32_e32    v%d, v57, v21\n"
            "  v_fmac_f32_e32    v%d, v58, v22\n"
            "  v_fmac_f32_e32    v%d, v59, v23\n"
            "  v_fmac_f32_e32    v%d, v56, v28\n"
            "  v_fmac_f32_e32    v%d, v57, v29\n"
            "  v_fmac_f32_e32    v%d, v58, v30\n"
            "  v_fmac_f32_e32    v%d, v59, v31\n"
            "  v_fmac_f32_e32    v%d, v56, v36\n"
            "  v_fmac_f32_e32    v%d, v57, v37\n"
            "  v_fmac_f32_e32    v%d, v58, v38\n"
            "  v_fmac_f32_e32    v%d, v59, v39\n",
            wc,
            vd0, vq0, vq0, vq0, vq0,
            a0, a0, a0, a0, a1, a1, a1, a1, a2, a2, a2, a2,
            vd1, vq1, vq1, vq1, vq1,
            a0, a0, a0, a0, a1, a1, a1, a1, a2, a2, a2, a2);
        s += rbuf;
    }
    for (int step = 0; step < 5; ++step) {
        char sbuf[1536];
        std::snprintf(sbuf, sizeof(sbuf),
            "  ds_swizzle_b32 v40, v1  offset:%s\n"
            "  ds_swizzle_b32 v41, v2  offset:%s\n"
            "  ds_swizzle_b32 v42, v3  offset:%s\n"
            "  ds_swizzle_b32 v43, v4  offset:%s\n"
            "  ds_swizzle_b32 v44, v5  offset:%s\n"
            "  ds_swizzle_b32 v45, v6  offset:%s\n"
            "  ds_swizzle_b32 v46, v7  offset:%s\n"
            "  ds_swizzle_b32 v47, v8  offset:%s\n"
            "  ds_swizzle_b32 v48, v9  offset:%s\n"
            "  ds_swizzle_b32 v49, v10 offset:%s\n"
            "  ds_swizzle_b32 v50, v11 offset:%s\n"
            "  ds_swizzle_b32 v51, v12 offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v1,  v1,  v40\n"
            "  v_add_f32_e32 v2,  v2,  v41\n"
            "  v_add_f32_e32 v3,  v3,  v42\n"
            "  v_add_f32_e32 v4,  v4,  v43\n"
            "  v_add_f32_e32 v5,  v5,  v44\n"
            "  v_add_f32_e32 v6,  v6,  v45\n"
            "  v_add_f32_e32 v7,  v7,  v46\n"
            "  v_add_f32_e32 v8,  v8,  v47\n"
            "  v_add_f32_e32 v9,  v9,  v48\n"
            "  v_add_f32_e32 v10, v10, v49\n"
            "  v_add_f32_e32 v11, v11, v50\n"
            "  v_add_f32_e32 v12, v12, v51\n",
            kSwiz[step], kSwiz[step], kSwiz[step], kSwiz[step],
            kSwiz[step], kSwiz[step], kSwiz[step], kSwiz[step],
            kSwiz[step], kSwiz[step], kSwiz[step], kSwiz[step]);
        s += sbuf;
    }
    s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lhcugm3_exit

  s_lshl_b32        s25, s16, 2
  v_mov_b32_e32     v36, 0
  v_mov_b32_e32     v37, s25
  v_lshlrev_b32_e32 v38, 1, v37
  v_add_nc_u32_e32  v39, v38, v37
  s_add_u32         s26, s22, s19
  s_addc_u32        s27, s23, 0
  s_add_u32         s34, s26, s19
  s_addc_u32        s35, s27, 0
  global_load_b32   v16, v36, s[22:23]
  global_load_b32   v17, v37, s[22:23]
  global_load_b32   v18, v38, s[22:23]
  global_load_b32   v19, v39, s[22:23]
  global_load_b32   v20, v36, s[26:27]
  global_load_b32   v21, v37, s[26:27]
  global_load_b32   v22, v38, s[26:27]
  global_load_b32   v23, v39, s[26:27]
  global_load_b32   v24, v36, s[34:35]
  global_load_b32   v25, v37, s[34:35]
  global_load_b32   v26, v38, s[34:35]
  global_load_b32   v27, v39, s[34:35]
  s_waitcnt lgkmcnt(0)
)ASM";
    for (int k = 1; k <= 12; ++k) {
        char sb[256];
        std::snprintf(sb, sizeof(sb),
            "  v_mul_f32_e32 v%d, 0xbfb8aa3b, v%d\n"
            "  v_exp_f32_e32 v%d, v%d\n"
            "  v_add_f32_e32 v%d, 0x3f800000, v%d\n"
            "  v_rcp_f32_e32 v%d, v%d\n"
            "  v_mul_f32_e32 v%d, s%d, v%d\n",
            k, k, k, k, k, k, k, k, k, 39 + k, k);
        s += sb;
    }
    s += R"ASM(  s_waitcnt vmcnt(0)
  v_mul_f32_e32  v28, v1,  v16
  v_fmac_f32_e32 v28, v2,  v17
  v_fmac_f32_e32 v28, v3,  v18
  v_fmac_f32_e32 v28, v4,  v19
  v_mul_f32_e32  v29, v5,  v20
  v_fmac_f32_e32 v29, v6,  v21
  v_fmac_f32_e32 v29, v7,  v22
  v_fmac_f32_e32 v29, v8,  v23
  v_mul_f32_e32  v30, v9,  v24
  v_fmac_f32_e32 v30, v10, v25
  v_fmac_f32_e32 v30, v11, v26
  v_fmac_f32_e32 v30, v12, v27
  global_store_b32 v36, v28, s[30:31]
  s_add_u32        s30, s30, s20
  s_addc_u32       s31, s31, 0
  global_store_b32 v36, v29, s[30:31]
  s_add_u32        s30, s30, s20
  s_addc_u32       s31, s31, 0
  global_store_b32 v36, v30, s[30:31]
.Lhcugm3_exit:
  s_endpgm
.end_kernel

.kernel hc_up_gate_mean_q8_0_m4
  .workgroup_id x y
  .vgprs 80
  .sgprs 80
  .lds 0
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  s_load_b128 s[8:11],  s[0:1], 0x0       ; w_up_va, lo_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; xn_va, w_va
  s_load_b64  s[30:31], s[0:1], 0x20      ; dst_va
  s_load_b128 s[16:19], s[0:1], 0x28      ; n_embd(16), nb01(17), lo_nb1(18), xn_nb1(19)
  s_load_b64  s[20:21], s[0:1], 0x38      ; dst_nb1(20), w_nb1(21)
  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id (0..3)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 2                 ; wg_x * 4
  s_add_u32    s28, s28, s29              ; j = wg_x*4 + wave_id
  s_cmp_ge_u32 s28, s16
  s_cbranch_scc1 .Lhcugm4_exit

  ; Preload lo[m=0..3] (256 floats each -> v[20:27], v[28:35], v[36:43], v[44:51])
  s_add_u32    s56, s10, s18
  s_addc_u32   s57, s11, 0
  s_add_u32    s58, s56, s18
  s_addc_u32   s59, s57, 0
  s_add_u32    s60, s58, s18
  s_addc_u32   s61, s59, 0
  v_lshlrev_b32_e32 v17, 4, v0
  global_load_b128 v[20:23], v17, s[10:11]
  global_load_b128 v[24:27], v17, s[10:11] offset:512
  global_load_b128 v[28:31], v17, s[56:57]
  global_load_b128 v[32:35], v17, s[56:57] offset:512
  global_load_b128 v[36:39], v17, s[58:59]
  global_load_b128 v[40:43], v17, s[58:59] offset:512
  global_load_b128 v[44:47], v17, s[60:61]
  global_load_b128 v[48:51], v17, s[60:61] offset:512

  ; Preload w[m=0..3] -> s[40:43], s[44:47], s[48:51], s[52:55]
  s_add_u32    s56, s14, s21
  s_addc_u32   s57, s15, 0
  s_add_u32    s58, s56, s21
  s_addc_u32   s59, s57, 0
  s_add_u32    s60, s58, s21
  s_addc_u32   s61, s59, 0
  s_load_b128  s[40:43], s[14:15], 0x0
  s_load_b128  s[44:47], s[56:57], 0x0
  s_load_b128  s[48:51], s[58:59], 0x0
  s_load_b128  s[52:55], s[60:61], 0x0

  ; xn_ptr (m=0) -> s[22:23], dst_ptr (m=0) -> s[30:31]
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s22, s12, s32
  s_addc_u32   s23, s13, s33
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  ; w_up stream pointers (s[8:9], s[10:11], s[12:13], s[14:15])
  s_mul_i32    s32, s28, s17
  s_mul_hi_u32 s33, s28, s17
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
  s_mul_i32    s38, s16, s17
  s_mul_hi_u32 s39, s16, s17
  s_add_u32    s10, s8,  s38
  s_addc_u32   s11, s9,  s39
  s_add_u32    s12, s10, s38
  s_addc_u32   s13, s11, s39
  s_add_u32    s14, s12, s38
  s_addc_u32   s15, s13, s39

  ; Q8_0 byte offsets: d_off -> v18, q_off -> v19
  v_lshrrev_b32_e32 v68, 3, v0
  v_and_b32_e32     v69, 7, v0
  v_mul_lo_u32      v18, v68, 34
  v_lshlrev_b32_e32 v19, 2, v69
  v_add_nc_u32_e32  v19, 2, v19
  v_add_nc_u32_e32  v19, v18, v19

  ; Load all 4 streams x 2 Q8_0 chunks ONCE into v[52:67]
  global_load_u16 v52, v18, s[8:9]
  global_load_b32 v53, v19, s[8:9]
  global_load_u16 v54, v18, s[8:9]   offset:136
  global_load_b32 v55, v19, s[8:9]   offset:136
  global_load_u16 v56, v18, s[10:11]
  global_load_b32 v57, v19, s[10:11]
  global_load_u16 v58, v18, s[10:11] offset:136
  global_load_b32 v59, v19, s[10:11] offset:136
  global_load_u16 v60, v18, s[12:13]
  global_load_b32 v61, v19, s[12:13]
  global_load_u16 v62, v18, s[12:13] offset:136
  global_load_b32 v63, v19, s[12:13] offset:136
  global_load_u16 v64, v18, s[14:15]
  global_load_b32 v65, v19, s[14:15]
  global_load_u16 v66, v18, s[14:15] offset:136
  global_load_b32 v67, v19, s[14:15] offset:136
)ASM";
    for (int r = 0; r < 4; ++r) {
        const int vd0 = 52 + r * 4;
        const int vq0 = vd0 + 1;
        const int vd1 = vd0 + 2;
        const int vq1 = vd0 + 3;
        const int a0  = 1 + r;
        const int a1  = 5 + r;
        const int a2  = 9 + r;
        const int a3  = 13 + r;
        const int wc  = 12 - r * 4;
        char rbuf[4096];
        std::snprintf(rbuf, sizeof(rbuf),
            "  s_waitcnt vmcnt(%d)\n"
            "  v_cvt_f32_f16_e32 v72, v%d\n"
            "  v_bfe_i32         v68, v%d, 0,  8\n"
            "  v_cvt_f32_i32_e32 v68, v68\n"
            "  v_mul_f32_e32     v68, v68, v72\n"
            "  v_bfe_i32         v69, v%d, 8,  8\n"
            "  v_cvt_f32_i32_e32 v69, v69\n"
            "  v_mul_f32_e32     v69, v69, v72\n"
            "  v_bfe_i32         v70, v%d, 16, 8\n"
            "  v_cvt_f32_i32_e32 v70, v70\n"
            "  v_mul_f32_e32     v70, v70, v72\n"
            "  v_bfe_i32         v71, v%d, 24, 8\n"
            "  v_cvt_f32_i32_e32 v71, v71\n"
            "  v_mul_f32_e32     v71, v71, v72\n"
            "  v_mul_f32_e32     v%d, v68, v20\n"
            "  v_fmac_f32_e32    v%d, v69, v21\n"
            "  v_fmac_f32_e32    v%d, v70, v22\n"
            "  v_fmac_f32_e32    v%d, v71, v23\n"
            "  v_mul_f32_e32     v%d, v68, v28\n"
            "  v_fmac_f32_e32    v%d, v69, v29\n"
            "  v_fmac_f32_e32    v%d, v70, v30\n"
            "  v_fmac_f32_e32    v%d, v71, v31\n"
            "  v_mul_f32_e32     v%d, v68, v36\n"
            "  v_fmac_f32_e32    v%d, v69, v37\n"
            "  v_fmac_f32_e32    v%d, v70, v38\n"
            "  v_fmac_f32_e32    v%d, v71, v39\n"
            "  v_mul_f32_e32     v%d, v68, v44\n"
            "  v_fmac_f32_e32    v%d, v69, v45\n"
            "  v_fmac_f32_e32    v%d, v70, v46\n"
            "  v_fmac_f32_e32    v%d, v71, v47\n"
            "  v_cvt_f32_f16_e32 v72, v%d\n"
            "  v_bfe_i32         v68, v%d, 0,  8\n"
            "  v_cvt_f32_i32_e32 v68, v68\n"
            "  v_mul_f32_e32     v68, v68, v72\n"
            "  v_bfe_i32         v69, v%d, 8,  8\n"
            "  v_cvt_f32_i32_e32 v69, v69\n"
            "  v_mul_f32_e32     v69, v69, v72\n"
            "  v_bfe_i32         v70, v%d, 16, 8\n"
            "  v_cvt_f32_i32_e32 v70, v70\n"
            "  v_mul_f32_e32     v70, v70, v72\n"
            "  v_bfe_i32         v71, v%d, 24, 8\n"
            "  v_cvt_f32_i32_e32 v71, v71\n"
            "  v_mul_f32_e32     v71, v71, v72\n"
            "  v_fmac_f32_e32    v%d, v68, v24\n"
            "  v_fmac_f32_e32    v%d, v69, v25\n"
            "  v_fmac_f32_e32    v%d, v70, v26\n"
            "  v_fmac_f32_e32    v%d, v71, v27\n"
            "  v_fmac_f32_e32    v%d, v68, v32\n"
            "  v_fmac_f32_e32    v%d, v69, v33\n"
            "  v_fmac_f32_e32    v%d, v70, v34\n"
            "  v_fmac_f32_e32    v%d, v71, v35\n"
            "  v_fmac_f32_e32    v%d, v68, v40\n"
            "  v_fmac_f32_e32    v%d, v69, v41\n"
            "  v_fmac_f32_e32    v%d, v70, v42\n"
            "  v_fmac_f32_e32    v%d, v71, v43\n"
            "  v_fmac_f32_e32    v%d, v68, v48\n"
            "  v_fmac_f32_e32    v%d, v69, v49\n"
            "  v_fmac_f32_e32    v%d, v70, v50\n"
            "  v_fmac_f32_e32    v%d, v71, v51\n",
            wc,
            vd0, vq0, vq0, vq0, vq0,
            a0, a0, a0, a0, a1, a1, a1, a1, a2, a2, a2, a2, a3, a3, a3, a3,
            vd1, vq1, vq1, vq1, vq1,
            a0, a0, a0, a0, a1, a1, a1, a1, a2, a2, a2, a2, a3, a3, a3, a3);
        s += rbuf;
    }
    for (int step = 0; step < 5; ++step) {
        char sbuf[2048];
        std::snprintf(sbuf, sizeof(sbuf),
            "  ds_swizzle_b32 v52, v1  offset:%s\n"
            "  ds_swizzle_b32 v53, v2  offset:%s\n"
            "  ds_swizzle_b32 v54, v3  offset:%s\n"
            "  ds_swizzle_b32 v55, v4  offset:%s\n"
            "  ds_swizzle_b32 v56, v5  offset:%s\n"
            "  ds_swizzle_b32 v57, v6  offset:%s\n"
            "  ds_swizzle_b32 v58, v7  offset:%s\n"
            "  ds_swizzle_b32 v59, v8  offset:%s\n"
            "  ds_swizzle_b32 v60, v9  offset:%s\n"
            "  ds_swizzle_b32 v61, v10 offset:%s\n"
            "  ds_swizzle_b32 v62, v11 offset:%s\n"
            "  ds_swizzle_b32 v63, v12 offset:%s\n"
            "  ds_swizzle_b32 v64, v13 offset:%s\n"
            "  ds_swizzle_b32 v65, v14 offset:%s\n"
            "  ds_swizzle_b32 v66, v15 offset:%s\n"
            "  ds_swizzle_b32 v67, v16 offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v1,  v1,  v52\n"
            "  v_add_f32_e32 v2,  v2,  v53\n"
            "  v_add_f32_e32 v3,  v3,  v54\n"
            "  v_add_f32_e32 v4,  v4,  v55\n"
            "  v_add_f32_e32 v5,  v5,  v56\n"
            "  v_add_f32_e32 v6,  v6,  v57\n"
            "  v_add_f32_e32 v7,  v7,  v58\n"
            "  v_add_f32_e32 v8,  v8,  v59\n"
            "  v_add_f32_e32 v9,  v9,  v60\n"
            "  v_add_f32_e32 v10, v10, v61\n"
            "  v_add_f32_e32 v11, v11, v62\n"
            "  v_add_f32_e32 v12, v12, v63\n"
            "  v_add_f32_e32 v13, v13, v64\n"
            "  v_add_f32_e32 v14, v14, v65\n"
            "  v_add_f32_e32 v15, v15, v66\n"
            "  v_add_f32_e32 v16, v16, v67\n",
            kSwiz[step], kSwiz[step], kSwiz[step], kSwiz[step],
            kSwiz[step], kSwiz[step], kSwiz[step], kSwiz[step],
            kSwiz[step], kSwiz[step], kSwiz[step], kSwiz[step],
            kSwiz[step], kSwiz[step], kSwiz[step], kSwiz[step]);
        s += sbuf;
    }
    s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lhcugm4_exit

  s_lshl_b32        s25, s16, 2
  v_mov_b32_e32     v36, 0
  v_mov_b32_e32     v37, s25
  v_lshlrev_b32_e32 v38, 1, v37
  v_add_nc_u32_e32  v39, v38, v37
  s_add_u32         s56, s22, s19
  s_addc_u32        s57, s23, 0
  s_add_u32         s58, s56, s19
  s_addc_u32        s59, s57, 0
  s_add_u32         s60, s58, s19
  s_addc_u32        s61, s59, 0
  global_load_b32   v20, v36, s[22:23]
  global_load_b32   v21, v37, s[22:23]
  global_load_b32   v22, v38, s[22:23]
  global_load_b32   v23, v39, s[22:23]
  global_load_b32   v24, v36, s[56:57]
  global_load_b32   v25, v37, s[56:57]
  global_load_b32   v26, v38, s[56:57]
  global_load_b32   v27, v39, s[56:57]
  global_load_b32   v28, v36, s[58:59]
  global_load_b32   v29, v37, s[58:59]
  global_load_b32   v30, v38, s[58:59]
  global_load_b32   v31, v39, s[58:59]
  global_load_b32   v32, v36, s[60:61]
  global_load_b32   v33, v37, s[60:61]
  global_load_b32   v34, v38, s[60:61]
  global_load_b32   v35, v39, s[60:61]
  s_waitcnt lgkmcnt(0)
)ASM";
    for (int k = 1; k <= 16; ++k) {
        char sb[256];
        std::snprintf(sb, sizeof(sb),
            "  v_mul_f32_e32 v%d, 0xbfb8aa3b, v%d\n"
            "  v_exp_f32_e32 v%d, v%d\n"
            "  v_add_f32_e32 v%d, 0x3f800000, v%d\n"
            "  v_rcp_f32_e32 v%d, v%d\n"
            "  v_mul_f32_e32 v%d, s%d, v%d\n",
            k, k, k, k, k, k, k, k, k, 39 + k, k);
        s += sb;
    }
    s += R"ASM(  s_waitcnt vmcnt(0)
  v_mul_f32_e32  v40, v1,  v20
  v_fmac_f32_e32 v40, v2,  v21
  v_fmac_f32_e32 v40, v3,  v22
  v_fmac_f32_e32 v40, v4,  v23
  v_mul_f32_e32  v41, v5,  v24
  v_fmac_f32_e32 v41, v6,  v25
  v_fmac_f32_e32 v41, v7,  v26
  v_fmac_f32_e32 v41, v8,  v27
  v_mul_f32_e32  v42, v9,  v28
  v_fmac_f32_e32 v42, v10, v29
  v_fmac_f32_e32 v42, v11, v30
  v_fmac_f32_e32 v42, v12, v31
  v_mul_f32_e32  v43, v13, v32
  v_fmac_f32_e32 v43, v14, v33
  v_fmac_f32_e32 v43, v15, v34
  v_fmac_f32_e32 v43, v16, v35
  global_store_b32 v36, v40, s[30:31]
  s_add_u32        s30, s30, s20
  s_addc_u32       s31, s31, 0
  global_store_b32 v36, v41, s[30:31]
  s_add_u32        s30, s30, s20
  s_addc_u32       s31, s31, 0
  global_store_b32 v36, v42, s[30:31]
  s_add_u32        s30, s30, s20
  s_addc_u32       s31, s31, 0
  global_store_b32 v36, v43, s[30:31]
.Lhcugm4_exit:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // hc_combine_rms_norm_1wg_f32: single-WG (512 threads) variant safe when
    //   xn_dst aliases y (reads y once into VGPRs before writing xn_dst).
    //   grid = { 1, nt, 1 }, wg = { 512, 1, 1 }, lds = 128 (ping-pong 64B halves).
    // =========================================================================
    s += R"ASM(
.kernel hc_combine_rms_norm_1wg_f32
  .workgroup_id x y
  .vgprs 32
  .sgprs 40
  .lds 128
  .kernarg_size 80
  .max_workgroup_size 512
  .arg by_value 0 80

  s_load_b128 s[4:7],   s[0:1], 0x0       ; r_va, y_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; inj_va, w_norm_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; r_dst_va, xn_dst_va
  s_load_b128 s[16:19], s[0:1], 0x30      ; hc, s1, s2, eps
  s_load_b32  s20,      s[0:1], 0x40      ; w_nb1
  s_waitcnt lgkmcnt(0)

  ; Advance pointers to token t = s3
  s_mul_i32    s24, s3, s16               ; t * hc
  s_lshl_b32   s25, s24, 2
  s_add_u32    s8,  s8,  s25
  s_addc_u32   s9,  s9,  0

  s_lshl_b32   s28, s24, 13               ; (t * hc) * 8192
  s_lshr_b32   s29, s24, 19
  s_add_u32    s4,  s4,  s28
  s_addc_u32   s5,  s5,  s29
  s_add_u32    s12, s12, s28
  s_addc_u32   s13, s13, s29
  s_add_u32    s14, s14, s28
  s_addc_u32   s15, s15, s29

  s_lshl_b32   s28, s3, 13                ; t * 8192
  s_lshr_b32   s29, s3, 19
  s_add_u32    s6,  s6,  s28
  s_addc_u32   s7,  s7,  s29

  ; Load y[tid*4 .. tid*4+3] ONCE into v[16:19] before any xn_dst write
  v_lshlrev_b32_e32 v3, 4, v0             ; tid * 16 (0..8176)
  global_load_b128  v[16:19], v3, s[6:7]
  v_and_b32_e32     v12, 31, v0           ; lane
  v_lshrrev_b32_e32 v13, 5,  v0           ; wave_id (0..15)
  v_lshlrev_b32_e32 v13, 2,  v13          ; wave_id * 4
  s_waitcnt vmcnt(0)
  s_barrier

  s_mov_b32 s22, 0                        ; h = 0
.Lhcrn1_lp:
  s_cmp_lt_u32 s22, s16
  s_cbranch_scc0 .Lhcrn1_exit

  s_load_b32       s26,     s[8:9],   0x0
  global_load_b128 v[4:7],  v3, s[4:5]    ; r[h]
  global_load_b128 v[8:11], v3, s[10:11]  ; w_norm[h]

  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v2, s26
  v_mul_f32_e32 v2, s17, v2
  v_mul_f32_e32 v2, 0xbfb8aa3b, v2
  v_exp_f32_e32 v2, v2
  v_add_f32_e32 v2, 0x3f800000, v2
  v_rcp_f32_e32 v2, v2
  v_mul_f32_e32 v2, s18, v2               ; w_h

  s_waitcnt vmcnt(1)                      ; r[h] ready
  v_fmac_f32_e32 v4, v16, v2
  v_fmac_f32_e32 v5, v17, v2
  v_fmac_f32_e32 v6, v18, v2
  v_fmac_f32_e32 v7, v19, v2

  global_store_b128 v3, v[4:7], s[12:13]  ; store r_dst[h]

  v_mul_f32_e32  v1, v4, v4
  v_fmac_f32_e32 v1, v5, v5
  v_fmac_f32_e32 v1, v6, v6
  v_fmac_f32_e32 v1, v7, v7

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

  ; Ping-pong LDS half: lds_base = (h & 1) * 64 -> s23
  s_and_b32  s23, s22, 1
  s_lshl_b32 s23, s23, 6
  v_cmp_eq_u32_e32 vcc_lo, 0, v12
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lhcrn1_sk
  v_add_nc_u32_e32 v14, s23, v13
  ds_store_b32     v14, v1
  s_waitcnt lgkmcnt(0)
.Lhcrn1_sk:
  s_mov_b32 exec_lo, s33
  s_barrier

  v_mov_b32_e32 v14, s23
  ds_load_b128 v[20:23], v14
  ds_load_b128 v[24:27], v14 offset:16
  ds_load_b128 v[28:31], v14 offset:32
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v20, v20, v21
  v_add_f32_e32 v22, v22, v23
  v_add_f32_e32 v24, v24, v25
  v_add_f32_e32 v26, v26, v27
  v_add_f32_e32 v28, v28, v29
  v_add_f32_e32 v30, v30, v31
  v_add_f32_e32 v20, v20, v22
  v_add_f32_e32 v20, v20, v24
  v_add_f32_e32 v20, v20, v26
  v_add_f32_e32 v20, v20, v28
  v_add_f32_e32 v20, v20, v30
  ds_load_b128  v[24:27], v14 offset:48
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v24, v24, v25
  v_add_f32_e32 v26, v26, v27
  v_add_f32_e32 v24, v24, v26
  v_add_f32_e32 v1,  v20, v24
  v_mul_f32_e32 v1,  0x3a000000, v1       ; * (1 / 2048.0f)
  v_add_f32_e32 v1,  s19, v1              ; + eps
  v_rsq_f32_e32 v15, v1                   ; inv_rms

  s_waitcnt vmcnt(0)                      ; w_norm[h] ready
  v_mul_f32_e32 v4, v4, v15
  v_mul_f32_e32 v5, v5, v15
  v_mul_f32_e32 v6, v6, v15
  v_mul_f32_e32 v7, v7, v15
  v_mul_f32_e32 v4, v4, v8
  v_mul_f32_e32 v5, v5, v9
  v_mul_f32_e32 v6, v6, v10
  v_mul_f32_e32 v7, v7, v11
  global_store_b128 v3, v[4:7], s[14:15]  ; store xn_dst[h]

  s_add_u32  s4,  s4,  8192
  s_addc_u32 s5,  s5,  0
  s_add_u32  s12, s12, 8192
  s_addc_u32 s13, s13, 0
  s_add_u32  s14, s14, 8192
  s_addc_u32 s15, s15, 0
  s_add_u32  s10, s10, s20
  s_addc_u32 s11, s11, 0
  s_add_u32  s8,  s8,  4
  s_addc_u32 s9,  s9,  0
  s_add_u32  s22, s22, 1
  s_branch .Lhcrn1_lp
.Lhcrn1_exit:
  s_endpgm
.end_kernel

    ; =========================================================================
    ; dsv4_moe_wsum_add_mul_sig_f32: fused MoE weighted sum + shared expert gate add
    ;   dst[i, t] = sum_k(x[i, k, t] * w[k, t]) + a[i, t] * sigmoid(b[i or 0, t])
    ;   grid = { ceil(ne0/256), T, 1 }, wg = { 64, 1, 1 }, lds = 0.
    ; =========================================================================
.kernel dsv4_moe_wsum_add_mul_sig_f32
  .workgroup_id x y
  .vgprs 48
  .sgprs 56
  .lds 0
  .kernarg_size 80
  .max_workgroup_size 32
  .arg by_value 0 80

  s_load_b128 s[4:7],   s[0:1], 0x0       ; x_va, w_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; a_va, b_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; dst_va(12:13), ne0(14), n_used(15)
  s_load_b128 s[16:19], s[0:1], 0x30      ; x_nb1(16), x_nb2(17), w_nb1(18), a_nb1(19)
  s_load_b128 s[20:23], s[0:1], 0x40      ; b_nb0(20), b_nb1(21), dst_nb1(22), pad(23)
  v_lshl_add_u32 v1, s2, 5, v0            ; e4_idx = wg_x*32 + tid
  v_lshlrev_b32_e32 v1, 2, v1             ; e = e4_idx * 4
  s_waitcnt lgkmcnt(0)

  v_cmp_gt_u32_e32 vcc_lo, s14, v1
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lwams_exit

  s_mul_i32    s26, s3, s17
  s_mul_hi_u32 s27, s3, s17
  s_add_u32    s4,  s4, s26
  s_addc_u32   s5,  s5, s27

  s_mul_i32    s26, s3, s18
  s_mul_hi_u32 s27, s3, s18
  s_add_u32    s6,  s6, s26
  s_addc_u32   s7,  s7, s27

  s_mul_i32    s26, s3, s19
  s_mul_hi_u32 s27, s3, s19
  s_add_u32    s8,  s8, s26
  s_addc_u32   s9,  s9, s27

  s_mul_i32    s26, s3, s21
  s_mul_hi_u32 s27, s3, s21
  s_add_u32    s10, s10, s26
  s_addc_u32   s11, s11, s27

  s_mul_i32    s26, s3, s22
  s_mul_hi_u32 s27, s3, s22
  s_add_u32    s12, s12, s26
  s_addc_u32   s13, s13, s27

  v_lshlrev_b32_e32 v2, 2, v1             ; byte offset = e * 4

  global_load_b128 v[12:15], v2, s[8:9]   ; a[e..e+3]
  s_cmp_eq_u32 s20, 0
  s_cbranch_scc0 .Lwams_b_vec
  s_load_b32   s25, s[10:11], 0x0
  s_cmp_eq_u32 s15, 8
  s_cbranch_scc0 .Lwams_b_sc_slow
  ; Fast unrolled n_used == 8 path: issue all mw[0..7] + mx[0..7] in parallel!
  s_load_b128  s[28:31], s[6:7], 0x0
  s_load_b128  s[32:35], s[6:7], 0x10
  s_add_u32    s36, s4,  s16
  s_addc_u32   s37, s5,  0
  s_add_u32    s38, s36, s16
  s_addc_u32   s39, s37, 0
  s_add_u32    s40, s38, s16
  s_addc_u32   s41, s39, 0
  global_load_b128 v[4:7],   v2, s[4:5]   ; mx[0]
  global_load_b128 v[20:23], v2, s[36:37] ; mx[1]
  global_load_b128 v[24:27], v2, s[38:39] ; mx[2]
  global_load_b128 v[28:31], v2, s[40:41] ; mx[3]
  s_add_u32    s42, s40, s16
  s_addc_u32   s43, s41, 0
  s_add_u32    s44, s42, s16
  s_addc_u32   s45, s43, 0
  s_add_u32    s46, s44, s16
  s_addc_u32   s47, s45, 0
  s_add_u32    s48, s46, s16
  s_addc_u32   s49, s47, 0
  global_load_b128 v[32:35], v2, s[42:43] ; mx[4]
  global_load_b128 v[36:39], v2, s[44:45] ; mx[5]
  global_load_b128 v[40:43], v2, s[46:47] ; mx[6]
  global_load_b128 v[44:47], v2, s[48:49] ; mx[7]
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v16, s25
  v_mul_f32_e32 v16, 0xbfb8aa3b, v16
  v_exp_f32_e32 v16, v16
  v_add_f32_e32 v16, 0x3f800000, v16
  v_rcp_f32_e32 v16, v16
  s_waitcnt vmcnt(4)                      ; a + mx[0..3] ready!
  v_mul_f32_e32  v8,  v12, v16
  v_mul_f32_e32  v9,  v13, v16
  v_mul_f32_e32  v10, v14, v16
  v_mul_f32_e32  v11, v15, v16
  v_fmac_f32_e32 v8,  s28, v4
  v_fmac_f32_e32 v9,  s28, v5
  v_fmac_f32_e32 v10, s28, v6
  v_fmac_f32_e32 v11, s28, v7
  v_fmac_f32_e32 v8,  s29, v20
  v_fmac_f32_e32 v9,  s29, v21
  v_fmac_f32_e32 v10, s29, v22
  v_fmac_f32_e32 v11, s29, v23
  v_fmac_f32_e32 v8,  s30, v24
  v_fmac_f32_e32 v9,  s30, v25
  v_fmac_f32_e32 v10, s30, v26
  v_fmac_f32_e32 v11, s30, v27
  v_fmac_f32_e32 v8,  s31, v28
  v_fmac_f32_e32 v9,  s31, v29
  v_fmac_f32_e32 v10, s31, v30
  v_fmac_f32_e32 v11, s31, v31
  s_waitcnt vmcnt(0)                      ; mx[4..7] ready!
  v_fmac_f32_e32 v8,  s32, v32
  v_fmac_f32_e32 v9,  s32, v33
  v_fmac_f32_e32 v10, s32, v34
  v_fmac_f32_e32 v11, s32, v35
  v_fmac_f32_e32 v8,  s33, v36
  v_fmac_f32_e32 v9,  s33, v37
  v_fmac_f32_e32 v10, s33, v38
  v_fmac_f32_e32 v11, s33, v39
  v_fmac_f32_e32 v8,  s34, v40
  v_fmac_f32_e32 v9,  s34, v41
  v_fmac_f32_e32 v10, s34, v42
  v_fmac_f32_e32 v11, s34, v43
  v_fmac_f32_e32 v8,  s35, v44
  v_fmac_f32_e32 v9,  s35, v45
  v_fmac_f32_e32 v10, s35, v46
  v_fmac_f32_e32 v11, s35, v47
  s_branch .Lwams_st
.Lwams_b_sc_slow:
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v16, s25
  v_mul_f32_e32 v16, 0xbfb8aa3b, v16
  v_exp_f32_e32 v16, v16
  v_add_f32_e32 v16, 0x3f800000, v16
  v_rcp_f32_e32 v16, v16
  v_mov_b32_e32 v17, v16
  v_mov_b32_e32 v18, v16
  v_mov_b32_e32 v19, v16
  s_branch .Lwams_b_done
.Lwams_b_vec:
  global_load_b128 v[16:19], v2, s[10:11]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v16, 0xbfb8aa3b, v16
  v_mul_f32_e32 v17, 0xbfb8aa3b, v17
  v_mul_f32_e32 v18, 0xbfb8aa3b, v18
  v_mul_f32_e32 v19, 0xbfb8aa3b, v19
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
.Lwams_b_done:
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v8,  v12, v16
  v_mul_f32_e32 v9,  v13, v17
  v_mul_f32_e32 v10, v14, v18
  v_mul_f32_e32 v11, v15, v19

  s_mov_b32 s30, 0
.Lwams_lp:
  s_cmp_lt_u32 s30, s15
  s_cbranch_scc0 .Lwams_st
  s_lshl_b32       s31, s30, 2
  s_load_b32       s32, s[6:7], s31
  global_load_b128 v[4:7], v2, s[4:5]
  s_waitcnt lgkmcnt(0)
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v8,  s32, v4
  v_fmac_f32_e32 v9,  s32, v5
  v_fmac_f32_e32 v10, s32, v6
  v_fmac_f32_e32 v11, s32, v7
  s_add_u32  s4,  s4,  s16
  s_addc_u32 s5,  s5,  0
  s_add_u32  s30, s30, 1
  s_branch .Lwams_lp

.Lwams_st:
  global_store_b128 v2, v[8:11], s[12:13]
.Lwams_exit:
  s_endpgm
.end_kernel

    ; =========================================================================
    ; moe_wsum_shexp_hc_combine_rms_norm_f32:
    ;   Fuses 14 ops (DSV4_MOE_WSUM + SIGMOID + MUL + ADD + RESHAPE + HC_COMBINE + RMS_NORM + MUL)
    ;   into 1 kernel (n_embd == 2048), eliminating 40 launches + 40 barriers/tok!
    ;   grid = { 1, nt, 1 }, wg = { 512, 1, 1 }, lds = 128.
    ; =========================================================================
.kernel moe_wsum_shexp_hc_combine_rms_norm_f32
  .workgroup_id x y
  .vgprs 48
  .sgprs 56
  .lds 128
  .kernarg_size 128
  .max_workgroup_size 512
  .arg by_value 0 128

  ; Stage 1: Compute y[tid*4..+3] = sum_k(mx[k] * mw[k]) + a * sigmoid(b) into v[16:19]
  s_load_b128 s[4:7],   s[0:1], 0x00      ; mx_va, mw_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; a_va, b_va
  s_load_b64  s[14:15], s[0:1], 0x48      ; n_used(14), x_nb1(15)
  s_load_b128 s[16:19], s[0:1], 0x50      ; x_nb2(16), w_nb1(17), a_nb1(18), b_nb0(19)
  s_load_b32  s20,      s[0:1], 0x60      ; b_nb1(20)
  v_lshlrev_b32_e32 v3,  4,  v0           ; byte off = tid * 16 (0..8176)
  v_and_b32_e32     v12, 31, v0           ; lane
  v_lshrrev_b32_e32 v13, 5,  v0           ; wave_id (0..15)
  v_lshlrev_b32_e32 v13, 2,  v13          ; wave_id * 4
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s24, s3, s16
  s_mul_hi_u32 s25, s3, s16
  s_add_u32    s4,  s4, s24
  s_addc_u32   s5,  s5, s25

  s_mul_i32    s24, s3, s17
  s_mul_hi_u32 s25, s3, s17
  s_add_u32    s6,  s6, s24
  s_addc_u32   s7,  s7, s25

  s_mul_i32    s24, s3, s18
  s_mul_hi_u32 s25, s3, s18
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25

  s_mul_i32    s24, s3, s20
  s_mul_hi_u32 s25, s3, s20
  s_add_u32    s10, s10, s24
  s_addc_u32   s11, s11, s25

  global_load_b128 v[20:23], v3, s[8:9]   ; a[tid*4..+3]
  s_cmp_eq_u32 s19, 0
  s_cbranch_scc0 .Lmshc_b_vec
  s_load_b32   s26, s[10:11], 0x0
  s_cmp_eq_u32 s14, 8
  s_cbranch_scc0 .Lmshc_b_sc_slow
  ; Fast path (n_used == 8, scalar b): overlap mw[0..7] + mx[0..3] with a & b!
  s_load_b128  s[28:31], s[6:7], 0x0      ; mw[0..3]
  s_load_b128  s[32:35], s[6:7], 0x10     ; mw[4..7]
  s_add_u32    s36, s4,  s15
  s_addc_u32   s37, s5,  0
  s_add_u32    s38, s36, s15
  s_addc_u32   s39, s37, 0
  s_add_u32    s40, s38, s15
  s_addc_u32   s41, s39, 0
  global_load_b128 v[4:7],   v3, s[4:5]   ; mx[0]
  global_load_b128 v[8:11],  v3, s[36:37] ; mx[1]
  global_load_b128 v[28:31], v3, s[38:39] ; mx[2]
  global_load_b128 v[32:35], v3, s[40:41] ; mx[3]
  s_add_u32    s42, s40, s15
  s_addc_u32   s43, s41, 0
  s_add_u32    s44, s42, s15
  s_addc_u32   s45, s43, 0
  s_add_u32    s46, s44, s15
  s_addc_u32   s47, s45, 0
  s_add_u32    s48, s46, s15
  s_addc_u32   s49, s47, 0
  global_load_b128 v[36:39], v3, s[42:43] ; mx[4]
  global_load_b128 v[40:43], v3, s[44:45] ; mx[5]
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v24, s26
  v_mul_f32_e32 v24, 0xbfb8aa3b, v24
  v_exp_f32_e32 v24, v24
  v_add_f32_e32 v24, 0x3f800000, v24
  v_rcp_f32_e32 v24, v24                  ; sigmoid(b)
  s_waitcnt vmcnt(2)                      ; a + mx[0..3] ready!
  v_mul_f32_e32  v16, v20, v24
  v_mul_f32_e32  v17, v21, v24
  v_mul_f32_e32  v18, v22, v24
  v_mul_f32_e32  v19, v23, v24
  v_fmac_f32_e32 v16, s28, v4
  v_fmac_f32_e32 v17, s28, v5
  v_fmac_f32_e32 v18, s28, v6
  v_fmac_f32_e32 v19, s28, v7
  v_fmac_f32_e32 v16, s29, v8
  v_fmac_f32_e32 v17, s29, v9
  v_fmac_f32_e32 v18, s29, v10
  v_fmac_f32_e32 v19, s29, v11
  v_fmac_f32_e32 v16, s30, v28
  v_fmac_f32_e32 v17, s30, v29
  v_fmac_f32_e32 v18, s30, v30
  v_fmac_f32_e32 v19, s30, v31
  v_fmac_f32_e32 v16, s31, v32
  v_fmac_f32_e32 v17, s31, v33
  v_fmac_f32_e32 v18, s31, v34
  v_fmac_f32_e32 v19, s31, v35
  global_load_b128 v[4:7],  v3, s[46:47]  ; mx[6]
  global_load_b128 v[8:11], v3, s[48:49]  ; mx[7]
  s_waitcnt vmcnt(2)                      ; mx[4..5] ready!
  v_fmac_f32_e32 v16, s32, v36
  v_fmac_f32_e32 v17, s32, v37
  v_fmac_f32_e32 v18, s32, v38
  v_fmac_f32_e32 v19, s32, v39
  v_fmac_f32_e32 v16, s33, v40
  v_fmac_f32_e32 v17, s33, v41
  v_fmac_f32_e32 v18, s33, v42
  v_fmac_f32_e32 v19, s33, v43
  s_waitcnt vmcnt(0)                      ; mx[6..7] ready!
  v_fmac_f32_e32 v16, s34, v4
  v_fmac_f32_e32 v17, s34, v5
  v_fmac_f32_e32 v18, s34, v6
  v_fmac_f32_e32 v19, s34, v7
  v_fmac_f32_e32 v16, s35, v8
  v_fmac_f32_e32 v17, s35, v9
  v_fmac_f32_e32 v18, s35, v10
  v_fmac_f32_e32 v19, s35, v11
  s_branch .Lmshc_stage2

.Lmshc_b_sc_slow:
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v24, s26
  v_mul_f32_e32 v24, 0xbfb8aa3b, v24
  v_exp_f32_e32 v24, v24
  v_add_f32_e32 v24, 0x3f800000, v24
  v_rcp_f32_e32 v24, v24
  v_mov_b32_e32 v25, v24
  v_mov_b32_e32 v26, v24
  v_mov_b32_e32 v27, v24
  s_branch .Lmshc_b_done
.Lmshc_b_vec:
  global_load_b128 v[24:27], v3, s[10:11]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v24, 0xbfb8aa3b, v24
  v_mul_f32_e32 v25, 0xbfb8aa3b, v25
  v_mul_f32_e32 v26, 0xbfb8aa3b, v26
  v_mul_f32_e32 v27, 0xbfb8aa3b, v27
  v_exp_f32_e32 v24, v24
  v_exp_f32_e32 v25, v25
  v_exp_f32_e32 v26, v26
  v_exp_f32_e32 v27, v27
  v_add_f32_e32 v24, 0x3f800000, v24
  v_add_f32_e32 v25, 0x3f800000, v25
  v_add_f32_e32 v26, 0x3f800000, v26
  v_add_f32_e32 v27, 0x3f800000, v27
  v_rcp_f32_e32 v24, v24
  v_rcp_f32_e32 v25, v25
  v_rcp_f32_e32 v26, v26
  v_rcp_f32_e32 v27, v27
.Lmshc_b_done:
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v16, v20, v24
  v_mul_f32_e32 v17, v21, v25
  v_mul_f32_e32 v18, v22, v26
  v_mul_f32_e32 v19, v23, v27

  s_mov_b32 s22, 0
.Lmshc_wsum_lp:
  s_cmp_lt_u32 s22, s14
  s_cbranch_scc0 .Lmshc_stage2
  s_lshl_b32       s23, s22, 2
  s_load_b32       s26, s[6:7], s23
  global_load_b128 v[4:7], v3, s[4:5]
  s_waitcnt lgkmcnt(0)
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v16, s26, v4
  v_fmac_f32_e32 v17, s26, v5
  v_fmac_f32_e32 v18, s26, v6
  v_fmac_f32_e32 v19, s26, v7
  s_add_u32  s4,  s4,  s15
  s_addc_u32 s5,  s5,  0
  s_add_u32  s22, s22, 1
  s_branch .Lmshc_wsum_lp

.Lmshc_stage2:
  s_load_b128 s[4:7],   s[0:1], 0x20      ; r_va(4:5), inj_va(6:7)
  s_load_b64  s[10:11], s[0:1], 0x30      ; w_norm_va(10:11)
  s_load_b64  s[12:13], s[0:1], 0x38      ; r_dst_va(12:13)
  s_load_b64  s[14:15], s[0:1], 0x40      ; xn_dst_va(14:15)
  s_load_b128 s[16:19], s[0:1], 0x64      ; hc|par_flag(16), s1(17), s2(18), eps(19)
  s_load_b32  s20,      s[0:1], 0x74      ; w_nb1_norm(20)
  s_waitcnt lgkmcnt(0)

  ; Check par_hc (bit 31 of s16): if set, run single stream h = s2; else loop h = 0..hc-1
  s_and_b32    s27, s16, 0x7fffffff       ; hc
  s_bitcmp1_b32 s16, 31
  s_cbranch_scc1 .Lmshc_par_mode
  s_barrier
  s_mov_b32    s22, 0                     ; h_start = 0
  s_mov_b32    s21, s27                   ; h_end = hc
  s_branch     .Lmshc_hc_init
.Lmshc_par_mode:
  s_mov_b32    s22, s2                    ; h_start = wg_x
  s_add_u32    s21, s2,  1                ; h_end = wg_x + 1
.Lmshc_hc_init:
  s_mul_i32    s24, s3,  s27              ; t * hc
  s_add_u32    s24, s24, s22              ; t * hc + h_start
  s_lshl_b32   s25, s24, 2
  s_add_u32    s6,  s6,  s25
  s_addc_u32   s7,  s7,  0

  s_lshl_b32   s28, s24, 13
  s_lshr_b32   s29, s24, 19
  s_add_u32    s4,  s4,  s28
  s_addc_u32   s5,  s5,  s29
  s_add_u32    s12, s12, s28
  s_addc_u32   s13, s13, s29
  s_add_u32    s14, s14, s28
  s_addc_u32   s15, s15, s29

  s_mul_i32    s28, s22, s20
  s_mul_hi_u32 s29, s22, s20
  s_add_u32    s10, s10, s28
  s_addc_u32   s11, s11, s29
  s_load_b64   s[50:51], s[0:1], 0x78     ; q8_va
  s_waitcnt lgkmcnt(0)
  s_or_b32     s28, s50, s51
  s_cmp_eq_u32 s28, 0
  s_cbranch_scc1 .Lmshc_hc_lp
  s_mov_b32    s28, 3072
  s_bitcmp1_b32 s50, 0
  s_cselect_b32 s28, 2304, s28
  s_mul_i32    s29, s24, s28
  s_mul_hi_u32 s30, s24, s28
  s_add_u32    s50, s50, s29
  s_addc_u32   s51, s51, s30

.Lmshc_hc_lp:
  s_cmp_lt_u32 s22, s21
  s_cbranch_scc0 .Lmshc_exit

  s_load_b32       s26,     s[6:7],   0x0
  global_load_b128 v[4:7],  v3, s[4:5]    ; r[h]
  global_load_b128 v[8:11], v3, s[10:11]  ; w_norm[h]

  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v2, s26
  v_mul_f32_e32 v2, s17, v2
  v_mul_f32_e32 v2, 0xbfb8aa3b, v2
  v_exp_f32_e32 v2, v2
  v_add_f32_e32 v2, 0x3f800000, v2
  v_rcp_f32_e32 v2, v2
  v_mul_f32_e32 v2, s18, v2               ; w_h

  s_waitcnt vmcnt(1)
  v_fmac_f32_e32 v4, v16, v2
  v_fmac_f32_e32 v5, v17, v2
  v_fmac_f32_e32 v6, v18, v2
  v_fmac_f32_e32 v7, v19, v2

  global_store_b128 v3, v[4:7], s[12:13]  ; store r_dst[h]

  v_mul_f32_e32  v1, v4, v4
  v_fmac_f32_e32 v1, v5, v5
  v_fmac_f32_e32 v1, v6, v6
  v_fmac_f32_e32 v1, v7, v7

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

  s_and_b32  s23, s22, 1
  s_lshl_b32 s23, s23, 6
  v_cmp_eq_u32_e32 vcc_lo, 0, v12
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lmshc_sk
  v_add_nc_u32_e32 v14, s23, v13
  ds_store_b32     v14, v1
  s_waitcnt lgkmcnt(0)
.Lmshc_sk:
  s_mov_b32 exec_lo, s33
  s_barrier

  v_mov_b32_e32 v14, s23
  ds_load_b128 v[20:23], v14
  ds_load_b128 v[24:27], v14 offset:16
  ds_load_b128 v[28:31], v14 offset:32
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v20, v20, v21
  v_add_f32_e32 v22, v22, v23
  v_add_f32_e32 v24, v24, v25
  v_add_f32_e32 v26, v26, v27
  v_add_f32_e32 v28, v28, v29
  v_add_f32_e32 v30, v30, v31
  v_add_f32_e32 v20, v20, v22
  v_add_f32_e32 v20, v20, v24
  v_add_f32_e32 v20, v20, v26
  v_add_f32_e32 v20, v20, v28
  v_add_f32_e32 v20, v20, v30
  ds_load_b128  v[24:27], v14 offset:48
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v24, v24, v25
  v_add_f32_e32 v26, v26, v27
  v_add_f32_e32 v24, v24, v26
  v_add_f32_e32 v1,  v20, v24
  v_mul_f32_e32 v1,  0x3a000000, v1       ; * (1 / 2048.0f)
  v_add_f32_e32 v1,  s19, v1              ; + eps
  v_rsq_f32_e32 v15, v1                   ; inv_rms

  s_waitcnt vmcnt(0)                      ; w_norm[h] ready
  v_mul_f32_e32 v4, v4, v15
  v_mul_f32_e32 v5, v5, v15
  v_mul_f32_e32 v6, v6, v15
  v_mul_f32_e32 v7, v7, v15
  v_mul_f32_e32 v4, v4, v8
  v_mul_f32_e32 v5, v5, v9
  v_mul_f32_e32 v6, v6, v10
  v_mul_f32_e32 v7, v7, v11
  global_store_b128 v3, v[4:7], s[14:15]  ; store xn_dst[h]
  s_or_b32     s28, s50, s51
  s_cmp_eq_u32 s28, 0
  s_cbranch_scc1 .Lmshc_noq8
  s_bitcmp1_b32 s50, 0
  s_cbranch_scc1 .Lmshc_q8_pq
  v_lshrrev_b32_e32 v26, 3, v0
  v_mul_lo_u32      v26, v26, 48
  v_and_b32_e32     v27, 7, v0
  v_lshl_add_u32    v26, v27, 2, v26
  s_mov_b32 s28, 0x7fffffff
  s_mov_b32 s29, 0x3c010204
  s_mov_b32 s30, 0x42fe0000
  s_mov_b32 s31, -127
  s_mov_b32 s32, 127
  v_and_b32_e32 v20, s28, v4
  v_and_b32_e32 v21, s28, v5
  v_max_f32_e32 v20, v20, v21
  v_and_b32_e32 v21, s28, v6
  v_max_f32_e32 v20, v20, v21
  v_and_b32_e32 v21, s28, v7
  v_max_f32_e32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v20, v20, v21
  v_mul_f32_e32 v22, s29, v20
  v_rcp_f32_e32 v21, v20
  v_mul_f32_e32 v21, s30, v21
  v_cmp_lt_f32_e32 vcc_lo, 0, v20
  v_cndmask_b32_e32 v21, 0, v21, vcc_lo
  v_mul_f32_e32 v4,   v4,   v21
  v_mul_f32_e32 v5, v5, v21
  v_mul_f32_e32 v6, v6, v21
  v_mul_f32_e32 v7, v7, v21
  v_rndne_f32_e32 v4,   v4
  v_rndne_f32_e32 v5, v5
  v_rndne_f32_e32 v6, v6
  v_rndne_f32_e32 v7, v7
  v_cvt_i32_f32_e32 v4,   v4
  v_cvt_i32_f32_e32 v5, v5
  v_cvt_i32_f32_e32 v6, v6
  v_cvt_i32_f32_e32 v7, v7
  v_min_i32_e32 v4,   s32, v4
  v_min_i32_e32 v5, s32, v5
  v_min_i32_e32 v6, s32, v6
  v_min_i32_e32 v7, s32, v7
  v_max_i32_e32 v4,   s31, v4
  v_max_i32_e32 v5, s31, v5
  v_max_i32_e32 v6, s31, v6
  v_max_i32_e32 v7, s31, v7
  v_and_b32_e32 v23, 0xff, v4
  v_and_b32_e32 v24, 0xff, v5
  v_lshl_or_b32 v23, v24, 8,  v23
  v_and_b32_e32 v24, 0xff, v6
  v_lshl_or_b32 v23, v24, 16, v23
  v_and_b32_e32 v24, 0xff, v7
  v_lshl_or_b32 v23, v24, 24, v23
  global_store_b32 v26, v23, s[50:51]
  v_add_nc_u32_e32 v23, v4,   v5
  v_add_nc_u32_e32 v24, v6, v7
  v_add_nc_u32_e32 v23, v23,   v24
  ds_swizzle_b32 v24, v23 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32 v23, v23, v24
  ds_swizzle_b32 v24, v23 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32 v23, v23, v24
  v_cvt_f32_i32_e32 v23, v23
  v_mul_f32_e32 v23, v23, v22
  ds_swizzle_b32 v24, v23 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v25, v23, v24
  v_and_b32_e32 v20, 7, v0
  v_cmp_eq_u32_e32 vcc_lo, 0, v20
  s_and_saveexec_b32 s33, vcc_lo
  global_store_b128 v26, v[22:25], s[50:51] offset:32
  s_mov_b32 exec_lo, s33
  s_add_u32  s50, s50, 3072
  s_addc_u32 s51, s51, 0
  s_branch .Lmshc_noq8
.Lmshc_q8_pq:
  s_and_b32  s34, s50, -2
  s_mov_b32  s35, s51
  v_lshrrev_b32_e32 v26, 5, v0            ; wave (0..15)
  v_mul_lo_u32      v26, v26, 144
  v_lshl_add_u32    v26, v12, 2, v26      ; wave*144 + lane*4
)ASM";
    emit_fwht128_q8_pq_contig(s, 4, 5, 6, 7, 28, 26, 12, 34, 28);
    s += R"ASM(  s_add_u32  s50, s50, 2304
  s_addc_u32 s51, s51, 0
.Lmshc_noq8:

  s_add_u32  s4,  s4,  8192
  s_addc_u32 s5,  s5,  0
  s_add_u32  s12, s12, 8192
  s_addc_u32 s13, s13, 0
  s_add_u32  s14, s14, 8192
  s_addc_u32 s15, s15, 0
  s_add_u32  s10, s10, s20
  s_addc_u32 s11, s11, 0
  s_add_u32  s6,  s6,  4
  s_addc_u32 s7,  s7,  0
  s_add_u32  s22, s22, 1
  s_branch .Lmshc_hc_lp
.Lmshc_exit:
  s_endpgm
.end_kernel

    ; =========================================================================
    ; rms_norm_mul_sig_d128_f32: zero-LDS wave32 fused RMS_NORM(128) * w * sigmoid(z)
    ;   Eliminates 30 bin_2d_vec4_f32 launches + 30 barriers/tok on Qwen4 GDN layers!
    ;   grid = { nrows, 1, 1 }, wg = { 32, 1, 1 }, lds = 0.
    ; =========================================================================
.kernel rms_norm_mul_sig_d128_f32
  .workgroup_id x
  .vgprs 24
  .sgprs 32
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 32
  .arg by_value 0 64

  s_load_b128 s[4:7],   s[0:1], 0x00      ; x_va, w_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; z_va, dst_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; x_nb1, w_nb1, z_nb1, dst_nb1
  s_load_b32  s16,      s[0:1], 0x30      ; eps
  v_lshlrev_b32_e32 v3, 4, v0             ; lane * 16 (4 floats)
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s18, s2, s12
  s_mul_hi_u32 s19, s2, s12
  s_add_u32    s4,  s4, s18
  s_addc_u32   s5,  s5, s19

  s_mul_i32    s18, s2, s13
  s_mul_hi_u32 s19, s2, s13
  s_add_u32    s6,  s6, s18
  s_addc_u32   s7,  s7, s19

  s_mul_i32    s18, s2, s14
  s_mul_hi_u32 s19, s2, s14
  s_add_u32    s8,  s8, s18
  s_addc_u32   s9,  s9, s19

  s_mul_i32    s18, s2, s15
  s_mul_hi_u32 s19, s2, s15
  s_add_u32    s10, s10, s18
  s_addc_u32   s11, s11, s19

  global_load_b128 v[4:7],   v3, s[4:5]   ; x
  global_load_b128 v[8:11],  v3, s[6:7]   ; w
  global_load_b128 v[12:15], v3, s[8:9]   ; z
  s_waitcnt vmcnt(2)

  v_mul_f32_e32  v1, v4, v4
  v_fmac_f32_e32 v1, v5, v5
  v_fmac_f32_e32 v1, v6, v6
  v_fmac_f32_e32 v1, v7, v7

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

  v_mul_f32_e32 v1, 0x3c000000, v1        ; * (1 / 128.0f)
  v_add_f32_e32 v1, s16, v1               ; + eps
  v_rsq_f32_e32 v1, v1                    ; inv_rms

  s_waitcnt vmcnt(0)                      ; w and z ready
  v_mul_f32_e32 v12, 0xbfb8aa3b, v12
  v_mul_f32_e32 v13, 0xbfb8aa3b, v13
  v_mul_f32_e32 v14, 0xbfb8aa3b, v14
  v_mul_f32_e32 v15, 0xbfb8aa3b, v15
  v_exp_f32_e32 v12, v12
  v_exp_f32_e32 v13, v13
  v_exp_f32_e32 v14, v14
  v_exp_f32_e32 v15, v15
  v_add_f32_e32 v12, 0x3f800000, v12
  v_add_f32_e32 v13, 0x3f800000, v13
  v_add_f32_e32 v14, 0x3f800000, v14
  v_add_f32_e32 v15, 0x3f800000, v15
  v_rcp_f32_e32 v12, v12
  v_rcp_f32_e32 v13, v13
  v_rcp_f32_e32 v14, v14
  v_rcp_f32_e32 v15, v15

  v_mul_f32_e32 v4, v4, v1
  v_mul_f32_e32 v5, v5, v1
  v_mul_f32_e32 v6, v6, v1
  v_mul_f32_e32 v7, v7, v1
  v_mul_f32_e32 v8, v8, v12
  v_mul_f32_e32 v9, v9, v13
  v_mul_f32_e32 v10, v10, v14
  v_mul_f32_e32 v11, v11, v15
  v_mul_f32_e32 v4, v4, v8
  v_mul_f32_e32 v5, v5, v9
  v_mul_f32_e32 v6, v6, v10
  v_mul_f32_e32 v7, v7, v11
  global_store_b128 v3, v[4:7], s[10:11]
  s_load_b64   s[20:21], s[0:1], 0x38     ; q8_va (bit 0 = q8_pq128 mode)
  s_waitcnt lgkmcnt(0)
  s_or_b32     s22, s20, s21
  s_cmp_eq_u32 s22, 0
  s_cbranch_scc1 .Lrnm_done
  s_bitcmp1_b32 s20, 1
  s_cbranch_scc1 .Lrnm_q816
  s_bitcmp1_b32 s20, 0
  s_cbranch_scc1 .Lrnm_pq
  ; q8_va += row * 192 (4 blocks * 48 bytes per 128-dim row)
  s_mul_i32    s22, s2, 192
  s_mul_hi_u32 s23, s2, 192
  s_add_u32    s20, s20, s22
  s_addc_u32   s21, s21, s23
  v_lshrrev_b32_e32 v18, 3, v0
  v_mul_lo_u32      v18, v18, 48
  v_and_b32_e32     v19, 7, v0
  v_lshl_add_u32    v18, v19, 2, v18
  s_mov_b32 s22, 0x7fffffff
  s_mov_b32 s23, 0x3c010204
  s_mov_b32 s24, 0x42fe0000
  s_mov_b32 s25, -127
  s_mov_b32 s26, 127
  v_and_b32_e32 v8, s22, v4
  v_and_b32_e32 v9, s22, v5
  v_max_f32_e32 v8, v8, v9
  v_and_b32_e32 v9, s22, v6
  v_max_f32_e32 v8, v8, v9
  v_and_b32_e32 v9, s22, v7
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
  v_mul_f32_e32 v12, s23, v8
  v_rcp_f32_e32 v9, v8
  v_mul_f32_e32 v9, s24, v9
  v_cmp_lt_f32_e32 vcc_lo, 0, v8
  v_cndmask_b32_e32 v9, 0, v9, vcc_lo
  v_mul_f32_e32 v4,   v4,   v9
  v_mul_f32_e32 v5, v5, v9
  v_mul_f32_e32 v6, v6, v9
  v_mul_f32_e32 v7, v7, v9
  v_rndne_f32_e32 v4,   v4
  v_rndne_f32_e32 v5, v5
  v_rndne_f32_e32 v6, v6
  v_rndne_f32_e32 v7, v7
  v_cvt_i32_f32_e32 v4,   v4
  v_cvt_i32_f32_e32 v5, v5
  v_cvt_i32_f32_e32 v6, v6
  v_cvt_i32_f32_e32 v7, v7
  v_min_i32_e32 v4,   s26, v4
  v_min_i32_e32 v5, s26, v5
  v_min_i32_e32 v6, s26, v6
  v_min_i32_e32 v7, s26, v7
  v_max_i32_e32 v4,   s25, v4
  v_max_i32_e32 v5, s25, v5
  v_max_i32_e32 v6, s25, v6
  v_max_i32_e32 v7, s25, v7
  v_and_b32_e32 v13, 0xff, v4
  v_and_b32_e32 v14, 0xff, v5
  v_lshl_or_b32 v13, v14, 8,  v13
  v_and_b32_e32 v14, 0xff, v6
  v_lshl_or_b32 v13, v14, 16, v13
  v_and_b32_e32 v14, 0xff, v7
  v_lshl_or_b32 v13, v14, 24, v13
  global_store_b32 v18, v13, s[20:21]
  v_add_nc_u32_e32 v13, v4,   v5
  v_add_nc_u32_e32 v14, v6, v7
  v_add_nc_u32_e32 v13, v13,   v14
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
  s_and_saveexec_b32 s29, vcc_lo
  global_store_b128 v18, v[12:15], s[20:21] offset:32
  s_mov_b32 exec_lo, s29
  s_branch .Lrnm_done
.Lrnm_q816:
  s_and_b32    s20, s20, -3
  s_mul_i32    s22, s2, 192
  s_mul_hi_u32 s23, s2, 192
  s_add_u32    s20, s20, s22
  s_addc_u32   s21, s21, s23
  s_mov_b32    s22, 0x7fffffff
  s_mov_b32    s23, 0x3c010204
  s_mov_b32    s24, 0x42fe0000
  s_mov_b32    s25, -127
  s_mov_b32    s26, 127
  v_and_b32_e32 v8, s22, v4
  v_and_b32_e32 v10, s22, v5
  v_max_f32_e32 v8, v8, v10
  v_and_b32_e32 v10, s22, v6
  v_max_f32_e32 v8, v8, v10
  v_and_b32_e32 v10, s22, v7
  v_max_f32_e32 v8, v8, v10
  v_add_f32_e32 v9, v4, v5
  v_add_f32_e32 v10, v6, v7
  v_add_f32_e32 v9, v9, v10
  ds_swizzle_b32 v10, v8 offset:0x081f
  ds_swizzle_b32 v11, v9 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v8, v8, v10
  v_add_f32_e32 v9, v9, v11
  ds_swizzle_b32 v10, v8 offset:0x041f
  ds_swizzle_b32 v11, v9 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v8, v8, v10
  v_add_f32_e32 v9, v9, v11
  v_mul_f32_e32 v12, s23, v8
  v_mul_f32_e32 v13, 0x3e800000, v9
  v_rcp_f32_e32 v14, v8
  v_mul_f32_e32 v14, s24, v14
  v_cmp_lt_f32_e32 vcc_lo, 0, v8
  v_cndmask_b32_e32 v14, 0, v14, vcc_lo
  v_mul_f32_e32 v4, v4, v14
  v_mul_f32_e32 v5, v5, v14
  v_mul_f32_e32 v6, v6, v14
  v_mul_f32_e32 v7, v7, v14
  v_rndne_f32_e32 v4, v4
  v_rndne_f32_e32 v5, v5
  v_rndne_f32_e32 v6, v6
  v_rndne_f32_e32 v7, v7
  v_cvt_i32_f32_e32 v4, v4
  v_cvt_i32_f32_e32 v5, v5
  v_cvt_i32_f32_e32 v6, v6
  v_cvt_i32_f32_e32 v7, v7
  v_min_i32_e32 v4, s26, v4
  v_min_i32_e32 v5, s26, v5
  v_min_i32_e32 v6, s26, v6
  v_min_i32_e32 v7, s26, v7
  v_max_i32_e32 v4, s25, v4
  v_max_i32_e32 v5, s25, v5
  v_max_i32_e32 v6, s25, v6
  v_max_i32_e32 v7, s25, v7
  v_and_b32_e32 v15, 0xff, v4
  v_and_b32_e32 v10, 0xff, v5
  v_lshl_or_b32 v15, v10, 8, v15
  v_and_b32_e32 v10, 0xff, v6
  v_lshl_or_b32 v15, v10, 16, v15
  v_and_b32_e32 v10, 0xff, v7
  v_lshl_or_b32 v15, v10, 24, v15
  v_lshrrev_b32_e32 v18, 2, v0
  v_mul_lo_u32      v18, v18, 24
  v_and_b32_e32     v19, 3, v0
  v_lshl_add_u32    v19, v19, 2, v18
  global_store_b32  v19, v15, s[20:21]
  v_and_b32_e32     v10, 3, v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v10
  s_and_saveexec_b32 s29, vcc_lo
  global_store_b64  v18, v[12:13], s[20:21] offset:16
  s_mov_b32 exec_lo, s29
  s_branch .Lrnm_done
.Lrnm_pq:
  s_and_b32    s20, s20, -2
  s_mul_i32    s22, s2, 144
  s_mul_hi_u32 s23, s2, 144
  s_add_u32    s20, s20, s22
  s_addc_u32   s21, s21, s23
  v_lshlrev_b32_e32 v18, 2, v0
)ASM";
    emit_fwht128_q8_pq_contig(s, 4, 5, 6, 7, 8, 18, 0, 20, 22);
    s += R"ASM(.Lrnm_done:
  s_endpgm
.end_kernel

; =========================================================================
; dsv4_hc_pre_f32: grid = { ceil(n_embd/64), n_tokens, 1 }, wg = { 64, 1, 1 }
;   dst[i, t] = scale * sum_{h=0..hc-1} x[i, h, t] * (gated ? sigmoid(w[i,h,t]) : w[h,t])
; =========================================================================
.kernel dsv4_hc_pre_f32
  .workgroup_id x y
  .vgprs 12
  .sgprs 32
  .kernarg_size 64
  .max_workgroup_size 64
  .arg by_value 0 64

  s_load_b128 s[4:7],   s[0:1], 0x0       ; x_va, w_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; dst_va, n_embd, hc
  s_load_b128 s[12:15], s[0:1], 0x20      ; gated, scale, nbx1, nbx2
  s_load_b128 s[16:19], s[0:1], 0x30      ; nbw0, nbw1, nbw2, nbd1
  v_lshl_add_u32 v1, s2, 6, v0            ; i = wg_x*64 + tid
  s_waitcnt lgkmcnt(0)

  v_cmp_gt_u32_e32 vcc_lo, s10, v1
  s_and_saveexec_b32 s20, vcc_lo
  s_cbranch_execz .Ldhp_done

  ; x_va += t * nbx2
  s_mul_i32    s21, s3, s15
  s_mul_hi_u32 s22, s3, s15
  s_add_u32    s4,  s4, s21
  s_addc_u32   s5,  s5, s22

  ; dst_va += t * nbd1
  s_mul_i32    s21, s3, s19
  s_mul_hi_u32 s22, s3, s19
  s_add_u32    s8,  s8, s21
  s_addc_u32   s9,  s9, s22

  ; w_va += t * (gated ? nbw2 : nbw1)
  s_cmp_eq_u32 s12, 0
  s_cbranch_scc1 .Ldhp_wt_ungated
  s_mul_i32    s21, s3, s18
  s_mul_hi_u32 s22, s3, s18
  s_branch .Ldhp_wt_add
.Ldhp_wt_ungated:
  s_mul_i32    s21, s3, s17
  s_mul_hi_u32 s22, s3, s17
.Ldhp_wt_add:
  s_add_u32    s6,  s6, s21
  s_addc_u32   s7,  s7, s22

  v_lshlrev_b32_e32 v2, 2, v1             ; byte off = i * 4
  v_mov_b32_e32     v3, 0                 ; sum = 0.0f
  s_mov_b32         s23, 0                ; ih = 0
.Ldhp_loop:
  s_cmp_lt_u32 s23, s11
  s_cbranch_scc0 .Ldhp_store
  global_load_b32 v4, v2, s[4:5]          ; xv
  s_cmp_eq_u32 s12, 0
  s_cbranch_scc1 .Ldhp_w_scalar
  ; gated: load w[i, ih, t] and apply sigmoid
  global_load_b32 v5, v2, s[6:7]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32   v5, 0xbfb8aa3b, v5
  v_exp_f32_e32   v5, v5
  v_add_f32_e32   v5, 0x3f800000, v5
  v_rcp_f32_e32   v5, v5
  v_fmac_f32_e32  v3, v4, v5
  s_add_u32       s6, s6, s17             ; w_va += nbw1
  s_addc_u32      s7, s7, 0
  s_branch .Ldhp_next
.Ldhp_w_scalar:
  s_load_b32      s24, s[6:7], 0x0        ; w[ih, t]
  s_waitcnt vmcnt(0) lgkmcnt(0)
  v_fmac_f32_e32  v3, s24, v4
  s_add_u32       s6, s6, s16             ; w_va += nbw0
  s_addc_u32      s7, s7, 0
.Ldhp_next:
  s_add_u32       s4, s4, s14             ; x_va += nbx1
  s_addc_u32      s5, s5, 0
  s_add_u32       s23, s23, 1
  s_branch .Ldhp_loop

.Ldhp_store:
  v_mul_f32_e32    v3, s13, v3            ; scale * sum
  global_store_b32 v2, v3, s[8:9]
.Ldhp_done:
  s_endpgm
.end_kernel

; =========================================================================
; dsv4_hc_post_f32: grid = { ceil(n_embd/64), hc, n_tokens }, wg = { 64, 1, 1 }
;   dst[i, idst, it] = x[i, it]*post[idst, it] + (comb ? sum_s r[i,s,it]*comb[idst,s,it] : r[i,idst,it])
; =========================================================================
.kernel dsv4_hc_post_f32
  .workgroup_id x y z
  .vgprs 12
  .sgprs 40
  .kernarg_size 88
  .max_workgroup_size 64
  .arg by_value 0 88

  s_load_b128 s[8:11],  s[0:1], 0x0       ; x_va, r_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; p_va, c_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; dst_va, n_embd, hc
  s_load_b128 s[20:23], s[0:1], 0x30      ; nbx1, nbr1, nbr2, nbp0
  s_load_b128 s[24:27], s[0:1], 0x40      ; nbp1, nbc0, nbc1, nbc2
  s_load_b64  s[28:29], s[0:1], 0x50      ; nbd1, nbd2
  v_lshl_add_u32 v1, s2, 6, v0            ; i = wg_x*64 + tid
  s_waitcnt lgkmcnt(0)

  ; s2=wg_x, s3=idst, s4=it
  v_cmp_gt_u32_e32 vcc_lo, s18, v1
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .Ldhpo_done

  ; x_va += it * nbx1
  s_mul_i32    s31, s4, s20
  s_mul_hi_u32 s32, s4, s20
  s_add_u32    s8,  s8, s31
  s_addc_u32   s9,  s9, s32

  ; p_va += idst * nbp0 + it * nbp1 -> load pv (s33)
  s_mul_i32    s31, s3, s23
  s_mul_hi_u32 s32, s3, s23
  s_add_u32    s12, s12, s31
  s_addc_u32   s13, s13, s32
  s_mul_i32    s31, s4, s24
  s_mul_hi_u32 s32, s4, s24
  s_add_u32    s12, s12, s31
  s_addc_u32   s13, s13, s32
  s_load_b32   s33, s[12:13], 0x0

  ; r_va += it * nbr2
  s_mul_i32    s31, s4, s22
  s_mul_hi_u32 s32, s4, s22
  s_add_u32    s10, s10, s31
  s_addc_u32   s11, s11, s32

  ; dst_va += idst * nbd1 + it * nbd2
  s_mul_i32    s31, s3, s28
  s_mul_hi_u32 s32, s3, s28
  s_add_u32    s16, s16, s31
  s_addc_u32   s17, s17, s32
  s_mul_i32    s31, s4, s29
  s_mul_hi_u32 s32, s4, s29
  s_add_u32    s16, s16, s31
  s_addc_u32   s17, s17, s32

  v_lshlrev_b32_e32 v2, 2, v1             ; byte off = i * 4
  global_load_b32 v3, v2, s[8:9]          ; xv
  s_waitcnt vmcnt(0) lgkmcnt(0)
  v_mul_f32_e32 v3, s33, v3               ; sum = xv * pv

  ; Check if comb_va != 0
  s_or_b32     s31, s14, s15
  s_cmp_eq_u32 s31, 0
  s_cbranch_scc0 .Ldhpo_comb

  ; No comb: sum += r[i, idst, it]
  s_mul_i32    s31, s3, s21
  s_mul_hi_u32 s32, s3, s21
  s_add_u32    s10, s10, s31
  s_addc_u32   s11, s11, s32
  global_load_b32 v4, v2, s[10:11]
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v3, v3, v4
  s_branch .Ldhpo_store

.Ldhpo_comb:
  ; c_va += idst * nbc0 + it * nbc2
  s_mul_i32    s31, s3, s25
  s_mul_hi_u32 s32, s3, s25
  s_add_u32    s14, s14, s31
  s_addc_u32   s15, s15, s32
  s_mul_i32    s31, s4, s27
  s_mul_hi_u32 s32, s4, s27
  s_add_u32    s14, s14, s31
  s_addc_u32   s15, s15, s32

  s_mov_b32 s34, 0                        ; isrc = 0
.Ldhpo_loop:
  s_cmp_lt_u32 s34, s19
  s_cbranch_scc0 .Ldhpo_store
  s_load_b32      s35, s[14:15], 0x0      ; comb[idst, isrc, it]
  global_load_b32 v4,  v2, s[10:11]       ; r[i, isrc, it]
  s_waitcnt vmcnt(0) lgkmcnt(0)
  v_fmac_f32_e32  v3, s35, v4
  s_add_u32       s10, s10, s21           ; r_va += nbr1
  s_addc_u32      s11, s11, 0
  s_add_u32       s14, s14, s26           ; c_va += nbc1
  s_addc_u32      s15, s15, 0
  s_add_u32       s34, s34, 1
  s_branch .Ldhpo_loop

.Ldhpo_store:
  global_store_b32 v2, v3, s[16:17]
.Ldhpo_done:
  s_endpgm
.end_kernel

; =========================================================================
; lightning_indexer_f32: grid = { n_kv, n_tokens, n_stream }, wg = { 32, 1, 1 }
;   dst[ik, t, s] = sum_{h=0..n_head-1} max(dot(q[h,t,s], k[ik,s]), 0) * w[h,t,s] + f16(m[ik,t,s])
;   Supports k as F16 or F32, arbitrary n_embd.
; =========================================================================
.kernel lightning_indexer_f32
  .workgroup_id x y z
  .vgprs 16
  .sgprs 48
  .kernarg_size 104
  .max_workgroup_size 32
  .arg by_value 0 104

  s_load_b128 s[8:11],  s[0:1], 0x0       ; q_va, k_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; w_va, m_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; dst_va, n_embd, n_head
  s_load_b128 s[20:23], s[0:1], 0x30      ; k_is_f16, nem3, nbq1, nbq2
  s_load_b128 s[24:27], s[0:1], 0x40      ; nbq3, nbk2, nbk3, nbw1
  s_load_b128 s[28:31], s[0:1], 0x50      ; nbw3, nbm1, nbm3, nbd1
  s_load_b32  s32,      s[0:1], 0x60      ; nbd3
  s_waitcnt lgkmcnt(0)

  ; s2 = ik, s3 = t, s4 = s
  ; sm = s % nem3 -> s33
  s_mov_b32 s33, s4
.Lli_smod:
  s_cmp_ge_u32 s33, s21
  s_cbranch_scc0 .Lli_smod_done
  s_sub_u32 s33, s33, s21
  s_branch .Lli_smod
.Lli_smod_done:

  ; q_va += t * nbq2 + s * nbq3
  s_mul_i32    s34, s3, s23
  s_mul_hi_u32 s35, s3, s23
  s_add_u32    s8,  s8, s34
  s_addc_u32   s9,  s9, s35
  s_mul_i32    s34, s4, s24
  s_mul_hi_u32 s35, s4, s24
  s_add_u32    s8,  s8, s34
  s_addc_u32   s9,  s9, s35

  ; k_va += ik * nbk2 + s * nbk3
  s_mul_i32    s34, s2, s25
  s_mul_hi_u32 s35, s2, s25
  s_add_u32    s10, s10, s34
  s_addc_u32   s11, s11, s35
  s_mul_i32    s34, s4, s26
  s_mul_hi_u32 s35, s4, s26
  s_add_u32    s10, s10, s34
  s_addc_u32   s11, s11, s35

  ; w_va += t * nbw1 + s * nbw3
  s_mul_i32    s34, s3, s27
  s_mul_hi_u32 s35, s3, s27
  s_add_u32    s12, s12, s34
  s_addc_u32   s13, s13, s35
  s_mul_i32    s34, s4, s28
  s_mul_hi_u32 s35, s4, s28
  s_add_u32    s12, s12, s34
  s_addc_u32   s13, s13, s35

  ; m_va += t * nbm1 + sm * nbm3 + ik * 2
  s_mul_i32    s34, s3, s29
  s_mul_hi_u32 s35, s3, s29
  s_add_u32    s14, s14, s34
  s_addc_u32   s15, s15, s35
  s_mul_i32    s34, s33, s30
  s_mul_hi_u32 s35, s33, s30
  s_add_u32    s14, s14, s34
  s_addc_u32   s15, s15, s35
  s_lshl_b32   s34, s2, 1
  s_lshr_b32   s35, s2, 31
  s_add_u32    s14, s14, s34
  s_addc_u32   s15, s15, s35

  ; dst_va += t * nbd1 + s * nbd3 + ik * 4
  s_mul_i32    s34, s3, s31
  s_mul_hi_u32 s35, s3, s31
  s_add_u32    s16, s16, s34
  s_addc_u32   s17, s17, s35
  s_mul_i32    s34, s4, s32
  s_mul_hi_u32 s35, s4, s32
  s_add_u32    s16, s16, s34
  s_addc_u32   s17, s17, s35
  s_lshl_b32   s34, s2, 2
  s_lshr_b32   s35, s2, 30
  s_add_u32    s16, s16, s34
  s_addc_u32   s17, s17, s35

  v_mov_b32_e32 v10, 0                    ; total score = 0.0f
  s_mov_b32     s36, 0                    ; h = 0
.Lli_hloop:
  s_cmp_lt_u32 s36, s19
  s_cbranch_scc0 .Lli_finish

  s_lshl_b32 s37, s36, 2
  s_load_b32 s38, s[12:13], s37           ; w[h]

  v_mov_b32_e32 v4, 0                     ; qk = 0.0f
  v_mov_b32_e32 v1, v0                    ; d = lane
.Lli_dloop:
  v_cmp_gt_u32_e32 vcc_lo, s18, v1        ; d < n_embd
  s_and_saveexec_b32 s39, vcc_lo
  s_cbranch_execz .Lli_ddone
  v_lshlrev_b32_e32 v2, 2, v1             ; d * 4
  global_load_b32 v5, v2, s[8:9]          ; q[h, d]
  s_cmp_eq_u32 s20, 0
  s_cbranch_scc1 .Lli_kf32
  v_lshlrev_b32_e32 v3, 1, v1             ; d * 2
  global_load_u16 v6, v3, s[10:11]        ; k[ik, d] (f16)
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v6, v6
  s_branch .Lli_kfma
.Lli_kf32:
  global_load_b32 v6, v2, s[10:11]        ; k[ik, d] (f32)
  s_waitcnt vmcnt(0)
.Lli_kfma:
  v_fmac_f32_e32 v4, v5, v6
  s_mov_b32 exec_lo, s39
  v_add_nc_u32_e32 v1, 32, v1
  s_branch .Lli_dloop
.Lli_ddone:
  s_mov_b32 exec_lo, s39

  ; Wave32 butterfly sum -> qk (v4)
  ds_swizzle_b32 v7, v4 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v4, v4, v7
  ds_swizzle_b32 v7, v4 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v4, v4, v7
  ds_swizzle_b32 v7, v4 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v4, v4, v7
  ds_swizzle_b32 v7, v4 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v4, v4, v7
  ds_swizzle_b32 v7, v4 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v4, v4, v7

  ; score += max(qk, 0.0f) * w[h]
  v_max_f32_e32  v4, 0, v4
  v_fmac_f32_e32 v10, s38, v4

  s_add_u32  s8, s8, s22                  ; q_va += nbq1
  s_addc_u32 s9, s9, 0
  s_add_u32  s36, s36, 1
  s_branch .Lli_hloop

.Lli_finish:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s39, vcc_lo
  v_mov_b32_e32     v2, 0
  global_load_u16   v8, v2, s[14:15]      ; m[ik, t, sm] (f16)
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v8, v8
  v_add_f32_e32     v10, v10, v8
  global_store_b32  v2, v10, s[16:17]
  s_mov_b32 exec_lo, s39
  s_endpgm
.end_kernel

; =========================================================================
; top_k_mask_scatter: scatter kept mask entries into pre-filled -INF dst
;   grid = { ne1, ne2, ne3 }, wg = { 256, 1, 1 }
;   dst must be pre-filled with -INFINITY (F32 or F16) before launch.
; =========================================================================
.kernel top_k_mask_scatter
  .workgroup_id x y z
  .vgprs 16
  .sgprs 64
  .lds 0
  .kernarg_size 152
  .max_workgroup_size 256
  .arg by_value 0 8
  .arg by_value 8 8
  .arg by_value 16 8
  .arg by_value 24 8
  .arg by_value 32 8
  .arg by_value 40 8
  .arg by_value 48 4
  .arg by_value 52 4
  .arg by_value 56 4
  .arg by_value 60 4
  .arg by_value 64 4
  .arg by_value 68 4
  .arg by_value 72 4
  .arg by_value 76 4
  .arg by_value 80 4
  .arg by_value 84 4
  .arg by_value 88 4
  .arg by_value 92 4
  .arg by_value 96 4
  .arg by_value 100 4
  .arg by_value 104 4
  .arg by_value 108 4
  .arg by_value 112 4
  .arg by_value 116 4
  .arg by_value 120 4
  .arg by_value 124 4
  .arg by_value 128 4
  .arg by_value 132 4
  .arg by_value 136 4
  .arg by_value 140 4
  .arg by_value 144 4
  .arg by_value 148 4

  s_load_b128 s[8:11],  s[0:1], 0x00      ; mask_va, top_k_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; score_va, blocks_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; extra_va, dst_va
  s_load_b128 s[20:23], s[0:1], 0x30      ; n_kv, n_top, n_blk, n_pick
  s_load_b128 s[24:27], s[0:1], 0x40      ; n_extra, is_f16, nbm1, nbm2
  s_load_b128 s[28:31], s[0:1], 0x50      ; nbm3, nbt0, nbt1, nbt2
  s_load_b128 s[32:35], s[0:1], 0x60      ; nbt3, nbs0, nbs1, nbs2
  s_load_b128 s[36:39], s[0:1], 0x70      ; nbs3, nbb0, nbb1, nbe0
  s_load_b128 s[40:43], s[0:1], 0x80      ; nbe1, nbe2, nbe3, nbd1
  s_load_b64  s[44:45], s[0:1], 0x90      ; nbd2, nbd3
  s_waitcnt lgkmcnt(0)

  s_or_b32 s46, s12, s13                  ; has_score
  s_or_b32 s47, s14, s15                  ; has_blocks
  s_or_b32 s48, s16, s17                  ; has_extra

  ; mask_row = mask_va + i1*nbm1 + i2*nbm2 + i3*nbm3
  s_mul_i32    s56, s2, s26
  s_mul_hi_u32 s57, s2, s26
  s_add_u32    s8,  s8, s56
  s_addc_u32   s9,  s9, s57
  s_mul_i32    s56, s3, s27
  s_mul_hi_u32 s57, s3, s27
  s_add_u32    s8,  s8, s56
  s_addc_u32   s9,  s9, s57
  s_mul_i32    s56, s4, s28
  s_mul_hi_u32 s57, s4, s28
  s_add_u32    s8,  s8, s56
  s_addc_u32   s9,  s9, s57

  ; top_k_row = top_k_va + i1*nbt1 + i2*nbt2 + i3*nbt3
  s_mul_i32    s56, s2, s30
  s_mul_hi_u32 s57, s2, s30
  s_add_u32    s10, s10, s56
  s_addc_u32   s11, s11, s57
  s_mul_i32    s56, s3, s31
  s_mul_hi_u32 s57, s3, s31
  s_add_u32    s10, s10, s56
  s_addc_u32   s11, s11, s57
  s_mul_i32    s56, s4, s32
  s_mul_hi_u32 s57, s4, s32
  s_add_u32    s10, s10, s56
  s_addc_u32   s11, s11, s57

  ; score_row (if has_score)
  s_cmp_eq_u32 s46, 0
  s_cbranch_scc1 .Ltkm_no_score_ptr
  s_mul_i32    s56, s2, s34
  s_mul_hi_u32 s57, s2, s34
  s_add_u32    s12, s12, s56
  s_addc_u32   s13, s13, s57
  s_mul_i32    s56, s3, s35
  s_mul_hi_u32 s57, s3, s35
  s_add_u32    s12, s12, s56
  s_addc_u32   s13, s13, s57
  s_mul_i32    s56, s4, s36
  s_mul_hi_u32 s57, s4, s36
  s_add_u32    s12, s12, s56
  s_addc_u32   s13, s13, s57
.Ltkm_no_score_ptr:

  ; extra_row (if has_extra)
  s_cmp_eq_u32 s48, 0
  s_cbranch_scc1 .Ltkm_no_extra_ptr
  s_mul_i32    s56, s2, s40
  s_mul_hi_u32 s57, s2, s40
  s_add_u32    s16, s16, s56
  s_addc_u32   s17, s17, s57
  s_mul_i32    s56, s3, s41
  s_mul_hi_u32 s57, s3, s41
  s_add_u32    s16, s16, s56
  s_addc_u32   s17, s17, s57
  s_mul_i32    s56, s4, s42
  s_mul_hi_u32 s57, s4, s42
  s_add_u32    s16, s16, s56
  s_addc_u32   s17, s17, s57
.Ltkm_no_extra_ptr:

  ; dst_row = dst_va + i1*nbd1 + i2*nbd2 + i3*nbd3
  s_mul_i32    s56, s2, s43
  s_mul_hi_u32 s57, s2, s43
  s_add_u32    s18, s18, s56
  s_addc_u32   s19, s19, s57
  s_mul_i32    s56, s3, s44
  s_mul_hi_u32 s57, s3, s44
  s_add_u32    s18, s18, s56
  s_addc_u32   s19, s19, s57
  s_mul_i32    s56, s4, s45
  s_mul_hi_u32 s57, s4, s45
  s_add_u32    s18, s18, s56
  s_addc_u32   s19, s19, s57

  ; ---- Phase 1: top_k picks ----
  v_mov_b32_e32 v1, v0                    ; j = tid
.Ltkm_top_loop:
  v_cmp_gt_u32_e32 vcc_lo, s21, v1        ; j < n_top
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Ltkm_top_done

  v_mul_lo_u32    v3, v1, s29             ; j * nbt0
  global_load_b32 v2, v3, s[10:11]        ; p = top_k[j]
  s_waitcnt vmcnt(0)

  v_cmp_gt_u32_e32 vcc_lo, s23, v2        ; 0 <= p < n_pick
  s_and_saveexec_b32 s51, vcc_lo
  s_cbranch_execz .Ltkm_top_next

  s_cmp_eq_u32 s46, 0
  s_cbranch_scc1 .Ltkm_score_ok
  v_mul_lo_u32    v3, v2, s33             ; p * nbs0
  global_load_b32 v4, v3, s[12:13]        ; s = score[p]
  s_waitcnt vmcnt(0)
  v_cmp_lt_f32_e32 vcc_lo, 0xff800000, v4 ; -inf < s
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ltkm_top_next
.Ltkm_score_ok:

  s_cmp_eq_u32 s47, 0
  s_cbranch_scc0 .Ltkm_do_blocks

  ; No blocks: keep cell c = p
  v_cmp_gt_u32_e32 vcc_lo, s20, v2        ; 0 <= p < n_kv
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ltkm_top_next
  s_cmp_eq_u32 s25, 0
  s_cbranch_scc1 .Ltkm_nb_f32
  v_lshlrev_b32_e32 v7, 1, v2
  global_load_u16   v8, v7, s[8:9]
  s_waitcnt vmcnt(0)
  global_store_b16  v7, v8, s[18:19]
  s_branch .Ltkm_top_next
.Ltkm_nb_f32:
  v_lshlrev_b32_e32 v7, 2, v2
  global_load_b32   v8, v7, s[8:9]
  s_waitcnt vmcnt(0)
  global_store_b32  v7, v8, s[18:19]
  s_branch .Ltkm_top_next

.Ltkm_do_blocks:
  v_mul_lo_u32 v5, v2, s38                ; p * nbb1
  s_mov_b32    s52, 0                     ; k = 0
.Ltkm_blk_loop:
  s_cmp_lt_u32 s52, s22                   ; k < n_blk
  s_cbranch_scc0 .Ltkm_top_next
  s_mul_i32        s53, s52, s37          ; k * nbb0
  v_add_nc_u32_e32 v3, s53, v5            ; p*nbb1 + k*nbb0
  global_load_b32  v6, v3, s[14:15]       ; c = blocks[k, p]
  s_waitcnt vmcnt(0)
  v_cmp_gt_u32_e32 vcc_lo, s20, v6        ; 0 <= c < n_kv
  s_and_saveexec_b32 s54, vcc_lo
  s_cbranch_execz .Ltkm_blk_skip
  s_cmp_eq_u32 s25, 0
  s_cbranch_scc1 .Ltkm_blk_f32
  v_lshlrev_b32_e32 v7, 1, v6
  global_load_u16   v8, v7, s[8:9]
  s_waitcnt vmcnt(0)
  global_store_b16  v7, v8, s[18:19]
  s_branch .Ltkm_blk_skip
.Ltkm_blk_f32:
  v_lshlrev_b32_e32 v7, 2, v6
  global_load_b32   v8, v7, s[8:9]
  s_waitcnt vmcnt(0)
  global_store_b32  v7, v8, s[18:19]
.Ltkm_blk_skip:
  s_mov_b32 exec_lo, s54
  s_add_u32 s52, s52, 1
  s_branch .Ltkm_blk_loop

.Ltkm_top_next:
  s_mov_b32 exec_lo, s51
  s_mov_b32 exec_lo, s50
  v_add_nc_u32_e32 v1, 256, v1
  s_branch .Ltkm_top_loop

.Ltkm_top_done:
  s_mov_b32 exec_lo, s50

  ; ---- Phase 2: extra cells ----
  s_cmp_eq_u32 s48, 0
  s_cbranch_scc1 .Ltkm_done
  v_mov_b32_e32 v1, v0                    ; j = tid
.Ltkm_extra_loop:
  v_cmp_gt_u32_e32 vcc_lo, s24, v1        ; j < n_extra
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Ltkm_extra_done

  v_mul_lo_u32    v3, v1, s39             ; j * nbe0
  global_load_b32 v6, v3, s[16:17]        ; c = extra[j]
  s_waitcnt vmcnt(0)
  v_cmp_gt_u32_e32 vcc_lo, s20, v6        ; 0 <= c < n_kv
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ltkm_extra_next
  s_cmp_eq_u32 s25, 0
  s_cbranch_scc1 .Ltkm_ex_f32
  v_lshlrev_b32_e32 v7, 1, v6
  global_load_u16   v8, v7, s[8:9]
  s_waitcnt vmcnt(0)
  global_store_b16  v7, v8, s[18:19]
  s_branch .Ltkm_extra_next
.Ltkm_ex_f32:
  v_lshlrev_b32_e32 v7, 2, v6
  global_load_b32   v8, v7, s[8:9]
  s_waitcnt vmcnt(0)
  global_store_b32  v7, v8, s[18:19]

.Ltkm_extra_next:
  s_mov_b32 exec_lo, s50
  v_add_nc_u32_e32 v1, 256, v1
  s_branch .Ltkm_extra_loop

.Ltkm_extra_done:
  s_mov_b32 exec_lo, s50
.Ltkm_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // top_k_rows_ungrouped: ggml_internal_top_k_rows (n_group == 1)
    //   grid = { ne1*ne2*ne3, ceil(n_res/256), 1 }, wg = { 256, 1, 1 }, lds = 8192
    //   Supports n_top <= 2048, n_pick <= 1048575, out_mode in {0=I32, 1=F16, 2=F32}.
    // =========================================================================
    s += R"ASM(
.kernel top_k_rows_ungrouped
  .workgroup_id x y z
  .vgprs 24
  .sgprs 64
  .lds 8192
  .kernarg_size 144
  .max_workgroup_size 256
  .arg by_value 0 144

  s_load_b128 s[8:11],  s[0:1], 0x00      ; top_k_va, score_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; blocks_va, extra_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; dst_va, scratch_va
  s_load_b128 s[20:23], s[0:1], 0x30      ; n_res, n_kv, n_group, n_top
  s_load_b128 s[24:27], s[0:1], 0x40      ; n_pick, n_blk, n_extra, out_mode
  s_load_b128 s[28:31], s[0:1], 0x50      ; ne1, ne2, n_grp1, nbk1
  s_load_b128 s[32:35], s[0:1], 0x60      ; nbk2, nbk3, nbs1, nbs2
  s_load_b128 s[36:39], s[0:1], 0x70      ; nbs3, nbe1, nbe2, nbe3
  s_load_b128 s[40:43], s[0:1], 0x80      ; nbd1, nbd2, nbd3, nbb1
  s_waitcnt lgkmcnt(0)

  s_or_b32 s44, s10, s11                  ; has_score
  s_or_b32 s45, s12, s13                  ; has_blocks
  s_or_b32 s46, s14, s15                  ; has_extra

  ; Decompose ir = s2 into i1 = ir % ne1 (s47), i2 = (ir/ne1) % ne2 (s48), i3 (s49)
  v_cvt_f32_u32_e32 v1, s2
  v_cvt_f32_u32_e32 v2, s28
  v_rcp_f32_e32     v2, v2
  v_mul_f32_e32     v1, v1, v2
  v_cvt_u32_f32_e32 v1, v1
  v_readfirstlane_b32 s52, v1             ; q = ir / ne1
  s_mul_i32         s53, s52, s28
  s_cmp_gt_u32      s53, s2
  s_cbranch_scc0    .Ltkr_u_d1a
  s_sub_u32         s52, s52, 1
  s_sub_u32         s53, s53, s28
.Ltkr_u_d1a:
  s_sub_u32         s47, s2, s53          ; i1 = ir - q*ne1
  s_cmp_ge_u32      s47, s28
  s_cbranch_scc0    .Ltkr_u_d1b
  s_add_u32         s52, s52, 1
  s_sub_u32         s47, s47, s28
.Ltkr_u_d1b:
  v_cvt_f32_u32_e32 v1, s52
  v_cvt_f32_u32_e32 v2, s29
  v_rcp_f32_e32     v2, v2
  v_mul_f32_e32     v1, v1, v2
  v_cvt_u32_f32_e32 v1, v1
  v_readfirstlane_b32 s49, v1             ; i3 = q / ne2
  s_mul_i32         s53, s49, s29
  s_cmp_gt_u32      s53, s52
  s_cbranch_scc0    .Ltkr_u_d2a
  s_sub_u32         s49, s49, 1
  s_sub_u32         s53, s53, s29
.Ltkr_u_d2a:
  s_sub_u32         s48, s52, s53         ; i2 = q - i3*ne2
  s_cmp_ge_u32      s48, s29
  s_cbranch_scc0    .Ltkr_u_d2b
  s_add_u32         s49, s49, 1
  s_sub_u32         s48, s48, s29
.Ltkr_u_d2b:

  ; Advance top_k_va
  s_mul_i32 s54, s47, s31
  s_mul_hi_u32 s55, s47, s31
  s_add_u32 s8, s8, s54
  s_addc_u32 s9, s9, s55
  s_mul_i32 s54, s48, s32
  s_mul_hi_u32 s55, s48, s32
  s_add_u32 s8, s8, s54
  s_addc_u32 s9, s9, s55
  s_mul_i32 s54, s49, s33
  s_mul_hi_u32 s55, s49, s33
  s_add_u32 s8, s8, s54
  s_addc_u32 s9, s9, s55

  ; Advance score_va if has_score
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Ltkr_u_nos
  s_mul_i32 s54, s47, s34
  s_mul_hi_u32 s55, s47, s34
  s_add_u32 s10, s10, s54
  s_addc_u32 s11, s11, s55
  s_mul_i32 s54, s48, s35
  s_mul_hi_u32 s55, s48, s35
  s_add_u32 s10, s10, s54
  s_addc_u32 s11, s11, s55
  s_mul_i32 s54, s49, s36
  s_mul_hi_u32 s55, s49, s36
  s_add_u32 s10, s10, s54
  s_addc_u32 s11, s11, s55
.Ltkr_u_nos:

  ; Advance extra_va if has_extra
  s_cmp_eq_u32 s46, 0
  s_cbranch_scc1 .Ltkr_u_noe
  s_mul_i32 s54, s47, s37
  s_mul_hi_u32 s55, s47, s37
  s_add_u32 s14, s14, s54
  s_addc_u32 s15, s15, s55
  s_mul_i32 s54, s48, s38
  s_mul_hi_u32 s55, s48, s38
  s_add_u32 s14, s14, s54
  s_addc_u32 s15, s15, s55
  s_mul_i32 s54, s49, s39
  s_mul_hi_u32 s55, s49, s39
  s_add_u32 s14, s14, s54
  s_addc_u32 s15, s15, s55
.Ltkr_u_noe:

  ; Advance dst_va
  s_mul_i32 s54, s47, s40
  s_mul_hi_u32 s55, s47, s40
  s_add_u32 s16, s16, s54
  s_addc_u32 s17, s17, s55
  s_mul_i32 s54, s48, s41
  s_mul_hi_u32 s55, s48, s41
  s_add_u32 s16, s16, s54
  s_addc_u32 s17, s17, s55
  s_mul_i32 s54, s49, s42
  s_mul_hi_u32 s55, s49, s42
  s_add_u32 s16, s16, s54
  s_addc_u32 s17, s17, s55

  ; Load sort keys into LDS: sh_keys[j] = ((clamp(p, -1, n_pick) + 1) << 11) | j
  ; Pad up to multiple of 8 with 0xffffffff so the rank loop can ds_load_b128 x 2 safely!
  s_mov_b32 s52, -1
  s_add_u32 s56, s23, 7
  s_and_b32 s56, s56, -8                  ; n_top_pad8
  v_mov_b32_e32 v1, v0
.Ltkr_u_ld:
  v_cmp_gt_u32_e32 vcc_lo, s56, v1        ; j < n_top_pad8
  s_and_saveexec_b32 s53, vcc_lo
  s_cbranch_execz .Ltkr_u_ld_dn
  v_mov_b32_e32     v2, -1                ; 0xffffffff pad sentinel
  v_cmp_gt_u32_e32  vcc_lo, s23, v1       ; j < n_top
  s_and_saveexec_b32 s54, vcc_lo
  s_cbranch_execz .Ltkr_u_ld_st
  v_lshlrev_b32_e32 v3, 2, v1
  global_load_b32   v2, v3, s[8:9]
  s_waitcnt vmcnt(0)
  v_max_i32_e32     v2, s52, v2
  v_min_i32_e32     v2, s24, v2
  v_add_nc_u32_e32  v2, 1, v2
  v_lshlrev_b32_e32 v2, 11, v2
  v_or_b32_e32      v2, v2, v1
.Ltkr_u_ld_st:
  s_mov_b32 exec_lo, s54
  v_lshlrev_b32_e32 v3, 2, v1
  ds_store_b32      v3, v2
  s_mov_b32 exec_lo, s53
  v_add_nc_u32_e32  v1, 256, v1
  s_branch .Ltkr_u_ld
.Ltkr_u_ld_dn:
  s_mov_b32 exec_lo, s53
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; e = wg_y * 256 + tid
  v_lshl_add_u32 v1, s3, 8, v0
  v_cmp_gt_u32_e32 vcc_lo, s20, v1        ; e < n_res
  s_and_saveexec_b32 s53, vcc_lo
  s_cbranch_execz .Ltkr_u_exit

  s_mul_i32 s50, s23, s25                 ; top_cells = n_top * n_blk
  s_add_u32 s51, s50, s26                 ; top_cells + n_extra
  v_mov_b32_e32 v2, -1                    ; c = -1
  v_mov_b32_e32 v3, v1                    ; d = e

  ; Branch 1: e < top_cells
  v_cmp_gt_u32_e32 vcc_lo, s50, v1
  s_and_saveexec_b32 s54, vcc_lo
  s_cbranch_execz .Ltkr_u_b2

  ; Exact k = e / n_blk (v4), m = e % n_blk (v5)
  v_cvt_f32_u32_e32 v4, v1
  v_cvt_f32_u32_e32 v5, s25
  v_rcp_f32_e32     v5, v5
  v_mul_f32_e32     v4, v4, v5
  v_cvt_u32_f32_e32 v4, v4
  v_mul_lo_u32      v6, v4, s25
  v_cmp_gt_u32_e32  vcc_lo, v6, v1
  v_subrev_nc_u32_e32 v7, 1, v4
  v_cndmask_b32_e32 v4, v4, v7, vcc_lo
  v_mul_lo_u32      v6, v4, s25
  v_sub_nc_u32_e32  v5, v1, v6
  v_cmp_le_u32_e32  vcc_lo, s25, v5
  v_add_nc_u32_e32  v7, 1, v4
  v_cndmask_b32_e32 v4, v4, v7, vcc_lo
  v_subrev_nc_u32_e32 v7, s25, v5
  v_cndmask_b32_e32 v5, v5, v7, vcc_lo

  ; Load key = sh_keys[k] -> v7; p = (key >> 11) - 1 -> v8
  v_lshlrev_b32_e32 v6, 2, v4
  ds_load_b32       v7, v6
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v8, 11, v7
  v_subrev_nc_u32_e32 v8, 1, v8           ; p

  ; Rank r = count(sh_keys[j] < key) -> v9 (8x vectorized ds_load_b128!)
  v_mov_b32_e32 v9, 0
  s_mov_b32     s55, 0
.Ltkr_u_rk:
  s_cmp_lt_u32  s55, s23
  s_cbranch_scc0 .Ltkr_u_rk_dn
  s_lshl_b32    s56, s55, 2
  v_mov_b32_e32 v10, s56
  ds_load_b128  v[12:15], v10 offset:0
  ds_load_b128  v[16:19], v10 offset:16
  s_waitcnt lgkmcnt(0)
  v_cmp_lt_u32_e32  vcc_lo, v12, v7
  v_add_nc_u32_e32  v11, 1, v9
  v_cndmask_b32_e32 v9, v9, v11, vcc_lo
  v_cmp_lt_u32_e32  vcc_lo, v13, v7
  v_add_nc_u32_e32  v11, 1, v9
  v_cndmask_b32_e32 v9, v9, v11, vcc_lo
  v_cmp_lt_u32_e32  vcc_lo, v14, v7
  v_add_nc_u32_e32  v11, 1, v9
  v_cndmask_b32_e32 v9, v9, v11, vcc_lo
  v_cmp_lt_u32_e32  vcc_lo, v15, v7
  v_add_nc_u32_e32  v11, 1, v9
  v_cndmask_b32_e32 v9, v9, v11, vcc_lo
  v_cmp_lt_u32_e32  vcc_lo, v16, v7
  v_add_nc_u32_e32  v11, 1, v9
  v_cndmask_b32_e32 v9, v9, v11, vcc_lo
  v_cmp_lt_u32_e32  vcc_lo, v17, v7
  v_add_nc_u32_e32  v11, 1, v9
  v_cndmask_b32_e32 v9, v9, v11, vcc_lo
  v_cmp_lt_u32_e32  vcc_lo, v18, v7
  v_add_nc_u32_e32  v11, 1, v9
  v_cndmask_b32_e32 v9, v9, v11, vcc_lo
  v_cmp_lt_u32_e32  vcc_lo, v19, v7
  v_add_nc_u32_e32  v11, 1, v9
  v_cndmask_b32_e32 v9, v9, v11, vcc_lo
  s_add_u32 s55, s55, 8
  s_branch .Ltkr_u_rk
.Ltkr_u_rk_dn:
  v_mul_lo_u32     v3, v9, s25
  v_add_nc_u32_e32 v3, v3, v5             ; d = r * n_blk + m

  ; Validate 0 <= p < n_pick and score[p] > -inf
  v_cmp_gt_u32_e32 vcc_lo, s24, v8        ; unsigned p < n_pick
  s_and_saveexec_b32 s55, vcc_lo
  s_cbranch_execz .Ltkr_u_b1_end
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Ltkr_u_b1_sc_ok
  v_lshlrev_b32_e32 v10, 2, v8
  global_load_b32   v11, v10, s[10:11]
  s_waitcnt vmcnt(0)
  v_cmp_lt_f32_e32  vcc_lo, 0xff800000, v11
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ltkr_u_b1_end
.Ltkr_u_b1_sc_ok:
  s_cmp_eq_u32 s45, 0
  s_cbranch_scc0 .Ltkr_u_b1_blk
  v_mov_b32_e32 v2, v8
  s_branch .Ltkr_u_b1_end
.Ltkr_u_b1_blk:
  v_mul_lo_u32      v10, v8, s43          ; p * nbb1
  v_lshl_add_u32    v10, v5, 2, v10       ; + m * 4
  global_load_b32   v2, v10, s[12:13]     ; c = blocks[m, p]
  s_waitcnt vmcnt(0)
.Ltkr_u_b1_end:
  s_mov_b32 exec_lo, s55
.Ltkr_u_b2:
  s_mov_b32 exec_lo, s54

  ; Branch 2: top_cells <= e < top_cells + n_extra (and has_extra)
  s_cmp_eq_u32 s46, 0
  s_cbranch_scc1 .Ltkr_u_st
  v_cmp_le_u32_e32 vcc_lo, s50, v1
  s_mov_b32        s54, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, s51, v1
  s_and_b32        s54, s54, vcc_lo
  s_and_saveexec_b32 s55, s54
  s_cbranch_execz .Ltkr_u_b2_dn
  v_subrev_nc_u32_e32 v10, s50, v1
  v_lshlrev_b32_e32 v10, 2, v10
  global_load_b32   v2, v10, s[14:15]
  s_waitcnt vmcnt(0)
.Ltkr_u_b2_dn:
  s_mov_b32 exec_lo, s55

.Ltkr_u_st:
  ; Clamp c = (0 <= c < n_kv) ? c : -1
  v_cmp_gt_u32_e32  vcc_lo, s21, v2
  v_mov_b32_e32     v10, -1
  v_cndmask_b32_e32 v2, v10, v2, vcc_lo

  s_cmp_eq_u32 s27, 0
  s_cbranch_scc0 .Ltkr_u_st_m
  v_lshlrev_b32_e32 v10, 2, v3
  global_store_b32  v10, v2, s[16:17]
  s_branch .Ltkr_u_exit
.Ltkr_u_st_m:
  v_cmp_gt_u32_e32  vcc_lo, 0x80000000, v2 ; c >= 0
  s_cmp_eq_u32 s27, 1
  s_cbranch_scc0 .Ltkr_u_st_f32
  v_mov_b32_e32     v11, 0xfc00
  v_mov_b32_e32     v12, 0
  v_cndmask_b32_e32 v11, v11, v12, vcc_lo
  v_lshlrev_b32_e32 v10, 1, v3
  global_store_b16  v10, v11, s[16:17]
  s_branch .Ltkr_u_exit
.Ltkr_u_st_f32:
  v_mov_b32_e32     v11, 0xff800000
  v_mov_b32_e32     v12, 0
  v_cndmask_b32_e32 v11, v11, v12, vcc_lo
  v_lshlrev_b32_e32 v10, 2, v3
  global_store_b32  v10, v11, s[16:17]
.Ltkr_u_exit:
  s_mov_b32 exec_lo, s53
  s_endpgm
.end_kernel

.kernel top_k_rows_grouped
  .workgroup_id x y z
  .vgprs 28
  .sgprs 64
  .lds 64
  .kernarg_size 144
  .max_workgroup_size 256
  .arg by_value 0 144

  s_load_b128 s[8:11],  s[0:1], 0x00      ; top_k_va, score_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; blocks_va, extra_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; dst_va, scratch_va
  s_load_b128 s[20:23], s[0:1], 0x30      ; n_res, n_kv, n_group, n_top
  s_load_b128 s[24:27], s[0:1], 0x40      ; n_pick, n_blk, n_extra, out_mode
  s_load_b128 s[28:31], s[0:1], 0x50      ; ne1, ne2, n_grp1, nbk1
  s_load_b128 s[32:35], s[0:1], 0x60      ; nbk2, nbk3, nbs1, nbs2
  s_load_b128 s[36:39], s[0:1], 0x70      ; nbs3, nbe1, nbe2, nbe3
  s_load_b128 s[40:43], s[0:1], 0x80      ; nbd1, nbd2, nbd3, nbb1
  s_waitcnt lgkmcnt(0)

  s_or_b32 s44, s10, s11                  ; has_score
  s_or_b32 s45, s12, s13                  ; has_blocks
  s_or_b32 s46, s14, s15                  ; has_extra

  ; Decompose ig = s2 into g = ig % n_grp1 (s47), i2 (s48), i3 (s49)
  v_cvt_f32_u32_e32 v1, s2
  v_cvt_f32_u32_e32 v2, s30
  v_rcp_f32_e32     v2, v2
  v_mul_f32_e32     v1, v1, v2
  v_cvt_u32_f32_e32 v1, v1
  v_readfirstlane_b32 s52, v1             ; q = ig / n_grp1
  s_mul_i32         s53, s52, s30
  s_cmp_gt_u32      s53, s2
  s_cbranch_scc0    .Ltkr_g_d1a
  s_sub_u32         s52, s52, 1
  s_sub_u32         s53, s53, s30
.Ltkr_g_d1a:
  s_sub_u32         s47, s2, s53          ; g
  s_cmp_ge_u32      s47, s30
  s_cbranch_scc0    .Ltkr_g_d1b
  s_add_u32         s52, s52, 1
  s_sub_u32         s47, s47, s30
.Ltkr_g_d1b:
  v_cvt_f32_u32_e32 v1, s52
  v_cvt_f32_u32_e32 v2, s29
  v_rcp_f32_e32     v2, v2
  v_mul_f32_e32     v1, v1, v2
  v_cvt_u32_f32_e32 v1, v1
  v_readfirstlane_b32 s49, v1             ; i3
  s_mul_i32         s53, s49, s29
  s_cmp_gt_u32      s53, s52
  s_cbranch_scc0    .Ltkr_g_d2a
  s_sub_u32         s49, s49, 1
  s_sub_u32         s53, s53, s29
.Ltkr_g_d2a:
  s_sub_u32         s48, s52, s53         ; i2
  s_cmp_ge_u32      s48, s29
  s_cbranch_scc0    .Ltkr_g_d2b
  s_add_u32         s49, s49, 1
  s_sub_u32         s48, s48, s29
.Ltkr_g_d2b:

  ; Advance scratch_va to r_base = scratch_va + ig * n_pick * 4
  s_mul_i32    s54, s2, s24
  s_mul_hi_u32 s55, s2, s24
  s_lshl_b64   s[54:55], s[54:55], 2
  s_add_u32    s18, s18, s54
  s_addc_u32   s19, s19, s55

  ; Advance top_k_va, score_va, extra_va, dst_va by i2*nb2 + i3*nb3
  s_mul_i32 s54, s48, s32
  s_mul_hi_u32 s55, s48, s32
  s_add_u32 s8, s8, s54
  s_addc_u32 s9, s9, s55
  s_mul_i32 s54, s49, s33
  s_mul_hi_u32 s55, s49, s33
  s_add_u32 s8, s8, s54
  s_addc_u32 s9, s9, s55

  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Ltkr_g_nos0
  s_mul_i32 s54, s48, s35
  s_mul_hi_u32 s55, s48, s35
  s_add_u32 s10, s10, s54
  s_addc_u32 s11, s11, s55
  s_mul_i32 s54, s49, s36
  s_mul_hi_u32 s55, s49, s36
  s_add_u32 s10, s10, s54
  s_addc_u32 s11, s11, s55
.Ltkr_g_nos0:

  s_cmp_eq_u32 s46, 0
  s_cbranch_scc1 .Ltkr_g_noe0
  s_mul_i32 s54, s48, s38
  s_mul_hi_u32 s55, s48, s38
  s_add_u32 s14, s14, s54
  s_addc_u32 s15, s15, s55
  s_mul_i32 s54, s49, s39
  s_mul_hi_u32 s55, s49, s39
  s_add_u32 s14, s14, s54
  s_addc_u32 s15, s15, s55
.Ltkr_g_noe0:

  ; Advance dst_va by i2*nbd2 + i3*nbd3 + (out_mode==0 ? g : g*n_group)*nbd1
  s_mul_i32 s54, s48, s41
  s_mul_hi_u32 s55, s48, s41
  s_add_u32 s16, s16, s54
  s_addc_u32 s17, s17, s55
  s_mul_i32 s54, s49, s42
  s_mul_hi_u32 s55, s49, s42
  s_add_u32 s16, s16, s54
  s_addc_u32 s17, s17, s55
  s_mov_b32 s52, s47
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc1 .Ltkr_g_dst_r
  s_mul_i32 s52, s47, s22                 ; g * n_group
.Ltkr_g_dst_r:
  s_mul_i32 s54, s52, s40
  s_mul_hi_u32 s55, s52, s40
  s_add_u32 s16, s16, s54
  s_addc_u32 s17, s17, s55

  ; ---- Phase 1: zero r_base[0..n_pick-1] with glc ----
  v_mov_b32_e32 v1, v0
  v_mov_b32_e32 v2, 0
.Ltkr_g_z:
  v_cmp_gt_u32_e32 vcc_lo, s24, v1
  s_and_saveexec_b32 s53, vcc_lo
  s_cbranch_execz .Ltkr_g_z_dn
  v_lshlrev_b32_e32 v3, 2, v1
  global_store_b32  v3, v2, s[18:19] glc
  s_mov_b32 exec_lo, s53
  v_add_nc_u32_e32  v1, 256, v1
  s_branch .Ltkr_g_z
.Ltkr_g_z_dn:
  s_mov_b32 exec_lo, s53
  s_waitcnt vmcnt(0)
  s_barrier

  ; ---- Phase 2: mark live picks across j = 0..n_group-1 ----
  s_mul_i32 s50, s47, s22                 ; i1_base = g * n_group
  s_mov_b32 s51, 0                        ; j = 0
.Ltkr_g_jloop:
  s_cmp_lt_u32 s51, s22                   ; j < n_group
  s_cbranch_scc0 .Ltkr_g_jdn
  s_add_u32    s52, s50, s51              ; i1 = i1_base + j
  s_cmp_lt_u32 s52, s28                   ; i1 < ne1
  s_cbranch_scc0 .Ltkr_g_jdn

  ; k_row = s[56:57] = top_k_va + i1 * nbk1
  s_mul_i32    s54, s52, s31
  s_mul_hi_u32 s55, s52, s31
  s_add_u32    s56, s8, s54
  s_addc_u32   s57, s9, s55
  ; s_row = s[58:59] = score_va + i1 * nbs1
  s_mul_i32    s54, s52, s34
  s_mul_hi_u32 s55, s52, s34
  s_add_u32    s58, s10, s54
  s_addc_u32   s59, s11, s55
  s_lshl_b32   s53, 1, s51                ; bit = 1u << j
  v_mov_b32_e32 v4, s53

  v_mov_b32_e32 v1, v0                    ; k = tid
.Ltkr_g_kloop:
  v_cmp_gt_u32_e32 vcc_lo, s23, v1        ; k < n_top
  s_and_saveexec_b32 s60, vcc_lo
  s_cbranch_execz .Ltkr_g_kdn
  v_lshlrev_b32_e32 v2, 2, v1
  global_load_b32   v3, v2, s[56:57]      ; p
  s_waitcnt vmcnt(0)
  v_cmp_gt_u32_e32  vcc_lo, s24, v3       ; unsigned p < n_pick
  s_and_saveexec_b32 s61, vcc_lo
  s_cbranch_execz .Ltkr_g_knext
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Ltkr_g_mark
  v_lshlrev_b32_e32 v5, 2, v3
  global_load_b32   v6, v5, s[58:59]      ; score[p]
  s_waitcnt vmcnt(0)
  v_cmp_lt_f32_e32  vcc_lo, 0xff800000, v6
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ltkr_g_knext
.Ltkr_g_mark:
  v_lshlrev_b32_e32 v5, 2, v3
  global_atomic_or_b32 v5, v4, s[18:19]
.Ltkr_g_knext:
  s_mov_b32 exec_lo, s61
  s_mov_b32 exec_lo, s60
  v_add_nc_u32_e32 v1, 256, v1
  s_branch .Ltkr_g_kloop
.Ltkr_g_kdn:
  s_mov_b32 exec_lo, s60
  s_add_u32 s51, s51, 1
  s_branch .Ltkr_g_jloop
.Ltkr_g_jdn:
  s_waitcnt vmcnt(0)
  s_barrier

  ; ---- Phase 3: scan r_base[0..n_pick-1] in chunks of 256 ----
  v_lshrrev_b32_e32 v20, 5, v0            ; wave (0..7)
  v_and_b32_e32     v21, 31, v0           ; lane (0..31)
  s_mov_b32 s51, 0                        ; out_off = 0
  s_mov_b32 s52, 0                        ; base = 0
.Ltkr_g_scan:
  s_cmp_lt_u32 s52, s24                   ; base < n_pick
  s_cbranch_scc0 .Ltkr_g_scan_dn

  v_add_nc_u32_e32 v1, s52, v0            ; p = base + tid
  v_mov_b32_e32    v2, 0                  ; rows = 0
  v_cmp_gt_u32_e32 vcc_lo, s24, v1
  s_and_saveexec_b32 s60, vcc_lo
  s_cbranch_execz .Ltkr_g_sc_ld_dn
  v_lshlrev_b32_e32 v3, 2, v1
  global_load_b32   v2, v3, s[18:19] glc
  s_waitcnt vmcnt(0)
.Ltkr_g_sc_ld_dn:
  s_mov_b32 exec_lo, s60

  v_cmp_ne_u32_e32 vcc_lo, 0, v2          ; live picks in this wave32
  v_mbcnt_lo_u32_b32 v3, vcc_lo, 0        ; wave-local exclusive rank (0..31)
  s_bcnt1_i32_b32  s53, vcc_lo            ; wave total (0..32)

  ; Lane 0 of each wave writes wave total to LDS[wave*4]
  v_cmp_eq_u32_e32 vcc_lo, 0, v21
  s_and_saveexec_b32 s60, vcc_lo
  v_lshlrev_b32_e32 v4, 2, v20
  v_mov_b32_e32     v5, s53
  ds_store_b32      v4, v5
  s_mov_b32 exec_lo, s60
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Every thread reads 8 wave totals -> w_base (v6) and chunk_tot (s54)
  v_mov_b32_e32 v4, 0
  ds_load_b128  v[8:11],  v4 offset:0
  ds_load_b128  v[12:15], v4 offset:16
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v6, 0                     ; w_base
  v_mov_b32_e32 v7, 0                     ; chunk_tot
  ; Unrolled 8-wave prefix sum
  v_add_nc_u32_e32 v7, v7, v8
  v_cmp_lt_u32_e32 vcc_lo, 0, v20
  v_add_nc_u32_e32 v16, v6, v8
  v_cndmask_b32_e32 v6, v6, v16, vcc_lo
  v_add_nc_u32_e32 v7, v7, v9
  v_cmp_lt_u32_e32 vcc_lo, 1, v20
  v_add_nc_u32_e32 v16, v6, v9
  v_cndmask_b32_e32 v6, v6, v16, vcc_lo
  v_add_nc_u32_e32 v7, v7, v10
  v_cmp_lt_u32_e32 vcc_lo, 2, v20
  v_add_nc_u32_e32 v16, v6, v10
  v_cndmask_b32_e32 v6, v6, v16, vcc_lo
  v_add_nc_u32_e32 v7, v7, v11
  v_cmp_lt_u32_e32 vcc_lo, 3, v20
  v_add_nc_u32_e32 v16, v6, v11
  v_cndmask_b32_e32 v6, v6, v16, vcc_lo
  v_add_nc_u32_e32 v7, v7, v12
  v_cmp_lt_u32_e32 vcc_lo, 4, v20
  v_add_nc_u32_e32 v16, v6, v12
  v_cndmask_b32_e32 v6, v6, v16, vcc_lo
  v_add_nc_u32_e32 v7, v7, v13
  v_cmp_lt_u32_e32 vcc_lo, 5, v20
  v_add_nc_u32_e32 v16, v6, v13
  v_cndmask_b32_e32 v6, v6, v16, vcc_lo
  v_add_nc_u32_e32 v7, v7, v14
  v_cmp_lt_u32_e32 vcc_lo, 6, v20
  v_add_nc_u32_e32 v16, v6, v14
  v_cndmask_b32_e32 v6, v6, v16, vcc_lo
  v_add_nc_u32_e32 v7, v7, v15
  v_readfirstlane_b32 s54, v7             ; chunk_tot

  s_cmp_eq_u32 s54, 0
  s_cbranch_scc1 .Ltkr_g_sc_next

  ; Live lanes emit n_blk entries starting at e_base = out_off + (w_base + v3) * n_blk
  v_cmp_ne_u32_e32 vcc_lo, 0, v2
  s_and_saveexec_b32 s60, vcc_lo
  s_cbranch_execz .Ltkr_g_em_dn
  v_add_nc_u32_e32 v6, v6, v3
  v_mul_lo_u32     v6, v6, s25
  v_add_nc_u32_e32 v6, s51, v6            ; e_base
  v_mul_lo_u32     v8, v1, s43            ; p * nbb1

  s_mov_b32 s55, 0                        ; m = 0
.Ltkr_g_mloop:
  s_cmp_lt_u32 s55, s25                   ; m < n_blk
  s_cbranch_scc0 .Ltkr_g_em_dn
  s_cmp_eq_u32 s45, 0
  s_cbranch_scc0 .Ltkr_g_mblk
  v_mov_b32_e32 v9, v1                    ; c = p
  s_branch .Ltkr_g_mval
.Ltkr_g_mblk:
  s_lshl_b32       s56, s55, 2
  v_add_nc_u32_e32 v10, s56, v8
  global_load_b32  v9, v10, s[12:13]
  s_waitcnt vmcnt(0)
.Ltkr_g_mval:
  v_cmp_gt_u32_e32  vcc_lo, s21, v9       ; 0 <= c < n_kv
  v_mov_b32_e32     v10, -1
  v_cndmask_b32_e32 v9, v10, v9, vcc_lo
  v_add_nc_u32_e32  v11, s55, v6          ; e = e_base + m

  s_cmp_eq_u32 s27, 0
  s_cbranch_scc0 .Ltkr_g_m_mask
  v_lshlrev_b32_e32 v10, 2, v11
  global_store_b32  v10, v9, s[16:17]
  s_branch .Ltkr_g_mnext
.Ltkr_g_m_mask:
  v_cmp_gt_u32_e32 vcc_lo, 0x80000000, v9 ; c >= 0 -> s61
  s_mov_b32 s61, vcc_lo
  s_mov_b32 s56, 0                        ; jj = 0
.Ltkr_g_mj:
  s_cmp_lt_u32 s56, s22                   ; jj < n_group
  s_cbranch_scc0 .Ltkr_g_mnext
  v_lshrrev_b32_e32 v12, s56, v2
  v_and_b32_e32     v12, 1, v12
  v_cmp_ne_u32_e32  vcc_lo, 0, v12
  s_and_b32         vcc_lo, vcc_lo, s61   ; keep = (c >= 0) && ((rows >> jj) & 1)
  s_mul_i32         s58, s56, s40         ; jj * nbd1 (lo)
  s_mul_hi_u32      s59, s56, s40         ; jj * nbd1 (hi)
  s_add_u32         s58, s16, s58
  s_addc_u32        s59, s17, s59
  s_cmp_eq_u32 s27, 1
  s_cbranch_scc0 .Ltkr_g_mj_f32
  v_mov_b32_e32     v13, 0xfc00
  v_mov_b32_e32     v14, 0
  v_cndmask_b32_e32 v13, v13, v14, vcc_lo
  v_lshlrev_b32_e32 v10, 1, v11
  global_store_b16  v10, v13, s[58:59]
  s_branch .Ltkr_g_mjn
.Ltkr_g_mj_f32:
  v_mov_b32_e32     v13, 0xff800000
  v_mov_b32_e32     v14, 0
  v_cndmask_b32_e32 v13, v13, v14, vcc_lo
  v_lshlrev_b32_e32 v10, 2, v11
  global_store_b32  v10, v13, s[58:59]
.Ltkr_g_mjn:
  s_add_u32 s56, s56, 1
  s_branch .Ltkr_g_mj
.Ltkr_g_mnext:
  s_add_u32 s55, s55, 1
  s_branch .Ltkr_g_mloop
.Ltkr_g_em_dn:
  s_mov_b32 exec_lo, s60
  s_mul_i32 s54, s54, s25
  s_add_u32 s51, s51, s54                 ; out_off += chunk_tot * n_blk
.Ltkr_g_sc_next:
  s_add_u32 s52, s52, 256
  s_barrier
  s_branch .Ltkr_g_scan
.Ltkr_g_scan_dn:

  ; ---- Phase 4: extra cells (n_group * n_extra entries starting at out_off = s51) ----
  s_cmp_eq_u32 s26, 0
  s_cbranch_scc1 .Ltkr_g_pad
  s_mul_i32 s52, s22, s26                 ; tot_extra = n_group * n_extra
  v_mov_b32_e32 v1, v0                    ; idx = tid
.Ltkr_g_ex:
  v_cmp_gt_u32_e32 vcc_lo, s52, v1
  s_and_saveexec_b32 s60, vcc_lo
  s_cbranch_execz .Ltkr_g_ex_dn

  ; j = idx / n_extra (v2), m = idx % n_extra (v3)
  v_cvt_f32_u32_e32 v2, v1
  v_cvt_f32_u32_e32 v3, s26
  v_rcp_f32_e32     v3, v3
  v_mul_f32_e32     v2, v2, v3
  v_cvt_u32_f32_e32 v2, v2
  v_mul_lo_u32      v4, v2, s26
  v_cmp_gt_u32_e32  vcc_lo, v4, v1
  v_subrev_nc_u32_e32 v5, 1, v2
  v_cndmask_b32_e32 v2, v2, v5, vcc_lo
  v_mul_lo_u32      v4, v2, s26
  v_sub_nc_u32_e32  v3, v1, v4
  v_cmp_le_u32_e32  vcc_lo, s26, v3
  v_add_nc_u32_e32  v5, 1, v2
  v_cndmask_b32_e32 v2, v2, v5, vcc_lo
  v_subrev_nc_u32_e32 v5, s26, v3
  v_cndmask_b32_e32 v3, v3, v5, vcc_lo

  v_add_nc_u32_e32  v4, s50, v2           ; i1 = i1_base + j
  v_mov_b32_e32     v9, -1                ; c = -1
  s_cmp_eq_u32 s46, 0
  s_cbranch_scc1 .Ltkr_g_ex_val
  v_cmp_gt_u32_e32  vcc_lo, s28, v4       ; i1 < ne1
  s_and_saveexec_b32 s61, vcc_lo
  s_cbranch_execz .Ltkr_g_ex_ld_dn
  v_mul_lo_u32      v6, v4, s37
  v_mul_hi_u32      v7, v4, s37
  v_add_co_u32      v6, vcc_lo, s14, v6
  v_add_co_ci_u32_e32 v7, vcc_lo, s15, v7, vcc_lo
  v_lshlrev_b32_e32 v8, 2, v3
  v_add_co_u32      v6, vcc_lo, v6, v8
  v_add_co_ci_u32_e32 v7, vcc_lo, 0, v7, vcc_lo
  global_load_b32   v9, v[6:7], off
  s_waitcnt vmcnt(0)
.Ltkr_g_ex_ld_dn:
  s_mov_b32 exec_lo, s61
.Ltkr_g_ex_val:
  v_cmp_gt_u32_e32  vcc_lo, s21, v9
  v_mov_b32_e32     v10, -1
  v_cndmask_b32_e32 v9, v10, v9, vcc_lo
  v_add_nc_u32_e32  v11, s51, v1          ; e = out_off + idx

  s_cmp_eq_u32 s27, 0
  s_cbranch_scc0 .Ltkr_g_ex_mask
  v_lshlrev_b32_e32 v10, 2, v11
  global_store_b32  v10, v9, s[16:17]
  s_branch .Ltkr_g_ex_next
.Ltkr_g_ex_mask:
  v_cmp_gt_u32_e32 vcc_lo, 0x80000000, v9
  s_mov_b32 s61, vcc_lo
  s_mov_b32 s56, 0                        ; jj = 0
.Ltkr_g_exj:
  s_cmp_lt_u32 s56, s22
  s_cbranch_scc0 .Ltkr_g_ex_next
  v_cmp_eq_u32_e32 vcc_lo, s56, v2        ; jj == j
  s_and_b32        vcc_lo, vcc_lo, s61    ; keep = (c >= 0) && (jj == j)
  s_mul_i32        s58, s56, s40
  s_mul_hi_u32     s59, s56, s40
  s_add_u32        s58, s16, s58
  s_addc_u32       s59, s17, s59
  s_cmp_eq_u32 s27, 1
  s_cbranch_scc0 .Ltkr_g_exj_f32
  v_mov_b32_e32     v13, 0xfc00
  v_mov_b32_e32     v14, 0
  v_cndmask_b32_e32 v13, v13, v14, vcc_lo
  v_lshlrev_b32_e32 v10, 1, v11
  global_store_b16  v10, v13, s[58:59]
  s_branch .Ltkr_g_exjn
.Ltkr_g_exj_f32:
  v_mov_b32_e32     v13, 0xff800000
  v_mov_b32_e32     v14, 0
  v_cndmask_b32_e32 v13, v13, v14, vcc_lo
  v_lshlrev_b32_e32 v10, 2, v11
  global_store_b32  v10, v13, s[58:59]
.Ltkr_g_exjn:
  s_add_u32 s56, s56, 1
  s_branch .Ltkr_g_exj
.Ltkr_g_ex_next:
  s_mov_b32 exec_lo, s60
  v_add_nc_u32_e32 v1, 256, v1
  s_branch .Ltkr_g_ex
.Ltkr_g_ex_dn:
  s_mov_b32 exec_lo, s60
  s_add_u32 s51, s51, s52                 ; out_off += tot_extra

  ; ---- Phase 5: pad remaining [out_off .. n_res) with -1 / -inf ----
.Ltkr_g_pad:
  v_add_nc_u32_e32 v1, s51, v0            ; e = out_off + tid
  v_mov_b32_e32    v9, -1
  v_mov_b32_e32    v13, 0xfc00
  v_mov_b32_e32    v14, 0xff800000
.Ltkr_g_ploop:
  v_cmp_gt_u32_e32 vcc_lo, s20, v1
  s_and_saveexec_b32 s60, vcc_lo
  s_cbranch_execz .Ltkr_g_pdn
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc0 .Ltkr_g_p_mask
  v_lshlrev_b32_e32 v10, 2, v1
  global_store_b32  v10, v9, s[16:17]
  s_branch .Ltkr_g_pnext
.Ltkr_g_p_mask:
  s_mov_b32 s56, 0
.Ltkr_g_pj:
  s_cmp_lt_u32 s56, s22
  s_cbranch_scc0 .Ltkr_g_pnext
  s_mul_i32    s58, s56, s40
  s_mul_hi_u32 s59, s56, s40
  s_add_u32    s58, s16, s58
  s_addc_u32   s59, s17, s59
  s_cmp_eq_u32 s27, 1
  s_cbranch_scc0 .Ltkr_g_pj_f32
  v_lshlrev_b32_e32 v10, 1, v1
  global_store_b16  v10, v13, s[58:59]
  s_branch .Ltkr_g_pjn
.Ltkr_g_pj_f32:
  v_lshlrev_b32_e32 v10, 2, v1
  global_store_b32  v10, v14, s[58:59]
.Ltkr_g_pjn:
  s_add_u32 s56, s56, 1
  s_branch .Ltkr_g_pj
.Ltkr_g_pnext:
  s_mov_b32 exec_lo, s60
  v_add_nc_u32_e32 v1, 256, v1
  s_branch .Ltkr_g_ploop
.Ltkr_g_pdn:
  s_mov_b32 exec_lo, s60
  s_endpgm
.end_kernel

; =========================================================================
; top_k_rows_grouped_dual_lds: Wave 1D-12 fused I32 sel_rows + F16 sel mask!
;   Zero global scratch, zero global atomics: 1 byte/pool bitset in 32 KiB LDS
;   (tiled in 32768-pool windows for arbitrary context lengths), vectorized
;   b128/b64 emits + vectorized b128 tail padding!
;   Requires: 2 <= n_group <= 8, n_blk == 4, (n_res % 8) == 0, blocks != null.
; =========================================================================
.kernel top_k_rows_grouped_dual_lds
  .workgroup_id x
  .vgprs 32
  .sgprs 72
  .lds 32832
  .kernarg_size 160
  .max_workgroup_size 256
  .arg by_value 0 160

  s_load_b128 s[8:11],  s[0:1], 0x00      ; top_k_va, score_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; blocks_va, extra_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; dst_rows_va, dst_mask_va
  s_load_b128 s[20:23], s[0:1], 0x30      ; n_res, n_kv, n_group, n_top
  s_load_b128 s[24:27], s[0:1], 0x40      ; n_pick, n_blk(4), n_extra, nbdm1
  s_load_b128 s[28:31], s[0:1], 0x50      ; ne1, ne2, n_grp1, nbk1
  s_load_b128 s[32:35], s[0:1], 0x60      ; nbk2, nbk3, nbs1, nbs2
  s_load_b128 s[36:39], s[0:1], 0x70      ; nbs3, nbe1, nbe2, nbe3
  s_load_b128 s[40:43], s[0:1], 0x80      ; nbdr1, nbdr2, nbdr3, nbdm2
  s_load_b128 s[44:47], s[0:1], 0x90      ; nbdm3(44), nbb1(45), pad0, pad1
  s_waitcnt lgkmcnt(0)

  s_or_b32 s46, s10, s11                  ; has_score
  s_or_b32 s47, s14, s15                  ; has_extra

  ; Decompose ig = s2 into g = ig % n_grp1 (s48), i2 (s49), i3 (s50)
  v_cvt_f32_u32_e32 v1, s2
  v_cvt_f32_u32_e32 v2, s30
  v_rcp_f32_e32     v2, v2
  v_mul_f32_e32     v1, v1, v2
  v_cvt_u32_f32_e32 v1, v1
  v_readfirstlane_b32 s52, v1
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_mul_i32         s53, s52, s30
  s_cmp_gt_u32      s53, s2
  s_cbranch_scc0    .Ltkr_d_d1a
  s_sub_u32         s52, s52, 1
  s_sub_u32         s53, s53, s30
.Ltkr_d_d1a:
  s_sub_u32         s48, s2, s53          ; g
  s_cmp_ge_u32      s48, s30
  s_cbranch_scc0    .Ltkr_d_d1b
  s_add_u32         s52, s52, 1
  s_sub_u32         s48, s48, s30
.Ltkr_d_d1b:
  v_cvt_f32_u32_e32 v1, s52
  v_cvt_f32_u32_e32 v2, s29
  v_rcp_f32_e32     v2, v2
  v_mul_f32_e32     v1, v1, v2
  v_cvt_u32_f32_e32 v1, v1
  v_readfirstlane_b32 s50, v1             ; i3
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_mul_i32         s53, s50, s29
  s_cmp_gt_u32      s53, s52
  s_cbranch_scc0    .Ltkr_d_d2a
  s_sub_u32         s50, s50, 1
  s_sub_u32         s53, s53, s29
.Ltkr_d_d2a:
  s_sub_u32         s49, s52, s53         ; i2
  s_cmp_ge_u32      s49, s29
  s_cbranch_scc0    .Ltkr_d_d2b
  s_add_u32         s50, s50, 1
  s_sub_u32         s49, s49, s29
.Ltkr_d_d2b:

  ; Advance top_k_va, score_va, extra_va by i2*nb2 + i3*nb3
  s_mul_i32 s54, s49, s32
  s_mul_hi_u32 s55, s49, s32
  s_add_u32 s8, s8, s54
  s_addc_u32 s9, s9, s55
  s_mul_i32 s54, s50, s33
  s_mul_hi_u32 s55, s50, s33
  s_add_u32 s8, s8, s54
  s_addc_u32 s9, s9, s55

  s_cmp_eq_u32 s46, 0
  s_cbranch_scc1 .Ltkr_d_nos0
  s_mul_i32 s54, s49, s35
  s_mul_hi_u32 s55, s49, s35
  s_add_u32 s10, s10, s54
  s_addc_u32 s11, s11, s55
  s_mul_i32 s54, s50, s36
  s_mul_hi_u32 s55, s50, s36
  s_add_u32 s10, s10, s54
  s_addc_u32 s11, s11, s55
.Ltkr_d_nos0:

  s_cmp_eq_u32 s47, 0
  s_cbranch_scc1 .Ltkr_d_noe0
  s_mul_i32 s54, s49, s38
  s_mul_hi_u32 s55, s49, s38
  s_add_u32 s14, s14, s54
  s_addc_u32 s15, s15, s55
  s_mul_i32 s54, s50, s39
  s_mul_hi_u32 s55, s50, s39
  s_add_u32 s14, s14, s54
  s_addc_u32 s15, s15, s55
.Ltkr_d_noe0:

  ; Advance dst_rows_va by g*nbdr1 + i2*nbdr2 + i3*nbdr3
  s_mul_i32 s54, s48, s40
  s_mul_hi_u32 s55, s48, s40
  s_add_u32 s16, s16, s54
  s_addc_u32 s17, s17, s55
  s_mul_i32 s54, s49, s41
  s_mul_hi_u32 s55, s49, s41
  s_add_u32 s16, s16, s54
  s_addc_u32 s17, s17, s55
  s_mul_i32 s54, s50, s42
  s_mul_hi_u32 s55, s50, s42
  s_add_u32 s16, s16, s54
  s_addc_u32 s17, s17, s55

  ; Advance dst_mask_va by (g*n_group)*nbdm1 + i2*nbdm2 + i3*nbdm3
  s_mul_i32 s52, s48, s22                 ; i1_base = g * n_group
  s_mul_i32 s54, s52, s27
  s_mul_hi_u32 s55, s52, s27
  s_add_u32 s18, s18, s54
  s_addc_u32 s19, s19, s55
  s_mul_i32 s54, s49, s43
  s_mul_hi_u32 s55, s49, s43
  s_add_u32 s18, s18, s54
  s_addc_u32 s19, s19, s55
  s_mul_i32 s54, s50, s44
  s_mul_hi_u32 s55, s50, s44
  s_add_u32 s18, s18, s54
  s_addc_u32 s19, s19, s55

  ; Permanent constants in v[20:30]
  v_lshrrev_b32_e32 v20, 5, v0            ; wave (0..7)
  v_and_b32_e32     v21, 31, v0           ; lane (0..31)
  v_mov_b32_e32     v22, -1
  v_mov_b32_e32     v23, 0x0000fc00
  v_mov_b32_e32     v24, 0
  v_mov_b32_e32     v25, 0xfc000000
  v_mov_b32_e32     v26, 0xfc00fc00
  v_mov_b32_e32     v27, -1
  v_mov_b32_e32     v28, -1
  v_mov_b32_e32     v29, -1
  v_mov_b32_e32     v30, -1

  s_mov_b32 s51, 0                        ; out_off = 0
  s_mov_b32 s53, 0                        ; win_base = 0
.Ltkr_d_win:
  s_cmp_lt_u32 s53, s24                   ; win_base < n_pick
  s_cbranch_scc0 .Ltkr_d_win_dn
  s_sub_u32 s54, s24, s53
  s_min_u32 s54, s54, 32768               ; win_len = min(32768, n_pick - win_base)
  s_add_u32 s55, s54, 15
  s_and_b32 s55, s55, -16                 ; win_bytes (multiple of 16)

  ; ---- Phase 1: zero LDS[0..win_bytes-1] with ds_store_b128 (4096 B/iter) ----
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  v_lshlrev_b32_e32 v5, 4, v0             ; tid * 16
.Ltkr_d_z:
  v_cmp_gt_u32_e32 vcc_lo, s55, v5
  s_and_saveexec_b32 s60, vcc_lo
  s_cbranch_execz .Ltkr_d_z_dn
  ds_store_b128 v5, v[1:4]
  s_mov_b32 exec_lo, s60
  v_add_nc_u32_e32 v5, 4096, v5
  s_branch .Ltkr_d_z
.Ltkr_d_z_dn:
  s_mov_b32 exec_lo, s60
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; ---- Phase 2: mark live picks in LDS[0..win_len-1] via ds_or_b32 ----
  s_mov_b32 s56, 0                        ; j = 0
.Ltkr_d_jloop:
  s_cmp_lt_u32 s56, s22                   ; j < n_group
  s_cbranch_scc0 .Ltkr_d_jdn
  s_add_u32    s57, s52, s56              ; i1 = i1_base + j
  s_cmp_lt_u32 s57, s28                   ; i1 < ne1
  s_cbranch_scc0 .Ltkr_d_jdn

  s_mul_i32    s58, s57, s31
  s_mul_hi_u32 s59, s57, s31
  s_add_u32    s58, s8, s58
  s_addc_u32   s59, s9, s59               ; k_row = top_k_va + i1 * nbk1
  s_mul_i32    s64, s57, s34
  s_mul_hi_u32 s65, s57, s34
  s_add_u32    s64, s10, s64
  s_addc_u32   s65, s11, s65              ; s_row = score_va + i1 * nbs1

  v_mov_b32_e32 v1, v0                    ; k = tid
.Ltkr_d_kloop:
  v_cmp_gt_u32_e32 vcc_lo, s23, v1        ; k < n_top
  s_and_saveexec_b32 s60, vcc_lo
  s_cbranch_execz .Ltkr_d_kdn
  v_lshlrev_b32_e32 v2, 2, v1
  global_load_b32   v3, v2, s[58:59]      ; p
  s_waitcnt vmcnt(0)
  v_subrev_nc_u32_e32 v4, s53, v3         ; lp = p - win_base
  v_cmp_gt_u32_e32  vcc_lo, s54, v4       ; unsigned lp < win_len
  s_and_saveexec_b32 s61, vcc_lo
  s_cbranch_execz .Ltkr_d_knext
  s_cmp_eq_u32 s46, 0
  s_cbranch_scc1 .Ltkr_d_mark
  v_lshlrev_b32_e32 v5, 2, v3
  global_load_b32   v6, v5, s[64:65]      ; score[p]
  s_waitcnt vmcnt(0)
  v_cmp_lt_f32_e32  vcc_lo, 0xff800000, v6
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ltkr_d_knext
.Ltkr_d_mark:
  v_and_b32_e32     v5, -4, v4            ; word_off = lp & ~3
  v_and_b32_e32     v6, 3, v4             ; byte_in_word = lp & 3
  v_lshl_add_u32    v6, v6, 3, s56        ; bit_shift = (lp&3)*8 + j
  v_lshlrev_b32_e64 v7, v6, 1             ; 1u << bit_shift
  ds_or_b32         v5, v7
.Ltkr_d_knext:
  s_mov_b32 exec_lo, s61
  s_mov_b32 exec_lo, s60
  v_add_nc_u32_e32 v1, 256, v1
  s_branch .Ltkr_d_kloop
.Ltkr_d_kdn:
  s_mov_b32 exec_lo, s60
  s_add_u32 s56, s56, 1
  s_branch .Ltkr_d_jloop
.Ltkr_d_jdn:
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; ---- Phase 3: scan LDS[0..win_len-1] in chunks of 256 + vectorized dual emit ----
  s_mov_b32 s56, 0                        ; lp_base = 0
.Ltkr_d_scan:
  s_cmp_lt_u32 s56, s54
  s_cbranch_scc0 .Ltkr_d_win_next

  v_add_nc_u32_e32 v1, s56, v0            ; lp = lp_base + tid
  v_mov_b32_e32    v2, 0                  ; rows = 0
  v_cmp_gt_u32_e32 vcc_lo, s54, v1
  s_and_saveexec_b32 s60, vcc_lo
  s_cbranch_execz .Ltkr_d_sc_ld_dn
  ds_load_u8 v2, v1
  s_waitcnt lgkmcnt(0)
.Ltkr_d_sc_ld_dn:
  s_mov_b32 exec_lo, s60

  v_cmp_ne_u32_e32 vcc_lo, 0, v2
  v_mbcnt_lo_u32_b32 v3, vcc_lo, 0
  s_bcnt1_i32_b32  s57, vcc_lo            ; wave total

  v_cmp_eq_u32_e32 vcc_lo, 0, v21
  s_and_saveexec_b32 s60, vcc_lo
  v_lshlrev_b32_e32 v4, 2, v20
  v_mov_b32_e32     v5, s57
  ds_store_b32      v4, v5 offset:32768
  s_mov_b32 exec_lo, s60
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_mov_b32_e32 v4, 0
  ds_load_b128  v[8:11],  v4 offset:32768
  ds_load_b128  v[12:15], v4 offset:32784
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v6, 0                     ; w_base
  v_mov_b32_e32 v7, 0                     ; chunk_tot
  v_add_nc_u32_e32 v7, v7, v8
  v_cmp_lt_u32_e32 vcc_lo, 0, v20
  v_add_nc_u32_e32 v16, v6, v8
  v_cndmask_b32_e32 v6, v6, v16, vcc_lo
  v_add_nc_u32_e32 v7, v7, v9
  v_cmp_lt_u32_e32 vcc_lo, 1, v20
  v_add_nc_u32_e32 v16, v6, v9
  v_cndmask_b32_e32 v6, v6, v16, vcc_lo
  v_add_nc_u32_e32 v7, v7, v10
  v_cmp_lt_u32_e32 vcc_lo, 2, v20
  v_add_nc_u32_e32 v16, v6, v10
  v_cndmask_b32_e32 v6, v6, v16, vcc_lo
  v_add_nc_u32_e32 v7, v7, v11
  v_cmp_lt_u32_e32 vcc_lo, 3, v20
  v_add_nc_u32_e32 v16, v6, v11
  v_cndmask_b32_e32 v6, v6, v16, vcc_lo
  v_add_nc_u32_e32 v7, v7, v12
  v_cmp_lt_u32_e32 vcc_lo, 4, v20
  v_add_nc_u32_e32 v16, v6, v12
  v_cndmask_b32_e32 v6, v6, v16, vcc_lo
  v_add_nc_u32_e32 v7, v7, v13
  v_cmp_lt_u32_e32 vcc_lo, 5, v20
  v_add_nc_u32_e32 v16, v6, v13
  v_cndmask_b32_e32 v6, v6, v16, vcc_lo
  v_add_nc_u32_e32 v7, v7, v14
  v_cmp_lt_u32_e32 vcc_lo, 6, v20
  v_add_nc_u32_e32 v16, v6, v14
  v_cndmask_b32_e32 v6, v6, v16, vcc_lo
  v_add_nc_u32_e32 v7, v7, v15
  v_readfirstlane_b32 s58, v7             ; chunk_tot
  s_waitcnt_depctr  depctr_va_sdst(0)

  s_cmp_eq_u32 s58, 0
  s_cbranch_scc1 .Ltkr_d_sc_next

  ; Live lanes emit 4 I32 rows (b128) + n_group x 4 F16 masks (b64 each!)
  v_cmp_ne_u32_e32 vcc_lo, 0, v2
  s_and_saveexec_b32 s60, vcc_lo
  s_cbranch_execz .Ltkr_d_em_dn
  v_add_nc_u32_e32 v6, v6, v3
  v_lshl_add_u32   v6, v6, 2, s51         ; e_base = out_off + (w_base + rank) * 4
  v_add_nc_u32_e32 v7, s53, v1            ; p = win_base + lp
  v_mul_lo_u32     v5, v7, s45            ; p * nbb1
  global_load_b128 v[8:11], v5, s[12:13]
  s_waitcnt vmcnt(0)

  ; Clamp c0..c3 against n_kv and build active_4f16 in v[12:13]
  v_cmp_gt_u32_e32  vcc_lo, s21, v8
  v_cndmask_b32_e32 v8,  v22, v8,  vcc_lo
  v_cndmask_b32_e32 v12, v23, v24, vcc_lo
  v_cmp_gt_u32_e32  vcc_lo, s21, v9
  v_cndmask_b32_e32 v9,  v22, v9,  vcc_lo
  v_cndmask_b32_e32 v16, v25, v24, vcc_lo
  v_or_b32_e32      v12, v12, v16
  v_cmp_gt_u32_e32  vcc_lo, s21, v10
  v_cndmask_b32_e32 v10, v22, v10, vcc_lo
  v_cndmask_b32_e32 v13, v23, v24, vcc_lo
  v_cmp_gt_u32_e32  vcc_lo, s21, v11
  v_cndmask_b32_e32 v11, v22, v11, vcc_lo
  v_cndmask_b32_e32 v16, v25, v24, vcc_lo
  v_or_b32_e32      v13, v13, v16

  ; Store 4 I32 rows (16B aligned)
  v_lshlrev_b32_e32 v5, 2, v6
  global_store_b128 v5, v[8:11], s[16:17]

  ; Store 4 F16 masks per token jj = 0..n_group-1 (8B aligned b64!)
  v_lshlrev_b32_e32 v5, 1, v6
  s_mov_b32 s62, 0                        ; jj = 0
  s_mov_b64 s[64:65], s[18:19]            ; dst_mask_row = dst_mask_va
.Ltkr_d_mj:
  s_cmp_lt_u32 s62, s22
  s_cbranch_scc0 .Ltkr_d_em_dn
  v_bfe_u32         v16, v2, s62, 1
  v_cmp_ne_u32_e32  vcc_lo, 0, v16
  v_cndmask_b32_e32 v16, v26, v12, vcc_lo
  v_cndmask_b32_e32 v17, v26, v13, vcc_lo
  global_store_b64  v5, v[16:17], s[64:65]
  s_add_u32         s64, s64, s27
  s_addc_u32        s65, s65, 0
  s_add_u32         s62, s62, 1
  s_branch .Ltkr_d_mj
.Ltkr_d_em_dn:
  s_mov_b32 exec_lo, s60
  s_lshl_b32 s58, s58, 2                  ; chunk_tot * 4
  s_add_u32  s51, s51, s58                ; out_off += chunk_tot * 4
.Ltkr_d_sc_next:
  s_add_u32 s56, s56, 256
  s_barrier
  s_branch .Ltkr_d_scan
.Ltkr_d_win_next:
  s_add_u32 s53, s53, 32768
  s_barrier
  s_branch .Ltkr_d_win
.Ltkr_d_win_dn:

  ; ---- Phase 4: extra cells (n_group * n_extra entries starting at out_off = s51) ----
  s_cmp_eq_u32 s26, 0
  s_cbranch_scc1 .Ltkr_d_pad
  s_mul_i32 s56, s22, s26                 ; tot_extra = n_group * n_extra
  v_mov_b32_e32 v1, v0                    ; idx = tid
.Ltkr_d_ex:
  v_cmp_gt_u32_e32 vcc_lo, s56, v1
  s_and_saveexec_b32 s60, vcc_lo
  s_cbranch_execz .Ltkr_d_ex_dn

  v_cvt_f32_u32_e32 v2, v1
  v_cvt_f32_u32_e32 v3, s26
  v_rcp_f32_e32     v3, v3
  v_mul_f32_e32     v2, v2, v3
  v_cvt_u32_f32_e32 v2, v2
  v_mul_lo_u32      v4, v2, s26
  v_cmp_gt_u32_e32  vcc_lo, v4, v1
  v_subrev_nc_u32_e32 v5, 1, v2
  v_cndmask_b32_e32 v2, v2, v5, vcc_lo
  v_mul_lo_u32      v4, v2, s26
  v_sub_nc_u32_e32  v3, v1, v4
  v_cmp_le_u32_e32  vcc_lo, s26, v3
  v_add_nc_u32_e32  v5, 1, v2
  v_cndmask_b32_e32 v2, v2, v5, vcc_lo
  v_subrev_nc_u32_e32 v5, s26, v3
  v_cndmask_b32_e32 v3, v3, v5, vcc_lo

  v_add_nc_u32_e32  v4, s52, v2           ; i1 = i1_base + j
  v_mov_b32_e32     v9, -1
  s_cmp_eq_u32 s47, 0
  s_cbranch_scc1 .Ltkr_d_ex_val
  v_cmp_gt_u32_e32  vcc_lo, s28, v4       ; i1 < ne1
  s_and_saveexec_b32 s61, vcc_lo
  s_cbranch_execz .Ltkr_d_ex_ld_dn
  v_mul_lo_u32      v6, v4, s37
  v_mul_hi_u32      v7, v4, s37
  v_add_co_u32      v6, vcc_lo, s14, v6
  v_add_co_ci_u32_e32 v7, vcc_lo, s15, v7, vcc_lo
  v_lshlrev_b32_e32 v8, 2, v3
  v_add_co_u32      v6, vcc_lo, v6, v8
  v_add_co_ci_u32_e32 v7, vcc_lo, 0, v7, vcc_lo
  global_load_b32   v9, v[6:7], off
  s_waitcnt vmcnt(0)
.Ltkr_d_ex_ld_dn:
  s_mov_b32 exec_lo, s61
.Ltkr_d_ex_val:
  v_cmp_gt_u32_e32  vcc_lo, s21, v9
  v_cndmask_b32_e32 v9, v22, v9, vcc_lo
  v_add_nc_u32_e32  v11, s51, v1          ; e = out_off + idx
  v_lshlrev_b32_e32 v10, 2, v11
  global_store_b32  v10, v9, s[16:17]

  v_cmp_gt_u32_e32  vcc_lo, 0x80000000, v9
  s_mov_b32         s61, vcc_lo
  v_lshlrev_b32_e32 v10, 1, v11
  s_mov_b32         s62, 0
  s_mov_b64         s[64:65], s[18:19]
.Ltkr_d_exj:
  s_cmp_lt_u32 s62, s22
  s_cbranch_scc0 .Ltkr_d_ex_next
  v_cmp_eq_u32_e32  vcc_lo, s62, v2
  s_and_b32         vcc_lo, vcc_lo, s61
  v_cndmask_b32_e32 v13, v23, v24, vcc_lo
  global_store_b16  v10, v13, s[64:65]
  s_add_u32         s64, s64, s27
  s_addc_u32        s65, s65, 0
  s_add_u32         s62, s62, 1
  s_branch .Ltkr_d_exj
.Ltkr_d_ex_next:
  s_mov_b32 exec_lo, s60
  v_add_nc_u32_e32 v1, 256, v1
  s_branch .Ltkr_d_ex
.Ltkr_d_ex_dn:
  s_mov_b32 exec_lo, s60
  s_add_u32 s51, s51, s56                 ; out_off += tot_extra

  ; ---- Phase 5: vectorized b128 padding [out_off .. n_res) ----
.Ltkr_d_pad:
  s_cmp_lt_u32 s51, s20
  s_cbranch_scc0 .Ltkr_d_exit
  s_add_u32 s56, s51, 7
  s_and_b32 s56, s56, -8
  s_min_u32 s56, s56, s20                 ; align8 = min((out_off + 7) & ~7, n_res)

  ; Scalar head [out_off .. align8) (at most 7 entries)
  v_add_nc_u32_e32 v1, s51, v0
  v_cmp_gt_u32_e32 vcc_lo, s56, v1
  s_and_saveexec_b32 s60, vcc_lo
  s_cbranch_execz .Ltkr_d_pvec
  v_lshlrev_b32_e32 v10, 2, v1
  global_store_b32  v10, v22, s[16:17]
  v_lshlrev_b32_e32 v10, 1, v1
  s_mov_b32 s62, 0
  s_mov_b64 s[64:65], s[18:19]
.Ltkr_d_phj:
  s_cmp_lt_u32 s62, s22
  s_cbranch_scc0 .Ltkr_d_pvec
  global_store_b16 v10, v23, s[64:65]
  s_add_u32  s64, s64, s27
  s_addc_u32 s65, s65, 0
  s_add_u32  s62, s62, 1
  s_branch .Ltkr_d_phj
.Ltkr_d_pvec:
  s_mov_b32 exec_lo, s60

  ; Vectorized body [align8 .. n_res): 8 entries/thread = 2048 entries/iter!
  v_mov_b32_e32 v16, 0xfc00fc00
  v_mov_b32_e32 v17, 0xfc00fc00
  v_mov_b32_e32 v18, 0xfc00fc00
  v_mov_b32_e32 v19, 0xfc00fc00
  v_lshl_add_u32 v1, v0, 3, s56           ; e = align8 + tid*8
.Ltkr_d_ploop:
  v_cmp_gt_u32_e32 vcc_lo, s20, v1
  s_and_saveexec_b32 s60, vcc_lo
  s_cbranch_execz .Ltkr_d_pdn
  v_lshlrev_b32_e32 v10, 2, v1
  global_store_b128 v10, v[27:30], s[16:17]
  global_store_b128 v10, v[27:30], s[16:17] offset:16
  v_lshlrev_b32_e32 v10, 1, v1
  s_mov_b32 s62, 0
  s_mov_b64 s[64:65], s[18:19]
.Ltkr_d_pvj:
  s_cmp_lt_u32 s62, s22
  s_cbranch_scc0 .Ltkr_d_pnext
  global_store_b128 v10, v[16:19], s[64:65]
  s_add_u32  s64, s64, s27
  s_addc_u32 s65, s65, 0
  s_add_u32  s62, s62, 1
  s_branch .Ltkr_d_pvj
.Ltkr_d_pnext:
  s_mov_b32 exec_lo, s60
  v_add_nc_u32_e32 v1, 2048, v1
  s_branch .Ltkr_d_ploop
.Ltkr_d_pdn:
  s_mov_b32 exec_lo, s60
.Ltkr_d_exit:
  s_endpgm
.end_kernel
)ASM";

    s += R"ASM(
; =========================================================================
; gated_delta_net_f32: grid = { H, B, S_v/4 }, wg = { 128, 1, 1 }
;   4 wave32s per WG, each wave owns 1 column col = wg_z*4 + wave.
;   State s_shard[0..3] stays in VGPRs v[4:7] across all T tokens (zero LDS,
;   zero s_barrier, 100% coalesced b128/b64/b32 loads & stores).
;   Supports S_v in {16, 32, 64, 128}, scalar GDN and vector KDA, K >= 1.
; =========================================================================
.kernel gated_delta_net_f32
  .workgroup_id x y z
  .vgprs 32
  .sgprs 72
  .kernarg_size 176
  .max_workgroup_size 128
  .arg by_value 0 176

  s_load_b128 s[8:11],  s[0:1], 0x0       ; q_va, k_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; v_va, g_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; beta_va, state_va
  s_load_b128 s[20:23], s[0:1], 0x30      ; dst_va, s_out_va
  s_load_b128 s[24:27], s[0:1], 0x40      ; S_v, H, H_k, T
  s_load_b128 s[28:31], s[0:1], 0x50      ; B, rq3, rk3, flags
  s_load_b128 s[32:35], s[0:1], 0x60      ; scale, K, s_seq_stride_bytes, s_snap_lo
  s_load_b128 s[36:39], s[0:1], 0x70      ; q_nb1, q_nb2, q_nb3, k_nb1
  s_load_b128 s[40:43], s[0:1], 0x80      ; k_nb2, k_nb3, v_nb1, v_nb2
  s_load_b128 s[44:47], s[0:1], 0x90      ; v_nb3, g_nb1, g_nb2, g_nb3
  s_load_b128 s[48:51], s[0:1], 0xa0      ; b_nb1, b_nb2, b_nb3, s_snap_hi
  s_waitcnt lgkmcnt(0)

  ; flags bit 1 = replay mode: q_va holds src_n_rep (int32[B]); load T = src_n_rep[b] coherently!
  s_bitcmp1_b32 s31, 1
  s_cbranch_scc0 .Lgdn_not_rep
  s_lshl_b32    s56, s3, 2
  v_mov_b32_e32 v8,  s56
  global_load_b32 v8, v8, s[8:9]
  s_waitcnt vmcnt(0)
  v_readfirstlane_b32 s27, v8
.Lgdn_not_rep:

  ; s2 = h, s3 = b, s4 = wg_z
  ; hk = h % H_k -> s52
  s_mov_b32 s52, s2
.Lgdn_hkmod:
  s_cmp_ge_u32 s52, s26
  s_cbranch_scc0 .Lgdn_hkdone
  s_sub_u32 s52, s52, s26
  s_branch .Lgdn_hkmod
.Lgdn_hkdone:

  ; iq3 = b / rq3 -> s53
  s_mov_b32 s53, 0
  s_mov_b32 s56, s3
.Lgdn_rqdiv:
  s_cmp_lt_u32 s56, s29
  s_cbranch_scc1 .Lgdn_rqdone
  s_sub_u32 s56, s56, s29
  s_add_u32 s53, s53, 1
  s_branch .Lgdn_rqdiv
.Lgdn_rqdone:

  ; ik3 = b / rk3 -> s54
  s_mov_b32 s54, 0
  s_mov_b32 s56, s3
.Lgdn_rkdiv:
  s_cmp_lt_u32 s56, s30
  s_cbranch_scc1 .Lgdn_rkdone
  s_sub_u32 s56, s56, s30
  s_add_u32 s54, s54, 1
  s_branch .Lgdn_rkdiv
.Lgdn_rkdone:

  ; q_va += hk * q_nb1 + iq3 * q_nb3
  s_mul_i32    s56, s52, s36
  s_mul_hi_u32 s57, s52, s36
  s_add_u32    s8,  s8,  s56
  s_addc_u32   s9,  s9,  s57
  s_mul_i32    s56, s53, s38
  s_mul_hi_u32 s57, s53, s38
  s_add_u32    s8,  s8,  s56
  s_addc_u32   s9,  s9,  s57

  ; k_va += hk * k_nb1 + ik3 * k_nb3
  s_mul_i32    s56, s52, s39
  s_mul_hi_u32 s57, s52, s39
  s_add_u32    s10, s10, s56
  s_addc_u32   s11, s11, s57
  s_mul_i32    s56, s54, s41
  s_mul_hi_u32 s57, s54, s41
  s_add_u32    s10, s10, s56
  s_addc_u32   s11, s11, s57

  ; v_va += h * v_nb1 + b * v_nb3
  s_mul_i32    s56, s2,  s42
  s_mul_hi_u32 s57, s2,  s42
  s_add_u32    s12, s12, s56
  s_addc_u32   s13, s13, s57
  s_mul_i32    s56, s3,  s44
  s_mul_hi_u32 s57, s3,  s44
  s_add_u32    s12, s12, s56
  s_addc_u32   s13, s13, s57

  ; g_va += h * g_nb1 + b * g_nb3
  s_mul_i32    s56, s2,  s45
  s_mul_hi_u32 s57, s2,  s45
  s_add_u32    s14, s14, s56
  s_addc_u32   s15, s15, s57
  s_mul_i32    s56, s3,  s47
  s_mul_hi_u32 s57, s3,  s47
  s_add_u32    s14, s14, s56
  s_addc_u32   s15, s15, s57

  ; beta_va += h * b_nb1 + b * b_nb3
  s_mul_i32    s56, s2,  s48
  s_mul_hi_u32 s57, s2,  s48
  s_add_u32    s16, s16, s56
  s_addc_u32   s17, s17, s57
  s_mul_i32    s56, s3,  s50
  s_mul_hi_u32 s57, s3,  s50
  s_add_u32    s16, s16, s56
  s_addc_u32   s17, s17, s57

  ; head_state_bytes = S_v * S_v * 4 -> s55
  s_mul_i32    s55, s24, s24
  s_lshl_b32   s55, s55, 2

  ; state_va += b * s_seq_stride_bytes + h * head_state_bytes
  s_mul_i32    s56, s3,  s34
  s_mul_hi_u32 s57, s3,  s34
  s_add_u32    s18, s18, s56
  s_addc_u32   s19, s19, s57
  s_mul_i32    s56, s2,  s55
  s_mul_hi_u32 s57, s2,  s55
  s_add_u32    s18, s18, s56
  s_addc_u32   s19, s19, s57

  ; s_out_va += (b * H + h) * head_state_bytes
  s_mul_i32    s58, s3,  s25
  s_add_u32    s58, s58, s2
  s_mul_i32    s56, s58, s55
  s_mul_hi_u32 s57, s58, s55
  s_add_u32    s22, s22, s56
  s_addc_u32   s23, s23, s57

  ; Fast no-op exit when T == 0 (e.g., replay mode with src_n_rep[b] == 0) and in-place (state_va == s_out_va)!
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc0 .Lgdn_not_noop
  s_cmp_eq_u64 s[18:19], s[22:23]
  s_cbranch_scc0 .Lgdn_not_noop
  s_endpgm
.Lgdn_not_noop:

  ; dst_va += (b * T * H + h) * S_v * 4; attn_step_bytes = S_v * H * 4 -> s59
  s_mul_i32    s56, s3,  s27              ; b * T
  s_mul_i32    s56, s56, s25              ; b * T * H
  s_add_u32    s56, s56, s2               ; b*T*H + h
  s_lshl_b32   s58, s24, 2                ; S_v * 4
  s_mul_i32    s59, s58, s25              ; S_v * H * 4
  s_mul_i32    s60, s56, s58
  s_mul_hi_u32 s61, s56, s58
  s_add_u32    s20, s20, s60
  s_addc_u32   s21, s21, s61

  ; Thread coordinates: lane = v0 & 31, col = wg_z*4 + (v0 >> 5)
  v_and_b32_e32     v1, 31, v0            ; lane
  v_lshrrev_b32_e32 v2, 5,  v0            ; wave (0..3)
  v_lshl_add_u32    v2, s4, 2, v2         ; col = wg_z*4 + wave
  v_lshlrev_b32_e32 v3, 2,  v2            ; col_bytes = col * 4

  ; elem_byte_off (v20) based on S_v: 128->lane*16, 64->lane*8, 32/16->lane*4
  s_cmp_eq_u32 s24, 128
  s_cbranch_scc1 .Lgdn_off128
  s_cmp_eq_u32 s24, 64
  s_cbranch_scc1 .Lgdn_off64
  v_lshlrev_b32_e32 v20, 2, v1
  s_branch .Lgdn_offok
.Lgdn_off128:
  v_lshlrev_b32_e32 v20, 4, v1
  s_branch .Lgdn_offok
.Lgdn_off64:
  v_lshlrev_b32_e32 v20, 3, v1
.Lgdn_offok:

  ; state_off = col * (S_v * 4) + elem_byte_off -> v21
  v_mul_lo_u32      v21, v2, s58
  v_add_nc_u32_e32  v21, v21, v20

  ; Load initial state s_shard into v[4:7]
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v5, 0
  v_mov_b32_e32 v6, 0
  v_mov_b32_e32 v7, 0
  s_cmp_eq_u32 s24, 128
  s_cbranch_scc1 .Lgdn_lds128
  s_cmp_eq_u32 s24, 64
  s_cbranch_scc1 .Lgdn_lds64
  s_cmp_eq_u32 s24, 32
  s_cbranch_scc1 .Lgdn_lds32
  ; S_v == 16: only lanes 0..15 load
  v_cmp_gt_u32_e32 vcc_lo, 16, v1
  s_and_saveexec_b32 s62, vcc_lo
  global_load_b32 v4, v21, s[18:19]
  s_waitcnt vmcnt(0)
  s_mov_b32 exec_lo, s62
  s_branch .Lgdn_ldsok
.Lgdn_lds128:
  global_load_b128 v[4:7], v21, s[18:19]
  s_waitcnt vmcnt(0)
  s_branch .Lgdn_ldsok
.Lgdn_lds64:
  global_load_b64  v[4:5], v21, s[18:19]
  s_waitcnt vmcnt(0)
  s_branch .Lgdn_ldsok
.Lgdn_lds32:
  global_load_b32  v4, v21, s[18:19]
  s_waitcnt vmcnt(0)
.Lgdn_ldsok:

  ; t = 0 (s63)
  s_mov_b32 s63, 0
.Lgdn_tloop:
  s_cmp_lt_u32 s63, s27
  s_cbranch_scc0 .Lgdn_tdone

  ; Load beta_val (coherent global_load_b32), v_val (per-wave col), q_reg (v[8:11]), k_reg (v[12:15])
  v_mov_b32_e32   v24, 0
  global_load_b32 v25, v24, s[16:17]      ; beta_val (coherent!)
  global_load_b32 v22, v3,  s[12:13]      ; v_val = v[col]

  v_mov_b32_e32 v8,  0
  v_mov_b32_e32 v9,  0
  v_mov_b32_e32 v10, 0
  v_mov_b32_e32 v11, 0
  v_mov_b32_e32 v12, 0
  v_mov_b32_e32 v13, 0
  v_mov_b32_e32 v14, 0
  v_mov_b32_e32 v15, 0

  s_cmp_eq_u32 s24, 128
  s_cbranch_scc1 .Lgdn_ldk128
  s_cmp_eq_u32 s24, 64
  s_cbranch_scc1 .Lgdn_ldk64
  s_cmp_eq_u32 s24, 32
  s_cbranch_scc1 .Lgdn_ldk32
  v_cmp_gt_u32_e32 vcc_lo, 16, v1
  s_and_saveexec_b32 s62, vcc_lo
  global_load_b32 v12, v20, s[10:11]
  s_mov_b32 exec_lo, s62
  s_branch .Lgdn_ldqchk
.Lgdn_ldk128:
  global_load_b128 v[12:15], v20, s[10:11]
  s_branch .Lgdn_ldqchk
.Lgdn_ldk64:
  global_load_b64  v[12:13], v20, s[10:11]
  s_branch .Lgdn_ldqchk
.Lgdn_ldk32:
  global_load_b32  v12, v20, s[10:11]
.Lgdn_ldqchk:
  s_bitcmp1_b32 s31, 1
  s_cbranch_scc1 .Lgdn_ldqkok             ; replay mode: skip q load!
  s_cmp_eq_u32 s24, 128
  s_cbranch_scc1 .Lgdn_ldq128
  s_cmp_eq_u32 s24, 64
  s_cbranch_scc1 .Lgdn_ldq64
  s_cmp_eq_u32 s24, 32
  s_cbranch_scc1 .Lgdn_ldq32
  v_cmp_gt_u32_e32 vcc_lo, 16, v1
  s_and_saveexec_b32 s62, vcc_lo
  global_load_b32 v8, v20, s[8:9]
  s_mov_b32 exec_lo, s62
  s_branch .Lgdn_ldqkok
.Lgdn_ldq128:
  global_load_b128 v[8:11], v20, s[8:9]
  s_branch .Lgdn_ldqkok
.Lgdn_ldq64:
  global_load_b64  v[8:9],  v20, s[8:9]
  s_branch .Lgdn_ldqkok
.Lgdn_ldq32:
  global_load_b32  v8, v20, s[8:9]
.Lgdn_ldqkok:

  ; Load & exp(g) into v[16:19]
  s_and_b32    s57, s31, 1                ; kda?
  s_cmp_eq_u32 s57, 0
  s_cbranch_scc0 .Lgdn_kda_g

  ; Scalar GDN: coherent load 1 float g_val, compute exp(g_val), splat
  global_load_b32 v16, v24, s[14:15]
  s_waitcnt    vmcnt(0)
  v_readfirstlane_b32 s56, v25            ; beta_val -> s56
  v_mul_f32_e32 v16, 0x3fb8aa3b, v16
  v_exp_f32_e32 v16, v16
  v_mov_b32_e32 v17, v16
  v_mov_b32_e32 v18, v16
  v_mov_b32_e32 v19, v16
  s_branch .Lgdn_gok

.Lgdn_kda_g:
  v_mov_b32_e32 v16, 0
  v_mov_b32_e32 v17, 0
  v_mov_b32_e32 v18, 0
  v_mov_b32_e32 v19, 0
  s_cmp_eq_u32 s24, 128
  s_cbranch_scc1 .Lgdn_ldg128
  s_cmp_eq_u32 s24, 64
  s_cbranch_scc1 .Lgdn_ldg64
  s_cmp_eq_u32 s24, 32
  s_cbranch_scc1 .Lgdn_ldg32
  v_cmp_gt_u32_e32 vcc_lo, 16, v1
  s_and_saveexec_b32 s62, vcc_lo
  global_load_b32 v16, v20, s[14:15]
  s_mov_b32 exec_lo, s62
  s_branch .Lgdn_ldgd
.Lgdn_ldg128:
  global_load_b128 v[16:19], v20, s[14:15]
  s_branch .Lgdn_ldgd
.Lgdn_ldg64:
  global_load_b64  v[16:17], v20, s[14:15]
  s_branch .Lgdn_ldgd
.Lgdn_ldg32:
  global_load_b32  v16, v20, s[14:15]
.Lgdn_ldgd:
  s_waitcnt vmcnt(0)
  v_readfirstlane_b32 s56, v25            ; beta_val -> s56
  v_mul_f32_e32 v16, 0x3fb8aa3b, v16
  v_exp_f32_e32 v16, v16
  v_mul_f32_e32 v17, 0x3fb8aa3b, v17
  v_exp_f32_e32 v17, v17
  v_mul_f32_e32 v18, 0x3fb8aa3b, v18
  v_exp_f32_e32 v18, v18
  v_mul_f32_e32 v19, 0x3fb8aa3b, v19
  v_exp_f32_e32 v19, v19

.Lgdn_gok:
  ; Scale state: s_shard[0..3] *= g_exp[0..3]
  v_mul_f32_e32 v4, v4, v16
  v_mul_f32_e32 v5, v5, v17
  v_mul_f32_e32 v6, v6, v18
  v_mul_f32_e32 v7, v7, v19

  ; kv_shard = dot(s_shard, k_reg)
  v_mul_f32_e32  v23, v4, v12
  v_fmac_f32_e32 v23, v5, v13
  v_fmac_f32_e32 v23, v6, v14
  v_fmac_f32_e32 v23, v7, v15

  ; Wave32 butterfly sum -> kv_col (v23)
  ds_swizzle_b32 v24, v23 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v23, v23, v24
  ds_swizzle_b32 v24, v23 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v23, v23, v24
  ds_swizzle_b32 v24, v23 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v23, v23, v24
  ds_swizzle_b32 v24, v23 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v23, v23, v24
  ds_swizzle_b32 v24, v23 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v23, v23, v24

  ; delta_col = (v_val - kv_col) * beta_val
  v_sub_f32_e32 v25, v22, v23
  v_mul_f32_e32 v25, s56, v25

  ; State update: s_shard += k_reg * delta_col
  v_fmac_f32_e32 v4, v25, v12
  v_fmac_f32_e32 v5, v25, v13
  v_fmac_f32_e32 v6, v25, v14
  v_fmac_f32_e32 v7, v25, v15

  ; Replay mode (flags bit 1): skip q@s attn output store!
  s_bitcmp1_b32 s31, 1
  s_cbranch_scc1 .Lgdn_adv

  ; attn_partial = dot(s_shard, q_reg)
  v_mul_f32_e32  v26, v4, v8
  v_fmac_f32_e32 v26, v5, v9
  v_fmac_f32_e32 v26, v6, v10
  v_fmac_f32_e32 v26, v7, v11

  ; Wave32 butterfly sum -> attn_col (v26)
  ds_swizzle_b32 v24, v26 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v26, v26, v24
  ds_swizzle_b32 v24, v26 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v26, v26, v24
  ds_swizzle_b32 v24, v26 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v26, v26, v24
  ds_swizzle_b32 v24, v26 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v26, v26, v24
  ds_swizzle_b32 v24, v26 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v26, v26, v24

  ; Lane 0 writes attn_out[col] = attn_col * scale
  v_mul_f32_e32    v26, s32, v26
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s62, vcc_lo
  global_store_b32 v3, v26, s[20:21]
  s_mov_b32 exec_lo, s62

  ; Optional K > 1 snapshot store: slot = T - 1 - t; if slot < K store s_shard
  s_cmp_gt_u32 s33, 1
  s_cbranch_scc0 .Lgdn_adv
  s_sub_u32    s64, s27, 1
  s_sub_u32    s64, s64, s63              ; slot = T - 1 - t
  s_cmp_lt_u32 s64, s33                   ; slot < K?
  s_cbranch_scc0 .Lgdn_adv
  ; slot_va = s_out_va + slot * (s_snap_hi:s_snap_lo) -> s[66:67]
  s_mul_i32    s66, s64, s35
  s_mul_hi_u32 s67, s64, s35
  s_mul_i32    s65, s64, s51
  s_add_u32    s67, s67, s65
  s_add_u32    s66, s22, s66
  s_addc_u32   s67, s23, s67
  s_cmp_eq_u32 s24, 128
  s_cbranch_scc1 .Lgdn_ks128
  s_cmp_eq_u32 s24, 64
  s_cbranch_scc1 .Lgdn_ks64
  s_cmp_eq_u32 s24, 32
  s_cbranch_scc1 .Lgdn_ks32
  v_cmp_gt_u32_e32 vcc_lo, 16, v1
  s_and_saveexec_b32 s62, vcc_lo
  global_store_b32 v21, v4, s[66:67]
  s_mov_b32 exec_lo, s62
  s_branch .Lgdn_adv
.Lgdn_ks128:
  global_store_b128 v21, v[4:7], s[66:67]
  s_branch .Lgdn_adv
.Lgdn_ks64:
  global_store_b64  v21, v[4:5], s[66:67]
  s_branch .Lgdn_adv
.Lgdn_ks32:
  global_store_b32  v21, v4, s[66:67]

.Lgdn_adv:
  ; Advance per-token pointers
  s_add_u32  s8,  s8,  s37
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, s40
  s_addc_u32 s11, s11, 0
  s_add_u32  s12, s12, s43
  s_addc_u32 s13, s13, 0
  s_add_u32  s14, s14, s46
  s_addc_u32 s15, s15, 0
  s_add_u32  s16, s16, s49
  s_addc_u32 s17, s17, 0
  s_add_u32  s20, s20, s59
  s_addc_u32 s21, s21, 0
  s_add_u32  s63, s63, 1
  s_branch .Lgdn_tloop

.Lgdn_tdone:
  ; If K > 1 or skip_state_write (flags bit 2, keep=true pass 2): skip final s_out store!
  s_bitcmp1_b32 s31, 2
  s_cbranch_scc1 .Lgdn_end
  s_cmp_gt_u32 s33, 1
  s_cbranch_scc1 .Lgdn_end
  s_cmp_eq_u32 s24, 128
  s_cbranch_scc1 .Lgdn_st128
  s_cmp_eq_u32 s24, 64
  s_cbranch_scc1 .Lgdn_st64
  s_cmp_eq_u32 s24, 32
  s_cbranch_scc1 .Lgdn_st32
  v_cmp_gt_u32_e32 vcc_lo, 16, v1
  s_and_saveexec_b32 s62, vcc_lo
  global_store_b32 v21, v4, s[22:23]
  s_mov_b32 exec_lo, s62
  s_branch .Lgdn_end
.Lgdn_st128:
  global_store_b128 v21, v[4:7], s[22:23]
  s_branch .Lgdn_end
.Lgdn_st64:
  global_store_b64  v21, v[4:5], s[22:23]
  s_branch .Lgdn_end
.Lgdn_st32:
  global_store_b32  v21, v4, s[22:23]

.Lgdn_end:
  s_endpgm
.end_kernel
)ASM";
    s += R"ASM(
.kernel moe_spec_mask_f32
  .workgroup_id x
  .vgprs 20
  .sgprs 36
  .lds 6144
  .kernarg_size 48
  .max_workgroup_size 512
  .arg by_value 0 48

  s_load_b128 s[4:7],   s[0:1], 0x0       ; src_va, dst_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; n_expert(E), n_tok(T), budget(B), n_protected(P)
  s_load_b128 s[12:15], s[0:1], 0x20      ; k_used(K), pad_n, nb01, nb1
  s_waitcnt lgkmcnt(0)

  s_lshr_b32  s16, s13, 1                 ; half_n = pad_n >> 1
  s_mov_b32   s26, 0xff800000             ; -inf
  s_min_u32   s28, s11, s9                ; P_eff = min(P, T)
  v_lshlrev_b32_e32 v3, 2, v0             ; tid * 4

  ; Pass-through if budget == 0 || budget >= E || T <= 1
  s_cmp_eq_u32 s10, 0
  s_cbranch_scc1 .Lmsm_copy_all
  s_cmp_ge_u32 s10, s8
  s_cbranch_scc1 .Lmsm_copy_all
  s_cmp_le_u32 s9, 1
  s_cbranch_scc1 .Lmsm_copy_all

  ; Zero sh_flag[0..511]
  v_mov_b32_e32 v2, 0
  ds_store_b32  v3, v2 offset:4096
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Phase 1: Protected tokens pt = 0 .. P_eff - 1
  s_mov_b32 s18, 0
.Lmsm_pt_loop:
  s_cmp_lt_u32 s18, s28
  s_cbranch_scc0 .Lmsm_p2

  s_mul_i32         s27, s18, s14         ; pt * nb01
  v_mov_b32_e32     v1,  s26              ; -inf
  v_mov_b32_e32     v2,  0x7fffffff       ; sentinel idx
  v_cmp_gt_u32_e32  vcc_lo, s8, v0        ; tid < E
  s_and_saveexec_b32 s17, vcc_lo
  s_cbranch_execz .Lmsm_pt_ld_done
  v_add_nc_u32_e32  v4, s27, v3
  global_load_b32   v1, v4, s[4:5]
  s_waitcnt vmcnt(0)
  v_mov_b32_e32     v2, v0
.Lmsm_pt_ld_done:
  s_mov_b32 exec_lo, s17
  ds_store_b32      v3, v1 offset:0
  ds_store_b32      v3, v2 offset:2048
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; DESC bitonic sort over [0..pad_n-1]
  s_mov_b32 s19, 2
.Lmsm_p1_klp:
  s_cmp_le_u32 s19, s13
  s_cbranch_scc0 .Lmsm_p1_mark
  s_lshr_b32 s20, s19, 1
.Lmsm_p1_jlp:
  s_cmp_gt_u32 s20, 0
  s_cbranch_scc0 .Lmsm_p1_knx
  v_cmp_gt_u32_e32 vcc_lo, s16, v0
  s_and_saveexec_b32 s17, vcc_lo
  s_cbranch_execz .Lmsm_p1_jbar
  s_sub_u32         s21, s20, 1
  v_and_b32_e32     v5,  s21, v0
  v_sub_nc_u32_e32  v6,  v0,  v5
  v_lshlrev_b32_e32 v6,  1,   v6
  v_or_b32_e32      v6,  v6,  v5
  v_add_nc_u32_e32  v7,  s20, v6
  v_lshlrev_b32_e32 v8,  2,   v6
  v_lshlrev_b32_e32 v9,  2,   v7
  ds_load_b32       v10, v8 offset:0
  ds_load_b32       v11, v9 offset:0
  ds_load_b32       v12, v8 offset:2048
  ds_load_b32       v13, v9 offset:2048
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32  vcc_lo, v11, v10
  s_mov_b32         s22, vcc_lo
  v_cmp_lt_u32_e32  vcc_lo, v13, v12
  s_and_b32         s22, s22, vcc_lo
  v_cmp_gt_f32_e32  vcc_lo, v11, v10
  s_or_b32          s22, s22, vcc_lo
  v_and_b32_e32     v14, s19, v6
  v_cmp_ne_u32_e32  vcc_lo, 0, v14
  s_mov_b32         s23, vcc_lo
  v_cmp_ne_u32_e32  vcc_lo, v12, v13
  s_mov_b32         s24, vcc_lo
  s_xor_b32         s22, s22, s23
  s_and_b32         s22, s22, s24
  s_and_saveexec_b32 s25, s22
  s_cbranch_execz .Lmsm_p1_nosw
  ds_store_b32      v8, v11 offset:0
  ds_store_b32      v9, v10 offset:0
  ds_store_b32      v8, v13 offset:2048
  ds_store_b32      v9, v12 offset:2048
  s_waitcnt lgkmcnt(0)
.Lmsm_p1_nosw:
  s_mov_b32 exec_lo, s25
.Lmsm_p1_jbar:
  s_mov_b32 exec_lo, s17
  s_barrier
  s_lshr_b32 s20, s20, 1
  s_branch .Lmsm_p1_jlp
.Lmsm_p1_knx:
  s_lshl_b32 s19, s19, 1
  s_branch .Lmsm_p1_klp

.Lmsm_p1_mark:
  s_min_u32         s29, s12, s8          ; min(K, E)
  v_cmp_gt_u32_e32  vcc_lo, s29, v0       ; tid < min(K, E)
  s_and_saveexec_b32 s17, vcc_lo
  s_cbranch_execz .Lmsm_p1_mk_done
  ds_load_b32       v2, v3 offset:2048
  s_waitcnt lgkmcnt(0)
  v_lshlrev_b32_e32 v4, 2, v2
  v_mov_b32_e32     v1, 1
  ds_store_b32      v4, v1 offset:4096
  s_waitcnt lgkmcnt(0)
.Lmsm_p1_mk_done:
  s_mov_b32 exec_lo, s17
  s_barrier
  s_add_u32 s18, s18, 1
  s_branch .Lmsm_pt_loop

  ; Phase 2: Aggregate score across all T tokens + 1e6f if protected
.Lmsm_p2:
  v_mov_b32_e32     v1, s26               ; -inf
  v_mov_b32_e32     v2, 0x7fffffff
  v_cmp_gt_u32_e32  vcc_lo, s8, v0        ; tid < E
  s_and_saveexec_b32 s17, vcc_lo
  s_cbranch_execz .Lmsm_p2_ld_done
  v_mov_b32_e32     v1, 0                 ; acc = 0.0f
  s_mov_b32         s29, 0
.Lmsm_p2_tlp:
  s_cmp_lt_u32 s29, s9
  s_cbranch_scc0 .Lmsm_p2_tfin
  s_mul_i32         s27, s29, s14
  v_add_nc_u32_e32  v4, s27, v3
  global_load_b32   v5, v4, s[4:5]
  s_waitcnt vmcnt(0)
  v_add_f32_e32     v1, v1, v5
  s_add_u32         s29, s29, 1
  s_branch .Lmsm_p2_tlp
.Lmsm_p2_tfin:
  ds_load_b32       v6, v3 offset:4096    ; prot[e]
  s_waitcnt lgkmcnt(0)
  v_cmp_ne_u32_e32  vcc_lo, 0, v6
  v_add_f32_e32     v5, 0x49742400, v1    ; acc + 1.0e6f
  v_cndmask_b32_e32 v1, v1, v5, vcc_lo
  v_mov_b32_e32     v2, v0
.Lmsm_p2_ld_done:
  s_mov_b32 exec_lo, s17
  v_mov_b32_e32     v5, 0
  ds_store_b32      v3, v1 offset:0
  ds_store_b32      v3, v2 offset:2048
  ds_store_b32      v3, v5 offset:4096    ; clear sh_flag -> sh_keep
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; DESC bitonic sort over [0..pad_n-1]
  s_mov_b32 s19, 2
.Lmsm_p2_klp:
  s_cmp_le_u32 s19, s13
  s_cbranch_scc0 .Lmsm_p2_mark
  s_lshr_b32 s20, s19, 1
.Lmsm_p2_jlp:
  s_cmp_gt_u32 s20, 0
  s_cbranch_scc0 .Lmsm_p2_knx
  v_cmp_gt_u32_e32 vcc_lo, s16, v0
  s_and_saveexec_b32 s17, vcc_lo
  s_cbranch_execz .Lmsm_p2_jbar
  s_sub_u32         s21, s20, 1
  v_and_b32_e32     v5,  s21, v0
  v_sub_nc_u32_e32  v6,  v0,  v5
  v_lshlrev_b32_e32 v6,  1,   v6
  v_or_b32_e32      v6,  v6,  v5
  v_add_nc_u32_e32  v7,  s20, v6
  v_lshlrev_b32_e32 v8,  2,   v6
  v_lshlrev_b32_e32 v9,  2,   v7
  ds_load_b32       v10, v8 offset:0
  ds_load_b32       v11, v9 offset:0
  ds_load_b32       v12, v8 offset:2048
  ds_load_b32       v13, v9 offset:2048
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32  vcc_lo, v11, v10
  s_mov_b32         s22, vcc_lo
  v_cmp_lt_u32_e32  vcc_lo, v13, v12
  s_and_b32         s22, s22, vcc_lo
  v_cmp_gt_f32_e32  vcc_lo, v11, v10
  s_or_b32          s22, s22, vcc_lo
  v_and_b32_e32     v14, s19, v6
  v_cmp_ne_u32_e32  vcc_lo, 0, v14
  s_mov_b32         s23, vcc_lo
  v_cmp_ne_u32_e32  vcc_lo, v12, v13
  s_mov_b32         s24, vcc_lo
  s_xor_b32         s22, s22, s23
  s_and_b32         s22, s22, s24
  s_and_saveexec_b32 s25, s22
  s_cbranch_execz .Lmsm_p2_nosw
  ds_store_b32      v8, v11 offset:0
  ds_store_b32      v9, v10 offset:0
  ds_store_b32      v8, v13 offset:2048
  ds_store_b32      v9, v12 offset:2048
  s_waitcnt lgkmcnt(0)
.Lmsm_p2_nosw:
  s_mov_b32 exec_lo, s25
.Lmsm_p2_jbar:
  s_mov_b32 exec_lo, s17
  s_barrier
  s_lshr_b32 s20, s20, 1
  s_branch .Lmsm_p2_jlp
.Lmsm_p2_knx:
  s_lshl_b32 s19, s19, 1
  s_branch .Lmsm_p2_klp

.Lmsm_p2_mark:
  v_cmp_gt_u32_e32  vcc_lo, s10, v0       ; tid < budget
  s_and_saveexec_b32 s17, vcc_lo
  s_cbranch_execz .Lmsm_p2_mk_done
  ds_load_b32       v2, v3 offset:2048
  s_waitcnt lgkmcnt(0)
  v_lshlrev_b32_e32 v4, 2, v2
  v_mov_b32_e32     v1, 1
  ds_store_b32      v4, v1 offset:4096
  s_waitcnt lgkmcnt(0)
.Lmsm_p2_mk_done:
  s_mov_b32 exec_lo, s17
  s_barrier

  ; Phase 3: Write dst[e, t] = keep[e] ? src[e, t] : -inf
  v_cmp_gt_u32_e32  vcc_lo, s8, v0
  s_and_saveexec_b32 s17, vcc_lo
  s_cbranch_execz .Lmsm_done
  ds_load_b32       v16, v3 offset:4096   ; keep[e]
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32     v6,  s26              ; -inf
  s_mov_b32         s29, 0
.Lmsm_p3_tlp:
  s_cmp_lt_u32 s29, s9
  s_cbranch_scc0 .Lmsm_done
  s_mul_i32         s27, s29, s14
  s_mul_i32         s30, s29, s15
  v_add_nc_u32_e32  v4,  s27, v3
  global_load_b32   v5,  v4,  s[4:5]
  s_waitcnt vmcnt(0)
  v_cmp_ne_u32_e32  vcc_lo, 0, v16
  v_cndmask_b32_e32 v5, v6, v5, vcc_lo
  v_add_nc_u32_e32  v4,  s30, v3
  global_store_b32  v4,  v5,  s[6:7]
  s_add_u32         s29, s29, 1
  s_branch .Lmsm_p3_tlp

.Lmsm_copy_all:
  v_cmp_gt_u32_e32  vcc_lo, s8, v0
  s_and_saveexec_b32 s17, vcc_lo
  s_cbranch_execz .Lmsm_done
  s_mov_b32         s29, 0
.Lmsm_cp_tlp:
  s_cmp_lt_u32 s29, s9
  s_cbranch_scc0 .Lmsm_done
  s_mul_i32         s27, s29, s14
  s_mul_i32         s30, s29, s15
  v_add_nc_u32_e32  v4,  s27, v3
  global_load_b32   v5,  v4,  s[4:5]
  s_waitcnt vmcnt(0)
  v_add_nc_u32_e32  v4,  s30, v3
  global_store_b32  v4,  v5,  s[6:7]
  s_add_u32         s29, s29, 1
  s_branch .Lmsm_cp_tlp

.Lmsm_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // topk_radix_f32: exact descending Top-K for arbitrary src_ne0 and k <= 1024
    //   Vectorized global_load_b128 (4 floats/lane = 1024 floats/iter) +
    //   early-exit fast collect whenever total(key >= new_prefix) <= 1024!
    //   grid = { nrows, 1, 1 }, wg = { 256, 1, 1 }, lds = 10256:
    //     +0     .. 1023  : sh_hist[256] (u32)
    //     +1024  .. 2047  : sh_scan[256] (u32)
    //     +2048  .. 6143  : sh_val[1024] (f32)
    //     +6144  .. 10239 : sh_idx[1024] (u32)
    //     +10240 .. 10255 : sh_meta[4]   (prefix, rem_k, gt_cnt, tot_ge)
    // =========================================================================
    {
        auto emit_f2key = [&](int v_f) -> std::string {
            char b[512];
            std::snprintf(b, sizeof(b),
                "  v_mov_b32_e32      v4, 0\n"
                "  v_cmp_eq_u32_e32   vcc_lo, 0x80000000, v%d\n"
                "  v_cndmask_b32_e32  v3, v%d, v4, vcc_lo\n"
                "  v_xor_b32_e32      v4, -1, v3\n"
                "  v_xor_b32_e32      v5, 0x80000000, v3\n"
                "  v_cmp_gt_i32_e32   vcc_lo, 0, v3\n"
                "  v_cndmask_b32_e32  v3, v5, v4, vcc_lo\n"
                "  v_and_b32_e32      v4, 0x7fffffff, v%d\n"
                "  v_mov_b32_e32      v5, 0\n"
                "  v_cmp_lt_u32_e32   vcc_lo, 0x7f800000, v4\n"
                "  v_cndmask_b32_e32  v3, v3, v5, vcc_lo\n",
                v_f, v_f, v_f);
            return b;
        };

        s += R"ASM(
.kernel topk_radix_f32
  .workgroup_id x
  .vgprs 28
  .sgprs 44
  .lds 10256
  .kernarg_size 40
  .max_workgroup_size 256
  .arg by_value 0 40

  s_load_b128 s[4:7],   s[0:1], 0x0       ; src, dst
  s_load_b128 s[8:11],  s[0:1], 0x10      ; src_ne0, dst_ne0, pad_k, nb01
  s_load_b64  s[12:13], s[0:1], 0x20      ; nb1, desc
  s_waitcnt lgkmcnt(0)

  ; src_row = src + wg_x * nb01
  s_mul_i32    s14, s2, s11
  s_mul_hi_u32 s15, s2, s11
  s_add_u32    s4,  s4, s14
  s_addc_u32   s5,  s5, s15

  ; dst_row = dst + wg_x * nb1
  s_mul_i32    s14, s2, s12
  s_mul_hi_u32 s15, s2, s12
  s_add_u32    s6,  s6, s14
  s_addc_u32   s7,  s7, s15

  ; s28 = src_ne0 & ~3 (aligned multiple of 4 for global_load_b128)
  s_and_b32    s28, s8, -4

  ; Constants in VGPRs:
  ;   v15 = 1
  ;   v16 = 255 - tid (bin index in descending scan)
  ;   v17 = (255 - tid) * 4
  ;   v18 = tid * 4
  ;   v19 = tid * 4 (element base for b128 loops)
  v_mov_b32_e32     v15, 1
  v_sub_nc_u32_e32  v16, 255, v0
  v_lshlrev_b32_e32 v17, 2, v16
  v_lshlrev_b32_e32 v18, 2, v0
  v_lshlrev_b32_e32 v19, 2, v0

  ; Up to 4 radix passes (shift = 24, 16, 8, 0) with early exit when tot_ge <= 1024!
  ; s14 = prefix, s15 = rem_k, s16 = shift, s17 = prefix_mask
  s_mov_b32 s14, 0
  s_mov_b32 s15, s9                       ; rem_k = dst_ne0
  s_mov_b32 s16, 24                       ; shift
  s_mov_b32 s17, 0                        ; mask

.Ltkr_pass:
  s_cmp_lt_u32 s16, 25
  s_cbranch_scc0 .Ltkr_collect

  ; Clear sh_hist[tid] = 0
  v_mov_b32_e32 v1, 0
  ds_store_b32  v18, v1 offset:0
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Vectorized b128 histogram over [0 .. s28) (1024 floats per iteration!)
  v_mov_b32_e32 v1, v19                   ; i = tid * 4
.Ltkr_hloop4:
  v_cmp_gt_u32_e32   vcc_lo, s28, v1
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Ltkr_h4dn
  v_lshlrev_b32_e32  v2, 2, v1
  global_load_b128   v[20:23], v2, s[4:5]
  s_waitcnt vmcnt(0)
)ASM";
        for (int e = 0; e < 4; ++e) {
            s += emit_f2key(20 + e);
            char hb[512];
            std::snprintf(hb, sizeof(hb),
                "  v_and_b32_e32      v4, s17, v3\n"
                "  v_cmp_eq_u32_e32   vcc_lo, s14, v4\n"
                "  s_and_saveexec_b32 s19, vcc_lo\n"
                "  s_cbranch_execz .Ltkr_h4sk_%d\n"
                "  v_lshrrev_b32_e32  v5, s16, v3\n"
                "  v_and_b32_e32      v5, 255, v5\n"
                "  v_lshlrev_b32_e32  v5, 2, v5\n"
                "  ds_add_u32         v5, v15 offset:0\n"
                ".Ltkr_h4sk_%d:\n"
                "  s_mov_b32 exec_lo, s19\n", e, e);
            s += hb;
        }
        s += R"ASM(
  s_mov_b32 exec_lo, s18
  v_add_nc_u32_e32   v1, 1024, v1
  s_branch .Ltkr_hloop4
.Ltkr_h4dn:
  s_mov_b32 exec_lo, s18

  ; Scalar tail for last 0..3 elements [s28 .. src_ne0)
  v_add_nc_u32_e32   v1, s28, v0
  v_cmp_gt_u32_e32   vcc_lo, s8, v1
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Ltkr_htdn
  v_lshlrev_b32_e32  v2, 2, v1
  global_load_b32    v2, v2, s[4:5]
  s_waitcnt vmcnt(0)
)ASM";
        s += emit_f2key(2);
        s += R"ASM(
  v_and_b32_e32      v4, s17, v3
  v_cmp_eq_u32_e32   vcc_lo, s14, v4
  s_and_saveexec_b32 s19, vcc_lo
  s_cbranch_execz .Ltkr_htsk
  v_lshrrev_b32_e32  v5, s16, v3
  v_and_b32_e32      v5, 255, v5
  v_lshlrev_b32_e32  v5, 2, v5
  ds_add_u32         v5, v15 offset:0
.Ltkr_htsk:
  s_mov_b32 exec_lo, s19
.Ltkr_htdn:
  s_mov_b32 exec_lo, s18
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Descending inclusive prefix sum over sh_hist[255..0] in sh_scan[0..255]
  ds_load_b32  v2, v17 offset:0           ; my_cnt = sh_hist[255 - tid]
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v14, v2                   ; save my_cnt
  ds_store_b32  v18, v2 offset:1024
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_mov_b32 s20, 1                        ; d = 1,2,4,8,16,32,64,128
.Ltkr_scan:
  s_cmp_lt_u32 s20, 256
  s_cbranch_scc0 .Ltkr_scan_dn
  v_cmp_le_u32_e32   vcc_lo, s20, v0      ; d <= tid
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Ltkr_sc_sk
  v_mov_b32_e32      v3, s20
  v_sub_nc_u32_e32   v3, v0, v3
  v_lshlrev_b32_e32  v3, 2, v3
  ds_load_b32        v4, v3 offset:1024
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32   v2, v2, v4
.Ltkr_sc_sk:
  s_mov_b32 exec_lo, s18
  s_barrier
  ds_store_b32 v18, v2 offset:1024
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_lshl_b32 s20, s20, 1
  s_branch .Ltkr_scan
.Ltkr_scan_dn:

  ; exc = inc - my_cnt; winning bin has exc < rem_k && inc >= rem_k
  ; Also record tot_ge = (dst_ne0 - rem_k) + inc in sh_meta[3] for early-exit!
  s_sub_u32          s29, s9, s15         ; gt_so_far = dst_ne0 - rem_k
  v_sub_nc_u32_e32   v3, v2, v14          ; exc
  v_cmp_gt_u32_e32   vcc_lo, s15, v3      ; rem_k > exc (exc < rem_k)
  s_mov_b32          s18, vcc_lo
  v_cmp_le_u32_e32   vcc_lo, s15, v2      ; rem_k <= inc (inc >= rem_k)
  s_and_b32          s18, s18, vcc_lo
  s_and_saveexec_b32 s19, s18
  s_cbranch_execz .Ltkr_win_dn
  v_lshlrev_b32_e32  v4, s16, v16         ; b << shift
  v_or_b32_e32       v4, s14, v4          ; new_prefix
  v_sub_nc_u32_e32   v5, s15, v3          ; new_rem_k = rem_k - exc
  v_add_nc_u32_e32   v7, s29, v2          ; tot_ge = gt_so_far + inc
  v_mov_b32_e32      v6, 0
  ds_store_b32       v6, v4 offset:10240
  ds_store_b32       v6, v5 offset:10244
  ds_store_b32       v6, v7 offset:10252
.Ltkr_win_dn:
  s_mov_b32 exec_lo, s19
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_mov_b32_e32 v6, 0
  ds_load_b32   v4, v6 offset:10240
  ds_load_b32   v5, v6 offset:10244
  ds_load_b32   v7, v6 offset:10252
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s14, v4             ; prefix
  v_readfirstlane_b32 s15, v5             ; rem_k
  v_readfirstlane_b32 s29, v7             ; tot_ge

  ; Early exit! If tot_ge <= 1024 and prefix > 0 (no NaNs in >= prefix), collect all
  ; tot_ge elements in ONE vectorized b128 pass and bitonic-sort directly!
  s_cmp_le_u32 s29, 1024
  s_cbranch_scc0 .Ltkr_pass_next
  s_cmp_gt_u32 s14, 0
  s_cbranch_scc1 .Ltkr_fast_collect

.Ltkr_pass_next:
  s_mov_b32  s21, 0xff
  s_lshl_b32 s21, s21, s16
  s_or_b32   s17, s17, s21                ; mask |= (0xff << shift)
  s_sub_u32  s16, s16, 8
  s_branch .Ltkr_pass

.Ltkr_fast_collect:
  ; Grow pad_k (s10) to next_pow2(tot_ge) (guaranteed <= 1024)
.Ltkr_fc_pow:
  s_cmp_lt_u32 s10, s29
  s_cbranch_scc0 .Ltkr_fc_init
  s_lshl_b32 s10, s10, 1
  s_branch .Ltkr_fc_pow
.Ltkr_fc_init:
  v_mov_b32_e32 v2, 0xff800000
  v_mov_b32_e32 v3, 0x7fffffff
  v_mov_b32_e32 v1, v0
.Ltkr_fc_ilp:
  v_cmp_gt_u32_e32   vcc_lo, 1024, v1
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Ltkr_fc_idn
  v_lshlrev_b32_e32  v4, 2, v1
  ds_store_b32       v4, v2 offset:2048
  ds_store_b32       v4, v3 offset:6144
  s_mov_b32 exec_lo, s18
  v_add_nc_u32_e32   v1, 256, v1
  s_branch .Ltkr_fc_ilp
.Ltkr_fc_idn:
  s_mov_b32 exec_lo, s18
  v_cmp_eq_u32_e32   vcc_lo, 0, v0
  s_and_saveexec_b32 s18, vcc_lo
  v_mov_b32_e32      v4, 0
  ds_store_b32       v4, v4 offset:10248
  s_mov_b32 exec_lo, s18
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Vectorized b128 collect of all elements with key >= s14 (exact count = tot_ge <= 1024!)
  v_mov_b32_e32 v1, v19
.Ltkr_fclp4:
  v_cmp_gt_u32_e32   vcc_lo, s28, v1
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Ltkr_fc4dn
  v_lshlrev_b32_e32  v2, 2, v1
  global_load_b128   v[20:23], v2, s[4:5]
  s_waitcnt vmcnt(0)
)ASM";
        for (int e = 0; e < 4; ++e) {
            s += emit_f2key(20 + e);
            char cb[1024];
            std::snprintf(cb, sizeof(cb),
                "  v_cmp_le_u32_e32   vcc_lo, s14, v3\n"
                "  s_and_saveexec_b32 s19, vcc_lo\n"
                "  s_cbranch_execz .Ltkr_fc4sk_%d\n"
                "  v_mov_b32_e32      v6, 0\n"
                "  ds_add_rtn_u32     v7, v6, v15 offset:10248\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_cmp_gt_u32_e32   vcc_lo, 1024, v7\n"
                "  s_and_saveexec_b32 s20, vcc_lo\n"
                "  s_cbranch_execz .Ltkr_fc4st_%d\n"
                "  v_lshlrev_b32_e32  v7, 2, v7\n"
                "  v_add_nc_u32_e32   v24, %d, v1\n"
                "  ds_store_b32       v7, v%d offset:2048\n"
                "  ds_store_b32       v7, v24 offset:6144\n"
                ".Ltkr_fc4st_%d:\n"
                "  s_mov_b32 exec_lo, s20\n"
                ".Ltkr_fc4sk_%d:\n"
                "  s_mov_b32 exec_lo, s19\n", e, e, e, 20 + e, e, e);
            s += cb;
        }
        s += R"ASM(
  s_mov_b32 exec_lo, s18
  v_add_nc_u32_e32   v1, 1024, v1
  s_branch .Ltkr_fclp4
.Ltkr_fc4dn:
  s_mov_b32 exec_lo, s18

  ; Scalar tail [s28 .. src_ne0)
  v_add_nc_u32_e32   v1, s28, v0
  v_cmp_gt_u32_e32   vcc_lo, s8, v1
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Ltkr_fctdn
  v_lshlrev_b32_e32  v2, 2, v1
  global_load_b32    v2, v2, s[4:5]
  s_waitcnt vmcnt(0)
)ASM";
        s += emit_f2key(2);
        s += R"ASM(
  v_cmp_le_u32_e32   vcc_lo, s14, v3
  s_and_saveexec_b32 s19, vcc_lo
  s_cbranch_execz .Ltkr_fctsk
  v_mov_b32_e32      v6, 0
  ds_add_rtn_u32     v7, v6, v15 offset:10248
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_u32_e32   vcc_lo, 1024, v7
  s_and_saveexec_b32 s20, vcc_lo
  s_cbranch_execz .Ltkr_fctst
  v_lshlrev_b32_e32  v7, 2, v7
  ds_store_b32       v7, v2 offset:2048
  ds_store_b32       v7, v1 offset:6144
.Ltkr_fctst:
  s_mov_b32 exec_lo, s20
.Ltkr_fctsk:
  s_mov_b32 exec_lo, s19
.Ltkr_fctdn:
  s_mov_b32 exec_lo, s18
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_branch .Ltkr_sort

.Ltkr_collect:
  ; Fallback exact path for massive ties (> 1024 elements in winning bucket)
  v_mov_b32_e32 v2, 0xff800000
  v_mov_b32_e32 v3, 0x7fffffff
  v_mov_b32_e32 v1, v0
.Ltkr_init:
  v_cmp_gt_u32_e32   vcc_lo, 1024, v1
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Ltkr_init_dn
  v_lshlrev_b32_e32  v4, 2, v1
  ds_store_b32       v4, v2 offset:2048
  ds_store_b32       v4, v3 offset:6144
  s_mov_b32 exec_lo, s18
  v_add_nc_u32_e32   v1, 256, v1
  s_branch .Ltkr_init
.Ltkr_init_dn:
  s_mov_b32 exec_lo, s18
  v_cmp_eq_u32_e32   vcc_lo, 0, v0
  s_and_saveexec_b32 s18, vcc_lo
  v_mov_b32_e32      v4, 0
  ds_store_b32       v4, v4 offset:10248  ; gt_cnt = 0
  s_mov_b32 exec_lo, s18
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Pass 5a: collect all strictly-greater elements (key > thresh), guaranteed < dst_ne0
  v_mov_b32_e32 v1, v0
.Ltkr_gtlp:
  v_cmp_gt_u32_e32   vcc_lo, s8, v1
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Ltkr_gtdn
  v_lshlrev_b32_e32  v2, 2, v1
  global_load_b32    v2, v2, s[4:5]
  s_waitcnt vmcnt(0)
)ASM";
        s += emit_f2key(2);
        s += R"ASM(
  v_cmp_lt_u32_e32   vcc_lo, s14, v3      ; thresh < key
  s_and_saveexec_b32 s19, vcc_lo
  s_cbranch_execz .Ltkr_gtsk
  v_mov_b32_e32      v6, 0
  ds_add_rtn_u32     v7, v6, v15 offset:10248
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_u32_e32   vcc_lo, s9, v7       ; pos < dst_ne0
  s_and_saveexec_b32 s20, vcc_lo
  s_cbranch_execz .Ltkr_gtst_dn
  v_lshlrev_b32_e32  v7, 2, v7
  ds_store_b32       v7, v2 offset:2048
  ds_store_b32       v7, v1 offset:6144
.Ltkr_gtst_dn:
  s_mov_b32 exec_lo, s20
.Ltkr_gtsk:
  s_mov_b32 exec_lo, s19
  s_mov_b32 exec_lo, s18
  v_add_nc_u32_e32   v1, 256, v1
  s_branch .Ltkr_gtlp
.Ltkr_gtdn:
  s_mov_b32 exec_lo, s18
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Read gt_cnt -> s22, need_eq = dst_ne0 - gt_cnt -> s23
  v_mov_b32_e32 v6, 0
  ds_load_b32   v7, v6 offset:10248
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s22, v7             ; gt_cnt
  s_sub_u32           s23, s9, s22        ; need_eq

  ; Pass 5b: scan in ascending 256-chunks and take first need_eq lowest-index ties (key == thresh)
  s_mov_b32 s24, 0                        ; eq_taken = 0
  s_mov_b32 s25, 0                        ; base = 0
.Ltkr_eqlp:
  s_cmp_lt_u32 s24, s23
  s_cbranch_scc0 .Ltkr_sort
  s_cmp_lt_u32 s25, s8
  s_cbranch_scc0 .Ltkr_sort

  v_add_nc_u32_e32   v1, s25, v0          ; i = base + tid
  v_mov_b32_e32      v2, 0xff800000       ; f
  v_mov_b32_e32      v6, 0                ; is_eq = 0
  v_cmp_gt_u32_e32   vcc_lo, s8, v1
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Ltkr_eqld_dn
  v_lshlrev_b32_e32  v3, 2, v1
  global_load_b32    v2, v3, s[4:5]
  s_waitcnt vmcnt(0)
)ASM";
        s += emit_f2key(2);
        s += R"ASM(
  v_cmp_eq_u32_e32   vcc_lo, s14, v3      ; key == thresh
  v_cndmask_b32_e32  v6, v6, v15, vcc_lo
.Ltkr_eqld_dn:
  s_mov_b32 exec_lo, s18

  ; Inclusive prefix sum of is_eq in sh_scan[0..255]
  v_mov_b32_e32 v7, v6
  ds_store_b32  v18, v7 offset:1024
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_mov_b32 s20, 1
.Ltkr_eqsc:
  s_cmp_lt_u32 s20, 256
  s_cbranch_scc0 .Ltkr_eqsc_dn
  v_cmp_le_u32_e32   vcc_lo, s20, v0
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Ltkr_eqsc_sk
  v_mov_b32_e32      v3, s20
  v_sub_nc_u32_e32   v3, v0, v3
  v_lshlrev_b32_e32  v3, 2, v3
  ds_load_b32        v4, v3 offset:1024
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32   v7, v7, v4
.Ltkr_eqsc_sk:
  s_mov_b32 exec_lo, s18
  s_barrier
  ds_store_b32 v18, v7 offset:1024
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_lshl_b32 s20, s20, 1
  s_branch .Ltkr_eqsc
.Ltkr_eqsc_dn:

  ; chunk_total = sh_scan[255] -> s26
  v_mov_b32_e32 v8, 0
  ds_load_b32   v9, v8 offset:2044        ; 1024 + 255*4
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s26, v9

  ; If is_eq != 0: global_eq_rank = eq_taken + (inc - 1); if < need_eq, write to pos = gt_cnt + rank
  v_cmp_ne_u32_e32   vcc_lo, 0, v6
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Ltkr_eqst_dn
  v_sub_nc_u32_e32   v8, v7, v6           ; exc
  v_add_nc_u32_e32   v8, s24, v8          ; global_eq_rank
  v_cmp_gt_u32_e32   vcc_lo, s23, v8      ; global_eq_rank < need_eq
  s_and_saveexec_b32 s19, vcc_lo
  s_cbranch_execz .Ltkr_eqst_sk
  v_add_nc_u32_e32   v8, s22, v8          ; pos = gt_cnt + rank
  v_lshlrev_b32_e32  v8, 2, v8
  ds_store_b32       v8, v2 offset:2048
  ds_store_b32       v8, v1 offset:6144
.Ltkr_eqst_sk:
  s_mov_b32 exec_lo, s19
.Ltkr_eqst_dn:
  s_mov_b32 exec_lo, s18
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_add_u32 s24, s24, s26
  s_add_u32 s25, s25, 256
  s_branch .Ltkr_eqlp

.Ltkr_sort:
)ASM";
    }
    s += R"ASM(  ; Pass 6: Descending bitonic sort of sh_val[0..pad_k-1] / sh_idx[0..pad_k-1] (pad_k <= 1024)
  ; with exact lower-index tie-breaking (identical to argsort_f32 DESC).
  s_lshr_b32 s18, s10, 1                  ; half_k = pad_k >> 1 (<= 512)
  s_mov_b32  s19, 2                       ; k = 2..pad_k
.Ltkr_kloop:
  s_cmp_le_u32 s19, s10
  s_cbranch_scc0 .Ltkr_store
  s_lshr_b32 s20, s19, 1                  ; j = k >> 1
.Ltkr_jloop:
  s_cmp_gt_u32 s20, 0
  s_cbranch_scc0 .Ltkr_knext

  v_mov_b32_e32 v4, v0                    ; p = tid, tid+256 (< half_k)
.Ltkr_ploop:
  v_cmp_gt_u32_e32   vcc_lo, s18, v4      ; p < half_k
  s_and_saveexec_b32 s17, vcc_lo
  s_cbranch_execz .Ltkr_pdn

  s_sub_u32         s21, s20, 1           ; j - 1
  v_and_b32_e32     v5,  s21, v4          ; off
  v_sub_nc_u32_e32  v6,  v4,  v5          ; p - off
  v_lshlrev_b32_e32 v6,  1,   v6
  v_or_b32_e32      v6,  v6,  v5          ; i
  v_add_nc_u32_e32  v7,  s20, v6          ; ixj = i + j

  v_lshlrev_b32_e32 v8,  2, v6
  v_lshlrev_b32_e32 v9,  2, v7
  ds_load_b32       v10, v8 offset:2048   ; va
  ds_load_b32       v11, v9 offset:2048   ; vb
  ds_load_b32       v12, v8 offset:6144   ; ia
  ds_load_b32       v13, v9 offset:6144   ; ib
  s_waitcnt lgkmcnt(0)

  ; DESC primary: vb > va || (vb == va && ib < ia)
  v_cmp_eq_f32_e32  vcc_lo, v11, v10
  s_mov_b32         s22, vcc_lo
  v_cmp_lt_u32_e32  vcc_lo, v13, v12
  s_and_b32         s22, s22, vcc_lo
  v_cmp_gt_f32_e32  vcc_lo, v11, v10
  s_or_b32          s22, s22, vcc_lo

  v_and_b32_e32     v14, s19, v6
  v_cmp_ne_u32_e32  vcc_lo, 0, v14
  s_mov_b32         s23, vcc_lo

  v_cmp_ne_u32_e32  vcc_lo, v12, v13
  s_mov_b32         s24, vcc_lo

  s_xor_b32         s22, s22, s23
  s_and_b32         s22, s22, s24
  s_and_saveexec_b32 s25, s22
  s_cbranch_execz .Ltkr_noswap
  ds_store_b32      v8, v11 offset:2048
  ds_store_b32      v9, v10 offset:2048
  ds_store_b32      v8, v13 offset:6144
  ds_store_b32      v9, v12 offset:6144
  s_waitcnt lgkmcnt(0)
.Ltkr_noswap:
  s_mov_b32 exec_lo, s25
  s_mov_b32 exec_lo, s17
  v_add_nc_u32_e32  v4, 256, v4
  s_branch .Ltkr_ploop
.Ltkr_pdn:
  s_mov_b32 exec_lo, s17
  s_barrier
  s_lshr_b32 s20, s20, 1
  s_branch .Ltkr_jloop
.Ltkr_knext:
  s_lshl_b32 s19, s19, 1
  s_branch .Ltkr_kloop

.Ltkr_store:
  v_mov_b32_e32 v1, v0
.Ltkr_stlp:
  v_cmp_gt_u32_e32   vcc_lo, s9, v1
  s_and_saveexec_b32 s17, vcc_lo
  s_cbranch_execz .Ltkr_done
  v_lshlrev_b32_e32  v3, 2, v1
  ds_load_b32        v2, v3 offset:6144
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32      v15, -1
  v_cmp_gt_u32_e32   vcc_lo, s8, v1
  v_cndmask_b32_e32  v2, v15, v2, vcc_lo
  global_store_b32   v3, v2, s[6:7]
  s_mov_b32 exec_lo, s17
  v_add_nc_u32_e32   v1, 256, v1
  s_branch .Ltkr_stlp
.Ltkr_done:
  s_mov_b32 exec_lo, s17
  s_endpgm
.end_kernel
)ASM";

    s += R"ASM(
.kernel topk_radix_unsorted_f32
  .workgroup_id x
  .vgprs 20
  .sgprs 40
  .lds 2064
  .kernarg_size 40
  .max_workgroup_size 256
  .arg by_value 0 40

  s_load_b128 s[4:7],   s[0:1], 0x0       ; src, dst
  s_load_b128 s[8:11],  s[0:1], 0x10      ; src_ne0, dst_ne0, pad_k, nb01
  s_load_b64  s[12:13], s[0:1], 0x20      ; nb1, desc
  s_waitcnt lgkmcnt(0)

  ; src_row = src + wg_x * nb01
  s_mul_i32    s14, s2, s11
  s_mul_hi_u32 s15, s2, s11
  s_add_u32    s4,  s4, s14
  s_addc_u32   s5,  s5, s15

  ; dst_row = dst + wg_x * nb1
  s_mul_i32    s14, s2, s12
  s_mul_hi_u32 s15, s2, s12
  s_add_u32    s6,  s6, s14
  s_addc_u32   s7,  s7, s15

  ; k_eff = min(dst_ne0, src_ne0) -> s27
  s_min_u32 s27, s9, s8

  ; If k_eff == src_ne0 (take all elements + pad remaining with -1)
  s_cmp_lt_u32 s27, s8
  s_cbranch_scc1 .Ltku_radix
  v_mov_b32_e32 v1, v0
  v_mov_b32_e32 v15, -1
.Ltku_all:
  v_cmp_gt_u32_e32   vcc_lo, s9, v1
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Ltku_all_dn
  v_cmp_gt_u32_e32   vcc_lo, s8, v1
  v_cndmask_b32_e32  v2, v15, v1, vcc_lo
  v_lshlrev_b32_e32  v3, 2, v1
  global_store_b32   v3, v2, s[6:7]
  s_mov_b32 exec_lo, s18
  v_add_nc_u32_e32   v1, 256, v1
  s_branch .Ltku_all
.Ltku_all_dn:
  s_mov_b32 exec_lo, s18
  s_endpgm

.Ltku_radix:
  v_mov_b32_e32     v15, 1
  v_sub_nc_u32_e32  v16, 255, v0          ; 255 - tid
  v_lshlrev_b32_e32 v17, 2, v16           ; (255 - tid) * 4
  v_lshlrev_b32_e32 v18, 2, v0            ; tid * 4

  s_mov_b32 s14, 0                        ; prefix
  s_mov_b32 s15, s27                      ; rem_k = k_eff
  s_mov_b32 s16, 24                       ; shift
  s_mov_b32 s17, 0                        ; mask

.Ltku_pass:
  s_cmp_lt_u32 s16, 25
  s_cbranch_scc0 .Ltku_collect

  v_mov_b32_e32 v1, 0
  ds_store_b32  v18, v1 offset:0
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_mov_b32_e32 v1, v0
.Ltku_hloop:
  v_cmp_gt_u32_e32   vcc_lo, s8, v1
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Ltku_hdn
  v_lshlrev_b32_e32  v2, 2, v1
  global_load_b32    v2, v2, s[4:5]
  s_waitcnt vmcnt(0)

  v_mov_b32_e32      v4, 0
  v_cmp_eq_u32_e32   vcc_lo, 0x80000000, v2
  v_cndmask_b32_e32  v3, v2, v4, vcc_lo
  v_xor_b32_e32      v4, -1, v3
  v_xor_b32_e32      v5, 0x80000000, v3
  v_cmp_gt_i32_e32   vcc_lo, 0, v3
  v_cndmask_b32_e32  v3, v5, v4, vcc_lo
  v_and_b32_e32      v4, 0x7fffffff, v2
  v_mov_b32_e32      v5, 0
  v_cmp_lt_u32_e32   vcc_lo, 0x7f800000, v4
  v_cndmask_b32_e32  v3, v3, v5, vcc_lo

  v_and_b32_e32      v4, s17, v3
  v_cmp_eq_u32_e32   vcc_lo, s14, v4
  s_and_saveexec_b32 s19, vcc_lo
  s_cbranch_execz .Ltku_hskip
  v_lshrrev_b32_e32  v5, s16, v3
  v_and_b32_e32      v5, 255, v5
  v_lshlrev_b32_e32  v5, 2, v5
  ds_add_u32         v5, v15 offset:0
.Ltku_hskip:
  s_mov_b32 exec_lo, s19
  s_mov_b32 exec_lo, s18
  v_add_nc_u32_e32   v1, 256, v1
  s_branch .Ltku_hloop
.Ltku_hdn:
  s_mov_b32 exec_lo, s18
  s_waitcnt lgkmcnt(0)
  s_barrier

  ds_load_b32  v2, v17 offset:0
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v14, v2
  ds_store_b32  v18, v2 offset:1024
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_mov_b32 s20, 1
.Ltku_scan:
  s_cmp_lt_u32 s20, 256
  s_cbranch_scc0 .Ltku_scan_dn
  v_cmp_le_u32_e32   vcc_lo, s20, v0
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Ltku_sc_sk
  v_mov_b32_e32      v3, s20
  v_sub_nc_u32_e32   v3, v0, v3
  v_lshlrev_b32_e32  v3, 2, v3
  ds_load_b32        v4, v3 offset:1024
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32   v2, v2, v4
.Ltku_sc_sk:
  s_mov_b32 exec_lo, s18
  s_barrier
  ds_store_b32 v18, v2 offset:1024
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_lshl_b32 s20, s20, 1
  s_branch .Ltku_scan
.Ltku_scan_dn:

  v_sub_nc_u32_e32   v3, v2, v14          ; exc
  v_cmp_gt_u32_e32   vcc_lo, s15, v3
  s_mov_b32          s18, vcc_lo
  v_cmp_le_u32_e32   vcc_lo, s15, v2
  s_and_b32          s18, s18, vcc_lo
  s_and_saveexec_b32 s19, s18
  s_cbranch_execz .Ltku_win_dn
  v_lshlrev_b32_e32  v4, s16, v16
  v_or_b32_e32       v4, s14, v4
  v_sub_nc_u32_e32   v5, s15, v3
  v_mov_b32_e32      v6, 0
  ds_store_b32       v6, v4 offset:2048
  ds_store_b32       v6, v5 offset:2052
.Ltku_win_dn:
  s_mov_b32 exec_lo, s19
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_mov_b32_e32 v6, 0
  ds_load_b32   v4, v6 offset:2048
  ds_load_b32   v5, v6 offset:2052
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s14, v4
  v_readfirstlane_b32 s15, v5

  s_mov_b32  s21, 0xff
  s_lshl_b32 s21, s21, s16
  s_or_b32   s17, s17, s21
  s_sub_u32  s16, s16, 8
  s_branch .Ltku_pass

.Ltku_collect:
  v_cmp_eq_u32_e32   vcc_lo, 0, v0
  s_and_saveexec_b32 s18, vcc_lo
  v_mov_b32_e32      v4, 0
  ds_store_b32       v4, v4 offset:2056   ; gt_cnt = 0
  s_mov_b32 exec_lo, s18
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Pass 5a: write all strictly-greater indices (key > thresh) directly to dst_row
  v_mov_b32_e32 v1, v0
.Ltku_gtlp:
  v_cmp_gt_u32_e32   vcc_lo, s8, v1
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Ltku_gtdn
  v_lshlrev_b32_e32  v2, 2, v1
  global_load_b32    v2, v2, s[4:5]
  s_waitcnt vmcnt(0)

  v_mov_b32_e32      v4, 0
  v_cmp_eq_u32_e32   vcc_lo, 0x80000000, v2
  v_cndmask_b32_e32  v3, v2, v4, vcc_lo
  v_xor_b32_e32      v4, -1, v3
  v_xor_b32_e32      v5, 0x80000000, v3
  v_cmp_gt_i32_e32   vcc_lo, 0, v3
  v_cndmask_b32_e32  v3, v5, v4, vcc_lo
  v_and_b32_e32      v4, 0x7fffffff, v2
  v_mov_b32_e32      v5, 0
  v_cmp_lt_u32_e32   vcc_lo, 0x7f800000, v4
  v_cndmask_b32_e32  v3, v3, v5, vcc_lo

  v_cmp_lt_u32_e32   vcc_lo, s14, v3      ; thresh < key
  s_and_saveexec_b32 s19, vcc_lo
  s_cbranch_execz .Ltku_gtsk
  v_mov_b32_e32      v6, 0
  ds_add_rtn_u32     v7, v6, v15 offset:2056
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_u32_e32   vcc_lo, s27, v7      ; pos < k_eff
  s_and_saveexec_b32 s20, vcc_lo
  s_cbranch_execz .Ltku_gtst_dn
  v_lshlrev_b32_e32  v7, 2, v7
  global_store_b32   v7, v1, s[6:7]
.Ltku_gtst_dn:
  s_mov_b32 exec_lo, s20
.Ltku_gtsk:
  s_mov_b32 exec_lo, s19
  s_mov_b32 exec_lo, s18
  v_add_nc_u32_e32   v1, 256, v1
  s_branch .Ltku_gtlp
.Ltku_gtdn:
  s_mov_b32 exec_lo, s18
  s_waitcnt vmcnt(0)
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_mov_b32_e32 v6, 0
  ds_load_b32   v7, v6 offset:2056
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s22, v7             ; gt_cnt
  s_sub_u32           s23, s27, s22       ; need_eq = k_eff - gt_cnt

  ; Pass 5b: scan ascending 256-chunks and write first need_eq lowest-index ties directly to dst_row
  s_mov_b32 s24, 0                        ; eq_taken = 0
  s_mov_b32 s25, 0                        ; base = 0
.Ltku_eqlp:
  s_cmp_lt_u32 s24, s23
  s_cbranch_scc0 .Ltku_pad
  s_cmp_lt_u32 s25, s8
  s_cbranch_scc0 .Ltku_pad

  v_add_nc_u32_e32   v1, s25, v0
  v_mov_b32_e32      v6, 0                ; is_eq = 0
  v_cmp_gt_u32_e32   vcc_lo, s8, v1
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Ltku_eqld_dn
  v_lshlrev_b32_e32  v3, 2, v1
  global_load_b32    v2, v3, s[4:5]
  s_waitcnt vmcnt(0)

  v_mov_b32_e32      v4, 0
  v_cmp_eq_u32_e32   vcc_lo, 0x80000000, v2
  v_cndmask_b32_e32  v3, v2, v4, vcc_lo
  v_xor_b32_e32      v4, -1, v3
  v_xor_b32_e32      v5, 0x80000000, v3
  v_cmp_gt_i32_e32   vcc_lo, 0, v3
  v_cndmask_b32_e32  v3, v5, v4, vcc_lo
  v_and_b32_e32      v4, 0x7fffffff, v2
  v_mov_b32_e32      v5, 0
  v_cmp_lt_u32_e32   vcc_lo, 0x7f800000, v4
  v_cndmask_b32_e32  v3, v3, v5, vcc_lo

  v_cmp_eq_u32_e32   vcc_lo, s14, v3
  v_cndmask_b32_e32  v6, v6, v15, vcc_lo
.Ltku_eqld_dn:
  s_mov_b32 exec_lo, s18

  v_mov_b32_e32 v7, v6
  ds_store_b32  v18, v7 offset:1024
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_mov_b32 s20, 1
.Ltku_eqsc:
  s_cmp_lt_u32 s20, 256
  s_cbranch_scc0 .Ltku_eqsc_dn
  v_cmp_le_u32_e32   vcc_lo, s20, v0
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Ltku_eqsc_sk
  v_mov_b32_e32      v3, s20
  v_sub_nc_u32_e32   v3, v0, v3
  v_lshlrev_b32_e32  v3, 2, v3
  ds_load_b32        v4, v3 offset:1024
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32   v7, v7, v4
.Ltku_eqsc_sk:
  s_mov_b32 exec_lo, s18
  s_barrier
  ds_store_b32 v18, v7 offset:1024
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_lshl_b32 s20, s20, 1
  s_branch .Ltku_eqsc
.Ltku_eqsc_dn:

  v_mov_b32_e32 v8, 0
  ds_load_b32   v9, v8 offset:2044
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s26, v9

  v_cmp_ne_u32_e32   vcc_lo, 0, v6
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Ltku_eqst_dn
  v_sub_nc_u32_e32   v8, v7, v6
  v_add_nc_u32_e32   v8, s24, v8
  v_cmp_gt_u32_e32   vcc_lo, s23, v8
  s_and_saveexec_b32 s19, vcc_lo
  s_cbranch_execz .Ltku_eqst_sk
  v_add_nc_u32_e32   v8, s22, v8
  v_lshlrev_b32_e32  v8, 2, v8
  global_store_b32   v8, v1, s[6:7]
.Ltku_eqst_sk:
  s_mov_b32 exec_lo, s19
.Ltku_eqst_dn:
  s_mov_b32 exec_lo, s18
  s_waitcnt vmcnt(0)
  s_barrier

  s_add_u32 s24, s24, s26
  s_add_u32 s25, s25, 256
  s_branch .Ltku_eqlp

.Ltku_pad:
  s_endpgm
.end_kernel
)ASM";

    s += R"ASM(
.kernel pool_1d_f32
  .workgroup_id x y
  .vgprs 16
  .sgprs 28
  .kernarg_size 48
  .max_workgroup_size 256
  .arg by_value 0 48

  s_load_b128 s[4:7],   s[0:1], 0x0       ; src_va[4:5], dst_va[6:7]
  s_load_b128 s[8:11],  s[0:1], 0x10      ; iw(8), ow(9), k0(10), s0(11)
  s_load_b128 s[12:15], s[0:1], 0x20      ; p0(12), nb01(13), nb1(14), flags(15)
  s_waitcnt lgkmcnt(0)

  ; Advance row pointers: src_va += wg_y * nb01, dst_va += wg_y * nb1
  s_mul_i32    s16, s3, s13
  s_mul_hi_u32 s17, s3, s13
  s_add_u32    s4,  s4, s16
  s_addc_u32   s5,  s5, s17
  s_mul_i32    s16, s3, s14
  s_mul_hi_u32 s17, s3, s14
  s_add_u32    s6,  s6, s16
  s_addc_u32   s7,  s7, s17

  ; ow_idx = wg_x * 256 + tid -> v1
  s_lshl_b32       s16, s2, 8
  v_add_nc_u32_e32 v1, s16, v0
  v_cmp_gt_u32_e32   vcc_lo, s9, v1       ; ow_idx < ow
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Lp1d_done

  ; base = ow_idx * s0 - p0 -> v2
  v_mul_lo_u32     v2, v1, s11
  v_mov_b32_e32    v3, s12
  v_sub_nc_u32_e32 v2, v2, v3             ; base (signed i32)

  s_and_b32 s19, s15, 1                   ; is_avg
  s_and_b32 s20, s15, 2                   ; src_is_f16

  v_mov_b32_e32 v4, 0xff7fffff            ; -FLT_MAX for MAX
  v_mov_b32_e32 v5, 0                     ; count (or 0.0f for AVG)
  s_cmp_eq_u32 s19, 0
  s_cbranch_scc1 .Lp1d_init_ok
  v_mov_b32_e32 v4, 0                     ; 0.0f for AVG
.Lp1d_init_ok:

  s_mov_b32 s21, 0                        ; ki = 0
.Lp1d_loop:
  s_cmp_lt_u32 s21, s10
  s_cbranch_scc0 .Lp1d_epilogue

  v_add_nc_u32_e32 v6, s21, v2            ; j = base + ki
  ; unsigned j < iw checks both j >= 0 and j < iw!
  v_cmp_gt_u32_e32   vcc_lo, s8, v6
  s_and_saveexec_b32 s22, vcc_lo
  s_cbranch_execz .Lp1d_next

  s_cmp_eq_u32 s20, 0
  s_cbranch_scc1 .Lp1d_ldf32
  v_lshlrev_b32_e32  v7, 1, v6
  global_load_u16    v8, v7, s[4:5]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32  v8, v8
  s_branch .Lp1d_accum
.Lp1d_ldf32:
  v_lshlrev_b32_e32  v7, 2, v6
  global_load_b32    v8, v7, s[4:5]
  s_waitcnt vmcnt(0)
.Lp1d_accum:
  s_cmp_eq_u32 s19, 0
  s_cbranch_scc0 .Lp1d_doavg
  v_max_f32_e32 v4, v4, v8
  s_branch .Lp1d_next
.Lp1d_doavg:
  v_add_f32_e32    v4, v4, v8
  v_add_nc_u32_e32 v5, 1, v5
.Lp1d_next:
  s_mov_b32 exec_lo, s22
  s_add_u32 s21, s21, 1
  s_branch .Lp1d_loop

.Lp1d_epilogue:
  s_cmp_eq_u32 s19, 0
  s_cbranch_scc1 .Lp1d_store
  v_cmp_lt_u32_e32   vcc_lo, 0, v5        ; count > 0
  s_and_saveexec_b32 s22, vcc_lo
  s_cbranch_execz .Lp1d_avg_dn
  v_cvt_f32_u32_e32  v6, v5
  v_rcp_f32_e32      v7, v6
  s_nop 0
  ; 1 NR step: inv = inv * (2 - c * inv)
  v_mul_f32_e32      v8, v6, v7
  v_sub_f32_e32      v8, 2.0, v8
  v_mul_f32_e32      v7, v7, v8
  v_mul_f32_e32      v4, v4, v7
.Lp1d_avg_dn:
  s_mov_b32 exec_lo, s22
.Lp1d_store:
  v_lshlrev_b32_e32 v7, 2, v1
  global_store_b32  v7, v4, s[6:7]
.Lp1d_done:
  s_mov_b32 exec_lo, s18
  s_endpgm
.end_kernel
)ASM";

    s += R"ASM(
.kernel gated_delta_net_d128_c4_f32
  .workgroup_id x y z
  .vgprs 56
  .sgprs 80
  .kernarg_size 192
  .max_workgroup_size 256
  .arg by_value 0 192

  s_load_b128 s[8:11],  s[0:1], 0x0       ; q_va, k_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; v_va, g_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; beta_va, state_va
  s_load_b128 s[20:23], s[0:1], 0x30      ; dst_va, s_out_va
  s_load_b128 s[24:27], s[0:1], 0x40      ; S_v(128), H, H_k, T
  s_load_b128 s[28:31], s[0:1], 0x50      ; B, rq3, rk3, flags
  s_load_b128 s[32:35], s[0:1], 0x60      ; scale, K, s_seq_stride_bytes, s_snap_lo
  s_load_b128 s[36:39], s[0:1], 0x70      ; q_nb1, q_nb2, q_nb3, k_nb1
  s_load_b128 s[40:43], s[0:1], 0x80      ; k_nb2, k_nb3, v_nb1, v_nb2
  s_load_b128 s[44:47], s[0:1], 0x90      ; v_nb3, g_nb1, g_nb2, g_nb3
  s_load_b128 s[48:51], s[0:1], 0xa0      ; b_nb1, b_nb2, b_nb3, s_snap_hi
  s_load_b128 s[64:67], s[0:1], 0xb0      ; dt_va, a_va (flags bit 4)
  s_waitcnt lgkmcnt(0)

  ; Optional linear replay mode (flags bit 1 = 2): q_va holds const int32_t * src_n_rep[B]; load T = src_n_rep[b]!
  s_bitcmp1_b32 s31, 1
  s_cbranch_scc0 .Lgdn4_not_rep
  s_lshl_b32    s56, s3, 2
  v_mov_b32_e32 v8,  s56
  global_load_b32 v8, v8, s[8:9] glc dlc
  s_waitcnt vmcnt(0)
  v_readfirstlane_b32 s27, v8
.Lgdn4_not_rep:

  ; Optional inline gdn_beta_gate (flags bit 4 = 16): load scalar dt[h] -> s68, a[h] -> s69
  s_bitcmp1_b32 s31, 4
  s_cbranch_scc0 .Lgdn4_no_bg_init
  s_lshl_b32 s56, s2, 2
  s_load_b32 s68, s[64:65], s56
  s_load_b32 s69, s[66:67], s56
  s_waitcnt lgkmcnt(0)
.Lgdn4_no_bg_init:

  ; hk = h % H_k -> s52
  s_mov_b32 s52, s2
.Lgdn4_hkmod:
  s_cmp_ge_u32 s52, s26
  s_cbranch_scc0 .Lgdn4_hkdone
  s_sub_u32 s52, s52, s26
  s_branch .Lgdn4_hkmod
.Lgdn4_hkdone:

  ; iq3 = b / rq3 -> s53
  s_mov_b32 s53, 0
  s_mov_b32 s56, s3
.Lgdn4_rqdiv:
  s_cmp_lt_u32 s56, s29
  s_cbranch_scc1 .Lgdn4_rqdone
  s_sub_u32 s56, s56, s29
  s_add_u32 s53, s53, 1
  s_branch .Lgdn4_rqdiv
.Lgdn4_rqdone:

  ; ik3 = b / rk3 -> s54
  s_mov_b32 s54, 0
  s_mov_b32 s56, s3
.Lgdn4_rkdiv:
  s_cmp_lt_u32 s56, s30
  s_cbranch_scc1 .Lgdn4_rkdone
  s_sub_u32 s56, s56, s30
  s_add_u32 s54, s54, 1
  s_branch .Lgdn4_rkdiv
.Lgdn4_rkdone:

  ; Advance q_va, k_va, v_va, g_va, beta_va
  s_mul_i32    s56, s52, s36
  s_mul_hi_u32 s57, s52, s36
  s_add_u32    s8,  s8,  s56
  s_addc_u32   s9,  s9,  s57
  s_mul_i32    s56, s53, s38
  s_mul_hi_u32 s57, s53, s38
  s_add_u32    s8,  s8,  s56
  s_addc_u32   s9,  s9,  s57

  s_mul_i32    s56, s52, s39
  s_mul_hi_u32 s57, s52, s39
  s_add_u32    s10, s10, s56
  s_addc_u32   s11, s11, s57
  s_mul_i32    s56, s54, s41
  s_mul_hi_u32 s57, s54, s41
  s_add_u32    s10, s10, s56
  s_addc_u32   s11, s11, s57

  s_mul_i32    s56, s2,  s42
  s_mul_hi_u32 s57, s2,  s42
  s_add_u32    s12, s12, s56
  s_addc_u32   s13, s13, s57
  s_mul_i32    s56, s3,  s44
  s_mul_hi_u32 s57, s3,  s44
  s_add_u32    s12, s12, s56
  s_addc_u32   s13, s13, s57

  s_mul_i32    s56, s2,  s45
  s_mul_hi_u32 s57, s2,  s45
  s_add_u32    s14, s14, s56
  s_addc_u32   s15, s15, s57
  s_mul_i32    s56, s3,  s47
  s_mul_hi_u32 s57, s3,  s47
  s_add_u32    s14, s14, s56
  s_addc_u32   s15, s15, s57

  s_mul_i32    s56, s2,  s48
  s_mul_hi_u32 s57, s2,  s48
  s_add_u32    s16, s16, s56
  s_addc_u32   s17, s17, s57
  s_mul_i32    s56, s3,  s50
  s_mul_hi_u32 s57, s3,  s50
  s_add_u32    s16, s16, s56
  s_addc_u32   s17, s17, s57

  ; head_state_bytes: 32768 if BF16 (flags bit 6 for in, bit 7 for out), else 65536
  s_mov_b32    s55, 65536
  s_bitcmp1_b32 s31, 6
  s_cbranch_scc0 .Lgdn4_in_f32_hb
  s_mov_b32    s55, 32768
.Lgdn4_in_f32_hb:
  s_mul_i32    s56, s3,  s34
  s_mul_hi_u32 s57, s3,  s34
  s_add_u32    s18, s18, s56
  s_addc_u32   s19, s19, s57
  s_mul_i32    s56, s2,  s55
  s_mul_hi_u32 s57, s2,  s55
  s_add_u32    s18, s18, s56
  s_addc_u32   s19, s19, s57

  s_mov_b32    s55, 65536
  s_bitcmp1_b32 s31, 7
  s_cbranch_scc0 .Lgdn4_out_f32_hb
  s_mov_b32    s55, 32768
.Lgdn4_out_f32_hb:
  s_mul_i32    s58, s3,  s25
  s_add_u32    s58, s58, s2
  s_mul_i32    s56, s58, s55
  s_mul_hi_u32 s57, s58, s55
  s_add_u32    s22, s22, s56
  s_addc_u32   s23, s23, s57

  ; Fast zero-copy exit when replay n_rep == 0 and state_va == s_out_va (in-place committed state!)
  s_bitcmp1_b32 s31, 1
  s_cbranch_scc0 .Lgdn4_no_zexit
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc0 .Lgdn4_no_zexit
  s_cmp_eq_u32 s18, s22
  s_cbranch_scc0 .Lgdn4_no_zexit
  s_cmp_eq_u32 s19, s23
  s_cbranch_scc0 .Lgdn4_no_zexit
  s_endpgm
.Lgdn4_no_zexit:

  ; dst_va += (b * T * H + h) * 512; attn_step_bytes = 512 * H -> s59
  s_mul_i32    s56, s3,  s27
  s_mul_i32    s56, s56, s25
  s_add_u32    s56, s56, s2
  s_lshl_b32   s59, s25, 9                ; H * 512
  s_mul_i32    s60, s56, 512
  s_mul_hi_u32 s61, s56, 512
  s_add_u32    s20, s20, s60
  s_addc_u32   s21, s21, s61

  ; lane = v0 & 31, wave = v0 >> 5 (0..7 or 0..1), col0 = wg_z*(32 or 8) + wave*4
  v_and_b32_e32     v1,  31, v0           ; lane (0..31)
  v_lshrrev_b32_e32 v2,  5,  v0           ; wave
  v_lshlrev_b32_e32 v2,  2,  v2           ; wave * 4
  s_bitcmp1_b32     s31, 5                ; flags bit 5 = wg64 (8 cols/WG, gz=16)
  s_cbranch_scc1    .Lgdn4_w64_col
  v_lshl_add_u32    v2,  s4, 5, v2        ; col0 = wg_z*32 + wave*4
  s_branch          .Lgdn4_col_ok
.Lgdn4_w64_col:
  v_lshl_add_u32    v2,  s4, 3, v2        ; col0 = wg_z*8 + wave*4
.Lgdn4_col_ok:
  v_lshlrev_b32_e32 v3,  2,  v2           ; col0_bytes = col0 * 4 (16B aligned!)
  v_lshlrev_b32_e32 v40, 4,  v1           ; elem_byte_off = lane * 16
  v_lshlrev_b32_e32 v41, 9,  v2           ; col0 * 512
  v_add_nc_u32_e32  v41, v41, v40         ; state_off0 = col0*512 + lane*16 (F32)
  v_lshlrev_b32_e32 v48, 8,  v2           ; col0 * 256
  v_lshl_add_u32    v48, v1, 3, v48       ; state_off0_bf16 = col0*256 + lane*8 (BF16)
  v_mov_b32_e32     v42, 0

  ; Load 4 state columns in parallel into v[4:19] (slc: streaming state, protect 32 MB MALL!)
  s_bitcmp1_b32 s31, 6                    ; flags bit 6 = BF16 state_in (half bandwidth!)
  s_cbranch_scc1 .Lgdn4_ld_bf16
  global_load_b128 v[4:7],   v41, s[18:19] offset:0 slc
  global_load_b128 v[8:11],  v41, s[18:19] offset:512 slc
  global_load_b128 v[12:15], v41, s[18:19] offset:1024 slc
  global_load_b128 v[16:19], v41, s[18:19] offset:1536 slc
  s_branch .Lgdn4_ld_done
.Lgdn4_ld_bf16:
  global_load_b64  v[4:5],   v48, s[18:19] offset:0 slc
  global_load_b64  v[8:9],   v48, s[18:19] offset:256 slc
  global_load_b64  v[12:13], v48, s[18:19] offset:512 slc
  global_load_b64  v[16:17], v48, s[18:19] offset:768 slc
.Lgdn4_ld_done:
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc1 .Lgdn4_tdone_wait
  global_load_b32  v30,      v42, s[16:17] ; beta[0]
  global_load_b32  v31,      v42, s[14:15] ; g[0]
  global_load_b128 v[24:27], v40, s[10:11] ; k[0]
  global_load_b128 v[32:35], v3,  s[12:13] ; v[0]
  s_bitcmp1_b32 s31, 1
  s_cbranch_scc1 .Lgdn4_init_noq
  global_load_b128 v[20:23], v40, s[8:9]   ; q[0]
.Lgdn4_init_noq:
  s_waitcnt vmcnt(0)
  s_bitcmp1_b32 s31, 6
  s_cbranch_scc0 .Lgdn4_unpk_done
  v_and_b32_e32     v7,  0xffff0000, v5
  v_lshlrev_b32_e32 v6,  16, v5
  v_and_b32_e32     v5,  0xffff0000, v4
  v_lshlrev_b32_e32 v4,  16, v4
  v_and_b32_e32     v11, 0xffff0000, v9
  v_lshlrev_b32_e32 v10, 16, v9
  v_and_b32_e32     v9,  0xffff0000, v8
  v_lshlrev_b32_e32 v8,  16, v8
  v_and_b32_e32     v15, 0xffff0000, v13
  v_lshlrev_b32_e32 v14, 16, v13
  v_and_b32_e32     v13, 0xffff0000, v12
  v_lshlrev_b32_e32 v12, 16, v12
  v_and_b32_e32     v19, 0xffff0000, v17
  v_lshlrev_b32_e32 v18, 16, v17
  v_and_b32_e32     v17, 0xffff0000, v16
  v_lshlrev_b32_e32 v16, 16, v16
.Lgdn4_unpk_done:

  s_mov_b32 s63, 0
.Lgdn4_tloop:
  ; Optional inline Q/K L2-norm (flags bit 3 = 8, qk_eps = s35 = s_snap_lo):
  ;   q /= sqrt(sum(q^2) + eps), k /= sqrt(sum(k^2) + eps)
  s_bitcmp1_b32 s31, 3
  s_cbranch_scc0 .Lgdn4_no_l2
  v_mul_f32_e32  v36, v20, v20
  v_fmac_f32_e32 v36, v21, v21
  v_fmac_f32_e32 v36, v22, v22
  v_fmac_f32_e32 v36, v23, v23
  v_mul_f32_e32  v37, v24, v24
  v_fmac_f32_e32 v37, v25, v25
  v_fmac_f32_e32 v37, v26, v26
  v_fmac_f32_e32 v37, v27, v27
  v_add_f32_dpp  v36, v36, v36 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v37, v37, v37 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v36, v36, v36 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v37, v37, v37 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v36, v36, v36 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v37, v37, v37 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v36, v36, v36 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v37, v37, v37 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v44, v36 offset:0x401f
  ds_swizzle_b32 v45, v37 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v36, v36, v44
  v_add_f32_e32 v37, v37, v45
  v_add_f32_e32 v36, s35, v36
  v_add_f32_e32 v37, s35, v37
  v_rsq_f32_e32 v36, v36
  v_rsq_f32_e32 v37, v37
  v_mul_f32_e32 v20, v20, v36
  v_mul_f32_e32 v21, v21, v36
  v_mul_f32_e32 v22, v22, v36
  v_mul_f32_e32 v23, v23, v36
  v_mul_f32_e32 v24, v24, v37
  v_mul_f32_e32 v25, v25, v37
  v_mul_f32_e32 v26, v26, v37
  v_mul_f32_e32 v27, v27, v37
.Lgdn4_no_l2:
  ; Optional inline gdn_beta_gate (flags bit 4 = 16): beta=sigmoid(v30), g=softplus(v31+dt[h])*a[h]
  s_bitcmp1_b32 s31, 4
  s_cbranch_scc0 .Lgdn4_no_bg
  v_mul_f32_e32 v30, 0xbfb8aa3b, v30
  v_exp_f32_e32 v30, v30
  v_add_f32_e32 v30, 1.0, v30
  v_rcp_f32_e32 v30, v30
  v_add_f32_e32 v31, s68, v31
  v_cmp_lt_f32_e32 vcc_lo, 0x41a00000, v31
  v_mul_f32_e32 v36, 0x3fb8aa3b, v31
  v_exp_f32_e32 v36, v36
  v_add_f32_e32 v36, 0x3f800000, v36
  v_log_f32_e32 v36, v36
  v_mul_f32_e32 v36, 0x3f317218, v36
  v_cndmask_b32_e32 v31, v36, v31, vcc_lo
  v_mul_f32_e32 v31, s69, v31
.Lgdn4_no_bg:
  v_readfirstlane_b32 s56, v30            ; beta_val
  v_mul_f32_e32 v31, 0x3fb8aa3b, v31
  v_exp_f32_e32 v31, v31
  v_readfirstlane_b32 s57, v31            ; g_exp (scalar!)

  ; Scale 4 state columns by g_exp
  v_mul_f32_e32 v4,  s57, v4
  v_mul_f32_e32 v5,  s57, v5
  v_mul_f32_e32 v6,  s57, v6
  v_mul_f32_e32 v7,  s57, v7
  v_mul_f32_e32 v8,  s57, v8
  v_mul_f32_e32 v9,  s57, v9
  v_mul_f32_e32 v10, s57, v10
  v_mul_f32_e32 v11, s57, v11
  v_mul_f32_e32 v12, s57, v12
  v_mul_f32_e32 v13, s57, v13
  v_mul_f32_e32 v14, s57, v14
  v_mul_f32_e32 v15, s57, v15
  v_mul_f32_e32 v16, s57, v16
  v_mul_f32_e32 v17, s57, v17
  v_mul_f32_e32 v18, s57, v18
  v_mul_f32_e32 v19, s57, v19

  ; kv[0..3] = dot(s[0..3], k)
  v_mul_f32_e32  v36, v4,  v24
  v_fmac_f32_e32 v36, v5,  v25
  v_fmac_f32_e32 v36, v6,  v26
  v_fmac_f32_e32 v36, v7,  v27
  v_mul_f32_e32  v37, v8,  v24
  v_fmac_f32_e32 v37, v9,  v25
  v_fmac_f32_e32 v37, v10, v26
  v_fmac_f32_e32 v37, v11, v27
  v_mul_f32_e32  v38, v12, v24
  v_fmac_f32_e32 v38, v13, v25
  v_fmac_f32_e32 v38, v14, v26
  v_fmac_f32_e32 v38, v15, v27
  v_mul_f32_e32  v39, v16, v24
  v_fmac_f32_e32 v39, v17, v25
  v_fmac_f32_e32 v39, v18, v26
  v_fmac_f32_e32 v39, v19, v27

  ; 4-way interleaved Wave32 DPP + 1x ds_swizzle butterfly sum for kv[0..3]
  v_add_f32_dpp  v36, v36, v36 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v37, v37, v37 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v38, v38, v38 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v39, v39, v39 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v36, v36, v36 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v37, v37, v37 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v38, v38, v38 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v39, v39, v39 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v36, v36, v36 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v37, v37, v37 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v38, v38, v38 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v39, v39, v39 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v36, v36, v36 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v37, v37, v37 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v38, v38, v38 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v39, v39, v39 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v44, v36 offset:0x401f
  ds_swizzle_b32 v45, v37 offset:0x401f
  ds_swizzle_b32 v46, v38 offset:0x401f
  ds_swizzle_b32 v47, v39 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v36, v36, v44
  v_add_f32_e32 v37, v37, v45
  v_add_f32_e32 v38, v38, v46
  v_add_f32_e32 v39, v39, v47

  ; delta[0..3] = (v[0..3] - kv[0..3]) * beta
  v_sub_f32_e32 v36, v32, v36
  v_sub_f32_e32 v37, v33, v37
  v_sub_f32_e32 v38, v34, v38
  v_sub_f32_e32 v39, v35, v39
  v_mul_f32_e32 v36, s56, v36
  v_mul_f32_e32 v37, s56, v37
  v_mul_f32_e32 v38, s56, v38
  v_mul_f32_e32 v39, s56, v39

  ; State update: s[c] += delta[c] * k (k, v, g, beta are DEAD after this!)
  v_fmac_f32_e32 v4,  v36, v24
  v_fmac_f32_e32 v5,  v36, v25
  v_fmac_f32_e32 v6,  v36, v26
  v_fmac_f32_e32 v7,  v36, v27
  v_fmac_f32_e32 v8,  v37, v24
  v_fmac_f32_e32 v9,  v37, v25
  v_fmac_f32_e32 v10, v37, v26
  v_fmac_f32_e32 v11, v37, v27
  v_fmac_f32_e32 v12, v38, v24
  v_fmac_f32_e32 v13, v38, v25
  v_fmac_f32_e32 v14, v38, v26
  v_fmac_f32_e32 v15, v38, v27
  v_fmac_f32_e32 v16, v39, v24
  v_fmac_f32_e32 v17, v39, v25
  v_fmac_f32_e32 v18, v39, v26
  v_fmac_f32_e32 v19, v39, v27

  ; Replay mode (flags bit 1): skip q dot-product & attn_out store, advance directly to t+1!
  s_bitcmp1_b32 s31, 1
  s_cbranch_scc1 .Lgdn4_rep_next

  ; attn[0..3] = dot(s[0..3], q) (q is DEAD after this!)
  v_mul_f32_e32  v36, v4,  v20
  v_fmac_f32_e32 v36, v5,  v21
  v_fmac_f32_e32 v36, v6,  v22
  v_fmac_f32_e32 v36, v7,  v23
  v_mul_f32_e32  v37, v8,  v20
  v_fmac_f32_e32 v37, v9,  v21
  v_fmac_f32_e32 v37, v10, v22
  v_fmac_f32_e32 v37, v11, v23
  v_mul_f32_e32  v38, v12, v20
  v_fmac_f32_e32 v38, v13, v21
  v_fmac_f32_e32 v38, v14, v22
  v_fmac_f32_e32 v38, v15, v23
  v_mul_f32_e32  v39, v16, v20
  v_fmac_f32_e32 v39, v17, v21
  v_fmac_f32_e32 v39, v18, v22
  v_fmac_f32_e32 v39, v19, v23

  ; SOFTWARE PIPELINE: Prefetch token t+1 (beta, g, k, v, q) OVERLAPPED with attn butterfly!
  s_add_u32  s63, s63, 1
  s_cmp_lt_u32 s63, s27
  s_cbranch_scc0 .Lgdn4_nopref
  s_add_u32  s8,  s8,  s37
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, s40
  s_addc_u32 s11, s11, 0
  s_add_u32  s12, s12, s43
  s_addc_u32 s13, s13, 0
  s_add_u32  s14, s14, s46
  s_addc_u32 s15, s15, 0
  s_add_u32  s16, s16, s49
  s_addc_u32 s17, s17, 0
  global_load_b32  v30,      v42, s[16:17]
  global_load_b32  v31,      v42, s[14:15]
  global_load_b128 v[24:27], v40, s[10:11]
  global_load_b128 v[32:35], v3,  s[12:13]
  global_load_b128 v[20:23], v40, s[8:9]
.Lgdn4_nopref:

  ; 4-way interleaved Wave32 DPP + 1x ds_swizzle butterfly sum for attn[0..3] (overlapped with t+1 global loads!)
  v_add_f32_dpp  v36, v36, v36 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v37, v37, v37 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v38, v38, v38 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v39, v39, v39 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v36, v36, v36 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v37, v37, v37 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v38, v38, v38 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v39, v39, v39 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v36, v36, v36 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v37, v37, v37 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v38, v38, v38 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v39, v39, v39 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v36, v36, v36 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v37, v37, v37 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v38, v38, v38 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v39, v39, v39 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v44, v36 offset:0x401f
  ds_swizzle_b32 v45, v37 offset:0x401f
  ds_swizzle_b32 v46, v38 offset:0x401f
  ds_swizzle_b32 v47, v39 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v36, v36, v44
  v_add_f32_e32 v37, v37, v45
  v_add_f32_e32 v38, v38, v46
  v_add_f32_e32 v39, v39, v47

  ; Lane 0 writes 4 outputs in ONE coalesced global_store_b128!
  v_mul_f32_e32 v36, s32, v36
  v_mul_f32_e32 v37, s32, v37
  v_mul_f32_e32 v38, s32, v38
  v_mul_f32_e32 v39, s32, v39
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s62, vcc_lo
  global_store_b128 v3, v[36:39], s[20:21]
  s_mov_b32 exec_lo, s62

  s_add_u32  s20, s20, s59
  s_addc_u32 s21, s21, 0
  s_cmp_lt_u32 s63, s27
  s_cbranch_scc0 .Lgdn4_tdone
  s_waitcnt vmcnt(0)
  s_branch .Lgdn4_tloop

.Lgdn4_rep_next:
  s_add_u32  s63, s63, 1
  s_cmp_lt_u32 s63, s27
  s_cbranch_scc0 .Lgdn4_tdone
  s_add_u32  s10, s10, s40
  s_addc_u32 s11, s11, 0
  s_add_u32  s12, s12, s43
  s_addc_u32 s13, s13, 0
  s_add_u32  s14, s14, s46
  s_addc_u32 s15, s15, 0
  s_add_u32  s16, s16, s49
  s_addc_u32 s17, s17, 0
  global_load_b32  v30,      v42, s[16:17]
  global_load_b32  v31,      v42, s[14:15]
  global_load_b128 v[24:27], v40, s[10:11]
  global_load_b128 v[32:35], v3,  s[12:13]
  s_waitcnt vmcnt(0)
  s_branch .Lgdn4_tloop

.Lgdn4_tdone_wait:
  s_waitcnt vmcnt(0)
  s_bitcmp1_b32 s31, 6
  s_cbranch_scc0 .Lgdn4_tdone
  v_and_b32_e32     v7,  0xffff0000, v5
  v_lshlrev_b32_e32 v6,  16, v5
  v_and_b32_e32     v5,  0xffff0000, v4
  v_lshlrev_b32_e32 v4,  16, v4
  v_and_b32_e32     v11, 0xffff0000, v9
  v_lshlrev_b32_e32 v10, 16, v9
  v_and_b32_e32     v9,  0xffff0000, v8
  v_lshlrev_b32_e32 v8,  16, v8
  v_and_b32_e32     v15, 0xffff0000, v13
  v_lshlrev_b32_e32 v14, 16, v13
  v_and_b32_e32     v13, 0xffff0000, v12
  v_lshlrev_b32_e32 v12, 16, v12
  v_and_b32_e32     v19, 0xffff0000, v17
  v_lshlrev_b32_e32 v18, 16, v17
  v_and_b32_e32     v17, 0xffff0000, v16
  v_lshlrev_b32_e32 v16, 16, v16
.Lgdn4_tdone:
  s_bitcmp1_b32 s31, 2
  s_cbranch_scc1 .Lgdn4_end
  s_bitcmp1_b32 s31, 7                    ; flags bit 7 = BF16 s_out (half bandwidth!)
  s_cbranch_scc1 .Lgdn4_st_bf16
  global_store_b128 v41, v[4:7],   s[22:23] offset:0 slc
  global_store_b128 v41, v[8:11],  s[22:23] offset:512 slc
  global_store_b128 v41, v[12:15], s[22:23] offset:1024 slc
  global_store_b128 v41, v[16:19], s[22:23] offset:1536 slc
  s_branch .Lgdn4_end
.Lgdn4_st_bf16:
  ; Round-to-nearest-even F32 -> packed BF16 (8 pairs -> 4x b64 stores)
  v_bfe_u32 v44, v4, 16, 1
  v_add_nc_u32_e32 v44, 0x7fff, v44
  v_add_nc_u32_e32 v44, v4, v44
  v_lshrrev_b32_e32 v44, 16, v44
  v_bfe_u32 v45, v5, 16, 1
  v_add_nc_u32_e32 v45, 0x7fff, v45
  v_add_nc_u32_e32 v45, v5, v45
  v_and_b32_e32 v45, 0xffff0000, v45
  v_or_b32_e32 v4, v44, v45
  v_bfe_u32 v44, v6, 16, 1
  v_add_nc_u32_e32 v44, 0x7fff, v44
  v_add_nc_u32_e32 v44, v6, v44
  v_lshrrev_b32_e32 v44, 16, v44
  v_bfe_u32 v45, v7, 16, 1
  v_add_nc_u32_e32 v45, 0x7fff, v45
  v_add_nc_u32_e32 v45, v7, v45
  v_and_b32_e32 v45, 0xffff0000, v45
  v_or_b32_e32 v5, v44, v45

  v_bfe_u32 v44, v8, 16, 1
  v_add_nc_u32_e32 v44, 0x7fff, v44
  v_add_nc_u32_e32 v44, v8, v44
  v_lshrrev_b32_e32 v44, 16, v44
  v_bfe_u32 v45, v9, 16, 1
  v_add_nc_u32_e32 v45, 0x7fff, v45
  v_add_nc_u32_e32 v45, v9, v45
  v_and_b32_e32 v45, 0xffff0000, v45
  v_or_b32_e32 v8, v44, v45
  v_bfe_u32 v44, v10, 16, 1
  v_add_nc_u32_e32 v44, 0x7fff, v44
  v_add_nc_u32_e32 v44, v10, v44
  v_lshrrev_b32_e32 v44, 16, v44
  v_bfe_u32 v45, v11, 16, 1
  v_add_nc_u32_e32 v45, 0x7fff, v45
  v_add_nc_u32_e32 v45, v11, v45
  v_and_b32_e32 v45, 0xffff0000, v45
  v_or_b32_e32 v9, v44, v45

  v_bfe_u32 v44, v12, 16, 1
  v_add_nc_u32_e32 v44, 0x7fff, v44
  v_add_nc_u32_e32 v44, v12, v44
  v_lshrrev_b32_e32 v44, 16, v44
  v_bfe_u32 v45, v13, 16, 1
  v_add_nc_u32_e32 v45, 0x7fff, v45
  v_add_nc_u32_e32 v45, v13, v45
  v_and_b32_e32 v45, 0xffff0000, v45
  v_or_b32_e32 v12, v44, v45
  v_bfe_u32 v44, v14, 16, 1
  v_add_nc_u32_e32 v44, 0x7fff, v44
  v_add_nc_u32_e32 v44, v14, v44
  v_lshrrev_b32_e32 v44, 16, v44
  v_bfe_u32 v45, v15, 16, 1
  v_add_nc_u32_e32 v45, 0x7fff, v45
  v_add_nc_u32_e32 v45, v15, v45
  v_and_b32_e32 v45, 0xffff0000, v45
  v_or_b32_e32 v13, v44, v45

  v_bfe_u32 v44, v16, 16, 1
  v_add_nc_u32_e32 v44, 0x7fff, v44
  v_add_nc_u32_e32 v44, v16, v44
  v_lshrrev_b32_e32 v44, 16, v44
  v_bfe_u32 v45, v17, 16, 1
  v_add_nc_u32_e32 v45, 0x7fff, v45
  v_add_nc_u32_e32 v45, v17, v45
  v_and_b32_e32 v45, 0xffff0000, v45
  v_or_b32_e32 v16, v44, v45
  v_bfe_u32 v44, v18, 16, 1
  v_add_nc_u32_e32 v44, 0x7fff, v44
  v_add_nc_u32_e32 v44, v18, v44
  v_lshrrev_b32_e32 v44, 16, v44
  v_bfe_u32 v45, v19, 16, 1
  v_add_nc_u32_e32 v45, 0x7fff, v45
  v_add_nc_u32_e32 v45, v19, v45
  v_and_b32_e32 v45, 0xffff0000, v45
  v_or_b32_e32 v17, v44, v45

  global_store_b64 v48, v[4:5],   s[22:23] offset:0 slc
  global_store_b64 v48, v[8:9],   s[22:23] offset:256 slc
  global_store_b64 v48, v[12:13], s[22:23] offset:512 slc
  global_store_b64 v48, v[16:17], s[22:23] offset:768 slc

.Lgdn4_end:
  s_endpgm
.end_kernel
)ASM";

    s += R"ASM(
.kernel dsv4_hc_pre_vec4_f32
  .workgroup_id x y
  .vgprs 16
  .sgprs 32
  .kernarg_size 64
  .max_workgroup_size 64
  .arg by_value 0 64

  s_load_b128 s[4:7],   s[0:1], 0x0       ; x_va, w_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; dst_va, n_embd, hc
  s_load_b128 s[12:15], s[0:1], 0x20      ; gated, scale, nbx1, nbx2
  s_load_b128 s[16:19], s[0:1], 0x30      ; nbw0, nbw1, nbw2, nbd1
  v_lshl_add_u32 v1, s2, 6, v0            ; tid_g = wg_x*64 + tid
  v_lshlrev_b32_e32 v1, 2, v1             ; i = tid_g * 4
  s_waitcnt lgkmcnt(0)

  v_cmp_gt_u32_e32 vcc_lo, s10, v1
  s_and_saveexec_b32 s20, vcc_lo
  s_cbranch_execz .Ldhp4_done

  s_mul_i32    s21, s3, s15
  s_mul_hi_u32 s22, s3, s15
  s_add_u32    s4,  s4, s21
  s_addc_u32   s5,  s5, s22

  s_mul_i32    s21, s3, s19
  s_mul_hi_u32 s22, s3, s19
  s_add_u32    s8,  s8, s21
  s_addc_u32   s9,  s9, s22

  s_cmp_eq_u32 s12, 0
  s_cbranch_scc1 .Ldhp4_wt_ungated
  s_mul_i32    s21, s3, s18
  s_mul_hi_u32 s22, s3, s18
  s_branch .Ldhp4_wt_add
.Ldhp4_wt_ungated:
  s_mul_i32    s21, s3, s17
  s_mul_hi_u32 s22, s3, s17
.Ldhp4_wt_add:
  s_add_u32    s6,  s6, s21
  s_addc_u32   s7,  s7, s22

  v_lshlrev_b32_e32 v2, 2, v1             ; byte off = i * 4
  v_mov_b32_e32     v4, 0
  v_mov_b32_e32     v5, 0
  v_mov_b32_e32     v6, 0
  v_mov_b32_e32     v7, 0
  s_mov_b32         s23, 0
.Ldhp4_loop:
  s_cmp_lt_u32 s23, s11
  s_cbranch_scc0 .Ldhp4_store
  global_load_b128 v[8:11], v2, s[4:5]
  s_cmp_eq_u32 s12, 0
  s_cbranch_scc1 .Ldhp4_w_scalar
  global_load_b128 v[12:15], v2, s[6:7]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32  v12, 0xbfb8aa3b, v12
  v_exp_f32_e32  v12, v12
  v_add_f32_e32  v12, 0x3f800000, v12
  v_rcp_f32_e32  v12, v12
  v_fmac_f32_e32 v4,  v8, v12
  v_mul_f32_e32  v13, 0xbfb8aa3b, v13
  v_exp_f32_e32  v13, v13
  v_add_f32_e32  v13, 0x3f800000, v13
  v_rcp_f32_e32  v13, v13
  v_fmac_f32_e32 v5,  v9, v13
  v_mul_f32_e32  v14, 0xbfb8aa3b, v14
  v_exp_f32_e32  v14, v14
  v_add_f32_e32  v14, 0x3f800000, v14
  v_rcp_f32_e32  v14, v14
  v_fmac_f32_e32 v6,  v10, v14
  v_mul_f32_e32  v15, 0xbfb8aa3b, v15
  v_exp_f32_e32  v15, v15
  v_add_f32_e32  v15, 0x3f800000, v15
  v_rcp_f32_e32  v15, v15
  v_fmac_f32_e32 v7,  v11, v15
  s_add_u32      s6, s6, s17
  s_addc_u32     s7, s7, 0
  s_branch .Ldhp4_next
.Ldhp4_w_scalar:
  s_load_b32     s24, s[6:7], 0x0
  s_waitcnt vmcnt(0) lgkmcnt(0)
  v_fmac_f32_e32 v4, s24, v8
  v_fmac_f32_e32 v5, s24, v9
  v_fmac_f32_e32 v6, s24, v10
  v_fmac_f32_e32 v7, s24, v11
  s_add_u32      s6, s6, s16
  s_addc_u32     s7, s7, 0
.Ldhp4_next:
  s_add_u32      s4, s4, s14
  s_addc_u32     s5, s5, 0
  s_add_u32      s23, s23, 1
  s_branch .Ldhp4_loop

.Ldhp4_store:
  v_mul_f32_e32     v4, s13, v4
  v_mul_f32_e32     v5, s13, v5
  v_mul_f32_e32     v6, s13, v6
  v_mul_f32_e32     v7, s13, v7
  global_store_b128 v2, v[4:7], s[8:9]
.Ldhp4_done:
  s_endpgm
.end_kernel
)ASM";

    s += R"ASM(
.kernel dsv4_hc_post_vec4_f32
  .workgroup_id x y z
  .vgprs 28
  .sgprs 64
  .kernarg_size 88
  .max_workgroup_size 64
  .arg by_value 0 88

  s_load_b128 s[8:11],  s[0:1], 0x0       ; x_va, r_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; p_va, c_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; dst_va, n_embd, hc
  s_load_b128 s[20:23], s[0:1], 0x30      ; nbx1, nbr1, nbr2, nbp0
  s_load_b128 s[24:27], s[0:1], 0x40      ; nbp1, nbc0, nbc1, nbc2
  s_load_b64  s[28:29], s[0:1], 0x50      ; nbd1, nbd2
  v_lshl_add_u32 v1, s2, 6, v0            ; tid_g = wg_x*64 + tid
  v_lshlrev_b32_e32 v1, 2, v1             ; i = tid_g * 4
  s_waitcnt lgkmcnt(0)

  v_cmp_gt_u32_e32 vcc_lo, s18, v1
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .Ldhpo4_done

  ; Advance base pointers by it = s4
  s_mul_i32    s31, s4, s20
  s_mul_hi_u32 s32, s4, s20
  s_add_u32    s8,  s8, s31
  s_addc_u32   s9,  s9, s32               ; x_va += it * nbx1

  s_mul_i32    s31, s4, s22
  s_mul_hi_u32 s32, s4, s22
  s_add_u32    s10, s10, s31
  s_addc_u32   s11, s11, s32              ; r_va += it * nbr2

  s_mul_i32    s31, s4, s24
  s_mul_hi_u32 s32, s4, s24
  s_add_u32    s12, s12, s31
  s_addc_u32   s13, s13, s32              ; p_va += it * nbp1

  s_mul_i32    s31, s4, s29
  s_mul_hi_u32 s32, s4, s29
  s_add_u32    s16, s16, s31
  s_addc_u32   s17, s17, s32              ; dst_va += it * nbd2

  v_lshlrev_b32_e32 v2, 2, v1             ; byte off = i * 4
  ; Issue x and all r[0..hc-1] b128 loads in parallel!
  global_load_b128 v[4:7], v2, s[8:9]     ; xv[0..3]
  s_mov_b32 s32, s10
  s_mov_b32 s33, s11
  global_load_b128 v[8:11], v2, s[32:33]  ; r0[0..3]
  s_cmp_lt_u32 s19, 2
  s_cbranch_scc1 .Ldhpo4_r_done
  s_add_u32  s32, s32, s21
  s_addc_u32 s33, s33, 0
  global_load_b128 v[12:15], v2, s[32:33] ; r1[0..3]
  s_cmp_lt_u32 s19, 3
  s_cbranch_scc1 .Ldhpo4_r_done
  s_add_u32  s32, s32, s21
  s_addc_u32 s33, s33, 0
  global_load_b128 v[16:19], v2, s[32:33] ; r2[0..3]
  s_cmp_lt_u32 s19, 4
  s_cbranch_scc1 .Ldhpo4_r_done
  s_add_u32  s32, s32, s21
  s_addc_u32 s33, s33, 0
  global_load_b128 v[20:23], v2, s[32:33] ; r3[0..3]
.Ldhpo4_r_done:

  ; Advance c_va += it * nbc2 if comb != 0
  s_or_b32     s35, s14, s15              ; has_comb
  s_cmp_eq_u32 s35, 0
  s_cbranch_scc1 .Ldhpo4_wait_r
  s_mul_i32    s31, s4, s27
  s_mul_hi_u32 s32, s4, s27
  s_add_u32    s14, s14, s31
  s_addc_u32   s15, s15, s32
  ; Fast unrolled hc == 4 + comb != 0: issue ALL 4 post + 16 comb s_loads BEFORE waiting for x/r!
  s_cmp_eq_u32 s19, 4
  s_cbranch_scc0 .Ldhpo4_wait_r
  s_mov_b32 s32, s12
  s_mov_b32 s33, s13
  s_load_b32 s36, s[32:33], 0x0
  s_add_u32  s32, s32, s23
  s_addc_u32 s33, s33, 0
  s_load_b32 s37, s[32:33], 0x0
  s_add_u32  s32, s32, s23
  s_addc_u32 s33, s33, 0
  s_load_b32 s38, s[32:33], 0x0
  s_add_u32  s32, s32, s23
  s_addc_u32 s33, s33, 0
  s_load_b32 s39, s[32:33], 0x0
  ; Load 4x4 comb matrix into s[40:55]
  s_mov_b32 s32, s14
  s_mov_b32 s33, s15
  s_load_b32 s40, s[32:33], 0x0
  s_add_u32  s32, s32, s26
  s_addc_u32 s33, s33, 0
  s_load_b32 s41, s[32:33], 0x0
  s_add_u32  s32, s32, s26
  s_addc_u32 s33, s33, 0
  s_load_b32 s42, s[32:33], 0x0
  s_add_u32  s32, s32, s26
  s_addc_u32 s33, s33, 0
  s_load_b32 s43, s[32:33], 0x0
  s_add_u32  s14, s14, s25
  s_addc_u32 s15, s15, 0
  s_mov_b32 s32, s14
  s_mov_b32 s33, s15
  s_load_b32 s44, s[32:33], 0x0
  s_add_u32  s32, s32, s26
  s_addc_u32 s33, s33, 0
  s_load_b32 s45, s[32:33], 0x0
  s_add_u32  s32, s32, s26
  s_addc_u32 s33, s33, 0
  s_load_b32 s46, s[32:33], 0x0
  s_add_u32  s32, s32, s26
  s_addc_u32 s33, s33, 0
  s_load_b32 s47, s[32:33], 0x0
  s_add_u32  s14, s14, s25
  s_addc_u32 s15, s15, 0
  s_mov_b32 s32, s14
  s_mov_b32 s33, s15
  s_load_b32 s48, s[32:33], 0x0
  s_add_u32  s32, s32, s26
  s_addc_u32 s33, s33, 0
  s_load_b32 s49, s[32:33], 0x0
  s_add_u32  s32, s32, s26
  s_addc_u32 s33, s33, 0
  s_load_b32 s50, s[32:33], 0x0
  s_add_u32  s32, s32, s26
  s_addc_u32 s33, s33, 0
  s_load_b32 s51, s[32:33], 0x0
  s_add_u32  s14, s14, s25
  s_addc_u32 s15, s15, 0
  s_mov_b32 s32, s14
  s_mov_b32 s33, s15
  s_load_b32 s52, s[32:33], 0x0
  s_add_u32  s32, s32, s26
  s_addc_u32 s33, s33, 0
  s_load_b32 s53, s[32:33], 0x0
  s_add_u32  s32, s32, s26
  s_addc_u32 s33, s33, 0
  s_load_b32 s54, s[32:33], 0x0
  s_add_u32  s32, s32, s26
  s_addc_u32 s33, s33, 0
  s_load_b32 s55, s[32:33], 0x0
  s_waitcnt vmcnt(0) lgkmcnt(0)
  ; idst = 0
  v_mul_f32_e32  v24, s36, v4
  v_mul_f32_e32  v25, s36, v5
  v_mul_f32_e32  v26, s36, v6
  v_mul_f32_e32  v27, s36, v7
  v_fmac_f32_e32 v24, s40, v8
  v_fmac_f32_e32 v25, s40, v9
  v_fmac_f32_e32 v26, s40, v10
  v_fmac_f32_e32 v27, s40, v11
  v_fmac_f32_e32 v24, s41, v12
  v_fmac_f32_e32 v25, s41, v13
  v_fmac_f32_e32 v26, s41, v14
  v_fmac_f32_e32 v27, s41, v15
  v_fmac_f32_e32 v24, s42, v16
  v_fmac_f32_e32 v25, s42, v17
  v_fmac_f32_e32 v26, s42, v18
  v_fmac_f32_e32 v27, s42, v19
  v_fmac_f32_e32 v24, s43, v20
  v_fmac_f32_e32 v25, s43, v21
  v_fmac_f32_e32 v26, s43, v22
  v_fmac_f32_e32 v27, s43, v23
  global_store_b128 v2, v[24:27], s[16:17]
  s_add_u32  s16, s16, s28
  s_addc_u32 s17, s17, 0
  ; idst = 1
  v_mul_f32_e32  v24, s37, v4
  v_mul_f32_e32  v25, s37, v5
  v_mul_f32_e32  v26, s37, v6
  v_mul_f32_e32  v27, s37, v7
  v_fmac_f32_e32 v24, s44, v8
  v_fmac_f32_e32 v25, s44, v9
  v_fmac_f32_e32 v26, s44, v10
  v_fmac_f32_e32 v27, s44, v11
  v_fmac_f32_e32 v24, s45, v12
  v_fmac_f32_e32 v25, s45, v13
  v_fmac_f32_e32 v26, s45, v14
  v_fmac_f32_e32 v27, s45, v15
  v_fmac_f32_e32 v24, s46, v16
  v_fmac_f32_e32 v25, s46, v17
  v_fmac_f32_e32 v26, s46, v18
  v_fmac_f32_e32 v27, s46, v19
  v_fmac_f32_e32 v24, s47, v20
  v_fmac_f32_e32 v25, s47, v21
  v_fmac_f32_e32 v26, s47, v22
  v_fmac_f32_e32 v27, s47, v23
  global_store_b128 v2, v[24:27], s[16:17]
  s_add_u32  s16, s16, s28
  s_addc_u32 s17, s17, 0
  ; idst = 2
  v_mul_f32_e32  v24, s38, v4
  v_mul_f32_e32  v25, s38, v5
  v_mul_f32_e32  v26, s38, v6
  v_mul_f32_e32  v27, s38, v7
  v_fmac_f32_e32 v24, s48, v8
  v_fmac_f32_e32 v25, s48, v9
  v_fmac_f32_e32 v26, s48, v10
  v_fmac_f32_e32 v27, s48, v11
  v_fmac_f32_e32 v24, s49, v12
  v_fmac_f32_e32 v25, s49, v13
  v_fmac_f32_e32 v26, s49, v14
  v_fmac_f32_e32 v27, s49, v15
  v_fmac_f32_e32 v24, s50, v16
  v_fmac_f32_e32 v25, s50, v17
  v_fmac_f32_e32 v26, s50, v18
  v_fmac_f32_e32 v27, s50, v19
  v_fmac_f32_e32 v24, s51, v20
  v_fmac_f32_e32 v25, s51, v21
  v_fmac_f32_e32 v26, s51, v22
  v_fmac_f32_e32 v27, s51, v23
  global_store_b128 v2, v[24:27], s[16:17]
  s_add_u32  s16, s16, s28
  s_addc_u32 s17, s17, 0
  ; idst = 3
  v_mul_f32_e32  v24, s39, v4
  v_mul_f32_e32  v25, s39, v5
  v_mul_f32_e32  v26, s39, v6
  v_mul_f32_e32  v27, s39, v7
  v_fmac_f32_e32 v24, s52, v8
  v_fmac_f32_e32 v25, s52, v9
  v_fmac_f32_e32 v26, s52, v10
  v_fmac_f32_e32 v27, s52, v11
  v_fmac_f32_e32 v24, s53, v12
  v_fmac_f32_e32 v25, s53, v13
  v_fmac_f32_e32 v26, s53, v14
  v_fmac_f32_e32 v27, s53, v15
  v_fmac_f32_e32 v24, s54, v16
  v_fmac_f32_e32 v25, s54, v17
  v_fmac_f32_e32 v26, s54, v18
  v_fmac_f32_e32 v27, s54, v19
  v_fmac_f32_e32 v24, s55, v20
  v_fmac_f32_e32 v25, s55, v21
  v_fmac_f32_e32 v26, s55, v22
  v_fmac_f32_e32 v27, s55, v23
  global_store_b128 v2, v[24:27], s[16:17]
  s_endpgm
.Ldhpo4_wait_r:
  s_waitcnt vmcnt(0)

  ; Loop idst = 0..hc-1 (s36)
  s_mov_b32 s36, 0
.Ldhpo4_dloop:
  s_cmp_lt_u32 s36, s19
  s_cbranch_scc0 .Ldhpo4_done
  s_load_b32 s37, s[12:13], 0x0           ; post[idst, it]
  s_cmp_eq_u32 s35, 0
  s_cbranch_scc1 .Ldhpo4_nocomb

  ; Load comb[idst, 0..hc-1, it] into s38..s41
  s_mov_b32 s42, s14
  s_mov_b32 s43, s15
  s_load_b32 s38, s[42:43], 0x0
  s_cmp_lt_u32 s19, 2
  s_cbranch_scc1 .Ldhpo4_c_wait
  s_add_u32  s42, s42, s26
  s_addc_u32 s43, s43, 0
  s_load_b32 s39, s[42:43], 0x0
  s_cmp_lt_u32 s19, 3
  s_cbranch_scc1 .Ldhpo4_c_wait
  s_add_u32  s42, s42, s26
  s_addc_u32 s43, s43, 0
  s_load_b32 s40, s[42:43], 0x0
  s_cmp_lt_u32 s19, 4
  s_cbranch_scc1 .Ldhpo4_c_wait
  s_add_u32  s42, s42, s26
  s_addc_u32 s43, s43, 0
  s_load_b32 s41, s[42:43], 0x0
.Ldhpo4_c_wait:
  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32  v24, s37, v4
  v_mul_f32_e32  v25, s37, v5
  v_mul_f32_e32  v26, s37, v6
  v_mul_f32_e32  v27, s37, v7
  v_fmac_f32_e32 v24, s38, v8
  v_fmac_f32_e32 v25, s38, v9
  v_fmac_f32_e32 v26, s38, v10
  v_fmac_f32_e32 v27, s38, v11
  s_cmp_lt_u32 s19, 2
  s_cbranch_scc1 .Ldhpo4_dstore
  v_fmac_f32_e32 v24, s39, v12
  v_fmac_f32_e32 v25, s39, v13
  v_fmac_f32_e32 v26, s39, v14
  v_fmac_f32_e32 v27, s39, v15
  s_cmp_lt_u32 s19, 3
  s_cbranch_scc1 .Ldhpo4_dstore
  v_fmac_f32_e32 v24, s40, v16
  v_fmac_f32_e32 v25, s40, v17
  v_fmac_f32_e32 v26, s40, v18
  v_fmac_f32_e32 v27, s40, v19
  s_cmp_lt_u32 s19, 4
  s_cbranch_scc1 .Ldhpo4_dstore
  v_fmac_f32_e32 v24, s41, v20
  v_fmac_f32_e32 v25, s41, v21
  v_fmac_f32_e32 v26, s41, v22
  v_fmac_f32_e32 v27, s41, v23
  s_branch .Ldhpo4_dstore

.Ldhpo4_nocomb:
  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32 v24, s37, v4
  v_mul_f32_e32 v25, s37, v5
  v_mul_f32_e32 v26, s37, v6
  v_mul_f32_e32 v27, s37, v7
  s_cmp_eq_u32 s36, 0
  s_cbranch_scc0 .Ldhpo4_nc1
  v_add_f32_e32 v24, v24, v8
  v_add_f32_e32 v25, v25, v9
  v_add_f32_e32 v26, v26, v10
  v_add_f32_e32 v27, v27, v11
  s_branch .Ldhpo4_dstore
.Ldhpo4_nc1:
  s_cmp_eq_u32 s36, 1
  s_cbranch_scc0 .Ldhpo4_nc2
  v_add_f32_e32 v24, v24, v12
  v_add_f32_e32 v25, v25, v13
  v_add_f32_e32 v26, v26, v14
  v_add_f32_e32 v27, v27, v15
  s_branch .Ldhpo4_dstore
.Ldhpo4_nc2:
  s_cmp_eq_u32 s36, 2
  s_cbranch_scc0 .Ldhpo4_nc3
  v_add_f32_e32 v24, v24, v16
  v_add_f32_e32 v25, v25, v17
  v_add_f32_e32 v26, v26, v18
  v_add_f32_e32 v27, v27, v19
  s_branch .Ldhpo4_dstore
.Ldhpo4_nc3:
  v_add_f32_e32 v24, v24, v20
  v_add_f32_e32 v25, v25, v21
  v_add_f32_e32 v26, v26, v22
  v_add_f32_e32 v27, v27, v23

.Ldhpo4_dstore:
  global_store_b128 v2, v[24:27], s[16:17]
  s_add_u32  s12, s12, s23                ; p_va += nbp0
  s_addc_u32 s13, s13, 0
  s_add_u32  s14, s14, s25                ; c_va += nbc0
  s_addc_u32 s15, s15, 0
  s_add_u32  s16, s16, s28                ; dst_va += nbd1
  s_addc_u32 s17, s17, 0
  s_add_u32  s36, s36, 1
  s_branch .Ldhpo4_dloop

.Ldhpo4_done:
  s_endpgm
.end_kernel
)ASM";

    s += R"ASM(
.kernel conv_2d_dw_f32
  .workgroup_id x y z
  .vgprs 16
  .sgprs 56
  .lds 0
  .kernarg_size 88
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
  .arg by_value 48 4
  .arg by_value 52 4
  .arg by_value 56 4
  .arg by_value 60 4
  .arg by_value 64 4
  .arg by_value 68 4
  .arg by_value 72 4
  .arg by_value 76 4
  .arg by_value 80 4
  .arg by_value 84 4

  s_load_b128 s[8:11],  s[0:1], 0x00      ; src_va, knl_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; dst_va, src_w, src_h
  s_load_b128 s[16:19], s[0:1], 0x20      ; dst_w, dst_h, knl_w, knl_h
  s_load_b128 s[20:23], s[0:1], 0x30      ; channels, batch, stride_x, stride_y
  s_load_b128 s[24:27], s[0:1], 0x40      ; pad_x, pad_y, dil_x, dil_y
  s_load_b64  s[28:29], s[0:1], 0x50      ; knl_type, pad0
  s_waitcnt lgkmcnt(0)

  ; c = wg_x * 64 + tid
  s_lshl_b32       s30, s2, 6
  v_add_nc_u32_e32 v1, s30, v0
  v_cmp_gt_u32_e32 vcc_lo, s20, v1        ; c < channels
  s_and_saveexec_b32 s31, vcc_lo
  s_cbranch_execz .Lc2dw_exit

  ; Uniform plane sizes and base source coordinates
  s_mul_i32 s32, s14, s15                 ; src_plane = src_w * src_h
  s_mul_i32 s33, s16, s17                 ; dst_plane = dst_w * dst_h
  s_mul_i32 s34, s18, s19                 ; knl_plane = knl_w * knl_h
  s_mul_i32 s35, s3,  s22                 ; dst_x * stride_x
  s_sub_u32 s35, s35, s24                 ; sx_base = dst_x * stride_x - pad_x
  s_mul_i32 s36, s4,  s23                 ; dst_y * stride_y
  s_sub_u32 s36, s36, s25                 ; sy_base = dst_y * stride_y - pad_y
  s_mul_i32 s37, s4,  s16                 ; dst_y * dst_w
  s_add_u32 s37, s37, s3                  ; dst_xy = dst_y * dst_w + dst_x

  ; Per-channel offsets
  v_mul_lo_u32     v2, v1, s32            ; c * src_plane
  v_mul_lo_u32     v3, v1, s33            ; c * dst_plane
  v_add_nc_u32_e32 v3, s37, v3            ; c * dst_plane + dst_xy
  v_lshlrev_b32_e32 v3, 2, v3             ; dst_off_bytes
  v_mul_lo_u32     v4, v1, s34            ; c * knl_plane

  ; 64-bit batch byte strides
  s_mul_i32    s38, s20, s32
  s_mul_hi_u32 s39, s20, s32
  s_lshl_b32   s39, s39, 2
  s_lshr_b32   s40, s38, 30
  s_or_b32     s39, s39, s40
  s_lshl_b32   s38, s38, 2                ; src_batch_bytes = s[38:39]

  s_mul_i32    s40, s20, s33
  s_mul_hi_u32 s41, s20, s33
  s_lshl_b32   s41, s41, 2
  s_lshr_b32   s42, s40, 30
  s_or_b32     s41, s41, s42
  s_lshl_b32   s40, s40, 2                ; dst_batch_bytes = s[40:41]

  s_mov_b32 s42, 0                        ; b = 0
.Lc2dw_batch:
  v_mov_b32_e32 v5, 0                     ; sum = 0.0f
  s_mov_b32     s43, 0                    ; ky = 0
.Lc2dw_ky:
  s_cmp_lt_u32 s43, s19                   ; ky < knl_h
  s_cbranch_scc0 .Lc2dw_store
  s_mul_i32    s44, s43, s27              ; ky * dil_y
  s_add_u32    s44, s36, s44              ; sy = sy_base + ky * dil_y
  s_cmp_lt_u32 s44, s15                   ; 0 <= sy < src_h
  s_cbranch_scc0 .Lc2dw_ky_next
  s_mul_i32    s45, s44, s14              ; sy * src_w
  s_mul_i32    s46, s43, s18              ; ky * knl_w

  s_mov_b32 s47, 0                        ; kx = 0
.Lc2dw_kx:
  s_cmp_lt_u32 s47, s18                   ; kx < knl_w
  s_cbranch_scc0 .Lc2dw_ky_next
  s_mul_i32    s48, s47, s26              ; kx * dil_x
  s_add_u32    s48, s35, s48              ; sx = sx_base + kx * dil_x
  s_cmp_lt_u32 s48, s14                   ; 0 <= sx < src_w
  s_cbranch_scc0 .Lc2dw_kx_next

  s_add_u32         s49, s45, s48         ; sy * src_w + sx
  v_add_nc_u32_e32  v6, s49, v2           ; c * src_plane + sy*src_w + sx
  v_lshlrev_b32_e32 v6, 2, v6
  global_load_b32   v7, v6, s[8:9]        ; x

  s_add_u32         s50, s46, s47         ; ky * knl_w + kx
  v_add_nc_u32_e32  v8, s50, v4           ; c * knl_plane + ky*knl_w + kx
  s_cmp_eq_u32      s28, 0
  s_cbranch_scc1    .Lc2dw_kf32
  v_lshlrev_b32_e32 v8, 1, v8
  global_load_u16   v9, v8, s[10:11]
  s_waitcnt vmcnt(0)
  s_cmp_eq_u32      s28, 1
  s_cbranch_scc1    .Lc2dw_kf16
  v_lshlrev_b32_e32 v9, 16, v9            ; BF16 -> F32
  s_branch .Lc2dw_mac
.Lc2dw_kf16:
  v_cvt_f32_f16_e32 v9, v9                ; F16 -> F32
  s_branch .Lc2dw_mac
.Lc2dw_kf32:
  v_lshlrev_b32_e32 v8, 2, v8
  global_load_b32   v9, v8, s[10:11]
  s_waitcnt vmcnt(0)
.Lc2dw_mac:
  v_fmac_f32_e32 v5, v9, v7

.Lc2dw_kx_next:
  s_add_u32 s47, s47, 1
  s_branch .Lc2dw_kx
.Lc2dw_ky_next:
  s_add_u32 s43, s43, 1
  s_branch .Lc2dw_ky

.Lc2dw_store:
  global_store_b32 v3, v5, s[12:13]
  s_add_u32  s8,  s8,  s38
  s_addc_u32 s9,  s9,  s39
  s_add_u32  s12, s12, s40
  s_addc_u32 s13, s13, s41
  s_add_u32  s42, s42, 1
  s_cmp_lt_u32 s42, s21
  s_cbranch_scc1 .Lc2dw_batch

.Lc2dw_exit:
  s_endpgm
.end_kernel
)ASM";

    s += R"ASM(
.kernel conv_2d_dw_w_f32
  .workgroup_id x y z
  .vgprs 16
  .sgprs 56
  .lds 0
  .kernarg_size 88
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
  .arg by_value 48 4
  .arg by_value 52 4
  .arg by_value 56 4
  .arg by_value 60 4
  .arg by_value 64 4
  .arg by_value 68 4
  .arg by_value 72 4
  .arg by_value 76 4
  .arg by_value 80 4
  .arg by_value 84 4

  s_load_b128 s[8:11],  s[0:1], 0x00      ; src_va, knl_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; dst_va, src_w, src_h
  s_load_b128 s[16:19], s[0:1], 0x20      ; dst_w, dst_h, knl_w, knl_h
  s_load_b128 s[20:23], s[0:1], 0x30      ; channels, batch, stride_x, stride_y
  s_load_b128 s[24:27], s[0:1], 0x40      ; pad_x, pad_y, dil_x, dil_y
  s_load_b64  s[28:29], s[0:1], 0x50      ; knl_type, pad0
  s_waitcnt lgkmcnt(0)

  ; dst_x = wg_x * 64 + tid; dst_y = wg_y (s3); c = wg_z (s4)
  s_lshl_b32       s30, s2, 6
  v_add_nc_u32_e32 v1, s30, v0
  v_cmp_gt_u32_e32 vcc_lo, s16, v1        ; dst_x < dst_w
  s_and_saveexec_b32 s31, vcc_lo
  s_cbranch_execz .Lc2dww_exit

  ; Uniform plane sizes and channel/row offsets
  s_mul_i32 s32, s14, s15                 ; src_plane = src_w * src_h
  s_mul_i32 s33, s16, s17                 ; dst_plane = dst_w * dst_h
  s_mul_i32 s34, s18, s19                 ; knl_plane = knl_w * knl_h
  s_mul_i32 s36, s3,  s23                 ; dst_y * stride_y
  s_sub_u32 s36, s36, s25                 ; sy_base = dst_y * stride_y - pad_y
  s_mul_i32 s37, s4,  s33                 ; c * dst_plane
  s_mul_i32 s35, s3,  s16                 ; dst_y * dst_w
  s_add_u32 s37, s37, s35                 ; c * dst_plane + dst_y * dst_w
  s_mul_i32 s51, s4,  s32                 ; c * src_plane
  s_mul_i32 s52, s4,  s34                 ; c * knl_plane

  ; Per-lane sx_base = dst_x * stride_x - pad_x -> v2, dst_off_bytes -> v3
  v_mul_lo_u32        v2, v1, s22
  v_subrev_nc_u32_e32 v2, s24, v2
  v_add_nc_u32_e32  v3, s37, v1
  v_lshlrev_b32_e32 v3, 2, v3

  ; 64-bit batch byte strides
  s_mul_i32    s38, s20, s32
  s_mul_hi_u32 s39, s20, s32
  s_lshl_b32   s39, s39, 2
  s_lshr_b32   s40, s38, 30
  s_or_b32     s39, s39, s40
  s_lshl_b32   s38, s38, 2                ; src_batch_bytes = s[38:39]

  s_mul_i32    s40, s20, s33
  s_mul_hi_u32 s41, s20, s33
  s_lshl_b32   s41, s41, 2
  s_lshr_b32   s42, s40, 30
  s_or_b32     s41, s41, s42
  s_lshl_b32   s40, s40, 2                ; dst_batch_bytes = s[40:41]

  s_mov_b32 s42, 0                        ; b = 0
.Lc2dww_batch:
  v_mov_b32_e32 v5, 0                     ; sum = 0.0f
  s_mov_b32     s43, 0                    ; ky = 0
.Lc2dww_ky:
  s_cmp_lt_u32 s43, s19                   ; ky < knl_h
  s_cbranch_scc0 .Lc2dww_store
  s_mul_i32    s44, s43, s27              ; ky * dil_y
  s_add_u32    s44, s36, s44              ; sy = sy_base + ky * dil_y
  s_cmp_lt_u32 s44, s15                   ; 0 <= sy < src_h
  s_cbranch_scc0 .Lc2dww_ky_next
  s_mul_i32    s45, s44, s14              ; sy * src_w
  s_add_u32    s49, s51, s45              ; c * src_plane + sy * src_w
  s_mul_i32    s46, s43, s18              ; ky * knl_w
  s_add_u32    s46, s52, s46              ; c * knl_plane + ky * knl_w

  s_mov_b32 s47, 0                        ; kx = 0
.Lc2dww_kx:
  s_cmp_lt_u32 s47, s18                   ; kx < knl_w
  s_cbranch_scc0 .Lc2dww_ky_next
  s_mul_i32         s48, s47, s26         ; kx * dil_x
  v_add_nc_u32_e32  v6,  s48, v2          ; sx = sx_base + kx * dil_x
  v_cmp_gt_u32_e32  vcc_lo, s14, v6       ; 0 <= sx < src_w
  s_and_saveexec_b32 s54, vcc_lo
  s_cbranch_execz .Lc2dww_kx_skip

  v_add_nc_u32_e32  v6, s49, v6           ; c * src_plane + sy * src_w + sx
  v_lshlrev_b32_e32 v6, 2, v6
  global_load_b32   v7, v6, s[8:9]        ; coalesced x

  s_add_u32         s50, s46, s47         ; c * knl_plane + ky * knl_w + kx
  s_cmp_eq_u32      s28, 0
  s_cbranch_scc1    .Lc2dww_kf32
  s_lshl_b32        s50, s50, 1
  v_mov_b32_e32     v8, s50
  global_load_u16   v9, v8, s[10:11]
  s_waitcnt vmcnt(0)
  s_cmp_eq_u32      s28, 1
  s_cbranch_scc1    .Lc2dww_kf16
  v_lshlrev_b32_e32 v9, 16, v9            ; BF16 -> F32
  s_branch .Lc2dww_mac
.Lc2dww_kf16:
  v_cvt_f32_f16_e32 v9, v9                ; F16 -> F32
  s_branch .Lc2dww_mac
.Lc2dww_kf32:
  s_lshl_b32        s50, s50, 2
  v_mov_b32_e32     v8, s50
  global_load_b32   v9, v8, s[10:11]
  s_waitcnt vmcnt(0)
.Lc2dww_mac:
  v_fmac_f32_e32 v5, v9, v7

.Lc2dww_kx_skip:
  s_mov_b32 exec_lo, s54
  s_add_u32 s47, s47, 1
  s_branch .Lc2dww_kx
.Lc2dww_ky_next:
  s_add_u32 s43, s43, 1
  s_branch .Lc2dww_ky

.Lc2dww_store:
  global_store_b32 v3, v5, s[12:13]
  s_add_u32  s8,  s8,  s38
  s_addc_u32 s9,  s9,  s39
  s_add_u32  s12, s12, s40
  s_addc_u32 s13, s13, s41
  s_add_u32  s42, s42, 1
  s_cmp_lt_u32 s42, s21
  s_cbranch_scc1 .Lc2dww_batch

.Lc2dww_exit:
  s_endpgm
.end_kernel
)ASM";

    {
        auto emit_norm_cols = [&]() {
            char b[512];
            for (int c = 0; c < 4; ++c) {
                int r0 = 8 + c, r1 = 12 + c, r2 = 16 + c, r3 = 20 + c;
                std::snprintf(b, sizeof(b),
                    "  v_add_f32_e32 v4, s14, v%d\n"
                    "  v_add_f32_e32 v5, v%d, v%d\n"
                    "  v_add_f32_e32 v4, v4, v5\n"
                    "  v_add_f32_e32 v4, v4, v%d\n"
                    "  v_rcp_f32_e32 v4, v4\n"
                    "  v_mul_f32_e32 v%d, v%d, v4\n"
                    "  v_mul_f32_e32 v%d, v%d, v4\n"
                    "  v_mul_f32_e32 v%d, v%d, v4\n"
                    "  v_mul_f32_e32 v%d, v%d, v4\n",
                    r0, r1, r2, r3, r0, r0, r1, r1, r2, r2, r3, r3);
                s += b;
            }
        };
        auto emit_norm_rows = [&]() {
            char b[512];
            for (int r = 0; r < 4; ++r) {
                int c0 = 8 + 4 * r, c1 = c0 + 1, c2 = c0 + 2, c3 = c0 + 3;
                std::snprintf(b, sizeof(b),
                    "  v_add_f32_e32 v4, s14, v%d\n"
                    "  v_add_f32_e32 v5, v%d, v%d\n"
                    "  v_add_f32_e32 v4, v4, v5\n"
                    "  v_add_f32_e32 v4, v4, v%d\n"
                    "  v_rcp_f32_e32 v4, v4\n"
                    "  v_mul_f32_e32 v%d, v%d, v4\n"
                    "  v_mul_f32_e32 v%d, v%d, v4\n"
                    "  v_mul_f32_e32 v%d, v%d, v4\n"
                    "  v_mul_f32_e32 v%d, v%d, v4\n",
                    c0, c1, c2, c3, c0, c0, c1, c1, c2, c2, c3, c3);
                s += b;
            }
        };

        s += R"ASM(
.kernel dsv4_hc_comb_f32
  .workgroup_id x
  .vgprs 28
  .sgprs 36
  .kernarg_size 72
  .max_workgroup_size 64
  .arg by_value 0 72

  s_load_b128 s[4:7],   s[0:1], 0x00      ; mixes_va[4:5], scale_va[6:7]
  s_load_b128 s[8:11],  s[0:1], 0x10      ; base_va[8:9], dst_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x20      ; n_tokens(12), n_iter(13), eps(14), nbm0(15)
  s_load_b128 s[16:19], s[0:1], 0x30      ; nbm1(16), nbs0(17), nbb0(18), nbd0(19)
  s_load_b64  s[20:21], s[0:1], 0x40      ; nbd1(20), nbd2(21)
  v_lshl_add_u32 v1, s2, 6, v0            ; it = wg_x*64 + tid
  s_waitcnt lgkmcnt(0)

  v_cmp_gt_u32_e32 vcc_lo, s12, v1
  s_and_saveexec_b32 s22, vcc_lo
  s_cbranch_execz .Ldhc_done

  ; scale_comb = scale[2] -> s24
  s_lshl_b32 s23, s17, 1
  s_add_u32  s6,  s6,  s23
  s_addc_u32 s7,  s7,  0
  s_load_b32 s24, s[6:7], 0x0

  ; base_va += 8 * nbb0, mixes_va += 8 * nbm0
  s_lshl_b32 s23, s18, 3
  s_add_u32  s8,  s8,  s23
  s_addc_u32 s9,  s9,  0
  s_lshl_b32 s23, s15, 3
  s_add_u32  s4,  s4,  s23
  s_addc_u32 s5,  s5,  0
  s_waitcnt lgkmcnt(0)

  v_mul_lo_u32 v2, v1, s16                ; it * nbm1
)ASM";
        char b[1024];
        for (int isrc = 0; isrc < 4; ++isrc) {
            int r0 = 8 + 4 * isrc;
            for (int idst = 0; idst < 4; ++idst) {
                std::snprintf(b, sizeof(b),
                    "  s_load_b32 s%d, s[8:9], 0x0\n"
                    "  global_load_b32 v%d, v2, s[4:5]\n"
                    "  s_add_u32  s4, s4, s15\n"
                    "  s_addc_u32 s5, s5, 0\n"
                    "  s_add_u32  s8, s8, s18\n"
                    "  s_addc_u32 s9, s9, 0\n",
                    26 + idst, r0 + idst);
                s += b;
            }
            s += "  s_waitcnt vmcnt(0) lgkmcnt(0)\n";
            for (int idst = 0; idst < 4; ++idst) {
                std::snprintf(b, sizeof(b),
                    "  v_mul_f32_e32 v%d, s24, v%d\n"
                    "  v_add_f32_e32 v%d, s%d, v%d\n",
                    r0 + idst, r0 + idst, r0 + idst, 26 + idst, r0 + idst);
                s += b;
            }
            std::snprintf(b, sizeof(b),
                "  v_max_f32_e32 v4, v%d, v%d\n"
                "  v_max_f32_e32 v5, v%d, v%d\n"
                "  v_max_f32_e32 v4, v4, v5\n",
                r0, r0 + 1, r0 + 2, r0 + 3);
            s += b;
            for (int idst = 0; idst < 4; ++idst) {
                std::snprintf(b, sizeof(b),
                    "  v_sub_f32_e32 v%d, v%d, v4\n"
                    "  v_mul_f32_e32 v%d, 0x3fb8aa3b, v%d\n"
                    "  v_exp_f32_e32 v%d, v%d\n",
                    r0 + idst, r0 + idst, r0 + idst, r0 + idst, r0 + idst, r0 + idst);
                s += b;
            }
            std::snprintf(b, sizeof(b),
                "  v_add_f32_e32 v4, v%d, v%d\n"
                "  v_add_f32_e32 v5, v%d, v%d\n"
                "  v_add_f32_e32 v4, v4, v5\n"
                "  v_rcp_f32_e32 v4, v4\n",
                r0, r0 + 1, r0 + 2, r0 + 3);
            s += b;
            for (int idst = 0; idst < 4; ++idst) {
                std::snprintf(b, sizeof(b),
                    "  v_mul_f32_e32 v%d, v%d, v4\n"
                    "  v_add_f32_e32 v%d, s14, v%d\n",
                    r0 + idst, r0 + idst, r0 + idst, r0 + idst);
                s += b;
            }
        }
        emit_norm_cols();
        s += "  s_mov_b32 s25, 1\n.Ldhc_loop:\n  s_cmp_lt_u32 s25, s13\n  s_cbranch_scc0 .Ldhc_store\n";
        emit_norm_rows();
        emit_norm_cols();
        s += "  s_add_u32 s25, s25, 1\n  s_branch .Ldhc_loop\n.Ldhc_store:\n  v_mul_lo_u32 v3, v1, s21\n";
        for (int isrc = 0; isrc < 4; ++isrc) {
            int r0 = 8 + 4 * isrc;
            s += "  s_mov_b32 s26, s10\n  s_mov_b32 s27, s11\n";
            for (int idst = 0; idst < 4; ++idst) {
                std::snprintf(b, sizeof(b),
                    "  global_store_b32 v3, v%d, s[26:27]\n"
                    "  s_add_u32  s26, s26, s19\n"
                    "  s_addc_u32 s27, s27, 0\n",
                    r0 + idst);
                s += b;
            }
            if (isrc < 3) {
                s += "  s_add_u32  s10, s10, s20\n  s_addc_u32 s11, s11, 0\n";
            }
        }
        s += ".Ldhc_done:\n  s_endpgm\n.end_kernel\n";
    }

    // Fused GDN single-token conv step (kernel=4, state_cols=3, n_seqs=B >= 1):
    //   GET_ROWS(conv_states_all) + RESHAPE + TRANSPOSE + CONCAT + VIEW + CPY + SSM_CONV + SILU -> 1 kernel!
    // Grid = { div_ceil(C, 64), B, 1 }, WG = { 64, 1, 1 }, LDS = 0, VGPRs = 16, SGPRs = 28.
    // When rs_idx_va == 0 and wg_y (s3) > 0:
    //   state_nb1 (s17) = per-seq stride of states_va & dst_cell_va;
    //   pad (s19)       = per-seq stride of x_va; dst_va per-seq stride = C * 4.
    s += R"ASM(
.kernel gdn_conv_step4_silu_f32
  .workgroup_id x y
  .vgprs 16
  .sgprs 28
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 64
  .arg by_value 0 64

  s_load_b128 s[4:7],   s[0:1], 0x0       ; states_va[4:5], rs_idx_va[6:7]
  s_load_b128 s[8:11],  s[0:1], 0x10      ; x_va[8:9], w_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x20      ; dst_cell_va[12:13], dst_va[14:15]
  s_load_b128 s[16:19], s[0:1], 0x30      ; C(16), state_nb1(17), w_nb1(18), x_nb2(19)
  v_lshl_add_u32 v1, s2, 6, v0            ; c = wg_x * 64 + tid
  s_waitcnt lgkmcnt(0)

  v_cmp_gt_u32_e32 vcc_lo, s16, v1
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lgcs4_exit

  ; Coherently load rs_row = *(const int32_t *)rs_idx_va -> s20 (if rs_idx_va != 0)
  s_or_b32     s21, s6, s7
  s_cmp_eq_u32 s21, 0
  s_cbranch_scc1 .Lgcs4_direct
  v_mov_b32_e32   v2, 0
  global_load_b32 v2, v2, s[6:7]
  s_waitcnt vmcnt(0)
  v_readfirstlane_b32 s20, v2

  ; src_state = states_va + rs_row * state_nb1 -> s[4:5]
  s_mul_i32    s21, s20, s17
  s_mul_hi_u32 s22, s20, s17
  s_add_u32    s4,  s4,  s21
  s_addc_u32   s5,  s5,  s22
  s_branch .Lgcs4_ptrs_ok
.Lgcs4_direct:
  s_cmp_eq_u32 s3, 0
  s_cbranch_scc1 .Lgcs4_ptrs_ok
  ; Advance per-seq (wg_y = s3 > 0): states_va += s3 * s17, dst_cell_va += s3 * s17, x_va += s3 * s19, dst_va += s3 * C * 4
  s_mul_i32    s21, s3,  s17
  s_mul_hi_u32 s22, s3,  s17
  s_add_u32    s4,  s4,  s21
  s_addc_u32   s5,  s5,  s22
  s_add_u32    s12, s12, s21
  s_addc_u32   s13, s13, s22
  s_mul_i32    s21, s3,  s19
  s_mul_hi_u32 s22, s3,  s19
  s_add_u32    s8,  s8,  s21
  s_addc_u32   s9,  s9,  s22
  s_lshl_b32   s20, s16, 2
  s_mul_i32    s21, s3,  s20
  s_mul_hi_u32 s22, s3,  s20
  s_add_u32    s14, s14, s21
  s_addc_u32   s15, s15, s22
.Lgcs4_ptrs_ok:

  v_mul_lo_u32      v2, v1, 12            ; c * 12 (3 floats/ch in conv state)
  v_lshlrev_b32_e32 v3, 2,  v1            ; c * 4  (x & dst)
  v_mul_lo_u32      v4, v1, s18           ; c * w_nb1 (16 B/ch)

  global_load_b32   v5,      v2, s[4:5]
  global_load_b32   v6,      v2, s[4:5] offset:4
  global_load_b32   v7,      v2, s[4:5] offset:8
  global_load_b32   v8,      v3, s[8:9]
  global_load_b128  v[9:12], v4, s[10:11]
  s_waitcnt vmcnt(0)

  ; Store shifted state [old1, old2, x_new] -> dst_cell_va
  global_store_b32  v2, v6, s[12:13]
  global_store_b32  v2, v7, s[12:13] offset:4
  global_store_b32  v2, v8, s[12:13] offset:8

  ; 4-tap depthwise conv + SiLU
  v_mul_f32_e32  v13, v5, v9
  v_fmac_f32_e32 v13, v6, v10
  v_fmac_f32_e32 v13, v7, v11
  v_fmac_f32_e32 v13, v8, v12
  v_mul_f32_e32  v14, 0xbfb8aa3b, v13
  v_exp_f32_e32  v14, v14
  v_add_f32_e32  v14, 1.0, v14
  v_rcp_f32_e32  v14, v14
  v_mul_f32_e32  v13, v13, v14
  global_store_b32 v3, v13, s[14:15]
.Lgcs4_exit:
  s_endpgm
.end_kernel

.kernel gdn_conv_batch4_silu_f32
  .workgroup_id x y
  .vgprs 32
  .sgprs 32
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 64
  .arg by_value 0 64

  s_load_b128 s[4:7],   s[0:1], 0x0       ; states_va[4:5], x_nb1(6), dst_nb1(7)
  s_load_b128 s[8:11],  s[0:1], 0x10      ; x_va[8:9], w_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x20      ; dst_cell_va[12:13], dst_va[14:15]
  s_load_b128 s[16:19], s[0:1], 0x30      ; C(16), T(17), w_nb1(18), pad(19)
  v_lshl_add_u32 v1, s2, 6, v0            ; ch = wg_x * 64 + tid
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s20, s3, 5                 ; t0 = wg_y * 32
  s_cmp_ge_u32 s20, s17
  s_cbranch_scc1 .Lgcb4_exit
  s_add_u32    s21, s20, 32
  s_min_u32    s21, s21, s17              ; t_end = min(T, t0 + 32)

  v_cmp_gt_u32_e32 vcc_lo, s16, v1
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lgcb4_exit

  v_mul_lo_u32      v2, v1, 12            ; ch * 12 (state)
  v_lshlrev_b32_e32 v3, 2,  v1            ; ch * 4  (x & dst)
  v_mul_lo_u32      v13, v1, s18          ; ch * w_nb1
  global_load_b128  v[4:7], v13, s[10:11] ; w[0..3] (L2 cached across wg_y)

  ; Load initial 3 history elements [h0, h1, h2] into v8, v9, v10
  s_cmp_eq_u32 s20, 0
  s_cbranch_scc0 .Lgcb4_hist_x
  global_load_b32 v8,  v2, s[4:5] offset:0 slc
  global_load_b32 v9,  v2, s[4:5] offset:4 slc
  global_load_b32 v10, v2, s[4:5] offset:8 slc
  s_branch .Lgcb4_hist_dn
.Lgcb4_hist_x:
  s_sub_u32    s25, s20, 3                ; t0 - 3 (>= 29)
  s_mul_i32    s26, s25, s6
  s_mul_hi_u32 s27, s25, s6
  s_add_u32    s28, s8,  s26
  s_addc_u32   s29, s9,  s27
  global_load_b32 v8,  v3, s[28:29] slc
  s_add_u32    s28, s28, s6
  s_addc_u32   s29, s29, 0
  global_load_b32 v9,  v3, s[28:29] slc
  s_add_u32    s28, s28, s6
  s_addc_u32   s29, s29, 0
  global_load_b32 v10, v3, s[28:29] slc
  ; Advance x_va += t0 * x_nb1, dst_va += t0 * dst_nb1
  s_mul_i32    s26, s20, s6
  s_mul_hi_u32 s27, s20, s6
  s_add_u32    s8,  s8,  s26
  s_addc_u32   s9,  s9,  s27
  s_mul_i32    s26, s20, s7
  s_mul_hi_u32 s27, s20, s7
  s_add_u32    s14, s14, s26
  s_addc_u32   s15, s15, s27
.Lgcb4_hist_dn:

  ; Fast double-buffered 4-token software-pipelined path when full 32-token tile (t_end - t0 == 32)
  s_sub_u32    s22, s21, s20
  s_cmp_eq_u32 s22, 32
  s_cbranch_scc0 .Lgcb4_slow_wait

  ; Prefetch batch A (tokens 0..3) into v[11:14]
  global_load_b32 v11, v3, s[8:9] slc
  s_add_u32 s8, s8, s6
  s_addc_u32 s9, s9, 0
  global_load_b32 v12, v3, s[8:9] slc
  s_add_u32 s8, s8, s6
  s_addc_u32 s9, s9, 0
  global_load_b32 v13, v3, s[8:9] slc
  s_add_u32 s8, s8, s6
  s_addc_u32 s9, s9, 0
  global_load_b32 v14, v3, s[8:9] slc
  s_add_u32 s8, s8, s6
  s_addc_u32 s9, s9, 0

  ; 3 double-buffered pairs (tokens 0..23), then 1 final A step (24..27), then epilogue B (28..31)
  s_mov_b32 s22, 3
.Lgcb4_pipe_lp:
  ; Phase A: prefetch B (v[15:18]), wait vmcnt(4) for A (v[11:14]), compute+store A
  global_load_b32 v15, v3, s[8:9] slc
  s_add_u32 s8, s8, s6
  s_addc_u32 s9, s9, 0
  global_load_b32 v16, v3, s[8:9] slc
  s_add_u32 s8, s8, s6
  s_addc_u32 s9, s9, 0
  global_load_b32 v17, v3, s[8:9] slc
  s_add_u32 s8, s8, s6
  s_addc_u32 s9, s9, 0
  global_load_b32 v18, v3, s[8:9] slc
  s_add_u32 s8, s8, s6
  s_addc_u32 s9, s9, 0
  s_waitcnt vmcnt(4)

  v_mul_f32_e32  v19, v8,  v4
  v_mul_f32_e32  v20, v9,  v4
  v_mul_f32_e32  v21, v10, v4
  v_mul_f32_e32  v22, v11, v4
  v_fmac_f32_e32 v19, v9,  v5
  v_fmac_f32_e32 v20, v10, v5
  v_fmac_f32_e32 v21, v11, v5
  v_fmac_f32_e32 v22, v12, v5
  v_fmac_f32_e32 v19, v10, v6
  v_fmac_f32_e32 v20, v11, v6
  v_fmac_f32_e32 v21, v12, v6
  v_fmac_f32_e32 v22, v13, v6
  v_fmac_f32_e32 v19, v11, v7
  v_fmac_f32_e32 v20, v12, v7
  v_fmac_f32_e32 v21, v13, v7
  v_fmac_f32_e32 v22, v14, v7
  v_mul_f32_e32  v23, 0xbfb8aa3b, v19
  v_mul_f32_e32  v24, 0xbfb8aa3b, v20
  v_mul_f32_e32  v25, 0xbfb8aa3b, v21
  v_mul_f32_e32  v26, 0xbfb8aa3b, v22
  v_exp_f32_e32  v23, v23
  v_exp_f32_e32  v24, v24
  v_exp_f32_e32  v25, v25
  v_exp_f32_e32  v26, v26
  v_add_f32_e32  v23, 1.0, v23
  v_add_f32_e32  v24, 1.0, v24
  v_add_f32_e32  v25, 1.0, v25
  v_add_f32_e32  v26, 1.0, v26
  v_rcp_f32_e32  v23, v23
  v_rcp_f32_e32  v24, v24
  v_rcp_f32_e32  v25, v25
  v_rcp_f32_e32  v26, v26
  v_mul_f32_e32  v19, v19, v23
  v_mul_f32_e32  v20, v20, v24
  v_mul_f32_e32  v21, v21, v25
  v_mul_f32_e32  v22, v22, v26
  global_store_b32 v3, v19, s[14:15] slc
  s_add_u32 s14, s14, s7
  s_addc_u32 s15, s15, 0
  global_store_b32 v3, v20, s[14:15] slc
  s_add_u32 s14, s14, s7
  s_addc_u32 s15, s15, 0
  global_store_b32 v3, v21, s[14:15] slc
  s_add_u32 s14, s14, s7
  s_addc_u32 s15, s15, 0
  global_store_b32 v3, v22, s[14:15] slc
  s_add_u32 s14, s14, s7
  s_addc_u32 s15, s15, 0
  v_mov_b32_e32  v8,  v12
  v_mov_b32_e32  v9,  v13
  v_mov_b32_e32  v10, v14

  ; Phase B: prefetch next A (v[11:14]), wait vmcnt(4) for B (v[15:18]), compute+store B
  global_load_b32 v11, v3, s[8:9] slc
  s_add_u32 s8, s8, s6
  s_addc_u32 s9, s9, 0
  global_load_b32 v12, v3, s[8:9] slc
  s_add_u32 s8, s8, s6
  s_addc_u32 s9, s9, 0
  global_load_b32 v13, v3, s[8:9] slc
  s_add_u32 s8, s8, s6
  s_addc_u32 s9, s9, 0
  global_load_b32 v14, v3, s[8:9] slc
  s_add_u32 s8, s8, s6
  s_addc_u32 s9, s9, 0
  s_waitcnt vmcnt(4)

  v_mul_f32_e32  v19, v8,  v4
  v_mul_f32_e32  v20, v9,  v4
  v_mul_f32_e32  v21, v10, v4
  v_mul_f32_e32  v22, v15, v4
  v_fmac_f32_e32 v19, v9,  v5
  v_fmac_f32_e32 v20, v10, v5
  v_fmac_f32_e32 v21, v15, v5
  v_fmac_f32_e32 v22, v16, v5
  v_fmac_f32_e32 v19, v10, v6
  v_fmac_f32_e32 v20, v15, v6
  v_fmac_f32_e32 v21, v16, v6
  v_fmac_f32_e32 v22, v17, v6
  v_fmac_f32_e32 v19, v15, v7
  v_fmac_f32_e32 v20, v16, v7
  v_fmac_f32_e32 v21, v17, v7
  v_fmac_f32_e32 v22, v18, v7
  v_mul_f32_e32  v23, 0xbfb8aa3b, v19
  v_mul_f32_e32  v24, 0xbfb8aa3b, v20
  v_mul_f32_e32  v25, 0xbfb8aa3b, v21
  v_mul_f32_e32  v26, 0xbfb8aa3b, v22
  v_exp_f32_e32  v23, v23
  v_exp_f32_e32  v24, v24
  v_exp_f32_e32  v25, v25
  v_exp_f32_e32  v26, v26
  v_add_f32_e32  v23, 1.0, v23
  v_add_f32_e32  v24, 1.0, v24
  v_add_f32_e32  v25, 1.0, v25
  v_add_f32_e32  v26, 1.0, v26
  v_rcp_f32_e32  v23, v23
  v_rcp_f32_e32  v24, v24
  v_rcp_f32_e32  v25, v25
  v_rcp_f32_e32  v26, v26
  v_mul_f32_e32  v19, v19, v23
  v_mul_f32_e32  v20, v20, v24
  v_mul_f32_e32  v21, v21, v25
  v_mul_f32_e32  v22, v22, v26
  global_store_b32 v3, v19, s[14:15] slc
  s_add_u32 s14, s14, s7
  s_addc_u32 s15, s15, 0
  global_store_b32 v3, v20, s[14:15] slc
  s_add_u32 s14, s14, s7
  s_addc_u32 s15, s15, 0
  global_store_b32 v3, v21, s[14:15] slc
  s_add_u32 s14, s14, s7
  s_addc_u32 s15, s15, 0
  global_store_b32 v3, v22, s[14:15] slc
  s_add_u32 s14, s14, s7
  s_addc_u32 s15, s15, 0
  v_mov_b32_e32  v8,  v16
  v_mov_b32_e32  v9,  v17
  v_mov_b32_e32  v10, v18

  s_sub_u32    s22, s22, 1
  s_cmp_gt_u32 s22, 0
  s_cbranch_scc1 .Lgcb4_pipe_lp

  ; Final A (tokens 24..27) while prefetching final B (tokens 28..31)
  global_load_b32 v15, v3, s[8:9] slc
  s_add_u32 s8, s8, s6
  s_addc_u32 s9, s9, 0
  global_load_b32 v16, v3, s[8:9] slc
  s_add_u32 s8, s8, s6
  s_addc_u32 s9, s9, 0
  global_load_b32 v17, v3, s[8:9] slc
  s_add_u32 s8, s8, s6
  s_addc_u32 s9, s9, 0
  global_load_b32 v18, v3, s[8:9] slc
  s_waitcnt vmcnt(4)

  v_mul_f32_e32  v19, v8,  v4
  v_mul_f32_e32  v20, v9,  v4
  v_mul_f32_e32  v21, v10, v4
  v_mul_f32_e32  v22, v11, v4
  v_fmac_f32_e32 v19, v9,  v5
  v_fmac_f32_e32 v20, v10, v5
  v_fmac_f32_e32 v21, v11, v5
  v_fmac_f32_e32 v22, v12, v5
  v_fmac_f32_e32 v19, v10, v6
  v_fmac_f32_e32 v20, v11, v6
  v_fmac_f32_e32 v21, v12, v6
  v_fmac_f32_e32 v22, v13, v6
  v_fmac_f32_e32 v19, v11, v7
  v_fmac_f32_e32 v20, v12, v7
  v_fmac_f32_e32 v21, v13, v7
  v_fmac_f32_e32 v22, v14, v7
  v_mul_f32_e32  v23, 0xbfb8aa3b, v19
  v_mul_f32_e32  v24, 0xbfb8aa3b, v20
  v_mul_f32_e32  v25, 0xbfb8aa3b, v21
  v_mul_f32_e32  v26, 0xbfb8aa3b, v22
  v_exp_f32_e32  v23, v23
  v_exp_f32_e32  v24, v24
  v_exp_f32_e32  v25, v25
  v_exp_f32_e32  v26, v26
  v_add_f32_e32  v23, 1.0, v23
  v_add_f32_e32  v24, 1.0, v24
  v_add_f32_e32  v25, 1.0, v25
  v_add_f32_e32  v26, 1.0, v26
  v_rcp_f32_e32  v23, v23
  v_rcp_f32_e32  v24, v24
  v_rcp_f32_e32  v25, v25
  v_rcp_f32_e32  v26, v26
  v_mul_f32_e32  v19, v19, v23
  v_mul_f32_e32  v20, v20, v24
  v_mul_f32_e32  v21, v21, v25
  v_mul_f32_e32  v22, v22, v26
  global_store_b32 v3, v19, s[14:15] slc
  s_add_u32 s14, s14, s7
  s_addc_u32 s15, s15, 0
  global_store_b32 v3, v20, s[14:15] slc
  s_add_u32 s14, s14, s7
  s_addc_u32 s15, s15, 0
  global_store_b32 v3, v21, s[14:15] slc
  s_add_u32 s14, s14, s7
  s_addc_u32 s15, s15, 0
  global_store_b32 v3, v22, s[14:15] slc
  s_add_u32 s14, s14, s7
  s_addc_u32 s15, s15, 0
  v_mov_b32_e32  v8,  v12
  v_mov_b32_e32  v9,  v13
  v_mov_b32_e32  v10, v14

  ; Epilogue B (tokens 28..31)
  s_waitcnt vmcnt(0)
  v_mul_f32_e32  v19, v8,  v4
  v_mul_f32_e32  v20, v9,  v4
  v_mul_f32_e32  v21, v10, v4
  v_mul_f32_e32  v22, v15, v4
  v_fmac_f32_e32 v19, v9,  v5
  v_fmac_f32_e32 v20, v10, v5
  v_fmac_f32_e32 v21, v15, v5
  v_fmac_f32_e32 v22, v16, v5
  v_fmac_f32_e32 v19, v10, v6
  v_fmac_f32_e32 v20, v15, v6
  v_fmac_f32_e32 v21, v16, v6
  v_fmac_f32_e32 v22, v17, v6
  v_fmac_f32_e32 v19, v15, v7
  v_fmac_f32_e32 v20, v16, v7
  v_fmac_f32_e32 v21, v17, v7
  v_fmac_f32_e32 v22, v18, v7
  v_mul_f32_e32  v23, 0xbfb8aa3b, v19
  v_mul_f32_e32  v24, 0xbfb8aa3b, v20
  v_mul_f32_e32  v25, 0xbfb8aa3b, v21
  v_mul_f32_e32  v26, 0xbfb8aa3b, v22
  v_exp_f32_e32  v23, v23
  v_exp_f32_e32  v24, v24
  v_exp_f32_e32  v25, v25
  v_exp_f32_e32  v26, v26
  v_add_f32_e32  v23, 1.0, v23
  v_add_f32_e32  v24, 1.0, v24
  v_add_f32_e32  v25, 1.0, v25
  v_add_f32_e32  v26, 1.0, v26
  v_rcp_f32_e32  v23, v23
  v_rcp_f32_e32  v24, v24
  v_rcp_f32_e32  v25, v25
  v_rcp_f32_e32  v26, v26
  v_mul_f32_e32  v19, v19, v23
  v_mul_f32_e32  v20, v20, v24
  v_mul_f32_e32  v21, v21, v25
  v_mul_f32_e32  v22, v22, v26
  global_store_b32 v3, v19, s[14:15] slc
  s_add_u32 s14, s14, s7
  s_addc_u32 s15, s15, 0
  global_store_b32 v3, v20, s[14:15] slc
  s_add_u32 s14, s14, s7
  s_addc_u32 s15, s15, 0
  global_store_b32 v3, v21, s[14:15] slc
  s_add_u32 s14, s14, s7
  s_addc_u32 s15, s15, 0
  global_store_b32 v3, v22, s[14:15] slc
  v_mov_b32_e32  v8,  v16
  v_mov_b32_e32  v9,  v17
  v_mov_b32_e32  v10, v18
  s_branch .Lgcb4_done_loop

.Lgcb4_slow_wait:
  s_waitcnt vmcnt(0)
  s_mov_b32 s22, s20
.Lgcb4_loop:
  s_cmp_lt_u32 s22, s21
  s_cbranch_scc0 .Lgcb4_done_loop
  global_load_b32 v11, v3, s[8:9] slc
  s_waitcnt vmcnt(0)
  v_mul_f32_e32  v12, v8,  v4
  v_fmac_f32_e32 v12, v9,  v5
  v_fmac_f32_e32 v12, v10, v6
  v_fmac_f32_e32 v12, v11, v7
  v_mul_f32_e32  v13, 0xbfb8aa3b, v12
  v_exp_f32_e32  v13, v13
  v_add_f32_e32  v13, 1.0, v13
  v_rcp_f32_e32  v13, v13
  v_mul_f32_e32  v12, v12, v13
  global_store_b32 v3, v12, s[14:15] slc
  v_mov_b32_e32  v8,  v9
  v_mov_b32_e32  v9,  v10
  v_mov_b32_e32  v10, v11
  s_add_u32      s8,  s8,  s6
  s_addc_u32     s9,  s9,  0
  s_add_u32      s14, s14, s7
  s_addc_u32     s15, s15, 0
  s_add_u32      s22, s22, 1
  s_branch .Lgcb4_loop

.Lgcb4_done_loop:
  s_cmp_eq_u32 s21, s17
  s_cbranch_scc0 .Lgcb4_exit
  global_store_b32 v2, v8,  s[12:13] offset:0 slc
  global_store_b32 v2, v9,  s[12:13] offset:4 slc
  global_store_b32 v2, v10, s[12:13] offset:8 slc
.Lgcb4_exit:
  s_endpgm
.end_kernel

.kernel dsv4_hc_post_rms_2048_f32
  .workgroup_id x y
  .vgprs 32
  .sgprs 48
  .lds 32
  .kernarg_size 112
  .max_workgroup_size 256
  .arg by_value 0 112

  s_load_b128 s[4:7],   s[0:1], 0x00      ; x_va[4:5], r_va[6:7]
  s_load_b128 s[8:11],  s[0:1], 0x10      ; p_va[8:9], post_dst_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x20      ; w_va[12:13], norm_dst_va[14:15]
  s_load_b128 s[16:19], s[0:1], 0x30      ; f16_dst_va[16:17], eps(18), hc(19)
  s_load_b128 s[20:23], s[0:1], 0x40      ; nbx1(20), nbr1(21), nbr2(22), nbp0(23)
  s_load_b128 s[24:27], s[0:1], 0x50      ; nbp1(24), nbd1(25), nbd2(26), nb_w1(27)
  s_load_b128 s[28:31], s[0:1], 0x60      ; nbn1(28), nbn2(29), f16_nb1(30), f16_nb2(31)
  s_waitcnt lgkmcnt(0)

  ; s2 = stream s (0..hc-1), s3 = token t (0..T-1)
  s_mul_i32    s32, s3, s24
  s_mul_hi_u32 s33, s3, s24
  s_add_u32    s8,  s8, s32
  s_addc_u32   s9,  s9, s33
  s_mul_i32    s32, s2, s23
  s_mul_hi_u32 s33, s2, s23
  s_add_u32    s8,  s8, s32
  s_addc_u32   s9,  s9, s33
  s_load_b32   s36, s[8:9], 0x0           ; p_val = p[t, s]
  s_waitcnt lgkmcnt(0)
  s_bitcmp1_b32 s19, 31
  s_cbranch_scc1 .Lhpr2k_p_sig025
  s_bitcmp1_b32 s19, 30
  s_cbranch_scc0 .Lhpr2k_p_ok
  v_mov_b32_e32 v1, s36
  s_branch .Lhpr2k_p_sig
.Lhpr2k_p_sig025:
  v_mov_b32_e32 v1, s36
  v_mul_f32_e32 v1, 0x3e800000, v1        ; 0.25 * p
.Lhpr2k_p_sig:
  v_mul_f32_e32 v1, 0xbfb8aa3b, v1        ; -log2(e) * x
  v_exp_f32_e32 v1, v1
  v_add_f32_e32 v1, 1.0, v1
  v_rcp_f32_e32 v1, v1
  v_mul_f32_e32 v1, 2.0, v1               ; 2 * sigmoid(x)
  v_readfirstlane_b32 s36, v1
.Lhpr2k_p_ok:

  s_mul_i32    s32, s3, s20
  s_mul_hi_u32 s33, s3, s20
  s_add_u32    s4,  s4, s32
  s_addc_u32   s5,  s5, s33               ; x_va += t * nbx1

  s_mul_i32    s32, s3, s22
  s_mul_hi_u32 s33, s3, s22
  s_add_u32    s6,  s6, s32
  s_addc_u32   s7,  s7, s33
  s_mul_i32    s32, s2, s21
  s_mul_hi_u32 s33, s2, s21
  s_add_u32    s6,  s6, s32
  s_addc_u32   s7,  s7, s33               ; r_va += t*nbr2 + s*nbr1

  s_mul_i32    s32, s3, s26
  s_mul_hi_u32 s33, s3, s26
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33
  s_mul_i32    s32, s2, s25
  s_mul_hi_u32 s33, s2, s25
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33              ; post_dst_va += t*nbd2 + s*nbd1

  s_mul_i32    s32, s2, s27
  s_mul_hi_u32 s33, s2, s27
  s_add_u32    s12, s12, s32
  s_addc_u32   s13, s13, s33              ; w_va += s*nb_w1

  s_mul_i32    s32, s3, s29
  s_mul_hi_u32 s33, s3, s29
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33
  s_mul_i32    s32, s2, s28
  s_mul_hi_u32 s33, s2, s28
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33              ; norm_dst_va += t*nbn2 + s*nbn1

  v_lshlrev_b32_e32 v28, 4, v0            ; tid * 16
  v_add_nc_u32_e32  v29, 4096, v28        ; tid * 16 + 4096

  global_load_b128 v[4:7],   v28, s[6:7]  ; r[0..3]
  global_load_b128 v[8:11],  v29, s[6:7]  ; r[4..7]
  global_load_b128 v[12:15], v28, s[4:5]  ; x[0..3]
  global_load_b128 v[16:19], v29, s[4:5]  ; x[4..7]
  global_load_b128 v[20:23], v28, s[12:13] ; w[0..3]
  global_load_b128 v[24:27], v29, s[12:13] ; w[4..7]
  s_waitcnt vmcnt(2) lgkmcnt(0)

  v_fmac_f32_e32 v4,  s36, v12
  v_fmac_f32_e32 v5,  s36, v13
  v_fmac_f32_e32 v6,  s36, v14
  v_fmac_f32_e32 v7,  s36, v15
  v_fmac_f32_e32 v8,  s36, v16
  v_fmac_f32_e32 v9,  s36, v17
  v_fmac_f32_e32 v10, s36, v18
  v_fmac_f32_e32 v11, s36, v19
  global_store_b128 v28, v[4:7],  s[10:11]
  global_store_b128 v29, v[8:11], s[10:11]

  v_mul_f32_e32  v1, v4,  v4
  v_mul_f32_e32  v2, v5,  v5
  v_fmac_f32_e32 v1, v6,  v6
  v_fmac_f32_e32 v2, v7,  v7
  v_fmac_f32_e32 v1, v8,  v8
  v_fmac_f32_e32 v2, v9,  v9
  v_fmac_f32_e32 v1, v10, v10
  v_fmac_f32_e32 v2, v11, v11
  v_add_f32_e32  v1, v1,  v2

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

  v_and_b32_e32     v2, 31, v0
  v_lshrrev_b32_e32 v3, 5,  v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v2
  s_and_saveexec_b32 s34, vcc_lo
  s_cbranch_execz .Lhpr2k_wskip
  v_lshlrev_b32_e32 v3, 2, v3
  ds_store_b32 v3, v1
.Lhpr2k_wskip:
  s_mov_b32 exec_lo, s34
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_mov_b32_e32 v3, 0
  ds_load_b128  v[12:15], v3
  ds_load_b64   v[16:17], v3 offset:16
  s_waitcnt lgkmcnt(1)
  v_add_f32_e32 v12, v12, v13
  v_add_f32_e32 v14, v14, v15
  v_add_f32_e32 v1,  v12, v14
  ds_load_b64   v[12:13], v3 offset:24
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v16, v16, v17
  v_add_f32_e32 v12, v12, v13
  v_add_f32_e32 v16, v16, v12
  v_add_f32_e32 v1,  v1,  v16
  v_mul_f32_e32 v1,  0x3a000000, v1       ; * (1/2048)
  v_add_f32_e32 v1,  s18, v1
  v_rsq_f32_e32 v1,  v1

  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4,  v4,  v1
  v_mul_f32_e32 v5,  v5,  v1
  v_mul_f32_e32 v6,  v6,  v1
  v_mul_f32_e32 v7,  v7,  v1
  v_mul_f32_e32 v8,  v8,  v1
  v_mul_f32_e32 v9,  v9,  v1
  v_mul_f32_e32 v10, v10, v1
  v_mul_f32_e32 v11, v11, v1
  v_mul_f32_e32 v4,  v4,  v20
  v_mul_f32_e32 v5,  v5,  v21
  v_mul_f32_e32 v6,  v6,  v22
  v_mul_f32_e32 v7,  v7,  v23
  v_mul_f32_e32 v8,  v8,  v24
  v_mul_f32_e32 v9,  v9,  v25
  v_mul_f32_e32 v10, v10, v26
  v_mul_f32_e32 v11, v11, v27
  global_store_b128 v28, v[4:7],  s[14:15]
  global_store_b128 v29, v[8:11], s[14:15]

  s_or_b32     s34, s16, s17
  s_cmp_eq_u32 s34, 0
  s_cbranch_scc1 .Lhpr2k_done
  s_bitcmp1_b32 s30, 31
  s_cbranch_scc1 .Lhpr2k_q8_16
  s_mul_i32    s32, s3, s31
  s_mul_hi_u32 s33, s3, s31
  s_add_u32    s16, s16, s32
  s_addc_u32   s17, s17, s33
  s_mul_i32    s32, s2, s30
  s_mul_hi_u32 s33, s2, s30
  s_add_u32    s16, s16, s32
  s_addc_u32   s17, s17, s33
  v_cvt_pkrtz_f16_f32_e32 v4, v4, v5
  v_cvt_pkrtz_f16_f32_e32 v5, v6, v7
  v_cvt_pkrtz_f16_f32_e32 v6, v8, v9
  v_cvt_pkrtz_f16_f32_e32 v7, v10, v11
  v_lshlrev_b32_e32 v28, 3, v0
  v_add_nc_u32_e32  v29, 2048, v28
  global_store_b64 v28, v[4:5], s[16:17]
  global_store_b64 v29, v[6:7], s[16:17]
  s_branch .Lhpr2k_done

.Lhpr2k_q8_16:
  s_and_b32    s30, s30, 0x7fffffff       ; stream stride (3072 B for 128 Q8_16 blocks)
  s_mul_i32    s32, s3, s31
  s_mul_hi_u32 s33, s3, s31
  s_add_u32    s16, s16, s32
  s_addc_u32   s17, s17, s33
  s_mul_i32    s32, s2, s30
  s_mul_hi_u32 s33, s2, s30
  s_add_u32    s16, s16, s32
  s_addc_u32   s17, s17, s33
  v_lshrrev_b32_e32 v22, 2, v0            ; blk (0..63)
  v_mul_lo_u32      v22, v22, 24          ; blk * 24
  v_and_b32_e32     v23, 3, v0            ; sub (0..3)
  v_lshl_add_u32    v24, v23, 2, v22      ; blk * 24 + sub * 4
  ; First 1024 elems (v[4:7] -> blocks 0..63)
  v_and_b32_e32 v12, 0x7fffffff, v4
  v_and_b32_e32 v13, 0x7fffffff, v5
  v_max_f32_e32 v12, v12, v13
  v_and_b32_e32 v13, 0x7fffffff, v6
  v_and_b32_e32 v14, 0x7fffffff, v7
  v_max_f32_e32 v13, v13, v14
  v_max_f32_e32 v12, v12, v13
  v_add_f32_e32 v13, v4, v5
  v_add_f32_e32 v14, v6, v7
  v_add_f32_e32 v13, v13, v14
  ds_swizzle_b32 v14, v12 offset:0x041f
  ds_swizzle_b32 v15, v13 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v12, v12, v14
  v_add_f32_e32 v13, v13, v15
  ds_swizzle_b32 v14, v12 offset:0x081f
  ds_swizzle_b32 v15, v13 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v12, v12, v14
  v_add_f32_e32 v13, v13, v15
  v_rcp_f32_e32     v14, v12
  v_mul_f32_e32     v14, 0x42fe0000, v14
  v_cmp_lt_f32_e32  vcc_lo, 0, v12
  v_cndmask_b32_e32 v14, 0, v14, vcc_lo
  v_mul_f32_e32     v16, 0x3c010204, v12
  v_mul_f32_e32     v17, 0x3e800000, v13
  v_mul_f32_e32     v20, v4, v14
  v_rndne_f32_e32   v20, v20
  v_cvt_i32_f32_e32 v20, v20
  v_and_b32_e32     v20, 0xff, v20
  v_mul_f32_e32     v21, v5, v14
  v_rndne_f32_e32   v21, v21
  v_cvt_i32_f32_e32 v21, v21
  v_and_b32_e32     v21, 0xff, v21
  v_lshl_or_b32     v20, v21, 8, v20
  v_mul_f32_e32     v21, v6, v14
  v_rndne_f32_e32   v21, v21
  v_cvt_i32_f32_e32 v21, v21
  v_and_b32_e32     v21, 0xff, v21
  v_lshl_or_b32     v20, v21, 16, v20
  v_mul_f32_e32     v21, v7, v14
  v_rndne_f32_e32   v21, v21
  v_cvt_i32_f32_e32 v21, v21
  v_and_b32_e32     v21, 0xff, v21
  v_lshl_or_b32     v20, v21, 24, v20
  global_store_b32  v24, v20, s[16:17]
  v_cmp_eq_u32_e32  vcc_lo, 0, v23
  s_and_saveexec_b32 s34, vcc_lo
  global_store_b64  v22, v[16:17], s[16:17] offset:16
  s_mov_b32         exec_lo, s34
  ; Second 1024 elems (v[8:11] -> blocks 64..127, offset:+1536)
  v_and_b32_e32 v12, 0x7fffffff, v8
  v_and_b32_e32 v13, 0x7fffffff, v9
  v_max_f32_e32 v12, v12, v13
  v_and_b32_e32 v13, 0x7fffffff, v10
  v_and_b32_e32 v14, 0x7fffffff, v11
  v_max_f32_e32 v13, v13, v14
  v_max_f32_e32 v12, v12, v13
  v_add_f32_e32 v13, v8, v9
  v_add_f32_e32 v14, v10, v11
  v_add_f32_e32 v13, v13, v14
  ds_swizzle_b32 v14, v12 offset:0x041f
  ds_swizzle_b32 v15, v13 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v12, v12, v14
  v_add_f32_e32 v13, v13, v15
  ds_swizzle_b32 v14, v12 offset:0x081f
  ds_swizzle_b32 v15, v13 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v12, v12, v14
  v_add_f32_e32 v13, v13, v15
  v_rcp_f32_e32     v14, v12
  v_mul_f32_e32     v14, 0x42fe0000, v14
  v_cmp_lt_f32_e32  vcc_lo, 0, v12
  v_cndmask_b32_e32 v14, 0, v14, vcc_lo
  v_mul_f32_e32     v16, 0x3c010204, v12
  v_mul_f32_e32     v17, 0x3e800000, v13
  v_mul_f32_e32     v20, v8, v14
  v_rndne_f32_e32   v20, v20
  v_cvt_i32_f32_e32 v20, v20
  v_and_b32_e32     v20, 0xff, v20
  v_mul_f32_e32     v21, v9, v14
  v_rndne_f32_e32   v21, v21
  v_cvt_i32_f32_e32 v21, v21
  v_and_b32_e32     v21, 0xff, v21
  v_lshl_or_b32     v20, v21, 8, v20
  v_mul_f32_e32     v21, v10, v14
  v_rndne_f32_e32   v21, v21
  v_cvt_i32_f32_e32 v21, v21
  v_and_b32_e32     v21, 0xff, v21
  v_lshl_or_b32     v20, v21, 16, v20
  v_mul_f32_e32     v21, v11, v14
  v_rndne_f32_e32   v21, v21
  v_cvt_i32_f32_e32 v21, v21
  v_and_b32_e32     v21, 0xff, v21
  v_lshl_or_b32     v20, v21, 24, v20
  global_store_b32  v24, v20, s[16:17] offset:1536
  v_cmp_eq_u32_e32  vcc_lo, 0, v23
  s_and_saveexec_b32 s34, vcc_lo
  global_store_b64  v22, v[16:17], s[16:17] offset:1552
  s_mov_b32         exec_lo, s34
.Lhpr2k_done:
  s_endpgm
.end_kernel

; =========================================================================
; dsv4_hc_post_rms_2048_4s_q8_32_f16n: Single-WG-per-token 4-stream fused
;   HC_POST(F32) + RMSNorm(2048) -> F16 norm_dst + inline Q8_32 (36B/32)
;   Uses ka_dsv4_hc_post_rms_t (112B), grid = { n_tokens, 1, 1 }, wg = 256
;   norm_dst_va = F16 [2048, 4, T], f16_dst_va = Q8_32 [64*36, 4, T]
; =========================================================================
.kernel dsv4_hc_post_rms_2048_4s_q8_32_f16n
  .workgroup_id x
  .vgprs 40
  .sgprs 64
  .lds 32
  .kernarg_size 112
  .max_workgroup_size 256
  .arg by_value 0 112

  s_load_b128 s[4:7],   s[0:1], 0x00      ; x_va[4:5], r_va[6:7]
  s_load_b128 s[8:11],  s[0:1], 0x10      ; p_va[8:9], post_dst_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x20      ; w_va[12:13], norm_dst_va[14:15] (F16)
  s_load_b128 s[16:19], s[0:1], 0x30      ; q8_va[16:17], eps(18), hc(19)
  s_load_b128 s[20:23], s[0:1], 0x40      ; nbx1(20), nbr1(21), nbr2(22), nbp0(23)
  s_load_b128 s[24:27], s[0:1], 0x50      ; nbp1(24), nbd1(25), nbd2(26), nb_w1(27)
  s_load_b128 s[28:31], s[0:1], 0x60      ; nbn1(28), nbn2(29), q8_nb1(30), q8_nb2(31)
  s_waitcnt lgkmcnt(0)

  ; s2 = token t (0..T-1). Load p[t, 0..3] into s[52:55]
  s_mul_i32    s32, s2, s24
  s_mul_hi_u32 s33, s2, s24
  s_add_u32    s8,  s8, s32
  s_addc_u32   s9,  s9, s33
  s_load_b32   s52, s[8:9], 0x0
  s_add_u32    s8,  s8, s23
  s_addc_u32   s9,  s9, 0
  s_load_b32   s53, s[8:9], 0x0
  s_add_u32    s8,  s8, s23
  s_addc_u32   s9,  s9, 0
  s_load_b32   s54, s[8:9], 0x0
  s_add_u32    s8,  s8, s23
  s_addc_u32   s9,  s9, 0
  s_load_b32   s55, s[8:9], 0x0

  ; Advance base pointers by token t (s2)
  s_mul_i32    s32, s2, s20
  s_mul_hi_u32 s33, s2, s20
  s_add_u32    s4,  s4, s32
  s_addc_u32   s5,  s5, s33
  s_mul_i32    s32, s2, s22
  s_mul_hi_u32 s33, s2, s22
  s_add_u32    s6,  s6, s32
  s_addc_u32   s7,  s7, s33
  s_mul_i32    s32, s2, s26
  s_mul_hi_u32 s33, s2, s26
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33
  s_mul_i32    s32, s2, s29
  s_mul_hi_u32 s33, s2, s29
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33
  s_mul_i32    s32, s2, s31
  s_mul_hi_u32 s33, s2, s31
  s_add_u32    s16, s16, s32
  s_addc_u32   s17, s17, s33

  v_lshlrev_b32_e32 v28, 4,    v0         ; tid * 16 (F32 lo)
  v_add_nc_u32_e32  v29, 4096, v28        ; tid * 16 + 4096 (F32 hi)
  v_lshlrev_b32_e32 v30, 3,    v0         ; tid * 8 (F16 lo)
  v_add_nc_u32_e32  v31, 2048, v30        ; tid * 8 + 2048 (F16 hi)
  v_lshrrev_b32_e32 v1,  3,    v0         ; blk (0..31)
  v_and_b32_e32     v2,  7,    v0         ; sub (0..7)
  v_cmp_eq_u32_e32  vcc_lo, 0, v2
  s_mov_b32         s42, vcc_lo           ; sub == 0 mask
  v_mul_lo_u32      v33, v1,   36         ; blk * 36 (lo d at +32)
  v_lshl_add_u32    v32, v2,   2, v33     ; blk*36 + sub*4 (lo qs)
  v_add_nc_u32_e32  v35, 1152, v33        ; (blk+32)*36 (hi d at +32)
  v_add_nc_u32_e32  v34, 1152, v32        ; (blk+32)*36 + sub*4 (hi qs)
  v_and_b32_e32     v1,  31,   v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v1
  s_mov_b32         s43, vcc_lo           ; lane == 0 mask
  v_lshrrev_b32_e32 v36, 5,    v0
  v_lshlrev_b32_e32 v36, 2,    v36        ; wave_id * 4
  s_mov_b32         s44, -127

  ; Load x[t] ONCE into v[20:27]
  global_load_b128 v[20:23], v28, s[4:5]
  global_load_b128 v[24:27], v29, s[4:5]
  s_mov_b32 s40, 0                        ; stream s = 0..3
  s_waitcnt lgkmcnt(0)                    ; p[t, 0..3] ready

.Lhpr4q32_loop:
  s_cmp_eq_u32 s40, 0
  s_cselect_b32 s36, s52, s53
  s_cmp_eq_u32 s40, 2
  s_cselect_b32 s36, s54, s36
  s_cmp_eq_u32 s40, 3
  s_cselect_b32 s36, s55, s36
  s_bitcmp1_b32 s19, 31
  s_cbranch_scc1 .Lhpr4q32_p_sig025
  s_bitcmp1_b32 s19, 30
  s_cbranch_scc0 .Lhpr4q32_p_ok
  v_mov_b32_e32 v1, s36
  s_branch .Lhpr4q32_p_sig
.Lhpr4q32_p_sig025:
  v_mov_b32_e32 v1, s36
  v_mul_f32_e32 v1, 0x3e800000, v1
.Lhpr4q32_p_sig:
  v_mul_f32_e32 v1, 0xbfb8aa3b, v1
  v_exp_f32_e32 v1, v1
  v_add_f32_e32 v1, 1.0, v1
  v_rcp_f32_e32 v1, v1
  v_mul_f32_e32 v1, 2.0, v1
  v_readfirstlane_b32 s36, v1
  s_waitcnt_depctr depctr_va_sdst(0)
.Lhpr4q32_p_ok:

  global_load_b128 v[12:15], v28, s[12:13] ; w[0..3]
  global_load_b128 v[16:19], v29, s[12:13] ; w[4..7]
  s_bitcmp1_b32 s19, 28                   ; r_is_f16?
  s_cbranch_scc1 .Lhpr4q32_rf16
  global_load_b128 v[4:7],   v28, s[6:7]  ; r_f32[0..3]
  global_load_b128 v[8:11],  v29, s[6:7]  ; r_f32[4..7]
  s_waitcnt vmcnt(0)
  s_branch .Lhpr4q32_rok
.Lhpr4q32_rf16:
  global_load_b64  v[4:5],   v30, s[6:7]  ; r_f16[0..3]
  global_load_b64  v[8:9],   v31, s[6:7]  ; r_f16[4..7]
  s_waitcnt vmcnt(0)
  v_lshrrev_b32_e32 v7,  16, v5
  v_cvt_f32_f16_e32 v7,  v7
  v_cvt_f32_f16_e32 v6,  v5
  v_lshrrev_b32_e32 v5,  16, v4
  v_cvt_f32_f16_e32 v5,  v5
  v_cvt_f32_f16_e32 v4,  v4
  v_lshrrev_b32_e32 v11, 16, v9
  v_cvt_f32_f16_e32 v11, v11
  v_cvt_f32_f16_e32 v10, v9
  v_lshrrev_b32_e32 v9,  16, v8
  v_cvt_f32_f16_e32 v9,  v9
  v_cvt_f32_f16_e32 v8,  v8
.Lhpr4q32_rok:

  v_fmac_f32_e32 v4,  s36, v20
  v_fmac_f32_e32 v5,  s36, v21
  v_fmac_f32_e32 v6,  s36, v22
  v_fmac_f32_e32 v7,  s36, v23
  v_fmac_f32_e32 v8,  s36, v24
  v_fmac_f32_e32 v9,  s36, v25
  v_fmac_f32_e32 v10, s36, v26
  v_fmac_f32_e32 v11, s36, v27
  s_bitcmp1_b32 s19, 29                   ; post_is_f16?
  s_cbranch_scc1 .Lhpr4q32_pf16
  global_store_b128 v28, v[4:7],  s[10:11]
  global_store_b128 v29, v[8:11], s[10:11]
  s_branch .Lhpr4q32_pok
.Lhpr4q32_pf16:
  v_cvt_pkrtz_f16_f32_e32 v1,  v4,  v5
  v_cvt_pkrtz_f16_f32_e32 v2,  v6,  v7
  v_cvt_pkrtz_f16_f32_e32 v38, v8,  v9
  v_cvt_pkrtz_f16_f32_e32 v39, v10, v11
  global_store_b64 v30, v[1:2],   s[10:11]
  global_store_b64 v31, v[38:39], s[10:11]
.Lhpr4q32_pok:

  v_mul_f32_e32  v1, v4,  v4
  v_mul_f32_e32  v2, v5,  v5
  v_fmac_f32_e32 v1, v6,  v6
  v_fmac_f32_e32 v2, v7,  v7
  v_fmac_f32_e32 v1, v8,  v8
  v_fmac_f32_e32 v2, v9,  v9
  v_fmac_f32_e32 v1, v10, v10
  v_fmac_f32_e32 v2, v11, v11
  v_add_f32_e32  v1, v1,  v2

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

  s_and_saveexec_b32 s34, s43
  s_cbranch_execz .Lhpr4q32_wsk
  ds_store_b32 v36, v1
.Lhpr4q32_wsk:
  s_mov_b32 exec_lo, s34
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_mov_b32_e32 v3, 0
  ds_load_b128  v[0:3],   v3
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v0,  v0, v1
  v_add_f32_e32 v2,  v2, v3
  v_add_f32_e32 v37, v0, v2
  v_mov_b32_e32 v3, 16
  ds_load_b128  v[0:3],   v3
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v0, v0, v1
  v_add_f32_e32 v2, v2, v3
  v_add_f32_e32 v1, v0, v2
  v_add_f32_e32 v1, v37, v1
  v_mul_f32_e32 v1, 0x3a000000, v1        ; * (1/2048)
  v_add_f32_e32 v1, s18, v1
  v_rsq_f32_e32 v1, v1

  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4,  v4,  v1
  v_mul_f32_e32 v5,  v5,  v1
  v_mul_f32_e32 v6,  v6,  v1
  v_mul_f32_e32 v7,  v7,  v1
  v_mul_f32_e32 v8,  v8,  v1
  v_mul_f32_e32 v9,  v9,  v1
  v_mul_f32_e32 v10, v10, v1
  v_mul_f32_e32 v11, v11, v1
  v_mul_f32_e32 v4,  v4,  v12
  v_mul_f32_e32 v5,  v5,  v13
  v_mul_f32_e32 v6,  v6,  v14
  v_mul_f32_e32 v7,  v7,  v15
  v_mul_f32_e32 v8,  v8,  v16
  v_mul_f32_e32 v9,  v9,  v17
  v_mul_f32_e32 v10, v10, v18
  v_mul_f32_e32 v11, v11, v19

  ; Write F16 norm_dst
  v_cvt_pkrtz_f16_f32_e32 v12, v4,  v5
  v_cvt_pkrtz_f16_f32_e32 v13, v6,  v7
  v_cvt_pkrtz_f16_f32_e32 v14, v8,  v9
  v_cvt_pkrtz_f16_f32_e32 v15, v10, v11
  global_store_b64 v30, v[12:13], s[14:15]
  global_store_b64 v31, v[14:15], s[14:15]

  s_or_b32 s34, s16, s17
  s_cmp_eq_u32 s34, 0
  s_cbranch_scc1 .Lhpr4q32_q8skip

  ; Inline Q8_32 quantize lo block (v[4:7], 8 lanes = 32 floats)
  v_and_b32_e32 v16, 0x7fffffff, v4
  v_and_b32_e32 v17, 0x7fffffff, v5
  v_max_f32_e32 v16, v16, v17
  v_and_b32_e32 v17, 0x7fffffff, v6
  v_max_f32_e32 v16, v16, v17
  v_and_b32_e32 v17, 0x7fffffff, v7
  v_max_f32_e32 v16, v16, v17
  v_max_f32_dpp v16, v16, v16 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v16, v16, v16 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v16, v16, v16 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_rcp_f32_e32     v17, v16
  v_mul_f32_e32     v17, 0x42fe0000, v17
  v_cmp_lt_f32_e32  vcc_lo, 0, v16
  v_cndmask_b32_e32 v17, 0, v17, vcc_lo
  v_mul_f32_e32     v18, 0x3c010204, v16
  v_mul_f32_e32     v4, v4, v17
  v_rndne_f32_e32   v4, v4
  v_cvt_i32_f32_e32 v4, v4
  v_max_i32_e32     v4, s44, v4
  v_min_i32_e32     v4, 127, v4
  v_and_b32_e32     v4, 0xff, v4
  v_mul_f32_e32     v5, v5, v17
  v_rndne_f32_e32   v5, v5
  v_cvt_i32_f32_e32 v5, v5
  v_max_i32_e32     v5, s44, v5
  v_min_i32_e32     v5, 127, v5
  v_and_b32_e32     v5, 0xff, v5
  v_lshl_or_b32     v4, v5, 8, v4
  v_mul_f32_e32     v6, v6, v17
  v_rndne_f32_e32   v6, v6
  v_cvt_i32_f32_e32 v6, v6
  v_max_i32_e32     v6, s44, v6
  v_min_i32_e32     v6, 127, v6
  v_and_b32_e32     v6, 0xff, v6
  v_lshl_or_b32     v4, v6, 16, v4
  v_mul_f32_e32     v7, v7, v17
  v_rndne_f32_e32   v7, v7
  v_cvt_i32_f32_e32 v7, v7
  v_max_i32_e32     v7, s44, v7
  v_min_i32_e32     v7, 127, v7
  v_and_b32_e32     v7, 0xff, v7
  v_lshl_or_b32     v4, v7, 24, v4
  global_store_b32  v32, v4, s[16:17]
  s_and_saveexec_b32 s34, s42
  global_store_b32  v33, v18, s[16:17] offset:32
  s_mov_b32 exec_lo, s34

  ; Inline Q8_32 quantize hi block (v[8:11], 8 lanes = 32 floats)
  v_and_b32_e32 v16, 0x7fffffff, v8
  v_and_b32_e32 v17, 0x7fffffff, v9
  v_max_f32_e32 v16, v16, v17
  v_and_b32_e32 v17, 0x7fffffff, v10
  v_max_f32_e32 v16, v16, v17
  v_and_b32_e32 v17, 0x7fffffff, v11
  v_max_f32_e32 v16, v16, v17
  v_max_f32_dpp v16, v16, v16 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v16, v16, v16 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v16, v16, v16 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_rcp_f32_e32     v17, v16
  v_mul_f32_e32     v17, 0x42fe0000, v17
  v_cmp_lt_f32_e32  vcc_lo, 0, v16
  v_cndmask_b32_e32 v17, 0, v17, vcc_lo
  v_mul_f32_e32     v18, 0x3c010204, v16
  v_mul_f32_e32     v8, v8, v17
  v_rndne_f32_e32   v8, v8
  v_cvt_i32_f32_e32 v8, v8
  v_max_i32_e32     v8, s44, v8
  v_min_i32_e32     v8, 127, v8
  v_and_b32_e32     v8, 0xff, v8
  v_mul_f32_e32     v9, v9, v17
  v_rndne_f32_e32   v9, v9
  v_cvt_i32_f32_e32 v9, v9
  v_max_i32_e32     v9, s44, v9
  v_min_i32_e32     v9, 127, v9
  v_and_b32_e32     v9, 0xff, v9
  v_lshl_or_b32     v8, v9, 8, v8
  v_mul_f32_e32     v10, v10, v17
  v_rndne_f32_e32   v10, v10
  v_cvt_i32_f32_e32 v10, v10
  v_max_i32_e32     v10, s44, v10
  v_min_i32_e32     v10, 127, v10
  v_and_b32_e32     v10, 0xff, v10
  v_lshl_or_b32     v8, v10, 16, v8
  v_mul_f32_e32     v11, v11, v17
  v_rndne_f32_e32   v11, v11
  v_cvt_i32_f32_e32 v11, v11
  v_max_i32_e32     v11, s44, v11
  v_min_i32_e32     v11, 127, v11
  v_and_b32_e32     v11, 0xff, v11
  v_lshl_or_b32     v8, v11, 24, v8
  global_store_b32  v34, v8, s[16:17]
  s_and_saveexec_b32 s34, s42
  global_store_b32  v35, v18, s[16:17] offset:32
  s_mov_b32 exec_lo, s34

.Lhpr4q32_q8skip:
  s_add_u32 s40, s40, 1
  s_cmp_lt_u32 s40, 4
  s_cbranch_scc0 .Lhpr4q32_done
  s_add_u32  s6,  s6,  s21
  s_addc_u32 s7,  s7,  0
  s_add_u32  s10, s10, s25
  s_addc_u32 s11, s11, 0
  s_add_u32  s12, s12, s27
  s_addc_u32 s13, s13, 0
  s_add_u32  s14, s14, s28
  s_addc_u32 s15, s15, 0
  s_add_u32  s16, s16, s30
  s_addc_u32 s17, s17, 0
  s_barrier
  s_branch .Lhpr4q32_loop
.Lhpr4q32_done:
  s_endpgm
.end_kernel

; =========================================================================
; dsv4_hc_post_rms_shexp_f32_2048_4s_q8_32_f16n: Single-WG-per-token 4-stream
;   fused shexp_gate_mul_add(wg_f32) + HC_POST + RMSNorm(2048) -> F16/F32 norm
;   + optional inline Q8_32 (36B/32). Uses ka_dsv4_hc_post_rms_shexp_t (160B).
;   hc flags: bit 27 = norm_is_f32, bit 28 = r_is_f16, bit 29 = post_is_f16
; =========================================================================
.kernel dsv4_hc_post_rms_shexp_f32_2048_4s_q8_32_f16n
  .workgroup_id x
  .vgprs 40
  .sgprs 72
  .lds 32
  .kernarg_size 160
  .max_workgroup_size 256
  .arg by_value 0 160

  s_load_b128 s[4:7],   s[0:1], 0x00      ; x_va(unused)[4:5], r_va[6:7]
  s_load_b128 s[8:11],  s[0:1], 0x10      ; p_va[8:9], post_dst_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x20      ; w_va[12:13], norm_dst_va[14:15]
  s_load_b128 s[16:19], s[0:1], 0x30      ; q8_va[16:17], eps(18), hc(19)
  s_load_b128 s[20:23], s[0:1], 0x40      ; nbx1(20), nbr1(21), nbr2(22), nbp0(23)
  s_load_b128 s[24:27], s[0:1], 0x50      ; nbp1(24), nbd1(25), nbd2(26), nb_w1(27)
  s_load_b128 s[28:31], s[0:1], 0x60      ; nbn1(28), nbn2(29), q8_nb1(30), q8_nb2(31)
  s_load_b128 s[48:51], s[0:1], 0x70      ; wg_va[48:49], cur_va[50:51]
  s_load_b128 s[56:59], s[0:1], 0x80      ; sh_va[56:57], moe_va[58:59]
  s_load_b128 s[60:63], s[0:1], 0x90      ; cur_nb1(60), sh_nb1(61), moe_nb1(62), pad0(63)
  s_waitcnt lgkmcnt(0)

  ; Load p[t, 0..3] into s[52:55]
  s_mul_i32    s32, s2, s24
  s_mul_hi_u32 s33, s2, s24
  s_add_u32    s8,  s8, s32
  s_addc_u32   s9,  s9, s33
  s_load_b32   s52, s[8:9], 0x0
  s_add_u32    s8,  s8, s23
  s_addc_u32   s9,  s9, 0
  s_load_b32   s53, s[8:9], 0x0
  s_add_u32    s8,  s8, s23
  s_addc_u32   s9,  s9, 0
  s_load_b32   s54, s[8:9], 0x0
  s_add_u32    s8,  s8, s23
  s_addc_u32   s9,  s9, 0
  s_load_b32   s55, s[8:9], 0x0

  ; Advance pointers by token t (s2)
  s_mul_i32    s32, s2, s22
  s_mul_hi_u32 s33, s2, s22
  s_add_u32    s6,  s6, s32
  s_addc_u32   s7,  s7, s33
  s_mul_i32    s32, s2, s26
  s_mul_hi_u32 s33, s2, s26
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33
  s_mul_i32    s32, s2, s29
  s_mul_hi_u32 s33, s2, s29
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33
  s_mul_i32    s32, s2, s31
  s_mul_hi_u32 s33, s2, s31
  s_add_u32    s16, s16, s32
  s_addc_u32   s17, s17, s33
  s_mul_i32    s32, s2, s60
  s_mul_hi_u32 s33, s2, s60
  s_add_u32    s50, s50, s32
  s_addc_u32   s51, s51, s33
  s_mul_i32    s32, s2, s61
  s_mul_hi_u32 s33, s2, s61
  s_add_u32    s56, s56, s32
  s_addc_u32   s57, s57, s33
  s_mul_i32    s32, s2, s62
  s_mul_hi_u32 s33, s2, s62
  s_add_u32    s58, s58, s32
  s_addc_u32   s59, s59, s33

  v_lshlrev_b32_e32 v28, 4,    v0         ; tid * 16 (F32 lo)
  v_add_nc_u32_e32  v29, 4096, v28        ; tid * 16 + 4096 (F32 hi)
  v_lshlrev_b32_e32 v30, 3,    v0         ; tid * 8 (F16 lo)
  v_add_nc_u32_e32  v31, 2048, v30        ; tid * 8 + 2048 (F16 hi)
  v_lshrrev_b32_e32 v1,  3,    v0         ; blk (0..31)
  v_and_b32_e32     v2,  7,    v0         ; sub (0..7)
  v_cmp_eq_u32_e32  vcc_lo, 0, v2
  s_mov_b32         s42, vcc_lo           ; sub == 0 mask
  v_mul_lo_u32      v33, v1,   36         ; blk * 36 (lo d at +32)
  v_lshl_add_u32    v32, v2,   2, v33     ; blk*36 + sub*4 (lo qs)
  v_add_nc_u32_e32  v35, 1152, v33        ; (blk+32)*36 (hi d at +32)
  v_add_nc_u32_e32  v34, 1152, v32        ; (blk+32)*36 + sub*4 (hi qs)
  v_and_b32_e32     v1,  31,   v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v1
  s_mov_b32         s43, vcc_lo           ; lane == 0 mask
  v_lshrrev_b32_e32 v36, 5,    v0
  v_lshlrev_b32_e32 v36, 2,    v36        ; wave_id * 4
  s_mov_b32         s44, -127

  ; Phase 1: g_shexp = sigmoid(dot(wg_f32, cur_f32)) -> x[t] = moe[t] + g*sh[t] in v[20:27]
  global_load_b128 v[4:7],   v28, s[48:49]
  global_load_b128 v[8:11],  v29, s[48:49]
  global_load_b128 v[12:15], v28, s[50:51]
  global_load_b128 v[16:19], v29, s[50:51]
  s_waitcnt vmcnt(0)

  v_mul_f32_e32  v1, v4,  v12
  v_mul_f32_e32  v2, v5,  v13
  v_fmac_f32_e32 v1, v6,  v14
  v_fmac_f32_e32 v2, v7,  v15
  v_fmac_f32_e32 v1, v8,  v16
  v_fmac_f32_e32 v2, v9,  v17
  v_fmac_f32_e32 v1, v10, v18
  v_fmac_f32_e32 v2, v11, v19
  v_add_f32_e32  v1, v1,  v2

  ; Overlap sh + moe loads behind g_shexp reduction
  global_load_b128 v[12:15], v28, s[56:57]
  global_load_b128 v[16:19], v29, s[56:57]
  global_load_b128 v[20:23], v28, s[58:59]
  global_load_b128 v[24:27], v29, s[58:59]

  v_add_f32_dpp  v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v2, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v2

  s_and_saveexec_b32 s34, s43
  s_cbranch_execz .Lhpr4shf32_gsk
  ds_store_b32 v36, v1
.Lhpr4shf32_gsk:
  s_mov_b32 exec_lo, s34
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_mov_b32_e32 v3, 0
  ds_load_b128  v[4:7],  v3 offset:0
  ds_load_b128  v[8:11], v3 offset:16
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v4,  v4,  v5
  v_add_f32_e32 v6,  v6,  v7
  v_add_f32_e32 v8,  v8,  v9
  v_add_f32_e32 v10, v10, v11
  v_add_f32_e32 v4,  v4,  v6
  v_add_f32_e32 v8,  v8,  v10
  v_add_f32_e32 v1,  v4,  v8
  v_mul_f32_e32 v1,  0xbfb8aa3b, v1
  v_exp_f32_e32 v1,  v1
  v_add_f32_e32 v1,  1.0, v1
  v_rcp_f32_e32 v1,  v1
  v_readfirstlane_b32 s64, v1
  s_waitcnt_depctr depctr_va_sdst(0)

  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v20, s64, v12
  v_fmac_f32_e32 v21, s64, v13
  v_fmac_f32_e32 v22, s64, v14
  v_fmac_f32_e32 v23, s64, v15
  v_fmac_f32_e32 v24, s64, v16
  v_fmac_f32_e32 v25, s64, v17
  v_fmac_f32_e32 v26, s64, v18
  v_fmac_f32_e32 v27, s64, v19
  s_mov_b32 s40, 0
  s_barrier

.Lhpr4shf32_loop:
  s_cmp_eq_u32 s40, 0
  s_cselect_b32 s36, s52, s53
  s_cmp_eq_u32 s40, 2
  s_cselect_b32 s36, s54, s36
  s_cmp_eq_u32 s40, 3
  s_cselect_b32 s36, s55, s36
  s_bitcmp1_b32 s19, 31
  s_cbranch_scc1 .Lhpr4shf32_p_sig025
  s_bitcmp1_b32 s19, 30
  s_cbranch_scc0 .Lhpr4shf32_p_ok
  v_mov_b32_e32 v1, s36
  s_branch .Lhpr4shf32_p_sig
.Lhpr4shf32_p_sig025:
  v_mov_b32_e32 v1, s36
  v_mul_f32_e32 v1, 0x3e800000, v1
.Lhpr4shf32_p_sig:
  v_mul_f32_e32 v1, 0xbfb8aa3b, v1
  v_exp_f32_e32 v1, v1
  v_add_f32_e32 v1, 1.0, v1
  v_rcp_f32_e32 v1, v1
  v_mul_f32_e32 v1, 2.0, v1
  v_readfirstlane_b32 s36, v1
  s_waitcnt_depctr depctr_va_sdst(0)
.Lhpr4shf32_p_ok:

  global_load_b128 v[12:15], v28, s[12:13] ; w[0..3]
  global_load_b128 v[16:19], v29, s[12:13] ; w[4..7]
  s_bitcmp1_b32 s19, 28                   ; r_is_f16?
  s_cbranch_scc1 .Lhpr4shf32_rf16
  global_load_b128 v[4:7],   v28, s[6:7]  ; r_f32[0..3]
  global_load_b128 v[8:11],  v29, s[6:7]  ; r_f32[4..7]
  s_waitcnt vmcnt(0)
  s_branch .Lhpr4shf32_rok
.Lhpr4shf32_rf16:
  global_load_b64  v[4:5],   v30, s[6:7]  ; r_f16[0..3]
  global_load_b64  v[8:9],   v31, s[6:7]  ; r_f16[4..7]
  s_waitcnt vmcnt(0)
  v_lshrrev_b32_e32 v7,  16, v5
  v_cvt_f32_f16_e32 v7,  v7
  v_cvt_f32_f16_e32 v6,  v5
  v_lshrrev_b32_e32 v5,  16, v4
  v_cvt_f32_f16_e32 v5,  v5
  v_cvt_f32_f16_e32 v4,  v4
  v_lshrrev_b32_e32 v11, 16, v9
  v_cvt_f32_f16_e32 v11, v11
  v_cvt_f32_f16_e32 v10, v9
  v_lshrrev_b32_e32 v9,  16, v8
  v_cvt_f32_f16_e32 v9,  v9
  v_cvt_f32_f16_e32 v8,  v8
.Lhpr4shf32_rok:

  v_fmac_f32_e32 v4,  s36, v20
  v_fmac_f32_e32 v5,  s36, v21
  v_fmac_f32_e32 v6,  s36, v22
  v_fmac_f32_e32 v7,  s36, v23
  v_fmac_f32_e32 v8,  s36, v24
  v_fmac_f32_e32 v9,  s36, v25
  v_fmac_f32_e32 v10, s36, v26
  v_fmac_f32_e32 v11, s36, v27
  s_bitcmp1_b32 s19, 29                   ; post_is_f16?
  s_cbranch_scc1 .Lhpr4shf32_pf16
  global_store_b128 v28, v[4:7],  s[10:11]
  global_store_b128 v29, v[8:11], s[10:11]
  s_branch .Lhpr4shf32_pok
.Lhpr4shf32_pf16:
  v_cvt_pkrtz_f16_f32_e32 v1,  v4,  v5
  v_cvt_pkrtz_f16_f32_e32 v2,  v6,  v7
  v_cvt_pkrtz_f16_f32_e32 v38, v8,  v9
  v_cvt_pkrtz_f16_f32_e32 v39, v10, v11
  global_store_b64 v30, v[1:2],   s[10:11]
  global_store_b64 v31, v[38:39], s[10:11]
.Lhpr4shf32_pok:

  v_mul_f32_e32  v1, v4,  v4
  v_mul_f32_e32  v2, v5,  v5
  v_fmac_f32_e32 v1, v6,  v6
  v_fmac_f32_e32 v2, v7,  v7
  v_fmac_f32_e32 v1, v8,  v8
  v_fmac_f32_e32 v2, v9,  v9
  v_fmac_f32_e32 v1, v10, v10
  v_fmac_f32_e32 v2, v11, v11
  v_add_f32_e32  v1, v1,  v2

  v_add_f32_dpp  v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v2, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v2

  s_and_saveexec_b32 s34, s43
  s_cbranch_execz .Lhpr4shf32_wsk
  ds_store_b32 v36, v1
.Lhpr4shf32_wsk:
  s_mov_b32 exec_lo, s34
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_mov_b32_e32 v3, 0
  ds_load_b128  v[0:3],   v3
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v0,  v0, v1
  v_add_f32_e32 v2,  v2, v3
  v_add_f32_e32 v37, v0, v2
  v_mov_b32_e32 v3, 16
  ds_load_b128  v[0:3],   v3
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v0, v0, v1
  v_add_f32_e32 v2, v2, v3
  v_add_f32_e32 v1, v0, v2
  v_add_f32_e32 v1, v37, v1
  v_mul_f32_e32 v1, 0x3a000000, v1        ; * (1/2048)
  v_add_f32_e32 v1, s18, v1
  v_rsq_f32_e32 v1, v1

  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4,  v4,  v1
  v_mul_f32_e32 v5,  v5,  v1
  v_mul_f32_e32 v6,  v6,  v1
  v_mul_f32_e32 v7,  v7,  v1
  v_mul_f32_e32 v8,  v8,  v1
  v_mul_f32_e32 v9,  v9,  v1
  v_mul_f32_e32 v10, v10, v1
  v_mul_f32_e32 v11, v11, v1
  v_mul_f32_e32 v4,  v4,  v12
  v_mul_f32_e32 v5,  v5,  v13
  v_mul_f32_e32 v6,  v6,  v14
  v_mul_f32_e32 v7,  v7,  v15
  v_mul_f32_e32 v8,  v8,  v16
  v_mul_f32_e32 v9,  v9,  v17
  v_mul_f32_e32 v10, v10, v18
  v_mul_f32_e32 v11, v11, v19

  s_bitcmp1_b32 s19, 27                   ; norm_is_f32?
  s_cbranch_scc1 .Lhpr4shf32_nf32
  v_cvt_pkrtz_f16_f32_e32 v12, v4,  v5
  v_cvt_pkrtz_f16_f32_e32 v13, v6,  v7
  v_cvt_pkrtz_f16_f32_e32 v14, v8,  v9
  v_cvt_pkrtz_f16_f32_e32 v15, v10, v11
  global_store_b64 v30, v[12:13], s[14:15]
  global_store_b64 v31, v[14:15], s[14:15]
  s_branch .Lhpr4shf32_nok
.Lhpr4shf32_nf32:
  global_store_b128 v28, v[4:7],  s[14:15]
  global_store_b128 v29, v[8:11], s[14:15]
.Lhpr4shf32_nok:

  s_or_b32 s34, s16, s17
  s_cmp_eq_u32 s34, 0
  s_cbranch_scc1 .Lhpr4shf32_q8skip

  ; Inline Q8_32 quantize lo block (v[4:7])
  v_and_b32_e32 v16, 0x7fffffff, v4
  v_and_b32_e32 v17, 0x7fffffff, v5
  v_max_f32_e32 v16, v16, v17
  v_and_b32_e32 v17, 0x7fffffff, v6
  v_max_f32_e32 v16, v16, v17
  v_and_b32_e32 v17, 0x7fffffff, v7
  v_max_f32_e32 v16, v16, v17
  v_max_f32_dpp v16, v16, v16 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v16, v16, v16 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v16, v16, v16 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_rcp_f32_e32     v17, v16
  v_mul_f32_e32     v17, 0x42fe0000, v17
  v_cmp_lt_f32_e32  vcc_lo, 0, v16
  v_cndmask_b32_e32 v17, 0, v17, vcc_lo
  v_mul_f32_e32     v18, 0x3c010204, v16
  v_mul_f32_e32     v4, v4, v17
  v_rndne_f32_e32   v4, v4
  v_cvt_i32_f32_e32 v4, v4
  v_max_i32_e32     v4, s44, v4
  v_min_i32_e32     v4, 127, v4
  v_and_b32_e32     v4, 0xff, v4
  v_mul_f32_e32     v5, v5, v17
  v_rndne_f32_e32   v5, v5
  v_cvt_i32_f32_e32 v5, v5
  v_max_i32_e32     v5, s44, v5
  v_min_i32_e32     v5, 127, v5
  v_and_b32_e32     v5, 0xff, v5
  v_lshl_or_b32     v4, v5, 8, v4
  v_mul_f32_e32     v6, v6, v17
  v_rndne_f32_e32   v6, v6
  v_cvt_i32_f32_e32 v6, v6
  v_max_i32_e32     v6, s44, v6
  v_min_i32_e32     v6, 127, v6
  v_and_b32_e32     v6, 0xff, v6
  v_lshl_or_b32     v4, v6, 16, v4
  v_mul_f32_e32     v7, v7, v17
  v_rndne_f32_e32   v7, v7
  v_cvt_i32_f32_e32 v7, v7
  v_max_i32_e32     v7, s44, v7
  v_min_i32_e32     v7, 127, v7
  v_and_b32_e32     v7, 0xff, v7
  v_lshl_or_b32     v4, v7, 24, v4
  global_store_b32  v32, v4, s[16:17]
  s_and_saveexec_b32 s34, s42
  global_store_b32  v33, v18, s[16:17] offset:32
  s_mov_b32 exec_lo, s34

  ; Inline Q8_32 quantize hi block (v[8:11])
  v_and_b32_e32 v16, 0x7fffffff, v8
  v_and_b32_e32 v17, 0x7fffffff, v9
  v_max_f32_e32 v16, v16, v17
  v_and_b32_e32 v17, 0x7fffffff, v10
  v_max_f32_e32 v16, v16, v17
  v_and_b32_e32 v17, 0x7fffffff, v11
  v_max_f32_e32 v16, v16, v17
  v_max_f32_dpp v16, v16, v16 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v16, v16, v16 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v16, v16, v16 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_rcp_f32_e32     v17, v16
  v_mul_f32_e32     v17, 0x42fe0000, v17
  v_cmp_lt_f32_e32  vcc_lo, 0, v16
  v_cndmask_b32_e32 v17, 0, v17, vcc_lo
  v_mul_f32_e32     v18, 0x3c010204, v16
  v_mul_f32_e32     v8, v8, v17
  v_rndne_f32_e32   v8, v8
  v_cvt_i32_f32_e32 v8, v8
  v_max_i32_e32     v8, s44, v8
  v_min_i32_e32     v8, 127, v8
  v_and_b32_e32     v8, 0xff, v8
  v_mul_f32_e32     v9, v9, v17
  v_rndne_f32_e32   v9, v9
  v_cvt_i32_f32_e32 v9, v9
  v_max_i32_e32     v9, s44, v9
  v_min_i32_e32     v9, 127, v9
  v_and_b32_e32     v9, 0xff, v9
  v_lshl_or_b32     v8, v9, 8, v8
  v_mul_f32_e32     v10, v10, v17
  v_rndne_f32_e32   v10, v10
  v_cvt_i32_f32_e32 v10, v10
  v_max_i32_e32     v10, s44, v10
  v_min_i32_e32     v10, 127, v10
  v_and_b32_e32     v10, 0xff, v10
  v_lshl_or_b32     v8, v10, 16, v8
  v_mul_f32_e32     v11, v11, v17
  v_rndne_f32_e32   v11, v11
  v_cvt_i32_f32_e32 v11, v11
  v_max_i32_e32     v11, s44, v11
  v_min_i32_e32     v11, 127, v11
  v_and_b32_e32     v11, 0xff, v11
  v_lshl_or_b32     v8, v11, 24, v8
  global_store_b32  v34, v8, s[16:17]
  s_and_saveexec_b32 s34, s42
  global_store_b32  v35, v18, s[16:17] offset:32
  s_mov_b32 exec_lo, s34

.Lhpr4shf32_q8skip:
  s_add_u32 s40, s40, 1
  s_cmp_lt_u32 s40, 4
  s_cbranch_scc0 .Lhpr4shf32_done
  s_add_u32  s6,  s6,  s21
  s_addc_u32 s7,  s7,  0
  s_add_u32  s10, s10, s25
  s_addc_u32 s11, s11, 0
  s_add_u32  s12, s12, s27
  s_addc_u32 s13, s13, 0
  s_add_u32  s14, s14, s28
  s_addc_u32 s15, s15, 0
  s_add_u32  s16, s16, s30
  s_addc_u32 s17, s17, 0
  s_barrier
  s_branch .Lhpr4shf32_loop
.Lhpr4shf32_done:
  s_endpgm
.end_kernel

; =========================================================================
; ssm_conv_tree_f32: Tree-causal SSM_CONV (+ optional SiLU) for N <= 128, nc <= 4
;   grid = { ceil(nr/64), n_t, n_s }, wg = { 64, 1, 1 }, lds = 0
; =========================================================================
.kernel ssm_conv_tree_f32
  .workgroup_id x y z
  .vgprs 16
  .sgprs 32
  .kernarg_size 64
  .max_workgroup_size 64
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0_va[8:9], src1_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x10      ; dst_va[12:13], nc(14), nr(15)
  s_load_b128 s[16:19], s[0:1], 0x20      ; nb01(16), nb02(17), nb11(18), dst_nb1(19)
  s_load_b128 s[20:23], s[0:1], 0x30      ; dst_nb2(20), flags(21), taps_va[22:23]
  s_waitcnt lgkmcnt(0)
  s_lshl_b32  s24, s3, 2
  s_load_b32  s22, s[22:23], s24 glc dlc  ; packed taps[u] from coherent meta buffer
  s_waitcnt lgkmcnt(0)

  v_lshl_add_u32 v1, s2, 6, v0            ; r = wg_x * 64 + tid
  v_cmp_gt_u32_e32 vcc_lo, s15, v1
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lsct_exit

  ; Advance src0_va by b * nb02, dst_va by b * dst_nb2 + u * dst_nb1
  s_mul_i32    s25, s4, s17
  s_mul_hi_u32 s26, s4, s17
  s_add_u32    s8,  s8, s25
  s_addc_u32   s9,  s9, s26

  s_mul_i32    s25, s4, s20
  s_mul_hi_u32 s26, s4, s20
  s_add_u32    s12, s12, s25
  s_addc_u32   s13, s13, s26
  s_mul_i32    s25, s3, s19
  s_mul_hi_u32 s26, s3, s19
  s_add_u32    s12, s12, s25
  s_addc_u32   s13, s13, s26

  ; Per-thread row base: src0_row = s[8:9] + r*nb01 -> v[4:5], w_row = s[10:11] + r*nb11 -> v[6:7]
  v_mul_lo_u32        v8, v1, s16
  v_mul_hi_u32        v9, v1, s16
  v_add_co_u32        v4, vcc_lo, s8, v8
  v_add_co_ci_u32_e32 v5, vcc_lo, s9, v9, vcc_lo

  v_mul_lo_u32        v8, v1, s18
  v_mul_hi_u32        v9, v1, s18
  v_add_co_u32        v6, vcc_lo, s10, v8
  v_add_co_ci_u32_e32 v7, vcc_lo, s11, v9, vcc_lo

  v_mov_b32_e32 v2, 0                     ; sum = 0.0f
  s_mov_b32     s25, 0                    ; k = 0
.Lsct_kloop:
  s_cmp_lt_u32 s25, s14
  s_cbranch_scc0 .Lsct_kdone
  s_lshl_b32   s26, s25, 3
  s_lshr_b32   s27, s22, s26
  s_and_b32    s27, s27, 0xff             ; tap_col = (taps[u] >> (k*8)) & 0xff
  s_lshl_b32   s27, s27, 2                ; tap_col * 4 B
  v_add_co_u32        v8, vcc_lo, s27, v4
  v_add_co_ci_u32_e32 v9, vcc_lo, 0, v5, vcc_lo
  global_load_b32     v10, v[8:9], off

  s_bitcmp1_b32 s21, 0
  s_cbranch_scc1 .Lsct_wf16
  s_lshl_b32   s28, s25, 2
  v_add_co_u32        v8, vcc_lo, s28, v6
  v_add_co_ci_u32_e32 v9, vcc_lo, 0, v7, vcc_lo
  global_load_b32     v11, v[8:9], off
  s_waitcnt vmcnt(0)
  s_branch .Lsct_acc
.Lsct_wf16:
  s_lshl_b32   s28, s25, 1
  v_add_co_u32        v8, vcc_lo, s28, v6
  v_add_co_ci_u32_e32 v9, vcc_lo, 0, v7, vcc_lo
  global_load_u16     v11, v[8:9], off
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32   v11, v11
.Lsct_acc:
  v_fmac_f32_e32 v2, v10, v11
  s_add_u32      s25, s25, 1
  s_branch .Lsct_kloop

.Lsct_kdone:
  s_bitcmp1_b32 s21, 1
  s_cbranch_scc0 .Lsct_store
  v_mul_f32_e32 v3, 0xbfb8aa3b, v2        ; -x * log2(e)
  v_exp_f32_e32 v3, v3
  v_add_f32_e32 v3, 1.0, v3
  v_rcp_f32_e32 v3, v3
  v_mul_f32_e32 v2, v2, v3
.Lsct_store:
  v_lshlrev_b32_e32 v3, 2, v1
  global_store_b32  v3, v2, s[12:13]
.Lsct_exit:
  s_endpgm
.end_kernel

; =========================================================================
; gated_delta_net_replay_idx_d128_c4_f32:
;   Single-state-read gathered ReplaySSM for S_v=128, scalar gate, T<=16.
;   Replays arbitrary pending slot indices aux[0..T-1] from pend_k/v/g/beta
;   onto state_va -> s_out_va. grid={H, B, 4}, wg={256, 1, 1}, lds=0.
; =========================================================================
.kernel gated_delta_net_replay_idx_d128_c4_f32
  .workgroup_id x y z
  .vgprs 56
  .sgprs 72
  .kernarg_size 192
  .max_workgroup_size 256
  .arg by_value 0 192

  s_load_b128 s[8:11],  s[0:1], 0x0       ; q_va(unused), k_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; v_va, g_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; beta_va, state_va
  s_load_b128 s[20:23], s[0:1], 0x30      ; dst_va(unused), s_out_va
  s_load_b128 s[24:27], s[0:1], 0x40      ; S_v(128), H, H_k, T(overridden from meta)
  s_load_b128 s[28:31], s[0:1], 0x50      ; B, rq3, rk3, flags
  s_load_b128 s[32:35], s[0:1], 0x60      ; scale, K, s_seq_stride_bytes, pad
  s_load_b128 s[36:39], s[0:1], 0x70      ; q_nb1..k_nb1
  s_load_b128 s[40:43], s[0:1], 0x80      ; k_nb2, k_nb3, v_nb1, v_nb2
  s_load_b128 s[44:47], s[0:1], 0x90      ; v_nb3, g_nb1, g_nb2, g_nb3
  s_load_b128 s[48:51], s[0:1], 0xa0      ; b_nb1, b_nb2, b_nb3, pad
  s_load_b64  s[66:67], s[0:1], 0xb0      ; meta_va (&n_rep, +0x10 = rep_idx[16])
  s_waitcnt lgkmcnt(0)
  s_load_b32  s27, s[66:67], 0x0 glc dlc  ; dynamic n_rep (0..16)
  s_waitcnt lgkmcnt(0)

  ; Fast no-op when n_rep == 0 and state_va == s_out_va (in-place committed state)
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc0 .Lgdnri_go
  s_cmp_eq_u32 s18, s22
  s_cbranch_scc0 .Lgdnri_go
  s_cmp_eq_u32 s19, s23
  s_cbranch_scc0 .Lgdnri_go
  s_endpgm
.Lgdnri_go:

  ; hk = h % H_k -> s52
  s_mov_b32 s52, s2
.Lgdnri_hkmod:
  s_cmp_ge_u32 s52, s26
  s_cbranch_scc0 .Lgdnri_hkdn
  s_sub_u32 s52, s52, s26
  s_branch .Lgdnri_hkmod
.Lgdnri_hkdn:

  ; Advance k_va, v_va, g_va, beta_va to (h/hk, b) base
  s_mul_i32    s56, s52, s39
  s_mul_hi_u32 s57, s52, s39
  s_add_u32    s10, s10, s56
  s_addc_u32   s11, s11, s57
  s_mul_i32    s56, s3,  s41
  s_mul_hi_u32 s57, s3,  s41
  s_add_u32    s10, s10, s56
  s_addc_u32   s11, s11, s57

  s_mul_i32    s56, s2,  s42
  s_mul_hi_u32 s57, s2,  s42
  s_add_u32    s12, s12, s56
  s_addc_u32   s13, s13, s57
  s_mul_i32    s56, s3,  s44
  s_mul_hi_u32 s57, s3,  s44
  s_add_u32    s12, s12, s56
  s_addc_u32   s13, s13, s57

  s_mul_i32    s56, s2,  s45
  s_mul_hi_u32 s57, s2,  s45
  s_add_u32    s14, s14, s56
  s_addc_u32   s15, s15, s57
  s_mul_i32    s56, s3,  s47
  s_mul_hi_u32 s57, s3,  s47
  s_add_u32    s14, s14, s56
  s_addc_u32   s15, s15, s57

  s_mul_i32    s56, s2,  s48
  s_mul_hi_u32 s57, s2,  s48
  s_add_u32    s16, s16, s56
  s_addc_u32   s17, s17, s57
  s_mul_i32    s56, s3,  s50
  s_mul_hi_u32 s57, s3,  s50
  s_add_u32    s16, s16, s56
  s_addc_u32   s17, s17, s57

  ; state_va, s_out_va
  s_mov_b32    s55, 65536
  s_mul_i32    s56, s3,  s34
  s_mul_hi_u32 s57, s3,  s34
  s_add_u32    s18, s18, s56
  s_addc_u32   s19, s19, s57
  s_mul_i32    s56, s2,  s55
  s_mul_hi_u32 s57, s2,  s55
  s_add_u32    s18, s18, s56
  s_addc_u32   s19, s19, s57

  s_mul_i32    s58, s3,  s25
  s_add_u32    s58, s58, s2
  s_mul_i32    s56, s58, s55
  s_mul_hi_u32 s57, s58, s55
  s_add_u32    s22, s22, s56
  s_addc_u32   s23, s23, s57

  v_and_b32_e32     v1,  31, v0           ; lane
  v_lshrrev_b32_e32 v2,  5,  v0           ; wave
  v_lshlrev_b32_e32 v2,  2,  v2           ; wave * 4
  v_lshl_add_u32    v2,  s4, 5, v2        ; col0
  v_lshlrev_b32_e32 v3,  2,  v2           ; col0 * 4
  v_lshlrev_b32_e32 v40, 4,  v1           ; lane * 16
  v_lshlrev_b32_e32 v41, 9,  v2           ; col0 * 512
  v_add_nc_u32_e32  v41, v41, v40         ; state_off0
  v_mov_b32_e32     v42, 0

  global_load_b128 v[4:7],   v41, s[18:19] offset:0
  global_load_b128 v[8:11],  v41, s[18:19] offset:512
  global_load_b128 v[12:15], v41, s[18:19] offset:1024
  global_load_b128 v[16:19], v41, s[18:19] offset:1536
  s_waitcnt vmcnt(0)

  s_mov_b32 s63, 0
.Lgdnri_loop:
  s_cmp_lt_u32 s63, s27
  s_cbranch_scc0 .Lgdnri_done

  ; pt = rep_idx[t] (uint8_t at meta_va + 0x10 + t) -> s64
  s_lshr_b32  s60, s63, 2
  s_lshl_b32  s60, s60, 2
  s_add_u32   s60, s60, 0x10
  s_load_b32  s64, s[66:67], s60 glc dlc
  s_waitcnt lgkmcnt(0)
  s_and_b32   s61, s63, 3
  s_lshl_b32  s61, s61, 3
  s_lshr_b32  s64, s64, s61
  s_and_b32   s64, s64, 0xff

  ; Compute pointers for slot pt
  s_mul_i32    s60, s64, s40              ; pt * k_nb2
  s_mul_hi_u32 s61, s64, s40
  s_add_u32    s56, s10, s60
  s_addc_u32   s57, s11, s61
  global_load_b128 v[24:27], v40, s[56:57]

  s_mul_i32    s60, s64, s43              ; pt * v_nb2
  s_mul_hi_u32 s61, s64, s43
  s_add_u32    s56, s12, s60
  s_addc_u32   s57, s13, s61
  global_load_b128 v[32:35], v3, s[56:57]

  s_mul_i32    s60, s64, s46              ; pt * g_nb2
  s_mul_hi_u32 s61, s64, s46
  s_add_u32    s56, s14, s60
  s_addc_u32   s57, s15, s61
  global_load_b32  v31, v42, s[56:57]

  s_mul_i32    s60, s64, s49              ; pt * b_nb2
  s_mul_hi_u32 s61, s64, s49
  s_add_u32    s56, s16, s60
  s_addc_u32   s57, s17, s61
  global_load_b32  v30, v42, s[56:57]
  s_waitcnt vmcnt(0)

  v_readfirstlane_b32 s56, v30            ; beta
  v_mul_f32_e32 v31, 0x3fb8aa3b, v31
  v_exp_f32_e32 v31, v31
  v_readfirstlane_b32 s57, v31            ; exp(g)

  v_mul_f32_e32 v4,  s57, v4
  v_mul_f32_e32 v5,  s57, v5
  v_mul_f32_e32 v6,  s57, v6
  v_mul_f32_e32 v7,  s57, v7
  v_mul_f32_e32 v8,  s57, v8
  v_mul_f32_e32 v9,  s57, v9
  v_mul_f32_e32 v10, s57, v10
  v_mul_f32_e32 v11, s57, v11
  v_mul_f32_e32 v12, s57, v12
  v_mul_f32_e32 v13, s57, v13
  v_mul_f32_e32 v14, s57, v14
  v_mul_f32_e32 v15, s57, v15
  v_mul_f32_e32 v16, s57, v16
  v_mul_f32_e32 v17, s57, v17
  v_mul_f32_e32 v18, s57, v18
  v_mul_f32_e32 v19, s57, v19

  v_mul_f32_e32  v36, v4,  v24
  v_fmac_f32_e32 v36, v5,  v25
  v_fmac_f32_e32 v36, v6,  v26
  v_fmac_f32_e32 v36, v7,  v27
  v_mul_f32_e32  v37, v8,  v24
  v_fmac_f32_e32 v37, v9,  v25
  v_fmac_f32_e32 v37, v10, v26
  v_fmac_f32_e32 v37, v11, v27
  v_mul_f32_e32  v38, v12, v24
  v_fmac_f32_e32 v38, v13, v25
  v_fmac_f32_e32 v38, v14, v26
  v_fmac_f32_e32 v38, v15, v27
  v_mul_f32_e32  v39, v16, v24
  v_fmac_f32_e32 v39, v17, v25
  v_fmac_f32_e32 v39, v18, v26
  v_fmac_f32_e32 v39, v19, v27

  v_add_f32_dpp  v36, v36, v36 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v37, v37, v37 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v38, v38, v38 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v39, v39, v39 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v36, v36, v36 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v37, v37, v37 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v38, v38, v38 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v39, v39, v39 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v36, v36, v36 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v37, v37, v37 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v38, v38, v38 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v39, v39, v39 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v36, v36, v36 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v37, v37, v37 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v38, v38, v38 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v39, v39, v39 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v44, v36 offset:0x401f
  ds_swizzle_b32 v45, v37 offset:0x401f
  ds_swizzle_b32 v46, v38 offset:0x401f
  ds_swizzle_b32 v47, v39 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v36, v36, v44
  v_add_f32_e32 v37, v37, v45
  v_add_f32_e32 v38, v38, v46
  v_add_f32_e32 v39, v39, v47

  v_sub_f32_e32 v36, v32, v36
  v_sub_f32_e32 v37, v33, v37
  v_sub_f32_e32 v38, v34, v38
  v_sub_f32_e32 v39, v35, v39
  v_mul_f32_e32 v36, s56, v36
  v_mul_f32_e32 v37, s56, v37
  v_mul_f32_e32 v38, s56, v38
  v_mul_f32_e32 v39, s56, v39

  v_fmac_f32_e32 v4,  v36, v24
  v_fmac_f32_e32 v5,  v36, v25
  v_fmac_f32_e32 v6,  v36, v26
  v_fmac_f32_e32 v7,  v36, v27
  v_fmac_f32_e32 v8,  v37, v24
  v_fmac_f32_e32 v9,  v37, v25
  v_fmac_f32_e32 v10, v37, v26
  v_fmac_f32_e32 v11, v37, v27
  v_fmac_f32_e32 v12, v38, v24
  v_fmac_f32_e32 v13, v38, v25
  v_fmac_f32_e32 v14, v38, v26
  v_fmac_f32_e32 v15, v38, v27
  v_fmac_f32_e32 v16, v39, v24
  v_fmac_f32_e32 v17, v39, v25
  v_fmac_f32_e32 v18, v39, v26
  v_fmac_f32_e32 v19, v39, v27

  s_add_u32 s63, s63, 1
  s_branch .Lgdnri_loop

.Lgdnri_done:
  global_store_b128 v41, v[4:7],   s[22:23] offset:0
  global_store_b128 v41, v[8:11],  s[22:23] offset:512
  global_store_b128 v41, v[12:15], s[22:23] offset:1024
  global_store_b128 v41, v[16:19], s[22:23] offset:1536
  s_endpgm
.end_kernel

; =========================================================================
; gated_delta_net_tree_d128_c4_f32:
;   Exact TreeWY / Low-Rank Affine Residual Gated DeltaNet for S_v=128,
;   scalar gate, N <= 64 tree nodes (int8_t parents[64] at kernarg 0xb0).
;   Reads committed S_0 ONCE into VGPRs v[4:19] and stores per-node
;   vtilde[u][c0..c3] in LDS (zero extra VRAM, bit-exact to per-branch S).
;   LDS layout (41472 B):
;     0..32767     : sh_k[64][128] f32
;     32768..40959 : sh_vtilde[8 waves][64][4] f32 (1024 B/wave)
;     40960..41215 : sh_log_g[64] f32
;     41216..41471 : sh_par[64] i32
;   flags bit3 (8): inline Q/K L2-norm (eps = s35);
;   flags bit4 (16): skip copying S_0 to s_out_va (already committed there).
;   grid = { H, B, 4 }, wg = { 256, 1, 1 }, lds = 41472 B.
; =========================================================================
.kernel gated_delta_net_tree_d128_c4_f32
  .workgroup_id x y z
  .vgprs 64
  .sgprs 76
  .lds 41472
  .kernarg_size 192
  .max_workgroup_size 256
  .arg by_value 0 192

  s_load_b128 s[8:11],  s[0:1], 0x0       ; q_va, k_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; v_va, g_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; beta_va, state_va
  s_load_b128 s[20:23], s[0:1], 0x30      ; dst_va, s_out_va
  s_load_b128 s[24:27], s[0:1], 0x40      ; S_v(128), H, H_k, T(<=64)
  s_load_b128 s[28:31], s[0:1], 0x50      ; B, rq3, rk3, flags
  s_load_b128 s[32:35], s[0:1], 0x60      ; scale, K, s_seq_stride_bytes, qk_eps
  s_load_b128 s[36:39], s[0:1], 0x70      ; q_nb1, q_nb2, q_nb3, k_nb1
  s_load_b128 s[40:43], s[0:1], 0x80      ; k_nb2, k_nb3, v_nb1, v_nb2
  s_load_b128 s[44:47], s[0:1], 0x90      ; v_nb3, g_nb1, g_nb2, g_nb3
  s_load_b128 s[48:51], s[0:1], 0xa0      ; b_nb1, b_nb2, b_nb3, pad
  s_waitcnt lgkmcnt(0)

  ; hk = h % H_k -> s52
  s_mov_b32 s52, s2
.Lgdnt_hkmod:
  s_cmp_ge_u32 s52, s26
  s_cbranch_scc0 .Lgdnt_hkdn
  s_sub_u32 s52, s52, s26
  s_branch .Lgdnt_hkmod
.Lgdnt_hkdn:

  ; iq3 = b / rq3 -> s53, ik3 = b / rk3 -> s54
  s_mov_b32 s53, 0
  s_mov_b32 s56, s3
.Lgdnt_rq:
  s_cmp_lt_u32 s56, s29
  s_cbranch_scc1 .Lgdnt_rqdn
  s_sub_u32 s56, s56, s29
  s_add_u32 s53, s53, 1
  s_branch .Lgdnt_rq
.Lgdnt_rqdn:
  s_mov_b32 s54, 0
  s_mov_b32 s56, s3
.Lgdnt_rk:
  s_cmp_lt_u32 s56, s30
  s_cbranch_scc1 .Lgdnt_rkdn
  s_sub_u32 s56, s56, s30
  s_add_u32 s54, s54, 1
  s_branch .Lgdnt_rk
.Lgdnt_rkdn:

  ; Advance q, k, v, g, beta, state, s_out, dst
  s_mul_i32    s56, s52, s36
  s_mul_hi_u32 s57, s52, s36
  s_add_u32    s8,  s8,  s56
  s_addc_u32   s9,  s9,  s57
  s_mul_i32    s56, s53, s38
  s_mul_hi_u32 s57, s53, s38
  s_add_u32    s8,  s8,  s56
  s_addc_u32   s9,  s9,  s57

  s_mul_i32    s56, s52, s39
  s_mul_hi_u32 s57, s52, s39
  s_add_u32    s10, s10, s56
  s_addc_u32   s11, s11, s57
  s_mul_i32    s56, s54, s41
  s_mul_hi_u32 s57, s54, s41
  s_add_u32    s10, s10, s56
  s_addc_u32   s11, s11, s57

  s_mul_i32    s56, s2,  s42
  s_mul_hi_u32 s57, s2,  s42
  s_add_u32    s12, s12, s56
  s_addc_u32   s13, s13, s57
  s_mul_i32    s56, s3,  s44
  s_mul_hi_u32 s57, s3,  s44
  s_add_u32    s12, s12, s56
  s_addc_u32   s13, s13, s57

  s_mul_i32    s56, s2,  s45
  s_mul_hi_u32 s57, s2,  s45
  s_add_u32    s14, s14, s56
  s_addc_u32   s15, s15, s57
  s_mul_i32    s56, s3,  s47
  s_mul_hi_u32 s57, s3,  s47
  s_add_u32    s14, s14, s56
  s_addc_u32   s15, s15, s57

  s_mul_i32    s56, s2,  s48
  s_mul_hi_u32 s57, s2,  s48
  s_add_u32    s16, s16, s56
  s_addc_u32   s17, s17, s57
  s_mul_i32    s56, s3,  s50
  s_mul_hi_u32 s57, s3,  s50
  s_add_u32    s16, s16, s56
  s_addc_u32   s17, s17, s57

  s_mov_b32    s55, 65536
  s_mul_i32    s56, s3,  s34
  s_mul_hi_u32 s57, s3,  s34
  s_add_u32    s18, s18, s56
  s_addc_u32   s19, s19, s57
  s_mul_i32    s56, s2,  s55
  s_mul_hi_u32 s57, s2,  s55
  s_add_u32    s18, s18, s56
  s_addc_u32   s19, s19, s57

  s_mul_i32    s58, s3,  s25
  s_add_u32    s58, s58, s2
  s_mul_i32    s56, s58, s55
  s_mul_hi_u32 s57, s58, s55
  s_add_u32    s22, s22, s56
  s_addc_u32   s23, s23, s57

  ; dst_va += (b * T * H + h) * 512; attn_step_bytes = H * 512 -> s59
  s_mul_i32    s56, s3,  s27
  s_mul_i32    s56, s56, s25
  s_add_u32    s56, s56, s2
  s_lshl_b32   s59, s25, 9
  s_mul_i32    s60, s56, 512
  s_mul_hi_u32 s61, s56, 512
  s_add_u32    s20, s20, s60
  s_addc_u32   s21, s21, s61

  ; lane = v1 (0..31), wave = v2 (0..7), scalar wave -> s58
  v_and_b32_e32     v1,  31, v0
  v_lshrrev_b32_e32 v2,  5,  v0
  v_readfirstlane_b32 s58, v2
  v_lshlrev_b32_e32 v42, 10, v2           ; wave * 1024
  v_add_nc_u32_e32  v42, 32768, v42       ; sh_vtilde wave base (32768 + wave*1024)
  v_lshlrev_b32_e32 v2,  2,  v2           ; wave * 4
  v_lshl_add_u32    v2,  s4, 5, v2        ; col0 = wg_z*32 + wave*4
  v_lshlrev_b32_e32 v3,  2,  v2           ; col0 * 4
  v_lshlrev_b32_e32 v40, 4,  v1           ; lane * 16
  v_lshlrev_b32_e32 v41, 9,  v2           ; col0 * 512
  v_add_nc_u32_e32  v41, v41, v40         ; state_off0
  v_mov_b32_e32     v43, 0

  ; Wave 0 unpacks int8_t parents[0..63] from meta_va into sh_par[0..63] (@41216)
  s_cmp_eq_u32 s58, 0
  s_cbranch_scc0 .Lgdnt_par_skip
  s_load_b64        s[64:65], s[0:1], 0xb0
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v44, 2, v1            ; dword_idx (0..7)
  v_lshlrev_b32_e32 v44, 2, v44
  global_load_b32   v45, v44, s[64:65] glc dlc
  global_load_b32   v47, v44, s[64:65] offset:32 glc dlc
  s_waitcnt vmcnt(0)
  v_and_b32_e32     v46, 3, v1
  v_lshlrev_b32_e32 v46, 3, v46
  v_bfe_i32         v45, v45, v46, 8      ; sign-extended int8 -> int32 (-1..63) for [0..31]
  v_bfe_i32         v47, v47, v46, 8      ; sign-extended int8 -> int32 (-1..63) for [32..63]
  v_lshlrev_b32_e32 v46, 2, v1
  ds_store_b32      v46, v45 offset:41216
  ds_store_b32      v46, v47 offset:41344
.Lgdnt_par_skip:

  ; Load immutable S_0[:, col0..col0+3] ONCE into v[4:19]
  global_load_b128 v[4:7],   v41, s[18:19] offset:0
  global_load_b128 v[8:11],  v41, s[18:19] offset:512
  global_load_b128 v[12:15], v41, s[18:19] offset:1024
  global_load_b128 v[16:19], v41, s[18:19] offset:1536
  s_waitcnt vmcnt(0) lgkmcnt(0)
  s_barrier

  s_mov_b32 s63, 0                        ; u = 0
.Lgdnt_uloop:
  s_cmp_lt_u32 s63, s27
  s_cbranch_scc0 .Lgdnt_udone

  global_load_b32  v52,      v43, s[16:17] ; beta[u]
  global_load_b32  v53,      v43, s[14:15] ; g[u]
  global_load_b128 v[20:23], v40, s[8:9]   ; q[u]
  global_load_b128 v[24:27], v40, s[10:11] ; k[u]
  global_load_b128 v[28:31], v3,  s[12:13] ; v[u]
  s_waitcnt vmcnt(0)

  ; Optional inline Q/K L2-norm (flags bit 3 = 8, eps = s35)
  s_bitcmp1_b32 s31, 3
  s_cbranch_scc0 .Lgdnt_nol2
  v_mul_f32_e32  v36, v20, v20
  v_fmac_f32_e32 v36, v21, v21
  v_fmac_f32_e32 v36, v22, v22
  v_fmac_f32_e32 v36, v23, v23
  v_mul_f32_e32  v37, v24, v24
  v_fmac_f32_e32 v37, v25, v25
  v_fmac_f32_e32 v37, v26, v26
  v_fmac_f32_e32 v37, v27, v27
  v_add_f32_dpp  v36, v36, v36 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v37, v37, v37 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v36, v36, v36 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v37, v37, v37 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v36, v36, v36 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v37, v37, v37 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v36, v36, v36 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v37, v37, v37 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v44, v36 offset:0x401f
  ds_swizzle_b32 v45, v37 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v36, v36, v44
  v_add_f32_e32 v37, v37, v45
  v_add_f32_e32 v36, s35, v36
  v_add_f32_e32 v37, s35, v37
  v_rsq_f32_e32 v36, v36
  v_rsq_f32_e32 v37, v37
  v_mul_f32_e32 v20, v20, v36
  v_mul_f32_e32 v21, v21, v36
  v_mul_f32_e32 v22, v22, v36
  v_mul_f32_e32 v23, v23, v36
  v_mul_f32_e32 v24, v24, v37
  v_mul_f32_e32 v25, v25, v37
  v_mul_f32_e32 v26, v26, v37
  v_mul_f32_e32 v27, v27, v37
.Lgdnt_nol2:
  v_readfirstlane_b32 s56, v52            ; beta_u
  v_readfirstlane_b32 s57, v53            ; g_u

  ; Wave 0 stores k_u into sh_k[u] (@ u*512 + lane*16) and updates sh_log_g[u] (@ 40960 + u*4)
  s_cmp_eq_u32 s58, 0
  s_cbranch_scc0 .Lgdnt_w0_skip
  s_lshl_b32    s60, s63, 9               ; u * 512
  v_add_nc_u32_e32 v44, s60, v40
  ds_store_b128 v44, v[24:27]
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s62, vcc_lo
  s_cbranch_execz .Lgdnt_lg_skip
  s_lshl_b32    s60, s63, 2
  v_mov_b32_e32 v44, s60
  ds_load_b32   v45, v44 offset:41216     ; par = sh_par[u]
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s64, v45
  v_mov_b32_e32 v46, 0                    ; log_g_par = 0.0f
  s_cmp_ge_i32  s64, 0
  s_cbranch_scc0 .Lgdnt_lg_root
  s_lshl_b32    s61, s64, 2
  v_mov_b32_e32 v47, s61
  ds_load_b32   v46, v47 offset:40960     ; sh_log_g[par]
  s_waitcnt lgkmcnt(0)
.Lgdnt_lg_root:
  v_add_f32_e32 v46, s57, v46             ; log_g[u] = log_g[par] + g_u
  ds_store_b32  v44, v46 offset:40960
.Lgdnt_lg_skip:
  s_mov_b32 exec_lo, s62
.Lgdnt_w0_skip:
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Every wave reads par_u -> s64, log_g_u -> s65, gamma_u = exp(log_g_u) -> s66
  s_lshl_b32    s60, s63, 2
  v_mov_b32_e32 v44, s60
  ds_load_b32   v45, v44 offset:41216
  ds_load_b32   v46, v44 offset:40960
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s64, v45            ; par_u (-1..63)
  v_readfirstlane_b32 s65, v46            ; log_g_u
  v_mul_f32_e32 v46, 0x3fb8aa3b, v46
  v_exp_f32_e32 v46, v46
  v_readfirstlane_b32 s66, v46            ; gamma_u = exp(log_g_u)

  ; proj[0..3] (v[32:35]) = gamma_u * dot(S_0[:, c0..c3], k_u)
  v_mul_f32_e32  v32, v4,  v24
  v_fmac_f32_e32 v32, v5,  v25
  v_fmac_f32_e32 v32, v6,  v26
  v_fmac_f32_e32 v32, v7,  v27
  v_mul_f32_e32  v33, v8,  v24
  v_fmac_f32_e32 v33, v9,  v25
  v_fmac_f32_e32 v33, v10, v26
  v_fmac_f32_e32 v33, v11, v27
  v_mul_f32_e32  v34, v12, v24
  v_fmac_f32_e32 v34, v13, v25
  v_fmac_f32_e32 v34, v14, v26
  v_fmac_f32_e32 v34, v15, v27
  v_mul_f32_e32  v35, v16, v24
  v_fmac_f32_e32 v35, v17, v25
  v_fmac_f32_e32 v35, v18, v26
  v_fmac_f32_e32 v35, v19, v27

  v_add_f32_dpp  v32, v32, v32 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v33, v33, v33 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v34, v34, v34 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v35, v35, v35 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v32, v32, v32 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v33, v33, v33 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v34, v34, v34 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v35, v35, v35 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v32, v32, v32 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v33, v33, v33 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v34, v34, v34 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v35, v35, v35 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v32, v32, v32 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v33, v33, v33 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v34, v34, v34 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v35, v35, v35 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v44, v32 offset:0x401f
  ds_swizzle_b32 v45, v33 offset:0x401f
  ds_swizzle_b32 v46, v34 offset:0x401f
  ds_swizzle_b32 v47, v35 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v32, v32, v44
  v_add_f32_e32 v33, v33, v45
  v_add_f32_e32 v34, v34, v46
  v_add_f32_e32 v35, v35, v47
  v_mul_f32_e32 v32, s66, v32
  v_mul_f32_e32 v33, s66, v33
  v_mul_f32_e32 v34, s66, v34
  v_mul_f32_e32 v35, s66, v35

  ; out[0..3] (v[36:39]) = gamma_u * dot(S_0[:, c0..c3], q_u)
  v_mul_f32_e32  v36, v4,  v20
  v_fmac_f32_e32 v36, v5,  v21
  v_fmac_f32_e32 v36, v6,  v22
  v_fmac_f32_e32 v36, v7,  v23
  v_mul_f32_e32  v37, v8,  v20
  v_fmac_f32_e32 v37, v9,  v21
  v_fmac_f32_e32 v37, v10, v22
  v_fmac_f32_e32 v37, v11, v23
  v_mul_f32_e32  v38, v12, v20
  v_fmac_f32_e32 v38, v13, v21
  v_fmac_f32_e32 v38, v14, v22
  v_fmac_f32_e32 v38, v15, v23
  v_mul_f32_e32  v39, v16, v20
  v_fmac_f32_e32 v39, v17, v21
  v_fmac_f32_e32 v39, v18, v22
  v_fmac_f32_e32 v39, v19, v23

  v_add_f32_dpp  v36, v36, v36 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v37, v37, v37 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v38, v38, v38 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v39, v39, v39 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v36, v36, v36 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v37, v37, v37 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v38, v38, v38 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v39, v39, v39 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v36, v36, v36 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v37, v37, v37 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v38, v38, v38 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v39, v39, v39 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v36, v36, v36 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v37, v37, v37 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v38, v38, v38 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v39, v39, v39 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v44, v36 offset:0x401f
  ds_swizzle_b32 v45, v37 offset:0x401f
  ds_swizzle_b32 v46, v38 offset:0x401f
  ds_swizzle_b32 v47, v39 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v36, v36, v44
  v_add_f32_e32 v37, v37, v45
  v_add_f32_e32 v38, v38, v46
  v_add_f32_e32 v39, v39, v47
  v_mul_f32_e32 v36, s66, v36
  v_mul_f32_e32 v37, s66, v37
  v_mul_f32_e32 v38, s66, v38
  v_mul_f32_e32 v39, s66, v39

  ; Walk ancestor chain p = par_u down to root (<= 7 iterations)
  s_mov_b32 s67, s64
.Lgdnt_anc:
  s_cmp_ge_i32 s67, 0
  s_cbranch_scc0 .Lgdnt_anc_dn

  s_lshl_b32    s60, s67, 9               ; p * 512
  v_add_nc_u32_e32 v52, s60, v40
  ds_load_b128  v[44:47], v52             ; k_p
  s_lshl_b32    s60, s67, 4               ; p * 16
  v_add_nc_u32_e32 v52, s60, v42
  ds_load_b128  v[48:51], v52             ; vtilde_p[0..3]
  s_lshl_b32    s60, s67, 2               ; p * 4
  v_mov_b32_e32 v53, s60
  ds_load_b32   v54, v53 offset:40960     ; log_g_p
  ds_load_b32   v55, v53 offset:41216     ; next_par = sh_par[p]
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s67, v55            ; advance p = next_par

  ; d_pu = exp2((log_g_u - log_g_p) * LOG2E) -> v58
  v_sub_f32_e32 v58, s65, v54
  v_mul_f32_e32 v58, 0x3fb8aa3b, v58
  v_exp_f32_e32 v58, v58

  ; dot_kk = dot(k_p, k_u) -> v56, dot_kq = dot(k_p, q_u) -> v57
  v_mul_f32_e32  v56, v44, v24
  v_fmac_f32_e32 v56, v45, v25
  v_fmac_f32_e32 v56, v46, v26
  v_fmac_f32_e32 v56, v47, v27
  v_mul_f32_e32  v57, v44, v20
  v_fmac_f32_e32 v57, v45, v21
  v_fmac_f32_e32 v57, v46, v22
  v_fmac_f32_e32 v57, v47, v23

  v_add_f32_dpp  v56, v56, v56 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v57, v57, v57 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v56, v56, v56 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v57, v57, v57 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v56, v56, v56 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v57, v57, v57 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v56, v56, v56 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v57, v57, v57 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v54, v56 offset:0x401f
  ds_swizzle_b32 v55, v57 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v56, v56, v54
  v_add_f32_e32 v57, v57, v55

  v_mul_f32_e32  v56, v56, v58            ; d_pu * dot(k_p, k_u)
  v_mul_f32_e32  v57, v57, v58            ; d_pu * dot(k_p, q_u)
  v_fmac_f32_e32 v32, v56, v48
  v_fmac_f32_e32 v33, v56, v49
  v_fmac_f32_e32 v34, v56, v50
  v_fmac_f32_e32 v35, v56, v51
  v_fmac_f32_e32 v36, v57, v48
  v_fmac_f32_e32 v37, v57, v49
  v_fmac_f32_e32 v38, v57, v50
  v_fmac_f32_e32 v39, v57, v51
  s_branch .Lgdnt_anc

.Lgdnt_anc_dn:
  ; vtilde_u[0..3] (v[48:51]) = (v_u - proj) * beta_u
  v_sub_f32_e32 v48, v28, v32
  v_sub_f32_e32 v49, v29, v33
  v_sub_f32_e32 v50, v30, v34
  v_sub_f32_e32 v51, v31, v35
  v_mul_f32_e32 v48, s56, v48
  v_mul_f32_e32 v49, s56, v49
  v_mul_f32_e32 v50, s56, v50
  v_mul_f32_e32 v51, s56, v51

  ; Store vtilde_u[0..3] to sh_vtilde[wave][u] (lane 0 only, wave-private!)
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s62, vcc_lo
  s_cbranch_execz .Lgdnt_vt_skip
  s_lshl_b32    s60, s63, 4               ; u * 16
  v_add_nc_u32_e32 v52, s60, v42
  ds_store_b128 v52, v[48:51]
.Lgdnt_vt_skip:
  s_mov_b32 exec_lo, s62

  ; Self term: dot(k_u, q_u) -> v56
  v_mul_f32_e32  v56, v24, v20
  v_fmac_f32_e32 v56, v25, v21
  v_fmac_f32_e32 v56, v26, v22
  v_fmac_f32_e32 v56, v27, v23
  v_add_f32_dpp  v56, v56, v56 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v56, v56, v56 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v56, v56, v56 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v56, v56, v56 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v54, v56 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v56, v56, v54

  v_fmac_f32_e32 v36, v56, v48
  v_fmac_f32_e32 v37, v56, v49
  v_fmac_f32_e32 v38, v56, v50
  v_fmac_f32_e32 v39, v56, v51
  v_mul_f32_e32  v36, s32, v36
  v_mul_f32_e32  v37, s32, v37
  v_mul_f32_e32  v38, s32, v38
  v_mul_f32_e32  v39, s32, v39

  ; Lane 0 stores out[0..3] to dst_va + col0_bytes
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s62, vcc_lo
  s_cbranch_execz .Lgdnt_st_skip
  global_store_b128 v3, v[36:39], s[20:21]
.Lgdnt_st_skip:
  s_mov_b32 exec_lo, s62

  ; Advance per-token pointers
  s_add_u32  s8,  s8,  s37
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, s40
  s_addc_u32 s11, s11, 0
  s_add_u32  s12, s12, s43
  s_addc_u32 s13, s13, 0
  s_add_u32  s14, s14, s46
  s_addc_u32 s15, s15, 0
  s_add_u32  s16, s16, s49
  s_addc_u32 s17, s17, 0
  s_add_u32  s20, s20, s59
  s_addc_u32 s21, s21, 0

  s_add_u32 s63, s63, 1
  s_branch .Lgdnt_uloop

.Lgdnt_udone:
  ; Copy committed S_0 to s_out_va unless flags bit 4 (16) says replay already wrote it
  s_bitcmp1_b32 s31, 4
  s_cbranch_scc1 .Lgdnt_exit
  global_store_b128 v41, v[4:7],   s[22:23] offset:0
  global_store_b128 v41, v[8:11],  s[22:23] offset:512
  global_store_b128 v41, v[12:15], s[22:23] offset:1024
  global_store_b128 v41, v[16:19], s[22:23] offset:1536
.Lgdnt_exit:
  s_endpgm
.end_kernel

; =========================================================================
; ssm_conv_tree_tile_f32: Tiled Tree-causal SSM_CONV (nc == 4, n_t <= 64)
;   Loads all 4 weights w[r, 0..3] ONCE per channel, then tiles across u=0..n_t-1
;   issuing all 4 tap loads back-to-back with 1 vmcnt(0) per token.
;   grid = { ceil(nr/64), 1, n_s }, wg = { 64, 1, 1 }, lds = 0.
;   flags: bit0=f16 weights, bit1=silu, bits 8..15 = n_t (1..64).
; =========================================================================
; =========================================================================
; ssm_conv_tree_tile_f32: 100% coalesced bank-conflict-free LDS Tree SSM Conv
;   nc == 4, src0_ne0 (passed in ka.nc) <= 80, n_t <= 64.
;   grid = { div_ceil(nr, 16), 1, B }, wg = { 128, 1, 1 }, lds = 5696 B.
;   Phase 1: 4 waves x 32 lanes cooperatively load 16 rows x L floats 100%
;            coalesced into sh_x[16][81] (odd stride 324B = 0 bank conflicts!),
;            plus 16x4 weights (sh_w @ 5184) & n_t taps (sh_taps @ 5440).
;   Phase 2: 16 channels x 8 tokens/iter compute from LDS & store 100% coalesced!
; =========================================================================
.kernel ssm_conv_tree_tile_f32
  .workgroup_id x y z
  .vgprs 28
  .sgprs 44
  .lds 5696
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0_va[8:9], src1_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x10      ; dst_va[12:13], L=src0_ne0(14), nr(15)
  s_load_b128 s[16:19], s[0:1], 0x20      ; nb01(16), nb02(17), nb11(18), dst_nb1(19)
  s_load_b128 s[20:23], s[0:1], 0x30      ; dst_nb2(20), flags(21), taps_va[22:23]
  s_waitcnt lgkmcnt(0)

  s_lshl_b32 s24, s2, 4                   ; r_base = wg_x * 16
  s_cmp_ge_u32 s24, s15
  s_cbranch_scc1 .Lsctt_exit

  ; Advance src0_va by b * nb02, dst_va by b * dst_nb2
  s_mul_i32    s25, s4, s17
  s_mul_hi_u32 s26, s4, s17
  s_add_u32    s8,  s8, s25
  s_addc_u32   s9,  s9, s26

  s_mul_i32    s25, s4, s20
  s_mul_hi_u32 s26, s4, s20
  s_add_u32    s12, s12, s25
  s_addc_u32   s13, s13, s26

  s_lshr_b32 s30, s21, 8
  s_and_b32  s30, s30, 0xff               ; n_t (1..64)

  ; Phase 1a: 4 waves x 32 lanes load 16 rows x L floats 100% coalesced into sh_x[16][81]
  v_lshrrev_b32_e32 v1, 5, v0             ; wave (0..3)
  v_and_b32_e32     v2, 31, v0            ; lane (0..31)
  v_lshlrev_b32_e32 v10, 2, v2            ; lane * 4
  s_mov_b32 s25, 0
.Lsctt_ld_rloop:
  s_cmp_lt_u32 s25, 4
  s_cbranch_scc0 .Lsctt_ld_rdone
  s_lshl_b32 s27, s25, 2                  ; iter * 4
  v_add_nc_u32_e32 v3, s27, v1            ; rr = iter*4 + wave (0..15)
  v_add_nc_u32_e32 v4, s24, v3            ; r = r_base + rr
  v_cmp_gt_u32_e32 vcc_lo, s15, v4        ; r < nr
  s_and_saveexec_b32 s26, vcc_lo
  s_cbranch_execz .Lsctt_ld_rnext

  v_mul_lo_u32        v6, v4, s16
  v_mul_hi_u32        v7, v4, s16
  v_add_co_u32        v6, vcc_lo, s8, v6
  v_add_co_ci_u32_e32 v7, vcc_lo, s9, v7, vcc_lo
  v_mul_lo_u32        v8, v3, 324         ; rr * 81 * 4
  v_add_nc_u32_e32    v8, v8, v10         ; lds_off = rr*324 + lane*4

  ; chunk 0: c = lane (0..31)
  v_cmp_gt_u32_e32 vcc_lo, s14, v2
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsctt_c0_dn
  v_add_co_u32        v12, vcc_lo, v6, v10
  v_add_co_ci_u32_e32 v13, vcc_lo, 0,  v7, vcc_lo
  global_load_b32     v16, v[12:13], off
  s_waitcnt vmcnt(0)
  ds_store_b32        v8, v16 offset:0
.Lsctt_c0_dn:
  s_mov_b32 exec_lo, s28

  ; chunk 1: c = lane + 32 (32..63)
  s_cmp_gt_u32 s14, 32
  s_cbranch_scc0 .Lsctt_ld_rnext
  v_add_nc_u32_e32 v5, 32, v2
  v_cmp_gt_u32_e32 vcc_lo, s14, v5
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsctt_c1_dn
  v_add_co_u32        v12, vcc_lo, v6, v10
  v_add_co_ci_u32_e32 v13, vcc_lo, 0,  v7, vcc_lo
  global_load_b32     v16, v[12:13], off offset:128
  s_waitcnt vmcnt(0)
  ds_store_b32        v8, v16 offset:128
.Lsctt_c1_dn:
  s_mov_b32 exec_lo, s28

  ; chunk 2: c = lane + 64 (64..79)
  s_cmp_gt_u32 s14, 64
  s_cbranch_scc0 .Lsctt_ld_rnext
  v_add_nc_u32_e32 v5, 64, v2
  v_cmp_gt_u32_e32 vcc_lo, s14, v5
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsctt_c2_dn
  v_add_co_u32        v12, vcc_lo, v6, v10
  v_add_co_ci_u32_e32 v13, vcc_lo, 0,  v7, vcc_lo
  global_load_b32     v16, v[12:13], off offset:256
  s_waitcnt vmcnt(0)
  ds_store_b32        v8, v16 offset:256
.Lsctt_c2_dn:
  s_mov_b32 exec_lo, s28

.Lsctt_ld_rnext:
  s_mov_b32 exec_lo, s26
  s_add_u32 s25, s25, 1
  s_branch .Lsctt_ld_rloop

.Lsctt_ld_rdone:
  ; Phase 1b: tid 0..63 load 16x4 weights -> sh_w @ 5184; tid 64..127 load taps -> sh_taps @ 5440
  v_cmp_gt_u32_e32 vcc_lo, 64, v0
  s_and_saveexec_b32 s26, vcc_lo
  s_cbranch_execz .Lsctt_w_dn
  v_lshrrev_b32_e32 v3, 2, v0             ; rr (0..15)
  v_and_b32_e32     v5, 3, v0             ; k (0..3)
  v_add_nc_u32_e32  v4, s24, v3           ; r = r_base + rr
  v_cmp_gt_u32_e32  vcc_lo, s15, v4
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsctt_w_sk
  v_mul_lo_u32        v6, v4, s18
  v_mul_hi_u32        v7, v4, s18
  v_add_co_u32        v6, vcc_lo, s10, v6
  v_add_co_ci_u32_e32 v7, vcc_lo, s11, v7, vcc_lo
  s_bitcmp1_b32 s21, 0
  s_cbranch_scc1 .Lsctt_w_f16
  v_lshlrev_b32_e32   v9, 2, v5
  v_add_co_u32        v6, vcc_lo, v6, v9
  v_add_co_ci_u32_e32 v7, vcc_lo, 0,  v7, vcc_lo
  global_load_b32     v16, v[6:7], off
  s_waitcnt vmcnt(0)
  s_branch .Lsctt_w_st
.Lsctt_w_f16:
  v_lshlrev_b32_e32   v9, 1, v5
  v_add_co_u32        v6, vcc_lo, v6, v9
  v_add_co_ci_u32_e32 v7, vcc_lo, 0,  v7, vcc_lo
  global_load_u16     v16, v[6:7], off
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32   v16, v16
.Lsctt_w_st:
  v_lshlrev_b32_e32   v8, 2, v0
  ds_store_b32        v8, v16 offset:5184
.Lsctt_w_sk:
  s_mov_b32 exec_lo, s28
.Lsctt_w_dn:
  s_mov_b32 exec_lo, s26

  v_cmp_le_u32_e32 vcc_lo, 64, v0
  s_and_saveexec_b32 s26, vcc_lo
  s_cbranch_execz .Lsctt_t_dn
  v_subrev_nc_u32_e32 v3, 64, v0          ; u = tid - 64 (0..63)
  v_cmp_gt_u32_e32  vcc_lo, s30, v3
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsctt_t_sk
  v_lshlrev_b32_e32 v8, 2, v3
  global_load_b32   v16, v8, s[22:23] glc dlc
  s_waitcnt vmcnt(0)
  ds_store_b32      v8, v16 offset:5440
.Lsctt_t_sk:
  s_mov_b32 exec_lo, s28
.Lsctt_t_dn:
  s_mov_b32 exec_lo, s26

  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Phase 2: 16 channels x 8 tokens/iter from LDS, 100% coalesced store!
  v_and_b32_e32     v1, 15, v0            ; r_loc (0..15)
  v_lshrrev_b32_e32 v2, 4,  v0            ; u (0..7)
  v_add_nc_u32_e32  v3, s24, v1           ; r = r_base + r_loc
  v_cmp_gt_u32_e32  vcc_lo, s15, v3
  s_and_saveexec_b32 s26, vcc_lo
  s_cbranch_execz .Lsctt_exit

  v_lshlrev_b32_e32 v4, 4, v1             ; r_loc * 16
  ds_load_b128      v[12:15], v4 offset:5184
  v_mul_lo_u32      v8, v1, 324           ; r_loc * 81 * 4
  v_lshlrev_b32_e32 v20, 2, v3            ; r * 4
  s_waitcnt lgkmcnt(0)

.Lsctt_uloop:
  v_cmp_gt_u32_e32  vcc_lo, s30, v2       ; u < n_t
  s_and_saveexec_b32 s27, vcc_lo
  s_cbranch_execz .Lsctt_exit

  v_lshlrev_b32_e32 v9, 2, v2
  ds_load_b32       v10, v9 offset:5440   ; packed taps[u]
  s_waitcnt lgkmcnt(0)

  v_and_b32_e32     v21, 255, v10
  v_lshl_add_u32    v21, v21, 2, v8
  ds_load_b32       v16, v21 offset:0

  v_bfe_u32         v22, v10, 8, 8
  v_lshl_add_u32    v22, v22, 2, v8
  ds_load_b32       v17, v22 offset:0

  v_bfe_u32         v23, v10, 16, 8
  v_lshl_add_u32    v23, v23, 2, v8
  ds_load_b32       v18, v23 offset:0

  v_lshrrev_b32_e32 v24, 24, v10
  v_lshl_add_u32    v24, v24, 2, v8
  ds_load_b32       v19, v24 offset:0

  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32     v9, v16, v12
  v_fmac_f32_e32    v9, v17, v13
  v_fmac_f32_e32    v9, v18, v14
  v_fmac_f32_e32    v9, v19, v15

  s_bitcmp1_b32 s21, 1
  s_cbranch_scc0 .Lsctt_store
  v_mul_f32_e32     v11, 0xbfb8aa3b, v9
  v_exp_f32_e32     v11, v11
  v_add_f32_e32     v11, 1.0, v11
  v_rcp_f32_e32     v11, v11
  v_mul_f32_e32     v9, v9, v11
.Lsctt_store:
  v_mul_lo_u32        v6, v2, s19         ; u * dst_nb1
  v_mul_hi_u32        v7, v2, s19
  v_add_co_u32        v6, vcc_lo, s12, v6
  v_add_co_ci_u32_e32 v7, vcc_lo, s13, v7, vcc_lo
  v_add_co_u32        v6, vcc_lo, v6, v20
  v_add_co_ci_u32_e32 v7, vcc_lo, 0,  v7, vcc_lo
  global_store_b32    v[6:7], v9, off

  s_mov_b32 exec_lo, s27
  v_add_nc_u32_e32    v2, 8, v2
  s_branch .Lsctt_uloop

.Lsctt_exit:
  s_endpgm
.end_kernel

; =========================================================================
; gated_delta_net_tree_t32_d128_c4_f32:
;   High-occupancy (29312 B LDS -> 2 WGs/CU!), 2-barrier TreeWY GDN for T <= 32!
;   Phase 0: All 8 waves load+L2-norm k[0..T-1] in parallel + load S_0 into VGPRs;
;            Wave 0 unpacks parents, g, beta, log_g, gamma. (Barrier 1)
;   Phase 1: All 8 waves compute q[u] L2-norm + precompute d_pu*dot(k_p,k_u) &
;            d_pu*dot(k_p,q_u) for ALL ancestors p into sh_wkk/sh_wkq. (Barrier 2)
;   Phase 2: All 8 waves run u=0..T-1 with ZERO barriers, ZERO k_p loads,
;            ZERO exp2, ZERO DPP reductions in the ancestor loop!
;   grid = { H, B, 4 }, wg = { 256, 1, 1 }, lds = 29312 B.
; =========================================================================
.kernel gated_delta_net_tree_t32_d128_c4_f32
  .workgroup_id x y z
  .vgprs 64
  .sgprs 76
  .lds 29312
  .kernarg_size 192
  .max_workgroup_size 256
  .arg by_value 0 192

  s_load_b128 s[8:11],  s[0:1], 0x0       ; q_va, k_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; v_va, g_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; beta_va, state_va
  s_load_b128 s[20:23], s[0:1], 0x30      ; dst_va, s_out_va
  s_load_b128 s[24:27], s[0:1], 0x40      ; S_v(128), H, H_k, T(<=32)
  s_load_b128 s[28:31], s[0:1], 0x50      ; B, rq3, rk3, flags
  s_load_b128 s[32:35], s[0:1], 0x60      ; scale, K, s_seq_stride_bytes, qk_eps
  s_load_b128 s[36:39], s[0:1], 0x70      ; q_nb1, q_nb2, q_nb3, k_nb1
  s_load_b128 s[40:43], s[0:1], 0x80      ; k_nb2, k_nb3, v_nb1, v_nb2
  s_load_b128 s[44:47], s[0:1], 0x90      ; v_nb3, g_nb1, g_nb2, g_nb3
  s_load_b128 s[48:51], s[0:1], 0xa0      ; b_nb1, b_nb2, b_nb3, pad
  s_waitcnt lgkmcnt(0)

  ; hk = h % H_k -> s52
  s_mov_b32 s52, s2
.Lgd32_hkmod:
  s_cmp_ge_u32 s52, s26
  s_cbranch_scc0 .Lgd32_hkdn
  s_sub_u32 s52, s52, s26
  s_branch .Lgd32_hkmod
.Lgd32_hkdn:
  ; iq3 = b / rq3 -> s53, ik3 = b / rk3 -> s54
  s_mov_b32 s53, 0
  s_mov_b32 s56, s3
.Lgd32_rq:
  s_cmp_lt_u32 s56, s29
  s_cbranch_scc1 .Lgd32_rqdn
  s_sub_u32 s56, s56, s29
  s_add_u32 s53, s53, 1
  s_branch .Lgd32_rq
.Lgd32_rqdn:
  s_mov_b32 s54, 0
  s_mov_b32 s56, s3
.Lgd32_rk:
  s_cmp_lt_u32 s56, s30
  s_cbranch_scc1 .Lgd32_rkdn
  s_sub_u32 s56, s56, s30
  s_add_u32 s54, s54, 1
  s_branch .Lgd32_rk
.Lgd32_rkdn:

  ; Advance q, k, v, g, beta, state, s_out, dst
  s_mul_i32    s56, s52, s36
  s_mul_hi_u32 s57, s52, s36
  s_add_u32    s8,  s8,  s56
  s_addc_u32   s9,  s9,  s57
  s_mul_i32    s56, s53, s38
  s_mul_hi_u32 s57, s53, s38
  s_add_u32    s8,  s8,  s56
  s_addc_u32   s9,  s9,  s57

  s_mul_i32    s56, s52, s39
  s_mul_hi_u32 s57, s52, s39
  s_add_u32    s10, s10, s56
  s_addc_u32   s11, s11, s57
  s_mul_i32    s56, s54, s41
  s_mul_hi_u32 s57, s54, s41
  s_add_u32    s10, s10, s56
  s_addc_u32   s11, s11, s57

  s_mul_i32    s56, s2,  s42
  s_mul_hi_u32 s57, s2,  s42
  s_add_u32    s12, s12, s56
  s_addc_u32   s13, s13, s57
  s_mul_i32    s56, s3,  s44
  s_mul_hi_u32 s57, s3,  s44
  s_add_u32    s12, s12, s56
  s_addc_u32   s13, s13, s57

  s_mul_i32    s56, s2,  s45
  s_mul_hi_u32 s57, s2,  s45
  s_add_u32    s14, s14, s56
  s_addc_u32   s15, s15, s57
  s_mul_i32    s56, s3,  s47
  s_mul_hi_u32 s57, s3,  s47
  s_add_u32    s14, s14, s56
  s_addc_u32   s15, s15, s57

  s_mul_i32    s56, s2,  s48
  s_mul_hi_u32 s57, s2,  s48
  s_add_u32    s16, s16, s56
  s_addc_u32   s17, s17, s57
  s_mul_i32    s56, s3,  s50
  s_mul_hi_u32 s57, s3,  s50
  s_add_u32    s16, s16, s56
  s_addc_u32   s17, s17, s57

  s_mov_b32    s55, 65536
  s_mul_i32    s56, s3,  s34
  s_mul_hi_u32 s57, s3,  s34
  s_add_u32    s18, s18, s56
  s_addc_u32   s19, s19, s57
  s_mul_i32    s56, s2,  s55
  s_mul_hi_u32 s57, s2,  s55
  s_add_u32    s18, s18, s56
  s_addc_u32   s19, s19, s57

  s_mul_i32    s58, s3,  s25
  s_add_u32    s58, s58, s2
  s_mul_i32    s56, s58, s55
  s_mul_hi_u32 s57, s58, s55
  s_add_u32    s22, s22, s56
  s_addc_u32   s23, s23, s57

  s_mul_i32    s56, s3,  s27
  s_mul_i32    s56, s56, s25
  s_add_u32    s56, s56, s2
  s_lshl_b32   s59, s25, 9
  s_mul_i32    s60, s56, 512
  s_mul_hi_u32 s61, s56, 512
  s_add_u32    s20, s20, s60
  s_addc_u32   s21, s21, s61

  ; lane = v1 (0..31), wave = v2 (0..7), scalar wave -> s58
  v_and_b32_e32     v1,  31, v0
  v_lshrrev_b32_e32 v2,  5,  v0
  v_readfirstlane_b32 s58, v2
  v_lshlrev_b32_e32 v42, 9,  v2           ; wave * 512
  v_add_nc_u32_e32  v42, 16384, v42       ; sh_vtilde wave base (16384 + wave*512)
  v_lshlrev_b32_e32 v2,  2,  v2           ; wave * 4
  v_lshl_add_u32    v2,  s4, 5, v2        ; col0 = wg_z*32 + wave*4
  v_lshlrev_b32_e32 v3,  2,  v2           ; col0 * 4
  v_lshlrev_b32_e32 v40, 4,  v1           ; lane * 16
  v_lshlrev_b32_e32 v41, 9,  v2           ; col0 * 512
  v_add_nc_u32_e32  v41, v41, v40         ; state_off0
  v_mov_b32_e32     v43, 0

  ; Issue S_0[:, col0..col0+3] loads early into v[4:19]
  global_load_b128 v[4:7],   v41, s[18:19] offset:0
  global_load_b128 v[8:11],  v41, s[18:19] offset:512
  global_load_b128 v[12:15], v41, s[18:19] offset:1024
  global_load_b128 v[16:19], v41, s[18:19] offset:1536

  ; Phase 0a: Wave 0 unpacks parents[0..31], loads g/beta[0..T-1], computes sh_log_g & sh_gamma
  s_cmp_eq_u32 s58, 0
  s_cbranch_scc0 .Lgd32_p0_k
  s_load_b64        s[64:65], s[0:1], 0xb0
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v44, 2, v1
  v_lshlrev_b32_e32 v44, 2, v44
  global_load_b32   v45, v44, s[64:65] glc dlc
  ; Also load g[lane] & beta[lane] in parallel for lane < T!
  v_cmp_gt_u32_e32  vcc_lo, s27, v1
  s_and_saveexec_b32 s62, vcc_lo
  s_cbranch_execz .Lgd32_gb_skip
  v_mul_lo_u32      v46, v1, s46
  v_mul_hi_u32      v47, v1, s46
  v_add_co_u32      v46, vcc_lo, s14, v46
  v_add_co_ci_u32_e32 v47, vcc_lo, s15, v47, vcc_lo
  global_load_b32   v53, v[46:47], off    ; g[lane]
  v_mul_lo_u32      v46, v1, s49
  v_mul_hi_u32      v47, v1, s49
  v_add_co_u32      v46, vcc_lo, s16, v46
  v_add_co_ci_u32_e32 v47, vcc_lo, s17, v47, vcc_lo
  global_load_b32   v52, v[46:47], off    ; beta[lane]
.Lgd32_gb_skip:
  s_mov_b32 exec_lo, s62
  s_waitcnt vmcnt(0)
  v_and_b32_e32     v46, 3, v1
  v_lshlrev_b32_e32 v46, 3, v46
  v_bfe_i32         v45, v45, v46, 8      ; par[lane]
  v_lshlrev_b32_e32 v46, 2, v1
  ds_store_b32      v46, v45 offset:28800 ; sh_par[0..31]
  v_cmp_gt_u32_e32  vcc_lo, s27, v1
  s_and_saveexec_b32 s62, vcc_lo
  s_cbranch_execz .Lgd32_gb_st_skip
  ds_store_b32      v46, v53 offset:28672 ; temp raw g[0..T-1] in sh_log_g
  ds_store_b32      v46, v52 offset:28928 ; sh_beta[0..T-1]
.Lgd32_gb_st_skip:
  s_mov_b32 exec_lo, s62
  s_waitcnt lgkmcnt(0)
  ; Lane 0 computes prefix sh_log_g[u] & sh_gamma[u] in topo order u=0..T-1
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s62, vcc_lo
  s_cbranch_execz .Lgd32_lg_done
  s_mov_b32 s63, 0
.Lgd32_lg_lp:
  s_cmp_lt_u32 s63, s27
  s_cbranch_scc0 .Lgd32_lg_done
  s_lshl_b32 s60, s63, 2
  v_mov_b32_e32 v44, s60
  ds_load_b32   v45, v44 offset:28800     ; par
  ds_load_b32   v46, v44 offset:28672     ; raw g[u]
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s64, v45
  v_mov_b32_e32 v47, 0
  s_cmp_ge_i32 s64, 0
  s_cbranch_scc0 .Lgd32_lg_rt
  s_lshl_b32 s61, s64, 2
  v_mov_b32_e32 v48, s61
  ds_load_b32   v47, v48 offset:28672     ; sh_log_g[par]
  s_waitcnt lgkmcnt(0)
.Lgd32_lg_rt:
  v_add_f32_e32 v46, v46, v47             ; log_g[u]
  ds_store_b32  v44, v46 offset:28672     ; sh_log_g[u]
  v_mul_f32_e32 v47, 0x3fb8aa3b, v46
  v_exp_f32_e32 v47, v47                  ; gamma[u]
  ds_store_b32  v44, v47 offset:29056     ; sh_gamma[u]
  s_waitcnt lgkmcnt(0)
  s_add_u32 s63, s63, 1
  s_branch .Lgd32_lg_lp
.Lgd32_lg_done:
  s_mov_b32 exec_lo, s62

  ; Phase 0b: ALL 8 waves load + L2-norm k[u] in parallel (u = wave, wave+8, ...) into sh_k[u]
.Lgd32_p0_k:
  s_mov_b32 s63, s58
.Lgd32_klp:
  s_cmp_lt_u32 s63, s27
  s_cbranch_scc0 .Lgd32_p0_bar
  s_mul_i32    s60, s63, s40
  s_mul_hi_u32 s61, s63, s40
  s_add_u32    s68, s10, s60
  s_addc_u32   s69, s11, s61
  global_load_b128 v[24:27], v40, s[68:69]
  s_waitcnt vmcnt(0)
  s_bitcmp1_b32 s31, 3
  s_cbranch_scc0 .Lgd32_knol2
  v_mul_f32_e32  v37, v24, v24
  v_fmac_f32_e32 v37, v25, v25
  v_fmac_f32_e32 v37, v26, v26
  v_fmac_f32_e32 v37, v27, v27
  v_add_f32_dpp  v37, v37, v37 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v37, v37, v37 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v37, v37, v37 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v37, v37, v37 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v45, v37 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v37, v37, v45
  v_add_f32_e32  v37, s35, v37
  v_rsq_f32_e32  v37, v37
  v_mul_f32_e32  v24, v24, v37
  v_mul_f32_e32  v25, v25, v37
  v_mul_f32_e32  v26, v26, v37
  v_mul_f32_e32  v27, v27, v37
.Lgd32_knol2:
  s_lshl_b32 s60, s63, 9                  ; u * 512
  v_add_nc_u32_e32 v44, s60, v40
  ds_store_b128 v44, v[24:27]
  s_add_u32 s63, s63, 8
  s_branch .Lgd32_klp

.Lgd32_p0_bar:
  s_waitcnt vmcnt(0) lgkmcnt(0)
  s_barrier                               ; Barrier #1: sh_k, sh_par, sh_log_g, sh_beta, sh_gamma, S_0 all ready!

  ; Phase 1: ALL 8 waves precompute qinv[u], sh_wkq[u][u], and ancestor sh_wkk[u][p], sh_wkq[u][p]
  s_mov_b32 s63, s58
.Lgd32_p1lp:
  s_cmp_lt_u32 s63, s27
  s_cbranch_scc0 .Lgd32_p1_bar
  s_mul_i32    s60, s63, s37
  s_mul_hi_u32 s61, s63, s37
  s_add_u32    s68, s8,  s60
  s_addc_u32   s69, s9,  s61
  global_load_b128 v[20:23], v40, s[68:69]
  s_lshl_b32 s60, s63, 9
  v_add_nc_u32_e32 v44, s60, v40
  ds_load_b128 v[24:27], v44              ; k_u
  s_lshl_b32 s60, s63, 2
  v_mov_b32_e32 v45, s60
  ds_load_b32  v46, v45 offset:28800      ; par_u
  ds_load_b32  v47, v45 offset:28672      ; log_g_u
  s_waitcnt vmcnt(0) lgkmcnt(0)
  v_readfirstlane_b32 s67, v46            ; p = par_u
  v_readfirstlane_b32 s65, v47            ; log_g_u

  v_mov_b32_e32 v36, 0x3f800000           ; qinv = 1.0f
  s_bitcmp1_b32 s31, 3
  s_cbranch_scc0 .Lgd32_qnol2
  v_mul_f32_e32  v36, v20, v20
  v_fmac_f32_e32 v36, v21, v21
  v_fmac_f32_e32 v36, v22, v22
  v_fmac_f32_e32 v36, v23, v23
  v_add_f32_dpp  v36, v36, v36 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v36, v36, v36 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v36, v36, v36 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v36, v36, v36 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v44, v36 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v36, v36, v44
  v_add_f32_e32  v36, s35, v36
  v_rsq_f32_e32  v36, v36
  v_mul_f32_e32  v20, v20, v36
  v_mul_f32_e32  v21, v21, v36
  v_mul_f32_e32  v22, v22, v36
  v_mul_f32_e32  v23, v23, v36
.Lgd32_qnol2:
  ; Self dot(k_u, q_u) -> v56
  v_mul_f32_e32  v56, v24, v20
  v_fmac_f32_e32 v56, v25, v21
  v_fmac_f32_e32 v56, v26, v22
  v_fmac_f32_e32 v56, v27, v23
  v_add_f32_dpp  v56, v56, v56 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v56, v56, v56 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v56, v56, v56 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v56, v56, v56 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v54, v56 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v56, v56, v54
  ; Lane 0 stores sh_qinv[u] & sh_wkq[u][u]
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s62, vcc_lo
  s_cbranch_execz .Lgd32_s0_skip
  s_lshl_b32 s60, s63, 2
  v_mov_b32_e32 v44, s60
  ds_store_b32  v44, v36 offset:29184     ; sh_qinv[u]
  s_lshl_b32 s61, s63, 7                  ; u * 128
  s_add_u32  s61, s61, s60                ; u*128 + u*4
  v_mov_b32_e32 v44, s61
  ds_store_b32  v44, v56 offset:24576     ; sh_wkq[u][u]
.Lgd32_s0_skip:
  s_mov_b32 exec_lo, s62

  ; Walk ancestor chain p = par_u down to -1, filling sh_wkk[u][p] & sh_wkq[u][p]
  s_lshl_b32 s66, s63, 7                  ; u_row = u * 128
.Lgd32_p1_anc:
  s_cmp_ge_i32 s67, 0
  s_cbranch_scc0 .Lgd32_p1_nx
  s_lshl_b32 s60, s67, 9
  v_add_nc_u32_e32 v52, s60, v40
  ds_load_b128 v[44:47], v52              ; k_p
  s_lshl_b32 s60, s67, 2
  v_mov_b32_e32 v53, s60
  ds_load_b32  v54, v53 offset:28672      ; log_g_p
  ds_load_b32  v55, v53 offset:28800      ; next_par = sh_par[p]
  s_waitcnt lgkmcnt(0)
  s_mov_b32 s64, s67                      ; save p
  v_readfirstlane_b32 s67, v55            ; advance p = next_par

  v_sub_f32_e32 v58, s65, v54
  v_mul_f32_e32 v58, 0x3fb8aa3b, v58
  v_exp_f32_e32 v58, v58                  ; d_pu

  v_mul_f32_e32  v56, v44, v24
  v_fmac_f32_e32 v56, v45, v25
  v_fmac_f32_e32 v56, v46, v26
  v_fmac_f32_e32 v56, v47, v27
  v_mul_f32_e32  v57, v44, v20
  v_fmac_f32_e32 v57, v45, v21
  v_fmac_f32_e32 v57, v46, v22
  v_fmac_f32_e32 v57, v47, v23
  v_add_f32_dpp  v56, v56, v56 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v57, v57, v57 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v56, v56, v56 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v57, v57, v57 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v56, v56, v56 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v57, v57, v57 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v56, v56, v56 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v57, v57, v57 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v54, v56 offset:0x401f
  ds_swizzle_b32 v55, v57 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v56, v56, v54
  v_add_f32_e32  v57, v57, v55
  v_mul_f32_e32  v56, v56, v58            ; w_kk
  v_mul_f32_e32  v57, v57, v58            ; w_kq

  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s62, vcc_lo
  s_cbranch_execz .Lgd32_p1_st_sk
  s_lshl_b32 s60, s64, 2
  s_add_u32  s60, s66, s60                ; u*128 + p*4
  v_mov_b32_e32 v44, s60
  ds_store_b32  v44, v56 offset:20480     ; sh_wkk[u][p]
  ds_store_b32  v44, v57 offset:24576     ; sh_wkq[u][p]
.Lgd32_p1_st_sk:
  s_mov_b32 exec_lo, s62
  s_branch .Lgd32_p1_anc

.Lgd32_p1_nx:
  s_add_u32 s63, s63, 8
  s_branch .Lgd32_p1lp

.Lgd32_p1_bar:
  s_waitcnt lgkmcnt(0)
  s_barrier                               ; Barrier #2: ALL sh_wkk, sh_wkq, sh_qinv ready!

  ; Phase 2: ZERO-BARRIER u=0..T-1 loop across all 8 waves independently!
  s_mov_b32 s63, 0
.Lgd32_uloop:
  s_cmp_lt_u32 s63, s27
  s_cbranch_scc0 .Lgd32_udone

  global_load_b128 v[20:23], v40, s[8:9]  ; q[u] (L1 hit across all 8 waves!)
  global_load_b128 v[28:31], v3,  s[12:13]; v[u]
  s_lshl_b32 s60, s63, 9
  v_add_nc_u32_e32 v44, s60, v40
  ds_load_b128 v[24:27], v44              ; normalized k[u]
  s_lshl_b32 s60, s63, 2
  v_mov_b32_e32 v45, s60
  ds_load_b32  v46, v45 offset:28800      ; par_u
  ds_load_b32  v52, v45 offset:28928      ; beta_u
  ds_load_b32  v53, v45 offset:29056      ; gamma_u
  ds_load_b32  v54, v45 offset:29184      ; qinv_u
  s_waitcnt vmcnt(0) lgkmcnt(0)

  v_readfirstlane_b32 s67, v46            ; p = par_u
  v_readfirstlane_b32 s56, v52            ; beta_u
  v_readfirstlane_b32 s66, v53            ; gamma_u
  v_readfirstlane_b32 s65, v54            ; qinv_u

  v_mul_f32_e32 v20, s65, v20
  v_mul_f32_e32 v21, s65, v21
  v_mul_f32_e32 v22, s65, v22
  v_mul_f32_e32 v23, s65, v23

  ; proj[0..3] = gamma_u * dot(S_0, k_u), out[0..3] = gamma_u * dot(S_0, q_u)
  v_mul_f32_e32  v32, v4,  v24
  v_fmac_f32_e32 v32, v5,  v25
  v_fmac_f32_e32 v32, v6,  v26
  v_fmac_f32_e32 v32, v7,  v27
  v_mul_f32_e32  v33, v8,  v24
  v_fmac_f32_e32 v33, v9,  v25
  v_fmac_f32_e32 v33, v10, v26
  v_fmac_f32_e32 v33, v11, v27
  v_mul_f32_e32  v34, v12, v24
  v_fmac_f32_e32 v34, v13, v25
  v_fmac_f32_e32 v34, v14, v26
  v_fmac_f32_e32 v34, v15, v27
  v_mul_f32_e32  v35, v16, v24
  v_fmac_f32_e32 v35, v17, v25
  v_fmac_f32_e32 v35, v18, v26
  v_fmac_f32_e32 v35, v19, v27

  v_mul_f32_e32  v36, v4,  v20
  v_fmac_f32_e32 v36, v5,  v21
  v_fmac_f32_e32 v36, v6,  v22
  v_fmac_f32_e32 v36, v7,  v23
  v_mul_f32_e32  v37, v8,  v20
  v_fmac_f32_e32 v37, v9,  v21
  v_fmac_f32_e32 v37, v10, v22
  v_fmac_f32_e32 v37, v11, v23
  v_mul_f32_e32  v38, v12, v20
  v_fmac_f32_e32 v38, v13, v21
  v_fmac_f32_e32 v38, v14, v22
  v_fmac_f32_e32 v38, v15, v23
  v_mul_f32_e32  v39, v16, v20
  v_fmac_f32_e32 v39, v17, v21
  v_fmac_f32_e32 v39, v18, v22
  v_fmac_f32_e32 v39, v19, v23

  ; Reduce all 8 accumulators across 32 lanes
  v_add_f32_dpp  v32, v32, v32 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v33, v33, v33 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v34, v34, v34 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v35, v35, v35 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v36, v36, v36 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v37, v37, v37 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v38, v38, v38 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v39, v39, v39 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v32, v32, v32 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v33, v33, v33 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v34, v34, v34 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v35, v35, v35 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v36, v36, v36 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v37, v37, v37 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v38, v38, v38 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v39, v39, v39 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v32, v32, v32 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v33, v33, v33 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v34, v34, v34 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v35, v35, v35 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v36, v36, v36 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v37, v37, v37 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v38, v38, v38 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v39, v39, v39 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v32, v32, v32 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v33, v33, v33 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v34, v34, v34 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v35, v35, v35 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v36, v36, v36 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v37, v37, v37 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v38, v38, v38 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v39, v39, v39 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v44, v32 offset:0x401f
  ds_swizzle_b32 v45, v33 offset:0x401f
  ds_swizzle_b32 v46, v34 offset:0x401f
  ds_swizzle_b32 v47, v35 offset:0x401f
  ds_swizzle_b32 v48, v36 offset:0x401f
  ds_swizzle_b32 v49, v37 offset:0x401f
  ds_swizzle_b32 v50, v38 offset:0x401f
  ds_swizzle_b32 v51, v39 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v32, v32, v44
  v_add_f32_e32 v33, v33, v45
  v_add_f32_e32 v34, v34, v46
  v_add_f32_e32 v35, v35, v47
  v_add_f32_e32 v36, v36, v48
  v_add_f32_e32 v37, v37, v49
  v_add_f32_e32 v38, v38, v50
  v_add_f32_e32 v39, v39, v51
  v_mul_f32_e32 v32, s66, v32
  v_mul_f32_e32 v33, s66, v33
  v_mul_f32_e32 v34, s66, v34
  v_mul_f32_e32 v35, s66, v35
  v_mul_f32_e32 v36, s66, v36
  v_mul_f32_e32 v37, s66, v37
  v_mul_f32_e32 v38, s66, v38
  v_mul_f32_e32 v39, s66, v39

  ; Ultra-fast ancestor walk (ONLY 3 LDS loads + 8 FMAs per ancestor, ZERO DPP/exp/k_p!)
  s_lshl_b32 s64, s63, 7                  ; u * 128
.Lgd32_anc:
  s_cmp_ge_i32 s67, 0
  s_cbranch_scc0 .Lgd32_anc_dn
  s_lshl_b32 s60, s67, 4                  ; p * 16
  v_add_nc_u32_e32 v52, s60, v42
  ds_load_b128 v[48:51], v52              ; vtilde_p[0..3]
  s_lshl_b32 s60, s67, 2                  ; p * 4
  s_add_u32  s61, s64, s60                ; u*128 + p*4
  v_mov_b32_e32 v53, s61
  v_mov_b32_e32 v54, s60
  ds_load_b32  v56, v53 offset:20480      ; w_kk = sh_wkk[u][p]
  ds_load_b32  v57, v53 offset:24576      ; w_kq = sh_wkq[u][p]
  ds_load_b32  v55, v54 offset:28800      ; next_par = sh_par[p]
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s67, v55
  v_fmac_f32_e32 v32, v56, v48
  v_fmac_f32_e32 v33, v56, v49
  v_fmac_f32_e32 v34, v56, v50
  v_fmac_f32_e32 v35, v56, v51
  v_fmac_f32_e32 v36, v57, v48
  v_fmac_f32_e32 v37, v57, v49
  v_fmac_f32_e32 v38, v57, v50
  v_fmac_f32_e32 v39, v57, v51
  s_branch .Lgd32_anc

.Lgd32_anc_dn:
  ; vtilde_u[0..3] = (v_u - proj) * beta_u
  v_sub_f32_e32 v48, v28, v32
  v_sub_f32_e32 v49, v29, v33
  v_sub_f32_e32 v50, v30, v34
  v_sub_f32_e32 v51, v31, v35
  v_mul_f32_e32 v48, s56, v48
  v_mul_f32_e32 v49, s56, v49
  v_mul_f32_e32 v50, s56, v50
  v_mul_f32_e32 v51, s56, v51

  ; Self term w_self = sh_wkq[u][u] + store vtilde_u + store out (lane 0 only!)
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s62, vcc_lo
  s_cbranch_execz .Lgd32_st_skip
  s_lshl_b32 s60, s63, 4
  v_add_nc_u32_e32 v52, s60, v42
  ds_store_b128 v52, v[48:51]             ; sh_vtilde[wave][u]
  s_lshl_b32 s60, s63, 2
  s_add_u32  s60, s64, s60                ; u*128 + u*4
  v_mov_b32_e32 v53, s60
  ds_load_b32 v56, v53 offset:24576       ; sh_wkq[u][u]
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v36, v56, v48
  v_fmac_f32_e32 v37, v56, v49
  v_fmac_f32_e32 v38, v56, v50
  v_fmac_f32_e32 v39, v56, v51
  v_mul_f32_e32  v36, s32, v36
  v_mul_f32_e32  v37, s32, v37
  v_mul_f32_e32  v38, s32, v38
  v_mul_f32_e32  v39, s32, v39
  global_store_b128 v3, v[36:39], s[20:21]
.Lgd32_st_skip:
  s_mov_b32 exec_lo, s62

  s_add_u32  s8,  s8,  s37
  s_addc_u32 s9,  s9,  0
  s_add_u32  s12, s12, s43
  s_addc_u32 s13, s13, 0
  s_add_u32  s20, s20, s59
  s_addc_u32 s21, s21, 0
  s_add_u32  s63, s63, 1
  s_branch .Lgd32_uloop

.Lgd32_udone:
  s_bitcmp1_b32 s31, 4
  s_cbranch_scc1 .Lgd32_exit
  global_store_b128 v41, v[4:7],   s[22:23] offset:0
  global_store_b128 v41, v[8:11],  s[22:23] offset:512
  global_store_b128 v41, v[12:15], s[22:23] offset:1024
  global_store_b128 v41, v[16:19], s[22:23] offset:1536
.Lgd32_exit:
  s_endpgm
.end_kernel


; =========================================================================
; qwen_moe_route_softmax_spec_f32:
;   4-Wave32 (wg=128) Register-Resident Fused SOFTMAX + MOE_SPEC_MASK
;   + ARGSORT + TOPK + NORM + SCALE for E <= 256, T <= 64, K <= 16, n_kept <= 32!
;   Phase 1 & Phase 3 run 4 tokens in parallel across 4 waves! Only 2 s_barriers!
;   grid = { 1, 1, 1 }, wg = { 128, 1, 1 }, LDS = 5632 B:
;     +0    .. 4095 : sh_agg_w[4][256]  (f32, 1024 B/wave)
;     +4096 .. 4607 : sh_prot_w[4][32]  (u32, 128 B/wave)
;     +4608 .. 4863 : sh_max[64]        (f32)
;     +4864 .. 5119 : sh_invsum[64]     (f32)
;     +5120 .. 5247 : sh_kept[32]       (u32)
;     +5248 .. 5251 : sh_n_kept         (u32)
;     +5312 .. 5567 : sh_sel_w[4][16]   (f32, 64 B/wave)
; =========================================================================
.kernel qwen_moe_route_softmax_spec_f32
  .workgroup_id x
  .vgprs 44
  .sgprs 52
  .lds 5632
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  v_and_b32_e32     v39, 31, v0           ; lane (0..31)
  v_lshrrev_b32_e32 v38, 5,  v0           ; wave (0..3)
  v_readfirstlane_b32 s44, v38            ; s44 = wave (0..3)
  s_load_b128 s[4:7],   s[0:1], 0x00      ; logits_va[4:5], ids_va[6:7]
  s_load_b128 s[8:11],  s[0:1], 0x10      ; weights_va[8:9], pad0_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x20      ; E(12), K(13), T(14), budget(15)
  s_load_b128 s[16:19], s[0:1], 0x30      ; n_protected(16), ids_nb1(17), logits_nb1(18), eps(19)
  s_load_b128 s[20:23], s[0:1], 0x40      ; scale(20), flags(21), clamp_max(22), pad(23)
  s_waitcnt lgkmcnt(0)

  s_min_u32 s24, s16, s14                 ; P_eff = min(n_protected, T)
  s_min_u32 s25, s13, s12                 ; K_eff = min(K, E)
  s_lshl_b32 s40, s13, 2                  ; w_nb1 = K * 4
  s_lshl_b32 s45, s44, 6                  ; wave * 64 (for sh_sel_w)

  v_mov_b32_e32 v16, 0
  v_mov_b32_e32 v17, 0
  v_mov_b32_e32 v18, 0
  v_mov_b32_e32 v19, 0
  v_mov_b32_e32 v20, 0
  v_mov_b32_e32 v21, 0
  v_mov_b32_e32 v22, 0
  v_mov_b32_e32 v23, 0
  v_mov_b32_e32 v24, 0

  ; Phase 1: 4 waves process t = wave, wave+4, ... in parallel!
  s_mov_b32 s30, s44
.Lqms_p1_tlp:
  s_cmp_lt_u32 s30, s14
  s_cbranch_scc0 .Lqms_p1_done

  s_mul_i32    s38, s30, s18
  s_mul_hi_u32 s39, s30, s18
  s_add_u32    s32, s4,  s38
  s_addc_u32   s33, s5,  s39
  v_add_nc_u32_e32  v8, 0, v39
  v_mov_b32_e32     v0, 0xff800000
  v_cmp_gt_u32_e32  vcc_lo, s12, v8
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz   .Lqms_ld_0
  v_lshlrev_b32_e32 v9, 2, v8
  global_load_b32   v0, v9, s[32:33]
.Lqms_ld_0:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32  v8, 32, v39
  v_mov_b32_e32     v1, 0xff800000
  v_cmp_gt_u32_e32  vcc_lo, s12, v8
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz   .Lqms_ld_1
  v_lshlrev_b32_e32 v9, 2, v8
  global_load_b32   v1, v9, s[32:33]
.Lqms_ld_1:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32  v8, 64, v39
  v_mov_b32_e32     v2, 0xff800000
  v_cmp_gt_u32_e32  vcc_lo, s12, v8
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz   .Lqms_ld_2
  v_lshlrev_b32_e32 v9, 2, v8
  global_load_b32   v2, v9, s[32:33]
.Lqms_ld_2:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32  v8, 96, v39
  v_mov_b32_e32     v3, 0xff800000
  v_cmp_gt_u32_e32  vcc_lo, s12, v8
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz   .Lqms_ld_3
  v_lshlrev_b32_e32 v9, 2, v8
  global_load_b32   v3, v9, s[32:33]
.Lqms_ld_3:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32  v8, 128, v39
  v_mov_b32_e32     v4, 0xff800000
  v_cmp_gt_u32_e32  vcc_lo, s12, v8
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz   .Lqms_ld_4
  v_lshlrev_b32_e32 v9, 2, v8
  global_load_b32   v4, v9, s[32:33]
.Lqms_ld_4:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32  v8, 160, v39
  v_mov_b32_e32     v5, 0xff800000
  v_cmp_gt_u32_e32  vcc_lo, s12, v8
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz   .Lqms_ld_5
  v_lshlrev_b32_e32 v9, 2, v8
  global_load_b32   v5, v9, s[32:33]
.Lqms_ld_5:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32  v8, 192, v39
  v_mov_b32_e32     v6, 0xff800000
  v_cmp_gt_u32_e32  vcc_lo, s12, v8
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz   .Lqms_ld_6
  v_lshlrev_b32_e32 v9, 2, v8
  global_load_b32   v6, v9, s[32:33]
.Lqms_ld_6:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32  v8, 224, v39
  v_mov_b32_e32     v7, 0xff800000
  v_cmp_gt_u32_e32  vcc_lo, s12, v8
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz   .Lqms_ld_7
  v_lshlrev_b32_e32 v9, 2, v8
  global_load_b32   v7, v9, s[32:33]
.Lqms_ld_7:
  s_mov_b32 exec_lo, s28
  s_waitcnt vmcnt(0)

  v_max_f32_e32 v25, v0, v1
  v_max_f32_e32 v26, v2, v3
  v_max_f32_e32 v27, v4, v5
  v_max_f32_e32 v28, v6, v7
  v_max_f32_e32 v25, v25, v26
  v_max_f32_e32 v27, v27, v28
  v_max_f32_e32 v25, v25, v27
  v_max_f32_dpp v25, v25, v25 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v25, v25, v25 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v25, v25, v25 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v25, v25, v25 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v26, v25 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v25, v25, v26

  v_mov_b32_e32 v26, 0
  v_sub_f32_e32 v0, v0, v25
  v_mul_f32_e32 v0, 0x3fb8aa3b, v0
  v_exp_f32_e32 v0, v0
  v_add_f32_e32 v26, v26, v0
  v_sub_f32_e32 v1, v1, v25
  v_mul_f32_e32 v1, 0x3fb8aa3b, v1
  v_exp_f32_e32 v1, v1
  v_add_f32_e32 v26, v26, v1
  v_sub_f32_e32 v2, v2, v25
  v_mul_f32_e32 v2, 0x3fb8aa3b, v2
  v_exp_f32_e32 v2, v2
  v_add_f32_e32 v26, v26, v2
  v_sub_f32_e32 v3, v3, v25
  v_mul_f32_e32 v3, 0x3fb8aa3b, v3
  v_exp_f32_e32 v3, v3
  v_add_f32_e32 v26, v26, v3
  v_sub_f32_e32 v4, v4, v25
  v_mul_f32_e32 v4, 0x3fb8aa3b, v4
  v_exp_f32_e32 v4, v4
  v_add_f32_e32 v26, v26, v4
  v_sub_f32_e32 v5, v5, v25
  v_mul_f32_e32 v5, 0x3fb8aa3b, v5
  v_exp_f32_e32 v5, v5
  v_add_f32_e32 v26, v26, v5
  v_sub_f32_e32 v6, v6, v25
  v_mul_f32_e32 v6, 0x3fb8aa3b, v6
  v_exp_f32_e32 v6, v6
  v_add_f32_e32 v26, v26, v6
  v_sub_f32_e32 v7, v7, v25
  v_mul_f32_e32 v7, 0x3fb8aa3b, v7
  v_exp_f32_e32 v7, v7
  v_add_f32_e32 v26, v26, v7
  v_add_f32_dpp v26, v26, v26 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v26, v26, v26 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v26, v26, v26 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v26, v26, v26 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v27, v26 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v26, v26, v27
  v_rcp_f32_e32 v26, v26

  v_cmp_eq_u32_e32 vcc_lo, 0, v39
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lqms_sm_skip
  s_lshl_b32 s38, s30, 2
  v_mov_b32_e32 v27, s38
  ds_store_b32 v27, v25 offset:4608       ; sh_max[t]
  ds_store_b32 v27, v26 offset:4864       ; sh_invsum[t]
.Lqms_sm_skip:
  s_mov_b32 exec_lo, s28
  v_mul_f32_e32 v0, v0, v26
  v_add_f32_e32 v16, v16, v0
  v_mul_f32_e32 v1, v1, v26
  v_add_f32_e32 v17, v17, v1
  v_mul_f32_e32 v2, v2, v26
  v_add_f32_e32 v18, v18, v2
  v_mul_f32_e32 v3, v3, v26
  v_add_f32_e32 v19, v19, v3
  v_mul_f32_e32 v4, v4, v26
  v_add_f32_e32 v20, v20, v4
  v_mul_f32_e32 v5, v5, v26
  v_add_f32_e32 v21, v21, v5
  v_mul_f32_e32 v6, v6, v26
  v_add_f32_e32 v22, v22, v6
  v_mul_f32_e32 v7, v7, v26
  v_add_f32_e32 v23, v23, v7
  s_cmp_lt_u32 s30, s24
  s_cbranch_scc0 .Lqms_p1_tnx
  v_add_nc_u32_e32 v8, 0, v39
  v_cmp_le_u32_e32 vcc_lo, s12, v8
  v_mov_b32_e32    v9, 0xff800000
  v_cndmask_b32_e32 v0, v0, v9, vcc_lo
  v_add_nc_u32_e32 v8, 32, v39
  v_cmp_le_u32_e32 vcc_lo, s12, v8
  v_mov_b32_e32    v9, 0xff800000
  v_cndmask_b32_e32 v1, v1, v9, vcc_lo
  v_add_nc_u32_e32 v8, 64, v39
  v_cmp_le_u32_e32 vcc_lo, s12, v8
  v_mov_b32_e32    v9, 0xff800000
  v_cndmask_b32_e32 v2, v2, v9, vcc_lo
  v_add_nc_u32_e32 v8, 96, v39
  v_cmp_le_u32_e32 vcc_lo, s12, v8
  v_mov_b32_e32    v9, 0xff800000
  v_cndmask_b32_e32 v3, v3, v9, vcc_lo
  v_add_nc_u32_e32 v8, 128, v39
  v_cmp_le_u32_e32 vcc_lo, s12, v8
  v_mov_b32_e32    v9, 0xff800000
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_add_nc_u32_e32 v8, 160, v39
  v_cmp_le_u32_e32 vcc_lo, s12, v8
  v_mov_b32_e32    v9, 0xff800000
  v_cndmask_b32_e32 v5, v5, v9, vcc_lo
  v_add_nc_u32_e32 v8, 192, v39
  v_cmp_le_u32_e32 vcc_lo, s12, v8
  v_mov_b32_e32    v9, 0xff800000
  v_cndmask_b32_e32 v6, v6, v9, vcc_lo
  v_add_nc_u32_e32 v8, 224, v39
  v_cmp_le_u32_e32 vcc_lo, s12, v8
  v_mov_b32_e32    v9, 0xff800000
  v_cndmask_b32_e32 v7, v7, v9, vcc_lo
  s_mov_b32 s31, 0
.Lqms_p1_klp:
  s_cmp_lt_u32 s31, s25
  s_cbranch_scc0 .Lqms_p1_tnx
  v_mov_b32_e32 v27, v0
  v_mov_b32_e32 v28, v39
  v_add_nc_u32_e32 v29, 32, v39
  v_cmp_gt_f32_e32 vcc_lo, v1, v27
  v_cndmask_b32_e32 v27, v27, v1, vcc_lo
  v_cndmask_b32_e32 v28, v28, v29, vcc_lo
  v_add_nc_u32_e32 v29, 64, v39
  v_cmp_gt_f32_e32 vcc_lo, v2, v27
  v_cndmask_b32_e32 v27, v27, v2, vcc_lo
  v_cndmask_b32_e32 v28, v28, v29, vcc_lo
  v_add_nc_u32_e32 v29, 96, v39
  v_cmp_gt_f32_e32 vcc_lo, v3, v27
  v_cndmask_b32_e32 v27, v27, v3, vcc_lo
  v_cndmask_b32_e32 v28, v28, v29, vcc_lo
  v_add_nc_u32_e32 v29, 128, v39
  v_cmp_gt_f32_e32 vcc_lo, v4, v27
  v_cndmask_b32_e32 v27, v27, v4, vcc_lo
  v_cndmask_b32_e32 v28, v28, v29, vcc_lo
  v_add_nc_u32_e32 v29, 160, v39
  v_cmp_gt_f32_e32 vcc_lo, v5, v27
  v_cndmask_b32_e32 v27, v27, v5, vcc_lo
  v_cndmask_b32_e32 v28, v28, v29, vcc_lo
  v_add_nc_u32_e32 v29, 192, v39
  v_cmp_gt_f32_e32 vcc_lo, v6, v27
  v_cndmask_b32_e32 v27, v27, v6, vcc_lo
  v_cndmask_b32_e32 v28, v28, v29, vcc_lo
  v_add_nc_u32_e32 v29, 224, v39
  v_cmp_gt_f32_e32 vcc_lo, v7, v27
  v_cndmask_b32_e32 v27, v27, v7, vcc_lo
  v_cndmask_b32_e32 v28, v28, v29, vcc_lo
  v_mov_b32_dpp     v29, v27 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp     v30, v28 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_cmp_gt_f32_e32  vcc_lo, v29, v27
  s_mov_b32         s27, vcc_lo
  v_cmp_eq_f32_e32  vcc_lo, v29, v27
  s_mov_b32         s28, vcc_lo
  v_cmp_lt_u32_e32  vcc_lo, v30, v28
  s_and_b32         s28, s28, vcc_lo
  s_or_b32          vcc_lo, s27, s28
  v_cndmask_b32_e32 v27, v27, v29, vcc_lo
  v_cndmask_b32_e32 v28, v28, v30, vcc_lo
  v_mov_b32_dpp     v29, v27 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp     v30, v28 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_cmp_gt_f32_e32  vcc_lo, v29, v27
  s_mov_b32         s27, vcc_lo
  v_cmp_eq_f32_e32  vcc_lo, v29, v27
  s_mov_b32         s28, vcc_lo
  v_cmp_lt_u32_e32  vcc_lo, v30, v28
  s_and_b32         s28, s28, vcc_lo
  s_or_b32          vcc_lo, s27, s28
  v_cndmask_b32_e32 v27, v27, v29, vcc_lo
  v_cndmask_b32_e32 v28, v28, v30, vcc_lo
  v_mov_b32_dpp     v29, v27 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp     v30, v28 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_cmp_gt_f32_e32  vcc_lo, v29, v27
  s_mov_b32         s27, vcc_lo
  v_cmp_eq_f32_e32  vcc_lo, v29, v27
  s_mov_b32         s28, vcc_lo
  v_cmp_lt_u32_e32  vcc_lo, v30, v28
  s_and_b32         s28, s28, vcc_lo
  s_or_b32          vcc_lo, s27, s28
  v_cndmask_b32_e32 v27, v27, v29, vcc_lo
  v_cndmask_b32_e32 v28, v28, v30, vcc_lo
  v_mov_b32_dpp     v29, v27 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp     v30, v28 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_cmp_gt_f32_e32  vcc_lo, v29, v27
  s_mov_b32         s27, vcc_lo
  v_cmp_eq_f32_e32  vcc_lo, v29, v27
  s_mov_b32         s28, vcc_lo
  v_cmp_lt_u32_e32  vcc_lo, v30, v28
  s_and_b32         s28, s28, vcc_lo
  s_or_b32          vcc_lo, s27, s28
  v_cndmask_b32_e32 v27, v27, v29, vcc_lo
  v_cndmask_b32_e32 v28, v28, v30, vcc_lo
  ds_swizzle_b32    v29, v27 offset:0x401f
  ds_swizzle_b32    v30, v28 offset:0x401f
  s_waitcnt         lgkmcnt(0)
  v_cmp_gt_f32_e32  vcc_lo, v29, v27
  s_mov_b32         s27, vcc_lo
  v_cmp_eq_f32_e32  vcc_lo, v29, v27
  s_mov_b32         s28, vcc_lo
  v_cmp_lt_u32_e32  vcc_lo, v30, v28
  s_and_b32         s28, s28, vcc_lo
  s_or_b32          vcc_lo, s27, s28
  v_cndmask_b32_e32 v27, v27, v29, vcc_lo
  v_cndmask_b32_e32 v28, v28, v30, vcc_lo
  v_readfirstlane_b32 s34, v28
  s_and_b32  s35, s34, 31
  s_lshr_b32 s36, s34, 5
  s_lshl_b32 s37, 1, s36
  v_cmp_eq_u32_e32 vcc_lo, s35, v39
  v_or_b32_e32 v29, s37, v24
  v_cndmask_b32_e32 v24, v24, v29, vcc_lo
  v_add_nc_u32_e32 v29, 0, v39
  v_cmp_eq_u32_e32 vcc_lo, s34, v29
  v_mov_b32_e32    v30, 0xff800000
  v_cndmask_b32_e32 v0, v0, v30, vcc_lo
  v_add_nc_u32_e32 v29, 32, v39
  v_cmp_eq_u32_e32 vcc_lo, s34, v29
  v_mov_b32_e32    v30, 0xff800000
  v_cndmask_b32_e32 v1, v1, v30, vcc_lo
  v_add_nc_u32_e32 v29, 64, v39
  v_cmp_eq_u32_e32 vcc_lo, s34, v29
  v_mov_b32_e32    v30, 0xff800000
  v_cndmask_b32_e32 v2, v2, v30, vcc_lo
  v_add_nc_u32_e32 v29, 96, v39
  v_cmp_eq_u32_e32 vcc_lo, s34, v29
  v_mov_b32_e32    v30, 0xff800000
  v_cndmask_b32_e32 v3, v3, v30, vcc_lo
  v_add_nc_u32_e32 v29, 128, v39
  v_cmp_eq_u32_e32 vcc_lo, s34, v29
  v_mov_b32_e32    v30, 0xff800000
  v_cndmask_b32_e32 v4, v4, v30, vcc_lo
  v_add_nc_u32_e32 v29, 160, v39
  v_cmp_eq_u32_e32 vcc_lo, s34, v29
  v_mov_b32_e32    v30, 0xff800000
  v_cndmask_b32_e32 v5, v5, v30, vcc_lo
  v_add_nc_u32_e32 v29, 192, v39
  v_cmp_eq_u32_e32 vcc_lo, s34, v29
  v_mov_b32_e32    v30, 0xff800000
  v_cndmask_b32_e32 v6, v6, v30, vcc_lo
  v_add_nc_u32_e32 v29, 224, v39
  v_cmp_eq_u32_e32 vcc_lo, s34, v29
  v_mov_b32_e32    v30, 0xff800000
  v_cndmask_b32_e32 v7, v7, v30, vcc_lo
  s_add_u32 s31, s31, 1
  s_branch .Lqms_p1_klp

.Lqms_p1_tnx:
  s_add_u32 s30, s30, 4
  s_branch .Lqms_p1_tlp

  ; Write wave's agg[0..7] -> sh_agg_w[wave] (@ wave*1024) & prot_mask -> sh_prot_w[wave] (@ 4096 + wave*128)
.Lqms_p1_done:
  s_lshl_b32 s38, s44, 10                 ; wave * 1024
  v_lshlrev_b32_e32 v27, 2, v39           ; lane * 4
  v_add_nc_u32_e32  v28, s38, v27
  ds_store_b32 v28, v16 offset:0
  ds_store_b32 v28, v17 offset:128
  ds_store_b32 v28, v18 offset:256
  ds_store_b32 v28, v19 offset:384
  ds_store_b32 v28, v20 offset:512
  ds_store_b32 v28, v21 offset:640
  ds_store_b32 v28, v22 offset:768
  ds_store_b32 v28, v23 offset:896
  s_lshl_b32 s38, s44, 7                  ; wave * 128
  v_add_nc_u32_e32 v28, s38, v27
  ds_store_b32 v28, v24 offset:4096
  s_waitcnt lgkmcnt(0)
  s_barrier                               ; Barrier #1

  ; Phase 2: Wave 0 reduces sh_agg_w[0..3] & sh_prot_w[0..3], picks kept experts -> sh_kept + sh_n_kept
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc0 .Lqms_p2_wait

  ; Reduce sh_agg_w[1..3] into v[16:23] and sh_prot_w[1..3] into v24
  v_lshlrev_b32_e32 v27, 2, v39
  ds_load_b32 v28, v27 offset:4224        ; prot_w[1]
  ds_load_b32 v29, v27 offset:4352        ; prot_w[2]
  ds_load_b32 v30, v27 offset:4480        ; prot_w[3]
  s_waitcnt lgkmcnt(0)
  v_or_b32_e32 v24, v24, v28
  v_or_b32_e32 v24, v24, v29
  v_or_b32_e32 v24, v24, v30
  ds_load_b32 v28, v27 offset:1024
  ds_load_b32 v29, v27 offset:2048
  ds_load_b32 v30, v27 offset:3072
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v16, v16, v28
  v_add_f32_e32 v16, v16, v29
  v_add_f32_e32 v16, v16, v30
  ds_load_b32 v28, v27 offset:1152
  ds_load_b32 v29, v27 offset:2176
  ds_load_b32 v30, v27 offset:3200
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v17, v17, v28
  v_add_f32_e32 v17, v17, v29
  v_add_f32_e32 v17, v17, v30
  ds_load_b32 v28, v27 offset:1280
  ds_load_b32 v29, v27 offset:2304
  ds_load_b32 v30, v27 offset:3328
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v18, v18, v28
  v_add_f32_e32 v18, v18, v29
  v_add_f32_e32 v18, v18, v30
  ds_load_b32 v28, v27 offset:1408
  ds_load_b32 v29, v27 offset:2432
  ds_load_b32 v30, v27 offset:3456
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v19, v19, v28
  v_add_f32_e32 v19, v19, v29
  v_add_f32_e32 v19, v19, v30
  ds_load_b32 v28, v27 offset:1536
  ds_load_b32 v29, v27 offset:2560
  ds_load_b32 v30, v27 offset:3584
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v20, v20, v28
  v_add_f32_e32 v20, v20, v29
  v_add_f32_e32 v20, v20, v30
  ds_load_b32 v28, v27 offset:1664
  ds_load_b32 v29, v27 offset:2688
  ds_load_b32 v30, v27 offset:3712
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v21, v21, v28
  v_add_f32_e32 v21, v21, v29
  v_add_f32_e32 v21, v21, v30
  ds_load_b32 v28, v27 offset:1792
  ds_load_b32 v29, v27 offset:2816
  ds_load_b32 v30, v27 offset:3840
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v22, v22, v28
  v_add_f32_e32 v22, v22, v29
  v_add_f32_e32 v22, v22, v30
  ds_load_b32 v28, v27 offset:1920
  ds_load_b32 v29, v27 offset:2944
  ds_load_b32 v30, v27 offset:3968
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v23, v23, v28
  v_add_f32_e32 v23, v23, v29
  v_add_f32_e32 v23, v23, v30
  s_mov_b32 s30, 0                        ; n_kept = 0
  v_add_nc_u32_e32 v8, 0, v39
  v_cmp_le_u32_e32 vcc_lo, s12, v8
  v_mov_b32_e32    v9, 0xff800000
  v_cndmask_b32_e32 v16, v16, v9, vcc_lo
  v_and_b32_e32    v8, 1, v24
  v_cmp_ne_u32_e32 vcc_lo, 0, v8
  v_cndmask_b32_e32 v16, v16, v9, vcc_lo
  s_mov_b32 s31, vcc_lo
.Lqms_p2_b0:
  s_cmp_eq_u32 s31, 0
  s_cbranch_scc1 .Lqms_p2_d0
  s_ctz_i32_b32 s34, s31
  s_lshl_b32    s35, 1, s34
  s_xor_b32     s31, s31, s35
  s_add_u32     s36, s34, 0
  v_cmp_eq_u32_e32 vcc_lo, 0, v39
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lqms_p2_s0
  s_lshl_b32    s37, s30, 2
  v_mov_b32_e32 v27, s37
  v_mov_b32_e32 v28, s36
  ds_store_b32  v27, v28 offset:5120      ; sh_kept[n_kept]
.Lqms_p2_s0:
  s_mov_b32 exec_lo, s28
  s_add_u32 s30, s30, 1
  s_branch .Lqms_p2_b0
.Lqms_p2_d0:
  v_add_nc_u32_e32 v8, 32, v39
  v_cmp_le_u32_e32 vcc_lo, s12, v8
  v_mov_b32_e32    v9, 0xff800000
  v_cndmask_b32_e32 v17, v17, v9, vcc_lo
  v_and_b32_e32    v8, 2, v24
  v_cmp_ne_u32_e32 vcc_lo, 0, v8
  v_cndmask_b32_e32 v17, v17, v9, vcc_lo
  s_mov_b32 s31, vcc_lo
.Lqms_p2_b1:
  s_cmp_eq_u32 s31, 0
  s_cbranch_scc1 .Lqms_p2_d1
  s_ctz_i32_b32 s34, s31
  s_lshl_b32    s35, 1, s34
  s_xor_b32     s31, s31, s35
  s_add_u32     s36, s34, 32
  v_cmp_eq_u32_e32 vcc_lo, 0, v39
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lqms_p2_s1
  s_lshl_b32    s37, s30, 2
  v_mov_b32_e32 v27, s37
  v_mov_b32_e32 v28, s36
  ds_store_b32  v27, v28 offset:5120      ; sh_kept[n_kept]
.Lqms_p2_s1:
  s_mov_b32 exec_lo, s28
  s_add_u32 s30, s30, 1
  s_branch .Lqms_p2_b1
.Lqms_p2_d1:
  v_add_nc_u32_e32 v8, 64, v39
  v_cmp_le_u32_e32 vcc_lo, s12, v8
  v_mov_b32_e32    v9, 0xff800000
  v_cndmask_b32_e32 v18, v18, v9, vcc_lo
  v_and_b32_e32    v8, 4, v24
  v_cmp_ne_u32_e32 vcc_lo, 0, v8
  v_cndmask_b32_e32 v18, v18, v9, vcc_lo
  s_mov_b32 s31, vcc_lo
.Lqms_p2_b2:
  s_cmp_eq_u32 s31, 0
  s_cbranch_scc1 .Lqms_p2_d2
  s_ctz_i32_b32 s34, s31
  s_lshl_b32    s35, 1, s34
  s_xor_b32     s31, s31, s35
  s_add_u32     s36, s34, 64
  v_cmp_eq_u32_e32 vcc_lo, 0, v39
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lqms_p2_s2
  s_lshl_b32    s37, s30, 2
  v_mov_b32_e32 v27, s37
  v_mov_b32_e32 v28, s36
  ds_store_b32  v27, v28 offset:5120      ; sh_kept[n_kept]
.Lqms_p2_s2:
  s_mov_b32 exec_lo, s28
  s_add_u32 s30, s30, 1
  s_branch .Lqms_p2_b2
.Lqms_p2_d2:
  v_add_nc_u32_e32 v8, 96, v39
  v_cmp_le_u32_e32 vcc_lo, s12, v8
  v_mov_b32_e32    v9, 0xff800000
  v_cndmask_b32_e32 v19, v19, v9, vcc_lo
  v_and_b32_e32    v8, 8, v24
  v_cmp_ne_u32_e32 vcc_lo, 0, v8
  v_cndmask_b32_e32 v19, v19, v9, vcc_lo
  s_mov_b32 s31, vcc_lo
.Lqms_p2_b3:
  s_cmp_eq_u32 s31, 0
  s_cbranch_scc1 .Lqms_p2_d3
  s_ctz_i32_b32 s34, s31
  s_lshl_b32    s35, 1, s34
  s_xor_b32     s31, s31, s35
  s_add_u32     s36, s34, 96
  v_cmp_eq_u32_e32 vcc_lo, 0, v39
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lqms_p2_s3
  s_lshl_b32    s37, s30, 2
  v_mov_b32_e32 v27, s37
  v_mov_b32_e32 v28, s36
  ds_store_b32  v27, v28 offset:5120      ; sh_kept[n_kept]
.Lqms_p2_s3:
  s_mov_b32 exec_lo, s28
  s_add_u32 s30, s30, 1
  s_branch .Lqms_p2_b3
.Lqms_p2_d3:
  v_add_nc_u32_e32 v8, 128, v39
  v_cmp_le_u32_e32 vcc_lo, s12, v8
  v_mov_b32_e32    v9, 0xff800000
  v_cndmask_b32_e32 v20, v20, v9, vcc_lo
  v_and_b32_e32    v8, 16, v24
  v_cmp_ne_u32_e32 vcc_lo, 0, v8
  v_cndmask_b32_e32 v20, v20, v9, vcc_lo
  s_mov_b32 s31, vcc_lo
.Lqms_p2_b4:
  s_cmp_eq_u32 s31, 0
  s_cbranch_scc1 .Lqms_p2_d4
  s_ctz_i32_b32 s34, s31
  s_lshl_b32    s35, 1, s34
  s_xor_b32     s31, s31, s35
  s_add_u32     s36, s34, 128
  v_cmp_eq_u32_e32 vcc_lo, 0, v39
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lqms_p2_s4
  s_lshl_b32    s37, s30, 2
  v_mov_b32_e32 v27, s37
  v_mov_b32_e32 v28, s36
  ds_store_b32  v27, v28 offset:5120      ; sh_kept[n_kept]
.Lqms_p2_s4:
  s_mov_b32 exec_lo, s28
  s_add_u32 s30, s30, 1
  s_branch .Lqms_p2_b4
.Lqms_p2_d4:
  v_add_nc_u32_e32 v8, 160, v39
  v_cmp_le_u32_e32 vcc_lo, s12, v8
  v_mov_b32_e32    v9, 0xff800000
  v_cndmask_b32_e32 v21, v21, v9, vcc_lo
  v_and_b32_e32    v8, 32, v24
  v_cmp_ne_u32_e32 vcc_lo, 0, v8
  v_cndmask_b32_e32 v21, v21, v9, vcc_lo
  s_mov_b32 s31, vcc_lo
.Lqms_p2_b5:
  s_cmp_eq_u32 s31, 0
  s_cbranch_scc1 .Lqms_p2_d5
  s_ctz_i32_b32 s34, s31
  s_lshl_b32    s35, 1, s34
  s_xor_b32     s31, s31, s35
  s_add_u32     s36, s34, 160
  v_cmp_eq_u32_e32 vcc_lo, 0, v39
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lqms_p2_s5
  s_lshl_b32    s37, s30, 2
  v_mov_b32_e32 v27, s37
  v_mov_b32_e32 v28, s36
  ds_store_b32  v27, v28 offset:5120      ; sh_kept[n_kept]
.Lqms_p2_s5:
  s_mov_b32 exec_lo, s28
  s_add_u32 s30, s30, 1
  s_branch .Lqms_p2_b5
.Lqms_p2_d5:
  v_add_nc_u32_e32 v8, 192, v39
  v_cmp_le_u32_e32 vcc_lo, s12, v8
  v_mov_b32_e32    v9, 0xff800000
  v_cndmask_b32_e32 v22, v22, v9, vcc_lo
  v_and_b32_e32    v8, 64, v24
  v_cmp_ne_u32_e32 vcc_lo, 0, v8
  v_cndmask_b32_e32 v22, v22, v9, vcc_lo
  s_mov_b32 s31, vcc_lo
.Lqms_p2_b6:
  s_cmp_eq_u32 s31, 0
  s_cbranch_scc1 .Lqms_p2_d6
  s_ctz_i32_b32 s34, s31
  s_lshl_b32    s35, 1, s34
  s_xor_b32     s31, s31, s35
  s_add_u32     s36, s34, 192
  v_cmp_eq_u32_e32 vcc_lo, 0, v39
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lqms_p2_s6
  s_lshl_b32    s37, s30, 2
  v_mov_b32_e32 v27, s37
  v_mov_b32_e32 v28, s36
  ds_store_b32  v27, v28 offset:5120      ; sh_kept[n_kept]
.Lqms_p2_s6:
  s_mov_b32 exec_lo, s28
  s_add_u32 s30, s30, 1
  s_branch .Lqms_p2_b6
.Lqms_p2_d6:
  v_add_nc_u32_e32 v8, 224, v39
  v_cmp_le_u32_e32 vcc_lo, s12, v8
  v_mov_b32_e32    v9, 0xff800000
  v_cndmask_b32_e32 v23, v23, v9, vcc_lo
  v_and_b32_e32    v8, 128, v24
  v_cmp_ne_u32_e32 vcc_lo, 0, v8
  v_cndmask_b32_e32 v23, v23, v9, vcc_lo
  s_mov_b32 s31, vcc_lo
.Lqms_p2_b7:
  s_cmp_eq_u32 s31, 0
  s_cbranch_scc1 .Lqms_p2_d7
  s_ctz_i32_b32 s34, s31
  s_lshl_b32    s35, 1, s34
  s_xor_b32     s31, s31, s35
  s_add_u32     s36, s34, 224
  v_cmp_eq_u32_e32 vcc_lo, 0, v39
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lqms_p2_s7
  s_lshl_b32    s37, s30, 2
  v_mov_b32_e32 v27, s37
  v_mov_b32_e32 v28, s36
  ds_store_b32  v27, v28 offset:5120      ; sh_kept[n_kept]
.Lqms_p2_s7:
  s_mov_b32 exec_lo, s28
  s_add_u32 s30, s30, 1
  s_branch .Lqms_p2_b7
.Lqms_p2_d7:

.Lqms_p2_fill:
  s_cmp_lt_u32 s30, s15
  s_cbranch_scc0 .Lqms_p2_store_n
  v_mov_b32_e32 v27, v16
  v_mov_b32_e32 v28, v39
  v_add_nc_u32_e32 v29, 32, v39
  v_cmp_gt_f32_e32 vcc_lo, v17, v27
  v_cndmask_b32_e32 v27, v27, v17, vcc_lo
  v_cndmask_b32_e32 v28, v28, v29, vcc_lo
  v_add_nc_u32_e32 v29, 64, v39
  v_cmp_gt_f32_e32 vcc_lo, v18, v27
  v_cndmask_b32_e32 v27, v27, v18, vcc_lo
  v_cndmask_b32_e32 v28, v28, v29, vcc_lo
  v_add_nc_u32_e32 v29, 96, v39
  v_cmp_gt_f32_e32 vcc_lo, v19, v27
  v_cndmask_b32_e32 v27, v27, v19, vcc_lo
  v_cndmask_b32_e32 v28, v28, v29, vcc_lo
  v_add_nc_u32_e32 v29, 128, v39
  v_cmp_gt_f32_e32 vcc_lo, v20, v27
  v_cndmask_b32_e32 v27, v27, v20, vcc_lo
  v_cndmask_b32_e32 v28, v28, v29, vcc_lo
  v_add_nc_u32_e32 v29, 160, v39
  v_cmp_gt_f32_e32 vcc_lo, v21, v27
  v_cndmask_b32_e32 v27, v27, v21, vcc_lo
  v_cndmask_b32_e32 v28, v28, v29, vcc_lo
  v_add_nc_u32_e32 v29, 192, v39
  v_cmp_gt_f32_e32 vcc_lo, v22, v27
  v_cndmask_b32_e32 v27, v27, v22, vcc_lo
  v_cndmask_b32_e32 v28, v28, v29, vcc_lo
  v_add_nc_u32_e32 v29, 224, v39
  v_cmp_gt_f32_e32 vcc_lo, v23, v27
  v_cndmask_b32_e32 v27, v27, v23, vcc_lo
  v_cndmask_b32_e32 v28, v28, v29, vcc_lo
  v_mov_b32_dpp     v29, v27 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp     v30, v28 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_cmp_gt_f32_e32  vcc_lo, v29, v27
  s_mov_b32         s27, vcc_lo
  v_cmp_eq_f32_e32  vcc_lo, v29, v27
  s_mov_b32         s28, vcc_lo
  v_cmp_lt_u32_e32  vcc_lo, v30, v28
  s_and_b32         s28, s28, vcc_lo
  s_or_b32          vcc_lo, s27, s28
  v_cndmask_b32_e32 v27, v27, v29, vcc_lo
  v_cndmask_b32_e32 v28, v28, v30, vcc_lo
  v_mov_b32_dpp     v29, v27 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp     v30, v28 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_cmp_gt_f32_e32  vcc_lo, v29, v27
  s_mov_b32         s27, vcc_lo
  v_cmp_eq_f32_e32  vcc_lo, v29, v27
  s_mov_b32         s28, vcc_lo
  v_cmp_lt_u32_e32  vcc_lo, v30, v28
  s_and_b32         s28, s28, vcc_lo
  s_or_b32          vcc_lo, s27, s28
  v_cndmask_b32_e32 v27, v27, v29, vcc_lo
  v_cndmask_b32_e32 v28, v28, v30, vcc_lo
  v_mov_b32_dpp     v29, v27 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp     v30, v28 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_cmp_gt_f32_e32  vcc_lo, v29, v27
  s_mov_b32         s27, vcc_lo
  v_cmp_eq_f32_e32  vcc_lo, v29, v27
  s_mov_b32         s28, vcc_lo
  v_cmp_lt_u32_e32  vcc_lo, v30, v28
  s_and_b32         s28, s28, vcc_lo
  s_or_b32          vcc_lo, s27, s28
  v_cndmask_b32_e32 v27, v27, v29, vcc_lo
  v_cndmask_b32_e32 v28, v28, v30, vcc_lo
  v_mov_b32_dpp     v29, v27 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp     v30, v28 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_cmp_gt_f32_e32  vcc_lo, v29, v27
  s_mov_b32         s27, vcc_lo
  v_cmp_eq_f32_e32  vcc_lo, v29, v27
  s_mov_b32         s28, vcc_lo
  v_cmp_lt_u32_e32  vcc_lo, v30, v28
  s_and_b32         s28, s28, vcc_lo
  s_or_b32          vcc_lo, s27, s28
  v_cndmask_b32_e32 v27, v27, v29, vcc_lo
  v_cndmask_b32_e32 v28, v28, v30, vcc_lo
  ds_swizzle_b32    v29, v27 offset:0x401f
  ds_swizzle_b32    v30, v28 offset:0x401f
  s_waitcnt         lgkmcnt(0)
  v_cmp_gt_f32_e32  vcc_lo, v29, v27
  s_mov_b32         s27, vcc_lo
  v_cmp_eq_f32_e32  vcc_lo, v29, v27
  s_mov_b32         s28, vcc_lo
  v_cmp_lt_u32_e32  vcc_lo, v30, v28
  s_and_b32         s28, s28, vcc_lo
  s_or_b32          vcc_lo, s27, s28
  v_cndmask_b32_e32 v27, v27, v29, vcc_lo
  v_cndmask_b32_e32 v28, v28, v30, vcc_lo
  v_readfirstlane_b32 s34, v28
  v_cmp_eq_u32_e32 vcc_lo, 0, v39
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lqms_p2_fst
  s_lshl_b32    s37, s30, 2
  v_mov_b32_e32 v29, s37
  v_mov_b32_e32 v30, s34
  ds_store_b32  v29, v30 offset:5120
.Lqms_p2_fst:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v29, 0, v39
  v_cmp_eq_u32_e32 vcc_lo, s34, v29
  v_mov_b32_e32    v30, 0xff800000
  v_cndmask_b32_e32 v16, v16, v30, vcc_lo
  v_add_nc_u32_e32 v29, 32, v39
  v_cmp_eq_u32_e32 vcc_lo, s34, v29
  v_mov_b32_e32    v30, 0xff800000
  v_cndmask_b32_e32 v17, v17, v30, vcc_lo
  v_add_nc_u32_e32 v29, 64, v39
  v_cmp_eq_u32_e32 vcc_lo, s34, v29
  v_mov_b32_e32    v30, 0xff800000
  v_cndmask_b32_e32 v18, v18, v30, vcc_lo
  v_add_nc_u32_e32 v29, 96, v39
  v_cmp_eq_u32_e32 vcc_lo, s34, v29
  v_mov_b32_e32    v30, 0xff800000
  v_cndmask_b32_e32 v19, v19, v30, vcc_lo
  v_add_nc_u32_e32 v29, 128, v39
  v_cmp_eq_u32_e32 vcc_lo, s34, v29
  v_mov_b32_e32    v30, 0xff800000
  v_cndmask_b32_e32 v20, v20, v30, vcc_lo
  v_add_nc_u32_e32 v29, 160, v39
  v_cmp_eq_u32_e32 vcc_lo, s34, v29
  v_mov_b32_e32    v30, 0xff800000
  v_cndmask_b32_e32 v21, v21, v30, vcc_lo
  v_add_nc_u32_e32 v29, 192, v39
  v_cmp_eq_u32_e32 vcc_lo, s34, v29
  v_mov_b32_e32    v30, 0xff800000
  v_cndmask_b32_e32 v22, v22, v30, vcc_lo
  v_add_nc_u32_e32 v29, 224, v39
  v_cmp_eq_u32_e32 vcc_lo, s34, v29
  v_mov_b32_e32    v30, 0xff800000
  v_cndmask_b32_e32 v23, v23, v30, vcc_lo
  s_add_u32 s30, s30, 1
  s_branch .Lqms_p2_fill

.Lqms_p2_store_n:
  v_cmp_eq_u32_e32 vcc_lo, 0, v39
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lqms_p2_sn_sk
  v_mov_b32_e32 v27, 0
  v_mov_b32_e32 v28, s30
  ds_store_b32  v27, v28 offset:5248      ; sh_n_kept
.Lqms_p2_sn_sk:
  s_mov_b32 exec_lo, s28

.Lqms_p2_wait:
  s_waitcnt lgkmcnt(0)
  s_barrier                               ; Barrier #2: sh_kept + sh_n_kept ready for all 4 waves!

  ; Phase 3: ALL 4 waves load sh_n_kept + sh_kept[lane] ONCE, then run t = wave, wave+4, ... in parallel!
  v_mov_b32_e32 v27, 0
  ds_load_b32   v28, v27 offset:5248
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s30, v28            ; n_kept

  v_mov_b32_e32 v31, 0xffffffff
  v_cmp_gt_u32_e32 vcc_lo, s30, v39
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lqms_p3_kld
  v_lshlrev_b32_e32 v27, 2, v39
  ds_load_b32 v31, v27 offset:5120        ; sh_kept[lane]
  s_waitcnt lgkmcnt(0)
.Lqms_p3_kld:
  s_mov_b32 exec_lo, s28
  v_lshlrev_b32_e32 v32, 2, v31           ; sh_kept[lane] * 4

  s_mov_b32 s26, s44                      ; t = wave
.Lqms_p3_tlp:
  s_cmp_lt_u32 s26, s14
  s_cbranch_scc0 .Lqms_exit

  s_mul_i32    s38, s26, s18
  s_mul_hi_u32 s39, s26, s18
  s_add_u32    s32, s4,  s38
  s_addc_u32   s33, s5,  s39
  s_mul_i32    s38, s26, s17
  s_mul_hi_u32 s39, s26, s17
  s_add_u32    s34, s6,  s38
  s_addc_u32   s35, s7,  s39
  s_mul_i32    s38, s26, s40
  s_mul_hi_u32 s39, s26, s40
  s_add_u32    s36, s8,  s38
  s_addc_u32   s37, s9,  s39

  s_lshl_b32 s38, s26, 2
  v_mov_b32_e32 v27, s38
  ds_load_b32 v25, v27 offset:4608        ; sh_max[t]
  ds_load_b32 v26, v27 offset:4864        ; sh_invsum[t]
  s_waitcnt lgkmcnt(0)

  v_mov_b32_e32 v0, 0xff800000
  v_cmp_gt_u32_e32 vcc_lo, s30, v39
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lqms_p3_ld_dn
  global_load_b32 v0, v32, s[32:33]
  s_waitcnt vmcnt(0)
  v_sub_f32_e32 v0, v0, v25
  v_mul_f32_e32 v0, 0x3fb8aa3b, v0
  v_exp_f32_e32 v0, v0
  v_mul_f32_e32 v0, v0, v26
.Lqms_p3_ld_dn:
  s_mov_b32 exec_lo, s28

  v_mov_b32_e32 v15, 0
  s_mov_b32 s31, 0
.Lqms_p3_klp:
  s_cmp_lt_u32 s31, s25
  s_cbranch_scc0 .Lqms_p3_norm
  v_mov_b32_e32 v27, v0
  v_mov_b32_e32 v28, v31
  v_mov_b32_dpp     v29, v27 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp     v33, v28 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_cmp_gt_f32_e32  vcc_lo, v29, v27
  s_mov_b32         s27, vcc_lo
  v_cmp_eq_f32_e32  vcc_lo, v29, v27
  s_mov_b32         s28, vcc_lo
  v_cmp_lt_u32_e32  vcc_lo, v33, v28
  s_and_b32         s28, s28, vcc_lo
  s_or_b32          vcc_lo, s27, s28
  v_cndmask_b32_e32 v27, v27, v29, vcc_lo
  v_cndmask_b32_e32 v28, v28, v33, vcc_lo
  v_mov_b32_dpp     v29, v27 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp     v33, v28 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_cmp_gt_f32_e32  vcc_lo, v29, v27
  s_mov_b32         s27, vcc_lo
  v_cmp_eq_f32_e32  vcc_lo, v29, v27
  s_mov_b32         s28, vcc_lo
  v_cmp_lt_u32_e32  vcc_lo, v33, v28
  s_and_b32         s28, s28, vcc_lo
  s_or_b32          vcc_lo, s27, s28
  v_cndmask_b32_e32 v27, v27, v29, vcc_lo
  v_cndmask_b32_e32 v28, v28, v33, vcc_lo
  v_mov_b32_dpp     v29, v27 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp     v33, v28 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_cmp_gt_f32_e32  vcc_lo, v29, v27
  s_mov_b32         s27, vcc_lo
  v_cmp_eq_f32_e32  vcc_lo, v29, v27
  s_mov_b32         s28, vcc_lo
  v_cmp_lt_u32_e32  vcc_lo, v33, v28
  s_and_b32         s28, s28, vcc_lo
  s_or_b32          vcc_lo, s27, s28
  v_cndmask_b32_e32 v27, v27, v29, vcc_lo
  v_cndmask_b32_e32 v28, v28, v33, vcc_lo
  v_mov_b32_dpp     v29, v27 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp     v33, v28 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_cmp_gt_f32_e32  vcc_lo, v29, v27
  s_mov_b32         s27, vcc_lo
  v_cmp_eq_f32_e32  vcc_lo, v29, v27
  s_mov_b32         s28, vcc_lo
  v_cmp_lt_u32_e32  vcc_lo, v33, v28
  s_and_b32         s28, s28, vcc_lo
  s_or_b32          vcc_lo, s27, s28
  v_cndmask_b32_e32 v27, v27, v29, vcc_lo
  v_cndmask_b32_e32 v28, v28, v33, vcc_lo
  ds_swizzle_b32    v29, v27 offset:0x401f
  ds_swizzle_b32    v33, v28 offset:0x401f
  s_waitcnt         lgkmcnt(0)
  v_cmp_gt_f32_e32  vcc_lo, v29, v27
  s_mov_b32         s27, vcc_lo
  v_cmp_eq_f32_e32  vcc_lo, v29, v27
  s_mov_b32         s28, vcc_lo
  v_cmp_lt_u32_e32  vcc_lo, v33, v28
  s_and_b32         s28, s28, vcc_lo
  s_or_b32          vcc_lo, s27, s28
  v_cndmask_b32_e32 v27, v27, v29, vcc_lo
  v_cndmask_b32_e32 v28, v28, v33, vcc_lo
  v_readfirstlane_b32 s42, v28
  v_cmp_eq_u32_e32 vcc_lo, s42, v31
  v_mov_b32_e32    v33, 0xff800000
  v_cndmask_b32_e32 v0, v0, v33, vcc_lo

  v_cmp_eq_u32_e32 vcc_lo, 0, v39
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lqms_p3_knx
  s_lshl_b32 s38, s31, 2
  v_mov_b32_e32 v29, s38
  global_store_b32 v29, v28, s[34:35]
  s_add_u32 s38, s45, s38                 ; wave*64 + k*4
  v_mov_b32_e32 v29, s38
  ds_store_b32     v29, v27 offset:5312   ; sh_sel_w[wave][k]
  v_add_f32_e32    v15, v15, v27
.Lqms_p3_knx:
  s_mov_b32 exec_lo, s28
  s_add_u32 s31, s31, 1
  s_branch .Lqms_p3_klp

.Lqms_p3_norm:
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_u32_e32 vcc_lo, 0, v39
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lqms_p3_tnx
  v_mov_b32_e32 v12, s20
  s_and_b32 s27, s21, 1
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc1 .Lqms_p3_wlp_i
  s_and_b32 s27, s21, 2
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc0 .Lqms_p3_uclamp
  v_add_f32_e32 v15, s19, v15
  s_branch .Lqms_p3_inv
.Lqms_p3_uclamp:
  v_max_f32_e32 v15, s19, v15
  v_min_f32_e32 v15, s22, v15
.Lqms_p3_inv:
  v_rcp_f32_e32 v15, v15
  s_nop 0
  v_mul_f32_e32 v12, v12, v15
.Lqms_p3_wlp_i:
  s_mov_b32 s31, 0
.Lqms_p3_wlp:
  s_cmp_lt_u32 s31, s25
  s_cbranch_scc0 .Lqms_p3_tnx
  s_lshl_b32 s38, s31, 2
  s_add_u32  s39, s45, s38                ; wave*64 + k*4
  v_mov_b32_e32 v29, s39
  ds_load_b32 v11, v29 offset:5312
  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32 v11, v11, v12
  v_mov_b32_e32 v29, s38
  global_store_b32 v29, v11, s[36:37]
  s_add_u32 s31, s31, 1
  s_branch .Lqms_p3_wlp
.Lqms_p3_tnx:
  s_mov_b32 exec_lo, s28
  s_add_u32 s26, s26, 4
  s_branch .Lqms_p3_tlp

.Lqms_exit:
  s_endpgm
.end_kernel

; =========================================================================
; scale_unary_scale_f32: Fused dst[i] = post_scale * unary(pre_scale * src[i])
;   ka_scale_unary_scale_t (32 B): src_va(0), dst_va(8), n(16), op(20: 0=silu, 1=sigmoid),
;   pre_scale(24), post_scale(28).
;   Eliminates 240+ launches & barriers/round in Qwen4 HC scale+silu & scale+sigmoid+scale!
;   grid = { div_ceil(n, 256), 1, 1 }, wg = { 256, 1, 1 }, lds = 0.
; =========================================================================
.kernel scale_unary_scale_f32
  .workgroup_id x
  .vgprs 8
  .sgprs 20
  .kernarg_size 32
  .max_workgroup_size 256
  .arg by_value 0 32

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src_va[8:9], dst_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x10      ; n(12), op|src_nb1_f32<<16(13), pre_scale(14), post_scale(15)
  s_waitcnt lgkmcnt(0)

  v_lshl_add_u32 v1, s2, 8, v0            ; idx = wg_x * 256 + tid
  v_cmp_gt_u32_e32 vcc_lo, s12, v1
  s_and_saveexec_b32 s16, vcc_lo
  s_cbranch_execz .Lsus_exit

  v_lshlrev_b32_e32 v2, 2, v1             ; dst_off = idx * 4
  v_mov_b32_e32     v5, v2                ; src_off = idx * 4 (contiguous default)
  s_lshr_b32        s17, s13, 16          ; src_stride_f32 (0 = contiguous, >0 = 2D ne0=4 strided)
  s_cmp_eq_u32      s17, 0
  s_cbranch_scc1    .Lsus_ld
  v_lshrrev_b32_e32 v6, 2, v1             ; row = idx >> 2
  v_and_b32_e32     v7, 3, v1             ; col = idx & 3
  v_mul_lo_u32      v6, v6, s17
  v_add_nc_u32_e32  v5, v6, v7
  v_lshlrev_b32_e32 v5, 2, v5
.Lsus_ld:
  global_load_b32 v3, v5, s[8:9]
  s_waitcnt vmcnt(0)

  v_mul_f32_e32 v3, s14, v3               ; x = pre_scale * src[i]
  v_mul_f32_e32 v4, 0xbfb8aa3b, v3        ; -x * log2(e)
  v_exp_f32_e32 v4, v4                    ; exp(-x)
  v_add_f32_e32 v4, 1.0, v4               ; 1 + exp(-x)
  v_rcp_f32_e32 v4, v4                    ; sigmoid(x)
  s_and_b32     s17, s13, 0xffff
  s_cmp_eq_u32  s17, 0
  s_cbranch_scc0 .Lsus_sig
  v_mul_f32_e32 v4, v3, v4                ; silu(x) = x * sigmoid(x)
.Lsus_sig:
  v_mul_f32_e32 v4, s15, v4               ; post_scale * y
  global_store_b32 v2, v4, s[10:11]

.Lsus_exit:
  s_endpgm
.end_kernel
)ASM";


}

} // namespace ggml_kiln
