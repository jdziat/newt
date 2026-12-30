#pragma once

// =============================================================================
// Weights That Stay: Persistent On-Chip Vocab-Shard DSpark Megakernel (KILN0)
//
// Targets:
//   - AMD RDNA3 / RDNA3.5 (gfx1100..gfx1151, Strix Halo) - native Wave32
//   - AMD CDNA2 / CDNA3   (gfx908, gfx90a, gfx942 MI325X, gfx950) - native Wave64
//
// Kernel: `dspark_mega_walk_f32`
//   Single persistent workgroup per sequence block executes `step = 0..n_steps-1`
//   entirely on-chip:
//     - Clamps `prev_tok >= n_vocab_in` (or `< 0`) safely to 0 before reading w1.
//     - Loads Markov state w1[prev] into LDS (`lds_markov`, up to rank 256).
//     - Uses 64-bit pointer advancement for `base_logits` and `w2` rows.
//     - Fast Wave-Cooperative Coalesced 4-Row Vectorized Path (`rank % 4 == 0`):
//         All 32 lanes cooperate across `r` using 100%-coalesced 128-bit loads
//         (`global_load_b128` / `global_load_dwordx4` + `ds_load_b128` / `ds_read_b128`),
//         4 rows in flight per waitcnt (2 KB contiguous streaming per wait),
//         5-step register-only `ds_swizzle_b32` wave reduction (zero barriers in
//         the vocab loop!), and 4-lane parallel online-softmax + argmax update.
//     - Coalesced Scalar Path for arbitrary `rank` and tail rows `n_vocab % 4`.
//     - Exact tie-breaking (lowest vocab index wins; handles all--FLT_MAX cleanly).
//     - Enforces `p_min` confidence gate for early-stopping and carries `prev = tok`
//       directly in LDS across steps with ZERO host round-trips.
//
// Also provides a header-only 4-slot LRU persistent weight-cache descriptor
// (`dspark_mega_weight_cache`) with O(1) strided content-fingerprint invalidation.
//
// Host launcher preconditions (enforced in ggml_kiln_dspark_megakernel_walk):
//   - n_blocks * n_steps < 2^30 (32-bit output byte offset s25)
//   - n_vocab < 2^30 (32-bit base_logits step stride s27)
//   - n_vocab * rank * 4 < 2^31 and n_vocab_in * rank * 4 < 2^31 (32-bit row offsets)
// Guaranteed 0 static ISA hazards across all 6 GFX11 + 4 GFX9 targets.
// =============================================================================

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

namespace ggml_kiln {

struct alignas(8) ka_dspark_mega_walk_t {
    uint64_t base_logits_va; // 0x00: [n_blocks, n_steps, n_vocab] F32
    uint64_t w1_va;          // 0x08: [n_vocab_in, rank] F32
    uint64_t w2_va;          // 0x10: [n_vocab, rank] F32
    uint64_t anchor_va;      // 0x18: [n_blocks] I32
    uint64_t out_tokens_va;  // 0x20: [n_blocks, n_steps] I32
    uint64_t out_probs_va;   // 0x28: [n_blocks, n_steps] F32
    uint64_t out_n_steps_va; // 0x30: [n_blocks] I32
    uint32_t n_steps;        // 0x38
    uint32_t n_vocab;        // 0x3c
    uint32_t rank;           // 0x40 (<= 256)
    float    p_min;          // 0x44 (<= 0 disables early stop)
    uint32_t n_vocab_in;     // 0x48 (bounds check for prev_tok)
    uint32_t pad0;           // 0x4c
};
static_assert(sizeof(ka_dspark_mega_walk_t) == 80, "ka_dspark_mega_walk_t size");
struct alignas(8) ka_dspark_mega_step_partial_t {
    uint64_t base_logits_va; // 0x00: [n_blocks, n_steps, n_vocab] F32
    uint64_t w1_va;          // 0x08: [n_vocab_in, rank] F32
    uint64_t w2_va;          // 0x10: [n_vocab, rank] F32
    uint64_t ctrl_va;        // 0x18: [n_blocks, 2] I32 {prev_tok, stop_flag}
    uint64_t partial_va;     // 0x20: [n_blocks, grid_v, 4] {max_f32, idx_i32, sum_f32, pad}
    uint32_t n_steps;        // 0x28
    uint32_t n_vocab;        // 0x2c
    uint32_t rank;           // 0x30 (<= 256)
    uint32_t n_vocab_in;     // 0x34 (bounds check for prev_tok)
    uint32_t step_idx;       // 0x38 (0..n_steps-1)
    uint32_t grid_v;         // 0x3c (vocab shard count)
    uint32_t rows_per_wg;    // 0x40 (ceil(n_vocab / grid_v), multiple of 4)
    uint32_t pad0;           // 0x44
};
static_assert(sizeof(ka_dspark_mega_step_partial_t) == 72, "ka_dspark_mega_step_partial_t size");

struct alignas(8) ka_dspark_mega_step_reduce_t {
    uint64_t partial_va;     // 0x00: [n_blocks, grid_v, 4] {max_f32, idx_i32, sum_f32, pad}
    uint64_t ctrl_va;        // 0x08: [n_blocks, 2] I32 {prev_tok, stop_flag}
    uint64_t out_tokens_va;  // 0x10: [n_blocks, n_steps] I32
    uint64_t out_probs_va;   // 0x18: [n_blocks, n_steps] F32
    uint64_t out_n_steps_va; // 0x20: [n_blocks] I32
    uint32_t n_steps;        // 0x28
    uint32_t step_idx;       // 0x2c
    uint32_t grid_v;         // 0x30
    float    p_min;          // 0x34
};
static_assert(sizeof(ka_dspark_mega_step_reduce_t) == 56, "ka_dspark_mega_step_reduce_t size");


// Fast sampled content fingerprint over first, last, and up to 64 strided 32-bit words
// for best-effort host buffer change detection; callers mutating weights in-place at
// arbitrary offsets should call llama_dspark_mega_reset_cache() for deterministic invalidation.
static inline uint64_t dspark_mega_fingerprint_f32(const float * ptr, size_t n_elems) {
    if (!ptr || n_elems == 0u) {
        return 0u;
    }
    const size_t nbytes = n_elems * sizeof(float);
    const auto * p = reinterpret_cast<const uint8_t *>(ptr);
    uint64_t h = 14695981039346656037ULL ^ static_cast<uint64_t>(nbytes);
    auto feed = [&](size_t off) {
        uint32_t w = 0;
        std::memcpy(&w, p + off, sizeof(uint32_t));
        h ^= static_cast<uint64_t>(w);
        h *= 1099511628211ULL;
    };
    feed(0u);
    if (nbytes > 4u) {
        feed(nbytes - 4u);
    }
    const size_t stride = std::max<size_t>(4u, (nbytes / 64u) & ~size_t(3u));
    for (size_t off = stride; off + 4u <= nbytes; off += stride) {
        feed(off);
    }
    h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
    h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
    return h ^ (h >> 31);
}

// Generic 4-slot LRU persistent weight-cache table for KILN0 / host callers.
template <typename BufferHandle>
struct dspark_mega_weight_cache {
    static constexpr size_t kSlots = 4u;

    struct slot {
        bool         valid      = false;
        uint64_t     lru_tick   = 0u;
        uint64_t     fp         = 0u;
        const void * w1_ptr     = nullptr;
        const void * w2_ptr     = nullptr;
        uint32_t     n_vocab    = 0u;
        uint32_t     n_vocab_in = 0u;
        uint32_t     rank       = 0u;
        uint64_t     w1_va      = 0u;
        uint64_t     w2_va      = 0u;
        BufferHandle handle{};
    };

    slot     slots[kSlots];
    uint64_t tick           = 1u;
    uint64_t uploads        = 0u;
    uint64_t hits           = 0u;
    uint64_t invalidations  = 0u;

    // Lookup `(w1, w2, dims, fp)`. Returns slot index in [0..kSlots-1] and sets
    // `out_needs_upload = false` on valid cache hit, or `true` on miss / invalidation.
    size_t lookup_or_select(
            const float * w1,
            const float * w2,
            uint32_t      n_vocab,
            uint32_t      n_vocab_in,
            uint32_t      rank,
            uint64_t    & out_fp,
            bool        & out_needs_upload) {
        const uint64_t fp1 = dspark_mega_fingerprint_f32(w1, static_cast<size_t>(n_vocab_in) * rank);
        const uint64_t fp2 = dspark_mega_fingerprint_f32(w2, static_cast<size_t>(n_vocab) * rank);
        uint64_t fp = fp1 ^ (fp2 * 0x9e3779b97f4a7c15ULL);
        fp = (fp ^ (fp >> 30)) * 0xbf58476d1ce4e5b9ULL;
        fp = (fp ^ (fp >> 27)) * 0x94d049bb133111ebULL;
        out_fp = fp ^ (fp >> 31);

        size_t   lru_idx  = 0u;
        uint64_t min_tick = UINT64_MAX;
        for (size_t i = 0; i < kSlots; ++i) {
            auto & s = slots[i];
            if (s.valid && s.w1_ptr == w1 && s.w2_ptr == w2 &&
                s.n_vocab == n_vocab && s.n_vocab_in == n_vocab_in && s.rank == rank) {
                if (s.fp == out_fp) {
                    s.lru_tick = ++tick;
                    hits++;
                    out_needs_upload = false;
                    return i;
                }
                invalidations++;
                out_needs_upload = true;
                return i;
            }
            if (!s.valid) {
                lru_idx  = i;
                min_tick = 0u;
            } else if (s.lru_tick < min_tick) {
                min_tick = s.lru_tick;
                lru_idx  = i;
            }
        }
        out_needs_upload = true;
        return lru_idx;
    }

    void commit_upload(
            size_t       idx,
            const void * w1,
            const void * w2,
            uint32_t     n_vocab,
            uint32_t     n_vocab_in,
            uint32_t     rank,
            uint64_t     fp,
            uint64_t     w1_va,
            uint64_t     w2_va,
            BufferHandle handle) {
        auto & s = slots[idx];
        s.valid      = true;
        s.lru_tick   = ++tick;
        s.fp         = fp;
        s.w1_ptr     = w1;
        s.w2_ptr     = w2;
        s.n_vocab    = n_vocab;
        s.n_vocab_in = n_vocab_in;
        s.rank       = rank;
        s.w1_va      = w1_va;
        s.w2_va      = w2_va;
        s.handle     = handle;
        uploads++;
    }
};

namespace detail_dspark_mega {

// LDS layout (1536 bytes total):
//   [0x000 .. 0x3FF] : markov[256] floats (1024 B)
//   [0x400 .. 0x47F] : red_val[32] floats (128 B)
//   [0x480 .. 0x4FF] : red_idx[32] i32    (128 B)
//   [0x500 .. 0x57F] : red_sum[32] floats (128 B)
//   [0x580 .. 0x587] : ctrl[2] = { prev_tok, stop_flag } (8 B)
static inline void emit_dspark_mega_walk_kernel(std::string & out, bool is_gfx9) {
    const char * s_ld4    = is_gfx9 ? "s_load_dwordx4"     : "s_load_b128";
    const char * g_ld32   = is_gfx9 ? "global_load_dword"  : "global_load_b32";
    const char * g_ld128  = is_gfx9 ? "global_load_dwordx4": "global_load_b128";
    const char * g_st32   = is_gfx9 ? "global_store_dword" : "global_store_b32";
    const char * ds_st    = is_gfx9 ? "ds_write_b32"       : "ds_store_b32";
    const char * ds_ld    = is_gfx9 ? "ds_read_b32"        : "ds_load_b32";
    const char * ds_ld128 = is_gfx9 ? "ds_read_b128"       : "ds_load_b128";
    const char * v_add    = is_gfx9 ? "v_add_u32_e32"      : "v_add_nc_u32_e32";
    const char * vcc_nm   = is_gfx9 ? "vcc"                : "vcc_lo";
    const char * pfx      = is_gfx9 ? "g9"                 : "g11";
    const char * va_sdst  = is_gfx9 ? "  s_nop 1\n"        : "  s_waitcnt_depctr depctr_va_sdst(0)\n";
    const char * ex_wait  = is_gfx9 ? "  s_nop 1\n"        : "";
    const char * save_ex  = is_gfx9 ? "s_and_saveexec_b64" : "s_and_saveexec_b32";
    const char * rest_ex  = is_gfx9 ? "s_mov_b64 exec,"    : "s_mov_b32 exec_lo,";
    const char * ex_reg_a = is_gfx9 ? "s[44:45]"           : "s44";
    const char * ex_reg_b = is_gfx9 ? "s[46:47]"           : "s46";
    const char * ex_reg_c = is_gfx9 ? "s[56:57]"           : "s56";

    char buf[8192];
    std::snprintf(buf, sizeof(buf),
        ".kernel dspark_mega_walk_f32\n"
        "  %s\n"
        "  .workgroup_id x\n"
        "  .vgprs 64\n"
        "  .sgprs 64\n"
        "  .lds 1536\n"
        "  .kernarg_size 80\n"
        "  .max_workgroup_size %d\n"
        "  .arg by_value 0 80\n\n"
        "  ; s2 = block_id (0..n_blocks-1)\n"
        "  %s s[4:7],   s[0:1], 0x00   ; base_logits_va[4:5], w1_va[6:7]\n"
        "  %s s[8:11],  s[0:1], 0x10   ; w2_va[8:9], anchor_va[10:11]\n"
        "  %s s[12:15], s[0:1], 0x20   ; out_tokens_va[12:13], out_probs_va[14:15]\n"
        "  %s s[16:19], s[0:1], 0x30   ; out_n_steps_va[16:17], n_steps(18), n_vocab(19)\n"
        "  %s s[20:23], s[0:1], 0x40   ; rank(20), p_min(21), n_vocab_in(22), pad(23)\n"
        "  s_waitcnt lgkmcnt(0)\n\n",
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

    // Per-block offsets & 64-bit base_logits pointer advance
    std::snprintf(buf, sizeof(buf),
        "  s_mul_i32  s24, s2, s18\n"
        "  s_lshl_b32 s25, s24, 2\n"
        "  s_lshl_b32 s26, s2, 2\n"
        "  s_lshl_b32 s27, s19, 2\n"
        "  s_lshl_b32 s28, s20, 2\n"
        "  ; Exact 64-bit advance of base_logits_va s[4:5] by (block_id * n_steps) * (n_vocab * 4)\n"
        "  s_mov_b32 s30, 0\n"
        ".Ldm_%s_adv_base:\n"
        "  s_cmp_lt_u32 s30, s24\n"
        "  s_cbranch_scc0 .Ldm_%s_adv_done\n"
        "  s_add_u32  s4, s4, s27\n"
        "  s_addc_u32 s5, s5, 0\n"
        "  s_add_u32  s30, s30, 1\n"
        "  s_branch .Ldm_%s_adv_base\n"
        ".Ldm_%s_adv_done:\n"
        "  v_lshlrev_b32_e32 v1, 2, v0        ; tid * 4\n"
        "  v_mov_b32_e32 v47, 1\n\n"
        "  ; Load anchor_tokens[block_id] into LDS ctrl[0] (0x580), clear stop_flag (0x584)\n"
        "  v_mov_b32_e32 v2, s26\n"
        "  %s v3, v2, s[10:11]\n"
        "  s_waitcnt vmcnt(0)\n"
        "  v_mov_b32_e32 v4, 0x580\n"
        "  v_mov_b32_e32 v5, 0x584\n"
        "  v_mov_b32_e32 v6, 0\n"
        "  %s v4, v3\n"
        "  %s v5, v6\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_barrier\n\n",
        pfx, pfx, pfx, pfx,
        g_ld32, ds_st, ds_st);
    out += buf;

    // Lane 0 initializes out_n_steps[block_id] = 0
    if (is_gfx9) {
        std::snprintf(buf, sizeof(buf),
            "  v_cmp_eq_u32_e32 vcc, 0, v0\n"
            "  s_nop 1\n"
            "  s_and_saveexec_b64 s[42:43], vcc\n"
            "  s_nop 1\n"
            "  %s v2, v6, s[16:17]\n"
            "  s_waitcnt vmcnt(0)\n"
            "  s_mov_b64 exec, s[42:43]\n"
            "  s_nop 1\n\n",
            g_st32);
    } else {
        std::snprintf(buf, sizeof(buf),
            "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
            "  s_waitcnt_depctr depctr_va_sdst(0)\n"
            "  s_and_saveexec_b32 s42, vcc_lo\n"
            "  %s v2, v6, s[16:17]\n"
            "  s_waitcnt_vscnt null, 0\n"
            "  s_mov_b32 exec_lo, s42\n\n",
            g_st32);
    }
    out += buf;

    // Persistent outer step loop: s29 = 0 .. s18 - 1
    std::snprintf(buf, sizeof(buf),
        "  s_mov_b32 s29, 0\n"
        ".Ldm_%s_step_loop:\n"
        "  s_cmp_lt_u32 s29, s18\n"
        "  s_cbranch_scc0 .Ldm_%s_done\n\n"
        "  ; Check stop_flag in LDS[0x584]\n"
        "  v_mov_b32_e32 v5, 0x584\n"
        "  %s v7, v5\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_readfirstlane_b32 s31, v7\n"
        "%s"
        "  s_cmp_eq_u32 s31, 0\n"
        "  s_cbranch_scc0 .Ldm_%s_done\n\n"
        "  ; Read prev_tok from LDS[0x580] -> s32, clamp unsigned (prev_tok >= n_vocab_in -> 0)\n"
        "  v_mov_b32_e32 v4, 0x580\n"
        "  %s v7, v4\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_readfirstlane_b32 s32, v7\n"
        "%s"
        "  s_cmp_lt_u32 s32, s22\n"
        "  s_cbranch_scc1 .Ldm_%s_prev_ok\n"
        "  s_mov_b32 s32, 0\n"
        ".Ldm_%s_prev_ok:\n"
        "  s_mul_i32 s33, s32, s28\n\n"
        "  ; Stage 1: Load w1[prev_tok, 0..rank-1] into LDS[0x000..] (coalesced across 32 lanes)\n"
        "  s_mov_b32 s34, 0\n"
        ".Ldm_%s_w1_loop:\n"
        "  s_cmp_lt_u32 s34, s20\n"
        "  s_cbranch_scc0 .Ldm_%s_w1_done\n"
        "  %s v8, s34, v0\n"
        "  v_cmp_gt_u32_e32 %s, s20, v8\n"
        "%s"
        "  %s %s, %s\n"
        "%s"
        "  v_lshlrev_b32_e32 v9, 2, v8\n"
        "  %s v10, s33, v9\n"
        "  %s v11, v10, s[6:7]\n"
        "  s_waitcnt vmcnt(0)\n"
        "  %s v9, v11\n"
        "  %s %s\n"
        "%s"
        "  s_add_u32 s34, s34, 32\n"
        "  s_branch .Ldm_%s_w1_loop\n"
        ".Ldm_%s_w1_done:\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_barrier\n\n",
        pfx, pfx,
        ds_ld, va_sdst, pfx,
        ds_ld, va_sdst,
        pfx, pfx,
        pfx, pfx,
        v_add, vcc_nm, va_sdst,
        save_ex, ex_reg_a, vcc_nm, ex_wait,
        v_add, g_ld32, ds_st,
        rest_ex, ex_reg_a, ex_wait,
        pfx, pfx);
    out += buf;

    // Stage 2: Wave-Cooperative Coalesced Vocab Scan!
    // Per-lane online state: (v12=max_val, v13=argmax_idx, v14=sum_exp).
    // Running 64-bit w2 row pointer in s[48:49] starts at s[8:9] (w2_va).
    // Fast path when (rank & 3) == 0: 4 rows per tile using 100%-coalesced global_load_b128 + ds_load_b128
    // + 5-step register-only ds_swizzle_b32 reduction + 4-lane parallel online-softmax update!
    // Tail / general-rank path: 1 row per iteration with coalesced 32-lane b32 loads + ds_swizzle_b32.
    std::snprintf(buf, sizeof(buf),
        "  ; Stage 2: Wave-cooperative coalesced dot(w2[v], lds_markov) + online argmax & softmax\n"
        "  v_mov_b32_e32 v12, 0xff7fffff\n"
        "  v_mov_b32_e32 v13, -1\n"
        "  v_mov_b32_e32 v14, 0\n"
        "  s_mov_b32 s35, 0           ; v = 0\n"
        "  s_mov_b32 s48, s8          ; cur_w2_va_lo = w2_va_lo\n"
        "  s_mov_b32 s49, s9          ; cur_w2_va_hi = w2_va_hi\n"
        "  ; Fast 4-row b128 path requires (rank & 3) == 0\n"
        "  s_and_b32 s38, s20, 3\n"
        "  s_cmp_eq_u32 s38, 0\n"
        "  s_cbranch_scc0 .Ldm_%s_tail_v_loop\n"
        "  s_cmp_ge_u32 s19, 4\n"
        "  s_cbranch_scc0 .Ldm_%s_tail_v_loop\n"
        "  s_sub_u32 s39, s19, 3      ; v_fast_limit = n_vocab - 3\n\n"
        ".Ldm_%s_v4_loop:\n"
        "  s_cmp_lt_u32 s35, s39\n"
        "  s_cbranch_scc0 .Ldm_%s_tail_v_loop\n"
        "  ; Compute 64-bit row pointers for rows v+1, v+2, v+3\n"
        "  s_add_u32  s50, s48, s28\n"
        "  s_addc_u32 s51, s49, 0\n"
        "  s_add_u32  s52, s50, s28\n"
        "  s_addc_u32 s53, s51, 0\n"
        "  s_add_u32  s54, s52, s28\n"
        "  s_addc_u32 s55, s53, 0\n"
        "  v_mov_b32_e32 v16, 0       ; dot0\n"
        "  v_mov_b32_e32 v17, 0       ; dot1\n"
        "  v_mov_b32_e32 v18, 0       ; dot2\n"
        "  v_mov_b32_e32 v19, 0       ; dot3\n"
        "  s_mov_b32 s36, 0           ; r_base = 0 (step 128 floats = 32 lanes * 4)\n"
        ".Ldm_%s_r4_loop:\n"
        "  s_cmp_lt_u32 s36, s20\n"
        "  s_cbranch_scc0 .Ldm_%s_r4_done\n"
        "  %s v20, s36, v1            ; r = r_base + tid*4\n"
        "  v_cmp_gt_u32_e32 %s, s20, v20\n"
        "%s"
        "  %s %s, %s\n"
        "%s"
        "  v_lshlrev_b32_e32 v21, 2, v20 ; byte_off = r * 4 (16B aligned)\n"
        "  %s v[24:27], v21           ; lds_markov[r..r+3]\n"
        "  %s v[28:31], v21, s[48:49] ; w2[v+0, r..r+3]\n"
        "  %s v[32:35], v21, s[50:51] ; w2[v+1, r..r+3]\n"
        "  %s v[36:39], v21, s[52:53] ; w2[v+2, r..r+3]\n"
        "  %s v[40:43], v21, s[54:55] ; w2[v+3, r..r+3]\n"
        "  s_waitcnt vmcnt(0) lgkmcnt(0)\n"
        "  v_fma_f32 v16, v28, v24, v16\n"
        "  v_fma_f32 v16, v29, v25, v16\n"
        "  v_fma_f32 v16, v30, v26, v16\n"
        "  v_fma_f32 v16, v31, v27, v16\n"
        "  v_fma_f32 v17, v32, v24, v17\n"
        "  v_fma_f32 v17, v33, v25, v17\n"
        "  v_fma_f32 v17, v34, v26, v17\n"
        "  v_fma_f32 v17, v35, v27, v17\n"
        "  v_fma_f32 v18, v36, v24, v18\n"
        "  v_fma_f32 v18, v37, v25, v18\n"
        "  v_fma_f32 v18, v38, v26, v18\n"
        "  v_fma_f32 v18, v39, v27, v18\n"
        "  v_fma_f32 v19, v40, v24, v19\n"
        "  v_fma_f32 v19, v41, v25, v19\n"
        "  v_fma_f32 v19, v42, v26, v19\n"
        "  v_fma_f32 v19, v43, v27, v19\n"
        "  %s %s\n"
        "%s"
        "  s_add_u32 s36, s36, 128\n"
        "  s_branch .Ldm_%s_r4_loop\n"
        ".Ldm_%s_r4_done:\n",
        pfx, pfx, pfx, pfx, pfx, pfx,
        v_add, vcc_nm, va_sdst,
        save_ex, ex_reg_a, vcc_nm, ex_wait,
        ds_ld128, g_ld128, g_ld128, g_ld128, g_ld128,
        rest_ex, ex_reg_a, ex_wait,
        pfx, pfx);
    out += buf;

    // 5-step register-only ds_swizzle_b32 wave reduction across 32 lanes for all 4 dot products
    const char * swz_offs[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int k = 0; k < 5; ++k) {
        std::snprintf(buf, sizeof(buf),
            "  ds_swizzle_b32 v24, v16 offset:%s\n"
            "  ds_swizzle_b32 v25, v17 offset:%s\n"
            "  ds_swizzle_b32 v26, v18 offset:%s\n"
            "  ds_swizzle_b32 v27, v19 offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v16, v16, v24\n"
            "  v_add_f32_e32 v17, v17, v25\n"
            "  v_add_f32_e32 v18, v18, v26\n"
            "  v_add_f32_e32 v19, v19, v27\n",
            swz_offs[k], swz_offs[k], swz_offs[k], swz_offs[k]);
        out += buf;
    }

    // Lanes 0..3 each take one of the 4 reduced dot products, add base_logits[v + lane],
    // and update their own (v12=max, v13=idx, v14=sum) in parallel!
    std::snprintf(buf, sizeof(buf),
        "  ; Select lane k's dot product into v22 (lanes 0..3)\n"
        "  v_mov_b32_e32 v22, v16\n"
        "  v_cmp_eq_u32_e32  %s, 1, v0\n"
        "  v_cndmask_b32_e32 v22, v22, v17, %s\n"
        "  v_cmp_eq_u32_e32  %s, 2, v0\n"
        "  v_cndmask_b32_e32 v22, v22, v18, %s\n"
        "  v_cmp_eq_u32_e32  %s, 3, v0\n"
        "  v_cndmask_b32_e32 v22, v22, v19, %s\n"
        "  v_cmp_gt_u32_e32  %s, 4, v0\n"
        "%s"
        "  %s %s, %s\n"
        "%s"
        "  %s v15, s35, v0            ; v_idx = s35 + lane (0..3)\n"
        "  v_lshlrev_b32_e32 v20, 2, v15\n"
        "  %s v23, v20, s[4:5]\n"
        "  s_waitcnt vmcnt(0)\n"
        "  v_add_f32_e32 v23, v23, v22 ; logit\n"
        "  ; Online softmax + deterministic argmax (first element or strict > updates idx)\n"
        "  v_cmp_eq_i32_e32  %s, -1, v13\n"
        "  v_cndmask_b32_e32 v48, 0, v47, %s\n"
        "  v_max_f32_e32     v24, v12, v23\n"
        "  v_cndmask_b32_e32 v24, v24, v23, %s\n"
        "  v_sub_f32_e32 v25, v12, v24\n"
        "  v_mul_f32_e32 v25, 0x3fb8aa3b, v25\n"
        "  v_exp_f32_e32 v25, v25\n"
        "%s"
        "  v_sub_f32_e32 v26, v23, v24\n"
        "  v_mul_f32_e32 v26, 0x3fb8aa3b, v26\n"
        "  v_exp_f32_e32 v26, v26\n"
        "%s"
        "  v_fma_f32 v14, v14, v25, v26\n"
        "  v_cmp_gt_f32_e32  %s, v23, v12\n"
        "  v_cndmask_b32_e32 v46, 0, v47, %s\n"
        "  v_or_b32_e32      v46, v46, v48\n"
        "  v_cmp_ne_u32_e32  %s, 0, v46\n"
        "  v_cndmask_b32_e32 v13, v13, v15, %s\n"
        "  v_mov_b32_e32 v12, v24\n"
        "  %s %s\n"
        "%s"
        "  ; Advance s35 += 4 and cur_w2_va s[48:49] = s[54:55] + s28\n"
        "  s_add_u32  s48, s54, s28\n"
        "  s_addc_u32 s49, s55, 0\n"
        "  s_add_u32  s35, s35, 4\n"
        "  s_branch .Ldm_%s_v4_loop\n\n",
        vcc_nm, vcc_nm,
        vcc_nm, vcc_nm,
        vcc_nm, vcc_nm,
        vcc_nm, va_sdst,
        save_ex, ex_reg_a, vcc_nm, ex_wait,
        v_add, g_ld32,
        vcc_nm, vcc_nm, vcc_nm,
        is_gfx9 ? "  s_nop 0\n" : "",
        is_gfx9 ? "  s_nop 0\n" : "",
        vcc_nm, vcc_nm, vcc_nm, vcc_nm,
        rest_ex, ex_reg_a, ex_wait,
        pfx);
    out += buf;

    // Coalesced scalar tail loop (handles remaining 0..3 rows or rank % 4 != 0)
    std::snprintf(buf, sizeof(buf),
        ".Ldm_%s_tail_v_loop:\n"
        "  s_cmp_lt_u32 s35, s19\n"
        "  s_cbranch_scc0 .Ldm_%s_v_done\n"
        "  v_mov_b32_e32 v16, 0       ; dot = 0\n"
        "  s_mov_b32 s36, 0           ; r_base = 0 (step 32)\n"
        ".Ldm_%s_rt_loop:\n"
        "  s_cmp_lt_u32 s36, s20\n"
        "  s_cbranch_scc0 .Ldm_%s_rt_done\n"
        "  %s v20, s36, v0            ; r = r_base + tid\n"
        "  v_cmp_gt_u32_e32 %s, s20, v20\n"
        "%s"
        "  %s %s, %s\n"
        "%s"
        "  v_lshlrev_b32_e32 v21, 2, v20\n"
        "  %s v24, v21                ; lds_markov[r]\n"
        "  %s v25, v21, s[48:49]      ; w2[v, r] (coalesced!)\n"
        "  s_waitcnt vmcnt(0) lgkmcnt(0)\n"
        "  v_fma_f32 v16, v25, v24, v16\n"
        "  %s %s\n"
        "%s"
        "  s_add_u32 s36, s36, 32\n"
        "  s_branch .Ldm_%s_rt_loop\n"
        ".Ldm_%s_rt_done:\n",
        pfx, pfx, pfx, pfx,
        v_add, vcc_nm, va_sdst,
        save_ex, ex_reg_a, vcc_nm, ex_wait,
        ds_ld, g_ld32,
        rest_ex, ex_reg_a, ex_wait,
        pfx, pfx);
    out += buf;

    for (int k = 0; k < 5; ++k) {
        std::snprintf(buf, sizeof(buf),
            "  ds_swizzle_b32 v24, v16 offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v16, v16, v24\n",
            swz_offs[k]);
        out += buf;
    }

    std::snprintf(buf, sizeof(buf),
        "  ; Lane 0 folds tail row s35 into its running (v12, v13, v14)\n"
        "  v_cmp_eq_u32_e32 %s, 0, v0\n"
        "%s"
        "  %s %s, %s\n"
        "%s"
        "  v_mov_b32_e32 v15, s35\n"
        "  v_lshlrev_b32_e32 v20, 2, v15\n"
        "  %s v23, v20, s[4:5]\n"
        "  s_waitcnt vmcnt(0)\n"
        "  v_add_f32_e32 v23, v23, v16\n"
        "  v_cmp_eq_i32_e32  %s, -1, v13\n"
        "  v_cndmask_b32_e32 v48, 0, v47, %s\n"
        "  v_max_f32_e32     v24, v12, v23\n"
        "  v_cndmask_b32_e32 v24, v24, v23, %s\n"
        "  v_sub_f32_e32 v25, v12, v24\n"
        "  v_mul_f32_e32 v25, 0x3fb8aa3b, v25\n"
        "  v_exp_f32_e32 v25, v25\n"
        "%s"
        "  v_sub_f32_e32 v26, v23, v24\n"
        "  v_mul_f32_e32 v26, 0x3fb8aa3b, v26\n"
        "  v_exp_f32_e32 v26, v26\n"
        "%s"
        "  v_fma_f32 v14, v14, v25, v26\n"
        "  v_cmp_gt_f32_e32  %s, v23, v12\n"
        "  v_cndmask_b32_e32 v46, 0, v47, %s\n"
        "  v_or_b32_e32      v46, v46, v48\n"
        "  v_cmp_ne_u32_e32  %s, 0, v46\n"
        "  v_cndmask_b32_e32 v13, v13, v15, %s\n"
        "  v_mov_b32_e32 v12, v24\n"
        "  %s %s\n"
        "%s"
        "  s_add_u32  s48, s48, s28\n"
        "  s_addc_u32 s49, s49, 0\n"
        "  s_add_u32  s35, s35, 1\n"
        "  s_branch .Ldm_%s_tail_v_loop\n"
        ".Ldm_%s_v_done:\n\n",
        vcc_nm, va_sdst,
        save_ex, ex_reg_a, vcc_nm, ex_wait,
        g_ld32,
        vcc_nm, vcc_nm, vcc_nm,
        is_gfx9 ? "  s_nop 0\n" : "",
        is_gfx9 ? "  s_nop 0\n" : "",
        vcc_nm, vcc_nm, vcc_nm, vcc_nm,
        rest_ex, ex_reg_a, ex_wait,
        pfx, pfx);
    out += buf;

    // Stage 3: Store per-lane (v12=max, v13=idx, v14=sum) into LDS and reduce across 32 lanes.
    std::snprintf(buf, sizeof(buf),
        "  ; Stage 3: Store lane (max, idx, sum) into LDS [0x400, 0x480, 0x500]\n"
        "  %s v30, 0x400, v1\n"
        "  %s v31, 0x480, v1\n"
        "  %s v32, 0x500, v1\n"
        "  %s v30, v12\n"
        "  %s v31, v13\n"
        "  %s v32, v14\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_barrier\n\n",
        v_add, v_add, v_add,
        ds_st, ds_st, ds_st);
    out += buf;

    // Exact tie-breaking butterfly reduction across lanes 0..31:
    //   Take peer iff peer_idx != -1 && (cur_idx == -1 || peer_max > cur_max || (peer_max == cur_max && peer_idx < cur_idx))
    const int strides[5] = { 16, 8, 4, 2, 1 };
    for (int k = 0; k < 5; ++k) {
        const int st = strides[k];
        std::snprintf(buf, sizeof(buf),
            "  ; Reduction step stride=%d\n"
            "  %s v33, %d, v0\n"
            "  v_and_b32_e32 v33, 31, v33\n"
            "  v_lshlrev_b32_e32 v34, 2, v33\n"
            "  %s v35, 0x400, v34\n"
            "  %s v36, 0x480, v34\n"
            "  %s v37, 0x500, v34\n"
            "  %s v38, v35               ; peer_max\n"
            "  %s v39, v36               ; peer_idx\n"
            "  %s v40, v37               ; peer_sum\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_barrier\n"
            "  v_cmp_gt_u32_e32 %s, %d, v0\n"
            "%s"
            "  %s %s, %s\n"
            "%s"
            "  ; Combine only when peer_idx != -1 (v39 != -1)\n"
            "  v_cmp_ne_i32_e32  %s, -1, v39\n"
            "  v_cndmask_b32_e32 v50, 0, v47, %s  ; peer_valid\n"
            "  v_cmp_eq_i32_e32  %s, -1, v13\n"
            "  v_cndmask_b32_e32 v48, 0, v47, %s  ; cur_empty\n"
            "  v_max_f32_e32     v24, v12, v38\n"
            "  v_cndmask_b32_e32 v24, v24, v38, %s\n"
            "  v_cmp_ne_u32_e32  %s, 0, v50\n"
            "  v_cndmask_b32_e32 v24, v12, v24, %s\n"
            "  v_sub_f32_e32 v25, v12, v24\n"
            "  v_mul_f32_e32 v25, 0x3fb8aa3b, v25\n"
            "  v_exp_f32_e32 v25, v25\n"
            "%s"
            "  v_sub_f32_e32 v26, v38, v24\n"
            "  v_mul_f32_e32 v26, 0x3fb8aa3b, v26\n"
            "  v_exp_f32_e32 v26, v26\n"
            "%s"
            "  v_mul_f32_e32 v14, v14, v25\n"
            "  v_fma_f32     v14, v40, v26, v14\n"
            "  ; peer_better = peer_valid && (cur_empty || peer_max > cur_max || (peer_max == cur_max && peer_idx < cur_idx))\n"
            "  v_cmp_gt_f32_e32  %s, v38, v12\n"
            "  v_cndmask_b32_e32 v46, 0, v47, %s\n"
            "  v_cmp_eq_f32_e32  %s, v38, v12\n"
            "  v_cndmask_b32_e32 v49, 0, v47, %s\n"
            "  v_cmp_lt_i32_e32  %s, v39, v13\n"
            "  v_cndmask_b32_e32 v51, 0, v47, %s\n"
            "  v_and_b32_e32     v49, v49, v51\n"
            "  v_or_b32_e32      v46, v46, v49\n"
            "  v_or_b32_e32      v46, v46, v48\n"
            "  v_and_b32_e32     v46, v46, v50\n"
            "  v_cmp_ne_u32_e32  %s, 0, v46\n"
            "  v_cndmask_b32_e32 v13, v13, v39, %s\n"
            "  v_mov_b32_e32 v12, v24\n"
            "  %s v30, v12\n"
            "  %s v31, v13\n"
            "  %s v32, v14\n"
            "  %s %s\n"
            "%s"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_barrier\n",
            st,
            v_add, st,
            v_add, v_add, v_add,
            ds_ld, ds_ld, ds_ld,
            vcc_nm, st, va_sdst,
            save_ex, ex_reg_b, vcc_nm, ex_wait,
            vcc_nm, vcc_nm,
            vcc_nm, vcc_nm, vcc_nm,
            vcc_nm, vcc_nm,
            is_gfx9 ? "  s_nop 0\n" : "",
            is_gfx9 ? "  s_nop 0\n" : "",
            vcc_nm, vcc_nm,
            vcc_nm, vcc_nm,
            vcc_nm, vcc_nm,
            vcc_nm, vcc_nm,
            ds_st, ds_st, ds_st,
            rest_ex, ex_reg_b, ex_wait);
        out += buf;
    }

    // Stage 4: Lane 0 computes max_prob = 1 / v14, checks p_min early-stop, writes outputs, updates LDS ctrl.
    std::snprintf(buf, sizeof(buf),
        "\n  ; Stage 4: Lane 0 computes max_prob = rcp(sum_exp), checks p_min gate, emits outputs\n"
        "  v_cmp_eq_u32_e32 %s, 0, v0\n"
        "%s"
        "  %s %s, %s\n"
        "%s"
        "  v_rcp_f32_e32 v41, v14          ; max_prob = 1.0 / sum_exp\n"
        "%s"
        "  v_cmp_lt_f32_e32 %s, 0, v14\n"
        "  v_cndmask_b32_e32 v41, 0, v41, %s\n"
        "  ; stop if p_min > 0 && max_prob < p_min (or v13 < 0)\n"
        "  v_mov_b32_e32 v42, s21          ; p_min\n"
        "  v_mov_b32_e32 v46, 1\n"
        "  v_cmp_lt_f32_e32 %s, v41, v42\n"
        "  v_cndmask_b32_e32 v43, 0, v46, %s\n"
        "  v_cmp_lt_f32_e32 %s, 0, v42\n"
        "  v_cndmask_b32_e32 v43, 0, v43, %s\n"
        "  v_cmp_eq_i32_e32 %s, -1, v13\n"
        "  v_cndmask_b32_e32 v43, v43, v46, %s\n"
        "  v_mov_b32_e32 v5, 0x584\n"
        "  %s v5, v43                      ; LDS[0x584] = stop_flag\n"
        "  ; Only write outputs when stop_flag == 0\n"
        "  v_cmp_eq_u32_e32 %s, 0, v43\n"
        "%s"
        "  %s %s, %s\n"
        "%s"
        "  s_lshl_b32 s38, s29, 2\n"
        "  s_add_u32  s38, s25, s38        ; out_off = (block_id*n_steps + step) * 4\n"
        "  v_mov_b32_e32 v44, s38\n"
        "  %s v44, v13, s[12:13]           ; out_tokens[block, step] = best_idx\n"
        "  %s v44, v41, s[14:15]           ; out_probs[block, step]  = max_prob\n"
        "  v_mov_b32_e32 v4, 0x580\n"
        "  %s v4, v13                      ; LDS[0x580] = next prev_tok\n"
        "  s_add_u32 s39, s29, 1\n"
        "  v_mov_b32_e32 v45, s39\n"
        "  v_mov_b32_e32 v2, s26\n"
        "  %s v2, v45, s[16:17]            ; out_n_steps[block] = step + 1\n"
        "  %s %s\n"
        "%s"
        "  %s %s\n"
        "%s"
        "%s"
        "  s_barrier\n"
        "  s_add_u32  s29, s29, 1\n"
        "  s_add_u32  s4, s4, s27          ; 64-bit advance base_logits_va by n_vocab*4\n"
        "  s_addc_u32 s5, s5, 0\n"
        "  s_branch .Ldm_%s_step_loop\n\n"
        ".Ldm_%s_done:\n"
        "%s"
        "  s_endpgm\n"
        ".end_kernel\n\n",
        vcc_nm, va_sdst,
        save_ex, ex_reg_b, vcc_nm, ex_wait,
        is_gfx9 ? "  s_nop 0\n" : "",
        vcc_nm, vcc_nm,
        vcc_nm, vcc_nm,
        vcc_nm, vcc_nm,
        vcc_nm, vcc_nm,
        ds_st,
        vcc_nm, va_sdst,
        save_ex, ex_reg_c, vcc_nm, ex_wait,
        g_st32, g_st32, ds_st, g_st32,
        rest_ex, ex_reg_c, ex_wait,
        rest_ex, ex_reg_b, ex_wait,
        is_gfx9 ? "  s_waitcnt vmcnt(0) lgkmcnt(0)\n" : "  s_waitcnt lgkmcnt(0)\n  s_waitcnt_vscnt null, 0\n",
        pfx, pfx,
        is_gfx9 ? "  s_waitcnt vmcnt(0)\n" : "  s_waitcnt_vscnt null, 0\n");
    out += buf;
}

// =============================================================================
// Stage 1 of Multi-WG Vocab-Sharded DSpark Megakernel: `dspark_mega_step_partial_f32`
//   Grid: (grid_v, n_blocks, 1), WG: 32 (GFX11) / 64 (GFX9, lanes 0..31 active).
//   Saturates all 40 CUs on Strix Halo / 304 CUs on MI325X by sharding the vocab
//   rows of w2 across `grid_v` workgroups using the fast 4-row b128 coalesced
//   dot-product path and reducing lanes 0..3 in LDS (only 2 strides: 2 and 1).
//   LDS (1536 B):
//     [0x000 .. 0x3FF] : markov[256] floats
//     [0x400 .. 0x47F] : red_val[32] floats
//     [0x480 .. 0x4FF] : red_idx[32] i32
//     [0x500 .. 0x57F] : red_sum[32] floats
// =============================================================================
static inline void emit_dspark_mega_step_partial_kernel(std::string & out, bool is_gfx9) {
    const char * s_ld4    = is_gfx9 ? "s_load_dwordx4"      : "s_load_b128";
    const char * s_ld2    = is_gfx9 ? "s_load_dwordx2"      : "s_load_b64";
    const char * g_ld32   = is_gfx9 ? "global_load_dword"   : "global_load_b32";
    const char * g_ld128  = is_gfx9 ? "global_load_dwordx4" : "global_load_b128";
    const char * g_st32   = is_gfx9 ? "global_store_dword"  : "global_store_b32";
    const char * ds_st    = is_gfx9 ? "ds_write_b32"        : "ds_store_b32";
    const char * ds_ld    = is_gfx9 ? "ds_read_b32"         : "ds_load_b32";
    const char * ds_ld128 = is_gfx9 ? "ds_read_b128"        : "ds_load_b128";
    const char * v_add    = is_gfx9 ? "v_add_u32_e32"       : "v_add_nc_u32_e32";
    const char * vcc_nm   = is_gfx9 ? "vcc"                 : "vcc_lo";
    const char * pfx      = is_gfx9 ? "g9"                  : "g11";
    const char * va_sdst  = is_gfx9 ? "  s_nop 1\n"         : "  s_waitcnt_depctr depctr_va_sdst(0)\n";
    const char * ex_wait  = is_gfx9 ? "  s_nop 1\n"         : "";
    const char * save_ex  = is_gfx9 ? "s_and_saveexec_b64"  : "s_and_saveexec_b32";
    const char * rest_ex  = is_gfx9 ? "s_mov_b64 exec,"     : "s_mov_b32 exec_lo,";
    const char * ex_reg_a = is_gfx9 ? "s[44:45]"            : "s44";
    const char * ex_reg_b = is_gfx9 ? "s[46:47]"            : "s46";

    char buf[8192];
    std::snprintf(buf, sizeof(buf),
        ".kernel dspark_mega_step_partial_f32\n"
        "  %s\n"
        "  .workgroup_id x\n"
        "  .workgroup_id y\n"
        "  .vgprs 64\n"
        "  .sgprs 64\n"
        "  .lds 1536\n"
        "  .kernarg_size 72\n"
        "  .max_workgroup_size %d\n"
        "  .arg by_value 0 72\n\n"
        "  ; s2 = shard_id (0..grid_v-1), s3 = block_id (0..n_blocks-1)\n"
        "  %s s[4:7],   s[0:1], 0x00   ; base_logits_va[4:5], w1_va[6:7]\n"
        "  %s s[8:11],  s[0:1], 0x10   ; w2_va[8:9], ctrl_va[10:11]\n"
        "  %s s[12:15], s[0:1], 0x20   ; partial_va[12:13], n_steps(14), n_vocab(15)\n"
        "  %s s[16:19], s[0:1], 0x30   ; rank(16), n_vocab_in(17), step_idx(18), grid_v(19)\n"
        "  %s s[20:21], s[0:1], 0x40   ; rows_per_wg(20), pad0(21)\n"
        "  s_waitcnt lgkmcnt(0)\n\n",
        is_gfx9 ? ".wave64" : ".wave32",
        is_gfx9 ? 64 : 32,
        s_ld4, s_ld4, s_ld4, s_ld4, s_ld2);
    out += buf;

    if (is_gfx9) {
        out +=
            "  ; Wave32-on-Wave64 lane mask (lanes 0..31 active)\n"
            "  v_cmp_gt_u32_e32 vcc, 32, v0\n"
            "  s_nop 1\n"
            "  s_and_saveexec_b64 s[40:41], vcc\n"
            "  s_nop 1\n\n";
    }

    // Read ctrl[blk] = {prev_tok, stop_flag}; early exit if stop_flag != 0
    std::snprintf(buf, sizeof(buf),
        "  v_lshlrev_b32_e32 v1, 2, v0        ; tid * 4\n"
        "  v_mov_b32_e32 v47, 1\n"
        "  s_lshl_b32 s22, s3, 3              ; blk * 8\n"
        "  s_add_u32  s23, s22, 4             ; blk * 8 + 4\n"
        "  v_mov_b32_e32 v2, s22\n"
        "  v_mov_b32_e32 v5, s23\n"
        "  %s v3, v2, s[10:11]                ; prev_tok\n"
        "  %s v4, v5, s[10:11]                ; stop_flag\n"
        "  s_waitcnt vmcnt(0)\n"
        "  v_readfirstlane_b32 s31, v4\n"
        "%s"
        "  s_cmp_eq_u32 s31, 0\n"
        "  s_cbranch_scc0 .Ldmp_%s_done\n"
        "  v_readfirstlane_b32 s32, v3\n"
        "%s"
        "  s_cmp_lt_u32 s32, s17              ; unsigned check: prev_tok < n_vocab_in\n"
        "  s_cbranch_scc1 .Ldmp_%s_prev_ok\n"
        "  s_mov_b32 s32, 0\n"
        ".Ldmp_%s_prev_ok:\n\n"
        "  ; Compute shard range [s35=v_beg, s37=v_end)\n"
        "  s_mul_i32  s35, s2, s20            ; v_beg = shard_id * rows_per_wg\n"
        "  s_add_u32  s37, s35, s20           ; v_end = min(v_beg + rows_per_wg, n_vocab)\n"
        "  s_cmp_lt_u32 s37, s15\n"
        "  s_cselect_b32 s37, s37, s15\n"
        "  ; Init per-lane online state: (v12=-FLT_MAX, v13=-1, v14=0.0f)\n"
        "  v_mov_b32_e32 v12, 0xff7fffff\n"
        "  v_mov_b32_e32 v13, -1\n"
        "  v_mov_b32_e32 v14, 0\n"
        "  s_cmp_lt_u32 s35, s37\n"
        "  s_cbranch_scc0 .Ldmp_%s_store_part\n\n"
        "  ; Exact 64-bit base_logits_va += (blk * n_steps + step_idx) * (n_vocab * 4)\n"
        "  s_mul_i32    s24, s3, s14\n"
        "  s_add_u32    s24, s24, s18\n"
        "  s_lshl_b32   s27, s15, 2           ; n_vocab * 4\n"
        "  s_mul_i32    s25, s24, s27\n"
        "  s_mul_hi_u32 s26, s24, s27\n"
        "  s_add_u32    s4, s4, s25\n"
        "  s_addc_u32   s5, s5, s26\n\n"
        "  ; Exact 64-bit w1_va += prev_tok * (rank * 4), cur_w2_va = w2_va + v_beg * (rank * 4)\n"
        "  s_lshl_b32   s28, s16, 2           ; rank * 4\n"
        "  s_mul_i32    s25, s32, s28\n"
        "  s_mul_hi_u32 s26, s32, s28\n"
        "  s_add_u32    s6, s6, s25\n"
        "  s_addc_u32   s7, s7, s26\n"
        "  s_mul_i32    s25, s35, s28\n"
        "  s_mul_hi_u32 s26, s35, s28\n"
        "  s_add_u32    s48, s8, s25\n"
        "  s_addc_u32   s49, s9, s26\n\n"
        "  ; Stage 1: Load w1[prev_tok, 0..rank-1] into LDS[0x000..]\n"
        "  s_mov_b32 s34, 0\n"
        ".Ldmp_%s_w1_loop:\n"
        "  s_cmp_lt_u32 s34, s16\n"
        "  s_cbranch_scc0 .Ldmp_%s_w1_done\n"
        "  %s v8, s34, v0\n"
        "  v_cmp_gt_u32_e32 %s, s16, v8\n"
        "%s"
        "  %s %s, %s\n"
        "%s"
        "  v_lshlrev_b32_e32 v9, 2, v8\n"
        "  %s v11, v9, s[6:7]\n"
        "  s_waitcnt vmcnt(0)\n"
        "  %s v9, v11\n"
        "  %s %s\n"
        "%s"
        "  s_add_u32 s34, s34, 32\n"
        "  s_branch .Ldmp_%s_w1_loop\n"
        ".Ldmp_%s_w1_done:\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_barrier\n\n",
        g_ld32, g_ld32,
        va_sdst, pfx,
        va_sdst, pfx, pfx, pfx,
        pfx, pfx,
        v_add, vcc_nm, va_sdst,
        save_ex, ex_reg_a, vcc_nm, ex_wait,
        g_ld32, ds_st,
        rest_ex, ex_reg_a, ex_wait,
        pfx, pfx);
    out += buf;

    // Stage 2: Fast 4-row b128 coalesced vocab scan across [v_beg, v_end)
    std::snprintf(buf, sizeof(buf),
        "  ; Fast 4-row b128 path when (rank & 3) == 0 and (v_end - v_beg) >= 4\n"
        "  s_and_b32 s38, s16, 3\n"
        "  s_cmp_eq_u32 s38, 0\n"
        "  s_cbranch_scc0 .Ldmp_%s_tail_v_loop\n"
        "  s_sub_u32 s38, s37, s35\n"
        "  s_cmp_ge_u32 s38, 4\n"
        "  s_cbranch_scc0 .Ldmp_%s_tail_v_loop\n"
        "  s_sub_u32 s39, s37, 3              ; v_fast_limit = v_end - 3\n\n"
        ".Ldmp_%s_v4_loop:\n"
        "  s_cmp_lt_u32 s35, s39\n"
        "  s_cbranch_scc0 .Ldmp_%s_tail_v_loop\n"
        "  s_add_u32  s50, s48, s28\n"
        "  s_addc_u32 s51, s49, 0\n"
        "  s_add_u32  s52, s50, s28\n"
        "  s_addc_u32 s53, s51, 0\n"
        "  s_add_u32  s54, s52, s28\n"
        "  s_addc_u32 s55, s53, 0\n"
        "  v_mov_b32_e32 v16, 0\n"
        "  v_mov_b32_e32 v17, 0\n"
        "  v_mov_b32_e32 v18, 0\n"
        "  v_mov_b32_e32 v19, 0\n"
        "  s_mov_b32 s36, 0\n"
        ".Ldmp_%s_r4_loop:\n"
        "  s_cmp_lt_u32 s36, s16\n"
        "  s_cbranch_scc0 .Ldmp_%s_r4_done\n"
        "  %s v20, s36, v1\n"
        "  v_cmp_gt_u32_e32 %s, s16, v20\n"
        "%s"
        "  %s %s, %s\n"
        "%s"
        "  v_lshlrev_b32_e32 v21, 2, v20\n"
        "  %s v[24:27], v21\n"
        "  %s v[28:31], v21, s[48:49]\n"
        "  %s v[32:35], v21, s[50:51]\n"
        "  %s v[36:39], v21, s[52:53]\n"
        "  %s v[40:43], v21, s[54:55]\n"
        "  s_waitcnt vmcnt(0) lgkmcnt(0)\n"
        "  v_fma_f32 v16, v28, v24, v16\n"
        "  v_fma_f32 v16, v29, v25, v16\n"
        "  v_fma_f32 v16, v30, v26, v16\n"
        "  v_fma_f32 v16, v31, v27, v16\n"
        "  v_fma_f32 v17, v32, v24, v17\n"
        "  v_fma_f32 v17, v33, v25, v17\n"
        "  v_fma_f32 v17, v34, v26, v17\n"
        "  v_fma_f32 v17, v35, v27, v17\n"
        "  v_fma_f32 v18, v36, v24, v18\n"
        "  v_fma_f32 v18, v37, v25, v18\n"
        "  v_fma_f32 v18, v38, v26, v18\n"
        "  v_fma_f32 v18, v39, v27, v18\n"
        "  v_fma_f32 v19, v40, v24, v19\n"
        "  v_fma_f32 v19, v41, v25, v19\n"
        "  v_fma_f32 v19, v42, v26, v19\n"
        "  v_fma_f32 v19, v43, v27, v19\n"
        "  %s %s\n"
        "%s"
        "  s_add_u32 s36, s36, 128\n"
        "  s_branch .Ldmp_%s_r4_loop\n"
        ".Ldmp_%s_r4_done:\n",
        pfx, pfx, pfx, pfx, pfx, pfx,
        v_add, vcc_nm, va_sdst,
        save_ex, ex_reg_a, vcc_nm, ex_wait,
        ds_ld128, g_ld128, g_ld128, g_ld128, g_ld128,
        rest_ex, ex_reg_a, ex_wait,
        pfx, pfx);
    out += buf;

    const char * swz_offs[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int k = 0; k < 5; ++k) {
        std::snprintf(buf, sizeof(buf),
            "  ds_swizzle_b32 v24, v16 offset:%s\n"
            "  ds_swizzle_b32 v25, v17 offset:%s\n"
            "  ds_swizzle_b32 v26, v18 offset:%s\n"
            "  ds_swizzle_b32 v27, v19 offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v16, v16, v24\n"
            "  v_add_f32_e32 v17, v17, v25\n"
            "  v_add_f32_e32 v18, v18, v26\n"
            "  v_add_f32_e32 v19, v19, v27\n",
            swz_offs[k], swz_offs[k], swz_offs[k], swz_offs[k]);
        out += buf;
    }

    std::snprintf(buf, sizeof(buf),
        "  v_mov_b32_e32 v22, v16\n"
        "  v_cmp_eq_u32_e32  %s, 1, v0\n"
        "  v_cndmask_b32_e32 v22, v22, v17, %s\n"
        "  v_cmp_eq_u32_e32  %s, 2, v0\n"
        "  v_cndmask_b32_e32 v22, v22, v18, %s\n"
        "  v_cmp_eq_u32_e32  %s, 3, v0\n"
        "  v_cndmask_b32_e32 v22, v22, v19, %s\n"
        "  v_cmp_gt_u32_e32  %s, 4, v0\n"
        "%s"
        "  %s %s, %s\n"
        "%s"
        "  %s v15, s35, v0\n"
        "  v_lshlrev_b32_e32 v20, 2, v15\n"
        "  %s v23, v20, s[4:5]\n"
        "  s_waitcnt vmcnt(0)\n"
        "  v_add_f32_e32 v23, v23, v22\n"
        "  v_cmp_eq_i32_e32  %s, -1, v13\n"
        "  v_cndmask_b32_e32 v48, 0, v47, %s\n"
        "  v_max_f32_e32     v24, v12, v23\n"
        "  v_cndmask_b32_e32 v24, v24, v23, %s\n"
        "  v_sub_f32_e32 v25, v12, v24\n"
        "  v_mul_f32_e32 v25, 0x3fb8aa3b, v25\n"
        "  v_exp_f32_e32 v25, v25\n"
        "%s"
        "  v_sub_f32_e32 v26, v23, v24\n"
        "  v_mul_f32_e32 v26, 0x3fb8aa3b, v26\n"
        "  v_exp_f32_e32 v26, v26\n"
        "%s"
        "  v_fma_f32 v14, v14, v25, v26\n"
        "  v_cmp_gt_f32_e32  %s, v23, v12\n"
        "  v_cndmask_b32_e32 v46, 0, v47, %s\n"
        "  v_or_b32_e32      v46, v46, v48\n"
        "  v_cmp_ne_u32_e32  %s, 0, v46\n"
        "  v_cndmask_b32_e32 v13, v13, v15, %s\n"
        "  v_mov_b32_e32 v12, v24\n"
        "  %s %s\n"
        "%s"
        "  s_add_u32  s48, s54, s28\n"
        "  s_addc_u32 s49, s55, 0\n"
        "  s_add_u32  s35, s35, 4\n"
        "  s_branch .Ldmp_%s_v4_loop\n\n",
        vcc_nm, vcc_nm,
        vcc_nm, vcc_nm,
        vcc_nm, vcc_nm,
        vcc_nm, va_sdst,
        save_ex, ex_reg_a, vcc_nm, ex_wait,
        v_add, g_ld32,
        vcc_nm, vcc_nm, vcc_nm,
        is_gfx9 ? "  s_nop 0\n" : "",
        is_gfx9 ? "  s_nop 0\n" : "",
        vcc_nm, vcc_nm, vcc_nm, vcc_nm,
        rest_ex, ex_reg_a, ex_wait,
        pfx);
    out += buf;

    // Scalar tail loop for [s35, v_end)
    std::snprintf(buf, sizeof(buf),
        ".Ldmp_%s_tail_v_loop:\n"
        "  s_cmp_lt_u32 s35, s37\n"
        "  s_cbranch_scc0 .Ldmp_%s_v_done\n"
        "  v_mov_b32_e32 v16, 0\n"
        "  s_mov_b32 s36, 0\n"
        ".Ldmp_%s_rt_loop:\n"
        "  s_cmp_lt_u32 s36, s16\n"
        "  s_cbranch_scc0 .Ldmp_%s_rt_done\n"
        "  %s v20, s36, v0\n"
        "  v_cmp_gt_u32_e32 %s, s16, v20\n"
        "%s"
        "  %s %s, %s\n"
        "%s"
        "  v_lshlrev_b32_e32 v21, 2, v20\n"
        "  %s v24, v21\n"
        "  %s v25, v21, s[48:49]\n"
        "  s_waitcnt vmcnt(0) lgkmcnt(0)\n"
        "  v_fma_f32 v16, v25, v24, v16\n"
        "  %s %s\n"
        "%s"
        "  s_add_u32 s36, s36, 32\n"
        "  s_branch .Ldmp_%s_rt_loop\n"
        ".Ldmp_%s_rt_done:\n",
        pfx, pfx, pfx, pfx,
        v_add, vcc_nm, va_sdst,
        save_ex, ex_reg_a, vcc_nm, ex_wait,
        ds_ld, g_ld32,
        rest_ex, ex_reg_a, ex_wait,
        pfx, pfx);
    out += buf;

    for (int k = 0; k < 5; ++k) {
        std::snprintf(buf, sizeof(buf),
            "  ds_swizzle_b32 v24, v16 offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v16, v16, v24\n",
            swz_offs[k]);
        out += buf;
    }

    std::snprintf(buf, sizeof(buf),
        "  v_cmp_eq_u32_e32 %s, 0, v0\n"
        "%s"
        "  %s %s, %s\n"
        "%s"
        "  v_mov_b32_e32 v15, s35\n"
        "  v_lshlrev_b32_e32 v20, 2, v15\n"
        "  %s v23, v20, s[4:5]\n"
        "  s_waitcnt vmcnt(0)\n"
        "  v_add_f32_e32 v23, v23, v16\n"
        "  v_cmp_eq_i32_e32  %s, -1, v13\n"
        "  v_cndmask_b32_e32 v48, 0, v47, %s\n"
        "  v_max_f32_e32     v24, v12, v23\n"
        "  v_cndmask_b32_e32 v24, v24, v23, %s\n"
        "  v_sub_f32_e32 v25, v12, v24\n"
        "  v_mul_f32_e32 v25, 0x3fb8aa3b, v25\n"
        "  v_exp_f32_e32 v25, v25\n"
        "%s"
        "  v_sub_f32_e32 v26, v23, v24\n"
        "  v_mul_f32_e32 v26, 0x3fb8aa3b, v26\n"
        "  v_exp_f32_e32 v26, v26\n"
        "%s"
        "  v_fma_f32 v14, v14, v25, v26\n"
        "  v_cmp_gt_f32_e32  %s, v23, v12\n"
        "  v_cndmask_b32_e32 v46, 0, v47, %s\n"
        "  v_or_b32_e32      v46, v46, v48\n"
        "  v_cmp_ne_u32_e32  %s, 0, v46\n"
        "  v_cndmask_b32_e32 v13, v13, v15, %s\n"
        "  v_mov_b32_e32 v12, v24\n"
        "  %s %s\n"
        "%s"
        "  s_add_u32  s48, s48, s28\n"
        "  s_addc_u32 s49, s49, 0\n"
        "  s_add_u32  s35, s35, 1\n"
        "  s_branch .Ldmp_%s_tail_v_loop\n"
        ".Ldmp_%s_v_done:\n\n"
        "  ; Stage 3: Only lanes 0..3 hold non-empty (v12, v13, v14); reduce via 2 LDS steps (stride 2, 1)\n"
        "  %s v30, 0x400, v1\n"
        "  %s v31, 0x480, v1\n"
        "  %s v32, 0x500, v1\n"
        "  %s v30, v12\n"
        "  %s v31, v13\n"
        "  %s v32, v14\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_barrier\n\n",
        vcc_nm, va_sdst,
        save_ex, ex_reg_a, vcc_nm, ex_wait,
        g_ld32,
        vcc_nm, vcc_nm, vcc_nm,
        is_gfx9 ? "  s_nop 0\n" : "",
        is_gfx9 ? "  s_nop 0\n" : "",
        vcc_nm, vcc_nm, vcc_nm, vcc_nm,
        rest_ex, ex_reg_a, ex_wait,
        pfx, pfx,
        v_add, v_add, v_add,
        ds_st, ds_st, ds_st);
    out += buf;

    const int pstrides[2] = { 2, 1 };
    for (int k = 0; k < 2; ++k) {
        const int st = pstrides[k];
        std::snprintf(buf, sizeof(buf),
            "  %s v33, %d, v0\n"
            "  v_and_b32_e32 v33, 31, v33\n"
            "  v_lshlrev_b32_e32 v34, 2, v33\n"
            "  %s v35, 0x400, v34\n"
            "  %s v36, 0x480, v34\n"
            "  %s v37, 0x500, v34\n"
            "  %s v38, v35\n"
            "  %s v39, v36\n"
            "  %s v40, v37\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_barrier\n"
            "  v_cmp_gt_u32_e32 %s, %d, v0\n"
            "%s"
            "  %s %s, %s\n"
            "%s"
            "  v_cmp_ne_i32_e32  %s, -1, v39\n"
            "  v_cndmask_b32_e32 v50, 0, v47, %s\n"
            "  v_cmp_eq_i32_e32  %s, -1, v13\n"
            "  v_cndmask_b32_e32 v48, 0, v47, %s\n"
            "  v_max_f32_e32     v24, v12, v38\n"
            "  v_cndmask_b32_e32 v24, v24, v38, %s\n"
            "  v_cmp_ne_u32_e32  %s, 0, v50\n"
            "  v_cndmask_b32_e32 v24, v12, v24, %s\n"
            "  v_sub_f32_e32 v25, v12, v24\n"
            "  v_mul_f32_e32 v25, 0x3fb8aa3b, v25\n"
            "  v_exp_f32_e32 v25, v25\n"
            "%s"
            "  v_sub_f32_e32 v26, v38, v24\n"
            "  v_mul_f32_e32 v26, 0x3fb8aa3b, v26\n"
            "  v_exp_f32_e32 v26, v26\n"
            "%s"
            "  v_mul_f32_e32 v14, v14, v25\n"
            "  v_fma_f32     v14, v40, v26, v14\n"
            "  v_cmp_gt_f32_e32  %s, v38, v12\n"
            "  v_cndmask_b32_e32 v46, 0, v47, %s\n"
            "  v_cmp_eq_f32_e32  %s, v38, v12\n"
            "  v_cndmask_b32_e32 v49, 0, v47, %s\n"
            "  v_cmp_lt_i32_e32  %s, v39, v13\n"
            "  v_cndmask_b32_e32 v51, 0, v47, %s\n"
            "  v_and_b32_e32     v49, v49, v51\n"
            "  v_or_b32_e32      v46, v46, v49\n"
            "  v_or_b32_e32      v46, v46, v48\n"
            "  v_and_b32_e32     v46, v46, v50\n"
            "  v_cmp_ne_u32_e32  %s, 0, v46\n"
            "  v_cndmask_b32_e32 v13, v13, v39, %s\n"
            "  v_mov_b32_e32 v12, v24\n"
            "  %s v30, v12\n"
            "  %s v31, v13\n"
            "  %s v32, v14\n"
            "  %s %s\n"
            "%s"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_barrier\n",
            v_add, st,
            v_add, v_add, v_add,
            ds_ld, ds_ld, ds_ld,
            vcc_nm, st, va_sdst,
            save_ex, ex_reg_b, vcc_nm, ex_wait,
            vcc_nm, vcc_nm,
            vcc_nm, vcc_nm, vcc_nm,
            vcc_nm, vcc_nm,
            is_gfx9 ? "  s_nop 0\n" : "",
            is_gfx9 ? "  s_nop 0\n" : "",
            vcc_nm, vcc_nm,
            vcc_nm, vcc_nm,
            vcc_nm, vcc_nm,
            vcc_nm, vcc_nm,
            ds_st, ds_st, ds_st,
            rest_ex, ex_reg_b, ex_wait);
        out += buf;
    }

    // Lane 0 writes (max, idx, sum) to partial_va + (blk * grid_v + shard_id) * 16
    std::snprintf(buf, sizeof(buf),
        ".Ldmp_%s_store_part:\n"
        "  v_cmp_eq_u32_e32 %s, 0, v0\n"
        "%s"
        "  %s %s, %s\n"
        "%s"
        "  s_mul_i32  s38, s3, s19            ; blk * grid_v\n"
        "  s_add_u32  s38, s38, s2            ; blk * grid_v + shard_id\n"
        "  s_lshl_b32 s38, s38, 4             ; * 16 bytes\n"
        "  s_add_u32  s39, s38, 4\n"
        "  s_add_u32  s42, s38, 8\n"
        "  v_mov_b32_e32 v44, s38\n"
        "  v_mov_b32_e32 v45, s39\n"
        "  v_mov_b32_e32 v46, s42\n"
        "  %s v44, v12, s[12:13]              ; partial.max\n"
        "  %s v45, v13, s[12:13]              ; partial.idx\n"
        "  %s v46, v14, s[12:13]              ; partial.sum\n"
        "  %s %s\n"
        "%s"
        ".Ldmp_%s_done:\n"
        "%s"
        "  s_endpgm\n"
        ".end_kernel\n\n",
        pfx,
        vcc_nm, va_sdst,
        save_ex, ex_reg_b, vcc_nm, ex_wait,
        g_st32, g_st32, g_st32,
        rest_ex, ex_reg_b, ex_wait,
        pfx,
        is_gfx9 ? "  s_waitcnt vmcnt(0)\n" : "  s_waitcnt_vscnt null, 0\n");
    out += buf;
}

// =============================================================================
// Stage 2 of Multi-WG Vocab-Sharded DSpark Megakernel: `dspark_mega_step_reduce_f32`
//   Grid: (n_blocks, 1, 1), WG: 32 (GFX11) / 64 (GFX9, lanes 0..31 active).
//   Reduces all `grid_v` shard partials with exact lowest-index tie-breaking,
//   computes `max_prob = rcp(sum_exp)`, enforces `p_min` early stop, writes
//   `out_tokens[blk, step]`, `out_probs[blk, step]`, `out_n_steps[blk]`, and
//   updates GPU `ctrl[blk] = {next_prev_tok, stop_flag}` for the next step!
//   LDS (384 B):
//     [0x000 .. 0x07F] : red_val[32]
//     [0x080 .. 0x0FF] : red_idx[32]
//     [0x100 .. 0x17F] : red_sum[32]
// =============================================================================
static inline void emit_dspark_mega_step_reduce_kernel(std::string & out, bool is_gfx9) {
    const char * s_ld4    = is_gfx9 ? "s_load_dwordx4"     : "s_load_b128";
    const char * s_ld2    = is_gfx9 ? "s_load_dwordx2"     : "s_load_b64";
    const char * g_ld32   = is_gfx9 ? "global_load_dword"  : "global_load_b32";
    const char * g_st32   = is_gfx9 ? "global_store_dword" : "global_store_b32";
    const char * ds_st    = is_gfx9 ? "ds_write_b32"       : "ds_store_b32";
    const char * ds_ld    = is_gfx9 ? "ds_read_b32"        : "ds_load_b32";
    const char * v_add    = is_gfx9 ? "v_add_u32_e32"      : "v_add_nc_u32_e32";
    const char * vcc_nm   = is_gfx9 ? "vcc"                : "vcc_lo";
    const char * pfx      = is_gfx9 ? "g9"                 : "g11";
    const char * va_sdst  = is_gfx9 ? "  s_nop 1\n"        : "  s_waitcnt_depctr depctr_va_sdst(0)\n";
    const char * ex_wait  = is_gfx9 ? "  s_nop 1\n"        : "";
    const char * save_ex  = is_gfx9 ? "s_and_saveexec_b64" : "s_and_saveexec_b32";
    const char * rest_ex  = is_gfx9 ? "s_mov_b64 exec,"    : "s_mov_b32 exec_lo,";
    const char * ex_reg_a = is_gfx9 ? "s[44:45]"           : "s44";
    const char * ex_reg_b = is_gfx9 ? "s[46:47]"           : "s46";
    const char * ex_reg_c = is_gfx9 ? "s[56:57]"           : "s56";

    char buf[8192];
    std::snprintf(buf, sizeof(buf),
        ".kernel dspark_mega_step_reduce_f32\n"
        "  %s\n"
        "  .workgroup_id x\n"
        "  .vgprs 64\n"
        "  .sgprs 64\n"
        "  .lds 512\n"
        "  .kernarg_size 56\n"
        "  .max_workgroup_size %d\n"
        "  .arg by_value 0 56\n\n"
        "  ; s2 = block_id (0..n_blocks-1)\n"
        "  %s s[4:7],   s[0:1], 0x00   ; partial_va[4:5], ctrl_va[6:7]\n"
        "  %s s[8:11],  s[0:1], 0x10   ; out_tokens_va[8:9], out_probs_va[10:11]\n"
        "  %s s[12:15], s[0:1], 0x20   ; out_n_steps_va[12:13], n_steps(14), step_idx(15)\n"
        "  %s s[16:17], s[0:1], 0x30   ; grid_v(16), p_min(17)\n"
        "  s_waitcnt lgkmcnt(0)\n\n",
        is_gfx9 ? ".wave64" : ".wave32",
        is_gfx9 ? 64 : 32,
        s_ld4, s_ld4, s_ld4, s_ld2);
    out += buf;

    if (is_gfx9) {
        out +=
            "  ; Wave32-on-Wave64 lane mask (lanes 0..31 active)\n"
            "  v_cmp_gt_u32_e32 vcc, 32, v0\n"
            "  s_nop 1\n"
            "  s_and_saveexec_b64 s[40:41], vcc\n"
            "  s_nop 1\n\n";
    }

    // Check stop_flag = ctrl[blk*2 + 1]
    std::snprintf(buf, sizeof(buf),
        "  v_lshlrev_b32_e32 v1, 2, v0        ; tid * 4\n"
        "  v_mov_b32_e32 v47, 1\n"
        "  s_lshl_b32 s22, s2, 3              ; blk * 8 (ctrl_prev off)\n"
        "  s_add_u32  s23, s22, 4             ; blk * 8 + 4 (ctrl_stop off)\n"
        "  v_mov_b32_e32 v5, s23\n"
        "  %s v4, v5, s[6:7]                  ; stop_flag\n"
        "  s_waitcnt vmcnt(0)\n"
        "  v_readfirstlane_b32 s31, v4\n"
        "%s"
        "  s_cmp_eq_u32 s31, 0\n"
        "  s_cbranch_scc0 .Ldmr_%s_done\n\n"
        "  ; Advance partial_va += blk * grid_v * 16\n"
        "  s_mul_i32  s24, s2, s16\n"
        "  s_lshl_b32 s25, s24, 4\n"
        "  s_lshr_b32 s26, s24, 28\n"
        "  s_add_u32  s4, s4, s25\n"
        "  s_addc_u32 s5, s5, s26\n\n"
        "  ; Per-lane loop over g = g_base + tid < grid_v\n"
        "  v_mov_b32_e32 v12, 0xff7fffff\n"
        "  v_mov_b32_e32 v13, -1\n"
        "  v_mov_b32_e32 v14, 0\n"
        "  s_mov_b32 s34, 0\n"
        ".Ldmr_%s_g_loop:\n"
        "  s_cmp_lt_u32 s34, s16\n"
        "  s_cbranch_scc0 .Ldmr_%s_g_done\n"
        "  %s v20, s34, v0\n"
        "  v_cmp_gt_u32_e32 %s, s16, v20\n"
        "%s"
        "  %s %s, %s\n"
        "%s"
        "  v_lshlrev_b32_e32 v21, 4, v20      ; g * 16\n"
        "  %s v22, 4, v21\n"
        "  %s v23, 8, v21\n"
        "  %s v38, v21, s[4:5]                ; peer_max\n"
        "  %s v39, v22, s[4:5]                ; peer_idx\n"
        "  %s v40, v23, s[4:5]                ; peer_sum\n"
        "  s_waitcnt vmcnt(0)\n"
        "  v_cmp_ne_i32_e32  %s, -1, v39\n"
        "  v_cndmask_b32_e32 v50, 0, v47, %s\n"
        "  v_cmp_eq_i32_e32  %s, -1, v13\n"
        "  v_cndmask_b32_e32 v48, 0, v47, %s\n"
        "  v_max_f32_e32     v24, v12, v38\n"
        "  v_cndmask_b32_e32 v24, v24, v38, %s\n"
        "  v_cmp_ne_u32_e32  %s, 0, v50\n"
        "  v_cndmask_b32_e32 v24, v12, v24, %s\n"
        "  v_sub_f32_e32 v25, v12, v24\n"
        "  v_mul_f32_e32 v25, 0x3fb8aa3b, v25\n"
        "  v_exp_f32_e32 v25, v25\n"
        "%s"
        "  v_sub_f32_e32 v26, v38, v24\n"
        "  v_mul_f32_e32 v26, 0x3fb8aa3b, v26\n"
        "  v_exp_f32_e32 v26, v26\n"
        "%s"
        "  v_mul_f32_e32 v14, v14, v25\n"
        "  v_fma_f32     v14, v40, v26, v14\n"
        "  v_cmp_gt_f32_e32  %s, v38, v12\n"
        "  v_cndmask_b32_e32 v46, 0, v47, %s\n"
        "  v_cmp_eq_f32_e32  %s, v38, v12\n"
        "  v_cndmask_b32_e32 v49, 0, v47, %s\n"
        "  v_cmp_lt_i32_e32  %s, v39, v13\n"
        "  v_cndmask_b32_e32 v51, 0, v47, %s\n"
        "  v_and_b32_e32     v49, v49, v51\n"
        "  v_or_b32_e32      v46, v46, v49\n"
        "  v_or_b32_e32      v46, v46, v48\n"
        "  v_and_b32_e32     v46, v46, v50\n"
        "  v_cmp_ne_u32_e32  %s, 0, v46\n"
        "  v_cndmask_b32_e32 v13, v13, v39, %s\n"
        "  v_mov_b32_e32 v12, v24\n"
        "  %s %s\n"
        "%s"
        "  s_add_u32 s34, s34, 32\n"
        "  s_branch .Ldmr_%s_g_loop\n"
        ".Ldmr_%s_g_done:\n\n"
        "  ; Store 32 lanes to LDS [0x000, 0x080, 0x100]\n"
        "  v_mov_b32_e32 v30, v1\n"
        "  %s v31, 0x080, v1\n"
        "  %s v32, 0x100, v1\n"
        "  %s v30, v12\n"
        "  %s v31, v13\n"
        "  %s v32, v14\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_barrier\n\n",
        g_ld32, va_sdst, pfx,
        pfx, pfx,
        v_add, vcc_nm, va_sdst,
        save_ex, ex_reg_a, vcc_nm, ex_wait,
        v_add, v_add,
        g_ld32, g_ld32, g_ld32,
        vcc_nm, vcc_nm,
        vcc_nm, vcc_nm, vcc_nm,
        vcc_nm, vcc_nm,
        is_gfx9 ? "  s_nop 0\n" : "",
        is_gfx9 ? "  s_nop 0\n" : "",
        vcc_nm, vcc_nm,
        vcc_nm, vcc_nm,
        vcc_nm, vcc_nm,
        vcc_nm, vcc_nm,
        rest_ex, ex_reg_a, ex_wait,
        pfx, pfx,
        v_add, v_add,
        ds_st, ds_st, ds_st);
    out += buf;

    // 5-step LDS butterfly reduction across 32 lanes
    const int rstrides[5] = { 16, 8, 4, 2, 1 };
    for (int k = 0; k < 5; ++k) {
        const int st = rstrides[k];
        std::snprintf(buf, sizeof(buf),
            "  %s v33, %d, v0\n"
            "  v_and_b32_e32 v33, 31, v33\n"
            "  v_lshlrev_b32_e32 v34, 2, v33\n"
            "  v_mov_b32_e32 v35, v34\n"
            "  %s v36, 0x080, v34\n"
            "  %s v37, 0x100, v34\n"
            "  %s v38, v35\n"
            "  %s v39, v36\n"
            "  %s v40, v37\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_barrier\n"
            "  v_cmp_gt_u32_e32 %s, %d, v0\n"
            "%s"
            "  %s %s, %s\n"
            "%s"
            "  v_cmp_ne_i32_e32  %s, -1, v39\n"
            "  v_cndmask_b32_e32 v50, 0, v47, %s\n"
            "  v_cmp_eq_i32_e32  %s, -1, v13\n"
            "  v_cndmask_b32_e32 v48, 0, v47, %s\n"
            "  v_max_f32_e32     v24, v12, v38\n"
            "  v_cndmask_b32_e32 v24, v24, v38, %s\n"
            "  v_cmp_ne_u32_e32  %s, 0, v50\n"
            "  v_cndmask_b32_e32 v24, v12, v24, %s\n"
            "  v_sub_f32_e32 v25, v12, v24\n"
            "  v_mul_f32_e32 v25, 0x3fb8aa3b, v25\n"
            "  v_exp_f32_e32 v25, v25\n"
            "%s"
            "  v_sub_f32_e32 v26, v38, v24\n"
            "  v_mul_f32_e32 v26, 0x3fb8aa3b, v26\n"
            "  v_exp_f32_e32 v26, v26\n"
            "%s"
            "  v_mul_f32_e32 v14, v14, v25\n"
            "  v_fma_f32     v14, v40, v26, v14\n"
            "  v_cmp_gt_f32_e32  %s, v38, v12\n"
            "  v_cndmask_b32_e32 v46, 0, v47, %s\n"
            "  v_cmp_eq_f32_e32  %s, v38, v12\n"
            "  v_cndmask_b32_e32 v49, 0, v47, %s\n"
            "  v_cmp_lt_i32_e32  %s, v39, v13\n"
            "  v_cndmask_b32_e32 v51, 0, v47, %s\n"
            "  v_and_b32_e32     v49, v49, v51\n"
            "  v_or_b32_e32      v46, v46, v49\n"
            "  v_or_b32_e32      v46, v46, v48\n"
            "  v_and_b32_e32     v46, v46, v50\n"
            "  v_cmp_ne_u32_e32  %s, 0, v46\n"
            "  v_cndmask_b32_e32 v13, v13, v39, %s\n"
            "  v_mov_b32_e32 v12, v24\n"
            "  %s v30, v12\n"
            "  %s v31, v13\n"
            "  %s v32, v14\n"
            "  %s %s\n"
            "%s"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_barrier\n",
            v_add, st,
            v_add, v_add,
            ds_ld, ds_ld, ds_ld,
            vcc_nm, st, va_sdst,
            save_ex, ex_reg_b, vcc_nm, ex_wait,
            vcc_nm, vcc_nm,
            vcc_nm, vcc_nm, vcc_nm,
            vcc_nm, vcc_nm,
            is_gfx9 ? "  s_nop 0\n" : "",
            is_gfx9 ? "  s_nop 0\n" : "",
            vcc_nm, vcc_nm,
            vcc_nm, vcc_nm,
            vcc_nm, vcc_nm,
            vcc_nm, vcc_nm,
            ds_st, ds_st, ds_st,
            rest_ex, ex_reg_b, ex_wait);
        out += buf;
    }

    // Lane 0 computes max_prob = rcp(v14), checks p_min early-stop, writes outputs & updates ctrl
    std::snprintf(buf, sizeof(buf),
        "\n  v_cmp_eq_u32_e32 %s, 0, v0\n"
        "%s"
        "  %s %s, %s\n"
        "%s"
        "  v_rcp_f32_e32 v41, v14\n"
        "%s"
        "  v_cmp_lt_f32_e32 %s, 0, v14\n"
        "  v_cndmask_b32_e32 v41, 0, v41, %s\n"
        "  v_mov_b32_e32 v42, s17             ; p_min\n"
        "  v_mov_b32_e32 v46, 1\n"
        "  v_cmp_lt_f32_e32 %s, v41, v42\n"
        "  v_cndmask_b32_e32 v43, 0, v46, %s\n"
        "  v_cmp_lt_f32_e32 %s, 0, v42\n"
        "  v_cndmask_b32_e32 v43, 0, v43, %s\n"
        "  v_cmp_eq_i32_e32 %s, -1, v13\n"
        "  v_cndmask_b32_e32 v43, v43, v46, %s\n"
        "  v_mov_b32_e32 v5, s23              ; ctrl[blk*2 + 1] = stop_flag\n"
        "  %s v5, v43, s[6:7]\n"
        "  v_cmp_eq_u32_e32 %s, 0, v43\n"
        "%s"
        "  %s %s, %s\n"
        "%s"
        "  s_mul_i32  s38, s2, s14            ; blk * n_steps\n"
        "  s_add_u32  s38, s38, s15           ; blk * n_steps + step_idx\n"
        "  s_lshl_b32 s38, s38, 2             ; * 4\n"
        "  v_mov_b32_e32 v44, s38\n"
        "  %s v44, v13, s[8:9]                ; out_tokens[blk, step]\n"
        "  %s v44, v41, s[10:11]              ; out_probs[blk, step]\n"
        "  v_mov_b32_e32 v4, s22              ; ctrl[blk*2 + 0] = next prev_tok\n"
        "  %s v4, v13, s[6:7]\n"
        "  s_add_u32  s39, s15, 1             ; step_idx + 1\n"
        "  s_lshl_b32 s42, s2, 2              ; blk * 4\n"
        "  v_mov_b32_e32 v45, s39\n"
        "  v_mov_b32_e32 v2, s42\n"
        "  %s v2, v45, s[12:13]               ; out_n_steps[blk] = step_idx + 1\n"
        "  %s %s\n"
        "%s"
        "  %s %s\n"
        "%s"
        ".Ldmr_%s_done:\n"
        "%s"
        "  s_endpgm\n"
        ".end_kernel\n\n",
        vcc_nm, va_sdst,
        save_ex, ex_reg_b, vcc_nm, ex_wait,
        is_gfx9 ? "  s_nop 0\n" : "",
        vcc_nm, vcc_nm,
        vcc_nm, vcc_nm,
        vcc_nm, vcc_nm,
        vcc_nm, vcc_nm,
        g_st32,
        vcc_nm, va_sdst,
        save_ex, ex_reg_c, vcc_nm, ex_wait,
        g_st32, g_st32, g_st32, g_st32,
        rest_ex, ex_reg_c, ex_wait,
        rest_ex, ex_reg_b, ex_wait,
        pfx,
        is_gfx9 ? "  s_waitcnt vmcnt(0)\n" : "  s_waitcnt_vscnt null, 0\n");
    out += buf;
}

} // namespace detail_dspark_mega

inline void append_dspark_mega_kernels_gfx11(std::string & out) {
    detail_dspark_mega::emit_dspark_mega_walk_kernel(out, false);
    detail_dspark_mega::emit_dspark_mega_step_partial_kernel(out, false);
    detail_dspark_mega::emit_dspark_mega_step_reduce_kernel(out, false);
}

inline void append_dspark_mega_kernels_gfx9(std::string & out) {
    detail_dspark_mega::emit_dspark_mega_walk_kernel(out, true);
    detail_dspark_mega::emit_dspark_mega_step_partial_kernel(out, true);
    detail_dspark_mega::emit_dspark_mega_step_reduce_kernel(out, true);
}

} // namespace ggml_kiln
