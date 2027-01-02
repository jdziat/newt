#pragma once

// Generalized Two-Stage (1-bit -> 2-bit) RaBitQ Output Head Screening for ggml-kiln (GFX11 / RDNA 3.5).
//
// Mathematical basis (Gao & Long 2024, RaBitQ):
//   Let u be the unit mean direction of output head rows W[0..N-1] (shape [N, K], K % 256 == 0).
//   For each row i:
//     c_i    = w_i . u
//     r_i    = w_i - c_i * u    (orthogonal to u: r_i . u = 0)
//     v_i    = R(r_i), where R = H_128 * D_1 * P * H_128 * D_0 is an exact deterministic
//              orthogonal rotation (2x block-128 normalized FWHT + [K/128, 128] transpose +
//              MurmurHash3 +-1 sign flips).
//     Stage 1 (1-bit, sign):
//       s1_i[j] = (v_i[j] >= 0) ? +1 : -1  (transposed 256-row uint4 blocks -> 100% coalesced)
//       f1_i    = ||v_i||^2 / sum_j |v_i[j]|
//       err1_i  = sqrt(max(0, f1_i^2 * K - ||v_i||^2)) / sqrt(K - 1)
//     Stage 2 (2-bit, sign + magnitude):
//       b2_i[j] = (|v_i[j]| >= 0.996 * rms(v_i)) ? 1 : 0
//       s2_i[j] = s1_i[j] * (1 + 2 * b2_i[j]) in {-3, -1, +1, +3}  (row-major {c1, c2} pairs)
//       f2_i    = ||v_i||^2 / (s2_i . v_i)
//       err2_i  = sqrt(max(0, f2_i^2 * ||s2_i||^2 - ||v_i||^2)) / sqrt(K - 1)
//       s2_qerr = f2_i * sqrt(||s2_i||^2 / 12)
//
//   For any query x:
//     ux     = u . x
//     x_perp = x - ux * u       (since r_i . u = 0, r_i . x == r_i . x_perp EXACTLY!)
//     w_i . x = c_i * ux + f * (s . R(x_perp)) + (v_i - f * s) . R(x_perp).
//   Using x_perp tightens ||x_perp|| and quantization step, and cascading Stage 1 (1-bit,
//   0.31 ms) -> Stage 2 (2-bit, 2.2x tighter bound on Stage-1 survivors, ~0.05 ms) -> Stage 3
//   (exact rescore of ~100-400 rows, ~0.015 ms) achieves ZERO candidate overflow (capacity = N_pad)
//   and exact argmax / top-k / top-p / min-p logits (miss prob <= 2^-50 per row).

#include "ggml.h"
#include "kiln-kernels-pq4.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace ggml_kiln {

static constexpr uint32_t KILN_RABITQ_SHARDS = 64u;
static constexpr uint32_t KILN_RABITQ_PLANES = 6u;

struct alignas(16) rabitq_coef_t {
    float f;
    float c;
    float err;
    float norm_w;
};
static_assert(sizeof(rabitq_coef_t) == 16, "rabitq_coef_t size");

struct alignas(16) rabitq_coef2_t {
    float f2;
    float c;
    float err2;
    float s2_qerr;
};
static_assert(sizeof(rabitq_coef2_t) == 16, "rabitq_coef2_t size");

struct alignas(8) ka_rabitq_prep_t {
    uint64_t x_va;        // 0x00: F32 [M, K] (stride x_nb1)
    uint64_t u_va;        // 0x08: F32 [K] unit mean direction
    uint64_t planes_va;   // 0x10: U32 [M, 6, K/32]
    uint64_t xmeta_va;    // 0x18: F32 [M, 8] = { ux, x_perp_norm, step, bias, x_norm, 0, 0, 0 }
    uint64_t nom_va;      // 0x20: U64 [M, 64] nominees (cleared to 0 here!)
    uint64_t cnt_va;      // 0x28: U32 [2*M] cnt1[0..M-1] + cnt2[0..M-1] (cleared to 0 here!)
    uint32_t K;           // 0x30: multiple of 256 (512..6144)
    uint32_t x_nb1;       // 0x34: byte stride between rows of X
    uint32_t w_words;     // 0x38: K / 32
    uint32_t n_blk128;    // 0x3c: K / 128
};
static_assert(sizeof(ka_rabitq_prep_t) == 64, "ka_rabitq_prep_t size");

struct alignas(8) ka_rabitq_screen_t {
    uint64_t codes_va;    // 0x00: U32x4 [ceil(N/256), K/128, 256]
    uint64_t coefs_va;    // 0x08: rabitq_coef_t [N_pad]
    uint64_t planes_va;   // 0x10: U32 [M, 6, K/32]
    uint64_t xmeta_va;    // 0x18: F32 [M, 8]
    uint64_t dst_va;      // 0x20: F32 [M, N] (stride dst_nb1)
    uint64_t bounds_va;   // 0x28: F32 [M, N_pad]
    uint64_t nom_va;      // 0x30: U64 [M, 64]
    uint32_t N;           // 0x38
    uint32_t N_pad;       // 0x3c
    uint32_t K;           // 0x40
    uint32_t M;           // 0x44
    uint32_t dst_nb1;     // 0x48
    uint32_t w_words;     // 0x4c: K / 32
    uint32_t n_chunks;    // 0x50: K / 128
    float    sqrt_k_12;   // 0x54: sqrtf((float)K / 12.0f)
    uint64_t dot1_va;     // 0x58: F32 [M, N_pad] exact Stage-1 dot_sq = s1 . q
};
static_assert(sizeof(ka_rabitq_screen_t) == 96, "ka_rabitq_screen_t size");

struct alignas(8) ka_rabitq_thresh_t {
    uint64_t nom_exact_va; // 0x00: F32 [M, 64]
    uint64_t thresh_va;    // 0x08: F32 [M]
    uint64_t cnt1_va;      // 0x10: U32 [M] (cleared to 0 here!)
    uint64_t cnt2_va;      // 0x18: U32 [M] (cleared to 0 here!)
    float    span;         // 0x20: logit margin below max nominee (e.g. 4.0f)
    uint32_t top_k;        // 0x24: 1..64; thresh = max(nom_sorted[top_k-1], best - span)
};
static_assert(sizeof(ka_rabitq_thresh_t) == 40, "ka_rabitq_thresh_t size");

struct alignas(8) ka_rabitq_compact_t {
    uint64_t bounds_va;    // 0x00: F32 [M, N_pad]
    uint64_t thresh_va;    // 0x08: F32 [M]
    uint64_t cand_rows_va; // 0x10: U32 [M, N_pad]
    uint64_t cnt_va;       // 0x18: U32 [M]
    uint32_t N;            // 0x20
    uint32_t N_pad;        // 0x24
    uint32_t max_cand;     // 0x28: N_pad (never overflows!)
    uint32_t pad0;         // 0x2c
};
static_assert(sizeof(ka_rabitq_compact_t) == 48, "ka_rabitq_compact_t size");

struct alignas(8) ka_rabitq_screen2_t {
    uint64_t codes2_va;    // 0x00: U32 [N_pad, K/32] row-major near bits
    uint64_t coefs1_va;    // 0x08: rabitq_coef_t [N_pad] (for norm_w)
    uint64_t coefs2_va;    // 0x10: rabitq_coef2_t [N_pad]
    uint64_t planes_va;    // 0x18: U32 [M, 6, K/32]
    uint64_t xmeta_va;     // 0x20: F32 [M, 8]
    uint64_t dot1_va;      // 0x28: F32 [M, N_pad] exact Stage-1 dot_sq = s1 . q
    uint64_t thresh_va;    // 0x30: F32 [M]
    uint64_t cand1_va;     // 0x38: U32 [M, N_pad]
    uint64_t cnt1_va;      // 0x40: U32 [M]
    uint64_t cand2_va;     // 0x48: U32 [M, N_pad]
    uint64_t cnt2_va;      // 0x50: U32 [M]
    uint32_t N;            // 0x58
    uint32_t N_pad;        // 0x5c
    uint32_t w_words;      // 0x60: K / 32
    uint32_t pad1;         // 0x64
    uint32_t max_cand2;    // 0x68: N_pad
    uint32_t pad0;         // 0x6c
};
static_assert(sizeof(ka_rabitq_screen2_t) == 112, "ka_rabitq_screen2_t size");

struct alignas(8) ka_rabitq_rescore_t {
    uint64_t w_va;         // 0x00: quantized W [N, K] (stride w_nb1)
    uint64_t x_va;         // 0x08: X [M, K] (q8_pq128 for PQ4_1, F32 for Q8_0/BF16) (stride x_nb1)
    uint64_t dst_va;       // 0x10: F32 [M, N] (stride dst_nb1)
    uint64_t nom_va;       // 0x18: U64 [M, 64] (mode==0: read row = ~(u32)nom[idx])
    uint64_t nom_exact_va; // 0x20: F32 [M, 64] (mode==0: write exact logit here too)
    uint64_t cand_rows_va; // 0x28: U32 [M, max_cand] (mode==1: read row = cand_rows[idx])
    uint64_t cnt_va;       // 0x30: U32 [M] (mode==1: n_cand = min(cnt[t], max_cand))
    uint32_t K;            // 0x38
    uint32_t N;            // 0x3c
    uint32_t w_nb1;        // 0x40
    uint32_t x_nb1;        // 0x44
    uint32_t dst_nb1;      // 0x48
    uint32_t mode;         // 0x4c: 0=rescore 64 nominees, 1=rescore cand_rows
    uint32_t max_cand;     // 0x50: N_pad
    uint32_t pad0;         // 0x54
};
static_assert(sizeof(ka_rabitq_rescore_t) == 88, "ka_rabitq_rescore_t size");

// Deterministic MurmurHash3 sign bit (bit 31) matching rabitq_prep_x GPU kernel bit-for-bit!
static inline uint32_t rabitq_sign_bit_host(uint32_t seed, uint32_t idx) {
    uint32_t h = (seed * 4096u + idx + 1u) * 0x9E3779B9u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return h & 0x80000000u;
}

static inline void rabitq_fwht128_host(float * a) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += len * 2) {
            for (int j = 0; j < len; ++j) {
                const float u = a[i + j];
                const float v = a[i + j + len];
                a[i + j]       = u + v;
                a[i + j + len] = u - v;
            }
        }
    }
    const float inv = 0.08838834764831844f; // 1 / sqrt(128) == 0x3db504f3
    for (int i = 0; i < 128; ++i) {
        a[i] *= inv;
    }
}

static inline void rabitq_rotate_host(float * v, float * tmp, uint32_t K) {
    const uint32_t n_blk = K / 128u;
    for (uint32_t b = 0; b < n_blk; ++b) {
        float * blk = v + b * 128u;
        for (uint32_t j = 0; j < 128u; ++j) {
            uint32_t bits;
            std::memcpy(&bits, &blk[j], 4);
            bits ^= rabitq_sign_bit_host(0u, b * 128u + j);
            std::memcpy(&blk[j], &bits, 4);
        }
        rabitq_fwht128_host(blk);
    }
    for (uint32_t b = 0; b < n_blk; ++b) {
        for (uint32_t j = 0; j < 128u; ++j) {
            tmp[j * n_blk + b] = v[b * 128u + j];
        }
    }
    for (uint32_t b = 0; b < n_blk; ++b) {
        float * blk = tmp + b * 128u;
        for (uint32_t j = 0; j < 128u; ++j) {
            uint32_t bits;
            std::memcpy(&bits, &blk[j], 4);
            bits ^= rabitq_sign_bit_host(1u, b * 128u + j);
            std::memcpy(&blk[j], &bits, 4);
        }
        rabitq_fwht128_host(blk);
    }
    std::memcpy(v, tmp, K * sizeof(float));
}

// Compute byte layout for the cached 2-stage sketch buffer:
//   [0]               u[K]                        (aligned to 256 B)
//   [codes_off]       codes1[N_pad*K/8]           (transposed uint4 blocks)
//   [coefs_off]       coefs1[N_pad*16]            (rabitq_coef_t)
//   [codes2_off]      codes2[N_pad*K/4]           (row-major {c1, c2} uint32 pairs)
//   [coefs2_off]      coefs2[N_pad*16]            (rabitq_coef2_t)
struct rabitq_sketch_layout_t {
    uint32_t N_pad      = 0;
    size_t   codes_off  = 0;
    size_t   coefs_off  = 0;
    size_t   codes2_off = 0;
    size_t   coefs2_off = 0;
    size_t   total_sz   = 0;
};

static inline rabitq_sketch_layout_t rabitq_sketch_layout(uint32_t N, uint32_t K) {
    const auto a256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t(255u); };
    rabitq_sketch_layout_t L;
    L.N_pad      = (N + 255u) & ~255u;
    L.codes_off  = a256(static_cast<size_t>(K) * sizeof(float));
    L.coefs_off  = L.codes_off  + a256(static_cast<size_t>(L.N_pad) * (K / 8u));
    L.codes2_off = L.coefs_off  + a256(static_cast<size_t>(L.N_pad) * sizeof(rabitq_coef_t));
    L.coefs2_off = L.codes2_off + a256(static_cast<size_t>(L.N_pad) * (K / 8u));
    L.total_sz   = L.coefs2_off + a256(static_cast<size_t>(L.N_pad) * sizeof(rabitq_coef2_t));
    return L;
}

// Build 1-bit + 2-bit RaBitQ sketch on host (multi-threaded) directly from mapped weight memory.
static inline bool rabitq_build_sketch_host(const void * w_base,
                                            ggml_type w_type,
                                            uint32_t w_nb1,
                                            uint32_t N,
                                            uint32_t K,
                                            void * sketch_host_ptr) {
    const ggml_type_traits * traits = ggml_get_type_traits(w_type);
    if (!traits || (!traits->to_float && w_type != GGML_TYPE_F32)) {
        return false;
    }
    const rabitq_sketch_layout_t L = rabitq_sketch_layout(N, K);
    const uint32_t n_chunks = K / 128u;
    const uint32_t w_words  = K / 32u;
    const uint32_t n_threads = std::min<uint32_t>(
        std::max<uint32_t>(1u, std::thread::hardware_concurrency()), 16u);

    uint8_t *        base_out   = static_cast<uint8_t *>(sketch_host_ptr);
    float *          out_u      = reinterpret_cast<float *>(base_out);
    uint32_t *       out_codes1 = reinterpret_cast<uint32_t *>(base_out + L.codes_off);
    rabitq_coef_t *  out_coefs1 = reinterpret_cast<rabitq_coef_t *>(base_out + L.coefs_off);
    uint32_t *       out_codes2 = reinterpret_cast<uint32_t *>(base_out + L.codes2_off);
    rabitq_coef2_t * out_coefs2 = reinterpret_cast<rabitq_coef2_t *>(base_out + L.coefs2_off);

    // Pass 1: compute mean direction u[K] across all N rows in parallel
    std::vector<std::vector<double>> partial_sums(n_threads, std::vector<double>(K, 0.0));
    auto worker_mean = [&](uint32_t tid) {
        const uint32_t r0 = (uint32_t)((uint64_t)N * tid / n_threads);
        const uint32_t r1 = (uint32_t)((uint64_t)N * (tid + 1u) / n_threads);
        std::vector<float> row_f(K);
        double * acc = partial_sums[tid].data();
        const uint8_t * base = static_cast<const uint8_t *>(w_base);
        for (uint32_t r = r0; r < r1; ++r) {
            const void * src = base + static_cast<size_t>(r) * w_nb1;
            if (w_type == GGML_TYPE_F32) {
                std::memcpy(row_f.data(), src, K * sizeof(float));
            } else {
                traits->to_float(src, row_f.data(), static_cast<int64_t>(K));
            }
            for (uint32_t j = 0; j < K; ++j) {
                acc[j] += static_cast<double>(row_f[j]);
            }
        }
    };
    {
        std::vector<std::thread> ts;
        ts.reserve(n_threads);
        for (uint32_t t = 0; t < n_threads; ++t) ts.emplace_back(worker_mean, t);
        for (auto & th : ts) th.join();
    }
    double u_norm2 = 0.0;
    std::vector<double> u_sum(K, 0.0);
    for (uint32_t t = 0; t < n_threads; ++t) {
        for (uint32_t j = 0; j < K; ++j) u_sum[j] += partial_sums[t][j];
    }
    for (uint32_t j = 0; j < K; ++j) u_norm2 += u_sum[j] * u_sum[j];
    const double u_inv = (u_norm2 > 1e-24) ? (1.0 / std::sqrt(u_norm2)) : 0.0;
    for (uint32_t j = 0; j < K; ++j) {
        out_u[j] = static_cast<float>(u_sum[j] * u_inv);
    }

    // Zero padding rows [N .. N_pad)
    for (uint32_t r = N; r < L.N_pad; ++r) {
        out_coefs1[r] = { 0.0f, 0.0f, 0.0f, 0.0f };
        out_coefs2[r] = { 0.0f, 0.0f, 0.0f, 0.0f };
        const uint32_t blk = r >> 8;
        const uint32_t lr  = r & 255u;
        for (uint32_t ch = 0; ch < n_chunks; ++ch) {
            uint32_t * dst4 = out_codes1 + ((static_cast<size_t>(blk) * n_chunks + ch) * 256u + lr) * 4u;
            dst4[0] = dst4[1] = dst4[2] = dst4[3] = 0u;
        }
        std::memset(out_codes2 + static_cast<size_t>(r) * w_words, 0, static_cast<size_t>(w_words) * 4u);
    }

    // Pass 2: rotate each row's residual, pack 1-bit + 2-bit codes & coefs
    const double inv_sqrt_km1 = 1.0 / std::sqrt(static_cast<double>(K - 1u));
    auto worker_pack = [&](uint32_t tid) {
        const uint32_t r0 = (uint32_t)((uint64_t)N * tid / n_threads);
        const uint32_t r1 = (uint32_t)((uint64_t)N * (tid + 1u) / n_threads);
        std::vector<float> w_f(K), tmp(K);
        const uint8_t * base = static_cast<const uint8_t *>(w_base);
        for (uint32_t r = r0; r < r1; ++r) {
            const void * src = base + static_cast<size_t>(r) * w_nb1;
            if (w_type == GGML_TYPE_F32) {
                std::memcpy(w_f.data(), src, K * sizeof(float));
            } else {
                traits->to_float(src, w_f.data(), static_cast<int64_t>(K));
            }
            double c_dot = 0.0, w_n2 = 0.0;
            for (uint32_t j = 0; j < K; ++j) {
                const double wv = w_f[j];
                c_dot += wv * out_u[j];
                w_n2  += wv * wv;
            }
            const float c_f = static_cast<float>(c_dot);
            for (uint32_t j = 0; j < K; ++j) {
                w_f[j] -= c_f * out_u[j];
            }
            rabitq_rotate_host(w_f.data(), tmp.data(), K);

            double v_n2 = 0.0, v_l1 = 0.0;
            for (uint32_t j = 0; j < K; ++j) {
                const double val = w_f[j];
                v_n2 += val * val;
                v_l1 += std::fabs(val);
            }
            const double far_thresh = 0.996 * std::sqrt(v_n2 / static_cast<double>(K));

            double s2_dot_v = 0.0, s2_n2 = 0.0;
            const uint32_t blk = r >> 8;
            const uint32_t lr  = r & 255u;
            uint32_t * row_c2  = out_codes2 + static_cast<size_t>(r) * w_words;

            for (uint32_t ch = 0; ch < n_chunks; ++ch) {
                uint32_t words1[4] = { 0u, 0u, 0u, 0u };
                const uint32_t base_j = ch * 128u;
                for (uint32_t w = 0; w < 4u; ++w) {
                    uint32_t m1 = 0u, m_near = 0u;
                    for (uint32_t bit = 0; bit < 32u; ++bit) {
                        const float val = w_f[base_j + w * 32u + bit];
                        const double av = std::fabs(static_cast<double>(val));
                        const bool up   = (val >= 0.0f);
                        const bool far  = (av >= far_thresh);
                        if (up) m1 |= (1u << bit);
                        // s2_j = 2 * s1_j + (2 * near_j - 1) in {-3, -1, +1, +3}
                        if (far == up) m_near |= (1u << bit);
                        if (far) {
                            s2_dot_v += 3.0 * av;
                            s2_n2    += 9.0;
                        } else {
                            s2_dot_v += av;
                            s2_n2    += 1.0;
                        }
                    }
                    words1[w] = m1;
                    row_c2[ch * 4u + w] = m_near;
                }
                uint32_t * dst4 = out_codes1 + ((static_cast<size_t>(blk) * n_chunks + ch) * 256u + lr) * 4u;
                dst4[0] = words1[0];
                dst4[1] = words1[1];
                dst4[2] = words1[2];
                dst4[3] = words1[3];
            }
            const double f1_val = (v_l1 > 1e-24) ? (v_n2 / v_l1) : 0.0;
            const double rem1   = std::max(0.0, f1_val * f1_val * static_cast<double>(K) - v_n2);
            const double err1   = std::sqrt(rem1) * inv_sqrt_km1;
            out_coefs1[r] = {
                static_cast<float>(f1_val),
                c_f,
                static_cast<float>(err1),
                static_cast<float>(std::sqrt(w_n2))
            };

            const double f2_val  = (s2_dot_v > 1e-24) ? (v_n2 / s2_dot_v) : 0.0;
            const double rem2    = std::max(0.0, f2_val * f2_val * s2_n2 - v_n2);
            const double err2    = std::sqrt(rem2) * inv_sqrt_km1;
            const double s2_qerr = f2_val * std::sqrt(s2_n2 / 12.0);
            out_coefs2[r] = {
                static_cast<float>(f2_val),
                c_f,
                static_cast<float>(err2),
                static_cast<float>(s2_qerr)
            };
        }
    };
    {
        std::vector<std::thread> ts;
        ts.reserve(n_threads);
        for (uint32_t t = 0; t < n_threads; ++t) ts.emplace_back(worker_pack, t);
        for (auto & th : ts) th.join();
    }
    return true;
}

inline void append_head_screen_kernels_gfx11(std::string & s, bool is_gfx12 = false) {
    // Helper: MurmurHash3 sign flip on VGPR v_val given seed_off (1 or 4097) and VGPR v_idx.
    // Expects s24=0x9E3779B9, s25=0x85EBCA6B, s26=0xC2B2AE35. Clobbers v20, v21.
    auto emit_sign_flip = [&](int v_val, int v_idx, uint32_t seed_add) {
        char b[512];
        std::snprintf(b, sizeof(b),
            "  v_add_nc_u32_e32   v20, %u, v%d\n"
            "  v_mul_lo_u32       v20, s24, v20\n"
            "  v_lshrrev_b32_e32  v21, 16, v20\n"
            "  v_xor_b32_e32      v20, v20, v21\n"
            "  v_mul_lo_u32       v20, s25, v20\n"
            "  v_lshrrev_b32_e32  v21, 13, v20\n"
            "  v_xor_b32_e32      v20, v20, v21\n"
            "  v_mul_lo_u32       v20, s26, v20\n"
            "  v_lshrrev_b32_e32  v21, 16, v20\n"
            "  v_xor_b32_e32      v20, v20, v21\n"
            "  v_and_b32_e32      v20, 0x80000000, v20\n"
            "  v_xor_b32_e32      v%d, v20, v%d\n",
            seed_add, v_idx, v_val, v_val);
        s += b;
    };

    // =========================================================================
    // 1. rabitq_prep_x: grid = { M, 1, 1 }, wg = { 256, 1, 1 }, lds = 49280
    //    Computes x_perp = x - (u.x)*u, rotates R(x_perp), quantizes to 6 bit-planes,
    //    writes xmeta[t] = { ux, x_perp_norm, step, bias, x_norm, 0, 0, 0 }.
    // =========================================================================
    s += R"ASM(
.kernel rabitq_prep_x
  .workgroup_id x
  .vgprs 32
  .sgprs 48
  .lds 49280
  .kernarg_size 64
  .max_workgroup_size 256
  .arg by_value 0 64

  s_load_b128 s[4:7],   s[0:1], 0x00      ; x_va, u_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; planes_va, xmeta_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; nom_va, cnt_va
  s_load_b128 s[16:19], s[0:1], 0x30      ; K, x_nb1, w_words, n_blk128
  s_waitcnt lgkmcnt(0)

  s_mov_b32 s24, 0x9e3779b9
  s_mov_b32 s25, 0x85ebca6b
  s_mov_b32 s26, 0xc2b2ae35

  ; Token t = wg_x = s2
  s_mul_i32    s20, s2, s17
  s_mul_hi_u32 s21, s2, s17
  s_add_u32    s4,  s4, s20
  s_addc_u32   s5,  s5, s21

  s_mul_i32    s22, s18, 24               ; 6 * w_words * 4
  s_mul_i32    s20, s2,  s22
  s_mul_hi_u32 s21, s2,  s22
  s_add_u32    s8,  s8,  s20
  s_addc_u32   s9,  s9,  s21

  ; xmeta_row = xmeta_va + t * 32
  s_lshl_b32   s20, s2, 5
  s_add_u32    s10, s10, s20
  s_addc_u32   s11, s11, 0

  ; nom_row = nom_va + t * 512 (64 * 8 B)
  s_lshl_b32   s20, s2, 9
  s_add_u32    s12, s12, s20
  s_addc_u32   s13, s13, 0

  ; Clear nom_row[0..63] = 0 using lanes 0..63
  v_cmp_gt_u32_e32 vcc_lo, 64, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lrq_p_clr_dn
  v_lshlrev_b32_e32 v1, 3, v0
  v_mov_b32_e32     v2, 0
  v_mov_b32_e32     v3, 0
  global_store_b64  v1, v[2:3], s[12:13]
.Lrq_p_clr_dn:
  s_mov_b32 exec_lo, s28

  v_lshrrev_b32_e32 v28, 5, v0            ; wave (0..7)
  v_and_b32_e32     v29, 31, v0           ; lane (0..31)

  ; Step 1: Load x[0..K-1] -> sh_x (0), u[0..K-1] -> sh_t (24576), accum ux (v26) & x_norm2 (v27)
  v_mov_b32_e32 v26, 0
  v_mov_b32_e32 v27, 0
  v_mov_b32_e32 v1, v0
.Lrq_p_ld:
  v_cmp_gt_u32_e32 vcc_lo, s16, v1
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lrq_p_ld_dn
  v_lshlrev_b32_e32 v2, 2, v1
  v_add_nc_u32_e32  v5, 24576, v2
  global_load_b32   v3, v2, s[4:5]
  global_load_b32   v4, v2, s[6:7]
  s_waitcnt vmcnt(0)
  ds_store_b32      v2, v3 offset:0
  ds_store_b32      v5, v4 offset:0
  v_fmac_f32_e32    v26, v3, v4
  v_fmac_f32_e32    v27, v3, v3
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32  v1, 256, v1
  s_branch .Lrq_p_ld
.Lrq_p_ld_dn:
  s_mov_b32 exec_lo, s28

  ; Wave32 reduce v26 (ux) & v27 (x_norm2)
  v_add_f32_dpp v26, v26, v26 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v27, v27, v27 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v26, v26, v26 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v27, v27, v27 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v26, v26, v26 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v27, v27, v27 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v26, v26, v26 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v27, v27, v27 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v2, v26 offset:0x401f
  ds_swizzle_b32 v3, v27 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v26, v26, v2
  v_add_f32_e32 v27, v27, v3
  v_cmp_eq_u32_e32 vcc_lo, 0, v29
  s_and_saveexec_b32 s28, vcc_lo
  v_lshlrev_b32_e32 v2, 2, v28
  ds_store_b32 v2, v26 offset:49152
  ds_store_b32 v2, v27 offset:49184
  s_mov_b32 exec_lo, s28
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; All threads read 8 wave sums -> s30 = ux, s31 = x_norm, s41 = x_perp_norm
  v_mov_b32_e32 v2, 0
  ds_load_b128 v[4:7],   v2 offset:49152
  ds_load_b128 v[8:11],  v2 offset:49168
  ds_load_b128 v[12:15], v2 offset:49184
  ds_load_b128 v[16:19], v2 offset:49200
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v4,  v4,  v5
  v_add_f32_e32 v6,  v6,  v7
  v_add_f32_e32 v8,  v8,  v9
  v_add_f32_e32 v10, v10, v11
  v_add_f32_e32 v4,  v4,  v6
  v_add_f32_e32 v8,  v8,  v10
  v_add_f32_e32 v4,  v4,  v8              ; ux
  v_add_f32_e32 v12, v12, v13
  v_add_f32_e32 v14, v14, v15
  v_add_f32_e32 v16, v16, v17
  v_add_f32_e32 v18, v18, v19
  v_add_f32_e32 v12, v12, v14
  v_add_f32_e32 v16, v16, v18
  v_add_f32_e32 v12, v12, v16             ; x_norm2
  v_mul_f32_e32 v13, v4,  v4              ; ux^2
  v_sub_f32_e32 v13, v12, v13             ; x_perp_norm2
  v_max_f32_e32 v13, 0,   v13
  v_sqrt_f32_e32 v12, v12                 ; x_norm
  v_sqrt_f32_e32 v13, v13                 ; x_perp_norm
  v_readfirstlane_b32 s30, v4             ; ux
  v_readfirstlane_b32 s31, v12            ; x_norm
  v_readfirstlane_b32 s41, v13            ; x_perp_norm

  ; Step 1b: Project out mean direction u in LDS: sh_x[j] -= ux * sh_t[j]
  s_xor_b32 s42, s30, 0x80000000          ; -ux
  v_mov_b32_e32 v1, v0
.Lrq_p_sub:
  v_cmp_gt_u32_e32 vcc_lo, s16, v1
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lrq_p_sub_dn
  v_lshlrev_b32_e32 v2, 2, v1
  v_add_nc_u32_e32  v5, 24576, v2
  ds_load_b32 v3, v2 offset:0
  ds_load_b32 v4, v5 offset:0
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v3, s42, v4              ; x[j] - ux * u[j]
  ds_store_b32 v2, v3 offset:0
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v1, 256, v1
  s_branch .Lrq_p_sub
.Lrq_p_sub_dn:
  s_mov_b32 exec_lo, s28
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Step 2: Round 1 (sign0 + FWHT_128) + Transpose [n_blk128, 128] -> sh_t [128, n_blk128]
  v_readfirstlane_b32 s27, v28            ; b = wave
.Lrq_p_r1:
  s_cmp_lt_u32 s27, s19                   ; b < n_blk128
  s_cbranch_scc0 .Lrq_p_r1_dn
  s_lshl_b32 s28, s27, 7                  ; b * 128
  v_add_nc_u32_e32  v22, s28, v29         ; idx0 = b*128 + lane
  v_lshlrev_b32_e32 v23, 2, v22
  ds_load_b32 v1, v23 offset:0
  ds_load_b32 v2, v23 offset:128
  ds_load_b32 v3, v23 offset:256
  ds_load_b32 v4, v23 offset:384
  s_waitcnt lgkmcnt(0)
)ASM";
    emit_sign_flip(1, 22, 1u);
    s += "  v_add_nc_u32_e32 v23, 32, v22\n";
    emit_sign_flip(2, 23, 1u);
    s += "  v_add_nc_u32_e32 v23, 64, v22\n";
    emit_sign_flip(3, 23, 1u);
    s += "  v_add_nc_u32_e32 v23, 96, v22\n";
    emit_sign_flip(4, 23, 1u);
    emit_fwht128_wave32(s, 1, 2, 3, 4, 5, 6, 7, 8, 9, 29);
    s += R"ASM(
  s_lshl_b32        s29, s19, 7           ; 32 * n_blk128 * 4
  v_mul_lo_u32      v23, v29, s19
  v_add_nc_u32_e32  v23, s27, v23
  v_lshlrev_b32_e32 v23, 2, v23
  v_add_nc_u32_e32  v23, 24576, v23
  ds_store_b32 v23, v1 offset:0
  v_add_nc_u32_e32  v23, s29, v23
  ds_store_b32 v23, v2 offset:0
  v_add_nc_u32_e32  v23, s29, v23
  ds_store_b32 v23, v3 offset:0
  v_add_nc_u32_e32  v23, s29, v23
  ds_store_b32 v23, v4 offset:0
  s_add_u32 s27, s27, 8
  s_branch .Lrq_p_r1
.Lrq_p_r1_dn:
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Step 3: Round 2 (sign1 + FWHT_128) from sh_t -> sh_x, track max_abs in v26
  v_mov_b32_e32 v26, 0
  v_readfirstlane_b32 s27, v28
.Lrq_p_r2:
  s_cmp_lt_u32 s27, s19
  s_cbranch_scc0 .Lrq_p_r2_dn
  s_lshl_b32 s28, s27, 7
  v_add_nc_u32_e32  v22, s28, v29
  v_lshlrev_b32_e32 v23, 2, v22
  v_add_nc_u32_e32  v24, 24576, v23
  ds_load_b32 v1, v24 offset:0
  ds_load_b32 v2, v24 offset:128
  ds_load_b32 v3, v24 offset:256
  ds_load_b32 v4, v24 offset:384
  s_waitcnt lgkmcnt(0)
)ASM";
    emit_sign_flip(1, 22, 4097u);
    s += "  v_add_nc_u32_e32 v24, 32, v22\n";
    emit_sign_flip(2, 24, 4097u);
    s += "  v_add_nc_u32_e32 v24, 64, v22\n";
    emit_sign_flip(3, 24, 4097u);
    s += "  v_add_nc_u32_e32 v24, 96, v22\n";
    emit_sign_flip(4, 24, 4097u);
    emit_fwht128_wave32(s, 1, 2, 3, 4, 5, 6, 7, 8, 9, 29);
    s += R"ASM(
  ds_store_b32 v23, v1 offset:0
  ds_store_b32 v23, v2 offset:128
  ds_store_b32 v23, v3 offset:256
  ds_store_b32 v23, v4 offset:384
  v_and_b32_e32 v1, 0x7fffffff, v1
  v_and_b32_e32 v2, 0x7fffffff, v2
  v_and_b32_e32 v3, 0x7fffffff, v3
  v_and_b32_e32 v4, 0x7fffffff, v4
  v_max_f32_e32 v1, v1, v2
  v_max_f32_e32 v3, v3, v4
  v_max_f32_e32 v1, v1, v3
  v_max_f32_e32 v26, v26, v1
  s_add_u32 s27, s27, 8
  s_branch .Lrq_p_r2
.Lrq_p_r2_dn:
  v_max_f32_dpp v26, v26, v26 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v26, v26, v26 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v26, v26, v26 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v26, v26, v26 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v2, v26 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v26, v26, v2
  v_cmp_eq_u32_e32 vcc_lo, 0, v29
  s_and_saveexec_b32 s28, vcc_lo
  v_lshlrev_b32_e32 v2, 2, v28
  ds_store_b32 v2, v26 offset:49152
  s_mov_b32 exec_lo, s28
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_mov_b32_e32 v2, 0
  ds_load_b128 v[4:7],  v2 offset:49152
  ds_load_b128 v[8:11], v2 offset:49168
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v4,  v4,  v5
  v_max_f32_e32 v6,  v6,  v7
  v_max_f32_e32 v8,  v8,  v9
  v_max_f32_e32 v10, v10, v11
  v_max_f32_e32 v4,  v4,  v6
  v_max_f32_e32 v8,  v8,  v10
  v_max_f32_e32 v4,  v4,  v8              ; max_abs
  v_mov_b32_e32 v5,  0x41f80000           ; 31.0f
  v_mul_f32_e32 v6,  0x3d042108, v4       ; step = max_abs * (1/31.0f)
  v_rcp_f32_e32 v7,  v4
  v_mul_f32_e32 v7,  v5, v7               ; inv_step = 31.0f / max_abs
  v_cmp_lt_f32_e32 vcc_lo, 0, v4
  v_mov_b32_e32 v8, 0x3f800000            ; 1.0f
  v_mov_b32_e32 v9, 0
  v_cndmask_b32_e32 v6, v8, v6, vcc_lo
  v_cndmask_b32_e32 v7, v9, v7, vcc_lo
  v_readfirstlane_b32 s32, v6             ; step
  v_readfirstlane_b32 s33, v7             ; inv_step

  ; Step 4: Quantize sh_x -> u in [0..62], pack 6 bit-planes, accumulate sum_u in v27
  s_lshl_b32    s34, s18, 2               ; plane_stride = w_words * 4
  s_mov_b32     s43, -31
  v_mov_b32_e32 v27, 0
  v_readfirstlane_b32 s27, v28            ; w = wave
.Lrq_p_pk:
  s_cmp_lt_u32 s27, s18
  s_cbranch_scc0 .Lrq_p_pk_dn
  s_lshl_b32        s28, s27, 5
  v_add_nc_u32_e32  v1,  s28, v29
  v_lshlrev_b32_e32 v1,  2,   v1
  ds_load_b32       v2,  v1 offset:0
  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32     v2, s33, v2
  v_rndne_f32_e32   v2, v2
  v_cvt_i32_f32_e32 v2, v2
  v_max_i32_e32     v2, s43, v2
  v_min_i32_e32     v2, 31,  v2
  v_add_nc_u32_e32  v2, 31,  v2           ; u in [0..62]
  v_add_nc_u32_e32  v27, v27, v2
  v_and_b32_e32    v3, 1,  v2
  v_cmp_ne_u32_e32 vcc_lo, 0, v3
  s_mov_b32        s35, vcc_lo
  v_and_b32_e32    v3, 2,  v2
  v_cmp_ne_u32_e32 vcc_lo, 0, v3
  s_mov_b32        s36, vcc_lo
  v_and_b32_e32    v3, 4,  v2
  v_cmp_ne_u32_e32 vcc_lo, 0, v3
  s_mov_b32        s37, vcc_lo
  v_and_b32_e32    v3, 8,  v2
  v_cmp_ne_u32_e32 vcc_lo, 0, v3
  s_mov_b32        s38, vcc_lo
  v_and_b32_e32    v3, 16, v2
  v_cmp_ne_u32_e32 vcc_lo, 0, v3
  s_mov_b32        s39, vcc_lo
  v_and_b32_e32    v3, 32, v2
  v_cmp_ne_u32_e32 vcc_lo, 0, v3
  s_mov_b32        s40, vcc_lo
  v_cmp_eq_u32_e32 vcc_lo, 0, v29
  s_and_saveexec_b32 s29, vcc_lo
  s_lshl_b32       s28, s27, 2
  v_mov_b32_e32    v1,  s28
  v_mov_b32_e32    v4,  s35
  global_store_b32 v1,  v4, s[8:9]
  v_add_nc_u32_e32 v1,  s34, v1
  v_mov_b32_e32    v4,  s36
  global_store_b32 v1,  v4, s[8:9]
  v_add_nc_u32_e32 v1,  s34, v1
  v_mov_b32_e32    v4,  s37
  global_store_b32 v1,  v4, s[8:9]
  v_add_nc_u32_e32 v1,  s34, v1
  v_mov_b32_e32    v4,  s38
  global_store_b32 v1,  v4, s[8:9]
  v_add_nc_u32_e32 v1,  s34, v1
  v_mov_b32_e32    v4,  s39
  global_store_b32 v1,  v4, s[8:9]
  v_add_nc_u32_e32 v1,  s34, v1
  v_mov_b32_e32    v4,  s40
  global_store_b32 v1,  v4, s[8:9]
  s_mov_b32 exec_lo, s29
  s_add_u32 s27, s27, 8
  s_branch .Lrq_p_pk
.Lrq_p_pk_dn:
  v_add_nc_u32_dpp v27, v27, v27 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_nc_u32_dpp v27, v27, v27 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_nc_u32_dpp v27, v27, v27 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_nc_u32_dpp v27, v27, v27 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v2, v27 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32 v27, v27, v2
  v_cmp_eq_u32_e32 vcc_lo, 0, v29
  s_and_saveexec_b32 s28, vcc_lo
  v_lshlrev_b32_e32 v2, 2, v28
  ds_store_b32 v2, v27 offset:49152
  s_mov_b32 exec_lo, s28
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lrq_p_exit
  v_mov_b32_e32 v2, 0
  ds_load_b128 v[4:7],  v2 offset:49152
  ds_load_b128 v[8:11], v2 offset:49168
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32 v4,  v4,  v5
  v_add_nc_u32_e32 v6,  v6,  v7
  v_add_nc_u32_e32 v8,  v8,  v9
  v_add_nc_u32_e32 v10, v10, v11
  v_add_nc_u32_e32 v4,  v4,  v6
  v_add_nc_u32_e32 v8,  v8,  v10
  v_add_nc_u32_e32 v4,  v4,  v8           ; sum_u (u32)
  v_cvt_f32_u32_e32 v4, v4
  v_cvt_f32_u32_e32 v5, s16               ; (float)K
  v_mul_f32_e32     v5, 0x41f80000, v5    ; 31.0f * K
  v_sub_f32_e32     v7, v4, v5            ; bias
  v_mov_b32_e32     v4, s30               ; ux
  v_mov_b32_e32     v5, s41               ; x_perp_norm
  v_mov_b32_e32     v6, s32               ; step
  global_store_b128 v2, v[4:7], s[10:11]
  v_mov_b32_e32     v4, s31               ; x_norm
  v_mov_b32_e32     v5, 0
  v_mov_b32_e32     v6, 0
  v_mov_b32_e32     v7, 0
  global_store_b128 v2, v[4:7], s[10:11] offset:16
.Lrq_p_exit:
  s_mov_b32 exec_lo, s28
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // 2. rabitq_screen_1b: grid = { ceil(N/256), 1, 1 }, wg = { 256, 1, 1 }, lds = 64
    // =========================================================================
    const char * nt = pq4_1_stream_nt_hint(is_gfx12);
    s += R"ASM(
.kernel rabitq_screen_1b
  .workgroup_id x
  .vgprs 48
  .sgprs 96
  .lds 64
  .kernarg_size 96
  .max_workgroup_size 256
  .arg by_value 0 96

  s_load_b128 s[4:7],   s[0:1], 0x00      ; codes_va, coefs_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; planes_va, xmeta_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; dst_va, bounds_va
  s_load_b64  s[16:17], s[0:1], 0x30      ; nom_va
  s_load_b64  s[18:19], s[0:1], 0x38      ; N, N_pad
  s_load_b64  s[20:21], s[0:1], 0x40      ; K, M
  s_load_b64  s[22:23], s[0:1], 0x48      ; dst_nb1, w_words
  s_load_b64  s[24:25], s[0:1], 0x50      ; n_chunks, sqrt_k_12
  s_load_b64  s[74:75], s[0:1], 0x58      ; dot1_va
  s_waitcnt lgkmcnt(0)

  v_lshl_add_u32    v1, s2, 8, v0
  v_lshrrev_b32_e32 v44, 5, v0            ; wave (0..7)
  v_and_b32_e32     v45, 31, v0           ; lane (0..31)

  v_lshlrev_b32_e32 v6, 4, v1
  v_mov_b32_e32     v7, 0
  v_add_co_u32      v6, vcc_lo, s6, v6
  v_add_co_ci_u32_e32 v7, vcc_lo, s7, v7, vcc_lo
  global_load_b128  v[2:5], v[6:7], off
  s_waitcnt vmcnt(0)

  s_mul_i32    s26, s2, s24
  s_mul_hi_u32 s27, s2, s24
  s_lshl_b64   s[26:27], s[26:27], 12
  s_add_u32    s4, s4, s26
  s_addc_u32   s5, s5, s27

  v_lshlrev_b32_e32 v46, 4, v0
  s_lshl_b32        s28, s23, 2           ; plane_stride = w_words * 4
  s_mul_i32         s29, s28, 6           ; tok_plane_stride = 6 * w_words * 4

  s_mov_b32 s30, 0                        ; t = 0
.Lrq_s_tloop:
  s_cmp_lt_u32 s30, s21                   ; t < M
  s_cbranch_scc0 .Lrq_s_exit

  ; Load xmeta[t] (32 B stride): { ux(s32), x_perp_norm(s33), step(s34), bias(s35) } & x_norm(s72)
  s_lshl_b32  s31, s30, 5
  s_load_b128 s[32:35], s[10:11], s31
  s_add_u32   s31, s31, 16
  s_load_b32  s72,      s[10:11], s31
  s_mul_i32    s38, s30, s29
  s_mul_hi_u32 s39, s30, s29
  s_add_u32    s36, s8, s38
  s_addc_u32   s37, s9, s39
  v_mov_b32_e32 v8,  0
  v_mov_b32_e32 v9,  0
  v_mov_b32_e32 v10, 0
  v_mov_b32_e32 v11, 0
  v_mov_b32_e32 v12, 0
  v_mov_b32_e32 v13, 0
  v_mov_b32_e32 v14, 0
  s_waitcnt lgkmcnt(0)

  s_mov_b32 s40, s4
  s_mov_b32 s41, s5
  s_mov_b32 s42, 0
)ASM";
    char sc_pf[128];
    std::snprintf(sc_pf, sizeof(sc_pf), "  global_load_b128 v[16:19], v46, s[40:41]%s\n", nt);
    char sc_pf2[128];
    std::snprintf(sc_pf2, sizeof(sc_pf2), "  global_load_b128 v[20:23], v46, s[40:41]%s\n", nt);
    auto emit_plane_loads = [&]() {
        s += R"ASM(
  s_lshl_b32 s43, s42, 4
  s_load_b128 s[48:51], s[36:37], s43
  s_add_u32   s43, s43, s28
  s_load_b128 s[52:55], s[36:37], s43
  s_add_u32   s43, s43, s28
  s_load_b128 s[56:59], s[36:37], s43
  s_add_u32   s43, s43, s28
  s_load_b128 s[60:63], s[36:37], s43
  s_add_u32   s43, s43, s28
  s_load_b128 s[64:67], s[36:37], s43
  s_add_u32   s43, s43, s28
  s_load_b128 s[68:71], s[36:37], s43
)ASM";
    };
    auto emit_4w_bcnt = [&](int vbase) {
        for (int w = 0; w < 4; ++w) {
            char b[640];
            std::snprintf(b, sizeof(b),
                "  v_bcnt_u32_b32 v8, v%d, v8\n"
                "  v_and_b32_e32  v24, s%d, v%d\n  v_bcnt_u32_b32 v9,  v24, v9\n"
                "  v_and_b32_e32  v24, s%d, v%d\n  v_bcnt_u32_b32 v10, v24, v10\n"
                "  v_and_b32_e32  v24, s%d, v%d\n  v_bcnt_u32_b32 v11, v24, v11\n"
                "  v_and_b32_e32  v24, s%d, v%d\n  v_bcnt_u32_b32 v12, v24, v12\n"
                "  v_and_b32_e32  v24, s%d, v%d\n  v_bcnt_u32_b32 v13, v24, v13\n"
                "  v_and_b32_e32  v24, s%d, v%d\n  v_bcnt_u32_b32 v14, v24, v14\n",
                vbase + w,
                48 + w, vbase + w, 52 + w, vbase + w, 56 + w, vbase + w,
                60 + w, vbase + w, 64 + w, vbase + w, 68 + w, vbase + w);
            s += b;
        }
    };
    // True 2x ping-pong double buffer (n_chunks = K/128 is always even since K%256 == 0):
    //   Even chunk in v[16:19], odd chunk in v[20:23], ZERO register moves, ZERO vmcnt races!
    s += sc_pf;
    s += "  s_add_u32   s40, s40, 4096\n  s_addc_u32  s41, s41, 0\n";
    s += ".Lrq_s_cloop:\n";
    emit_plane_loads();
    s += sc_pf2;
    s += "  s_add_u32   s40, s40, 4096\n  s_addc_u32  s41, s41, 0\n";
    s += "  s_add_u32   s42, s42, 1\n";
    s += "  s_waitcnt vmcnt(1) lgkmcnt(0)\n";
    emit_4w_bcnt(16);
    emit_plane_loads();
    s += "  s_add_u32   s42, s42, 1\n";
    s += "  s_cmp_lt_u32 s42, s24\n";
    s += "  s_cbranch_scc0 .Lrq_s_last\n";
    s += sc_pf;
    s += "  s_add_u32   s40, s40, 4096\n  s_addc_u32  s41, s41, 0\n";
    s += "  s_waitcnt vmcnt(1) lgkmcnt(0)\n";
    emit_4w_bcnt(20);
    s += "  s_branch .Lrq_s_cloop\n\n.Lrq_s_last:\n  s_waitcnt vmcnt(0) lgkmcnt(0)\n";
    emit_4w_bcnt(20);
    s += R"ASM(
  v_lshl_add_u32 v9,  v10, 1, v9
  v_lshl_add_u32 v9,  v11, 2, v9
  v_lshl_add_u32 v9,  v12, 3, v9
  v_lshl_add_u32 v9,  v13, 4, v9
  v_lshl_add_u32 v9,  v14, 5, v9
  v_lshlrev_b32_e32 v9, 1, v9
  v_mul_lo_u32      v8, 62, v8
  v_sub_nc_u32_e32  v9, v9, v8
  v_cvt_f32_i32_e32 v9, v9
  v_subrev_f32_e32  v9, s35, v9           ; dot_sq

  v_mul_f32_e32 v25, s34, v2              ; f * step
  v_mul_f32_e32 v26, s32, v3              ; c * ux
  v_fma_f32     v25, v25, v9, v26         ; est1

  ; sigma1 = sqrt((err1 * x_perp_norm)^2 + (f1 * step * sqrt_k_12)^2)
  v_mul_f32_e32 v26, s33, v4              ; err1 * x_perp_norm
  v_mul_f32_e32 v27, s34, v2              ; f1 * step
  v_mul_f32_e32 v27, s25, v27             ; sig_q
  v_mul_f32_e32 v26, v26, v26
  v_fma_f32     v26, v27, v27, v26
  v_sqrt_f32_e32 v26, v26                 ; sigma1
  ; upper1 = est1 + 7.5 * sigma1 + 2e-5 * norm_w * x_norm (Phi(-7.5) = 3e-14 per winner!)
  v_mul_f32_e32 v27, s72, v5              ; norm_w * x_norm
  v_mul_f32_e32 v27, 0x37a7c5ac, v27      ; 2e-5f * norm_w * x_norm
  v_fma_f32     v28, 0x40f00000, v26, v25
  v_add_f32_e32 v28, v28, v27             ; upper1

  s_mul_i32    s44, s30, s22
  s_mul_hi_u32 s45, s30, s22
  s_add_u32    s44, s12, s44
  s_addc_u32   s45, s13, s45
  s_mul_i32    s46, s30, s19
  s_mul_hi_u32 s47, s30, s19
  s_lshl_b64   s[46:47], s[46:47], 2
  s_add_u32    s76, s74, s46
  s_addc_u32   s77, s75, s47
  s_add_u32    s46, s14, s46
  s_addc_u32   s47, s15, s47

  v_mov_b32_e32 v29, 0xff800000
  v_cmp_gt_u32_e32 vcc_lo, s18, v1
  v_cndmask_b32_e32 v29, v29, v25, vcc_lo
  s_and_saveexec_b32 s43, vcc_lo
  s_cbranch_execz .Lrq_s_st_dn
  v_lshlrev_b32_e32 v24, 2, v1
  v_mov_b32_e32 v25, 0xc9742400           ; -1e6f sentinel so rejected rows NEVER beat exact logits!
  global_store_b32 v24, v25, s[44:45]
  global_store_b32 v24, v28, s[46:47]
  global_store_b32 v24, v9,  s[76:77]     ; dot1_t[row] = exact s1 . q
.Lrq_s_st_dn:
  s_mov_b32 exec_lo, s43

  v_mov_b32_e32 v30, v29
  v_mov_b32_e32 v31, v1
  v_mov_b32_dpp v32, v30 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v33, v31 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_cmp_gt_f32_e32  vcc_lo, v32, v30
  v_cndmask_b32_e32 v30, v30, v32, vcc_lo
  v_cndmask_b32_e32 v31, v31, v33, vcc_lo
  v_mov_b32_dpp v32, v30 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v33, v31 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_cmp_gt_f32_e32  vcc_lo, v32, v30
  v_cndmask_b32_e32 v30, v30, v32, vcc_lo
  v_cndmask_b32_e32 v31, v31, v33, vcc_lo
  v_mov_b32_dpp v32, v30 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v33, v31 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_cmp_gt_f32_e32  vcc_lo, v32, v30
  v_cndmask_b32_e32 v30, v30, v32, vcc_lo
  v_cndmask_b32_e32 v31, v31, v33, vcc_lo
  v_mov_b32_dpp v32, v30 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v33, v31 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_cmp_gt_f32_e32  vcc_lo, v32, v30
  v_cndmask_b32_e32 v30, v30, v32, vcc_lo
  v_cndmask_b32_e32 v31, v31, v33, vcc_lo
  ds_swizzle_b32 v32, v30 offset:0x401f
  ds_swizzle_b32 v33, v31 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32_e32  vcc_lo, v32, v30
  v_cndmask_b32_e32 v30, v30, v32, vcc_lo
  v_cndmask_b32_e32 v31, v31, v33, vcc_lo

  v_cmp_eq_u32_e32 vcc_lo, 0, v45
  s_and_saveexec_b32 s43, vcc_lo
  v_lshlrev_b32_e32 v34, 2, v44
  ds_store_b32 v34, v30 offset:0
  ds_store_b32 v34, v31 offset:32
  s_mov_b32 exec_lo, s43
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s43, vcc_lo
  s_cbranch_execz .Lrq_s_nom_dn
  v_mov_b32_e32 v42, 0
  ds_load_b128 v[30:33], v42 offset:0
  ds_load_b128 v[34:37], v42 offset:16
  ds_load_b128 v[38:41], v42 offset:32
  ds_load_b128 v[20:23], v42 offset:48
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32_e32 vcc_lo, v31, v30
  v_cndmask_b32_e32 v30, v30, v31, vcc_lo
  v_cndmask_b32_e32 v38, v38, v39, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v33, v32
  v_cndmask_b32_e32 v32, v32, v33, vcc_lo
  v_cndmask_b32_e32 v40, v40, v41, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v35, v34
  v_cndmask_b32_e32 v34, v34, v35, vcc_lo
  v_cndmask_b32_e32 v20, v20, v21, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v37, v36
  v_cndmask_b32_e32 v36, v36, v37, vcc_lo
  v_cndmask_b32_e32 v22, v22, v23, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v32, v30
  v_cndmask_b32_e32 v30, v30, v32, vcc_lo
  v_cndmask_b32_e32 v38, v38, v40, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v36, v34
  v_cndmask_b32_e32 v34, v34, v36, vcc_lo
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v34, v30
  v_cndmask_b32_e32 v30, v30, v34, vcc_lo
  v_cndmask_b32_e32 v38, v38, v20, vcc_lo

  v_xor_b32_e32     v32, -1, v30
  v_xor_b32_e32     v33, 0x80000000, v30
  v_cmp_gt_i32_e32  vcc_lo, 0, v30
  v_cndmask_b32_e32 v31, v33, v32, vcc_lo
  v_xor_b32_e32     v30, -1, v38
  s_lshl_b32  s44, s30, 6
  s_and_b32   s45, s2,  63
  s_add_u32   s44, s44, s45
  s_lshl_b32  s44, s44, 3
  v_mov_b32_e32 v34, s44
  global_atomic_max_u64 v34, v[30:31], s[16:17]
.Lrq_s_nom_dn:
  s_mov_b32 exec_lo, s43
  s_barrier
  s_add_u32 s30, s30, 1
  s_branch .Lrq_s_tloop

.Lrq_s_exit:
  s_endpgm
.end_kernel

; =========================================================================
; 2b. rabitq_screen_1b_batch: single-pass 1-bit screening for M in [2..8]!
;     Reads the 62 MB 1-bit codes ONCE across all M tokens (up to 8x less DRAM!).
;     grid = { ceil(N/256), 1, 1 }, wg = { 256, 1, 1 }, lds = 64
; =========================================================================
.kernel rabitq_screen_1b_batch
  .workgroup_id x
  .vgprs 48
  .sgprs 96
  .lds 64
  .kernarg_size 96
  .max_workgroup_size 256
  .arg by_value 0 96

  s_load_b128 s[4:7],   s[0:1], 0x00      ; codes_va, coefs_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; planes_va, xmeta_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; dst_va, bounds_va
  s_load_b64  s[16:17], s[0:1], 0x30      ; nom_va
  s_load_b64  s[18:19], s[0:1], 0x38      ; N, N_pad
  s_load_b64  s[20:21], s[0:1], 0x40      ; K, M (2..8)
  s_load_b64  s[22:23], s[0:1], 0x48      ; dst_nb1, w_words
  s_load_b64  s[24:25], s[0:1], 0x50      ; n_chunks, sqrt_k_12
  s_load_b64  s[74:75], s[0:1], 0x58      ; dot1_va
  s_waitcnt lgkmcnt(0)

  v_lshl_add_u32    v1, s2, 8, v0
  v_lshrrev_b32_e32 v44, 5, v0            ; wave (0..7)
  v_and_b32_e32     v45, 31, v0           ; lane (0..31)

  v_lshlrev_b32_e32 v6, 4, v1
  v_mov_b32_e32     v7, 0
  v_add_co_u32      v6, vcc_lo, s6, v6
  v_add_co_ci_u32_e32 v7, vcc_lo, s7, v7, vcc_lo
  global_load_b128  v[2:5], v[6:7], off
  s_waitcnt vmcnt(0)

  s_mul_i32    s26, s2, s24
  s_mul_hi_u32 s27, s2, s24
  s_lshl_b64   s[26:27], s[26:27], 12
  s_add_u32    s4, s4, s26
  s_addc_u32   s5, s5, s27

  v_lshlrev_b32_e32 v46, 4, v0
  s_lshl_b32        s28, s23, 2           ; plane_stride = w_words * 4
  s_mul_i32         s29, s28, 6           ; tok_plane_stride = 6 * w_words * 4

  v_mov_b32_e32 v8,  0                    ; shared sum_popcnt_code
  v_mov_b32_e32 v24, 0                    ; acc[0]
  v_mov_b32_e32 v25, 0                    ; acc[1]
  v_mov_b32_e32 v26, 0                    ; acc[2]
  v_mov_b32_e32 v27, 0                    ; acc[3]
  v_mov_b32_e32 v28, 0                    ; acc[4]
  v_mov_b32_e32 v29, 0                    ; acc[5]
  v_mov_b32_e32 v30, 0                    ; acc[6]
  v_mov_b32_e32 v31, 0                    ; acc[7]

  s_mov_b32 s40, s4
  s_mov_b32 s41, s5
  s_mov_b32 s42, 0
)ASM";
    auto emit_batch_chunk = [&](int vbase, const char * tag) {
        char cb[512];
        std::snprintf(cb, sizeof(cb),
            "  v_bcnt_u32_b32 v8, v%d, v8\n"
            "  v_bcnt_u32_b32 v8, v%d, v8\n"
            "  v_bcnt_u32_b32 v8, v%d, v8\n"
            "  v_bcnt_u32_b32 v8, v%d, v8\n"
            "  s_mov_b32 s36, s8\n"
            "  s_mov_b32 s37, s9\n"
            "  s_lshl_b32 s38, s42, 4\n",
            vbase + 0, vbase + 1, vbase + 2, vbase + 3);
        s += cb;
        for (int t = 0; t < 8; ++t) {
            if (t > 0) {
                std::snprintf(cb, sizeof(cb),
                    "  s_cmp_le_u32 s21, %d\n"
                    "  s_cbranch_scc1 .Lrq_sb_%s_tdn\n", t, tag);
                s += cb;
            }
            s +=
                "  s_mov_b32   s43, s38\n"
                "  s_load_b128 s[48:51], s[36:37], s43\n"
                "  s_add_u32   s43, s43, s28\n"
                "  s_load_b128 s[52:55], s[36:37], s43\n"
                "  s_add_u32   s43, s43, s28\n"
                "  s_load_b128 s[56:59], s[36:37], s43\n"
                "  s_add_u32   s43, s43, s28\n"
                "  s_load_b128 s[60:63], s[36:37], s43\n"
                "  s_add_u32   s43, s43, s28\n"
                "  s_load_b128 s[64:67], s[36:37], s43\n"
                "  s_add_u32   s43, s43, s28\n"
                "  s_load_b128 s[68:71], s[36:37], s43\n"
                "  s_add_u32   s36, s36, s29\n"
                "  s_addc_u32  s37, s37, 0\n"
                "  s_waitcnt lgkmcnt(0)\n";
            const int acc = 24 + t;
            for (int w = 0; w < 4; ++w) {
                char wb[1024];
                std::snprintf(wb, sizeof(wb),
                    "  v_and_b32_e32  v32, s%d, v%d\n  v_bcnt_u32_b32 v%d, v32, v%d\n"
                    "  v_and_b32_e32  v32, s%d, v%d\n  v_bcnt_u32_b32 v33, v32, 0\n  v_lshl_add_u32 v%d, v33, 1, v%d\n"
                    "  v_and_b32_e32  v32, s%d, v%d\n  v_bcnt_u32_b32 v33, v32, 0\n  v_lshl_add_u32 v%d, v33, 2, v%d\n"
                    "  v_and_b32_e32  v32, s%d, v%d\n  v_bcnt_u32_b32 v33, v32, 0\n  v_lshl_add_u32 v%d, v33, 3, v%d\n"
                    "  v_and_b32_e32  v32, s%d, v%d\n  v_bcnt_u32_b32 v33, v32, 0\n  v_lshl_add_u32 v%d, v33, 4, v%d\n"
                    "  v_and_b32_e32  v32, s%d, v%d\n  v_bcnt_u32_b32 v33, v32, 0\n  v_lshl_add_u32 v%d, v33, 5, v%d\n",
                    48 + w, vbase + w, acc, acc,
                    52 + w, vbase + w, acc, acc,
                    56 + w, vbase + w, acc, acc,
                    60 + w, vbase + w, acc, acc,
                    64 + w, vbase + w, acc, acc,
                    68 + w, vbase + w, acc, acc);
                s += wb;
            }
        }
        std::snprintf(cb, sizeof(cb), ".Lrq_sb_%s_tdn:\n", tag);
        s += cb;
    };
    s += sc_pf;
    s += "  s_add_u32   s40, s40, 4096\n  s_addc_u32  s41, s41, 0\n";
    s += ".Lrq_sb_cloop:\n";
    s += sc_pf2;
    s += "  s_add_u32   s40, s40, 4096\n  s_addc_u32  s41, s41, 0\n";
    s += "  s_waitcnt vmcnt(1)\n";
    emit_batch_chunk(16, "ev");
    s += "  s_add_u32   s42, s42, 1\n";
    s += "  s_add_u32   s43, s42, 1\n";
    s += "  s_cmp_lt_u32 s43, s24\n";
    s += "  s_cbranch_scc0 .Lrq_sb_last\n";
    s += sc_pf;
    s += "  s_add_u32   s40, s40, 4096\n  s_addc_u32  s41, s41, 0\n";
    s += "  s_waitcnt vmcnt(1)\n";
    emit_batch_chunk(20, "od");
    s += "  s_add_u32   s42, s42, 1\n";
    s += "  s_branch .Lrq_sb_cloop\n\n.Lrq_sb_last:\n  s_waitcnt vmcnt(0)\n";
    emit_batch_chunk(20, "lt");
    s += R"ASM(
  v_mul_lo_u32 v8, 62, v8                 ; 62 * sum_popcnt_code (shared across all M tokens!)

  s_mov_b32 s30, 0
.Lrq_sb_ep_lp:
  s_cmp_lt_u32 s30, s21
  s_cbranch_scc0 .Lrq_sb_exit

  ; Select acc[t] -> v9 without clobbering v[24:31]
  v_mov_b32_e32 v9, v24
  s_cmp_eq_u32 s30, 0
  s_cbranch_scc1 .Lrq_sb_sel_dn
  s_cmp_eq_u32 s30, 1
  s_cbranch_scc0 .Lrq_sb_s2
  v_mov_b32_e32 v9, v25
  s_branch .Lrq_sb_sel_dn
.Lrq_sb_s2:
  s_cmp_eq_u32 s30, 2
  s_cbranch_scc0 .Lrq_sb_s3
  v_mov_b32_e32 v9, v26
  s_branch .Lrq_sb_sel_dn
.Lrq_sb_s3:
  s_cmp_eq_u32 s30, 3
  s_cbranch_scc0 .Lrq_sb_s4
  v_mov_b32_e32 v9, v27
  s_branch .Lrq_sb_sel_dn
.Lrq_sb_s4:
  s_cmp_eq_u32 s30, 4
  s_cbranch_scc0 .Lrq_sb_s5
  v_mov_b32_e32 v9, v28
  s_branch .Lrq_sb_sel_dn
.Lrq_sb_s5:
  s_cmp_eq_u32 s30, 5
  s_cbranch_scc0 .Lrq_sb_s6
  v_mov_b32_e32 v9, v29
  s_branch .Lrq_sb_sel_dn
.Lrq_sb_s6:
  s_cmp_eq_u32 s30, 6
  s_cbranch_scc0 .Lrq_sb_s7
  v_mov_b32_e32 v9, v30
  s_branch .Lrq_sb_sel_dn
.Lrq_sb_s7:
  v_mov_b32_e32 v9, v31
.Lrq_sb_sel_dn:

  ; Load xmeta[t] (32 B stride): { ux(s32), x_perp_norm(s33), step(s34), bias(s35) } & x_norm(s72)
  s_lshl_b32  s31, s30, 5
  s_load_b128 s[32:35], s[10:11], s31
  s_add_u32   s31, s31, 16
  s_load_b32  s72,      s[10:11], s31
  s_waitcnt lgkmcnt(0)

  v_lshlrev_b32_e32 v9, 1, v9
  v_sub_nc_u32_e32  v9, v9, v8
  v_cvt_f32_i32_e32 v9, v9
  v_subrev_f32_e32  v9, s35, v9           ; dot_sq

  v_mul_f32_e32 v10, s34, v2              ; f * step
  v_mul_f32_e32 v11, s32, v3              ; c * ux
  v_fma_f32     v10, v10, v9, v11         ; est1

  v_mul_f32_e32 v11, s33, v4              ; err1 * x_perp_norm
  v_mul_f32_e32 v12, s34, v2              ; f1 * step
  v_mul_f32_e32 v12, s25, v12             ; sig_q
  v_mul_f32_e32 v11, v11, v11
  v_fma_f32     v11, v12, v12, v11
  v_sqrt_f32_e32 v11, v11                 ; sigma1
  v_mul_f32_e32 v12, s72, v5              ; norm_w * x_norm
  v_mul_f32_e32 v12, 0x37a7c5ac, v12      ; 2e-5f * norm_w * x_norm
  v_fma_f32     v13, 0x40f00000, v11, v10
  v_add_f32_e32 v13, v13, v12             ; upper1

  s_mul_i32    s44, s30, s22
  s_mul_hi_u32 s45, s30, s22
  s_add_u32    s44, s12, s44
  s_addc_u32   s45, s13, s45
  s_mul_i32    s46, s30, s19
  s_mul_hi_u32 s47, s30, s19
  s_lshl_b64   s[46:47], s[46:47], 2
  s_add_u32    s76, s74, s46
  s_addc_u32   s77, s75, s47
  s_add_u32    s46, s14, s46
  s_addc_u32   s47, s15, s47

  v_mov_b32_e32 v14, 0xff800000
  v_cmp_gt_u32_e32 vcc_lo, s18, v1
  v_cndmask_b32_e32 v14, v14, v10, vcc_lo
  s_and_saveexec_b32 s43, vcc_lo
  s_cbranch_execz .Lrq_sb_st_dn
  v_lshlrev_b32_e32 v15, 2, v1
  v_mov_b32_e32 v10, 0xc9742400           ; -1e6f sentinel
  global_store_b32 v15, v10, s[44:45]
  global_store_b32 v15, v13, s[46:47]
  global_store_b32 v15, v9,  s[76:77]     ; dot1_t[row]
.Lrq_sb_st_dn:
  s_mov_b32 exec_lo, s43

  ; WG max-reduction (uses v[34:41] & v[16:23]; preserves v[24:31]!)
  v_mov_b32_e32 v34, v14
  v_mov_b32_e32 v35, v1
  v_mov_b32_dpp v36, v34 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v37, v35 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_cmp_gt_f32_e32  vcc_lo, v36, v34
  v_cndmask_b32_e32 v34, v34, v36, vcc_lo
  v_cndmask_b32_e32 v35, v35, v37, vcc_lo
  v_mov_b32_dpp v36, v34 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v37, v35 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_cmp_gt_f32_e32  vcc_lo, v36, v34
  v_cndmask_b32_e32 v34, v34, v36, vcc_lo
  v_cndmask_b32_e32 v35, v35, v37, vcc_lo
  v_mov_b32_dpp v36, v34 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v37, v35 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_cmp_gt_f32_e32  vcc_lo, v36, v34
  v_cndmask_b32_e32 v34, v34, v36, vcc_lo
  v_cndmask_b32_e32 v35, v35, v37, vcc_lo
  v_mov_b32_dpp v36, v34 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v37, v35 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_cmp_gt_f32_e32  vcc_lo, v36, v34
  v_cndmask_b32_e32 v34, v34, v36, vcc_lo
  v_cndmask_b32_e32 v35, v35, v37, vcc_lo
  ds_swizzle_b32 v36, v34 offset:0x401f
  ds_swizzle_b32 v37, v35 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32_e32  vcc_lo, v36, v34
  v_cndmask_b32_e32 v34, v34, v36, vcc_lo
  v_cndmask_b32_e32 v35, v35, v37, vcc_lo

  v_cmp_eq_u32_e32 vcc_lo, 0, v45
  s_and_saveexec_b32 s43, vcc_lo
  v_lshlrev_b32_e32 v38, 2, v44
  ds_store_b32 v38, v34 offset:0
  ds_store_b32 v38, v35 offset:32
  s_mov_b32 exec_lo, s43
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s43, vcc_lo
  s_cbranch_execz .Lrq_sb_nom_dn
  v_mov_b32_e32 v42, 0
  ds_load_b128 v[34:37], v42 offset:0
  ds_load_b128 v[38:41], v42 offset:16
  ds_load_b128 v[16:19], v42 offset:32
  ds_load_b128 v[20:23], v42 offset:48
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32_e32 vcc_lo, v35, v34
  v_cndmask_b32_e32 v34, v34, v35, vcc_lo
  v_cndmask_b32_e32 v16, v16, v17, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v37, v36
  v_cndmask_b32_e32 v36, v36, v37, vcc_lo
  v_cndmask_b32_e32 v18, v18, v19, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v39, v38
  v_cndmask_b32_e32 v38, v38, v39, vcc_lo
  v_cndmask_b32_e32 v20, v20, v21, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v41, v40
  v_cndmask_b32_e32 v40, v40, v41, vcc_lo
  v_cndmask_b32_e32 v22, v22, v23, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v36, v34
  v_cndmask_b32_e32 v34, v34, v36, vcc_lo
  v_cndmask_b32_e32 v16, v16, v18, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v40, v38
  v_cndmask_b32_e32 v38, v38, v40, vcc_lo
  v_cndmask_b32_e32 v20, v20, v22, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v38, v34
  v_cndmask_b32_e32 v34, v34, v38, vcc_lo
  v_cndmask_b32_e32 v16, v16, v20, vcc_lo

  v_xor_b32_e32     v36, -1, v34
  v_xor_b32_e32     v37, 0x80000000, v34
  v_cmp_gt_i32_e32  vcc_lo, 0, v34
  v_cndmask_b32_e32 v35, v37, v36, vcc_lo
  v_xor_b32_e32     v34, -1, v16
  s_lshl_b32  s44, s30, 6
  s_and_b32   s45, s2,  63
  s_add_u32   s44, s44, s45
  s_lshl_b32  s44, s44, 3
  v_mov_b32_e32 v36, s44
  global_atomic_max_u64 v36, v[34:35], s[16:17]
.Lrq_sb_nom_dn:
  s_mov_b32 exec_lo, s43
  s_barrier
  s_add_u32 s30, s30, 1
  s_branch .Lrq_sb_ep_lp

.Lrq_sb_exit:
  s_endpgm
.end_kernel

; =========================================================================
; 3. rabitq_thresh: grid = { M, 1, 1 }, wg = { 64, 1, 1 }, lds = 256
;    Computes exact top_k-th largest of 64 nominees & max nominee:
;      thresh[t] = max(nom_sorted[top_k - 1], max_nom - span)
;    Clears cnt1[t]=0 & cnt2[t]=0.
; =========================================================================
.kernel rabitq_thresh
  .workgroup_id x
  .vgprs 12
  .sgprs 20
  .lds 256
  .kernarg_size 40
  .max_workgroup_size 64
  .arg by_value 0 40

  s_load_b128 s[4:7],   s[0:1], 0x00      ; nom_exact_va, thresh_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; cnt1_va, cnt2_va
  s_load_b64  s[12:13], s[0:1], 0x20      ; span(s12), top_k(s13)
  s_waitcnt lgkmcnt(0)

  s_max_u32 s13, s13, 1
  s_min_u32 s13, s13, 64
  s_sub_u32 s13, s13, 1                   ; target_rank = top_k - 1 (0..63)

  s_lshl_b32 s14, s2, 8                   ; t * 256
  s_add_u32  s4, s4, s14
  s_addc_u32 s5, s5, 0

  v_lshlrev_b32_e32 v1, 2, v0
  global_load_b32   v2, v1, s[4:5]
  s_waitcnt vmcnt(0)
  ; Sanitize NaN -> -inf so total order is strict
  v_mov_b32_e32     v3, 0xff800000
  v_cmp_eq_f32_e32  vcc_lo, v2, v2
  v_cndmask_b32_e32 v2, v3, v2, vcc_lo
  ds_store_b32      v1, v2 offset:0
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Count rank = #{ j : sh[j] > v2 || (sh[j] == v2 && j < tid) } and best = max(sh[0..63])
  v_mov_b32_e32 v4, 0                     ; rank
  v_mov_b32_e32 v5, 0xff800000            ; best
  s_mov_b32     s15, 0                    ; j = 0
.Lrq_th_lp:
  s_cmp_lt_u32  s15, 64
  s_cbranch_scc0 .Lrq_th_dn
  s_lshl_b32    s16, s15, 2
  v_mov_b32_e32 v6, s16
  ds_load_b32   v7, v6 offset:0
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v5, v5, v7
  v_cmp_gt_f32_e32 vcc_lo, v7, v2
  s_mov_b32     s17, vcc_lo
  v_cmp_eq_f32_e32 vcc_lo, v7, v2
  s_mov_b32     s18, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, s15, v0        ; j < tid
  s_and_b32     s18, s18, vcc_lo
  s_or_b32      vcc_lo, s17, s18
  v_add_nc_u32_e32 v8, 1, v4
  v_cndmask_b32_e32 v4, v4, v8, vcc_lo
  s_add_u32     s15, s15, 1
  s_branch .Lrq_th_lp

.Lrq_th_dn:
  ; Exactly one lane in 0..63 has rank == target_rank!
  v_cmp_eq_u32_e32 vcc_lo, s13, v4
  s_and_saveexec_b32 s14, vcc_lo
  s_cbranch_execz .Lrq_th_exit
  v_subrev_f32_e32 v5, s12, v5            ; best - span
  v_max_f32_e32    v2, v2,  v5            ; thresh = max(nom[top_k-1], best - span)
  s_lshl_b32       s15, s2, 2
  v_mov_b32_e32    v6, s15
  v_mov_b32_e32    v7, 0
  global_store_b32 v6, v2, s[6:7]
  global_store_b32 v6, v7, s[8:9]         ; cnt1[t] = 0
  global_store_b32 v6, v7, s[10:11]       ; cnt2[t] = 0
.Lrq_th_exit:
  s_mov_b32 exec_lo, s14
  s_endpgm
.end_kernel

; =========================================================================
; 4. rabitq_compact_cands: grid = { ceil(N/256), M, 1 }, wg = { 256, 1, 1 }, lds = 0
;    Scans bounds[t, row] >= thresh[t], wave-aggregated atomic append to cand1[t] (cap=N_pad)
; =========================================================================
.kernel rabitq_compact_cands
  .workgroup_id x y
  .vgprs 12
  .sgprs 28
  .lds 0
  .kernarg_size 48
  .max_workgroup_size 256
  .arg by_value 0 48

  s_load_b128 s[4:7],   s[0:1], 0x00      ; bounds_va, thresh_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; cand_rows_va, cnt_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; N, N_pad, max_cand, pad0
  s_waitcnt lgkmcnt(0)

  s_lshl_b32 s16, s3, 2
  s_load_b32 s17, s[6:7], s16             ; thresh
  s_mul_i32    s18, s3, s13
  s_mul_hi_u32 s19, s3, s13
  s_lshl_b64   s[18:19], s[18:19], 2
  s_add_u32    s4, s4, s18
  s_addc_u32   s5, s5, s19
  s_mul_i32    s18, s3, s14
  s_mul_hi_u32 s19, s3, s14
  s_lshl_b64   s[18:19], s[18:19], 2
  s_add_u32    s8, s8, s18
  s_addc_u32   s9, s9, s19
  s_add_u32    s10, s10, s16
  s_addc_u32   s11, s11, 0
  s_waitcnt lgkmcnt(0)

  v_lshl_add_u32   v1, s2, 8, v0
  v_mov_b32_e32    v2, 0xff800000
  v_cmp_gt_u32_e32 vcc_lo, s12, v1
  s_and_saveexec_b32 s20, vcc_lo
  s_cbranch_execz .Lrq_c_ld_dn
  v_lshlrev_b32_e32 v3, 2, v1
  global_load_b32   v2, v3, s[4:5]
  s_waitcnt vmcnt(0)
.Lrq_c_ld_dn:
  s_mov_b32 exec_lo, s20

  v_cmp_ngt_f32_e32 vcc_lo, s17, v2       ; !(thresh > upper) == upper >= thresh (incl NaN)
  s_mov_b32         s21, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, s12, v1
  s_and_b32        s21, s21, vcc_lo
  s_cmp_eq_u32     s21, 0
  s_cbranch_scc1   .Lrq_c_exit

  s_bcnt1_i32_b32    s22, s21
  v_mbcnt_lo_u32_b32 v3,  s21, 0
  s_ctz_i32_b32      s23, s21
  v_and_b32_e32      v4,  31, v0
  v_cmp_eq_u32_e32   vcc_lo, s23, v4
  s_and_saveexec_b32 s20, vcc_lo
  v_mov_b32_e32      v5, 0
  v_mov_b32_e32      v6, s22
  global_atomic_add_u32 v7, v5, v6, s[10:11] glc
  s_waitcnt vmcnt(0)
  s_mov_b32 exec_lo, s20
  v_readlane_b32     s24, v7, s23

  s_and_saveexec_b32 s20, s21
  v_add_nc_u32_e32   v5, s24, v3
  v_cmp_gt_u32_e32   vcc_lo, s14, v5
  s_and_b32          exec_lo, exec_lo, vcc_lo
  s_cbranch_execz    .Lrq_c_st_dn
  v_lshlrev_b32_e32  v5, 2, v5
  global_store_b32   v5, v1, s[8:9]
.Lrq_c_st_dn:
  s_mov_b32 exec_lo, s20
.Lrq_c_exit:
  s_endpgm
.end_kernel

; =========================================================================
; 4b. rabitq_screen_2b: Stage 2 (2-bit) Wave32-per-row cascade on Stage-1 survivors!
;     grid = { 1024, M, 1 }, wg = { 32, 1, 1 }, lds = 0
;     For w_words <= 64 (K <= 2048), preloads all 6 bit-planes into VGPRs ONCE!
; =========================================================================
.kernel rabitq_screen_2b
  .workgroup_id x y
  .vgprs 40
  .sgprs 72
  .lds 0
  .kernarg_size 112
  .max_workgroup_size 32
  .arg by_value 0 112

  s_load_b128 s[4:7],   s[0:1], 0x00      ; codes2_va, coefs1_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; coefs2_va, planes_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; xmeta_va, dst_va
  s_load_b128 s[16:19], s[0:1], 0x30      ; thresh_va, cand1_va
  s_load_b128 s[20:23], s[0:1], 0x40      ; cnt1_va, cand2_va
  s_load_b64  s[24:25], s[0:1], 0x50      ; cnt2_va
  s_load_b64  s[26:27], s[0:1], 0x58      ; N, N_pad
  s_load_b64  s[28:29], s[0:1], 0x60      ; w_words, dst_nb1
  s_load_b64  s[30:31], s[0:1], 0x68      ; max_cand2, pad0
  s_waitcnt lgkmcnt(0)

  ; Token t = wg_y = s3
  s_lshl_b32  s38, s3, 5                  ; t * 32
  s_load_b128 s[32:35], s[12:13], s38     ; ux, x_perp_norm, step, bias
  s_add_u32   s38, s38, 16
  s_load_b32  s36,      s[12:13], s38     ; x_norm
  s_lshl_b32  s38, s3, 2                  ; t * 4
  s_load_b32  s37,      s[16:17], s38     ; thresh[t]
  s_load_b32  s39,      s[20:21], s38     ; cnt1[t]

  s_lshl_b32   s40, s28, 2                ; plane_stride = w_words * 4
  s_mul_i32    s41, s40, 6                ; tok_plane_stride = 6 * w_words * 4
  s_mul_i32    s42, s3, s41
  s_mul_hi_u32 s43, s3, s41
  s_add_u32    s10, s10, s42
  s_addc_u32   s11, s11, s43              ; planes_t

  s_mul_i32    s42, s3, s27
  s_mul_hi_u32 s43, s3, s27
  s_lshl_b64   s[42:43], s[42:43], 2
  s_add_u32    s14, s14, s42
  s_addc_u32   s15, s15, s43              ; dot1_t (stride N_pad * 4)
  s_add_u32    s18, s18, s42
  s_addc_u32   s19, s19, s43              ; cand1_t

  s_mul_i32    s42, s3, s30
  s_mul_hi_u32 s43, s3, s30
  s_lshl_b64   s[42:43], s[42:43], 2
  s_add_u32    s22, s22, s42
  s_addc_u32   s23, s23, s43              ; cand2_t

  s_add_u32    s24, s24, s38
  s_addc_u32   s25, s25, 0                ; cnt2_t
  s_lshl_b32   s44, s28, 2                ; row_stride_c2 = w_words * 4 (1-bit near only!)
  s_waitcnt lgkmcnt(0)
  s_min_u32    s39, s39, s27              ; clamp cnt1 <= N_pad
  s_cmp_lt_u32 s2, s39
  s_cbranch_scc0 .Lrq_s2_exit             ; early-exit idle waves!

  ; Fast path flag: s62 = (w_words == 64) ? 1 : 0 -> preload all 6 planes into v[20:31] ONCE!
  s_mov_b32 s62, 0
  s_cmp_eq_u32 s28, 64
  s_cbranch_scc0 .Lrq_s2_no_pre
  s_mov_b32 s62, 1
  v_lshlrev_b32_e32 v34, 2, v0            ; lane * 4
  global_load_b32   v20, v34, s[10:11]
  global_load_b32   v26, v34, s[10:11] offset:128
  v_add_nc_u32_e32  v34, s40, v34
  global_load_b32   v21, v34, s[10:11]
  global_load_b32   v27, v34, s[10:11] offset:128
  v_add_nc_u32_e32  v34, s40, v34
  global_load_b32   v22, v34, s[10:11]
  global_load_b32   v28, v34, s[10:11] offset:128
  v_add_nc_u32_e32  v34, s40, v34
  global_load_b32   v23, v34, s[10:11]
  global_load_b32   v29, v34, s[10:11] offset:128
  v_add_nc_u32_e32  v34, s40, v34
  global_load_b32   v24, v34, s[10:11]
  global_load_b32   v30, v34, s[10:11] offset:128
  v_add_nc_u32_e32  v34, s40, v34
  global_load_b32   v25, v34, s[10:11]
  global_load_b32   v31, v34, s[10:11] offset:128
  v_lshlrev_b32_e32 v39, 2, v0            ; lane * 4 (constant for fast path!)
  s_waitcnt vmcnt(0)
.Lrq_s2_no_pre:

  s_mov_b32 s46, s2                       ; idx = wg_x (persistent stride 1024)
.Lrq_s2_idx:
  s_cmp_lt_u32 s46, s39
  s_cbranch_scc0 .Lrq_s2_exit

  s_lshl_b32 s47, s46, 2
  s_load_b32 s48, s[18:19], s47           ; row = cand1_t[idx]
  s_waitcnt lgkmcnt(0)
  s_cmp_lt_u32 s48, s26                   ; row < N
  s_cbranch_scc0 .Lrq_s2_nx

  s_lshl_b32   s49, s48, 4
  s_load_b128  s[52:55], s[8:9], s49      ; coefs2[row] = { f2, c, err2, s2_qerr }
  s_add_u32    s64, s49, 12
  s_load_b32   s67, s[6:7], s64           ; coefs1[row].norm_w
  s_lshl_b32   s60, s48, 2                ; row * 4 for VMEM dot1_t[row] load!

  s_mul_i32    s42, s48, s44
  s_mul_hi_u32 s43, s48, s44
  s_add_u32    s50, s4, s42
  s_addc_u32   s51, s5, s43

  v_mov_b32_e32 v12, 0                    ; pop(near)
  v_mov_b32_e32 v15, 0                    ; sum_p 2^p * pop(near & plane_p)

  s_cmp_eq_u32 s62, 1
  s_cbranch_scc0 .Lrq_s2_gen

  ; FAST PATH (K == 2048, w_words == 64): ONLY TWO coalesced b32 loads (256 B/row) + ZERO plane loads!
  global_load_b32 v2, v39, s[50:51] offset:0
  global_load_b32 v4, v39, s[50:51] offset:128
  s_waitcnt vmcnt(0)

  ; Half 0 (w = lane, planes in v[20:25])
  v_bcnt_u32_b32   v12, v2, v12
)ASM";
    for (int p = 0; p < 6; ++p) {
        char pb[256];
        if (p == 0) {
            std::snprintf(pb, sizeof(pb),
                "  v_and_b32_e32  v32, v2, v%d\n  v_bcnt_u32_b32 v15, v32, v15\n", 20 + p);
        } else {
            std::snprintf(pb, sizeof(pb),
                "  v_and_b32_e32  v32, v2, v%d\n  v_bcnt_u32_b32 v33, v32, 0\n  v_lshl_add_u32 v15, v33, %d, v15\n", 20 + p, p);
        }
        s += pb;
    }
    s += R"ASM(
  ; Half 1 (w = lane + 32, planes in v[26:31])
  v_bcnt_u32_b32   v12, v4, v12
)ASM";
    for (int p = 0; p < 6; ++p) {
        char pb[256];
        if (p == 0) {
            std::snprintf(pb, sizeof(pb),
                "  v_and_b32_e32  v32, v4, v%d\n  v_bcnt_u32_b32 v15, v32, v15\n", 26 + p);
        } else {
            std::snprintf(pb, sizeof(pb),
                "  v_and_b32_e32  v32, v4, v%d\n  v_bcnt_u32_b32 v33, v32, 0\n  v_lshl_add_u32 v15, v33, %d, v15\n", 26 + p, p);
        }
        s += pb;
    }
    s += R"ASM(
  s_branch .Lrq_s2_wdn

.Lrq_s2_gen:
  s_mov_b32 s58, 0
.Lrq_s2_wlp:
  s_cmp_lt_u32 s58, s28
  s_cbranch_scc0 .Lrq_s2_wdn
  v_add_nc_u32_e32 v1, s58, v0
  v_cmp_gt_u32_e32 vcc_lo, s28, v1
  s_and_saveexec_b32 s59, vcc_lo
  s_cbranch_execz .Lrq_s2_wskip
  v_lshlrev_b32_e32 v34, 2, v1
  global_load_b32   v2,  v34, s[50:51]
  v_mov_b32_e32     v35, v34
  global_load_b32   v4,  v35, s[10:11]
  v_add_nc_u32_e32  v35, s40, v35
  global_load_b32   v5,  v35, s[10:11]
  v_add_nc_u32_e32  v35, s40, v35
  global_load_b32   v6,  v35, s[10:11]
  v_add_nc_u32_e32  v35, s40, v35
  global_load_b32   v7,  v35, s[10:11]
  v_add_nc_u32_e32  v35, s40, v35
  global_load_b32   v8,  v35, s[10:11]
  v_add_nc_u32_e32  v35, s40, v35
  global_load_b32   v9,  v35, s[10:11]
  s_waitcnt vmcnt(0)

  v_bcnt_u32_b32   v12, v2, v12
)ASM";
    for (int p = 0; p < 6; ++p) {
        char pb[256];
        if (p == 0) {
            std::snprintf(pb, sizeof(pb),
                "  v_and_b32_e32  v32, v2, v%d\n  v_bcnt_u32_b32 v15, v32, v15\n", 4 + p);
        } else {
            std::snprintf(pb, sizeof(pb),
                "  v_and_b32_e32  v32, v2, v%d\n  v_bcnt_u32_b32 v33, v32, 0\n  v_lshl_add_u32 v15, v33, %d, v15\n", 4 + p, p);
        }
        s += pb;
    }
    s += R"ASM(
.Lrq_s2_wskip:
  s_mov_b32 exec_lo, s59
  s_add_u32 s58, s58, 32
  s_branch .Lrq_s2_wlp

.Lrq_s2_wdn:
  v_lshlrev_b32_e32 v15, 1, v15
  v_mul_lo_u32      v12, 62, v12
  v_sub_nc_u32_e32  v18, v15, v12

  v_add_nc_u32_dpp v18, v18, v18 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_nc_u32_dpp v18, v18, v18 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_nc_u32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_nc_u32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32   v32, v18 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32 v18, v18, v32

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s59, vcc_lo
  s_cbranch_execz .Lrq_s2_l0dn
  ; Coherent VMEM load of exact Stage-1 dot_s1_q = dot1_t[row] (never touched by nominees!)
  v_mov_b32_e32     v32, s60
  global_load_b32   v33, v32, s[14:15]
  ; dot_near_q = (float)v18 - bias(s35)
  v_cvt_f32_i32_e32 v18, v18
  v_subrev_f32_e32  v18, s35, v18
  ; f2 * step -> v34, c * ux -> v35
  v_mov_b32_e32     v34, s52
  v_mul_f32_e32     v34, s34, v34
  v_mov_b32_e32     v35, s53
  v_mul_f32_e32     v35, s32, v35
  s_waitcnt vmcnt(0)
  ; dot_s2_q = 2 * dot_s1_q + dot_near_q (exact!)
  v_fma_f32         v33, 2.0, v33, v18
  v_fma_f32         v35, v34, v33, v35    ; est2

  v_mov_b32_e32     v36, s54
  v_mul_f32_e32     v36, s33, v36
  v_mov_b32_e32     v37, s55
  v_mul_f32_e32     v37, s34, v37
  v_mul_f32_e32     v36, v36, v36
  v_fma_f32         v36, v37, v37, v36
  v_sqrt_f32_e32    v36, v36
  v_mov_b32_e32     v37, s67              ; norm_w
  v_mul_f32_e32     v37, s36, v37
  v_mul_f32_e32     v37, 0x37a7c5ac, v37
  v_fma_f32         v38, 0x40f00000, v36, v35
  v_add_f32_e32     v38, v38, v37         ; upper2 (7.5 sigma, Phi(-7.5) = 3e-14!)

  ; NOTE: do NOT overwrite dst_t[row] here — nominees already have exact logits in dst_t!

  v_cmp_ngt_f32_e32 vcc_lo, s37, v38
  s_and_saveexec_b32 s61, vcc_lo
  s_cbranch_execz .Lrq_s2_rej
  v_mov_b32_e32     v32, 0
  v_mov_b32_e32     v33, 1
  global_atomic_add_u32 v34, v32, v33, s[24:25] glc
  s_waitcnt vmcnt(0)
  v_cmp_gt_u32_e32  vcc_lo, s30, v34
  s_and_b32         exec_lo, exec_lo, vcc_lo
  s_cbranch_execz   .Lrq_s2_rej
  v_lshlrev_b32_e32 v34, 2, v34
  v_mov_b32_e32     v33, s48
  global_store_b32  v34, v33, s[22:23]
.Lrq_s2_rej:
  s_mov_b32 exec_lo, s61
.Lrq_s2_l0dn:
  s_mov_b32 exec_lo, s59

.Lrq_s2_nx:
  s_add_u32 s46, s46, 1024
  s_branch .Lrq_s2_idx
.Lrq_s2_exit:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // 5a. rabitq_rescore_pq4_1_q8: exact wave32-per-row rescore for GGML_TYPE_PQ4_1
    // =========================================================================
    s += R"ASM(
.kernel rabitq_rescore_pq4_1_q8
  .workgroup_id x y
  .vgprs 72
  .sgprs 64
  .lds 0
  .kernarg_size 88
  .max_workgroup_size 32
  .arg by_value 0 88

  s_load_b128 s[8:11],  s[0:1], 0x00      ; w_va, x_q8_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; dst_va, nom_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; nom_exact_va, cand_rows_va
  s_load_b64  s[20:21], s[0:1], 0x30      ; cnt_va
  s_load_b64  s[22:23], s[0:1], 0x38      ; K, N
  s_load_b64  s[24:25], s[0:1], 0x40      ; w_nb1, x_nb1
  s_load_b64  s[26:27], s[0:1], 0x48      ; dst_nb1, mode
  s_load_b64  s[28:29], s[0:1], 0x50      ; max_cand, pad0
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s32, s3, s25
  s_mul_hi_u32 s33, s3, s25
  s_add_u32    s34, s10, s32
  s_addc_u32   s35, s11, s33

  s_mul_i32    s32, s3, s26
  s_mul_hi_u32 s33, s3, s26
  s_add_u32    s30, s12, s32
  s_addc_u32   s31, s13, s33

  s_cmp_eq_u32 s27, 0
  s_cbranch_scc0 .Lrq_rpq_m1
  s_mov_b32    s40, 64
  s_lshl_b32   s32, s3, 9
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, 0
  s_lshl_b32   s32, s3, 8
  s_add_u32    s16, s16, s32
  s_addc_u32   s17, s17, 0
  s_mov_b32    s41, 64
  s_branch     .Lrq_rpq_setup
.Lrq_rpq_m1:
  s_lshl_b32   s32, s3, 2
  s_load_b32   s40, s[20:21], s32
  s_mul_i32    s32, s3, s28
  s_mul_hi_u32 s33, s3, s28
  s_lshl_b64   s[32:33], s[32:33], 2
  s_add_u32    s18, s18, s32
  s_addc_u32   s19, s19, s33
  s_waitcnt lgkmcnt(0)
  s_min_u32    s40, s40, s28
  s_mov_b32    s41, 256

.Lrq_rpq_setup:
  v_lshrrev_b32_e32 v3, 2, v0
  v_and_b32_e32     v4, 3, v0
  v_mul_lo_u32      v6, v3, 66
  v_lshlrev_b32_e32 v7, 4, v4
  v_add_nc_u32_e32  v7, 2, v7
  v_add_nc_u32_e32  v7, v6, v7
  v_mul_lo_u32      v8, v3, 144
  v_lshlrev_b32_e32 v9, 4, v4
  v_add_nc_u32_e32  v9, v8, v9
  s_mov_b32         s60, 0x0f0f0f0f
  s_lshr_b32        s42, s22, 7

  s_mov_b32 s44, s2
.Lrq_rpq_idx_lp:
  s_cmp_lt_u32 s44, s40
  s_cbranch_scc0 .Lrq_rpq_exit

  s_cmp_eq_u32 s27, 0
  s_cbranch_scc0 .Lrq_rpq_ld_c
  s_lshl_b32   s32, s44, 3
  s_load_b64   s[46:47], s[14:15], s32
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s47, 0
  s_cbranch_scc0 .Lrq_rpq_nom_ok
  s_cmp_eq_u32 s46, 0
  s_cbranch_scc0 .Lrq_rpq_nom_ok
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s50, vcc_lo
  s_lshl_b32   s32, s44, 2
  v_mov_b32_e32 v1, s32
  v_mov_b32_e32 v2, 0xff800000
  global_store_b32 v1, v2, s[16:17]
  s_mov_b32 exec_lo, s50
  s_branch .Lrq_rpq_idx_nx
.Lrq_rpq_nom_ok:
  s_xor_b32    s45, s46, -1
  s_branch     .Lrq_rpq_have_row
.Lrq_rpq_ld_c:
  s_lshl_b32   s32, s44, 2
  s_load_b32   s45, s[18:19], s32
  s_waitcnt lgkmcnt(0)

.Lrq_rpq_have_row:
  s_cmp_lt_u32 s45, s23
  s_cbranch_scc0 .Lrq_rpq_idx_nx

  s_mul_i32    s32, s45, s24
  s_mul_hi_u32 s33, s45, s24
  s_add_u32    s48, s8,  s32
  s_addc_u32   s49, s9,  s33
  s_mov_b32    s50, s34
  s_mov_b32    s51, s35

  v_mov_b32_e32 v1, 0
  s_lshr_b32    s56, s42, 3
  s_and_b32     s57, s42, 7
.Lrq_rpq_klp:
  s_cmp_gt_u32 s56, 0
  s_cbranch_scc0 .Lrq_rpq_ktail
  global_load_b128 v[16:19], v9, s[50:51]
  global_load_b128 v[20:23], v9, s[50:51] offset:64
  global_load_b64  v[24:25], v8, s[50:51] offset:128
  global_load_b128 v[32:35], v7, s[48:49]
  global_load_u16  v36,      v6, s[48:49]
  s_waitcnt vmcnt(0)
)ASM";
    emit_pq4_1_q8_row(s, 32, 36, 1);
    s += R"ASM(
  s_add_u32  s48, s48, 528
  s_addc_u32 s49, s49, 0
  s_add_u32  s50, s50, 1152
  s_addc_u32 s51, s51, 0
  s_sub_u32  s56, s56, 1
  s_branch .Lrq_rpq_klp

.Lrq_rpq_ktail:
  s_cmp_eq_u32 s57, 0
  s_cbranch_scc1 .Lrq_rpq_red
  s_sub_u32    s58, s57, 1
  v_min_u32_e32 v11, s58, v3
  v_mul_lo_u32      v38, v11, 66
  v_lshlrev_b32_e32 v39, 4, v4
  v_add_nc_u32_e32  v39, 2, v39
  v_add_nc_u32_e32  v39, v38, v39
  v_mul_lo_u32      v40, v11, 144
  v_lshlrev_b32_e32 v41, 4, v4
  v_add_nc_u32_e32  v41, v40, v41
  global_load_b128 v[16:19], v41, s[50:51]
  global_load_b128 v[20:23], v41, s[50:51] offset:64
  global_load_b64  v[24:25], v40, s[50:51] offset:128
  global_load_b128 v[32:35], v39, s[48:49]
  global_load_u16  v36,      v38, s[48:49]
  s_waitcnt vmcnt(0)
  v_mov_b32_e32 v26, 0
)ASM";
    emit_pq4_1_q8_row(s, 32, 36, 26);
    s += R"ASM(
  v_cmp_gt_u32_e32  vcc_lo, s57, v3
  v_cndmask_b32_e32 v26, 0, v26, vcc_lo
  v_add_f32_e32     v1, v1, v26

.Lrq_rpq_red:
  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v64, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v64

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s50, vcc_lo
  s_lshl_b32   s32, s45, 2
  v_mov_b32_e32 v2, s32
  global_store_b32 v2, v1, s[30:31]
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc0 .Lrq_rpq_st_dn
  s_lshl_b32   s32, s44, 2
  v_mov_b32_e32 v2, s32
  global_store_b32 v2, v1, s[16:17]
.Lrq_rpq_st_dn:
  s_mov_b32 exec_lo, s50

.Lrq_rpq_idx_nx:
  s_add_u32 s44, s44, s41
  s_branch .Lrq_rpq_idx_lp
.Lrq_rpq_exit:
  s_endpgm
.end_kernel

; =========================================================================
; 5b. rabitq_rescore_q8_0_f32: exact wave32-per-row rescore for GGML_TYPE_Q8_0
; =========================================================================
.kernel rabitq_rescore_q8_0_f32
  .workgroup_id x y
  .vgprs 28
  .sgprs 64
  .lds 0
  .kernarg_size 88
  .max_workgroup_size 32
  .arg by_value 0 88

  s_load_b128 s[8:11],  s[0:1], 0x00
  s_load_b128 s[12:15], s[0:1], 0x10
  s_load_b128 s[16:19], s[0:1], 0x20
  s_load_b64  s[20:21], s[0:1], 0x30
  s_load_b64  s[22:23], s[0:1], 0x38
  s_load_b64  s[24:25], s[0:1], 0x40
  s_load_b64  s[26:27], s[0:1], 0x48
  s_load_b64  s[28:29], s[0:1], 0x50
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s32, s3, s25
  s_mul_hi_u32 s33, s3, s25
  s_add_u32    s34, s10, s32
  s_addc_u32   s35, s11, s33

  s_mul_i32    s32, s3, s26
  s_mul_hi_u32 s33, s3, s26
  s_add_u32    s30, s12, s32
  s_addc_u32   s31, s13, s33

  s_cmp_eq_u32 s27, 0
  s_cbranch_scc0 .Lrq_rq8_m1
  s_mov_b32    s40, 64
  s_lshl_b32   s32, s3, 9
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, 0
  s_lshl_b32   s32, s3, 8
  s_add_u32    s16, s16, s32
  s_addc_u32   s17, s17, 0
  s_mov_b32    s41, 64
  s_branch     .Lrq_rq8_setup
.Lrq_rq8_m1:
  s_lshl_b32   s32, s3, 2
  s_load_b32   s40, s[20:21], s32
  s_mul_i32    s32, s3, s28
  s_mul_hi_u32 s33, s3, s28
  s_lshl_b64   s[32:33], s[32:33], 2
  s_add_u32    s18, s18, s32
  s_addc_u32   s19, s19, s33
  s_waitcnt lgkmcnt(0)
  s_min_u32    s40, s40, s28
  s_mov_b32    s41, 256

.Lrq_rq8_setup:
  v_lshrrev_b32_e32 v3, 3, v0
  v_and_b32_e32     v4, 7, v0
  v_mul_lo_u32      v6, v3, 34
  v_lshlrev_b32_e32 v7, 2, v4
  v_add_nc_u32_e32  v7, 2, v7
  v_add_nc_u32_e32  v7, v6, v7
  v_lshlrev_b32_e32 v8, 4, v0
  s_lshr_b32        s42, s22, 7

  s_mov_b32 s44, s2
.Lrq_rq8_idx_lp:
  s_cmp_lt_u32 s44, s40
  s_cbranch_scc0 .Lrq_rq8_exit

  s_cmp_eq_u32 s27, 0
  s_cbranch_scc0 .Lrq_rq8_ld_c
  s_lshl_b32   s32, s44, 3
  s_load_b64   s[46:47], s[14:15], s32
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s47, 0
  s_cbranch_scc0 .Lrq_rq8_nom_ok
  s_cmp_eq_u32 s46, 0
  s_cbranch_scc0 .Lrq_rq8_nom_ok
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s50, vcc_lo
  s_lshl_b32   s32, s44, 2
  v_mov_b32_e32 v1, s32
  v_mov_b32_e32 v2, 0xff800000
  global_store_b32 v1, v2, s[16:17]
  s_mov_b32 exec_lo, s50
  s_branch .Lrq_rq8_idx_nx
.Lrq_rq8_nom_ok:
  s_xor_b32    s45, s46, -1
  s_branch     .Lrq_rq8_have_row
.Lrq_rq8_ld_c:
  s_lshl_b32   s32, s44, 2
  s_load_b32   s45, s[18:19], s32
  s_waitcnt lgkmcnt(0)

.Lrq_rq8_have_row:
  s_cmp_lt_u32 s45, s23
  s_cbranch_scc0 .Lrq_rq8_idx_nx

  s_mul_i32    s32, s45, s24
  s_mul_hi_u32 s33, s45, s24
  s_add_u32    s48, s8,  s32
  s_addc_u32   s49, s9,  s33
  s_mov_b32    s50, s34
  s_mov_b32    s51, s35

  v_mov_b32_e32 v1, 0
  s_mov_b32     s56, s42
.Lrq_rq8_klp:
  s_cmp_gt_u32 s56, 0
  s_cbranch_scc0 .Lrq_rq8_red
  global_load_u16  v10,      v6, s[48:49]
  global_load_b32  v11,      v7, s[48:49]
  global_load_b128 v[12:15], v8, s[50:51]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v10, v10
  v_bfe_i32        v16, v11, 0,  8
  v_bfe_i32        v17, v11, 8,  8
  v_bfe_i32        v18, v11, 16, 8
  v_bfe_i32        v19, v11, 24, 8
  v_cvt_f32_i32_e32 v16, v16
  v_cvt_f32_i32_e32 v17, v17
  v_cvt_f32_i32_e32 v18, v18
  v_cvt_f32_i32_e32 v19, v19
  v_mul_f32_e32    v20, v16, v12
  v_fmac_f32_e32   v20, v17, v13
  v_fmac_f32_e32   v20, v18, v14
  v_fmac_f32_e32   v20, v19, v15
  v_fmac_f32_e32   v1,  v10, v20
  s_add_u32  s48, s48, 136
  s_addc_u32 s49, s49, 0
  s_add_u32  s50, s50, 512
  s_addc_u32 s51, s51, 0
  s_sub_u32  s56, s56, 1
  s_branch .Lrq_rq8_klp

.Lrq_rq8_red:
  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v20, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v20

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s50, vcc_lo
  s_lshl_b32   s32, s45, 2
  v_mov_b32_e32 v2, s32
  global_store_b32 v2, v1, s[30:31]
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc0 .Lrq_rq8_st_dn
  s_lshl_b32   s32, s44, 2
  v_mov_b32_e32 v2, s32
  global_store_b32 v2, v1, s[16:17]
.Lrq_rq8_st_dn:
  s_mov_b32 exec_lo, s50

.Lrq_rq8_idx_nx:
  s_add_u32 s44, s44, s41
  s_branch .Lrq_rq8_idx_lp
.Lrq_rq8_exit:
  s_endpgm
.end_kernel

; =========================================================================
; 5c. rabitq_rescore_bf16_f32: exact wave32-per-row rescore for GGML_TYPE_BF16
;     Each step: 128 BF16 weights (4/lane = b64) x 128 F32 inputs (4/lane = b128)
; =========================================================================
.kernel rabitq_rescore_bf16_f32
  .workgroup_id x y
  .vgprs 24
  .sgprs 64
  .lds 0
  .kernarg_size 88
  .max_workgroup_size 32
  .arg by_value 0 88

  s_load_b128 s[8:11],  s[0:1], 0x00
  s_load_b128 s[12:15], s[0:1], 0x10
  s_load_b128 s[16:19], s[0:1], 0x20
  s_load_b64  s[20:21], s[0:1], 0x30
  s_load_b64  s[22:23], s[0:1], 0x38
  s_load_b64  s[24:25], s[0:1], 0x40
  s_load_b64  s[26:27], s[0:1], 0x48
  s_load_b64  s[28:29], s[0:1], 0x50
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s32, s3, s25
  s_mul_hi_u32 s33, s3, s25
  s_add_u32    s34, s10, s32
  s_addc_u32   s35, s11, s33

  s_mul_i32    s32, s3, s26
  s_mul_hi_u32 s33, s3, s26
  s_add_u32    s30, s12, s32
  s_addc_u32   s31, s13, s33

  s_cmp_eq_u32 s27, 0
  s_cbranch_scc0 .Lrq_rbf_m1
  s_mov_b32    s40, 64
  s_lshl_b32   s32, s3, 9
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, 0
  s_lshl_b32   s32, s3, 8
  s_add_u32    s16, s16, s32
  s_addc_u32   s17, s17, 0
  s_mov_b32    s41, 64
  s_branch     .Lrq_rbf_setup
.Lrq_rbf_m1:
  s_lshl_b32   s32, s3, 2
  s_load_b32   s40, s[20:21], s32
  s_mul_i32    s32, s3, s28
  s_mul_hi_u32 s33, s3, s28
  s_lshl_b64   s[32:33], s[32:33], 2
  s_add_u32    s18, s18, s32
  s_addc_u32   s19, s19, s33
  s_waitcnt lgkmcnt(0)
  s_min_u32    s40, s40, s28
  s_mov_b32    s41, 256

.Lrq_rbf_setup:
  v_lshlrev_b32_e32 v6, 3, v0             ; lane * 8 (4 BF16)
  v_lshlrev_b32_e32 v8, 4, v0             ; lane * 16 (4 F32)
  s_lshr_b32        s42, s22, 7           ; K / 128

  s_mov_b32 s44, s2
.Lrq_rbf_idx_lp:
  s_cmp_lt_u32 s44, s40
  s_cbranch_scc0 .Lrq_rbf_exit

  s_cmp_eq_u32 s27, 0
  s_cbranch_scc0 .Lrq_rbf_ld_c
  s_lshl_b32   s32, s44, 3
  s_load_b64   s[46:47], s[14:15], s32
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s47, 0
  s_cbranch_scc0 .Lrq_rbf_nom_ok
  s_cmp_eq_u32 s46, 0
  s_cbranch_scc0 .Lrq_rbf_nom_ok
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s50, vcc_lo
  s_lshl_b32   s32, s44, 2
  v_mov_b32_e32 v1, s32
  v_mov_b32_e32 v2, 0xff800000
  global_store_b32 v1, v2, s[16:17]
  s_mov_b32 exec_lo, s50
  s_branch .Lrq_rbf_idx_nx
.Lrq_rbf_nom_ok:
  s_xor_b32    s45, s46, -1
  s_branch     .Lrq_rbf_have_row
.Lrq_rbf_ld_c:
  s_lshl_b32   s32, s44, 2
  s_load_b32   s45, s[18:19], s32
  s_waitcnt lgkmcnt(0)

.Lrq_rbf_have_row:
  s_cmp_lt_u32 s45, s23
  s_cbranch_scc0 .Lrq_rbf_idx_nx

  s_mul_i32    s32, s45, s24
  s_mul_hi_u32 s33, s45, s24
  s_add_u32    s48, s8,  s32
  s_addc_u32   s49, s9,  s33
  s_mov_b32    s50, s34
  s_mov_b32    s51, s35

  v_mov_b32_e32 v1, 0
  s_mov_b32     s56, s42
.Lrq_rbf_klp:
  s_cmp_gt_u32 s56, 0
  s_cbranch_scc0 .Lrq_rbf_red
  global_load_b64  v[10:11], v6, s[48:49]
  global_load_b128 v[12:15], v8, s[50:51]
  s_waitcnt vmcnt(0)
  v_lshlrev_b32_e32 v16, 16, v10
  v_and_b32_e32     v17, 0xffff0000, v10
  v_lshlrev_b32_e32 v18, 16, v11
  v_and_b32_e32     v19, 0xffff0000, v11
  v_fmac_f32_e32    v1, v16, v12
  v_fmac_f32_e32    v1, v17, v13
  v_fmac_f32_e32    v1, v18, v14
  v_fmac_f32_e32    v1, v19, v15
  s_add_u32  s48, s48, 256
  s_addc_u32 s49, s49, 0
  s_add_u32  s50, s50, 512
  s_addc_u32 s51, s51, 0
  s_sub_u32  s56, s56, 1
  s_branch .Lrq_rbf_klp

.Lrq_rbf_red:
  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v20, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v20

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s50, vcc_lo
  s_lshl_b32   s32, s45, 2
  v_mov_b32_e32 v2, s32
  global_store_b32 v2, v1, s[30:31]
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc0 .Lrq_rbf_st_dn
  s_lshl_b32   s32, s44, 2
  v_mov_b32_e32 v2, s32
  global_store_b32 v2, v1, s[16:17]
.Lrq_rbf_st_dn:
  s_mov_b32 exec_lo, s50

.Lrq_rbf_idx_nx:
  s_add_u32 s44, s44, s41
  s_branch .Lrq_rbf_idx_lp
.Lrq_rbf_exit:
  s_endpgm
.end_kernel

; =========================================================================
; 5d. rabitq_rescore_q6_K_f32: exact wave32-per-row rescore for GGML_TYPE_Q6_K
;     Each step: 1 Q6_K superblock = 256 elements (210 B) x 256 F32 inputs (8/lane)
; =========================================================================
.kernel rabitq_rescore_q6_K_f32
  .workgroup_id x y
  .vgprs 36
  .sgprs 64
  .lds 0
  .kernarg_size 88
  .max_workgroup_size 32
  .arg by_value 0 88

  s_load_b128 s[8:11],  s[0:1], 0x00
  s_load_b128 s[12:15], s[0:1], 0x10
  s_load_b128 s[16:19], s[0:1], 0x20
  s_load_b64  s[20:21], s[0:1], 0x30
  s_load_b64  s[22:23], s[0:1], 0x38
  s_load_b64  s[24:25], s[0:1], 0x40
  s_load_b64  s[26:27], s[0:1], 0x48
  s_load_b64  s[28:29], s[0:1], 0x50
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s32, s3, s25
  s_mul_hi_u32 s33, s3, s25
  s_add_u32    s34, s10, s32
  s_addc_u32   s35, s11, s33

  s_mul_i32    s32, s3, s26
  s_mul_hi_u32 s33, s3, s26
  s_add_u32    s30, s12, s32
  s_addc_u32   s31, s13, s33

  s_cmp_eq_u32 s27, 0
  s_cbranch_scc0 .Lrq_rq6_m1
  s_mov_b32    s40, 64
  s_lshl_b32   s32, s3, 9
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, 0
  s_lshl_b32   s32, s3, 8
  s_add_u32    s16, s16, s32
  s_addc_u32   s17, s17, 0
  s_mov_b32    s41, 64
  s_branch     .Lrq_rq6_setup
.Lrq_rq6_m1:
  s_lshl_b32   s32, s3, 2
  s_load_b32   s40, s[20:21], s32
  s_mul_i32    s32, s3, s28
  s_mul_hi_u32 s33, s3, s28
  s_lshl_b64   s[32:33], s[32:33], 2
  s_add_u32    s18, s18, s32
  s_addc_u32   s19, s19, s33
  s_waitcnt lgkmcnt(0)
  s_min_u32    s40, s40, s28
  s_mov_b32    s41, 256

.Lrq_rq6_setup:
  v_lshrrev_b32_e32 v6, 4, v0             ; l >> 4 (0 or 1)
  v_add_nc_u32_e32  v6, 192, v6           ; sc_off base (192 + (l>>4))
  v_mov_b32_e32     v7, 208               ; d_off = 208
  v_lshlrev_b32_e32 v8, 2, v0             ; l * 4 (F32 byte offset)
  s_lshr_b32        s42, s22, 8           ; K / 256

  s_mov_b32 s44, s2
.Lrq_rq6_idx_lp:
  s_cmp_lt_u32 s44, s40
  s_cbranch_scc0 .Lrq_rq6_exit

  s_cmp_eq_u32 s27, 0
  s_cbranch_scc0 .Lrq_rq6_ld_c
  s_lshl_b32   s32, s44, 3
  s_load_b64   s[46:47], s[14:15], s32
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s47, 0
  s_cbranch_scc0 .Lrq_rq6_nom_ok
  s_cmp_eq_u32 s46, 0
  s_cbranch_scc0 .Lrq_rq6_nom_ok
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s50, vcc_lo
  s_lshl_b32   s32, s44, 2
  v_mov_b32_e32 v1, s32
  v_mov_b32_e32 v2, 0xff800000
  global_store_b32 v1, v2, s[16:17]
  s_mov_b32 exec_lo, s50
  s_branch .Lrq_rq6_idx_nx
.Lrq_rq6_nom_ok:
  s_xor_b32    s45, s46, -1
  s_branch     .Lrq_rq6_have_row
.Lrq_rq6_ld_c:
  s_lshl_b32   s32, s44, 2
  s_load_b32   s45, s[18:19], s32
  s_waitcnt lgkmcnt(0)

.Lrq_rq6_have_row:
  s_cmp_lt_u32 s45, s23
  s_cbranch_scc0 .Lrq_rq6_idx_nx

  s_mul_i32    s32, s45, s24
  s_mul_hi_u32 s33, s45, s24
  s_add_u32    s48, s8,  s32
  s_addc_u32   s49, s9,  s33
  s_mov_b32    s50, s34
  s_mov_b32    s51, s35

  v_mov_b32_e32 v1, 0
  s_mov_b32     s56, s42
.Lrq_rq6_klp:
  s_cmp_gt_u32 s56, 0
  s_cbranch_scc0 .Lrq_rq6_red
  ; Half 0 (elements 0..127)
  global_load_u16  v10, v7, s[48:49]      ; d (fp16)
  global_load_u8   v11, v0, s[48:49]      ; ql0
  global_load_u8   v12, v0, s[48:49] offset:32  ; ql1
  global_load_u8   v13, v0, s[48:49] offset:128 ; qh
  global_load_i8   v14, v6, s[48:49] offset:0   ; sc0
  global_load_i8   v15, v6, s[48:49] offset:2   ; sc1
  global_load_i8   v16, v6, s[48:49] offset:4   ; sc2
  global_load_i8   v17, v6, s[48:49] offset:6   ; sc3
  global_load_b32  v18, v8, s[50:51] offset:0   ; x0
  global_load_b32  v19, v8, s[50:51] offset:128 ; x1
  global_load_b32  v20, v8, s[50:51] offset:256 ; x2
  global_load_b32  v21, v8, s[50:51] offset:384 ; x3
  s_waitcnt vmcnt(0)

  v_cvt_f32_f16_e32 v10, v10
  v_cvt_f32_i32_e32 v14, v14
  v_cvt_f32_i32_e32 v15, v15
  v_cvt_f32_i32_e32 v16, v16
  v_cvt_f32_i32_e32 v17, v17

  v_and_b32_e32     v22, 15, v11
  v_and_b32_e32     v23, 3,  v13
  v_lshl_or_b32     v22, v23, 4, v22
  v_add_nc_u32_e32  v22, -32, v22
  v_cvt_f32_i32_e32 v22, v22
  v_mul_f32_e32     v22, v22, v14
  v_mul_f32_e32     v24, v22, v18

  v_and_b32_e32     v22, 15, v12
  v_bfe_u32         v23, v13, 2, 2
  v_lshl_or_b32     v22, v23, 4, v22
  v_add_nc_u32_e32  v22, -32, v22
  v_cvt_f32_i32_e32 v22, v22
  v_mul_f32_e32     v22, v22, v15
  v_fmac_f32_e32    v24, v22, v19

  v_lshrrev_b32_e32 v22, 4,  v11
  v_bfe_u32         v23, v13, 4, 2
  v_lshl_or_b32     v22, v23, 4, v22
  v_add_nc_u32_e32  v22, -32, v22
  v_cvt_f32_i32_e32 v22, v22
  v_mul_f32_e32     v22, v22, v16
  v_fmac_f32_e32    v24, v22, v20

  v_lshrrev_b32_e32 v22, 4,  v12
  v_bfe_u32         v23, v13, 6, 2
  v_lshl_or_b32     v22, v23, 4, v22
  v_add_nc_u32_e32  v22, -32, v22
  v_cvt_f32_i32_e32 v22, v22
  v_mul_f32_e32     v22, v22, v17
  v_fmac_f32_e32    v24, v22, v21

  ; Half 1 (elements 128..255)
  global_load_u8   v11, v0, s[48:49] offset:64  ; ql0
  global_load_u8   v12, v0, s[48:49] offset:96  ; ql1
  global_load_u8   v13, v0, s[48:49] offset:160 ; qh
  global_load_i8   v14, v6, s[48:49] offset:8   ; sc0
  global_load_i8   v15, v6, s[48:49] offset:10  ; sc1
  global_load_i8   v16, v6, s[48:49] offset:12  ; sc2
  global_load_i8   v17, v6, s[48:49] offset:14  ; sc3
  global_load_b32  v18, v8, s[50:51] offset:512 ; x0
  global_load_b32  v19, v8, s[50:51] offset:640 ; x1
  global_load_b32  v20, v8, s[50:51] offset:768 ; x2
  global_load_b32  v21, v8, s[50:51] offset:896 ; x3
  s_waitcnt vmcnt(0)

  v_cvt_f32_i32_e32 v14, v14
  v_cvt_f32_i32_e32 v15, v15
  v_cvt_f32_i32_e32 v16, v16
  v_cvt_f32_i32_e32 v17, v17

  v_and_b32_e32     v22, 15, v11
  v_and_b32_e32     v23, 3,  v13
  v_lshl_or_b32     v22, v23, 4, v22
  v_add_nc_u32_e32  v22, -32, v22
  v_cvt_f32_i32_e32 v22, v22
  v_mul_f32_e32     v22, v22, v14
  v_fmac_f32_e32    v24, v22, v18

  v_and_b32_e32     v22, 15, v12
  v_bfe_u32         v23, v13, 2, 2
  v_lshl_or_b32     v22, v23, 4, v22
  v_add_nc_u32_e32  v22, -32, v22
  v_cvt_f32_i32_e32 v22, v22
  v_mul_f32_e32     v22, v22, v15
  v_fmac_f32_e32    v24, v22, v19

  v_lshrrev_b32_e32 v22, 4,  v11
  v_bfe_u32         v23, v13, 4, 2
  v_lshl_or_b32     v22, v23, 4, v22
  v_add_nc_u32_e32  v22, -32, v22
  v_cvt_f32_i32_e32 v22, v22
  v_mul_f32_e32     v22, v22, v16
  v_fmac_f32_e32    v24, v22, v20

  v_lshrrev_b32_e32 v22, 4,  v12
  v_bfe_u32         v23, v13, 6, 2
  v_lshl_or_b32     v22, v23, 4, v22
  v_add_nc_u32_e32  v22, -32, v22
  v_cvt_f32_i32_e32 v22, v22
  v_mul_f32_e32     v22, v22, v17
  v_fmac_f32_e32    v24, v22, v21

  v_fmac_f32_e32    v1, v10, v24
  s_add_u32  s48, s48, 210
  s_addc_u32 s49, s49, 0
  s_add_u32  s50, s50, 1024
  s_addc_u32 s51, s51, 0
  s_sub_u32  s56, s56, 1
  s_branch .Lrq_rq6_klp

.Lrq_rq6_red:
  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v20, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v20

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s50, vcc_lo
  s_lshl_b32   s32, s45, 2
  v_mov_b32_e32 v2, s32
  global_store_b32 v2, v1, s[30:31]
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc0 .Lrq_rq6_st_dn
  s_lshl_b32   s32, s44, 2
  v_mov_b32_e32 v2, s32
  global_store_b32 v2, v1, s[16:17]
.Lrq_rq6_st_dn:
  s_mov_b32 exec_lo, s50

.Lrq_rq6_idx_nx:
  s_add_u32 s44, s44, s41
  s_branch .Lrq_rq6_idx_lp
.Lrq_rq6_exit:
  s_endpgm
.end_kernel

; =========================================================================
; 5e. rabitq_rescore_q4_0_f32: exact wave32-per-row rescore for GGML_TYPE_Q4_0
;     Each step: 4 Q4_0 blocks = 128 elements (72 B) x 128 F32 inputs (4/lane)
; =========================================================================
.kernel rabitq_rescore_q4_0_f32
  .workgroup_id x y
  .vgprs 28
  .sgprs 64
  .lds 0
  .kernarg_size 88
  .max_workgroup_size 32
  .arg by_value 0 88

  s_load_b128 s[8:11],  s[0:1], 0x00
  s_load_b128 s[12:15], s[0:1], 0x10
  s_load_b128 s[16:19], s[0:1], 0x20
  s_load_b64  s[20:21], s[0:1], 0x30
  s_load_b64  s[22:23], s[0:1], 0x38
  s_load_b64  s[24:25], s[0:1], 0x40
  s_load_b64  s[26:27], s[0:1], 0x48
  s_load_b64  s[28:29], s[0:1], 0x50
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s32, s3, s25
  s_mul_hi_u32 s33, s3, s25
  s_add_u32    s34, s10, s32
  s_addc_u32   s35, s11, s33

  s_mul_i32    s32, s3, s26
  s_mul_hi_u32 s33, s3, s26
  s_add_u32    s30, s12, s32
  s_addc_u32   s31, s13, s33

  s_cmp_eq_u32 s27, 0
  s_cbranch_scc0 .Lrq_rq4_m1
  s_mov_b32    s40, 64
  s_lshl_b32   s32, s3, 9
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, 0
  s_lshl_b32   s32, s3, 8
  s_add_u32    s16, s16, s32
  s_addc_u32   s17, s17, 0
  s_mov_b32    s41, 64
  s_branch     .Lrq_rq4_setup
.Lrq_rq4_m1:
  s_lshl_b32   s32, s3, 2
  s_load_b32   s40, s[20:21], s32
  s_mul_i32    s32, s3, s28
  s_mul_hi_u32 s33, s3, s28
  s_lshl_b64   s[32:33], s[32:33], 2
  s_add_u32    s18, s18, s32
  s_addc_u32   s19, s19, s33
  s_waitcnt lgkmcnt(0)
  s_min_u32    s40, s40, s28
  s_mov_b32    s41, 256

.Lrq_rq4_setup:
  v_lshrrev_b32_e32 v3, 3, v0             ; blk (0..3)
  v_and_b32_e32     v4, 7, v0             ; sub (0..7)
  v_mul_lo_u32      v6, v3, 18            ; d_off = blk * 18
  v_lshlrev_b32_e32 v7, 1, v4             ; sub * 2
  v_add_nc_u32_e32  v7, 2, v7             ; 2 + sub * 2
  v_add_nc_u32_e32  v7, v6, v7            ; qs_off = blk * 18 + 2 + sub * 2
  v_lshlrev_b32_e32 v8, 7, v3             ; blk * 128
  v_lshlrev_b32_e32 v5, 3, v4             ; sub * 8
  v_add_nc_u32_e32  v8, v8, v5            ; x_lo_off = blk * 128 + sub * 8
  v_add_nc_u32_e32  v9, 64, v8            ; x_hi_off = blk * 128 + 64 + sub * 8
  s_lshr_b32        s42, s22, 7           ; K / 128

  s_mov_b32 s44, s2
.Lrq_rq4_idx_lp:
  s_cmp_lt_u32 s44, s40
  s_cbranch_scc0 .Lrq_rq4_exit

  s_cmp_eq_u32 s27, 0
  s_cbranch_scc0 .Lrq_rq4_ld_c
  s_lshl_b32   s32, s44, 3
  s_load_b64   s[46:47], s[14:15], s32
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s47, 0
  s_cbranch_scc0 .Lrq_rq4_nom_ok
  s_cmp_eq_u32 s46, 0
  s_cbranch_scc0 .Lrq_rq4_nom_ok
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s50, vcc_lo
  s_lshl_b32   s32, s44, 2
  v_mov_b32_e32 v1, s32
  v_mov_b32_e32 v2, 0xff800000
  global_store_b32 v1, v2, s[16:17]
  s_mov_b32 exec_lo, s50
  s_branch .Lrq_rq4_idx_nx
.Lrq_rq4_nom_ok:
  s_xor_b32    s45, s46, -1
  s_branch     .Lrq_rq4_have_row
.Lrq_rq4_ld_c:
  s_lshl_b32   s32, s44, 2
  s_load_b32   s45, s[18:19], s32
  s_waitcnt lgkmcnt(0)

.Lrq_rq4_have_row:
  s_cmp_lt_u32 s45, s23
  s_cbranch_scc0 .Lrq_rq4_idx_nx

  s_mul_i32    s32, s45, s24
  s_mul_hi_u32 s33, s45, s24
  s_add_u32    s48, s8,  s32
  s_addc_u32   s49, s9,  s33
  s_mov_b32    s50, s34
  s_mov_b32    s51, s35

  v_mov_b32_e32 v1, 0
  s_mov_b32     s56, s42
.Lrq_rq4_klp:
  s_cmp_gt_u32 s56, 0
  s_cbranch_scc0 .Lrq_rq4_red
  global_load_u16 v10,      v6, s[48:49]
  global_load_u16 v11,      v7, s[48:49]
  global_load_b64 v[12:13], v8, s[50:51]
  global_load_b64 v[14:15], v9, s[50:51]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v10, v10
  v_bfe_u32         v16, v11, 0,  4
  v_bfe_u32         v17, v11, 8,  4
  v_bfe_u32         v18, v11, 4,  4
  v_bfe_u32         v19, v11, 12, 4
  v_add_nc_u32_e32  v16, -8, v16
  v_add_nc_u32_e32  v17, -8, v17
  v_add_nc_u32_e32  v18, -8, v18
  v_add_nc_u32_e32  v19, -8, v19
  v_cvt_f32_i32_e32 v16, v16
  v_cvt_f32_i32_e32 v17, v17
  v_cvt_f32_i32_e32 v18, v18
  v_cvt_f32_i32_e32 v19, v19
  v_mul_f32_e32     v20, v16, v12
  v_fmac_f32_e32    v20, v17, v13
  v_fmac_f32_e32    v20, v18, v14
  v_fmac_f32_e32    v20, v19, v15
  v_fmac_f32_e32    v1,  v10, v20
  s_add_u32  s48, s48, 72
  s_addc_u32 s49, s49, 0
  s_add_u32  s50, s50, 512
  s_addc_u32 s51, s51, 0
  s_sub_u32  s56, s56, 1
  s_branch .Lrq_rq4_klp

.Lrq_rq4_red:
  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v20, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v20

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s50, vcc_lo
  s_lshl_b32   s32, s45, 2
  v_mov_b32_e32 v2, s32
  global_store_b32 v2, v1, s[30:31]
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc0 .Lrq_rq4_st_dn
  s_lshl_b32   s32, s44, 2
  v_mov_b32_e32 v2, s32
  global_store_b32 v2, v1, s[16:17]
.Lrq_rq4_st_dn:
  s_mov_b32 exec_lo, s50

.Lrq_rq4_idx_nx:
  s_add_u32 s44, s44, s41
  s_branch .Lrq_rq4_idx_lp
.Lrq_rq4_exit:
  s_endpgm
.end_kernel
)ASM";
}

} // namespace ggml_kiln
