#include "llama-statequant.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>

#if defined(__AVX2__) || defined(__F16C__)
#include <immintrin.h>
#endif

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace {

// -----------------------------------------------------------------------------
// IEEE-754 binary16 conversion (exact RNE scalar + F16C/NEON fast paths)
// -----------------------------------------------------------------------------

static inline uint16_t f32_to_f16_scalar(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));

    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp  = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;

    if (exp == 0xFFu) {
        if (mant == 0u) {
            return static_cast<uint16_t>(sign | 0x7C00u); // Inf
        }
        const uint16_t qnan = static_cast<uint16_t>(0x7E00u | (mant >> 13));
        return static_cast<uint16_t>(sign | qnan);
    }

    int32_t unbiased = static_cast<int32_t>(exp) - 127;
    if (unbiased > 15) {
        // Clamp finite overflow to max finite FP16 (65504.0) to avoid Inf poisoning recurrent states
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    if (unbiased < -24) {
        return static_cast<uint16_t>(sign);
    }
    if (unbiased < -14) {
        // Subnormal binary16
        const uint32_t sig   = 0x800000u | mant;
        const uint32_t shift = static_cast<uint32_t>(-14 - unbiased + 13);
        const uint32_t half  = 1u << (shift - 1u);
        const uint32_t mask  = (1u << shift) - 1u;
        uint32_t       res   = sig >> shift;
        const uint32_t rem   = sig & mask;
        if (rem > half || (rem == half && (res & 1u))) {
            ++res;
        }
        return static_cast<uint16_t>(sign | res);
    }

    const uint32_t h_exp  = static_cast<uint32_t>(unbiased + 15);
    const uint32_t h_mant = mant >> 13;
    const uint32_t rem    = mant & 0x1FFFu;
    uint32_t       res    = (h_exp << 10) | h_mant;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) {
        ++res;
        if ((res & 0x7FFFu) >= 0x7C00u) {
            res = 0x7BFFu;
        }
    }
    return static_cast<uint16_t>(sign | res);
}

static inline float f16_to_f32_scalar(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t       bits = 0;

    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t  e = -14;
            while ((m & 0x400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x3FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// Vectorized row helpers
static inline float row_amax_f32(const float * row, uint32_t n) {
    uint32_t i = 0;
    float amax = 0.0f;
#if defined(__AVX2__)
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 vmax = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(row + i));
        vmax = _mm256_max_ps(vmax, v);
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, vmax);
    for (int j = 0; j < 8; ++j) {
        if (tmp[j] > amax) amax = tmp[j];
    }
#endif
    for (; i < n; ++i) {
        const float a = std::fabs(row[i]);
        if (a > amax) amax = a;
    }
    return amax;
}

static inline float row_energy_f32(const float * row, uint32_t n) {
    uint32_t i = 0;
    double acc = 0.0;
#if defined(__AVX2__)
    __m256 vsum = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(row + i);
#if defined(__FMA__)
        vsum = _mm256_fmadd_ps(v, v, vsum);
#else
        vsum = _mm256_add_ps(vsum, _mm256_mul_ps(v, v));
#endif
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, vsum);
    for (int j = 0; j < 8; ++j) acc += static_cast<double>(tmp[j]);
#endif
    for (; i < n; ++i) {
        acc += static_cast<double>(row[i]) * static_cast<double>(row[i]);
    }
    return static_cast<float>(acc);
}

static inline void f32_to_f16_row(const float * src, uint16_t * dst, uint32_t n) {
    uint32_t i = 0;
#if defined(__F16C__) && defined(__AVX2__)
    const __m256 vhi = _mm256_set1_ps(65504.0f);
    const __m256 vlo = _mm256_set1_ps(-65504.0f);
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(src + i);
        v = _mm256_min_ps(_mm256_max_ps(v, vlo), vhi);
        __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), h);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = f32_to_f16_scalar(src[i]);
    }
}

static inline void f16_to_f32_row(const uint16_t * src, float * dst, uint32_t n) {
    uint32_t i = 0;
#if defined(__F16C__) && defined(__AVX2__)
    for (; i + 8 <= n; i += 8) {
        __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + i));
        __m256  v = _mm256_cvtph_ps(h);
        _mm256_storeu_ps(dst + i, v);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = f16_to_f32_scalar(src[i]);
    }
}

static inline void quantize_row_i8(const float * src, int8_t * dst, uint32_t n, uint16_t & out_scale_f16) {
    const float amax = row_amax_f32(src, n);
    const float scale_raw = amax / 127.0f;
    out_scale_f16 = llama_statequant_f32_to_f16(scale_raw);
    const float scale = llama_statequant_f16_to_f32(out_scale_f16);
    const float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

    uint32_t i = 0;
#if defined(__AVX2__)
    const __m256 vinv = _mm256_set1_ps(inv_s);
    const __m256 vmin = _mm256_set1_ps(-127.0f);
    const __m256 vmax = _mm256_set1_ps(127.0f);
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_mul_ps(_mm256_loadu_ps(src + i), vinv);
        v = _mm256_round_ps(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        v = _mm256_min_ps(_mm256_max_ps(v, vmin), vmax);
        __m256i vi = _mm256_cvtps_epi32(v);
        alignas(32) int32_t tmp[8];
        _mm256_store_si256(reinterpret_cast<__m256i *>(tmp), vi);
        for (int j = 0; j < 8; ++j) {
            dst[i + j] = static_cast<int8_t>(tmp[j]);
        }
    }
#endif
    for (; i < n; ++i) {
        const int q = static_cast<int>(std::lrintf(src[i] * inv_s));
        dst[i] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
    }
}

static inline void dequantize_row_i8(const int8_t * src, uint16_t scale_f16, float * dst, uint32_t n) {
    const float scale = llama_statequant_f16_to_f32(scale_f16);
    uint32_t i = 0;
#if defined(__AVX2__)
    const __m256 vs = _mm256_set1_ps(scale);
    for (; i + 8 <= n; i += 8) {
        __m128i b8  = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(src + i));
        __m256i i32 = _mm256_cvtepi8_epi32(b8);
        __m256  vf  = _mm256_mul_ps(_mm256_cvtepi32_ps(i32), vs);
        _mm256_storeu_ps(dst + i, vf);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = static_cast<float>(src[i]) * scale;
    }
}

struct drift_accum {
    double err_sq  = 0.0;
    double orig_sq = 0.0;
    double dec_sq  = 0.0;
    double dot     = 0.0;

    void add_row(const float * orig, const float * dec, uint32_t n) {
        for (uint32_t i = 0; i < n; ++i) {
            const double a = static_cast<double>(orig[i]);
            const double b = static_cast<double>(dec[i]);
            const double d = a - b;
            err_sq  += d * d;
            orig_sq += a * a;
            dec_sq  += b * b;
            dot     += a * b;
        }
    }

    float rel_l2() const {
        if (orig_sq <= 1e-24) return 0.0f;
        return static_cast<float>(std::sqrt(err_sq) / (std::sqrt(orig_sq) + 1e-12));
    }

    float cosine() const {
        if (orig_sq <= 1e-24 && dec_sq <= 1e-24) return 1.0f;
        const double denom = std::sqrt(orig_sq * dec_sq);
        if (denom <= 1e-24) return 0.0f;
        return static_cast<float>(std::max(-1.0, std::min(1.0, dot / denom)));
    }
};

// -----------------------------------------------------------------------------
// Encode one head into DAMP INT8 (or promoted FP16)
// -----------------------------------------------------------------------------

static void encode_head_fp16(
        const float *                      head_f32,
        uint32_t                           K,
        uint32_t                           V,
        std::vector<uint16_t> &            dst_fp16,
        float &                            out_rel_l2,
        float &                            out_cosine) {
    const size_t n = static_cast<size_t>(K) * V;
    dst_fp16.resize(n);
    f32_to_f16_row(head_f32, dst_fp16.data(), static_cast<uint32_t>(n));

    std::vector<float> tmp(V);
    drift_accum da;
    for (uint32_t r = 0; r < K; ++r) {
        f16_to_f32_row(dst_fp16.data() + static_cast<size_t>(r) * V, tmp.data(), V);
        da.add_row(head_f32 + static_cast<size_t>(r) * V, tmp.data(), V);
    }
    out_rel_l2 = da.rel_l2();
    out_cosine = da.cosine();
}

static void encode_head_damp(
        const float *                        head_f32,
        uint32_t                             K,
        uint32_t                             V,
        float                                decay_alpha,
        const llama_statequant_config & cfg,
        llama_statequant_head_damp &    out_head,
        uint8_t &                            out_is_fp16,
        float &                              out_outlier_ratio,
        float &                              out_rel_l2,
        float &                              out_cosine,
        uint32_t &                           promo_decay,
        uint32_t &                           promo_outlier,
        uint32_t &                           promo_drift) {
    out_head = llama_statequant_head_damp{};

    // Compute per-row energy to detect outlier key channels
    std::vector<float> row_e(K, 0.0f);
    double sum_e = 0.0;
    float  max_e = 0.0f;
    for (uint32_t r = 0; r < K; ++r) {
        const float e = row_energy_f32(head_f32 + static_cast<size_t>(r) * V, V);
        row_e[r] = e;
        sum_e += static_cast<double>(e);
        if (e > max_e) max_e = e;
    }
    const float mean_e = (K > 0) ? static_cast<float>(sum_e / static_cast<double>(K)) : 0.0f;
    out_outlier_ratio = (mean_e > 1e-12f) ? (max_e / mean_e) : 1.0f;

    // 1. Slow-decay head promotion check
    if (decay_alpha >= cfg.damp_promote_decay_thresh) {
        out_is_fp16 = 1;
        ++promo_decay;
        encode_head_fp16(head_f32, K, V, out_head.fp16_full, out_rel_l2, out_cosine);
        return;
    }

    // 2. Select top-k outlier key rows to preserve in exact FP16
    const uint32_t k_cap = std::min<uint32_t>(cfg.damp_outlier_k, K / 4u);
    std::vector<uint32_t> order(K);
    std::iota(order.begin(), order.end(), 0u);
    if (k_cap > 0) {
        std::partial_sort(order.begin(), order.begin() + k_cap, order.end(),
            [&](uint32_t a, uint32_t b) { return row_e[a] > row_e[b]; });
    }

    // Check residual energy ratio among non-outlier rows
    if (K > k_cap) {
        double res_sum = 0.0;
        float  res_max = 0.0f;
        for (uint32_t idx = k_cap; idx < K; ++idx) {
            const float e = row_e[order[idx]];
            res_sum += static_cast<double>(e);
            if (e > res_max) res_max = e;
        }
        const float res_mean = static_cast<float>(res_sum / static_cast<double>(K - k_cap));
        if (res_max > 1e-6f && res_mean > 1e-12f && (res_max / res_mean) > cfg.damp_outlier_energy_thresh) {
            out_is_fp16 = 1;
            ++promo_outlier;
            encode_head_fp16(head_f32, K, V, out_head.fp16_full, out_rel_l2, out_cosine);
            return;
        }
    }

    // 3. Pack top-k outlier rows in FP16 and remaining (K - k) rows in symmetric per-row INT8
    out_is_fp16 = 0;
    out_head.outlier_rows.resize(k_cap);
    for (uint32_t j = 0; j < k_cap; ++j) {
        out_head.outlier_rows[j] = static_cast<uint16_t>(order[j]);
    }
    std::sort(out_head.outlier_rows.begin(), out_head.outlier_rows.end());

    out_head.row_slot_map.assign(K, 0);
    std::vector<uint8_t> is_out(K, 0);
    for (uint32_t j = 0; j < k_cap; ++j) {
        is_out[out_head.outlier_rows[j]] = 1;
        out_head.row_slot_map[out_head.outlier_rows[j]] = -static_cast<int32_t>(j + 1u);
    }

    const uint32_t n_i8_rows = K - k_cap;
    out_head.outlier_fp16.resize(static_cast<size_t>(k_cap) * V);
    out_head.int8_data.resize(static_cast<size_t>(n_i8_rows) * V);
    out_head.row_scales.resize(n_i8_rows);

    std::vector<float> dec_row(V);
    drift_accum da;
    uint32_t i8_idx = 0;
    uint32_t out_idx = 0;

    for (uint32_t r = 0; r < K; ++r) {
        const float * src_row = head_f32 + static_cast<size_t>(r) * V;
        if (is_out[r]) {
            uint16_t * dst_f16 = out_head.outlier_fp16.data() + static_cast<size_t>(out_idx) * V;
            f32_to_f16_row(src_row, dst_f16, V);
            if (cfg.enable_drift_guard) {
                f16_to_f32_row(dst_f16, dec_row.data(), V);
                da.add_row(src_row, dec_row.data(), V);
            }
            ++out_idx;
        } else {
            out_head.row_slot_map[r] = static_cast<int32_t>(i8_idx);
            int8_t * dst_i8 = out_head.int8_data.data() + static_cast<size_t>(i8_idx) * V;
            uint16_t scale_h = 0;
            quantize_row_i8(src_row, dst_i8, V, scale_h);
            out_head.row_scales[i8_idx] = scale_h;
            if (cfg.enable_drift_guard) {
                dequantize_row_i8(dst_i8, scale_h, dec_row.data(), V);
                da.add_row(src_row, dec_row.data(), V);
            }
            ++i8_idx;
        }
    }

    if (cfg.enable_drift_guard) {
        out_rel_l2 = da.rel_l2();
        out_cosine = da.cosine();
        if (da.orig_sq > 1e-10 &&
            (out_rel_l2 > cfg.drift_guard_rel_l2_thresh || out_cosine < cfg.drift_guard_min_cosine)) {
            out_head = llama_statequant_head_damp{};
            out_is_fp16 = 1;
            ++promo_drift;
            encode_head_fp16(head_f32, K, V, out_head.fp16_full, out_rel_l2, out_cosine);
        }
    } else {
        out_rel_l2 = 0.0f;
        out_cosine = 1.0f;
    }
}

static void decode_head_damp(
        const llama_statequant_head_damp & head,
        uint8_t                                 is_fp16,
        uint32_t                                K,
        uint32_t                                V,
        float *                                 out_f32) {
    if (is_fp16) {
        f16_to_f32_row(head.fp16_full.data(), out_f32, K * V);
        return;
    }
    for (uint32_t r = 0; r < K; ++r) {
        const int32_t slot = head.row_slot_map[r];
        float * dst_row = out_f32 + static_cast<size_t>(r) * V;
        if (slot < 0) {
            const uint32_t oidx = static_cast<uint32_t>(-slot - 1);
            f16_to_f32_row(head.outlier_fp16.data() + static_cast<size_t>(oidx) * V, dst_row, V);
        } else {
            const uint32_t i8_idx = static_cast<uint32_t>(slot);
            dequantize_row_i8(
                    head.int8_data.data() + static_cast<size_t>(i8_idx) * V,
                    head.row_scales[i8_idx],
                    dst_row,
                    V);
        }
    }
}

// -----------------------------------------------------------------------------
// Encode / decode one head into LeapQuant INT4 + FP16 compensator slots
// -----------------------------------------------------------------------------

static void encode_head_leap(
        const float *                        head_f32,
        uint32_t                             K,
        uint32_t                             V,
        float                                decay_alpha,
        const llama_statequant_config & cfg,
        llama_statequant_head_leap &    out_head,
        uint8_t &                            out_is_fp16,
        float &                              out_outlier_ratio,
        float &                              out_rel_l2,
        float &                              out_cosine,
        uint32_t &                           promo_decay) {
    out_head = llama_statequant_head_leap{};

    // Compute per-row RMS & outlier ratio
    std::vector<float> row_rms(K, 0.0f);
    double sum_e = 0.0;
    float  max_e = 0.0f;
    for (uint32_t r = 0; r < K; ++r) {
        const float e = row_energy_f32(head_f32 + static_cast<size_t>(r) * V, V);
        row_rms[r] = (V > 0) ? std::sqrt(e / static_cast<float>(V) + 1e-12f) : 1.0f;
        sum_e += static_cast<double>(e);
        if (e > max_e) max_e = e;
    }
    const float mean_e = (K > 0) ? static_cast<float>(sum_e / static_cast<double>(K)) : 0.0f;
    out_outlier_ratio = (mean_e > 1e-12f) ? (max_e / mean_e) : 1.0f;

    // Optional slow-decay head promotion to FP16
    if (decay_alpha >= cfg.damp_promote_decay_thresh) {
        out_is_fp16 = 1;
        ++promo_decay;
        encode_head_fp16(head_f32, K, V, out_head.fp16_full, out_rel_l2, out_cosine);
        return;
    }

    out_is_fp16 = 0;
    constexpr uint32_t kGrp = 32u;
    const uint32_t n_groups_per_row = (V + kGrp - 1u) / kGrp;
    const uint32_t packed_row_bytes = (V + 1u) / 2u;

    out_head.nibbles.assign(static_cast<size_t>(K) * packed_row_bytes, 0x88u);
    out_head.group_scales.assign(static_cast<size_t>(K) * n_groups_per_row, 0u);
    out_head.compensators.clear();

    // Pass 1: Identify top-c extreme outlier coordinates (r, c) by excess over group/row RMS
    const uint32_t max_comp = std::min<uint32_t>(cfg.leap_compensator_slots, K * V);
    struct outlier_cand {
        float    score;
        uint16_t row;
        uint16_t col;
    };
    std::vector<outlier_cand> top_c;
    top_c.reserve(max_comp + 1u);

    if (max_comp > 0) {
        for (uint32_t r = 0; r < K; ++r) {
            const float * row = head_f32 + static_cast<size_t>(r) * V;
            const float thresh = 2.5f * row_rms[r];
            for (uint32_t c = 0; c < V; ++c) {
                const float av = std::fabs(row[c]);
                if (av > thresh) {
                    const float score = av;
                    if (top_c.size() < max_comp) {
                        top_c.push_back({ score, static_cast<uint16_t>(r), static_cast<uint16_t>(c) });
                        if (top_c.size() == max_comp) {
                            std::make_heap(top_c.begin(), top_c.end(),
                                [](const outlier_cand & a, const outlier_cand & b) { return a.score > b.score; });
                        }
                    } else if (score > top_c.front().score) {
                        std::pop_heap(top_c.begin(), top_c.end(),
                            [](const outlier_cand & a, const outlier_cand & b) { return a.score > b.score; });
                        top_c.back() = { score, static_cast<uint16_t>(r), static_cast<uint16_t>(c) };
                        std::push_heap(top_c.begin(), top_c.end(),
                            [](const outlier_cand & a, const outlier_cand & b) { return a.score > b.score; });
                    }
                }
            }
        }
    }

    // Mark compensator coordinates so group-32 scale excludes spikes (protects neighbors' 4-bit range!)
    std::vector<uint8_t> is_comp(static_cast<size_t>(K) * V, 0);
    for (const auto & oc : top_c) {
        is_comp[static_cast<size_t>(oc.row) * V + oc.col] = 1;
    }

    // Pass 2: Pack signed 4-bit nibbles ([-7..+7] + 8) with group-32 FP16 scales
    for (uint32_t r = 0; r < K; ++r) {
        const float * row = head_f32 + static_cast<size_t>(r) * V;
        uint8_t *     nib = out_head.nibbles.data() + static_cast<size_t>(r) * packed_row_bytes;
        uint16_t *    gsc = out_head.group_scales.data() + static_cast<size_t>(r) * n_groups_per_row;

        for (uint32_t g = 0; g < n_groups_per_row; ++g) {
            const uint32_t c0 = g * kGrp;
            const uint32_t c1 = std::min<uint32_t>(c0 + kGrp, V);

            float amax = 0.0f;
            for (uint32_t c = c0; c < c1; ++c) {
                if (is_comp[static_cast<size_t>(r) * V + c]) continue;
                const float av = std::fabs(row[c]);
                if (av > amax) amax = av;
            }
            // Fallback if every element in group was marked as compensator
            if (amax == 0.0f) {
                for (uint32_t c = c0; c < c1; ++c) {
                    const float av = std::fabs(row[c]);
                    if (av > amax) amax = av;
                }
            }

            const uint16_t sc_h = llama_statequant_f32_to_f16(amax / 7.0f);
            gsc[g] = sc_h;
            const float sc    = llama_statequant_f16_to_f32(sc_h);
            const float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

            for (uint32_t c = c0; c < c1; c += 2) {
                const int q0 = std::max(-7, std::min(7, static_cast<int>(std::lrintf(row[c] * inv_s))));
                int q1 = 0;
                if (c + 1 < c1) {
                    q1 = std::max(-7, std::min(7, static_cast<int>(std::lrintf(row[c + 1] * inv_s))));
                }
                const uint8_t u0 = static_cast<uint8_t>(q0 + 8);
                const uint8_t u1 = static_cast<uint8_t>(q1 + 8);
                nib[c >> 1] = static_cast<uint8_t>((u0 & 0x0Fu) | ((u1 & 0x0Fu) << 4));
            }
        }
    }

    // Pass 3: Record exact FP16 residuals in compensator slots
    out_head.compensators.reserve(top_c.size());
    for (const auto & oc : top_c) {
        const uint32_t r = oc.row;
        const uint32_t c = oc.col;
        const uint32_t g = c / kGrp;
        const float sc = llama_statequant_f16_to_f32(out_head.group_scales[static_cast<size_t>(r) * n_groups_per_row + g]);
        const uint8_t byte = out_head.nibbles[static_cast<size_t>(r) * packed_row_bytes + (c >> 1)];
        const int u = (c & 1u) ? ((byte >> 4) & 0x0Fu) : (byte & 0x0Fu);
        const float q_val = static_cast<float>(u - 8) * sc;
        const float residual = head_f32[static_cast<size_t>(r) * V + c] - q_val;

        llama_statequant_compensator slot;
        slot.row       = oc.row;
        slot.col       = oc.col;
        slot.delta_f16 = llama_statequant_f32_to_f16(residual);
        slot.flags     = 1u;
        out_head.compensators.push_back(slot);
    }

    // Evaluate reconstruction accuracy
    std::vector<float> dec(static_cast<size_t>(K) * V, 0.0f);
    for (uint32_t r = 0; r < K; ++r) {
        const uint8_t *  nib = out_head.nibbles.data() + static_cast<size_t>(r) * packed_row_bytes;
        const uint16_t * gsc = out_head.group_scales.data() + static_cast<size_t>(r) * n_groups_per_row;
        float *          dst = dec.data() + static_cast<size_t>(r) * V;
        for (uint32_t g = 0; g < n_groups_per_row; ++g) {
            const float sc = llama_statequant_f16_to_f32(gsc[g]);
            const uint32_t c0 = g * kGrp;
            const uint32_t c1 = std::min<uint32_t>(c0 + kGrp, V);
            for (uint32_t c = c0; c < c1; c += 2) {
                const uint8_t b = nib[c >> 1];
                dst[c] = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8) * sc;
                if (c + 1 < c1) {
                    dst[c + 1] = static_cast<float>(static_cast<int>((b >> 4) & 0x0Fu) - 8) * sc;
                }
            }
        }
    }
    for (const auto & slot : out_head.compensators) {
        if ((slot.flags & 1u) && slot.row < K && slot.col < V) {
            dec[static_cast<size_t>(slot.row) * V + slot.col] += llama_statequant_f16_to_f32(slot.delta_f16);
        }
    }

    drift_accum da;
    for (uint32_t r = 0; r < K; ++r) {
        da.add_row(head_f32 + static_cast<size_t>(r) * V, dec.data() + static_cast<size_t>(r) * V, V);
    }
    out_rel_l2 = da.rel_l2();
    out_cosine = da.cosine();
}

static void decode_head_leap(
        const llama_statequant_head_leap & head,
        uint8_t                                 is_fp16,
        uint32_t                                K,
        uint32_t                                V,
        float *                                 out_f32) {
    if (is_fp16) {
        f16_to_f32_row(head.fp16_full.data(), out_f32, K * V);
        return;
    }
    constexpr uint32_t kGrp = 32u;
    const uint32_t n_groups_per_row = (V + kGrp - 1u) / kGrp;
    const uint32_t packed_row_bytes = (V + 1u) / 2u;

    for (uint32_t r = 0; r < K; ++r) {
        const uint8_t *  nib = head.nibbles.data() + static_cast<size_t>(r) * packed_row_bytes;
        const uint16_t * gsc = head.group_scales.data() + static_cast<size_t>(r) * n_groups_per_row;
        float *          dst = out_f32 + static_cast<size_t>(r) * V;
        for (uint32_t g = 0; g < n_groups_per_row; ++g) {
            const float sc = llama_statequant_f16_to_f32(gsc[g]);
            const uint32_t c0 = g * kGrp;
            const uint32_t c1 = std::min<uint32_t>(c0 + kGrp, V);
            for (uint32_t c = c0; c < c1; c += 2) {
                const uint8_t b = nib[c >> 1];
                dst[c] = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8) * sc;
                if (c + 1 < c1) {
                    dst[c + 1] = static_cast<float>(static_cast<int>((b >> 4) & 0x0Fu) - 8) * sc;
                }
            }
        }
    }
    for (const auto & slot : head.compensators) {
        if ((slot.flags & 1u) && slot.row < K && slot.col < V) {
            out_f32[static_cast<size_t>(slot.row) * V + slot.col] += llama_statequant_f16_to_f32(slot.delta_f16);
        }
    }
}

template <typename T>
static inline void append_pod(std::vector<uint8_t> & buf, const T & v) {
    const auto * p = reinterpret_cast<const uint8_t *>(&v);
    buf.insert(buf.end(), p, p + sizeof(T));
}

template <typename T>
static inline bool read_pod(const uint8_t * buf, size_t len, size_t & off, T & out) {
    if (off > len || sizeof(T) > len - off) return false;
    std::memcpy(&out, buf + off, sizeof(T));
    off += sizeof(T);
    return true;
}

} // namespace

// -----------------------------------------------------------------------------
// Public API
// -----------------------------------------------------------------------------

uint16_t llama_statequant_f32_to_f16(float x) {
    return f32_to_f16_scalar(x);
}

float llama_statequant_f16_to_f32(uint16_t h) {
    return f16_to_f32_scalar(h);
}

uint32_t llama_statequant_crc32(const uint8_t * data, size_t nbytes) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < nbytes; ++i) {
        crc ^= static_cast<uint32_t>(data[i]);
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

llama_statequant_mode llama_statequant_parse_mode(const char * s) {
    if (!s || s[0] == '\0') {
        return LLAMA_STATEQUANT_OFF;
    }
    std::string lower;
    for (const char * p = s; *p; ++p) {
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
    }
    if (lower == "damp_int8" || lower == "damp" || lower == "int8" || lower == "1" || lower == "on" || lower == "true") {
        return LLAMA_STATEQUANT_DAMP_INT8;
    }
    if (lower == "leap_int4" || lower == "leap" || lower == "int4" || lower == "2") {
        return LLAMA_STATEQUANT_LEAP_INT4;
    }
    return LLAMA_STATEQUANT_OFF;
}

const char * llama_statequant_mode_name(llama_statequant_mode mode) {
    switch (mode) {
        case LLAMA_STATEQUANT_DAMP_INT8: return "damp_int8";
        case LLAMA_STATEQUANT_LEAP_INT4: return "leap_int4";
        case LLAMA_STATEQUANT_OFF:
        default:                              return "off";
    }
}

llama_statequant_config llama_statequant_config_from_env() {
    llama_statequant_config cfg;
    if (const char * m = std::getenv("LLAMA_STATEQUANT")) {
        cfg.mode = llama_statequant_parse_mode(m);
    }
    if (const char * ok = std::getenv("LLAMA_STATEQUANT_OUTLIER_K")) {
        const long v = std::atol(ok);
        if (v >= 0 && v <= 64) {
            cfg.damp_outlier_k = static_cast<uint32_t>(v);
        }
    }
    if (const char * dt = std::getenv("LLAMA_STATEQUANT_PROMOTE_DECAY_THRESH")) {
        const float v = std::strtof(dt, nullptr);
        if (v > 0.0f && v <= 1.0f) {
            cfg.damp_promote_decay_thresh = v;
        }
    }
    if (const char * lw = std::getenv("LLAMA_STATEQUANT_LEAP_WINDOW")) {
        const long v = std::atol(lw);
        if (v == 32 || v == 64 || (v >= 1 && v <= 256)) {
            cfg.leap_window_size = static_cast<uint32_t>(v);
        }
    }
    if (const char * cs = std::getenv("LLAMA_STATEQUANT_COMPENSATOR_SLOTS")) {
        const long v = std::atol(cs);
        if (v >= 0 && v <= 64) {
            cfg.leap_compensator_slots = static_cast<uint32_t>(v);
        }
    }
    if (const char * dl2 = std::getenv("LLAMA_STATEQUANT_DRIFT_L2")) {
        const float v = std::strtof(dl2, nullptr);
        if (v > 0.0f && v < 1.0f) {
            cfg.drift_guard_rel_l2_thresh = v;
        }
    }
    return cfg;
}

bool llama_statequant_encode(
        const float *                        state_f32,
        uint32_t                             H,
        uint32_t                             K,
        uint32_t                             V,
        const float *                        head_decays_opt,
        const llama_statequant_config & cfg,
        llama_statequant_state &        out) {
    if (!state_f32 || H == 0 || K == 0 || V == 0) {
        return false;
    }
    llama_statequant_config eff_cfg = cfg;
    if (eff_cfg.mode == LLAMA_STATEQUANT_OFF) {
        eff_cfg.mode = LLAMA_STATEQUANT_DAMP_INT8;
    }
    if (eff_cfg.leap_window_size == 0) {
        eff_cfg.leap_window_size = 32;
    }

    out = llama_statequant_state{};
    out.H   = H;
    out.K   = K;
    out.V   = V;
    out.cfg = eff_cfg;
    out.head_is_fp16.assign(H, 0);
    out.head_decay_ema.assign(H, 0.0f);
    out.head_outlier_ratio.assign(H, 1.0f);
    out.head_last_rel_l2.assign(H, 0.0f);
    out.head_last_cosine.assign(H, 1.0f);

    const size_t head_elems = static_cast<size_t>(K) * V;

    if (eff_cfg.mode == LLAMA_STATEQUANT_DAMP_INT8) {
        out.damp_heads.resize(H);
        for (uint32_t h = 0; h < H; ++h) {
            const float alpha = head_decays_opt ? head_decays_opt[h] : 0.0f;
            out.head_decay_ema[h] = alpha;
            encode_head_damp(
                    state_f32 + static_cast<size_t>(h) * head_elems,
                    K, V, alpha, eff_cfg,
                    out.damp_heads[h],
                    out.head_is_fp16[h],
                    out.head_outlier_ratio[h],
                    out.head_last_rel_l2[h],
                    out.head_last_cosine[h],
                    out.auto_promotions_decay,
                    out.auto_promotions_outlier,
                    out.auto_promotions_drift);
        }
        return true;
    }

    if (eff_cfg.mode == LLAMA_STATEQUANT_LEAP_INT4) {
        out.leap_heads.resize(H);
        for (uint32_t h = 0; h < H; ++h) {
            const float alpha = head_decays_opt ? head_decays_opt[h] : 0.0f;
            out.head_decay_ema[h] = alpha;
            encode_head_leap(
                    state_f32 + static_cast<size_t>(h) * head_elems,
                    K, V, alpha, eff_cfg,
                    out.leap_heads[h],
                    out.head_is_fp16[h],
                    out.head_outlier_ratio[h],
                    out.head_last_rel_l2[h],
                    out.head_last_cosine[h],
                    out.auto_promotions_decay);
        }
        return true;
    }

    return false;
}

bool llama_statequant_decode(
        const llama_statequant_state & st,
        float *                             out_f32) {
    if (!out_f32 || st.H == 0 || st.K == 0 || st.V == 0) {
        return false;
    }
    const size_t head_elems = static_cast<size_t>(st.K) * st.V;
    if (st.cfg.mode == LLAMA_STATEQUANT_LEAP_INT4 && st.window_dirty &&
        st.window_fp32.size() == static_cast<size_t>(st.H) * head_elems) {
        std::memcpy(out_f32, st.window_fp32.data(), st.window_fp32.size() * sizeof(float));
        return true;
    }

    if (st.cfg.mode == LLAMA_STATEQUANT_DAMP_INT8) {
        if (st.damp_heads.size() != st.H || st.head_is_fp16.size() != st.H) return false;
        for (uint32_t h = 0; h < st.H; ++h) {
            decode_head_damp(
                    st.damp_heads[h],
                    st.head_is_fp16[h],
                    st.K, st.V,
                    out_f32 + static_cast<size_t>(h) * head_elems);
        }
        return true;
    }

    if (st.cfg.mode == LLAMA_STATEQUANT_LEAP_INT4) {
        if (st.leap_heads.size() != st.H || st.head_is_fp16.size() != st.H) return false;
        for (uint32_t h = 0; h < st.H; ++h) {
            decode_head_leap(
                    st.leap_heads[h],
                    st.head_is_fp16[h],
                    st.K, st.V,
                    out_f32 + static_cast<size_t>(h) * head_elems);
        }
        return true;
    }

    return false;
}

void llama_deltanet_step_f32_ref(
        float *       state_f32,
        uint32_t      H,
        uint32_t      K,
        uint32_t      V,
        const float * q,
        const float * k,
        const float * v,
        const float * g_log,
        const float * beta,
        float         scale,
        float *       out_y) {
    const size_t head_elems = static_cast<size_t>(K) * V;
    std::vector<float> kv(V);
    std::vector<float> delta(V);

    for (uint32_t h = 0; h < H; ++h) {
        float *       S  = state_f32 + static_cast<size_t>(h) * head_elems;
        const float * qh = q + static_cast<size_t>(h) * K;
        const float * kh = k + static_cast<size_t>(h) * K;
        const float * vh = v + static_cast<size_t>(h) * V;
        float *       yh = out_y + static_cast<size_t>(h) * V;
        const float   alpha = std::exp(g_log[h]);
        const float   bval  = beta[h];

        std::fill(kv.begin(), kv.end(), 0.0f);
        for (uint32_t r = 0; r < K; ++r) {
            const float   kr  = kh[r] * alpha;
            const float * row = S + static_cast<size_t>(r) * V;
            uint32_t c = 0;
#if defined(__AVX2__) && defined(__FMA__)
            const __m256 vkr = _mm256_set1_ps(kr);
            for (; c + 8 <= V; c += 8) {
                __m256 acc = _mm256_loadu_ps(kv.data() + c);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(row + c), vkr, acc);
                _mm256_storeu_ps(kv.data() + c, acc);
            }
#endif
            for (; c < V; ++c) {
                kv[c] += row[c] * kr;
            }
        }

        for (uint32_t c = 0; c < V; ++c) {
            delta[c] = (vh[c] - kv[c]) * bval;
            yh[c]    = 0.0f;
        }

        for (uint32_t r = 0; r < K; ++r) {
            const float kr  = kh[r];
            const float qr  = qh[r];
            float *     row = S + static_cast<size_t>(r) * V;
            uint32_t c = 0;
#if defined(__AVX2__) && defined(__FMA__)
            const __m256 valpha = _mm256_set1_ps(alpha);
            const __m256 vkr    = _mm256_set1_ps(kr);
            const __m256 vqr    = _mm256_set1_ps(qr);
            for (; c + 8 <= V; c += 8) {
                __m256 sr = _mm256_mul_ps(_mm256_loadu_ps(row + c), valpha);
                sr = _mm256_fmadd_ps(vkr, _mm256_loadu_ps(delta.data() + c), sr);
                _mm256_storeu_ps(row + c, sr);
                __m256 ya = _mm256_loadu_ps(yh + c);
                ya = _mm256_fmadd_ps(sr, vqr, ya);
                _mm256_storeu_ps(yh + c, ya);
            }
#endif
            for (; c < V; ++c) {
                const float nv = alpha * row[c] + kr * delta[c];
                row[c] = nv;
                yh[c] += nv * qr;
            }
        }

        for (uint32_t c = 0; c < V; ++c) {
            yh[c] *= scale;
        }
    }
}

bool llama_statequant_flush_window(llama_statequant_state & st) {
    if (st.cfg.mode != LLAMA_STATEQUANT_LEAP_INT4) {
        return true;
    }
    if (!st.window_dirty) {
        return true;
    }
    const size_t head_elems = static_cast<size_t>(st.K) * st.V;
    if (st.window_fp32.size() != static_cast<size_t>(st.H) * head_elems) {
        return false;
    }
    st.leap_heads.resize(st.H);
    for (uint32_t h = 0; h < st.H; ++h) {
        const float alpha = (h < st.head_decay_ema.size()) ? st.head_decay_ema[h] : 0.0f;
        uint8_t was_fp16 = st.head_is_fp16[h];
        uint32_t dummy_promo = 0;
        encode_head_leap(
                st.window_fp32.data() + static_cast<size_t>(h) * head_elems,
                st.K, st.V, alpha, st.cfg,
                st.leap_heads[h],
                st.head_is_fp16[h],
                st.head_outlier_ratio[h],
                st.head_last_rel_l2[h],
                st.head_last_cosine[h],
                dummy_promo);
        if (!was_fp16 && st.head_is_fp16[h]) {
            ++st.auto_promotions_decay;
        }
    }
    st.window_dirty = false;
    st.window_step  = 0;
    st.window_fp32.clear();
    st.window_fp32.shrink_to_fit();
    ++st.window_flushes;
    return true;
}

bool llama_statequant_step(
        llama_statequant_state & st,
        const float *                 q,
        const float *                 k,
        const float *                 v,
        const float *                 g_log,
        const float *                 beta,
        float                         scale,
        float *                       out_y) {
    if (!q || !k || !v || !g_log || !beta || !out_y || st.H == 0 || st.K == 0 || st.V == 0) {
        return false;
    }

    const uint32_t H = st.H;
    const uint32_t K = st.K;
    const uint32_t V = st.V;
    const size_t   head_elems = static_cast<size_t>(K) * V;

    // -------------------------------------------------------------------------
    // LeapQuant INT4: accumulate in FP32 over window W, pack at boundaries
    // -------------------------------------------------------------------------
    if (st.cfg.mode == LLAMA_STATEQUANT_LEAP_INT4) {
        if (!st.window_dirty) {
            st.window_fp32.resize(static_cast<size_t>(H) * head_elems);
            if (!llama_statequant_decode(st, st.window_fp32.data())) {
                return false;
            }
            st.window_dirty = true;
            st.window_step  = 0;
        }

        for (uint32_t h = 0; h < H; ++h) {
            const float alpha = std::exp(g_log[h]);
            st.head_decay_ema[h] = (st.steps_processed == 0)
                    ? alpha
                    : std::max(alpha, 0.9f * st.head_decay_ema[h] + 0.1f * alpha);
        }

        llama_deltanet_step_f32_ref(
                st.window_fp32.data(), H, K, V, q, k, v, g_log, beta, scale, out_y);

        ++st.steps_processed;
        ++st.window_step;
        if (st.window_step >= st.cfg.leap_window_size) {
            return llama_statequant_flush_window(st);
        }
        return true;
    }

    // -------------------------------------------------------------------------
    // DAMP INT8: fused quantized DeltaNet step + runtime decay & drift guard
    // -------------------------------------------------------------------------
    if (st.cfg.mode != LLAMA_STATEQUANT_DAMP_INT8 || st.damp_heads.size() != H) {
        return false;
    }

    std::vector<float> kv(V);
    std::vector<float> delta(V);
    std::vector<float> row_f32(V);
    std::vector<float> dec_row(V);
    std::vector<float> promote_buf;

    for (uint32_t h = 0; h < H; ++h) {
        const float * qh = q + static_cast<size_t>(h) * K;
        const float * kh = k + static_cast<size_t>(h) * K;
        const float * vh = v + static_cast<size_t>(h) * V;
        float *       yh = out_y + static_cast<size_t>(h) * V;

        const float alpha = std::exp(g_log[h]);
        const float bval  = beta[h];

        st.head_decay_ema[h] = (st.steps_processed == 0)
                ? alpha
                : (0.9f * st.head_decay_ema[h] + 0.1f * alpha);

        // Runtime decay-aware promotion to FP16 if head becomes slow-decay
        if (!st.head_is_fp16[h] &&
            (alpha >= st.cfg.damp_promote_decay_thresh ||
             st.head_decay_ema[h] >= st.cfg.damp_promote_decay_thresh)) {
            promote_buf.resize(head_elems);
            decode_head_damp(st.damp_heads[h], 0, K, V, promote_buf.data());
            st.damp_heads[h] = llama_statequant_head_damp{};
            st.head_is_fp16[h] = 1;
            ++st.auto_promotions_decay;
            encode_head_fp16(
                    promote_buf.data(), K, V,
                    st.damp_heads[h].fp16_full,
                    st.head_last_rel_l2[h],
                    st.head_last_cosine[h]);
        }

        auto & hd = st.damp_heads[h];
        std::fill(kv.begin(), kv.end(), 0.0f);

        if (st.head_is_fp16[h]) {
            // Exact FP16-promoted head path
            for (uint32_t r = 0; r < K; ++r) {
                f16_to_f32_row(hd.fp16_full.data() + static_cast<size_t>(r) * V, row_f32.data(), V);
                const float kr = kh[r] * alpha;
                for (uint32_t c = 0; c < V; ++c) {
                    kv[c] += row_f32[c] * kr;
                }
            }
            for (uint32_t c = 0; c < V; ++c) {
                delta[c] = (vh[c] - kv[c]) * bval;
                yh[c]    = 0.0f;
            }
            for (uint32_t r = 0; r < K; ++r) {
                uint16_t * dst_h = hd.fp16_full.data() + static_cast<size_t>(r) * V;
                f16_to_f32_row(dst_h, row_f32.data(), V);
                const float kr = kh[r];
                const float qr = qh[r];
                for (uint32_t c = 0; c < V; ++c) {
                    const float nv = alpha * row_f32[c] + kr * delta[c];
                    row_f32[c] = nv;
                    yh[c] += nv * qr;
                }
                f32_to_f16_row(row_f32.data(), dst_h, V);
            }
            for (uint32_t c = 0; c < V; ++c) {
                yh[c] *= scale;
            }
            continue;
        }

        // Fused DAMP INT8 + FP16 outlier channels path
        for (uint32_t r = 0; r < K; ++r) {
            const int32_t slot = hd.row_slot_map[r];
            if (slot < 0) {
                const uint32_t oidx = static_cast<uint32_t>(-slot - 1);
                f16_to_f32_row(hd.outlier_fp16.data() + static_cast<size_t>(oidx) * V, row_f32.data(), V);
            } else {
                const uint32_t i8_idx = static_cast<uint32_t>(slot);
                dequantize_row_i8(
                        hd.int8_data.data() + static_cast<size_t>(i8_idx) * V,
                        hd.row_scales[i8_idx],
                        row_f32.data(),
                        V);
            }
            const float kr = kh[r] * alpha;
            uint32_t c = 0;
#if defined(__AVX2__) && defined(__FMA__)
            const __m256 vkr = _mm256_set1_ps(kr);
            for (; c + 8 <= V; c += 8) {
                __m256 acc = _mm256_loadu_ps(kv.data() + c);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(row_f32.data() + c), vkr, acc);
                _mm256_storeu_ps(kv.data() + c, acc);
            }
#endif
            for (; c < V; ++c) {
                kv[c] += row_f32[c] * kr;
            }
        }

        for (uint32_t c = 0; c < V; ++c) {
            delta[c] = (vh[c] - kv[c]) * bval;
            yh[c]    = 0.0f;
        }

        drift_accum da;
        const bool check_drift = st.cfg.enable_drift_guard;
        if (check_drift) {
            promote_buf.resize(head_elems);
        }

        for (uint32_t r = 0; r < K; ++r) {
            const int32_t slot = hd.row_slot_map[r];
            if (slot < 0) {
                const uint32_t oidx = static_cast<uint32_t>(-slot - 1);
                f16_to_f32_row(hd.outlier_fp16.data() + static_cast<size_t>(oidx) * V, row_f32.data(), V);
            } else {
                const uint32_t i8_idx = static_cast<uint32_t>(slot);
                dequantize_row_i8(
                        hd.int8_data.data() + static_cast<size_t>(i8_idx) * V,
                        hd.row_scales[i8_idx],
                        row_f32.data(),
                        V);
            }

            const float kr = kh[r];
            const float qr = qh[r];
            uint32_t c = 0;
#if defined(__AVX2__) && defined(__FMA__)
            const __m256 valpha = _mm256_set1_ps(alpha);
            const __m256 vkr    = _mm256_set1_ps(kr);
            const __m256 vqr    = _mm256_set1_ps(qr);
            for (; c + 8 <= V; c += 8) {
                __m256 sr = _mm256_mul_ps(_mm256_loadu_ps(row_f32.data() + c), valpha);
                sr = _mm256_fmadd_ps(vkr, _mm256_loadu_ps(delta.data() + c), sr);
                _mm256_storeu_ps(row_f32.data() + c, sr);
                __m256 ya = _mm256_loadu_ps(yh + c);
                ya = _mm256_fmadd_ps(sr, vqr, ya);
                _mm256_storeu_ps(yh + c, ya);
            }
#endif
            for (; c < V; ++c) {
                const float nv = alpha * row_f32[c] + kr * delta[c];
                row_f32[c] = nv;
                yh[c] += nv * qr;
            }

            if (check_drift) {
                std::memcpy(promote_buf.data() + static_cast<size_t>(r) * V, row_f32.data(), V * sizeof(float));
            }

            if (slot < 0) {
                const uint32_t oidx = static_cast<uint32_t>(-slot - 1);
                uint16_t * dst_h = hd.outlier_fp16.data() + static_cast<size_t>(oidx) * V;
                f32_to_f16_row(row_f32.data(), dst_h, V);
                if (check_drift) {
                    f16_to_f32_row(dst_h, dec_row.data(), V);
                    da.add_row(row_f32.data(), dec_row.data(), V);
                }
            } else {
                const uint32_t i8_idx = static_cast<uint32_t>(slot);
                int8_t * dst_i8 = hd.int8_data.data() + static_cast<size_t>(i8_idx) * V;
                uint16_t sc_h = 0;
                quantize_row_i8(row_f32.data(), dst_i8, V, sc_h);
                hd.row_scales[i8_idx] = sc_h;
                if (check_drift) {
                    dequantize_row_i8(dst_i8, sc_h, dec_row.data(), V);
                    da.add_row(row_f32.data(), dec_row.data(), V);
                }
            }
        }

        for (uint32_t c = 0; c < V; ++c) {
            yh[c] *= scale;
        }

        if (check_drift) {
            st.head_last_rel_l2[h] = da.rel_l2();
            st.head_last_cosine[h] = da.cosine();
            if (da.orig_sq > 1e-10 &&
                (st.head_last_rel_l2[h] > st.cfg.drift_guard_rel_l2_thresh ||
                 st.head_last_cosine[h] < st.cfg.drift_guard_min_cosine)) {
                hd = llama_statequant_head_damp{};
                st.head_is_fp16[h] = 1;
                ++st.auto_promotions_drift;
                encode_head_fp16(
                        promote_buf.data(), K, V,
                        hd.fp16_full,
                        st.head_last_rel_l2[h],
                        st.head_last_cosine[h]);
            }
        }
    }

    ++st.steps_processed;
    return true;
}

llama_statequant_stats llama_statequant_get_stats(const llama_statequant_state & st) {
    llama_statequant_stats out;
    out.mode                    = st.cfg.mode;
    out.total_heads             = st.H;
    out.raw_fp32_bytes          = static_cast<size_t>(st.H) * st.K * st.V * sizeof(float);
    out.auto_promotions_decay   = st.auto_promotions_decay;
    out.auto_promotions_outlier = st.auto_promotions_outlier;
    out.auto_promotions_drift   = st.auto_promotions_drift;
    out.window_flushes          = st.window_flushes;
    out.steps_processed         = st.steps_processed;
    out.max_rel_l2              = 0.0f;
    out.min_cosine              = 1.0f;

    size_t comp = 64u; // header overhead
    for (uint32_t h = 0; h < st.H; ++h) {
        const bool is_f16 = (h < st.head_is_fp16.size()) && (st.head_is_fp16[h] != 0);
        if (is_f16) {
            ++out.promoted_fp16_heads;
        } else {
            ++out.quantized_heads;
        }
        if (h < st.head_last_rel_l2.size() && st.head_last_rel_l2[h] > out.max_rel_l2) {
            out.max_rel_l2 = st.head_last_rel_l2[h];
        }
        if (h < st.head_last_cosine.size() && st.head_last_cosine[h] < out.min_cosine) {
            out.min_cosine = st.head_last_cosine[h];
        }

        if (st.cfg.mode == LLAMA_STATEQUANT_DAMP_INT8 && h < st.damp_heads.size()) {
            const auto & hd = st.damp_heads[h];
            comp += 8u;
            if (is_f16) {
                comp += hd.fp16_full.size() * sizeof(uint16_t);
            } else {
                comp += hd.outlier_rows.size() * sizeof(uint16_t);
                comp += hd.outlier_fp16.size() * sizeof(uint16_t);
                comp += hd.int8_data.size() * sizeof(int8_t);
                comp += hd.row_scales.size() * sizeof(uint16_t);
            }
        } else if (st.cfg.mode == LLAMA_STATEQUANT_LEAP_INT4 && h < st.leap_heads.size()) {
            const auto & hl = st.leap_heads[h];
            comp += 8u;
            if (is_f16) {
                comp += hl.fp16_full.size() * sizeof(uint16_t);
            } else {
                comp += hl.nibbles.size() * sizeof(uint8_t);
                comp += hl.group_scales.size() * sizeof(uint16_t);
                comp += hl.compensators.size() * sizeof(llama_statequant_compensator);
            }
        }
    }

    out.compressed_bytes  = comp;
    out.compression_ratio = (comp > 0 && out.raw_fp32_bytes > 0)
            ? static_cast<double>(out.raw_fp32_bytes) / static_cast<double>(comp)
            : 1.0;
    return out;
}

bool llama_statequant_is_blob(const uint8_t * data, size_t nbytes) {
    if (!data || nbytes < 16u) return false;
    uint32_t magic = 0;
    std::memcpy(&magic, data, sizeof(magic));
    return magic == LLAMA_STATEQUANT_MAGIC;
}

bool llama_statequant_serialize(const llama_statequant_state & st, std::vector<uint8_t> & out_blob) {
    if (st.H == 0 || st.K == 0 || st.V == 0) {
        return false;
    }

    // If a LeapQuant window is dirty, encode a flushed copy so serialized payload is compact INT4
    llama_statequant_state flushed_copy;
    const llama_statequant_state * src = &st;
    if (st.cfg.mode == LLAMA_STATEQUANT_LEAP_INT4 && st.window_dirty) {
        flushed_copy = st;
        if (!llama_statequant_flush_window(flushed_copy)) {
            return false;
        }
        src = &flushed_copy;
    }

    const auto stats = llama_statequant_get_stats(*src);
    out_blob.clear();
    out_blob.reserve(stats.compressed_bytes + 128u);

    append_pod(out_blob, LLAMA_STATEQUANT_MAGIC);
    append_pod(out_blob, LLAMA_STATEQUANT_VERSION);
    append_pod(out_blob, static_cast<uint32_t>(src->cfg.mode));
    append_pod(out_blob, src->H);
    append_pod(out_blob, src->K);
    append_pod(out_blob, src->V);
    append_pod(out_blob, src->cfg.damp_outlier_k);
    append_pod(out_blob, src->cfg.damp_promote_decay_thresh);
    append_pod(out_blob, src->cfg.leap_window_size);
    append_pod(out_blob, src->cfg.leap_compensator_slots);
    append_pod(out_blob, stats.promoted_fp16_heads);
    append_pod(out_blob, static_cast<uint64_t>(stats.raw_fp32_bytes));

    if (src->head_is_fp16.size() != src->H) return false;
    out_blob.insert(out_blob.end(), src->head_is_fp16.begin(), src->head_is_fp16.end());

    // Per-head EMA decays
    for (uint32_t h = 0; h < src->H; ++h) {
        const float d = (h < src->head_decay_ema.size()) ? src->head_decay_ema[h] : 0.0f;
        append_pod(out_blob, d);
    }

    if (src->cfg.mode == LLAMA_STATEQUANT_DAMP_INT8) {
        if (src->damp_heads.size() != src->H) return false;
        for (uint32_t h = 0; h < src->H; ++h) {
            const auto & hd = src->damp_heads[h];
            if (src->head_is_fp16[h]) {
                const uint32_t n = static_cast<uint32_t>(hd.fp16_full.size());
                append_pod(out_blob, n);
                if (n > 0) {
                    const auto * p = reinterpret_cast<const uint8_t *>(hd.fp16_full.data());
                    out_blob.insert(out_blob.end(), p, p + n * sizeof(uint16_t));
                }
            } else {
                const uint32_t k_out  = static_cast<uint32_t>(hd.outlier_rows.size());
                const uint32_t n_i8_r = static_cast<uint32_t>(hd.row_scales.size());
                append_pod(out_blob, k_out);
                append_pod(out_blob, n_i8_r);
                if (k_out > 0) {
                    const auto * pr = reinterpret_cast<const uint8_t *>(hd.outlier_rows.data());
                    const auto * pf = reinterpret_cast<const uint8_t *>(hd.outlier_fp16.data());
                    out_blob.insert(out_blob.end(), pr, pr + k_out * sizeof(uint16_t));
                    out_blob.insert(out_blob.end(), pf, pf + static_cast<size_t>(k_out) * src->V * sizeof(uint16_t));
                }
                if (n_i8_r > 0) {
                    const auto * ps = reinterpret_cast<const uint8_t *>(hd.row_scales.data());
                    const auto * pq = reinterpret_cast<const uint8_t *>(hd.int8_data.data());
                    out_blob.insert(out_blob.end(), ps, ps + n_i8_r * sizeof(uint16_t));
                    out_blob.insert(out_blob.end(), pq, pq + static_cast<size_t>(n_i8_r) * src->V);
                }
            }
        }
    } else if (src->cfg.mode == LLAMA_STATEQUANT_LEAP_INT4) {
        if (src->leap_heads.size() != src->H) return false;
        for (uint32_t h = 0; h < src->H; ++h) {
            const auto & hl = src->leap_heads[h];
            if (src->head_is_fp16[h]) {
                const uint32_t n = static_cast<uint32_t>(hl.fp16_full.size());
                append_pod(out_blob, n);
                if (n > 0) {
                    const auto * p = reinterpret_cast<const uint8_t *>(hl.fp16_full.data());
                    out_blob.insert(out_blob.end(), p, p + n * sizeof(uint16_t));
                }
            } else {
                const uint32_t n_nib  = static_cast<uint32_t>(hl.nibbles.size());
                const uint32_t n_sc   = static_cast<uint32_t>(hl.group_scales.size());
                const uint32_t n_comp = static_cast<uint32_t>(hl.compensators.size());
                append_pod(out_blob, n_nib);
                append_pod(out_blob, n_sc);
                append_pod(out_blob, n_comp);
                if (n_nib > 0) {
                    out_blob.insert(out_blob.end(), hl.nibbles.begin(), hl.nibbles.end());
                }
                if (n_sc > 0) {
                    const auto * ps = reinterpret_cast<const uint8_t *>(hl.group_scales.data());
                    out_blob.insert(out_blob.end(), ps, ps + n_sc * sizeof(uint16_t));
                }
                if (n_comp > 0) {
                    const auto * pc = reinterpret_cast<const uint8_t *>(hl.compensators.data());
                    out_blob.insert(out_blob.end(), pc, pc + n_comp * sizeof(llama_statequant_compensator));
                }
            }
        }
    } else {
        return false;
    }

    const uint32_t crc = llama_statequant_crc32(out_blob.data(), out_blob.size());
    append_pod(out_blob, crc);
    return true;
}

bool llama_statequant_deserialize(const uint8_t * data, size_t nbytes, llama_statequant_state & out) {
    if (!data || nbytes < 56u) return false;

    // Verify trailing CRC32
    uint32_t stored_crc = 0;
    std::memcpy(&stored_crc, data + nbytes - sizeof(uint32_t), sizeof(uint32_t));
    const uint32_t calc_crc = llama_statequant_crc32(data, nbytes - sizeof(uint32_t));
    if (stored_crc != calc_crc) {
        return false;
    }

    const size_t body_len = nbytes - sizeof(uint32_t);
    size_t off = 0;

    uint32_t magic = 0, version = 0, mode_u32 = 0, promoted_cnt = 0;
    uint64_t raw_bytes = 0;
    out = llama_statequant_state{};

    if (!read_pod(data, body_len, off, magic) || magic != LLAMA_STATEQUANT_MAGIC ||
        !read_pod(data, body_len, off, version) || version != LLAMA_STATEQUANT_VERSION ||
        !read_pod(data, body_len, off, mode_u32) ||
        !read_pod(data, body_len, off, out.H) ||
        !read_pod(data, body_len, off, out.K) ||
        !read_pod(data, body_len, off, out.V) ||
        !read_pod(data, body_len, off, out.cfg.damp_outlier_k) ||
        !read_pod(data, body_len, off, out.cfg.damp_promote_decay_thresh) ||
        !read_pod(data, body_len, off, out.cfg.leap_window_size) ||
        !read_pod(data, body_len, off, out.cfg.leap_compensator_slots) ||
        !read_pod(data, body_len, off, promoted_cnt) ||
        !read_pod(data, body_len, off, raw_bytes)) {
        return false;
    }

    // Hard upper caps to prevent OOM DoS or integer overflow on crafted headers
    static constexpr uint32_t kMaxHeads      = 1024u;
    static constexpr uint32_t kMaxDim        = 2048u;
    static constexpr uint32_t kMaxCompSlots  = 4096u;
    static constexpr uint64_t kMaxTotalElems = (1ULL << 29); // <= 2 GiB FP32 equivalent

    if (out.H == 0 || out.K == 0 || out.V == 0 ||
        out.H > kMaxHeads || out.K > kMaxDim || out.V > kMaxDim) {
        return false;
    }
    const uint64_t total_elems = static_cast<uint64_t>(out.H) * out.K * out.V;
    if (total_elems > kMaxTotalElems) {
        return false;
    }
    if (mode_u32 != static_cast<uint32_t>(LLAMA_STATEQUANT_DAMP_INT8) &&
        mode_u32 != static_cast<uint32_t>(LLAMA_STATEQUANT_LEAP_INT4)) {
        return false;
    }
    (void) promoted_cnt;
    (void) raw_bytes;
    out.cfg.mode = static_cast<llama_statequant_mode>(mode_u32);

    if (static_cast<size_t>(out.H) > body_len - off) return false;
    out.head_is_fp16.assign(data + off, data + off + out.H);
    off += out.H;
    for (uint32_t h = 0; h < out.H; ++h) {
        if (out.head_is_fp16[h] > 1u) return false;
    }

    if (static_cast<size_t>(out.H) * sizeof(float) > body_len - off) return false;
    out.head_decay_ema.resize(out.H);
    out.head_outlier_ratio.assign(out.H, 1.0f);
    out.head_last_rel_l2.assign(out.H, 0.0f);
    out.head_last_cosine.assign(out.H, 1.0f);
    for (uint32_t h = 0; h < out.H; ++h) {
        if (!read_pod(data, body_len, off, out.head_decay_ema[h])) return false;
    }

    const size_t head_elems = static_cast<size_t>(out.K) * out.V;

    if (out.cfg.mode == LLAMA_STATEQUANT_DAMP_INT8) {
        out.damp_heads.resize(out.H);
        for (uint32_t h = 0; h < out.H; ++h) {
            auto & hd = out.damp_heads[h];
            if (out.head_is_fp16[h]) {
                uint32_t n = 0;
                if (!read_pod(data, body_len, off, n) || static_cast<size_t>(n) != head_elems) return false;
                const size_t nb = static_cast<size_t>(n) * sizeof(uint16_t);
                if (nb > body_len - off) return false;
                hd.fp16_full.resize(n);
                std::memcpy(hd.fp16_full.data(), data + off, nb);
                off += nb;
            } else {
                uint32_t k_out = 0, n_i8_r = 0;
                if (!read_pod(data, body_len, off, k_out) ||
                    !read_pod(data, body_len, off, n_i8_r) ||
                    k_out > out.K || n_i8_r != out.K - k_out) {
                    return false;
                }

                // Overflow-safe remaining-byte verification BEFORE allocating per-head vectors
                const size_t br = static_cast<size_t>(k_out) * sizeof(uint16_t);
                const size_t bf = static_cast<size_t>(k_out) * out.V * sizeof(uint16_t);
                const size_t bs = static_cast<size_t>(n_i8_r) * sizeof(uint16_t);
                const size_t bq = static_cast<size_t>(n_i8_r) * out.V;
                if (br > body_len - off) return false;
                const size_t rem1 = (body_len - off) - br;
                if (bf > rem1) return false;
                const size_t rem2 = rem1 - bf;
                if (bs > rem2) return false;
                if (bq > rem2 - bs) return false;

                hd.outlier_rows.resize(k_out);
                hd.outlier_fp16.resize(static_cast<size_t>(k_out) * out.V);
                hd.row_scales.resize(n_i8_r);
                hd.int8_data.resize(static_cast<size_t>(n_i8_r) * out.V);

                if (k_out > 0) {
                    std::memcpy(hd.outlier_rows.data(), data + off, br); off += br;
                    std::memcpy(hd.outlier_fp16.data(), data + off, bf); off += bf;
                }
                if (n_i8_r > 0) {
                    std::memcpy(hd.row_scales.data(), data + off, bs); off += bs;
                    std::memcpy(hd.int8_data.data(),  data + off, bq); off += bq;
                }

                // Rebuild row_slot_map (reject out-of-range or duplicate outlier row indices)
                hd.row_slot_map.assign(out.K, 0);
                std::vector<uint8_t> is_out(out.K, 0);
                for (uint32_t j = 0; j < k_out; ++j) {
                    if (hd.outlier_rows[j] >= out.K || is_out[hd.outlier_rows[j]] != 0) return false;
                    is_out[hd.outlier_rows[j]] = 1;
                    hd.row_slot_map[hd.outlier_rows[j]] = -static_cast<int32_t>(j + 1u);
                }
                uint32_t i8_idx = 0;
                for (uint32_t r = 0; r < out.K; ++r) {
                    if (!is_out[r]) {
                        hd.row_slot_map[r] = static_cast<int32_t>(i8_idx++);
                    }
                }
                if (i8_idx != n_i8_r) return false;
            }
        }
        return off == body_len;
    }

    if (out.cfg.mode == LLAMA_STATEQUANT_LEAP_INT4) {
        out.leap_heads.resize(out.H);
        const uint32_t exp_nib = out.K * ((out.V + 1u) / 2u);
        const uint32_t exp_sc  = out.K * ((out.V + 31u) / 32u);
        for (uint32_t h = 0; h < out.H; ++h) {
            auto & hl = out.leap_heads[h];
            if (out.head_is_fp16[h]) {
                uint32_t n = 0;
                if (!read_pod(data, body_len, off, n) || static_cast<size_t>(n) != head_elems) return false;
                const size_t nb = static_cast<size_t>(n) * sizeof(uint16_t);
                if (nb > body_len - off) return false;
                hl.fp16_full.resize(n);
                std::memcpy(hl.fp16_full.data(), data + off, nb);
                off += nb;
            } else {
                uint32_t n_nib = 0, n_sc = 0, n_comp = 0;
                if (!read_pod(data, body_len, off, n_nib) || n_nib != exp_nib ||
                    !read_pod(data, body_len, off, n_sc)  || n_sc  != exp_sc  ||
                    !read_pod(data, body_len, off, n_comp) || n_comp > kMaxCompSlots) {
                    return false;
                }
                const size_t bn  = static_cast<size_t>(n_nib);
                const size_t bsc = static_cast<size_t>(n_sc) * sizeof(uint16_t);
                const size_t bcp = static_cast<size_t>(n_comp) * sizeof(llama_statequant_compensator);
                if (bn > body_len - off) return false;
                const size_t rem1 = (body_len - off) - bn;
                if (bsc > rem1) return false;
                if (bcp > rem1 - bsc) return false;

                hl.nibbles.assign(data + off, data + off + bn); off += bn;
                hl.group_scales.resize(n_sc);
                std::memcpy(hl.group_scales.data(), data + off, bsc); off += bsc;
                hl.compensators.resize(n_comp);
                if (n_comp > 0) {
                    std::memcpy(hl.compensators.data(), data + off, bcp); off += bcp;
                }
            }
        }
        return off == body_len;
    }

    return false;
}
