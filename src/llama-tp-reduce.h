#pragma once
// Host-side kernels of the tensor-parallel all-reduce (task 17): F16 <-> F32 conversion, accumulate and the overflow checks,
// vectorised (AVX2 + F16C, selected at run time; a scalar fallback gives bit-identical results) and, for large payloads,
// spread over a small persistent worker pool that the communicator owns (NOT the ggml threadpool: the graph threads are
// busy computing or spinning while a collective runs).
//
// Every function is element-wise, so the results are independent of the vector width and of the number of threads:
// acc = own + leaf1 + leaf2 is always evaluated in that order, each addition one IEEE float add.

#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define TP_REDUCE_X86 1
#endif

namespace tp_reduce {

inline bool have_avx2_f16c() {
#ifdef TP_REDUCE_X86
    static const bool v = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
    return v;
#else
    return false;
#endif
}

// ---- scalar references (also the fallback) -----------------------------------------------------------------------
inline void f16_to_f32_scalar(const uint16_t * h, float * d, size_t n) {
    ggml_fp16_to_fp32_row((const ggml_fp16_t *) h, d, (int64_t) n);
}
inline void f32_to_f16_scalar(const float * s, uint16_t * h, size_t n) {
    ggml_fp32_to_fp16_row(s, (ggml_fp16_t *) h, (int64_t) n);
}
inline void f16_acc_scalar(float * acc, const uint16_t * h, size_t n) {
    for (size_t i = 0; i < n; i++) {
        acc[i] += ggml_fp16_to_fp32((ggml_fp16_t) h[i]);
    }
}

#ifdef TP_REDUCE_X86
__attribute__((target("avx2,f16c"))) inline void f16_to_f32_avx2(const uint16_t * h, float * d, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(d + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (h + i))));
    }
    if (i < n) {
        f16_to_f32_scalar(h + i, d + i, n - i);
    }
}
__attribute__((target("avx2,f16c"))) inline void f16_acc_avx2(float * acc, const uint16_t * h, size_t n) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256 a = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (h + i)));
        const __m256 b = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (h + i + 8)));
        _mm256_storeu_ps(acc + i,     _mm256_add_ps(_mm256_loadu_ps(acc + i),     a));
        _mm256_storeu_ps(acc + i + 8, _mm256_add_ps(_mm256_loadu_ps(acc + i + 8), b));
    }
    if (i < n) {
        f16_acc_scalar(acc + i, h + i, n - i);
    }
}
__attribute__((target("avx2,f16c"))) inline void f32_to_f16_avx2(const float * s, uint16_t * h, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm_storeu_si128((__m128i *) (h + i), _mm256_cvtps_ph(_mm256_loadu_ps(s + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    }
    if (i < n) {
        f32_to_f16_scalar(s + i, h + i, n - i);
    }
}
__attribute__((target("avx2"))) inline void f32_acc_avx2(float * acc, const float * x, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(acc + i, _mm256_add_ps(_mm256_loadu_ps(acc + i), _mm256_loadu_ps(x + i)));
    }
    for (; i < n; i++) {
        acc[i] += x[i];
    }
}
// number of elements (0 or the block) -> true when any |d| >= limit or NaN in d[0, n); n % 8 == 0
__attribute__((target("avx2"))) inline bool any_unrepresentable_avx2(const float * d, size_t n) {
    const __m256 lim  = _mm256_set1_ps(65520.0f);
    const __m256 mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    __m256 bad = _mm256_setzero_ps();
    for (size_t i = 0; i < n; i += 8) {
        const __m256 a = _mm256_and_ps(_mm256_loadu_ps(d + i), mask);
        bad = _mm256_or_ps(bad, _mm256_cmp_ps(a, lim, _CMP_NLT_UQ)); // !(a < lim): true for >= and for NaN
    }
    return _mm256_movemask_ps(bad) != 0;
}
__attribute__((target("avx2"))) inline bool any_nonfinite_f32_avx2(const float * d, size_t n) {
    const __m256i expo = _mm256_set1_epi32(0x7f800000);
    __m256i bad = _mm256_setzero_si256();
    for (size_t i = 0; i < n; i += 8) {
        const __m256i v = _mm256_and_si256(_mm256_loadu_si256((const __m256i *) (d + i)), expo);
        bad = _mm256_or_si256(bad, _mm256_cmpeq_epi32(v, expo));
    }
    return _mm256_movemask_epi8(bad) != 0;
}
__attribute__((target("avx2"))) inline bool any_nonfinite_half_avx2(const uint16_t * h, size_t n) {
    const __m256i expo = _mm256_set1_epi16(0x7C00);
    __m256i bad = _mm256_setzero_si256();
    for (size_t i = 0; i < n; i += 16) {
        const __m256i v = _mm256_and_si256(_mm256_loadu_si256((const __m256i *) (h + i)), expo);
        bad = _mm256_or_si256(bad, _mm256_cmpeq_epi16(v, expo));
    }
    return _mm256_movemask_epi8(bad) != 0;
}
#endif

// ---- dispatching entry points (single thread, one range) ----------------------------------------------------------
inline void f16_to_f32(const uint16_t * h, float * d, size_t n) {
#ifdef TP_REDUCE_X86
    if (have_avx2_f16c()) { f16_to_f32_avx2(h, d, n); return; }
#endif
    f16_to_f32_scalar(h, d, n);
}
inline void f16_acc(float * acc, const uint16_t * h, size_t n) {
#ifdef TP_REDUCE_X86
    if (have_avx2_f16c()) { f16_acc_avx2(acc, h, n); return; }
#endif
    f16_acc_scalar(acc, h, n);
}
inline void f32_to_f16(const float * s, uint16_t * h, size_t n) {
#ifdef TP_REDUCE_X86
    if (have_avx2_f16c()) { f32_to_f16_avx2(s, h, n); return; }
#endif
    f32_to_f16_scalar(s, h, n);
}
inline void f32_acc(float * acc, const float * x, size_t n) {
#ifdef TP_REDUCE_X86
    if (have_avx2_f16c()) { f32_acc_avx2(acc, x, n); return; }
#endif
    for (size_t i = 0; i < n; i++) { acc[i] += x[i]; }
}

// Single-pass F16 sum -> F16 output with integrated non-finite check (returns true when all outputs are finite).
// Writes sequentially into `out` (safe and cacheline-burst-friendly when `out` is write-combined GPU staging memory).
inline bool f16_sum2_to_f16_scalar(const uint16_t * a, const uint16_t * b, uint16_t * out, size_t n) {
    bool ok = true;
    for (size_t i = 0; i < n; ++i) {
        const float s = ggml_fp16_to_fp32((ggml_fp16_t) a[i]) + ggml_fp16_to_fp32((ggml_fp16_t) b[i]);
        const uint16_t h = (uint16_t) ggml_fp32_to_fp16(s);
        out[i] = h;
        if ((h & 0x7c00u) == 0x7c00u) {
            ok = false;
        }
    }
    return ok;
}
inline bool f16_sum3_to_f16_scalar(const uint16_t * a, const uint16_t * b, const uint16_t * c, uint16_t * out, size_t n) {
    bool ok = true;
    for (size_t i = 0; i < n; ++i) {
        const float s = (ggml_fp16_to_fp32((ggml_fp16_t) a[i]) + ggml_fp16_to_fp32((ggml_fp16_t) b[i])) +
                        ggml_fp16_to_fp32((ggml_fp16_t) c[i]);
        const uint16_t h = (uint16_t) ggml_fp32_to_fp16(s);
        out[i] = h;
        if ((h & 0x7c00u) == 0x7c00u) {
            ok = false;
        }
    }
    return ok;
}
#ifdef TP_REDUCE_X86
__attribute__((target("avx2,f16c"))) inline bool f16_sum2_to_f16_avx2(const uint16_t * a, const uint16_t * b, uint16_t * out, size_t n) {
    const __m128i expo = _mm_set1_epi16(0x7C00);
    __m128i bad = _mm_setzero_si128();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256 s0 = _mm256_add_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (a + i))),
                                        _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (b + i))));
        const __m256 s1 = _mm256_add_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (a + i + 8))),
                                        _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (b + i + 8))));
        const __m128i h0 = _mm256_cvtps_ph(s0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m128i h1 = _mm256_cvtps_ph(s1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128((__m128i *) (out + i),     h0);
        _mm_storeu_si128((__m128i *) (out + i + 8), h1);
        bad = _mm_or_si128(bad, _mm_cmpeq_epi16(_mm_and_si128(h0, expo), expo));
        bad = _mm_or_si128(bad, _mm_cmpeq_epi16(_mm_and_si128(h1, expo), expo));
    }
    bool ok = _mm_movemask_epi8(bad) == 0;
    if (i < n) {
        ok &= f16_sum2_to_f16_scalar(a + i, b + i, out + i, n - i);
    }
    return ok;
}
__attribute__((target("avx2,f16c"))) inline bool f16_sum3_to_f16_avx2(const uint16_t * a, const uint16_t * b, const uint16_t * c, uint16_t * out, size_t n) {
    const __m128i expo = _mm_set1_epi16(0x7C00);
    __m128i bad = _mm_setzero_si128();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256 s0 = _mm256_add_ps(
            _mm256_add_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (a + i))),
                          _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (b + i)))),
            _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (c + i))));
        const __m256 s1 = _mm256_add_ps(
            _mm256_add_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (a + i + 8))),
                          _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (b + i + 8)))),
            _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (c + i + 8))));
        const __m128i h0 = _mm256_cvtps_ph(s0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m128i h1 = _mm256_cvtps_ph(s1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128((__m128i *) (out + i),     h0);
        _mm_storeu_si128((__m128i *) (out + i + 8), h1);
        bad = _mm_or_si128(bad, _mm_cmpeq_epi16(_mm_and_si128(h0, expo), expo));
        bad = _mm_or_si128(bad, _mm_cmpeq_epi16(_mm_and_si128(h1, expo), expo));
    }
    bool ok = _mm_movemask_epi8(bad) == 0;
    if (i < n) {
        ok &= f16_sum3_to_f16_scalar(a + i, b + i, c + i, out + i, n - i);
    }
    return ok;
}
#endif
inline bool f16_sum2_to_f16(const uint16_t * a, const uint16_t * b, uint16_t * out, size_t n) {
#ifdef TP_REDUCE_X86
    if (have_avx2_f16c()) { return f16_sum2_to_f16_avx2(a, b, out, n); }
#endif
    return f16_sum2_to_f16_scalar(a, b, out, n);
}
inline bool f16_sum3_to_f16(const uint16_t * a, const uint16_t * b, const uint16_t * c, uint16_t * out, size_t n) {
#ifdef TP_REDUCE_X86
    if (have_avx2_f16c()) { return f16_sum3_to_f16_avx2(a, b, c, out, n); }
#endif
    return f16_sum3_to_f16_scalar(a, b, c, out, n);
}

// ---- 8-bit wire (--tp-wire q8, prefill all-reduces only) ------------------------------------------------------------------
// Layout of one block of Q8_BLOCK = 32 elements: an F16 scale (2 bytes, little endian) followed by 32 int8 values (34 bytes,
// 8.5 bits per value). A vector of n elements is ceil(n / 32) blocks back to back; the last block is zero padded when n % 32 != 0
// (only its first n % 32 values are read back). q = clamp(rne(x / s), -127, 127) with s = the F16 value nearest to amax / 127
// (the F16 value, not the F32 one, is what the receiver sees, so the quantiser divides by it). amax = 0 or s underflowing to 0
// gives all-zero q. The error per element is at most s / 2 <= amax / 254 (1 + 2^-10) plus the clamp when s rounded down.
// Every step is one IEEE operation in the same order in the scalar and the AVX2 version, so the two are bit-identical.
constexpr size_t Q8_BLOCK       = 32;
constexpr size_t Q8_BLOCK_BYTES = 2 + Q8_BLOCK;

inline size_t q8_bytes(size_t n) { return (n + Q8_BLOCK - 1) / Q8_BLOCK * Q8_BLOCK_BYTES; }

// The F16 scale of a block whose largest magnitude is amax.
inline uint16_t q8_scale(float amax) {
    uint16_t h;
    const float s = amax / 127.0f;
    ggml_fp32_to_fp16_row(&s, (ggml_fp16_t *) &h, 1);
    return h;
}

// Scalar reference. Returns false when a block's scale is not finite in F16 (|x| >= ~8.3e6 or a non-finite x): the caller
// reports it as an overflow like the F16 wire does. `n` elements -> q8_bytes(n) bytes.
inline bool q8_quantize_scalar(const float * x, uint8_t * out, size_t n) {
    bool ok = true;
    for (size_t b = 0; b < n; b += Q8_BLOCK) {
        const size_t len = std::min(Q8_BLOCK, n - b);
        float amax = 0.0f;
        for (size_t i = 0; i < len; i++) {
            const float a = std::fabs(x[b + i]);
            amax = std::isnan(a) || a > amax ? a : amax; // a NaN propagates into the scale and is rejected below
            if (std::isnan(amax)) { break; }
        }
        const uint16_t sh = q8_scale(amax);
        float s;
        ggml_fp16_to_fp32_row((const ggml_fp16_t *) &sh, &s, 1);
        ok = ok && (sh & 0x7C00u) != 0x7C00u;
        const float inv = s > 0.0f ? 1.0f / s : 0.0f;
        uint8_t * o = out + b / Q8_BLOCK * Q8_BLOCK_BYTES;
        memcpy(o, &sh, 2);
        for (size_t i = 0; i < Q8_BLOCK; i++) {
            int q = 0;
            if (i < len && std::isfinite(x[b + i])) {
                q = (int) std::nearbyintf(x[b + i] * inv);
                q = q > 127 ? 127 : q < -127 ? -127 : q;
            }
            o[2 + i] = (uint8_t) (int8_t) q;
        }
    }
    return ok;
}

// acc[i] += q[i] * s for n elements of the q8 vector `in` (q8_bytes(n) bytes).
// The AVX2 path rounds the product and then adds (mul_ps, add_ps), so this reference must not fuse them: GCC contracts a*b + c across
// statements by default under GNU C++ with FMA available (-march=native), which would make the two differ in the last bit. Contraction
// is switched off for this function (GCC attribute; clang only contracts within one statement, and the product is its own statement); test-tp-reduce compares the two paths bit for bit.
#if defined(__clang__)
#define TP_REDUCE_NO_CONTRACT
#elif defined(__GNUC__)
#define TP_REDUCE_NO_CONTRACT __attribute__((optimize("fp-contract=off")))
#else
#define TP_REDUCE_NO_CONTRACT
#endif
TP_REDUCE_NO_CONTRACT inline void q8_acc_scalar(float * acc, const uint8_t * in, size_t n) {
    for (size_t b = 0; b < n; b += Q8_BLOCK) {
        const size_t  len = std::min(Q8_BLOCK, n - b);
        const uint8_t * o = in + b / Q8_BLOCK * Q8_BLOCK_BYTES;
        uint16_t sh;
        memcpy(&sh, o, 2);
        float s;
        ggml_fp16_to_fp32_row((const ggml_fp16_t *) &sh, &s, 1);
        for (size_t i = 0; i < len; i++) {
            const float d = (float) (int8_t) o[2 + i] * s; // rounded before the add (see above)
            acc[b + i] += d;
        }
    }
}

#ifdef TP_REDUCE_X86
// Quantises the whole blocks of x[0, n) (n % 32 == 0); the caller handles a tail with the scalar version.
__attribute__((target("avx2,f16c"))) inline bool q8_quantize_avx2_blocks(const float * x, uint8_t * out, size_t n) {
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 lo = _mm256_set1_ps(-127.0f), hi = _mm256_set1_ps(127.0f);
    bool ok = true;
    for (size_t b = 0; b < n; b += Q8_BLOCK) {
        __m256 v0 = _mm256_loadu_ps(x + b), v1 = _mm256_loadu_ps(x + b + 8), v2 = _mm256_loadu_ps(x + b + 16), v3 = _mm256_loadu_ps(x + b + 24);
        // non-finite anywhere in the block: handled by the scalar reference (rare, the caller fails the reduction)
        const __m256i expo = _mm256_set1_epi32(0x7f800000);
        __m256i bad = _mm256_or_si256(_mm256_or_si256(_mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v0), expo), expo),
                                                      _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v1), expo), expo)),
                                      _mm256_or_si256(_mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v2), expo), expo),
                                                      _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v3), expo), expo)));
        if (_mm256_movemask_epi8(bad) != 0) {
            ok = q8_quantize_scalar(x + b, out + b / Q8_BLOCK * Q8_BLOCK_BYTES, Q8_BLOCK) && ok;
            continue;
        }
        __m256 m = _mm256_max_ps(_mm256_max_ps(_mm256_and_ps(v0, absmask), _mm256_and_ps(v1, absmask)),
                                 _mm256_max_ps(_mm256_and_ps(v2, absmask), _mm256_and_ps(v3, absmask)));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        const float amax = _mm_cvtss_f32(m4);
        const uint16_t sh = q8_scale(amax);
        float s = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(sh)));
        ok = ok && (sh & 0x7C00u) != 0x7C00u;
        const __m256 inv = _mm256_set1_ps(s > 0.0f ? 1.0f / s : 0.0f);
        // cvtps uses the current rounding mode = round to nearest even, like nearbyintf in the scalar version
        const __m256i q0 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v0, inv), lo), hi));
        const __m256i q1 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v1, inv), lo), hi));
        const __m256i q2 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v2, inv), lo), hi));
        const __m256i q3 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v3, inv), lo), hi));
        // pack 4 x 8 int32 -> 32 int8 (lane order fixed up by the permute)
        const __m256i p01 = _mm256_packs_epi32(q0, q1), p23 = _mm256_packs_epi32(q2, q3);
        __m256i p = _mm256_packs_epi16(p01, p23);
        p = _mm256_permutevar8x32_epi32(p, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        uint8_t * o = out + b / Q8_BLOCK * Q8_BLOCK_BYTES;
        memcpy(o, &sh, 2);
        _mm256_storeu_si256((__m256i *) (o + 2), p);
    }
    return ok;
}

__attribute__((target("avx2"))) inline void q8_acc_avx2_blocks(float * acc, const uint8_t * in, size_t n) {
    for (size_t b = 0; b < n; b += Q8_BLOCK) {
        const uint8_t * o = in + b / Q8_BLOCK * Q8_BLOCK_BYTES;
        uint16_t sh;
        memcpy(&sh, o, 2);
        float s;
        ggml_fp16_to_fp32_row((const ggml_fp16_t *) &sh, &s, 1);
        const __m256 sv = _mm256_set1_ps(s);
        for (int j = 0; j < 4; j++) {
            const __m256i q = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) (o + 2 + 8 * j)));
            const __m256 d = _mm256_mul_ps(_mm256_cvtepi32_ps(q), sv);
            _mm256_storeu_ps(acc + b + 8 * j, _mm256_add_ps(_mm256_loadu_ps(acc + b + 8 * j), d));
        }
    }
}
#endif

inline bool q8_quantize(const float * x, uint8_t * out, size_t n) {
#ifdef TP_REDUCE_X86
    if (have_avx2_f16c()) {
        const size_t nb = n & ~(Q8_BLOCK - 1);
        bool ok = q8_quantize_avx2_blocks(x, out, nb);
        if (nb < n) { ok = q8_quantize_scalar(x + nb, out + nb / Q8_BLOCK * Q8_BLOCK_BYTES, n - nb) && ok; }
        return ok;
    }
#endif
    return q8_quantize_scalar(x, out, n);
}
inline void q8_acc(float * acc, const uint8_t * in, size_t n) {
#ifdef TP_REDUCE_X86
    if (have_avx2_f16c()) {
        const size_t nb = n & ~(Q8_BLOCK - 1);
        q8_acc_avx2_blocks(acc, in, nb);
        if (nb < n) { q8_acc_scalar(acc + nb, in + nb / Q8_BLOCK * Q8_BLOCK_BYTES, n - nb); }
        return;
    }
#endif
    q8_acc_scalar(acc, in, n);
}

// First index of a half with exponent all ones (inf/NaN), or -1.
inline int64_t first_nonfinite_half(const uint16_t * h, size_t n) {
    size_t i = 0;
#ifdef TP_REDUCE_X86
    if (have_avx2_f16c()) {
        const size_t nv = n & ~(size_t) 15;
        if (!any_nonfinite_half_avx2(h, nv)) { i = nv; }
    }
#endif
    for (; i < n; i++) {
        if ((h[i] & 0x7C00u) == 0x7C00u) { return (int64_t) i; }
    }
    return -1;
}
// First index of a float that is NaN or would round to inf in half (|x| >= 65520), or -1.
inline int64_t first_unrepresentable_f32(const float * d, size_t n) {
    size_t i = 0;
#ifdef TP_REDUCE_X86
    if (have_avx2_f16c()) {
        const size_t nv = n & ~(size_t) 7;
        if (!any_unrepresentable_avx2(d, nv)) { i = nv; }
    }
#endif
    for (; i < n; i++) {
        if (!(std::fabs(d[i]) < 65520.0f)) { return (int64_t) i; }
    }
    return -1;
}
// First index of a non-finite float, or -1.
inline int64_t first_nonfinite_f32(const float * d, size_t n) {
    size_t i = 0;
#ifdef TP_REDUCE_X86
    if (have_avx2_f16c()) {
        const size_t nv = n & ~(size_t) 7;
        if (!any_nonfinite_f32_avx2(d, nv)) { i = nv; }
    }
#endif
    for (; i < n; i++) {
        if (!std::isfinite(d[i])) { return (int64_t) i; }
    }
    return -1;
}

// ---- worker pool -------------------------------------------------------------------------------------------------
// Payloads below this many bytes are processed on the calling thread (a wake-up costs ~50 us).
constexpr size_t POOL_MIN_BYTES = 256 * 1024;

class pool {
public:
    // `n_workers` extra threads (the caller also works). LLAMA_TP_REDUCE_THREADS = total threads (1 = no pool).
    explicit pool(int total_threads = -1) {
        int t = total_threads;
        if (t < 0) {
            const char * e = getenv("LLAMA_TP_REDUCE_THREADS");
            t = e ? atoi(e) : 4;
        }
        t = std::max(1, std::min(t, 16));
        for (int i = 1; i < t; i++) {
            workers.emplace_back([this, i] { loop(i); });
        }
    }
    ~pool() {
        {
            std::lock_guard<std::mutex> lk(m);
            quit = true;
            gen++;
        }
        cv.notify_all();
        for (auto & w : workers) { w.join(); }
    }
    int threads() const { return (int) workers.size() + 1; }

    // fn(begin, end) over [0, n) in `align`-multiple slices; slices run concurrently when n * bytes_per_elem >= POOL_MIN_BYTES.
    // One caller at a time (the communicator is used by one thread per rank).
    void run(size_t n, size_t bytes_per_elem, const std::function<void(size_t, size_t)> & fn, size_t align = 16) {
        const size_t nt = workers.empty() || n * bytes_per_elem < POOL_MIN_BYTES ? 1 : workers.size() + 1;
        if (nt == 1) {
            fn(0, n);
            return;
        }
        size_t per = (n + nt - 1) / nt;
        per = (per + align - 1) / align * align;
        {
            std::lock_guard<std::mutex> lk(m);
            job = &fn;
            job_n = n;
            job_per = per;
            pending.store((int) workers.size());
            gen++;
        }
        cv.notify_all();
        slice(0);
        while (pending.load(std::memory_order_acquire) > 0) {
            std::this_thread::yield();
        }
    }

private:
    void slice(size_t idx) {
        const size_t b = idx * job_per;
        const size_t e = std::min(job_n, b + job_per);
        if (b < e) { (*job)(b, e); }
    }
    void loop(int idx) {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(m);
                cv.wait(lk, [&] { return gen != seen; });
                seen = gen;
                if (quit) { return; }
            }
            slice((size_t) idx);
            pending.fetch_sub(1, std::memory_order_release);
        }
    }
    std::vector<std::thread>                           workers;
    std::mutex                                         m;
    std::condition_variable                            cv;
    uint64_t                                           gen = 0;
    bool                                               quit = false;
    const std::function<void(size_t, size_t)> *        job = nullptr;
    size_t                                             job_n = 0, job_per = 0;
    std::atomic<int>                                   pending{0};
};

// Parallel wrappers (all fixed-order element-wise, so identical to the single-threaded result).
inline void f16_to_f32(pool & p, const uint16_t * h, float * d, size_t n) {
    p.run(n, 6, [&](size_t b, size_t e) { f16_to_f32(h + b, d + b, e - b); });
}
inline void f32_to_f16(pool & p, const float * s, uint16_t * h, size_t n) {
    p.run(n, 6, [&](size_t b, size_t e) { f32_to_f16(s + b, h + b, e - b); });
}
// Quantises x[0, n) into q8_bytes(n) bytes on the pool (slices are whole blocks, so the result equals the single-thread one).
// False when any block's scale is not finite in F16.
inline bool q8_quantize(pool & p, const float * x, uint8_t * out, size_t n) {
    std::atomic<bool> ok{true};
    p.run(n, 5, [&](size_t b, size_t e) {
        if (!q8_quantize(x + b, out + b / Q8_BLOCK * Q8_BLOCK_BYTES, e - b)) { ok.store(false); }
    }, Q8_BLOCK);
    return ok.load();
}
inline int64_t first_unrepresentable_f32(pool & p, const float * d, size_t n) {
    std::atomic<int64_t> best{INT64_MAX};
    p.run(n, 4, [&](size_t b, size_t e) {
        const int64_t r = first_unrepresentable_f32(d + b, e - b);
        if (r >= 0) {
            int64_t cur = best.load();
            while ((int64_t) b + r < cur && !best.compare_exchange_weak(cur, (int64_t) b + r)) {}
        }
    });
    return best.load() == INT64_MAX ? -1 : best.load();
}
inline int64_t first_nonfinite_half(pool & p, const uint16_t * h, size_t n) {
    std::atomic<int64_t> best{INT64_MAX};
    p.run(n, 2, [&](size_t b, size_t e) {
        const int64_t r = first_nonfinite_half(h + b, e - b);
        if (r >= 0) {
            int64_t cur = best.load();
            while ((int64_t) b + r < cur && !best.compare_exchange_weak(cur, (int64_t) b + r)) {}
        }
    });
    return best.load() == INT64_MAX ? -1 : best.load();
}
inline int64_t first_nonfinite_f32(pool & p, const float * d, size_t n) {
    std::atomic<int64_t> best{INT64_MAX};
    p.run(n, 4, [&](size_t b, size_t e) {
        const int64_t r = first_nonfinite_f32(d + b, e - b);
        if (r >= 0) {
            int64_t cur = best.load();
            while ((int64_t) b + r < cur && !best.compare_exchange_weak(cur, (int64_t) b + r)) {}
        }
    });
    return best.load() == INT64_MAX ? -1 : best.load();
}

} // namespace tp_reduce
