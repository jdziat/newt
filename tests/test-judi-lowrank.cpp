// Standalone unit + benchmark test for Pillar 2:
//   - JuDi / FSD / DIVERSED Training-Free KL-Divergence Relaxed Verifier
//   - EAGLE-4 Low-Rank Draft LM Head (d_model -> r -> n_vocab)

#include "llama-judi-verify.h"
#include "llama-lowrank-head.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#    include <immintrin.h>
#endif

namespace {

int g_failures = 0;

#define CHECK(cond, ...)                                                                        \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL [%s:%d] (%s): ", __FILE__, __LINE__, #cond);             \
            std::fprintf(stderr, __VA_ARGS__);                                                  \
            std::fprintf(stderr, "\n");                                                         \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

#define CHECK_NEAR(a, b, tol, label)                                                            \
    CHECK(std::fabs(static_cast<double>(a) - static_cast<double>(b)) <= static_cast<double>(tol), \
          "%s: got %.8g expected %.8g (tol %.3g)", label, static_cast<double>(a),               \
          static_cast<double>(b), static_cast<double>(tol))

// Reference two-pass double-precision softmax + entropy + D_KL + TV.
struct ref_dist_stats {
    int32_t argmax   = -1;
    double  p_max    = 0.0;
    double  p_draft  = 0.0;
    double  entropy  = 0.0;
    double  delta_kl = 0.0;
    double  dist_kl  = -1.0;
    double  tv_dist  = -1.0;
};

ref_dist_stats ref_eval_two_pass(
        const std::vector<float> & tgt,
        const std::vector<float> * drf,
        int32_t                    draft_tok,
        double                     temp) {
    const int32_t V = static_cast<int32_t>(tgt.size());
    double max_t = -std::numeric_limits<double>::infinity();
    int32_t argmax = -1;
    for (int32_t i = 0; i < V; ++i) {
        if (std::isfinite(tgt[i])) {
            const double z = static_cast<double>(tgt[i]) / temp;
            if (argmax < 0 || z > max_t) {
                max_t  = z;
                argmax = i;
            }
        }
    }
    std::vector<double> pt(static_cast<size_t>(V), 0.0);
    double sum_t = 0.0;
    for (int32_t i = 0; i < V; ++i) {
        if (std::isfinite(tgt[i])) {
            pt[i] = std::exp(static_cast<double>(tgt[i]) / temp - max_t);
            sum_t += pt[i];
        }
    }
    double ent = 0.0;
    for (int32_t i = 0; i < V; ++i) {
        pt[i] /= sum_t;
        if (pt[i] > 1e-30) {
            ent -= pt[i] * std::log(pt[i]);
        }
    }

    ref_dist_stats r;
    r.argmax   = argmax;
    r.p_max    = pt[static_cast<size_t>(argmax)];
    r.p_draft  = pt[static_cast<size_t>(draft_tok)];
    r.entropy  = ent;
    r.delta_kl = (draft_tok == argmax) ? 0.0 : std::log(r.p_max / std::max(r.p_draft, 1e-12));

    if (drf != nullptr) {
        double max_d = -std::numeric_limits<double>::infinity();
        for (int32_t i = 0; i < V; ++i) {
            if (std::isfinite((*drf)[i])) {
                max_d = std::max(max_d, static_cast<double>((*drf)[i]) / temp);
            }
        }
        std::vector<double> pd(static_cast<size_t>(V), 0.0);
        double sum_d = 0.0;
        for (int32_t i = 0; i < V; ++i) {
            if (std::isfinite((*drf)[i])) {
                pd[i] = std::exp(static_cast<double>((*drf)[i]) / temp - max_d);
                sum_d += pd[i];
            }
        }
        double kl = 0.0;
        double l1 = 0.0;
        for (int32_t i = 0; i < V; ++i) {
            pd[i] /= sum_d;
            l1 += std::fabs(pd[i] - pt[i]);
            if (pd[i] > 1e-30) {
                kl += pd[i] * std::log(pd[i] / std::max(pt[i], 1e-30));
            }
        }
        r.dist_kl = kl;
        r.tv_dist = 0.5 * l1;
    }
    return r;
}

float test_f16_to_f32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            uint32_t m = mant, e = 127u - 14u;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            out = sign | (e << 23) | ((m & 0x03FFu) << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
#endif
}

uint16_t test_f32_to_f16(float f) {
#if defined(__F16C__)
    return static_cast<uint16_t>(_cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
#else
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t absx = x & 0x7FFFFFFFu;
    if (absx >= 0x47800000u) return static_cast<uint16_t>(sign | 0x7C00u);
    if (absx < 0x38800000u) return static_cast<uint16_t>(sign);
    return static_cast<uint16_t>(sign | ((absx + 0xC8000FFFu) >> 13));
#endif
}

// Fast AVX2-FMA dense F32 LM head reference (multi-threaded) for fair wall-clock comparison.
void dense_lm_head_f32(
        const float * W,
        const float * hidden,
        int32_t       n_vocab,
        int32_t       d_model,
        int32_t       n_tokens,
        float       * out_logits,
        int32_t       n_threads) {
    auto worker = [&](int32_t v0, int32_t v1) {
        for (int32_t t = 0; t < n_tokens; ++t) {
            const float * x   = hidden + static_cast<size_t>(t) * d_model;
            float       * dst = out_logits + static_cast<size_t>(t) * n_vocab;
            for (int32_t v = v0; v < v1; ++v) {
                const float * w = W + static_cast<size_t>(v) * d_model;
                int32_t j = 0;
                float sum = 0.0f;
#if defined(__AVX2__) && defined(__FMA__)
                __m256 a0 = _mm256_setzero_ps();
                __m256 a1 = _mm256_setzero_ps();
                for (; j + 15 < d_model; j += 16) {
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + j), _mm256_loadu_ps(x + j), a0);
                    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + j + 8), _mm256_loadu_ps(x + j + 8), a1);
                }
                a0 = _mm256_add_ps(a0, a1);
                for (; j + 7 < d_model; j += 8) {
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + j), _mm256_loadu_ps(x + j), a0);
                }
                const __m128 lo = _mm256_castps256_ps128(a0);
                const __m128 hi = _mm256_extractf128_ps(a0, 1);
                __m128 s = _mm_add_ps(lo, hi);
                __m128 sh = _mm_movehdup_ps(s);
                s = _mm_add_ps(s, sh);
                sh = _mm_movehl_ps(sh, s);
                s = _mm_add_ss(s, sh);
                sum = _mm_cvtss_f32(s);
#endif
                for (; j < d_model; ++j) {
                    sum += w[j] * x[j];
                }
                dst[v] = sum;
            }
        }
    };

    if (n_threads <= 1) {
        worker(0, n_vocab);
        return;
    }
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(n_threads));
    for (int32_t tid = 0; tid < n_threads; ++tid) {
        const int32_t v0 = static_cast<int32_t>((static_cast<int64_t>(n_vocab) * tid) / n_threads);
        const int32_t v1 = static_cast<int32_t>((static_cast<int64_t>(n_vocab) * (tid + 1)) / n_threads);
        threads.emplace_back(worker, v0, v1);
    }
    for (auto & th : threads) {
        th.join();
    }
}

// Fast AVX2-F16C dense F16 LM head reference for fair bandwidth-matched comparison.
void dense_lm_head_f16(
        const uint16_t * W_f16,
        const float    * hidden,
        int32_t          n_vocab,
        int32_t          d_model,
        int32_t          n_tokens,
        float          * out_logits,
        int32_t          n_threads) {
    auto worker = [&](int32_t v0, int32_t v1) {
        for (int32_t t = 0; t < n_tokens; ++t) {
            const float * x   = hidden + static_cast<size_t>(t) * d_model;
            float       * dst = out_logits + static_cast<size_t>(t) * n_vocab;
            for (int32_t v = v0; v < v1; ++v) {
                const uint16_t * w = W_f16 + static_cast<size_t>(v) * d_model;
                int32_t j = 0;
                float sum = 0.0f;
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
                __m256 a0 = _mm256_setzero_ps();
                __m256 a1 = _mm256_setzero_ps();
                for (; j + 15 < d_model; j += 16) {
                    const __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(w + j)));
                    const __m256 w1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(w + j + 8)));
                    a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + j), a0);
                    a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + j + 8), a1);
                }
                a0 = _mm256_add_ps(a0, a1);
                for (; j + 7 < d_model; j += 8) {
                    const __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(w + j)));
                    a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + j), a0);
                }
                const __m128 lo = _mm256_castps256_ps128(a0);
                const __m128 hi = _mm256_extractf128_ps(a0, 1);
                __m128 s = _mm_add_ps(lo, hi);
                __m128 sh = _mm_movehdup_ps(s);
                s = _mm_add_ps(s, sh);
                sh = _mm_movehl_ps(sh, s);
                s = _mm_add_ss(s, sh);
                sum = _mm_cvtss_f32(s);
#endif
                for (; j < d_model; ++j) {
                    sum += test_f16_to_f32(w[j]) * x[j];
                }
                dst[v] = sum;
            }
        }
    };

    if (n_threads <= 1) {
        worker(0, n_vocab);
        return;
    }
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(n_threads));
    for (int32_t tid = 0; tid < n_threads; ++tid) {
        const int32_t v0 = static_cast<int32_t>((static_cast<int64_t>(n_vocab) * tid) / n_threads);
        const int32_t v1 = static_cast<int32_t>((static_cast<int64_t>(n_vocab) * (tid + 1)) / n_threads);
        threads.emplace_back(worker, v0, v1);
    }
    for (auto & th : threads) {
        th.join();
    }
}

// =============================================================================
// Part 1: JuDi / FSD / DIVERSED Verifier Tests
// =============================================================================

void test_judi_single_pass_numerics() {
    std::printf("[JuDi] 1.1 Single-pass exactness & extreme-logit stability...\n");
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 2.5f);

    const int32_t V = 4096;
    std::vector<float> tgt(V);
    std::vector<float> drf(V);

    for (float offset : { 0.0f, 10000.0f, -10000.0f }) {
        for (int32_t i = 0; i < V; ++i) {
            tgt[i] = offset + dist(rng);
            drf[i] = tgt[i] + 0.35f * dist(rng);
        }
        tgt[17] = -std::numeric_limits<float>::infinity();
        drf[17] = -std::numeric_limits<float>::infinity();
        tgt[99] = offset + 11.5f;
        tgt[42] = offset + 11.1f;
        drf[42] = offset + 11.4f;
        drf[99] = offset + 11.0f;

        llama_judi_config cfg = llama_judi_config_default();
        cfg.relaxed_kl = 0.6f;
        cfg.eval_temp  = 0.85f;
        cfg.dist_top_k = 0; // exact full-vocab D_KL and TV

        const auto ev  = llama_judi_eval_token(tgt.data(), drf.data(), V, 42, 0.0, 0, &cfg);
        const auto ref = ref_eval_two_pass(tgt, &drf, 42, 0.85);

        CHECK(ev.argmax_token == ref.argmax, "argmax mismatch");
        CHECK_NEAR(ev.p_target_max, ref.p_max, 1e-5, "p_target_max");
        CHECK_NEAR(ev.p_target_draft, ref.p_draft, 1e-5, "p_target_draft");
        CHECK_NEAR(ev.entropy, ref.entropy, 1e-5, "entropy");
        CHECK_NEAR(ev.delta_kl, ref.delta_kl, 1e-5, "delta_kl");
        CHECK_NEAR(ev.dist_kl, ref.dist_kl, 1e-4, "dist_kl exact");
        CHECK_NEAR(ev.tv_dist, ref.tv_dist, 1e-5, "tv_dist exact");

        // Also check top-K fast approximation stays close to exact.
        cfg.dist_top_k = 128;
        const auto ev_k = llama_judi_eval_token(tgt.data(), drf.data(), V, 42, 0.0, 0, &cfg);
        CHECK_NEAR(ev_k.entropy, ref.entropy, 1e-5, "entropy topk mode");
        CHECK_NEAR(ev_k.tv_dist, ref.tv_dist, 0.02, "tv_dist topk approx");
    }
}

void test_judi_lossless_and_gates() {
    std::printf("[JuDi] 1.2 Lossless invariance, low-entropy block, p_floor, KL, TV, budget, streak...\n");
    const int32_t V = 1024;
    std::vector<float> logits(V, -5.0f);

    // (a) Strictly lossless when relaxed_kl == 0
    {
        std::mt19937 rng(123);
        std::normal_distribution<float> nd(0.0f, 1.5f);
        const int32_t B = 12;
        std::vector<float> block_logits(static_cast<size_t>(B + 1) * V);
        std::vector<int32_t> draft_toks(B);
        llama_judi_config cfg = llama_judi_config_default(); // relaxed_kl = 0.0f
        CHECK(!llama_judi_is_active(&cfg), "default config must be inactive/lossless");

        llama_judi_state st{};
        llama_judi_state_reset(&st);

        for (int trial = 0; trial < 50; ++trial) {
            for (auto & v : block_logits) v = nd(rng);
            std::vector<int32_t> expected_argmax(B + 1);
            for (int32_t r = 0; r <= B; ++r) {
                const float * row = block_logits.data() + static_cast<size_t>(r) * V;
                expected_argmax[r] = static_cast<int32_t>(std::max_element(row, row + V) - row);
            }
            const int32_t match_len = trial % (B + 1);
            for (int32_t i = 0; i < B; ++i) {
                draft_toks[i] = (i < match_len) ? expected_argmax[i] : ((expected_argmax[i] + 1) % V);
            }
            std::vector<int32_t> accepted(B, -1);
            const auto res = llama_judi_verify_block(
                    block_logits.data(), nullptr, V, draft_toks.data(), B, B + 1, &cfg, &st,
                    accepted.data(), nullptr);
            CHECK(res.n_accepted == match_len, "lossless n_accepted mismatch (%d vs %d)", res.n_accepted, match_len);
            CHECK(res.n_exact == match_len && res.n_relaxed == 0, "lossless must have 0 relaxed");
            CHECK(res.bonus_token == expected_argmax[match_len], "lossless bonus_token mismatch");
            CHECK(res.block_kl == 0.0 && st.cum_kl == 0.0, "lossless KL must be 0");
        }
    }

    // (b) Low-entropy code/math position: x* has p ~ 0.97, x_d has p ~ 0.029 -> H ~ 0.14 < 0.30
    {
        std::fill(logits.begin(), logits.end(), -20.0f);
        logits[10] = 3.5f;  // x*
        logits[11] = 0.0f;  // runner-up
        llama_judi_config cfg = llama_judi_config_default();
        cfg.relaxed_kl  = 5.0f;  // generous KL
        cfg.p_floor     = 0.01f; // generous p_floor
        cfg.entropy_min = 0.30f; // strict entropy gate
        const auto ev = llama_judi_eval_token(logits.data(), nullptr, V, 11, 0.0, 0, &cfg);
        CHECK(ev.entropy < 0.30f, "expected low entropy, got %.4f", ev.entropy);
        CHECK(!ev.accepted && ev.decision == LLAMA_JUDI_REJECT_ENTROPY,
              "low-entropy token must be blocked by entropy gate, got %s",
              llama_judi_decision_name(ev.decision));
    }

    // (c) High-entropy position: test p_floor, delta_kl, tv_max, streak, and seq_kl_budget
    {
        std::fill(logits.begin(), logits.end(), -20.0f);
        logits[0] = 2.0f; // p ~ 0.34
        logits[1] = 1.8f; // p ~ 0.28, delta_kl = 0.20
        logits[2] = 1.6f; // p ~ 0.23, delta_kl = 0.40
        logits[3] = 1.0f; // p ~ 0.125, delta_kl = 1.00
        logits[4] = -0.5f; // p ~ 0.028 < 0.05

        llama_judi_config cfg = llama_judi_config_default();
        cfg.relaxed_kl    = 0.50f;
        cfg.entropy_min   = 0.30f;
        cfg.p_floor       = 0.05f;
        cfg.seq_kl_budget = 0.70f;
        cfg.max_streak    = 2;
        cfg.tv_max        = 0.35f;

        // Exact match always accepted with delta_kl = 0.
        auto ev0 = llama_judi_eval_token(logits.data(), nullptr, V, 0, 0.0, 0, &cfg);
        CHECK(ev0.accepted && ev0.decision == LLAMA_JUDI_EXACT_ACCEPT && ev0.delta_kl == 0.0f,
              "exact match failed");

        // Token 1: high entropy (~1.4), p ~ 0.28 >= 0.05, delta_kl ~ 0.20 <= 0.50 -> RELAXED_ACCEPT
        auto ev1 = llama_judi_eval_token(logits.data(), nullptr, V, 1, 0.0, 0, &cfg);
        CHECK(ev1.accepted && ev1.decision == LLAMA_JUDI_RELAXED_ACCEPT, "token 1 should relax");
        CHECK_NEAR(ev1.delta_kl, 0.20f, 1e-4f, "token 1 delta_kl");

        // Token 4: p ~ 0.028 < p_floor (0.05) -> REJECT_P_FLOOR
        auto ev4 = llama_judi_eval_token(logits.data(), nullptr, V, 4, 0.0, 0, &cfg);
        CHECK(!ev4.accepted && ev4.decision == LLAMA_JUDI_REJECT_P_FLOOR, "token 4 should fail p_floor");

        // Token 3: p ~ 0.125 >= 0.05, delta_kl = 1.0 > 0.50 -> REJECT_KL
        auto ev3 = llama_judi_eval_token(logits.data(), nullptr, V, 3, 0.0, 0, &cfg);
        CHECK(!ev3.accepted && ev3.decision == LLAMA_JUDI_REJECT_KL, "token 3 should fail delta_kl");

        // Streak cap: cur_streak == 2 >= max_streak (2) -> REJECT_STREAK
        auto ev_st = llama_judi_eval_token(logits.data(), nullptr, V, 1, 0.0, 2, &cfg);
        CHECK(!ev_st.accepted && ev_st.decision == LLAMA_JUDI_REJECT_STREAK, "streak cap failed");

        // Budget cap: cum_kl = 0.60, delta_kl = 0.20 -> 0.80 > 0.70 -> REJECT_BUDGET
        auto ev_bg = llama_judi_eval_token(logits.data(), nullptr, V, 1, 0.60, 0, &cfg);
        CHECK(!ev_bg.accepted && ev_bg.decision == LLAMA_JUDI_REJECT_BUDGET, "budget cap failed");

        // TV gate: draft distribution very different from target -> REJECT_TV
        std::vector<float> bad_draft(V, -20.0f);
        bad_draft[500] = 10.0f; // TV ~ 1.0 > 0.35
        auto ev_tv = llama_judi_eval_token(logits.data(), bad_draft.data(), V, 1, 0.0, 0, &cfg);
        CHECK(!ev_tv.accepted && ev_tv.decision == LLAMA_JUDI_REJECT_TV && ev_tv.tv_dist > 0.9f,
              "TV gate failed (tv=%.3f, dec=%s)", ev_tv.tv_dist, llama_judi_decision_name(ev_tv.decision));

        // Block test: [relax, relax, exact, relax, relax, relax] with max_streak=2, budget=0.70
        // Pos 0: relax (cum=0.20, streak=1)
        // Pos 1: relax (cum=0.40, streak=2)
        // Pos 2: exact (cum=0.40, streak=0) -> streak resets!
        // Pos 3: relax (cum=0.60, streak=1)
        // Pos 4: relax -> cum+0.20 = 0.80 > 0.70 -> REJECT_BUDGET!
        const int32_t B = 6;
        std::vector<float> blk(static_cast<size_t>(B + 1) * V);
        for (int32_t r = 0; r <= B; ++r) {
            std::memcpy(blk.data() + static_cast<size_t>(r) * V, logits.data(), static_cast<size_t>(V) * sizeof(float));
        }
        int32_t draft_seq[B] = { 1, 1, 0, 1, 1, 1 };
        llama_judi_state st{};
        llama_judi_state_reset(&st);
        const auto br = llama_judi_verify_block(
                blk.data(), nullptr, V, draft_seq, B, B + 1, &cfg, &st, nullptr, nullptr);
        CHECK(br.n_accepted == 4, "expected 4 accepted before budget cap, got %d", br.n_accepted);
        CHECK(br.n_exact == 1 && br.n_relaxed == 3, "expected 1 exact + 3 relaxed, got %d + %d", br.n_exact, br.n_relaxed);
        CHECK(br.stop_reason == LLAMA_JUDI_REJECT_BUDGET, "expected REJECT_BUDGET, got %s",
              llama_judi_decision_name(br.stop_reason));
        CHECK(br.bonus_token == 0, "expected exact argmax bonus token 0");
        CHECK(st.cur_streak == 0, "bonus token must reset cur_streak to 0");
        CHECK_NEAR(st.cum_kl, 0.60, 1e-4, "cum_kl after 3 relaxed accepts");
    }

    // (d) Environment variable parsing
    {
        setenv("LLAMA_SPEC_RELAXED_KL", "0.35", 1);
        setenv("LLAMA_SPEC_JUDI_TV_MAX", "0.42", 1);
        setenv("LLAMA_SPEC_JUDI_SEQ_KL_BUDGET", "6.5", 1);
        setenv("LLAMA_SPEC_JUDI_ENTROPY_MIN", "0.45", 1);
        setenv("LLAMA_SPEC_JUDI_P_FLOOR", "0.08", 1);
        setenv("LLAMA_SPEC_JUDI_MAX_STREAK", "3", 1);

        const auto env_cfg = llama_judi_config_from_env();
        CHECK_NEAR(env_cfg.relaxed_kl, 0.35f, 1e-6f, "env relaxed_kl");
        CHECK_NEAR(env_cfg.tv_max, 0.42f, 1e-6f, "env tv_max");
        CHECK_NEAR(env_cfg.seq_kl_budget, 6.5f, 1e-6f, "env seq_kl_budget");
        CHECK_NEAR(env_cfg.entropy_min, 0.45f, 1e-6f, "env entropy_min");
        CHECK_NEAR(env_cfg.p_floor, 0.08f, 1e-6f, "env p_floor");
        CHECK(env_cfg.max_streak == 3, "env max_streak");

        unsetenv("LLAMA_SPEC_RELAXED_KL");
        unsetenv("LLAMA_SPEC_JUDI_TV_MAX");
        unsetenv("LLAMA_SPEC_JUDI_SEQ_KL_BUDGET");
        unsetenv("LLAMA_SPEC_JUDI_ENTROPY_MIN");
        unsetenv("LLAMA_SPEC_JUDI_P_FLOOR");
        unsetenv("LLAMA_SPEC_JUDI_MAX_STREAK");
    }
}

void test_judi_acceptance_lift_benchmark() {
    std::printf("[JuDi] 1.3 Acceptance-length lift on realistic mixed low/high-entropy blocks...\n");
    const int32_t V        = 16384;
    const int32_t B        = 16;
    const int32_t n_blocks = 120;

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::normal_distribution<float> noise(0.0f, 0.55f);

    // Pre-generate target logits + draft predictions for 120 blocks of 16 tokens.
    // 30% of positions are deterministic code/math (H < 0.2), 70% are high-entropy prose (H ~ 1.5..2.3).
    std::vector<std::vector<float>>   all_target(n_blocks, std::vector<float>(static_cast<size_t>(B + 1) * V, -12.0f));
    std::vector<std::vector<int32_t>> all_draft(n_blocks, std::vector<int32_t>(B, 0));
    std::vector<std::vector<bool>>    is_low_ent(n_blocks, std::vector<bool>(B, false));

    for (int32_t blk = 0; blk < n_blocks; ++blk) {
        for (int32_t pos = 0; pos <= B; ++pos) {
            float * row = all_target[blk].data() + static_cast<size_t>(pos) * V;
            const bool low_e = (pos < B) && (u01(rng) < 0.30f);
            if (pos < B) {
                is_low_ent[blk][pos] = low_e;
            }
            if (low_e) {
                // Sharp deterministic token: p(0) ~ 0.985, H ~ 0.09 < 0.30
                row[0] = 6.0f;
                row[1] = 1.5f;
                row[2] = 0.0f;
                // Draft agrees 92% of the time on deterministic tokens, misses 8%
                if (pos < B) {
                    all_draft[blk][pos] = (u01(rng) < 0.92f) ? 0 : 1;
                }
            } else {
                // Realistic high-entropy prose distribution over top-12 plausible continuations
                for (int32_t k = 0; k < 12; ++k) {
                    row[k] = 3.2f - 0.16f * static_cast<float>(k) + 0.10f * noise(rng);
                }
                // Draft is a noisy approximation of target logits
                int32_t best_d   = 0;
                float   best_val = -1e9f;
                for (int32_t k = 0; k < 12; ++k) {
                    const float dv = row[k] + noise(rng);
                    if (dv > best_val) {
                        best_val = dv;
                        best_d   = k;
                    }
                }
                if (pos < B) {
                    all_draft[blk][pos] = best_d;
                }
            }
        }
    }

    double base_tau = 0.0;
    for (float rkl : { 0.0f, 0.25f, 0.45f, 0.65f }) {
        llama_judi_config cfg = llama_judi_config_default();
        cfg.relaxed_kl    = rkl;
        cfg.entropy_min   = 0.30f;
        cfg.p_floor       = 0.05f;
        cfg.seq_kl_budget = -1.0f; // evaluate per-block behavior across independent sequences
        cfg.max_streak    = 3;

        llama_judi_state st{};
        llama_judi_state_reset(&st);

        int64_t total_emitted = 0;
        int64_t low_ent_relaxed = 0;
        std::vector<llama_judi_token_eval> evs(B);

        for (int32_t blk = 0; blk < n_blocks; ++blk) {
            st.cur_streak = 0;
            const auto res = llama_judi_verify_block(
                    all_target[blk].data(), nullptr, V, all_draft[blk].data(), B, B + 1,
                    &cfg, &st, nullptr, evs.data());
            total_emitted += res.n_accepted + 1;
            for (int32_t i = 0; i < res.n_accepted; ++i) {
                if (is_low_ent[blk][i] && evs[i].decision == LLAMA_JUDI_RELAXED_ACCEPT) {
                    ++low_ent_relaxed;
                }
            }
        }
        const double mean_tau = static_cast<double>(total_emitted) / n_blocks;
        if (rkl == 0.0f) {
            base_tau = mean_tau;
        }
        const double lift_pct = (mean_tau / base_tau - 1.0) * 100.0;
        const double mean_kl_per_tok = (total_emitted > 0) ? (st.cum_kl / total_emitted) : 0.0;
        std::printf("  relaxed_kl=%.2f -> mean_tau=%.2f (+%5.1f%% lift), exact=%llu, relaxed=%llu (%.1f%%), mean_kl/tok=%.4f, low_ent_relaxed=%lld\n",
                    rkl, mean_tau, lift_pct,
                    static_cast<unsigned long long>(st.n_exact_accepted),
                    static_cast<unsigned long long>(st.n_relaxed_accepted),
                    llama_judi_relaxed_ratio(st) * 100.0,
                    mean_kl_per_tok,
                    static_cast<long long>(low_ent_relaxed));

        CHECK(low_ent_relaxed == 0, "low-entropy positions must NEVER be relaxed!");
        if (rkl >= 0.45f) {
            CHECK(mean_tau > base_tau * 1.20, "expected >=20%% acceptance-length lift at relaxed_kl=%.2f", rkl);
        }
    }
}

// =============================================================================
// Part 2: EAGLE-4 Low-Rank Draft LM Head Tests
// =============================================================================

void test_lowrank_svd_accuracy_and_roundtrip() {
    std::printf("[EAGLE-4] 2.1 SVD exact low-rank recovery, spectrum accuracy, top-1/top-5 agreement, save/load...\n");
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // (a) Exact rank-48 matrix [2048, 256] -> verify near-zero reconstruction error!
    {
        const int32_t M = 2048, D = 256, r_true = 48;
        std::vector<float> A(static_cast<size_t>(M) * r_true);
        std::vector<float> B(static_cast<size_t>(r_true) * D);
        for (auto & v : A) v = nd(rng) / std::sqrt(static_cast<float>(M));
        for (auto & v : B) v = nd(rng) / std::sqrt(static_cast<float>(D));
        // Scale components by known spectrum
        for (int32_t k = 0; k < r_true; ++k) {
            const float s = 10.0f * std::pow(static_cast<float>(k + 1), -0.5f);
            for (int32_t j = 0; j < D; ++j) B[static_cast<size_t>(k) * D + j] *= s;
        }
        std::vector<float> W(static_cast<size_t>(M) * D, 0.0f);
        for (int32_t i = 0; i < M; ++i) {
            for (int32_t k = 0; k < r_true; ++k) {
                const float aik = A[static_cast<size_t>(i) * r_true + k];
                for (int32_t j = 0; j < D; ++j) {
                    W[static_cast<size_t>(i) * D + j] += aik * B[static_cast<size_t>(k) * D + j];
                }
            }
        }

        auto p = llama_lowrank_fit_params_default(r_true);
        p.u_dtype       = LLAMA_LOWRANK_F32;
        p.v_dtype       = LLAMA_LOWRANK_F32;
        p.n_power_iters = 2;
        p.oversample    = 16;

        llama_lowrank_head * head = llama_lowrank_head_fit_f32(W.data(), M, D, &p);
        CHECK(head != nullptr, "exact low-rank fit returned NULL");

        const int32_t n_test = 16;
        std::vector<float> X(static_cast<size_t>(n_test) * D);
        for (auto & v : X) v = nd(rng);
        std::vector<float> ref_logits(static_cast<size_t>(n_test) * M);
        std::vector<float> lr_logits(static_cast<size_t>(n_test) * M);

        dense_lm_head_f32(W.data(), X.data(), M, D, n_test, ref_logits.data(), 4);
        CHECK(llama_lowrank_head_forward_f32(head, X.data(), n_test, lr_logits.data(), 4), "forward failed");

        double err2 = 0.0, ref2 = 0.0;
        for (size_t i = 0; i < ref_logits.size(); ++i) {
            const double d = static_cast<double>(lr_logits[i]) - static_cast<double>(ref_logits[i]);
            err2 += d * d;
            ref2 += static_cast<double>(ref_logits[i]) * static_cast<double>(ref_logits[i]);
        }
        const double rel_err = std::sqrt(err2 / ref2);
        std::printf("  Exact rank-%d F32/F32 relative logit error = %.3e\n", r_true, rel_err);
        CHECK(rel_err < 1e-4, "exact low-rank F32 rel_err too high: %.3e", rel_err);
        llama_lowrank_head_free(head);
    }

    // (b) Realistic power-law spectrum LM head [8192, 512] -> r = 128 across F32 / F16 / Q8_0
    {
        const int32_t M = 8192, D = 512, r = 128;
        // Build W = sum_{k=0}^{D-1} sigma_k u_k v_k^T with power-law decay sigma_k = (k+1)^(-0.85)
        std::vector<float> W(static_cast<size_t>(M) * D, 0.0f);
        // Generate orthogonal-ish random factors
        std::vector<float> G(static_cast<size_t>(M) * D);
        for (auto & v : G) v = nd(rng) / std::sqrt(static_cast<float>(D));
        // Apply decaying column spectrum + random orthogonal mixing
        std::vector<float> R(static_cast<size_t>(D) * D);
        for (auto & v : R) v = nd(rng) / std::sqrt(static_cast<float>(D));
        for (int32_t c = 0; c < D; ++c) {
            const float s = 8.0f * std::pow(static_cast<float>(c + 1), -0.85f);
            for (int32_t j = 0; j < D; ++j) {
                R[static_cast<size_t>(c) * D + j] *= s;
            }
        }
        // W = G @ R (parallel across rows)
        std::vector<std::thread> ths;
        const int32_t nt = 8;
        for (int32_t t = 0; t < nt; ++t) {
            const int32_t i0 = (M * t) / nt;
            const int32_t i1 = (M * (t + 1)) / nt;
            ths.emplace_back([&, i0, i1]() {
                for (int32_t i = i0; i < i1; ++i) {
                    const float * gi = G.data() + static_cast<size_t>(i) * D;
                    float       * wi = W.data() + static_cast<size_t>(i) * D;
                    for (int32_t c = 0; c < D; ++c) {
                        const float gic = gi[c];
                        const float * rc = R.data() + static_cast<size_t>(c) * D;
                        for (int32_t j = 0; j < D; ++j) {
                            wi[j] += gic * rc[j];
                        }
                    }
                }
            });
        }
        for (auto & th : ths) th.join();

        const int32_t n_test = 64;
        std::vector<float> X(static_cast<size_t>(n_test) * D);
        for (auto & v : X) v = nd(rng);
        std::vector<float> ref_logits(static_cast<size_t>(n_test) * M);
        dense_lm_head_f32(W.data(), X.data(), M, D, n_test, ref_logits.data(), 8);

        // Precompute reference top-1 and top-5 for each test token.
        std::vector<int32_t> ref_top1(n_test);
        std::vector<std::vector<int32_t>> ref_top5(n_test, std::vector<int32_t>(5));
        for (int32_t t = 0; t < n_test; ++t) {
            const float * row = ref_logits.data() + static_cast<size_t>(t) * M;
            std::vector<int32_t> idx(M);
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                              [&](int32_t a, int32_t b) { return row[a] > row[b]; });
            ref_top1[t] = idx[0];
            for (int k = 0; k < 5; ++k) ref_top5[t][k] = idx[k];
        }

        const llama_lowrank_dtype combos[3][2] = {
            { LLAMA_LOWRANK_F32, LLAMA_LOWRANK_F32  },
            { LLAMA_LOWRANK_F16, LLAMA_LOWRANK_F16  },
            { LLAMA_LOWRANK_F32, LLAMA_LOWRANK_Q8_0 },
        };

        for (int ci = 0; ci < 3; ++ci) {
            auto p = llama_lowrank_fit_params_default(r);
            p.u_dtype = combos[ci][0];
            p.v_dtype = combos[ci][1];

            llama_lowrank_head * head = llama_lowrank_head_fit_f32(W.data(), M, D, &p);
            CHECK(head != nullptr, "fit failed for combo %d", ci);

            std::vector<float> lr_logits(static_cast<size_t>(n_test) * M);
            CHECK(llama_lowrank_head_forward_f32(head, X.data(), n_test, lr_logits.data(), 8), "forward failed");

            double err2 = 0.0, ref2 = 0.0;
            for (size_t i = 0; i < ref_logits.size(); ++i) {
                const double d = static_cast<double>(lr_logits[i]) - static_cast<double>(ref_logits[i]);
                err2 += d * d;
                ref2 += static_cast<double>(ref_logits[i]) * static_cast<double>(ref_logits[i]);
            }
            const double rel_err = std::sqrt(err2 / ref2);

            std::vector<int32_t> top5_ids(static_cast<size_t>(n_test) * 5);
            std::vector<float>   top5_vals(static_cast<size_t>(n_test) * 5);
            CHECK(llama_lowrank_head_topk_f32(head, X.data(), n_test, 5, top5_ids.data(), top5_vals.data(), nullptr, 8),
                  "topk failed");

            int top1_hits = 0;
            int top1_in_top5 = 0;
            int top5_overlap = 0;
            for (int32_t t = 0; t < n_test; ++t) {
                // Verify fused topk matches forward logits
                const float * lr_row = lr_logits.data() + static_cast<size_t>(t) * M;
                const int32_t lr_argmax = static_cast<int32_t>(std::max_element(lr_row, lr_row + M) - lr_row);
                CHECK(top5_ids[static_cast<size_t>(t) * 5] == lr_argmax, "fused topk argmax mismatch");
                CHECK_NEAR(top5_vals[static_cast<size_t>(t) * 5], lr_row[lr_argmax], 1e-5f, "fused topk val");

                if (top5_ids[static_cast<size_t>(t) * 5] == ref_top1[t]) ++top1_hits;
                for (int k = 0; k < 5; ++k) {
                    const int32_t pred_id = top5_ids[static_cast<size_t>(t) * 5 + k];
                    if (pred_id == ref_top1[t]) ++top1_in_top5;
                    for (int m = 0; m < 5; ++m) {
                        if (pred_id == ref_top5[t][m]) {
                            ++top5_overlap;
                            break;
                        }
                    }
                }
            }

            const auto info = llama_lowrank_head_get_info(head);
            std::printf("  [%s/%s] r=%d/%d: rel_err=%.4f, top1=%.1f%%, ref_top1_in_pred_top5=%.1f%%, top5_recall=%.1f%%, flop_red=%.1f%%, bw_red_vs_f16=%.1f%%\n",
                        llama_lowrank_dtype_name(info.u_dtype),
                        llama_lowrank_dtype_name(info.v_dtype),
                        r, D, rel_err,
                        100.0 * top1_hits / n_test,
                        100.0 * top1_in_top5 / n_test,
                        100.0 * top5_overlap / (5 * n_test),
                        info.flop_reduction * 100.0,
                        info.bandwidth_reduction_vs_f16 * 100.0);

            // Theoretical Eckart-Young tail bound for sigma_k ~ (k+1)^(-0.85) truncated at r=128/512 is ~0.105.
            CHECK(rel_err < 0.12, "rel_err too high for power-law head: %.4f", rel_err);
            CHECK(top1_in_top5 >= n_test * 90 / 100, "top1-in-top5 recall too low: %d/%d", top1_in_top5, n_test);

            // Save / load roundtrip + corruption check on Q8_0 head
            if (ci == 2) {
                const char * tmp_path = "/tmp/test_llama_lowrank_roundtrip.slrh";
                CHECK(llama_lowrank_head_save(head, tmp_path), "save failed");
                llama_lowrank_head * loaded = llama_lowrank_head_load(tmp_path);
                CHECK(loaded != nullptr, "load failed");
                if (loaded != nullptr) {
                    std::vector<float> loaded_logits(static_cast<size_t>(n_test) * M);
                    CHECK(llama_lowrank_head_forward_f32(loaded, X.data(), n_test, loaded_logits.data(), 8),
                          "loaded forward failed");
                    float max_diff = 0.0f;
                    for (size_t i = 0; i < lr_logits.size(); ++i) {
                        max_diff = std::max(max_diff, std::fabs(lr_logits[i] - loaded_logits[i]));
                    }
                    CHECK(max_diff == 0.0f, "save/load roundtrip not bit-exact (max_diff=%.3e)", max_diff);
                    llama_lowrank_head_free(loaded);
                }

                // Flip 1 byte in file -> load must reject via FNV-1a checksum!
                FILE * fp = std::fopen(tmp_path, "r+b");
                if (fp != nullptr) {
                    std::fseek(fp, 80, SEEK_SET);
                    unsigned char b = 0;
                    if (std::fread(&b, 1, 1, fp) == 1) {
                        b ^= 0xFFu;
                        std::fseek(fp, 80, SEEK_SET);
                        std::fwrite(&b, 1, 1, fp);
                    }
                    std::fclose(fp);
                }
                llama_lowrank_head * bad = llama_lowrank_head_load(tmp_path);
                CHECK(bad == nullptr, "corrupted file must fail checksum validation");
                std::remove(tmp_path);
            }

            llama_lowrank_head_free(head);
        }

        // Also test F16 source fit (`llama_lowrank_head_fit_f16`).
        std::vector<uint16_t> W_f16(W.size());
        for (size_t i = 0; i < W.size(); ++i) {
            W_f16[i] = test_f32_to_f16(W[i]);
        }
        auto pf16 = llama_lowrank_fit_params_default(r);
        pf16.v_dtype = LLAMA_LOWRANK_Q8_0;
        llama_lowrank_head * hf16 = llama_lowrank_head_fit_f16(W_f16.data(), M, D, &pf16);
        CHECK(hf16 != nullptr, "fit_f16 failed");
        if (hf16 != nullptr) {
            std::vector<float> lr_logits(static_cast<size_t>(n_test) * M);
            CHECK(llama_lowrank_head_forward_f32(hf16, X.data(), n_test, lr_logits.data(), 8), "f16 forward failed");
            double err2 = 0.0, ref2 = 0.0;
            for (size_t i = 0; i < ref_logits.size(); ++i) {
                const double d = static_cast<double>(lr_logits[i]) - static_cast<double>(ref_logits[i]);
                err2 += d * d;
                ref2 += static_cast<double>(ref_logits[i]) * static_cast<double>(ref_logits[i]);
            }
            CHECK(std::sqrt(err2 / ref2) < 0.12, "fit_f16 rel_err too high");
            llama_lowrank_head_free(hf16);
        }
    }
}

void test_lowrank_importance_weighting() {
    std::printf("[EAGLE-4] 2.2 Importance weighting (token frequencies & hidden covariance)...\n");
    std::mt19937 rng(999);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    const int32_t M = 2048;
    const int32_t D = 128;
    const int32_t r = 16;

    // (a) Row weights: top-64 frequent tokens live in subspace cols [0..15] with smaller norm (0.4),
    // while rare tokens live in cols [16..47] with larger norm (1.5).
    // Unweighted SVD picks cols [16..31], giving huge error on frequent tokens;
    // row-weighted SVD prioritizes cols [0..15] and slashes frequent-token MSE!
    {
        std::vector<float> W(static_cast<size_t>(M) * D, 0.0f);
        std::vector<float> row_w(M, 1e-4f);
        for (int32_t v = 0; v < 64; ++v) {
            row_w[v] = 100.0f;
            for (int32_t j = 0; j < 16; ++j) W[static_cast<size_t>(v) * D + j] = 0.4f * nd(rng);
        }
        for (int32_t v = 64; v < M; ++v) {
            for (int32_t j = 16; j < 48; ++j) W[static_cast<size_t>(v) * D + j] = 1.5f * nd(rng);
        }

        auto p_unw = llama_lowrank_fit_params_default(r);
        p_unw.u_dtype = LLAMA_LOWRANK_F32;
        p_unw.v_dtype = LLAMA_LOWRANK_F32;
        auto * h_unw = llama_lowrank_head_fit_f32(W.data(), M, D, &p_unw);

        auto p_wt = p_unw;
        p_wt.row_weights = row_w.data();
        auto * h_wt = llama_lowrank_head_fit_f32(W.data(), M, D, &p_wt);

        std::vector<float> X(32 * D);
        for (auto & v : X) v = nd(rng);
        std::vector<float> ref(32 * M), out_unw(32 * M), out_wt(32 * M);
        dense_lm_head_f32(W.data(), X.data(), M, D, 32, ref.data(), 4);
        llama_lowrank_head_forward_f32(h_unw, X.data(), 32, out_unw.data(), 4);
        llama_lowrank_head_forward_f32(h_wt, X.data(), 32, out_wt.data(), 4);

        double mse_unw = 0.0, mse_wt = 0.0;
        for (int32_t t = 0; t < 32; ++t) {
            for (int32_t v = 0; v < 64; ++v) {
                const size_t idx = static_cast<size_t>(t) * M + v;
                const double du  = out_unw[idx] - ref[idx];
                const double dw  = out_wt[idx] - ref[idx];
                mse_unw += du * du;
                mse_wt  += dw * dw;
            }
        }
        std::printf("  Row-weighted frequent-token MSE: unweighted=%.4f -> weighted=%.6f\n", mse_unw, mse_wt);
        CHECK(mse_wt < mse_unw * 0.01, "row-weighted SVD must drastically cut frequent-token MSE");
        llama_lowrank_head_free(h_unw);
        llama_lowrank_head_free(h_wt);
    }

    // (b) Hidden covariance weighting: hidden states x have variance 100 in dims [0..15] and 0.01 in [16..127],
    // while W has larger weight norm in dims [16..47].
    {
        std::vector<float> W(static_cast<size_t>(M) * D, 0.0f);
        for (int32_t v = 0; v < M; ++v) {
            for (int32_t j = 0; j < 16; ++j)  W[static_cast<size_t>(v) * D + j] = 0.3f * nd(rng);
            for (int32_t j = 16; j < 48; ++j) W[static_cast<size_t>(v) * D + j] = 2.0f * nd(rng);
        }
        std::vector<float> cov(static_cast<size_t>(D) * D, 0.0f);
        for (int32_t j = 0; j < D; ++j) {
            cov[static_cast<size_t>(j) * D + j] = (j < 16) ? 100.0f : 0.01f;
        }

        auto p_unw = llama_lowrank_fit_params_default(r);
        p_unw.u_dtype = LLAMA_LOWRANK_F32;
        p_unw.v_dtype = LLAMA_LOWRANK_F32;
        auto * h_unw = llama_lowrank_head_fit_f32(W.data(), M, D, &p_unw);

        auto p_cov = p_unw;
        p_cov.hidden_cov = cov.data();
        auto * h_cov = llama_lowrank_head_fit_f32(W.data(), M, D, &p_cov);

        std::vector<float> X(32 * D);
        for (int32_t t = 0; t < 32; ++t) {
            for (int32_t j = 0; j < D; ++j) {
                X[static_cast<size_t>(t) * D + j] = ((j < 16) ? 10.0f : 0.1f) * nd(rng);
            }
        }
        std::vector<float> ref(32 * M), out_unw(32 * M), out_cov(32 * M);
        dense_lm_head_f32(W.data(), X.data(), M, D, 32, ref.data(), 4);
        llama_lowrank_head_forward_f32(h_unw, X.data(), 32, out_unw.data(), 4);
        llama_lowrank_head_forward_f32(h_cov, X.data(), 32, out_cov.data(), 4);

        double mse_unw = 0.0, mse_cov = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double du = out_unw[i] - ref[i];
            const double dc = out_cov[i] - ref[i];
            mse_unw += du * du;
            mse_cov += dc * dc;
        }
        std::printf("  Covariance-weighted E[||Wx - VUx||^2]: unweighted=%.2f -> cov-weighted=%.2f\n", mse_unw, mse_cov);
        CHECK(mse_cov < mse_unw * 0.05, "hidden_cov SVD must drastically cut expected logit MSE");
        llama_lowrank_head_free(h_unw);
        llama_lowrank_head_free(h_cov);
    }
}

void test_lowrank_speedup_benchmark() {
    const bool full_scale = (std::getenv("LLAMA_LOWRANK_BENCH_FULL") != nullptr);
    const int32_t M         = full_scale ? 151936 : 16384;
    const int32_t D         = full_scale ? 2048   : 1024;
    const int32_t B         = 8; // DFlash block of 8 draft positions
    const int32_t n_threads = full_scale ? 16 : 8;
    std::printf("[EAGLE-4] 2.3 Wall-clock speedup benchmark (n_vocab=%d, d_model=%d)...\n", M, D);

    // Populate a synthetic dense [151936, 2048] LM head (F32 + F16) using fast deterministic hash.
    std::vector<float>    W_f32(static_cast<size_t>(M) * D);
    std::vector<uint16_t> W_f16(static_cast<size_t>(M) * D);
    {
        std::vector<std::thread> ths;
        for (int32_t t = 0; t < n_threads; ++t) {
            const int32_t v0 = static_cast<int32_t>((static_cast<int64_t>(M) * t) / n_threads);
            const int32_t v1 = static_cast<int32_t>((static_cast<int64_t>(M) * (t + 1)) / n_threads);
            ths.emplace_back([&, v0, v1]() {
                for (int32_t v = v0; v < v1; ++v) {
                    uint32_t x = static_cast<uint32_t>(v * 2654435761u + 17u);
                    float    * wf32 = W_f32.data() + static_cast<size_t>(v) * D;
                    uint16_t * wf16 = W_f16.data() + static_cast<size_t>(v) * D;
                    for (int32_t j = 0; j < D; ++j) {
                        x ^= x << 13;
                        x ^= x >> 17;
                        x ^= x << 5;
                        const float val = (static_cast<float>(x & 0xFFFFu) * (1.0f / 32768.0f) - 1.0f) * 0.05f;
                        wf32[j] = val;
                        wf16[j] = test_f32_to_f16(val);
                    }
                }
            });
        }
        for (auto & th : ths) th.join();
    }

    std::vector<float> X(static_cast<size_t>(B) * D, 0.25f);
    std::vector<float> logits(static_cast<size_t>(B) * M, 0.0f);

    auto bench_ms = [](auto && fn, int warmup, int iters) -> double {
        for (int i = 0; i < warmup; ++i) fn();
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) fn();
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    };

    const double dense_f32_ms = bench_ms([&]() {
        dense_lm_head_f32(W_f32.data(), X.data(), M, D, B, logits.data(), n_threads);
    }, 2, 6);
    const double dense_f16_ms = bench_ms([&]() {
        dense_lm_head_f16(W_f16.data(), X.data(), M, D, B, logits.data(), n_threads);
    }, 2, 6);

    std::printf("  Dense [%d x %d] B=%d (%dT): F32=%.2f ms (%.1f MB), F16=%.2f ms (%.1f MB)\n",
                M, D, B, n_threads,
                dense_f32_ms, static_cast<double>(W_f32.size() * 4) / (1024.0 * 1024.0),
                dense_f16_ms, static_cast<double>(W_f16.size() * 2) / (1024.0 * 1024.0));

    const std::vector<int32_t> ranks = full_scale ? std::vector<int32_t>{ 256, 512, 768 }
                                                  : std::vector<int32_t>{ 128, 256 };
    for (int32_t r : ranks) {
        auto p = llama_lowrank_fit_params_default(r);
        p.oversample    = 8;
        p.n_power_iters = 1; // fast fit for benchmark; r=512 accuracy already verified in 2.1
        p.n_threads     = n_threads;
        p.u_dtype       = LLAMA_LOWRANK_F32;
        p.v_dtype       = LLAMA_LOWRANK_Q8_0;

        const auto ft0 = std::chrono::steady_clock::now();
        llama_lowrank_head * head = llama_lowrank_head_fit_f32(W_f32.data(), M, D, &p);
        const auto ft1 = std::chrono::steady_clock::now();
        const double fit_s = std::chrono::duration<double>(ft1 - ft0).count();
        CHECK(head != nullptr, "Qwen-scale fit failed for r=%d", r);

        const auto info = llama_lowrank_head_get_info(head);
        const double lr_ms = bench_ms([&]() {
            llama_lowrank_head_forward_f32(head, X.data(), B, logits.data(), n_threads);
        }, 2, 8);

        std::vector<int32_t> top1_ids(B);
        const double topk_ms = bench_ms([&]() {
            llama_lowrank_head_topk_f32(head, X.data(), B, 1, top1_ids.data(), nullptr, nullptr, n_threads);
        }, 2, 8);

        const double spd_f32 = dense_f32_ms / lr_ms;
        const double spd_f16 = dense_f16_ms / lr_ms;
        std::printf("  LowRank r=%3d (F32/Q8_0): fit=%.2fs, fwd=%.2f ms (%.2fx vs F32, %.2fx vs F16), top1=%.2f ms, weights=%.1f MB (flop_red=%.1f%%, bw_red_vs_f16=%.1f%%)\n",
                    r, fit_s, lr_ms, spd_f32, spd_f16, topk_ms,
                    static_cast<double>(info.total_weight_bytes) / (1024.0 * 1024.0),
                    info.flop_reduction * 100.0,
                    info.bandwidth_reduction_vs_f16 * 100.0);

        CHECK(info.flop_reduction > 0.60, "expected >60%% FLOP reduction for r=%d", r);
        CHECK(info.bandwidth_reduction_vs_f16 > 0.75, "expected >75%% weight-bandwidth reduction vs F16 for r=%d", r);
        CHECK(spd_f32 > 2.0, "expected >2x wall-clock speedup vs dense F32 for r=%d (got %.2fx)", r, spd_f32);
        llama_lowrank_head_free(head);
    }
}

} // namespace

int main() {
    std::printf("=== Pillar 2 Test Suite: JuDi/FSD Verifier + EAGLE-4 Low-Rank LM Head ===\n");
    test_judi_single_pass_numerics();
    test_judi_lossless_and_gates();
    test_judi_acceptance_lift_benchmark();
    test_lowrank_svd_accuracy_and_roundtrip();
    test_lowrank_importance_weighting();
    test_lowrank_speedup_benchmark();

    if (g_failures == 0) {
        std::printf("=== ALL TESTS PASSED (0 failures) ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== FAILED: %d check(s) failed ===\n", g_failures);
    return 1;
}
