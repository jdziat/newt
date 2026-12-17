// Unit tests for:
//   TurboQuant + QJL (Google Research ICLR 2026) online rotated KV quantizer
//   DuoAttention (ICLR 2025) + ShadowKV (ICML 2025) long-context serving
//
// Tests covered:
//   1. FWHT orthogonality & exact invertibility for d = 64, 128, 256 (plus JL scaling).
//   2. TurboQuant 2-bit & 3-bit + QJL unbiasedness over 500 correlated (q, k) pairs,
//      RMSE improvement vs plain Lloyd-Max, exact packed sizes (3.25 / 4.25 bpw),
//      and full softmax attention output cosine > 0.99 with >4x-5x compression vs FP16.
//   3. DuoAttention explicit & JSON score loading, retrieval vs streaming causal masks,
//      online auto-calibration, bijective ring-buffer KV compaction, and 128K memory savings.
//   4. ShadowKV 2048-token needle-in-a-haystack: online append, GPU landmark top-k chunk
//      retrieval of the planted needle, sparse Host-RAM V gather, dense FP32 cosine > 0.99,
//      and >5x GPU memory reduction vs dense FP16 KV.

#include "llama-turboquant-qjl.h"
#include "llama-duo-shadowkv.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, ...) \
    do { \
        if (!(cond)) { \
            std::fprintf(stderr, "FAIL %s:%d (%s): ", __FILE__, __LINE__, #cond); \
            std::fprintf(stderr, __VA_ARGS__); \
            std::fprintf(stderr, "\n"); \
            ++g_failures; \
        } \
    } while (0)

static float vec_dot(const std::vector<float> & a, const std::vector<float> & b) {
    double acc = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        acc += (double) a[i] * (double) b[i];
    }
    return (float) acc;
}

static float vec_norm(const std::vector<float> & a) {
    return std::sqrt(vec_dot(a, a));
}

static float vec_cosine(const std::vector<float> & a, const std::vector<float> & b) {
    const float na = vec_norm(a);
    const float nb = vec_norm(b);
    if (na <= 1e-12f || nb <= 1e-12f) {
        return 0.0f;
    }
    return vec_dot(a, b) / (na * nb);
}

static std::vector<float> dense_attention_f32(
        const std::vector<float> & q,
        const std::vector<std::vector<float>> & ks,
        const std::vector<std::vector<float>> & vs,
        float scale) {
    const size_t n = ks.size();
    const size_t d = q.size();
    std::vector<float> scores(n);
    float max_s = -std::numeric_limits<float>::infinity();
    for (size_t j = 0; j < n; ++j) {
        scores[j] = scale * vec_dot(q, ks[j]);
        if (scores[j] > max_s) {
            max_s = scores[j];
        }
    }
    double sum_e = 0.0;
    for (size_t j = 0; j < n; ++j) {
        scores[j] = std::exp(scores[j] - max_s);
        sum_e += (double) scores[j];
    }
    std::vector<float> out(d, 0.0f);
    for (size_t j = 0; j < n; ++j) {
        const float w = (float) ((double) scores[j] / sum_e);
        for (size_t i = 0; i < d; ++i) {
            out[i] += w * vs[j][i];
        }
    }
    return out;
}

// =================================================================================================
// Test 1: FWHT Orthogonality & Invertibility (d = 64, 128, 256)
// =================================================================================================

static void test_fwht_orthogonality() {
    std::printf("[Test 1] FWHT orthogonality & JL scaling...\n");

    std::mt19937 rng(1337);
    std::normal_distribution<float> ndist(0.0f, 1.0f);

    const int32_t dims[3] = { 64, 128, 256 };
    for (int32_t d : dims) {
        std::vector<float> x((size_t) d);
        std::vector<float> y((size_t) d);
        for (int32_t i = 0; i < d; ++i) {
            x[(size_t) i] = ndist(rng);
            y[(size_t) i] = ndist(rng);
        }

        const uint64_t seed = llama_tq_head_seed(0xABCDEF1234567890ULL, 3, 2, false, false);
        const float orig_norm_x = vec_norm(x);
        const float orig_dot    = vec_dot(x, y);

        std::vector<float> rx = x;
        std::vector<float> ry = y;
        CHECK(llama_tq_fwht_rotate(rx.data(), d, seed), "rotate failed for d=%d", d);
        CHECK(llama_tq_fwht_rotate(ry.data(), d, seed), "rotate y failed for d=%d", d);

        const float rot_norm_x = vec_norm(rx);
        const float rot_dot    = vec_dot(rx, ry);
        CHECK(std::fabs(rot_norm_x - orig_norm_x) < 1e-5f,
              "norm mismatch d=%d: orig=%.6f rot=%.6f", d, orig_norm_x, rot_norm_x);
        CHECK(std::fabs(rot_dot - orig_dot) < 1e-4f,
              "inner product mismatch d=%d: orig=%.6f rot=%.6f", d, orig_dot, rot_dot);

        // Exact inverse R^T R x == x
        std::vector<float> rec = rx;
        CHECK(llama_tq_fwht_unrotate(rec.data(), d, seed), "unrotate failed for d=%d", d);
        float max_err = 0.0f;
        for (int32_t i = 0; i < d; ++i) {
            max_err = std::max(max_err, std::fabs(rec[(size_t) i] - x[(size_t) i]));
        }
        CHECK(max_err < 1e-5f, "R^T R x != x for d=%d: max_err=%.7f", d, max_err);

        // JL projection S: ||S x||_2 == sqrt(d) * ||x||_2 and S^T S x == d * x
        const uint64_t jl_seed = llama_tq_head_seed(0xABCDEF1234567890ULL, 3, 2, true, false);
        std::vector<float> sx = x;
        CHECK(llama_tq_jl_project(sx.data(), d, jl_seed), "jl_project failed d=%d", d);
        const float expected_jl_norm = std::sqrt((float) d) * orig_norm_x;
        CHECK(std::fabs(vec_norm(sx) - expected_jl_norm) < 1e-3f,
              "JL norm mismatch d=%d: got=%.5f exp=%.5f", d, vec_norm(sx), expected_jl_norm);

        CHECK(llama_tq_jl_adjoint(sx.data(), d, jl_seed), "jl_adjoint failed d=%d", d);
        float max_jl_err = 0.0f;
        for (int32_t i = 0; i < d; ++i) {
            max_jl_err = std::max(max_jl_err, std::fabs(sx[(size_t) i] - (float) d * x[(size_t) i]));
        }
        CHECK(max_jl_err < 1e-3f, "S^T S x != d*x for d=%d: max_err=%.6f", d, max_jl_err);
    }

    // Invalid dimension / null pointer guards
    float dummy[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    CHECK(!llama_tq_fwht_rotate(nullptr, 64, 1), "null should fail");
    CHECK(!llama_tq_fwht_rotate(dummy, 100, 1), "non-power-of-2 should fail");
    CHECK(llama_tq_qjl_vec_bytes(128, 4, true) == 0, "unsupported bits=4 should return 0");
    CHECK(llama_tq_qjl_vec_bytes(100, 3, true) == 0, "non-power-of-2 dim should return 0");
}

// =================================================================================================
// Test 2: TurboQuant 2-Bit & 3-Bit + QJL Unbiasedness, RMSE, and Softmax Attention
// =================================================================================================

static void test_turboquant_qjl() {
    std::printf("[Test 2] TurboQuant 2-bit/3-bit + QJL unbiasedness & attention quality...\n");

    // Verify exact byte sizes for d = 128
    CHECK(llama_tq_qjl_vec_bytes(128, 3, true)  == 68U, "3-bit+QJL d=128 should be 68 B");
    CHECK(llama_tq_qjl_vec_bytes(128, 2, true)  == 52U, "2-bit+QJL d=128 should be 52 B");
    CHECK(llama_tq_qjl_vec_bytes(128, 3, false) == 50U, "3-bit plain d=128 should be 50 B");
    CHECK(llama_tq_qjl_vec_bytes(128, 2, false) == 34U, "2-bit plain d=128 should be 34 B");
    CHECK(llama_tq_lloyd_max_centroids(2) != nullptr, "2-bit centroids missing");
    CHECK(llama_tq_lloyd_max_centroids(3) != nullptr, "3-bit centroids missing");

    std::mt19937 rng(2026);
    std::normal_distribution<float> ndist(0.0f, 1.0f);
    const int32_t d = 128;
    const int32_t n_pairs = 500;

    // 2a. Unbiasedness and RMSE over 500 correlated (q, k) pairs for bits = 2 and bits = 3
    for (int32_t bits : { 2, 3 }) {
        const size_t packed_bytes = llama_tq_qjl_vec_bytes(d, bits, true);
        std::vector<uint8_t> buf(packed_bytes);
        std::vector<float> k((size_t) d), q((size_t) d), q_rot((size_t) d), q_jl((size_t) d);

        double sum_err_plain = 0.0, sum_sq_plain = 0.0;
        double sum_err_qjl   = 0.0, sum_sq_qjl   = 0.0;

        for (int32_t t = 0; t < n_pairs; ++t) {
            for (int32_t i = 0; i < d; ++i) {
                k[(size_t) i] = ndist(rng);
                // Positively correlated query so E[q . k] > 0 (exposes plain Lloyd-Max contraction bias!)
                q[(size_t) i] = 0.5f * k[(size_t) i] + ndist(rng);
            }
            const float true_dot = vec_dot(q, k);

            const uint64_t rot_seed = llama_tq_head_seed(0x11223344ULL, t / 32, t % 32, false, false);
            const uint64_t jl_seed  = llama_tq_head_seed(0x11223344ULL, t / 32, t % 32, true,  false);

            CHECK(llama_tq_qjl_quantize(k.data(), d, bits, true, rot_seed, jl_seed, buf.data(), buf.size()),
                  "quantize failed");
            CHECK(llama_tq_qjl_prepare_query(q.data(), q_rot.data(), q_jl.data(), d, rot_seed, jl_seed),
                  "prepare_query failed");

            const float dot_plain = llama_tq_qjl_dot(q_rot.data(), nullptr, buf.data(), d, bits, true);
            const float dot_qjl   = llama_tq_qjl_dot(q_rot.data(), q_jl.data(), buf.data(), d, bits, true);

            const double ep = (double) dot_plain - (double) true_dot;
            const double eq = (double) dot_qjl   - (double) true_dot;
            sum_err_plain += ep;
            sum_sq_plain  += ep * ep;
            sum_err_qjl   += eq;
            sum_sq_qjl    += eq * eq;
        }

        const double bias_plain = sum_err_plain / (double) n_pairs;
        const double rmse_plain = std::sqrt(sum_sq_plain / (double) n_pairs);
        const double bias_qjl   = sum_err_qjl   / (double) n_pairs;
        const double rmse_qjl   = std::sqrt(sum_sq_qjl   / (double) n_pairs);

        std::printf("  bits=%d (%.2f bpw): plain bias=%+.3f rmse=%.3f | QJL bias=%+.3f rmse=%.3f\n",
                    bits, 8.0 * (double) packed_bytes / (double) d,
                    bias_plain, rmse_plain, bias_qjl, rmse_qjl);

        CHECK(std::fabs(bias_qjl) < 0.45,
              "QJL bias too large for bits=%d: %.4f", bits, bias_qjl);
        CHECK(std::fabs(bias_qjl) < 0.25 * std::fabs(bias_plain),
              "QJL did not eliminate contraction bias for bits=%d: qjl=%.4f plain=%.4f",
              bits, bias_qjl, bias_plain);
        CHECK(rmse_qjl < 0.65 * rmse_plain,
              "QJL did not significantly reduce RMSE for bits=%d: qjl=%.4f plain=%.4f",
              bits, rmse_qjl, rmse_plain);
    }

    // 2b. Full softmax attention via llama_turboquant_kv_cache at 3.25 bpw and 4.25 bpw
    //     Uses realistic contextual LLM KV geometry (shared context subspace + per-token features).
    const int32_t n_kv = 128;
    const float scale = 1.0f / std::sqrt((float) d);
    std::vector<float> v_ctx((size_t) d);
    for (int32_t i = 0; i < d; ++i) {
        v_ctx[(size_t) i] = 0.8f * ndist(rng);
    }
    std::vector<std::vector<float>> v_basis(8, std::vector<float>((size_t) d));
    for (int32_t r = 0; r < 8; ++r) {
        for (int32_t i = 0; i < d; ++i) {
            v_basis[(size_t) r][(size_t) i] = ndist(rng);
        }
    }
    std::vector<std::vector<float>> ks((size_t) n_kv, std::vector<float>((size_t) d));
    std::vector<std::vector<float>> vs((size_t) n_kv, std::vector<float>((size_t) d));
    for (int32_t j = 0; j < n_kv; ++j) {
        float coeffs[8];
        for (int32_t r = 0; r < 8; ++r) {
            coeffs[r] = 0.25f * ndist(rng);
        }
        for (int32_t i = 0; i < d; ++i) {
            ks[(size_t) j][(size_t) i] = ndist(rng);
            float v_val = v_ctx[(size_t) i] + 0.15f * ndist(rng);
            for (int32_t r = 0; r < 8; ++r) {
                v_val += coeffs[r] * v_basis[(size_t) r][(size_t) i];
            }
            vs[(size_t) j][(size_t) i] = v_val;
        }
    }
    // Average softmax attention cosine over 16 multi-token queries
    const int32_t n_queries = 16;
    std::vector<std::vector<float>> qs((size_t) n_queries, std::vector<float>((size_t) d));
    std::vector<std::vector<float>> ref_outs((size_t) n_queries);
    for (int32_t qi = 0; qi < n_queries; ++qi) {
        const int32_t p0 = (qi * 7 + 3) % n_kv;
        const int32_t p1 = (qi * 11 + 19) % n_kv;
        const int32_t p2 = (qi * 13 + 53) % n_kv;
        const int32_t p3 = (qi * 17 + 89) % n_kv;
        const float n0 = vec_norm(ks[(size_t) p0]);
        const float n1 = vec_norm(ks[(size_t) p1]);
        const float n2 = vec_norm(ks[(size_t) p2]);
        const float n3 = vec_norm(ks[(size_t) p3]);
        for (int32_t i = 0; i < d; ++i) {
            qs[(size_t) qi][(size_t) i] =
                5.0f * (ks[(size_t) p0][(size_t) i] / n0 +
                        ks[(size_t) p1][(size_t) i] / n1 +
                        ks[(size_t) p2][(size_t) i] / n2 +
                        ks[(size_t) p3][(size_t) i] / n3) +
                0.20f * ndist(rng);
        }
        ref_outs[(size_t) qi] = dense_attention_f32(qs[(size_t) qi], ks, vs, scale);
    }

    // Regime A: 3.25 bpw K (2-bit + QJL) + 3.125 bpw V (3-bit MSE) -> >5x compression vs FP16
    {
        llama_tq_kv_config cfg;
        cfg.n_layers   = 2;
        cfg.n_heads_kv = 2;
        cfg.head_dim   = d;
        cfg.k_bits     = 2;
        cfg.v_bits     = 3;
        cfg.k_use_qjl  = true;
        cfg.v_use_qjl  = false;

        llama_turboquant_kv_cache cache(cfg);
        CHECK(cache.valid(), "cache invalid");
        cache.reserve(n_kv);
        for (int32_t j = 0; j < n_kv; ++j) {
            CHECK(cache.append(1, 0, ks[(size_t) j].data(), vs[(size_t) j].data()), "append failed");
        }

        double sum_cos = 0.0;
        std::vector<float> tq_out((size_t) d, 0.0f);
        for (int32_t qi = 0; qi < n_queries; ++qi) {
            CHECK(cache.attend(1, 0, qs[(size_t) qi].data(), scale, tq_out.data()), "attend failed");
            sum_cos += (double) vec_cosine(ref_outs[(size_t) qi], tq_out);
        }
        const double mean_cos = sum_cos / (double) n_queries;
        const double ratio    = cache.compression_ratio_vs_fp16();
        std::printf("  KV 3.25/3.125 bpw: mean_cos=%.5f, compression=%.2fx vs FP16 (%zu B vs %zu B)\n",
                    mean_cos, ratio, cache.memory_bytes(), cache.fp16_equivalent_bytes());
        CHECK(mean_cos > 0.99, "3.25 bpw attention cosine too low: %.5f", mean_cos);
        CHECK(ratio > 5.0, "3.25/3.125 bpw compression should exceed 5x, got %.2fx", ratio);
    }

    // Regime B: 4.25 bpw K (3-bit + QJL) + 3.125 bpw V (3-bit MSE) -> >4.3x compression vs FP16
    {
        llama_tq_kv_config cfg;
        cfg.n_layers   = 1;
        cfg.n_heads_kv = 1;
        cfg.head_dim   = d;
        cfg.k_bits     = 3;
        cfg.v_bits     = 3;
        cfg.k_use_qjl  = true;
        cfg.v_use_qjl  = false;

        llama_turboquant_kv_cache cache(cfg);
        for (int32_t j = 0; j < n_kv; ++j) {
            CHECK(cache.append(0, 0, ks[(size_t) j].data(), vs[(size_t) j].data()), "append failed");
        }
        double sum_cos = 0.0;
        std::vector<float> tq_out((size_t) d, 0.0f);
        for (int32_t qi = 0; qi < n_queries; ++qi) {
            CHECK(cache.attend(0, 0, qs[(size_t) qi].data(), scale, tq_out.data()), "attend failed");
            sum_cos += (double) vec_cosine(ref_outs[(size_t) qi], tq_out);
        }
        const double mean_cos = sum_cos / (double) n_queries;
        const double ratio    = cache.compression_ratio_vs_fp16();
        std::printf("  KV 4.25/3.125 bpw: mean_cos=%.5f, compression=%.2fx vs FP16\n", mean_cos, ratio);
        CHECK(mean_cos > 0.99, "4.25 bpw attention cosine too low: %.5f", mean_cos);
        CHECK(ratio > 4.3, "4.25/3.125 bpw compression should exceed 4.3x, got %.2fx", ratio);
    }

    // Regime C: 4.25 bpw K & V (both 3-bit + QJL) -> verify dequant_v & weighted_sum_v consistency + zero vector
    {
        llama_tq_kv_config cfg;
        cfg.n_layers   = 1;
        cfg.n_heads_kv = 1;
        cfg.head_dim   = d;
        cfg.k_bits     = 3;
        cfg.v_bits     = 3;
        cfg.k_use_qjl  = true;
        cfg.v_use_qjl  = true;

        llama_turboquant_kv_cache cache(cfg);
        for (int32_t j = 0; j < n_kv; ++j) {
            CHECK(cache.append(0, 0, ks[(size_t) j].data(), vs[(size_t) j].data()), "append failed");
        }
        double sum_cos = 0.0;
        std::vector<float> tq_out((size_t) d, 0.0f);
        for (int32_t qi = 0; qi < n_queries; ++qi) {
            CHECK(cache.attend(0, 0, qs[(size_t) qi].data(), scale, tq_out.data()), "attend failed");
            sum_cos += (double) vec_cosine(ref_outs[(size_t) qi], tq_out);
        }
        const double mean_cos = sum_cos / (double) n_queries;
        std::printf("  KV 4.25/4.25 bpw (K+V QJL): mean_cos=%.5f, compression=%.2fx vs FP16\n",
                    mean_cos, cache.compression_ratio_vs_fp16());
        CHECK(mean_cos > 0.995, "4.25/4.25 bpw attention cosine too low: %.5f", mean_cos);

        // Consistency: dequant_v(pos=17) == aggregate_v(one_hot_17)
        std::vector<float> single_v((size_t) d), agg_v((size_t) d);
        std::vector<float> one_hot((size_t) n_kv, 0.0f);
        one_hot[17] = 1.0f;
        CHECK(cache.dequant_v(0, 0, 17, single_v.data()), "dequant_v failed");
        CHECK(cache.aggregate_v(0, 0, one_hot.data(), n_kv, agg_v.data()), "aggregate_v failed");
        float max_diff = 0.0f;
        for (int32_t i = 0; i < d; ++i) {
            max_diff = std::max(max_diff, std::fabs(single_v[(size_t) i] - agg_v[(size_t) i]));
        }
        CHECK(max_diff < 1e-5f, "dequant_v != one-hot aggregate_v: max_diff=%.7f", max_diff);
        CHECK(vec_cosine(vs[17], single_v) > 0.99f, "single V reconstruction cosine < 0.99");

        // Zero vector edge case (must not produce NaN)
        std::vector<float> zeros((size_t) d, 0.0f);
        CHECK(cache.append(0, 0, zeros.data(), zeros.data()), "zero append failed");
        std::vector<float> zero_rec((size_t) d, 1.0f);
        CHECK(cache.dequant_v(0, 0, n_kv, zero_rec.data()), "zero dequant failed");
        for (int32_t i = 0; i < d; ++i) {
            CHECK(zero_rec[(size_t) i] == 0.0f && std::isfinite(zero_rec[(size_t) i]),
                  "zero vector did not round-trip to 0");
        }
    }
}

// =================================================================================================
// Test 3: DuoAttention Masks, Auto-Calibration, Streaming Compaction & Memory Savings
// =================================================================================================

static void test_duo_attention() {
    std::printf("[Test 3] DuoAttention classifier, masks, compaction & memory savings...\n");

    llama_duo_attn_config cfg = llama_duo_attn_default_config();
    cfg.n_layers        = 2;
    cfg.n_heads         = 8;
    cfg.n_heads_kv      = 4; // total = 8 KV heads
    cfg.n_sink          = 4;
    cfg.n_window        = 64;
    cfg.retrieval_ratio = 0.25f; // 2 of 8 KV heads are retrieval heads

    llama_duo_attn_state * st = llama_duo_attn_create(&cfg);
    CHECK(st != nullptr, "duo_attn_create failed");

    // 3a. JSON loading (object format with nested 2D array)
    const char * json_scores = "{\"head_scores\": [[0.05, 0.85, 0.12, 0.03], [0.02, 0.10, 0.91, 0.08]]}";
    CHECK(llama_duo_attn_load_scores_json(st, json_scores), "load_scores_json failed");
    CHECK(llama_duo_attn_count_retrieval(st) == 2, "expected 2 retrieval heads");
    CHECK(llama_duo_attn_count_streaming(st) == 6, "expected 6 streaming heads");
    CHECK(llama_duo_attn_is_retrieval(st, 0, 1), "(0,1) should be retrieval");
    CHECK(llama_duo_attn_is_retrieval(st, 1, 2), "(1,2) should be retrieval");
    CHECK(!llama_duo_attn_is_retrieval(st, 0, 0), "(0,0) should be streaming");
    CHECK(!llama_duo_attn_is_retrieval(st, 1, 3), "(1,3) should be streaming");

    // 3b. Mask correctness at q_pos = 300, n_kv = 320
    const int32_t q_pos = 300;
    const int32_t n_kv  = 320;
    std::vector<float> mask_ret((size_t) n_kv, 123.0f);
    std::vector<float> mask_str((size_t) n_kv, 123.0f);
    CHECK(llama_duo_attn_build_head_mask(st, 0, 1, q_pos, n_kv, mask_ret.data()), "build retrieval mask failed");
    CHECK(llama_duo_attn_build_head_mask(st, 0, 0, q_pos, n_kv, mask_str.data()), "build streaming mask failed");

    const int32_t window_start = q_pos - cfg.n_window + 1; // 300 - 64 + 1 = 237
    int32_t ret_visible = 0;
    int32_t str_visible = 0;
    for (int32_t j = 0; j < n_kv; ++j) {
        // Retrieval head: 0..300 visible, 301..319 masked (-INF)
        if (j <= q_pos) {
            CHECK(mask_ret[(size_t) j] == 0.0f, "retrieval mask[%d] should be 0", j);
            ++ret_visible;
        } else {
            CHECK(std::isinf(mask_ret[(size_t) j]) && mask_ret[(size_t) j] < 0.0f,
                  "retrieval future mask[%d] should be -INF", j);
        }

        // Streaming head: [0, 4) U [237, 300] visible, everything else -INF
        const bool should_see = (j <= q_pos) && (j < cfg.n_sink || j >= window_start);
        if (should_see) {
            CHECK(mask_str[(size_t) j] == 0.0f, "streaming mask[%d] should be 0", j);
            ++str_visible;
        } else {
            CHECK(std::isinf(mask_str[(size_t) j]) && mask_str[(size_t) j] < 0.0f,
                  "streaming mask[%d] should be -INF", j);
        }
    }
    CHECK(ret_visible == q_pos + 1, "retrieval visible count mismatch: %d", ret_visible);
    CHECK(str_visible == cfg.n_sink + cfg.n_window,
          "streaming visible count mismatch: %d vs %d", str_visible, cfg.n_sink + cfg.n_window);

    // 3c. Online auto-calibration: identify true retrieval heads (0, 3) and (1, 0) from attention maps
    llama_duo_attn_reset_calibration(st);
    const int32_t cal_q_pos = 500;
    const int32_t cal_n_kv  = 512;
    for (int32_t l = 0; l < cfg.n_layers; ++l) {
        for (int32_t h = 0; h < cfg.n_heads_kv; ++h) {
            const bool true_ret = (l == 0 && h == 3) || (l == 1 && h == 0);
            std::vector<float> attn((size_t) cal_n_kv, 0.0f);
            if (true_ret) {
                // Strong attention on distant middle tokens (pos 100 and 250)
                attn[0]   = 0.10f;
                attn[100] = 0.45f;
                attn[250] = 0.35f;
                attn[500] = 0.10f;
            } else {
                // Attention strictly on sinks (0..3) and recent window (490..500)
                attn[0]   = 0.30f;
                attn[1]   = 0.10f;
                attn[498] = 0.25f;
                attn[499] = 0.20f;
                attn[500] = 0.15f;
            }
            CHECK(llama_duo_attn_update_head_scores(st, l, h, attn.data(), cal_q_pos, cal_n_kv),
                  "update_head_scores failed");
        }
    }
    CHECK(llama_duo_attn_is_retrieval(st, 0, 3), "auto-cal missed true retrieval head (0,3)");
    CHECK(llama_duo_attn_is_retrieval(st, 1, 0), "auto-cal missed true retrieval head (1,0)");
    CHECK(!llama_duo_attn_is_retrieval(st, 0, 1), "auto-cal misclassified streaming head (0,1)");
    CHECK(llama_duo_attn_get_score(st, 0, 3) > 0.75f, "retrieval score too low");
    CHECK(llama_duo_attn_get_score(st, 0, 1) < 0.01f, "streaming score too high");

    // 3d. Streaming KV compaction bijection & inverse map at seq_len = 2048
    const int32_t seq_len = 2048;
    const int32_t cap     = llama_duo_attn_streaming_capacity(&cfg);
    CHECK(cap == cfg.n_sink + cfg.n_window, "streaming capacity mismatch");

    std::vector<int32_t> slot_hits((size_t) cap, 0);
    const int32_t live_win_start = seq_len - cfg.n_window; // 1984
    for (int32_t pos = 0; pos < seq_len; ++pos) {
        const int32_t phys_ret = llama_duo_attn_map_logical_to_physical(st, 0, 3, pos, seq_len);
        CHECK(phys_ret == pos, "retrieval head should map identity");

        const int32_t phys_str = llama_duo_attn_map_logical_to_physical(st, 0, 1, pos, seq_len);
        const bool expected_live = (pos < cfg.n_sink) || (pos >= live_win_start);
        if (expected_live) {
            CHECK(phys_str >= 0 && phys_str < cap, "live pos %d mapped out of bounds %d", pos, phys_str);
            if (phys_str >= 0 && phys_str < cap) {
                ++slot_hits[(size_t) phys_str];
            }
        } else {
            CHECK(phys_str == -1, "evicted pos %d should map to -1, got %d", pos, phys_str);
        }
    }
    for (int32_t p = 0; p < cap; ++p) {
        CHECK(slot_hits[(size_t) p] == 1, "physical slot %d hit %d times (not bijective!)", p, slot_hits[(size_t) p]);
    }

    std::vector<int32_t> inv_map((size_t) cap, -99);
    CHECK(llama_duo_attn_streaming_physical_to_logical(&cfg, seq_len, inv_map.data(), cap),
          "physical_to_logical failed");
    for (int32_t p = 0; p < cap; ++p) {
        const int32_t log_pos = inv_map[(size_t) p];
        CHECK(log_pos >= 0 && log_pos < seq_len, "invalid inverse logical pos");
        const int32_t roundtrip = llama_duo_attn_map_logical_to_physical(st, 0, 1, log_pos, seq_len);
        CHECK(roundtrip == p, "physical->logical->physical mismatch: %d != %d", roundtrip, p);
    }

    // 3e. Memory savings at 128K context (131072 tokens, FP16, head_dim = 128)
    const llama_duo_attn_memory_stats mem = llama_duo_attn_estimate_memory(st, 131072, 128, 2U);
    std::printf("  DuoAttention 128K memory: dense=%zu MiB, duo=%zu MiB, reduction=%.2fx\n",
                mem.dense_kv_bytes / (1024U * 1024U),
                mem.duo_kv_bytes / (1024U * 1024U),
                mem.memory_reduction_ratio);
    CHECK(mem.retrieval_kv_heads == 2 && mem.streaming_kv_heads == 6, "head count mismatch in mem stats");
    CHECK(mem.memory_reduction_ratio > 3.9, "expected >3.9x KV reduction at 128K, got %.2fx",
          mem.memory_reduction_ratio);

    llama_duo_attn_free(st);
}

// =================================================================================================
// Test 4: ShadowKV 2048-Token Needle-in-a-Haystack
// =================================================================================================

static void test_shadowkv_needle() {
    std::printf("[Test 4] ShadowKV 2048-token needle-in-a-haystack...\n");

    llama_shadowkv_config cfg = llama_shadowkv_default_config();
    cfg.n_layers     = 1;
    cfg.n_heads_kv   = 1;
    cfg.head_dim     = 128;
    cfg.chunk_size   = 8;
    cfg.k_rank       = 16;
    cfg.top_k_chunks = 32;
    cfg.local_window = 64;
    cfg.sink_tokens  = 4;

    llama_shadowkv_store * store = llama_shadowkv_create(&cfg);
    CHECK(store != nullptr, "shadowkv_create failed");

    std::mt19937 rng(4242);
    std::normal_distribution<float> ndist(0.0f, 1.0f);

    const int32_t seq_len    = 2048;
    const int32_t d          = cfg.head_dim;
    const int32_t needle_pos = 777;
    const int32_t needle_chk = needle_pos / cfg.chunk_size; // 97

    std::vector<std::vector<float>> ks((size_t) seq_len, std::vector<float>((size_t) d));
    std::vector<std::vector<float>> vs((size_t) seq_len, std::vector<float>((size_t) d));

    for (int32_t t = 0; t < seq_len; ++t) {
        for (int32_t i = 0; i < d; ++i) {
            ks[(size_t) t][(size_t) i] = ndist(rng);
            vs[(size_t) t][(size_t) i] = ndist(rng);
        }
        CHECK(llama_shadowkv_append_token(store, 0, 0, ks[(size_t) t].data(), vs[(size_t) t].data()),
              "shadowkv append failed at pos=%d", t);
    }
    CHECK(llama_shadowkv_seq_len(store, 0, 0) == seq_len, "seq_len mismatch");

    // Query searches for the needle planted at pos = 777
    std::vector<float> q((size_t) d);
    for (int32_t i = 0; i < d; ++i) {
        q[(size_t) i] = 0.85f * ks[(size_t) needle_pos][(size_t) i] + 0.25f * ndist(rng);
    }

    // 4a. Verify needle chunk is retrieved in top-k chunks by GPU landmark scoring
    std::vector<int32_t> top_chunks((size_t) cfg.top_k_chunks, -1);
    const int32_t n_ret = llama_shadowkv_select_chunks(
        store, 0, 0, q.data(), top_chunks.data(), cfg.top_k_chunks);
    CHECK(n_ret == cfg.top_k_chunks, "expected %d selected chunks, got %d", cfg.top_k_chunks, n_ret);

    int32_t needle_rank = -1;
    for (int32_t i = 0; i < n_ret; ++i) {
        if (top_chunks[(size_t) i] == needle_chk) {
            needle_rank = i;
            break;
        }
    }
    CHECK(needle_rank >= 0, "needle chunk %d was NOT retrieved in top-%d chunks!",
          needle_chk, cfg.top_k_chunks);

    // 4b. Sparse attention vs exact FP32 dense reference
    const float scale = 1.0f / std::sqrt((float) d);
    const std::vector<float> dense_ref = dense_attention_f32(q, ks, vs, scale);

    std::vector<float> sparse_out((size_t) d, 0.0f);
    int32_t n_selected = 0;
    CHECK(llama_shadowkv_attend(store, 0, 0, q.data(), scale, sparse_out.data(), &n_selected),
          "shadowkv_attend failed");

    const float cos_sim = vec_cosine(dense_ref, sparse_out);
    const llama_shadowkv_stats stats = llama_shadowkv_stats_get(store);

    std::printf("  ShadowKV 2048-tok needle (chunk %d, rank=%d): selected=%d/%d (%.1f%%), cos=%.6f, GPU=%.1f KiB vs Dense=%.1f KiB (%.2fx GPU savings)\n",
                needle_chk, needle_rank, n_selected, seq_len,
                100.0 * (double) n_selected / (double) seq_len,
                cos_sim,
                (double) stats.gpu_bytes / 1024.0,
                (double) stats.dense_fp16_kv_bytes / 1024.0,
                stats.gpu_compression_ratio);

    CHECK(cos_sim > 0.99f, "ShadowKV attention cosine too low: %.6f", cos_sim);
    CHECK(n_selected > 0 && n_selected <= 400, "expected sparse gather <= 400 tokens, got %d", n_selected);
    CHECK(stats.gpu_compression_ratio > 5.0,
          "expected >5x GPU memory reduction, got %.2fx", stats.gpu_compression_ratio);
    CHECK(stats.host_v_bytes == (size_t) seq_len * (size_t) d * sizeof(uint16_t),
          "host_v_bytes mismatch: %zu", stats.host_v_bytes);
    CHECK(stats.total_attends == 1ULL, "total_attends mismatch");
    CHECK(stats.total_host_v_tokens_gathered == (uint64_t) n_selected, "host_v gather telemetry mismatch");
    CHECK(stats.total_dense_tokens_avoided == (uint64_t) (seq_len - n_selected), "avoided tokens mismatch");

    llama_shadowkv_free(store);
}

int main() {
    test_fwht_orthogonality();
    test_turboquant_qjl();
    test_duo_attention();
    test_shadowkv_needle();

    if (g_failures > 0) {
        std::fprintf(stderr, "\nFAILED: %d check(s) failed.\n", g_failures);
        return 1;
    }
    std::printf("\nALL TESTS PASSED (TurboQuant+QJL & DuoAttention+ShadowKV).\n");
    return 0;
}
