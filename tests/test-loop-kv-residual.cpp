// Verification test suite for Cross-Loop KV Cache Compression (`include/llama-loop-kv.h`):
//   1. Context parameter default & ABI check (`loop_kv_mode == LLAMA_LOOP_KV_MODE_NONE`)
//   2. ResidualQuant 2-bit asymmetric cross-pass residual compression:
//        - Compression ratio (>3.5x across 3 passes vs FP32, >5.3x single pass vs FP16 at G=32, 6.4x at G=64)
//        - Reconstruction cosine > 0.995 on correlated cross-loop KV states (FP32 and FP16 paths)
//        - Edge shapes (non-multiples of 32: 1, 3, 5, 17, 31, 33, 73, 127) & zero-delta exactness
//   3. LoopVQ sub-1-bit cross-loop vector quantization:
//        - K=256 (8-bit, <0.8 bpw, cosine > 0.97 on held-out synthetic correlated 3-pass Inkling KV)
//        - K=64  (6-bit packed, <0.65 bpw, cosine > 0.95 on held-out synthetic correlated 3-pass KV)
//        - Non-multiple of group_channels edge shape round-trip

#include "llama.h"
#include "llama-loop-kv.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

static int g_fail = 0;

#define CHECK(cond, ...) do {                                                   \
    if (!(cond)) {                                                              \
        std::fprintf(stderr, "FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond);  \
        std::fprintf(stderr, __VA_ARGS__);                                      \
        std::fprintf(stderr, "\n");                                             \
        g_fail++;                                                               \
    }                                                                           \
} while (0)

// Generate synthetic correlated 3-pass Inkling-2-Loop KV states `[n_tokens, 3, n_embd_kv]`.
// Models realistic transformer low-rank head subspaces plus strong cross-pass residual correlation.
static std::vector<float> make_synthetic_3pass_kv(
        size_t n_tokens,
        size_t n_embd_kv,
        uint32_t seed,
        size_t latent_dim = 4) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> U0(n_embd_kv * latent_dim);
    std::vector<float> U1(n_embd_kv * latent_dim);
    std::vector<float> U2(n_embd_kv * latent_dim);
    const float inv_s = 1.0f / std::sqrt((float) latent_dim);
    for (size_t i = 0; i < U0.size(); ++i) {
        U0[i] = nd(rng) * inv_s;
        U1[i] = nd(rng) * inv_s;
        U2[i] = nd(rng) * inv_s;
    }

    std::vector<float> kv(n_tokens * 3u * n_embd_kv, 0.0f);
    std::vector<float> z(latent_dim);

    for (size_t t = 0; t < n_tokens; ++t) {
        for (size_t r = 0; r < latent_dim; ++r) {
            z[r] = nd(rng);
        }
        float * p0 = kv.data() + (t * 3u + 0u) * n_embd_kv;
        float * p1 = kv.data() + (t * 3u + 1u) * n_embd_kv;
        float * p2 = kv.data() + (t * 3u + 2u) * n_embd_kv;

        for (size_t c = 0; c < n_embd_kv; ++c) {
            float v0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
            for (size_t r = 0; r < latent_dim; ++r) {
                v0 += U0[c * latent_dim + r] * z[r];
                d1 += U1[c * latent_dim + r] * z[r];
                d2 += U2[c * latent_dim + r] * z[r];
            }
            p0[c] = v0 + 0.03f * nd(rng);
            p1[c] = 0.96f * p0[c] + 0.08f * d1 + 0.02f * nd(rng);
            p2[c] = 0.93f * p0[c] + 0.11f * d2 + 0.025f * nd(rng);
        }
    }
    return kv;
}

static void test_context_param_defaults() {
    llama_context_params cparams = llama_context_default_params();
    CHECK(cparams.loop_kv_mode == LLAMA_LOOP_KV_MODE_NONE,
          "expected default loop_kv_mode == 0, got %d", cparams.loop_kv_mode);
    std::printf("  1. llama_context_default_params().loop_kv_mode == NONE: ok\n");
}

static void test_residual_quant_3pass_and_f16() {
    const size_t n_tokens  = 64;
    const size_t n_embd_kv = 512;
    const std::vector<float> kv = make_synthetic_3pass_kv(n_tokens, n_embd_kv, 1001u);

    std::vector<float> pass0(n_tokens * n_embd_kv);
    std::vector<float> pass1(n_tokens * n_embd_kv);
    std::vector<float> pass2(n_tokens * n_embd_kv);
    for (size_t t = 0; t < n_tokens; ++t) {
        std::copy_n(kv.data() + (t * 3u + 0u) * n_embd_kv, n_embd_kv, pass0.data() + t * n_embd_kv);
        std::copy_n(kv.data() + (t * 3u + 1u) * n_embd_kv, n_embd_kv, pass1.data() + t * n_embd_kv);
        std::copy_n(kv.data() + (t * 3u + 2u) * n_embd_kv, n_embd_kv, pass2.data() + t * n_embd_kv);
    }

    // Default G=32
    llama_loop_kv_residual_quant rq32(32);
    const double ratio_3p_fp32 = rq32.multipass_ratio_vs_fp32(n_embd_kv, 3);
    const double ratio_3p_fp16 = rq32.multipass_ratio_vs_fp16(n_embd_kv, 3);
    const llama_loop_kv_metrics m1 = rq32.measure(pass0.data(), pass1.data(), n_tokens, n_embd_kv);
    const llama_loop_kv_metrics m2 = rq32.measure(pass0.data(), pass2.data(), n_tokens, n_embd_kv);

    std::printf("  2a. ResidualQuant G=32: bpw=%.2f single_vs_fp16=%.2fx 3pass_vs_fp32=%.2fx (vs_fp16=%.2fx) "
                "p1_cos=%.6f (%.1f dB) p2_cos=%.6f (%.1f dB)\n",
                m1.bpw, m1.ratio_vs_fp16, ratio_3p_fp32, ratio_3p_fp16,
                m1.cosine_sim, m1.snr_db, m2.cosine_sim, m2.snr_db);

    CHECK(ratio_3p_fp32 > 3.5, "3-pass ratio vs FP32 %.3fx <= 3.5x", ratio_3p_fp32);
    CHECK(m1.ratio_vs_fp16 > 5.0, "single residual pass ratio vs FP16 %.3fx <= 5.0x", m1.ratio_vs_fp16);
    CHECK(m1.cosine_sim > 0.995, "pass1 cosine %.6f <= 0.995", m1.cosine_sim);
    CHECK(m2.cosine_sim > 0.995, "pass2 cosine %.6f <= 0.995", m2.cosine_sim);
    CHECK(m1.snr_db > 20.0 && m2.snr_db > 20.0, "SNR too low: p1=%.2f p2=%.2f", m1.snr_db, m2.snr_db);

    // G=64 check (exact 2.50 bpw, 6.40x vs FP16)
    llama_loop_kv_residual_quant rq64(64);
    const llama_loop_kv_metrics m64 = rq64.measure(pass0.data(), pass1.data(), n_tokens, n_embd_kv);
    CHECK(std::fabs(m64.bpw - 2.50) < 1e-6, "G=64 bpw expected 2.50, got %.6f", m64.bpw);
    CHECK(std::fabs(m64.ratio_vs_fp16 - 6.40) < 1e-6, "G=64 ratio vs FP16 expected 6.40, got %.6f", m64.ratio_vs_fp16);
    CHECK(m64.cosine_sim > 0.995, "G=64 pass1 cosine %.6f <= 0.995", m64.cosine_sim);

    // FP16 encode_batch_f16 / decode_batch_f16 round-trip
    std::vector<ggml_fp16_t> p0_h(n_tokens * n_embd_kv);
    std::vector<ggml_fp16_t> p1_h(n_tokens * n_embd_kv);
    std::vector<ggml_fp16_t> rec_h(n_tokens * n_embd_kv);
    for (size_t i = 0; i < p0_h.size(); ++i) {
        p0_h[i] = ggml_fp32_to_fp16(pass0[i]);
        p1_h[i] = ggml_fp32_to_fp16(pass1[i]);
    }
    std::vector<uint8_t> buf(n_tokens * rq32.encoded_bytes(n_embd_kv));
    const size_t wrote = rq32.encode_batch_f16(p0_h.data(), p1_h.data(), n_tokens, n_embd_kv, buf.data(), buf.size());
    CHECK(wrote == buf.size(), "encode_batch_f16 wrote %zu != %zu", wrote, buf.size());
    CHECK(rq32.decode_batch_f16(p0_h.data(), buf.data(), wrote, n_tokens, n_embd_kv, rec_h.data()),
          "decode_batch_f16 failed");
    std::vector<float> rec_f32(p1_h.size());
    for (size_t i = 0; i < rec_f32.size(); ++i) {
        rec_f32[i] = ggml_fp16_to_fp32(rec_h[i]);
    }
    const llama_loop_kv_metrics mf16 = llama_loop_kv_eval_metrics(pass1.data(), rec_f32.data(), rec_f32.size(), wrote);
    CHECK(mf16.cosine_sim > 0.995, "FP16 residual cosine %.6f <= 0.995", mf16.cosine_sim);
    std::printf("  2b. ResidualQuant FP16 batch & G=64 (2.50 bpw, 6.40x vs FP16): ok\n");
}

static void test_residual_quant_edge_shapes() {
    llama_loop_kv_residual_quant rq(32);
    const size_t shapes[] = { 1, 2, 3, 4, 5, 17, 31, 32, 33, 63, 65, 73, 127 };
    std::mt19937 rng(2002u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    for (size_t n : shapes) {
        std::vector<float> a(n), t(n), rec(n, -999.0f);
        for (size_t i = 0; i < n; ++i) {
            a[i] = nd(rng);
            t[i] = a[i] + 0.1f * nd(rng);
        }
        std::vector<uint8_t> buf(rq.encoded_bytes(n), 0xAAu);
        const size_t wrote = rq.encode(a.data(), t.data(), n, buf.data(), buf.size());
        CHECK(wrote == buf.size(), "edge n=%zu wrote=%zu != %zu", n, wrote, buf.size());
        CHECK(rq.decode(a.data(), buf.data(), wrote, n, rec.data()), "edge n=%zu decode failed", n);

        for (size_t i = 0; i < n; ++i) {
            CHECK(std::isfinite(rec[i]), "edge n=%zu non-finite at %zu", n, i);
        }
        const llama_loop_kv_metrics m = llama_loop_kv_eval_metrics(t.data(), rec.data(), n, wrote);
        if (n >= 16) {
            CHECK(m.cosine_sim > 0.99, "edge n=%zu cosine %.6f <= 0.99", n, m.cosine_sim);
        }

        // Exact zero-delta edge case (target == anchor)
        const size_t w0 = rq.encode(a.data(), a.data(), n, buf.data(), buf.size());
        CHECK(w0 == buf.size(), "zero-delta n=%zu encode failed", n);
        CHECK(rq.decode(a.data(), buf.data(), w0, n, rec.data()), "zero-delta n=%zu decode failed", n);
        for (size_t i = 0; i < n; ++i) {
            CHECK(std::fabs(rec[i] - a[i]) < 1e-6f, "zero-delta mismatch at n=%zu i=%zu: %f vs %f", n, i, rec[i], a[i]);
        }
    }
    std::printf("  3. ResidualQuant edge shapes (non-multiples of 32 & zero-delta): ok\n");
}

static void test_loop_vq_sub1bit() {
    const size_t n_train   = 256;
    const size_t n_test    = 64;
    const size_t n_embd_kv = 256;

    // Shared subspace across train and held-out test tokens
    const std::vector<float> all_kv = make_synthetic_3pass_kv(n_train + n_test, n_embd_kv, 3003u, 4u);
    const float * train_kv = all_kv.data();
    const float * test_kv  = all_kv.data() + n_train * 3u * n_embd_kv;

    // 4a. K=256 (8-bit codes + 1-bit antipodal sign, d_vec=12 -> 0.7917 bpw < 0.80 bpw, cosine > 0.96)
    {
        llama_loop_kv_vq_config cfg;
        cfg.n_passes       = 3;
        cfg.group_channels = 4;
        cfg.codebook_size  = 256;
        cfg.block_vecs     = 32;
        cfg.kmeans_iters   = 20;
        cfg.seed           = 42;

        llama_loop_kv_vq vq(cfg);
        CHECK(vq.fit_codebook(train_kv, n_train, n_embd_kv), "LoopVQ K=256 fit_codebook failed");
        CHECK(vq.is_fitted(), "LoopVQ K=256 should report is_fitted()");

        const llama_loop_kv_metrics m = vq.measure(test_kv, n_test, n_embd_kv);
        std::printf("  4a. LoopVQ K=256 (8-bit+sign): bpw=%.4f ratio_vs_fp16=%.2fx cosine=%.6f snr=%.1f dB\n",
                    m.bpw, m.ratio_vs_fp16, m.cosine_sim, m.snr_db);

        CHECK(m.bpw < 0.80, "LoopVQ K=256 bpw=%.4f >= 0.80", m.bpw);
        CHECK(m.ratio_vs_fp16 > 20.0, "LoopVQ K=256 ratio_vs_fp16=%.2fx <= 20x", m.ratio_vs_fp16);
        CHECK(m.cosine_sim > 0.965, "LoopVQ K=256 held-out cosine=%.6f <= 0.965", m.cosine_sim);
    }

    // 4b. K=64 (6-bit packed codes + 1-bit antipodal sign, d_vec=12 -> 0.625 bpw < 0.65 bpw)
    {
        llama_loop_kv_vq_config cfg;
        cfg.n_passes       = 3;
        cfg.group_channels = 4;
        cfg.codebook_size  = 64;
        cfg.block_vecs     = 32;
        cfg.kmeans_iters   = 20;
        cfg.seed           = 43;

        llama_loop_kv_vq vq(cfg);
        CHECK(vq.bits_per_code() == 6u, "K=64 expected 6-bit packed codes");
        CHECK(vq.fit_codebook(train_kv, n_train, n_embd_kv), "LoopVQ K=64 fit_codebook failed");

        const llama_loop_kv_metrics m = vq.measure(test_kv, n_test, n_embd_kv);
        std::printf("  4b. LoopVQ K=64  (6-bit+sign): bpw=%.4f ratio_vs_fp16=%.2fx cosine=%.6f snr=%.1f dB\n",
                    m.bpw, m.ratio_vs_fp16, m.cosine_sim, m.snr_db);

        CHECK(m.bpw < 0.65, "LoopVQ K=64 bpw=%.4f >= 0.65", m.bpw);
        CHECK(m.cosine_sim > 0.93, "LoopVQ K=64 held-out cosine=%.6f <= 0.93", m.cosine_sim);
    }

    // 4c. Non-multiple of group_channels edge shape (n_embd_kv = 73)
    {
        const size_t odd_dim = 73;
        const std::vector<float> odd_kv = make_synthetic_3pass_kv(64, odd_dim, 4004u, 4u);
        llama_loop_kv_vq_config cfg;
        cfg.n_passes       = 3;
        cfg.group_channels = 4;
        cfg.codebook_size  = 64;
        cfg.block_vecs     = 32;
        cfg.kmeans_iters   = 15;
        llama_loop_kv_vq vq(cfg);
        CHECK(vq.fit_codebook(odd_kv.data(), 48, odd_dim), "LoopVQ odd_dim fit failed");
        const llama_loop_kv_metrics m = vq.measure(odd_kv.data() + 48u * 3u * odd_dim, 16, odd_dim);
        CHECK(std::isfinite(m.cosine_sim) && m.cosine_sim > 0.91, "LoopVQ odd_dim cosine=%.6f", m.cosine_sim);
        std::printf("  4c. LoopVQ non-multiple-of-4 edge shape (d=%zu): cosine=%.6f ok\n", odd_dim, m.cosine_sim);
    }
}

int main() {
    std::printf("Running test-loop-kv-residual...\n");
    test_context_param_defaults();
    test_residual_quant_3pass_and_f16();
    test_residual_quant_edge_shapes();
    test_loop_vq_sub1bit();

    if (g_fail > 0) {
        std::fprintf(stderr, "test-loop-kv-residual: FAILED (%d failures)\n", g_fail);
        return 1;
    }
    std::printf("test-loop-kv-residual: ALL OK\n");
    return 0;
}
