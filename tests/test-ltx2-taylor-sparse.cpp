// Unit tests for LTX-2.5 Wave 1 Track 6:
//   1. TaylorSeer step forecasting (Order 1/2/3 polynomial exactness, smooth video+audio
//      residual trajectories, strict anchor invariant 0/1/(2)/N-1, telemetry accuracy)
//   2. Light Forcing 3D block-sparse + SageAttention3 FP4 + KILN INT8 QK attention
//      numerical parity vs FP32 dense reference, guard-frame preservation, and
//      Zero Silent Fallback invariant (masked_fast_dispatches > 0, naive_fallbacks == 0)

#include "llama-ltx2.h"
#include "llama-ltx2-gpu.h"
#include "kiln-kernels-ltx2-sparse.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, (msg));         \
            return 1;                                                                      \
        }                                                                                  \
    } while (0)

static double rel_l2_error(const std::vector<float> & a, const std::vector<float> & b) {
    double se = 0.0, sr = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - (double) b[i];
        se += d * d;
        sr += (double) b[i] * (double) b[i];
    }
    return sr > 1e-24 ? std::sqrt(se / sr) : std::sqrt(se);
}

static double cosine_sim(const std::vector<float> & a, const std::vector<float> & b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double) a[i] * (double) b[i];
        na  += (double) a[i] * (double) a[i];
        nb  += (double) b[i] * (double) b[i];
    }
    if (na < 1e-24 || nb < 1e-24) { return 0.0; }
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

// ---------------------------------------------------------------------------
// 1. TaylorSeer profiles, env parsing & strict anchor invariant
// ---------------------------------------------------------------------------
static int test_taylor_profiles_and_anchors() {
    enum ltx2_taylor_profile p = LTX2_TAYLOR_OFF;
    CHECK(ltx2_taylor_profile_from_str("off", &p)      && p == LTX2_TAYLOR_OFF,      "parse off");
    CHECK(ltx2_taylor_profile_from_str("QUALITY", &p)  && p == LTX2_TAYLOR_QUALITY,  "parse quality");
    CHECK(ltx2_taylor_profile_from_str("Balanced", &p) && p == LTX2_TAYLOR_BALANCED, "parse balanced");
    CHECK(ltx2_taylor_profile_from_str("turbo", &p)    && p == LTX2_TAYLOR_TURBO,    "parse turbo");
    CHECK(!ltx2_taylor_profile_from_str("invalid_profile", &p), "reject invalid profile");
    CHECK(std::strcmp(ltx2_taylor_profile_name(LTX2_TAYLOR_TURBO), "turbo") == 0, "profile name");

    const auto c_off  = ltx2_taylor_config_for_profile(LTX2_TAYLOR_OFF);
    const auto c_qual = ltx2_taylor_config_for_profile(LTX2_TAYLOR_QUALITY);
    const auto c_bal  = ltx2_taylor_config_for_profile(LTX2_TAYLOR_BALANCED);
    const auto c_turb = ltx2_taylor_config_for_profile(LTX2_TAYLOR_TURBO);
    CHECK(c_off.order  == 0 && c_off.interval  == 1, "off config");
    CHECK(c_qual.order == 2 && c_qual.interval == 2, "quality config");
    CHECK(c_bal.order  == 2 && c_bal.interval  == 3, "balanced config");
    CHECK(c_turb.order == 3 && c_turb.interval == 4, "turbo config");

    // Verify strict anchor invariant across multiple step budgets and all profiles
    const int step_counts[] = { 8, 12, 20, 25 };
    const struct ltx2_taylor_config cfgs[] = { c_off, c_qual, c_bal, c_turb };
    for (int n_steps : step_counts) {
        for (const auto & cfg : cfgs) {
            struct ltx2_taylor_state * st = ltx2_taylor_state_create(cfg, n_steps, 16, 8);
            CHECK(st != nullptr, "state create");
            std::vector<float> v(16, 1.0f), a(8, 0.5f);
            for (int s = 0; s < n_steps; ++s) {
                const bool must_compute = ltx2_taylor_state_should_compute(st, s);
                if (s == 0 || s == 1 || s == n_steps - 1) {
                    CHECK(must_compute, "anchor steps 0, 1, N-1 must NEVER be skipped");
                }
                if (cfg.order >= 3 && s == 2) {
                    CHECK(must_compute, "anchor step 2 must NEVER be skipped for order 3");
                }
                if (cfg.order == 0) {
                    CHECK(must_compute, "profile off must compute every step");
                }
                if (must_compute) {
                    CHECK(ltx2_taylor_state_record(st, s, (float) s, v.data(), v.size(), a.data(), a.size()),
                          "record exact step");
                } else {
                    CHECK(ltx2_taylor_state_forecast(st, s, (float) s, v.data(), v.size(), a.data(), a.size()),
                          "forecast skipped step");
                }
            }
            const auto tel = ltx2_taylor_state_telemetry(st);
            CHECK(tel.n_steps == n_steps, "telemetry n_steps");
            CHECK(tel.steps_computed + tel.steps_extrapolated == n_steps, "telemetry sum == n_steps");
            if (cfg.order == 0) {
                CHECK(tel.steps_computed == n_steps && tel.steps_extrapolated == 0, "off telemetry");
                CHECK(std::fabs(tel.effective_speedup_est - 1.0f) < 1e-6f, "off speedup == 1");
            } else if (n_steps >= 12) {
                CHECK(tel.steps_extrapolated > 0, "non-off profile skips steps on n_steps >= 12");
                CHECK(tel.effective_speedup_est > 1.0f, "speedup > 1");
            }
            ltx2_taylor_state_free(st);
        }
    }

    // Verify env var parsing
    setenv("LLAMA_LTX2_TAYLOR_PROFILE", "balanced", 1);
    CHECK(ltx2_taylor_profile_from_env() == LTX2_TAYLOR_BALANCED, "env balanced");
    unsetenv("LLAMA_LTX2_TAYLOR_PROFILE");
    CHECK(ltx2_taylor_profile_from_env() == LTX2_TAYLOR_OFF, "env default off");

    std::printf("[PASS] test_taylor_profiles_and_anchors\n");
    return 0;
}

// ---------------------------------------------------------------------------
// 2. TaylorSeer Order 1 / 2 / 3 exact polynomial reconstruction (video + audio)
// ---------------------------------------------------------------------------
static int test_taylor_polynomial_exactness() {
    const size_t nv = 64;
    const size_t na = 32;

    for (int order = 1; order <= 3; ++order) {
        const int n_steps = 16;
        // interval = 3 ensures extrapolated steps run once enough knots exist
        const auto cfg = ltx2_taylor_config_make(order, 3);
        struct ltx2_taylor_state * st = ltx2_taylor_state_create(cfg, n_steps, nv, na);
        CHECK(st != nullptr, "taylor state create");

        // Evaluate degree-`order` polynomial for each video and audio channel
        auto eval_poly = [&](float t, std::vector<float> & v_out, std::vector<float> & a_out) {
            for (size_t i = 0; i < nv; ++i) {
                const double c0 =  0.3 * std::sin((double) i + 1.0);
                const double c1 = -0.2 * std::cos((double) i * 0.5 + 0.3);
                const double c2 = (order >= 2) ? ( 0.05 * std::sin((double) i * 0.7)) : 0.0;
                const double c3 = (order >= 3) ? (-0.008 * std::cos((double) i * 0.9)) : 0.0;
                const double td = (double) t;
                v_out[i] = (float) (c0 + td * (c1 + td * (c2 + td * c3)));
            }
            for (size_t i = 0; i < na; ++i) {
                const double c0 = -0.4 * std::cos((double) i + 0.5);
                const double c1 =  0.15 * std::sin((double) i * 0.4);
                const double c2 = (order >= 2) ? (-0.03 * std::cos((double) i * 0.6)) : 0.0;
                const double c3 = (order >= 3) ? ( 0.005 * std::sin((double) i * 1.1)) : 0.0;
                const double td = (double) t;
                a_out[i] = (float) (c0 + td * (c1 + td * (c2 + td * c3)));
            }
        };

        std::vector<float> v_true(nv), a_true(na), v_pred(nv), a_pred(na);
        int exact_checked = 0;

        // First (order + 1) steps must be seeded as exact knots so full degree-`order` basis exists.
        for (int s = 0; s < n_steps; ++s) {
            // Non-uniform coordinate spacing (e.g. rectified flow sigma-like curve)
            const float t_coord = 1.0f - (float) s / (float) (n_steps - 1)
                                - 0.02f * std::sin((float) s * 0.4f);
            eval_poly(t_coord, v_true, a_true);

            const bool seed_knot = (s <= order);
            if (seed_knot || ltx2_taylor_state_should_compute(st, s)) {
                CHECK(ltx2_taylor_state_record(st, s, t_coord,
                                               v_true.data(), nv, a_true.data(), na),
                      "record polynomial knot");
            } else {
                CHECK(ltx2_taylor_state_forecast(st, s, t_coord,
                                                 v_pred.data(), nv, a_pred.data(), na),
                      "forecast polynomial step");
                const double ev = rel_l2_error(v_pred, v_true);
                const double ea = rel_l2_error(a_pred, a_true);
                CHECK(ev < 1e-4, "video polynomial exactness failed");
                CHECK(ea < 1e-4, "audio polynomial exactness failed");
                exact_checked++;
            }
        }
        CHECK(exact_checked >= 4, "expected multiple polynomial forecast checks");
        ltx2_taylor_state_free(st);
    }

    // Smooth non-polynomial DiT velocity curve accuracy test across quality/balanced/turbo
    const int n_steps = 24;
    const size_t n_vid = 128, n_aud = 64;
    const enum ltx2_taylor_profile profs[] = {
        LTX2_TAYLOR_QUALITY, LTX2_TAYLOR_BALANCED, LTX2_TAYLOR_TURBO
    };
    for (auto prof : profs) {
        const auto cfg = ltx2_taylor_config_for_profile(prof);
        struct ltx2_taylor_state * st = ltx2_taylor_state_create(cfg, n_steps, n_vid, n_aud);
        CHECK(st != nullptr, "smooth trajectory state");
        std::vector<float> vt(n_vid), at(n_aud), vp(n_vid), ap(n_aud);
        double max_vid_err = 0.0, max_aud_err = 0.0;
        for (int s = 0; s < n_steps; ++s) {
            const float tau = (float) s / (float) (n_steps - 1);
            for (size_t i = 0; i < n_vid; ++i) {
                vt[i] = std::sin(1.2f * tau + 0.1f * (float) i) * std::exp(-0.35f * tau);
            }
            for (size_t i = 0; i < n_aud; ++i) {
                at[i] = std::cos(1.1f * tau + 0.15f * (float) i) * std::exp(-0.30f * tau);
            }
            if (ltx2_taylor_state_should_compute(st, s)) {
                CHECK(ltx2_taylor_state_record(st, s, tau, vt.data(), n_vid, at.data(), n_aud), "rec");
            } else {
                CHECK(ltx2_taylor_state_forecast(st, s, tau, vp.data(), n_vid, ap.data(), n_aud), "fc");
                max_vid_err = std::max(max_vid_err, rel_l2_error(vp, vt));
                max_aud_err = std::max(max_aud_err, rel_l2_error(ap, at));
            }
        }
        const auto tel = ltx2_taylor_state_telemetry(st);
        CHECK(max_vid_err < 0.05, "smooth video trajectory forecast error too high");
        CHECK(max_aud_err < 0.05, "smooth audio trajectory forecast error too high");
        CHECK(tel.effective_speedup_est > 1.3f, "expected meaningful speedup estimate");
        std::printf("  profile=%-8s computed=%2d extrap=%2d speedup=%.2fx max_v_err=%.4e max_a_err=%.4e\n",
                    ltx2_taylor_profile_name(prof), tel.steps_computed, tel.steps_extrapolated,
                    (double) tel.effective_speedup_est, max_vid_err, max_aud_err);
        ltx2_taylor_state_free(st);
    }

    std::printf("[PASS] test_taylor_polynomial_exactness\n");
    return 0;
}

// ---------------------------------------------------------------------------
// 3. Light Forcing 3D Block-Sparse + SageAttention3 FP4 + Masked Attention
//    Numerical Parity & Zero Silent Fallback Invariant
// ---------------------------------------------------------------------------
static int test_sparse_and_sage3_attention_parity() {
    std::mt19937 rng(20261229);
    std::normal_distribution<float> nd(0.0f, 0.7f);

    const int B = 1, H = 4;
    const int T = 4, Ht = 4, Wt = 4; // 4 frames x 16 spatial = 64 tokens
    const int S = T * Ht * Wt;
    const int D = 64;
    const float scale = 1.0f / std::sqrt((float) D);

    std::vector<float> Q((size_t) B * H * S * D);
    std::vector<float> K((size_t) B * H * S * D);
    std::vector<float> V((size_t) B * H * S * D);
    for (size_t i = 0; i < Q.size(); ++i) {
        Q[i] = nd(rng);
        K[i] = nd(rng);
        V[i] = nd(rng);
    }

    // Additive guard-frame / conditioning attention mask:
    //   - Frame 0 (tokens 0..15) is a conditioning/guard frame: every token attends to it.
    //   - Mask out some future/padded positions (-1e9f) to verify masked fused path!
    std::vector<float> mask((size_t) S * S, 0.0f);
    for (int qi = 0; qi < S; ++qi) {
        for (int ki = 0; ki < S; ++ki) {
            // Keep guard frame (ki < 16) and causal/local valid tokens; mask tail tokens [56..63] for qi < 48
            if (qi < 48 && ki >= 56) {
                mask[(size_t) qi * S + ki] = -1.0e9f;
            }
        }
    }

    // Dense FP32 reference (unmasked & masked)
    std::vector<float> out_ref_unmasked((size_t) B * H * S * D, 0.0f);
    std::vector<float> out_ref_masked((size_t) B * H * S * D, 0.0f);
    CHECK(ltx2_dense_attention_ref(Q.data(), K.data(), V.data(), nullptr,
                                   out_ref_unmasked.data(), B, H, S, S, D, scale),
          "dense ref unmasked");
    CHECK(ltx2_dense_attention_ref(Q.data(), K.data(), V.data(), mask.data(),
                                   out_ref_masked.data(), B, H, S, S, D, scale),
          "dense ref masked");

    // Reset telemetry before fast-path checks
    ltx2_attn_telemetry_reset();

    // Case A: Exact 3D block-sparse (full active blocks, FP32 QK) vs dense ref -> bit-tight parity!
    {
        ltx2_sparse_3d_config cfg;
        cfg.mode            = LTX2_ATTN_SPARSE_3D;
        cfg.backend         = LTX2_ATTN_BACKEND_CPU;
        cfg.n_frames        = T;
        cfg.height          = Ht;
        cfg.width           = Wt;
        cfg.block_q         = 16;
        cfg.block_kv        = 16;
        cfg.temporal_window = T;
        cfg.topk_ratio      = 1.0f;
        cfg.n_guard_frames  = 1;
        cfg.use_fp4_qk      = false;
        cfg.use_int8_qk     = false;

        std::vector<float> out_u((size_t) B * H * S * D, 0.0f);
        std::vector<float> out_m((size_t) B * H * S * D, 0.0f);
        CHECK(ltx2_gpu_sparse_attention(Q.data(), K.data(), V.data(), nullptr, nullptr,
                                        out_u.data(), B, H, S, S, D, scale, cfg),
              "sparse 3d fp32 unmasked");
        CHECK(ltx2_gpu_sparse_attention(Q.data(), K.data(), V.data(), mask.data(), nullptr,
                                        out_m.data(), B, H, S, S, D, scale, cfg),
              "sparse 3d fp32 masked");
        CHECK(rel_l2_error(out_u, out_ref_unmasked) < 1e-5, "sparse 3d fp32 unmasked parity");
        CHECK(rel_l2_error(out_m, out_ref_masked)   < 1e-5, "sparse 3d fp32 masked parity");
    }

    // Case B: KILN0 / Metal 4 INT8 QK Light Forcing masked attention parity
    {
        ltx2_sparse_3d_config cfg;
        cfg.mode            = LTX2_ATTN_SPARSE_3D;
        cfg.backend         = LTX2_ATTN_BACKEND_KILN;
        cfg.n_frames        = T;
        cfg.height          = Ht;
        cfg.width           = Wt;
        cfg.block_q         = 16;
        cfg.block_kv        = 16;
        cfg.temporal_window = T;
        cfg.topk_ratio      = 1.0f;
        cfg.n_guard_frames  = 1;
        cfg.use_int8_qk     = true;

        std::vector<float> out_i8((size_t) B * H * S * D, 0.0f);
        CHECK(ltx2_gpu_sparse_attention(Q.data(), K.data(), V.data(), mask.data(), nullptr,
                                        out_i8.data(), B, H, S, S, D, scale, cfg),
              "kiln int8 qk masked");
        const double cos_i8 = cosine_sim(out_i8, out_ref_masked);
        const double err_i8 = rel_l2_error(out_i8, out_ref_masked);
        CHECK(cos_i8 > 0.999 && err_i8 < 0.02, "kiln int8 qk masked parity");
        std::printf("  KILN INT8 QK masked parity: cos=%.6f rel_l2=%.4e\n", cos_i8, err_i8);
    }

    // Case C: Blackwell SageAttention3 microscaled FP4 (E2M1 + per-16 E4M3FN) masked attention parity
    {
        ltx2_sparse_3d_config cfg;
        cfg.mode            = LTX2_ATTN_SAGE3_FP4_SPARSE;
        cfg.backend         = LTX2_ATTN_BACKEND_CUDA;
        cfg.n_frames        = T;
        cfg.height          = Ht;
        cfg.width           = Wt;
        cfg.block_q         = 16;
        cfg.block_kv        = 16;
        cfg.temporal_window = T;
        cfg.topk_ratio      = 1.0f;
        cfg.n_guard_frames  = 1;
        cfg.use_fp4_qk      = true;

        std::vector<float> out_fp4((size_t) B * H * S * D, 0.0f);
        CHECK(ltx2_gpu_sparse_attention(Q.data(), K.data(), V.data(), mask.data(), nullptr,
                                        out_fp4.data(), B, H, S, S, D, scale, cfg),
              "sageattn3 fp4 masked");
        const double cos_fp4 = cosine_sim(out_fp4, out_ref_masked);
        const double err_fp4 = rel_l2_error(out_fp4, out_ref_masked);
        CHECK(cos_fp4 > 0.99 && err_fp4 < 0.12, "sageattn3 fp4 masked parity");
        std::printf("  SageAttention3 FP4 masked parity: cos=%.6f rel_l2=%.4e\n", cos_fp4, err_fp4);
    }

    // Case D: Light Forcing 3D chunk sparsity + guard-frame preservation
    {
        ltx2_sparse_3d_config cfg;
        cfg.mode            = LTX2_ATTN_SAGE3_FP4_SPARSE;
        cfg.n_frames        = T;
        cfg.height          = Ht;
        cfg.width           = Wt;
        cfg.block_q         = 16;
        cfg.block_kv        = 16;
        cfg.temporal_window = 0;    // only self-frame + guard frame + topk
        cfg.topk_ratio      = 0.25f;
        cfg.n_guard_frames  = 1;
        cfg.use_fp4_qk      = true;

        std::vector<uint8_t> bmask;
        CHECK(ltx2_build_3d_block_mask(Q.data(), K.data(), S, S, D, cfg, bmask), "build 3d block mask");
        const int n_qb = S / 16, n_kb = S / 16;
        int active = 0;
        for (int qb = 0; qb < n_qb; ++qb) {
            // Guard frame block kb == 0 MUST ALWAYS be active for every query block!
            CHECK(bmask[(size_t) qb * n_kb + 0] == 1u, "guard frame block must never be pruned");
            // Self-frame diagonal block MUST ALWAYS be active!
            CHECK(bmask[(size_t) qb * n_kb + qb] == 1u, "local frame block must never be pruned");
            for (int kb = 0; kb < n_kb; ++kb) {
                active += bmask[(size_t) qb * n_kb + kb];
            }
        }
        CHECK(active < n_qb * n_kb, "sparse mask must prune distant non-guard blocks");

        std::vector<float> out_sp((size_t) B * H * S * D, 0.0f);
        CHECK(ltx2_gpu_sparse_attention(Q.data(), K.data(), V.data(), mask.data(), bmask.data(),
                                        out_sp.data(), B, H, S, S, D, scale, cfg),
              "sparse masked dispatch");
        for (float x : out_sp) {
            CHECK(std::isfinite(x), "sparse attention output must be finite");
        }
    }

    // Honest GPU Telemetry + Zero Silent Fallback Rule assertions!
    // - fast_dispatches counts ONLY genuine GPU kernel launches
    // - host_fallbacks counts fused CPU/host masked-sparse/FP4/INT8 dispatches
    // - naive_fallbacks MUST be 0 (never falls back to unfused dense attention)
    const auto tel = ltx2_attn_telemetry_get();
    CHECK(tel.fast_dispatches + tel.host_fallbacks == 5, "expected 5 total fused dispatches");
    CHECK(tel.masked_fast_dispatches + tel.masked_host_fallbacks == 4, "expected 4 masked fused dispatches");
#if !defined(GGML_USE_CUDA)
    CHECK(tel.fast_dispatches == 0 && tel.host_fallbacks == 5,
          "CPU-only build must report honest host_fallbacks, never fake fast_dispatches!");
#endif
    CHECK(tel.naive_fallbacks == 0, "ZERO SILENT FALLBACK VIOLATED: naive_fallbacks must be 0!");
    CHECK(tel.blocks_evaluated < tel.blocks_total, "expected sparse block skipping");

    // Verify KILN GFX1151 KILN IR kernel source is non-empty and references native masks
    const std::string ir = ggml_kiln::build_ltx2_sparse_attn_gfx11_ir();
    CHECK(ir.find("ltx2_light_forcing_sparse_attn_int8") != std::string::npos, "KILN IR kernel name");
    CHECK(ir.find("attn_mask") != std::string::npos && ir.find("block_mask") != std::string::npos,
          "KILN IR native mask handling");

    std::printf("[PASS] test_sparse_and_sage3_attention_parity (gpu_fast=%llu host_fused=%llu masked_gpu=%llu masked_host=%llu naive_fallbacks=%llu)\n",
                (unsigned long long) tel.fast_dispatches,
                (unsigned long long) tel.host_fallbacks,
                (unsigned long long) tel.masked_fast_dispatches,
                (unsigned long long) tel.masked_host_fallbacks,
                (unsigned long long) tel.naive_fallbacks);
    return 0;
}

// ---------------------------------------------------------------------------
// 4. ConvRot Online Orthogonal Activation Rotation Parity: (W*Q) @ (Q^T*x) == W @ x
//    & Request-Scoped ltx2_taylor_step Trajectory Verification
// ---------------------------------------------------------------------------
static int test_convrot_and_taylor_step() {
    std::mt19937 rng(20261230);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    const int64_t M = 32;   // out_dim
    const int64_t N = 16;   // n_tokens
    const int64_t K = 256;  // in_dim (multiple of 64)

    std::vector<float> W((size_t) (M * K));
    std::vector<float> X((size_t) (N * K));
    for (auto & v : W) { v = nd(rng); }
    for (auto & v : X) { v = nd(rng); }
    // Inject strong multi-channel outliers (the exact regime ConvRot suppresses!)
    for (int64_t m = 0; m < M; ++m) {
        W[(size_t) (m * K + 3)]  *= 8.0f;
        W[(size_t) (m * K + 19)] *= 6.0f;
    }
    for (int64_t n = 0; n < N; ++n) {
        X[(size_t) (n * K + 3)]  *= 3.0f;
        X[(size_t) (n * K + 41)] *= 5.0f;
    }

    // Reference Y_ref = W @ X^T  [N, M]
    std::vector<float> Y_ref((size_t) (N * M), 0.0f);
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t m = 0; m < M; ++m) {
            double acc = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                acc += (double) W[(size_t) (m * K + k)] * (double) X[(size_t) (n * K + k)];
            }
            Y_ref[(size_t) (n * M + m)] = (float) acc;
        }
    }

    // Rotate W -> W_rot, quantize to Q8_0 (matching convert_ltx2_to_gguf.py --quant convrot_int8),
    // and verify online activation rotation ltx2_apply_convrot_f32(X) recovers W @ X^T with cos >= 0.999!
    std::vector<float> W_rot = W;
    std::vector<float> X_rot = X;
    CHECK(ltx2_apply_convrot_f32(W_rot.data(), M, K, 64), "rotate W");
    CHECK(ltx2_apply_convrot_f32(X_rot.data(), N, K, 64), "rotate X");

    // Quantize W_rot to real GGML_TYPE_Q8_0 via ggml_quantize_chunk
    const size_t q8_bytes = ggml_row_size(GGML_TYPE_Q8_0, K) * (size_t) M;
    std::vector<uint8_t> W_q8(q8_bytes);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, W_rot.data(), W_q8.data(), 0, M, K, nullptr);

    // Run real ggml_mul_mat with Q8_0 rotated weights against rotated X vs unrotated X
    const size_t mem = 4 * 1024 * 1024;
    struct ggml_init_params gp = { mem, nullptr, false };
    struct ggml_context * gctx = ggml_init(gp);
    CHECK(gctx != nullptr, "ggml_init for convrot test");

    struct ggml_tensor * t_w  = ggml_new_tensor_2d(gctx, GGML_TYPE_Q8_0, K, M);
    struct ggml_tensor * t_xr = ggml_new_tensor_2d(gctx, GGML_TYPE_F32,  K, N);
    struct ggml_tensor * t_xu = ggml_new_tensor_2d(gctx, GGML_TYPE_F32,  K, N);
    std::memcpy(t_w->data,  W_q8.data(),  q8_bytes);
    std::memcpy(t_xr->data, X_rot.data(), X_rot.size() * sizeof(float));
    std::memcpy(t_xu->data, X.data(),     X.size()     * sizeof(float));

    struct ggml_tensor * t_yr = ggml_mul_mat(gctx, t_w, t_xr);
    struct ggml_tensor * t_yu = ggml_mul_mat(gctx, t_w, t_xu);
    struct ggml_cgraph * gf = ggml_new_graph(gctx);
    ggml_build_forward_expand(gf, t_yr);
    ggml_build_forward_expand(gf, t_yu);
    ggml_graph_compute_with_ctx(gctx, gf, 1);

    std::vector<float> Y_rot((size_t) (N * M)), Y_unrot((size_t) (N * M));
    std::memcpy(Y_rot.data(),   t_yr->data, Y_rot.size()   * sizeof(float));
    std::memcpy(Y_unrot.data(), t_yu->data, Y_unrot.size() * sizeof(float));
    ggml_free(gctx);

    const double cos_rot   = cosine_sim(Y_rot,   Y_ref);
    const double err_rot   = rel_l2_error(Y_rot, Y_ref);
    const double cos_unrot = cosine_sim(Y_unrot, Y_ref);
    const double err_unrot = rel_l2_error(Y_unrot, Y_ref);
    CHECK(cos_rot >= 0.999, "ConvRot (W*Q) @ (Q^T*x) must achieve cos >= 0.999 vs W @ x!");
    CHECK(err_rot < 0.02,   "ConvRot rel_l2 error must be < 0.02!");
    CHECK(err_unrot > 0.7 && std::fabs(cos_unrot) < 0.5,
          "Unrotated x against rotated W must diverge (proving rotation is active)");

    // Verify request-scoped ltx2_taylor_step skips eval_fn on extrapolated steps
    const int n_steps = 16;
    struct ltx2_taylor_state * st = ltx2_taylor_state_create(
        ltx2_taylor_config_for_profile(LTX2_TAYLOR_BALANCED), n_steps, 32, 16);
    CHECK(st != nullptr, "taylor_step state");
    struct eval_ctx { int calls = 0; } ec;
    auto eval_cb = [](int /*step*/, float t, float * v, size_t nv, float * a, size_t na, void * ud) -> bool {
        auto * e = (eval_ctx *) ud;
        e->calls++;
        for (size_t i = 0; i < nv; ++i) { v[i] = 0.5f + 0.3f * t - 0.1f * t * t + 0.01f * (float) i; }
        for (size_t i = 0; i < na; ++i) { a[i] = -0.2f + 0.4f * t + 0.05f * t * t - 0.01f * (float) i; }
        return true;
    };
    std::vector<float> vv(32), aa(16);
    int extrap_cnt = 0;
    for (int s = 0; s < n_steps; ++s) {
        bool was_ex = false;
        const float sigma = 1.0f - (float) s / (float) (n_steps - 1);
        CHECK(ltx2_taylor_step(st, s, sigma, vv.data(), vv.size(), aa.data(), aa.size(),
                               eval_cb, &ec, &was_ex), "ltx2_taylor_step");
        if (was_ex) { extrap_cnt++; }
    }
    const auto tel = ltx2_taylor_state_telemetry(st);
    CHECK(ec.calls == tel.steps_computed && ec.calls < n_steps, "eval_fn skipped on extrapolated steps");
    CHECK(extrap_cnt == tel.steps_extrapolated && extrap_cnt > 0, "extrapolated count matches telemetry");
    ltx2_taylor_state_free(st);

    std::printf("[PASS] test_convrot_and_taylor_step (convrot cos=%.6f rel_l2=%.4e vs unrot cos=%.4f; eval_calls=%d/%d)\n",
                cos_rot, err_rot, cos_unrot, ec.calls, n_steps);
    return 0;
}

int main() {
    if (test_taylor_profiles_and_anchors() != 0)        { return 1; }
    if (test_taylor_polynomial_exactness() != 0)        { return 1; }
    if (test_sparse_and_sage3_attention_parity() != 0)  { return 1; }
    if (test_convrot_and_taylor_step() != 0)            { return 1; }
    std::printf("ALL test-ltx2-taylor-sparse TESTS PASSED\n");
    return 0;
}
