// Unit tests for LTX-2.5 Wave 1 Track 6:
//   1. TaylorSeer step forecasting (Order 1/2/3 polynomial exactness, smooth video+audio
//      residual trajectories, strict anchor invariant 0/1/(2)/N-1, telemetry accuracy)
//   2. Light Forcing 3D block-sparse + SageAttention3 FP4 + KILN INT8 QK attention
//      numerical parity vs FP32 dense reference, guard-frame preservation, and
//      Zero Silent Fallback invariant (masked_fast_dispatches > 0, naive_fallbacks == 0)

#include "llama-ltx2.h"
#include "llama-ltx2-gpu.h"
#include "kiln-kernels-ltx2-sparse.hpp"
#include "gguf.h"

#include <algorithm>
#include <chrono>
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
                if (n_steps > 12 && cfg.order >= 3 && s == 2) {
                    CHECK(must_compute, "anchor step 2 must NEVER be skipped for order 3 on full schedules");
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

// ---------------------------------------------------------------------------
// 5. P0-3: 8-Step Distilled LinearQuadratic TaylorSeer Numerical Stability
//    (Zero blowup on balanced/turbo, RMS within 15% of exact, real DiT skip
//    speedup on both 8-step distilled and 24-step full schedules + trust region)
// ---------------------------------------------------------------------------
static int test_taylor_8step_linear_quadratic_stability() {
    auto vec_rms = [](const std::vector<float> & x) -> double {
        double ss = 0.0;
        for (float v : x) { ss += (double) v * (double) v; }
        return std::sqrt(ss / (double) x.size());
    };

    // Simulate a realistic Rectified Flow LTX-2.5 denoising trajectory on the EXACT
    // 8-step LinearQuadratic sigma schedule (first 4 tiny steps dt=0.00625 followed
    // by 10x-48x quadratic jumps dt=0.0656..0.3031).
    // Include realistic small step-to-step velocity jitter (~0.025) that previously
    // got amplified 500x by raw Lagrange weights, blowing z-latent RMS from 0.93 -> 41.16!
    auto run_schedule_sim = [&](enum ltx2_sigma_sampler sampler, int n_steps,
                                enum ltx2_taylor_profile prof,
                                double & out_vid_rms, double & out_aud_rms,
                                struct ltx2_taylor_telemetry & out_tel) -> bool {
        struct ltx2_scheduler_config sc = {};
        sc.sampler = sampler;
        std::vector<float> sigmas((size_t) n_steps + 1, 0.0f);
        if (ltx2_sigma_schedule(&sc, n_steps, sigmas.data(), n_steps + 1) != n_steps + 1) {
            return false;
        }

        const size_t nv = 256, na = 64;
        std::mt19937 rng(42);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> z_v(nv), z_a(na), x0_v(nv), x0_a(na);
        for (size_t i = 0; i < nv; ++i) { z_v[i] = nd(rng); x0_v[i] = 0.92f * nd(rng); }
        for (size_t i = 0; i < na; ++i) { z_a[i] = nd(rng); x0_a[i] = 1.25f * nd(rng); }

        const auto cfg = ltx2_taylor_config_for_profile(prof);
        struct ltx2_taylor_state * st = (cfg.order > 0)
            ? ltx2_taylor_state_create(cfg, n_steps, nv, na)
            : nullptr;

        std::vector<float> vel_v(nv), vel_a(na);
        for (int s = 0; s < n_steps; ++s) {
            const float sig = sigmas[(size_t) s];
            const float dt  = sig - sigmas[(size_t) s + 1];

            // Verify strict distilled anchor invariant on n_steps <= 12:
            //   - quality / balanced anchor steps {0, 1, 2, N-2, N-1}
            //   - turbo (interval >= 4) anchors {0, 1, N-1} (+ mid refresh at step 5 -> 4/8 = 2.0x)
            if (st && n_steps <= 12) {
                const bool must_anchor = (cfg.interval >= 4)
                    ? (s <= 1 || s >= n_steps - 1)
                    : (s <= 2 || s >= n_steps - 2);
                if (must_anchor && !ltx2_taylor_state_should_compute(st, s)) {
                    ltx2_taylor_state_free(st);
                    return false;
                }
            }

            bool extrap = false;
            if (st && !ltx2_taylor_state_should_compute(st, s)) {
                extrap = ltx2_taylor_state_forecast(st, s, sig, vel_v.data(), nv, vel_a.data(), na);
            }
            if (!extrap) {
                // Exact rectified-flow velocity v = (z - x0) / max(sig, 0.05) + realistic
                // curvature + small DiT quantization/attention jitter (~0.025)
                const float inv_s = 1.0f / std::max(sig, 0.05f);
                for (size_t i = 0; i < nv; ++i) {
                    const float base = (z_v[i] - x0_v[i]) * inv_s;
                    const float curv = 0.08f * std::sin(3.0f * sig + 0.1f * (float) i);
                    const float jit  = 0.025f * std::cos(19.0f * (float) (s + 1) + 0.37f * (float) i);
                    vel_v[i] = base + curv + jit;
                }
                for (size_t i = 0; i < na; ++i) {
                    const float base = (z_a[i] - x0_a[i]) * inv_s;
                    const float curv = 0.08f * std::cos(2.5f * sig + 0.13f * (float) i);
                    const float jit  = 0.025f * std::sin(17.0f * (float) (s + 1) + 0.41f * (float) i);
                    vel_a[i] = base + curv + jit;
                }
                if (st) {
                    ltx2_taylor_state_record(st, s, sig, vel_v.data(), nv, vel_a.data(), na);
                }
            }

            for (size_t i = 0; i < nv; ++i) { z_v[i] -= dt * vel_v[i]; }
            for (size_t i = 0; i < na; ++i) { z_a[i] -= dt * vel_a[i]; }
        }

        for (float x : z_v) { if (!std::isfinite(x)) { ltx2_taylor_state_free(st); return false; } }
        for (float x : z_a) { if (!std::isfinite(x)) { ltx2_taylor_state_free(st); return false; } }

        out_vid_rms = vec_rms(z_v);
        out_aud_rms = vec_rms(z_a);
        if (st) {
            out_tel = ltx2_taylor_state_telemetry(st);
            ltx2_taylor_state_free(st);
        } else {
            out_tel = { n_steps, n_steps, 0, 1.0f };
        }
        return true;
    };

    // Part A: 8-step distilled LinearQuadratic schedule
    double ref_v8 = 0.0, ref_a8 = 0.0;
    struct ltx2_taylor_telemetry tel_off8 = {};
    CHECK(run_schedule_sim(LTX2_SIGMA_LINEAR_QUADRATIC, 8, LTX2_TAYLOR_OFF, ref_v8, ref_a8, tel_off8),
          "8-step LQ off sim");

    const enum ltx2_taylor_profile profs[] = {
        LTX2_TAYLOR_QUALITY, LTX2_TAYLOR_BALANCED, LTX2_TAYLOR_TURBO
    };
    for (auto prof : profs) {
        double v_rms = 0.0, a_rms = 0.0;
        struct ltx2_taylor_telemetry tel = {};
        CHECK(run_schedule_sim(LTX2_SIGMA_LINEAR_QUADRATIC, 8, prof, v_rms, a_rms, tel),
              "8-step LQ taylor sim");
        const double v_drift = std::fabs(v_rms - ref_v8) / std::max(ref_v8, 1e-6);
        const double a_drift = std::fabs(a_rms - ref_a8) / std::max(ref_a8, 1e-6);
        std::printf("  8-step LQ %-8s: computed=%d/8 extrap=%d speedup=%.2fx vid_rms=%.4f (ref=%.4f drift=%.2f%%) aud_rms=%.4f (drift=%.2f%%)\n",
                    ltx2_taylor_profile_name(prof), tel.steps_computed, tel.steps_extrapolated,
                    (double) tel.effective_speedup_est, v_rms, ref_v8, v_drift * 100.0, a_rms, a_drift * 100.0);
        CHECK(v_drift < 0.15, "8-step LQ video RMS must stay within 15% of exact (no blowup!)");
        CHECK(a_drift < 0.15, "8-step LQ audio RMS must stay within 15% of exact (no blowup!)");
        CHECK(tel.steps_extrapolated >= 2, "8-step distilled schedule must still achieve real DiT step skips");
        if (prof == LTX2_TAYLOR_TURBO) {
            CHECK(tel.steps_computed == 4 && tel.steps_extrapolated == 4,
                  "8-step distilled turbo must compute 4 exact anchors + 4 forecasted steps");
            CHECK(tel.effective_speedup_est >= 2.0f,
                  "8-step distilled turbo must achieve >= 2.0x TaylorSeer DiT speedup");
        } else {
            CHECK(tel.effective_speedup_est >= 1.30f, "8-step distilled schedule expected >= 1.30x speedup");
        }
    }

    // Part B: 24-step full LinearQuadratic schedule (full 2.4-2.7x speedup preserved, zero blowup!)
    double ref_v24 = 0.0, ref_a24 = 0.0;
    struct ltx2_taylor_telemetry tel_off24 = {};
    CHECK(run_schedule_sim(LTX2_SIGMA_LINEAR_QUADRATIC, 24, LTX2_TAYLOR_OFF, ref_v24, ref_a24, tel_off24),
          "24-step LQ off sim");
    for (auto prof : { LTX2_TAYLOR_BALANCED, LTX2_TAYLOR_TURBO }) {
        double v_rms = 0.0, a_rms = 0.0;
        struct ltx2_taylor_telemetry tel = {};
        CHECK(run_schedule_sim(LTX2_SIGMA_LINEAR_QUADRATIC, 24, prof, v_rms, a_rms, tel),
              "24-step LQ taylor sim");
        const double v_drift = std::fabs(v_rms - ref_v24) / std::max(ref_v24, 1e-6);
        std::printf("  24-step LQ %-8s: computed=%2d/24 extrap=%2d speedup=%.2fx vid_rms=%.4f (ref=%.4f drift=%.2f%%)\n",
                    ltx2_taylor_profile_name(prof), tel.steps_computed, tel.steps_extrapolated,
                    (double) tel.effective_speedup_est, v_rms, ref_v24, v_drift * 100.0);
        CHECK(v_drift < 0.15, "24-step LQ video RMS must stay within 15% of exact");
        CHECK(tel.effective_speedup_est >= 2.4f - 1e-5f, "24-step balanced/turbo must retain >= 2.4x speedup");
    }

    // Part C: Non-self-correcting nonlinear DiT velocity field on 8-step LinearQuadratic
    // (velocity depends only on sigma + jitter, so skipped-step errors accumulate directly
    // into final z-latent -- proving < 1% open-loop RMS drift & cos >= 0.995!)
    {
        struct ltx2_scheduler_config sc = {};
        sc.sampler = LTX2_SIGMA_LINEAR_QUADRATIC;
        float sigmas[9] = {};
        CHECK(ltx2_sigma_schedule(&sc, 8, sigmas, 9) == 9, "8-step LQ sigmas for non-self-correcting");
        const size_t nv = 256, na = 64;
        auto run_openloop = [&](enum ltx2_taylor_profile prof, std::vector<float> & z_final) -> double {
            std::mt19937 rng(777);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::vector<float> zv(nv), za(na), vv(nv), va(na), base_v(nv), base_a(na);
            for (size_t i = 0; i < nv; ++i) { zv[i] = nd(rng); base_v[i] = nd(rng); }
            for (size_t i = 0; i < na; ++i) { za[i] = nd(rng); base_a[i] = nd(rng); }
            const auto cfg = ltx2_taylor_config_for_profile(prof);
            struct ltx2_taylor_state * st = (cfg.order > 0) ? ltx2_taylor_state_create(cfg, 8, nv, na) : nullptr;
            for (int s = 0; s < 8; ++s) {
                const float sig = sigmas[s];
                const float dt  = sig - sigmas[s + 1];
                bool ex = false;
                if (st && !ltx2_taylor_state_should_compute(st, s)) {
                    ex = ltx2_taylor_state_forecast(st, s, sig, vv.data(), nv, va.data(), na);
                }
                if (!ex) {
                    for (size_t i = 0; i < nv; ++i) {
                        vv[i] = base_v[i] * (0.7f + 0.35f * sig)
                              + 0.20f * std::sin(4.0f * sig + 0.17f * (float) i)
                              + 0.04f * std::cos(23.0f * (float) (s + 1) + 0.53f * (float) i);
                    }
                    for (size_t i = 0; i < na; ++i) {
                        va[i] = base_a[i] * (0.7f + 0.35f * sig)
                              + 0.20f * std::cos(3.5f * sig + 0.19f * (float) i)
                              + 0.04f * std::sin(19.0f * (float) (s + 1) + 0.47f * (float) i);
                    }
                    if (st) { ltx2_taylor_state_record(st, s, sig, vv.data(), nv, va.data(), na); }
                }
                for (size_t i = 0; i < nv; ++i) { zv[i] -= dt * vv[i]; }
                for (size_t i = 0; i < na; ++i) { za[i] -= dt * va[i]; }
            }
            ltx2_taylor_state_free(st);
            z_final = zv;
            return vec_rms(zv);
        };
        std::vector<float> z_off;
        const double rms_off = run_openloop(LTX2_TAYLOR_OFF, z_off);
        for (auto prof : profs) {
            std::vector<float> z_p;
            const double rms_p = run_openloop(prof, z_p);
            const double drift = std::fabs(rms_p - rms_off) / std::max(rms_off, 1e-6);
            const double cos_z = cosine_sim(z_p, z_off);
            std::printf("  8-step LQ open-loop %-8s: vid_rms=%.4f (ref=%.4f drift=%.2f%% cos=%.6f)\n",
                        ltx2_taylor_profile_name(prof), rms_p, rms_off, drift * 100.0, cos_z);
            CHECK(drift < 0.01, "open-loop 8-step LQ video RMS drift must stay < 1%");
            CHECK(cos_z >= 0.995, "open-loop 8-step LQ video latent cosine similarity must be >= 0.995");
        }
    }

    // Part D: Trust-region clamping (1.25x cap) & divergence fallback (>1.60x -> exact step)
    {
        const auto cfg = ltx2_taylor_config_for_profile(LTX2_TAYLOR_BALANCED);
        struct ltx2_taylor_state * st = ltx2_taylor_state_create(cfg, 20, 16, 0);
        CHECK(st != nullptr, "trust-region state");
        // Seed two anchors with huge artificial jump so raw linear extrapolation would hit 3.0x RMS
        std::vector<float> v0(16, 1.0f), v1(16, 2.0f), v_pred(16, 0.0f);
        CHECK(ltx2_taylor_state_record(st, 0, 1.0f, v0.data(), 16, nullptr, 0), "tr rec 0");
        CHECK(ltx2_taylor_state_record(st, 1, 0.9f, v1.data(), 16, nullptr, 0), "tr rec 1");
        // At t=0.8 (dt=-0.1, linear extrap = 3.0 vs anchor 2.0 -> 1.50x -> must be clamped to 1.25 * 2.0 = 2.50!)
        CHECK(ltx2_taylor_state_forecast(st, 2, 0.8f, v_pred.data(), 16, nullptr, 0), "tr clamp forecast");
        const double pred_rms = vec_rms(v_pred);
        CHECK(pred_rms <= 1.25 * 2.0 + 1e-4, "trust-region clamp must enforce rms_extrap <= 1.25 * rms_anchor");
        // At t=0.7 (linear extrap = 4.0 vs anchor 2.0 -> 2.0x > 1.60x -> must return false & fall back to exact!)
        CHECK(!ltx2_taylor_state_forecast(st, 3, 0.7f, v_pred.data(), 16, nullptr, 0),
              "trust-region divergence > 1.60x must reject and fall back cleanly to exact step");
        ltx2_taylor_state_free(st);
    }

    std::printf("[PASS] test_taylor_8step_linear_quadratic_stability\n");
    return 0;
}

// ---------------------------------------------------------------------------
// 6. P0-4: GPU-Native Sparse Attention Graph (ZERO MAP_CUSTOM3 nodes,
//    Vulkan0 full op support check, and high-cosine attention parity >= 0.985)
// ---------------------------------------------------------------------------
static int test_gpu_sparse_attention_graph_no_custom3_and_parity() {
    std::mt19937 rng(20261231);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    const int B = 1, H = 4, D = 64;
    const int S = 128; // 8 blocks of 16 tokens (or 16 blocks of 8 tokens)
    const float scale = 1.0f / std::sqrt((float) D);

    // Construct structured video-DiT-like Q, K, V:
    //   - Leading guard tokens [0..15] carry conditioning anchor keys.
    //   - Salient foreground blocks (e.g. blocks 3, 5, 6) align strongly with Q chunks,
    //     while background blocks carry low-magnitude keys (realistic video self-attention).
    std::vector<float> Q((size_t) B * H * S * D);
    std::vector<float> K((size_t) B * H * S * D);
    std::vector<float> V((size_t) B * H * S * D);
    for (int h = 0; h < H; ++h) {
        std::vector<float> head_dir(D);
        for (int d = 0; d < D; ++d) {
            head_dir[d] = std::sin((float) (h + 1) * 1.3f + (float) d * 0.27f);
        }
        for (int s = 0; s < S; ++s) {
            const int blk = s / 8;
            const bool salient = (blk == 0 || blk == 1 || blk == 4 || blk == 7 || blk == 11 || blk == 14);
            const size_t off = ((size_t) h * S + (size_t) s) * D;
            for (int d = 0; d < D; ++d) {
                Q[off + d] = 1.2f * head_dir[d] + nd(rng);
                K[off + d] = (salient ? 1.8f : -1.2f) * head_dir[d] + nd(rng);
                V[off + d] = (salient ? 1.0f : 0.3f) * std::cos((float) s * 0.11f + (float) d * 0.19f) + nd(rng);
            }
        }
    }

    // Exact FP32 dense reference
    std::vector<float> out_ref((size_t) B * H * S * D, 0.0f);
    CHECK(ltx2_dense_attention_ref(Q.data(), K.data(), V.data(), nullptr,
                                   out_ref.data(), B, H, S, S, D, scale),
          "dense ref for gpu sparse graph");

    // Build real ggml cgraph via ltx2_build_gpu_sparse_attention_graph
    const size_t mem = 64 * 1024 * 1024;
    struct ggml_init_params gp = { mem, nullptr, false };
    struct ggml_context * gctx = ggml_init(gp);
    CHECK(gctx != nullptr, "ggml_init for sparse graph test");

    struct ggml_tensor * t_q = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, D, S, H, B);
    struct ggml_tensor * t_k = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, D, S, H, B);
    struct ggml_tensor * t_v = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, D, S, H, B);
    std::memcpy(t_q->data, Q.data(), Q.size() * sizeof(float));
    std::memcpy(t_k->data, K.data(), K.size() * sizeof(float));
    std::memcpy(t_v->data, V.data(), V.size() * sizeof(float));

    struct ggml_tensor * t_out = ltx2_build_gpu_sparse_attention_graph(
        gctx, t_q, t_k, t_v, scale, /*topk_ratio=*/ 0.50f, /*use_flash_attn=*/ true);
    CHECK(t_out != nullptr, "build gpu sparse attn graph");
    CHECK(t_out->ne[0] == H * D && t_out->ne[1] == S && t_out->ne[2] == B, "sparse attn output shape");

    struct ggml_cgraph * gf = ggml_new_graph_custom(gctx, 4096, false);
    ggml_build_forward_expand(gf, t_out);

    // 1. Strictly verify ZERO GGML_OP_MAP_CUSTOM* nodes AND genuine sparse compaction ops!
    int n_custom3 = 0;
    int n_topk    = 0;
    int n_getrows = 0;
    int n_concat  = 0;
    int n_fattn   = 0;
    int64_t compacted_kv_len = S;

    ggml_backend_dev_t vk_dev = nullptr;
    for (size_t di = 0; di < ggml_backend_dev_count(); ++di) {
        ggml_backend_dev_t d = ggml_backend_dev_get(di);
        if (d && std::strncmp(ggml_backend_dev_name(d), "Vulkan", 6) == 0) {
            vk_dev = d;
            break;
        }
    }
    int vk_refused = 0;

    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const struct ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->op == GGML_OP_MAP_CUSTOM1 || node->op == GGML_OP_MAP_CUSTOM2 ||
            node->op == GGML_OP_MAP_CUSTOM3) {
            n_custom3++;
        }
        if (node->op == GGML_OP_TOP_K)          { n_topk++; }
        if (node->op == GGML_OP_GET_ROWS)       { n_getrows++; }
        if (node->op == GGML_OP_CONCAT)         { n_concat++; }
        if (node->op == GGML_OP_FLASH_ATTN_EXT) {
            n_fattn++;
            compacted_kv_len = node->src[1]->ne[1];
        }
        if (vk_dev && !ggml_backend_dev_supports_op(vk_dev, node)) {
            std::fprintf(stderr, "  Vulkan0 refused node %d: op=%s type=%s\n",
                         i, ggml_op_name(node->op), ggml_type_name(node->type));
            vk_refused++;
        }
    }
    CHECK(n_custom3 == 0, "GPU sparse attention graph MUST emit ZERO GGML_OP_MAP_CUSTOM* nodes!");
    CHECK(n_topk >= 1 && n_getrows >= 2 && n_concat >= 2 && n_fattn >= 1,
          "GPU sparse attention graph must use native TOP_K + GET_ROWS + CONCAT + FLASH_ATTN_EXT");
    CHECK(compacted_kv_len < S && compacted_kv_len == S / 2,
          "KV sequence length must be genuinely compacted (50% reduction)");
    CHECK(vk_refused == 0, "Vulkan0 must refuse 0 nodes of the GPU sparse attention graph!");

    // 2. Execute graph and verify cosine similarity >= 0.985 vs dense FP32 reference!
    ggml_graph_compute_with_ctx(gctx, gf, 1);

    // t_out is [H*D, S, B] (i.e. [D, H, S, B] flat) -> convert to [B, H, S, D] to compare against out_ref
    const float * raw_out = (const float *) t_out->data;
    std::vector<float> out_sparse((size_t) B * H * S * D, 0.0f);
    for (int s = 0; s < S; ++s) {
        for (int h = 0; h < H; ++h) {
            for (int d = 0; d < D; ++d) {
                out_sparse[((size_t) h * S + (size_t) s) * D + d] = raw_out[(size_t) s * (H * D) + (size_t) h * D + d];
            }
        }
    }
    ggml_free(gctx);

    const double cos_sp = cosine_sim(out_sparse, out_ref);
    const double err_sp = rel_l2_error(out_sparse, out_ref);
    CHECK(cos_sp >= 0.985, "GPU-native sparse attention must achieve cos >= 0.985 vs dense reference!");
    for (float x : out_sparse) { CHECK(std::isfinite(x), "sparse graph output finite"); }

    // 3. If a live Vulkan GPU is present on this host, ALSO execute the exact LTX-2.5
    //    512x320x25f shape (S=640, blk=16, D=128) on Vulkan0 via ltx2_gpu_run and assert
    //    0 refused nodes, 0 off-device nodes, and cos >= 0.985 on live silicon!
    int gpu_refused = -1, gpu_off_dev = -1;
    double gpu_cos = 1.0;
    if (vk_dev != nullptr) {
        const int gH = 4, gS = 640, gD = 128;
        const float gscale = 1.0f / std::sqrt((float) gD);
        std::vector<float> gQ((size_t) gH * gS * gD), gK((size_t) gH * gS * gD), gV((size_t) gH * gS * gD);
        for (int h = 0; h < gH; ++h) {
            std::vector<float> hdir(gD);
            for (int d = 0; d < gD; ++d) { hdir[d] = std::sin((float) (h + 1) * 1.1f + (float) d * 0.21f); }
            for (int s = 0; s < gS; ++s) {
                const int blk = s / 16;
                const bool salient = (blk < 5) || ((blk % 3) == 0);
                const size_t off = ((size_t) h * gS + (size_t) s) * gD;
                for (int d = 0; d < gD; ++d) {
                    gQ[off + d] = 1.1f * hdir[d] + 0.15f * nd(rng);
                    gK[off + d] = (salient ? 1.7f : -1.1f) * hdir[d] + 0.15f * nd(rng);
                    gV[off + d] = (salient ? 1.0f : 0.25f) * std::sin((float) s * 0.05f + (float) d * 0.13f);
                }
            }
        }
        std::vector<float> g_ref((size_t) gH * gS * gD, 0.0f);
        CHECK(ltx2_dense_attention_ref(gQ.data(), gK.data(), gV.data(), nullptr,
                                       g_ref.data(), 1, gH, gS, gS, gD, gscale),
              "live gpu dense ref");

        struct ltx2_gpu_state gs;
        if (ltx2_gpu_prepare(gs, nullptr, 1, "dit", "sparse-attn-test")) {
            // Allocate iq, ik, iv in a Vulkan0 device buffer (matching real DiT where
            // Q/K/V are produced on Vulkan0 from device-resident projection weights).
            struct ggml_init_params dgp = { 16 * ggml_tensor_overhead(), nullptr, /*no_alloc=*/ true };
            struct ggml_context * dctx = ggml_init(dgp);
            CHECK(dctx != nullptr, "live gpu input ctx");
            struct ggml_tensor * iq = ggml_new_tensor_4d(dctx, GGML_TYPE_F32, gD, gS, gH, 1);
            struct ggml_tensor * ik = ggml_new_tensor_4d(dctx, GGML_TYPE_F32, gD, gS, gH, 1);
            struct ggml_tensor * iv = ggml_new_tensor_4d(dctx, GGML_TYPE_F32, gD, gS, gH, 1);
            ggml_backend_buffer_t in_buf = ggml_backend_alloc_ctx_tensors(dctx, gs.gpu);
            CHECK(in_buf != nullptr, "alloc Vulkan0 input buffer");
            ggml_backend_tensor_set(iq, gQ.data(), 0, gQ.size() * sizeof(float));
            ggml_backend_tensor_set(ik, gK.data(), 0, gK.size() * sizeof(float));
            ggml_backend_tensor_set(iv, gV.data(), 0, gV.size() * sizeof(float));

            const size_t gmem = 4096 * (ggml_tensor_overhead() + 128) + ggml_graph_overhead_custom(4096, false);
            struct ggml_init_params ggp = { gmem, nullptr, /*no_alloc=*/ true };
            struct ggml_context * ggctx = ggml_init(ggp);
            CHECK(ggctx != nullptr, "live gpu ggml_init");
            struct ggml_tensor * io = ltx2_build_gpu_sparse_attention_graph(
                ggctx, iq, ik, iv, gscale, 0.50f, /*use_flash_attn=*/ true);
            ggml_set_output(io);
            struct ggml_cgraph * ggf = ggml_new_graph_custom(ggctx, 4096, false);
            ggml_build_forward_expand(ggf, io);

            std::vector<float> gpu_raw((size_t) gH * gS * gD, 0.0f);
            CHECK(ltx2_gpu_run(gs, ggf,
                               {},
                               { { io, gpu_raw.data() } },
                               "sparse_attn_test"),
                  "live Vulkan0 sparse attention run");
            gpu_refused = ltx2_gpu_last_run_refused();
            gpu_off_dev = ltx2_gpu_last_run_off_device();
            CHECK(gpu_refused == 0, "live Vulkan0 refused nodes MUST be 0!");
            CHECK(gpu_off_dev == 0, "live Vulkan0 off-device nodes MUST be 0!");

            std::vector<float> g_out((size_t) gH * gS * gD, 0.0f);
            for (int s = 0; s < gS; ++s) {
                for (int h = 0; h < gH; ++h) {
                    for (int d = 0; d < gD; ++d) {
                        g_out[((size_t) h * gS + (size_t) s) * gD + d] = gpu_raw[(size_t) s * (gH * gD) + (size_t) h * gD + d];
                    }
                }
            }
            gpu_cos = cosine_sim(g_out, g_ref);
            CHECK(gpu_cos >= 0.995, "live Vulkan0 sparse attention S=640 parity must be >= 0.995!");
            ggml_free(ggctx);
            ggml_backend_buffer_free(in_buf);
            ggml_free(dctx);
            ltx2_gpu_free(gs);
        }
    }

    // 4. Verify high-noise structural-anchor dense preservation (sigma >= 0.95 -> steps 0..4
    //    stay 100% dense on 8-step LinearQuadratic, steps 5..7 use sparse top-K default 0.65)
    //    AND short-sequence (S < 512) dense bypass in ltx2_build_gated_attention_qk!
    {
        struct ltx2_scheduler_config sc = {};
        sc.sampler = LTX2_SIGMA_LINEAR_QUADRATIC;
        float sig8[9] = {};
        CHECK(ltx2_sigma_schedule(&sc, 8, sig8, 9) == 9, "8-step LQ sigmas");
        for (int s = 0; s <= 4; ++s) {
            CHECK(ltx2_sparse_attn_topk_for_sigma(sig8[s], LTX2_SIGMA_LINEAR_QUADRATIC, 0.65f) >= 0.999f,
                  "high-noise steps 0..4 (sigma >= 0.95) must preserve 100% dense attention");
        }
        for (int s = 5; s < 8; ++s) {
            const float r = ltx2_sparse_attn_topk_for_sigma(sig8[s], LTX2_SIGMA_LINEAR_QUADRATIC, 0.65f);
            CHECK(std::fabs(r - 0.65f) < 1e-6f, "refinement steps 5..7 (sigma < 0.95) must apply sparse top-K ratio");
        }
        CHECK(ltx2_sparse_attn_topk_for_sigma(1.000f, LTX2_SIGMA_UNIFORM, 0.65f) >= 0.999f,
              "uniform step 0 must preserve 100% dense attention");
        CHECK(ltx2_sparse_attn_topk_for_sigma(0.875f, LTX2_SIGMA_UNIFORM, 0.65f) >= 0.999f,
              "uniform step 1 must preserve 100% dense attention");
        CHECK(std::fabs(ltx2_sparse_attn_topk_for_sigma(0.750f, LTX2_SIGMA_UNIFORM, 0.65f) - 0.65f) < 1e-6f,
              "uniform step 2 must apply sparse top-K ratio");

        // Verify short S < 512 bypasses TOP_K compaction even when LLAMA_LTX2_SPARSE_ATTN=1
        setenv("LLAMA_LTX2_SPARSE_ATTN", "1", 1);
        for (int64_t sm_seq : { (int64_t) 128, (int64_t) 384 }) {
            struct ggml_init_params sgp = { 16 * 1024 * 1024, nullptr, /*no_alloc=*/ true };
            struct ggml_context * sctx = ggml_init(sgp);
            CHECK(sctx != nullptr, "small-seq bypass ctx");
            struct ltx2_attn_weights aw = {};
            const int64_t sm_dim = 128;
            aw.to_q   = ggml_new_tensor_2d(sctx, GGML_TYPE_F32, sm_dim, sm_dim);
            aw.to_k   = ggml_new_tensor_2d(sctx, GGML_TYPE_F32, sm_dim, sm_dim);
            aw.to_v   = ggml_new_tensor_2d(sctx, GGML_TYPE_F32, sm_dim, sm_dim);
            aw.to_out = ggml_new_tensor_2d(sctx, GGML_TYPE_F32, sm_dim, sm_dim);
            struct ggml_tensor * sm_x = ggml_new_tensor_2d(sctx, GGML_TYPE_F32, sm_dim, sm_seq);
            struct ggml_tensor * sm_y = ltx2_build_gated_attention_qk(
                sctx, sm_x, sm_x, &aw, /*n_heads=*/ 2, /*head_dim=*/ 64, 1e-6f, true, nullptr, nullptr);
            CHECK(sm_y != nullptr, "small-seq attention graph");
            struct ggml_cgraph * sm_gf = ggml_new_graph_custom(sctx, 512, false);
            ggml_build_forward_expand(sm_gf, sm_y);
            int sm_topk = 0;
            for (int i = 0; i < ggml_graph_n_nodes(sm_gf); ++i) {
                if (ggml_graph_node(sm_gf, i)->op == GGML_OP_TOP_K) { sm_topk++; }
            }
            CHECK(sm_topk == 0, "S < 512 must skip sparse TOP_K compaction and run dense FLASH_ATTN_EXT");
            ggml_free(sctx);
        }
        unsetenv("LLAMA_LTX2_SPARSE_ATTN");
    }

    std::printf("[PASS] test_gpu_sparse_attention_graph_no_custom3_and_parity "
                "(custom3=%d, kv=%lld/%d, vk_refused=%d, cos=%.6f, rel_l2=%.4e, live_gpu_refused=%d, live_gpu_off_dev=%d, live_gpu_s640_cos=%.6f)\n",
                n_custom3, (long long) compacted_kv_len, S, vk_refused, cos_sp, err_sp,
                gpu_refused, gpu_off_dev, gpu_cos);
    return 0;
}

// ---------------------------------------------------------------------------
// 7. Live GPU Audio Chain (Audio VAE + BigVGAN Vocoder + Causal STFT/Mel + BWE)
//    Zero Vulkan0 Refused Nodes, Exact CPU-vs-GPU Parity (max_abs < 1e-3,
//    cos >= 0.9999), LLAMA_LTX2_AUDIO_CPU=1 Fallback, & Real GPU Speedup!
// ---------------------------------------------------------------------------
static int test_gpu_audio_chain_vulkan_parity_and_speedup() {
    // Verify LLAMA_LTX2_AUDIO_CPU=1 cleanly pins audio to CPU
    setenv("LLAMA_LTX2_AUDIO_CPU", "1", 1);
    CHECK(!ltx2_audio_would_use_gpu(), "LLAMA_LTX2_AUDIO_CPU=1 must disable GPU audio offload");
    unsetenv("LLAMA_LTX2_AUDIO_CPU");

    const bool has_gpu = ltx2_audio_would_use_gpu();

    // Build a valid, structurally faithful LTX-2.5 Audio GGUF (BF16 weights) in /tmp
    // with Audio VAE decoder (3 levels, causal 2D convs, pixel_norm, 2x upsample),
    // BigVGAN 16 kHz vocoder (5 upsamples [5,4,2,2,2] = 160x, SnakeBeta, AMP blocks),
    // causal STFT + Mel basis, and BWE 48 kHz residual generator ([6,5,2,2,2] = 240x).
    const std::string gguf_path = "/tmp/test_ltx2_audio_waveg_g3.gguf";
    {
        struct gguf_context * g = gguf_init_empty();
        CHECK(g != nullptr, "gguf_init_empty");

        gguf_set_val_str(g, "ltx2.vae_kind", "audio");
        gguf_set_val_u32(g, "ltx2.audio.sample_rate",        16000);
        gguf_set_val_u32(g, "ltx2.audio.output_sample_rate", 48000);
        gguf_set_val_u32(g, "ltx2.audio.channels",           2);
        gguf_set_val_u32(g, "ltx2.audio.latent_channels",    128);
        gguf_set_val_u32(g, "ltx2.audio.z_channels",         8);
        gguf_set_val_u32(g, "ltx2.audio.mel_bins",           64);
        gguf_set_val_u32(g, "ltx2.audio.mel_latent_bins",    16);
        gguf_set_val_u32(g, "ltx2.audio.vae_num_res_blocks", 1);
        gguf_set_val_u32(g, "ltx2.audio.vae_num_levels",     3);
        gguf_set_val_u32(g, "ltx2.audio.hop_length",         160);
        gguf_set_val_u32(g, "ltx2.audio.bwe.hop_length",     80);
        gguf_set_val_u32(g, "ltx2.audio.bwe.n_fft",          512);
        gguf_set_val_u32(g, "ltx2.audio.bwe.upsample_total", 240);
        gguf_set_val_u32(g, "ltx2.audio.bwe.is_residual",    1);
        gguf_set_val_u32(g, "ltx2.audio.snake_logscale",     1);
        gguf_set_val_f32(g, "ltx2.audio.norm_eps",           1e-6f);
        gguf_set_val_f32(g, "ltx2.audio.mel_clip",           1e-5f);

        const int32_t voc_rates[5] = { 5, 4, 2, 2, 2 };
        const int32_t voc_ukern[5] = { 11, 8, 4, 4, 4 };
        const int32_t bwe_rates[5] = { 6, 5, 2, 2, 2 };
        const int32_t bwe_ukern[5] = { 12, 11, 4, 4, 4 };
        const int32_t rkern[2]     = { 3, 7 };
        const int32_t rdil[4]      = { 1, 3, 1, 3 };

        auto set_gen_kv = [&](const char * tag, const int32_t * rates, const int32_t * ukern, int init_ch) {
            const std::string p = std::string("ltx2.audio.") + tag + ".";
            gguf_set_arr_data(g, (p + "upsample_rates").c_str(),     GGUF_TYPE_INT32, rates, 5);
            gguf_set_arr_data(g, (p + "upsample_kernels").c_str(),   GGUF_TYPE_INT32, ukern, 5);
            gguf_set_arr_data(g, (p + "resblock_kernels").c_str(),   GGUF_TYPE_INT32, rkern, 2);
            gguf_set_arr_data(g, (p + "resblock_dilations").c_str(), GGUF_TYPE_INT32, rdil,  4);
            gguf_set_val_u32 (g, (p + "initial_channels").c_str(),   (uint32_t) init_ch);
            gguf_set_val_u32 (g, (p + "use_tanh_at_final").c_str(),  0);
            gguf_set_val_u32 (g, (p + "use_bias_at_final").c_str(),  1);
            gguf_set_val_u32 (g, (p + "apply_final_activation").c_str(), 1);
            gguf_set_val_u32 (g, (p + "config_apply_final_activation").c_str(), 1);
        };
        set_gen_kv("vocoder", voc_rates, voc_ukern, 256);
        set_gen_kv("bwe",     bwe_rates, bwe_ukern, 256);

        const size_t ctx_mem = 128ull * 1024 * 1024;
        struct ggml_init_params gp = { ctx_mem, nullptr, /*no_alloc=*/ false };
        struct ggml_context * wctx = ggml_init(gp);
        CHECK(wctx != nullptr, "synthetic audio weight ggml_init");

        std::mt19937 rng(20261230);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        auto add_bf16 = [&](const std::string & name, std::vector<int64_t> dims, float scale, float bias = 0.0f) {
            struct ggml_tensor * t = ggml_new_tensor(wctx, GGML_TYPE_BF16, (int) dims.size(), dims.data());
            ggml_set_name(t, name.c_str());
            uint16_t * dst = (uint16_t *) t->data;
            const int64_t n = ggml_nelements(t);
            for (int64_t i = 0; i < n; ++i) {
                const float v = bias + scale * nd(rng);
                uint32_t bits = 0;
                std::memcpy(&bits, &v, sizeof(bits));
                dst[i] = (uint16_t) (bits >> 16);
            }
            gguf_add_tensor(g, t);
        };
        auto add_f32_arr = [&](const std::string & name, std::vector<int64_t> dims, const std::vector<float> & vals) {
            struct ggml_tensor * t = ggml_new_tensor(wctx, GGML_TYPE_F32, (int) dims.size(), dims.data());
            ggml_set_name(t, name.c_str());
            std::memcpy(t->data, vals.data(), vals.size() * sizeof(float));
            gguf_add_tensor(g, t);
        };

        // Shared 12-tap anti-alias lowpass filter (sums to ~1.0)
        const std::vector<float> filt12 = {
            -0.008f, -0.015f, 0.020f, 0.075f, 0.178f, 0.250f,
             0.250f,  0.178f, 0.075f, 0.020f, -0.015f, -0.008f
        };

        auto add_conv2d = [&](const std::string & p, int64_t ic, int64_t oc, int64_t k) {
            const float sc = 0.85f / std::sqrt((float) (ic * k * k));
            add_bf16(p + ".conv.weight", { k, k, ic, oc }, sc);
            add_bf16(p + ".conv.bias",   { oc }, 0.05f);
        };
        auto add_conv1d = [&](const std::string & p, int64_t ic, int64_t oc, int64_t k) {
            const float sc = 0.85f / std::sqrt((float) (ic * k));
            add_bf16(p + ".weight", { k, ic, oc }, sc);
            add_bf16(p + ".bias",   { oc }, 0.05f);
        };
        auto add_convT1d = [&](const std::string & p, int64_t cin, int64_t cout, int64_t k) {
            const float sc = 0.90f / std::sqrt((float) (cin * k));
            add_bf16(p + ".weight", { k, cout, cin }, sc);
            add_bf16(p + ".bias",   { cout }, 0.05f);
        };
        auto add_act = [&](const std::string & p, int64_t ch) {
            add_bf16(p + ".act.alpha", { ch }, 0.25f, 0.0f);
            add_bf16(p + ".act.beta",  { ch }, 0.25f, 0.0f);
            add_f32_arr(p + ".downsample.lowpass.filter", { 12, 1, 1 }, filt12);
            add_f32_arr(p + ".upsample.filter",           { 12, 1, 1 }, filt12);
        };

        // Audio VAE Decoder (channels 128 -> 128 -> 64 -> 32 -> 2)
        int ch = 128;
        add_conv2d("audio_vae.decoder.conv_in", 8, ch, 3);
        for (int m = 1; m <= 2; ++m) {
            const std::string mp = "audio_vae.decoder.mid.block_" + std::to_string(m);
            add_conv2d(mp + ".conv1", ch, ch, 3);
            add_conv2d(mp + ".conv2", ch, ch, 3);
        }
        const int lvl_ch[3] = { 128, 64, 32 };
        for (int lev = 2; lev >= 0; --lev) {
            const int oc = lvl_ch[2 - lev];
            for (int b = 0; b <= 1; ++b) {
                const std::string bp = "audio_vae.decoder.up." + std::to_string(lev) + ".block." + std::to_string(b);
                add_conv2d(bp + ".conv1", ch, oc, 3);
                add_conv2d(bp + ".conv2", oc, oc, 3);
                if (oc != ch) {
                    add_conv2d(bp + ".nin_shortcut", ch, oc, 1);
                }
                ch = oc;
            }
            if (lev != 0) {
                add_conv2d("audio_vae.decoder.up." + std::to_string(lev) + ".upsample.conv", ch, ch, 3);
            }
        }
        add_conv2d("audio_vae.decoder.conv_out", ch, 2, 3);

        // Two BigVGAN generators (vocoder + bwe_generator)
        auto add_generator = [&](const std::string & p, const int32_t * ukern, int init_ch) {
            int gc = init_ch;
            add_conv1d(p + ".conv_pre", 128, gc, 7);
            for (int i = 0; i < 5; ++i) {
                add_convT1d(p + ".ups." + std::to_string(i), gc, gc / 2, ukern[i]);
                gc /= 2;
                for (int j = 0; j < 2; ++j) {
                    const std::string rp = p + ".resblocks." + std::to_string(i * 2 + j);
                    for (int l = 0; l < 2; ++l) {
                        add_conv1d(rp + ".convs1." + std::to_string(l), gc, gc, rkern[j]);
                        add_conv1d(rp + ".convs2." + std::to_string(l), gc, gc, rkern[j]);
                        add_act(rp + ".acts1." + std::to_string(l), gc);
                        add_act(rp + ".acts2." + std::to_string(l), gc);
                    }
                }
            }
            add_act(p + ".act_post", gc);
            add_conv1d(p + ".conv_post", gc, 2, 7);
        };
        add_generator("vocoder.vocoder",       voc_ukern, 256);
        add_generator("vocoder.bwe_generator", bwe_ukern, 256);

        // Mel & STFT bases
        {
            std::vector<float> mb(257 * 64, 0.0f);
            for (int m = 0; m < 64; ++m) {
                for (int f = 0; f < 4; ++f) {
                    mb[(size_t) m * 257 + (size_t) (m * 4 + f)] = 0.25f;
                }
            }
            add_f32_arr("vocoder.mel_stft.mel_basis", { 257, 64 }, mb);

            std::vector<float> sb(512 * 514, 0.0f);
            for (int f = 0; f < 257; ++f) {
                for (int n = 0; n < 512; ++n) {
                    const double ang = 2.0 * 3.14159265358979323846 * (double) f * (double) n / 512.0;
                    const double win = 0.5 - 0.5 * std::cos(2.0 * 3.14159265358979323846 * (double) n / 512.0);
                    sb[(size_t) f * 512 + n]         = (float) (win * std::cos(ang) * 0.05);
                    sb[(size_t) (257 + f) * 512 + n] = (float) (-win * std::sin(ang) * 0.05);
                }
            }
            add_f32_arr("vocoder.mel_stft.stft_fn.forward_basis", { 512, 1, 514 }, sb);
        }

        // Per-channel stats
        std::vector<float> mean_v(128, 0.05f), std_v(128, 0.85f);
        add_f32_arr("audio_vae.per_channel_statistics.mean-of-means", { 128 }, mean_v);
        add_f32_arr("audio_vae.per_channel_statistics.std-of-means",  { 128 }, std_v);

        CHECK(gguf_write_to_file(g, gguf_path.c_str(), false), "gguf_write_to_file");
        gguf_free(g);
        ggml_free(wctx);
    }

    // LTX-2.5 512x320x25f audio latent length: 26 latent frames -> 101 mel frames
    // -> 16,160 16 kHz samples -> 48,480 48 kHz samples!
    const int64_t T_lat = 26;
    struct ggml_init_params lp = { 1024 * 1024, nullptr, /*no_alloc=*/ false };
    struct ggml_context * lctx = ggml_init(lp);
    CHECK(lctx != nullptr, "audio latent ctx");
    struct ggml_tensor * latent = ggml_new_tensor_2d(lctx, GGML_TYPE_F32, 128, T_lat);
    {
        std::mt19937 lrng(987654);
        std::normal_distribution<float> lnd(0.0f, 0.8f);
        float * ld = (float *) latent->data;
        for (int64_t i = 0; i < ggml_nelements(latent); ++i) { ld[i] = lnd(lrng); }
    }

    struct audio_run_out {
        std::vector<float> mel, p16, p48;
        double ms_mel = 0.0, ms_voc = 0.0, ms_bwe = 0.0, ms_tot = 0.0;
    };

    auto run_chain = [&](bool force_cpu, audio_run_out & out) -> bool {
        if (force_cpu) { setenv("LLAMA_LTX2_AUDIO_CPU", "1", 1); }
        else           { unsetenv("LLAMA_LTX2_AUDIO_CPU"); }

        struct ltx2_audio_vae * a = ltx2_audio_load(gguf_path.c_str());
        if (!a) { unsetenv("LLAMA_LTX2_AUDIO_CPU"); return false; }
        ltx2_audio_set_n_threads(a, 8);
        if (!ltx2_audio_set_latent_space(a, LTX2_LATENT_NORMALIZED) ||
            !ltx2_audio_set_bandwidth_extension(a, 1)) {
            ltx2_audio_free(a);
            unsetenv("LLAMA_LTX2_AUDIO_CPU");
            return false;
        }

        // Warmup run (uploads weights on GPU once so steady-state warm render timing is measured)
        {
            float * wm = nullptr; float * w16 = nullptr; float * w48 = nullptr;
            int wT = 0, wn16 = 0, wn48 = 0;
            bool ok = ltx2_audio_decode_mel(a, latent, &wm, &wT) &&
                      ltx2_audio_vocode(a, wm, wT, &w16, &wn16) &&
                      ltx2_audio_extend(a, w16, wn16, &w48, &wn48);
            free(wm); free(w16); free(w48);
            if (!ok) {
                ltx2_audio_free(a);
                unsetenv("LLAMA_LTX2_AUDIO_CPU");
                return false;
            }
        }

        if (!force_cpu) { ltx2_gpu_census_reset(); }

        const auto t0 = std::chrono::steady_clock::now();
        float * mel = nullptr; float * p16 = nullptr; float * p48 = nullptr;
        int T = 0, n16 = 0, n48 = 0;
        bool ok = ltx2_audio_decode_mel(a, latent, &mel, &T);
        const auto t1 = std::chrono::steady_clock::now();
        if (ok) { ok = ltx2_audio_vocode(a, mel, T, &p16, &n16); }
        const auto t2 = std::chrono::steady_clock::now();
        if (ok) { ok = ltx2_audio_extend(a, p16, n16, &p48, &n48); }
        const auto t3 = std::chrono::steady_clock::now();

        if (ok) {
            out.ms_mel = std::chrono::duration<double, std::milli>(t1 - t0).count();
            out.ms_voc = std::chrono::duration<double, std::milli>(t2 - t1).count();
            out.ms_bwe = std::chrono::duration<double, std::milli>(t3 - t2).count();
            out.ms_tot = std::chrono::duration<double, std::milli>(t3 - t0).count();
            out.mel.assign(mel, mel + (size_t) T   * 128);
            out.p16.assign(p16, p16 + (size_t) n16 * 2);
            out.p48.assign(p48, p48 + (size_t) n48 * 2);
        }
        free(mel); free(p16); free(p48);
        ltx2_audio_free(a);
        unsetenv("LLAMA_LTX2_AUDIO_CPU");
        return ok;
    };

    audio_run_out cpu_out;
    CHECK(run_chain(/*force_cpu=*/ true, cpu_out), "CPU audio reference chain failed");
    CHECK(cpu_out.mel.size() == 101 * 128 && cpu_out.p16.size() == 16160 * 2 && cpu_out.p48.size() == 48480 * 2,
          "audio output shapes must match 26 -> 101 mel -> 16160 @ 16kHz -> 48480 @ 48kHz");

    if (has_gpu) {
        audio_run_out gpu_out;
        CHECK(run_chain(/*force_cpu=*/ false, gpu_out), "GPU audio chain failed");

        const int accel_runs = ltx2_gpu_accel_runs();
        const int refused    = ltx2_gpu_refused_total();
        const int off_dev    = ltx2_gpu_off_device_total();
        CHECK(accel_runs >= 4, "all 4 audio stages (VAE, vocoder, STFT/mel, BWE) must run accelerated");
        CHECK(refused == 0,    "GPU audio chain MUST have 0 refused nodes!");
        CHECK(off_dev == 0,    "GPU audio chain MUST have 0 off-device nodes!");

        auto max_abs = [](const std::vector<float> & a, const std::vector<float> & b) {
            double m = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                m = std::max(m, std::fabs((double) a[i] - (double) b[i]));
            }
            return m;
        };
        auto vec_rms = [](const std::vector<float> & v) {
            double ss = 0.0;
            for (float x : v) { ss += (double) x * (double) x; }
            return std::sqrt(ss / (double) std::max<size_t>(1, v.size()));
        };

        const double rms_mel = vec_rms(cpu_out.mel);
        const double rms_16  = vec_rms(cpu_out.p16);
        const double rms_48  = vec_rms(cpu_out.p48);
        const double err_mel = max_abs(cpu_out.mel, gpu_out.mel);
        const double err_16  = max_abs(cpu_out.p16, gpu_out.p16);
        const double err_48  = max_abs(cpu_out.p48, gpu_out.p48);
        const double cos_mel = cosine_sim(cpu_out.mel, gpu_out.mel);
        const double cos_16  = cosine_sim(cpu_out.p16, gpu_out.p16);
        const double cos_48  = cosine_sim(cpu_out.p48, gpu_out.p48);
        const double speedup = cpu_out.ms_tot / std::max(gpu_out.ms_tot, 1e-3);

        std::printf("  Audio Chain CPU (8t):  total=%7.1f ms (vae=%5.1f voc=%6.1f bwe=%6.1f)\n",
                    cpu_out.ms_tot, cpu_out.ms_mel, cpu_out.ms_voc, cpu_out.ms_bwe);
        std::printf("  Audio Chain GPU (VK0): total=%7.1f ms (vae=%5.1f voc=%6.1f bwe=%6.1f) -> %.2fx speedup!\n",
                    gpu_out.ms_tot, gpu_out.ms_mel, gpu_out.ms_voc, gpu_out.ms_bwe, speedup);
        std::printf("  Signal RMS:        mel=%.4f | pcm16=%.4f | pcm48=%.4f\n", rms_mel, rms_16, rms_48);
        std::printf("  Parity CPU vs GPU: mel max=%.3e cos=%.7f | pcm16 max=%.3e cos=%.7f | pcm48 max=%.3e cos=%.7f\n",
                    err_mel, cos_mel, err_16, cos_16, err_48, cos_48);
        std::printf("  GPU Census: runs=%d refused=%d off_device=%d\n", accel_runs, refused, off_dev);

        CHECK(rms_mel > 0.05 && rms_16 > 0.01 && rms_48 > 0.01,
              "synthetic audio signals must have realistic non-trivial RMS");
        CHECK(err_mel < 1e-3 && err_16 < 1e-3 && err_48 < 1e-3,
              "GPU audio chain max_abs_err vs CPU MUST be < 1e-3 on mel, pcm16, and pcm48!");
        CHECK(cos_mel >= 0.9999 && cos_16 >= 0.9999 && cos_48 >= 0.9999,
              "GPU audio chain cosine similarity vs CPU MUST be >= 0.9999 on mel, pcm16, and pcm48!");
        CHECK(gpu_out.ms_tot < cpu_out.ms_tot,
              "GPU audio chain must be measurably faster than CPU!");
    } else {
        std::printf("  (no GPU device on host; verified CPU audio chain in %.1f ms)\n", cpu_out.ms_tot);
    }

    std::remove(gguf_path.c_str());
    ggml_free(lctx);
    std::printf("[PASS] test_gpu_audio_chain_vulkan_parity_and_speedup\n");
    return 0;
}

// ---------------------------------------------------------------------------
// 8. Stacked TaylorSeer + SPARSE_ATTN Anchor Top-K Protection (8-Step Distilled)
// ---------------------------------------------------------------------------
static int test_stacked_taylor_sparse_anchor_schedule() {
    struct ltx2_scheduler_config sc = {};
    sc.sampler = LTX2_SIGMA_LINEAR_QUADRATIC;
    float sig8[9] = {};
    CHECK(ltx2_sigma_schedule(&sc, 8, sig8, 9) == 9, "8-step LQ sigmas");

    // 1. Standalone SPARSE_ATTN (TaylorSeer OFF): exact 0.65 preserved on steps 5, 6, 7.
    for (int s = 5; s < 8; ++s) {
        const float base = ltx2_sparse_attn_topk_for_sigma(sig8[s], LTX2_SIGMA_LINEAR_QUADRATIC, 0.65f);
        const float eff  = ltx2_stacked_taylor_sparse_topk(base, (int) LTX2_TAYLOR_OFF, s, 8, sig8[s]);
        CHECK(std::fabs(eff - 0.65f) < 1e-6f, "standalone sparse must preserve 0.65 on steps 5..7");
    }

    // 2. Stacked turbo + sparse (n_steps = 8):
    //    - steps 0..1 (sigma >= 0.95): dense (1.0)
    //    - steps 5, 6 (late anchors, 48.7% of trajectory): raised to >= 0.80 (+15% over base 0.65)
    //    - step 7 (final refinement step, dt = 0.4219): 100% dense (1.0, fast F16 KV!)
    for (auto prof : { LTX2_TAYLOR_BALANCED, LTX2_TAYLOR_TURBO }) {
        const float b5 = ltx2_sparse_attn_topk_for_sigma(sig8[5], LTX2_SIGMA_LINEAR_QUADRATIC, 0.65f);
        const float b6 = ltx2_sparse_attn_topk_for_sigma(sig8[6], LTX2_SIGMA_LINEAR_QUADRATIC, 0.65f);
        const float b7 = ltx2_sparse_attn_topk_for_sigma(sig8[7], LTX2_SIGMA_LINEAR_QUADRATIC, 0.65f);
        const float r5 = ltx2_stacked_taylor_sparse_topk(b5, (int) prof, 5, 8, sig8[5]);
        const float r6 = ltx2_stacked_taylor_sparse_topk(b6, (int) prof, 6, 8, sig8[6]);
        const float r7 = ltx2_stacked_taylor_sparse_topk(b7, (int) prof, 7, 8, sig8[7]);
        CHECK(r5 >= 0.80f - 1e-6f && r5 < 0.999f, "stacked mid-anchor step 5 must raise topk >= 0.80 while staying sparse");
        CHECK(r6 >= 0.80f - 1e-6f && r6 < 0.999f, "stacked late-anchor step 6 must raise topk >= 0.80 while staying sparse");
        CHECK(r7 >= 0.999f, "stacked final refinement step 7 must stay 100% dense (fast F16 KV)");
    }

    // 2b. Stacked 8-step turbo + LLAMA_LTX2_SPARSE_ATTN=1 computes 5/8 full anchor steps
    //     {0, 1, 5, 6, 7} (1.60x TaylorSeer speedup + sparse KV on {5, 6}), while standalone
    //     8-step turbo (without sparse) preserves 4/8 {0, 1, 5, 7} (2.00x).
    {
        const auto cfg = ltx2_taylor_config_for_profile(LTX2_TAYLOR_TURBO);
        auto collect_computed = [&](bool enable_sparse) {
            if (enable_sparse) { setenv("LLAMA_LTX2_SPARSE_ATTN", "1", 1); }
            else               { unsetenv("LLAMA_LTX2_SPARSE_ATTN"); }
            struct ltx2_taylor_state * st = ltx2_taylor_state_create(cfg, 8, 8, 0);
            std::vector<int> computed;
            std::vector<float> dummy(8, 1.0f);
            for (int s = 0; s < 8; ++s) {
                if (ltx2_taylor_state_should_compute(st, s)) {
                    computed.push_back(s);
                    ltx2_taylor_state_record(st, s, sig8[s], dummy.data(), 8, nullptr, 0);
                } else {
                    ltx2_taylor_state_forecast(st, s, sig8[s], dummy.data(), 8, nullptr, 0);
                }
            }
            ltx2_taylor_state_free(st);
            unsetenv("LLAMA_LTX2_SPARSE_ATTN");
            return computed;
        };
        const std::vector<int> standalone = collect_computed(false);
        const std::vector<int> stacked    = collect_computed(true);
        const std::vector<int> exp_standalone = { 0, 1, 5, 7 };
        const std::vector<int> exp_stacked    = { 0, 1, 5, 6, 7 };
        CHECK(standalone == exp_standalone, "standalone 8-step turbo must compute {0, 1, 5, 7}");
        CHECK(stacked    == exp_stacked,    "stacked 8-step turbo+sparse must compute 5/8 anchors {0, 1, 5, 6, 7}");
    }

    // 3. Full schedule (n_steps = 24): base top-K preserved unchanged.
    {
        const float r20 = ltx2_stacked_taylor_sparse_topk(0.65f, (int) LTX2_TAYLOR_TURBO, 20, 24, 0.30f);
        CHECK(std::fabs(r20 - 0.65f) < 1e-6f, "24-step full schedule preserves base sparse topk");
    }

    // 4. Quantitative stacked PSNR simulation on 8-step LinearQuadratic turbo:
    //    compare raw 4/8 (0.65 on {5, 7}) vs protected 5/8 ({0, 1, 5, 6, 7} with 0.80 on {5, 6}, dense on 7).
    {
        const size_t N = 512;
        std::mt19937 rng(20261231);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> z0(N), base_v(N), sp_noise(N);
        for (size_t i = 0; i < N; ++i) {
            z0[i]       = nd(rng);
            base_v[i]   = nd(rng);
            sp_noise[i] = nd(rng);
        }
        auto sim = [&](bool use_taylor, bool use_sparse, bool protect_anchors, std::vector<float> & z_out) {
            if (use_sparse && protect_anchors) { setenv("LLAMA_LTX2_SPARSE_ATTN", "1", 1); }
            else                               { unsetenv("LLAMA_LTX2_SPARSE_ATTN"); }
            z_out = z0;
            struct ltx2_taylor_state * st = use_taylor
                ? ltx2_taylor_state_create(ltx2_taylor_config_for_profile(LTX2_TAYLOR_TURBO), 8, N, 0)
                : nullptr;
            std::vector<float> vel(N);
            for (int s = 0; s < 8; ++s) {
                const float sig = sig8[s];
                const float dt  = sig - sig8[s + 1];
                bool ex = false;
                if (st && !ltx2_taylor_state_should_compute(st, s)) {
                    ex = ltx2_taylor_state_forecast(st, s, sig, vel.data(), N, nullptr, 0);
                }
                if (!ex) {
                    float topk = 1.0f;
                    if (use_sparse) {
                        topk = ltx2_sparse_attn_topk_for_sigma(sig, LTX2_SIGMA_LINEAR_QUADRATIC, 0.65f);
                        if (protect_anchors && use_taylor) {
                            topk = ltx2_stacked_taylor_sparse_topk(topk, (int) LTX2_TAYLOR_TURBO, s, 8, sig);
                        }
                    }
                    const float err_amp = (1.0f - topk) * 0.25f;
                    for (size_t i = 0; i < N; ++i) {
                        vel[i] = base_v[i] * (0.7f + 0.35f * sig)
                               + 0.15f * std::sin(3.5f * sig + 0.13f * (float) i)
                               + err_amp * sp_noise[i];
                    }
                    if (st) { ltx2_taylor_state_record(st, s, sig, vel.data(), N, nullptr, 0); }
                }
                for (size_t i = 0; i < N; ++i) { z_out[i] -= dt * vel[i]; }
            }
            ltx2_taylor_state_free(st);
            unsetenv("LLAMA_LTX2_SPARSE_ATTN");
        };
        auto psnr_db = [](const std::vector<float> & a, const std::vector<float> & b) {
            double mse = 0.0, peak = 1e-6;
            for (size_t i = 0; i < a.size(); ++i) {
                const double d = (double) a[i] - (double) b[i];
                mse += d * d;
                peak = std::max(peak, std::fabs((double) b[i]));
            }
            mse /= (double) a.size();
            return 10.0 * std::log10((peak * peak) / std::max(mse, 1e-18));
        };
        std::vector<float> z_ref, z_raw, z_prot;
        sim(false, false, false, z_ref);
        sim(true,  true,  false, z_raw);
        sim(true,  true,  true,  z_prot);
        const double psnr_raw  = psnr_db(z_raw,  z_ref);
        const double psnr_prot = psnr_db(z_prot, z_ref);
        std::printf("  Stacked 8-step turbo+sparse PSNR: raw 4/8(0.65 on {5,7})=%.2f dB -> protected 5/8(0.80 on {5,6}, dense on 7)=%.2f dB (+%.2f dB)\n",
                    psnr_raw, psnr_prot, psnr_prot - psnr_raw);
        CHECK(psnr_prot > psnr_raw + 5.0, "protected 5/8 stacked anchor schedule must lift PSNR by > 5 dB");
    }

    std::printf("[PASS] test_stacked_taylor_sparse_anchor_schedule\n");
    return 0;
}

int main() {
    if (test_taylor_profiles_and_anchors() != 0)                      { return 1; }
    if (test_taylor_polynomial_exactness() != 0)                      { return 1; }
    if (test_sparse_and_sage3_attention_parity() != 0)                { return 1; }
    if (test_convrot_and_taylor_step() != 0)                          { return 1; }
    if (test_taylor_8step_linear_quadratic_stability() != 0)          { return 1; }
    if (test_gpu_sparse_attention_graph_no_custom3_and_parity() != 0) { return 1; }
    if (test_gpu_audio_chain_vulkan_parity_and_speedup() != 0)        { return 1; }
    if (test_stacked_taylor_sparse_anchor_schedule() != 0)            { return 1; }
    std::printf("ALL test-ltx2-taylor-sparse TESTS PASSED\n");
    return 0;
}
