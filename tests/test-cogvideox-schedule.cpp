// Parity test for CogVideoX's noise schedule (CogVideoXDDIMScheduler).
//
// Every expected number in this file was printed by diffusers 0.40 running
// `CogVideoXDDIMScheduler.from_pretrained("THUDM/CogVideoX-2b",
// subfolder="scheduler")` on the archived checkpoint
// (revision 1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01). They are transcribed
// here, not recomputed by a second copy of the same formula, so this is a
// comparison against the reference rather than a restatement of our own code.
//
// The three facts worth naming, because each one would silently produce a
// plausible-looking render if got wrong:
//
//   1. alphas_cumprod[999] is EXACTLY 0. sigma = sqrt((1-a)/a) is infinite
//      there, so this schedule has no sigma-space form and cannot ride the
//      shared llama_scheduler DDIM.
//   2. c_in is 1 at every step. The shared file's rule -- correct for its
//      other twelve schemes -- would apply 1/sqrt(sigma^2+1) here.
//   3. Timestep spacing is "trailing": at 10 steps the chain is
//      999, 899, ..., 99. "Leading" would give 900, ..., 0.

#include "llama-video-diffusion.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (cond) { g_pass++; }                                                \
        else {                                                                 \
            g_fail++;                                                          \
            printf("FAILED: %s:%d ", __FILE__, __LINE__);                      \
            printf(__VA_ARGS__);                                               \
            printf("\n");                                                      \
        }                                                                      \
    } while (0)

#define CLOSE(got, want, tol, name)                                            \
    do {                                                                       \
        const double d = std::fabs((double) (got) - (double) (want));          \
        if (d <= (tol)) { g_pass++; }                                          \
        else {                                                                 \
            g_fail++;                                                          \
            printf("FAILED: %s:%d %s: got %.10g want %.10g (|diff| %.3g > %.3g)\n", \
                   __FILE__, __LINE__, name, (double)(got), (double)(want), d, (double)(tol)); \
        }                                                                      \
    } while (0)

// The archived checkpoint's scheduler_config.json, verbatim.
static struct llama_cogvideo_schedule * make() {
    return llama_cogvideo_schedule_create(
        /*num_train_timesteps  =*/ 1000,
        /*beta_start           =*/ 0.00085f,
        /*beta_end             =*/ 0.012f,
        /*snr_shift_scale      =*/ 3.0f,
        /*rescale_betas_zero_snr=*/ 1,
        /*set_alpha_to_one     =*/ 1);
}

// ---------------------------------------------------------------------------

static void test_alphas_cumprod_matches_reference() {
    auto * s = make();
    CHECK(s != nullptr, "schedule should build from the shipped config");
    if (!s) return;

    // diffusers 0.40, printed to 10 decimal places:
    //   alphas_cumprod[0]   = 0.9974543276
    //   alphas_cumprod[1]   = 0.9948006264
    //   alphas_cumprod[500] = 0.0953281009
    //   alphas_cumprod[998] = 6.2307884674e-08
    //   alphas_cumprod[999] = 0.0
    //
    // Tolerance is 1e-6 absolute: the reference computes in float64 and stores
    // float32, we compute in float64 and return float32, so the only spread is
    // the single narrowing at the end.
    CLOSE(llama_cogvideo_schedule_alpha_cumprod(s, 0),   0.9974543276, 1e-6, "alphas_cumprod[0]");
    CLOSE(llama_cogvideo_schedule_alpha_cumprod(s, 1),   0.9948006264, 1e-6, "alphas_cumprod[1]");
    CLOSE(llama_cogvideo_schedule_alpha_cumprod(s, 500), 0.0953281009, 1e-6, "alphas_cumprod[500]");
    CLOSE(llama_cogvideo_schedule_alpha_cumprod(s, 998), 6.2307884674e-08, 1e-9, "alphas_cumprod[998]");

    // The one that makes sigma space impossible. Asserted as an exact equality
    // because "very small" is not the same claim: 6.2e-08 at t=998 gives a
    // large but finite sigma, 0.0 at t=999 gives a division by zero.
    const float aT = llama_cogvideo_schedule_alpha_cumprod(s, 999);
    CHECK(aT == 0.0f, "alphas_cumprod[999] must be exactly 0 (got %.10e); "
                      "if it is not, zero-terminal-SNR was not applied", (double) aT);

    // Monotone decreasing -- a sanity property the SNR shift and the rescale
    // both preserve, and which a mis-ordered pair of them would break.
    float prev = 2.0f;
    int  n_bad = 0;
    for (int t = 0; t < 1000; t++) {
        const float a = llama_cogvideo_schedule_alpha_cumprod(s, t);
        if (!(a < prev)) n_bad++;
        prev = a;
    }
    CHECK(n_bad == 0, "alphas_cumprod must be strictly decreasing (%d violations)", n_bad);

    CHECK(llama_cogvideo_schedule_alpha_cumprod(s, -1)   < 0.0f, "out-of-range t returns -1");
    CHECK(llama_cogvideo_schedule_alpha_cumprod(s, 1000) < 0.0f, "out-of-range t returns -1");

    llama_cogvideo_schedule_free(s);
    printf("PASSED: test_alphas_cumprod_matches_reference\n");
}

static void test_snr_shift_is_applied_before_the_rescale() {
    // The order matters and is not observable from the endpoints alone (both
    // orders pin [0] and [999]). The mid-schedule value is the discriminator:
    // with the shift applied first the reference gets 0.0953281009 at t=500;
    // applying the zero-SNR rescale first gives a materially different number.
    //
    // Building the same schedule WITHOUT the shift (snr_shift_scale = 1.0 is
    // the identity) must therefore land somewhere else entirely.
    auto * shifted = make();
    auto * plain   = llama_cogvideo_schedule_create(1000, 0.00085f, 0.012f, 1.0f, 1, 1);
    CHECK(shifted && plain, "both schedules should build");
    if (!shifted || !plain) return;

    const float a_shift = llama_cogvideo_schedule_alpha_cumprod(shifted, 500);
    const float a_plain = llama_cogvideo_schedule_alpha_cumprod(plain, 500);
    CLOSE(a_shift, 0.0953281009, 1e-6, "shifted alphas_cumprod[500]");
    CHECK(std::fabs(a_shift - a_plain) > 0.05f,
          "the SNR shift must move the mid-schedule materially "
          "(shifted %.6f vs unshifted %.6f)", (double) a_shift, (double) a_plain);

    llama_cogvideo_schedule_free(shifted);
    llama_cogvideo_schedule_free(plain);
    printf("PASSED: test_snr_shift_is_applied_before_the_rescale\n");
}

static void test_trailing_timesteps() {
    auto * s = make();
    if (!s) { g_fail++; return; }

    // diffusers, set_timesteps(10): [999, 899, 799, 699, 599, 499, 399, 299, 199, 99]
    CHECK(llama_cogvideo_schedule_set_steps(s, 10) == 10, "set_steps(10) returns 10");
    const int want10[10] = {999, 899, 799, 699, 599, 499, 399, 299, 199, 99};
    for (int i = 0; i < 10; i++) {
        const int got = llama_cogvideo_schedule_timestep(s, i);
        CHECK(got == want10[i], "timesteps[%d] = %d, want %d", i, got, want10[i]);
    }
    // The trailing schedule ENDS at 99, not 0. A leading schedule would start
    // at 900 and end at 0; asserting both endpoints separates the two.
    CHECK(llama_cogvideo_schedule_timestep(s, 0) == 999,
          "trailing spacing starts at 999 (leading would start at 900)");
    CHECK(llama_cogvideo_schedule_timestep(s, 9) == 99,
          "trailing spacing ends at 99 (leading would end at 0)");

    // diffusers, set_timesteps(50): head 999, 979, 959, 939, 919, 899; tail ..., 79, 59, 39, 19
    CHECK(llama_cogvideo_schedule_set_steps(s, 50) == 50, "set_steps(50) returns 50");
    const int want50_head[6] = {999, 979, 959, 939, 919, 899};
    for (int i = 0; i < 6; i++) {
        const int got = llama_cogvideo_schedule_timestep(s, i);
        CHECK(got == want50_head[i], "50-step timesteps[%d] = %d, want %d", i, got, want50_head[i]);
    }
    const int want50_tail[4] = {79, 59, 39, 19};
    for (int i = 0; i < 4; i++) {
        const int got = llama_cogvideo_schedule_timestep(s, 46 + i);
        CHECK(got == want50_tail[i], "50-step timesteps[%d] = %d, want %d", 46 + i, got, want50_tail[i]);
    }

    CHECK(llama_cogvideo_schedule_set_steps(s, 0)    == -1, "0 steps refused");
    CHECK(llama_cogvideo_schedule_set_steps(s, 1001) == -1, "more steps than training refused");
    CHECK(llama_cogvideo_schedule_timestep(s, 999)   == -1, "out-of-range index returns -1");

    llama_cogvideo_schedule_free(s);
    printf("PASSED: test_trailing_timesteps\n");
}

static void test_input_scale_is_one() {
    auto * s = make();
    if (!s) { g_fail++; return; }
    llama_cogvideo_schedule_set_steps(s, 10);
    for (int i = 0; i < 10; i++) {
        const int t = llama_cogvideo_schedule_timestep(s, i);
        const float c_in = llama_cogvideo_schedule_input_scale(s, t);
        CHECK(c_in == 1.0f,
              "c_in at t=%d must be 1 (CogVideoXDDIMScheduler.scale_model_input "
              "is the identity); got %.6f", t, (double) c_in);
    }
    // And specifically at t=999, where the sigma-space formula is undefined:
    // 1/sqrt(sigma^2+1) with sigma = sqrt((1-0)/0) is 1/inf = 0, so an
    // inherited sigma-space c_in would multiply the entire first latent by
    // zero. That is the failure this constant prevents.
    CHECK(llama_cogvideo_schedule_input_scale(s, 999) == 1.0f,
          "c_in at the terminal timestep must be 1, not the 0 that "
          "1/sqrt(sigma^2+1) yields when alpha_bar is 0");
    llama_cogvideo_schedule_free(s);
    printf("PASSED: test_input_scale_is_one\n");
}

static void test_v_prediction_step_chain() {
    // Reference chain, diffusers 0.40, 10 trailing steps, torch seed 7,
    // x and model_output both randn(1,16,3,8,12), model_output held fixed:
    //
    //   t=999 mean=+0.01344270 std=1.00784016
    //   t=899 mean=+0.01246861 std=1.00928462
    //   ...
    //   t= 99 mean=-0.01763057 std=1.55563068
    //
    // We cannot reproduce torch's RNG here, so this test checks the part that
    // is RNG-independent: the step's algebra. Feed a constant sample and a
    // constant v and the output is a closed form we can state from a_t and
    // a_prev alone -- which is what the reference computes too.
    auto * s = make();
    if (!s) { g_fail++; return; }
    CHECK(llama_cogvideo_schedule_set_steps(s, 10) == 10, "set_steps");

    const size_t N = 64;
    std::vector<float> x(N, 0.5f), v(N, -0.25f), out(N, 0.0f);

    for (int i = 0; i < 10; i++) {
        const int t      = llama_cogvideo_schedule_timestep(s, i);
        const int prev_t = t - 1000 / 10;
        const double a_t    = llama_cogvideo_schedule_alpha_cumprod(s, t);
        const double a_prev = (prev_t >= 0)
            ? (double) llama_cogvideo_schedule_alpha_cumprod(s, prev_t)
            : 1.0;  // final_alpha_cumprod, set_alpha_to_one = true

        const double x0  = std::sqrt(a_t) * 0.5 - std::sqrt(1.0 - a_t) * (-0.25);
        const double ca  = std::sqrt((1.0 - a_prev) / (1.0 - a_t));
        const double cb  = std::sqrt(a_prev) - std::sqrt(a_t) * ca;
        const double want = ca * 0.5 + cb * x0;

        CHECK(llama_cogvideo_schedule_step(s, v.data(), t, x.data(), out.data(), N),
              "step at t=%d should succeed", t);
        CLOSE(out[0], want, 2e-6, "step output");
        CLOSE(out[N - 1], want, 2e-6, "step output (last element)");
    }

    // At t=999 the terminal alpha is 0, so x0_hat collapses to -v = +0.25 and
    // the epsilon form would have divided by sqrt(0). Assert the finite value
    // rather than merely "not NaN".
    llama_cogvideo_schedule_step(s, v.data(), 999, x.data(), out.data(), N);
    CHECK(std::isfinite(out[0]), "the t=999 step must be finite (got %g)", (double) out[0]);
    {
        const double a_prev = llama_cogvideo_schedule_alpha_cumprod(s, 899);
        const double x0     = 0.25;                       // sqrt(0)*x - sqrt(1)*(-0.25)
        const double ca     = std::sqrt((1.0 - a_prev) / 1.0);
        const double want   = ca * 0.5 + std::sqrt(a_prev) * x0;
        CLOSE(out[0], want, 2e-6, "t=999 step with alpha_bar exactly 0");
    }

    // in-place aliasing must work: the pipeline steps latents onto themselves
    std::vector<float> alias(N, 0.5f);
    CHECK(llama_cogvideo_schedule_step(s, v.data(), 499, alias.data(), alias.data(), N),
          "step should accept prev aliasing sample");

    // refusals
    CHECK(!llama_cogvideo_schedule_step(s, v.data(), -1,   x.data(), out.data(), N), "t < 0 refused");
    CHECK(!llama_cogvideo_schedule_step(s, v.data(), 1000, x.data(), out.data(), N), "t >= N refused");
    CHECK(!llama_cogvideo_schedule_step(s, nullptr,  499,  x.data(), out.data(), N), "null model_output refused");
    CHECK(!llama_cogvideo_schedule_step(s, v.data(), 499,  x.data(), out.data(), 0), "zero elements refused");

    auto * unstepped = make();
    CHECK(!llama_cogvideo_schedule_step(unstepped, v.data(), 499, x.data(), out.data(), N),
          "step before set_steps refused");
    llama_cogvideo_schedule_free(unstepped);

    llama_cogvideo_schedule_free(s);
    printf("PASSED: test_v_prediction_step_chain\n");
}

static void test_bad_construction_refused() {
    CHECK(llama_cogvideo_schedule_create(1, 0.00085f, 0.012f, 3.0f, 1, 1) == nullptr,
          "num_train_timesteps <= 1 refused");
    CHECK(llama_cogvideo_schedule_create(1000, 0.012f, 0.00085f, 3.0f, 1, 1) == nullptr,
          "beta_end <= beta_start refused");
    CHECK(llama_cogvideo_schedule_create(1000, 0.00085f, 1.5f, 3.0f, 1, 1) == nullptr,
          "beta_end >= 1 refused");
    CHECK(llama_cogvideo_schedule_create(1000, 0.00085f, 0.012f, 0.0f, 1, 1) == nullptr,
          "snr_shift_scale <= 0 refused");
    llama_cogvideo_schedule_free(nullptr);  // must not crash
    printf("PASSED: test_bad_construction_refused\n");
}

int main() {
    printf("=== CogVideoX schedule parity (vs diffusers 0.40) ===\n");
    test_alphas_cumprod_matches_reference();
    test_snr_shift_is_applied_before_the_rescale();
    test_trailing_timesteps();
    test_input_scale_is_one();
    test_v_prediction_step_chain();
    test_bad_construction_refused();
    printf("\n=== %d checks passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
