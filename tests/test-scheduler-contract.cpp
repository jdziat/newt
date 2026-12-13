// The scheduler contract of llama_video_diffusion_denoise_step.
//
// WHY THIS FILE EXISTS.  `include/llama-video-diffusion.h:809` documents
// `llama_video_diffusion_denoise_step` as returning "the denoised
// latents" -- x_{t-1}, not the model's prediction.  The callee has always
// honoured that: every architecture branch falls through to ONE unconditional
// tail that runs `llama_scheduler_step` per frame and returns
// `prev_latents`.  Five call sites did not: they bound the return value to a
// variable named `model_output` and ran `llama_scheduler_step` on it a
// SECOND time.  Composing two steps with D = sigma_t - sigma_{t-1} gives
//
//     x' = x - D*(x - D*v) = (1 - D)*x + D^2*v
//
// which admits the denoiser's output only at D^2 and shrinks the latent toward
// zero.  That degraded seven video architectures (Wan 2.1/2.2, CogVideoX,
// SVD, LTX-Video v1, HunyuanVideo, Mochi, AnimateDiff) for the whole life of
// the code, and BOTH video suites stayed green throughout -- because nothing
// asserted what the return value MEANS.  Fixed in 303982d20; this is F2 of
// that branch's review, the test that ends the bug class.
//
// TWO LEVELS, because the bug had two halves.
//
//   Part A -- the arithmetic contract, at the caller-visible boundary.
//     Drives the real exported `llama_video_diffusion_denoise_step` and
//     `..._denoise_step_sliced` with a stub denoiser whose prediction is
//     known, once per scheduler scheme in `enum llama_scheduler_type`,
//     and asserts (a) the return value IS the analytic x_{t-1} and (b) a
//     SECOND `llama_scheduler_step` applied to it moves measurably away
//     from that value.  (b) is what fails on a re-introduced double-apply
//     rather than merely on a broken scheduler.
//
//   Part B -- the caller-side guard.
//     The bug did not live in the callee, so Part A alone cannot see it come
//     back.  Part B parses `src/llama-video-diffusion.cpp` and asserts
//     that every `llama_scheduler_step` call in that file sits inside one
//     of the two `denoise_step` tails.  A sixth call site written the old way
//     -- in txt2vid, img2vid, vid2vid, interpolate, or anywhere else -- lands
//     outside both and is named with its file:line and enclosing function.
//
// CPU only.  No model files, no GPU, no fleet.

#include "llama-video-diffusion.h"
#include "llama-scheduler.h"
#include "llama-unet.h"
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

#ifndef VIDEO_DIFFUSION_SRC
#define VIDEO_DIFFUSION_SRC ""
#endif

static int checks_passed = 0;
static int checks_failed = 0;

#define CHECK(cond, ...) do {                                            \
        if (cond) { checks_passed++; }                                   \
        else {                                                           \
            checks_failed++;                                             \
            printf("FAILED: %s:%d: ", __FILE__, __LINE__);               \
            printf(__VA_ARGS__);                                         \
            printf("\n");                                                \
        }                                                                \
    } while (0)

//
// The stub denoiser
//
// `llama_unet_forward`, `llama_unet_load_with_params` and
// `llama_unet_free` live in libllama-unet.so; defining them here and
// linking this executable with ENABLE_EXPORTS makes the executable's
// definitions preempt them for every lookup, including the ones made from
// inside libllama-video-diffusion.so.  That is the whole trick that lets
// this test drive the REAL public entry points instead of re-implementing
// their arithmetic: the pipeline is genuine, only the denoiser is ours.
//
// The loader returns a marker address rather than a real context because
// nothing on the denoise path dereferences ctx->unet except the forward we
// also own (`llama_unet_get_params`/`_get_backend` are reached only from
// llama_video_diffusion_check_capacity_for_ctx, which this test never
// calls).  `llama_unet_free` is stubbed to match, so teardown cannot free
// a pointer it did not allocate.
//

static int  g_stub_unet_marker  = 0;
static long g_stub_forward_calls = 0;

// The known prediction.  Deterministic in the element index only -- NOT in the
// latent -- so the reference computation below can rebuild it exactly without
// knowing anything about how denoise_step slices frames.  Amplitude ~1.1 rms
// so it is the same order as the latent it is compared against; a prediction
// much smaller than x would let a double-apply hide inside the tolerance.
static float stub_prediction(int64_t i) {
    return 1.10f * sinf(0.37f * (float) i) + 0.05f;
}

// ── THE STUB MUST SEE THE CONDITIONING, OR THE CFG ARM IS A NO-OP (D5) ──────
//
// Originally the stub's prediction was a function of the element index ALONE.
// That made cond and uncond bit-identical, so `uncond + s*(cond - uncond)`
// collapsed to the prediction for EVERY value of s: the CFG arm ran, but
// nothing it computed depended on cfg_scale, and a denoise_step that ignored
// cfg_scale entirely -- or swapped cond and uncond -- would have passed.
//
// So the stub now adds a bias derived from the text embedding it is handed.
// The bias is the embedding's MEAN times a fixed gain: cheap, deterministic,
// and it distinguishes the two embeddings the CFG test builds (mean +2.0 and
// -2.0 respectively) without depending on their shape. A null embedding gives
// bias 0, which is what Part A passes, so every existing Part A number is
// unchanged -- this strengthens the CFG arm without perturbing the arithmetic
// contract those checks pin.
static float stub_embed_bias(const struct ggml_tensor * e) {
    if (!e || !e->data || e->type != GGML_TYPE_F32) return 0.0f;
    const int64_t n = ggml_nelements(e);
    if (n <= 0) return 0.0f;
    double s = 0.0;
    for (int64_t i = 0; i < n; i++) s += (double) ((const float *) e->data)[i];
    return 0.5f * (float) (s / (double) n);
}

extern "C" struct llama_unet_ctx * llama_unet_load_with_params(
        const char * model_path, struct llama_unet_params params) {
    (void) model_path;
    (void) params;
    return (struct llama_unet_ctx *) &g_stub_unet_marker;
}

extern "C" void llama_unet_free(struct llama_unet_ctx * ctx) {
    (void) ctx;  // marker address, never allocated -- see the note above
}

extern "C" struct ggml_tensor * llama_unet_forward(
        struct llama_unet_ctx * uctx,
        struct ggml_context * gctx,
        const struct ggml_tensor * latent,
        const struct ggml_tensor * timestep,
        const struct ggml_tensor * text_embed,
        const struct ggml_tensor * text_embed_2,
        const struct ggml_tensor * added_cond) {
    (void) uctx; (void) timestep;
    (void) text_embed_2; (void) added_cond;
    if (!gctx || !latent) return nullptr;

    struct ggml_tensor * out = ggml_new_tensor_3d(gctx, GGML_TYPE_F32,
        latent->ne[0], latent->ne[1], latent->ne[2]);
    if (!out) return nullptr;

    const float bias = stub_embed_bias(text_embed);
    float * d = (float *) out->data;
    const int64_t n = ggml_nelements(out);
    for (int64_t i = 0; i < n; i++) d[i] = stub_prediction(i) + bias;

    g_stub_forward_calls++;
    return out;
}

//
// Metrics
//
// Per-element, then reduced -- not a single scalar summary of each tensor.
// Two tensors with the same rms can differ everywhere, and a double-apply is
// exactly the kind of defect that preserves gross magnitude while moving every
// element, so `rms_rel` (rms of the elementwise difference, normalised by the
// rms of the reference) and `max_abs` are both reported.
//

struct diff_stats {
    double rms_rel;   // rms(a - b) / rms(b)
    double max_abs;   // max |a - b|
    double rms_ref;   // rms(b), so a near-zero reference cannot fake a pass
};

static diff_stats compare(const float * a, const float * b, int64_t n) {
    double sd = 0.0, sb = 0.0, mx = 0.0;
    for (int64_t i = 0; i < n; i++) {
        const double d = (double) a[i] - (double) b[i];
        sd += d * d;
        sb += (double) b[i] * (double) b[i];
        if (fabs(d) > mx) mx = fabs(d);
    }
    diff_stats s;
    s.rms_ref = sqrt(sb / (double) n);
    s.rms_rel = s.rms_ref > 0.0 ? sqrt(sd / (double) n) / s.rms_ref : sqrt(sd / (double) n);
    s.max_abs = mx;
    return s;
}

//
// Part A -- the arithmetic contract
//

// One 8x8x4 latent frame.  Small enough that all four schedulers below run in
// microseconds, large enough (256 elements) that an elementwise metric is a
// real measurement and not a coincidence.
static const int64_t LAT_W = 8, LAT_H = 8, LAT_C = 4, LAT_F = 1;
static const int64_t LAT_N = LAT_W * LAT_H * LAT_C * LAT_F;

// A latent that looks like a diffusion latent: unit-ish scale, sign changes,
// no correlation with the prediction pattern above (different frequency), so
// `x` and `v` cannot be confused for one another by accident.
static float latent_value(int64_t i) {
    return 0.90f * cosf(0.11f * (float) i + 0.7f) - 0.20f * sinf(1.9f * (float) i);
}

static llama_video_params contract_params(enum llama_scheduler_type st) {
    // AnimateDiff/SD1.5 is the plain-U-Net arm of denoise_step's four-way
    // branch, and the only one reachable with a stub: the Wan/CogVideoX/SVD
    // arms need a real DiT context from a real GGUF.  All four arms fall
    // through to the SAME unconditional scheduler tail (3931-3963), so the
    // contract asserted here is the contract for every architecture -- that is
    // the review's "safe by construction" finding, restated as a test.
    llama_video_params p =
        llama_video_diffusion_default_params(LLAMA_VIDEO_ANIMATEDIFF_SD15);
    p.vae_path             = nullptr;
    p.text_encoder_path    = nullptr;
    p.text_encoder_2_path  = nullptr;
    p.motion_module_path   = nullptr;  // keeps num_frames==1 out of temporal attention
    p.unet_path            = "stub://denoiser";  // intercepted above
    p.num_frames           = (int) LAT_F;
    p.scheduler_type       = st;
    p.prediction_type      = LLAMA_PREDICTION_EPSILON;
    return p;
}

static llama_scheduler_params contract_sched_params(enum llama_scheduler_type st) {
    // Byte-for-byte what llama_video_diffusion_create builds for its own
    // scheduler (llama-video-diffusion.cpp:2117-2120): defaults, with only
    // scheduler_type and prediction_type overridden.  If that ever stops being
    // true this reference diverges and Part A fails loudly rather than quietly
    // comparing two different schedules.
    llama_scheduler_params sp = llama_scheduler_default_params();
    sp.scheduler_type  = st;
    sp.prediction_type = LLAMA_PREDICTION_EPSILON;
    return sp;
}

// Every scheduler this rig holds must draw the same stochastic noise.
//
// DDPM is ancestral with FULL noise (llama-scheduler.cpp:608-612) and
// denoise_step hardcodes generator_seed=0, which means "do not reseed" -- so
// the draw comes from the rng `llama_scheduler_create` seeded with
// `time(nullptr)` (line 1383).  There is no public accessor for a video
// context's scheduler, so the only way to put the pipeline's scheduler and the
// reference scheduler in the same rng state is to construct them inside the
// same wall-clock second.  Each of the four does exactly one step here (one
// frame), so they stay in lockstep.  Measured: the loop retries at most once
// in practice; eight attempts is four orders of magnitude of slack.
struct contract_rig {
    llama_video_ctx     * v_plain   = nullptr;  // denoise_step
    llama_video_ctx     * v_sliced2 = nullptr;  // denoise_step_sliced, num_slices=2
    llama_video_ctx     * v_sliced1 = nullptr;  // denoise_step_sliced, num_slices=1 (delegates)
    llama_scheduler_ctx * s_ref     = nullptr;  // analytic x_{t-1}
    llama_scheduler_ctx * s_second  = nullptr;  // the forbidden second application
};

static void rig_free(contract_rig & r) {
    llama_video_diffusion_free(r.v_plain);
    llama_video_diffusion_free(r.v_sliced2);
    llama_video_diffusion_free(r.v_sliced1);
    llama_scheduler_free(r.s_ref);
    llama_scheduler_free(r.s_second);
    r = contract_rig();
}

static bool rig_build(contract_rig & r, enum llama_scheduler_type st) {
    const llama_video_params     vp = contract_params(st);
    const llama_scheduler_params sp = contract_sched_params(st);

    for (int attempt = 0; attempt < 8; attempt++) {
        rig_free(r);
        const time_t t0 = time(nullptr);
        r.v_plain   = llama_video_diffusion_create(vp);
        r.v_sliced2 = llama_video_diffusion_create(vp);
        r.v_sliced1 = llama_video_diffusion_create(vp);
        r.s_ref     = llama_scheduler_create(sp);
        r.s_second  = llama_scheduler_create(sp);
        const time_t t1 = time(nullptr);
        if (t0 == t1) {
            return r.v_plain && r.v_sliced2 && r.v_sliced1 && r.s_ref && r.s_second;
        }
    }
    return false;
}

static void test_scheme(enum llama_scheduler_type st) {
    const char * name = llama_scheduler_type_name(st);

    contract_rig rig;
    if (!rig_build(rig, st)) {
        checks_failed++;
        printf("FAILED: %s: could not build a same-second rig (scheme %s)\n", __func__, name);
        rig_free(rig);
        return;
    }

    // Step index 0 -- the FIRST, highest-sigma step of the 1000-step schedule
    // llama_scheduler_create installs by default (it calls set_timesteps
    // with num_train_timesteps, llama-scheduler.cpp:1406).  There is no
    // public accessor for a video context's scheduler, so this test cannot
    // shorten that schedule; index 0 is chosen because the gap between
    // consecutive sigmas -- which is exactly what separates one application of
    // the scheduler from two -- is widest at the top of the schedule and
    // collapses toward the bottom.  Measured margins at index 0 below:
    // 1.5e-03 (flow-match) to 2.0e-01 (DDPM).
    const int timestep = llama_scheduler_get_timestep(rig.s_ref, 0);

    struct ggml_init_params gp;
    gp.mem_size   = 32u * 1024u * 1024u;
    gp.mem_buffer = nullptr;
    gp.no_alloc   = false;
    struct ggml_context * gctx = ggml_init(gp);
    if (!gctx) {
        checks_failed++;
        printf("FAILED: %s: ggml_init failed (scheme %s)\n", __func__, name);
        rig_free(rig);
        return;
    }

    struct ggml_tensor * x = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, LAT_W, LAT_H, LAT_C, LAT_F);
    for (int64_t i = 0; i < LAT_N; i++) ((float *) x->data)[i] = latent_value(i);

    // The known prediction, rebuilt here exactly as the stub emits it.
    struct ggml_tensor * v = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, LAT_W, LAT_H, LAT_C);
    for (int64_t i = 0; i < LAT_N; i++) ((float *) v->data)[i] = stub_prediction(i);

    struct ggml_tensor * x3 = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, LAT_W, LAT_H, LAT_C);
    memcpy(x3->data, x->data, ggml_nbytes(x3));

    // ANALYTIC x_{t-1}: the scheduler's own arithmetic, applied ONCE, to the
    // prediction.  Not a hand-rolled formula -- re-deriving 13 samplers here
    // would only test the copy.
    struct ggml_tensor * expected = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, LAT_W, LAT_H, LAT_C);
    llama_scheduler_step(rig.s_ref, v, timestep, x3, expected, 0.0f, 0);

    const long calls_before = g_stub_forward_calls;

    // (1) THE PUBLIC ENTRY POINT.  cfg_scale = 1.0f takes the single-forward
    // arm, so `output` is the stub's prediction bit for bit and any deviation
    // in the result is the tail's doing, not CFG's.
    struct ggml_tensor * got = llama_video_diffusion_denoise_step(
        rig.v_plain, gctx, x, nullptr, nullptr, timestep, 1.0f);

    CHECK(got != nullptr, "%s: denoise_step returned nullptr", name);
    CHECK(g_stub_forward_calls == calls_before + 1,
          "%s: expected exactly 1 stub forward, saw %ld",
          name, g_stub_forward_calls - calls_before);
    if (!got) { ggml_free(gctx); rig_free(rig); return; }

    const diff_stats m = compare((const float *) got->data, (const float *) expected->data, LAT_N);

    // (2) THE DISCRIMINATING HALF.  Apply the scheduler AGAIN to what the
    // public function returned -- exactly what the five call sites used to do.
    // If the return value were the model's prediction this would be the
    // correct x_{t-1} and would land on `expected`; because it is already
    // x_{t-1}, it must land far away.
    struct ggml_tensor * twice = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, LAT_W, LAT_H, LAT_C);
    llama_scheduler_step(rig.s_second, got, timestep, x3, twice, 0.0f, 0);
    const diff_stats d = compare((const float *) twice->data, (const float *) expected->data, LAT_N);

    // TOLERANCES, and why these numbers.
    //
    // `got` and `expected` come out of the SAME scheduler code on the same
    // inputs in the same order, so they are bitwise identical in practice --
    // every scheme measures rms_rel == 0.000e+00 exactly.  1e-6 is therefore
    // pure slack, not a fudge factor.
    //
    // The double-apply margin is scheme-dependent because it scales with the
    // sigma gap.  Measured here at step 0 of the 1000-step schedule: 1.533e-03
    // for flow-match (whose sigmas are a 1001-point linspace from 1 to 0, so
    // the gap is 1e-3 -- the weakest of the thirteen), 1.423e-01 for the ten
    // sigma-space samplers, 1.987e-01 for the two full-ancestral ones (DDPM,
    // DPM++2S-A).  1e-4 sits an order of magnitude below the weakest and two
    // orders above the match tolerance.  The two ancestral figures drift a few
    // percent run to run (1.94e-01..1.99e-01 observed) because their noise term
    // rides the time(nullptr) seed; the ten deterministic ones are stable to
    // every printed digit.  That is the whole point: the gap
    // between "matches" and "moved" has to be wide enough that no reader can
    // mistake one for the other.
    const double TOL_MATCH  = 1e-6;
    const double MIN_MARGIN = 1e-4;

    CHECK(m.rms_rel < TOL_MATCH,
          "SCHEDULER CONTRACT VIOLATED for scheme %s: "
          "llama_video_diffusion_denoise_step did NOT return x_{t-1}. "
          "rms_rel(returned, analytic x_{t-1}) = %.6e (tolerance %.1e), max|diff| = %.6e, "
          "rms(x_{t-1}) = %.6f. The header (llama-video-diffusion.h:809) says "
          "\"Returns the denoised latents\"; this return value is something else.",
          name, m.rms_rel, TOL_MATCH, m.max_abs, m.rms_ref);

    CHECK(d.rms_rel > MIN_MARGIN,
          "SCHEDULER CONTRACT NOT DISCRIMINATING for scheme %s: applying "
          "llama_scheduler_step a SECOND time moved the result only "
          "rms_rel = %.6e from the analytic x_{t-1} (need > %.1e). Either this "
          "scheduler is a no-op at this timestep or denoise_step is not stepping "
          "at all -- in both cases the double-apply that broke seven architectures "
          "would slip through this check.",
          name, d.rms_rel, MIN_MARGIN);

    CHECK(d.rms_rel > 100.0 * TOL_MATCH,
          "scheme %s: double-apply margin %.6e is not two orders above the match "
          "tolerance %.1e -- the check cannot tell x_{t-1} from a second step",
          name, d.rms_rel, TOL_MATCH);

    // (3) THE SLICED TWIN.  llama_video_diffusion_denoise_step_sliced
    // (llama-video-diffusion.cpp:9509) keeps its own copy of the same tail
    // at 9677-9704.  A copy is a place for the contract to drift, so it is
    // asserted separately rather than assumed.
    struct ggml_tensor * got_sliced = llama_video_diffusion_denoise_step_sliced(
        rig.v_sliced2, gctx, x, nullptr, nullptr, timestep, 1.0f, /*num_slices=*/2);
    CHECK(got_sliced != nullptr, "%s: denoise_step_sliced(num_slices=2) returned nullptr", name);
    if (got_sliced) {
        const diff_stats s = compare((const float *) got_sliced->data,
                                     (const float *) expected->data, LAT_N);
        CHECK(s.rms_rel < TOL_MATCH,
              "SCHEDULER CONTRACT VIOLATED for scheme %s in "
              "llama_video_diffusion_denoise_step_sliced (num_slices=2): its own "
              "copy of the scheduler tail did not return x_{t-1}. rms_rel = %.6e "
              "(tolerance %.1e), max|diff| = %.6e",
              name, s.rms_rel, TOL_MATCH, s.max_abs);

        const diff_stats sd = compare((const float *) got_sliced->data,
                                      (const float *) got->data, LAT_N);
        CHECK(sd.rms_rel < TOL_MATCH,
              "scheme %s: the two public entry points disagree. "
              "rms_rel(denoise_step_sliced, denoise_step) = %.6e (tolerance %.1e)",
              name, sd.rms_rel, TOL_MATCH);
    }

    // (4) The documented delegation: num_slices <= 1 falls through to
    // denoise_step (9533-9537), so it must produce the identical value.
    struct ggml_tensor * got_deleg = llama_video_diffusion_denoise_step_sliced(
        rig.v_sliced1, gctx, x, nullptr, nullptr, timestep, 1.0f, /*num_slices=*/1);
    CHECK(got_deleg != nullptr, "%s: denoise_step_sliced(num_slices=1) returned nullptr", name);
    if (got_deleg) {
        const diff_stats g = compare((const float *) got_deleg->data,
                                     (const float *) expected->data, LAT_N);
        CHECK(g.rms_rel < TOL_MATCH,
              "scheme %s: denoise_step_sliced(num_slices=1) must delegate to "
              "denoise_step and return x_{t-1}; rms_rel = %.6e (tolerance %.1e)",
              name, g.rms_rel, TOL_MATCH);
    }

    printf("  %-12s t=%4d  match rms_rel=%.3e max=%.3e | double-apply rms_rel=%.3e "
           "(%.0fx the tolerance)\n",
           name, timestep, m.rms_rel, m.max_abs, d.rms_rel, d.rms_rel / TOL_MATCH);

    ggml_free(gctx);
    rig_free(rig);
}

// The CFG arm of the same tail.  apply_video_cfg is
// uncond + s*(cond - uncond).
//
// STRENGTHENED FOR REVIEW D5.  The stub used to return the same prediction for
// both embeddings, so `cond - uncond` was identically zero and the arm's result
// was independent of cfg_scale: a denoise_step that hard-coded s = 1, dropped
// the CFG combine, or swapped cond and uncond would all have passed.  The stub
// now biases its prediction by the mean of the embedding it is given, so the
// two forwards genuinely differ and the analytic expectation below is a
// function of s.  Two scales are run (7.5 and 1.0) and the results are asserted
// to DIFFER by a wide margin -- that difference is the non-vacuity proof, in the
// same spirit as the double-apply arm of Part A.
//
// Run on EULER rather than per scheme: the two arms converge on the same tail,
// and it is the tail under test.
static void test_cfg_arm_reaches_the_same_tail() {
    const enum llama_scheduler_type st = LLAMA_SCHEDULER_EULER;

    contract_rig rig;
    if (!rig_build(rig, st)) {
        checks_failed++;
        printf("FAILED: %s: could not build a same-second rig\n", __func__);
        rig_free(rig);
        return;
    }

    const int timestep = llama_scheduler_get_timestep(rig.s_ref, 0);

    struct ggml_init_params gp;
    gp.mem_size   = 32u * 1024u * 1024u;
    gp.mem_buffer = nullptr;
    gp.no_alloc   = false;
    struct ggml_context * gctx = ggml_init(gp);
    if (!gctx) { rig_free(rig); return; }

    struct ggml_tensor * x = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, LAT_W, LAT_H, LAT_C, LAT_F);
    for (int64_t i = 0; i < LAT_N; i++) ((float *) x->data)[i] = latent_value(i);

    // Two embeddings with DIFFERENT means, so the stub's bias differs between
    // the conditional and unconditional forwards and CFG has something to
    // interpolate.  Constant-valued so the mean is exact and the expectation
    // below needs no reimplementation of stub_embed_bias's reduction order.
    struct ggml_tensor * cond   = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, 16, 4);
    struct ggml_tensor * uncond = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, 16, 4);
    for (int64_t i = 0; i < 64; i++) {
        ((float *) cond->data)[i]   =  2.0f;
        ((float *) uncond->data)[i] = -2.0f;
    }
    const float bias_c = stub_embed_bias(cond);     //  +1.0
    const float bias_u = stub_embed_bias(uncond);   //  -1.0
    CHECK(fabsf(bias_c - bias_u) > 0.5f,
          "the two embeddings must produce different stub predictions or the CFG arm "
          "is insensitive to cfg_scale by construction (D5); bias_c=%.4f bias_u=%.4f",
          bias_c, bias_u);

    // BOTH SCALES MUST BE > 1. `denoise_step` gates the CFG arm on
    // `cfg_scale > 1.0f` (:3935 and the three DiT twins), which is correct --
    // uncond + 1*(cond - uncond) IS cond, so s == 1 is the conditional forward
    // and taking it saves a whole U-Net evaluation. Discovered by this test
    // asking for two forwards at s = 1.0 and getting one. The s == 1 shortcut
    // is asserted separately below, where it belongs.
    struct ggml_tensor * results[2] = { nullptr, nullptr };
    const float scales[2] = { 7.5f, 3.0f };

    for (int k = 0; k < 2; k++) {
        const float s = scales[k];

        // The analytic CFG prediction: uncond + s*(cond - uncond) applied to the
        // stub's own two outputs, which differ only by their bias.
        struct ggml_tensor * v = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, LAT_W, LAT_H, LAT_C);
        for (int64_t i = 0; i < LAT_N; i++) {
            const float pc = stub_prediction(i) + bias_c;
            const float pu = stub_prediction(i) + bias_u;
            ((float *) v->data)[i] = pu + s * (pc - pu);
        }
        struct ggml_tensor * x3 = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, LAT_W, LAT_H, LAT_C);
        memcpy(x3->data, x->data, ggml_nbytes(x3));
        struct ggml_tensor * expected = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, LAT_W, LAT_H, LAT_C);
        llama_scheduler_step(rig.s_ref, v, timestep, x3, expected, 0.0f, 0);

        const long before = g_stub_forward_calls;
        struct ggml_tensor * got = llama_video_diffusion_denoise_step(
            rig.v_plain, gctx, x, cond, uncond, timestep, s);

        CHECK(g_stub_forward_calls == before + 2,
              "CFG arm (cfg_scale=%.1f): expected 2 stub forwards (cond + uncond), saw %ld",
              s, g_stub_forward_calls - before);
        CHECK(got != nullptr, "CFG arm (cfg_scale=%.1f): denoise_step returned nullptr", s);
        if (!got) { continue; }

        const diff_stats m = compare((const float *) got->data,
                                     (const float *) expected->data, LAT_N);
        CHECK(m.rms_rel < 1e-6,
              "SCHEDULER CONTRACT VIOLATED in the CFG arm of "
              "llama_video_diffusion_denoise_step (scheme %s, cfg_scale=%.1f): "
              "rms_rel(returned, analytic x_{t-1}) = %.6e, max|diff| = %.6e",
              llama_scheduler_type_name(st), s, m.rms_rel, m.max_abs);
        printf("  CFG arm (cfg_scale=%.1f): match rms_rel=%.3e max=%.3e\n",
               s, m.rms_rel, m.max_abs);

        // Keep a copy: `got` is arena memory that the next iteration reuses.
        results[k] = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, LAT_W, LAT_H, LAT_C);
        memcpy(results[k]->data, got->data, ggml_nbytes(results[k]));
    }

    // NON-VACUITY (D5).  If the arm were still insensitive to cfg_scale these
    // two would be bit-identical.  Analytically they differ by
    // (7.5 - 3.0)*(bias_c - bias_u) = 9.0 in the prediction, carried into
    // x_{t-1} by the Euler step, so the separation is enormous -- a "large"
    // tolerance here is the point, not a weakness.
    if (results[0] && results[1]) {
        const diff_stats sep = compare((const float *) results[0]->data,
                                       (const float *) results[1]->data, LAT_N);
        CHECK(sep.rms_rel > 1e-2,
              "the CFG arm is INSENSITIVE to cfg_scale: 7.5 and 3.0 produced the same "
              "x_{t-1} (rms_rel = %.3e). That is review D5 -- a CFG check whose stub "
              "returns the same prediction for cond and uncond asserts nothing about CFG.",
              sep.rms_rel);
        printf("  CFG sensitivity: rms_rel(s=7.5, s=3.0) = %.3e (must be >> 0)\n",
               sep.rms_rel);
    }

    // THE s == 1 SHORTCUT, asserted rather than assumed. `cfg_scale > 1.0f` is
    // the gate on all four architecture arms; at exactly 1.0 the pipeline runs
    // ONE forward with the conditional embedding, which must equal what the CFG
    // formula would have produced. If someone changes the gate to `>= 1.0f` the
    // forward count fires; if someone makes the no-CFG arm use `uncond_embed`
    // instead of `text_embed` -- a swap that is invisible when cond == uncond,
    // which is exactly the state D5 describes -- the value check fires.
    {
        struct ggml_tensor * v1 = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, LAT_W, LAT_H, LAT_C);
        for (int64_t i = 0; i < LAT_N; i++) {
            ((float *) v1->data)[i] = stub_prediction(i) + bias_c;   // == the CFG formula at s=1
        }
        struct ggml_tensor * x3 = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, LAT_W, LAT_H, LAT_C);
        memcpy(x3->data, x->data, ggml_nbytes(x3));
        struct ggml_tensor * expected1 = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, LAT_W, LAT_H, LAT_C);
        llama_scheduler_step(rig.s_ref, v1, timestep, x3, expected1, 0.0f, 0);

        const long before = g_stub_forward_calls;
        struct ggml_tensor * got1 = llama_video_diffusion_denoise_step(
            rig.v_plain, gctx, x, cond, uncond, timestep, 1.0f);
        CHECK(g_stub_forward_calls == before + 1,
              "cfg_scale == 1.0 must take the single-forward path (uncond + 1*(cond-uncond) "
              "IS cond); expected 1 stub forward, saw %ld", g_stub_forward_calls - before);
        CHECK(got1 != nullptr, "cfg_scale == 1.0: denoise_step returned nullptr");
        if (got1) {
            const diff_stats m1 = compare((const float *) got1->data,
                                          (const float *) expected1->data, LAT_N);
            CHECK(m1.rms_rel < 1e-6,
                  "cfg_scale == 1.0 must equal the CONDITIONAL prediction stepped once; "
                  "rms_rel = %.6e (a cond/uncond swap in the no-CFG arm looks like this)",
                  m1.rms_rel);
            printf("  cfg_scale=1.0 shortcut: 1 forward, match rms_rel=%.3e\n", m1.rms_rel);
        }
    }

    ggml_free(gctx);
    rig_free(rig);
}

//
// Part B -- the caller-side guard
//
// The bug was a CALLER defect in shared code, so the contract has to be pinned
// where the callers are.  The invariant: in
// src/llama-video-diffusion.cpp, `llama_scheduler_step` may be
// called ONLY from inside `llama_video_diffusion_denoise_step` or
// `llama_video_diffusion_denoise_step_sliced`.  At the commit that fixed
// this there are exactly two such calls (3955 and 9699), one per tail.  Any
// third -- which is what a re-introduced double-apply looks like, since every
// call site lives in txt2vid / img2vid / vid2vid / interpolate -- is reported
// with its line, its text, and the enclosing function.
//

static bool line_is_comment(const std::string & s) {
    size_t i = 0;
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) i++;
    if (i + 1 < s.size() && s[i] == '/' && s[i + 1] == '/') return true;
    if (i < s.size() && s[i] == '*') return true;   // continuation of a block comment
    if (i + 1 < s.size() && s[i] == '/' && s[i + 1] == '*') return true;
    return false;
}

// The enclosing function, found by walking back to the nearest line that
// starts in column 0 and opens a definition.  Good enough to name the site,
// which is all the failure message needs to do.
static std::string enclosing_function(const std::vector<std::string> & lines, size_t at) {
    for (size_t i = at + 1; i-- > 0; ) {
        const std::string & l = lines[i];
        if (l.empty() || l[0] == ' ' || l[0] == '\t' || l[0] == '}' || l[0] == '#') continue;
        if (l.find('(') == std::string::npos) continue;
        if (line_is_comment(l)) continue;
        return l;
    }
    return "<unknown>";
}

static void test_no_scheduler_step_outside_the_denoise_tails() {
    const char * path = VIDEO_DIFFUSION_SRC;
    FILE * f = path[0] ? fopen(path, "rb") : nullptr;
    if (!f) {
        checks_failed++;
        printf("FAILED: %s: cannot open '%s' -- this guard is the only thing that sees a "
               "double-apply come back at a CALL SITE, so a missing source is a failure, "
               "not a skip\n", __func__, path);
        return;
    }

    std::vector<std::string> lines;
    {
        std::string cur;
        int c;
        while ((c = fgetc(f)) != EOF) {
            if (c == '\n') { lines.push_back(cur); cur.clear(); }
            else cur.push_back((char) c);
        }
        if (!cur.empty()) lines.push_back(cur);
    }
    fclose(f);

    // Byte ranges of the two functions allowed to call the scheduler: from a
    // definition line in column 0 to the next line that is exactly "}".
    struct range { size_t begin, end; const char * who; };
    std::vector<range> allowed;
    const char * owners[2] = {
        "struct ggml_tensor * llama_video_diffusion_denoise_step(",
        "struct ggml_tensor * llama_video_diffusion_denoise_step_sliced(",
    };
    for (int k = 0; k < 2; k++) {
        for (size_t i = 0; i < lines.size(); i++) {
            if (lines[i].compare(0, strlen(owners[k]), owners[k]) != 0) continue;
            size_t j = i;
            while (j < lines.size() && lines[j] != "}") j++;
            allowed.push_back({ i, j, owners[k] });
            break;
        }
    }
    CHECK(allowed.size() == 2,
          "expected to locate both denoise_step definitions in %s, found %zu",
          path, allowed.size());

    std::vector<size_t> offenders;
    int inside = 0;
    for (size_t i = 0; i < lines.size(); i++) {
        if (lines[i].find("llama_scheduler_step(") == std::string::npos) continue;
        if (line_is_comment(lines[i])) continue;
        bool ok = false;
        for (const range & r : allowed) if (i >= r.begin && i <= r.end) ok = true;
        if (ok) inside++; else offenders.push_back(i);
    }

    for (size_t i : offenders) {
        checks_failed++;
        std::string txt = lines[i];
        size_t p = txt.find_first_not_of(" \t");
        if (p != std::string::npos) txt = txt.substr(p);
        printf("FAILED: DOUBLE-APPLIED SCHEDULER (or a new one): "
               "%s:%zu calls llama_scheduler_step OUTSIDE "
               "llama_video_diffusion_denoise_step and "
               "llama_video_diffusion_denoise_step_sliced.\n"
               "        line:     %s\n"
               "        in:       %s\n"
               "        why:      denoise_step already applied the scheduler and returns "
               "x_{t-1} (see llama-video-diffusion.h:809). Applying it again here feeds "
               "x_{t-1} where the eps/v prediction belongs -- the defect fixed in 303982d20, "
               "which degraded Wan 2.1/2.2, CogVideoX, SVD, LTX-Video v1, HunyuanVideo, Mochi "
               "and AnimateDiff at once.\n",
               path, i + 1, txt.c_str(), enclosing_function(lines, i).c_str());
    }

    // Exactly two -- one tail each.  A drop to one means a tail lost its
    // scheduler application, which breaks the contract Part A asserts from the
    // other side.
    CHECK(inside == 2,
          "expected exactly 2 llama_scheduler_step calls inside the two denoise_step "
          "tails of %s, found %d", path, inside);

    if (offenders.empty() && inside == 2) {
        checks_passed++;
        printf("  no llama_scheduler_step outside the two denoise_step tails "
               "(%d inside, 0 outside)\n", inside);
    }
}

//
// The bite for the bite: prove the metric itself can fail.
//
// A check that cannot fail is not a check.  This drives `compare` and the
// thresholds with a KNOWN double-apply built by hand -- the analytic
// composition from the fix's commit message, x' = (1-D)x + D^2 v -- and
// asserts the thresholds reject it.  If this passes and test_scheme also
// passes, the tolerances above are separating the two cases and not merely
// accepting everything.
//
static void test_the_metric_rejects_a_hand_built_double_apply() {
    contract_rig rig;
    if (!rig_build(rig, LLAMA_SCHEDULER_FLOW_MATCH)) {
        checks_failed++;
        printf("FAILED: %s: could not build a same-second rig\n", __func__);
        rig_free(rig);
        return;
    }

    const int timestep = llama_scheduler_get_timestep(rig.s_ref, 0);

    struct ggml_init_params gp;
    gp.mem_size   = 32u * 1024u * 1024u;
    gp.mem_buffer = nullptr;
    gp.no_alloc   = false;
    struct ggml_context * gctx = ggml_init(gp);
    if (!gctx) { rig_free(rig); return; }

    struct ggml_tensor * x3 = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, LAT_W, LAT_H, LAT_C);
    struct ggml_tensor * v  = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, LAT_W, LAT_H, LAT_C);
    for (int64_t i = 0; i < LAT_N; i++) {
        ((float *) x3->data)[i] = latent_value(i);
        ((float *) v->data)[i]  = stub_prediction(i);
    }

    struct ggml_tensor * once  = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, LAT_W, LAT_H, LAT_C);
    struct ggml_tensor * twice = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, LAT_W, LAT_H, LAT_C);
    llama_scheduler_step(rig.s_ref,    v,    timestep, x3, once,  0.0f, 0);
    llama_scheduler_step(rig.s_second, once, timestep, x3, twice, 0.0f, 0);

    const diff_stats d = compare((const float *) twice->data, (const float *) once->data, LAT_N);

    // The flow-match sigma gap at step 0 of a 1000-step schedule is 1e-3, so
    // the composition x - D*(x - D*v) sits 1.533e-03 relative away from
    // x - D*v (max elementwise 2.201e-03).  That is the WEAKEST case among the
    // thirteen schemes and it still clears MIN_MARGIN=1e-4 by an order of
    // magnitude.
    CHECK(d.rms_rel > 1e-4,
          "the metric cannot see a hand-built double-apply: rms_rel = %.6e", d.rms_rel);
    printf("  hand-built double-apply (flow-match, weakest scheme): rms_rel=%.3e max=%.3e\n",
           d.rms_rel, d.max_abs);

    ggml_free(gctx);
    rig_free(rig);
}

int main() {
    printf("=== llama_video_diffusion_denoise_step scheduler contract ===\n\n");

    printf("Part A -- every scheduler scheme, through the real public entry points:\n");
    // Every member of enum llama_scheduler_type, enumerated by hand rather
    // than by a loop over 0..N so that adding a scheme to the header without
    // adding it here is visible in the diff. None are skipped.
    const enum llama_scheduler_type all[] = {
        LLAMA_SCHEDULER_DDPM,
        LLAMA_SCHEDULER_DDIM,
        LLAMA_SCHEDULER_DPM_SOLVER,
        LLAMA_SCHEDULER_DPM_SOLVER_PP,
        LLAMA_SCHEDULER_EULER,
        LLAMA_SCHEDULER_EULER_A,
        LLAMA_SCHEDULER_LCM,
        LLAMA_SCHEDULER_FLOW_MATCH,
        LLAMA_SCHEDULER_HEUN,
        LLAMA_SCHEDULER_DPM2,
        LLAMA_SCHEDULER_DPM_PP_2M_V2,
        LLAMA_SCHEDULER_DPM_PP_2S_A,
        LLAMA_SCHEDULER_IPNDM,
    };
    const int n_schemes = (int) (sizeof(all) / sizeof(all[0]));
    // IPNDM is the last member of the enum; if a scheme is appended this trips
    // and the table above has to grow with it.
    if (n_schemes != LLAMA_SCHEDULER_IPNDM + 1) {
        checks_failed++;
        printf("FAILED: enum llama_scheduler_type has %d members but this test drives %d\n",
               LLAMA_SCHEDULER_IPNDM + 1, n_schemes);
    } else {
        checks_passed++;
    }
    for (int i = 0; i < n_schemes; i++) test_scheme(all[i]);

    printf("\nPart A -- the CFG arm:\n");
    test_cfg_arm_reaches_the_same_tail();

    printf("\nPart A -- the metric's own bite:\n");
    test_the_metric_rejects_a_hand_built_double_apply();

    printf("\nPart B -- caller-side guard over %s:\n", VIDEO_DIFFUSION_SRC);
    test_no_scheduler_step_outside_the_denoise_tails();

    printf("\n=== %d checks passed, %d failed ===\n", checks_passed, checks_failed);
    if (checks_failed != 0) {
        printf("SCHEDULER CONTRACT TEST FAILED\n");
        return 1;
    }
    printf("SCHEDULER CONTRACT TEST PASSED\n");
    return 0;
}
