// Tests for the Krea-2 LoRA training core (llama-diffusion-train).
//
// Weight-free tests cover the pure helpers (the shift formula, the logit-normal
// timestep sampler, the memory estimate) and the API's refusals.
//
// The model-gated test (LLAMA_KREA2_BASE_GGUF) runs a real 20-step CPU
// training loop on synthetic latents and synthetic FUSED text streams, then
// checks the saved GGUF through the production LoRA loader/merger.
//
//   LLAMA_DIT_FORCE_CPU=1 \
//   LLAMA_KREA2_BASE_GGUF=$HOME/models/krea2-base/krea2-base-q8_0.gguf \
//     ./build/bin/test-diffusion-train
//
// The default geometry is 128 px: a 256 px CPU step measured 105-136 s on this
// box, over the 2-minute-per-step budget for a registered test. Set
// KREA2_TRAIN_TEST_RES=256 for the fuller run (recorded in the Task 3 report:
// loss 5.520178 -> 2.088071 over 20 steps, 20.0 GiB peak RSS, 42 min).

#include "llama-diffusion-train.h"
#include "llama-dit.h"
#include "llama-lora.h"
#include "ggml.h"

#include <dlfcn.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <sys/stat.h>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define TEST_ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAILED: %s\n  %s\n", #cond, msg); \
        return 1; \
    } \
} while(0)

#define TEST_PASS(name) printf("PASSED: %s\n", name)

// ─────────────────────────────────────────────────────────────────────────────
// Weight-free
// ─────────────────────────────────────────────────────────────────────────────

static int test_shift_formula() {
    // mu = 0 is the identity; mu = ln(3) maps t = 0.5 to 0.75.
    TEST_ASSERT(fabsf(llama_dit_train_shift(0.5f, 0.0f) - 0.5f) < 1e-6f, "mu=0 identity");
    TEST_ASSERT(fabsf(llama_dit_train_shift(0.25f, 0.0f) - 0.25f) < 1e-6f, "mu=0 identity (t=0.25)");
    TEST_ASSERT(fabsf(llama_dit_train_shift(0.5f, logf(3.0f)) - 0.75f) < 1e-6f,
                "e^mu/(e^mu+1/t-1)");
    // The shift is monotone in t and pushes mass toward 1 for mu > 0.
    float prev = 0.0f;
    for (int i = 1; i < 20; i++) {
        const float t = (float)i / 20.0f;
        const float s = llama_dit_train_shift(t, 0.58125f);
        TEST_ASSERT(s > prev, "shift is increasing in t");
        TEST_ASSERT(s > t - 1e-6f, "mu>0 never decreases t");
        TEST_ASSERT(s > 0.0f && s < 1.0f, "shift stays in (0,1)");
        prev = s;
    }
    TEST_PASS("test_shift_formula");
    return 0;
}

static int test_sampler_moments() {
    uint64_t s = 7;
    double sum = 0;
    for (int i = 0; i < 20000; i++) {
        const float t = llama_dit_train_sample_t(&s, 0.0f);
        TEST_ASSERT(t > 0.0f && t < 1.0f, "in (0,1)");
        sum += t;
    }
    TEST_ASSERT(fabs(sum / 20000 - 0.5) < 0.02, "logit-normal(0,1) mean 0.5");

    // The same seed reproduces the same stream (determinism is a spec promise).
    uint64_t a = 1234, b = 1234;
    for (int i = 0; i < 64; i++) {
        TEST_ASSERT(llama_dit_train_sample_t(&a, 0.58125f) ==
                    llama_dit_train_sample_t(&b, 0.58125f), "seeded t stream is reproducible");
    }
    TEST_PASS("test_sampler_moments");
    return 0;
}

static int test_estimate_monotone() {
    TEST_ASSERT(llama_dit_train_estimate_bytes(1024, 32, 546) >
                3 * llama_dit_train_estimate_bytes(512, 32, 546), "1024 sq >= 3x 512 sq");
    TEST_ASSERT(llama_dit_train_estimate_bytes(512, 64, 546) >
                llama_dit_train_estimate_bytes(512, 32, 546), "rank raises the estimate");
    TEST_ASSERT(llama_dit_train_estimate_bytes(0, 32, 546) == 0, "bad resolution -> 0");
    TEST_ASSERT(llama_dit_train_estimate_bytes(512, 0, 546) == 0, "bad rank -> 0");

    // Monotone in text_rows too -- this is what makes the request-time gate's
    // text_rows=0 call a genuine LOWER bound on the worker's exact-geometry
    // call (server-diffusion-train.cpp: request time passes 0, the worker
    // passes the real max_text_rows once preprocessing has padded captions).
    TEST_ASSERT(llama_dit_train_estimate_bytes(512, 32, 546) >
                llama_dit_train_estimate_bytes(512, 32, 15), "more text rows raises the estimate");
    TEST_ASSERT(llama_dit_train_estimate_bytes(512, 32, 1) >
                llama_dit_train_estimate_bytes(512, 32, 0), "text_rows=0 is a strict lower bound");

    // ── the aspect-bucket entry point ───────────────────────────────────
    //
    // The square call IS the square bucket, byte for byte: this is what keeps
    // the 2026-09-07 measured anchors (512^2: 19.18 GiB modelled against a
    // 22.20 GiB working set for scope "official") pinned to the same number
    // after bucketing, and what makes "no existing caller changes meaning" a
    // checked claim rather than an intention.
    TEST_ASSERT(llama_dit_train_estimate_bytes_wh(512, 512, 32, 15) ==
                llama_dit_train_estimate_bytes(512, 32, 15),
                "the square entry point is exactly the square bucket");
    TEST_ASSERT(llama_dit_train_estimate_bytes_wh(256, 256, 4, 0) ==
                llama_dit_train_estimate_bytes(256, 4, 0),
                "...at a second geometry too");

    // The 512 bucket set is 1024 image tokens for the square against 1008
    // (448x576, 576x448) and 960 (384x640, 640x384). The appended
    // 384x688/688x384 pair is 1032 tokens, so charging only the square now
    // underestimates the largest bucket.
    TEST_ASSERT(llama_dit_train_estimate_bytes_wh(448, 576, 32, 15) <
                llama_dit_train_estimate_bytes_wh(512, 512, 32, 15),
                "448x576 costs less than the square bucket");
    TEST_ASSERT(llama_dit_train_estimate_bytes_wh(384, 640, 32, 15) <
                llama_dit_train_estimate_bytes_wh(448, 576, 32, 15),
                "384x640 costs less again");
    TEST_ASSERT(llama_dit_train_estimate_bytes_wh(384, 688, 32, 15) >
                llama_dit_train_estimate_bytes_wh(512, 512, 32, 15),
                "the edge-preserving portrait bucket costs more than the square");
    TEST_ASSERT(llama_dit_train_estimate_bytes_wh(384, 688, 32, 15) ==
                llama_dit_train_estimate_bytes_wh(688, 384, 32, 15),
                "the edge-preserving landscape has the same memory cost");
    // Transposes are the same cost: the estimate is a function of the token
    // count, and 448x576 and 576x448 are both 1008 tokens.
    TEST_ASSERT(llama_dit_train_estimate_bytes_wh(576, 448, 32, 15) ==
                llama_dit_train_estimate_bytes_wh(448, 576, 32, 15),
                "a bucket and its transpose cost the same");
    TEST_ASSERT(llama_dit_train_estimate_bytes_wh(0, 512, 32, 15) == 0, "bad width -> 0");
    TEST_ASSERT(llama_dit_train_estimate_bytes_wh(512, 0, 32, 15) == 0, "bad height -> 0");
    TEST_PASS("test_estimate_monotone");
    return 0;
}

// Pins the re-fit quadratic term against Task 8's GPU acceptance run (the
// only measured data point this project has): rank 32, 512^2, 15 real text
// rows (seq = 1024 + 15 = 1039), non-weight working set ~21.97 GiB measured
// on the GPU. See src/llama-diffusion-train.cpp's derivation comment
// above llama_dit_train_estimate_bytes for why this is a from-the-graph
// derivation, not a fit, and why it still disagrees with the measurement by
// ~15%: that gap is real and disclosed, not curve-fit away, because the
// measurement is a single unretained 5-second sample (see
// docs/krea2.md) and the
// derivation accounts for every seq x seq buffer visible in the ggml graph.
static int test_estimate_measured_geometry() {
    const size_t predicted = llama_dit_train_estimate_bytes(512, 32, 15);
    const double predicted_gib = (double)predicted / (1024.0 * 1024.0 * 1024.0);
    const double measured_gib  = 21.97;

    // The re-derivation (28 retained + 2 in-flight transient buffers, up from
    // the previous 28) must raise the estimate over the old formula's 18.21
    // GiB, and must land inside a documented band around the one measured
    // point -- generous enough that this test does not silently start lying
    // about a 15%-low derivation as if it were exact.
    TEST_ASSERT(predicted_gib > 18.21, "re-fit raises the estimate over the old 28-buffer formula");
    TEST_ASSERT(predicted_gib < measured_gib, "still an under-estimate at this geometry (disclosed, not hidden)");
    TEST_ASSERT(predicted_gib > measured_gib * 0.80,
                "within ~20% of the one measured GPU point (28-buffer formula was 17% low; this is closer)");
    TEST_PASS("test_estimate_measured_geometry");
    return 0;
}

static int test_default_params() {
    const llama_dit_train_params p = llama_dit_train_default_params();
    TEST_ASSERT(p.rank == 32, "default rank 32");
    TEST_ASSERT(p.alpha == 32.0f, "default alpha 32");
    TEST_ASSERT(p.scope && strcmp(p.scope, "official") == 0, "default scope official");
    TEST_ASSERT(p.accum >= 1, "default accum >= 1");
    TEST_ASSERT(p.resolution % 16 == 0, "default resolution is a multiple of 16");
    TEST_ASSERT(p.max_grad_norm == 1.0f, "default grad clip 1.0");
    TEST_PASS("test_default_params");
    return 0;
}

// Refusals that need no weights: they all fire before the GGUF is opened.
static int test_init_refusals() {
    llama_dit_train_params p = llama_dit_train_default_params();

    TEST_ASSERT(llama_dit_train_init(nullptr, &p) == nullptr, "NULL path refused");
    TEST_ASSERT(llama_dit_train_init("/nonexistent.gguf", nullptr) == nullptr, "NULL params refused");

    p.scope = "full";
    TEST_ASSERT(llama_dit_train_init("/nonexistent.gguf", &p) == nullptr,
                "scope=full refused (txtfusion gets no gradient in the pre-fused graph)");
    p.scope = "all";
    TEST_ASSERT(llama_dit_train_init("/nonexistent.gguf", &p) == nullptr, "scope=all refused");
    p.scope = "official";

    p.rank = 0;
    TEST_ASSERT(llama_dit_train_init("/nonexistent.gguf", &p) == nullptr, "rank 0 refused");
    p.rank = 4;

    p.accum = 0;
    TEST_ASSERT(llama_dit_train_init("/nonexistent.gguf", &p) == nullptr, "accum 0 refused");
    p.accum = 1;

    p.resolution = 500;
    TEST_ASSERT(llama_dit_train_init("/nonexistent.gguf", &p) == nullptr,
                "resolution not a multiple of 16 refused");
    p.resolution = 256;

    p.text_rows = 0;
    TEST_ASSERT(llama_dit_train_init("/nonexistent.gguf", &p) == nullptr, "text_rows 0 refused");
    p.text_rows = 40;

    p.caption_dropout = 1.5f;
    TEST_ASSERT(llama_dit_train_init("/nonexistent.gguf", &p) == nullptr,
                "caption_dropout out of [0,1] refused");
    p.caption_dropout = 0.0f;

    // Bucket-set refusals. Validated before the 14 GB DiT load, so these cost a
    // message rather than a model load.
    const llama_dit_train_bucket bad_odd[1]  = { {320, 250} }; // 250 % 16 != 0
    const llama_dit_train_bucket bad_zero[1] = { {0, 256} };
    const llama_dit_train_bucket bad_neg[1]  = { {320, -256} };
    const llama_dit_train_bucket ok_one[1]   = { {320, 256} };

    p.buckets = nullptr; p.n_buckets = 2;
    TEST_ASSERT(llama_dit_train_init("/nonexistent.gguf", &p) == nullptr,
                "n_buckets > 0 with a NULL buckets array refused");
    p.buckets = ok_one;  p.n_buckets = -1;
    TEST_ASSERT(llama_dit_train_init("/nonexistent.gguf", &p) == nullptr,
                "negative n_buckets refused");
    p.n_buckets = 1;
    p.buckets = bad_odd;
    TEST_ASSERT(llama_dit_train_init("/nonexistent.gguf", &p) == nullptr,
                "a bucket side that is not a multiple of 16 refused (half a patch)");
    p.buckets = bad_zero;
    TEST_ASSERT(llama_dit_train_init("/nonexistent.gguf", &p) == nullptr,
                "a zero-width bucket refused");
    p.buckets = bad_neg;
    TEST_ASSERT(llama_dit_train_init("/nonexistent.gguf", &p) == nullptr,
                "a negative-height bucket refused");
    p.buckets = nullptr; p.n_buckets = 0;

    TEST_PASS("test_init_refusals");
    return 0;
}

// `test_init_restores_env` lived here. It proved that the RAII guard which used
// to wrap the model load put LLAMA_DIT_FORCE_CPU back on every exit path.
// `llama_dit_train_init` no longer writes that variable at all (it passes
// `llama_dit_params::backend_pref`), so "zero writes" -- asserted below --
// strictly implies "environment unchanged", and the older test is dropped
// rather than kept as a weaker duplicate.

// ─────────────────────────────────────────────────────────────────────────────
// The stronger property: the trainer must not write the environment AT ALL
// ─────────────────────────────────────────────────────────────────────────────
//
// `test_init_restores_env` above only proves the process is left as it was
// found. That is not enough for a server that renders on one thread while
// training on another: a `setenv` racing a `getenv` in another thread is a data
// race regardless of how faithfully it is undone afterwards. The fix is a real
// selector on `llama_dit_params`, so `llama_dit_train_init` has no
// reason to touch the environment on any path.
//
// Proving "never writes" needs to observe the call, not its aftermath, so this
// file interposes `setenv`/`unsetenv`: the executable's definitions win the
// dynamic symbol lookup over libc's for every call made from this binary and
// the llama shared libraries it loads. The interposers forward to the real
// libc entry points, so behaviour is unchanged; they only count, and only while
// armed around the call under test.

// `g_env_write_count` counts every write while armed; `g_env_writes_llama`
// counts only writes to this project's own LLAMA_* namespace. Both matter:
// on the model-less path the trainer must write nothing at all, while on a real
// load the ggml backend registry legitimately writes third-party tuning
// variables of its own (observed: CUDA_SCALE_LAUNCH_QUEUES, KMP_BLOCKTIME), so
// there the claim under test is the narrower "no LLAMA_* write".
static int  g_env_write_count       = 0;
static int  g_env_writes_llama = 0;
static bool g_env_write_armed       = false;

static void env_write_seen(const char * name) {
    g_env_write_count++;
    if (name && strncmp(name, "LLAMA_", 11) == 0) {
        g_env_writes_llama++;
    }
}

extern "C" int setenv(const char * name, const char * value, int overwrite) {
    static int (*real_setenv)(const char *, const char *, int) = nullptr;
    if (!real_setenv) {
        real_setenv = (int (*)(const char *, const char *, int))dlsym(RTLD_NEXT, "setenv");
    }
    if (g_env_write_armed) {
        env_write_seen(name);
        fprintf(stderr, "  observed setenv(%s=%s)\n", name, value);
    }
    return real_setenv(name, value, overwrite);
}

extern "C" int unsetenv(const char * name) {
    static int (*real_unsetenv)(const char *) = nullptr;
    if (!real_unsetenv) {
        real_unsetenv = (int (*)(const char *))dlsym(RTLD_NEXT, "unsetenv");
    }
    if (g_env_write_armed) {
        env_write_seen(name);
        fprintf(stderr, "  observed unsetenv(%s)\n", name);
    }
    return real_unsetenv(name);
}

// Sanity: the interposer is actually in the call path. If the linker ever stops
// preferring these definitions this returns 0 and every "never writes" claim
// below would be vacuously true, so assert it explicitly.
static int test_env_interposer_is_live() {
    g_env_write_count = 0;
    g_env_writes_llama = 0;
    g_env_write_armed = true;
    setenv("TEST_ENV_INTERPOSER_PROBE", "1", 1);
    unsetenv("TEST_ENV_INTERPOSER_PROBE");
    g_env_write_armed = false;
    TEST_ASSERT(g_env_write_count == 2,
                "setenv/unsetenv interposition is not in effect; the never-writes tests would be vacuous");
    TEST_ASSERT(g_env_writes_llama == 0, "the probe name is outside the LLAMA_ namespace");
    TEST_PASS("test_env_interposer_is_live");
    return 0;
}

static int test_init_never_writes_env() {
    llama_dit_train_params p = llama_dit_train_default_params();
    p.rank       = 4;
    p.resolution = 128;
    p.text_rows  = 8;
    p.force_cpu  = true;
    p.grad_type  = LLAMA_DIT_TRAIN_GRAD_BF16;

    // The failure return path (missing model) is the one most likely to have
    // been "fixed" by a restore-on-scope-exit guard rather than by not writing.
    g_env_write_count = 0;
    g_env_writes_llama = 0;
    g_env_write_armed = true;
    llama_dit_train_ctx * c = llama_dit_train_init("/nonexistent-krea2.gguf", &p);
    g_env_write_armed = false;
    TEST_ASSERT(c == nullptr, "init on a missing model must fail");
    TEST_ASSERT(g_env_write_count == 0,
                "llama_dit_train_init must not write the environment (use params.backend_pref)");

    TEST_PASS("test_init_never_writes_env");
    return 0;
}

// The other half of the claim: force_cpu must still PRODUCE a CPU context, and
// it must do so with LLAMA_DIT_FORCE_CPU absent from the environment --
// i.e. through the selector, not the operator knob. Model-gated because there
// is no DiT context to inspect without a checkpoint; a load only, no training.
static int test_force_cpu_selects_cpu_backend() {
    const char * gguf = getenv("LLAMA_KREA2_BASE_GGUF");
    if (!gguf) {
        printf("SKIPPED: test_force_cpu_selects_cpu_backend (set LLAMA_KREA2_BASE_GGUF)\n");
        return 0;
    }

    const char * prev = getenv("LLAMA_DIT_FORCE_CPU");
    const std::string save = prev ? prev : "";
    const bool had = prev != nullptr;
    unsetenv("LLAMA_DIT_FORCE_CPU");

    llama_dit_train_params p = llama_dit_train_default_params();
    p.rank       = 4;
    p.alpha      = 4.0f;
    p.resolution = 128;
    p.text_rows  = 8;
    p.accum      = 1;
    p.force_cpu  = true;

    g_env_write_count = 0;
    g_env_writes_llama = 0;
    g_env_write_armed = true;
    llama_dit_train_ctx * c = llama_dit_train_init(gguf, &p);
    g_env_write_armed = false;

    int rc = 0;
    if (!c) {
        fprintf(stderr, "FAILED: llama_dit_train_init(%s) returned null\n", gguf);
        rc = 1;
    } else {
        const char * bname = llama_dit_train_backend_name(c);
        printf("  backend with force_cpu and LLAMA_DIT_FORCE_CPU unset: %s\n",
               bname ? bname : "(null)");
        if (!bname || strcmp(bname, "CPU") != 0) {
            fprintf(stderr, "FAILED: force_cpu did not select the CPU backend\n");
            rc = 1;
        }
        printf("  environment writes during init: %d total, %d in the LLAMA_ namespace\n",
               g_env_write_count, g_env_writes_llama);
        if (g_env_writes_llama != 0) {
            fprintf(stderr, "FAILED: init wrote %d LLAMA_* variable(s)\n", g_env_writes_llama);
            rc = 1;
        }
        llama_dit_train_free(c);
    }

    if (had) setenv("LLAMA_DIT_FORCE_CPU", save.c_str(), 1);
    else     unsetenv("LLAMA_DIT_FORCE_CPU");

    if (rc == 0) TEST_PASS("test_force_cpu_selects_cpu_backend");
    return rc;
}

// ─────────────────────────────────────────────────────────────────────────────
// Model-gated
// ─────────────────────────────────────────────────────────────────────────────

static uint64_t fnv1a(const void * data, size_t n) {
    const unsigned char * p = (const unsigned char *)data;
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

// Fill with a seeded, reproducible N(0, sigma) stream.
static void fill_normal(std::vector<float> & v, uint64_t seed, float sigma) {
    uint64_t s = seed;
    for (size_t i = 0; i < v.size(); i++) {
        // Reuse the public sampler's stream shape: sigmoid^-1 of the sampler is
        // not exposed, so draw here with the same splitmix64 recurrence.
        s += 0x9E3779B97F4A7C15ULL;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= z >> 31;
        const double u1 = (double)((z >> 11) + 1) * (1.0 / 9007199254740993.0);
        s += 0x9E3779B97F4A7C15ULL;
        uint64_t w = s;
        w = (w ^ (w >> 30)) * 0xBF58476D1CE4E5B9ULL;
        w = (w ^ (w >> 27)) * 0x94D049BB133111EBULL;
        w ^= w >> 31;
        const double u2 = (double)((w >> 11) + 1) * (1.0 / 9007199254740993.0);
        v[i] = (float)(sigma * std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
    }
}

// caption_dropout must always consume exactly one RNG draw per item, even at
// rate 0, so the t/noise stream that follows it does not shift when the rate
// changes. Proof: run the same seed and inputs through two contexts, one with
// caption_dropout == 0.0 (dropout can never fire) and one with an
// astronomically small positive rate (dropout fires with probability ~1e-9
// per item -- not once across the handful of items/steps this test runs).
// If the per-item draw count is the same in both cases (the fix), every t and
// noise draw lines up and the loss trajectories are bit-identical. Before the
// fix, rate == 0.0 skipped the draw entirely, so the two trajectories would
// diverge from the very first item.
static int test_caption_dropout_rng_stability() {
    const char * gguf = getenv("LLAMA_KREA2_BASE_GGUF");
    if (!gguf) {
        printf("SKIPPED: test_caption_dropout_rng_stability (set LLAMA_KREA2_BASE_GGUF)\n");
        return 0;
    }

    const int text_rows = 16;
    const int n_steps   = 3;

    auto run = [&](float caption_dropout, std::vector<float> & losses) -> bool {
        llama_dit_train_params p = llama_dit_train_default_params();
        p.rank            = 4;
        p.alpha           = 4.0f;
        p.scope           = "official";
        p.lr              = 1e-3f;
        p.warmup_steps    = 1;
        p.total_steps     = n_steps;
        p.accum           = 1;
        p.resolution      = 128;
        p.text_rows       = text_rows;
        p.caption_dropout = caption_dropout;
        p.seed            = 4242;
        p.force_cpu       = true;

        llama_dit_train_ctx * c = llama_dit_train_init(gguf, &p);
        if (!c) return false;

        const int lat_elems = llama_dit_train_latent_elems(c);
        const int text_dim  = llama_dit_train_text_dim(c);

        std::vector<float> lat((size_t)lat_elems);
        fill_normal(lat, 111, 1.0f);
        std::vector<float> txt((size_t)text_dim * text_rows);
        fill_normal(txt, 222, 0.5f);
        std::vector<float> empty_txt((size_t)text_dim * 4);
        fill_normal(empty_txt, 333, 0.5f);

        losses.clear();
        for (int s = 0; s < n_steps; s++) {
            const float * lp = lat.data();
            const float * tp = txt.data();
            const int     tr = text_rows;
            float loss = 0.0f;
            const bool ok = llama_dit_train_step(c, &lp, &tp, &tr, 1,
                                                      empty_txt.data(), 4, &loss);
            if (!ok) { llama_dit_train_free(c); return false; }
            losses.push_back(loss);
        }
        llama_dit_train_free(c);
        return true;
    };

    std::vector<float> losses_zero, losses_tiny;
    TEST_ASSERT(run(0.0f, losses_zero), "caption_dropout=0.0 run failed");
    TEST_ASSERT(run(1e-9f, losses_tiny), "caption_dropout=1e-9 run failed");

    TEST_ASSERT(losses_zero.size() == losses_tiny.size(), "same step count");
    for (size_t i = 0; i < losses_zero.size(); i++) {
        printf("  step %zu: dropout=0.0 loss=%.8f dropout=1e-9 loss=%.8f\n",
               i, (double)losses_zero[i], (double)losses_tiny[i]);
        TEST_ASSERT(losses_zero[i] == losses_tiny[i],
                    "loss diverged between caption_dropout=0.0 and an astronomically small "
                    "positive rate -- the per-item RNG draw count must not depend on the rate");
    }

    TEST_PASS("test_caption_dropout_rng_stability");
    return 0;
}

// Two buckets, two items, one step each: both must produce a finite loss, the
// second must NOT reuse the first's geometry, and the run must not be possible
// to fake with a single graph.
//
// THE DECISIVE CHECK is the exact-equality one. A REFERENCE context whose ONLY
// bucket is 96x160 takes one step on a latent; the two-bucket context then
// takes its FIRST step on ITS 96x160 bucket, with the same seed, the same LoRA
// init, the same rng position and the same mu. If bucket 1 really is its own
// 96x160 graph the two losses are bit-identical; if it were the square graph,
// or the square graph's allocation, or a mu computed once per run, they are
// not. "Finite loss" alone cannot reject any of those -- every one of them
// returns a perfectly plausible float.
// Whether a file exists at all. A refused save must leave NO file, so this has
// to distinguish "absent" from "present but empty".
static bool file_exists(const char * path) {
    struct stat st;
    return stat(path, &st) == 0;
}

// The file's CONTENTS, so "unchanged" can be asserted on the bytes. Size alone
// would pass a same-size corruption, which is the failure mode that matters
// here: a re-save of poisoned weights writes an adapter of identical length.
// Empty means unreadable.
static std::vector<unsigned char> file_bytes(const char * path) {
    std::vector<unsigned char> out;
    FILE * f = fopen(path, "rb");
    if (!f) {
        return out;
    }
    unsigned char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) {
        out.insert(out.end(), buf, buf + n);
    }
    fclose(f);
    return out;
}

// GRADIENT TELEMETRY: the value the step used, and no value from a failed one.
//
// The trainer computed a global gradient norm every step and threw it away; the
// step event carried only loss and lr. The Krea-2 dither (issue #34) is
// invisible to the loss -- a run can be unrecoverable while its loss sits at
// the run minimum -- so the discarded signals are published as telemetry.
//
// Three things have to hold, and the third is the one that bites.
//   1. after a successful step the norm is finite and positive, and the clip
//      coefficient is exactly clamp(max_norm / clamp(norm,1e-6,1e10), 0, 1)
//   2. clipping disabled (max_grad_norm 0) gives coefficient exactly 1, and
//      never increments the clipped-step count
//   3. A FAILED STEP PUBLISHES NOTHING NEW. The values must still read as the
//      last SUCCESSFUL step's, because a caller that emitted them on failure
//      would be republishing a stale number as though it were fresh -- the same
//      hole the loss had before the compute-status fix.
//
// Runs over gradient accumulation (accum 2) and across a bucket switch, since
// both change which graph the norm comes from.
static int test_krea2_grad_telemetry() {
    const char * gguf = getenv("LLAMA_KREA2_BASE_GGUF");
    if (!gguf) {
        return 0;
    }

    const int text_rows = 24;
    const llama_dit_train_bucket both[2] = { {128, 128}, {96, 160} };
    const int sq_elems   = 16 * 16 * 16;
    const int tall_elems = 16 * 12 * 20;

    auto params = [&](float clip) {
        llama_dit_train_params p = llama_dit_train_default_params();
        p.rank            = 4;
        p.alpha           = 4.0f;
        p.scope           = "official";
        p.lr              = 1e-3f;
        p.warmup_steps    = 0;
        p.total_steps     = 4;
        p.accum           = 2;              // accumulation, not a single item
        p.resolution      = 128;
        p.buckets         = both;
        p.n_buckets       = 2;
        p.text_rows       = text_rows;
        p.caption_dropout = 0.0f;
        p.seed            = 4242;
        p.max_grad_norm   = clip;
        p.force_cpu       = true;
        return p;
    };

    int rc = 0;

    // ── clipping ACTIVE ──────────────────────────────────────────────────
    {
        llama_dit_train_params p = params(1.0f);
        llama_dit_train_ctx * c = llama_dit_train_init(gguf, &p);
        TEST_ASSERT(c != nullptr, "the telemetry context failed to init");

        TEST_ASSERT(llama_dit_train_last_grad_norm(c) < 0.0f,
                    "grad norm must read -1 before the first step");
        TEST_ASSERT(llama_dit_train_last_clip_coef(c) < 0.0f,
                    "clip coef must read -1 before the first step");
        TEST_ASSERT(llama_dit_train_clipped_steps(c) == 0,
                    "no step has been clipped before the first step");

        const int text_dim = llama_dit_train_text_dim(c);
        std::vector<float> txt((size_t) text_dim * text_rows);
        fill_normal(txt, 33, 0.5f);
        std::vector<float> sq((size_t) sq_elems), tall((size_t) tall_elems);
        fill_normal(sq, 11, 1.0f);
        fill_normal(tall, 22, 1.0f);

        const float * tp[2] = { txt.data(), txt.data() };
        const int     tr[2] = { text_rows, text_rows };

        // bucket 0, then bucket 1: the norm comes from a different graph each
        // time, and a cached value that ignored the switch would show it.
        const float * sqp[2]   = { sq.data(),   sq.data()   };
        const float * tallp[2] = { tall.data(), tall.data() };

        float loss = 0.0f;
        TEST_ASSERT(llama_dit_train_step_bucket(c, 0, sqp, tp, tr, 2, nullptr, 0, &loss),
                    "the bucket-0 accumulation step failed");
        const float gn0 = llama_dit_train_last_grad_norm(c);
        const float cc0 = llama_dit_train_last_clip_coef(c);
        TEST_ASSERT(std::isfinite(gn0) && gn0 > 0.0f, "grad norm must be finite and positive");
        {
            const float denom  = std::min(std::max(gn0, 1e-6f), 1e10f);
            const float expect = std::min(std::max(1.0f / denom, 0.0f), 1.0f);
            TEST_ASSERT(fabsf(cc0 - expect) <= 1e-6f * std::max(1.0f, expect),
                        "clip coef must equal clamp(max_norm/clamp(norm,1e-6,1e10),0,1)");
        }
        TEST_ASSERT(llama_dit_train_clipped_steps(c) == (cc0 < 1.0f ? 1 : 0),
                    "the clipped-step count must agree with this step's coefficient");

        TEST_ASSERT(llama_dit_train_step_bucket(c, 1, tallp, tp, tr, 2, nullptr, 0, &loss),
                    "the bucket-1 accumulation step failed");
        const float gn1 = llama_dit_train_last_grad_norm(c);
        TEST_ASSERT(std::isfinite(gn1) && gn1 > 0.0f,
                    "grad norm must survive a bucket switch");
        printf("  telemetry: bucket0 gn=%.6f coef=%.6f, bucket1 gn=%.6f coef=%.6f, clipped=%d/2\n",
               (double) gn0, (double) cc0, (double) gn1,
               (double) llama_dit_train_last_clip_coef(c),
               llama_dit_train_clipped_steps(c));

        // ── A FAILED STEP PUBLISHES NOTHING NEW ──────────────────────────
        const float gn_before   = llama_dit_train_last_grad_norm(c);
        const float cc_before   = llama_dit_train_last_clip_coef(c);
        const int   clip_before = llama_dit_train_clipped_steps(c);
        {
            std::vector<float> bad = tall;
            bad[0] = std::numeric_limits<float>::quiet_NaN();
            const float * badp[2] = { bad.data(), bad.data() };
            float bl = 0.0f;
            TEST_ASSERT(!llama_dit_train_step_bucket(c, 1, badp, tp, tr, 2, nullptr, 0, &bl),
                        "a NaN latent must fail the step");
        }
        TEST_ASSERT(llama_dit_train_last_grad_norm(c) == gn_before,
                    "a failed step must not change the published grad norm");
        TEST_ASSERT(llama_dit_train_last_clip_coef(c) == cc_before,
                    "a failed step must not change the published clip coef");
        TEST_ASSERT(llama_dit_train_clipped_steps(c) == clip_before,
                    "a failed step must not increment the clipped-step count");

        llama_dit_train_free(c);
    }

    // ── clipping DISABLED ────────────────────────────────────────────────
    //
    // Without this the coefficient assertions above are satisfiable by a
    // constant 1, since a small graph may never exceed the threshold.
    {
        llama_dit_train_params p = params(0.0f);
        llama_dit_train_ctx * c = llama_dit_train_init(gguf, &p);
        TEST_ASSERT(c != nullptr, "the no-clip telemetry context failed to init");

        const int text_dim = llama_dit_train_text_dim(c);
        std::vector<float> txt((size_t) text_dim * text_rows);
        fill_normal(txt, 33, 0.5f);
        std::vector<float> sq((size_t) sq_elems);
        fill_normal(sq, 11, 1.0f);
        const float * tp[2]  = { txt.data(), txt.data() };
        const int     tr[2]  = { text_rows, text_rows };
        const float * sqp[2] = { sq.data(), sq.data() };

        float loss = 0.0f;
        TEST_ASSERT(llama_dit_train_step_bucket(c, 0, sqp, tp, tr, 2, nullptr, 0, &loss),
                    "the no-clip step failed");
        TEST_ASSERT(llama_dit_train_last_clip_coef(c) == 1.0f,
                    "clipping disabled must report coefficient exactly 1");
        TEST_ASSERT(llama_dit_train_clipped_steps(c) == 0,
                    "clipping disabled must never count a clipped step");
        TEST_ASSERT(std::isfinite(llama_dit_train_last_grad_norm(c)),
                    "the norm is still reported when clipping is off");
        llama_dit_train_free(c);
    }

    // ── clipping that ACTUALLY BITES ─────────────────────────────────────
    //
    // REQUIRED, and without it the whole test is vacuous. The measured norms
    // above are around 0.38 and 0.64, well under the default max_grad_norm of
    // 1.0, so the coefficient comes out 1.0 and every assertion on the formula
    // is equally satisfied by an implementation that returns a constant 1. A
    // threshold of 0.1 forces a real clip, so the coefficient is checked
    // against a value it can only produce by computing the formula.
    {
        llama_dit_train_params p = params(0.1f);
        llama_dit_train_ctx * c = llama_dit_train_init(gguf, &p);
        TEST_ASSERT(c != nullptr, "the hard-clip telemetry context failed to init");

        const int text_dim = llama_dit_train_text_dim(c);
        std::vector<float> txt((size_t) text_dim * text_rows);
        fill_normal(txt, 33, 0.5f);
        std::vector<float> sq((size_t) sq_elems);
        fill_normal(sq, 11, 1.0f);
        const float * tp[2]  = { txt.data(), txt.data() };
        const int     tr[2]  = { text_rows, text_rows };
        const float * sqp[2] = { sq.data(), sq.data() };

        float loss = 0.0f;
        TEST_ASSERT(llama_dit_train_step_bucket(c, 0, sqp, tp, tr, 2, nullptr, 0, &loss),
                    "the hard-clip step failed");
        const float gn = llama_dit_train_last_grad_norm(c);
        const float cc = llama_dit_train_last_clip_coef(c);
        TEST_ASSERT(gn > 0.1f,
                    "this test needs a norm above the threshold to be meaningful");
        TEST_ASSERT(cc < 1.0f, "a norm above max_grad_norm must clip");
        {
            const float denom  = std::min(std::max(gn, 1e-6f), 1e10f);
            const float expect = std::min(std::max(0.1f / denom, 0.0f), 1.0f);
            TEST_ASSERT(fabsf(cc - expect) <= 1e-6f * std::max(1.0f, expect),
                        "the clipped coefficient must equal the formula, not a constant");
        }
        TEST_ASSERT(llama_dit_train_clipped_steps(c) == 1,
                    "a clipped step must be counted");
        printf("  telemetry: hard clip gn=%.6f coef=%.6f clipped=%d\n",
               (double) gn, (double) cc, llama_dit_train_clipped_steps(c));
        llama_dit_train_free(c);
    }

    return rc;
}

// A FAILED STEP MUST NOT LEAVE A SAVEABLE CONTEXT.
//
// The trainer used to treat "the step returned false" as a reason to save what
// it had: the server's failure branch wrote an adapter when at least one step
// had completed, under a comment claiming a step failure "still leaves a usable
// adapter". It does not. A failure inside the accumulation window abandons that
// window, the state may be partially accumulated or partially updated, and
// there is no rollback -- so the tensors are not a checkpoint of anything.
//
// This drives the NON-FINITE path, which needs no fault injection: one NaN in a
// latent poisons the backward.
//
// WHICH GUARD ACTUALLY FIRES IS NOT THE LOSS ONE. Measured: the step reports
// "non-finite gradient norm nan at step 1" and the loss check at the top of the
// item loop never trips. So a version of this fix that poisoned only on a
// non-finite LOSS would let this exact case through and still save the
// adapter. That is why every in-window failure is terminal rather than just
// the two obvious ones.
//
// It asserts the four things that matter.
//   1. the poisoned step is refused
//   2. a save to a NEW path refuses and leaves NO file
//   3. a later step on PERFECTLY VALID data is refused too (the poison is
//      sticky; without that the caller just retries into the same state)
//   4. the checkpoint saved BEFORE the failure is untouched, compared on its
//      CONTENTS (a re-save of poisoned weights is the same length)
//
// NAMED GAP: this covers the non-finite path and the common save guard. It does
// NOT cover backend-abort integration (tests/test-opt.cpp's
// test_compute_failure_is_not_a_step does, at the ggml layer) and nothing here
// reaches the server's FAILED-beats-CANCELLED ordering.
static int test_krea2_failed_step_refuses_to_save() {
    const char * gguf = getenv("LLAMA_KREA2_BASE_GGUF");
    if (!gguf) {
        return 0;
    }

    const int      text_rows = 24;
    const int      elems     = 16 * 16 * 16;   // one 128x128 bucket
    const std::string good_path = "/tmp/llama-poison-good.gguf";
    const std::string after_path = "/tmp/llama-poison-after.gguf";
    std::remove(good_path.c_str());
    std::remove(after_path.c_str());

    llama_dit_train_params p = llama_dit_train_default_params();
    p.rank            = 4;
    p.alpha           = 4.0f;
    p.scope           = "official";
    p.lr              = 1e-3f;
    p.warmup_steps    = 0;
    p.total_steps     = 4;
    p.accum           = 1;
    p.resolution      = 128;
    p.text_rows       = text_rows;
    p.caption_dropout = 0.0f;
    p.seed            = 4242;
    p.force_cpu       = true;

    llama_dit_train_ctx * c = llama_dit_train_init(gguf, &p);
    TEST_ASSERT(c != nullptr, "the poison-test context failed to init");

    const int text_dim = llama_dit_train_text_dim(c);
    std::vector<float> txt((size_t) text_dim * text_rows);
    fill_normal(txt, 33, 0.5f);
    std::vector<float> lat((size_t) elems);
    fill_normal(lat, 22, 1.0f);

    const float * tp = txt.data();
    const int     tr = text_rows;

    // ── 1. a good step, and a checkpoint from it ─────────────────────────
    float loss = 0.0f;
    {
        const float * lp = lat.data();
        TEST_ASSERT(llama_dit_train_step(c, &lp, &tp, &tr, 1, nullptr, 0, &loss),
                    "the healthy step failed");
        TEST_ASSERT(std::isfinite(loss), "the healthy loss is finite");
    }
    TEST_ASSERT(llama_dit_train_save(c, good_path.c_str(), "poison-good", nullptr),
                "the pre-failure save failed");
    const std::vector<unsigned char> good_before = file_bytes(good_path.c_str());
    TEST_ASSERT(!good_before.empty(), "the pre-failure checkpoint is missing or empty");

    // ── 2. one NaN in the latent ─────────────────────────────────────────
    std::vector<float> bad = lat;
    bad[0] = std::numeric_limits<float>::quiet_NaN();
    {
        const float * lp = bad.data();
        float bad_loss = 0.0f;
        TEST_ASSERT(!llama_dit_train_step(c, &lp, &tp, &tr, 1, nullptr, 0, &bad_loss),
                    "a NaN latent must fail the step");
    }

    // ── 3. the save must REFUSE, and write nothing ───────────────────────
    TEST_ASSERT(!llama_dit_train_save(c, after_path.c_str(), "poison-after", nullptr),
                "llama_dit_train_save must refuse after a failed step");
    TEST_ASSERT(!file_exists(after_path.c_str()),
                "the refused save must not leave a file behind");

    // ── 4. STICKY: valid data does not un-poison the context ─────────────
    {
        const float * lp = lat.data();
        float again = 0.0f;
        TEST_ASSERT(!llama_dit_train_step(c, &lp, &tp, &tr, 1, nullptr, 0, &again),
                    "a poisoned context must refuse a step even on valid data");
    }

    // ── 5. the earlier checkpoint is untouched ───────────────────────────
    // THE BYTES, not the size: a re-save of poisoned weights produces an
    // adapter of identical length, so a size check could not tell them apart.
    TEST_ASSERT(file_bytes(good_path.c_str()) == good_before,
                "the checkpoint written before the failure must be byte-identical");

    llama_dit_train_free(c);
    std::remove(good_path.c_str());
    std::remove(after_path.c_str());
    printf("  poisoned context: step refused, save refused, no file, prior checkpoint intact\n");
    return 0;
}

// The bucket-switch test, run against ONE backend. Every switch in it changes
// the sequence length (60 -> 64 -> 60 image tokens), which is the thing a
// per-bucket graph has to get right.
//
// It is parameterised over `force_cpu` because for a long time this file ran
// every weight-bearing test with force_cpu = true, so a backend-specific
// failure in the switch could not be seen here at all: CUDA's OUT_PROD asserts
// ne01 == ne11 and the CPU kernel does not, so a stale sequence length aborts
// on one backend and is silently computed on the other.
static int test_krea2_train_two_buckets_on(bool force_cpu) {
    const char * gguf = getenv("LLAMA_KREA2_BASE_GGUF");
    if (!gguf) {
        return 0;
    }
    const char * where = force_cpu ? "CPU" : "GPU";

    const int text_rows = 24;
    const uint32_t seed = 4242;
    // The res-128 bucket set's square entry and its tallest entry.
    const llama_dit_train_bucket tall_only[1] = { {96, 160} };
    const llama_dit_train_bucket both[2]      = { {128, 128}, {96, 160} };

    auto base_params = [&](const llama_dit_train_bucket * bk, int n) {
        llama_dit_train_params p = llama_dit_train_default_params();
        p.rank            = 4;
        p.alpha           = 4.0f;
        p.scope           = "official";
        p.lr              = 1e-3f;
        p.warmup_steps    = 1;
        p.total_steps     = 4;
        p.accum           = 1;
        p.resolution      = 128;
        p.buckets         = bk;
        p.n_buckets       = n;
        p.text_rows       = text_rows;
        p.caption_dropout = 0.0f;
        p.seed            = seed;
        p.force_cpu       = force_cpu;
        return p;
    };

    // 16 * (160/8) * (96/8) and 16 * (128/8) * (128/8).
    const int tall_elems = 16 * 12 * 20;
    const int sq_elems   = 16 * 16 * 16;

    std::vector<float> lat_tall((size_t)tall_elems), lat_sq((size_t)sq_elems);
    fill_normal(lat_tall, 22, 1.0f);
    fill_normal(lat_sq,   11, 1.0f);

    // ── the reference: ONE bucket, and it is the tall one ────────────────
    float ref_loss = 0.0f;
    int   ref_text_dim = 0;
    float ref_mu = 0.0f;
    {
        llama_dit_train_params p = base_params(tall_only, 1);
        llama_dit_train_ctx * r = llama_dit_train_init(gguf, &p);
        TEST_ASSERT(r != nullptr, "the single-bucket reference context failed to init");
        // A build with no GPU backend answers force_cpu = false with the CPU
        // anyway. Reporting that as a passing GPU pass would be a lie, so skip.
        if (!force_cpu) {
            const char * bk = llama_dit_train_backend_name(r);
            if (!bk || strcmp(bk, "CPU") == 0) {
                printf("SKIPPED: test_krea2_train_two_buckets [GPU] (no GPU backend in this build)\n");
                llama_dit_train_free(r);
                return 0;
            }
            printf("  GPU pass on backend %s\n", bk);
        }
        TEST_ASSERT(llama_dit_train_bucket_count(r) == 1, "the reference holds one bucket");
        TEST_ASSERT(llama_dit_train_latent_elems(r) == tall_elems,
                    "the reference's only bucket is 96x160");
        ref_text_dim = llama_dit_train_text_dim(r);
        ref_mu       = llama_dit_train_bucket_mu(r, 0);

        std::vector<float> txt((size_t)ref_text_dim * text_rows);
        fill_normal(txt, 33, 0.5f);
        const float * lp = lat_tall.data();
        const float * tp = txt.data();
        const int     tr = text_rows;
        TEST_ASSERT(llama_dit_train_step(r, &lp, &tp, &tr, 1, nullptr, 0, &ref_loss),
                    "the reference step failed");
        TEST_ASSERT(std::isfinite(ref_loss), "the reference loss is finite");
        llama_dit_train_free(r);
    }
    printf("  [%s] reference (96x160 only): loss=%.8f mu=%.6f\n", where, (double)ref_loss, (double)ref_mu);

    // ── the two-bucket context ───────────────────────────────────────────
    llama_dit_train_params p = base_params(both, 2);
    llama_dit_train_ctx * c = llama_dit_train_init(gguf, &p);
    TEST_ASSERT(c != nullptr, "llama_dit_train_init failed with a two-bucket set");

    TEST_ASSERT(llama_dit_train_bucket_count(c) == 2, "the context holds two buckets");

    const int e0 = llama_dit_train_latent_elems_bucket(c, 0);
    const int e1 = llama_dit_train_latent_elems_bucket(c, 1);
    printf("  bucket 0 = 128x128 -> %d floats, bucket 1 = 96x160 -> %d floats\n", e0, e1);
    TEST_ASSERT(e0 == sq_elems,   "bucket 0 latent is 16 x 16 x 16 floats");
    TEST_ASSERT(e1 == tall_elems, "bucket 1 latent is 16 x 12 x 20 floats");
    TEST_ASSERT(llama_dit_train_latent_elems(c) == e0,
                "llama_dit_train_latent_elems() is bucket 0");
    TEST_ASSERT(llama_dit_train_latent_elems_bucket(c, 2) == 0 &&
                llama_dit_train_latent_elems_bucket(c, -1) == 0,
                "an out-of-range bucket must not answer with bucket 0's count");

    int bw = 0, bh = 0;
    TEST_ASSERT(llama_dit_train_bucket_size(c, 1, &bw, &bh) && bw == 96 && bh == 160,
                "bucket 1 reports its own pixel size");
    TEST_ASSERT(!llama_dit_train_bucket_size(c, 2, &bw, &bh),
                "an out-of-range bucket size is refused");

    // mu = krea2_calculate_shift(grid_w * grid_h) and the two token counts
    // differ (64 vs 60), so a mu computed ONCE per run rather than per bucket
    // shows up here as two equal values.
    const float mu0 = llama_dit_train_bucket_mu(c, 0);
    const float mu1 = llama_dit_train_bucket_mu(c, 1);
    printf("  mu[0]=%.6f mu[1]=%.6f\n", (double)mu0, (double)mu1);
    TEST_ASSERT(std::isfinite(mu0) && std::isfinite(mu1), "both mu are finite");
    TEST_ASSERT(mu0 != mu1, "mu is per-bucket, not computed once per run");
    TEST_ASSERT(mu1 == ref_mu, "bucket 1's mu matches the same geometry trained alone");

    const int text_dim = llama_dit_train_text_dim(c);
    TEST_ASSERT(text_dim == ref_text_dim, "text_dim does not depend on the bucket set");

    std::vector<float> txt((size_t)text_dim * text_rows);
    fill_normal(txt, 33, 0.5f);          // the same stream the reference used

    const float * l0p = lat_sq.data();
    const float * l1p = lat_tall.data();
    const float * tp  = txt.data();
    const int     tr  = text_rows;

    // FIRST step, bucket 1 -- the same rng position, weights and mu the
    // reference had, so the loss must be bit-identical.
    float loss1 = 0.0f;
    TEST_ASSERT(llama_dit_train_step_bucket(c, 1, &l1p, &tp, &tr, 1, nullptr, 0, &loss1),
                "the first step on the 96x160 bucket failed");
    printf("  two-bucket first step on bucket 1: loss=%.8f (reference %.8f)\n",
           (double)loss1, (double)ref_loss);
    TEST_ASSERT(loss1 == ref_loss,
                "bucket 1 of a two-bucket context must compute exactly what the same "
                "geometry computes as the only bucket -- a different loss means the "
                "graph, the allocation or mu came from the other bucket");

    // Now the square bucket, then BACK to the tall one. The switch back is the
    // case where the shared scheduler is holding the other bucket's splits.
    float loss0 = 0.0f, loss_back = 0.0f;
    TEST_ASSERT(llama_dit_train_step_bucket(c, 0, &l0p, &tp, &tr, 1, nullptr, 0, &loss0),
                "step on the square bucket failed");
    TEST_ASSERT(llama_dit_train_step_bucket(c, 1, &l1p, &tp, &tr, 1, nullptr, 0, &loss_back),
                "returning to the 96x160 bucket failed");
    printf("  loss[bucket 0]=%.8f loss[back to bucket 1]=%.8f\n",
           (double)loss0, (double)loss_back);
    TEST_ASSERT(std::isfinite(loss0) && std::isfinite(loss_back), "both losses are finite");
    TEST_ASSERT(llama_dit_train_step_count(c) == 3, "all three steps counted");

    // The legacy entry point is bucket 0 and still works.
    float loss3 = 0.0f;
    TEST_ASSERT(llama_dit_train_step(c, &l0p, &tp, &tr, 1, nullptr, 0, &loss3),
                "the bucket-less entry point failed");
    TEST_ASSERT(std::isfinite(loss3), "the bucket-less step's loss is finite");

    // Out-of-range buckets are refused, not clamped to 0.
    TEST_ASSERT(!llama_dit_train_step_bucket(c, 2, &l0p, &tp, &tr, 1, nullptr, 0, &loss0),
                "bucket 2 does not exist and must be refused");
    TEST_ASSERT(!llama_dit_train_step_bucket(c, -1, &l0p, &tp, &tr, 1, nullptr, 0, &loss0),
                "a negative bucket must be refused");

    llama_dit_train_free(c);
    printf("PASSED: test_krea2_train_two_buckets [%s]\n", where);
    return 0;
}

// Both backends, always. The CPU pass alone cannot reject a wrong sequence
// length on the switch.
static int test_krea2_train_two_buckets() {
    if (!getenv("LLAMA_KREA2_BASE_GGUF")) {
        printf("SKIPPED: test_krea2_train_two_buckets (set LLAMA_KREA2_BASE_GGUF)\n");
        return 0;
    }
    int failed = 0;
    failed += test_krea2_train_two_buckets_on(true);
    failed += test_krea2_train_two_buckets_on(false);
    return failed;
}

static int test_krea2_train_loop() {
    const char * gguf = getenv("LLAMA_KREA2_BASE_GGUF");
    if (!gguf) {
        printf("SKIPPED: test_krea2_train_loop (set LLAMA_KREA2_BASE_GGUF)\n");
        return 0;
    }

    const int res = getenv("KREA2_TRAIN_TEST_RES") ? atoi(getenv("KREA2_TRAIN_TEST_RES")) : 128;
    const int n_steps = getenv("KREA2_TRAIN_TEST_STEPS") ? atoi(getenv("KREA2_TRAIN_TEST_STEPS")) : 20;
    const int text_rows = 40;

    llama_dit_train_params p = llama_dit_train_default_params();
    p.rank            = 4;
    p.alpha           = 4.0f;
    p.scope           = "official";
    p.lr              = 1e-3f;
    p.warmup_steps    = 2;
    p.total_steps     = n_steps;
    p.accum           = 1;
    p.resolution      = res;
    p.text_rows       = text_rows;
    p.caption_dropout = 0.0f;      // deterministic item->caption mapping
    p.seed            = 1234;
    p.force_cpu       = true;

    llama_dit_train_ctx * c = llama_dit_train_init(gguf, &p);
    TEST_ASSERT(c != nullptr, "llama_dit_train_init failed");

    const int n_pairs = llama_dit_train_pair_count(c);
    const int text_dim = llama_dit_train_text_dim(c);
    const int lat_elems = llama_dit_train_latent_elems(c);
    printf("  pairs=%d text_dim=%d latent_elems=%d attention=%s\n",
           n_pairs, text_dim, lat_elems,
           llama_dit_train_flash_attn(c) ? "flash" : "manual soft-max");
    TEST_ASSERT(n_pairs == 226, "official scope has 226 pairs on the shipped 28-block checkpoint");
    TEST_ASSERT(text_dim > 0 && lat_elems > 0, "geometry accessors are populated");

    // 4 synthetic latents, 2 synthetic FUSED text streams.
    std::vector<std::vector<float>> lat(4);
    for (int i = 0; i < 4; i++) {
        lat[i].resize((size_t)lat_elems);
        fill_normal(lat[i], 100 + i, 1.0f);
    }
    std::vector<std::vector<float>> txt(2);
    for (int i = 0; i < 2; i++) {
        txt[i].resize((size_t)text_dim * text_rows);
        fill_normal(txt[i], 900 + i, 0.5f);
    }
    std::vector<float> empty_txt((size_t)text_dim * 8);
    fill_normal(empty_txt, 777, 0.5f);

    std::vector<float> losses;
    for (int s = 0; s < n_steps; s++) {
        const float * lp = lat[s % 4].data();
        const float * tp = txt[s % 2].data();
        const int     tr = text_rows;
        float loss = 0.0f;
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = llama_dit_train_step(c, &lp, &tp, &tr, 1,
                                                  empty_txt.data(), 8, &loss);
        const double dt = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();
        TEST_ASSERT(ok, "llama_dit_train_step failed");
        TEST_ASSERT(std::isfinite(loss), "loss is finite");
        losses.push_back(loss);
        printf("  step %2d loss=%.6f lr=%.3e (%.1f s)\n", s, (double)loss,
               (double)llama_dit_train_last_lr(c), dt);
        fflush(stdout);
    }
    TEST_ASSERT(llama_dit_train_step_count(c) == n_steps, "step count advanced");

    // The optimizer must actually be moving the adapter downhill. The per-step
    // loss is noisy (a fresh t and a fresh noise draw every step), so compare
    // the last step against the first AND the last quarter's mean against the
    // first quarter's.
    const int q = n_steps / 4 > 0 ? n_steps / 4 : 1;
    double first_q = 0, last_q = 0;
    for (int i = 0; i < q; i++)            first_q += losses[i];
    for (int i = n_steps - q; i < n_steps; i++) last_q += losses[i];
    first_q /= q; last_q /= q;
    printf("  loss[0]=%.6f loss[%d]=%.6f | first-quarter mean=%.6f last-quarter mean=%.6f\n",
           (double)losses.front(), n_steps - 1, (double)losses.back(), first_q, last_q);
    TEST_ASSERT(losses.back() < losses.front(), "loss[last] < loss[0]");
    TEST_ASSERT(last_q < first_q, "last-quarter mean loss < first-quarter mean loss");

    // ── save + round trip ───────────────────────────────────────────────────
    const std::string out = "/tmp/krea2-train-test.gguf";
    const char * kv[] = {"lora.test", "task3", nullptr};
    TEST_ASSERT(llama_dit_train_save(c, out.c_str(), "task3", kv),
                "llama_dit_train_save failed");
    llama_dit_train_free(c);

    llama_lora_ctx * lc = llama_lora_load(out.c_str());
    TEST_ASSERT(lc != nullptr, "llama_lora_load failed on the saved checkpoint");
    TEST_ASSERT(llama_lora_get_num_pairs(lc) == n_pairs, "saved pair count matches");
    TEST_ASSERT(llama_lora_get_rank(lc) == p.rank, "saved rank matches");

    // ── scale 0 is byte-identical ───────────────────────────────────────────
    llama_dit_params dp = llama_dit_default_params(LLAMA_DIT_KREA2);
    llama_dit_ctx * dit = llama_dit_load_with_params(gguf, dp);
    TEST_ASSERT(dit != nullptr, "failed to reload the base DiT for the merge check");

    const int nt = llama_dit_get_num_tensors(dit);
    std::vector<const char *> names((size_t)nt);
    std::vector<ggml_tensor *> tensors((size_t)nt);
    llama_dit_get_all_tensors(dit, names.data(), tensors.data());

    // Checksums only -- holding a full copy of a 14 GB model would dominate the
    // process RSS this test is also used to report.
    std::vector<uint64_t> before((size_t)nt);
    std::vector<uint8_t> scratch;
    for (int i = 0; i < nt; i++) {
        scratch.resize(ggml_nbytes(tensors[i]));
        ggml_backend_tensor_get(tensors[i], scratch.data(), 0, scratch.size());
        before[i] = fnv1a(scratch.data(), scratch.size());
    }

    const int applied = llama_lora_apply(lc, names.data(), tensors.data(), nt, 0.0f);
    printf("  applied %d / %d pairs at scale 0.0\n", applied, n_pairs);
    TEST_ASSERT(applied == n_pairs, "every saved pair matched a base tensor name");

    int changed = 0;
    for (int i = 0; i < nt; i++) {
        scratch.resize(ggml_nbytes(tensors[i]));
        ggml_backend_tensor_get(tensors[i], scratch.data(), 0, scratch.size());
        if (fnv1a(scratch.data(), scratch.size()) != before[i]) changed++;
    }
    printf("  scale 0.0: %d / %d model tensors changed bitwise\n", changed, nt);
    TEST_ASSERT(changed == 0, "a zero-scale merge is byte-identical");

    llama_dit_free(dit);
    llama_lora_free(lc);
    remove(out.c_str());

    TEST_PASS("test_krea2_train_loop");
    return 0;
}

int main() {
    printf("=== llama-diffusion-train tests ===\n");
    int failed = 0;
    failed += test_shift_formula();
    failed += test_sampler_moments();
    failed += test_estimate_monotone();
    failed += test_estimate_measured_geometry();
    failed += test_default_params();
    failed += test_init_refusals();
    failed += test_env_interposer_is_live();
    failed += test_init_never_writes_env();
    failed += test_force_cpu_selects_cpu_backend();
    failed += test_caption_dropout_rng_stability();
    failed += test_krea2_train_loop();
    failed += test_krea2_train_two_buckets();
    failed += test_krea2_failed_step_refuses_to_save();
    failed += test_krea2_grad_telemetry();
    if (failed) {
        printf("\n%d test(s) FAILED\n", failed);
        return 1;
    }
    printf("\nAll tests passed\n");
    return 0;
}
