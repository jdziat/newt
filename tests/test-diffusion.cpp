// Test program for llama-diffusion module
// Tests the image diffusion pipeline that integrates VAE, Text Encoders, U-Net, and Schedulers

#include "llama-diffusion.h"
#include "llama-scheduler.h"
#include "llama-dit.h"
#include "../src/llama-diffusion-internal.h"
#include "llama-media.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#define TEST_ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAILED: %s\n  %s\n", #cond, msg); \
        return 1; \
    } \
} while(0)

#define TEST_PASS(name) printf("PASSED: %s\n", name)

// Test default parameters
static int test_default_params() {
    // Test SD 1.5 defaults
    struct llama_diffusion_params params_sd15 = llama_diffusion_default_params(LLAMA_DIFFUSION_SD15);
    TEST_ASSERT(params_sd15.type == LLAMA_DIFFUSION_SD15, "SD15 type mismatch");
    TEST_ASSERT(params_sd15.default_width == 512, "SD15 default width should be 512");
    TEST_ASSERT(params_sd15.default_height == 512, "SD15 default height should be 512");
    TEST_ASSERT(params_sd15.default_steps > 0, "SD15 default steps should be positive");
    TEST_ASSERT(params_sd15.default_cfg_scale > 0, "SD15 default cfg_scale should be positive");

    // Test SD 2.0 defaults
    struct llama_diffusion_params params_sd20 = llama_diffusion_default_params(LLAMA_DIFFUSION_SD20);
    TEST_ASSERT(params_sd20.type == LLAMA_DIFFUSION_SD20, "SD20 type mismatch");
    TEST_ASSERT(params_sd20.default_width == 768, "SD20 default width should be 768");
    TEST_ASSERT(params_sd20.default_height == 768, "SD20 default height should be 768");

    // Test SDXL defaults
    struct llama_diffusion_params params_sdxl = llama_diffusion_default_params(LLAMA_DIFFUSION_SDXL);
    TEST_ASSERT(params_sdxl.type == LLAMA_DIFFUSION_SDXL, "SDXL type mismatch");
    TEST_ASSERT(params_sdxl.default_width == 1024, "SDXL default width should be 1024");
    TEST_ASSERT(params_sdxl.default_height == 1024, "SDXL default height should be 1024");

    TEST_PASS("test_default_params");
    return 0;
}

// Test type name strings
static int test_type_names() {
    const char * sd15_name = llama_diffusion_type_name(LLAMA_DIFFUSION_SD15);
    TEST_ASSERT(sd15_name != nullptr, "SD15 name should not be null");
    TEST_ASSERT(strstr(sd15_name, "1.5") != nullptr, "SD15 name should contain '1.5'");

    const char * sd20_name = llama_diffusion_type_name(LLAMA_DIFFUSION_SD20);
    TEST_ASSERT(sd20_name != nullptr, "SD20 name should not be null");
    TEST_ASSERT(strstr(sd20_name, "2.") != nullptr, "SD20 name should contain '2.'");

    const char * sdxl_name = llama_diffusion_type_name(LLAMA_DIFFUSION_SDXL);
    TEST_ASSERT(sdxl_name != nullptr, "SDXL name should not be null");
    TEST_ASSERT(strstr(sdxl_name, "XL") != nullptr, "SDXL name should contain 'XL'");

    const char * unknown_name = llama_diffusion_type_name(LLAMA_DIFFUSION_UNKNOWN);
    TEST_ASSERT(unknown_name != nullptr, "Unknown name should not be null");

    TEST_PASS("test_type_names");
    return 0;
}

// Test recommended sizes
static int test_recommended_sizes() {
    int width, height;

    llama_diffusion_get_recommended_size(LLAMA_DIFFUSION_SD15, &width, &height);
    TEST_ASSERT(width == 512, "SD15 recommended width should be 512");
    TEST_ASSERT(height == 512, "SD15 recommended height should be 512");

    llama_diffusion_get_recommended_size(LLAMA_DIFFUSION_SD20, &width, &height);
    TEST_ASSERT(width == 768, "SD20 recommended width should be 768");
    TEST_ASSERT(height == 768, "SD20 recommended height should be 768");

    llama_diffusion_get_recommended_size(LLAMA_DIFFUSION_SDXL, &width, &height);
    TEST_ASSERT(width == 1024, "SDXL recommended width should be 1024");
    TEST_ASSERT(height == 1024, "SDXL recommended height should be 1024");

    TEST_PASS("test_recommended_sizes");
    return 0;
}

// Test Krea-2-Turbo defaults, name, and recommended size (Task 5 wiring).
// Krea-2-Turbo is an 8-step distilled flow-matching model, no CFG, 1024x1024.
static int test_krea2_turbo_params() {
    struct llama_diffusion_params params =
        llama_diffusion_default_params(LLAMA_DIFFUSION_KREA2_TURBO);
    TEST_ASSERT(params.type == LLAMA_DIFFUSION_KREA2_TURBO, "Krea2-Turbo type mismatch");
    TEST_ASSERT(params.default_width == 1024, "Krea2-Turbo default width should be 1024");
    TEST_ASSERT(params.default_height == 1024, "Krea2-Turbo default height should be 1024");
    TEST_ASSERT(params.default_steps == 8, "Krea2-Turbo default steps should be 8 (distilled turbo)");
    TEST_ASSERT(params.default_cfg_scale == 1.0f, "Krea2-Turbo default cfg_scale should be 1.0 (no CFG)");
    TEST_ASSERT(params.scheduler_type == LLAMA_SCHEDULER_FLOW_MATCH,
                "Krea2-Turbo should use flow matching");
    TEST_ASSERT(params.prediction_type == LLAMA_PREDICTION_V,
                "Krea2-Turbo should use velocity prediction");

    const char * name = llama_diffusion_type_name(LLAMA_DIFFUSION_KREA2_TURBO);
    TEST_ASSERT(name != nullptr, "Krea2-Turbo name should not be null");
    TEST_ASSERT(strstr(name, "Krea") != nullptr, "Krea2-Turbo name should contain 'Krea'");

    int width = 0, height = 0;
    llama_diffusion_get_recommended_size(LLAMA_DIFFUSION_KREA2_TURBO, &width, &height);
    TEST_ASSERT(width == 1024, "Krea2-Turbo recommended width should be 1024");
    TEST_ASSERT(height == 1024, "Krea2-Turbo recommended height should be 1024");

    TEST_PASS("test_krea2_turbo_params");
    return 0;
}

// Test the Krea-2-Turbo 8-step flow-match sigma schedule (## Scheduler in the arch-facts note):
// BFL linspace(1,0,N+1) base (first N entries == diffusers linspace(1.0, 1/N, N)) + exponential
// time shift sigma = exp(mu)/(exp(mu) + (1/x - 1)^shift), mu=1.15, shift=1.0. No CFG.
static int test_krea2_turbo_sigma_schedule() {
    struct llama_scheduler_params sp = llama_scheduler_default_params();
    sp.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;
    sp.prediction_type = LLAMA_PREDICTION_V;
    sp.bfl_schedule = true;
    sp.shift = 1.0f;
    sp.flow_exponential_shift = true;
    sp.flow_shift_mu = 1.15f;

    struct llama_scheduler_ctx * sched = llama_scheduler_create(sp);
    TEST_ASSERT(sched != nullptr, "Krea2-Turbo scheduler creation failed");

    llama_scheduler_set_timesteps(sched, 8);
    TEST_ASSERT(llama_scheduler_get_num_inference_steps(sched) == 8,
        "Krea2-Turbo turbo sampler must use exactly 8 steps");

    int n_sigmas = 0;
    const float * sigmas = llama_scheduler_get_sigmas(sched, &n_sigmas);
    TEST_ASSERT(sigmas != nullptr, "Krea2-Turbo sigmas should not be null");
    TEST_ASSERT(n_sigmas == 9, "Krea2-Turbo should have 8 inference sigmas + terminal 0 = 9");

    // Exponential-shift reference values with mu=1.15 (exp(1.15)=3.1581929).
    // These pin BOTH the exponential shift formula and mu=1.15 simultaneously.
    const float eps = 1e-4f;
    TEST_ASSERT(fabsf(sigmas[0] - 1.000000f) < eps, "sigma[0] should be 1.0 (pure noise)");
    TEST_ASSERT(fabsf(sigmas[4] - 0.759507f) < eps, "sigma[4] mismatch (x=0.5, mu=1.15)");
    TEST_ASSERT(fabsf(sigmas[7] - 0.310902f) < eps, "sigma[7] mismatch (x=0.125, mu=1.15)");
    TEST_ASSERT(fabsf(sigmas[8] - 0.000000f) < eps, "terminal sigma should be 0.0");

    // Monotonic decreasing (a valid denoise schedule).
    for (int i = 1; i < n_sigmas; i++) {
        TEST_ASSERT(sigmas[i] < sigmas[i - 1], "Krea2-Turbo sigmas must be strictly decreasing");
    }

    llama_scheduler_free(sched);
    TEST_PASS("test_krea2_turbo_sigma_schedule");
    return 0;
}

// ---------------------------------------------------------------------------
// Krea-2 Base (non-distilled). Same DiT/VAE/encoder as Turbo; the pipeline
// differences are the ones these three tests pin:
//   * 28 steps and guidance 5.5, still flow-matching / velocity, still
//     1024x1024. 5.5 and not the reference's literal 4.5 because the reference
//     combines as cond + g_ref*(cond-uncond) (pipeline_krea2.py:666, docstring
//     :489-492) while llama uses the standard uncond + g*(cond-uncond),
//     and the two scales differ by exactly 1.
//   * a DYNAMIC exponential shift: mu = calculate_shift(image_seq_len) rather
//     than Turbo's constant 1.15.
//   * classifier-free guidance: two forwards per step combined as
//     noise_pred = uncond + g * (cond - uncond).
// ---------------------------------------------------------------------------
static int test_krea2_base_params() {
    struct llama_diffusion_params params =
        llama_diffusion_default_params(LLAMA_DIFFUSION_KREA2_BASE);
    TEST_ASSERT(params.type == LLAMA_DIFFUSION_KREA2_BASE, "Krea2-Base type mismatch");
    TEST_ASSERT(params.default_width == 1024, "Krea2-Base default width should be 1024");
    TEST_ASSERT(params.default_height == 1024, "Krea2-Base default height should be 1024");
    TEST_ASSERT(params.default_steps == 28, "Krea2-Base default steps should be 28");
    // 5.5 == 1 + the reference's documented guidance_scale=4.5, because the
    // reference's combination is cond + g_ref*(cond-uncond) and ours is
    // uncond + g*(cond-uncond). Setting this to 4.5 would ask for g_ref=3.5.
    TEST_ASSERT(fabsf(params.default_cfg_scale - 5.5f) < 1e-6f,
                "Krea2-Base default cfg_scale should be 5.5 (reference 4.5 under its own convention)");
    TEST_ASSERT(params.scheduler_type == LLAMA_SCHEDULER_FLOW_MATCH,
                "Krea2-Base should use flow matching");
    TEST_ASSERT(params.prediction_type == LLAMA_PREDICTION_V,
                "Krea2-Base should use velocity prediction");

    const char * name = llama_diffusion_type_name(LLAMA_DIFFUSION_KREA2_BASE);
    TEST_ASSERT(name != nullptr, "Krea2-Base name should not be null");
    TEST_ASSERT(strstr(name, "Krea") != nullptr, "Krea2-Base name should contain 'Krea'");
    TEST_ASSERT(strstr(name, "Turbo") == nullptr && strstr(name, "turbo") == nullptr,
                "Krea2-Base must not be named as the turbo variant");

    int width = 0, height = 0;
    llama_diffusion_get_recommended_size(LLAMA_DIFFUSION_KREA2_BASE, &width, &height);
    TEST_ASSERT(width == 1024, "Krea2-Base recommended width should be 1024");
    TEST_ASSERT(height == 1024, "Krea2-Base recommended height should be 1024");

    // Turbo is untouched by the split.
    struct llama_diffusion_params turbo =
        llama_diffusion_default_params(LLAMA_DIFFUSION_KREA2_TURBO);
    TEST_ASSERT(turbo.default_steps == 8, "Krea2-Turbo must still default to 8 steps");
    TEST_ASSERT(turbo.default_cfg_scale == 1.0f, "Krea2-Turbo must still default to no CFG");

    TEST_PASS("test_krea2_base_params");
    return 0;
}

// The dynamic shift itself, and the schedule it produces.
//
// calculate_shift (pipeline_krea2.py:61-71) linearly interpolates mu between
// (base_image_seq_len=256, base_shift=0.5) and (max_image_seq_len=6400,
// max_shift=1.15), with image_seq_len = (W/16)*(H/16):
//   512x512  -> 1024 tokens -> mu = 0.58125
//   1024x1024-> 4096 tokens -> mu = 0.90625
// The schedule is then the SAME exponential time shift Turbo uses, with that mu:
//   sigma = exp(mu) / (exp(mu) + (1/x - 1)^shift),  x = 1 - k/N,  shift = 1.0
static int test_krea2_base_sigma_schedule() {
    const float eps = 1e-5f;
    TEST_ASSERT(fabsf(krea2_calculate_shift(1024) - 0.58125f) < eps,
                "mu at 512x512 (1024 image tokens) should be 0.58125");
    TEST_ASSERT(fabsf(krea2_calculate_shift(4096) - 0.90625f) < eps,
                "mu at 1024x1024 (4096 image tokens) should be 0.90625");
    // The endpoints of the interpolation, so a sign flip or a swapped pair cannot hide.
    TEST_ASSERT(fabsf(krea2_calculate_shift(256) - 0.5f) < eps, "mu at base_image_seq_len should be base_shift");
    TEST_ASSERT(fabsf(krea2_calculate_shift(6400) - 1.15f) < eps, "mu at max_image_seq_len should be max_shift");

    struct llama_scheduler_params sp = llama_scheduler_default_params();
    sp.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;
    sp.prediction_type = LLAMA_PREDICTION_V;
    sp.bfl_schedule = true;
    sp.shift = 1.0f;
    sp.flow_exponential_shift = true;
    sp.flow_shift_mu = 1.15f;   // deliberately Turbo's mu; the setter must override it

    struct llama_scheduler_ctx * sched = llama_scheduler_create(sp);
    TEST_ASSERT(sched != nullptr, "Krea2-Base scheduler creation failed");

    // 512x512 geometry: the per-request mu is installed BEFORE set_timesteps.
    llama_scheduler_set_flow_shift_mu(sched, krea2_calculate_shift(1024));
    llama_scheduler_set_timesteps(sched, 28);
    TEST_ASSERT(llama_scheduler_get_num_inference_steps(sched) == 28,
        "Krea2-Base must sample 28 steps");

    int n_sigmas = 0;
    const float * sigmas = llama_scheduler_get_sigmas(sched, &n_sigmas);
    TEST_ASSERT(sigmas != nullptr, "Krea2-Base sigmas should not be null");
    TEST_ASSERT(n_sigmas == 29, "Krea2-Base should have 28 inference sigmas + terminal 0 = 29");

    // Hand-computed from sigma = exp(0.58125)/(exp(0.58125) + (1/x - 1)),
    // exp(0.58125) = 1.7882724. These pin the formula AND mu at once: with
    // Turbo's mu=1.15 sigma[14] would be 0.759507, not 0.641355.
    const float seps = 1e-4f;
    TEST_ASSERT(fabsf(sigmas[0]  - 1.000000f) < seps, "sigma[0] should be 1.0 (pure noise)");
    TEST_ASSERT(fabsf(sigmas[7]  - 0.842886f) < seps, "sigma[7] mismatch (x=0.75, mu=0.58125)");
    TEST_ASSERT(fabsf(sigmas[14] - 0.641355f) < seps, "sigma[14] mismatch (x=0.5, mu=0.58125)");
    TEST_ASSERT(fabsf(sigmas[21] - 0.373469f) < seps, "sigma[21] mismatch (x=0.25, mu=0.58125)");
    TEST_ASSERT(fabsf(sigmas[28] - 0.000000f) < seps, "terminal sigma should be 0.0");

    for (int i = 1; i < n_sigmas; i++) {
        TEST_ASSERT(sigmas[i] < sigmas[i - 1], "Krea2-Base sigmas must be strictly decreasing");
    }

    // Re-arming with the 1024x1024 mu must move the schedule (a stale mu would
    // leave these equal to the 512x512 values above).
    llama_scheduler_set_flow_shift_mu(sched, krea2_calculate_shift(4096));
    llama_scheduler_set_timesteps(sched, 28);
    sigmas = llama_scheduler_get_sigmas(sched, &n_sigmas);
    TEST_ASSERT(sigmas != nullptr && n_sigmas == 29, "Krea2-Base 1024^2 sigmas missing");
    // exp(0.90625) = 2.4749; sigma at x=0.5 = 2.4749/(2.4749+1) = 0.712216
    TEST_ASSERT(fabsf(sigmas[14] - 0.712216f) < seps, "sigma[14] mismatch (x=0.5, mu=0.90625)");

    llama_scheduler_free(sched);
    TEST_PASS("test_krea2_base_sigma_schedule");
    return 0;
}

// The CFG combination itself, in llama's STANDARD form
//   noise_pred = uncond + g * (cond - uncond)
// in which g = 1 is the identity. The reference writes the same combination as
//   noise_pred = cond + g_ref * (cond - uncond)          (pipeline_krea2.py:666)
// whose docstring (:489-492) records the equivalence, so g = 1 + g_ref and the
// reference's default g_ref = 4.5 is g = 5.5 here (see test_krea2_base_params).
//
// Order matters -- the transposed form cond + g*(uncond-cond) steers AWAY from
// the prompt and still looks like an image, which is exactly the class of defect
// this pins.
static int test_krea2_base_cfg_mix() {
    float cond[5]   = {  1.0f, -2.0f, 0.5f,  0.0f, 3.0f };
    float uncond[5] = {  0.0f,  1.0f, 0.5f, -1.0f, 3.0f };
    const float g = 5.5f;

    float cond_orig[5];
    memcpy(cond_orig, cond, sizeof(cond));

    float expected[5];
    for (int i = 0; i < 5; i++) expected[i] = uncond[i] + g * (cond[i] - uncond[i]);

    krea2_apply_cfg(cond, uncond, 5, g);
    for (int i = 0; i < 5; i++) {
        TEST_ASSERT(fabsf(cond[i] - expected[i]) < 1e-6f, "krea2 CFG mix is not uncond + g*(cond-uncond)");
    }
    // Spot-check one value by hand so a wrong-but-self-consistent `expected`
    // cannot pass: 1.0 - 0.0 = 1.0, 0.0 + 5.5*1.0 = 5.5. The reference's own
    // form gives the same number: 1.0 + 4.5*1.0 = 5.5.
    TEST_ASSERT(fabsf(cond[0] - 5.5f) < 1e-6f, "krea2 CFG mix[0] should be 5.5");
    // The two conventions agree elementwise, which is the whole basis for the
    // 1 + g_ref conversion: check it on the full vector.
    for (int i = 0; i < 5; i++) {
        const float ref_form = cond_orig[i] + 4.5f * (cond_orig[i] - uncond[i]);
        TEST_ASSERT(fabsf(cond[i] - ref_form) < 1e-6f,
                    "g=5.5 in our form must equal g_ref=4.5 in the reference's form");
    }
    // g == 1 must be the identity (cond passes through untouched).
    float c2[3] = { 0.25f, -0.5f, 7.0f };
    const float u2[3] = { 1.0f, 1.0f, 1.0f };
    krea2_apply_cfg(c2, u2, 3, 1.0f);
    TEST_ASSERT(fabsf(c2[0] - 0.25f) < 1e-6f && fabsf(c2[1] + 0.5f) < 1e-6f && fabsf(c2[2] - 7.0f) < 1e-6f,
                "krea2 CFG mix at g=1 must be the identity");

    TEST_PASS("test_krea2_base_cfg_mix");
    return 0;
}


// Krea-2 Turbo and Base are one architecture string and one tensor-name set;
// only the converter KV `diffusion.krea2_distilled` separates them. The rule
// this pins is the compatibility one: a krea2 GGUF with NO such key is a file
// converted before the key existed, i.e. a Turbo file, and must keep loading as
// Turbo -- re-typing it as Base would silently give it 28 steps and CFG.
static int test_krea2_distilled_kv_selects_the_type() {
    struct { const char * name; bool write_kv; bool distilled;
             enum llama_diffusion_type want; } cases[] = {
        { "krea2-nokv.gguf",  false, false, LLAMA_DIFFUSION_KREA2_TURBO },
        { "krea2-true.gguf",  true,  true,  LLAMA_DIFFUSION_KREA2_TURBO },
        { "krea2-false.gguf", true,  false, LLAMA_DIFFUSION_KREA2_BASE  },
    };

    for (const auto & c : cases) {
        std::string path = std::string("/tmp/llama-test-") + c.name;
        struct gguf_context * w = gguf_init_empty();
        TEST_ASSERT(w != nullptr, "gguf_init_empty failed");
        gguf_set_val_str(w, "general.architecture", "krea2");
        if (c.write_kv) {
            gguf_set_val_bool(w, "diffusion.krea2_distilled", c.distilled);
        }
        bool wrote = gguf_write_to_file(w, path.c_str(), false);
        gguf_free(w);
        TEST_ASSERT(wrote, "failed to write the stub krea2 GGUF");

        enum llama_diffusion_type got = llama_diffusion_detect_type(path.c_str());
        remove(path.c_str());
        TEST_ASSERT(got == c.want, "krea2 distilled-KV detection picked the wrong type");
    }

    TEST_PASS("test_krea2_distilled_kv_selects_the_type");
    return 0;
}


// Convenience loaders must resolve metadata BEFORE choosing generation defaults.
// Stub files exercise both metadata spellings and architecture-only detection,
// including Krea2's distilled flag, without loading weights or any GPU backend.
static int test_load_defaults_follow_model_metadata() {
    struct { const char * key; const char * value; int distilled;
             int steps; float cfg; int width; } cases[] = {
        { "general.architecture", "krea2", 0, 28, 5.5f, 1024 },
        { "diffusion.type", "krea2", 0, 28, 5.5f, 1024 },
        { "diffusion.model_type", "krea2", 1, 8, 1.0f, 1024 },
        { "diffusion.type", "krea2", -1, 8, 1.0f, 1024 },
        { "diffusion.type", "sdxl", -1, 30, 7.5f, 1024 },
        { "diffusion.type", "flux", -1, 28, 3.5f, 1024 },
        { "general.architecture", "qwen_image", -1, 40, 2.5f, 1024 },
        { "diffusion.type", "sd15", -1, 50, 7.5f, 512 },
    };
    const char * path = "/tmp/llama-test-load-defaults.gguf";
    for (const auto & c : cases) {
        struct gguf_context * metadata = gguf_init_empty();
        TEST_ASSERT(metadata != nullptr, "metadata allocation failed");
        gguf_set_val_str(metadata, c.key, c.value);
        if (c.distilled >= 0) gguf_set_val_bool(metadata, "diffusion.krea2_distilled", c.distilled != 0);
        const bool written = gguf_write_to_file(metadata, path, false);
        gguf_free(metadata);
        TEST_ASSERT(written, "stub metadata write failed");
        const auto params = diffusion_load_default_params(path);
        remove(path);
        TEST_ASSERT(params.default_steps == c.steps, "loader inherited generic step count");
        TEST_ASSERT(fabsf(params.default_cfg_scale - c.cfg) < 1e-6f, "loader inherited generic CFG");
        TEST_ASSERT(params.default_width == c.width && params.default_height == c.width,
                    "loader inherited generic geometry");
    }
    TEST_PASS("test_load_defaults_follow_model_metadata");
    return 0;
}

// The Krea-2 key-padding masks must survive the text-embedding cache.
//
// llama_diffusion_txt2img caches encoded streams across calls with the same
// prompt. Those streams' masks are DiT-wide state, not part of the tensors, so a
// cache hit that restored only the embeddings left the DiT running under whatever
// mask it happened to hold -- and Krea-2 Base's CFG step, which installs a mask
// around each of its two forwards, then installed the EMPTY one. Under
// LLAMA_KREA2_PAD=1 that turns every PAD token back into a live key on the
// SECOND and later renders of a prompt: silently wrong output, no error.
//
// The honest scope of this test: it exercises the cache boundary
// (store -> restore), not two whole generations. A two-render test needs the full
// ~46 GB Base bundle and 2 x 56 CPU forwards at 1024^2, which is hours on this
// box; these are the two functions the generate path itself calls at that
// boundary (krea2_embed_cache_store_masks / _restore_masks), so removing either
// call site is the only way to break this without breaking the test.
static int test_krea2_masks_survive_the_embed_cache() {
    struct llama_diffusion_params params =
        llama_diffusion_default_params(LLAMA_DIFFUSION_KREA2_BASE);
    struct llama_diffusion_ctx * ctx = llama_diffusion_create(params);
    TEST_ASSERT(ctx != nullptr, "failed to create a Krea-2 Base context");

    // A padded-layout mask: real tokens, a PAD run, then the suffix.
    std::vector<float> cond_mask(12, 1.0f);
    for (int i = 5; i < 9; i++) cond_mask[i] = 0.0f;
    std::vector<float> uncond_mask(12, 1.0f);
    for (int i = 2; i < 9; i++) uncond_mask[i] = 0.0f;   // shorter negative prompt

    krea2_embed_cache_store_masks(ctx, cond_mask, uncond_mask);

    // What the next call with the same prompt gets back. Deliberately non-empty
    // to begin with, so "restore did nothing" cannot look like success.
    std::vector<float> got_cond(3, 0.5f);
    std::vector<float> got_uncond(7, 0.5f);
    krea2_embed_cache_restore_masks(ctx, got_cond, got_uncond);

    TEST_ASSERT(got_cond.size() == cond_mask.size(), "restored cond mask has the wrong length");
    TEST_ASSERT(got_uncond.size() == uncond_mask.size(), "restored uncond mask has the wrong length");
    for (size_t i = 0; i < cond_mask.size(); i++) {
        TEST_ASSERT(got_cond[i] == cond_mask[i], "restored cond mask differs from the stored one");
        TEST_ASSERT(got_uncond[i] == uncond_mask[i], "restored uncond mask differs from the stored one");
    }
    // The masks must NOT come back all-ones or empty: that is the bug this pins.
    bool cond_has_pad = false, uncond_has_pad = false;
    for (float m : got_cond)   if (m < 0.5f) cond_has_pad = true;
    for (float m : got_uncond) if (m < 0.5f) uncond_has_pad = true;
    TEST_ASSERT(cond_has_pad && uncond_has_pad,
                "restored masks lost their PAD positions -- PAD tokens would become live keys");

    // The two streams keep their OWN masks; a single shared mask would mask the
    // conditional stream with the negative prompt's padding.
    TEST_ASSERT(got_cond != got_uncond, "cond and uncond must not share one mask");

    // An empty store means "no mask", and must restore as empty rather than stale.
    krea2_embed_cache_store_masks(ctx, std::vector<float>(), std::vector<float>());
    krea2_embed_cache_restore_masks(ctx, got_cond, got_uncond);
    TEST_ASSERT(got_cond.empty() && got_uncond.empty(),
                "an empty (compacted-layout) mask must restore as empty");

    llama_diffusion_free(ctx);
    TEST_PASS("test_krea2_masks_survive_the_embed_cache");
    return 0;
}

// Test context creation with stub parameters (no actual model loading)
static int test_create_free() {
    struct llama_diffusion_params params = llama_diffusion_default_params(LLAMA_DIFFUSION_SD15);

    // Without model paths, create should still succeed (creates empty context)
    struct llama_diffusion_ctx * ctx = llama_diffusion_create(params);
    // Note: create may fail without actual models, that's OK
    // We're testing the API contract, not actual functionality

    if (ctx != nullptr) {
        // If context was created, verify it's not ready (no models loaded)
        bool ready = llama_diffusion_is_ready(ctx);
        TEST_ASSERT(!ready, "Context without models should not be ready");

        llama_diffusion_free(ctx);
    }

    // Free with nullptr should not crash
    llama_diffusion_free(nullptr);

    TEST_PASS("test_create_free");
    return 0;
}

// Test get_params with null context (should return defaults)
static int test_get_params_null() {
    struct llama_diffusion_params params = llama_diffusion_get_params(nullptr);

    // Should return sensible defaults, not crash
    TEST_ASSERT(params.default_steps > 0, "Null context params should have default steps");
    TEST_ASSERT(params.default_cfg_scale > 0, "Null context params should have default cfg_scale");

    TEST_PASS("test_get_params_null");
    return 0;
}

// Test txt2img with null context (should return null image)
static int test_txt2img_null_context() {
    struct llama_image * img = llama_diffusion_txt2img(
        nullptr,
        "test prompt",
        nullptr,
        512, 512,
        20,
        7.5f,
        42
    );

    TEST_ASSERT(img == nullptr || img->data == nullptr, "txt2img with null context should fail");

    if (img) {
        llama_image_free(img);
    }

    TEST_PASS("test_txt2img_null_context");
    return 0;
}

// Test img2img with null context (should return null image)
static int test_img2img_null_context() {
    struct llama_image * img = llama_diffusion_img2img(
        nullptr,
        nullptr,  // No init image
        "test prompt",
        nullptr,
        0.75f,
        20,
        7.5f,
        42
    );

    TEST_ASSERT(img == nullptr || img->data == nullptr, "img2img with null context should fail");

    if (img) {
        llama_image_free(img);
    }

    TEST_PASS("test_img2img_null_context");
    return 0;
}

// Test inpaint with null context (should return null image)
static int test_inpaint_null_context() {
    struct llama_image * img = llama_diffusion_inpaint(
        nullptr,
        nullptr,  // No image
        nullptr,  // No mask
        "test prompt",
        nullptr,
        20,
        7.5f,
        42
    );

    TEST_ASSERT(img == nullptr || img->data == nullptr, "inpaint with null context should fail");

    if (img) {
        llama_image_free(img);
    }

    TEST_PASS("test_inpaint_null_context");
    return 0;
}

// Test progress callback setting
static int test_progress_callback() {
    struct llama_diffusion_params params = llama_diffusion_default_params(LLAMA_DIFFUSION_SD15);

    static int callback_called = 0;
    params.progress_callback = [](int step, int total, void * user_data) -> bool {
        (void)step;
        (void)total;
        int * counter = (int *)user_data;
        (*counter)++;
        return true;
    };
    params.progress_callback_user_data = &callback_called;

    // Verify callback is set in params
    TEST_ASSERT(params.progress_callback != nullptr, "Progress callback should be set");
    TEST_ASSERT(params.progress_callback_user_data != nullptr, "Progress callback user data should be set");

    // Call the callback directly to verify it works
    params.progress_callback(0, 20, params.progress_callback_user_data);
    TEST_ASSERT(callback_called == 1, "Progress callback should have been called once");

    TEST_PASS("test_progress_callback");
    return 0;
}

// Test scheduler type compatibility
static int test_scheduler_types() {
    struct llama_diffusion_params params = llama_diffusion_default_params(LLAMA_DIFFUSION_SD15);

    // Test various scheduler types can be set
    enum llama_scheduler_type schedulers[] = {
        LLAMA_SCHEDULER_EULER,
        LLAMA_SCHEDULER_EULER_A,
        LLAMA_SCHEDULER_DDIM,
        LLAMA_SCHEDULER_DPM_SOLVER_PP,
    };

    for (size_t i = 0; i < sizeof(schedulers) / sizeof(schedulers[0]); i++) {
        params.scheduler_type = schedulers[i];
        TEST_ASSERT(params.scheduler_type == schedulers[i], "Scheduler type should match");

        const char * name = llama_scheduler_type_name(schedulers[i]);
        printf("  Scheduler: %s\n", name);
    }

    TEST_PASS("test_scheduler_types");
    return 0;
}

// Test prediction type compatibility
static int test_prediction_types() {
    struct llama_diffusion_params params = llama_diffusion_default_params(LLAMA_DIFFUSION_SD15);

    // SD 1.5 uses epsilon prediction
    TEST_ASSERT(params.prediction_type == LLAMA_PREDICTION_EPSILON,
               "SD15 should use epsilon prediction");

    // SD 2.0 uses v-prediction
    params = llama_diffusion_default_params(LLAMA_DIFFUSION_SD20);
    TEST_ASSERT(params.prediction_type == LLAMA_PREDICTION_V,
               "SD20 should use v-prediction");

    TEST_PASS("test_prediction_types");
    return 0;
}

// Test GGML context allocation for diffusion operations
static int test_ggml_context_allocation() {
    // Create a GGML context for diffusion operations
    struct ggml_init_params gparams;
    gparams.mem_size = 64 * 1024 * 1024;  // 64 MB for diffusion operations
    gparams.mem_buffer = nullptr;
    gparams.no_alloc = false;

    struct ggml_context * gctx = ggml_init(gparams);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    // Test creating a latent-sized tensor (SD 1.5: 64x64x4)
    int latent_width = 64;
    int latent_height = 64;
    int latent_channels = 4;

    struct ggml_tensor * latent = ggml_new_tensor_3d(gctx, GGML_TYPE_F32,
        latent_width, latent_height, latent_channels);
    TEST_ASSERT(latent != nullptr, "Failed to create latent tensor");
    TEST_ASSERT(latent->ne[0] == latent_width, "Latent width mismatch");
    TEST_ASSERT(latent->ne[1] == latent_height, "Latent height mismatch");
    TEST_ASSERT(latent->ne[2] == latent_channels, "Latent channels mismatch");

    // Test creating a text embedding tensor (77 tokens x 768 dim for SD 1.5)
    int seq_len = 77;
    int hidden_size = 768;

    struct ggml_tensor * text_embed = ggml_new_tensor_2d(gctx, GGML_TYPE_F32,
        hidden_size, seq_len);
    TEST_ASSERT(text_embed != nullptr, "Failed to create text embedding tensor");
    TEST_ASSERT(text_embed->ne[0] == hidden_size, "Hidden size mismatch");
    TEST_ASSERT(text_embed->ne[1] == seq_len, "Sequence length mismatch");

    // Test creating a timestep tensor
    struct ggml_tensor * timestep = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 1);
    TEST_ASSERT(timestep != nullptr, "Failed to create timestep tensor");

    printf("  Created latent tensor: %lldx%lldx%lld\n",
           (long long)latent->ne[0], (long long)latent->ne[1], (long long)latent->ne[2]);
    printf("  Created text embed tensor: %lldx%lld\n",
           (long long)text_embed->ne[0], (long long)text_embed->ne[1]);

    ggml_free(gctx);

    TEST_PASS("test_ggml_context_allocation");
    return 0;
}

// Test noise generation seed determinism
static int test_seed_determinism() {
    // Create GGML context
    struct ggml_init_params gparams;
    gparams.mem_size = 4 * 1024 * 1024;
    gparams.mem_buffer = nullptr;
    gparams.no_alloc = false;

    struct ggml_context * gctx = ggml_init(gparams);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    // Create two noise tensors with the same seed
    // They should be identical
    struct ggml_tensor * noise1 = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 64, 64, 4);
    struct ggml_tensor * noise2 = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 64, 64, 4);

    // Initialize with deterministic seed
    int64_t seed = 42;
    srand((unsigned int)seed);
    float * data1 = (float *)noise1->data;
    int n = 64 * 64 * 4;
    for (int i = 0; i < n; i++) {
        data1[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
    }

    // Reinitialize with same seed
    srand((unsigned int)seed);
    float * data2 = (float *)noise2->data;
    for (int i = 0; i < n; i++) {
        data2[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
    }

    // Verify they're identical
    for (int i = 0; i < n; i++) {
        TEST_ASSERT(fabsf(data1[i] - data2[i]) < 1e-6f,
                   "Noise with same seed should be deterministic");
    }

    ggml_free(gctx);

    TEST_PASS("test_seed_determinism");
    return 0;
}

// Test latent dimensions calculation
static int test_latent_dimensions() {
    // For VAE with 8x downscale factor:
    // 512x512 image -> 64x64 latent
    // 768x768 image -> 96x96 latent
    // 1024x1024 image -> 128x128 latent

    int downscale = 8;

    struct {
        int image_w, image_h;
        int expected_latent_w, expected_latent_h;
    } test_cases[] = {
        {512, 512, 64, 64},
        {768, 768, 96, 96},
        {1024, 1024, 128, 128},
        {512, 768, 64, 96},
        {1024, 512, 128, 64},
    };

    int n_cases = sizeof(test_cases) / sizeof(test_cases[0]);

    for (int i = 0; i < n_cases; i++) {
        int latent_w = test_cases[i].image_w / downscale;
        int latent_h = test_cases[i].image_h / downscale;

        TEST_ASSERT(latent_w == test_cases[i].expected_latent_w,
                   "Latent width calculation incorrect");
        TEST_ASSERT(latent_h == test_cases[i].expected_latent_h,
                   "Latent height calculation incorrect");

        printf("  Image %dx%d -> Latent %dx%d\n",
               test_cases[i].image_w, test_cases[i].image_h,
               latent_w, latent_h);
    }

    TEST_PASS("test_latent_dimensions");
    return 0;
}

// Test CFG scale interpolation formula
static int test_cfg_interpolation() {
    // CFG formula: output = uncond + cfg_scale * (cond - uncond)
    // Equivalent to: output = (1 - cfg_scale) * uncond + cfg_scale * cond

    float uncond = 0.2f;
    float cond = 0.8f;

    // CFG scale = 1.0 should give cond
    float cfg1 = 1.0f;
    float result1 = uncond + cfg1 * (cond - uncond);
    TEST_ASSERT(fabsf(result1 - cond) < 1e-6f, "CFG scale 1.0 should give cond");

    // CFG scale = 0.0 should give uncond
    float cfg0 = 0.0f;
    float result0 = uncond + cfg0 * (cond - uncond);
    TEST_ASSERT(fabsf(result0 - uncond) < 1e-6f, "CFG scale 0.0 should give uncond");

    // CFG scale = 7.5 (typical) should extrapolate beyond cond
    float cfg75 = 7.5f;
    float result75 = uncond + cfg75 * (cond - uncond);
    TEST_ASSERT(result75 > cond, "CFG scale 7.5 should extrapolate beyond cond");

    printf("  CFG=0.0: %.4f (uncond=%.4f)\n", result0, uncond);
    printf("  CFG=1.0: %.4f (cond=%.4f)\n", result1, cond);
    printf("  CFG=7.5: %.4f (extrapolated)\n", result75);

    TEST_PASS("test_cfg_interpolation");
    return 0;
}

// Test img2img strength to steps conversion
static int test_img2img_strength() {
    // For img2img, strength determines how many steps to skip
    // strength=1.0 means start from full noise (like txt2img)
    // strength=0.5 means skip half the steps

    int total_steps = 50;

    struct {
        float strength;
        int expected_denoise_steps;
    } test_cases[] = {
        {1.0f, 50},  // Full denoising
        {0.5f, 25},  // Half steps
        {0.75f, 37}, // 75% = floor(50 * 0.75) = 37
        {0.2f, 10},  // 20% = floor(50 * 0.2) = 10
        {0.0f, 0},   // No denoising
    };

    int n_cases = sizeof(test_cases) / sizeof(test_cases[0]);

    for (int i = 0; i < n_cases; i++) {
        int denoise_steps = (int)(total_steps * test_cases[i].strength);
        TEST_ASSERT(denoise_steps == test_cases[i].expected_denoise_steps,
                   "Strength to steps conversion incorrect");

        printf("  Strength=%.2f -> %d/%d steps\n",
               test_cases[i].strength, denoise_steps, total_steps);
    }

    TEST_PASS("test_img2img_strength");
    return 0;
}

// Test mask normalization for inpainting
static int test_inpaint_mask() {
    // Inpainting mask: white (255) = repaint, black (0) = preserve
    // Normalized: 1.0 = repaint, 0.0 = preserve

    struct ggml_init_params gparams;
    gparams.mem_size = 1024 * 1024;
    gparams.mem_buffer = nullptr;
    gparams.no_alloc = false;

    struct ggml_context * gctx = ggml_init(gparams);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    // Create a simple 4x4 mask
    struct ggml_tensor * mask = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, 4, 4);
    float * mask_data = (float *)mask->data;

    // Set up a test pattern: top-left quadrant is repaint (1.0), rest is preserve (0.0)
    for (int y = 0; y < 4; y++) {
        for (int x = 0; x < 4; x++) {
            int idx = y * 4 + x;
            if (x < 2 && y < 2) {
                mask_data[idx] = 1.0f;  // Repaint
            } else {
                mask_data[idx] = 0.0f;  // Preserve
            }
        }
    }

    // Verify mask values
    TEST_ASSERT(mask_data[0] == 1.0f, "Top-left should be repaint");
    TEST_ASSERT(mask_data[3] == 0.0f, "Top-right should be preserve");
    TEST_ASSERT(mask_data[15] == 0.0f, "Bottom-right should be preserve");

    // Test mask application to latent (latent = latent * (1 - mask) + noise * mask)
    struct ggml_tensor * latent = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, 4, 4);
    struct ggml_tensor * noise = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, 4, 4);

    float * latent_data = (float *)latent->data;
    float * noise_data = (float *)noise->data;

    // Initialize with known values
    for (int i = 0; i < 16; i++) {
        latent_data[i] = 1.0f;
        noise_data[i] = -1.0f;
    }

    // Apply mask manually
    for (int i = 0; i < 16; i++) {
        float m = mask_data[i];
        latent_data[i] = latent_data[i] * (1.0f - m) + noise_data[i] * m;
    }

    // Verify: where mask=1, result should be noise=-1; where mask=0, result should be original=1
    TEST_ASSERT(fabsf(latent_data[0] - (-1.0f)) < 1e-6f, "Masked area should have noise");
    TEST_ASSERT(fabsf(latent_data[15] - 1.0f) < 1e-6f, "Unmasked area should have original");

    ggml_free(gctx);

    TEST_PASS("test_inpaint_mask");
    return 0;
}

// Test image dimension validation
static int test_image_dimension_validation() {
    // Image dimensions must be multiples of 8 for VAE
    struct {
        int width, height;
        bool valid;
    } test_cases[] = {
        {512, 512, true},
        {768, 768, true},
        {1024, 1024, true},
        {640, 480, true},   // Both divisible by 8
        {513, 512, false},  // Width not divisible by 8
        {512, 513, false},  // Height not divisible by 8
        {511, 511, false},  // Neither divisible by 8
        {8, 8, true},       // Minimum valid size
        {0, 512, false},    // Zero dimension
    };

    int n_cases = sizeof(test_cases) / sizeof(test_cases[0]);

    for (int i = 0; i < n_cases; i++) {
        bool valid = (test_cases[i].width > 0 &&
                     test_cases[i].height > 0 &&
                     test_cases[i].width % 8 == 0 &&
                     test_cases[i].height % 8 == 0);

        TEST_ASSERT(valid == test_cases[i].valid, "Dimension validation mismatch");

        printf("  %dx%d: %s\n",
               test_cases[i].width, test_cases[i].height,
               valid ? "valid" : "invalid");
    }

    TEST_PASS("test_image_dimension_validation");
    return 0;
}

// Test diffusion load with null path
static int test_load_null_path() {
    struct llama_diffusion_ctx * ctx = llama_diffusion_load(nullptr);
    TEST_ASSERT(ctx == nullptr, "Load with null path should return null");

    TEST_PASS("test_load_null_path");
    return 0;
}

// Test unified GGUF detection with null path
static int test_unified_gguf_null() {
    bool is_unified = llama_diffusion_is_unified_gguf(nullptr);
    TEST_ASSERT(!is_unified, "is_unified_gguf with null path should return false");

    TEST_PASS("test_unified_gguf_null");
    return 0;
}

// Test unified GGUF detection with non-existent path
static int test_unified_gguf_nonexistent() {
    bool is_unified = llama_diffusion_is_unified_gguf("/nonexistent/path/model.gguf");
    TEST_ASSERT(!is_unified, "is_unified_gguf with nonexistent path should return false");

    TEST_PASS("test_unified_gguf_nonexistent");
    return 0;
}

// Test get_info with null path
static int test_model_info_null() {
    struct llama_diffusion_model_info info = llama_diffusion_get_info(nullptr);
    TEST_ASSERT(info.type == LLAMA_DIFFUSION_UNKNOWN, "get_info with null path should return UNKNOWN type");
    TEST_ASSERT(info.has_vae == false, "get_info with null path should have no VAE");
    TEST_ASSERT(info.has_unet == false, "get_info with null path should have no U-Net");
    TEST_ASSERT(info.has_text_encoder == false, "get_info with null path should have no text encoder");

    TEST_PASS("test_model_info_null");
    return 0;
}

// Test get_info with non-existent path
static int test_model_info_nonexistent() {
    struct llama_diffusion_model_info info = llama_diffusion_get_info("/nonexistent/path/model.gguf");
    TEST_ASSERT(info.type == LLAMA_DIFFUSION_UNKNOWN, "get_info with nonexistent path should return UNKNOWN type");
    TEST_ASSERT(info.version == 0, "get_info with nonexistent path should have version 0");

    TEST_PASS("test_model_info_nonexistent");
    return 0;
}

// Test load_unified with null path
static int test_load_unified_null() {
    struct llama_diffusion_params params = llama_diffusion_default_params(LLAMA_DIFFUSION_SD15);
    struct llama_diffusion_ctx * ctx = llama_diffusion_load_unified(nullptr, params);
    TEST_ASSERT(ctx == nullptr, "load_unified with null path should return null");

    TEST_PASS("test_load_unified_null");
    return 0;
}

// Test all diffusion types iteration
// Per-type capability contract (Task 4).
//
// The web UI sent a reference image while Krea-2-Turbo was loaded; the edits
// endpoint fell through to the generic img2img path, which has no U-Net for a
// single-stream DiT, and the user got HTTP 500 "Image editing failed". The
// capability table is what lets the server refuse honestly (400) instead, and
// what tells a client, before it uploads anything, how many reference images a
// model will take.
static int test_type_capabilities() {
    struct llama_diffusion_capabilities k =
        llama_diffusion_type_capabilities(LLAMA_DIFFUSION_KREA2_TURBO);
    TEST_ASSERT(k.txt2img && !k.edit && k.max_reference_images == 0,
                "Krea-2-Turbo is text-to-image only");
    // Task 22: the Krea-2 branch of llama_diffusion_load_unified() merges
    // params.lora_path itself. Before that it returned before the generic hook
    // in llama_diffusion_create(), so a named LoRA was silently dropped.
    TEST_ASSERT(k.lora, "Krea-2-Turbo merges a LoRA at load");

    struct llama_diffusion_capabilities kb =
        llama_diffusion_type_capabilities(LLAMA_DIFFUSION_KREA2_BASE);
    TEST_ASSERT(kb.txt2img && !kb.edit && kb.max_reference_images == 0,
                "Krea-2 Base is text-to-image only");
    TEST_ASSERT(kb.lora, "Krea-2 Base merges a LoRA at load");

    struct llama_diffusion_capabilities f =
        llama_diffusion_type_capabilities(LLAMA_DIFFUSION_FLUX2_KLEIN);
    TEST_ASSERT(f.txt2img && f.edit && f.max_reference_images == 4,
                "FLUX.2 Klein takes up to 4 reference images");
    // Klein's branch returns early and does not merge, so the honest answer is
    // false -- publishing true would let the server accept a LoRA request and
    // render the base model.
    TEST_ASSERT(!f.lora, "FLUX.2 Klein's load branch ignores lora_path");

    struct llama_diffusion_capabilities s =
        llama_diffusion_type_capabilities(LLAMA_DIFFUSION_SD15);
    TEST_ASSERT(s.txt2img && s.edit && s.max_reference_images == 1,
                "SD 1.5 has a single-image img2img path");
    // Falls through the whole branch chain into llama_diffusion_create(),
    // where the generic merge runs.
    TEST_ASSERT(s.lora, "SD 1.5 reaches the generic merge-on-load hook");

    // Z-Image and Lumina2 are in the flow-matching img2img branch and have
    // always worked there -- publishing them as text-to-image-only would
    // refuse an edit that works.
    struct llama_diffusion_capabilities z =
        llama_diffusion_type_capabilities(LLAMA_DIFFUSION_Z_IMAGE);
    TEST_ASSERT(z.txt2img && z.edit && z.max_reference_images == 1,
                "Z-Image is in the img2img dispatch");
    struct llama_diffusion_capabilities l =
        llama_diffusion_type_capabilities(LLAMA_DIFFUSION_LUMINA2);
    TEST_ASSERT(l.txt2img && l.edit && l.max_reference_images == 1,
                "Lumina2 is in the img2img dispatch");

    // A DiT-only type no img2img branch names has no U-Net for the generic
    // fallthrough: refusing is the honest answer, and PixArt-ALPHA is the one
    // that looks editable (PixArt-Sigma is) but is not.
    struct llama_diffusion_capabilities pa =
        llama_diffusion_type_capabilities(LLAMA_DIFFUSION_PIXART_ALPHA);
    TEST_ASSERT(pa.txt2img && !pa.edit && pa.max_reference_images == 0,
                "PixArt-Alpha is not in the img2img dispatch and has no U-Net");

    // Loads an SDXL U-Net, so the generic fallthrough runs for it. The missing
    // SDXL conditioning on that branch is a pipeline defect, not a reason to
    // publish a false capability.
    struct llama_diffusion_capabilities st =
        llama_diffusion_type_capabilities(LLAMA_DIFFUSION_SDXL_TURBO);
    TEST_ASSERT(st.txt2img && st.edit && st.max_reference_images == 1,
                "SDXL Turbo reaches the generic U-Net img2img branch");

    struct llama_diffusion_capabilities w =
        llama_diffusion_type_capabilities(LLAMA_DIFFUSION_WAN);
    TEST_ASSERT(!w.txt2img && !w.edit && w.max_reference_images == 0,
                "a video type has no still-image capabilities");

    struct llama_diffusion_capabilities u =
        llama_diffusion_type_capabilities(LLAMA_DIFFUSION_UNKNOWN);
    TEST_ASSERT(!u.txt2img && !u.edit && u.max_reference_images == 0 && !u.lora,
                "an unidentified model promises nothing");

    // Qwen-Image is the control for the lora column: a real, current image
    // model whose load branch returns before any merge. If someone later wires
    // a merge into that branch, this line is what says the table must follow.
    struct llama_diffusion_capabilities q =
        llama_diffusion_type_capabilities(LLAMA_DIFFUSION_QWEN_IMAGE);
    TEST_ASSERT(!q.lora, "Qwen-Image's load branch returns before any LoRA merge");

    // The invariant that keeps the table honest for every value, including the
    // ones not named above: edit <=> max_reference_images >= 1, and no type
    // can edit without also being able to generate.
    for (int t = 0; t <= (int)LLAMA_DIFFUSION_KREA2_BASE; t++) {
        struct llama_diffusion_capabilities c =
            llama_diffusion_type_capabilities((enum llama_diffusion_type)t);
        TEST_ASSERT(c.max_reference_images >= 0, "max_reference_images is never negative");
        TEST_ASSERT(c.edit == (c.max_reference_images > 0),
                    "edit must agree with max_reference_images");
        TEST_ASSERT(!c.edit || c.txt2img, "an editing model must also generate");
    }

    TEST_PASS("test_type_capabilities");
    return 0;
}

static int test_all_diffusion_types() {
    enum llama_diffusion_type types[] = {
        LLAMA_DIFFUSION_SD15,
        LLAMA_DIFFUSION_SD20,
        LLAMA_DIFFUSION_SDXL,
        LLAMA_DIFFUSION_UNKNOWN,
    };

    int n_types = sizeof(types) / sizeof(types[0]);

    for (int i = 0; i < n_types; i++) {
        const char * name = llama_diffusion_type_name(types[i]);
        TEST_ASSERT(name != nullptr, "Type name should not be null");
        printf("  Type %d: %s\n", types[i], name);

        // Skip UNKNOWN for params test
        if (types[i] == LLAMA_DIFFUSION_UNKNOWN) continue;

        struct llama_diffusion_params params = llama_diffusion_default_params(types[i]);
        TEST_ASSERT(params.type == types[i], "Params type should match");
        TEST_ASSERT(params.default_width > 0, "Default width should be positive");
        TEST_ASSERT(params.default_height > 0, "Default height should be positive");
        TEST_ASSERT(params.default_steps > 0, "Default steps should be positive");
    }

    TEST_PASS("test_all_diffusion_types");
    return 0;
}

// Reference-style Qwen chat-template truncation (tests/../src/llama-diffusion.cpp).
// The reference pipeline (Krea-2 `get_text_hidden_states`) tokenizes
// `[prefix | prompt]` with truncation=True to `max_sequence_length + start_idx -
// num_suffix_tokens` and then CONCATENATES the 5-token assistant suffix, so the
// suffix always survives and the total is exactly 512 + 34.
static int test_qwen_template_truncate() {
    const int prefix_len = 34;   // QWEN_IMAGE_TEMPLATE_DROP_TOKENS
    const int suffix_len = 5;    // "<|im_end|>\n<|im_start|>assistant\n"
    const int max        = 512 + 34;

    // A ~3000-token template: 34 prefix tokens, a very long prompt, 5 suffix tokens.
    std::vector<int32_t> toks;
    for (int i = 0; i < prefix_len; i++) toks.push_back(1000 + i);
    for (int i = 0; i < 3000 - prefix_len - suffix_len; i++) toks.push_back(5000 + i);
    for (int i = 0; i < suffix_len; i++) toks.push_back(9000 + i);
    const size_t n_before = toks.size();

    qwen_template_truncate(toks, prefix_len, suffix_len, max);

    TEST_ASSERT(n_before == 3000, "fixture should start at 3000 tokens");
    TEST_ASSERT((int)toks.size() == max, "truncated stream should be exactly max tokens long");
    for (int i = 0; i < prefix_len; i++) {
        TEST_ASSERT(toks[i] == 1000 + i, "template prefix tokens must be preserved verbatim");
    }
    for (int i = 0; i < suffix_len; i++) {
        TEST_ASSERT(toks[max - suffix_len + i] == 9000 + i,
            "assistant suffix tokens must always be kept as the tail");
    }
    // Only the PROMPT is cut, and it is cut from the END (the head of the prompt survives).
    for (int i = 0; i < max - prefix_len - suffix_len; i++) {
        TEST_ASSERT(toks[prefix_len + i] == 5000 + i, "prompt must be truncated from the tail");
    }

    // Short streams are untouched.
    std::vector<int32_t> shortv;
    for (int i = 0; i < 100; i++) shortv.push_back(i);
    qwen_template_truncate(shortv, prefix_len, suffix_len, max);
    TEST_ASSERT(shortv.size() == 100, "a stream under the cap must not be modified");
    TEST_ASSERT(shortv[0] == 0 && shortv[99] == 99, "a stream under the cap must not be reordered");

    // Exactly at the cap: untouched.
    std::vector<int32_t> exact;
    for (int i = 0; i < max; i++) exact.push_back(i);
    qwen_template_truncate(exact, prefix_len, suffix_len, max);
    TEST_ASSERT((int)exact.size() == max, "a stream exactly at the cap must not be modified");
    TEST_ASSERT(exact[0] == 0 && exact[max - 1] == max - 1, "a stream at the cap must not be reordered");

    // Degenerate cap smaller than prefix+suffix: keep the tail so the suffix survives.
    std::vector<int32_t> tiny;
    for (int i = 0; i < 100; i++) tiny.push_back(i);
    qwen_template_truncate(tiny, prefix_len, suffix_len, 4);
    TEST_ASSERT(tiny.size() == 4, "degenerate cap should still produce exactly `max` tokens");
    TEST_ASSERT(tiny[3] == 99, "degenerate cap must keep the tail (the suffix)");

    // A zero/negative cap disables truncation rather than emptying the stream.
    std::vector<int32_t> uncapped;
    for (int i = 0; i < 10; i++) uncapped.push_back(i);
    qwen_template_truncate(uncapped, prefix_len, suffix_len, 0);
    TEST_ASSERT(uncapped.size() == 10, "a non-positive cap must be a no-op");

    TEST_PASS("test_qwen_template_truncate");
    return 0;
}

// Krea-2 grounding downscale: area (box) averaging, downscale-only.
static int test_krea2_area_downscale() {
    // 4x2 RGB ramp, one distinct value per pixel per channel.
    unsigned char src[4 * 2 * 3];
    for (int i = 0; i < 8; i++) {
        src[i * 3 + 0] = (unsigned char)(i * 10);
        src[i * 3 + 1] = (unsigned char)(i * 10 + 1);
        src[i * 3 + 2] = (unsigned char)(i * 10 + 2);
    }

    // Already inside the cap: untouched, and `dst` stays empty so the caller
    // knows to keep the source pixels.
    {
        std::vector<unsigned char> dst;
        int w = 0, h = 0;
        krea2_area_downscale_rgb(src, 4, 2, dst, w, h, 8);
        TEST_ASSERT(w == 4 && h == 2, "a small image must not be resized");
        TEST_ASSERT(dst.empty(), "a pass-through must not allocate a destination");
        krea2_area_downscale_rgb(src, 4, 2, dst, w, h, 0);
        TEST_ASSERT(w == 4 && h == 2 && dst.empty(), "grounding_px 0 means native resolution");
    }

    // 4x2 -> 2x1 at cap 2: every output pixel is the exact mean of its 2x2 box.
    {
        std::vector<unsigned char> dst;
        int w = 0, h = 0;
        krea2_area_downscale_rgb(src, 4, 2, dst, w, h, 2);
        TEST_ASSERT(w == 2 && h == 1, "4x2 capped at 2 must become 2x1");
        TEST_ASSERT(dst.size() == (size_t)2 * 1 * 3, "downscaled buffer has the wrong size");
        // left box  = pixels 0,1,4,5 -> R mean of (0,10,40,50) = 25
        // right box = pixels 2,3,6,7 -> R mean of (20,30,60,70) = 45
        TEST_ASSERT(dst[0] == 25, "left box red channel is not the box mean");
        TEST_ASSERT(dst[1] == 26, "left box green channel is not the box mean");
        TEST_ASSERT(dst[3] == 45, "right box red channel is not the box mean");
    }

    // Aspect ratio is preserved and only the longest side is capped.
    {
        std::vector<unsigned char> big((size_t)1000 * 500 * 3, 128);
        std::vector<unsigned char> dst;
        int w = 0, h = 0;
        krea2_area_downscale_rgb(big.data(), 1000, 500, dst, w, h, 768);
        TEST_ASSERT(w == 768 && h == 384, "grounding downscale must preserve the aspect ratio");
        TEST_ASSERT(dst[0] == 128 && dst.back() == 128, "a constant image must stay constant");
    }

    TEST_PASS("test_krea2_area_downscale");
    return 0;
}

// Krea-2 grounded pre-flight arithmetic: visual-token count and row estimate.
// Pure arithmetic -- no model, no images, no vision tower.
// ---------------------------------------------------------------------------
// Krea-2 in-context reference FIT GEOMETRY (weight-free, GPU-free).
//
// This is the one step of the reference path whose failure mode is silent: a
// wrong (nw, nh) still yields a correctly-SHAPED reference token grid, so the
// DiT accepts it, the parity gate never sees it (its reference latents are
// synthetic), and only the rendered image is wrong. Every row below is computed
// BY HAND from the note's formulas in the comment beside it.
//
//   sc = min(px_h/ih, px_w/iw)
//   (A) ih*sc >= 0.92*px_h AND iw*sc >= 0.92*px_w:
//         s  = max(px_h/ih, px_w/iw);  crop = min(ih, round(px_h/s)) x
//              min(iw, round(px_w/s));  (nw, nh) = (px_w, px_h)
//   (B) otherwise:
//         nh = min(max(16, floor(ih*sc/16)*16), max(16, floor(px_h/16)*16))
//         nw = min(max(16, floor(iw*sc/16)*16), max(16, floor(px_w/16)*16))
//         crop = min(ih, max(1, round(nh/sc))) x min(iw, max(1, round(nw/sc)))
//   crop is CENTERED: x0 = (iw - crop_w)/2, y0 = (ih - crop_h)/2.
//
// Every scale below is a power of two or an exact ratio so the double arithmetic
// has no rounding ambiguity to hide behind.
// ---------------------------------------------------------------------------
static int test_krea2_fit_geometry() {
    struct krea2_fit_geometry g;

    // Degenerate requests are refused, not clamped.
    TEST_ASSERT(!krea2_fit_reference_geometry(0, 100, 1024, 1024, &g), "zero width must be refused");
    TEST_ASSERT(!krea2_fit_reference_geometry(100, 0, 1024, 1024, &g), "zero height must be refused");
    TEST_ASSERT(!krea2_fit_reference_geometry(100, 100, 8, 1024, &g), "a sub-16px target must be refused");
    TEST_ASSERT(!krea2_fit_reference_geometry(100, 100, 1024, 8, &g), "a sub-16px target must be refused");
    TEST_ASSERT(!krea2_fit_reference_geometry(100, 100, 1024, 1024, nullptr), "a null out must be refused");

    // --- (A) exact match: 1024x1024 reference, 1024x1024 target -------------
    // sc = min(1, 1) = 1; 1024 >= 942.08 on both axes -> branch A.
    // s = 1; crop = min(1024, round(1024/1)) = 1024 on both axes; nw/nh = 1024.
    TEST_ASSERT(krea2_fit_reference_geometry(1024, 1024, 1024, 1024, &g), "exact match must fit");
    TEST_ASSERT(g.branch_a, "an exact-AR match takes branch A");
    TEST_ASSERT(g.nw == 1024 && g.nh == 1024, "exact match keeps the target size");
    TEST_ASSERT(g.crop_w == 1024 && g.crop_h == 1024, "exact match crops nothing");
    TEST_ASSERT(g.crop_x == 0 && g.crop_y == 0, "exact match crop origin is 0,0");

    // --- (A) reference LARGER than the target, same AR ----------------------
    // 2048x2048 -> 1024x1024 target. sc = 0.5; 2048*0.5 = 1024 >= 942.08 -> A.
    // s = 0.5; crop = min(2048, round(1024/0.5) = 2048) = 2048 (the whole
    // image), then a straight 2:1 downscale to 1024x1024.
    TEST_ASSERT(krea2_fit_reference_geometry(2048, 2048, 1024, 1024, &g), "large ref must fit");
    TEST_ASSERT(g.branch_a, "a larger same-AR reference takes branch A");
    TEST_ASSERT(g.nw == 1024 && g.nh == 1024, "a larger reference is fitted DOWN to the target");
    TEST_ASSERT(g.crop_w == 2048 && g.crop_h == 2048, "a larger same-AR reference is not cropped");
    TEST_ASSERT(g.crop_x == 0 && g.crop_y == 0, "no crop offset for a same-AR reference");

    // --- (A) reference SMALLER than the target, same AR ---------------------
    // 512x512 -> 1024x1024 target. sc = 2; 512*2 = 1024 >= 942.08 -> A.
    // s = 2; crop = min(512, round(1024/2) = 512) = 512; upscaled to 1024x1024.
    // The reference grid still equals the target grid, so the RoPE offsets are 0
    // -- "smaller reference" does NOT by itself produce a fractional offset.
    TEST_ASSERT(krea2_fit_reference_geometry(512, 512, 1024, 1024, &g), "small ref must fit");
    TEST_ASSERT(g.branch_a, "a smaller same-AR reference takes branch A");
    TEST_ASSERT(g.nw == 1024 && g.nh == 1024, "a smaller reference is UPSCALED to the target");
    TEST_ASSERT(g.crop_w == 512 && g.crop_h == 512, "a smaller same-AR reference is not cropped");

    // --- (A) mild AR mismatch, INSIDE the 8% tolerance ----------------------
    // 1024x960 -> 1024x1024. sc = min(1024/960 = 1.06667, 1024/1024 = 1) = 1.
    //   ih*sc = 960 >= 0.92*1024 = 942.08  OK
    //   iw*sc = 1024 >= 942.08             OK   -> branch A
    // s = max(1.06667, 1) = 1.06667 = 1024/960.
    //   crop_h = min(960,  round(1024 / (1024/960)) = 960) = 960
    //   crop_w = min(1024, round(960)) = 960          -> a real center crop
    //   crop_x = (1024 - 960)/2 = 32,  crop_y = (960 - 960)/2 = 0
    TEST_ASSERT(krea2_fit_reference_geometry(1024, 960, 1024, 1024, &g), "near-AR must fit");
    TEST_ASSERT(g.branch_a, "960/1024 = 93.75% is inside the 92% tolerance -> branch A");
    TEST_ASSERT(g.nw == 1024 && g.nh == 1024, "branch A always lands on the target size");
    TEST_ASSERT(g.crop_w == 960 && g.crop_h == 960, "branch A center-crops to the fill scale");
    TEST_ASSERT(g.crop_x == 32 && g.crop_y == 0, "branch A crop must be CENTERED");

    // --- (B) the same shape, just OUTSIDE the tolerance ---------------------
    // 1024x900 -> 1024x1024. sc = min(1024/900 = 1.13778, 1) = 1.
    //   ih*sc = 900 < 942.08  -> branch B
    // nh = min(max(16, floor(900/16)*16 = 896), floor(1024/16)*16 = 1024) = 896
    // nw = min(max(16, floor(1024/16)*16 = 1024), 1024)                   = 1024
    // crop_h = min(900,  round(896/1)  = 896)  = 896,  crop_y = (900-896)/2 = 2
    // crop_w = min(1024, round(1024/1) = 1024) = 1024, crop_x = 0
    // crop == (nw, nh) exactly, so the resize is SKIPPED (the trainer does the
    // same). Ref grid 64x56 against a 64x64 target -> off_h = 4.0, off_w = 0.
    TEST_ASSERT(krea2_fit_reference_geometry(1024, 900, 1024, 1024, &g), "off-AR must fit");
    TEST_ASSERT(!g.branch_a, "900/1024 = 87.9% is outside the 92% tolerance -> branch B");
    TEST_ASSERT(g.nw == 1024 && g.nh == 896, "branch B floors the fitted size to whole tokens");
    TEST_ASSERT(g.crop_w == 1024 && g.crop_h == 896, "branch B crops to grid");
    TEST_ASSERT(g.crop_x == 0 && g.crop_y == 2, "branch B crop must be CENTERED");
    TEST_ASSERT(g.nw % 16 == 0 && g.nh % 16 == 0, "branch B must land on whole tokens");

    // --- (B) PORTRAIT reference on a LANDSCAPE target -----------------------
    // 512x1024 reference, 1024x512 target. sc = min(512/1024 = 0.5,
    // 1024/512 = 2) = 0.5.
    //   ih*sc = 512 >= 0.92*512 = 471.04   OK
    //   iw*sc = 256 <  0.92*1024 = 942.08  -> branch B
    // nh = min(max(16, floor(512/16)*16 = 512), floor(512/16)*16 = 512) = 512
    // nw = min(max(16, floor(256/16)*16 = 256), floor(1024/16)*16 = 1024) = 256
    // crop_h = min(1024, round(512/0.5) = 1024) = 1024  (whole image)
    // crop_w = min(512,  round(256/0.5) = 512)  = 512   (whole image)
    // Ref grid 16x32 tokens against a 64x32 target -> off_w = (64-16)/2 = 24,
    // off_h = 0: the portrait reference is centered horizontally in the frame.
    TEST_ASSERT(krea2_fit_reference_geometry(512, 1024, 1024, 512, &g), "portrait-on-landscape must fit");
    TEST_ASSERT(!g.branch_a, "a 2:1 vs 1:2 mismatch is branch B");
    TEST_ASSERT(g.nw == 256 && g.nh == 512, "the portrait reference keeps its aspect ratio");
    TEST_ASSERT(g.crop_w == 512 && g.crop_h == 1024, "a full-height portrait needs no crop");
    TEST_ASSERT(g.crop_x == 0 && g.crop_y == 0, "no crop offset when nothing is cropped");

    // --- (B) NON-multiple-of-16 source, fractional offset -------------------
    // 512x300 reference, 1024x1024 target. sc = min(1024/300 = 3.41333,
    // 1024/512 = 2) = 2.
    //   ih*sc = 600 < 942.08 -> branch B
    // nh = min(max(16, floor(600/16)*16 = 592), 1024) = 592
    // nw = min(max(16, floor(1024/16)*16 = 1024), 1024) = 1024
    // crop_h = min(300, round(592/2) = 296) = 296,  crop_y = (300-296)/2 = 2
    // crop_w = min(512, round(1024/2) = 512) = 512, crop_x = 0
    // Ref grid 64x37 against a 64x64 target -> off_h = (64-37)/2 = 13.5, which
    // is exactly the HALF-INTEGER RoPE offset the reference stream is built for.
    TEST_ASSERT(krea2_fit_reference_geometry(512, 300, 1024, 1024, &g), "odd-size source must fit");
    TEST_ASSERT(!g.branch_a, "512x300 on a square target is branch B");
    TEST_ASSERT(g.nw == 1024 && g.nh == 592, "the /16 floor must drop the 8 leftover pixels");
    TEST_ASSERT(g.crop_w == 512 && g.crop_h == 296, "crop-to-grid must trim the source to round(nh/sc)");
    TEST_ASSERT(g.crop_x == 0 && g.crop_y == 2, "crop-to-grid must be CENTERED");
    TEST_ASSERT((g.nh / 16) == 37, "the reference token grid must be 37 rows");
    TEST_ASSERT(((1024 / 16) - (g.nh / 16)) % 2 == 1,
                "this row exists to exercise a HALF-INTEGER RoPE offset");

    // --- (B) crop-to-grid ROUNDS, it does not truncate ----------------------
    // 1200x700 reference (a 12:7 photo, neither side a multiple of 16),
    // 1024x1024 target. sc = min(1024/700 = 1.46286, 1024/1200 = 0.853333)
    //          = 0.853333.
    //   ih*sc = 597.33 < 942.08 -> branch B
    // nh = min(max(16, floor(597.33/16)*16 = 592), 1024) = 592
    // nw = min(max(16, floor(1024/16)*16 = 1024), 1024)  = 1024
    // crop_h = min(700, round(592/0.853333 = 693.75) = 694) = 694
    //          -> crop_y = (700 - 694)/2 = 3
    // crop_w = min(1200, round(1024/0.853333 = 1200) = 1200) = 1200, crop_x = 0
    //
    // 693.75 is the point of this row: `round` gives 694 and a truncating
    // implementation gives 693, and a one-pixel crop error is invisible in every
    // shape the DiT sees. Ref grid 64x37 on a 64x64 target -> off_h = 13.5.
    TEST_ASSERT(krea2_fit_reference_geometry(1200, 700, 1024, 1024, &g), "12:7 photo must fit");
    TEST_ASSERT(!g.branch_a, "700/1200 vs a square target is branch B");
    TEST_ASSERT(g.nw == 1024 && g.nh == 592, "12:7 fitted size must be 1024x592");
    TEST_ASSERT(g.crop_h == 694, "crop-to-grid must ROUND 693.75 up to 694, not truncate to 693");
    TEST_ASSERT(g.crop_w == 1200, "the saturating axis needs no crop");
    TEST_ASSERT(g.crop_x == 0 && g.crop_y == 3, "the crop must be CENTERED on the odd remainder");

    // --- the 4x5-on-8x8 parity case does NOT come from this function --------
    // The c2 parity case (a 4x5 reference grid on an 8x8 target, off_w = 1.5)
    // would need nw = 80, nh = 64 against a 128x128 target. `fit` cannot produce
    // it: the axis that sets `sc` always lands on the target's /16-floored size,
    // so ONE axis always saturates. Pinned here so nobody "fixes" the oracle to
    // match the fitter -- c2's reference latent is synthetic by necessity.
    TEST_ASSERT(krea2_fit_reference_geometry(160, 128, 128, 128, &g), "128px target must fit");
    TEST_ASSERT(g.nw == 128 || g.nh == 128, "one axis always saturates at the /16-floored target");

    TEST_PASS("test_krea2_fit_geometry");
    return 0;
}

// The resample+quantise path must be exact on a flat-colour image: every output
// pixel is a normalized convex combination of identical inputs, so any channel
// swap, stride slip or unnormalized weight shows up immediately. Weight-free.
static int test_krea2_resample_flat_colour() {
    const unsigned char R = 200, G = 50, B = 120;
    const int sw = 300, sh = 200;
    std::vector<unsigned char> src((size_t)sw * sh * 3);
    for (size_t i = 0; i < (size_t)sw * sh; i++) {
        src[i * 3 + 0] = R; src[i * 3 + 1] = G; src[i * 3 + 2] = B;
    }

    // Downscale, upscale and a same-size pass: all three must be exact.
    const int cases[3][2] = { { 128, 96 }, { 640, 480 }, { 300, 200 } };
    for (int c = 0; c < 3; c++) {
        const int dw = cases[c][0], dh = cases[c][1];
        std::vector<unsigned char> dst;
        krea2_resample_rgb_aa(src.data(), sw, sh, dst, dw, dh);
        TEST_ASSERT(dst.size() == (size_t)dw * dh * 3, "resample produced the wrong buffer size");
        for (size_t i = 0; i < (size_t)dw * dh; i++) {
            TEST_ASSERT(dst[i * 3 + 0] == R, "resample did not preserve a flat R channel");
            TEST_ASSERT(dst[i * 3 + 1] == G, "resample did not preserve a flat G channel");
            TEST_ASSERT(dst[i * 3 + 2] == B, "resample did not preserve a flat B channel");
        }
    }

    // A horizontal two-tone split must stay horizontal: catches a transposed
    // pass, which a flat image cannot see.
    {
        std::vector<unsigned char> split((size_t)sw * sh * 3, 0);
        for (int y = 0; y < sh; y++) {
            const unsigned char v = (y < sh / 2) ? 0 : 255;
            for (int x = 0; x < sw; x++) {
                split[((size_t)y * sw + x) * 3 + 0] = v;
                split[((size_t)y * sw + x) * 3 + 1] = v;
                split[((size_t)y * sw + x) * 3 + 2] = v;
            }
        }
        std::vector<unsigned char> dst;
        krea2_resample_rgb_aa(split.data(), sw, sh, dst, 100, 100);
        TEST_ASSERT(dst[(size_t)(10 * 100 + 50) * 3] == 0, "top half must stay dark");
        TEST_ASSERT(dst[(size_t)(90 * 100 + 50) * 3] == 255, "bottom half must stay light");
        TEST_ASSERT(dst[(size_t)(10 * 100 + 5) * 3] == dst[(size_t)(10 * 100 + 95) * 3],
                    "a horizontal split must be constant along a row");
    }

    TEST_PASS("test_krea2_resample_flat_colour");
    return 0;
}

// The TRAINING square fit is a different decision from the reference fit above:
// there is no target aspect ratio to match and no /16 token snapping -- the
// short side becomes the training resolution and the long side is centre-
// cropped away. Splitting the pure decision out (the way
// krea2_fit_reference_geometry was) is what makes it assertable without a VAE:
// a wrong crop rect produces a correctly-SHAPED latent holding the wrong pixels,
// which every downstream shape check passes. Weight-free.
static int test_krea2_train_fit_square() {
    struct krea2_train_fit_geometry g = {};

    // Refusals.
    TEST_ASSERT(!krea2_train_fit_square(0, 100, 256, &g), "zero width must be refused");
    TEST_ASSERT(!krea2_train_fit_square(100, 0, 256, &g), "zero height must be refused");
    TEST_ASSERT(!krea2_train_fit_square(100, 100, 8, &g), "a sub-16px resolution must be refused");
    TEST_ASSERT(!krea2_train_fit_square(100, 100, 256, nullptr), "a null out must be refused");

    // The brief's row: 640x480 at res 256 -> crop (80, 0, 480, 480), then 256.
    TEST_ASSERT(krea2_train_fit_square(640, 480, 256, &g), "640x480 must fit");
    TEST_ASSERT(g.crop_x == 80 && g.crop_y == 0, "landscape crop must be centred horizontally");
    TEST_ASSERT(g.crop_w == 480 && g.crop_h == 480, "the crop must be the short side, squared");
    TEST_ASSERT(g.res == 256, "the resample target is the requested resolution");

    // Portrait is the same decision on the other axis.
    TEST_ASSERT(krea2_train_fit_square(480, 640, 256, &g), "480x640 must fit");
    TEST_ASSERT(g.crop_x == 0 && g.crop_y == 80, "portrait crop must be centred vertically");
    TEST_ASSERT(g.crop_w == 480 && g.crop_h == 480, "the crop must be the short side, squared");

    // Already square: no crop at all, whatever the resolution.
    TEST_ASSERT(krea2_train_fit_square(512, 512, 512, &g), "512x512 must fit");
    TEST_ASSERT(g.crop_x == 0 && g.crop_y == 0 && g.crop_w == 512 && g.crop_h == 512,
                "a square source is not cropped");

    // Odd overhang: the extra pixel goes to the RIGHT/BOTTOM (floor division),
    // matching krea2_fit_reference_geometry's centring.
    TEST_ASSERT(krea2_train_fit_square(301, 200, 128, &g), "301x200 must fit");
    TEST_ASSERT(g.crop_x == 50 && g.crop_w == 200 && g.crop_h == 200 && g.crop_y == 0,
                "an odd overhang floors the left offset");

    // Upscaling is allowed: a source smaller than `res` still crops to its own
    // short side and is resampled UP.
    TEST_ASSERT(krea2_train_fit_square(300, 260, 512, &g), "a small source must still fit");
    TEST_ASSERT(g.crop_w == 260 && g.crop_h == 260 && g.res == 512, "small source crops to 260, resamples to 512");

    // And the pixel path: a flat colour must survive crop+resample exactly.
    {
        const unsigned char R = 17, G = 200, B = 99;
        const int sw = 640, sh = 480;
        std::vector<unsigned char> src((size_t)sw * sh * 3);
        for (size_t i = 0; i < (size_t)sw * sh; i++) {
            src[i * 3 + 0] = R; src[i * 3 + 1] = G; src[i * 3 + 2] = B;
        }
        std::vector<unsigned char> dst;
        TEST_ASSERT(krea2_train_fit_square_rgb(src.data(), sw, sh, 256, dst),
                    "the flat-colour fit must succeed");
        TEST_ASSERT(dst.size() == (size_t)256 * 256 * 3, "fit must produce res*res*3 bytes");
        for (size_t i = 0; i < (size_t)256 * 256; i++) {
            TEST_ASSERT(dst[i * 3 + 0] == R && dst[i * 3 + 1] == G && dst[i * 3 + 2] == B,
                        "crop+resample did not preserve a flat colour exactly");
        }
    }

    // A vertical gradient survives the crop as a gradient (catches a transposed
    // or mis-strided crop, which a flat image cannot see).
    {
        const int sw = 640, sh = 480;
        std::vector<unsigned char> src((size_t)sw * sh * 3);
        for (int y = 0; y < sh; y++) {
            const unsigned char v = (unsigned char)((y * 255) / (sh - 1));
            for (int x = 0; x < sw; x++) {
                unsigned char * p = src.data() + ((size_t)y * sw + x) * 3;
                p[0] = v; p[1] = v; p[2] = v;
            }
        }
        std::vector<unsigned char> dst;
        TEST_ASSERT(krea2_train_fit_square_rgb(src.data(), sw, sh, 256, dst),
                    "the gradient fit must succeed");
        TEST_ASSERT(dst[(size_t)(2 * 256 + 128) * 3] < dst[(size_t)(253 * 256 + 128) * 3],
                    "the vertical gradient must stay vertical and increasing");
        TEST_ASSERT(dst[(size_t)(100 * 256 + 3) * 3] == dst[(size_t)(100 * 256 + 250) * 3],
                    "a vertical gradient must be constant along a row");
    }

    TEST_PASS("test_krea2_train_fit_square");
    return 0;
}

// Aspect-ratio bucketing: the bucket SET and the assignment of an image to it.
// Both are pure integer/log arithmetic, so this is weight-free. The assertions
// pin a specific index for a specific input ratio on purpose: an assertion that
// only checked "the index is in range" would pass on a stub that always
// returns 0, which is exactly the kind of test this repo has been bitten by.
static int test_krea2_train_buckets() {
    struct krea2_train_bucket b[8]; int n = 0;
    TEST_ASSERT(krea2_train_buckets(512, b, &n), "the 512 bucket set must resolve");
    TEST_ASSERT(n == 7, "there are exactly seven buckets");

    // Exact set, in this order.
    const int want[7][2] = {{512,512},{448,576},{576,448},{384,640},{640,384},{384,688},{688,384}};
    for (int i = 0; i < 7; i++) {
        TEST_ASSERT(b[i].w == want[i][0] && b[i].h == want[i][1], "unexpected bucket dimensions");
        // VAE stride 8 x patch_size 2: a side off the /16 grid yields a partial patch.
        TEST_ASSERT(b[i].w % 16 == 0 && b[i].h % 16 == 0, "every bucket side must be a multiple of 16");
    }

    TEST_ASSERT(n == krea2_train_bucket_count(), "reported capacity must match the set");
    // Explicit legacy plans keep the original five dimensions and assignments.
    TEST_ASSERT(krea2_train_pick_bucket(768, 1376, b, 5) == 3,
                "an explicit legacy set retains its original portrait assignment");
    TEST_ASSERT(krea2_train_pick_bucket(1376, 768, b, 5) == 4,
                "an explicit legacy set retains its original landscape assignment");

    // Refusals on the set builder.
    TEST_ASSERT(!krea2_train_buckets(512, nullptr, &n), "a null out must be refused");
    TEST_ASSERT(!krea2_train_buckets(512, b, nullptr), "a null count must be refused");
    TEST_ASSERT(!krea2_train_buckets(500, b, &n), "a resolution off the /16 grid must be refused");
    TEST_ASSERT(!krea2_train_buckets(528, b, &n), "a res that is /16 but not /32 cannot scale the set exactly");
    TEST_ASSERT(!krea2_train_buckets(0, b, &n), "a zero resolution must be refused");

    // A square image takes the square bucket; portrait/landscape ratios take theirs.
    TEST_ASSERT(krea2_train_pick_bucket(1024, 1024, b, n) == 0, "1.000 -> 512x512");
    TEST_ASSERT(krea2_train_pick_bucket( 768, 1376, b, n) == 5, "0.558 -> 384x688");
    TEST_ASSERT(krea2_train_pick_bucket(1376,  768, b, n) == 6, "1.792 -> 688x384");
    // 3:2 sits between 1.286 and 1.667, but NEARER 1.667 in log space
    // (|log1.5-log1.667| = 0.105 vs |log1.5-log1.286| = 0.154).
    TEST_ASSERT(krea2_train_pick_bucket(1248,  832, b, n) == 4, "1.500 -> 640x384");
    TEST_ASSERT(krea2_train_pick_bucket( 832, 1248, b, n) == 3, "0.667 -> 384x640");
    TEST_ASSERT(krea2_train_pick_bucket(1184,  896, b, n) == 2, "1.321 -> 576x448");
    TEST_ASSERT(krea2_train_pick_bucket( 896, 1184, b, n) == 1, "0.757 -> 448x576");

    // Extremes clamp to the nearest bucket rather than failing.
    TEST_ASSERT(krea2_train_pick_bucket(4000, 100, b, n) == 6, "an extreme panorama clamps to 688x384");
    TEST_ASSERT(krea2_train_pick_bucket(100, 4000, b, n) == 5, "an extreme portrait clamps to 384x688");

    // Bad input.
    TEST_ASSERT(krea2_train_pick_bucket(0, 100, b, n) == -1, "zero width must be refused");
    TEST_ASSERT(krea2_train_pick_bucket(100, 0, b, n) == -1, "zero height must be refused");
    TEST_ASSERT(krea2_train_pick_bucket(100, 100, nullptr, n) == -1, "a null set must be refused");
    TEST_ASSERT(krea2_train_pick_bucket(100, 100, b, 0) == -1, "an empty set must be refused");

    // The set scales with the resolution and stays on the /16 grid.
    TEST_ASSERT(krea2_train_buckets(1024, b, &n) && n == 7, "the 1024 bucket set must resolve");
    TEST_ASSERT(b[0].w == 1024 && b[0].h == 1024, "the square bucket scales to the resolution");
    TEST_ASSERT(b[3].w == 768 && b[3].h == 1280, "the tall bucket scales to the resolution");
    for (int i = 0; i < 7; i++) {
        TEST_ASSERT(b[i].w % 16 == 0 && b[i].h % 16 == 0, "scaled bucket sides must stay on the /16 grid");
    }

    TEST_ASSERT(b[5].w == 768 && b[5].h == 1376, "1024 preserves the native plate size");
    TEST_ASSERT(krea2_train_buckets(256, b, &n), "256 bucket set must resolve");
    TEST_ASSERT(b[5].w == 192 && b[5].h == 352, "256 rounds the appended bucket to /16");
    TEST_ASSERT(krea2_train_pick_bucket(768, 1376, b, n) == 5, "256 still picks the closer portrait");

    // The public server accepts64..2048 on a /16 grid. A bucket set may
    // only resolve when ALL sides have complete VAE/DiT patches. Rejected
    // resolutions keep using the server's existing square fallback.
    for (int res = 64; res <= 2048; res += 16) {
        const bool ok = krea2_train_buckets(res, b, &n);
        TEST_ASSERT(ok == (res % 128 == 0), "only exact legacy patch grids may be bucketed");
        if (ok) {
            for (int i = 0; i < n; ++i) {
                TEST_ASSERT(b[i].w > 0 && b[i].h > 0 && b[i].w % 16 == 0 && b[i].h % 16 == 0,
                            "every supported resolution must produce complete patches");
            }
        }
    }

    TEST_PASS("test_krea2_train_buckets");
    return 0;
}

// The bucketed fit: pick a bucket, resize to COVER it, centre-crop the overhang.
// This is the decision that keeps a character plate's head. A wrong crop rect
// still produces a correctly-SHAPED latent holding the wrong pixels, so nothing
// downstream can catch it -- it has to be pinned here.
static int test_krea2_train_fit_bucket() {
    struct krea2_train_fit_geometry g = {}; int bi = -1;

    // Refusals.
    TEST_ASSERT(!krea2_train_fit_bucket(0, 100, 512, &g, &bi), "zero width must be refused");
    TEST_ASSERT(!krea2_train_fit_bucket(100, 0, 512, &g, &bi), "zero height must be refused");
    TEST_ASSERT(!krea2_train_fit_bucket(100, 100, 512, nullptr, &bi), "a null out must be refused");
    TEST_ASSERT(!krea2_train_fit_bucket(100, 100, 500, &g, &bi), "a bad resolution must be refused");

    // Exact train2 plate ratio: head/feet and landscape edge details survive.
    TEST_ASSERT(krea2_train_fit_bucket(768, 1376, 512, &g, &bi), "768x1376 must fit");
    TEST_ASSERT(bi == 5 && g.res_w == 384 && g.res_h == 688, "portrait uses the appended bucket");
    TEST_ASSERT(g.crop_w == 768 && g.crop_h == 1376 && g.crop_x == 0 && g.crop_y == 0,
                "portrait must keep the entire source, including head and feet");
    TEST_ASSERT(g.res == 0, "non-square geometry has no square alias");
    TEST_ASSERT(krea2_train_fit_bucket(1376, 768, 512, &g, &bi), "1376x768 must fit");
    TEST_ASSERT(bi == 6 && g.res_w == 688 && g.res_h == 384, "landscape uses the appended bucket");
    TEST_ASSERT(g.crop_w == 1376 && g.crop_h == 768 && g.crop_x == 0 && g.crop_y == 0,
                "landscape must keep the entire source");

    // Square in, square out, and the crop is the whole image.
    TEST_ASSERT(krea2_train_fit_bucket(1024, 1024, 512, &g, &bi), "1024x1024 must fit");
    TEST_ASSERT(bi == 0 && g.res_w == 512 && g.res_h == 512, "1.000 lands in the square bucket");
    TEST_ASSERT(g.crop_w == 1024 && g.crop_h == 1024 && g.crop_x == 0 && g.crop_y == 0,
                "a square source is not cropped");
    TEST_ASSERT(g.res == 512, "the square bucket keeps the square alias populated");

    // Crop rect always inside the source.
    TEST_ASSERT(g.crop_x >= 0 && g.crop_y >= 0, "the crop origin must be inside the source");
    TEST_ASSERT(g.crop_x + g.crop_w <= 1024 && g.crop_y + g.crop_h <= 1024,
                "the crop must not run past the source");

    // Every bucket, every extreme: the crop rect must stay inside the source.
    {
        const int cases[8][2] = {{4000,100},{100,4000},{1248,832},{832,1248},
                                 {1184,896},{896,1184},{37,41},{4096,4096}};
        for (int c = 0; c < 8; c++) {
            const int iw = cases[c][0], ih = cases[c][1];
            TEST_ASSERT(krea2_train_fit_bucket(iw, ih, 512, &g, &bi), "every case must fit");
            TEST_ASSERT(bi >= 0 && bi < 7, "the bucket index must be in range");
            TEST_ASSERT(g.crop_w > 0 && g.crop_h > 0, "the crop must be non-empty");
            TEST_ASSERT(g.crop_x >= 0 && g.crop_y >= 0 &&
                        g.crop_x + g.crop_w <= iw && g.crop_y + g.crop_h <= ih,
                        "the crop rect must stay inside the source");
            TEST_ASSERT(g.res_w % 16 == 0 && g.res_h % 16 == 0, "the target must stay on the /16 grid");
        }
    }

    // The square fit keeps working and now populates the same fields coherently.
    TEST_ASSERT(krea2_train_fit_square(640, 480, 256, &g), "the square fit must still work");
    TEST_ASSERT(g.res == 256 && g.res_w == 256 && g.res_h == 256,
                "the square fit must fill res_w/res_h to match res");

    // Pixel path: a flat colour must survive crop+resample into a non-square bucket exactly.
    {
        const unsigned char R = 17, G = 200, B = 99;
        const int sw = 768, sh = 1376;
        std::vector<unsigned char> src((size_t)sw * sh * 3);
        for (size_t i = 0; i < (size_t)sw * sh; i++) {
            src[i * 3 + 0] = R; src[i * 3 + 1] = G; src[i * 3 + 2] = B;
        }
        std::vector<unsigned char> dst;
        bi = -1;
        TEST_ASSERT(krea2_train_fit_bucket_rgb(src.data(), sw, sh, 512, dst, &bi),
                    "the flat-colour bucketed fit must succeed");
        TEST_ASSERT(bi == 5, "the pixel path must report the same bucket as the geometry");
        TEST_ASSERT(dst.size() == (size_t)384 * 688 * 3, "fit must produce res_w*res_h*3 bytes");
        for (size_t i = 0; i < (size_t)384 * 688; i++) {
            TEST_ASSERT(dst[i * 3 + 0] == R && dst[i * 3 + 1] == G && dst[i * 3 + 2] == B,
                        "crop+resample did not preserve a flat colour exactly");
        }
    }

    // A vertical gradient must stay vertical: catches a transposed or mis-strided
    // crop, which a flat image cannot see, and which a w/h swap would produce.
    {
        const int sw = 768, sh = 1376;
        std::vector<unsigned char> src((size_t)sw * sh * 3);
        for (int y = 0; y < sh; y++) {
            const unsigned char v = (unsigned char)((y * 255) / (sh - 1));
            for (int x = 0; x < sw; x++) {
                unsigned char * p = src.data() + ((size_t)y * sw + x) * 3;
                p[0] = v; p[1] = v; p[2] = v;
            }
        }
        std::vector<unsigned char> dst;
        TEST_ASSERT(krea2_train_fit_bucket_rgb(src.data(), sw, sh, 512, dst, nullptr),
                    "the gradient bucketed fit must succeed");
        TEST_ASSERT(dst.size() == (size_t)384 * 688 * 3, "fit must produce res_w*res_h*3 bytes");
        // Row stride is res_w (384), not res_h: indexing y*384 + x.
        TEST_ASSERT(dst[(size_t)(2 * 384 + 192) * 3] < dst[(size_t)(685 * 384 + 192) * 3],
                    "the vertical gradient must stay vertical and increasing");
        TEST_ASSERT(dst[(size_t)(100 * 384 + 3) * 3] == dst[(size_t)(100 * 384 + 380) * 3],
                    "a vertical gradient must be constant along a row");
    }

    // Features at the same edge distances as fine character accessories used to
    // disappear entirely in the old 48-pixel center crop. Test both orientations
    // through the real antialiased RGB path, not just the shape calculation.
    for (int landscape = 0; landscape < 2; ++landscape) {
        const int sw = landscape ? 1376 : 768, sh = landscape ? 768 : 1376;
        std::vector<unsigned char> src((size_t)sw * sh * 3, 0);
        for (int y = 0; y < sh; ++y) {
            for (int x = 0; x < sw; ++x) {
                const int axis = landscape ? x : y;
                const size_t off = ((size_t)y * sw + x) * 3;
                if (axis >= 22 && axis < 38) src[off] = 255;
                if (axis >= 1342 && axis < 1358) src[off + 1] = 255;
            }
        }
        std::vector<unsigned char> dst;
        TEST_ASSERT(krea2_train_fit_bucket_rgb(src.data(), sw, sh, 512, dst, &bi),
                    "edge-feature fit must succeed");
        const int dw = landscape ? 688 : 384;
        const size_t head = (landscape ? (size_t)192 * dw + 15 : (size_t)15 * dw + 192) * 3;
        const size_t foot = (landscape ? (size_t)192 * dw + 674 : (size_t)674 * dw + 192) * 3;
        TEST_ASSERT(dst[head] > 240 && dst[foot + 1] > 240,
                    "both near-edge content markers must survive the fit");
        TEST_ASSERT(dst[head + 1] < 8 && dst[foot] < 8,
                    "edge markers must stay in their respective positions");
    }

    TEST_PASS("test_krea2_train_fit_bucket");
    return 0;
}

static int test_krea2_grounded_row_estimate() {
    // The note's table for grounding_px = 768 (## Grounded encode).
    TEST_ASSERT(krea2_grounded_visual_tokens(768, 768, 768) == 576, "1:1 at 768px is 576 tokens");
    TEST_ASSERT(krea2_grounded_visual_tokens(1024, 1024, 768) == 576, "a larger 1:1 downscales to 576");
    TEST_ASSERT(krea2_grounded_visual_tokens(1024, 768, 768) == 432, "4:3 at 768px is 432 tokens");
    TEST_ASSERT(krea2_grounded_visual_tokens(1536, 1024, 768) == 384, "3:2 at 768px is 384 tokens");
    // 16:9 -> 768x432, and 432/32 = 13.5 rounds UP to 14 -> 448, so 24 * 14 = 336.
    // (The resolved-facts note's table says 312 for this row, from an arithmetic
    // slip -- "round(432/32) = 13". Both mtmd's std::round and transformers'
    // round_by_factor return 14 here, and matching mtmd is what this predicts.)
    TEST_ASSERT(krea2_grounded_visual_tokens(1920, 1080, 768) == 336, "16:9 at 768px is 336 tokens");

    // grounding_px is a cap, not a target: a small image is not upscaled.
    TEST_ASSERT(krea2_grounded_visual_tokens(320, 320, 768) == 100, "a small image must not be upscaled");
    // 0 (or negative) means no grounding cap at all.
    TEST_ASSERT(krea2_grounded_visual_tokens(1024, 1024, 0) == 1024, "grounding_px 0 means native");
    // mtmd's min_pixels bound (8192) lifts a tiny reference off the floor.
    TEST_ASSERT(krea2_grounded_visual_tokens(16, 16, 768) >= 8, "a tiny image must hit the min-pixels bound");
    TEST_ASSERT(krea2_grounded_visual_tokens(0, 100, 768) == 0, "a degenerate image contributes nothing");

    // Row estimate: text + per reference (visual tokens + the two vision markers).
    // These are the two sequences the parity oracle actually produces: a 7-token
    // prompt gives 34 + 7 + 5 = 46 text tokens, and 624 / 1202 total rows.
    {
        const int w[4] = { 768, 768, 768, 768 };
        const int h[4] = { 768, 768, 768, 768 };
        TEST_ASSERT(krea2_grounded_row_estimate(46, w, h, 1, 768) == 624, "one 768px reference is 624 rows");
        TEST_ASSERT(krea2_grounded_row_estimate(46, w, h, 2, 768) == 1202, "two 768px references are 1202 rows");
        TEST_ASSERT(krea2_grounded_row_estimate(46, w, h, 0, 768) == 46, "no reference is text only");
        // Four references plus the maximum text budget still fit the 4096-row
        // context the krea2 text encoder is pinned to; this is the combination
        // the caps are chosen around.
        TEST_ASSERT(krea2_grounded_row_estimate(546, w, h, 4, 768) <= 4096,
            "4 references at 768px plus a full-length prompt must fit n_ctx 4096");
        // ... and four LARGE references at the grounding_px ceiling do not
        // (1024x1024 -> 1024 visual tokens each), which is exactly the case the
        // pre-flight has to catch before any decode runs.
        const int big_w[4] = { 2048, 2048, 2048, 2048 };
        const int big_h[4] = { 2048, 2048, 2048, 2048 };
        TEST_ASSERT(krea2_grounded_visual_tokens(2048, 2048, 1024) == 1024,
            "a 2048px reference capped at 1024 is 1024 visual tokens");
        TEST_ASSERT(krea2_grounded_row_estimate(546, big_w, big_h, 4, 1024) > 4096,
            "4 references at 1024px must be caught by the pre-flight, not by decode");
        // The same four references at the default 768 cap DO fit -- the cap is
        // what keeps a 4-reference request serviceable.
        TEST_ASSERT(krea2_grounded_row_estimate(546, big_w, big_h, 4, 768) <= 4096,
            "4 references at the default 768 cap must fit");
    }

    TEST_PASS("test_krea2_grounded_row_estimate");
    return 0;
}

// ---------------------------------------------------------------------------
// Krea-2-Turbo TEXT CONDITIONING parity harness (model-gated).
//
// Compares the llama prompt path -- Qwen chat template -> Qwen3-VL-4B
// 12-tap encode -> text-fusion refiner -- against the fp32 CPU oracle written by
// tests/krea2-encoder-parity-ref.py, on the VALID tokens of the reference's
// padded [prefix | prompt | PAD... | suffix] layout.
//
//   1. python3 tests/krea2-encoder-parity-ref.py <dir>
//        -> ref_fused_text_apple.bin, ref_mask_apple.bin, ref_tokens_valid.txt,
//           meta.txt, prompt.txt   (needs torch + the HF Qwen3-VL-4B weights)
//   2. LLAMA_KREA2_BUNDLE_DIR=~/models/krea2-turbo/bundle \
//      LLAMA_KREA2_ENCODER_PARITY_DIR=<dir> build/bin/test-diffusion
//
// It runs BOTH prompt layouts in the same process (compacted, the production
// default, and the reference's padded one via LLAMA_KREA2_PAD=1), gates both
// against the oracle, and additionally requires the two to agree with each other
// -- neither layout can silently stop being exercised. The caller's
// LLAMA_KREA2_PAD is saved and restored.
//
// Both env vars unset -> skipped. Set but unusable -> FAILS (never silently
// skips: a parity gate that skips itself is not a gate).
// ---------------------------------------------------------------------------

static bool encpar_read_bin(const std::string & path, std::vector<float> & out, int64_t expect) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        fprintf(stderr, "  missing %s\n", path.c_str());
        return false;
    }
    fseek(f, 0, SEEK_END);
    long bytes = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (bytes != (long)(expect * (int64_t)sizeof(float))) {
        fprintf(stderr, "  %s: %ld bytes, expected %lld\n",
            path.c_str(), bytes, (long long)(expect * (int64_t)sizeof(float)));
        fclose(f);
        return false;
    }
    out.resize((size_t)expect);
    size_t got = fread(out.data(), sizeof(float), (size_t)expect, f);
    fclose(f);
    return got == (size_t)expect;
}

// ---------------------------------------------------------------------------
// The text-embedding cache key must cover the GROUNDED conditioning inputs.
//
// llama_diffusion_generate() caches encoded conditioning on the prompt and
// negative-prompt hashes. Three silent wrong renders follow if that is the whole
// key, all of them reachable on one resident context (two consecutive edit
// requests naming the same LoRA do not reload the model):
//
//   * same prompt, DIFFERENT references  -> request 2 renders request 1's
//     conditioning while the DiT carries request 2's pixels;
//   * same prompt, different grounding_px -> the new value is silently ignored;
//   * an edit, then a plain text-to-image with the same prompt -> the text-only
//     render reuses an embedding that SAW the previous caller's images.
//
// And one that predates references: a cfg<=1 render followed by a cfg>1 one
// reuses an entry with no unconditional stream and runs silently UNGUIDED.
//
// Keying (rather than clearing the cache on every set_reference_images) is what
// keeps a legitimate repeat -- same prompt, same references -- a cache HIT, so
// the last case below is as load-bearing as the differences.
//
// Weight-free: diffusion_conditioning_key() is pure.
static int test_diffusion_conditioning_key() {
    const int w[4] = {512, 512, 512, 512};
    const int h[4] = {512, 512, 512, 512};

    std::vector<unsigned char> a(64, 7), b(64, 7), c(64, 9), shorter(32, 7);
    const unsigned char * pa[2] = { a.data(), c.data() };
    const unsigned char * pb[2] = { b.data(), c.data() };
    const unsigned char * pc[2] = { c.data(), c.data() };
    size_t la[2] = { a.size(), c.size() };
    size_t ls[2] = { shorter.size(), c.size() };
    const unsigned char * ps[2] = { shorter.data(), c.data() };

    const size_t base = diffusion_conditioning_key(pa, la, w, h, 1, 768, false);

    // Same inputs, different buffers with the same CONTENT: a repeat must hit.
    TEST_ASSERT(diffusion_conditioning_key(pb, la, w, h, 1, 768, false) == base,
                "identical conditioning must produce the same key, or every repeated "
                "render pays for the encoder again");

    // Content is what changes, not the shape: two references of the same size is
    // the commonest way to change a request, and a dimensions-only key misses it.
    TEST_ASSERT(diffusion_conditioning_key(pc, la, w, h, 1, 768, false) != base,
                "different reference CONTENT at the same size must change the key");

    // Count, dimensions, byte length, grounding_px, guidance.
    TEST_ASSERT(diffusion_conditioning_key(pa, la, w, h, 2, 768, false) != base,
                "a second reference must change the key");
    {
        const int w2[1] = {256};
        TEST_ASSERT(diffusion_conditioning_key(pa, la, w2, h, 1, 768, false) != base,
                    "a different reference width must change the key");
    }
    TEST_ASSERT(diffusion_conditioning_key(ps, ls, w, h, 1, 768, false) != base,
                "a different reference byte length must change the key");
    TEST_ASSERT(diffusion_conditioning_key(pa, la, w, h, 1, 512, false) != base,
                "a different grounding_px must change the key -- the encoder sees the "
                "references at that resolution");
    TEST_ASSERT(diffusion_conditioning_key(pa, la, w, h, 1, 768, true) != base,
                "wanting an unconditional stream must change the key, or cfg>1 after "
                "cfg<=1 reuses an entry that has none and renders unguided");

    // No references at all is a DIFFERENT conditioning from one reference: this
    // is the edit-then-text-only leak.
    const size_t none = diffusion_conditioning_key(nullptr, nullptr, nullptr, nullptr, 0, 0, false);
    TEST_ASSERT(none != base,
                "a text-only render must not reuse an embedding that saw reference images");
    TEST_ASSERT(diffusion_conditioning_key(nullptr, nullptr, nullptr, nullptr, 0, 0, false) == none,
                "the reference-free key must be stable");
    TEST_ASSERT(diffusion_conditioning_key(nullptr, nullptr, nullptr, nullptr, 0, 0, true) != none,
                "guidance must key even with no references");

    TEST_PASS("test_diffusion_conditioning_key");
    return 0;
}

// The same contract through a LOADED context: what generate() actually keys on.
//
// The pure test above cannot prove the key SEES the context. This installs
// reference images the way an /v1/images/edits request does and asserts the key
// tracks them -- including that putting the first set back restores the original
// key, which is what keeps a legitimate repeat a cache hit.
//
// Model-gated on the bundle only; nothing is rendered.
static int test_krea2_conditioning_key_tracks_the_context() {
    const char * bundle = getenv("LLAMA_KREA2_BUNDLE_DIR");
    if (!bundle || !bundle[0]) {
        printf("SKIPPED: test_krea2_conditioning_key_tracks_the_context "
               "(set LLAMA_KREA2_BUNDLE_DIR)\n");
        return 0;
    }

    const std::string unified = std::string(bundle) + "/krea2-turbo-q8_0.gguf";
    struct llama_diffusion_params dparams =
        llama_diffusion_default_params(LLAMA_DIFFUSION_KREA2_TURBO);
    struct llama_diffusion_ctx * ctx = llama_diffusion_load_unified(unified.c_str(), dparams);
    TEST_ASSERT(ctx != nullptr, "llama_diffusion_load_unified failed on the krea2 bundle");

    const int W = 64, H = 64;
    std::vector<unsigned char> pix_a((size_t)W * H * 3), pix_b((size_t)W * H * 3);
    for (size_t i = 0; i < pix_a.size(); i++) {
        pix_a[i] = (unsigned char)(i * 7 % 251);
        pix_b[i] = (unsigned char)(i * 11 % 241);
    }
    struct llama_image img_a = { W, H, 3, LLAMA_PIXEL_FORMAT_RGB, pix_a.data() };
    struct llama_image img_b = { W, H, 3, LLAMA_PIXEL_FORMAT_RGB, pix_b.data() };

    int failed = 0;
    auto key = [&](bool uncond) { return diffusion_ctx_conditioning_key_for_test(ctx, uncond); };

    const size_t k_none = key(false);

    TEST_ASSERT(llama_diffusion_set_reference_images(ctx, &img_a, 1) == 0,
                "installing reference A failed");
    const size_t k_a = key(false);
    if (k_a == k_none) { printf("  FAIL: installing a reference did not change the key\n"); failed++; }

    TEST_ASSERT(llama_diffusion_set_reference_images(ctx, &img_b, 1) == 0,
                "installing reference B failed");
    if (key(false) == k_a) {
        printf("  FAIL: a DIFFERENT reference of the same size did not change the key -- "
               "the next render would reuse the previous conditioning\n");
        failed++;
    }

    // Same references, different grounding resolution.
    llama_diffusion_krea2_set_grounding_px(ctx, 384);
    const size_t k_b384 = key(false);
    llama_diffusion_krea2_set_grounding_px(ctx, LLAMA_KREA2_GROUNDING_PX_DEFAULT);
    if (key(false) == k_b384) {
        printf("  FAIL: grounding_px did not change the key -- a new value would be "
               "silently ignored by the encoder\n");
        failed++;
    }
    // 0 means "the default", so the two must key the SAME.
    llama_diffusion_krea2_set_grounding_px(ctx, 0);
    if (key(false) != diffusion_ctx_conditioning_key_for_test(ctx, false)) { failed++; }
    {
        const size_t k_zero = key(false);
        llama_diffusion_krea2_set_grounding_px(ctx, LLAMA_KREA2_GROUNDING_PX_DEFAULT);
        if (key(false) != k_zero) {
            printf("  FAIL: grounding_px 0 and the default must key identically\n");
            failed++;
        }
    }

    // A LEGITIMATE REPEAT STILL HITS: reference A back gives the original key.
    llama_diffusion_krea2_set_grounding_px(ctx, 0);
    TEST_ASSERT(llama_diffusion_set_reference_images(ctx, &img_a, 1) == 0,
                "re-installing reference A failed");
    if (key(false) != k_a) {
        printf("  FAIL: the same references must restore the same key, or every repeated "
               "render re-encodes\n");
        failed++;
    }

    // Guidance is part of the key too (the Task 19 ledger item).
    if (key(true) == k_a) {
        printf("  FAIL: wanting an unconditional stream did not change the key -- cfg>1 "
               "after cfg<=1 would render unguided\n");
        failed++;
    }

    // Clearing returns to the reference-free key: the edit-then-text-only leak.
    llama_diffusion_set_reference_images(ctx, nullptr, 0);
    if (key(false) != k_none) {
        printf("  FAIL: clearing the references must return to the reference-free key\n");
        failed++;
    }

    // And the library names WHY references are unavailable here (no adapter is
    // merged into this bundle load), rather than the caller guessing.
    {
        const char * why = llama_diffusion_reference_unavailable_reason(ctx);
        if (!why || !strstr(why, "in-context")) {
            printf("  FAIL: expected the missing-adapter reason, got '%s'\n", why ? why : "(null)");
            failed++;
        }
    }

    llama_diffusion_free(ctx);
    TEST_ASSERT(failed == 0, "krea2 conditioning-key expectations failed");
    TEST_PASS("test_krea2_conditioning_key_tracks_the_context");
    return 0;
}

static int test_krea2_encoder_parity() {
    const char * bundle = getenv("LLAMA_KREA2_BUNDLE_DIR");
    const char * dir    = getenv("LLAMA_KREA2_ENCODER_PARITY_DIR");
    if ((!bundle || !bundle[0]) && (!dir || !dir[0])) {
        printf("SKIPPED: test_krea2_encoder_parity (set LLAMA_KREA2_BUNDLE_DIR and "
               "LLAMA_KREA2_ENCODER_PARITY_DIR)\n");
        return 0;
    }
    TEST_ASSERT(bundle && bundle[0], "LLAMA_KREA2_ENCODER_PARITY_DIR set without LLAMA_KREA2_BUNDLE_DIR");
    TEST_ASSERT(dir && dir[0], "LLAMA_KREA2_BUNDLE_DIR set without LLAMA_KREA2_ENCODER_PARITY_DIR");

    const std::string d = std::string(dir) + "/";
    const char * tag_env = getenv("LLAMA_KREA2_ENCODER_PARITY_TAG");
    const std::string tag = tag_env && tag_env[0] ? tag_env : "apple";

    // --- reference metadata -------------------------------------------------
    int ref_txt = 0, ref_kept = 0, ref_total = 0, ref_rdim = 0, ref_taps = 0, ref_pad = -1, ref_drop = -1;
    {
        FILE * f = fopen((d + "meta.txt").c_str(), "r");
        TEST_ASSERT(f != nullptr, "parity dir has no meta.txt (run tests/krea2-encoder-parity-ref.py)");
        char key[64]; int val;
        while (fscanf(f, "%63s %d", key, &val) == 2) {
            if      (!strcmp(key, "txt"))    ref_txt   = val;
            else if (!strcmp(key, "kept"))   ref_kept  = val;
            else if (!strcmp(key, "total"))  ref_total = val;
            else if (!strcmp(key, "rdim"))   ref_rdim  = val;
            else if (!strcmp(key, "taps"))   ref_taps  = val;
            else if (!strcmp(key, "pad_id")) ref_pad   = val;
            else if (!strcmp(key, "drop"))   ref_drop  = val;
        }
        fclose(f);
    }
    TEST_ASSERT(ref_txt > 0 && ref_kept > 0 && ref_rdim > 0 && ref_taps > 0, "bad encoder-parity meta.txt");

    std::string prompt;
    {
        FILE * f = fopen((d + "prompt.txt").c_str(), "r");
        TEST_ASSERT(f != nullptr, "parity dir has no prompt.txt");
        char buf[4096];
        size_t n = fread(buf, 1, sizeof(buf) - 1, f);
        buf[n] = '\0';
        fclose(f);
        prompt = buf;
    }

    std::vector<int32_t> ref_valid_ids;
    {
        FILE * f = fopen((d + "ref_tokens_valid.txt").c_str(), "r");
        TEST_ASSERT(f != nullptr, "parity dir has no ref_tokens_valid.txt");
        int t;
        while (fscanf(f, "%d", &t) == 1) ref_valid_ids.push_back(t);
        fclose(f);
    }
    TEST_ASSERT(!ref_valid_ids.empty(), "ref_tokens_valid.txt is empty");

    std::vector<float> ref_fused, ref_mask;
    TEST_ASSERT(encpar_read_bin(d + "ref_fused_text_" + tag + ".bin", ref_fused,
                                (int64_t)ref_txt * ref_rdim),
                "ref_fused_text bin missing or wrong size (run tests/krea2-encoder-parity-ref.py)");
    TEST_ASSERT(encpar_read_bin(d + "ref_mask_" + tag + ".bin", ref_mask, (int64_t)ref_kept),
                "ref_mask bin missing or wrong size");

    // --- llama side: BOTH layouts, in one process, one model load -------
    //
    // The compacted layout is the production default and the padded one is opt-in
    // (LLAMA_KREA2_PAD=1), so a single-layout harness would stop exercising
    // whichever one is not the default. krea2_pad_to_max_enabled() deliberately
    // re-reads the environment on every call, so both can be driven from here.
    printf("  Krea-2 encoder parity: bundle=%s dir=%s tag=%s\n", bundle, dir, tag.c_str());
    printf("  reference: %d valid tokens of %d kept (%d total, pad_id=%d, drop=%d), rdim=%d taps=%d\n",
        ref_txt, ref_kept, ref_total, ref_pad, ref_drop, ref_rdim, ref_taps);

    const std::string unified = std::string(bundle) + "/krea2-turbo-q8_0.gguf";
    struct llama_diffusion_params dparams =
        llama_diffusion_default_params(LLAMA_DIFFUSION_KREA2_TURBO);
    struct llama_diffusion_ctx * ctx = llama_diffusion_load_unified(unified.c_str(), dparams);
    TEST_ASSERT(ctx != nullptr, "llama_diffusion_load_unified failed on the krea2 bundle");

    const char * pad_env_saved = getenv("LLAMA_KREA2_PAD");
    const std::string pad_env_saved_str = pad_env_saved ? pad_env_saved : "";
    const bool pad_env_was_set = pad_env_saved != nullptr;

    const char * gate_env = getenv("LLAMA_KREA2_ENCODER_PARITY_REL");
    const double gate = gate_env ? atof(gate_env) : 1e-2;

    double rel_layout[2] = { 0.0, 0.0 };
    double cos_layout[2] = { 0.0, 0.0 };
    std::vector<float> valid_rows_layout[2];

    for (int pass = 0; pass < 2; pass++) {
        const bool padded = (pass == 1);
        if (padded) {
            setenv("LLAMA_KREA2_PAD", "1", 1);
        } else {
            unsetenv("LLAMA_KREA2_PAD");
        }

        struct ggml_init_params gp = { (size_t)1024 * 1024 * 1024, nullptr, false };
        struct ggml_context * gctx = ggml_init(gp);
        TEST_ASSERT(gctx != nullptr, "ggml_init failed");

        std::vector<int32_t> sal_tokens;
        std::vector<float>   sal_mask;
        struct ggml_tensor * fused = krea2_encode_and_fuse_text(ctx, gctx, prompt.c_str(),
            &sal_tokens, &sal_mask);
        TEST_ASSERT(fused != nullptr, "krea2 text conditioning returned null");

        // The PRE-FUSION capture, through the entry point the training caches
        // use (`cache_mode: "taps"`). It is the same encode the fuse above
        // consumes, split out rather than re-derived, so it must agree on rows
        // and be exactly the 12-tap stack wide -- if these ever disagree, a taps
        // cache and the inference path have drifted apart.
        struct ggml_tensor * taps_only =
            krea2_encode_text_taps(ctx, gctx, prompt.c_str(), nullptr, nullptr);
        TEST_ASSERT(taps_only != nullptr, "krea2_encode_text_taps returned null");
        TEST_ASSERT(taps_only->ne[0] == (int64_t) ref_taps * (int64_t) ref_rdim,
                    "the tap stack must be taps*rdim wide (30720 on the shipped bundle)");
        TEST_ASSERT(taps_only->ne[1] == fused->ne[1],
                    "the tap capture and the fused stream must have the same row count");

        // --- tokenization diff ----------------------------------------------
        std::vector<int32_t> sal_valid_ids;
        for (size_t i = 0; i < sal_tokens.size(); i++) {
            const size_t m = (i < (size_t)ref_drop) ? 1 : (i - (size_t)ref_drop);
            const bool valid = (i < (size_t)ref_drop) ? true
                             : (m < sal_mask.size() ? sal_mask[m] > 0.5f : true);
            if (valid) sal_valid_ids.push_back(sal_tokens[i]);
        }
        printf("  [%s] tokens: llama %d total / %d valid, reference %d total / %d valid\n",
            padded ? "padded" : "compacted",
            (int)sal_tokens.size(), (int)sal_valid_ids.size(), ref_total, (int)ref_valid_ids.size());
        if (sal_valid_ids != ref_valid_ids) {
            fprintf(stderr, "  VALID TOKEN IDS DIFFER\n    sal:");
            for (size_t i = 0; i < sal_valid_ids.size(); i++) fprintf(stderr, " %d", sal_valid_ids[i]);
            fprintf(stderr, "\n    ref:");
            for (size_t i = 0; i < ref_valid_ids.size(); i++) fprintf(stderr, " %d", ref_valid_ids[i]);
            fprintf(stderr, "\n");
        }
        TEST_ASSERT(sal_valid_ids == ref_valid_ids,
            "llama and the reference tokenize the prompt differently");

        if (padded) {
            // The padded layout must reproduce the reference's stream EXACTLY:
            // 546 tokens and the same 512-entry post-drop mask.
            TEST_ASSERT((int)sal_tokens.size() == ref_total,
                "padded layout token count differs from the reference");
            TEST_ASSERT((int)sal_mask.size() == ref_kept,
                "padded layout post-drop mask length differs from the reference");
            int mask_diffs = 0;
            for (int i = 0; i < ref_kept; i++) {
                if ((sal_mask[i] > 0.5f) != (ref_mask[i] > 0.5f)) mask_diffs++;
            }
            printf("  [padded] mask: %d/%d post-drop entries differ from the reference\n",
                mask_diffs, ref_kept);
            TEST_ASSERT(mask_diffs == 0, "padded layout post-drop mask differs from the reference");
        } else {
            // The compacted layout carries only the valid tokens, all-valid mask.
            TEST_ASSERT((int)sal_tokens.size() == (int)ref_valid_ids.size(),
                "compacted layout token count is not the reference's valid-token count");
            for (size_t i = 0; i < sal_mask.size(); i++) {
                TEST_ASSERT(sal_mask[i] > 0.5f, "compacted layout produced a PAD entry");
            }
        }

        // --- numeric comparison over the VALID rows --------------------------
        TEST_ASSERT(fused->ne[0] == ref_rdim, "fused text width differs from the reference");
        const int64_t sal_rows = fused->ne[1];
        TEST_ASSERT(sal_rows == (padded ? ref_kept : ref_txt),
            "fused text row count is not the expected sequence length");

        const float * sal = (const float *)fused->data;
        double num = 0.0, den = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
        int64_t row_ref = 0;
        std::vector<float> valid_rows;
        valid_rows.reserve((size_t)ref_txt * ref_rdim);
        for (int64_t r = 0; r < sal_rows; r++) {
            if (padded && ref_mask[r] <= 0.5f) continue;    // PAD row: never read downstream
            TEST_ASSERT(row_ref < ref_txt, "more valid llama rows than reference rows");
            const float * a = sal + r * ref_rdim;
            const float * b = ref_fused.data() + row_ref * ref_rdim;
            for (int c = 0; c < ref_rdim; c++) {
                const double diff = (double)a[c] - (double)b[c];
                num += diff * diff;
                den += (double)b[c] * (double)b[c];
                dot += (double)a[c] * (double)b[c];
                na  += (double)a[c] * (double)a[c];
                nb  += (double)b[c] * (double)b[c];
            }
            valid_rows.insert(valid_rows.end(), a, a + ref_rdim);
            row_ref++;
        }
        TEST_ASSERT(row_ref == ref_txt, "valid row count does not match the reference");

        rel_layout[pass] = den > 0.0 ? sqrt(num / den) : 0.0;
        cos_layout[pass] = (na > 0.0 && nb > 0.0) ? dot / (sqrt(na) * sqrt(nb)) : 0.0;
        valid_rows_layout[pass] = valid_rows;
        printf("  [%s] fused text: rel %.4e / cos %.6f over %lld valid tokens x %d dims\n",
            padded ? "padded" : "compacted",
            rel_layout[pass], cos_layout[pass], (long long)row_ref, ref_rdim);

        // Write the llama side out so a failure can be bisected offline.
        const std::string out = d + "sal_fused_text_" + tag + (padded ? "" : "_nopad") + ".bin";
        FILE * f = fopen(out.c_str(), "wb");
        if (f) { fwrite(valid_rows.data(), sizeof(float), valid_rows.size(), f); fclose(f); }

        ggml_free(gctx);
    }

    // Restore whatever the caller had set, so the rest of the suite is unaffected.
    if (pad_env_was_set) {
        setenv("LLAMA_KREA2_PAD", pad_env_saved_str.c_str(), 1);
    } else {
        unsetenv("LLAMA_KREA2_PAD");
    }
    llama_diffusion_free(ctx);

    // The two layouts must agree with each other far more tightly than either
    // agrees with the fp32 oracle -- that is what makes them equivalent rather
    // than merely both-passing.
    {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < valid_rows_layout[0].size(); i++) {
            const double diff = (double)valid_rows_layout[1][i] - (double)valid_rows_layout[0][i];
            num += diff * diff;
            den += (double)valid_rows_layout[0][i] * (double)valid_rows_layout[0][i];
        }
        const double rel_cross = den > 0.0 ? sqrt(num / den) : 0.0;
        printf("  padded vs compacted: rel %.4e (float reduction order only)\n", rel_cross);
        TEST_ASSERT(rel_cross < 1e-3, "the two prompt layouts are not numerically equivalent");
    }

    // The floor here is the Q8_0 text encoder against an fp32 oracle, not the
    // prompt layout: see the task-10 report for the measured value.
    TEST_ASSERT(rel_layout[0] < gate, "compacted-layout fused text does not match the fp32 reference");
    TEST_ASSERT(cos_layout[0] > 0.999, "compacted-layout fused text cosine similarity is below 0.999");
    TEST_ASSERT(rel_layout[1] < gate, "padded-layout fused text does not match the fp32 reference");
    TEST_ASSERT(cos_layout[1] > 0.999, "padded-layout fused text cosine similarity is below 0.999");

    TEST_PASS("test_krea2_encoder_parity");
    return 0;
}

// ---------------------------------------------------------------------------
// Krea-2 GROUNDED (reference-image) text conditioning parity harness
// (model-gated).
//
// Same shape as test_krea2_encoder_parity, with the reference images added to
// the SAME Qwen3-VL-4B forward through the mmproj vision tower. It reuses that
// test's meta/bin conventions and gates on the fused text -- the tensor the DiT
// actually consumes -- so a defect anywhere between the template and the
// text-fusion refiner is caught in one number.
//
//   1. python3 tests/krea2-grounded-parity-ref.py <dir> [--n-images N]
//        -> grounding_<i>.png, ref_grounded_fused_<tag>.bin, meta_<tag>.txt,
//           prompt_<tag>.txt   (needs torch + the HF Qwen3-VL-4B weights)
//   2. LLAMA_KREA2_BUNDLE_DIR=~/models/krea2-turbo/bundle \
//      LLAMA_KREA2_GROUNDED_PARITY_DIR=<dir> \
//      LLAMA_DIT_FORCE_CPU=1 build/bin/test-diffusion
//
// The bundle directory must contain mmproj-F16.gguf (or mmproj-BF16.gguf) next
// to the model; without it the grounded encode has no vision tower and the test
// FAILS -- that is the point of the gate, not a reason to skip.
//
// The gate is rel < 2e-2 (LLAMA_KREA2_GROUNDED_PARITY_REL overrides) and
// cos > 0.999. The text-only floor against the same fp32 oracle was 3.6e-3 with
// a Q8_0 text encoder; the F16 vision tower adds to that, hence the looser bound.
//
// LLAMA_KREA2_GROUNDED_PARITY_TAGS is a comma-separated list of oracle tags
// to check (default "g1"); every listed tag must be present and must pass.
//
// Both env vars unset -> skipped. Set but unusable -> FAILS.
// ---------------------------------------------------------------------------
static int test_krea2_grounded_encoder_parity() {
    const char * bundle = getenv("LLAMA_KREA2_BUNDLE_DIR");
    const char * dir    = getenv("LLAMA_KREA2_GROUNDED_PARITY_DIR");
    if ((!bundle || !bundle[0]) && (!dir || !dir[0])) {
        printf("SKIPPED: test_krea2_grounded_encoder_parity (set LLAMA_KREA2_BUNDLE_DIR and "
               "LLAMA_KREA2_GROUNDED_PARITY_DIR)\n");
        return 0;
    }
    TEST_ASSERT(bundle && bundle[0],
        "LLAMA_KREA2_GROUNDED_PARITY_DIR set without LLAMA_KREA2_BUNDLE_DIR");
    TEST_ASSERT(dir && dir[0],
        "LLAMA_KREA2_BUNDLE_DIR set without LLAMA_KREA2_GROUNDED_PARITY_DIR");

    const std::string d = std::string(dir) + "/";
    const char * gate_env = getenv("LLAMA_KREA2_GROUNDED_PARITY_REL");
    const double gate = gate_env ? atof(gate_env) : 2e-2;

    std::vector<std::string> tags;
    {
        const char * t = getenv("LLAMA_KREA2_GROUNDED_PARITY_TAGS");
        std::string all = (t && t[0]) ? t : "g1";
        size_t pos = 0;
        while (pos <= all.size()) {
            const size_t c = all.find(',', pos);
            const std::string one = all.substr(pos, c == std::string::npos ? std::string::npos : c - pos);
            if (!one.empty()) tags.push_back(one);
            if (c == std::string::npos) break;
            pos = c + 1;
        }
    }
    TEST_ASSERT(!tags.empty(), "LLAMA_KREA2_GROUNDED_PARITY_TAGS is empty");

    printf("  Krea-2 grounded encoder parity: bundle=%s dir=%s\n", bundle, dir);

    const std::string unified = std::string(bundle) + "/krea2-turbo-q8_0.gguf";
    struct llama_diffusion_params dparams =
        llama_diffusion_default_params(LLAMA_DIFFUSION_KREA2_TURBO);
    struct llama_diffusion_ctx * ctx = llama_diffusion_load_unified(unified.c_str(), dparams);
    TEST_ASSERT(ctx != nullptr, "llama_diffusion_load_unified failed on the krea2 bundle");

    int failures = 0;

    for (const std::string & tag : tags) {
        int ref_kept = 0, ref_total = 0, ref_rdim = 0, ref_taps = 0, ref_drop = -1;
        int ref_images = 0, ref_gpx = 0, ref_img_tokens = 0, ref_gh = 0, ref_gw = 0;
        {
            FILE * f = fopen((d + "meta_" + tag + ".txt").c_str(), "r");
            TEST_ASSERT(f != nullptr, "grounded parity dir has no meta_<tag>.txt "
                                      "(run tests/krea2-grounded-parity-ref.py)");
            char key[64]; int val;
            while (fscanf(f, "%63s %d", key, &val) == 2) {
                if      (!strcmp(key, "kept"))         ref_kept       = val;
                else if (!strcmp(key, "total"))        ref_total      = val;
                else if (!strcmp(key, "rdim"))         ref_rdim       = val;
                else if (!strcmp(key, "taps"))         ref_taps       = val;
                else if (!strcmp(key, "drop"))         ref_drop       = val;
                else if (!strcmp(key, "images"))       ref_images     = val;
                else if (!strcmp(key, "grounding_px")) ref_gpx        = val;
                else if (!strcmp(key, "img_tokens"))   ref_img_tokens = val;
                else if (!strcmp(key, "grid_h"))       ref_gh         = val;
                else if (!strcmp(key, "grid_w"))       ref_gw         = val;
            }
            fclose(f);
        }
        TEST_ASSERT(ref_kept > 0 && ref_rdim > 0 && ref_taps > 0 && ref_images > 0,
            "bad grounded-parity meta_<tag>.txt");

        std::string prompt;
        {
            FILE * f = fopen((d + "prompt_" + tag + ".txt").c_str(), "r");
            TEST_ASSERT(f != nullptr, "grounded parity dir has no prompt_<tag>.txt");
            char buf[4096];
            const size_t n = fread(buf, 1, sizeof(buf) - 1, f);
            buf[n] = '\0';
            fclose(f);
            prompt = buf;
        }

        std::vector<float> ref_fused;
        TEST_ASSERT(encpar_read_bin(d + "ref_grounded_fused_" + tag + ".bin", ref_fused,
                                    (int64_t)ref_kept * ref_rdim),
            "ref_grounded_fused bin missing or wrong size (run tests/krea2-grounded-parity-ref.py)");

        std::vector<struct llama_image> imgs;
        for (int i = 0; i < ref_images; i++) {
            const std::string p = d + "grounding_" + std::to_string(i) + ".png";
            struct llama_image im = llama_image_load_channels(p.c_str(), 3);
            if (!im.data) {
                fprintf(stderr, "FAILED: cannot read reference image %s\n", p.c_str());
                for (auto & q : imgs) llama_image_free(&q);
                llama_diffusion_free(ctx);
                TEST_ASSERT(false, "grounded parity reference image missing");
            }
            imgs.push_back(im);
        }
        printf("  [%s] %d reference image(s) %dx%d, %d visual tokens each (grid %dx%d), "
               "%d oracle rows of %d total\n",
            tag.c_str(), ref_images, imgs[0].width, imgs[0].height,
            ref_img_tokens, ref_gw, ref_gh, ref_kept, ref_total);

        struct ggml_init_params gp = { (size_t)2048 * 1024 * 1024, nullptr, false };
        struct ggml_context * gctx = ggml_init(gp);
        TEST_ASSERT(gctx != nullptr, "ggml_init failed");

        std::vector<int32_t> sal_tokens;
        std::vector<float>   sal_mask;
        struct ggml_tensor * fused = krea2_encode_and_fuse_text_grounded(
            ctx, gctx, prompt.c_str(), imgs.data(), ref_images, ref_gpx,
            &sal_tokens, &sal_mask);
        for (auto & q : imgs) llama_image_free(&q);
        if (!fused) {
            fprintf(stderr, "FAILED: grounded krea2 conditioning returned null "
                            "(is mmproj-F16.gguf in the bundle dir?)\n");
            ggml_free(gctx);
            failures++;
            continue;
        }

        // Row counts first: an image-token miscount is the failure mode this
        // path is most prone to, and it is far easier to read here than in a
        // cosine.
        const int n_img_rows = (int)std::count(sal_tokens.begin(), sal_tokens.end(), -1);
        printf("  [%s] llama: %d rows total, %d visual (%d per image)\n",
            tag.c_str(), (int)sal_tokens.size(), n_img_rows,
            ref_images ? n_img_rows / ref_images : 0);
        if ((int)sal_tokens.size() != ref_total) {
            fprintf(stderr, "  FAIL: %d encoded rows, oracle has %d\n",
                (int)sal_tokens.size(), ref_total);
            failures++;
        }
        if (n_img_rows != ref_img_tokens * ref_images) {
            fprintf(stderr, "  FAIL: %d visual rows, oracle has %d\n",
                n_img_rows, ref_img_tokens * ref_images);
            failures++;
        }
        for (float m : sal_mask) {
            if (m < 0.5f) { fprintf(stderr, "  FAIL: grounded layout produced a PAD entry\n"); failures++; break; }
        }

        if (fused->ne[0] != ref_rdim || fused->ne[1] != ref_kept) {
            fprintf(stderr, "  FAIL: fused text [%lld, %lld], oracle [%d, %d]\n",
                (long long)fused->ne[0], (long long)fused->ne[1], ref_rdim, ref_kept);
            failures++;
            ggml_free(gctx);
            continue;
        }

        const float * sal = (const float *)fused->data;
        double num = 0.0, den = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
        for (int64_t i = 0; i < (int64_t)ref_fused.size(); i++) {
            const double a = (double)sal[i], b = (double)ref_fused[(size_t)i];
            num += (a - b) * (a - b);
            den += b * b;
            dot += a * b;
            na  += a * a;
            nb  += b * b;
        }
        const double rel = den > 0.0 ? sqrt(num / den) : 0.0;
        const double cos = (na > 0.0 && nb > 0.0) ? dot / (sqrt(na) * sqrt(nb)) : 0.0;
        printf("  [%s] grounded fused text: rel %.4e / cos %.6f over %d rows x %d dims\n",
            tag.c_str(), rel, cos, ref_kept, ref_rdim);

        {
            FILE * f = fopen((d + "sal_grounded_fused_" + tag + ".bin").c_str(), "wb");
            if (f) { fwrite(sal, sizeof(float), ref_fused.size(), f); fclose(f); }
        }

        if (!(rel < gate))    { fprintf(stderr, "  FAIL: rel %.4e >= gate %.4e\n", rel, gate); failures++; }
        if (!(cos > 0.999))   { fprintf(stderr, "  FAIL: cos %.6f <= 0.999\n", cos); failures++; }

        ggml_free(gctx);
    }

    // An OVER-LONG prompt must get the SAME text budget on both paths. The
    // text-only path caps the template at 546 tokens; before the pre-flight fix
    // the grounded path spliced the raw prompt in and hard-errored instead, so
    // one prompt behaved differently depending on whether a reference was
    // attached. Compare the text rows the two produce, with the visual rows
    // (visual tokens + the two vision markers) discounted.
    if (failures == 0) {
        std::string longp;
        for (int i = 0; i < 900; i++) longp += "sprawling ornate cathedral ";

        const std::string p0 = d + "grounding_0.png";
        struct llama_image im = llama_image_load_channels(p0.c_str(), 3);
        TEST_ASSERT(im.data != nullptr, "grounding_0.png missing for the truncation check");

        struct ggml_init_params gp = { (size_t)2048 * 1024 * 1024, nullptr, false };
        struct ggml_context * gctx = ggml_init(gp);
        TEST_ASSERT(gctx != nullptr, "ggml_init failed");

        std::vector<int32_t> text_tokens, grounded_tokens;
        std::vector<float>   m0, m1;
        struct ggml_tensor * t_only = krea2_encode_and_fuse_text(ctx, gctx, longp.c_str(), &text_tokens, &m0);
        struct ggml_tensor * t_gnd  = krea2_encode_and_fuse_text_grounded(
            ctx, gctx, longp.c_str(), &im, 1, 768, &grounded_tokens, &m1);
        llama_image_free(&im);

        if (!t_only || !t_gnd) {
            fprintf(stderr, "  FAIL: over-long prompt failed to encode (text-only %s, grounded %s)\n",
                t_only ? "ok" : "null", t_gnd ? "ok" : "null");
            failures++;
        } else {
            const int n_visual = (int)std::count(grounded_tokens.begin(), grounded_tokens.end(), -1);
            const int grounded_text = (int)grounded_tokens.size() - n_visual - 2;  // the 2 vision markers
            printf("  [truncation] over-long prompt: text-only %d template tokens, "
                   "grounded %d text tokens + %d visual\n",
                (int)text_tokens.size(), grounded_text, n_visual);
            if ((int)text_tokens.size() != 546 || grounded_text != 546) {
                fprintf(stderr, "  FAIL: both paths must cap the template at 546 tokens\n");
                failures++;
            }
        }
        ggml_free(gctx);
    }

    llama_diffusion_free(ctx);
    TEST_ASSERT(failures == 0, "krea2 grounded encoder parity failed");
    TEST_PASS("test_krea2_grounded_encoder_parity");
    return 0;
}


// ---------------------------------------------------------------------------
// Krea-2 LoRA merge-on-load, THROUGH THE PIPELINE LOADER (Task 22).
//
// tests/test-dit.cpp::test_krea2_lora_merge proves llama_lora_apply() can
// merge a Krea-2 LoRA into a Krea-2 DiT. It says nothing about whether the
// PIPELINE loader ever calls it: the Krea-2 branch of
// llama_diffusion_load_unified() returned before the generic merge hook in
// llama_diffusion_create(), so `params.lora_path` was read, accepted, and
// silently dropped -- a request naming a LoRA rendered the base model and
// reported success. This test is what stops that from coming back.
//
// Two full loads of the same file, one clean and one with the adapter, and the
// DiT weights must differ. "The load returned non-NULL" would pass on the bug.
//
//   LLAMA_KREA2_GGUF=~/models/krea2-turbo/krea2-turbo-q8_0.gguf \
//   LLAMA_KREA2_LORA_GGUF=~/models/krea2-loras/krea2-lora-retroanime.gguf \
//   LLAMA_DIT_FORCE_CPU=1 build/bin/test-diffusion
//
// LLAMA_DIT_FORCE_CPU=1 because this box runs one GPU job at a time and it
// is the production server.
static void krea2_lora_checksum_dit(struct llama_dit_ctx * dit,
                                    std::vector<uint64_t> & out) {
    const int n = llama_dit_get_num_tensors(dit);
    std::vector<const char *> names((size_t) n);
    std::vector<struct ggml_tensor *> tensors((size_t) n);
    llama_dit_get_all_tensors(dit, names.data(), tensors.data());
    out.assign((size_t) n, 0);
    for (int i = 0; i < n; i++) {
        struct ggml_tensor * t = tensors[(size_t) i];
        uint64_t h = 1469598103934665603ull;   // FNV-1a
        if (t && t->data) {
            const uint8_t * p = (const uint8_t *) t->data;
            const size_t nb = ggml_nbytes(t);
            for (size_t b = 0; b < nb; b++) {
                h ^= p[b];
                h *= 1099511628211ull;
            }
        }
        out[(size_t) i] = h;
    }
}

static int test_krea2_lora_load_through_pipeline() {
    const char * gguf = getenv("LLAMA_KREA2_GGUF");
    const char * lora_path = getenv("LLAMA_KREA2_LORA_GGUF");
    if (!gguf || !gguf[0] || !lora_path || !lora_path[0]) {
        printf("SKIPPED: test_krea2_lora_load_through_pipeline "
               "(set LLAMA_KREA2_GGUF and LLAMA_KREA2_LORA_GGUF)\n");
        return 0;
    }
    printf("  Krea-2 LoRA through the pipeline loader: model=%s lora=%s\n", gguf, lora_path);

    // Leg 1: the clean model.
    struct llama_diffusion_ctx * clean = llama_diffusion_load(gguf);
    TEST_ASSERT(clean != nullptr, "plain load of the Krea-2 GGUF failed");
    const auto expected_defaults = diffusion_load_default_params(gguf);
    const auto clean_params = llama_diffusion_get_params(clean);
    TEST_ASSERT(clean_params.default_steps == expected_defaults.default_steps &&
                clean_params.default_cfg_scale == expected_defaults.default_cfg_scale,
                "plain loader lost model sampling defaults");
    struct llama_dit_ctx * clean_dit = llama_diffusion_internal_get_dit(clean);
    TEST_ASSERT(clean_dit != nullptr, "plain load produced no DiT");
    std::vector<uint64_t> sums_clean;
    krea2_lora_checksum_dit(clean_dit, sums_clean);
    const size_t n_dit = sums_clean.size();
    TEST_ASSERT(n_dit > 0, "the Krea-2 DiT exposed no tensors");
    llama_diffusion_free(clean);

    // Leg 2: the same file, with the adapter merged on the way in. The
    // "LoRA applied N weight pairs" line on stderr is the loader's own report;
    // the assertion below is what makes it load-bearing.
    struct llama_diffusion_ctx * merged =
        llama_diffusion_load_with_lora(gguf, lora_path, 1.0f);
    TEST_ASSERT(merged != nullptr,
                "load with lora_path returned NULL -- an incomplete merge, or the LoRA "
                "does not fit this base model");
    const auto merged_params = llama_diffusion_get_params(merged);
    TEST_ASSERT(merged_params.default_steps == expected_defaults.default_steps &&
                merged_params.default_cfg_scale == expected_defaults.default_cfg_scale,
                "LoRA loader lost model sampling defaults");
    struct llama_dit_ctx * merged_dit = llama_diffusion_internal_get_dit(merged);
    TEST_ASSERT(merged_dit != nullptr, "LoRA load produced no DiT");
    std::vector<uint64_t> sums_merged;
    krea2_lora_checksum_dit(merged_dit, sums_merged);
    TEST_ASSERT(sums_merged.size() == n_dit, "tensor count changed across the two loads");

    size_t changed = 0;
    for (size_t i = 0; i < n_dit; i++) {
        if (sums_merged[i] != sums_clean[i]) changed++;
    }
    printf("  %zu of %zu DiT tensors differ after merge-on-load\n", changed, n_dit);
    llama_diffusion_free(merged);

    // THE ASSERTION THE OLD CODE FAILED. With lora_path ignored the two loads
    // are byte-identical and `changed` is 0.
    TEST_ASSERT(changed > 0,
                "loading with lora_path left every DiT tensor unchanged -- the Krea-2 branch "
                "is ignoring params.lora_path again");

    // The capability the server publishes must agree with what just happened.
    TEST_ASSERT(llama_diffusion_type_capabilities(LLAMA_DIFFUSION_KREA2_TURBO).lora,
                "krea2 merges at load, so capabilities.lora must say so");

    TEST_PASS("test_krea2_lora_load_through_pipeline");
    return 0;
}

int main(int argc, char ** argv) {
    (void)argc;
    (void)argv;

    printf("=== Llama Diffusion Pipeline Tests ===\n\n");

    int failures = 0;

    // Parameter and configuration tests
    failures += test_default_params();
    failures += test_type_names();
    failures += test_recommended_sizes();
    failures += test_krea2_turbo_params();
    failures += test_krea2_turbo_sigma_schedule();
    failures += test_krea2_base_params();
    failures += test_krea2_base_sigma_schedule();
    failures += test_krea2_base_cfg_mix();
    failures += test_krea2_distilled_kv_selects_the_type();
    failures += test_load_defaults_follow_model_metadata();
    failures += test_krea2_masks_survive_the_embed_cache();
    failures += test_get_params_null();
    failures += test_scheduler_types();
    failures += test_prediction_types();
    failures += test_all_diffusion_types();
    failures += test_type_capabilities();

    // Context lifecycle tests
    failures += test_create_free();
    failures += test_load_null_path();
    failures += test_progress_callback();

    // Unified GGUF format tests
    failures += test_unified_gguf_null();
    failures += test_unified_gguf_nonexistent();
    failures += test_model_info_null();
    failures += test_model_info_nonexistent();
    failures += test_load_unified_null();

    // API null-safety tests
    failures += test_txt2img_null_context();
    failures += test_img2img_null_context();
    failures += test_inpaint_null_context();

    // GGML and tensor tests
    failures += test_ggml_context_allocation();
    failures += test_seed_determinism();
    failures += test_latent_dimensions();

    // Algorithm tests
    failures += test_cfg_interpolation();
    failures += test_img2img_strength();
    failures += test_inpaint_mask();
    failures += test_image_dimension_validation();

    // Prompt/template handling
    failures += test_qwen_template_truncate();
    failures += test_krea2_area_downscale();
    failures += test_krea2_grounded_row_estimate();
    failures += test_diffusion_conditioning_key();
    failures += test_krea2_conditioning_key_tracks_the_context();
    failures += test_krea2_fit_geometry();
    failures += test_krea2_resample_flat_colour();
    failures += test_krea2_train_fit_square();
    failures += test_krea2_train_buckets();
    failures += test_krea2_train_fit_bucket();

    // Model-gated parity harnesses
    failures += test_krea2_encoder_parity();
    failures += test_krea2_grounded_encoder_parity();
    failures += test_krea2_lora_load_through_pipeline();

    printf("\n=== Test Summary ===\n");
    if (failures == 0) {
        printf("All tests passed!\n");
        return 0;
    }
    printf("%d test(s) failed.\n", failures);
    return 1;
}
