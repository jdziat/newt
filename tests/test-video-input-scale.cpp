// The sigma-space input contract for the VIDEO pipeline (review finding F1).
//
// IN ITS OWN FILE, not in test-video-diffusion.cpp, so this check and the
// architecture-parameter suite can be edited independently -- the frame-count
// semantics work lands in that file concurrently.

#include "llama-video-diffusion.h"
#include "llama-scheduler.h"
#include "ggml.h"

#include <cstdio>
#include <cstdlib>
#include <cmath>

#define TEST_ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAILED: %s\n  %s\n", #cond, msg); \
        return 1; \
    } \
} while(0)

#define TEST_PASS(name) printf("PASSED: %s\n", name)

// ── THE SIGMA-SPACE INPUT CONTRACT (review finding F1) ──────────────────────
//
// The video pipeline seeds its latent in SIGMA-space: txt2vid and img2vid both
// multiply the initial noise by llama_scheduler_init_noise_sigma(). For an
// EULER-scheme architecture that is sigma_max ~= 14.6. The denoiser, however,
// was trained on unit-variance input, so the pipeline owes it the matching
// c_in = 1/sqrt(sigma^2 + 1) -- which it never applied, while the image pipeline
// always did (llama-diffusion.cpp:6117). AnimateDiff and SVD rendered
// saturated noise because of it; the flow-match architectures did not, because
// their init_noise_sigma is 1.0 and their c_in is 1.0.
//
// The invariant that ties the two halves together, and the reason this is a test
// and not a comment: c_in(step 0) * init_noise_sigma must be ~1. A seed scaled
// up by sigma_max and then scaled back down by c_in is unit variance again --
// exactly the distribution the model saw in training. If either half is dropped
// the product leaves 1 by the whole factor sigma_max, which is the defect.
//
// ── EVERY SCHEME, NOT A SAMPLE (review D6) ──────────────────────────────────
//
// The table below is exhaustive over `llama_scheduler_type` and asserts so
// against the enum's own length. The previous version covered 11 of 13 and the
// two it omitted -- DPM_SOLVER and DPM_SOLVER_PP -- were two of the five that
// review D2 then found to be wrong. An incomplete table is precisely how a
// scheme gets missed, so the enum-length assertion is the load-bearing line:
// adding a 14th scheme now breaks this test at compile-adjacent time rather
// than shipping an unscaled sampler.
static int test_input_scale_matches_the_seeding_sigma() {
    struct {
        enum llama_scheduler_type type;
        const char *                   name;
        bool                           needs_scaling;
    } cases[] = {
        { LLAMA_SCHEDULER_DDPM,           "ddpm",           true  },
        { LLAMA_SCHEDULER_DDIM,           "ddim",           true  },
        { LLAMA_SCHEDULER_DPM_SOLVER,     "dpm_solver",     true  },
        { LLAMA_SCHEDULER_DPM_SOLVER_PP,  "dpm_solver++",   true  },
        { LLAMA_SCHEDULER_EULER,          "euler",          true  },
        { LLAMA_SCHEDULER_EULER_A,        "euler_a",        true  },
        { LLAMA_SCHEDULER_LCM,            "lcm",            true  },
        { LLAMA_SCHEDULER_FLOW_MATCH,     "flow_match",     false },
        { LLAMA_SCHEDULER_HEUN,           "heun",           true  },
        { LLAMA_SCHEDULER_DPM2,           "dpm2",           true  },
        { LLAMA_SCHEDULER_DPM_PP_2M_V2,   "dpm++2m_v2",     true  },
        { LLAMA_SCHEDULER_DPM_PP_2S_A,    "dpm++2s_a",      true  },
        { LLAMA_SCHEDULER_IPNDM,          "ipndm",          true  },
    };

    // BITE (D6): IPNDM is the last enumerator, so its value + 1 is the number of
    // schemes that exist. If someone adds LLAMA_SCHEDULER_FOO = 13 and does
    // not add a row here, this fires. The rows are also listed in enum order and
    // checked positionally below, so a row cannot be silently duplicated to make
    // the count work.
    const size_t n_cases = sizeof(cases) / sizeof(cases[0]);
    TEST_ASSERT(n_cases == (size_t)(LLAMA_SCHEDULER_IPNDM + 1),
        "This table must cover EVERY llama_scheduler_type. A scheme missing from "
        "it is a scheme nobody checked the input contract for -- which is exactly how "
        "DPM_SOLVER and DPM_SOLVER_PP came to be fed unscaled input (review D2/D6).");
    for (size_t i = 0; i < n_cases; i++) {
        TEST_ASSERT((size_t)cases[i].type == i,
            "Rows must be in enum order, one per enumerator, so the length assertion "
            "above cannot be satisfied by a duplicate.");
    }

    for (const auto & c : cases) {
        struct llama_scheduler_params sp = llama_scheduler_default_params();
        sp.scheduler_type = c.type;
        struct llama_scheduler_ctx * sched = llama_scheduler_create(sp);
        TEST_ASSERT(sched != nullptr, "scheduler creation failed");
        llama_scheduler_set_timesteps(sched, 20);

        const int   t0    = llama_scheduler_get_timestep(sched, 0);
        const float c_in  = llama_scheduler_get_input_scale(sched, t0);
        const float sigma = llama_scheduler_init_noise_sigma(sched);
        const float prod  = c_in * sigma;

        printf("  %-12s init_noise_sigma=%8.4f  c_in(t0)=%.6f  product=%.6f\n",
               c.name, sigma, c_in, prod);

        if (c.needs_scaling) {
            // BITE: if get_input_scale ever returns 1.0 for a sigma-space scheme
            // -- the state the video pipeline was effectively in -- this fails,
            // because the product becomes sigma_max, not 1.
            //
            // THIS IS THE D2 BITE TOO. Before D2 was closed, DDPM / DDIM /
            // DPM_SOLVER / DPM_SOLVER_PP / LCM sat in the `false` column with a
            // comment explaining that their product was 14.61 rather than 1.
            // They are sigma-space samplers in this codebase (ddim_step et al.
            // are literally `x + dt*(x - pred_x0)/sigma`) seeded from the same
            // shared init_noise_sigma, so the explanation was a description of
            // the bug, not a justification. Moving them here is the fix, and
            // reverting get_input_scale to its old allow-list fails five rows.
            TEST_ASSERT(c_in < 0.999f,
                "A sigma-space scheduler must ask for input scaling; c_in == 1 is finding F1.");
            TEST_ASSERT(fabsf(prod - 1.0f) < 0.01f,
                "c_in(step 0) * init_noise_sigma must be ~1: a latent seeded at sigma_max and "
                "scaled by c_in is unit variance, which is what the denoiser was trained on.");
        } else {
            // Flow-match allocates no scaled copy at all, which is why the F1/D2
            // fixes are bit-identical for Wan/Hunyuan/Mochi/LTX-Video.
            TEST_ASSERT(c_in == 1.0f,
                "This scheduler must not ask for input scaling.");
            TEST_ASSERT(fabsf(prod - sigma) < 1e-6f, "c_in must be a no-op here.");
        }
        if (c.type == LLAMA_SCHEDULER_FLOW_MATCH) {
            TEST_ASSERT(fabsf(sigma - 1.0f) < 1e-6f,
                "Flow matching seeds at unit variance; that is why it needs no c_in.");
        }

        // ── THE TWO HALVES MUST AGREE ON *WHICH* SCHEME IS THE EXCEPTION ─────
        //
        // init_noise_sigma and get_input_scale each single out FLOW_MATCH and
        // nothing else. That is not a coincidence to be re-derived per scheme;
        // it is the invariant. Asserting the shape of the rule -- exactly one
        // scheme is unscaled, and it is the same one both functions except --
        // catches the failure mode where somebody adds a special case to one
        // function and not the other, which would leave the product silently off
        // by sigma_max for that scheme alone.
        const bool is_flow = (c.type == LLAMA_SCHEDULER_FLOW_MATCH);
        TEST_ASSERT((c_in == 1.0f) == is_flow,
            "Exactly one scheme -- FLOW_MATCH -- may return c_in == 1.0; get_input_scale "
            "and init_noise_sigma must except the same one.");
        TEST_ASSERT((sigma == 1.0f) == is_flow,
            "Exactly one scheme -- FLOW_MATCH -- may seed at unit variance.");

        // get_input_scale is the NON-MUTATING half of scale_model_input; the two
        // must agree, or the image pipeline and the video pipeline would scale by
        // different amounts from the same schedule.
        struct ggml_init_params gp = { 1024 * 1024, nullptr, false };
        struct ggml_context * gc = ggml_init(gp);
        TEST_ASSERT(gc != nullptr, "ggml_init failed");
        struct ggml_tensor * probe = ggml_new_tensor_1d(gc, GGML_TYPE_F32, 4);
        for (int i = 0; i < 4; i++) ((float *)probe->data)[i] = 1.0f;
        const float applied = llama_scheduler_scale_model_input(sched, probe, t0);
        TEST_ASSERT(applied == c_in,
            "scale_model_input and get_input_scale must return the same factor.");
        for (int i = 0; i < 4; i++) {
            TEST_ASSERT(fabsf(((float *)probe->data)[i] - c_in) < 1e-6f,
                "scale_model_input must actually multiply the sample by that factor.");
        }
        ggml_free(gc);
        llama_scheduler_free(sched);
    }

    TEST_PASS("input scale matches the seeding sigma (F1)");
    return 0;
}


int main(void) {
    printf("=== Video pipeline: sigma-space input contract (F1) ===\n\n");
    int failures = 0;
    failures += test_input_scale_matches_the_seeding_sigma();
    printf("\n=== Test Summary ===\n");
    if (failures) { printf("%d test(s) FAILED\n", failures); return 1; }
    printf("All tests passed!\n");
    return 0;
}
