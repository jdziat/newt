// Test program for llama-scheduler module
// Tests various noise schedulers for diffusion models

#include "llama-scheduler.h"
#include "ggml.h"
#include "../src/llama-flow-ancestral.h"
#include <limits>
#include <vector>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>

#define TEST_ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAILED: %s\n  %s\n", #cond, msg); \
        return 1; \
    } \
} while(0)

#define TEST_PASS(name) printf("PASSED: %s\n", name)

// Independent scalar coefficients and a distribution identity pin the RF
// convention (x=(1-t)*data+t*noise), rather than generic sigma-space Euler-A.
static int test_flow_ancestral() {
    llama_flow_ancestral_coefficients c;
    TEST_ASSERT(llama_flow_ancestral_coefficients_for(1, .5f, 1, c), "t=1 valid");
    TEST_ASSERT(std::abs(c.down-.25) < 1e-8 && std::abs(c.rescale-2.0/3) < 1e-8 &&
                std::abs(c.noise-std::sqrt(2.0)/3) < 1e-8, "independent eta=1 coefficients");
    TEST_ASSERT(llama_flow_ancestral_coefficients_for(.8f, .4f, .5f, c), "partial eta");
    TEST_ASSERT(std::abs(c.down-.3) < 1e-7 && std::abs(c.rescale-6.0/7) < 1e-7 &&
                std::abs(c.noise-std::sqrt(115.0)/35) < 1e-7, "independent partial-eta coefficients");
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (auto bad : std::vector<std::vector<float>>{{0,0,1}, {1.1f,1,1}, {.5f,.6f,1},
            {1,-.1f,1}, {1,.5f,-.1f}, {1,.5f,1.1f}, {nan,.5f,1}, {1,nan,1}, {1,.5f,nan}}) {
        TEST_ASSERT(!llama_flow_ancestral_coefficients_for(bad[0],bad[1],bad[2],c), "bad inputs refused");
    }
    const float x = 2, v = .4f;
    float y = 0;
    llama_flow_ancestral deterministic(0, 0);
    TEST_ASSERT(deterministic.step(&y,&x,&v,1,1,.5f) && std::abs(y-1.8f)<1e-6f, "eta0 Euler");
    llama_flow_ancestral a(1,0), b(1,0), other(1,1);
    // Terminal steps consume no RNG, including after a previous request's cancellation.
    TEST_ASSERT(a.step(&y,&x,&v,1,.25f,0) && std::abs(y-1.9f)<1e-6f, "terminal x-t*v");
    float ya, yb, yc;
    for (int i=0;i<4;++i) {
        TEST_ASSERT(a.step(&ya,&x,&v,1,1,.5f) && b.step(&yb,&x,&v,1,1,.5f) &&
                    other.step(&yc,&x,&v,1,1,.5f), "seeded steps");
        TEST_ASSERT(ya==yb, "seed zero repeatable, no terminal draw");
        TEST_ASSERT(ya!=yc, "different seeds differ");
    }
    llama_flow_ancestral fresh(1,0), reference(1,0);
    TEST_ASSERT(fresh.step(&ya,&x,&v,1,1,.5f) && reference.step(&yb,&x,&v,1,1,.5f) && ya==yb,
                "a partially consumed earlier request cannot change a fresh request");
    // Independent perfect-model identity: output mean (1-s)*data and variance s^2.
    // Input noise and ancestral noise have independent deterministic generators.
    std::mt19937_64 rng(0);
    std::normal_distribution<float> normal(0,1);
    llama_flow_ancestral stochastic(.5f,0);
    double sum=0, squares=0;
    for (int i=0;i<30000;++i) {
        const float eps=normal(rng), data=3, t=.8f, next=.4f;
        const float xi=(1-t)*data+t*eps, vi=eps-data;
        TEST_ASSERT(stochastic.step(&y,&xi,&vi,1,t,next), "oracle step");
        sum+=y; squares+=(double)y*y;
    }
    const double mean=sum/30000, variance=squares/30000-mean*mean;
    TEST_ASSERT(std::abs(mean-1.8)<.012 && std::abs(variance-.16)<.008, "flow mean/variance, not VE sigma noise");
    std::mt19937_64 initial_rng(0);
    std::normal_distribution<float> initial_normal(0,1);
    llama_flow_ancestral independent(1,0), partial(.5f,0);
    double correlation=0;
    for (int i=0;i<30000;++i) {
        const float zero=0, input=initial_normal(initial_rng);
        TEST_ASSERT(independent.step(&ya,&zero,&zero,1,1,.5f) &&
                    partial.step(&yb,&zero,&zero,1,1,.5f), "noise-only probes");
        const double noise=ya/(std::sqrt(2.0)/3);
        correlation+=noise*input;
        llama_flow_ancestral_coefficients_for(1,.5f,.5f,c);
        TEST_ASSERT(std::abs(noise-yb/c.noise)<1e-6, "eta variants share matched Gaussian draws");
    }
    TEST_ASSERT(std::abs(correlation/30000)<.025, "initial and ancestral seed0 streams decorrelated");
    TEST_PASS("test_flow_ancestral");
    return 0;
}

static int test_flow_ancestral_repeated_base_times() {
    // Real Base resolution-dependent schedules repeat after millisecond rounding.
    // Compare to a run with duplicate transitions omitted to verify both identity
    // output and unchanged RNG state, including normal_distribution's cached draw.
    for (auto size_steps : std::vector<std::vector<int>>{{2048,150}, {4096,8}, {4096,28}, {4096,150}}) {
        llama_scheduler_params p=llama_scheduler_default_params();
        p.scheduler_type=LLAMA_SCHEDULER_FLOW_MATCH;
        p.bfl_schedule=true;
        p.flow_exponential_shift=true;
        const int tokens=(size_steps[0]/16)*(size_steps[0]/16);
        p.flow_shift_mu=.5f+(tokens-256)*.65f/6144;
        llama_scheduler_ctx * scheduler=llama_scheduler_create(p);
        TEST_ASSERT(scheduler, "create Base schedule");
        const int steps=size_steps[1];
        llama_scheduler_set_timesteps(scheduler,steps);
        for (float eta : {0.0f, .5f, 1.0f}) {
            llama_flow_ancestral full(eta,0), skipped(eta,0);
            float actual[3]={2,-0.0f,-3}, expected[3]={2,-0.0f,-3};
            const float velocity[3]={.4f,-.2f,.7f};
            int repeated=0;
            for (int i=0;i<steps;++i) {
                const float t=llama_scheduler_get_timestep(scheduler,i)/1000.0f;
                const float next=i+1<steps?llama_scheduler_get_timestep(scheduler,i+1)/1000.0f:0;
                TEST_ASSERT(full.step(actual,actual,velocity,3,t,next), "rounded Base transition accepted in place");
                if (next==t) {
                    ++repeated;
                    llama_flow_ancestral_coefficients c;
                    TEST_ASSERT(llama_flow_ancestral_coefficients_for(t,next,eta,c) &&
                                c.down==t && c.rescale==1 && c.noise==0, "equal-time coefficients finite identity");
                } else {
                    TEST_ASSERT(skipped.step(expected,expected,velocity,3,t,next), "strictly descending reference");
                }
                TEST_ASSERT(std::memcmp(actual,expected,sizeof(actual))==0,
                            "duplicate transitions preserve bits and consume no Gaussian draws");
                for (float value : actual) TEST_ASSERT(std::isfinite(value), "Base output finite");
            }
            TEST_ASSERT(repeated>0, "regression schedule must exercise duplicate times");
        }
        llama_scheduler_free(scheduler);
    }
    TEST_PASS("test_flow_ancestral_repeated_base_times");
    return 0;
}

static int test_flow_ancestral_eta_zero_matches_scheduler() {
    ggml_init_params gp = {1024*1024, nullptr, false};
    ggml_context * gctx=ggml_init(gp);
    TEST_ASSERT(gctx, "allocate scalar tensors");
    ggml_tensor * x=ggml_new_tensor_1d(gctx,GGML_TYPE_F32,1);
    ggml_tensor * v=ggml_new_tensor_1d(gctx,GGML_TYPE_F32,1);
    ggml_tensor * out=ggml_new_tensor_1d(gctx,GGML_TYPE_F32,1);
    for (int steps : {8,28,150}) {
        llama_scheduler_params p=llama_scheduler_default_params();
        p.scheduler_type=LLAMA_SCHEDULER_FLOW_MATCH;
        p.bfl_schedule=true;
        p.flow_exponential_shift=true;
        p.flow_shift_mu=1.15f;
        llama_scheduler_ctx * scheduler=llama_scheduler_create(p);
        llama_scheduler_set_timesteps(scheduler,steps);
        llama_flow_ancestral ancestral(0,0);
        ggml_set_f32(x,2);
        ggml_set_f32(v,.4f);
        int n_sigmas = 0;
        const float * sigmas = llama_scheduler_get_sigmas(scheduler, &n_sigmas);
        for (int i=0;i<steps;++i) {
            const int ti=llama_scheduler_get_timestep(scheduler,i);
            int idx = i;
            for (int j = 0; j < steps; ++j) {
                if (llama_scheduler_get_timestep(scheduler, j) == ti) { idx = j; break; }
            }
            const float t_round = ti / 1000.0f;
            const float t = (idx < n_sigmas && fabsf(t_round - sigmas[idx]) > 1e-6f) ? sigmas[idx] : t_round;
            const float next = (idx + 1 < n_sigmas) ? sigmas[idx + 1] : 0.0f;
            float actual;
            TEST_ASSERT(ancestral.step(&actual,(float *)x->data,(float *)v->data,1,t,next), "schedule valid");
            llama_scheduler_step(scheduler,v,ti,x,out,0,0);
            TEST_ASSERT(actual==*(float *)out->data, "eta0 bit-identical at every scheduler step");
            *(float *)x->data=actual;
        }
        llama_scheduler_free(scheduler);
    }
    ggml_free(gctx);
    TEST_PASS("test_flow_ancestral_eta_zero_matches_scheduler");
    return 0;
}

// Test default parameters
static int test_default_params() {
    struct llama_scheduler_params params = llama_scheduler_default_params();

    TEST_ASSERT(params.scheduler_type == LLAMA_SCHEDULER_EULER, "Default scheduler should be Euler");
    TEST_ASSERT(params.beta_schedule == LLAMA_BETA_SCHEDULE_SCALED_LINEAR, "Default beta schedule should be scaled_linear");
    TEST_ASSERT(params.prediction_type == LLAMA_PREDICTION_EPSILON, "Default prediction should be epsilon");
    TEST_ASSERT(params.num_train_timesteps == 1000, "Default train timesteps should be 1000");
    TEST_ASSERT(fabsf(params.beta_start - 0.00085f) < 1e-6f, "Default beta_start should be 0.00085");
    TEST_ASSERT(fabsf(params.beta_end - 0.012f) < 1e-6f, "Default beta_end should be 0.012");

    TEST_PASS("test_default_params");
    return 0;
}

// Test scheduler creation and destruction
static int test_create_free() {
    struct llama_scheduler_params params = llama_scheduler_default_params();

    struct llama_scheduler_ctx * ctx = llama_scheduler_create(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create scheduler");

    llama_scheduler_free(ctx);
    llama_scheduler_free(nullptr);  // Should not crash

    TEST_PASS("test_create_free");
    return 0;
}

// Test all scheduler types can be created
static int test_all_scheduler_types() {
    struct llama_scheduler_params params = llama_scheduler_default_params();

    enum llama_scheduler_type types[] = {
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
    };

    const char * expected_names[] = {
        "DDPM",
        "DDIM",
        "DPM-Solver",
        "DPM-Solver++",
        "Euler",
        "Euler Ancestral",
        "LCM",
        "Flow Matching",
        "Heun",
        "DPM2",
    };

    int n_types = sizeof(types) / sizeof(types[0]);

    for (int i = 0; i < n_types; i++) {
        params.scheduler_type = types[i];
        struct llama_scheduler_ctx * ctx = llama_scheduler_create(params);
        TEST_ASSERT(ctx != nullptr, "Failed to create scheduler");

        const char * name = llama_scheduler_type_name(types[i]);
        TEST_ASSERT(strcmp(name, expected_names[i]) == 0, "Scheduler name mismatch");

        printf("  Created scheduler: %s\n", name);

        llama_scheduler_free(ctx);
    }

    TEST_PASS("test_all_scheduler_types");
    return 0;
}

// Test beta schedules
static int test_beta_schedules() {
    struct llama_scheduler_params params = llama_scheduler_default_params();

    enum llama_beta_schedule schedules[] = {
        LLAMA_BETA_SCHEDULE_LINEAR,
        LLAMA_BETA_SCHEDULE_SCALED_LINEAR,
        LLAMA_BETA_SCHEDULE_SQUAREDCOS_V2,
    };

    const char * expected_names[] = {
        "linear",
        "scaled_linear",
        "squaredcos_cap_v2",
    };

    int n_schedules = sizeof(schedules) / sizeof(schedules[0]);

    for (int i = 0; i < n_schedules; i++) {
        params.beta_schedule = schedules[i];
        struct llama_scheduler_ctx * ctx = llama_scheduler_create(params);
        TEST_ASSERT(ctx != nullptr, "Failed to create scheduler with beta schedule");

        const char * name = llama_beta_schedule_name(schedules[i]);
        TEST_ASSERT(strcmp(name, expected_names[i]) == 0, "Beta schedule name mismatch");

        printf("  Tested beta schedule: %s\n", name);

        // Check alphas_cumprod values are valid
        int n_alphas;
        const float * alphas = llama_scheduler_get_alphas_cumprod(ctx, &n_alphas);
        TEST_ASSERT(alphas != nullptr, "Failed to get alphas_cumprod");
        TEST_ASSERT(n_alphas == params.num_train_timesteps, "Wrong number of alphas");

        // Alphas should be monotonically decreasing and in (0, 1)
        for (int j = 0; j < n_alphas; j++) {
            TEST_ASSERT(alphas[j] > 0.0f && alphas[j] <= 1.0f, "Alpha out of range");
            if (j > 0) {
                TEST_ASSERT(alphas[j] < alphas[j-1], "Alphas should be monotonically decreasing");
            }
        }

        llama_scheduler_free(ctx);
    }

    TEST_PASS("test_beta_schedules");
    return 0;
}

// Test prediction types
static int test_prediction_types() {
    const char * epsilon_name = llama_prediction_type_name(LLAMA_PREDICTION_EPSILON);
    const char * v_name = llama_prediction_type_name(LLAMA_PREDICTION_V);
    const char * sample_name = llama_prediction_type_name(LLAMA_PREDICTION_SAMPLE);

    TEST_ASSERT(strcmp(epsilon_name, "epsilon") == 0, "Epsilon name mismatch");
    TEST_ASSERT(strcmp(v_name, "v_prediction") == 0, "V prediction name mismatch");
    TEST_ASSERT(strcmp(sample_name, "sample") == 0, "Sample name mismatch");

    TEST_PASS("test_prediction_types");
    return 0;
}

// Test timestep scheduling
static int test_timesteps() {
    struct llama_scheduler_params params = llama_scheduler_default_params();
    struct llama_scheduler_ctx * ctx = llama_scheduler_create(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create scheduler");

    // Test setting inference timesteps
    int num_steps = 50;
    llama_scheduler_set_timesteps(ctx, num_steps);

    int actual_steps = llama_scheduler_get_num_inference_steps(ctx);
    TEST_ASSERT(actual_steps == num_steps, "Wrong number of inference steps");

    // Check timesteps are in descending order
    for (int i = 0; i < num_steps - 1; i++) {
        int t = llama_scheduler_get_timestep(ctx, i);
        int t_next = llama_scheduler_get_timestep(ctx, i + 1);
        TEST_ASSERT(t > t_next, "Timesteps should be descending");
    }

    // Check first timestep is close to 999 and last is close to 0
    int first_t = llama_scheduler_get_timestep(ctx, 0);
    int last_t = llama_scheduler_get_timestep(ctx, num_steps - 1);
    TEST_ASSERT(first_t >= 990, "First timestep should be near max");
    TEST_ASSERT(last_t <= 20, "Last timestep should be near 0");

    llama_scheduler_free(ctx);

    TEST_PASS("test_timesteps");
    return 0;
}

// Test sigma values
static int test_sigmas() {
    struct llama_scheduler_params params = llama_scheduler_default_params();
    struct llama_scheduler_ctx * ctx = llama_scheduler_create(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create scheduler");

    int num_steps = 20;
    llama_scheduler_set_timesteps(ctx, num_steps);

    int n_sigmas;
    const float * sigmas = llama_scheduler_get_sigmas(ctx, &n_sigmas);
    TEST_ASSERT(sigmas != nullptr, "Failed to get sigmas");
    TEST_ASSERT(n_sigmas == num_steps + 1, "Wrong number of sigmas");  // +1 for final sigma=0

    // Sigmas should be monotonically decreasing (more to less noise)
    for (int i = 0; i < n_sigmas - 1; i++) {
        TEST_ASSERT(sigmas[i] >= sigmas[i+1], "Sigmas should be decreasing");
    }

    // Last sigma should be 0 (fully denoised)
    TEST_ASSERT(fabsf(sigmas[n_sigmas - 1]) < 1e-6f, "Last sigma should be 0");

    // First sigma should be positive (initial noise level)
    TEST_ASSERT(sigmas[0] > 0.0f, "First sigma should be positive");

    printf("  Sigma range: [%.4f, %.4f]\n", sigmas[n_sigmas - 1], sigmas[0]);

    // Test init_noise_sigma
    float init_sigma = llama_scheduler_init_noise_sigma(ctx);
    TEST_ASSERT(fabsf(init_sigma - sigmas[0]) < 1e-6f, "init_noise_sigma should match first sigma");

    llama_scheduler_free(ctx);

    TEST_PASS("test_sigmas");
    return 0;
}

// Test sigma/timestep conversion
static int test_sigma_timestep_conversion() {
    struct llama_scheduler_params params = llama_scheduler_default_params();
    struct llama_scheduler_ctx * ctx = llama_scheduler_create(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create scheduler");

    // Test conversion at various timesteps
    int test_timesteps[] = {0, 100, 500, 750, 999};
    int n_tests = sizeof(test_timesteps) / sizeof(test_timesteps[0]);

    for (int i = 0; i < n_tests; i++) {
        int t = test_timesteps[i];
        float sigma = llama_scheduler_timestep_to_sigma(ctx, t);
        TEST_ASSERT(sigma >= 0.0f, "Sigma should be non-negative");

        // Note: sigma_to_timestep is an approximate inverse
        int t_back = llama_scheduler_sigma_to_timestep(ctx, sigma);
        // Allow some tolerance due to discretization
        TEST_ASSERT(abs(t_back - t) <= 1, "Timestep conversion roundtrip failed");
    }

    llama_scheduler_free(ctx);

    TEST_PASS("test_sigma_timestep_conversion");
    return 0;
}

// Helper: create a test tensor with random values
static struct ggml_tensor * create_test_tensor(struct ggml_context * ctx, int c, int h, int w) {
    struct ggml_tensor * tensor = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w, h, c);
    float * data = (float *)tensor->data;
    int n = c * h * w;
    for (int i = 0; i < n; i++) {
        data[i] = (float)(rand() % 1000) / 1000.0f - 0.5f;
    }
    return tensor;
}

// Helper: compute tensor norm
static float tensor_norm(const struct ggml_tensor * tensor) {
    const float * data = (const float *)tensor->data;
    int n = (int)ggml_nelements(tensor);
    float sum_sq = 0.0f;
    for (int i = 0; i < n; i++) {
        sum_sq += data[i] * data[i];
    }
    return sqrtf(sum_sq / n);
}

// Test add_noise
static int test_add_noise() {
    struct llama_scheduler_params params = llama_scheduler_default_params();
    struct llama_scheduler_ctx * ctx = llama_scheduler_create(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create scheduler");

    // Create GGML context
    struct ggml_init_params gparams;
    gparams.mem_size = 1024 * 1024;
    gparams.mem_buffer = nullptr;
    gparams.no_alloc = false;

    struct ggml_context * gctx = ggml_init(gparams);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    // Create sample and noise tensors (4x8x8 latent)
    struct ggml_tensor * sample = create_test_tensor(gctx, 4, 8, 8);
    struct ggml_tensor * noise = create_test_tensor(gctx, 4, 8, 8);

    // Store original sample
    float original_norm = tensor_norm(sample);

    // Add noise at high timestep
    int high_timestep = 999;
    llama_scheduler_add_noise(ctx, sample, noise, high_timestep);

    float noisy_norm = tensor_norm(sample);

    // Sample should have more energy after adding noise at high timestep
    // (noise dominates at t=999)
    printf("  Original norm: %.4f, Noisy norm (t=999): %.4f\n", original_norm, noisy_norm);
    TEST_ASSERT(noisy_norm > 0.0f, "Noisy sample should have non-zero norm");

    ggml_free(gctx);
    llama_scheduler_free(ctx);

    TEST_PASS("test_add_noise");
    return 0;
}

// Test a single denoising step
static int test_denoising_step() {
    struct llama_scheduler_params params = llama_scheduler_default_params();
    params.scheduler_type = LLAMA_SCHEDULER_EULER;
    struct llama_scheduler_ctx * ctx = llama_scheduler_create(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create scheduler");

    llama_scheduler_set_timesteps(ctx, 20);

    // Create GGML context
    struct ggml_init_params gparams;
    gparams.mem_size = 1024 * 1024;
    gparams.mem_buffer = nullptr;
    gparams.no_alloc = false;

    struct ggml_context * gctx = ggml_init(gparams);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    // Create tensors
    struct ggml_tensor * sample = create_test_tensor(gctx, 4, 8, 8);
    struct ggml_tensor * model_output = create_test_tensor(gctx, 4, 8, 8);
    struct ggml_tensor * prev_sample = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 8, 8, 4);

    // Get first timestep
    int timestep = llama_scheduler_get_timestep(ctx, 0);

    // Perform denoising step
    llama_scheduler_step(ctx, model_output, timestep, sample, prev_sample, 0.0f, 42);

    // Check prev_sample has valid values
    float prev_norm = tensor_norm(prev_sample);
    TEST_ASSERT(prev_norm > 0.0f && !std::isnan(prev_norm) && !std::isinf(prev_norm),
               "Previous sample should have valid non-zero norm");

    printf("  Denoising step completed, prev_sample norm: %.4f\n", prev_norm);

    ggml_free(gctx);
    llama_scheduler_free(ctx);

    TEST_PASS("test_denoising_step");
    return 0;
}

// Test full denoising loop with Euler scheduler
static int test_full_euler_loop() {
    struct llama_scheduler_params params = llama_scheduler_default_params();
    params.scheduler_type = LLAMA_SCHEDULER_EULER;
    struct llama_scheduler_ctx * ctx = llama_scheduler_create(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create scheduler");

    int num_steps = 10;
    llama_scheduler_set_timesteps(ctx, num_steps);

    // Create GGML context
    struct ggml_init_params gparams;
    gparams.mem_size = 4 * 1024 * 1024;
    gparams.mem_buffer = nullptr;
    gparams.no_alloc = false;

    struct ggml_context * gctx = ggml_init(gparams);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    // Create latent tensor (4x8x8)
    struct ggml_tensor * latent = create_test_tensor(gctx, 4, 8, 8);
    struct ggml_tensor * temp = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 8, 8, 4);

    printf("  Running %d Euler steps:\n", num_steps);

    for (int i = 0; i < num_steps; i++) {
        int timestep = llama_scheduler_get_timestep(ctx, i);

        // Create mock model output (predicting noise)
        struct ggml_tensor * model_output = create_test_tensor(gctx, 4, 8, 8);

        // Perform step
        llama_scheduler_step(ctx, model_output, timestep, latent, temp, 0.0f, 42 + i);

        // Copy result back
        memcpy(latent->data, temp->data, ggml_nbytes(latent));

        float norm = tensor_norm(latent);
        printf("    Step %d (t=%d): norm=%.4f\n", i, timestep, norm);

        TEST_ASSERT(!std::isnan(norm) && !std::isinf(norm), "Latent should have valid norm");
    }

    ggml_free(gctx);
    llama_scheduler_free(ctx);

    TEST_PASS("test_full_euler_loop");
    return 0;
}

// Test DDIM with different eta values
static int test_ddim_eta() {
    struct llama_scheduler_params params = llama_scheduler_default_params();
    params.scheduler_type = LLAMA_SCHEDULER_DDIM;
    struct llama_scheduler_ctx * ctx = llama_scheduler_create(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create DDIM scheduler");

    int num_steps = 5;
    llama_scheduler_set_timesteps(ctx, num_steps);

    // Create GGML context
    struct ggml_init_params gparams;
    gparams.mem_size = 2 * 1024 * 1024;
    gparams.mem_buffer = nullptr;
    gparams.no_alloc = false;

    struct ggml_context * gctx = ggml_init(gparams);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    // Test with eta=0 (deterministic) and eta=1 (stochastic)
    float eta_values[] = {0.0f, 0.5f, 1.0f};
    int n_eta = sizeof(eta_values) / sizeof(eta_values[0]);

    for (int e = 0; e < n_eta; e++) {
        float eta = eta_values[e];
        printf("  Testing DDIM with eta=%.1f:\n", eta);

        struct ggml_tensor * sample = create_test_tensor(gctx, 4, 8, 8);
        struct ggml_tensor * prev = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 8, 8, 4);

        for (int i = 0; i < num_steps; i++) {
            int timestep = llama_scheduler_get_timestep(ctx, i);
            struct ggml_tensor * model_output = create_test_tensor(gctx, 4, 8, 8);

            llama_scheduler_step(ctx, model_output, timestep, sample, prev, eta, 42);

            memcpy(sample->data, prev->data, ggml_nbytes(sample));

            float norm = tensor_norm(sample);
            TEST_ASSERT(!std::isnan(norm) && !std::isinf(norm), "Sample should have valid norm");
        }

        float final_norm = tensor_norm(sample);
        printf("    Final norm: %.4f\n", final_norm);
    }

    ggml_free(gctx);
    llama_scheduler_free(ctx);

    TEST_PASS("test_ddim_eta");
    return 0;
}

// Test custom timestep schedule
static int test_custom_timesteps() {
    struct llama_scheduler_params params = llama_scheduler_default_params();
    struct llama_scheduler_ctx * ctx = llama_scheduler_create(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create scheduler");

    // Set custom timesteps
    int custom_timesteps[] = {999, 800, 600, 400, 200, 0};
    int n_custom = sizeof(custom_timesteps) / sizeof(custom_timesteps[0]);

    llama_scheduler_set_timesteps_custom(ctx, custom_timesteps, n_custom);

    int actual_steps = llama_scheduler_get_num_inference_steps(ctx);
    TEST_ASSERT(actual_steps == n_custom, "Wrong number of custom timesteps");

    for (int i = 0; i < n_custom; i++) {
        int t = llama_scheduler_get_timestep(ctx, i);
        TEST_ASSERT(t == custom_timesteps[i], "Custom timestep mismatch");
    }

    llama_scheduler_free(ctx);

    TEST_PASS("test_custom_timesteps");
    return 0;
}

// Test LCM scheduler (few steps)
static int test_lcm_scheduler() {
    struct llama_scheduler_params params = llama_scheduler_default_params();
    params.scheduler_type = LLAMA_SCHEDULER_LCM;
    struct llama_scheduler_ctx * ctx = llama_scheduler_create(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create LCM scheduler");

    // LCM typically uses very few steps
    int num_steps = 4;
    llama_scheduler_set_timesteps(ctx, num_steps);

    int actual_steps = llama_scheduler_get_num_inference_steps(ctx);
    TEST_ASSERT(actual_steps == num_steps, "Wrong number of LCM steps");

    printf("  LCM timesteps (%d steps): ", num_steps);
    for (int i = 0; i < num_steps; i++) {
        printf("%d ", llama_scheduler_get_timestep(ctx, i));
    }
    printf("\n");

    llama_scheduler_free(ctx);

    TEST_PASS("test_lcm_scheduler");
    return 0;
}

// Test flow matching scheduler
static int test_flow_matching() {
    struct llama_scheduler_params params = llama_scheduler_default_params();
    params.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;
    params.shift = 3.0f;  // Typical shift for FLUX models
    struct llama_scheduler_ctx * ctx = llama_scheduler_create(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create Flow Matching scheduler");

    int num_steps = 20;
    llama_scheduler_set_timesteps(ctx, num_steps);

    // Create GGML context
    struct ggml_init_params gparams;
    gparams.mem_size = 2 * 1024 * 1024;
    gparams.mem_buffer = nullptr;
    gparams.no_alloc = false;

    struct ggml_context * gctx = ggml_init(gparams);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    struct ggml_tensor * sample = create_test_tensor(gctx, 4, 8, 8);
    struct ggml_tensor * prev = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 8, 8, 4);

    printf("  Running %d Flow Matching steps (shift=%.1f):\n", num_steps, params.shift);

    for (int i = 0; i < num_steps; i++) {
        int timestep = llama_scheduler_get_timestep(ctx, i);

        // In flow matching, model predicts velocity
        struct ggml_tensor * velocity = create_test_tensor(gctx, 4, 8, 8);

        llama_scheduler_step(ctx, velocity, timestep, sample, prev, 0.0f, 42);

        memcpy(sample->data, prev->data, ggml_nbytes(sample));

        float norm = tensor_norm(sample);
        TEST_ASSERT(!std::isnan(norm) && !std::isinf(norm), "Sample should have valid norm");
    }

    float final_norm = tensor_norm(sample);
    printf("    Final norm: %.4f\n", final_norm);

    ggml_free(gctx);
    llama_scheduler_free(ctx);

    TEST_PASS("test_flow_matching");
    return 0;
}

// Test DPM-Solver++ (multistep)
static int test_dpm_solver_pp() {
    struct llama_scheduler_params params = llama_scheduler_default_params();
    params.scheduler_type = LLAMA_SCHEDULER_DPM_SOLVER_PP;
    params.solver_order = 2;
    struct llama_scheduler_ctx * ctx = llama_scheduler_create(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create DPM-Solver++ scheduler");

    int num_steps = 15;
    llama_scheduler_set_timesteps(ctx, num_steps);

    // Create GGML context
    struct ggml_init_params gparams;
    gparams.mem_size = 2 * 1024 * 1024;
    gparams.mem_buffer = nullptr;
    gparams.no_alloc = false;

    struct ggml_context * gctx = ggml_init(gparams);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    struct ggml_tensor * sample = create_test_tensor(gctx, 4, 8, 8);
    struct ggml_tensor * prev = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 8, 8, 4);

    printf("  Running %d DPM-Solver++ steps (order=%d):\n", num_steps, params.solver_order);

    for (int i = 0; i < num_steps; i++) {
        int timestep = llama_scheduler_get_timestep(ctx, i);
        struct ggml_tensor * model_output = create_test_tensor(gctx, 4, 8, 8);

        llama_scheduler_step(ctx, model_output, timestep, sample, prev, 0.0f, 42);

        memcpy(sample->data, prev->data, ggml_nbytes(sample));

        float norm = tensor_norm(sample);
        TEST_ASSERT(!std::isnan(norm) && !std::isinf(norm), "Sample should have valid norm");
    }

    float final_norm = tensor_norm(sample);
    printf("    Final norm: %.4f\n", final_norm);

    ggml_free(gctx);
    llama_scheduler_free(ctx);

    TEST_PASS("test_dpm_solver_pp");
    return 0;
}

// Test scale_model_input
static int test_scale_model_input() {
    struct llama_scheduler_params params = llama_scheduler_default_params();
    params.scheduler_type = LLAMA_SCHEDULER_EULER;
    struct llama_scheduler_ctx * ctx = llama_scheduler_create(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create scheduler");

    llama_scheduler_set_timesteps(ctx, 20);

    // Create GGML context
    struct ggml_init_params gparams;
    gparams.mem_size = 1024 * 1024;
    gparams.mem_buffer = nullptr;
    gparams.no_alloc = false;

    struct ggml_context * gctx = ggml_init(gparams);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    struct ggml_tensor * sample = create_test_tensor(gctx, 4, 8, 8);
    float original_norm = tensor_norm(sample);

    int timestep = llama_scheduler_get_timestep(ctx, 0);
    float scale = llama_scheduler_scale_model_input(ctx, sample, timestep);

    float scaled_norm = tensor_norm(sample);

    printf("  Original norm: %.4f, Scale: %.4f, Scaled norm: %.4f\n",
           original_norm, scale, scaled_norm);

    // For Euler, input scaling should reduce the norm
    TEST_ASSERT(scale > 0.0f && scale <= 1.0f, "Scale should be in (0, 1]");
    TEST_ASSERT(fabsf(scaled_norm - original_norm * scale) < 0.01f,
               "Scaled norm should match expected");

    ggml_free(gctx);
    llama_scheduler_free(ctx);

    TEST_PASS("test_scale_model_input");
    return 0;
}

// Test Heun scheduler (2nd order predictor-corrector)
static int test_heun_scheduler() {
    struct llama_scheduler_params params = llama_scheduler_default_params();
    params.scheduler_type = LLAMA_SCHEDULER_HEUN;
    struct llama_scheduler_ctx * ctx = llama_scheduler_create(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create Heun scheduler");

    int num_steps = 20;
    llama_scheduler_set_timesteps(ctx, num_steps);

    // Create GGML context
    struct ggml_init_params gparams;
    gparams.mem_size = 2 * 1024 * 1024;
    gparams.mem_buffer = nullptr;
    gparams.no_alloc = false;

    struct ggml_context * gctx = ggml_init(gparams);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    struct ggml_tensor * sample = create_test_tensor(gctx, 4, 8, 8);
    struct ggml_tensor * prev = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 8, 8, 4);

    printf("  Running %d Heun steps (2nd order predictor-corrector):\n", num_steps);

    float initial_norm = tensor_norm(sample);
    printf("    Initial norm: %.4f\n", initial_norm);

    for (int i = 0; i < num_steps; i++) {
        int timestep = llama_scheduler_get_timestep(ctx, i);

        // Create mock model output (predicting noise)
        struct ggml_tensor * model_output = create_test_tensor(gctx, 4, 8, 8);

        llama_scheduler_step(ctx, model_output, timestep, sample, prev, 0.0f, 42 + i);

        memcpy(sample->data, prev->data, ggml_nbytes(sample));

        float norm = tensor_norm(sample);
        TEST_ASSERT(!std::isnan(norm) && !std::isinf(norm), "Sample should have valid norm");
    }

    float final_norm = tensor_norm(sample);
    printf("    Final norm: %.4f\n", final_norm);

    // Test that sigma schedule is decreasing (denoising)
    int n_sigmas;
    const float * sigmas = llama_scheduler_get_sigmas(ctx, &n_sigmas);
    TEST_ASSERT(sigmas != nullptr, "Failed to get sigmas");
    for (int i = 0; i < n_sigmas - 1; i++) {
        TEST_ASSERT(sigmas[i] >= sigmas[i+1], "Heun sigmas should be decreasing");
    }

    ggml_free(gctx);
    llama_scheduler_free(ctx);

    TEST_PASS("test_heun_scheduler");
    return 0;
}

// Test DPM2 scheduler (2nd order DPM-Solver)
static int test_dpm2_scheduler() {
    struct llama_scheduler_params params = llama_scheduler_default_params();
    params.scheduler_type = LLAMA_SCHEDULER_DPM2;
    struct llama_scheduler_ctx * ctx = llama_scheduler_create(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create DPM2 scheduler");

    int num_steps = 20;
    llama_scheduler_set_timesteps(ctx, num_steps);

    // Create GGML context
    struct ggml_init_params gparams;
    gparams.mem_size = 2 * 1024 * 1024;
    gparams.mem_buffer = nullptr;
    gparams.no_alloc = false;

    struct ggml_context * gctx = ggml_init(gparams);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    struct ggml_tensor * sample = create_test_tensor(gctx, 4, 8, 8);
    struct ggml_tensor * prev = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 8, 8, 4);

    printf("  Running %d DPM2 steps (2nd order DPM-Solver):\n", num_steps);

    float initial_norm = tensor_norm(sample);
    printf("    Initial norm: %.4f\n", initial_norm);

    for (int i = 0; i < num_steps; i++) {
        int timestep = llama_scheduler_get_timestep(ctx, i);

        // Create mock model output (predicting noise)
        struct ggml_tensor * model_output = create_test_tensor(gctx, 4, 8, 8);

        llama_scheduler_step(ctx, model_output, timestep, sample, prev, 0.0f, 42 + i);

        memcpy(sample->data, prev->data, ggml_nbytes(sample));

        float norm = tensor_norm(sample);
        TEST_ASSERT(!std::isnan(norm) && !std::isinf(norm), "Sample should have valid norm");
    }

    float final_norm = tensor_norm(sample);
    printf("    Final norm: %.4f\n", final_norm);

    // Test that sigma schedule is decreasing (denoising)
    int n_sigmas;
    const float * sigmas = llama_scheduler_get_sigmas(ctx, &n_sigmas);
    TEST_ASSERT(sigmas != nullptr, "Failed to get sigmas");
    for (int i = 0; i < n_sigmas - 1; i++) {
        TEST_ASSERT(sigmas[i] >= sigmas[i+1], "DPM2 sigmas should be decreasing");
    }

    ggml_free(gctx);
    llama_scheduler_free(ctx);

    TEST_PASS("test_dpm2_scheduler");
    return 0;
}

// Test that Heun and DPM2 scale model input correctly
static int test_heun_dpm2_input_scaling() {
    // Test Heun input scaling
    {
        struct llama_scheduler_params params = llama_scheduler_default_params();
        params.scheduler_type = LLAMA_SCHEDULER_HEUN;
        struct llama_scheduler_ctx * ctx = llama_scheduler_create(params);
        TEST_ASSERT(ctx != nullptr, "Failed to create Heun scheduler");

        llama_scheduler_set_timesteps(ctx, 20);

        struct ggml_init_params gparams;
        gparams.mem_size = 1024 * 1024;
        gparams.mem_buffer = nullptr;
        gparams.no_alloc = false;

        struct ggml_context * gctx = ggml_init(gparams);
        struct ggml_tensor * sample = create_test_tensor(gctx, 4, 8, 8);

        float original_norm = tensor_norm(sample);
        int timestep = llama_scheduler_get_timestep(ctx, 0);
        float scale = llama_scheduler_scale_model_input(ctx, sample, timestep);
        float scaled_norm = tensor_norm(sample);

        printf("  Heun input scaling: original=%.4f, scale=%.4f, scaled=%.4f\n",
               original_norm, scale, scaled_norm);

        TEST_ASSERT(scale > 0.0f && scale <= 1.0f, "Heun scale should be in (0, 1]");
        TEST_ASSERT(fabsf(scaled_norm - original_norm * scale) < 0.01f,
                   "Heun scaled norm should match expected");

        ggml_free(gctx);
        llama_scheduler_free(ctx);
    }

    // Test DPM2 input scaling
    {
        struct llama_scheduler_params params = llama_scheduler_default_params();
        params.scheduler_type = LLAMA_SCHEDULER_DPM2;
        struct llama_scheduler_ctx * ctx = llama_scheduler_create(params);
        TEST_ASSERT(ctx != nullptr, "Failed to create DPM2 scheduler");

        llama_scheduler_set_timesteps(ctx, 20);

        struct ggml_init_params gparams;
        gparams.mem_size = 1024 * 1024;
        gparams.mem_buffer = nullptr;
        gparams.no_alloc = false;

        struct ggml_context * gctx = ggml_init(gparams);
        struct ggml_tensor * sample = create_test_tensor(gctx, 4, 8, 8);

        float original_norm = tensor_norm(sample);
        int timestep = llama_scheduler_get_timestep(ctx, 0);
        float scale = llama_scheduler_scale_model_input(ctx, sample, timestep);
        float scaled_norm = tensor_norm(sample);

        printf("  DPM2 input scaling: original=%.4f, scale=%.4f, scaled=%.4f\n",
               original_norm, scale, scaled_norm);

        TEST_ASSERT(scale > 0.0f && scale <= 1.0f, "DPM2 scale should be in (0, 1]");
        TEST_ASSERT(fabsf(scaled_norm - original_norm * scale) < 0.01f,
                   "DPM2 scaled norm should match expected");

        ggml_free(gctx);
        llama_scheduler_free(ctx);
    }

    TEST_PASS("test_heun_dpm2_input_scaling");
    return 0;
}

// Test flow matching strength-to-sigma mapping for img2img
// With shift>1, strength should map to sigma directly, not linearly to step index
static int test_flow_matching_img2img_strength() {
    struct llama_scheduler_params params = llama_scheduler_default_params();
    params.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;
    params.shift = 5.0f;  // Wan shift
    struct llama_scheduler_ctx * ctx = llama_scheduler_create(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create Flow Matching scheduler");

    int num_steps = 20;
    llama_scheduler_set_timesteps(ctx, num_steps);

    int n_sigmas;
    const float * sigmas = llama_scheduler_get_sigmas(ctx, &n_sigmas);
    TEST_ASSERT(sigmas != nullptr, "Failed to get sigmas");

    printf("  Flow matching sigmas (shift=5.0, 20 steps):\n");
    for (int i = 0; i < n_sigmas; i++) {
        printf("    sigmas[%d] = %.4f\n", i, sigmas[i]);
    }

    // Test find_step_for_sigma: strength=0.3 should map to a step with sigma ~0.3
    {
        float target_sigma = 0.3f;
        int step = llama_scheduler_find_step_for_sigma(ctx, target_sigma);
        float actual_sigma = sigmas[step];
        printf("  target_sigma=%.2f -> step=%d, actual_sigma=%.4f\n",
               target_sigma, step, actual_sigma);

        // The actual sigma at the found step should be close to target
        TEST_ASSERT(fabsf(actual_sigma - target_sigma) < 0.1f,
                   "Sigma at found step should be within 0.1 of target");

        // With shift=5.0, step for sigma=0.3 should be near the end (step 17-18)
        // NOT at step 14 (which has sigma ~0.64 due to shift)
        TEST_ASSERT(step >= 15, "Low sigma should map to late step with high shift");
    }

    // Test find_step_for_sigma: strength=0.5 should map to sigma ~0.5
    {
        float target_sigma = 0.5f;
        int step = llama_scheduler_find_step_for_sigma(ctx, target_sigma);
        float actual_sigma = sigmas[step];
        printf("  target_sigma=%.2f -> step=%d, actual_sigma=%.4f\n",
               target_sigma, step, actual_sigma);

        TEST_ASSERT(fabsf(actual_sigma - target_sigma) < 0.1f,
                   "Sigma at found step should be within 0.1 of target");
    }

    // Test find_step_for_sigma: strength=1.0 should map to step 0 (full denoise)
    {
        float target_sigma = 1.0f;
        int step = llama_scheduler_find_step_for_sigma(ctx, target_sigma);
        printf("  target_sigma=1.0 -> step=%d\n", step);
        TEST_ASSERT(step == 0, "Full strength should map to first step");
    }

    // Test add_noise_at_sigma: verify noise level matches sigma
    {
        struct ggml_init_params gparams;
        gparams.mem_size = 1024 * 1024;
        gparams.mem_buffer = nullptr;
        gparams.no_alloc = false;

        struct ggml_context * gctx = ggml_init(gparams);
        TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

        // Create a "clean" sample (all 1.0) and noise (all 0.0)
        struct ggml_tensor * sample = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 8, 8, 4);
        struct ggml_tensor * noise = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 8, 8, 4);

        float * sample_data = (float *)sample->data;
        float * noise_data = (float *)noise->data;
        int n = (int)ggml_nelements(sample);

        for (int i = 0; i < n; i++) {
            sample_data[i] = 1.0f;
            noise_data[i] = 0.0f;
        }

        float sigma = 0.3f;
        llama_scheduler_add_noise_at_sigma(ctx, sample, noise, sigma);

        // With noise=0, result should be (1-sigma)*1 + sigma*0 = 1-sigma = 0.7
        float expected = 1.0f - sigma;
        float actual = sample_data[0];
        printf("  add_noise_at_sigma(sigma=%.2f): expected=%.4f, actual=%.4f\n",
               sigma, expected, actual);

        TEST_ASSERT(fabsf(actual - expected) < 1e-5f,
                   "add_noise_at_sigma should use exact sigma value");

        ggml_free(gctx);
    }

    // Verify that the old linear approach gives wrong sigma at low strength
    {
        float strength = 0.3f;
        int denoise_steps_linear = (int)(num_steps * strength);  // 6
        int start_step_linear = num_steps - denoise_steps_linear;  // 14
        float sigma_linear = sigmas[start_step_linear];

        int start_step_sigma = llama_scheduler_find_step_for_sigma(ctx, strength);
        float sigma_correct = sigmas[start_step_sigma];

        printf("  strength=0.3: linear approach -> step=%d sigma=%.4f; "
               "sigma-based -> step=%d sigma=%.4f\n",
               start_step_linear, sigma_linear, start_step_sigma, sigma_correct);

        // Linear approach gives sigma much higher than 0.3 with shift=5
        TEST_ASSERT(sigma_linear > 0.5f,
                   "Linear approach should give too-high sigma with shift=5");
        TEST_ASSERT(sigma_correct < 0.5f,
                   "Sigma-based approach should give sigma close to strength");
    }

    llama_scheduler_free(ctx);

    // Also test with shift=1.0 (no shift) - both approaches should agree
    {
        params.shift = 1.0f;
        ctx = llama_scheduler_create(params);
        TEST_ASSERT(ctx != nullptr, "Failed to create scheduler with shift=1");
        llama_scheduler_set_timesteps(ctx, num_steps);

        sigmas = llama_scheduler_get_sigmas(ctx, &n_sigmas);

        float strength = 0.3f;
        int denoise_steps_linear = (int)(num_steps * strength);
        int start_step_linear = num_steps - denoise_steps_linear;
        float sigma_linear = sigmas[start_step_linear];

        int start_step_sigma = llama_scheduler_find_step_for_sigma(ctx, strength);
        float sigma_correct = sigmas[start_step_sigma];

        printf("  shift=1.0, strength=0.3: linear step=%d sigma=%.4f; "
               "sigma-based step=%d sigma=%.4f\n",
               start_step_linear, sigma_linear, start_step_sigma, sigma_correct);

        // With no shift, both should give similar results
        TEST_ASSERT(fabsf(sigma_linear - sigma_correct) < 0.15f,
                   "With no shift, both approaches should roughly agree");

        llama_scheduler_free(ctx);
    }

    TEST_PASS("test_flow_matching_img2img_strength");
    return 0;
}

int main(int argc, char ** argv) {
    (void)argc;
    (void)argv;

    printf("=== Llama Scheduler Tests ===\n\n");

    int failures = 0;

    failures += test_flow_ancestral();
    failures += test_flow_ancestral_repeated_base_times();
    failures += test_flow_ancestral_eta_zero_matches_scheduler();
    failures += test_default_params();
    failures += test_create_free();
    failures += test_all_scheduler_types();
    failures += test_beta_schedules();
    failures += test_prediction_types();
    failures += test_timesteps();
    failures += test_sigmas();
    failures += test_sigma_timestep_conversion();
    failures += test_add_noise();
    failures += test_denoising_step();
    failures += test_full_euler_loop();
    failures += test_ddim_eta();
    failures += test_custom_timesteps();
    failures += test_lcm_scheduler();
    failures += test_flow_matching();
    failures += test_dpm_solver_pp();
    failures += test_scale_model_input();
    failures += test_heun_scheduler();
    failures += test_dpm2_scheduler();
    failures += test_heun_dpm2_input_scaling();
    failures += test_flow_matching_img2img_strength();

    printf("\n=== Test Summary ===\n");
    if (failures == 0) {
        printf("All tests passed!\n");
        return 0;
    }
    printf("%d test(s) failed.\n", failures);
    return 1;
}
