#ifndef LLAMA_SCHEDULER_H
#define LLAMA_SCHEDULER_H

#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

//
// Llama Noise Scheduler
//
// This module implements various noise schedulers for diffusion models.
// Schedulers control how noise is added and removed during the diffusion process.
//
// Supported schedulers:
// - DDPM: Original denoising diffusion probabilistic model (1000 steps)
// - DDIM: Denoising diffusion implicit models (deterministic, 50-100 steps)
// - DPM-Solver: Fast ODE solver for diffusion (10-25 steps)
// - DPM-Solver++: Improved DPM-Solver with better stability
// - Euler: Simple Euler method (good quality)
// - Euler Ancestral: Euler with stochastic noise injection
// - LCM: Latent consistency models (4-8 steps)
// - Flow Matching: Continuous normalizing flows (for FLUX models)
// - Heun: 2nd order predictor-corrector method (better accuracy than Euler)
// - DPM2: 2nd order DPM-Solver (2 function evaluations per step)
//

//
// Scheduler types
//

enum llama_scheduler_type {
    LLAMA_SCHEDULER_DDPM         = 0,  // Original DDPM, 1000 steps typical
    LLAMA_SCHEDULER_DDIM         = 1,  // Deterministic DDIM, 50-100 steps
    LLAMA_SCHEDULER_DPM_SOLVER   = 2,  // DPM-Solver, 10-25 steps
    LLAMA_SCHEDULER_DPM_SOLVER_PP= 3,  // DPM-Solver++, 10-25 steps
    LLAMA_SCHEDULER_EULER        = 4,  // Euler method
    LLAMA_SCHEDULER_EULER_A      = 5,  // Euler Ancestral (stochastic)
    LLAMA_SCHEDULER_LCM          = 6,  // Latent Consistency Model, 4-8 steps
    LLAMA_SCHEDULER_FLOW_MATCH   = 7,  // Flow Matching (FLUX models)
    LLAMA_SCHEDULER_HEUN         = 8,  // Heun (2nd order predictor-corrector)
    LLAMA_SCHEDULER_DPM2         = 9,  // DPM2 (2nd order DPM-Solver)
    LLAMA_SCHEDULER_DPM_PP_2M_V2 = 10, // DPM++2M v2 (improved numerical stability)
    LLAMA_SCHEDULER_DPM_PP_2S_A  = 11, // DPM++2S ancestral (2nd order with noise)
    LLAMA_SCHEDULER_IPNDM        = 12, // IPNDM (4th order linear multistep)
};

//
// Beta schedule types
//

enum llama_beta_schedule {
    LLAMA_BETA_SCHEDULE_LINEAR          = 0,  // Linear schedule
    LLAMA_BETA_SCHEDULE_SCALED_LINEAR   = 1,  // Scaled linear (SD default)
    LLAMA_BETA_SCHEDULE_SQUAREDCOS_V2   = 2,  // Squared cosine cap v2
};

//
// Prediction types
//

enum llama_prediction_type {
    LLAMA_PREDICTION_EPSILON   = 0,  // Predict noise (epsilon)
    LLAMA_PREDICTION_V         = 1,  // Predict v (velocity)
    LLAMA_PREDICTION_SAMPLE    = 2,  // Predict sample directly
};

//
// Sigma schedule types (orthogonal to sampler choice)
//

enum llama_sigma_schedule {
    LLAMA_SIGMA_DEFAULT     = 0,  // Scheduler's native schedule
    LLAMA_SIGMA_KARRAS      = 1,  // Karras et al. (most popular, recommended)
    LLAMA_SIGMA_EXPONENTIAL = 2,  // Geometric/exponential spacing
    LLAMA_SIGMA_SGM_UNIFORM = 3,  // Uniform in log-sigma space
    LLAMA_SIGMA_SIMPLE      = 4,  // Linear in sigma space
    LLAMA_SIGMA_SMOOTHSTEP  = 5,  // Smoothstep (3t^2 - 2t^3) interpolation
    LLAMA_SIGMA_BONG_TAN    = 6,  // Tangent-based nonlinear spacing
};

//
// Scheduler context (opaque)
//

struct llama_scheduler_ctx;

//
// Scheduler parameters
//

struct llama_scheduler_params {
    enum llama_scheduler_type   scheduler_type;    // Type of scheduler
    enum llama_beta_schedule    beta_schedule;     // Beta schedule type
    enum llama_prediction_type  prediction_type;   // What the model predicts

    int   num_train_timesteps;  // Training timesteps (usually 1000)
    float beta_start;           // Beta start value (usually 0.00085)
    float beta_end;             // Beta end value (usually 0.012)

    // DPM-Solver specific
    int   solver_order;         // Order of the solver (1, 2, or 3)
    bool  thresholding;         // Dynamic thresholding
    float dynamic_threshold;    // Threshold percentile (e.g., 0.995)

    // Sigma schedule (orthogonal to sampler)
    enum llama_sigma_schedule sigma_schedule;  // Sigma schedule type (default: native)

    // Timestep scheduling
    bool  trailing_timesteps;   // Use trailing timesteps (better for SDXL with DDIM)

    // Flow Matching specific
    float shift;                // Time shift parameter for flow matching (linear time_snr_shift)
    bool  bfl_schedule;         // Use BFL linspace(1,0,N+1) base schedule (vs discrete timesteps)
    bool  flow_exponential_shift; // Use exponential time shift sigma=exp(mu)/(exp(mu)+(1/x-1)^shift)
                                  // instead of the linear time_snr_shift (Krea-2-Turbo distilled path)
    float flow_shift_mu;        // mu for the exponential time shift (Krea-2-Turbo: 1.15)
    // Optional terminal sigma for flow matching. Zero retains the conventional
    // FlowMatchEuler terminal; Qwen-Image-2.1 specifies shift_terminal=.02.
    float flow_shift_terminal;

    // LCM specific
    float guidance_scale;       // Guidance scale for LCM
    int   original_steps;       // Original inference steps (for LCM)
};

//
// Default parameters
//

// Get default scheduler parameters
LLAMA_API struct llama_scheduler_params llama_scheduler_default_params(void);

//
// Scheduler lifecycle
//

// Create a new scheduler context
// Returns NULL on failure
LLAMA_API struct llama_scheduler_ctx * llama_scheduler_create(
    struct llama_scheduler_params params);

// Free the scheduler context
LLAMA_API void llama_scheduler_free(struct llama_scheduler_ctx * ctx);

//
// Scheduler configuration
//

// Set the time shift parameter for flow matching schedulers
// Must be called before set_timesteps to take effect
LLAMA_API void llama_scheduler_set_shift(
    struct llama_scheduler_ctx * ctx,
    float shift);

// Set mu for the exponential flow-matching time shift
// (sigma = exp(mu) / (exp(mu) + (1/x - 1)^shift)); only read when
// flow_exponential_shift is set. Must be called before set_timesteps to take
// effect. Krea-2 Base recomputes mu per request from the image geometry, so it
// cannot be baked in at scheduler creation the way Krea-2-Turbo's constant
// mu=1.15 is.
LLAMA_API void llama_scheduler_set_flow_shift_mu(
    struct llama_scheduler_ctx * ctx,
    float mu);

// Toggle the exponential flow time shift at runtime. Must be called before
// set_timesteps. Qwen-Image-2.1's config uses time_shift_type="exponential".
LLAMA_API void llama_scheduler_set_flow_exponential_shift(
    struct llama_scheduler_ctx * ctx,
    bool enable);

// Set the terminal sigma appended to a flow-matching schedule. Must be called
// before set_timesteps. Values <= 0 retain the conventional terminal zero.
LLAMA_API void llama_scheduler_set_flow_shift_terminal(
    struct llama_scheduler_ctx * ctx,
    float terminal);

// Set the number of inference timesteps (must be <= num_train_timesteps)
// This recomputes the timestep schedule and sigma values
LLAMA_API void llama_scheduler_set_timesteps(
    struct llama_scheduler_ctx * ctx,
    int num_inference_steps);

// Set a custom timestep schedule
// timesteps array must have n_timesteps elements
LLAMA_API void llama_scheduler_set_timesteps_custom(
    struct llama_scheduler_ctx * ctx,
    const int * timesteps,
    int n_timesteps);

// Set a custom sigma schedule (bypasses all schedule computation)
// sigmas array must have n_sigmas elements (typically num_steps + 1, with last = 0)
LLAMA_API void llama_scheduler_set_sigmas_custom(
    struct llama_scheduler_ctx * ctx,
    const float * sigmas,
    int n_sigmas);

// Get the current number of inference timesteps
LLAMA_API int llama_scheduler_get_num_inference_steps(
    const struct llama_scheduler_ctx * ctx);

// Get timestep at index i (0 = first timestep, typically highest noise)
LLAMA_API int llama_scheduler_get_timestep(
    const struct llama_scheduler_ctx * ctx,
    int i);

//
// Sigma/alpha values
//

// Get sigma values for the current timestep schedule
// Returns pointer to internal array, valid until next set_timesteps call
// Sets *n_sigmas to the number of sigma values (num_inference_steps + 1)
LLAMA_API const float * llama_scheduler_get_sigmas(
    const struct llama_scheduler_ctx * ctx,
    int * n_sigmas);

// Get alpha_cumprod values (cumulative product of 1 - beta)
// Returns pointer to internal array for all training timesteps
// Sets *n_alphas to num_train_timesteps
LLAMA_API const float * llama_scheduler_get_alphas_cumprod(
    const struct llama_scheduler_ctx * ctx,
    int * n_alphas);

// Get sigma value at a specific timestep
LLAMA_API float llama_scheduler_get_sigma_at_timestep(
    const struct llama_scheduler_ctx * ctx,
    int timestep);

//
// Noise operations
//

// Add noise to a sample (forward diffusion process)
// Used for img2img, inpainting, training
// sample: [C, H, W] latent tensor (modified in place)
// noise: [C, H, W] random noise tensor
// timestep: the timestep to add noise for
LLAMA_API void llama_scheduler_add_noise(
    struct llama_scheduler_ctx * ctx,
    struct ggml_tensor * sample,
    const struct ggml_tensor * noise,
    int timestep);

// Add noise at a specific sigma value (for flow matching img2img)
// Uses the exact sigma value rather than converting from timestep
// For non-flow-matching schedulers, falls back to add_noise with nearest timestep
LLAMA_API void llama_scheduler_add_noise_at_sigma(
    struct llama_scheduler_ctx * ctx,
    struct ggml_tensor * sample,
    const struct ggml_tensor * noise,
    float sigma);

// Find the step index whose sigma is closest to the target sigma
// Returns the step index (0-based) in the current schedule
// Useful for mapping img2img strength to the correct start step
LLAMA_API int llama_scheduler_find_step_for_sigma(
    const struct llama_scheduler_ctx * ctx,
    float target_sigma);

// The input scaling factor c_in this scheduler requires at `timestep`, WITHOUT
// touching any tensor.
//
// Split out of llama_scheduler_scale_model_input so a caller that must
// decide whether to allocate a scaled COPY of its sample -- rather than scale
// the sample in place -- can ask the question first. The video pipeline needs
// exactly that: the denoiser is fed c_in * x while the scheduler tail is fed
// the unscaled x, so the two cannot be the same buffer.
//
// Returns 1.0f for FLOW_MATCH and for nothing else. Every other scheme in this
// codebase -- including DDPM, DDIM, DPM-Solver(++) and LCM, which in diffusers
// are alpha-space samplers but here are written entirely in sigma-space -- is
// seeded at llama_scheduler_init_noise_sigma == sigmas[0] (~14.6) and gets
// c_in = 1/sqrt(sigma^2 + 1). The invariant is c_in(t0) * init_noise_sigma ~= 1:
// a latent seeded at sigma_max and scaled back by c_in is unit variance, which
// is what the denoiser was trained on. Flow-match satisfies it the other way,
// with both factors 1.
//
// Returns 1.0f when `timestep` is not on the current schedule -- there is no
// sigma to scale by, and a guess would be worse than a no-op.
LLAMA_API float llama_scheduler_get_input_scale(
    const struct llama_scheduler_ctx * ctx,
    int timestep);

// Scale model input for the given timestep
// Some schedulers require scaling the input before feeding to the model
// Returns the scaling factor applied
LLAMA_API float llama_scheduler_scale_model_input(
    struct llama_scheduler_ctx * ctx,
    struct ggml_tensor * sample,
    int timestep);

//
// Denoising step
//

// Perform one denoising step (reverse diffusion)
// model_output: predicted noise/v/sample from U-Net/DiT [C, H, W]
// timestep: current timestep
// sample: current noisy sample [C, H, W]
// prev_sample: output tensor for the denoised sample [C, H, W]
// eta: noise injection factor for DDIM/Euler-A (0 = deterministic)
// generator_seed: seed for stochastic sampling (0 = use time-based seed)
LLAMA_API void llama_scheduler_step(
    struct llama_scheduler_ctx * ctx,
    const struct ggml_tensor * model_output,
    int timestep,
    const struct ggml_tensor * sample,
    struct ggml_tensor * prev_sample,
    float eta,
    uint32_t generator_seed);

// Get the initial noise level (sigma_max) for the scheduler
LLAMA_API float llama_scheduler_init_noise_sigma(
    const struct llama_scheduler_ctx * ctx);

//
// Utility functions
//

// Convert sigma to timestep
LLAMA_API int llama_scheduler_sigma_to_timestep(
    const struct llama_scheduler_ctx * ctx,
    float sigma);

// Convert timestep to sigma
LLAMA_API float llama_scheduler_timestep_to_sigma(
    const struct llama_scheduler_ctx * ctx,
    int timestep);

// Get scheduler name as string
LLAMA_API const char * llama_scheduler_type_name(
    enum llama_scheduler_type type);

// Get beta schedule name as string
LLAMA_API const char * llama_beta_schedule_name(
    enum llama_beta_schedule schedule);

// Get prediction type name as string
LLAMA_API const char * llama_prediction_type_name(
    enum llama_prediction_type type);

// Get sigma schedule name as string
LLAMA_API const char * llama_sigma_schedule_name(
    enum llama_sigma_schedule sched);

#ifdef __cplusplus
}
#endif

#endif // LLAMA_SCHEDULER_H
