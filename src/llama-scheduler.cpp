// Llama Noise Scheduler Implementation
//
// Implements various noise schedulers for diffusion models:
// - DDPM (Denoising Diffusion Probabilistic Models)
// - DDIM (Denoising Diffusion Implicit Models)
// - DPM-Solver / DPM-Solver++ (Diffusion Probabilistic Model Solver)
// - Euler / Euler Ancestral
// - LCM (Latent Consistency Models)
// - Flow Matching (for FLUX models)
//
// References:
// - DDPM: https://arxiv.org/abs/2006.11239
// - DDIM: https://arxiv.org/abs/2010.02502
// - DPM-Solver: https://arxiv.org/abs/2206.00927
// - DPM-Solver++: https://arxiv.org/abs/2211.01095
// - LCM: https://arxiv.org/abs/2310.04378
// - Flow Matching: https://arxiv.org/abs/2210.02747

#include "llama-scheduler.h"
#include "ggml.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>
#include <random>

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267) // possible loss of data
#endif

//
// Constants
//

static constexpr float SCHEDULER_EPS = 1e-8f;

//
// Internal context structure
//

struct llama_scheduler_ctx {
    llama_scheduler_params params;

    // Precomputed schedule values (for all training timesteps)
    std::vector<float> betas;           // Beta values
    std::vector<float> alphas;          // Alpha = 1 - beta
    std::vector<float> alphas_cumprod;  // Cumulative product of alphas
    std::vector<float> sigmas_all;      // Sigma for all training timesteps

    // Inference schedule
    std::vector<int>   timesteps;       // Inference timestep schedule
    std::vector<float> sigmas;          // Sigma values for inference steps

    // DPM-Solver state
    std::vector<std::vector<float>> model_outputs; // Previous model outputs for multistep
    int lower_order_nums;

    // Random number generator
    std::mt19937 rng;
};

//
// Helper functions
//

static float compute_sigma_from_alpha_cumprod(float alpha_cumprod) {
    // sigma = sqrt((1 - alpha_bar) / alpha_bar)
    return sqrtf((1.0f - alpha_cumprod) / (alpha_cumprod + SCHEDULER_EPS));
}

static void compute_betas_linear(std::vector<float> & betas, float beta_start, float beta_end, int n) {
    betas.resize(n);
    for (int i = 0; i < n; i++) {
        betas[i] = beta_start + (beta_end - beta_start) * (float)i / (float)(n - 1);
    }
}

static void compute_betas_scaled_linear(std::vector<float> & betas, float beta_start, float beta_end, int n) {
    // Scaled linear: sqrt(beta) is linear, then squared
    // This is the default for Stable Diffusion
    betas.resize(n);
    float sqrt_start = sqrtf(beta_start);
    float sqrt_end = sqrtf(beta_end);
    for (int i = 0; i < n; i++) {
        float sqrt_beta = sqrt_start + (sqrt_end - sqrt_start) * (float)i / (float)(n - 1);
        betas[i] = sqrt_beta * sqrt_beta;
    }
}

static void compute_betas_squaredcos_cap_v2(std::vector<float> & betas, int n) {
    // Squared cosine schedule with cap (used in Improved DDPM, GLIDE)
    // alpha_bar(t) = cos^2((t/T + s) / (1 + s) * pi/2)
    // where s = 0.008 to prevent beta from being too small near t=0
    betas.resize(n);
    const float s = 0.008f;
    const float max_beta = 0.999f;

    auto alpha_bar = [n, s](int t) -> float {
        float f = ((float)t / (float)n + s) / (1.0f + s);
        float cos_val = cosf(f * 3.14159265359f / 2.0f);
        return cos_val * cos_val;
    };

    for (int i = 0; i < n; i++) {
        float alpha_bar_t = alpha_bar(i);
        float alpha_bar_t_prev = (i == 0) ? 1.0f : alpha_bar(i - 1);
        float beta = 1.0f - alpha_bar_t / alpha_bar_t_prev;
        betas[i] = std::min(beta, max_beta);
    }
}

static void compute_alphas_cumprod(
    const std::vector<float> & betas,
    std::vector<float> & alphas,
    std::vector<float> & alphas_cumprod
) {
    int n = (int)betas.size();
    alphas.resize(n);
    alphas_cumprod.resize(n);

    float cumprod = 1.0f;
    for (int i = 0; i < n; i++) {
        alphas[i] = 1.0f - betas[i];
        cumprod *= alphas[i];
        alphas_cumprod[i] = cumprod;
    }
}

static void compute_sigmas_all(
    const std::vector<float> & alphas_cumprod,
    std::vector<float> & sigmas_all
) {
    int n = (int)alphas_cumprod.size();
    sigmas_all.resize(n);
    for (int i = 0; i < n; i++) {
        sigmas_all[i] = compute_sigma_from_alpha_cumprod(alphas_cumprod[i]);
    }
}

// Linear interpolation
static float lerp(float a, float b, float t) {
    return a + t * (b - a);
}

// Get sigma at a potentially non-integer timestep (interpolated)
static float get_sigma_interpolated(
    const std::vector<float> & sigmas_all,
    float t
) {
    if (t <= 0) return sigmas_all[0];
    if (t >= (float)(sigmas_all.size() - 1)) return sigmas_all.back();

    int t_low = (int)floorf(t);
    int t_high = t_low + 1;
    float frac = t - (float)t_low;

    return lerp(sigmas_all[t_low], sigmas_all[t_high], frac);
}

//
// Timestep scheduling
//

static void compute_timesteps_linspace(
    std::vector<int> & timesteps,
    int num_train_timesteps,
    int num_inference_steps
) {
    // Linearly spaced timesteps from num_train_timesteps-1 to 0
    timesteps.resize(num_inference_steps);

    for (int i = 0; i < num_inference_steps; i++) {
        float t = (float)(num_train_timesteps - 1) * (1.0f - (float)i / (float)(num_inference_steps - 1));
        timesteps[i] = (int)roundf(t);
    }
}

static void compute_timesteps_trailing(
    std::vector<int> & timesteps,
    int num_train_timesteps,
    int num_inference_steps
) {
    // Trailing timesteps (used by some schedulers like LCM)
    // t = T * (1 - i / N) for i in [0, N-1]
    timesteps.resize(num_inference_steps);

    int step_ratio = num_train_timesteps / num_inference_steps;
    for (int i = 0; i < num_inference_steps; i++) {
        timesteps[i] = num_train_timesteps - 1 - i * step_ratio;
        timesteps[i] = std::max(0, timesteps[i]);
    }
}

static void compute_sigmas_from_timesteps(
    std::vector<float> & sigmas,
    const std::vector<int> & timesteps,
    const std::vector<float> & sigmas_all
) {
    int n = (int)timesteps.size();
    sigmas.resize(n + 1);  // +1 for sigma=0 at the end

    for (int i = 0; i < n; i++) {
        int t = timesteps[i];
        t = std::max(0, std::min(t, (int)sigmas_all.size() - 1));
        sigmas[i] = sigmas_all[t];
    }
    sigmas[n] = 0.0f;  // Final sigma is 0 (fully denoised)
}

//
// Sigma schedule functions (orthogonal to sampler choice)
//

// Karras et al. schedule: sigma_i = (sigma_max^(1/rho) + i/(n-1) * (sigma_min^(1/rho) - sigma_max^(1/rho)))^rho
// Reference: https://arxiv.org/abs/2206.00364 (Eq. 5)
static void compute_sigmas_karras(
    std::vector<float> & sigmas,
    int n,
    float sigma_min,
    float sigma_max,
    float rho = 7.0f
) {
    sigmas.resize(n + 1);
    float inv_rho = 1.0f / rho;
    float smin_inv_rho = powf(sigma_min, inv_rho);
    float smax_inv_rho = powf(sigma_max, inv_rho);

    for (int i = 0; i < n; i++) {
        float t = (n > 1) ? (float)i / (float)(n - 1) : 0.0f;
        float val = smax_inv_rho + t * (smin_inv_rho - smax_inv_rho);
        sigmas[i] = powf(val, rho);
    }
    sigmas[n] = 0.0f;
}

// Exponential schedule: geometric spacing between sigma_min and sigma_max
static void compute_sigmas_exponential(
    std::vector<float> & sigmas,
    int n,
    float sigma_min,
    float sigma_max
) {
    sigmas.resize(n + 1);
    float log_min = logf(sigma_min);
    float log_max = logf(sigma_max);

    for (int i = 0; i < n; i++) {
        float t = (n > 1) ? (float)i / (float)(n - 1) : 0.0f;
        sigmas[i] = expf(log_max + t * (log_min - log_max));
    }
    sigmas[n] = 0.0f;
}

// SGM Uniform: uniform spacing in log-sigma space (matching SGM paper)
static void compute_sigmas_sgm_uniform(
    std::vector<float> & sigmas,
    int n,
    float sigma_min,
    float sigma_max
) {
    // Same as exponential for this parameterization
    compute_sigmas_exponential(sigmas, n, sigma_min, sigma_max);
}

// Simple: linear spacing in sigma space
static void compute_sigmas_simple(
    std::vector<float> & sigmas,
    int n,
    float sigma_min,
    float sigma_max
) {
    sigmas.resize(n + 1);
    for (int i = 0; i < n; i++) {
        float t = (n > 1) ? (float)i / (float)(n - 1) : 0.0f;
        sigmas[i] = sigma_max + t * (sigma_min - sigma_max);
    }
    sigmas[n] = 0.0f;
}

// Smoothstep: sigma = sigma_min + (sigma_max - sigma_min) * smoothstep(1 - t)
// where smoothstep(x) = 3x^2 - 2x^3
static void compute_sigmas_smoothstep(
    std::vector<float> & sigmas,
    int n,
    float sigma_min,
    float sigma_max
) {
    sigmas.resize(n + 1);
    for (int i = 0; i < n; i++) {
        float t = (n > 1) ? (float)i / (float)(n - 1) : 0.0f;
        float x = 1.0f - t;  // reverse: start high, end low
        float ss = 3.0f * x * x - 2.0f * x * x * x;
        sigmas[i] = sigma_min + (sigma_max - sigma_min) * ss;
    }
    sigmas[n] = 0.0f;
}

// Bong tangent: tan-based nonlinear schedule with concentration at ends
static void compute_sigmas_bong_tangent(
    std::vector<float> & sigmas,
    int n,
    float sigma_min,
    float sigma_max
) {
    sigmas.resize(n + 1);
    float log_min = logf(sigma_min);
    float log_max = logf(sigma_max);

    for (int i = 0; i < n; i++) {
        float t = (n > 1) ? (float)i / (float)(n - 1) : 0.0f;
        // Map t through atan for nonlinear spacing
        // atan(pi*(t-0.5)) / pi + 0.5 gives S-curve from 0 to 1
        float mapped = atanf((float)M_PI * (t - 0.5f)) / (float)M_PI + 0.5f;
        sigmas[i] = expf(log_max + mapped * (log_min - log_max));
    }
    sigmas[n] = 0.0f;
}

// Apply a sigma schedule override to existing sigmas
static void apply_sigma_schedule(
    std::vector<float> & sigmas,
    int n,
    llama_sigma_schedule schedule,
    const std::vector<float> & sigmas_all
) {
    if (schedule == LLAMA_SIGMA_DEFAULT || sigmas_all.empty()) {
        return;  // Keep native schedule
    }

    // Get sigma bounds from the training schedule
    float sigma_max = sigmas_all.back();   // Highest noise level
    float sigma_min = sigmas_all.front();  // Lowest noise level

    // Ensure valid bounds
    if (sigma_min <= 0.0f) sigma_min = 0.002f;
    if (sigma_max <= sigma_min) sigma_max = sigma_min + 1.0f;

    switch (schedule) {
        case LLAMA_SIGMA_KARRAS:
            compute_sigmas_karras(sigmas, n, sigma_min, sigma_max);
            break;
        case LLAMA_SIGMA_EXPONENTIAL:
            compute_sigmas_exponential(sigmas, n, sigma_min, sigma_max);
            break;
        case LLAMA_SIGMA_SGM_UNIFORM:
            compute_sigmas_sgm_uniform(sigmas, n, sigma_min, sigma_max);
            break;
        case LLAMA_SIGMA_SIMPLE:
            compute_sigmas_simple(sigmas, n, sigma_min, sigma_max);
            break;
        case LLAMA_SIGMA_SMOOTHSTEP:
            compute_sigmas_smoothstep(sigmas, n, sigma_min, sigma_max);
            break;
        case LLAMA_SIGMA_BONG_TAN:
            compute_sigmas_bong_tangent(sigmas, n, sigma_min, sigma_max);
            break;
        case LLAMA_SIGMA_DEFAULT:
            break;  // Already handled above
    }
}

//
// Tensor operations
//

static void tensor_add_scaled(
    struct ggml_tensor * dst,
    const struct ggml_tensor * src,
    float scale
) {
    assert(dst->type == GGML_TYPE_F32);
    assert(src->type == GGML_TYPE_F32);
    assert(ggml_nelements(dst) == ggml_nelements(src));

    float * dst_data = (float *)dst->data;
    const float * src_data = (const float *)src->data;
    int n = (int)ggml_nelements(dst);

    for (int i = 0; i < n; i++) {
        dst_data[i] += src_data[i] * scale;
    }
}

static void tensor_scale(struct ggml_tensor * tensor, float scale) {
    assert(tensor->type == GGML_TYPE_F32);
    float * data = (float *)tensor->data;
    int n = (int)ggml_nelements(tensor);

    for (int i = 0; i < n; i++) {
        data[i] *= scale;
    }
}

static void tensor_copy(struct ggml_tensor * dst, const struct ggml_tensor * src) {
    assert(dst->type == GGML_TYPE_F32);
    assert(src->type == GGML_TYPE_F32);
    assert(ggml_nelements(dst) == ggml_nelements(src));

    memcpy(dst->data, src->data, ggml_nbytes(dst));
}

static void tensor_fill(struct ggml_tensor * tensor, float value) {
    assert(tensor->type == GGML_TYPE_F32);
    float * data = (float *)tensor->data;
    int n = (int)ggml_nelements(tensor);

    for (int i = 0; i < n; i++) {
        data[i] = value;
    }
}

static void tensor_linear_combination(
    struct ggml_tensor * dst,
    const struct ggml_tensor * a, float scale_a,
    const struct ggml_tensor * b, float scale_b
) {
    assert(dst->type == GGML_TYPE_F32);
    assert(a->type == GGML_TYPE_F32);
    assert(b->type == GGML_TYPE_F32);
    assert(ggml_nelements(dst) == ggml_nelements(a));
    assert(ggml_nelements(dst) == ggml_nelements(b));

    float * dst_data = (float *)dst->data;
    const float * a_data = (const float *)a->data;
    const float * b_data = (const float *)b->data;
    int n = (int)ggml_nelements(dst);

    for (int i = 0; i < n; i++) {
        dst_data[i] = a_data[i] * scale_a + b_data[i] * scale_b;
    }
}

static void tensor_add_noise(
    struct ggml_tensor * tensor,
    float sigma,
    std::mt19937 & rng
) {
    assert(tensor->type == GGML_TYPE_F32);
    float * data = (float *)tensor->data;
    int n = (int)ggml_nelements(tensor);

    std::normal_distribution<float> dist(0.0f, sigma);
    for (int i = 0; i < n; i++) {
        data[i] += dist(rng);
    }
}

//
// Prediction type conversion
//

// Convert model output based on prediction type
// Convert model output to predicted x0 (denoised sample) in sigma-space.
// Sigma-space: x_t = x_0 + sigma * noise, so:
//   epsilon prediction: x_0 = sample - sigma * noise_pred
//   v-prediction: x_0 = sample/(sigma^2+1) - model*sigma/sqrt(sigma^2+1)
//   sample prediction: x_0 = model
static void convert_model_output(
    std::vector<float> & pred_original_sample,
    const struct ggml_tensor * model_output,
    const struct ggml_tensor * sample,
    float sigma,
    llama_prediction_type prediction_type
) {
    int n = (int)ggml_nelements(sample);
    pred_original_sample.resize(n);

    const float * model_data = (const float *)model_output->data;
    const float * sample_data = (const float *)sample->data;

    switch (prediction_type) {
        case LLAMA_PREDICTION_EPSILON:
            // sigma-space: x_0 = sample - sigma * noise_pred
            for (int i = 0; i < n; i++) {
                pred_original_sample[i] = sample_data[i] - sigma * model_data[i];
            }
            break;

        case LLAMA_PREDICTION_V: {
            // sigma-space v-prediction (matches diffusers EulerDiscreteScheduler):
            // x_0 = sample / (sigma^2 + 1) - model * sigma / sqrt(sigma^2 + 1)
            float sigma_sq_p1 = sigma * sigma + 1.0f;
            float sigma_over_sqrt = sigma / sqrtf(sigma_sq_p1);
            for (int i = 0; i < n; i++) {
                pred_original_sample[i] = sample_data[i] / sigma_sq_p1 -
                                         model_data[i] * sigma_over_sqrt;
            }
            break;
        }

        case LLAMA_PREDICTION_SAMPLE:
            // Direct prediction
            for (int i = 0; i < n; i++) {
                pred_original_sample[i] = model_data[i];
            }
            break;
    }
}

// Get epsilon (noise direction) from model output in sigma-space.
// In sigma-space: eps = (sample - pred_x0) / sigma
static void get_epsilon(
    std::vector<float> & epsilon,
    const struct ggml_tensor * model_output,
    const struct ggml_tensor * sample,
    float sigma,
    llama_prediction_type prediction_type
) {
    int n = (int)ggml_nelements(sample);
    epsilon.resize(n);

    const float * model_data = (const float *)model_output->data;
    const float * sample_data = (const float *)sample->data;

    switch (prediction_type) {
        case LLAMA_PREDICTION_EPSILON:
            // Direct epsilon prediction
            for (int i = 0; i < n; i++) {
                epsilon[i] = model_data[i];
            }
            break;

        case LLAMA_PREDICTION_V: {
            // Compute eps from v-prediction: eps = (sample - pred_x0) / sigma
            float sigma_sq_p1 = sigma * sigma + 1.0f;
            float sigma_over_sqrt = sigma / sqrtf(sigma_sq_p1);
            for (int i = 0; i < n; i++) {
                float pred_x0 = sample_data[i] / sigma_sq_p1 - model_data[i] * sigma_over_sqrt;
                epsilon[i] = (sample_data[i] - pred_x0) / (sigma + SCHEDULER_EPS);
            }
            break;
        }

        case LLAMA_PREDICTION_SAMPLE:
            // eps = (sample - model) / sigma
            for (int i = 0; i < n; i++) {
                epsilon[i] = (sample_data[i] - model_data[i]) / (sigma + SCHEDULER_EPS);
            }
            break;
    }
}

//
// Helper: find the index of a timestep in the schedule
//

static int find_step_index(const llama_scheduler_ctx * ctx, int timestep) {
    for (int i = 0; i < (int)ctx->timesteps.size(); i++) {
        if (ctx->timesteps[i] == timestep) {
            return i;
        }
    }
    return 0;  // fallback to first step
}

//
// DDPM step
//

static void ddpm_step(
    llama_scheduler_ctx * ctx,
    const struct ggml_tensor * model_output,
    int timestep,
    const struct ggml_tensor * sample,
    struct ggml_tensor * prev_sample
) {
    // DDPM in sigma-space is equivalent to Euler-Ancestral with full noise (eta=1)
    int step_idx = find_step_index(ctx, timestep);

    float sigma = ctx->sigmas[step_idx];
    float sigma_next = ctx->sigmas[step_idx + 1];

    // Get predicted x0 in sigma-space
    std::vector<float> pred_x0;
    convert_model_output(pred_x0, model_output, sample, sigma,
                        ctx->params.prediction_type);

    const float * sample_data = (const float *)sample->data;
    float * prev_data = (float *)prev_sample->data;
    int n = (int)ggml_nelements(sample);

    // Final step: return denoised
    if (sigma_next < SCHEDULER_EPS) {
        for (int i = 0; i < n; i++) {
            prev_data[i] = pred_x0[i];
        }
        return;
    }

    // Ancestral noise schedule (full noise, eta=1)
    float sigma_up = sqrtf(sigma_next * sigma_next *
        (sigma * sigma - sigma_next * sigma_next) /
        (sigma * sigma + SCHEDULER_EPS));
    float sigma_down = sqrtf(sigma_next * sigma_next - sigma_up * sigma_up);

    // Step with derivative = (sample - pred_x0) / sigma
    float dt = sigma_down - sigma;
    for (int i = 0; i < n; i++) {
        float derivative = (sample_data[i] - pred_x0[i]) / (sigma + SCHEDULER_EPS);
        prev_data[i] = sample_data[i] + dt * derivative;
    }

    // Add stochastic noise
    if (sigma_up > SCHEDULER_EPS) {
        tensor_add_noise(prev_sample, sigma_up, ctx->rng);
    }
}

//
// DDIM step
//

static void ddim_step(
    llama_scheduler_ctx * ctx,
    const struct ggml_tensor * model_output,
    int timestep,
    const struct ggml_tensor * sample,
    struct ggml_tensor * prev_sample,
    float eta
) {
    // DDIM in sigma-space: eta=0 is Euler, eta>0 is Euler-Ancestral
    int step_idx = find_step_index(ctx, timestep);

    float sigma = ctx->sigmas[step_idx];
    float sigma_next = ctx->sigmas[step_idx + 1];

    // Get predicted x0 in sigma-space
    std::vector<float> pred_x0;
    convert_model_output(pred_x0, model_output, sample, sigma,
                        ctx->params.prediction_type);

    const float * sample_data = (const float *)sample->data;
    float * prev_data = (float *)prev_sample->data;
    int n = (int)ggml_nelements(sample);

    if (eta > 0.0f && sigma_next > SCHEDULER_EPS) {
        // DDIM with noise (equivalent to Euler-Ancestral)
        float sigma_up = std::min(sigma_next,
            eta * sqrtf(sigma_next * sigma_next *
                (sigma * sigma - sigma_next * sigma_next) /
                (sigma * sigma + SCHEDULER_EPS)));
        float sigma_down = sqrtf(sigma_next * sigma_next - sigma_up * sigma_up);

        float dt = sigma_down - sigma;
        for (int i = 0; i < n; i++) {
            float derivative = (sample_data[i] - pred_x0[i]) / (sigma + SCHEDULER_EPS);
            prev_data[i] = sample_data[i] + dt * derivative;
        }

        if (sigma_up > SCHEDULER_EPS) {
            tensor_add_noise(prev_sample, sigma_up, ctx->rng);
        }
    } else {
        // DDIM deterministic (equivalent to Euler)
        float dt = sigma_next - sigma;
        for (int i = 0; i < n; i++) {
            float derivative = (sample_data[i] - pred_x0[i]) / (sigma + SCHEDULER_EPS);
            prev_data[i] = sample_data[i] + dt * derivative;
        }
    }
}

//
// Euler step
//

static void euler_step(
    llama_scheduler_ctx * ctx,
    const struct ggml_tensor * model_output,
    int timestep,
    const struct ggml_tensor * sample,
    struct ggml_tensor * prev_sample
) {
    int step_idx = find_step_index(ctx, timestep);

    float sigma = ctx->sigmas[step_idx];
    float sigma_next = ctx->sigmas[step_idx + 1];

    if (getenv("LLAMA_DEBUG_DIFFUSION")) {
        fprintf(stderr, "euler_step: step_idx=%d timestep=%d sigma=%.4f sigma_next=%.4f dt=%.4f\n",
            step_idx, timestep, sigma, sigma_next, sigma_next - sigma);
    }

    const float * model_data = (const float *)model_output->data;
    const float * sample_data = (const float *)sample->data;
    float * prev_data = (float *)prev_sample->data;
    int n = (int)ggml_nelements(sample);

    // Compute predicted x0 in sigma-space (matching diffusers EulerDiscreteScheduler)
    // Sigma-space: x_t = x_0 + sigma * noise
    float dt = sigma_next - sigma;

    switch (ctx->params.prediction_type) {
        case LLAMA_PREDICTION_EPSILON: {
            // pred_x0 = sample - sigma * noise_pred
            // derivative = (sample - pred_x0) / sigma = noise_pred
            for (int i = 0; i < n; i++) {
                prev_data[i] = sample_data[i] + dt * model_data[i];
            }
            break;
        }
        case LLAMA_PREDICTION_V: {
            // v_prediction in sigma-space:
            // pred_x0 = sigma / sqrt(sigma^2+1) * model + sample / sqrt(sigma^2+1)... no
            // Actually: pred_x0 = sample * 1/(sigma^2+1) - model * sigma/sqrt(sigma^2+1)...
            // Diffusers v-prediction: pred_x0 = model * (-sigma/(sigma^2+1)^0.5) + sample / (sigma^2+1)
            float sigma_sq_p1 = sigma * sigma + 1.0f;
            float inv_sq = 1.0f / sqrtf(sigma_sq_p1);
            for (int i = 0; i < n; i++) {
                float pred_x0 = model_data[i] * (-sigma * inv_sq) + sample_data[i] / sigma_sq_p1;
                float derivative = (sample_data[i] - pred_x0) / (sigma + SCHEDULER_EPS);
                prev_data[i] = sample_data[i] + dt * derivative;
            }
            break;
        }
        case LLAMA_PREDICTION_SAMPLE: {
            // Direct x0 prediction
            for (int i = 0; i < n; i++) {
                float derivative = (sample_data[i] - model_data[i]) / (sigma + SCHEDULER_EPS);
                prev_data[i] = sample_data[i] + dt * derivative;
            }
            break;
        }
    }
}

//
// Euler Ancestral step
//

static void euler_ancestral_step(
    llama_scheduler_ctx * ctx,
    const struct ggml_tensor * model_output,
    int timestep,
    const struct ggml_tensor * sample,
    struct ggml_tensor * prev_sample,
    float eta
) {
    int step_idx = find_step_index(ctx, timestep);

    float sigma = ctx->sigmas[step_idx];
    float sigma_next = ctx->sigmas[step_idx + 1];

    // Get predicted x0 in sigma-space
    std::vector<float> pred_x0;
    convert_model_output(pred_x0, model_output, sample, sigma,
                        ctx->params.prediction_type);

    const float * sample_data = (const float *)sample->data;
    float * prev_data = (float *)prev_sample->data;
    int n = (int)ggml_nelements(sample);

    // Compute sigma_up and sigma_down for ancestral sampling
    float sigma_up = std::min(sigma_next,
        sqrtf(sigma_next * sigma_next * (sigma * sigma - sigma_next * sigma_next) /
              (sigma * sigma + SCHEDULER_EPS)));
    sigma_up *= eta;
    float sigma_down = sqrtf(sigma_next * sigma_next - sigma_up * sigma_up);

    // Euler step with sigma_down
    float dt = sigma_down - sigma;
    for (int i = 0; i < n; i++) {
        float derivative = (sample_data[i] - pred_x0[i]) / (sigma + SCHEDULER_EPS);
        prev_data[i] = sample_data[i] + dt * derivative;
    }

    // Add noise
    if (sigma_up > 0) {
        tensor_add_noise(prev_sample, sigma_up, ctx->rng);
    }
}

//
// DPM-Solver step
//

static void dpm_solver_step(
    llama_scheduler_ctx * ctx,
    const struct ggml_tensor * model_output,
    int timestep,
    const struct ggml_tensor * sample,
    struct ggml_tensor * prev_sample
) {
    // DPM-Solver in sigma-space (epsilon form)
    // Uses log-sigma space: lambda = -log(sigma), h = lambda_next - lambda
    int step_idx = find_step_index(ctx, timestep);

    float sigma = ctx->sigmas[step_idx];
    float sigma_next = ctx->sigmas[step_idx + 1];

    // Get epsilon in sigma-space
    std::vector<float> epsilon;
    get_epsilon(epsilon, model_output, sample, sigma, ctx->params.prediction_type);

    const float * sample_data = (const float *)sample->data;
    float * prev_data = (float *)prev_sample->data;
    int n = (int)ggml_nelements(sample);

    // Store for multistep
    ctx->model_outputs.push_back(epsilon);
    if ((int)ctx->model_outputs.size() > ctx->params.solver_order) {
        ctx->model_outputs.erase(ctx->model_outputs.begin());
    }

    int order = std::min(ctx->params.solver_order,
                        std::min((int)ctx->model_outputs.size(), step_idx + 1));

    // In sigma-space, derivative = eps, step is x + dt * eps
    float dt = sigma_next - sigma;

    if (order == 1) {
        // First order (Euler)
        for (int i = 0; i < n; i++) {
            prev_data[i] = sample_data[i] + dt * epsilon[i];
        }
    } else if (order == 2) {
        // Second order (Adams-Bashforth 2)
        const std::vector<float> & eps_cur = ctx->model_outputs.back();
        const std::vector<float> & eps_prev = ctx->model_outputs[ctx->model_outputs.size() - 2];

        for (int i = 0; i < n; i++) {
            prev_data[i] = sample_data[i] + dt * (1.5f * eps_cur[i] - 0.5f * eps_prev[i]);
        }
    } else {
        // Third order (fallback to first order)
        const std::vector<float> & eps_cur = ctx->model_outputs.back();
        for (int i = 0; i < n; i++) {
            prev_data[i] = sample_data[i] + dt * eps_cur[i];
        }
    }
}

//
// DPM-Solver++ step
//

static void dpm_solver_pp_step(
    llama_scheduler_ctx * ctx,
    const struct ggml_tensor * model_output,
    int timestep,
    const struct ggml_tensor * sample,
    struct ggml_tensor * prev_sample
) {
    // DPM-Solver++ in sigma-space (data prediction form)
    // Using k-diffusion convention: lambda = -log(sigma)
    // First order: x_next = (sigma_next/sigma)*x + (1 - sigma_next/sigma)*denoised
    int step_idx = find_step_index(ctx, timestep);

    float sigma = ctx->sigmas[step_idx];
    float sigma_next = ctx->sigmas[step_idx + 1];

    // Get predicted x0 in sigma-space
    std::vector<float> pred_x0;
    convert_model_output(pred_x0, model_output, sample, sigma,
                        ctx->params.prediction_type);

    // Store for multistep
    ctx->model_outputs.push_back(pred_x0);
    if ((int)ctx->model_outputs.size() > ctx->params.solver_order) {
        ctx->model_outputs.erase(ctx->model_outputs.begin());
    }

    const float * sample_data = (const float *)sample->data;
    float * prev_data = (float *)prev_sample->data;
    int n = (int)ggml_nelements(sample);

    int order = std::min(ctx->params.solver_order,
                        std::min((int)ctx->model_outputs.size(), step_idx + 1));

    // k-diffusion DPM-Solver++ (sigma-space, no alpha)
    float h = -logf(sigma_next + SCHEDULER_EPS) + logf(sigma + SCHEDULER_EPS);
    float exp_neg_h = sigma_next / (sigma + SCHEDULER_EPS);  // exp(-h) = sigma_next/sigma

    // Fall back to first-order when sigma_next ≈ 0 (last step), matching k-diffusion
    if (sigma_next < SCHEDULER_EPS) {
        order = 1;
    }

    if (order == 1) {
        // First order: x_next = exp(-h)*x + (1-exp(-h))*denoised
        for (int i = 0; i < n; i++) {
            prev_data[i] = exp_neg_h * sample_data[i] +
                          (1.0f - exp_neg_h) * pred_x0[i];
        }
    } else if (order == 2) {
        // Second order (k-diffusion DPM-Solver++2M formula)
        // r = h_prev / h (ratio of previous to current log-sigma step size)
        // denoised_d = (1 + 1/(2r)) * denoised - (1/(2r)) * old_denoised
        // x_next = exp(-h) * x + (1 - exp(-h)) * denoised_d
        const std::vector<float> & x0_cur = ctx->model_outputs.back();
        const std::vector<float> & x0_prev = (ctx->model_outputs.size() > 1) ?
            ctx->model_outputs[ctx->model_outputs.size() - 2] : x0_cur;

        float sigma_prev_step = ctx->sigmas[step_idx - 1];
        float h_prev = -logf(sigma + SCHEDULER_EPS) + logf(sigma_prev_step + SCHEDULER_EPS);
        float r = h_prev / (h + SCHEDULER_EPS);

        for (int i = 0; i < n; i++) {
            float denoised_d = (1.0f + 1.0f / (2.0f * r)) * x0_cur[i]
                             - (1.0f / (2.0f * r)) * x0_prev[i];
            prev_data[i] = exp_neg_h * sample_data[i] +
                          (1.0f - exp_neg_h) * denoised_d;
        }
    } else {
        // Higher order - fallback to first
        for (int i = 0; i < n; i++) {
            prev_data[i] = exp_neg_h * sample_data[i] +
                          (1.0f - exp_neg_h) * pred_x0[i];
        }
    }
}

//
// LCM step
//

static void lcm_step(
    llama_scheduler_ctx * ctx,
    const struct ggml_tensor * model_output,
    int timestep,
    const struct ggml_tensor * sample,
    struct ggml_tensor * prev_sample
) {
    // LCM in sigma-space: x_{t-1} = pred_x0 + sigma_next * eps
    // (equivalent to DDIM-like step in sigma-space)
    int step_idx = find_step_index(ctx, timestep);

    float sigma = ctx->sigmas[step_idx];
    float sigma_next = ctx->sigmas[step_idx + 1];

    // Get predicted x0 in sigma-space
    std::vector<float> pred_x0;
    convert_model_output(pred_x0, model_output, sample, sigma,
                        ctx->params.prediction_type);

    // Get epsilon in sigma-space
    std::vector<float> epsilon;
    get_epsilon(epsilon, model_output, sample, sigma, ctx->params.prediction_type);

    float * prev_data = (float *)prev_sample->data;
    int n = (int)ggml_nelements(sample);

    // LCM step: x_{t-1} = pred_x0 + sigma_next * eps (sigma-space)
    for (int i = 0; i < n; i++) {
        prev_data[i] = pred_x0[i] + sigma_next * epsilon[i];
    }
}

//
// Heun step (2nd order predictor-corrector)
//

static void heun_step(
    llama_scheduler_ctx * ctx,
    const struct ggml_tensor * model_output,
    int timestep,
    const struct ggml_tensor * sample,
    struct ggml_tensor * prev_sample
) {
    // Heun's method is a 2nd order predictor-corrector method
    // It uses the Euler method as a predictor, then corrects with the average
    // of the derivatives at the current and predicted points
    //
    // For diffusion with sigma schedule:
    // 1. Predictor (Euler): x_pred = x + (sigma_next - sigma) * d
    //    where d = (x - x0_pred) / sigma
    // 2. Corrector: x_next = x + (sigma_next - sigma) / 2 * (d + d_pred)
    //    where d_pred = (x_pred - x0_pred_at_x_pred) / sigma_next

    int step_idx = find_step_index(ctx, timestep);

    float sigma = ctx->sigmas[step_idx];
    float sigma_next = ctx->sigmas[step_idx + 1];

    // Get predicted x0 in sigma-space
    std::vector<float> pred_x0;
    convert_model_output(pred_x0, model_output, sample, sigma,
                        ctx->params.prediction_type);

    const float * sample_data = (const float *)sample->data;
    float * prev_data = (float *)prev_sample->data;
    int n = (int)ggml_nelements(sample);

    // If this is the last step (sigma_next = 0), use simple Euler
    if (sigma_next < SCHEDULER_EPS) {
        // Just return the denoised prediction
        for (int i = 0; i < n; i++) {
            prev_data[i] = pred_x0[i];
        }
        return;
    }

    // Compute derivative d = (x - x0) / sigma
    std::vector<float> derivative(n);
    for (int i = 0; i < n; i++) {
        derivative[i] = (sample_data[i] - pred_x0[i]) / (sigma + SCHEDULER_EPS);
    }

    float dt = sigma_next - sigma;

    // Predictor step (Euler): x_pred = x + dt * d
    std::vector<float> x_pred(n);
    for (int i = 0; i < n; i++) {
        x_pred[i] = sample_data[i] + dt * derivative[i];
    }

    // For the corrector, we would need another model evaluation at x_pred
    // Since we only have one model output, we use a simplified Heun approach
    // that extrapolates the derivative based on the sigma change
    //
    // The corrector uses: d_pred = (x_pred - x0) / sigma_next
    // This approximates what the derivative would be at the predicted point
    std::vector<float> derivative_pred(n);
    for (int i = 0; i < n; i++) {
        derivative_pred[i] = (x_pred[i] - pred_x0[i]) / (sigma_next + SCHEDULER_EPS);
    }

    // Corrector: x_next = x + dt/2 * (d + d_pred)
    for (int i = 0; i < n; i++) {
        prev_data[i] = sample_data[i] + dt * 0.5f * (derivative[i] + derivative_pred[i]);
    }
}

//
// DPM2 step (2nd order DPM-Solver)
//

static void dpm2_step(
    llama_scheduler_ctx * ctx,
    const struct ggml_tensor * model_output,
    int timestep,
    const struct ggml_tensor * sample,
    struct ggml_tensor * prev_sample
) {
    // DPM2 is a 2nd order variant of DPM-Solver
    // It uses a midpoint method in the log-sigma space
    //
    // For the sigma schedule:
    // 1. Compute midpoint sigma: sigma_mid = sqrt(sigma * sigma_next)
    // 2. First half-step to midpoint: x_mid = x + (sigma_mid - sigma) * d
    // 3. Second half-step with extrapolated derivative

    int step_idx = find_step_index(ctx, timestep);

    float sigma = ctx->sigmas[step_idx];
    float sigma_next = ctx->sigmas[step_idx + 1];

    // Get predicted x0 in sigma-space
    std::vector<float> pred_x0;
    convert_model_output(pred_x0, model_output, sample, sigma,
                        ctx->params.prediction_type);

    const float * sample_data = (const float *)sample->data;
    float * prev_data = (float *)prev_sample->data;
    int n = (int)ggml_nelements(sample);

    // If this is the last step, return denoised
    if (sigma_next < SCHEDULER_EPS) {
        for (int i = 0; i < n; i++) {
            prev_data[i] = pred_x0[i];
        }
        return;
    }

    // Compute derivative d = (x - x0) / sigma
    std::vector<float> derivative(n);
    for (int i = 0; i < n; i++) {
        derivative[i] = (sample_data[i] - pred_x0[i]) / (sigma + SCHEDULER_EPS);
    }

    // Compute midpoint sigma (geometric mean in sigma space)
    float sigma_mid = sqrtf(sigma * sigma_next);

    // First half-step to midpoint
    float dt_1 = sigma_mid - sigma;
    std::vector<float> x_mid(n);
    for (int i = 0; i < n; i++) {
        x_mid[i] = sample_data[i] + dt_1 * derivative[i];
    }

    // Compute derivative at midpoint (approximation using same x0)
    // In practice, this would require another model evaluation
    // We approximate by using the structure: d_mid = (x_mid - x0) / sigma_mid
    std::vector<float> derivative_mid(n);
    for (int i = 0; i < n; i++) {
        derivative_mid[i] = (x_mid[i] - pred_x0[i]) / (sigma_mid + SCHEDULER_EPS);
    }

    // Full step using midpoint derivative
    float dt_full = sigma_next - sigma;
    for (int i = 0; i < n; i++) {
        prev_data[i] = sample_data[i] + dt_full * derivative_mid[i];
    }
}

//
// DPM++2M v2 step (improved multistep with exponential integrator)
//

static void dpm_pp_2m_v2_step(
    llama_scheduler_ctx * ctx,
    const struct ggml_tensor * model_output,
    int timestep,
    const struct ggml_tensor * sample,
    struct ggml_tensor * prev_sample
) {
    int step_idx = find_step_index(ctx, timestep);

    float sigma = ctx->sigmas[step_idx];
    float sigma_next = ctx->sigmas[step_idx + 1];

    // Get predicted x0 in sigma-space
    std::vector<float> pred_x0;
    convert_model_output(pred_x0, model_output, sample, sigma,
                        ctx->params.prediction_type);

    // Store x0 prediction for multistep
    ctx->model_outputs.push_back(pred_x0);
    if ((int)ctx->model_outputs.size() > 2) {
        ctx->model_outputs.erase(ctx->model_outputs.begin());
    }

    const float * sample_data = (const float *)sample->data;
    float * prev_data = (float *)prev_sample->data;
    int n = (int)ggml_nelements(sample);

    // Convert to log-sigma space
    float t_cur = -logf(sigma + SCHEDULER_EPS);
    float t_next = (sigma_next > SCHEDULER_EPS) ? -logf(sigma_next) : t_cur + 10.0f;
    float h = t_next - t_cur;

    if (ctx->model_outputs.size() < 2 || sigma_next < SCHEDULER_EPS) {
        // First-order (exponential integrator)
        for (int i = 0; i < n; i++) {
            float denoised = pred_x0[i];
            prev_data[i] = (sigma_next / sigma) * sample_data[i] +
                          (1.0f - sigma_next / sigma) * denoised;
        }
    } else {
        // Second-order (k-diffusion DPM-Solver++2M formula)
        const std::vector<float> & x0_prev = ctx->model_outputs[ctx->model_outputs.size() - 2];

        float sigma_prev_step = ctx->sigmas[step_idx - 1];
        float t_prev = -logf(sigma_prev_step + SCHEDULER_EPS);
        float h_prev = t_cur - t_prev;
        float r = h_prev / (h + SCHEDULER_EPS);

        for (int i = 0; i < n; i++) {
            float denoised_d = (1.0f + 1.0f / (2.0f * r)) * pred_x0[i]
                             - (1.0f / (2.0f * r)) * x0_prev[i];
            prev_data[i] = (sigma_next / sigma) * sample_data[i] +
                          (1.0f - sigma_next / sigma) * denoised_d;
        }
    }
}

//
// DPM++2S ancestral step (2nd order with stochastic noise)
//

static void dpm_pp_2s_a_step(
    llama_scheduler_ctx * ctx,
    const struct ggml_tensor * model_output,
    int timestep,
    const struct ggml_tensor * sample,
    struct ggml_tensor * prev_sample,
    float eta
) {
    int step_idx = find_step_index(ctx, timestep);

    float sigma = ctx->sigmas[step_idx];
    float sigma_next = ctx->sigmas[step_idx + 1];

    // Get predicted x0 in sigma-space
    std::vector<float> pred_x0;
    convert_model_output(pred_x0, model_output, sample, sigma,
                        ctx->params.prediction_type);

    const float * sample_data = (const float *)sample->data;
    float * prev_data = (float *)prev_sample->data;
    int n = (int)ggml_nelements(sample);

    // If last step, just return denoised
    if (sigma_next < SCHEDULER_EPS) {
        for (int i = 0; i < n; i++) {
            prev_data[i] = pred_x0[i];
        }
        return;
    }

    // Compute sigma_up and sigma_down for ancestral sampling
    if (eta <= 0.0f) {
        eta = 1.0f;  // Default eta for ancestral
    }
    float sigma_up = std::min(sigma_next,
        eta * sqrtf(sigma_next * sigma_next * (sigma * sigma - sigma_next * sigma_next) /
                    (sigma * sigma + SCHEDULER_EPS)));
    float sigma_down = sqrtf(sigma_next * sigma_next - sigma_up * sigma_up);

    // First stage: midpoint estimate
    float sigma_mid = sqrtf(sigma * sigma_down);  // Geometric mean
    float dt_1 = sigma_mid - sigma;

    std::vector<float> x_mid(n);
    for (int i = 0; i < n; i++) {
        float d = (sample_data[i] - pred_x0[i]) / (sigma + SCHEDULER_EPS);
        x_mid[i] = sample_data[i] + dt_1 * d;
    }

    // Second stage: correct using midpoint derivative approximation
    // Approximate d_mid = (x_mid - x0) / sigma_mid
    float dt_2 = sigma_down - sigma;
    for (int i = 0; i < n; i++) {
        float d_mid = (x_mid[i] - pred_x0[i]) / (sigma_mid + SCHEDULER_EPS);
        prev_data[i] = sample_data[i] + dt_2 * d_mid;
    }

    // Add ancestral noise
    if (sigma_up > SCHEDULER_EPS) {
        tensor_add_noise(prev_sample, sigma_up, ctx->rng);
    }
}

//
// IPNDM step (Improved Pseudo-Numerical Diffusion Model, 4th order linear multistep)
//

static void ipndm_step(
    llama_scheduler_ctx * ctx,
    const struct ggml_tensor * model_output,
    int timestep,
    const struct ggml_tensor * sample,
    struct ggml_tensor * prev_sample
) {
    int step_idx = find_step_index(ctx, timestep);

    float sigma = ctx->sigmas[step_idx];
    float sigma_next = ctx->sigmas[step_idx + 1];

    // Get predicted x0 in sigma-space
    std::vector<float> pred_x0;
    convert_model_output(pred_x0, model_output, sample, sigma,
                        ctx->params.prediction_type);

    const float * sample_data = (const float *)sample->data;
    float * prev_data = (float *)prev_sample->data;
    int n = (int)ggml_nelements(sample);

    // Compute current derivative d = (x - x0) / sigma
    std::vector<float> d_cur(n);
    for (int i = 0; i < n; i++) {
        d_cur[i] = (sample_data[i] - pred_x0[i]) / (sigma + SCHEDULER_EPS);
    }

    // Store derivative for multistep
    ctx->model_outputs.push_back(d_cur);
    if ((int)ctx->model_outputs.size() > 4) {
        ctx->model_outputs.erase(ctx->model_outputs.begin());
    }

    float dt = sigma_next - sigma;
    int order = (int)ctx->model_outputs.size();

    if (order == 1) {
        // 1st order: Euler
        for (int i = 0; i < n; i++) {
            prev_data[i] = sample_data[i] + dt * d_cur[i];
        }
    } else if (order == 2) {
        // 2nd order: Adams-Bashforth 2
        const std::vector<float> & d_prev = ctx->model_outputs[0];
        for (int i = 0; i < n; i++) {
            prev_data[i] = sample_data[i] + dt * (3.0f * d_cur[i] - d_prev[i]) / 2.0f;
        }
    } else if (order == 3) {
        // 3rd order: Adams-Bashforth 3
        const std::vector<float> & d_1 = ctx->model_outputs[order - 2];
        const std::vector<float> & d_2 = ctx->model_outputs[order - 3];
        for (int i = 0; i < n; i++) {
            prev_data[i] = sample_data[i] + dt *
                (23.0f * d_cur[i] - 16.0f * d_1[i] + 5.0f * d_2[i]) / 12.0f;
        }
    } else {
        // 4th order: Adams-Bashforth 4
        const std::vector<float> & d_1 = ctx->model_outputs[order - 2];
        const std::vector<float> & d_2 = ctx->model_outputs[order - 3];
        const std::vector<float> & d_3 = ctx->model_outputs[order - 4];
        for (int i = 0; i < n; i++) {
            prev_data[i] = sample_data[i] + dt *
                (55.0f * d_cur[i] - 59.0f * d_1[i] + 37.0f * d_2[i] - 9.0f * d_3[i]) / 24.0f;
        }
    }
}

//
// Flow Matching step
//

static void flow_match_step(
    llama_scheduler_ctx * ctx,
    const struct ggml_tensor * model_output,
    int timestep,
    const struct ggml_tensor * sample,
    struct ggml_tensor * prev_sample
) {
    // Flow matching uses a different formulation based on optimal transport
    // The model predicts the velocity field v(x, t)
    // x_{t-dt} = x_t - dt * v(x_t, t)

    int step_idx = find_step_index(ctx, timestep);

    // Time goes from 1 (noise) to 0 (data) in flow matching
    // Timesteps are already shifted (shift is applied during set_timesteps)
    float t = (float)timestep / (float)ctx->params.num_train_timesteps;
    // Target sigma comes from the sigma table (which ends at the configured
    // flow terminal, e.g. Qwen-Image-2.1's 0.02), not from the quantized
    // integer timesteps -- and the step is the exact flow Euler update
    //   x_next = x + (sigma_next - sigma) * v(x, t)
    // the reference scheduler performs.
    float sigma = (step_idx < (int)ctx->sigmas.size()) ? ctx->sigmas[step_idx] : t;
    float t_prev = ((step_idx + 1) < (int)ctx->sigmas.size()) ?
        ctx->sigmas[step_idx + 1] : 0.0f;

    const float * sample_data = (const float *)sample->data;
    const float * velocity_data = (const float *)model_output->data;
    float * prev_data = (float *)prev_sample->data;
    int n = (int)ggml_nelements(sample);

    if (fabsf(t - sigma) > 1e-6f) {
        t = sigma;
    }
    // x_next = (sigma_next / sigma) * x + (1 - sigma_next / sigma) * (x - t*v)
    //       = x + (sigma_next - sigma) * v
    const float delta = t_prev - t;
    for (int i = 0; i < n; i++) {
        prev_data[i] = sample_data[i] + delta * velocity_data[i];
    }
}

//
// Public API implementation
//

struct llama_scheduler_params llama_scheduler_default_params(void) {
    struct llama_scheduler_params params;
    params.scheduler_type    = LLAMA_SCHEDULER_EULER;
    params.beta_schedule     = LLAMA_BETA_SCHEDULE_SCALED_LINEAR;
    params.prediction_type   = LLAMA_PREDICTION_EPSILON;
    params.num_train_timesteps = 1000;
    params.beta_start        = 0.00085f;
    params.beta_end          = 0.012f;
    params.solver_order      = 2;
    params.thresholding      = false;
    params.dynamic_threshold = 0.995f;
    params.sigma_schedule    = LLAMA_SIGMA_DEFAULT;
    params.trailing_timesteps = false;
    params.shift             = 1.0f;
    params.bfl_schedule      = false;
    params.flow_exponential_shift = false;
    params.flow_shift_mu     = 0.0f;
    params.flow_shift_terminal = 0.0f;
    params.guidance_scale    = 7.5f;
    params.original_steps    = 50;
    return params;
}

struct llama_scheduler_ctx * llama_scheduler_create(
    struct llama_scheduler_params params
) {
    llama_scheduler_ctx * ctx = new (std::nothrow) llama_scheduler_ctx();
    if (!ctx) {
        return nullptr;
    }

    ctx->params = params;
    ctx->lower_order_nums = 0;

    // Initialize RNG with time-based seed
    ctx->rng.seed((uint32_t)std::time(nullptr));

    // Compute beta schedule
    switch (params.beta_schedule) {
        case LLAMA_BETA_SCHEDULE_LINEAR:
            compute_betas_linear(ctx->betas, params.beta_start, params.beta_end,
                               params.num_train_timesteps);
            break;
        case LLAMA_BETA_SCHEDULE_SCALED_LINEAR:
            compute_betas_scaled_linear(ctx->betas, params.beta_start, params.beta_end,
                                       params.num_train_timesteps);
            break;
        case LLAMA_BETA_SCHEDULE_SQUAREDCOS_V2:
            compute_betas_squaredcos_cap_v2(ctx->betas, params.num_train_timesteps);
            break;
    }

    // Compute alphas and cumulative products
    compute_alphas_cumprod(ctx->betas, ctx->alphas, ctx->alphas_cumprod);

    // Compute sigmas for all timesteps
    compute_sigmas_all(ctx->alphas_cumprod, ctx->sigmas_all);

    // Set default inference timesteps (same as training)
    llama_scheduler_set_timesteps(ctx, params.num_train_timesteps);

    return ctx;
}

void llama_scheduler_free(struct llama_scheduler_ctx * ctx) {
    if (ctx) {
        delete ctx;
    }
}

void llama_scheduler_set_shift(
    struct llama_scheduler_ctx * ctx,
    float shift
) {
    if (!ctx) return;
    ctx->params.shift = shift;
}

void llama_scheduler_set_flow_shift_mu(
    struct llama_scheduler_ctx * ctx,
    float mu
) {
    if (!ctx) return;
    ctx->params.flow_shift_mu = mu;
}

void llama_scheduler_set_flow_exponential_shift(
    struct llama_scheduler_ctx * ctx,
    bool enable
) {
    if (!ctx) return;
    ctx->params.flow_exponential_shift = enable;
}

void llama_scheduler_set_flow_shift_terminal(
    struct llama_scheduler_ctx * ctx,
    float terminal
) {
    if (!ctx) return;
    ctx->params.flow_shift_terminal = std::max(0.0f, terminal);
}

void llama_scheduler_set_timesteps(
    struct llama_scheduler_ctx * ctx,
    int num_inference_steps
) {
    if (!ctx || num_inference_steps <= 0) return;

    num_inference_steps = std::min(num_inference_steps, ctx->params.num_train_timesteps);

    // Clear previous state
    ctx->model_outputs.clear();
    ctx->lower_order_nums = 0;

    // Compute timestep schedule based on scheduler type
    switch (ctx->params.scheduler_type) {
        case LLAMA_SCHEDULER_LCM:
            compute_timesteps_trailing(ctx->timesteps, ctx->params.num_train_timesteps,
                                      num_inference_steps);
            break;
        case LLAMA_SCHEDULER_FLOW_MATCH:
        {
            // Flow matching sigma schedule.
            //
            // Two base schedule options:
            // 1) BFL reference: linspace(1, 0, N+1) — evenly spaced pre-shift sigmas
            //    Used by BFL's FLUX/Klein pipeline. Critical for few-step distilled models
            //    where the discrete approach produces near-zero last sigma but the model
            //    expects significant denoising in the last step.
            //
            // 2) Discrete timesteps: linspace(num_train-1, 0, N) mapped to [0,1]
            //    Matches sd.cpp DiscreteScheduler / diffusers FlowMatchEulerDiscreteScheduler.
            //    Nearly identical to BFL for large N, diverges significantly for small N.
            //
            // After base schedule, apply time_snr_shift: sigma = shift * t / (1 + (shift-1)*t)
            float shift = ctx->params.shift;
            int num_train = ctx->params.num_train_timesteps;  // 1000

            std::vector<float> sigmas(num_inference_steps + 1);  // +1 for terminal 0
            ctx->timesteps.resize(num_inference_steps);

            for (int i = 0; i < num_inference_steps; i++) {
                float x;
                if (ctx->params.bfl_schedule) {
                    // BFL reference: linspace(1, 0, num_steps + 1)
                    // Pre-shift values evenly spaced in [0, 1]
                    x = 1.0f - (float)i / (float)num_inference_steps;
                } else {
                    if (ctx->params.flow_exponential_shift) {
                        // Qwen-Image-2.1's pipeline passes sigmas =
                        // linspace(1.0, 1/num_steps) to set_timesteps; the
                        // discrete-timestep derivation used elsewhere does not
                        // reproduce its exponential-shift schedule.
                        x = 1.0f - (float)i / (float)num_inference_steps;
                    } else {
                        // Discrete timesteps: linspace(num_train-1, 0, num_steps)
                        float t_discrete;
                        if (num_inference_steps == 1) {
                            t_discrete = (float)(num_train - 1);
                        } else {
                            t_discrete = (float)(num_train - 1) * (1.0f - (float)i / (float)(num_inference_steps - 1));
                        }
                        x = (t_discrete + 1.0f) / (float)num_train;
                    }
                }

                float sigma;
                if (ctx->params.flow_exponential_shift) {
                    // Krea-2-Turbo exponential time shift (diffusers FlowMatchEulerDiscrete,
                    // time_shift_type="exponential"): sigma = exp(mu) / (exp(mu) + (1/x - 1)^shift)
                    // with mu = flow_shift_mu (1.15) and shift = config.shift (1.0).
                    // Endpoints: x=1 -> sigma=1 (pure noise), x->0 -> sigma->0.
                    if (x >= 1.0f) {
                        sigma = 1.0f;
                    } else if (x <= 0.0f) {
                        sigma = 0.0f;
                    } else {
                        float emu = expf(ctx->params.flow_shift_mu);
                        sigma = emu / (emu + powf(1.0f / x - 1.0f, shift));
                    }
                } else if (shift != 1.0f && shift > 0.0f) {
                    sigma = shift * x / (1.0f + (shift - 1.0f) * x);
                } else {
                    sigma = x;
                }
                sigmas[i] = sigma;

                // Convert sigma back to integer timestep for scheduler step
                ctx->timesteps[i] = (int)roundf(sigma * (float)num_train);
            }
            if (ctx->params.flow_exponential_shift &&
                ctx->params.flow_shift_terminal > 0.0f) {
                // stretch_shift_to_terminal (diffusers FlowMatchEuler):
                // rescale the whole shifted schedule so the final sigma equals
                // the configured terminal rather than merely appending it.
                const float last = sigmas[num_inference_steps - 1];
                // A one-step schedule starts and ends at sigma=1.  Stretching
                // it has a zero numerator and produces 0/0 -> NaN, which was
                // converted to INT_MIN and fed into the DiT timestep embedder.
                if (last < 1.0f - 1e-6f) {
                    const float scale = (1.0f - last) / (1.0f - ctx->params.flow_shift_terminal);
                    for (int i = 0; i < num_inference_steps; i++) {
                        sigmas[i] = 1.0f - (1.0f - sigmas[i]) / scale;
                        ctx->timesteps[i] = (int)roundf(sigmas[i] * (float)num_train);
                    }
                }
            }
            // shift_terminal defines the last model evaluation sigma; the
            // Euler schedule still needs one final transition from that sigma
            // to clean data. Repeating the terminal here made Qwen-Image-2.1's
            // last denoise update a zero-length step.
            sigmas[num_inference_steps] = 0.0f;
            ctx->sigmas = sigmas;  // Store flow matching sigmas directly
            break;
        }
        default:
            if (ctx->params.trailing_timesteps) {
                compute_timesteps_trailing(ctx->timesteps, ctx->params.num_train_timesteps,
                                          num_inference_steps);
            } else {
                compute_timesteps_linspace(ctx->timesteps, ctx->params.num_train_timesteps,
                                          num_inference_steps);
            }
            break;
    }

    // Compute sigmas for inference timesteps (skip for flow matching, which sets sigmas directly)
    if (ctx->params.scheduler_type != LLAMA_SCHEDULER_FLOW_MATCH) {
        compute_sigmas_from_timesteps(ctx->sigmas, ctx->timesteps, ctx->sigmas_all);
    }

    // Apply sigma schedule override if requested (not for flow matching, which has its own schedule)
    if (ctx->params.sigma_schedule != LLAMA_SIGMA_DEFAULT &&
        ctx->params.scheduler_type != LLAMA_SCHEDULER_FLOW_MATCH) {
        apply_sigma_schedule(ctx->sigmas, num_inference_steps,
                           ctx->params.sigma_schedule, ctx->sigmas_all);
    }
}

void llama_scheduler_set_timesteps_custom(
    struct llama_scheduler_ctx * ctx,
    const int * timesteps,
    int n_timesteps
) {
    if (!ctx || !timesteps || n_timesteps <= 0) return;

    ctx->model_outputs.clear();
    ctx->lower_order_nums = 0;

    ctx->timesteps.assign(timesteps, timesteps + n_timesteps);
    compute_sigmas_from_timesteps(ctx->sigmas, ctx->timesteps, ctx->sigmas_all);
}

void llama_scheduler_set_sigmas_custom(
    struct llama_scheduler_ctx * ctx,
    const float * sigmas,
    int n_sigmas
) {
    if (!ctx || !sigmas || n_sigmas <= 0) return;

    ctx->model_outputs.clear();
    ctx->lower_order_nums = 0;

    // Set sigmas directly (bypasses all schedule computation)
    ctx->sigmas.assign(sigmas, sigmas + n_sigmas);

    // Derive timesteps from sigmas by finding nearest match in sigmas_all
    int n_steps = n_sigmas - 1;  // Last sigma is typically 0
    ctx->timesteps.resize(n_steps);
    for (int i = 0; i < n_steps; i++) {
        ctx->timesteps[i] = llama_scheduler_sigma_to_timestep(ctx, sigmas[i]);
    }
}

int llama_scheduler_get_num_inference_steps(
    const struct llama_scheduler_ctx * ctx
) {
    return ctx ? (int)ctx->timesteps.size() : 0;
}

int llama_scheduler_get_timestep(
    const struct llama_scheduler_ctx * ctx,
    int i
) {
    if (!ctx || i < 0 || i >= (int)ctx->timesteps.size()) return 0;
    return ctx->timesteps[i];
}

const float * llama_scheduler_get_sigmas(
    const struct llama_scheduler_ctx * ctx,
    int * n_sigmas
) {
    if (!ctx) {
        if (n_sigmas) *n_sigmas = 0;
        return nullptr;
    }
    if (n_sigmas) *n_sigmas = (int)ctx->sigmas.size();
    return ctx->sigmas.data();
}

const float * llama_scheduler_get_alphas_cumprod(
    const struct llama_scheduler_ctx * ctx,
    int * n_alphas
) {
    if (!ctx) {
        if (n_alphas) *n_alphas = 0;
        return nullptr;
    }
    if (n_alphas) *n_alphas = (int)ctx->alphas_cumprod.size();
    return ctx->alphas_cumprod.data();
}

float llama_scheduler_get_sigma_at_timestep(
    const struct llama_scheduler_ctx * ctx,
    int timestep
) {
    if (!ctx) return 0.0f;
    timestep = std::max(0, std::min(timestep, (int)ctx->sigmas_all.size() - 1));
    return ctx->sigmas_all[timestep];
}

void llama_scheduler_add_noise(
    struct llama_scheduler_ctx * ctx,
    struct ggml_tensor * sample,
    const struct ggml_tensor * noise,
    int timestep
) {
    if (!ctx || !sample || !noise) {
        return;
    }

    // Validate tensor types - only F32 is supported
    if (sample->type != GGML_TYPE_F32 || noise->type != GGML_TYPE_F32) {
        return;
    }

    float * sample_data = (float *)sample->data;
    const float * noise_data = (const float *)noise->data;
    int n = (int)ggml_nelements(sample);

    if (ctx->params.scheduler_type == LLAMA_SCHEDULER_FLOW_MATCH) {
        // Flow matching: noisy = (1 - sigma) * sample + sigma * noise
        // sigma = timestep / num_train_timesteps (already shifted by scheduler)
        float sigma = (float)timestep / (float)ctx->params.num_train_timesteps;
        sigma = std::max(0.0f, std::min(1.0f, sigma));

        for (int i = 0; i < n; i++) {
            sample_data[i] = (1.0f - sigma) * sample_data[i] + sigma * noise_data[i];
        }
    } else {
        // DDPM-style: noisy = sqrt(alpha) * sample + sqrt(1-alpha) * noise
        timestep = std::max(0, std::min(timestep, (int)ctx->alphas_cumprod.size() - 1));

        float sqrt_alpha_prod = sqrtf(ctx->alphas_cumprod[timestep]);
        float sqrt_one_minus_alpha_prod = sqrtf(1.0f - ctx->alphas_cumprod[timestep]);

        for (int i = 0; i < n; i++) {
            sample_data[i] = sqrt_alpha_prod * sample_data[i] +
                            sqrt_one_minus_alpha_prod * noise_data[i];
        }
    }
}

int llama_scheduler_find_step_for_sigma(
    const struct llama_scheduler_ctx * ctx,
    float target_sigma
) {
    if (!ctx || ctx->sigmas.empty()) return 0;

    int best_step = 0;
    float best_dist = fabsf(ctx->sigmas[0] - target_sigma);

    // Search through sigmas (excluding terminal sigma at end)
    int n = (int)ctx->sigmas.size() - 1;  // -1 to skip terminal 0
    for (int i = 1; i < n; i++) {
        float dist = fabsf(ctx->sigmas[i] - target_sigma);
        if (dist < best_dist) {
            best_dist = dist;
            best_step = i;
        }
    }

    return best_step;
}

void llama_scheduler_add_noise_at_sigma(
    struct llama_scheduler_ctx * ctx,
    struct ggml_tensor * sample,
    const struct ggml_tensor * noise,
    float sigma
) {
    if (!ctx || !sample || !noise) return;
    if (sample->type != GGML_TYPE_F32 || noise->type != GGML_TYPE_F32) return;

    sigma = std::max(0.0f, std::min(1.0f, sigma));

    float * sample_data = (float *)sample->data;
    const float * noise_data = (const float *)noise->data;
    int n = (int)ggml_nelements(sample);

    if (ctx->params.scheduler_type == LLAMA_SCHEDULER_FLOW_MATCH) {
        // Flow matching: noisy = (1 - sigma) * sample + sigma * noise
        for (int i = 0; i < n; i++) {
            sample_data[i] = (1.0f - sigma) * sample_data[i] + sigma * noise_data[i];
        }
    } else {
        // For non-flow-matching, convert sigma to nearest timestep and use standard add_noise
        int timestep = llama_scheduler_sigma_to_timestep(ctx, sigma);
        llama_scheduler_add_noise(ctx, sample, noise, timestep);
    }
}

float llama_scheduler_get_input_scale(
    const struct llama_scheduler_ctx * ctx,
    int timestep
) {
    if (!ctx) return 1.0f;

    // ── ONE RULE: SIGMA-SPACE OR NOT ────────────────────────────────────────
    //
    // This used to be an allow-list of seven scheme names, inherited verbatim
    // from the old scale_model_input, and it was wrong for five of the other
    // six (review D2). The list was not describing "schemes that need c_in"; it
    // was describing "schemes someone had got round to". The actual rule has
    // nothing to do with the scheme name:
    //
    //   A scheduler needs c_in = 1/sqrt(sigma^2 + 1) exactly when its sample
    //   lives in SIGMA-space -- when x_t = x_0 + sigma*eps with sigma unbounded
    //   -- because the denoiser was trained on unit-variance input.
    //
    // In THIS codebase every non-flow-match scheme is sigma-space. DDIM, DDPM,
    // DPM-Solver, DPM-Solver++ and LCM are not diffusers' alpha-space samplers
    // that happen to share a name: ddim_step, ddpm_step, dpm_solver_step and
    // lcm_step in this file are each written as `sigma = ctx->sigmas[idx];
    // derivative = (x - pred_x0)/sigma; x' = x + dt*derivative`, and each says
    // so in its own comment ("DDIM in sigma-space: eta=0 is Euler"). They are
    // all seeded from the SHARED llama_scheduler_init_noise_sigma, which
    // returns sigmas[0] ~= 14.61 for all of them. Feeding that to a model
    // trained at unit variance is the same defect that was fixed for Euler, and
    // CogVideoX rides DDIM.
    //
    // FLOW_MATCH is the sole genuine exception: its x_t = (1-sigma)*x_0 +
    // sigma*eps is already unit-scaled at sigma = 1, its init_noise_sigma IS
    // 1.0, and 1/sqrt(sigma^2+1) would be a real and wrong 0.707. So the rule
    // is a single negation, not a list -- a new scheme now defaults to being
    // scaled, which is the safe side and the side an unlisted-by-accident
    // scheme belongs on.
    //
    // Bitten by test-video-input-scale, which asserts the invariant
    // c_in(t0) * init_noise_sigma ~= 1 across ALL 13 schemes and carries an
    // enum-length assertion so a 14th cannot be added without visiting it.
    if (ctx->params.scheduler_type == LLAMA_SCHEDULER_FLOW_MATCH) {
        return 1.0f;
    }

    const int step_idx = find_step_index(ctx, timestep);
    if (step_idx >= 0 && step_idx < (int)ctx->sigmas.size()) {
        const float sigma = ctx->sigmas[step_idx];
        return 1.0f / sqrtf(sigma * sigma + 1.0f);
    }
    // Timestep not on this schedule: no sigma to scale by, so scale by nothing
    // rather than by a guess.
    return 1.0f;
}

float llama_scheduler_scale_model_input(
    struct llama_scheduler_ctx * ctx,
    struct ggml_tensor * sample,
    int timestep
) {
    if (!ctx || !sample) return 1.0f;

    // ONE definition of c_in, queried here rather than duplicated. The video
    // pipeline asks llama_scheduler_get_input_scale directly because it
    // must scale a copy, not the sample; if the scheduler-type list lived in
    // two places the two callers would drift.
    const float scale = llama_scheduler_get_input_scale(ctx, timestep);
    if (scale != 1.0f) {
        tensor_scale(sample, scale);
    }
    return scale;
}

void llama_scheduler_step(
    struct llama_scheduler_ctx * ctx,
    const struct ggml_tensor * model_output,
    int timestep,
    const struct ggml_tensor * sample,
    struct ggml_tensor * prev_sample,
    float eta,
    uint32_t generator_seed
) {
    if (!ctx || !model_output || !sample || !prev_sample) {
        return;
    }

    // Validate tensor types - only F32 is supported
    if (model_output->type != GGML_TYPE_F32 ||
        sample->type != GGML_TYPE_F32 ||
        prev_sample->type != GGML_TYPE_F32) {
        return;
    }

    // Set RNG seed if provided
    if (generator_seed != 0) {
        ctx->rng.seed(generator_seed);
    }

    switch (ctx->params.scheduler_type) {
        case LLAMA_SCHEDULER_DDPM:
            ddpm_step(ctx, model_output, timestep, sample, prev_sample);
            break;
        case LLAMA_SCHEDULER_DDIM:
            ddim_step(ctx, model_output, timestep, sample, prev_sample, eta);
            break;
        case LLAMA_SCHEDULER_DPM_SOLVER:
            dpm_solver_step(ctx, model_output, timestep, sample, prev_sample);
            break;
        case LLAMA_SCHEDULER_DPM_SOLVER_PP:
            dpm_solver_pp_step(ctx, model_output, timestep, sample, prev_sample);
            break;
        case LLAMA_SCHEDULER_EULER:
            euler_step(ctx, model_output, timestep, sample, prev_sample);
            break;
        case LLAMA_SCHEDULER_EULER_A:
            euler_ancestral_step(ctx, model_output, timestep, sample, prev_sample, eta);
            break;
        case LLAMA_SCHEDULER_LCM:
            lcm_step(ctx, model_output, timestep, sample, prev_sample);
            break;
        case LLAMA_SCHEDULER_FLOW_MATCH:
            flow_match_step(ctx, model_output, timestep, sample, prev_sample);
            break;
        case LLAMA_SCHEDULER_HEUN:
            heun_step(ctx, model_output, timestep, sample, prev_sample);
            break;
        case LLAMA_SCHEDULER_DPM2:
            dpm2_step(ctx, model_output, timestep, sample, prev_sample);
            break;
        case LLAMA_SCHEDULER_DPM_PP_2M_V2:
            dpm_pp_2m_v2_step(ctx, model_output, timestep, sample, prev_sample);
            break;
        case LLAMA_SCHEDULER_DPM_PP_2S_A:
            dpm_pp_2s_a_step(ctx, model_output, timestep, sample, prev_sample, eta);
            break;
        case LLAMA_SCHEDULER_IPNDM:
            ipndm_step(ctx, model_output, timestep, sample, prev_sample);
            break;
    }
}

float llama_scheduler_init_noise_sigma(
    const struct llama_scheduler_ctx * ctx
) {
    if (!ctx || ctx->sigmas.empty()) return 1.0f;

    // Flow matching uses unit variance noise (sigma=1), not DDPM sigmas
    if (ctx->params.scheduler_type == LLAMA_SCHEDULER_FLOW_MATCH) {
        return 1.0f;
    }

    return ctx->sigmas[0];
}

int llama_scheduler_sigma_to_timestep(
    const struct llama_scheduler_ctx * ctx,
    float sigma
) {
    if (!ctx || ctx->sigmas_all.empty()) return 0;

    // Find the timestep with the closest sigma value
    // sigmas_all is indexed by timestep (0 to num_train_timesteps-1)
    // sigma values increase with timestep (more noise at higher timesteps)
    int best_t = 0;
    float best_diff = fabsf(ctx->sigmas_all[0] - sigma);

    for (int t = 1; t < (int)ctx->sigmas_all.size(); t++) {
        float diff = fabsf(ctx->sigmas_all[t] - sigma);
        if (diff < best_diff) {
            best_diff = diff;
            best_t = t;
        }
    }

    return best_t;
}

float llama_scheduler_timestep_to_sigma(
    const struct llama_scheduler_ctx * ctx,
    int timestep
) {
    return llama_scheduler_get_sigma_at_timestep(ctx, timestep);
}

const char * llama_scheduler_type_name(
    enum llama_scheduler_type type
) {
    switch (type) {
        case LLAMA_SCHEDULER_DDPM:         return "DDPM";
        case LLAMA_SCHEDULER_DDIM:         return "DDIM";
        case LLAMA_SCHEDULER_DPM_SOLVER:   return "DPM-Solver";
        case LLAMA_SCHEDULER_DPM_SOLVER_PP:return "DPM-Solver++";
        case LLAMA_SCHEDULER_EULER:        return "Euler";
        case LLAMA_SCHEDULER_EULER_A:      return "Euler Ancestral";
        case LLAMA_SCHEDULER_LCM:          return "LCM";
        case LLAMA_SCHEDULER_FLOW_MATCH:   return "Flow Matching";
        case LLAMA_SCHEDULER_HEUN:         return "Heun";
        case LLAMA_SCHEDULER_DPM2:         return "DPM2";
        case LLAMA_SCHEDULER_DPM_PP_2M_V2: return "DPM++2M v2";
        case LLAMA_SCHEDULER_DPM_PP_2S_A:  return "DPM++2S Ancestral";
        case LLAMA_SCHEDULER_IPNDM:        return "IPNDM";
        default:                                return "Unknown";
    }
}

const char * llama_beta_schedule_name(
    enum llama_beta_schedule schedule
) {
    switch (schedule) {
        case LLAMA_BETA_SCHEDULE_LINEAR:        return "linear";
        case LLAMA_BETA_SCHEDULE_SCALED_LINEAR: return "scaled_linear";
        case LLAMA_BETA_SCHEDULE_SQUAREDCOS_V2: return "squaredcos_cap_v2";
        default:                                     return "unknown";
    }
}

const char * llama_prediction_type_name(
    enum llama_prediction_type type
) {
    switch (type) {
        case LLAMA_PREDICTION_EPSILON: return "epsilon";
        case LLAMA_PREDICTION_V:       return "v_prediction";
        case LLAMA_PREDICTION_SAMPLE:  return "sample";
        default:                            return "unknown";
    }
}

const char * llama_sigma_schedule_name(
    enum llama_sigma_schedule sched
) {
    switch (sched) {
        case LLAMA_SIGMA_DEFAULT:     return "default";
        case LLAMA_SIGMA_KARRAS:      return "karras";
        case LLAMA_SIGMA_EXPONENTIAL: return "exponential";
        case LLAMA_SIGMA_SGM_UNIFORM: return "sgm_uniform";
        case LLAMA_SIGMA_SIMPLE:      return "simple";
        case LLAMA_SIGMA_SMOOTHSTEP:  return "smoothstep";
        case LLAMA_SIGMA_BONG_TAN:    return "bong_tan";
        default:                           return "unknown";
    }
}
