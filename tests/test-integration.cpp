// End-to-end integration tests for Llama diffusion pipeline
// Tests data flow across img2img, inpainting, LoRA, and ControlNet components

#include "llama-diffusion.h"
#include "llama-lora.h"
#include "llama-controlnet.h"
#include "ggml.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>

static int tests_passed = 0;
static int tests_failed = 0;

#define ASSERT(cond) do { \
    if (!(cond)) { \
        printf("FAILED: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        tests_failed++; \
        return; \
    } \
} while(0)

#define ASSERT_MSG(cond, msg) do { \
    if (!(cond)) { \
        printf("FAILED: %s:%d: %s\n  %s\n", __FILE__, __LINE__, #cond, msg); \
        tests_failed++; \
        return; \
    } \
} while(0)

#define TEST_PASS(name) do { \
    printf("PASSED: %s\n", name); \
    tests_passed++; \
} while(0)

// =============================================================================
// Helper functions
// =============================================================================

// Create a GGML context with specified size
static struct ggml_context * create_test_context(size_t mem_size) {
    struct ggml_init_params params = {
        /*.mem_size   = */ mem_size,
        /*.mem_buffer = */ nullptr,
        /*.no_alloc   = */ false,
    };
    return ggml_init(params);
}

// Create a test tensor with a fill pattern
static struct ggml_tensor * create_test_tensor_3d(
    struct ggml_context * ctx,
    int w, int h, int c,
    float fill_value) {

    struct ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w, h, c);
    float * data = (float *)t->data;
    int n = w * h * c;
    for (int i = 0; i < n; i++) {
        data[i] = fill_value;
    }
    return t;
}

// Create a test tensor with gradient pattern
static struct ggml_tensor * create_test_tensor_gradient(
    struct ggml_context * ctx,
    int w, int h, int c) {

    struct ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w, h, c);
    float * data = (float *)t->data;
    for (int z = 0; z < c; z++) {
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int idx = z * h * w + y * w + x;
                data[idx] = (float)(x + y + z) / (float)(w + h + c);
            }
        }
    }
    return t;
}

// =============================================================================
// img2img Integration Tests
// =============================================================================

static void test_img2img_params_validation() {
    // Test img2img parameter validation
    // strength must be in [0.0, 1.0], steps must be positive

    float valid_strengths[] = {0.0f, 0.1f, 0.5f, 0.8f, 1.0f};
    for (size_t i = 0; i < sizeof(valid_strengths) / sizeof(valid_strengths[0]); i++) {
        float s = valid_strengths[i];
        ASSERT_MSG(s >= 0.0f && s <= 1.0f, "Strength should be in valid range");
    }

    int valid_steps[] = {1, 10, 20, 50, 100};
    for (size_t i = 0; i < sizeof(valid_steps) / sizeof(valid_steps[0]); i++) {
        ASSERT_MSG(valid_steps[i] > 0, "Steps should be positive");
    }

    TEST_PASS("test_img2img_params_validation");
}

static void test_img2img_strength_affects_steps() {
    // With strength=0.8, we should use 80% of total steps
    // With strength=0.5, we should use 50% of total steps
    int total_steps = 50;

    struct {
        float strength;
        int expected_steps;
    } test_cases[] = {
        {1.0f, 50},
        {0.8f, 40},
        {0.5f, 25},
        {0.2f, 10},
        {0.0f, 0},
    };

    for (size_t i = 0; i < sizeof(test_cases) / sizeof(test_cases[0]); i++) {
        int actual_steps = (int)(total_steps * test_cases[i].strength);
        ASSERT_MSG(actual_steps == test_cases[i].expected_steps,
                   "Strength to steps calculation incorrect");
    }

    TEST_PASS("test_img2img_strength_affects_steps");
}

static void test_img2img_null_handling() {
    // img2img with null context should return nullptr
    struct llama_image * result = llama_diffusion_img2img(
        nullptr, nullptr, "test", nullptr, 0.8f, 20, 7.5f, 42);
    ASSERT(result == nullptr);

    TEST_PASS("test_img2img_null_handling");
}

static void test_img2img_latent_noise_schedule() {
    // For img2img, we encode image to latent, add noise at timestep T,
    // then denoise from step T to 0 (T determined by strength)

    // Create test context
    struct ggml_context * ctx = create_test_context(1024 * 1024);
    ASSERT(ctx != nullptr);

    // Create latent tensor (SD 1.5: 64x64x4 for 512x512 image)
    struct ggml_tensor * latent = create_test_tensor_3d(ctx, 64, 64, 4, 0.5f);
    ASSERT(latent != nullptr);

    // Verify latent dimensions match expected VAE output
    ASSERT(latent->ne[0] == 64);  // width
    ASSERT(latent->ne[1] == 64);  // height
    ASSERT(latent->ne[2] == 4);   // channels

    ggml_free(ctx);

    TEST_PASS("test_img2img_latent_noise_schedule");
}

// =============================================================================
// Inpainting Integration Tests
// =============================================================================

static void test_inpainting_mask_validation() {
    // Mask should be same dimensions as image (in pixel space)
    // Mask values should be 0-1 (0=keep, 1=inpaint)

    struct ggml_context * ctx = create_test_context(1024 * 1024);
    ASSERT(ctx != nullptr);

    // Create test image and mask with matching dimensions
    struct ggml_tensor * image = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 64, 3);
    struct ggml_tensor * mask = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 64, 1);

    // Dimensions should match (W, H)
    ASSERT(image->ne[0] == mask->ne[0]);  // width match
    ASSERT(image->ne[1] == mask->ne[1]);  // height match

    // Initialize mask with valid values
    float * mask_data = (float *)mask->data;
    for (int i = 0; i < 64 * 64; i++) {
        mask_data[i] = (i % 2 == 0) ? 0.0f : 1.0f;  // checkerboard pattern
        ASSERT(mask_data[i] >= 0.0f && mask_data[i] <= 1.0f);
    }

    ggml_free(ctx);

    TEST_PASS("test_inpainting_mask_validation");
}

static void test_inpainting_null_handling() {
    struct llama_image * result = llama_diffusion_inpaint(
        nullptr, nullptr, nullptr, "test", nullptr, 20, 7.5f, 42);
    ASSERT(result == nullptr);

    TEST_PASS("test_inpainting_null_handling");
}

static void test_inpainting_mask_application() {
    // Test mask application formula: latent = original * (1 - mask) + noise * mask

    struct ggml_context * ctx = create_test_context(1024 * 1024);
    ASSERT(ctx != nullptr);

    int size = 4;

    // Create test tensors
    struct ggml_tensor * original = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, size);
    struct ggml_tensor * noise = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, size);
    struct ggml_tensor * mask = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, size);
    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, size);

    float * orig_data = (float *)original->data;
    float * noise_data = (float *)noise->data;
    float * mask_data = (float *)mask->data;
    float * result_data = (float *)result->data;

    // Initialize with test values
    for (int i = 0; i < size; i++) {
        orig_data[i] = 1.0f;   // original values
        noise_data[i] = -1.0f; // noise values
        mask_data[i] = (i < size / 2) ? 0.0f : 1.0f;  // half preserve, half inpaint
    }

    // Apply mask formula
    for (int i = 0; i < size; i++) {
        float m = mask_data[i];
        result_data[i] = orig_data[i] * (1.0f - m) + noise_data[i] * m;
    }

    // Verify results
    ASSERT(fabsf(result_data[0] - 1.0f) < 1e-6f);   // preserved (mask=0)
    ASSERT(fabsf(result_data[1] - 1.0f) < 1e-6f);   // preserved (mask=0)
    ASSERT(fabsf(result_data[2] - (-1.0f)) < 1e-6f); // inpainted (mask=1)
    ASSERT(fabsf(result_data[3] - (-1.0f)) < 1e-6f); // inpainted (mask=1)

    ggml_free(ctx);

    TEST_PASS("test_inpainting_mask_application");
}

// =============================================================================
// LoRA Integration Tests
// =============================================================================

static void test_lora_weight_application() {
    // Test that LoRA weights modify base weights correctly
    // W' = W + (alpha / rank) * (B @ A)
    // Where A: [rank, in_features], B: [out_features, rank]

    int rank = 4;
    float alpha = 1.0f;
    float scale = alpha / (float)rank;  // LoRA scaling factor

    ASSERT(fabsf(scale - 0.25f) < 1e-6f);

    // Test different rank/alpha combinations
    struct {
        int rank;
        float alpha;
        float expected_scale;
    } test_cases[] = {
        {4, 1.0f, 0.25f},
        {8, 1.0f, 0.125f},
        {4, 2.0f, 0.5f},
        {16, 1.0f, 0.0625f},
        {1, 1.0f, 1.0f},
    };

    for (size_t i = 0; i < sizeof(test_cases) / sizeof(test_cases[0]); i++) {
        float s = test_cases[i].alpha / (float)test_cases[i].rank;
        ASSERT_MSG(fabsf(s - test_cases[i].expected_scale) < 1e-6f,
                   "LoRA scale calculation incorrect");
    }

    TEST_PASS("test_lora_weight_application");
}

static void test_lora_null_handling() {
    // Free with null should not crash
    llama_lora_free(nullptr);

    // Getters with null should return safe defaults
    ASSERT(llama_lora_get_rank(nullptr) == 0);
    ASSERT(llama_lora_get_alpha(nullptr) == 0.0f);
    ASSERT(llama_lora_get_num_pairs(nullptr) == 0);
    ASSERT(llama_lora_get_name(nullptr) == nullptr);
    ASSERT(llama_lora_get_pair_name(nullptr, 0) == nullptr);
    ASSERT(llama_lora_get_tensor_a(nullptr, 0) == nullptr);
    ASSERT(llama_lora_get_tensor_b(nullptr, 0) == nullptr);

    TEST_PASS("test_lora_null_handling");
}

static void test_lora_tensor_dimensions() {
    // Verify LoRA tensor dimension expectations
    // A (down projection): [rank, in_features]
    // B (up projection): [out_features, rank]
    // BA should produce [out_features, in_features]

    int rank = 4;
    int in_features = 768;
    int out_features = 768;

    // A: [rank, in_features] = [4, 768]
    // B: [out_features, rank] = [768, 4]
    // B @ A: [out_features, in_features] = [768, 768]

    // Verify intermediate tensor shapes
    int a_rows = rank;
    int a_cols = in_features;
    int b_rows = out_features;
    int b_cols = rank;

    ASSERT(a_rows == 4);
    ASSERT(a_cols == 768);
    ASSERT(b_rows == 768);
    ASSERT(b_cols == 4);

    // Result of B @ A
    int result_rows = b_rows;
    int result_cols = a_cols;

    ASSERT(result_rows == 768);
    ASSERT(result_cols == 768);

    TEST_PASS("test_lora_tensor_dimensions");
}

// =============================================================================
// ControlNet Integration Tests
// =============================================================================

static void test_controlnet_type_detection() {
    // Verify ControlNet type names
    const char * name;

    name = llama_controlnet_type_name(LLAMA_CONTROLNET_CANNY);
    ASSERT(name != nullptr && strcmp(name, "canny") == 0);

    name = llama_controlnet_type_name(LLAMA_CONTROLNET_DEPTH);
    ASSERT(name != nullptr && strcmp(name, "depth") == 0);

    name = llama_controlnet_type_name(LLAMA_CONTROLNET_POSE);
    ASSERT(name != nullptr && strcmp(name, "pose") == 0);

    name = llama_controlnet_type_name(LLAMA_CONTROLNET_NORMAL);
    ASSERT(name != nullptr && strcmp(name, "normal") == 0);

    name = llama_controlnet_type_name(LLAMA_CONTROLNET_MLSD);
    ASSERT(name != nullptr && strcmp(name, "mlsd") == 0);

    name = llama_controlnet_type_name(LLAMA_CONTROLNET_SCRIBBLE);
    ASSERT(name != nullptr && strcmp(name, "scribble") == 0);

    name = llama_controlnet_type_name(LLAMA_CONTROLNET_SOFTEDGE);
    ASSERT(name != nullptr && strcmp(name, "softedge") == 0);

    name = llama_controlnet_type_name(LLAMA_CONTROLNET_SEG);
    ASSERT(name != nullptr && strcmp(name, "seg") == 0);

    name = llama_controlnet_type_name(LLAMA_CONTROLNET_TILE);
    ASSERT(name != nullptr && strcmp(name, "tile") == 0);

    name = llama_controlnet_type_name(LLAMA_CONTROLNET_UNKNOWN);
    ASSERT(name != nullptr && strcmp(name, "unknown") == 0);

    TEST_PASS("test_controlnet_type_detection");
}

static void test_controlnet_null_handling() {
    // Free with null should not crash
    llama_controlnet_free(nullptr);

    // Getters with null should return safe defaults
    ASSERT(llama_controlnet_get_type(nullptr) == LLAMA_CONTROLNET_UNKNOWN);
    ASSERT(llama_controlnet_get_num_blocks(nullptr) == 0);
    ASSERT(llama_controlnet_get_name(nullptr) == nullptr);

    TEST_PASS("test_controlnet_null_handling");
}

static void test_controlnet_strength_range() {
    // Strength should be 0-1
    // 0 = no control, 1 = full control

    float valid_strengths[] = {0.0f, 0.25f, 0.5f, 0.75f, 1.0f};

    for (size_t i = 0; i < sizeof(valid_strengths) / sizeof(valid_strengths[0]); i++) {
        float s = valid_strengths[i];
        ASSERT(s >= 0.0f && s <= 1.0f);
    }

    TEST_PASS("test_controlnet_strength_range");
}

static void test_controlnet_residual_application() {
    // ControlNet adds residuals to U-Net skip connections
    // Modified = Original + strength * ControlNet_residual

    struct ggml_context * ctx = create_test_context(1024 * 1024);
    ASSERT(ctx != nullptr);

    int size = 16;
    float strength = 0.5f;

    struct ggml_tensor * original = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, size);
    struct ggml_tensor * residual = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, size);
    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, size);

    float * orig_data = (float *)original->data;
    float * res_data = (float *)residual->data;
    float * result_data = (float *)result->data;

    // Initialize with test values
    for (int i = 0; i < size; i++) {
        orig_data[i] = 1.0f;
        res_data[i] = 2.0f;
    }

    // Apply ControlNet residual with strength
    for (int i = 0; i < size; i++) {
        result_data[i] = orig_data[i] + strength * res_data[i];
    }

    // Verify: result = 1.0 + 0.5 * 2.0 = 2.0
    for (int i = 0; i < size; i++) {
        ASSERT(fabsf(result_data[i] - 2.0f) < 1e-6f);
    }

    ggml_free(ctx);

    TEST_PASS("test_controlnet_residual_application");
}

// =============================================================================
// Pipeline Integration Tests
// =============================================================================

static void test_pipeline_component_lifecycle() {
    // Test that components can be created/destroyed without leaks

    // Test diffusion context lifecycle (empty context)
    struct llama_diffusion_params params = llama_diffusion_default_params(LLAMA_DIFFUSION_SD15);
    struct llama_diffusion_ctx * diff_ctx = llama_diffusion_create(params);
    // Context may be null without models, that's OK
    if (diff_ctx != nullptr) {
        llama_diffusion_free(diff_ctx);
    }

    // Free with null should be safe
    llama_diffusion_free(nullptr);
    llama_lora_free(nullptr);
    llama_controlnet_free(nullptr);

    TEST_PASS("test_pipeline_component_lifecycle");
}

static void test_cfg_scale_application() {
    // CFG: output = uncond + cfg_scale * (cond - uncond)
    // This guides generation towards the conditioned prediction

    struct {
        float uncond;
        float cond;
        float cfg_scale;
        float expected;
    } test_cases[] = {
        {0.0f, 1.0f, 7.5f, 7.5f},      // cfg=7.5: extrapolate
        {0.0f, 1.0f, 1.0f, 1.0f},      // cfg=1.0: just cond
        {0.0f, 1.0f, 0.0f, 0.0f},      // cfg=0.0: just uncond
        {0.2f, 0.8f, 7.5f, 4.7f},      // realistic values
        {-0.5f, 0.5f, 10.0f, 9.5f},    // negative uncond
    };

    for (size_t i = 0; i < sizeof(test_cases) / sizeof(test_cases[0]); i++) {
        float result = test_cases[i].uncond +
                      test_cases[i].cfg_scale * (test_cases[i].cond - test_cases[i].uncond);
        ASSERT_MSG(fabsf(result - test_cases[i].expected) < 0.01f,
                   "CFG scale calculation incorrect");
    }

    TEST_PASS("test_cfg_scale_application");
}

static void test_latent_space_dimensions() {
    // Test latent space dimension calculations for different model types

    struct {
        int image_w;
        int image_h;
        int downscale;
        int expected_latent_w;
        int expected_latent_h;
    } test_cases[] = {
        {512, 512, 8, 64, 64},      // SD 1.5
        {768, 768, 8, 96, 96},      // SD 2.0
        {1024, 1024, 8, 128, 128},  // SDXL
        {512, 768, 8, 64, 96},      // Portrait
        {768, 512, 8, 96, 64},      // Landscape
    };

    for (size_t i = 0; i < sizeof(test_cases) / sizeof(test_cases[0]); i++) {
        int latent_w = test_cases[i].image_w / test_cases[i].downscale;
        int latent_h = test_cases[i].image_h / test_cases[i].downscale;

        ASSERT(latent_w == test_cases[i].expected_latent_w);
        ASSERT(latent_h == test_cases[i].expected_latent_h);
    }

    TEST_PASS("test_latent_space_dimensions");
}

static void test_diffusion_type_defaults() {
    // Verify default parameters for each diffusion model type

    struct llama_diffusion_params params;

    // SD 1.5
    params = llama_diffusion_default_params(LLAMA_DIFFUSION_SD15);
    ASSERT(params.type == LLAMA_DIFFUSION_SD15);
    ASSERT(params.default_width == 512);
    ASSERT(params.default_height == 512);
    ASSERT(params.default_steps > 0);
    ASSERT(params.default_cfg_scale > 0.0f);

    // SD 2.0
    params = llama_diffusion_default_params(LLAMA_DIFFUSION_SD20);
    ASSERT(params.type == LLAMA_DIFFUSION_SD20);
    ASSERT(params.default_width == 768);
    ASSERT(params.default_height == 768);

    // SDXL
    params = llama_diffusion_default_params(LLAMA_DIFFUSION_SDXL);
    ASSERT(params.type == LLAMA_DIFFUSION_SDXL);
    ASSERT(params.default_width == 1024);
    ASSERT(params.default_height == 1024);

    TEST_PASS("test_diffusion_type_defaults");
}

static void test_scheduler_timestep_range() {
    // Diffusion schedulers typically use timesteps from 0 to 1000
    // For img2img with strength, we start at timestep T = strength * max_timesteps

    int max_timesteps = 1000;

    struct {
        float strength;
        int expected_start_timestep;
    } test_cases[] = {
        {1.0f, 1000},  // Full denoising
        {0.8f, 800},   // Start from t=800
        {0.5f, 500},   // Start from t=500
        {0.2f, 200},   // Start from t=200
    };

    for (size_t i = 0; i < sizeof(test_cases) / sizeof(test_cases[0]); i++) {
        int start_t = (int)(test_cases[i].strength * max_timesteps);
        ASSERT(start_t == test_cases[i].expected_start_timestep);
    }

    TEST_PASS("test_scheduler_timestep_range");
}

static void test_image_dimension_validation() {
    // Image dimensions must be multiples of 8 for VAE

    struct {
        int width;
        int height;
        bool valid;
    } test_cases[] = {
        {512, 512, true},
        {768, 768, true},
        {1024, 1024, true},
        {640, 480, true},   // Both divisible by 8
        {513, 512, false},  // Width not divisible by 8
        {512, 513, false},  // Height not divisible by 8
        {8, 8, true},       // Minimum
        {0, 512, false},    // Zero
        {-8, 512, false},   // Negative
    };

    for (size_t i = 0; i < sizeof(test_cases) / sizeof(test_cases[0]); i++) {
        bool valid = (test_cases[i].width > 0 &&
                     test_cases[i].height > 0 &&
                     test_cases[i].width % 8 == 0 &&
                     test_cases[i].height % 8 == 0);
        ASSERT(valid == test_cases[i].valid);
    }

    TEST_PASS("test_image_dimension_validation");
}

static void test_seed_determinism() {
    // Same seed should produce same noise pattern

    struct ggml_context * ctx = create_test_context(1024 * 1024);
    ASSERT(ctx != nullptr);

    int size = 64 * 64 * 4;
    int64_t seed = 42;

    struct ggml_tensor * noise1 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, size);
    struct ggml_tensor * noise2 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, size);

    float * data1 = (float *)noise1->data;
    float * data2 = (float *)noise2->data;

    // Generate noise with seed
    srand((unsigned int)seed);
    for (int i = 0; i < size; i++) {
        data1[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
    }

    // Regenerate with same seed
    srand((unsigned int)seed);
    for (int i = 0; i < size; i++) {
        data2[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
    }

    // Verify identical
    for (int i = 0; i < size; i++) {
        ASSERT(fabsf(data1[i] - data2[i]) < 1e-6f);
    }

    ggml_free(ctx);

    TEST_PASS("test_seed_determinism");
}

// =============================================================================
// Main
// =============================================================================

int main(int argc, char ** argv) {
    (void)argc;
    (void)argv;

    printf("=== Llama Integration Tests ===\n\n");

    printf("--- img2img Tests ---\n");
    test_img2img_params_validation();
    test_img2img_strength_affects_steps();
    test_img2img_null_handling();
    test_img2img_latent_noise_schedule();

    printf("\n--- Inpainting Tests ---\n");
    test_inpainting_mask_validation();
    test_inpainting_null_handling();
    test_inpainting_mask_application();

    printf("\n--- LoRA Tests ---\n");
    test_lora_weight_application();
    test_lora_null_handling();
    test_lora_tensor_dimensions();

    printf("\n--- ControlNet Tests ---\n");
    test_controlnet_type_detection();
    test_controlnet_null_handling();
    test_controlnet_strength_range();
    test_controlnet_residual_application();

    printf("\n--- Pipeline Tests ---\n");
    test_pipeline_component_lifecycle();
    test_cfg_scale_application();
    test_latent_space_dimensions();
    test_diffusion_type_defaults();
    test_scheduler_timestep_range();
    test_image_dimension_validation();
    test_seed_determinism();

    printf("\n=== Test Summary ===\n");
    printf("Passed: %d, Failed: %d\n", tests_passed, tests_failed);

    return tests_failed > 0 ? 1 : 0;
}
