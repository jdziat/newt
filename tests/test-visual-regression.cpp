// Visual regression test framework for diffusion pipeline
// Compares generated images against reference images using PSNR/SSIM
//
// This test framework provides:
// - PSNR/SSIM comparison against reference images
// - Configurable quality thresholds
// - Skip tests when references not available
// - Scheduler determinism verification (no model required)

#include "llama-diffusion.h"
#include "llama-media.h"
#include "llama-scheduler.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>

#define VISUAL_TEST_ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "VISUAL FAIL: %s\n  %s\n", #cond, msg); \
        return 1; \
    } \
} while(0)

#define VISUAL_TEST_PASS(name) printf("PASSED: %s\n", name)

// Quality thresholds for visual regression
static const float MIN_PSNR = 25.0f;  // Minimum acceptable PSNR (dB)
static const float MIN_SSIM = 0.85f;  // Minimum acceptable SSIM

//
// Helper functions
//

// Create a synthetic test image for self-comparison tests
static struct llama_image create_test_image(int width, int height, int channels) {
    struct llama_image img;
    img.width = width;
    img.height = height;
    img.channels = channels;
    img.format = (channels == 3) ? LLAMA_PIXEL_FORMAT_RGB : LLAMA_PIXEL_FORMAT_RGBA;
    img.data = (unsigned char *)malloc(width * height * channels);

    if (img.data) {
        // Fill with gradient pattern
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int idx = (y * width + x) * channels;
                img.data[idx + 0] = (unsigned char)((x * 255) / width);      // R gradient
                img.data[idx + 1] = (unsigned char)((y * 255) / height);     // G gradient
                img.data[idx + 2] = 128;                                      // B constant
                if (channels == 4) {
                    img.data[idx + 3] = 255;                                  // A opaque
                }
            }
        }
    }

    return img;
}

// Create a slightly modified version of a test image
static struct llama_image create_modified_image(int width, int height, int channels, int noise_level) {
    struct llama_image img = create_test_image(width, height, channels);

    if (img.data) {
        // Add some noise
        for (int i = 0; i < width * height * channels; i++) {
            int val = img.data[i] + (rand() % (noise_level * 2 + 1)) - noise_level;
            img.data[i] = (unsigned char)(val < 0 ? 0 : (val > 255 ? 255 : val));
        }
    }

    return img;
}

// Compare generated image against reference
static int compare_to_reference(
    const struct llama_image * generated,
    const char * reference_path,
    const char * test_name
) {
    struct llama_image reference = llama_image_load(reference_path);
    if (reference.data == nullptr) {
        printf("SKIP: %s - reference not found at %s\n", test_name, reference_path);
        return 0;  // Skip if no reference
    }

    // Verify dimensions match
    if (generated->width != reference.width ||
        generated->height != reference.height ||
        generated->channels != reference.channels) {
        printf("FAIL: %s - dimension mismatch (gen: %dx%dx%d, ref: %dx%dx%d)\n",
               test_name,
               generated->width, generated->height, generated->channels,
               reference.width, reference.height, reference.channels);
        llama_image_free(&reference);
        return 1;
    }

    float psnr = llama_image_psnr(generated, &reference);
    float ssim = llama_image_ssim(generated, &reference);

    printf("  %s: PSNR=%.2f dB, SSIM=%.4f\n", test_name, psnr, ssim);

    llama_image_free(&reference);

    bool psnr_ok = (psnr >= MIN_PSNR) || std::isinf(psnr);  // inf means identical
    bool ssim_ok = ssim >= MIN_SSIM;

    if (!psnr_ok) {
        fprintf(stderr, "VISUAL FAIL: %s - PSNR %.2f dB below threshold %.2f dB\n",
                test_name, psnr, MIN_PSNR);
        return 1;
    }

    if (!ssim_ok) {
        fprintf(stderr, "VISUAL FAIL: %s - SSIM %.4f below threshold %.4f\n",
                test_name, ssim, MIN_SSIM);
        return 1;
    }

    VISUAL_TEST_PASS(test_name);
    return 0;
}

//
// Image comparison self-tests (no reference images needed)
//

// Test that comparing an image to itself gives perfect scores
static int test_image_comparison_self() {
    struct llama_image img = create_test_image(64, 64, 3);
    VISUAL_TEST_ASSERT(img.data != nullptr, "Failed to create test image");

    float psnr = llama_image_psnr(&img, &img);
    float ssim = llama_image_ssim(&img, &img);

    printf("  Self-comparison: PSNR=%.2f dB (inf expected), SSIM=%.4f (1.0 expected)\n", psnr, ssim);

    // Identical images should have PSNR=infinity and SSIM=1.0
    VISUAL_TEST_ASSERT(std::isinf(psnr) || psnr > 50.0f, "Identical images should have very high PSNR");
    VISUAL_TEST_ASSERT(ssim > 0.999f, "Identical images should have SSIM very close to 1.0");

    llama_image_free(&img);

    VISUAL_TEST_PASS("test_image_comparison_self");
    return 0;
}

// Test that comparing different images gives finite scores
static int test_image_comparison_different() {
    struct llama_image img1 = create_test_image(64, 64, 3);
    struct llama_image img2 = create_modified_image(64, 64, 3, 20);  // Add noise

    VISUAL_TEST_ASSERT(img1.data != nullptr, "Failed to create test image 1");
    VISUAL_TEST_ASSERT(img2.data != nullptr, "Failed to create test image 2");

    float psnr = llama_image_psnr(&img1, &img2);
    float ssim = llama_image_ssim(&img1, &img2);

    printf("  Different images: PSNR=%.2f dB, SSIM=%.4f\n", psnr, ssim);

    // Different images should have finite PSNR and SSIM < 1.0
    VISUAL_TEST_ASSERT(!std::isinf(psnr) && !std::isnan(psnr), "Different images should have finite PSNR");
    VISUAL_TEST_ASSERT(psnr > 0.0f, "PSNR should be positive");
    VISUAL_TEST_ASSERT(ssim < 1.0f && ssim > 0.0f, "SSIM should be between 0 and 1 for different images");

    llama_image_free(&img1);
    llama_image_free(&img2);

    VISUAL_TEST_PASS("test_image_comparison_different");
    return 0;
}

// Test null input handling
static int test_image_comparison_null() {
    struct llama_image img = create_test_image(64, 64, 3);
    VISUAL_TEST_ASSERT(img.data != nullptr, "Failed to create test image");

    float psnr_null1 = llama_image_psnr(nullptr, &img);
    float psnr_null2 = llama_image_psnr(&img, nullptr);
    float psnr_both = llama_image_psnr(nullptr, nullptr);

    float ssim_null1 = llama_image_ssim(nullptr, &img);
    float ssim_null2 = llama_image_ssim(&img, nullptr);
    float ssim_both = llama_image_ssim(nullptr, nullptr);

    // Null inputs should return 0.0 or NaN
    VISUAL_TEST_ASSERT(psnr_null1 == 0.0f || std::isnan(psnr_null1), "PSNR with null img1 should return 0 or NaN");
    VISUAL_TEST_ASSERT(psnr_null2 == 0.0f || std::isnan(psnr_null2), "PSNR with null img2 should return 0 or NaN");
    VISUAL_TEST_ASSERT(psnr_both == 0.0f || std::isnan(psnr_both), "PSNR with both null should return 0 or NaN");

    VISUAL_TEST_ASSERT(ssim_null1 == 0.0f || std::isnan(ssim_null1), "SSIM with null img1 should return 0 or NaN");
    VISUAL_TEST_ASSERT(ssim_null2 == 0.0f || std::isnan(ssim_null2), "SSIM with null img2 should return 0 or NaN");
    VISUAL_TEST_ASSERT(ssim_both == 0.0f || std::isnan(ssim_both), "SSIM with both null should return 0 or NaN");

    llama_image_free(&img);

    VISUAL_TEST_PASS("test_image_comparison_null");
    return 0;
}

//
// Scheduler determinism tests (no model required)
//

// Test that scheduler produces deterministic sigma schedules
static int test_scheduler_sigma_determinism() {
    struct llama_scheduler_params params = llama_scheduler_default_params();
    params.scheduler_type = LLAMA_SCHEDULER_EULER;

    // Create two scheduler contexts with same params
    struct llama_scheduler_ctx * ctx1 = llama_scheduler_create(params);
    struct llama_scheduler_ctx * ctx2 = llama_scheduler_create(params);

    VISUAL_TEST_ASSERT(ctx1 != nullptr, "Failed to create scheduler 1");
    VISUAL_TEST_ASSERT(ctx2 != nullptr, "Failed to create scheduler 2");

    // Set same number of timesteps
    int num_steps = 20;
    llama_scheduler_set_timesteps(ctx1, num_steps);
    llama_scheduler_set_timesteps(ctx2, num_steps);

    // Get sigmas from both
    int n_sigmas1, n_sigmas2;
    const float * sigmas1 = llama_scheduler_get_sigmas(ctx1, &n_sigmas1);
    const float * sigmas2 = llama_scheduler_get_sigmas(ctx2, &n_sigmas2);

    VISUAL_TEST_ASSERT(sigmas1 != nullptr, "Failed to get sigmas 1");
    VISUAL_TEST_ASSERT(sigmas2 != nullptr, "Failed to get sigmas 2");
    VISUAL_TEST_ASSERT(n_sigmas1 == n_sigmas2, "Sigma count mismatch");

    // Verify sigmas are identical
    bool sigmas_match = true;
    for (int i = 0; i < n_sigmas1; i++) {
        if (fabsf(sigmas1[i] - sigmas2[i]) > 1e-6f) {
            sigmas_match = false;
            printf("  Sigma mismatch at index %d: %.6f vs %.6f\n", i, sigmas1[i], sigmas2[i]);
            break;
        }
    }

    llama_scheduler_free(ctx1);
    llama_scheduler_free(ctx2);

    VISUAL_TEST_ASSERT(sigmas_match, "Sigma schedules should be identical");

    VISUAL_TEST_PASS("test_scheduler_sigma_determinism");
    return 0;
}

// Test that different schedulers produce characteristic patterns
static int test_scheduler_patterns() {
    struct llama_scheduler_params params = llama_scheduler_default_params();
    int num_steps = 20;

    // Test Euler scheduler
    params.scheduler_type = LLAMA_SCHEDULER_EULER;
    struct llama_scheduler_ctx * euler_ctx = llama_scheduler_create(params);
    VISUAL_TEST_ASSERT(euler_ctx != nullptr, "Failed to create Euler scheduler");
    llama_scheduler_set_timesteps(euler_ctx, num_steps);

    // Test DDIM scheduler
    params.scheduler_type = LLAMA_SCHEDULER_DDIM;
    struct llama_scheduler_ctx * ddim_ctx = llama_scheduler_create(params);
    VISUAL_TEST_ASSERT(ddim_ctx != nullptr, "Failed to create DDIM scheduler");
    llama_scheduler_set_timesteps(ddim_ctx, num_steps);

    // Get sigmas
    int n_euler, n_ddim;
    const float * euler_sigmas = llama_scheduler_get_sigmas(euler_ctx, &n_euler);
    const float * ddim_sigmas = llama_scheduler_get_sigmas(ddim_ctx, &n_ddim);

    VISUAL_TEST_ASSERT(euler_sigmas != nullptr, "Failed to get Euler sigmas");
    VISUAL_TEST_ASSERT(ddim_sigmas != nullptr, "Failed to get DDIM sigmas");

    // Both should have n_steps + 1 sigmas
    VISUAL_TEST_ASSERT(n_euler == num_steps + 1, "Euler should have num_steps + 1 sigmas");
    VISUAL_TEST_ASSERT(n_ddim == num_steps + 1, "DDIM should have num_steps + 1 sigmas");

    // Both should start with high sigma and end with 0
    VISUAL_TEST_ASSERT(euler_sigmas[0] > 0.0f, "Euler first sigma should be positive");
    VISUAL_TEST_ASSERT(ddim_sigmas[0] > 0.0f, "DDIM first sigma should be positive");
    VISUAL_TEST_ASSERT(fabsf(euler_sigmas[n_euler - 1]) < 1e-6f, "Euler last sigma should be ~0");
    VISUAL_TEST_ASSERT(fabsf(ddim_sigmas[n_ddim - 1]) < 1e-6f, "DDIM last sigma should be ~0");

    printf("  Euler sigma range: [%.4f, %.6f]\n", euler_sigmas[0], euler_sigmas[n_euler - 1]);
    printf("  DDIM sigma range: [%.4f, %.6f]\n", ddim_sigmas[0], ddim_sigmas[n_ddim - 1]);

    llama_scheduler_free(euler_ctx);
    llama_scheduler_free(ddim_ctx);

    VISUAL_TEST_PASS("test_scheduler_patterns");
    return 0;
}

// Test that scheduler timesteps are reproducible
static int test_scheduler_timestep_determinism() {
    struct llama_scheduler_params params = llama_scheduler_default_params();
    params.scheduler_type = LLAMA_SCHEDULER_DPM_SOLVER_PP;

    struct llama_scheduler_ctx * ctx1 = llama_scheduler_create(params);
    struct llama_scheduler_ctx * ctx2 = llama_scheduler_create(params);

    VISUAL_TEST_ASSERT(ctx1 != nullptr, "Failed to create scheduler 1");
    VISUAL_TEST_ASSERT(ctx2 != nullptr, "Failed to create scheduler 2");

    int num_steps = 15;
    llama_scheduler_set_timesteps(ctx1, num_steps);
    llama_scheduler_set_timesteps(ctx2, num_steps);

    // Verify all timesteps match
    bool timesteps_match = true;
    for (int i = 0; i < num_steps; i++) {
        int t1 = llama_scheduler_get_timestep(ctx1, i);
        int t2 = llama_scheduler_get_timestep(ctx2, i);
        if (t1 != t2) {
            timesteps_match = false;
            printf("  Timestep mismatch at step %d: %d vs %d\n", i, t1, t2);
            break;
        }
    }

    llama_scheduler_free(ctx1);
    llama_scheduler_free(ctx2);

    VISUAL_TEST_ASSERT(timesteps_match, "Timestep schedules should be identical");

    VISUAL_TEST_PASS("test_scheduler_timestep_determinism");
    return 0;
}

// Test flow matching scheduler determinism
static int test_flow_matching_determinism() {
    struct llama_scheduler_params params = llama_scheduler_default_params();
    params.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;
    params.shift = 3.0f;  // Typical FLUX shift

    struct llama_scheduler_ctx * ctx1 = llama_scheduler_create(params);
    struct llama_scheduler_ctx * ctx2 = llama_scheduler_create(params);

    VISUAL_TEST_ASSERT(ctx1 != nullptr, "Failed to create Flow Matching scheduler 1");
    VISUAL_TEST_ASSERT(ctx2 != nullptr, "Failed to create Flow Matching scheduler 2");

    int num_steps = 28;  // Typical FLUX step count
    llama_scheduler_set_timesteps(ctx1, num_steps);
    llama_scheduler_set_timesteps(ctx2, num_steps);

    // Verify sigmas match
    int n1, n2;
    const float * sigmas1 = llama_scheduler_get_sigmas(ctx1, &n1);
    const float * sigmas2 = llama_scheduler_get_sigmas(ctx2, &n2);

    VISUAL_TEST_ASSERT(n1 == n2, "Flow matching sigma count should match");

    bool match = true;
    for (int i = 0; i < n1; i++) {
        if (fabsf(sigmas1[i] - sigmas2[i]) > 1e-6f) {
            match = false;
            break;
        }
    }

    llama_scheduler_free(ctx1);
    llama_scheduler_free(ctx2);

    VISUAL_TEST_ASSERT(match, "Flow matching sigmas should be deterministic");

    VISUAL_TEST_PASS("test_flow_matching_determinism");
    return 0;
}

//
// Reference image tests (skipped if references not found)
//

// Placeholder for future model-based visual regression tests
static int test_reference_comparison_placeholder() {
    // This is a template for future tests that will compare against reference images
    // Currently just validates the infrastructure works

    struct llama_image test_img = create_test_image(128, 128, 3);
    VISUAL_TEST_ASSERT(test_img.data != nullptr, "Failed to create test image");

    // Try to compare against a non-existent reference (should skip gracefully)
    const char * reference_path = "tests/visual/references/nonexistent.png";
    int result = compare_to_reference(&test_img, reference_path, "placeholder_test");

    llama_image_free(&test_img);

    // result should be 0 (skipped, not failed)
    VISUAL_TEST_ASSERT(result == 0, "Missing reference should skip, not fail");

    VISUAL_TEST_PASS("test_reference_comparison_placeholder");
    return 0;
}

//
// Main test runner
//

int main(int argc, char ** argv) {
    (void)argc;
    (void)argv;

    printf("=== Visual Regression Tests ===\n\n");

    int failures = 0;

    printf("--- Image Comparison Tests ---\n");
    failures += test_image_comparison_self();
    failures += test_image_comparison_different();
    failures += test_image_comparison_null();

    printf("\n--- Scheduler Determinism Tests ---\n");
    failures += test_scheduler_sigma_determinism();
    failures += test_scheduler_patterns();
    failures += test_scheduler_timestep_determinism();
    failures += test_flow_matching_determinism();

    printf("\n--- Reference Image Tests ---\n");
    failures += test_reference_comparison_placeholder();

    printf("\n=== Test Summary ===\n");
    printf("Quality thresholds: PSNR >= %.1f dB, SSIM >= %.2f\n", MIN_PSNR, MIN_SSIM);

    if (failures == 0) {
        printf("All tests passed!\n");
        return 0;
    }
    printf("%d test(s) failed.\n", failures);
    return 1;
}
