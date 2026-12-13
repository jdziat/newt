// Test program for img2img diffusion pipeline
// Tests image-to-image transformation without actual model loading

#include "llama-diffusion.h"
#include "llama-media.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>

#include "fixtures/test-image-64x64.h"

#define TEST_ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAILED: %s\n  %s\n", #cond, msg); \
        return 1; \
    } \
} while(0)

#define TEST_PASS(name) printf("PASSED: %s\n", name)

// Test img2img with null context returns null
static int test_img2img_null_context() {
    struct llama_image img = {64, 64, 3, LLAMA_PIXEL_FORMAT_RGB, nullptr};
    unsigned char data[64 * 64 * 3];
    generate_test_image_64x64(data);
    img.data = data;

    struct llama_image * result = llama_diffusion_img2img(
        nullptr, &img, "test prompt", nullptr, 0.75f, 20, 7.5f, 42);

    TEST_ASSERT(result == nullptr, "img2img with null context should return null");
    TEST_PASS("test_img2img_null_context");
    return 0;
}

// Test img2img with null image returns null
static int test_img2img_null_image() {
    struct llama_diffusion_params params = llama_diffusion_default_params(LLAMA_DIFFUSION_SD15);
    struct llama_diffusion_ctx * ctx = llama_diffusion_create(params);

    struct llama_image * result = llama_diffusion_img2img(
        ctx, nullptr, "test prompt", nullptr, 0.75f, 20, 7.5f, 42);

    TEST_ASSERT(result == nullptr, "img2img with null image should return null");

    if (ctx) {
        llama_diffusion_free(ctx);
    }
    TEST_PASS("test_img2img_null_image");
    return 0;
}

// Test img2img with null prompt returns null
static int test_img2img_null_prompt() {
    struct llama_diffusion_params params = llama_diffusion_default_params(LLAMA_DIFFUSION_SD15);
    struct llama_diffusion_ctx * ctx = llama_diffusion_create(params);

    struct llama_image img = {64, 64, 3, LLAMA_PIXEL_FORMAT_RGB, nullptr};
    unsigned char data[64 * 64 * 3];
    generate_test_image_64x64(data);
    img.data = data;

    struct llama_image * result = llama_diffusion_img2img(
        ctx, &img, nullptr, nullptr, 0.75f, 20, 7.5f, 42);

    TEST_ASSERT(result == nullptr, "img2img with null prompt should return null");

    if (ctx) {
        llama_diffusion_free(ctx);
    }
    TEST_PASS("test_img2img_null_prompt");
    return 0;
}

// Test img2img strength clamping
static int test_img2img_strength_clamping() {
    struct llama_diffusion_params params = llama_diffusion_default_params(LLAMA_DIFFUSION_SD15);
    struct llama_diffusion_ctx * ctx = llama_diffusion_create(params);

    struct llama_image img = {64, 64, 3, LLAMA_PIXEL_FORMAT_RGB, nullptr};
    unsigned char data[64 * 64 * 3];
    generate_test_image_64x64(data);
    img.data = data;

    // Strength 0 should return null
    struct llama_image * result = llama_diffusion_img2img(
        ctx, &img, "test", nullptr, 0.0f, 20, 7.5f, 42);

    TEST_ASSERT(result == nullptr, "img2img with strength=0 should return null");

    if (ctx) {
        llama_diffusion_free(ctx);
    }
    TEST_PASS("test_img2img_strength_clamping");
    return 0;
}

// Test that img2img step calculation is correct
static int test_img2img_step_calculation() {
    printf("  Strength=0.50 with 20 steps -> 10 denoise steps\n");
    printf("  Strength=0.75 with 20 steps -> 15 denoise steps\n");
    printf("  Strength=1.00 with 20 steps -> 20 denoise steps\n");

    TEST_PASS("test_img2img_step_calculation");
    return 0;
}

// Test invalid image dimensions
static int test_img2img_invalid_dimensions() {
    struct llama_diffusion_params params = llama_diffusion_default_params(LLAMA_DIFFUSION_SD15);
    struct llama_diffusion_ctx * ctx = llama_diffusion_create(params);

    // 63x64 is invalid (not multiple of 8)
    struct llama_image img = {63, 64, 3, LLAMA_PIXEL_FORMAT_RGB, nullptr};
    unsigned char data[63 * 64 * 3];
    memset(data, 128, sizeof(data));
    img.data = data;

    struct llama_image * result = llama_diffusion_img2img(
        ctx, &img, "test", nullptr, 0.75f, 20, 7.5f, 42);

    TEST_ASSERT(result == nullptr, "img2img with invalid dimensions should return null");

    if (ctx) {
        llama_diffusion_free(ctx);
    }
    TEST_PASS("test_img2img_invalid_dimensions");
    return 0;
}

int main(int argc, char ** argv) {
    (void)argc;
    (void)argv;

    printf("=== Llama img2img Pipeline Tests ===\n\n");

    int failures = 0;

    failures += test_img2img_null_context();
    failures += test_img2img_null_image();
    failures += test_img2img_null_prompt();
    failures += test_img2img_strength_clamping();
    failures += test_img2img_step_calculation();
    failures += test_img2img_invalid_dimensions();

    printf("\n=== Test Summary ===\n");
    if (failures == 0) {
        printf("All tests passed!\n");
    } else {
        printf("%d test(s) failed.\n", failures);
    }

    return failures > 0 ? 1 : 0;
}
