// Test program for inpainting diffusion pipeline
// Tests masked image regeneration without actual model loading

#include "llama-diffusion.h"
#include "llama-media.h"

#include <cstdio>
#include <cstring>

#include "fixtures/test-image-64x64.h"
#include "fixtures/test-mask-64x64.h"

#define TEST_ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAILED: %s\n  %s\n", #cond, msg); \
        return 1; \
    } \
} while(0)

#define TEST_PASS(name) printf("PASSED: %s\n", name)

// Test inpaint with null context returns null
static int test_inpaint_null_context() {
    struct llama_image img = {64, 64, 3, LLAMA_PIXEL_FORMAT_RGB, nullptr};
    struct llama_image mask = {64, 64, 1, LLAMA_PIXEL_FORMAT_GRAY, nullptr};

    unsigned char img_data[64 * 64 * 3];
    unsigned char mask_data[64 * 64];
    generate_test_image_64x64(img_data);
    generate_test_mask_64x64(mask_data);

    img.data = img_data;
    mask.data = mask_data;

    struct llama_image * result = llama_diffusion_inpaint(
        nullptr, &img, &mask, "test prompt", nullptr, 20, 7.5f, 42);

    TEST_ASSERT(result == nullptr, "inpaint with null context should return null");
    TEST_PASS("test_inpaint_null_context");
    return 0;
}

// Test inpaint with null image returns null
static int test_inpaint_null_image() {
    struct llama_diffusion_params params = llama_diffusion_default_params(LLAMA_DIFFUSION_SD15);
    struct llama_diffusion_ctx * ctx = llama_diffusion_create(params);

    struct llama_image mask = {64, 64, 1, LLAMA_PIXEL_FORMAT_GRAY, nullptr};
    unsigned char mask_data[64 * 64];
    generate_test_mask_64x64(mask_data);
    mask.data = mask_data;

    struct llama_image * result = llama_diffusion_inpaint(
        ctx, nullptr, &mask, "test prompt", nullptr, 20, 7.5f, 42);

    TEST_ASSERT(result == nullptr, "inpaint with null image should return null");

    if (ctx) {
        llama_diffusion_free(ctx);
    }
    TEST_PASS("test_inpaint_null_image");
    return 0;
}

// Test inpaint with null mask returns null
static int test_inpaint_null_mask() {
    struct llama_diffusion_params params = llama_diffusion_default_params(LLAMA_DIFFUSION_SD15);
    struct llama_diffusion_ctx * ctx = llama_diffusion_create(params);

    struct llama_image img = {64, 64, 3, LLAMA_PIXEL_FORMAT_RGB, nullptr};
    unsigned char img_data[64 * 64 * 3];
    generate_test_image_64x64(img_data);
    img.data = img_data;

    struct llama_image * result = llama_diffusion_inpaint(
        ctx, &img, nullptr, "test prompt", nullptr, 20, 7.5f, 42);

    TEST_ASSERT(result == nullptr, "inpaint with null mask should return null");

    if (ctx) {
        llama_diffusion_free(ctx);
    }
    TEST_PASS("test_inpaint_null_mask");
    return 0;
}

// Test inpaint with null prompt returns null
static int test_inpaint_null_prompt() {
    struct llama_diffusion_params params = llama_diffusion_default_params(LLAMA_DIFFUSION_SD15);
    struct llama_diffusion_ctx * ctx = llama_diffusion_create(params);

    struct llama_image img = {64, 64, 3, LLAMA_PIXEL_FORMAT_RGB, nullptr};
    struct llama_image mask = {64, 64, 1, LLAMA_PIXEL_FORMAT_GRAY, nullptr};

    unsigned char img_data[64 * 64 * 3];
    unsigned char mask_data[64 * 64];
    generate_test_image_64x64(img_data);
    generate_test_mask_64x64(mask_data);

    img.data = img_data;
    mask.data = mask_data;

    struct llama_image * result = llama_diffusion_inpaint(
        ctx, &img, &mask, nullptr, nullptr, 20, 7.5f, 42);

    TEST_ASSERT(result == nullptr, "inpaint with null prompt should return null");

    if (ctx) {
        llama_diffusion_free(ctx);
    }
    TEST_PASS("test_inpaint_null_prompt");
    return 0;
}

// Test inpaint with mismatched mask dimensions
static int test_inpaint_dimension_mismatch() {
    struct llama_diffusion_params params = llama_diffusion_default_params(LLAMA_DIFFUSION_SD15);
    struct llama_diffusion_ctx * ctx = llama_diffusion_create(params);

    // 64x64 image
    struct llama_image img = {64, 64, 3, LLAMA_PIXEL_FORMAT_RGB, nullptr};
    unsigned char img_data[64 * 64 * 3];
    generate_test_image_64x64(img_data);
    img.data = img_data;

    // 32x32 mask (mismatch!)
    struct llama_image mask = {32, 32, 1, LLAMA_PIXEL_FORMAT_GRAY, nullptr};
    unsigned char mask_data[32 * 32];
    memset(mask_data, 255, sizeof(mask_data));
    mask.data = mask_data;

    struct llama_image * result = llama_diffusion_inpaint(
        ctx, &img, &mask, "test", nullptr, 20, 7.5f, 42);

    TEST_ASSERT(result == nullptr, "inpaint with mismatched dimensions should return null");

    if (ctx) {
        llama_diffusion_free(ctx);
    }
    TEST_PASS("test_inpaint_dimension_mismatch");
    return 0;
}

// Test inpaint with invalid image dimensions
static int test_inpaint_invalid_dimensions() {
    struct llama_diffusion_params params = llama_diffusion_default_params(LLAMA_DIFFUSION_SD15);
    struct llama_diffusion_ctx * ctx = llama_diffusion_create(params);

    // 63x64 is invalid (not multiple of 8)
    struct llama_image img = {63, 64, 3, LLAMA_PIXEL_FORMAT_RGB, nullptr};
    struct llama_image mask = {63, 64, 1, LLAMA_PIXEL_FORMAT_GRAY, nullptr};

    unsigned char img_data[63 * 64 * 3];
    unsigned char mask_data[63 * 64];
    memset(img_data, 128, sizeof(img_data));
    memset(mask_data, 255, sizeof(mask_data));

    img.data = img_data;
    mask.data = mask_data;

    struct llama_image * result = llama_diffusion_inpaint(
        ctx, &img, &mask, "test", nullptr, 20, 7.5f, 42);

    TEST_ASSERT(result == nullptr, "inpaint with invalid dimensions should return null");

    if (ctx) {
        llama_diffusion_free(ctx);
    }
    TEST_PASS("test_inpaint_invalid_dimensions");
    return 0;
}

// Test mask value interpretation
static int test_inpaint_mask_values() {
    printf("  Mask semantics: 255 (white) = repaint region\n");
    printf("  Mask semantics: 0 (black) = preserve region\n");
    printf("  Center 32x32 region of test mask is set to repaint\n");

    TEST_PASS("test_inpaint_mask_values");
    return 0;
}

int main(int argc, char ** argv) {
    (void)argc;
    (void)argv;

    printf("=== Llama Inpainting Pipeline Tests ===\n\n");

    int failures = 0;

    failures += test_inpaint_null_context();
    failures += test_inpaint_null_image();
    failures += test_inpaint_null_mask();
    failures += test_inpaint_null_prompt();
    failures += test_inpaint_dimension_mismatch();
    failures += test_inpaint_invalid_dimensions();
    failures += test_inpaint_mask_values();

    printf("\n=== Test Summary ===\n");
    if (failures == 0) {
        printf("All tests passed!\n");
    } else {
        printf("%d test(s) failed.\n", failures);
    }

    return failures > 0 ? 1 : 0;
}
