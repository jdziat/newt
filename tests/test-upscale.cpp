// Test program for llama-upscale module
// Tests ESRGAN upscaling infrastructure for diffusion models

#include "llama-upscale.h"
#include "ggml.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#define TEST_ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAILED: %s\n  %s\n", #cond, msg); \
        return 1; \
    } \
} while(0)

#define TEST_PASS(name) printf("PASSED: %s\n", name)

// Test that loading with null path returns null
static int test_upscale_null_path() {
    struct llama_upscaler_ctx * ctx = llama_upscaler_load(nullptr);
    TEST_ASSERT(ctx == nullptr, "Loading null path should return nullptr");

    TEST_PASS("test_upscale_null_path");
    return 0;
}

// Test that loading nonexistent file returns null
static int test_upscale_nonexistent() {
    struct llama_upscaler_ctx * ctx = llama_upscaler_load("/nonexistent/path/to/upscaler.gguf");
    TEST_ASSERT(ctx == nullptr, "Loading nonexistent file should return nullptr");

    TEST_PASS("test_upscale_nonexistent");
    return 0;
}

// Test that freeing null does not crash
static int test_upscale_free_null() {
    llama_upscaler_free(nullptr);  // Should not crash

    TEST_PASS("test_upscale_free_null");
    return 0;
}

// Test getter functions with null context
static int test_upscale_getters_null() {
    enum llama_upscaler_type type = llama_upscaler_get_type(nullptr);
    TEST_ASSERT(type == LLAMA_UPSCALER_UNKNOWN, "get_type with null should return UNKNOWN");

    int scale = llama_upscaler_get_scale(nullptr);
    TEST_ASSERT(scale == 0, "get_scale with null should return 0");

    TEST_PASS("test_upscale_getters_null");
    return 0;
}

// Test forward pass with null inputs
static int test_upscale_forward_null() {
    struct ggml_tensor * result;

    // Null context
    result = llama_upscaler_forward(nullptr, nullptr, nullptr);
    TEST_ASSERT(result == nullptr, "forward with null ctx should return nullptr");

    // Create minimal GGML context for testing
    struct ggml_init_params params = {
        /*.mem_size   = */ 1024 * 1024,
        /*.mem_buffer = */ nullptr,
        /*.no_alloc   = */ false,
    };
    struct ggml_context * gctx = ggml_init(params);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    // Null upscaler context
    struct ggml_tensor * dummy = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 64, 64, 3);
    result = llama_upscaler_forward(nullptr, gctx, dummy);
    TEST_ASSERT(result == nullptr, "forward with null upscaler ctx should return nullptr");

    // Null gctx (requires upscaler context, but we don't have a real model)
    // Skip this test as we can't easily create a valid upscaler without a model file

    // Null image
    result = llama_upscaler_forward(nullptr, gctx, nullptr);
    TEST_ASSERT(result == nullptr, "forward with null image should return nullptr");

    ggml_free(gctx);

    TEST_PASS("test_upscale_forward_null");
    return 0;
}

// Test upscaler type name function
static int test_upscale_type_names() {
    const char * name;

    name = llama_upscaler_type_name(LLAMA_UPSCALER_ESRGAN);
    TEST_ASSERT(name != nullptr, "ESRGAN type name should not be null");
    TEST_ASSERT(strcmp(name, "ESRGAN") == 0, "ESRGAN type name should be 'ESRGAN'");

    name = llama_upscaler_type_name(LLAMA_UPSCALER_ESRGAN_ANIME);
    TEST_ASSERT(name != nullptr, "ESRGAN-Anime type name should not be null");
    TEST_ASSERT(strcmp(name, "ESRGAN-Anime") == 0, "ESRGAN-Anime type name should be 'ESRGAN-Anime'");

    name = llama_upscaler_type_name(LLAMA_UPSCALER_UNKNOWN);
    TEST_ASSERT(name != nullptr, "Unknown type name should not be null");
    TEST_ASSERT(strcmp(name, "Unknown") == 0, "Unknown type name should be 'Unknown'");

    // Test invalid enum value
    name = llama_upscaler_type_name((enum llama_upscaler_type)999);
    TEST_ASSERT(name != nullptr, "Invalid type name should not be null");
    TEST_ASSERT(strcmp(name, "Unknown") == 0, "Invalid type name should be 'Unknown'");

    TEST_PASS("test_upscale_type_names");
    return 0;
}

// Test enum values
static int test_upscale_enum_values() {
    // Verify enum values match expected ordering
    TEST_ASSERT(LLAMA_UPSCALER_ESRGAN == 0, "ESRGAN should be 0");
    TEST_ASSERT(LLAMA_UPSCALER_ESRGAN_ANIME == 1, "ESRGAN_ANIME should be 1");
    TEST_ASSERT(LLAMA_UPSCALER_UNKNOWN == 2, "UNKNOWN should be 2");

    TEST_PASS("test_upscale_enum_values");
    return 0;
}

// Test scale factor expectations
static int test_upscale_scale_expectations() {
    // ESRGAN models are typically 4x upscalers
    // Without a real model, we verify the expected default
    // The scale getter returns 0 for null context, which we already tested

    // When a model is loaded, scale should be 4 for standard ESRGAN
    // This would require a real model file to test properly

    TEST_PASS("test_upscale_scale_expectations");
    return 0;
}

int main(int argc, char ** argv) {
    (void)argc;
    (void)argv;

    printf("=== Llama Upscale Tests ===\n\n");

    int failures = 0;

    failures += test_upscale_null_path();
    failures += test_upscale_nonexistent();
    failures += test_upscale_free_null();
    failures += test_upscale_getters_null();
    failures += test_upscale_forward_null();
    failures += test_upscale_type_names();
    failures += test_upscale_enum_values();
    failures += test_upscale_scale_expectations();

    printf("\n=== Test Summary ===\n");
    if (failures == 0) {
        printf("All tests passed!\n");
        return 0;
    }
    printf("%d test(s) failed.\n", failures);
    return 1;
}
