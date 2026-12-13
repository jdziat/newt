// Test program for llama-controlnet module
// Tests ControlNet loading infrastructure for diffusion models

#include "llama-controlnet.h"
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
static int test_controlnet_null_path() {
    struct llama_controlnet_ctx * ctx = llama_controlnet_load(nullptr);
    TEST_ASSERT(ctx == nullptr, "Loading null path should return nullptr");

    TEST_PASS("test_controlnet_null_path");
    return 0;
}

// Test that loading nonexistent file returns null
static int test_controlnet_nonexistent() {
    struct llama_controlnet_ctx * ctx = llama_controlnet_load("/nonexistent/path/to/controlnet.gguf");
    TEST_ASSERT(ctx == nullptr, "Loading nonexistent file should return nullptr");

    TEST_PASS("test_controlnet_nonexistent");
    return 0;
}

// Test that freeing null does not crash
static int test_controlnet_free_null() {
    llama_controlnet_free(nullptr);  // Should not crash

    TEST_PASS("test_controlnet_free_null");
    return 0;
}

// Test getter functions with null context
static int test_controlnet_getters_null() {
    const char * name = llama_controlnet_get_name(nullptr);
    TEST_ASSERT(name == nullptr, "get_name with null should return nullptr");

    enum llama_controlnet_type type = llama_controlnet_get_type(nullptr);
    TEST_ASSERT(type == LLAMA_CONTROLNET_UNKNOWN, "get_type with null should return UNKNOWN");

    int num_blocks = llama_controlnet_get_num_blocks(nullptr);
    TEST_ASSERT(num_blocks == 0, "get_num_blocks with null should return 0");

    TEST_PASS("test_controlnet_getters_null");
    return 0;
}

// Test type name function
static int test_controlnet_type_names() {
    const char * name;

    name = llama_controlnet_type_name(LLAMA_CONTROLNET_CANNY);
    TEST_ASSERT(name != nullptr && strcmp(name, "canny") == 0,
                "CANNY type name should be 'canny'");

    name = llama_controlnet_type_name(LLAMA_CONTROLNET_DEPTH);
    TEST_ASSERT(name != nullptr && strcmp(name, "depth") == 0,
                "DEPTH type name should be 'depth'");

    name = llama_controlnet_type_name(LLAMA_CONTROLNET_POSE);
    TEST_ASSERT(name != nullptr && strcmp(name, "pose") == 0,
                "POSE type name should be 'pose'");

    name = llama_controlnet_type_name(LLAMA_CONTROLNET_NORMAL);
    TEST_ASSERT(name != nullptr && strcmp(name, "normal") == 0,
                "NORMAL type name should be 'normal'");

    name = llama_controlnet_type_name(LLAMA_CONTROLNET_MLSD);
    TEST_ASSERT(name != nullptr && strcmp(name, "mlsd") == 0,
                "MLSD type name should be 'mlsd'");

    name = llama_controlnet_type_name(LLAMA_CONTROLNET_SCRIBBLE);
    TEST_ASSERT(name != nullptr && strcmp(name, "scribble") == 0,
                "SCRIBBLE type name should be 'scribble'");

    name = llama_controlnet_type_name(LLAMA_CONTROLNET_SOFTEDGE);
    TEST_ASSERT(name != nullptr && strcmp(name, "softedge") == 0,
                "SOFTEDGE type name should be 'softedge'");

    name = llama_controlnet_type_name(LLAMA_CONTROLNET_SEG);
    TEST_ASSERT(name != nullptr && strcmp(name, "seg") == 0,
                "SEG type name should be 'seg'");

    name = llama_controlnet_type_name(LLAMA_CONTROLNET_TILE);
    TEST_ASSERT(name != nullptr && strcmp(name, "tile") == 0,
                "TILE type name should be 'tile'");

    name = llama_controlnet_type_name(LLAMA_CONTROLNET_UNKNOWN);
    TEST_ASSERT(name != nullptr && strcmp(name, "unknown") == 0,
                "UNKNOWN type name should be 'unknown'");

    // Test invalid type values
    name = llama_controlnet_type_name((enum llama_controlnet_type)-1);
    TEST_ASSERT(name != nullptr && strcmp(name, "unknown") == 0,
                "Invalid negative type should return 'unknown'");

    name = llama_controlnet_type_name((enum llama_controlnet_type)100);
    TEST_ASSERT(name != nullptr && strcmp(name, "unknown") == 0,
                "Invalid large type should return 'unknown'");

    TEST_PASS("test_controlnet_type_names");
    return 0;
}

// Test compute with null inputs returns error
static int test_controlnet_compute_null() {
    // Create a GGML context for testing
    struct ggml_init_params params = {
        /*.mem_size   = */ 4 * 1024 * 1024,  // 4 MB
        /*.mem_buffer = */ nullptr,
        /*.no_alloc   = */ false,
    };
    struct ggml_context * gctx = ggml_init(params);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    // Create dummy tensors
    struct ggml_tensor * control_image = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, 64, 64, 3, 1);
    struct ggml_tensor * latent = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, 8, 8, 4, 1);
    struct ggml_tensor * timestep = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 1);
    struct ggml_tensor * text_embed = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, 768, 77);

    // Test with null context
    int ret = llama_controlnet_compute(nullptr, latent, timestep, text_embed, control_image, 1.0f);
    TEST_ASSERT(ret != 0, "Compute with null context should return error");

    // Test with null latent
    ret = llama_controlnet_compute(
        (struct llama_controlnet_ctx *)1, nullptr, timestep, text_embed, control_image, 1.0f);
    TEST_ASSERT(ret != 0, "Compute with null latent should return error");

    // Test with null timestep
    ret = llama_controlnet_compute(
        (struct llama_controlnet_ctx *)1, latent, nullptr, text_embed, control_image, 1.0f);
    TEST_ASSERT(ret != 0, "Compute with null timestep should return error");

    // Test with null text_embed
    ret = llama_controlnet_compute(
        (struct llama_controlnet_ctx *)1, latent, timestep, nullptr, control_image, 1.0f);
    TEST_ASSERT(ret != 0, "Compute with null text_embed should return error");

    // Test with null control_image
    ret = llama_controlnet_compute(
        (struct llama_controlnet_ctx *)1, latent, timestep, text_embed, nullptr, 1.0f);
    TEST_ASSERT(ret != 0, "Compute with null control_image should return error");

    ggml_free(gctx);

    TEST_PASS("test_controlnet_compute_null");
    return 0;
}

// Test residual getters with null context
static int test_controlnet_residual_getters_null() {
    int num = llama_controlnet_get_num_residuals(nullptr);
    TEST_ASSERT(num == 0, "get_num_residuals with null should return 0");

    const float * data = llama_controlnet_get_residual_data(nullptr, 0);
    TEST_ASSERT(data == nullptr, "get_residual_data with null should return nullptr");

    int64_t ne0, ne1, ne2, ne3;
    llama_controlnet_get_residual_shape(nullptr, 0, &ne0, &ne1, &ne2, &ne3);
    TEST_ASSERT(ne0 == 0 && ne1 == 0 && ne2 == 0 && ne3 == 0,
                "get_residual_shape with null should zero all dims");

    TEST_PASS("test_controlnet_residual_getters_null");
    return 0;
}

// Test all ControlNet types are covered
static int test_controlnet_type_coverage() {
    // Verify we have names for all types from 0 to UNKNOWN
    for (int i = 0; i <= LLAMA_CONTROLNET_UNKNOWN; i++) {
        const char * name = llama_controlnet_type_name((enum llama_controlnet_type)i);
        TEST_ASSERT(name != nullptr, "All type indices should have a name");
        TEST_ASSERT(strlen(name) > 0, "Type names should not be empty");
    }

    TEST_PASS("test_controlnet_type_coverage");
    return 0;
}

int main(int argc, char ** argv) {
    (void)argc;
    (void)argv;

    printf("=== Llama ControlNet Tests ===\n\n");

    int failures = 0;

    failures += test_controlnet_null_path();
    failures += test_controlnet_nonexistent();
    failures += test_controlnet_free_null();
    failures += test_controlnet_getters_null();
    failures += test_controlnet_type_names();
    failures += test_controlnet_compute_null();
    failures += test_controlnet_residual_getters_null();
    failures += test_controlnet_type_coverage();

    printf("\n=== Test Summary ===\n");
    if (failures == 0) {
        printf("All tests passed!\n");
        return 0;
    }
    printf("%d test(s) failed.\n", failures);
    return 1;
}
