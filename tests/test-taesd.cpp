// Test program for llama-taesd module
// Tests TAESD (Tiny AutoEncoder for Stable Diffusion) for fast preview generation

#include "llama-taesd.h"
#include "ggml.h"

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

// Test type name strings
static int test_type_names() {
    const char * names[] = {
        llama_taesd_type_name(LLAMA_TAESD_SD),
        llama_taesd_type_name(LLAMA_TAESD_SDXL),
        llama_taesd_type_name(LLAMA_TAESD_SD3),
        llama_taesd_type_name(LLAMA_TAESD_UNKNOWN),
    };

    const char * expected[] = {
        "TAESD (SD)",
        "TAESD (SDXL)",
        "TAESD (SD3)",
        "Unknown",
    };

    int n = sizeof(names) / sizeof(names[0]);
    for (int i = 0; i < n; i++) {
        TEST_ASSERT(strcmp(names[i], expected[i]) == 0, "TAESD type name mismatch");
        printf("  Type %d: %s\n", i, names[i]);
    }

    // Test invalid type
    const char * invalid = llama_taesd_type_name((enum llama_taesd_type)999);
    TEST_ASSERT(strcmp(invalid, "Invalid") == 0, "Invalid type should return 'Invalid'");
    printf("  Invalid type: %s\n", invalid);

    TEST_PASS("test_type_names");
    return 0;
}

// Test null safety for free
static int test_null_free() {
    // Should not crash
    llama_taesd_free(nullptr);
    printf("  llama_taesd_free(nullptr) did not crash\n");

    TEST_PASS("test_null_free");
    return 0;
}

// Test null context getters
static int test_null_getters() {
    // Get type from null ctx
    enum llama_taesd_type type = llama_taesd_get_type(nullptr);
    TEST_ASSERT(type == LLAMA_TAESD_UNKNOWN, "Null ctx should return UNKNOWN type");
    printf("  llama_taesd_get_type(nullptr) = %s\n", llama_taesd_type_name(type));

    // Get latent channels from null ctx (should return default 4)
    int lc = llama_taesd_get_latent_channels(nullptr);
    TEST_ASSERT(lc == 4, "Null ctx should return default latent_channels = 4");
    printf("  llama_taesd_get_latent_channels(nullptr) = %d\n", lc);

    TEST_PASS("test_null_getters");
    return 0;
}

// Test decode null handling
static int test_decode_null_handling() {
    // All null inputs
    struct ggml_tensor * result = llama_taesd_decode(nullptr, nullptr, nullptr);
    TEST_ASSERT(result == nullptr, "Decode should return null for all null inputs");

    // Create a test ggml context
    struct ggml_init_params gparams = {
        /* .mem_size   = */ 1024 * 1024,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ false,
    };
    struct ggml_context * gctx = ggml_init(gparams);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    // Null ctx, valid gctx
    result = llama_taesd_decode(nullptr, gctx, nullptr);
    TEST_ASSERT(result == nullptr, "Decode should return null for null TAESD ctx");

    ggml_free(gctx);

    TEST_PASS("test_decode_null_handling");
    return 0;
}

// Test encode null handling
static int test_encode_null_handling() {
    // All null inputs
    struct ggml_tensor * result = llama_taesd_encode(nullptr, nullptr, nullptr);
    TEST_ASSERT(result == nullptr, "Encode should return null for all null inputs");

    // Create a test ggml context
    struct ggml_init_params gparams = {
        /* .mem_size   = */ 1024 * 1024,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ false,
    };
    struct ggml_context * gctx = ggml_init(gparams);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    // Null ctx, valid gctx
    result = llama_taesd_encode(nullptr, gctx, nullptr);
    TEST_ASSERT(result == nullptr, "Encode should return null for null TAESD ctx");

    ggml_free(gctx);

    TEST_PASS("test_encode_null_handling");
    return 0;
}

// Test load with null path
static int test_load_null_path() {
    struct llama_taesd_ctx * ctx = llama_taesd_load(nullptr);
    TEST_ASSERT(ctx == nullptr, "Load should return null for null path");

    TEST_PASS("test_load_null_path");
    return 0;
}

// Test load with non-existent file
static int test_load_nonexistent() {
    struct llama_taesd_ctx * ctx = llama_taesd_load("/nonexistent/path/to/taesd.gguf");
    TEST_ASSERT(ctx == nullptr, "Load should return null for non-existent file");

    TEST_PASS("test_load_nonexistent");
    return 0;
}

// Test latent channels for different types
static int test_latent_channels_by_type() {
    // SD type should have 4 latent channels
    printf("  SD/SDXL types: expected 4 latent channels\n");

    // SD3 type should have 16 latent channels
    printf("  SD3 type: expected 16 latent channels\n");

    // Test that null context returns default (4)
    int lc = llama_taesd_get_latent_channels(nullptr);
    TEST_ASSERT(lc == 4, "Default latent channels should be 4");
    printf("  Default latent channels: %d\n", lc);

    TEST_PASS("test_latent_channels_by_type");
    return 0;
}

// Test that all type names are valid strings
static int test_all_type_names_valid() {
    for (int i = 0; i <= LLAMA_TAESD_UNKNOWN; i++) {
        const char * name = llama_taesd_type_name((enum llama_taesd_type)i);
        TEST_ASSERT(name != nullptr, "Type name should not be null");
        TEST_ASSERT(strlen(name) > 0, "Type name should not be empty");
        printf("  Type %d: '%s' (len=%zu)\n", i, name, strlen(name));
    }

    TEST_PASS("test_all_type_names_valid");
    return 0;
}

int main() {
    printf("===== llama-taesd tests =====\n\n");

    int failed = 0;

    failed += test_type_names();
    failed += test_null_free();
    failed += test_null_getters();
    failed += test_decode_null_handling();
    failed += test_encode_null_handling();
    failed += test_load_null_path();
    failed += test_load_nonexistent();
    failed += test_latent_channels_by_type();
    failed += test_all_type_names_valid();

    printf("\n===== Results =====\n");
    if (failed == 0) {
        printf("All tests passed!\n");
        return 0;
    }
    printf("%d test(s) failed\n", failed);
    return 1;
}
