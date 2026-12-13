// Test program for unified GGUF format support in llama-diffusion
// Tests unified model detection, loading, and default parameter handling

#include "llama-diffusion.h"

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

// Test llama_diffusion_is_unified_gguf() with null path -> false
static int test_is_unified_gguf_null_path() {
    bool result = llama_diffusion_is_unified_gguf(nullptr);
    TEST_ASSERT(result == false, "is_unified_gguf with null path should return false");

    TEST_PASS("test_is_unified_gguf_null_path");
    return 0;
}

// Test llama_diffusion_is_unified_gguf() with nonexistent file -> false
static int test_is_unified_gguf_nonexistent_file() {
    bool result = llama_diffusion_is_unified_gguf("/nonexistent/path/to/model.gguf");
    TEST_ASSERT(result == false, "is_unified_gguf with nonexistent file should return false");

    TEST_PASS("test_is_unified_gguf_nonexistent_file");
    return 0;
}

// Test llama_diffusion_load_unified() with null path -> nullptr
static int test_load_unified_null_path() {
    struct llama_diffusion_params params = llama_diffusion_default_params(LLAMA_DIFFUSION_SD15);
    struct llama_diffusion_ctx * ctx = llama_diffusion_load_unified(nullptr, params);
    TEST_ASSERT(ctx == nullptr, "load_unified with null path should return nullptr");

    TEST_PASS("test_load_unified_null_path");
    return 0;
}

// Test default params have unified_model_path == nullptr
static int test_default_params_unified_model_path() {
    // Test for all diffusion types
    enum llama_diffusion_type types[] = {
        LLAMA_DIFFUSION_SD15,
        LLAMA_DIFFUSION_SD20,
        LLAMA_DIFFUSION_SDXL,
        LLAMA_DIFFUSION_FLUX,
    };

    int n_types = sizeof(types) / sizeof(types[0]);

    for (int i = 0; i < n_types; i++) {
        struct llama_diffusion_params params = llama_diffusion_default_params(types[i]);
        TEST_ASSERT(params.unified_model_path == nullptr,
                   "Default params unified_model_path should be nullptr");
        printf("  Checked %s: unified_model_path == nullptr\n",
               llama_diffusion_type_name(types[i]));
    }

    TEST_PASS("test_default_params_unified_model_path");
    return 0;
}

// Test llama_diffusion_load_unified() with nonexistent file -> nullptr
static int test_load_unified_nonexistent_file() {
    struct llama_diffusion_params params = llama_diffusion_default_params(LLAMA_DIFFUSION_SD15);
    struct llama_diffusion_ctx * ctx = llama_diffusion_load_unified("/nonexistent/path/to/model.gguf", params);
    TEST_ASSERT(ctx == nullptr, "load_unified with nonexistent file should return nullptr");

    TEST_PASS("test_load_unified_nonexistent_file");
    return 0;
}

// Test that empty string path is handled correctly
static int test_is_unified_gguf_empty_path() {
    bool result = llama_diffusion_is_unified_gguf("");
    TEST_ASSERT(result == false, "is_unified_gguf with empty path should return false");

    TEST_PASS("test_is_unified_gguf_empty_path");
    return 0;
}

// Test load_unified with empty string path
static int test_load_unified_empty_path() {
    struct llama_diffusion_params params = llama_diffusion_default_params(LLAMA_DIFFUSION_SD15);
    struct llama_diffusion_ctx * ctx = llama_diffusion_load_unified("", params);
    TEST_ASSERT(ctx == nullptr, "load_unified with empty path should return nullptr");

    TEST_PASS("test_load_unified_empty_path");
    return 0;
}

int main(int argc, char ** argv) {
    (void)argc;
    (void)argv;

    printf("=== Llama Unified GGUF Format Tests ===\n\n");

    int failures = 0;

    // Null path handling tests
    failures += test_is_unified_gguf_null_path();
    failures += test_load_unified_null_path();

    // Nonexistent file handling tests
    failures += test_is_unified_gguf_nonexistent_file();
    failures += test_load_unified_nonexistent_file();

    // Empty path handling tests
    failures += test_is_unified_gguf_empty_path();
    failures += test_load_unified_empty_path();

    // Default params initialization test
    failures += test_default_params_unified_model_path();

    printf("\n=== Test Summary ===\n");
    if (failures == 0) {
        printf("All tests passed!\n");
        return 0;
    }
    printf("%d test(s) failed.\n", failures);
    return 1;
}
