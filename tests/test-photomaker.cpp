// Test program for llama-photomaker module
// Tests PhotoMaker identity-preserving generation support for diffusion models

#include "llama-photomaker.h"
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
static int test_photomaker_null_path() {
    struct llama_photomaker_ctx * ctx = llama_photomaker_load(nullptr);
    TEST_ASSERT(ctx == nullptr, "Loading null path should return nullptr");

    TEST_PASS("test_photomaker_null_path");
    return 0;
}

// Test that loading nonexistent file returns null
static int test_photomaker_nonexistent() {
    struct llama_photomaker_ctx * ctx = llama_photomaker_load("/nonexistent/path/to/photomaker.gguf");
    TEST_ASSERT(ctx == nullptr, "Loading nonexistent file should return nullptr");

    TEST_PASS("test_photomaker_nonexistent");
    return 0;
}

// Test that freeing null does not crash
static int test_photomaker_free_null() {
    llama_photomaker_free(nullptr);  // Should not crash

    TEST_PASS("test_photomaker_free_null");
    return 0;
}

// Test getter functions with null context
static int test_photomaker_getters_null() {
    enum llama_photomaker_type type = llama_photomaker_get_type(nullptr);
    TEST_ASSERT(type == LLAMA_PHOTOMAKER_UNKNOWN, "get_type with null should return UNKNOWN");

    int num_id_tokens = llama_photomaker_get_num_id_tokens(nullptr);
    TEST_ASSERT(num_id_tokens == 0, "get_num_id_tokens with null should return 0");

    TEST_PASS("test_photomaker_getters_null");
    return 0;
}

// Test type name function
static int test_photomaker_type_names() {
    const char * name;

    name = llama_photomaker_type_name(LLAMA_PHOTOMAKER_V1);
    TEST_ASSERT(name != nullptr && strcmp(name, "v1") == 0,
                "V1 type name should be 'v1'");

    name = llama_photomaker_type_name(LLAMA_PHOTOMAKER_V2);
    TEST_ASSERT(name != nullptr && strcmp(name, "v2") == 0,
                "V2 type name should be 'v2'");

    name = llama_photomaker_type_name(LLAMA_PHOTOMAKER_UNKNOWN);
    TEST_ASSERT(name != nullptr && strcmp(name, "unknown") == 0,
                "UNKNOWN type name should be 'unknown'");

    // Test invalid type values
    name = llama_photomaker_type_name((enum llama_photomaker_type)-1);
    TEST_ASSERT(name != nullptr && strcmp(name, "unknown") == 0,
                "Invalid negative type should return 'unknown'");

    name = llama_photomaker_type_name((enum llama_photomaker_type)100);
    TEST_ASSERT(name != nullptr && strcmp(name, "unknown") == 0,
                "Invalid large type should return 'unknown'");

    TEST_PASS("test_photomaker_type_names");
    return 0;
}

// Test all PhotoMaker types are covered
static int test_photomaker_type_coverage() {
    // Verify we have names for all types from 0 to UNKNOWN
    for (int i = 0; i <= LLAMA_PHOTOMAKER_UNKNOWN; i++) {
        const char * name = llama_photomaker_type_name((enum llama_photomaker_type)i);
        TEST_ASSERT(name != nullptr, "All type indices should have a name");
        TEST_ASSERT(strlen(name) > 0, "Type names should not be empty");
    }

    TEST_PASS("test_photomaker_type_coverage");
    return 0;
}

// Test encode_id with null inputs
static int test_photomaker_encode_id_null() {
    // Create a GGML context for testing
    struct ggml_init_params params = {
        /*.mem_size   = */ 4 * 1024 * 1024,  // 4 MB
        /*.mem_buffer = */ nullptr,
        /*.no_alloc   = */ false,
    };
    struct ggml_context * gctx = ggml_init(params);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    // Create dummy reference images
    struct ggml_tensor * ref_images[2];
    ref_images[0] = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 224, 224, 3);
    ref_images[1] = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 224, 224, 3);

    // Test with null context
    struct ggml_tensor * result = llama_photomaker_encode_id(
        nullptr, gctx, ref_images, 2);
    TEST_ASSERT(result == nullptr, "encode_id with null context should return nullptr");

    // Test with null ggml context
    result = llama_photomaker_encode_id(
        (struct llama_photomaker_ctx *)1, nullptr, ref_images, 2);
    TEST_ASSERT(result == nullptr, "encode_id with null gctx should return nullptr");

    // Test with null reference_images
    result = llama_photomaker_encode_id(
        (struct llama_photomaker_ctx *)1, gctx, nullptr, 2);
    TEST_ASSERT(result == nullptr, "encode_id with null reference_images should return nullptr");

    // Test with zero num_images
    result = llama_photomaker_encode_id(
        (struct llama_photomaker_ctx *)1, gctx, ref_images, 0);
    TEST_ASSERT(result == nullptr, "encode_id with zero num_images should return nullptr");

    // Test with negative num_images
    result = llama_photomaker_encode_id(
        (struct llama_photomaker_ctx *)1, gctx, ref_images, -1);
    TEST_ASSERT(result == nullptr, "encode_id with negative num_images should return nullptr");

    // Test with null element in reference_images
    struct ggml_tensor * ref_with_null[2];
    ref_with_null[0] = ref_images[0];
    ref_with_null[1] = nullptr;
    result = llama_photomaker_encode_id(
        (struct llama_photomaker_ctx *)1, gctx, ref_with_null, 2);
    TEST_ASSERT(result == nullptr, "encode_id with null element in reference_images should return nullptr");

    ggml_free(gctx);

    TEST_PASS("test_photomaker_encode_id_null");
    return 0;
}

// Test encode_id with invalid image dimensions
static int test_photomaker_encode_id_invalid_dims() {
    // Create a GGML context for testing
    struct ggml_init_params params = {
        /*.mem_size   = */ 2 * 1024 * 1024,  // 2 MB
        /*.mem_buffer = */ nullptr,
        /*.no_alloc   = */ false,
    };
    struct ggml_context * gctx = ggml_init(params);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    // Create images with wrong dimensions
    struct ggml_tensor * ref_1d[1];
    ref_1d[0] = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 224);

    struct ggml_tensor * ref_2d[1];
    ref_2d[0] = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, 224, 224);

    // Test with 1D image (invalid)
    struct ggml_tensor * result = llama_photomaker_encode_id(
        (struct llama_photomaker_ctx *)1, gctx, ref_1d, 1);
    TEST_ASSERT(result == nullptr, "encode_id with 1D image should return nullptr");

    // Test with 2D image (invalid)
    result = llama_photomaker_encode_id(
        (struct llama_photomaker_ctx *)1, gctx, ref_2d, 1);
    TEST_ASSERT(result == nullptr, "encode_id with 2D image should return nullptr");

    ggml_free(gctx);

    TEST_PASS("test_photomaker_encode_id_invalid_dims");
    return 0;
}

// Test fuse_embeddings with null inputs
static int test_photomaker_fuse_embeddings_null() {
    // Create a GGML context for testing
    struct ggml_init_params params = {
        /*.mem_size   = */ 2 * 1024 * 1024,  // 2 MB
        /*.mem_buffer = */ nullptr,
        /*.no_alloc   = */ false,
    };
    struct ggml_context * gctx = ggml_init(params);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    // Create dummy embeddings
    struct ggml_tensor * text_embed = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, 768, 77);
    struct ggml_tensor * id_embed = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, 768, 4);

    // Test with null context
    struct ggml_tensor * result = llama_photomaker_fuse_embeddings(
        nullptr, gctx, text_embed, id_embed, 0.8f);
    TEST_ASSERT(result == nullptr, "fuse_embeddings with null context should return nullptr");

    // Test with null ggml context
    result = llama_photomaker_fuse_embeddings(
        (struct llama_photomaker_ctx *)1, nullptr, text_embed, id_embed, 0.8f);
    TEST_ASSERT(result == nullptr, "fuse_embeddings with null gctx should return nullptr");

    // Test with null text_embed
    result = llama_photomaker_fuse_embeddings(
        (struct llama_photomaker_ctx *)1, gctx, nullptr, id_embed, 0.8f);
    TEST_ASSERT(result == nullptr, "fuse_embeddings with null text_embed should return nullptr");

    // Test with null id_embed
    result = llama_photomaker_fuse_embeddings(
        (struct llama_photomaker_ctx *)1, gctx, text_embed, nullptr, 0.8f);
    TEST_ASSERT(result == nullptr, "fuse_embeddings with null id_embed should return nullptr");

    ggml_free(gctx);

    TEST_PASS("test_photomaker_fuse_embeddings_null");
    return 0;
}

// Test fuse_embeddings with invalid dimensions
static int test_photomaker_fuse_embeddings_invalid_dims() {
    // Create a GGML context for testing
    struct ggml_init_params params = {
        /*.mem_size   = */ 2 * 1024 * 1024,  // 2 MB
        /*.mem_buffer = */ nullptr,
        /*.no_alloc   = */ false,
    };
    struct ggml_context * gctx = ggml_init(params);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    // Create embeddings with wrong dimensions
    struct ggml_tensor * text_embed_1d = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 768);
    struct ggml_tensor * id_embed_1d = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 768);
    struct ggml_tensor * text_embed_2d = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, 768, 77);
    struct ggml_tensor * id_embed_2d = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, 768, 4);

    // Test with 1D text_embed (invalid)
    struct ggml_tensor * result = llama_photomaker_fuse_embeddings(
        (struct llama_photomaker_ctx *)1, gctx, text_embed_1d, id_embed_2d, 0.8f);
    TEST_ASSERT(result == nullptr, "fuse_embeddings with 1D text_embed should return nullptr");

    // Test with 1D id_embed (invalid)
    result = llama_photomaker_fuse_embeddings(
        (struct llama_photomaker_ctx *)1, gctx, text_embed_2d, id_embed_1d, 0.8f);
    TEST_ASSERT(result == nullptr, "fuse_embeddings with 1D id_embed should return nullptr");

    ggml_free(gctx);

    TEST_PASS("test_photomaker_fuse_embeddings_invalid_dims");
    return 0;
}

int main(int argc, char ** argv) {
    (void)argc;
    (void)argv;

    printf("=== Llama PhotoMaker Tests ===\n\n");

    int failures = 0;

    failures += test_photomaker_null_path();
    failures += test_photomaker_nonexistent();
    failures += test_photomaker_free_null();
    failures += test_photomaker_getters_null();
    failures += test_photomaker_type_names();
    failures += test_photomaker_type_coverage();
    failures += test_photomaker_encode_id_null();
    failures += test_photomaker_encode_id_invalid_dims();
    failures += test_photomaker_fuse_embeddings_null();
    failures += test_photomaker_fuse_embeddings_invalid_dims();

    printf("\n=== Test Summary ===\n");
    if (failures == 0) {
        printf("All tests passed!\n");
        return 0;
    }
    printf("%d test(s) failed.\n", failures);
    return 1;
}
