// Test file for llama-text-encoder
//
// Tests the text encoder implementations for Stable Diffusion models:
// - CLIP text encoder (SD1.5/SD2.x/SDXL)
// - T5 encoder adapter (FLUX/SD3)
// - Dual encoder support (SDXL)

#include "llama-text-encoder.h"
#include "ggml.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cassert>
#include <cmath>
#include <vector>

//
// Test utilities
//

static int tests_passed = 0;
static int tests_failed = 0;

#define TEST(name) \
    do { \
        printf("Testing %s... ", name); \
        fflush(stdout); \
    } while (0)

#define TEST_PASS() \
    do { \
        printf("PASSED\n"); \
        tests_passed++; \
    } while (0)

#define TEST_FAIL(msg) \
    do { \
        printf("FAILED: %s\n", msg); \
        tests_failed++; \
    } while (0)

#define ASSERT_TRUE(cond, msg) \
    do { \
        if (!(cond)) { \
            TEST_FAIL(msg); \
            return false; \
        } \
    } while (0)

#define ASSERT_EQ(a, b, msg) \
    do { \
        if ((a) != (b)) { \
            TEST_FAIL(msg); \
            return false; \
        } \
    } while (0)

#define ASSERT_NEAR(a, b, tol, msg) \
    do { \
        if (fabs((a) - (b)) > (tol)) { \
            TEST_FAIL(msg); \
            return false; \
        } \
    } while (0)

//
// Test: Default parameters
//

static bool test_default_params() {
    TEST("default parameters");

    // CLIP-L (SD 1.5)
    {
        auto params = llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_CLIP_L);
        ASSERT_EQ(params.type, LLAMA_TEXT_ENCODER_CLIP_L, "type should be CLIP_L");
        ASSERT_EQ(params.vocab_size, 49408, "vocab_size should be 49408");
        ASSERT_EQ(params.max_position, 77, "max_position should be 77");
        ASSERT_EQ(params.hidden_size, 768, "hidden_size should be 768");
        ASSERT_EQ(params.intermediate_size, 3072, "intermediate_size should be 3072");
        ASSERT_EQ(params.num_heads, 12, "num_heads should be 12");
        ASSERT_EQ(params.num_layers, 12, "num_layers should be 12");
    }

    // CLIP-H (SD 2.x)
    {
        auto params = llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_CLIP_H);
        ASSERT_EQ(params.type, LLAMA_TEXT_ENCODER_CLIP_H, "type should be CLIP_H");
        ASSERT_EQ(params.hidden_size, 1024, "hidden_size should be 1024");
        ASSERT_EQ(params.intermediate_size, 4096, "intermediate_size should be 4096");
        ASSERT_EQ(params.num_heads, 16, "num_heads should be 16");
        ASSERT_EQ(params.num_layers, 24, "num_layers should be 24");
    }

    // CLIP-G (SDXL)
    {
        auto params = llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_CLIP_G);
        ASSERT_EQ(params.type, LLAMA_TEXT_ENCODER_CLIP_G, "type should be CLIP_G");
        ASSERT_EQ(params.hidden_size, 1280, "hidden_size should be 1280");
        ASSERT_EQ(params.intermediate_size, 5120, "intermediate_size should be 5120");
        ASSERT_EQ(params.num_heads, 20, "num_heads should be 20");
        ASSERT_EQ(params.num_layers, 32, "num_layers should be 32");
    }

    // T5-XXL
    {
        auto params = llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_T5_XXL);
        ASSERT_EQ(params.type, LLAMA_TEXT_ENCODER_T5_XXL, "type should be T5_XXL");
        ASSERT_EQ(params.vocab_size, 32128, "vocab_size should be 32128");
        ASSERT_EQ(params.max_position, 512, "max_position should be 512");
        ASSERT_EQ(params.hidden_size, 4096, "hidden_size should be 4096");
        ASSERT_EQ(params.num_heads, 64, "num_heads should be 64");
        ASSERT_EQ(params.num_layers, 24, "num_layers should be 24");
    }

    TEST_PASS();
    return true;
}

//
// Test: Type names
//

static bool test_type_names() {
    TEST("type names");

    ASSERT_TRUE(strcmp(llama_text_encoder_type_name(LLAMA_TEXT_ENCODER_CLIP_L), "CLIP-L (ViT-L/14)") == 0,
        "CLIP_L name mismatch");
    ASSERT_TRUE(strcmp(llama_text_encoder_type_name(LLAMA_TEXT_ENCODER_CLIP_H), "CLIP-H (ViT-H/14)") == 0,
        "CLIP_H name mismatch");
    ASSERT_TRUE(strcmp(llama_text_encoder_type_name(LLAMA_TEXT_ENCODER_CLIP_G), "CLIP-G (ViT-bigG/14)") == 0,
        "CLIP_G name mismatch");
    ASSERT_TRUE(strcmp(llama_text_encoder_type_name(LLAMA_TEXT_ENCODER_T5_XXL), "T5-XXL") == 0,
        "T5_XXL name mismatch");
    ASSERT_TRUE(strcmp(llama_text_encoder_type_name(LLAMA_TEXT_ENCODER_SDXL_DUAL), "SDXL Dual (CLIP-L + CLIP-G)") == 0,
        "SDXL_DUAL name mismatch");

    TEST_PASS();
    return true;
}

//
// Test: Context creation and destruction
//

static bool test_context_lifecycle() {
    TEST("context lifecycle");

    // Create CLIP-L context
    auto params = llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_CLIP_L);
    auto * ctx = llama_text_encoder_create(params);
    ASSERT_TRUE(ctx != nullptr, "failed to create context");

    // Verify parameters
    auto retrieved_params = llama_text_encoder_get_params(ctx);
    ASSERT_EQ(retrieved_params.type, LLAMA_TEXT_ENCODER_CLIP_L, "type mismatch");
    ASSERT_EQ(retrieved_params.hidden_size, 768, "hidden_size mismatch");

    // Verify utility functions
    ASSERT_EQ(llama_text_encoder_get_hidden_size(ctx), 768, "get_hidden_size mismatch");
    ASSERT_EQ(llama_text_encoder_get_max_position(ctx), 77, "get_max_position mismatch");
    ASSERT_EQ(llama_text_encoder_get_num_layers(ctx), 12, "get_num_layers mismatch");
    ASSERT_TRUE(!llama_text_encoder_is_causal(ctx), "CLIP should be non-causal");

    // Free context
    llama_text_encoder_free(ctx);

    // Create SDXL dual context
    params = llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_SDXL_DUAL);
    ctx = llama_text_encoder_create(params);
    ASSERT_TRUE(ctx != nullptr, "failed to create SDXL dual context");

    llama_text_encoder_free(ctx);

    TEST_PASS();
    return true;
}

//
// Test: Null handling
//

static bool test_null_handling() {
    TEST("null handling");

    // NULL context should return defaults
    ASSERT_EQ(llama_text_encoder_get_hidden_size(nullptr), 768, "null ctx should return default hidden_size");
    ASSERT_EQ(llama_text_encoder_get_max_position(nullptr), 77, "null ctx should return default max_position");
    ASSERT_EQ(llama_text_encoder_get_num_layers(nullptr), 12, "null ctx should return default num_layers");
    ASSERT_TRUE(!llama_text_encoder_is_causal(nullptr), "null ctx should return false for is_causal");

    // NULL path should return nullptr
    auto * ctx = llama_text_encoder_load(nullptr);
    ASSERT_TRUE(ctx == nullptr, "load with NULL path should return nullptr");

    // Free NULL should be safe
    llama_text_encoder_free(nullptr);

    TEST_PASS();
    return true;
}

//
// Test: Encoding (with mock tokens)
//

static bool test_encoding_basic() {
    TEST("encoding basic");

    // Create context
    auto params = llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_CLIP_L);
    auto * ctx = llama_text_encoder_create(params);
    ASSERT_TRUE(ctx != nullptr, "failed to create context");

    // Create GGML context for computation
    struct ggml_init_params ggml_params = {
        /*.mem_size   =*/ 64 * 1024 * 1024,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    struct ggml_context * gctx = ggml_init(ggml_params);
    ASSERT_TRUE(gctx != nullptr, "failed to create GGML context");

    // Create mock tokens
    std::vector<int32_t> tokens = {49406, 1234, 5678, 49407};  // BOS, token, token, EOS

    // Note: This will fail with uninitialized weights, but we're testing the API
    // In a real scenario, weights would be loaded from a GGUF file
    auto output = llama_text_encoder_encode(ctx, gctx, tokens.data(), (int)tokens.size());
    (void)output;  // Output will be null because weights are not initialized

    // The function should not crash even without initialized weights

    ggml_free(gctx);
    llama_text_encoder_free(ctx);

    TEST_PASS();
    return true;
}

//
// Test: Dual encoder concatenation
//

static bool test_dual_encoder_concat() {
    TEST("dual encoder concatenation");

    // Create GGML context
    struct ggml_init_params ggml_params = {
        /*.mem_size   =*/ 16 * 1024 * 1024,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    struct ggml_context * gctx = ggml_init(ggml_params);
    ASSERT_TRUE(gctx != nullptr, "failed to create GGML context");

    // Create mock hidden states
    int seq_len = 77;
    int clip_l_dim = 768;
    int clip_g_dim = 1280;

    struct ggml_tensor * clip_l_hidden = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, clip_l_dim, seq_len);
    struct ggml_tensor * clip_g_hidden = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, clip_g_dim, seq_len);

    ASSERT_TRUE(clip_l_hidden != nullptr, "failed to create CLIP-L tensor");
    ASSERT_TRUE(clip_g_hidden != nullptr, "failed to create CLIP-G tensor");

    // Initialize with dummy data
    float * l_data = (float *)clip_l_hidden->data;
    float * g_data = (float *)clip_g_hidden->data;
    for (int i = 0; i < seq_len * clip_l_dim; i++) l_data[i] = 1.0f;
    for (int i = 0; i < seq_len * clip_g_dim; i++) g_data[i] = 2.0f;

    // Concatenate
    struct ggml_tensor * concat = llama_text_encoder_concat_dual(gctx, clip_l_hidden, clip_g_hidden);
    ASSERT_TRUE(concat != nullptr, "concat_dual returned nullptr");

    // Verify dimensions (GGML uses column-major, so ne[0]=hidden, ne[1]=seq_len)
    ASSERT_EQ(concat->ne[0], clip_l_dim + clip_g_dim, "concat dim[0] should be 2048");
    ASSERT_EQ(concat->ne[1], (int64_t)seq_len, "concat dim[1] should be seq_len");

    // Test pooled concatenation
    struct ggml_tensor * clip_l_pooled = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, clip_l_dim);
    struct ggml_tensor * clip_g_pooled = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, clip_g_dim);

    struct ggml_tensor * pooled_concat = llama_text_encoder_concat_pooled(gctx, clip_l_pooled, clip_g_pooled);
    ASSERT_TRUE(pooled_concat != nullptr, "concat_pooled returned nullptr");
    ASSERT_EQ(pooled_concat->ne[0], clip_l_dim + clip_g_dim, "pooled concat should have 2048 dims");

    ggml_free(gctx);

    TEST_PASS();
    return true;
}

//
// Test: Input validation
//

static bool test_input_validation() {
    TEST("input validation");

    auto params = llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_CLIP_L);
    auto * ctx = llama_text_encoder_create(params);
    ASSERT_TRUE(ctx != nullptr, "failed to create context");

    struct ggml_init_params ggml_params = {
        /*.mem_size   =*/ 16 * 1024 * 1024,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    struct ggml_context * gctx = ggml_init(ggml_params);

    // Test with null tokens
    auto output = llama_text_encoder_encode(ctx, gctx, nullptr, 10);
    ASSERT_TRUE(output.last_hidden_state == nullptr, "should fail with null tokens");

    // Test with zero tokens
    std::vector<int32_t> tokens = {49406};
    output = llama_text_encoder_encode(ctx, gctx, tokens.data(), 0);
    ASSERT_TRUE(output.last_hidden_state == nullptr, "should fail with zero tokens");

    // Test with negative tokens
    output = llama_text_encoder_encode(ctx, gctx, tokens.data(), -1);
    ASSERT_TRUE(output.last_hidden_state == nullptr, "should fail with negative token count");

    ggml_free(gctx);
    llama_text_encoder_free(ctx);

    TEST_PASS();
    return true;
}

//
// Test: Head dimension calculation
//

static bool test_head_dim_calculation() {
    TEST("head dimension calculation");

    // CLIP-L: 768 / 12 = 64
    {
        auto params = llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_CLIP_L);
        int head_dim = params.hidden_size / params.num_heads;
        ASSERT_EQ(head_dim, 64, "CLIP-L head_dim should be 64");
    }

    // CLIP-H: 1024 / 16 = 64
    {
        auto params = llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_CLIP_H);
        int head_dim = params.hidden_size / params.num_heads;
        ASSERT_EQ(head_dim, 64, "CLIP-H head_dim should be 64");
    }

    // CLIP-G: 1280 / 20 = 64
    {
        auto params = llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_CLIP_G);
        int head_dim = params.hidden_size / params.num_heads;
        ASSERT_EQ(head_dim, 64, "CLIP-G head_dim should be 64");
    }

    // T5-XXL: 4096 / 64 = 64
    {
        auto params = llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_T5_XXL);
        int head_dim = params.hidden_size / params.num_heads;
        ASSERT_EQ(head_dim, 64, "T5-XXL head_dim should be 64");
    }

    TEST_PASS();
    return true;
}

//
// Main
//

int main(int argc, char ** argv) {
    (void)argc;
    (void)argv;

    printf("=== Llama Text Encoder Tests ===\n\n");

    test_default_params();
    test_type_names();
    test_context_lifecycle();
    test_null_handling();
    test_encoding_basic();
    test_dual_encoder_concat();
    test_input_validation();
    test_head_dim_calculation();

    printf("\n=== Results ===\n");
    printf("Passed: %d\n", tests_passed);
    printf("Failed: %d\n", tests_failed);

    return tests_failed > 0 ? 1 : 0;
}
