// Test program for llama-unet module
// Tests U-Net denoiser for diffusion models

#include "llama-unet.h"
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

// Test default parameters for different U-Net types
static int test_default_params() {
    // SD 1.5
    {
        struct llama_unet_params params = llama_unet_default_params(LLAMA_UNET_SD15);
        TEST_ASSERT(params.type == LLAMA_UNET_SD15, "Wrong U-Net type");
        TEST_ASSERT(params.in_channels == 4, "Wrong in_channels");
        TEST_ASSERT(params.out_channels == 4, "Wrong out_channels");
        TEST_ASSERT(params.model_channels == 320, "Wrong model_channels for SD15");
        TEST_ASSERT(params.context_dim == 768, "Wrong context_dim for SD15");
        TEST_ASSERT(params.num_heads == 8, "Wrong num_heads for SD15");
        TEST_ASSERT(params.time_embed_dim == 1280, "Wrong time_embed_dim for SD15");
        TEST_ASSERT(params.use_linear_projection == false, "SD15 should not use linear projection");
        TEST_ASSERT(params.use_additional_cond == false, "SD15 should not use additional conditioning");
        printf("  SD 1.5: context_dim=%d, num_heads=%d, model_channels=%d\n",
               params.context_dim, params.num_heads, params.model_channels);
    }

    // SD 2.0
    {
        struct llama_unet_params params = llama_unet_default_params(LLAMA_UNET_SD20);
        TEST_ASSERT(params.type == LLAMA_UNET_SD20, "Wrong U-Net type");
        TEST_ASSERT(params.context_dim == 1024, "Wrong context_dim for SD20");
        TEST_ASSERT(params.head_dim == 64, "Wrong head_dim for SD20");
        TEST_ASSERT(params.use_linear_projection == true, "SD20 should use linear projection");
        TEST_ASSERT(params.use_additional_cond == false, "SD20 should not use additional conditioning");
        printf("  SD 2.0: context_dim=%d, head_dim=%d, use_linear=%d\n",
               params.context_dim, params.head_dim, params.use_linear_projection);
    }

    // SDXL
    {
        struct llama_unet_params params = llama_unet_default_params(LLAMA_UNET_SDXL);
        TEST_ASSERT(params.type == LLAMA_UNET_SDXL, "Wrong U-Net type");
        TEST_ASSERT(params.context_dim == 2048, "Wrong context_dim for SDXL");
        TEST_ASSERT(params.head_dim == 64, "Wrong head_dim for SDXL");
        TEST_ASSERT(params.use_linear_projection == true, "SDXL should use linear projection");
        TEST_ASSERT(params.use_additional_cond == true, "SDXL should use additional conditioning");
        TEST_ASSERT(params.adm_in_channels == 2816, "Wrong adm_in_channels for SDXL");
        printf("  SDXL: context_dim=%d, adm_in_channels=%d, use_additional_cond=%d\n",
               params.context_dim, params.adm_in_channels, params.use_additional_cond);
    }

    TEST_PASS("test_default_params");
    return 0;
}

// Test U-Net type names
static int test_type_names() {
    const char * names[] = {
        llama_unet_type_name(LLAMA_UNET_SD15),
        llama_unet_type_name(LLAMA_UNET_SD20),
        llama_unet_type_name(LLAMA_UNET_SDXL),
        llama_unet_type_name(LLAMA_UNET_UNKNOWN),
    };

    const char * expected[] = {
        "SD 1.5",
        "SD 2.0/2.1",
        "SDXL",
        "Unknown",
    };

    int n = sizeof(names) / sizeof(names[0]);
    for (int i = 0; i < n; i++) {
        TEST_ASSERT(strcmp(names[i], expected[i]) == 0, "U-Net type name mismatch");
        printf("  Type %d: %s\n", i, names[i]);
    }

    TEST_PASS("test_type_names");
    return 0;
}

// Test U-Net creation and destruction
static int test_create_free() {
    struct llama_unet_params params = llama_unet_default_params(LLAMA_UNET_SD15);

    struct llama_unet_ctx * ctx = llama_unet_create(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create U-Net context");

    // Check getters
    int context_dim = llama_unet_get_context_dim(ctx);
    TEST_ASSERT(context_dim == params.context_dim, "Context dim mismatch");

    int model_channels = llama_unet_get_model_channels(ctx);
    TEST_ASSERT(model_channels == params.model_channels, "Model channels mismatch");

    int time_embed_dim = llama_unet_get_time_embed_dim(ctx);
    TEST_ASSERT(time_embed_dim == params.time_embed_dim, "Time embed dim mismatch");

    bool uses_add_cond = llama_unet_uses_additional_cond(ctx);
    TEST_ASSERT(uses_add_cond == params.use_additional_cond, "Uses additional cond mismatch");

    int latent_size = llama_unet_get_latent_size(ctx, 512);
    TEST_ASSERT(latent_size == 64, "Latent size should be 64 for 512px image");

    struct llama_unet_params retrieved = llama_unet_get_params(ctx);
    TEST_ASSERT(retrieved.type == params.type, "Retrieved params U-Net type mismatch");

    llama_unet_free(ctx);
    llama_unet_free(nullptr);  // Should not crash

    TEST_PASS("test_create_free");
    return 0;
}

// Test channel multipliers
static int test_channel_multipliers() {
    struct llama_unet_params params = llama_unet_default_params(LLAMA_UNET_SD15);

    // SD models use [1, 2, 4, 4] channel multipliers
    TEST_ASSERT(params.channel_mult[0] == 1, "channel_mult[0] should be 1");
    TEST_ASSERT(params.channel_mult[1] == 2, "channel_mult[1] should be 2");
    TEST_ASSERT(params.channel_mult[2] == 4, "channel_mult[2] should be 4");
    TEST_ASSERT(params.channel_mult[3] == 4, "channel_mult[3] should be 4");

    // With model_channels=320, output channels per block should be:
    // [320, 640, 1280, 1280]
    int expected[] = {320, 640, 1280, 1280};
    for (int i = 0; i < 4; i++) {
        int out_ch = params.model_channels * params.channel_mult[i];
        TEST_ASSERT(out_ch == expected[i], "Output channels mismatch");
        printf("  Block %d: %d channels\n", i, out_ch);
    }

    TEST_PASS("test_channel_multipliers");
    return 0;
}

// Test SDXL specific parameters
static int test_sdxl_params() {
    struct llama_unet_params params = llama_unet_default_params(LLAMA_UNET_SDXL);

    // SDXL has variable transformer depth
    printf("  SDXL transformer depths: [%d, %d, %d, %d]\n",
           params.transformer_depth[0],
           params.transformer_depth[1],
           params.transformer_depth[2],
           params.transformer_depth[3]);

    // First block should have no attention (depth 0)
    TEST_ASSERT(params.transformer_depth[0] == 0, "SDXL block 0 should have no attention");

    // Later blocks should have attention
    TEST_ASSERT(params.transformer_depth[2] > 1, "SDXL block 2 should have multiple attention layers");

    // SDXL uses head_dim instead of num_heads
    TEST_ASSERT(params.head_dim == 64, "SDXL should use head_dim=64");
    TEST_ASSERT(params.num_heads == 0, "SDXL should not set num_heads directly");

    TEST_PASS("test_sdxl_params");
    return 0;
}

// Test null handling
static int test_null_handling() {
    // These should not crash with null inputs
    llama_unet_free(nullptr);

    int cd = llama_unet_get_context_dim(nullptr);
    TEST_ASSERT(cd == 768, "Default context dim for null ctx");

    int mc = llama_unet_get_model_channels(nullptr);
    TEST_ASSERT(mc == 320, "Default model channels for null ctx");

    int ted = llama_unet_get_time_embed_dim(nullptr);
    TEST_ASSERT(ted == 1280, "Default time embed dim for null ctx");

    bool uac = llama_unet_uses_additional_cond(nullptr);
    TEST_ASSERT(uac == false, "Default uses_additional_cond for null ctx");

    uint64_t np = llama_unet_n_params(nullptr);
    TEST_ASSERT(np == 0, "n_params should be 0 for null ctx");

    struct llama_unet_params params = llama_unet_get_params(nullptr);
    TEST_ASSERT(params.type == LLAMA_UNET_SD15, "Default params for null ctx");

    const char * name = llama_unet_type_name((enum llama_unet_type)999);
    TEST_ASSERT(strcmp(name, "Invalid") == 0, "Invalid type should return 'Invalid'");

    TEST_PASS("test_null_handling");
    return 0;
}

// Test all U-Net types can be created
static int test_all_unet_types() {
    enum llama_unet_type types[] = {
        LLAMA_UNET_SD15,
        LLAMA_UNET_SD20,
        LLAMA_UNET_SDXL,
    };

    int n_types = sizeof(types) / sizeof(types[0]);

    for (int i = 0; i < n_types; i++) {
        struct llama_unet_params params = llama_unet_default_params(types[i]);
        struct llama_unet_ctx * ctx = llama_unet_create(params);
        TEST_ASSERT(ctx != nullptr, "Failed to create U-Net context");

        const char * name = llama_unet_type_name(types[i]);
        printf("  Created U-Net: %s (context_dim=%d, model_channels=%d)\n",
               name, params.context_dim, params.model_channels);

        llama_unet_free(ctx);
    }

    TEST_PASS("test_all_unet_types");
    return 0;
}

// Test forward API (without actual weights)
static int test_forward_api() {
    struct llama_unet_params params = llama_unet_default_params(LLAMA_UNET_SD15);
    struct llama_unet_ctx * ctx = llama_unet_create(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create U-Net context");

    // Test null inputs
    struct ggml_tensor * result = llama_unet_forward(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    TEST_ASSERT(result == nullptr, "Forward should return null for null ctx");

    result = llama_unet_forward(ctx, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    TEST_ASSERT(result == nullptr, "Forward should return null for null gctx");

    llama_unet_free(ctx);

    TEST_PASS("test_forward_api");
    return 0;
}

// Test sinusoidal embedding
static int test_sinusoidal_embedding() {
    // Create GGML context
    struct ggml_init_params gparams = {
        /* .mem_size   = */ 1024 * 1024,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ false,
    };
    struct ggml_context * gctx = ggml_init(gparams);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    // Create timestep tensor
    struct ggml_tensor * timesteps = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 2);
    float * ts_data = (float *)timesteps->data;
    ts_data[0] = 500.0f;
    ts_data[1] = 100.0f;

    // Test sinusoidal embedding
    int dim = 320;
    struct ggml_tensor * embedding = llama_unet_sinusoidal_embedding(gctx, timesteps, dim, 10000);
    TEST_ASSERT(embedding != nullptr, "Failed to create sinusoidal embedding");

    // Check output shape: [batch, dim]
    TEST_ASSERT(embedding->ne[0] == dim, "Embedding dim mismatch");
    TEST_ASSERT(embedding->ne[1] == 2, "Embedding batch mismatch");

    printf("  Sinusoidal embedding shape: [%lld, %lld]\n",
           (long long)embedding->ne[0], (long long)embedding->ne[1]);

    ggml_free(gctx);

    TEST_PASS("test_sinusoidal_embedding");
    return 0;
}

// Test latent size calculation
static int test_latent_size() {
    struct llama_unet_params params = llama_unet_default_params(LLAMA_UNET_SD15);
    struct llama_unet_ctx * ctx = llama_unet_create(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create U-Net context");

    // Common image sizes
    int test_cases[][2] = {
        {512, 64},
        {768, 96},
        {1024, 128},
        {256, 32},
    };

    int n_cases = sizeof(test_cases) / sizeof(test_cases[0]);
    for (int i = 0; i < n_cases; i++) {
        int image_size = test_cases[i][0];
        int expected_latent = test_cases[i][1];
        int latent_size = llama_unet_get_latent_size(ctx, image_size);
        TEST_ASSERT(latent_size == expected_latent, "Latent size mismatch");
        printf("  Image %dx%d -> Latent %dx%d\n", image_size, image_size, latent_size, latent_size);
    }

    llama_unet_free(ctx);

    TEST_PASS("test_latent_size");
    return 0;
}

int main() {
    printf("===== llama-unet tests =====\n\n");

    int failed = 0;

    failed += test_default_params();
    failed += test_type_names();
    failed += test_create_free();
    failed += test_channel_multipliers();
    failed += test_sdxl_params();
    failed += test_null_handling();
    failed += test_all_unet_types();
    failed += test_forward_api();
    failed += test_sinusoidal_embedding();
    failed += test_latent_size();

    printf("\n===== Results =====\n");
    if (failed == 0) {
        printf("All tests passed!\n");
        return 0;
    }
    printf("%d test(s) failed\n", failed);
    return 1;
}
