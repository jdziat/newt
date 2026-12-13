// Test program for SDXL-specific features
// Tests SDXL dual encoder, U-Net conditioning, and pipeline integration

#include "llama-diffusion.h"
#include "llama-unet.h"
#include "llama-text-encoder.h"
#include "ggml.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <initializer_list>

#define TEST_ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAILED: %s\n  %s\n", #cond, msg); \
        return 1; \
    } \
} while(0)

#define TEST_PASS(name) printf("PASSED: %s\n", name)

// Test SDXL default params (1024x1024 resolution)
static int test_sdxl_default_params() {
    struct llama_diffusion_params params = llama_diffusion_default_params(LLAMA_DIFFUSION_SDXL);
    TEST_ASSERT(params.type == LLAMA_DIFFUSION_SDXL, "Type should be SDXL");
    // SDXL should default to larger resolution
    TEST_ASSERT(params.default_width == 1024, "SDXL default width should be 1024");
    TEST_ASSERT(params.default_height == 1024, "SDXL default height should be 1024");
    TEST_ASSERT(params.default_steps > 0, "SDXL default steps should be positive");
    TEST_ASSERT(params.default_cfg_scale > 0, "SDXL default cfg_scale should be positive");
    TEST_PASS("test_sdxl_default_params");
    return 0;
}

// Test SDXL text output struct initialization
static int test_sdxl_text_output_init() {
    struct llama_sdxl_text_output output = { nullptr, nullptr };
    TEST_ASSERT(output.hidden_states == nullptr, "hidden_states should be null");
    TEST_ASSERT(output.pooled_output == nullptr, "pooled_output should be null");
    TEST_PASS("test_sdxl_text_output_init");
    return 0;
}

// Test SDXL conditioning struct
static int test_sdxl_conditioning_struct() {
    struct llama_unet_sdxl_cond cond;
    cond.original_height = 1024.0f;
    cond.original_width = 1024.0f;
    cond.crop_top = 0.0f;
    cond.crop_left = 0.0f;
    cond.target_height = 1024.0f;
    cond.target_width = 1024.0f;
    cond.pooled_embeds = nullptr;
    TEST_ASSERT(cond.original_height == 1024.0f, "original_height should be 1024");
    TEST_ASSERT(cond.original_width == 1024.0f, "original_width should be 1024");
    TEST_ASSERT(cond.crop_top == 0.0f, "crop_top should be 0");
    TEST_ASSERT(cond.crop_left == 0.0f, "crop_left should be 0");
    TEST_ASSERT(cond.target_height == 1024.0f, "target_height should be 1024");
    TEST_ASSERT(cond.target_width == 1024.0f, "target_width should be 1024");
    TEST_ASSERT(cond.pooled_embeds == nullptr, "pooled_embeds should be null initially");
    TEST_PASS("test_sdxl_conditioning_struct");
    return 0;
}

// Test SDXL dual encode returns empty for non-SDXL context
static int test_sdxl_encode_non_sdxl_context() {
    struct llama_diffusion_params params = llama_diffusion_default_params(LLAMA_DIFFUSION_SD15);
    struct llama_diffusion_ctx * ctx = llama_diffusion_create(params);
    // Even if ctx creation fails, the function should handle it
    struct llama_sdxl_text_output output = llama_diffusion_encode_prompt_sdxl(ctx, nullptr, "test");
    TEST_ASSERT(output.hidden_states == nullptr, "Should return null for non-SDXL");
    TEST_ASSERT(output.pooled_output == nullptr, "Pooled output should be null for non-SDXL");
    if (ctx) llama_diffusion_free(ctx);
    TEST_PASS("test_sdxl_encode_non_sdxl_context");
    return 0;
}

// Test SDXL time_ids creation
static int test_sdxl_time_ids_creation() {
    // Create GGML context
    struct ggml_init_params gparams = {
        /* .mem_size   = */ 1024 * 1024,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ false,
    };
    struct ggml_context * gctx = ggml_init(gparams);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    // Create SDXL conditioning struct
    struct llama_unet_sdxl_cond cond;
    cond.original_height = 1024.0f;
    cond.original_width = 1024.0f;
    cond.crop_top = 0.0f;
    cond.crop_left = 0.0f;
    cond.target_height = 1024.0f;
    cond.target_width = 1024.0f;
    cond.pooled_embeds = nullptr;

    // Test the llama_unet_create_time_ids function
    struct ggml_tensor * time_ids = llama_unet_create_time_ids(gctx, &cond);
    TEST_ASSERT(time_ids != nullptr, "time_ids tensor should not be null");
    TEST_ASSERT(time_ids->ne[0] == 6, "time_ids should have 6 elements");

    // Verify the values
    float * data = (float *)time_ids->data;
    TEST_ASSERT(data[0] == 1024.0f, "time_ids[0] (orig_h) should be 1024");
    TEST_ASSERT(data[1] == 1024.0f, "time_ids[1] (orig_w) should be 1024");
    TEST_ASSERT(data[2] == 0.0f, "time_ids[2] (crop_top) should be 0");
    TEST_ASSERT(data[3] == 0.0f, "time_ids[3] (crop_left) should be 0");
    TEST_ASSERT(data[4] == 1024.0f, "time_ids[4] (tgt_h) should be 1024");
    TEST_ASSERT(data[5] == 1024.0f, "time_ids[5] (tgt_w) should be 1024");

    ggml_free(gctx);
    TEST_PASS("test_sdxl_time_ids_creation");
    return 0;
}

// Test SDXL U-Net forward returns null for null inputs
static int test_sdxl_unet_null_inputs() {
    struct ggml_tensor * result = llama_unet_forward_sdxl(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    TEST_ASSERT(result == nullptr, "Should return null for null inputs");
    TEST_PASS("test_sdxl_unet_null_inputs");
    return 0;
}

// Test SDXL U-Net parameters
static int test_sdxl_unet_params() {
    struct llama_unet_params params = llama_unet_default_params(LLAMA_UNET_SDXL);
    TEST_ASSERT(params.type == LLAMA_UNET_SDXL, "Type should be SDXL");
    TEST_ASSERT(params.context_dim == 2048, "SDXL context_dim should be 2048");
    TEST_ASSERT(params.head_dim == 64, "SDXL should use head_dim=64");
    TEST_ASSERT(params.use_linear_projection == true, "SDXL should use linear projection");
    TEST_ASSERT(params.use_additional_cond == true, "SDXL should use additional conditioning");
    TEST_ASSERT(params.adm_in_channels == 2816, "SDXL adm_in_channels should be 2816");
    TEST_ASSERT(params.n_down_blocks == 3, "SDXL has three resolution levels and two downsamplers");
    for (auto type : {LLAMA_UNET_SDXL_TURBO, LLAMA_UNET_SDXL_LIGHTNING, LLAMA_UNET_KOLORS}) {
        const auto variant = llama_unet_default_params(type);
        TEST_ASSERT(variant.n_down_blocks == 3, "SDXL variants must retain the three-level topology");
    }
    TEST_PASS("test_sdxl_unet_params");
    return 0;
}

// Test SDXL recommended size
static int test_sdxl_recommended_size() {
    int width, height;
    llama_diffusion_get_recommended_size(LLAMA_DIFFUSION_SDXL, &width, &height);
    TEST_ASSERT(width == 1024, "SDXL recommended width should be 1024");
    TEST_ASSERT(height == 1024, "SDXL recommended height should be 1024");
    TEST_PASS("test_sdxl_recommended_size");
    return 0;
}

// Test SDXL type name
static int test_sdxl_type_name() {
    const char * name = llama_diffusion_type_name(LLAMA_DIFFUSION_SDXL);
    TEST_ASSERT(name != nullptr, "SDXL type name should not be null");
    TEST_ASSERT(strstr(name, "XL") != nullptr, "SDXL name should contain 'XL'");
    printf("  SDXL type name: %s\n", name);
    TEST_PASS("test_sdxl_type_name");
    return 0;
}

// Test SDXL U-Net context creation
static int test_sdxl_unet_create() {
    struct llama_unet_params params = llama_unet_default_params(LLAMA_UNET_SDXL);
    struct llama_unet_ctx * ctx = llama_unet_create(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create SDXL U-Net context");

    // Verify context properties
    int context_dim = llama_unet_get_context_dim(ctx);
    TEST_ASSERT(context_dim == 2048, "SDXL context_dim should be 2048");

    bool uses_add_cond = llama_unet_uses_additional_cond(ctx);
    TEST_ASSERT(uses_add_cond == true, "SDXL should use additional conditioning");

    int latent_size = llama_unet_get_latent_size(ctx, 1024);
    TEST_ASSERT(latent_size == 128, "Latent size should be 128 for 1024px image");

    llama_unet_free(ctx);
    TEST_PASS("test_sdxl_unet_create");
    return 0;
}

// Test SDXL latent dimensions (128x128 for 1024x1024 images)
static int test_sdxl_latent_dimensions() {
    // SDXL uses 1024x1024 images by default
    // With VAE downscale factor of 8, latents are 128x128
    int downscale = 8;
    int image_size = 1024;
    int latent_size = image_size / downscale;
    TEST_ASSERT(latent_size == 128, "SDXL latent size should be 128 for 1024px");

    // Test other common SDXL sizes
    struct {
        int image_w, image_h;
        int latent_w, latent_h;
    } sizes[] = {
        {1024, 1024, 128, 128},
        {1152, 896,  144, 112},
        {896,  1152, 112, 144},
        {1216, 832,  152, 104},
        {768,  1344, 96,  168},
    };

    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); i++) {
        int lw = sizes[i].image_w / downscale;
        int lh = sizes[i].image_h / downscale;
        TEST_ASSERT(lw == sizes[i].latent_w, "Latent width mismatch");
        TEST_ASSERT(lh == sizes[i].latent_h, "Latent height mismatch");
        printf("  SDXL %dx%d -> Latent %dx%d\n",
               sizes[i].image_w, sizes[i].image_h, lw, lh);
    }

    TEST_PASS("test_sdxl_latent_dimensions");
    return 0;
}

// Test SDXL text embedding dimensions
static int test_sdxl_text_embedding_dims() {
    // SDXL uses dual text encoders:
    // - CLIP-L: 768 dim hidden states, 77 tokens
    // - OpenCLIP-G: 1280 dim hidden states, 77 tokens
    // Concatenated: 768 + 1280 = 2048 dim
    // Pooled output: 1280 dim from OpenCLIP-G

    int clip_l_dim = 768;
    int openclip_g_dim = 1280;
    int concat_dim = clip_l_dim + openclip_g_dim;
    int seq_len = 77;
    int pooled_dim = 1280;

    TEST_ASSERT(concat_dim == 2048, "Concatenated text embedding should be 2048 dim");

    // Create GGML context to test tensor shapes
    struct ggml_init_params gparams = {
        /* .mem_size   = */ 4 * 1024 * 1024,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ false,
    };
    struct ggml_context * gctx = ggml_init(gparams);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    // Create text embedding tensors with expected shapes
    struct ggml_tensor * hidden_states = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, concat_dim, seq_len);
    struct ggml_tensor * pooled = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, pooled_dim);

    TEST_ASSERT(hidden_states->ne[0] == 2048, "Hidden states dim should be 2048");
    TEST_ASSERT(hidden_states->ne[1] == 77, "Hidden states seq_len should be 77");
    TEST_ASSERT(pooled->ne[0] == 1280, "Pooled output dim should be 1280");

    printf("  SDXL hidden_states: [%lld, %lld]\n",
           (long long)hidden_states->ne[0], (long long)hidden_states->ne[1]);
    printf("  SDXL pooled_output: [%lld]\n", (long long)pooled->ne[0]);

    ggml_free(gctx);
    TEST_PASS("test_sdxl_text_embedding_dims");
    return 0;
}

// Test SDXL diffusion context creation
static int test_sdxl_diffusion_ctx() {
    struct llama_diffusion_params params = llama_diffusion_default_params(LLAMA_DIFFUSION_SDXL);
    TEST_ASSERT(params.type == LLAMA_DIFFUSION_SDXL, "Params type should be SDXL");

    // Without model paths, create should still handle this case gracefully
    struct llama_diffusion_ctx * ctx = llama_diffusion_create(params);
    // Context creation may fail without actual models, that's expected

    if (ctx != nullptr) {
        // If context was created, verify it's not ready (no models loaded)
        bool ready = llama_diffusion_is_ready(ctx);
        TEST_ASSERT(!ready, "Context without models should not be ready");
        llama_diffusion_free(ctx);
    }

    TEST_PASS("test_sdxl_diffusion_ctx");
    return 0;
}

// Test SDXL null context handling for encode_prompt_sdxl
static int test_sdxl_encode_null_context() {
    struct llama_sdxl_text_output output = llama_diffusion_encode_prompt_sdxl(nullptr, nullptr, "test");
    TEST_ASSERT(output.hidden_states == nullptr, "Should return null for null context");
    TEST_ASSERT(output.pooled_output == nullptr, "Pooled output should be null for null context");
    TEST_PASS("test_sdxl_encode_null_context");
    return 0;
}

// Test SDXL enum value
static int test_sdxl_enum_value() {
    // SDXL should be a valid enum value distinct from other types
    int val = (int)LLAMA_DIFFUSION_SDXL;
    TEST_ASSERT(val >= 0, "SDXL enum value should be non-negative");
    TEST_ASSERT(val != (int)LLAMA_DIFFUSION_SD15, "SDXL should be different from SD15");
    TEST_ASSERT(val != (int)LLAMA_DIFFUSION_SD20, "SDXL should be different from SD20");
    TEST_ASSERT(val != (int)LLAMA_DIFFUSION_UNKNOWN, "SDXL should be different from UNKNOWN");
    TEST_ASSERT(val != (int)LLAMA_DIFFUSION_FLUX, "SDXL should be different from FLUX");

    // Verify SDXL is value 2 as defined in header
    TEST_ASSERT(val == 2, "SDXL should have enum value 2");

    // Test U-Net type enum as well
    int unet_val = (int)LLAMA_UNET_SDXL;
    TEST_ASSERT(unet_val >= 0, "SDXL U-Net enum value should be non-negative");
    TEST_ASSERT(unet_val != (int)LLAMA_UNET_SD15, "SDXL U-Net should be different from SD15");
    TEST_ASSERT(unet_val != (int)LLAMA_UNET_SD20, "SDXL U-Net should be different from SD20");
    TEST_ASSERT(unet_val != (int)LLAMA_UNET_UNKNOWN, "SDXL U-Net should be different from UNKNOWN");

    printf("  SDXL diffusion enum value: %d\n", val);
    printf("  SDXL U-Net enum value: %d\n", unet_val);

    TEST_PASS("test_sdxl_enum_value");
    return 0;
}

// Test llama_diffusion_is_sdxl helper
static int test_sdxl_is_sdxl_helper() {
    // Create SDXL diffusion context
    struct llama_diffusion_params params_sdxl = llama_diffusion_default_params(LLAMA_DIFFUSION_SDXL);
    struct llama_diffusion_ctx * ctx_sdxl = llama_diffusion_create(params_sdxl);

    // Create SD15 diffusion context
    struct llama_diffusion_params params_sd15 = llama_diffusion_default_params(LLAMA_DIFFUSION_SD15);
    struct llama_diffusion_ctx * ctx_sd15 = llama_diffusion_create(params_sd15);

    // Test with null context - should return false (safe default)
    bool result_null = llama_diffusion_is_sdxl(nullptr);
    TEST_ASSERT(!result_null, "is_sdxl should return false for null context");

    // Test with SDXL context if created
    if (ctx_sdxl != nullptr) {
        bool result_sdxl = llama_diffusion_is_sdxl(ctx_sdxl);
        TEST_ASSERT(result_sdxl, "is_sdxl should return true for SDXL context");
        llama_diffusion_free(ctx_sdxl);
    }

    // Test with SD15 context if created
    if (ctx_sd15 != nullptr) {
        bool result_sd15 = llama_diffusion_is_sdxl(ctx_sd15);
        TEST_ASSERT(!result_sd15, "is_sdxl should return false for SD15 context");
        llama_diffusion_free(ctx_sd15);
    }

    TEST_PASS("test_sdxl_is_sdxl_helper");
    return 0;
}

// Test llama_unet_sdxl_cond_default function
static int test_sdxl_cond_default() {
    // Test default conditioning for 1024x1024
    struct llama_unet_sdxl_cond cond = llama_unet_sdxl_cond_default(1024, 1024);

    // original_size should equal target_size
    TEST_ASSERT(cond.original_height == 1024.0f, "original_height should be 1024");
    TEST_ASSERT(cond.original_width == 1024.0f, "original_width should be 1024");
    TEST_ASSERT(cond.target_height == 1024.0f, "target_height should be 1024");
    TEST_ASSERT(cond.target_width == 1024.0f, "target_width should be 1024");

    // crop coordinates should be 0
    TEST_ASSERT(cond.crop_top == 0.0f, "crop_top should be 0");
    TEST_ASSERT(cond.crop_left == 0.0f, "crop_left should be 0");

    // pooled_embeds should be null (caller must provide)
    TEST_ASSERT(cond.pooled_embeds == nullptr, "pooled_embeds should be null by default");

    // Test with different sizes
    struct llama_unet_sdxl_cond cond2 = llama_unet_sdxl_cond_default(768, 1024);
    TEST_ASSERT(cond2.original_height == 1024.0f, "original_height should match height param");
    TEST_ASSERT(cond2.original_width == 768.0f, "original_width should match width param");
    TEST_ASSERT(cond2.target_height == 1024.0f, "target_height should match height param");
    TEST_ASSERT(cond2.target_width == 768.0f, "target_width should match width param");
    TEST_ASSERT(cond2.crop_top == 0.0f, "crop_top should be 0");
    TEST_ASSERT(cond2.crop_left == 0.0f, "crop_left should be 0");

    printf("  SDXL cond 1024x1024: orig=[%.0f,%.0f] crop=[%.0f,%.0f] tgt=[%.0f,%.0f]\n",
           cond.original_width, cond.original_height,
           cond.crop_left, cond.crop_top,
           cond.target_width, cond.target_height);

    TEST_PASS("test_sdxl_cond_default");
    return 0;
}

// Test SDXL text encoder types (CLIP-L and OpenCLIP-G)
static int test_sdxl_text_encoder_types() {
    // CLIP-L encoder (768-dim for SD 1.5, also used in SDXL)
    struct llama_text_encoder_params clip_l_params =
        llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_CLIP_L);
    TEST_ASSERT(clip_l_params.type == LLAMA_TEXT_ENCODER_CLIP_L, "Type should be CLIP_L");
    TEST_ASSERT(clip_l_params.hidden_size == 768, "CLIP-L hidden_size should be 768");
    TEST_ASSERT(clip_l_params.max_position == 77, "CLIP-L max_position should be 77");
    TEST_ASSERT(clip_l_params.num_layers == 12, "CLIP-L should have 12 layers");
    TEST_ASSERT(clip_l_params.num_heads == 12, "CLIP-L should have 12 heads");

    // OpenCLIP-G encoder (1280-dim for SDXL)
    struct llama_text_encoder_params clip_g_params =
        llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_CLIP_G);
    TEST_ASSERT(clip_g_params.type == LLAMA_TEXT_ENCODER_CLIP_G, "Type should be CLIP_G");
    TEST_ASSERT(clip_g_params.hidden_size == 1280, "CLIP-G hidden_size should be 1280");
    TEST_ASSERT(clip_g_params.max_position == 77, "CLIP-G max_position should be 77");
    TEST_ASSERT(clip_g_params.num_layers == 32, "CLIP-G should have 32 layers");
    TEST_ASSERT(clip_g_params.num_heads == 20, "CLIP-G should have 20 heads");

    // Verify concatenated dimension is correct for SDXL (768 + 1280 = 2048)
    int concat_dim = clip_l_params.hidden_size + clip_g_params.hidden_size;
    TEST_ASSERT(concat_dim == 2048, "Concatenated SDXL text embedding should be 2048");

    // Verify type names
    const char * clip_l_name = llama_text_encoder_type_name(LLAMA_TEXT_ENCODER_CLIP_L);
    const char * clip_g_name = llama_text_encoder_type_name(LLAMA_TEXT_ENCODER_CLIP_G);
    TEST_ASSERT(clip_l_name != nullptr, "CLIP-L type name should not be null");
    TEST_ASSERT(clip_g_name != nullptr, "CLIP-G type name should not be null");
    TEST_ASSERT(strstr(clip_l_name, "CLIP") != nullptr, "CLIP-L name should contain 'CLIP'");
    TEST_ASSERT(strstr(clip_g_name, "CLIP") != nullptr, "CLIP-G name should contain 'CLIP'");

    // Test SDXL dual encoder type
    struct llama_text_encoder_params dual_params =
        llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_SDXL_DUAL);
    TEST_ASSERT(dual_params.type == LLAMA_TEXT_ENCODER_SDXL_DUAL, "Type should be SDXL_DUAL");

    const char * dual_name = llama_text_encoder_type_name(LLAMA_TEXT_ENCODER_SDXL_DUAL);
    TEST_ASSERT(dual_name != nullptr, "SDXL dual type name should not be null");
    TEST_ASSERT(strstr(dual_name, "SDXL") != nullptr, "SDXL dual name should contain 'SDXL'");

    printf("  CLIP-L: %s (dim=%d, layers=%d)\n", clip_l_name, clip_l_params.hidden_size, clip_l_params.num_layers);
    printf("  CLIP-G: %s (dim=%d, layers=%d)\n", clip_g_name, clip_g_params.hidden_size, clip_g_params.num_layers);
    printf("  SDXL Dual: %s (concat=%d)\n", dual_name, concat_dim);

    TEST_PASS("test_sdxl_text_encoder_types");
    return 0;
}

// Test SDXL dual encoder null safety
static int test_sdxl_dual_encoder_null_safety() {
    // Create GGML context for testing
    struct ggml_init_params gparams = {
        /* .mem_size   = */ 2 * 1024 * 1024,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ false,
    };
    struct ggml_context * gctx = ggml_init(gparams);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    // Test llama_text_encoder_concat_dual with null inputs
    struct ggml_tensor * result = llama_text_encoder_concat_dual(gctx, nullptr, nullptr);
    TEST_ASSERT(result == nullptr, "concat_dual should return null for null inputs");

    // Create valid tensors
    struct ggml_tensor * clip_l = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, 768, 77);
    struct ggml_tensor * clip_g = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, 1280, 77);

    // Test with one null input
    result = llama_text_encoder_concat_dual(gctx, clip_l, nullptr);
    TEST_ASSERT(result == nullptr, "concat_dual should return null when clip_g is null");

    result = llama_text_encoder_concat_dual(gctx, nullptr, clip_g);
    TEST_ASSERT(result == nullptr, "concat_dual should return null when clip_l is null");

    // Test with valid inputs
    for (int t = 0; t < 77; ++t) {
        for (int h = 0; h < 768; ++h) ((float *) clip_l->data)[t * 768 + h] = float(t + h);
        for (int h = 0; h < 1280; ++h) ((float *) clip_g->data)[t * 1280 + h] = float(-t - h - 1);
    }
    result = llama_text_encoder_concat_dual(gctx, clip_l, clip_g);
    TEST_ASSERT(result != nullptr, "concat_dual should succeed with valid inputs");
    TEST_ASSERT(result->ne[0] == 2048, "concat result should have 2048 features");
    TEST_ASSERT(result->ne[1] == 77, "concat result should have 77 tokens");
    // The diffusion caller consumes data immediately, without executing another graph.
    for (int t = 0; t < 77; ++t) {
        for (int h = 0; h < 768; ++h) {
            TEST_ASSERT(((float *) result->data)[t * 2048 + h] == float(t + h), "CLIP-L data must be materialized");
        }
        for (int h = 0; h < 1280; ++h) {
            TEST_ASSERT(((float *) result->data)[t * 2048 + 768 + h] == float(-t - h - 1), "CLIP-G data must be materialized");
        }
    }

    // Test llama_text_encoder_concat_pooled with null inputs
    result = llama_text_encoder_concat_pooled(gctx, nullptr, nullptr);
    TEST_ASSERT(result == nullptr, "concat_pooled should return null for null inputs");

    // Create pooled tensors
    struct ggml_tensor * pooled_l = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 768);
    struct ggml_tensor * pooled_g = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 1280);

    // Test with one null input
    result = llama_text_encoder_concat_pooled(gctx, pooled_l, nullptr);
    TEST_ASSERT(result == nullptr, "concat_pooled should return null when second input is null");

    result = llama_text_encoder_concat_pooled(gctx, nullptr, pooled_g);
    TEST_ASSERT(result == nullptr, "concat_pooled should return null when first input is null");

    // Test with valid inputs
    result = llama_text_encoder_concat_pooled(gctx, pooled_l, pooled_g);
    TEST_ASSERT(result != nullptr, "concat_pooled should succeed with valid inputs");
    TEST_ASSERT(result->ne[0] == 2048, "pooled concat should have 2048 features");

    // Test llama_unet_create_time_ids with null
    result = llama_unet_create_time_ids(gctx, nullptr);
    TEST_ASSERT(result == nullptr, "create_time_ids should return null for null cond");

    // Test encode_prompt_sdxl with null prompt
    struct llama_sdxl_text_output output = llama_diffusion_encode_prompt_sdxl(nullptr, gctx, nullptr);
    TEST_ASSERT(output.hidden_states == nullptr, "encode_prompt_sdxl should fail with null prompt");
    TEST_ASSERT(output.pooled_output == nullptr, "encode_prompt_sdxl pooled should be null for null prompt");

    // Test encode_prompt_sdxl with empty prompt
    output = llama_diffusion_encode_prompt_sdxl(nullptr, gctx, "");
    TEST_ASSERT(output.hidden_states == nullptr, "encode_prompt_sdxl should fail with empty prompt");

    ggml_free(gctx);

    TEST_PASS("test_sdxl_dual_encoder_null_safety");
    return 0;
}

int main(int argc, char ** argv) {
    (void)argc;
    (void)argv;

    printf("=== SDXL Unit Tests ===\n\n");

    int failures = 0;

    // SDXL enum and type tests
    failures += test_sdxl_enum_value();
    failures += test_sdxl_type_name();

    // SDXL diffusion parameter tests
    failures += test_sdxl_default_params();
    failures += test_sdxl_recommended_size();
    failures += test_sdxl_is_sdxl_helper();

    // SDXL struct initialization tests
    failures += test_sdxl_text_output_init();
    failures += test_sdxl_conditioning_struct();
    failures += test_sdxl_cond_default();

    // SDXL U-Net tests
    failures += test_sdxl_unet_params();
    failures += test_sdxl_unet_create();
    failures += test_sdxl_unet_null_inputs();

    // SDXL text encoder tests
    failures += test_sdxl_text_encoder_types();

    // SDXL dimension tests
    failures += test_sdxl_latent_dimensions();
    failures += test_sdxl_text_embedding_dims();

    // SDXL time_ids tests
    failures += test_sdxl_time_ids_creation();

    // SDXL diffusion context tests
    failures += test_sdxl_diffusion_ctx();
    failures += test_sdxl_encode_null_context();
    failures += test_sdxl_encode_non_sdxl_context();

    // SDXL null safety tests
    failures += test_sdxl_dual_encoder_null_safety();

    printf("\n=== Test Summary ===\n");
    if (failures == 0) {
        printf("All tests passed!\n");
        return 0;
    }
    printf("%d test(s) failed.\n", failures);
    return 1;
}
