// Test program for SD3 (Stable Diffusion 3) features in the llama diffusion pipeline
// Tests SD3 model types, MMDiT parameters, flow matching scheduler, and pipeline integration

#include "llama-diffusion.h"
#include "llama-dit.h"
#include "llama-scheduler.h"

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

// Test SD3 Medium default params
static int test_sd3_medium_default_params() {
    struct llama_diffusion_params params =
        llama_diffusion_default_params(LLAMA_DIFFUSION_SD3_MEDIUM);
    TEST_ASSERT(params.type == LLAMA_DIFFUSION_SD3_MEDIUM, "Type should be SD3_MEDIUM");
    TEST_ASSERT(params.scheduler_type == LLAMA_SCHEDULER_FLOW_MATCH, "Should use flow matching scheduler");
    TEST_ASSERT(params.default_width == 1024, "SD3 default width should be 1024");
    TEST_ASSERT(params.default_height == 1024, "SD3 default height should be 1024");
    TEST_ASSERT(params.default_steps == 28, "SD3 default steps should be 28");
    TEST_ASSERT(fabsf(params.default_cfg_scale - 4.5f) < 0.01f, "SD3 default cfg_scale should be 4.5");
    printf("  SD3 Medium defaults: %dx%d, %d steps, cfg_scale=%.1f\n",
           params.default_width, params.default_height,
           params.default_steps, params.default_cfg_scale);
    TEST_PASS("test_sd3_medium_default_params");
    return 0;
}

// Test SD3 Large default params
static int test_sd3_large_default_params() {
    struct llama_diffusion_params params =
        llama_diffusion_default_params(LLAMA_DIFFUSION_SD3_LARGE);
    TEST_ASSERT(params.type == LLAMA_DIFFUSION_SD3_LARGE, "Type should be SD3_LARGE");
    TEST_ASSERT(params.scheduler_type == LLAMA_SCHEDULER_FLOW_MATCH, "Should use flow matching scheduler");
    TEST_ASSERT(params.default_width == 1024, "SD3 Large default width should be 1024");
    TEST_ASSERT(params.default_height == 1024, "SD3 Large default height should be 1024");
    TEST_ASSERT(params.default_steps == 28, "SD3 Large default steps should be 28");
    TEST_ASSERT(fabsf(params.default_cfg_scale - 4.5f) < 0.01f, "SD3 Large default cfg_scale should be 4.5");
    printf("  SD3 Large defaults: %dx%d, %d steps, cfg_scale=%.1f\n",
           params.default_width, params.default_height,
           params.default_steps, params.default_cfg_scale);
    TEST_PASS("test_sd3_large_default_params");
    return 0;
}

// Test SD3 type names
static int test_sd3_type_names() {
    const char * medium_name = llama_diffusion_type_name(LLAMA_DIFFUSION_SD3_MEDIUM);
    TEST_ASSERT(medium_name != nullptr, "SD3 Medium name should not be null");
    TEST_ASSERT(strstr(medium_name, "Stable Diffusion 3") != nullptr, "Name should contain 'Stable Diffusion 3'");
    TEST_ASSERT(strstr(medium_name, "Medium") != nullptr, "Name should contain 'Medium'");

    const char * large_name = llama_diffusion_type_name(LLAMA_DIFFUSION_SD3_LARGE);
    TEST_ASSERT(large_name != nullptr, "SD3 Large name should not be null");
    TEST_ASSERT(strstr(large_name, "Stable Diffusion 3") != nullptr, "Name should contain 'Stable Diffusion 3'");
    TEST_ASSERT(strstr(large_name, "Large") != nullptr, "Name should contain 'Large'");

    printf("  SD3 type names: '%s', '%s'\n", medium_name, large_name);
    TEST_PASS("test_sd3_type_names");
    return 0;
}

// Test SD3 DiT params (SD3 Medium)
static int test_sd3_dit_params() {
    // Test SD3 Medium
    struct llama_dit_params medium_params =
        llama_dit_default_params(LLAMA_DIT_SD3_MEDIUM);
    TEST_ASSERT(medium_params.type == LLAMA_DIT_SD3_MEDIUM, "Type should be SD3_MEDIUM");
    TEST_ASSERT(medium_params.hidden_size == 1536, "SD3 Medium hidden size should be 1536");
    TEST_ASSERT(medium_params.num_heads == 24, "SD3 Medium num heads should be 24");
    TEST_ASSERT(medium_params.head_dim == 64, "SD3 Medium head dim should be 64 (1536/24)");
    // Since 2ee9d8ed5 the MMDiT blocks are LOADED AS double_blocks; num_mmdit_blocks is 0.
    TEST_ASSERT(medium_params.num_double_blocks == 24, "SD3 Medium should have 24 MMDiT blocks (as double_blocks)");
    TEST_ASSERT(medium_params.num_mmdit_blocks == 0, "SD3 Medium MMDiT blocks live in num_double_blocks");
    TEST_ASSERT(medium_params.num_single_blocks == 0, "SD3 Medium should not have single blocks");
    TEST_ASSERT(medium_params.use_rope == true, "SD3 Medium should use RoPE");
    TEST_ASSERT(medium_params.qk_norm == true, "SD3 Medium should use QK normalization");
    TEST_ASSERT(medium_params.joint_attention == true, "SD3 Medium should use joint attention");
    TEST_ASSERT(medium_params.guidance_embed == false, "SD3 Medium should not have guidance embedding");
    TEST_ASSERT(medium_params.in_channels == 16, "SD3 Medium input channels should be 16");
    TEST_ASSERT(medium_params.patch_size == 2, "SD3 Medium patch size should be 2");
    TEST_ASSERT(medium_params.context_dim == 4096, "SD3 Medium context dim should be 4096");
    TEST_ASSERT(medium_params.pooled_dim == 2048, "SD3 Medium pooled dim should be 2048");
    printf("  SD3 Medium: hidden=%d, heads=%d, mmdit_blocks=%d, qk_norm=%d\n",
           medium_params.hidden_size, medium_params.num_heads,
           medium_params.num_double_blocks, medium_params.qk_norm);

    // Test SD3 Large
    struct llama_dit_params large_params =
        llama_dit_default_params(LLAMA_DIT_SD3_LARGE);
    TEST_ASSERT(large_params.type == LLAMA_DIT_SD3_LARGE, "Type should be SD3_LARGE");
    TEST_ASSERT(large_params.hidden_size == 2048, "SD3 Large hidden size should be 2048");
    TEST_ASSERT(large_params.num_heads == 32, "SD3 Large num heads should be 32");
    TEST_ASSERT(large_params.head_dim == 64, "SD3 Large head dim should be 64 (2048/32)");
    TEST_ASSERT(large_params.num_double_blocks == 38, "SD3 Large should have 38 MMDiT blocks (as double_blocks)");
    TEST_ASSERT(large_params.num_mmdit_blocks == 0, "SD3 Large MMDiT blocks live in num_double_blocks");
    TEST_ASSERT(large_params.qk_norm == true, "SD3 Large should use QK normalization");
    TEST_ASSERT(large_params.joint_attention == true, "SD3 Large should use joint attention");
    printf("  SD3 Large: hidden=%d, heads=%d, mmdit_blocks=%d, qk_norm=%d\n",
           large_params.hidden_size, large_params.num_heads,
           large_params.num_double_blocks, large_params.qk_norm);

    TEST_PASS("test_sd3_dit_params");
    return 0;
}

// Test SD3 DiT type names
static int test_sd3_dit_type_names() {
    const char * medium_name = llama_dit_type_name(LLAMA_DIT_SD3_MEDIUM);
    TEST_ASSERT(medium_name != nullptr, "SD3 Medium DiT name should not be null");
    TEST_ASSERT(strstr(medium_name, "SD3") != nullptr, "Name should contain 'SD3'");
    TEST_ASSERT(strstr(medium_name, "Medium") != nullptr, "Name should contain 'Medium'");

    const char * large_name = llama_dit_type_name(LLAMA_DIT_SD3_LARGE);
    TEST_ASSERT(large_name != nullptr, "SD3 Large DiT name should not be null");
    TEST_ASSERT(strstr(large_name, "SD3") != nullptr, "Name should contain 'SD3'");
    TEST_ASSERT(strstr(large_name, "Large") != nullptr, "Name should contain 'Large'");

    printf("  SD3 DiT type names: '%s', '%s'\n", medium_name, large_name);
    TEST_PASS("test_sd3_dit_type_names");
    return 0;
}

// Test SD3 recommended sizes
static int test_sd3_recommended_size() {
    int width, height;

    llama_diffusion_get_recommended_size(LLAMA_DIFFUSION_SD3_MEDIUM, &width, &height);
    TEST_ASSERT(width == 1024, "SD3 Medium recommended width should be 1024");
    TEST_ASSERT(height == 1024, "SD3 Medium recommended height should be 1024");
    printf("  SD3 Medium recommended size: %dx%d\n", width, height);

    llama_diffusion_get_recommended_size(LLAMA_DIFFUSION_SD3_LARGE, &width, &height);
    TEST_ASSERT(width == 1024, "SD3 Large recommended width should be 1024");
    TEST_ASSERT(height == 1024, "SD3 Large recommended height should be 1024");
    printf("  SD3 Large recommended size: %dx%d\n", width, height);

    TEST_PASS("test_sd3_recommended_size");
    return 0;
}

// Test SD3 vs FLUX differences
static int test_sd3_vs_flux() {
    // SD3 uses MMDiT blocks with joint attention
    struct llama_dit_params sd3_params = llama_dit_default_params(LLAMA_DIT_SD3_MEDIUM);
    TEST_ASSERT(sd3_params.num_double_blocks == 24, "SD3 Medium: 24 MMDiT blocks, loaded as double_blocks");
    TEST_ASSERT(sd3_params.num_mmdit_blocks == 0, "SD3 num_mmdit_blocks is 0 -- the blocks are double_blocks");
    TEST_ASSERT(sd3_params.num_single_blocks == 0, "SD3 should not use single blocks");
    TEST_ASSERT(sd3_params.joint_attention == true, "SD3 should use joint attention");

    // FLUX uses double blocks + single blocks
    struct llama_dit_params flux_params = llama_dit_default_params(LLAMA_DIT_FLUX_DEV);
    TEST_ASSERT(flux_params.num_double_blocks == 19, "FLUX should have 19 double blocks");
    TEST_ASSERT(flux_params.num_single_blocks == 38, "FLUX should have 38 single blocks");
    TEST_ASSERT(flux_params.num_mmdit_blocks == 0, "FLUX should not use MMDiT blocks");
    TEST_ASSERT(flux_params.joint_attention == false, "FLUX uses separate double/single, not joint");

    // Both use QK normalization for training stability
    TEST_ASSERT(sd3_params.qk_norm == true, "SD3 should use QK normalization");
    TEST_ASSERT(flux_params.qk_norm == true, "FLUX should use QK normalization");

    // SD3 doesn't use guidance embedding, FLUX Dev does
    TEST_ASSERT(sd3_params.guidance_embed == false, "SD3 should not use guidance embedding");
    TEST_ASSERT(flux_params.guidance_embed == true, "FLUX Dev should use guidance embedding");

    printf("  SD3:  mmdit=%d, double=%d, single=%d, joint_attention=%d\n",
           sd3_params.num_mmdit_blocks, sd3_params.num_double_blocks,
           sd3_params.num_single_blocks, sd3_params.joint_attention);
    printf("  FLUX: mmdit=%d, double=%d, single=%d, joint_attention=%d\n",
           flux_params.num_mmdit_blocks, flux_params.num_double_blocks,
           flux_params.num_single_blocks, flux_params.joint_attention);

    TEST_PASS("test_sd3_vs_flux");
    return 0;
}

// Test SD3 flow matching scheduler
static int test_sd3_flow_matching_scheduler() {
    struct llama_scheduler_params params = llama_scheduler_default_params();
    params.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;

    struct llama_scheduler_ctx * ctx = llama_scheduler_create(params);
    TEST_ASSERT(ctx != nullptr, "Should create flow matching scheduler");

    // Verify scheduler name
    const char * name = llama_scheduler_type_name(LLAMA_SCHEDULER_FLOW_MATCH);
    TEST_ASSERT(name != nullptr, "Scheduler name should not be null");
    TEST_ASSERT(strstr(name, "Flow") != nullptr, "Name should contain 'Flow'");
    printf("  Flow matching scheduler: %s\n", name);

    if (ctx) {
        // Test setting timesteps for SD3 flow matching
        int num_steps = 28;  // SD3 default
        llama_scheduler_set_timesteps(ctx, num_steps);

        int actual_steps = llama_scheduler_get_num_inference_steps(ctx);
        TEST_ASSERT(actual_steps == num_steps, "Steps should match requested");
        printf("  Configured for %d inference steps\n", actual_steps);

        // Get sigmas to verify flow matching schedule
        int n_sigmas;
        const float * sigmas = llama_scheduler_get_sigmas(ctx, &n_sigmas);
        TEST_ASSERT(sigmas != nullptr, "Should get sigmas");
        TEST_ASSERT(n_sigmas == num_steps + 1, "Should have num_steps + 1 sigmas");

        // First sigma should be high (noisy), last should be 0 (clean)
        TEST_ASSERT(sigmas[0] > 0.0f, "First sigma should be positive");
        TEST_ASSERT(fabsf(sigmas[n_sigmas - 1]) < 1e-6f, "Last sigma should be ~0");

        printf("  Flow matching sigmas: [%.4f ... %.4f] over %d steps\n",
               sigmas[0], sigmas[n_sigmas - 1], num_steps);

        llama_scheduler_free(ctx);
    }
    TEST_PASS("test_sd3_flow_matching_scheduler");
    return 0;
}

// Test SD3 DiT null handling
static int test_sd3_dit_null_handling() {
    // Forward with null ctx should return null
    struct ggml_tensor * result = llama_dit_forward(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    TEST_ASSERT(result == nullptr, "Should return null for null ctx");

    // Create a context and test with null gctx
    struct llama_dit_params params = llama_dit_default_params(LLAMA_DIT_SD3_MEDIUM);
    struct llama_dit_ctx * ctx = llama_dit_create(params);
    TEST_ASSERT(ctx != nullptr, "Should create DiT context");

    result = llama_dit_forward(ctx, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    TEST_ASSERT(result == nullptr, "Should return null for null gctx");

    llama_dit_free(ctx);
    llama_dit_free(nullptr);  // Should not crash

    TEST_PASS("test_sd3_dit_null_handling");
    return 0;
}

// Test SD3 diffusion context creation (without models)
static int test_sd3_diffusion_ctx() {
    struct llama_diffusion_params params =
        llama_diffusion_default_params(LLAMA_DIFFUSION_SD3_MEDIUM);

    // Without model paths, create may fail or create empty context - both are valid
    struct llama_diffusion_ctx * ctx = llama_diffusion_create(params);

    if (ctx) {
        // If context was created, verify it's not ready (no models loaded)
        bool ready = llama_diffusion_is_ready(ctx);
        TEST_ASSERT(!ready, "Context without models should not be ready");
        printf("  Created SD3 diffusion context (not ready - no models)\n");
        llama_diffusion_free(ctx);
    } else {
        printf("  SD3 diffusion context creation deferred (no models specified)\n");
    }

    // Free with nullptr should not crash
    llama_diffusion_free(nullptr);

    TEST_PASS("test_sd3_diffusion_ctx");
    return 0;
}

// Test SD3 DiT context getters
static int test_sd3_dit_getters() {
    struct llama_dit_params params = llama_dit_default_params(LLAMA_DIT_SD3_MEDIUM);
    struct llama_dit_ctx * ctx = llama_dit_create(params);
    TEST_ASSERT(ctx != nullptr, "Should create DiT context");

    int hidden_size = llama_dit_get_hidden_size(ctx);
    TEST_ASSERT(hidden_size == 1536, "Hidden size should be 1536");

    int num_heads = llama_dit_get_num_heads(ctx);
    TEST_ASSERT(num_heads == 24, "Num heads should be 24");

    int context_dim = llama_dit_get_context_dim(ctx);
    TEST_ASSERT(context_dim == 4096, "Context dim should be 4096");

    int patch_size = llama_dit_get_patch_size(ctx);
    TEST_ASSERT(patch_size == 2, "Patch size should be 2");

    bool uses_rope = llama_dit_uses_rope(ctx);
    TEST_ASSERT(uses_rope == true, "Should use RoPE");

    bool uses_guidance = llama_dit_uses_guidance(ctx);
    TEST_ASSERT(uses_guidance == false, "SD3 should not use guidance");

    // Test latent size calculation (1024px image -> 128 latent, divide by 8)
    int latent_size = llama_dit_get_latent_size(ctx, 1024);
    TEST_ASSERT(latent_size == 128, "1024px should give 128 latent size");

    // Test num patches calculation (128x128 latent with patch_size=2 -> 64x64 = 4096 patches)
    int num_patches = llama_dit_get_num_patches(ctx, 128, 128);
    TEST_ASSERT(num_patches == 4096, "128x128 latent should give 4096 patches");

    printf("  DiT getters: hidden=%d, heads=%d, context=%d, patch=%d, rope=%d, guidance=%d\n",
           hidden_size, num_heads, context_dim, patch_size, uses_rope, uses_guidance);
    printf("  Latent calculation: 1024px -> %d latent -> %d patches\n", latent_size, num_patches);

    llama_dit_free(ctx);
    TEST_PASS("test_sd3_dit_getters");
    return 0;
}

// Test SD3 Medium vs Large differences
static int test_sd3_medium_vs_large() {
    struct llama_dit_params medium_params = llama_dit_default_params(LLAMA_DIT_SD3_MEDIUM);
    struct llama_dit_params large_params = llama_dit_default_params(LLAMA_DIT_SD3_LARGE);

    // Hidden size differences
    TEST_ASSERT(medium_params.hidden_size == 1536, "SD3 Medium hidden size should be 1536");
    TEST_ASSERT(large_params.hidden_size == 2048, "SD3 Large hidden size should be 2048");

    // Number of heads differences
    TEST_ASSERT(medium_params.num_heads == 24, "SD3 Medium should have 24 heads");
    TEST_ASSERT(large_params.num_heads == 32, "SD3 Large should have 32 heads");

    // Number of layers (MMDiT blocks) differences
    TEST_ASSERT(medium_params.num_double_blocks == 24, "SD3 Medium should have 24 layers (as double_blocks)");
    TEST_ASSERT(large_params.num_double_blocks == 38, "SD3 Large should have 38 layers (as double_blocks)");

    // Both should have same head_dim
    TEST_ASSERT(medium_params.head_dim == 64, "SD3 Medium head_dim should be 64");
    TEST_ASSERT(large_params.head_dim == 64, "SD3 Large head_dim should be 64");

    // Both should use same features
    TEST_ASSERT(medium_params.qk_norm == large_params.qk_norm, "Both should use same qk_norm setting");
    TEST_ASSERT(medium_params.joint_attention == large_params.joint_attention, "Both should use joint attention");
    TEST_ASSERT(medium_params.use_rope == large_params.use_rope, "Both should use RoPE");

    printf("  SD3 Medium: hidden=%d, heads=%d, layers=%d, head_dim=%d\n",
           medium_params.hidden_size, medium_params.num_heads,
           medium_params.num_double_blocks, medium_params.head_dim);
    printf("  SD3 Large:  hidden=%d, heads=%d, layers=%d, head_dim=%d\n",
           large_params.hidden_size, large_params.num_heads,
           large_params.num_double_blocks, large_params.head_dim);

    TEST_PASS("test_sd3_medium_vs_large");
    return 0;
}

int main() {
    printf("=== SD3 Unit Tests ===\n\n");

    int failures = 0;

    // Diffusion pipeline tests
    failures += test_sd3_medium_default_params();
    failures += test_sd3_large_default_params();
    failures += test_sd3_type_names();
    failures += test_sd3_recommended_size();
    failures += test_sd3_diffusion_ctx();

    // DiT architecture tests
    failures += test_sd3_dit_params();
    failures += test_sd3_dit_type_names();
    failures += test_sd3_dit_null_handling();
    failures += test_sd3_dit_getters();
    failures += test_sd3_medium_vs_large();
    failures += test_sd3_vs_flux();

    // Flow matching scheduler tests
    failures += test_sd3_flow_matching_scheduler();

    printf("\n=== Test Summary ===\n");
    if (failures == 0) {
        printf("All tests passed!\n");
    } else {
        printf("%d test(s) failed.\n", failures);
    }

    return failures > 0 ? 1 : 0;
}
