// Test program for FLUX-specific features in the llama diffusion pipeline
// Tests FLUX DiT parameters, flow matching scheduler, and pipeline integration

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

// Test FLUX default params
static int test_flux_default_params() {
    struct llama_diffusion_params params =
        llama_diffusion_default_params(LLAMA_DIFFUSION_FLUX);
    TEST_ASSERT(params.type == LLAMA_DIFFUSION_FLUX, "Type should be FLUX");
    TEST_ASSERT(params.scheduler_type == LLAMA_SCHEDULER_FLOW_MATCH, "Should use flow matching scheduler");
    TEST_ASSERT(params.default_width == 1024, "FLUX default width should be 1024");
    TEST_ASSERT(params.default_height == 1024, "FLUX default height should be 1024");
    TEST_ASSERT(params.default_steps > 0, "FLUX default steps should be positive");
    TEST_ASSERT(params.default_cfg_scale > 0, "FLUX default cfg_scale should be positive");
    printf("  FLUX defaults: %dx%d, %d steps, cfg_scale=%.1f\n",
           params.default_width, params.default_height,
           params.default_steps, params.default_cfg_scale);
    TEST_PASS("test_flux_default_params");
    return 0;
}

// Test FLUX DiT params (FLUX Dev)
static int test_flux_dit_params() {
    struct llama_dit_params params =
        llama_dit_default_params(LLAMA_DIT_FLUX_DEV);
    TEST_ASSERT(params.type == LLAMA_DIT_FLUX_DEV, "Type should be FLUX_DEV");
    TEST_ASSERT(params.hidden_size == 3072, "Hidden size should be 3072");
    TEST_ASSERT(params.num_heads == 24, "Num heads should be 24");
    TEST_ASSERT(params.head_dim == 128, "Head dim should be 128 (3072/24)");
    TEST_ASSERT(params.use_rope == true, "Should use RoPE");
    TEST_ASSERT(params.num_double_blocks == 19, "Should have 19 double blocks");
    TEST_ASSERT(params.num_single_blocks == 38, "Should have 38 single blocks");
    TEST_ASSERT(params.in_channels == 16, "Input channels should be 16");
    TEST_ASSERT(params.patch_size == 2, "Patch size should be 2");
    TEST_ASSERT(params.context_dim == 4096, "Context dim should be 4096 (T5-XXL)");
    TEST_ASSERT(params.pooled_dim == 768, "Pooled dim should be 768 (CLIP)");
    TEST_ASSERT(params.qk_norm == true, "Should use QK normalization");
    TEST_ASSERT(params.guidance_embed == true, "FLUX Dev should have guidance embedding");
    printf("  FLUX Dev: hidden=%d, heads=%d, double=%d, single=%d\n",
           params.hidden_size, params.num_heads,
           params.num_double_blocks, params.num_single_blocks);
    TEST_PASS("test_flux_dit_params");
    return 0;
}

// Test FLUX Schnell params (distilled, no guidance)
static int test_flux_schnell_params() {
    struct llama_dit_params params =
        llama_dit_default_params(LLAMA_DIT_FLUX_SCHNELL);
    TEST_ASSERT(params.type == LLAMA_DIT_FLUX_SCHNELL, "Type should be FLUX_SCHNELL");
    TEST_ASSERT(params.guidance_embed == false, "Schnell should not have guidance embed");
    TEST_ASSERT(params.hidden_size == 3072, "Schnell hidden size should match Dev");
    TEST_ASSERT(params.num_double_blocks == 19, "Schnell should have same architecture as Dev");
    TEST_ASSERT(params.num_single_blocks == 38, "Schnell should have same architecture as Dev");
    printf("  FLUX Schnell: guidance_embed=%d (distilled for fast inference)\n",
           params.guidance_embed);
    TEST_PASS("test_flux_schnell_params");
    return 0;
}

// Test flow matching scheduler creation
static int test_flux_flow_matching_scheduler() {
    struct llama_scheduler_params params = llama_scheduler_default_params();
    params.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;
    params.shift = 3.0f;  // Typical shift for FLUX models

    struct llama_scheduler_ctx * ctx = llama_scheduler_create(params);
    TEST_ASSERT(ctx != nullptr, "Should create flow matching scheduler");

    // Verify scheduler name
    const char * name = llama_scheduler_type_name(LLAMA_SCHEDULER_FLOW_MATCH);
    TEST_ASSERT(name != nullptr, "Scheduler name should not be null");
    TEST_ASSERT(strstr(name, "Flow") != nullptr, "Name should contain 'Flow'");
    printf("  Flow matching scheduler: %s\n", name);

    if (ctx) {
        // Test setting timesteps for flow matching
        int num_steps = 20;
        llama_scheduler_set_timesteps(ctx, num_steps);

        int actual_steps = llama_scheduler_get_num_inference_steps(ctx);
        TEST_ASSERT(actual_steps == num_steps, "Steps should match requested");
        printf("  Configured for %d inference steps\n", actual_steps);

        llama_scheduler_free(ctx);
    }
    TEST_PASS("test_flux_flow_matching_scheduler");
    return 0;
}

// Test DiT null handling
static int test_flux_dit_null_handling() {
    // Forward with null ctx should return null
    struct ggml_tensor * result = llama_dit_forward(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    TEST_ASSERT(result == nullptr, "Should return null for null ctx");

    // Create a context and test with null gctx
    struct llama_dit_params params = llama_dit_default_params(LLAMA_DIT_FLUX_DEV);
    struct llama_dit_ctx * ctx = llama_dit_create(params);
    TEST_ASSERT(ctx != nullptr, "Should create DiT context");

    result = llama_dit_forward(ctx, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    TEST_ASSERT(result == nullptr, "Should return null for null gctx");

    llama_dit_free(ctx);
    llama_dit_free(nullptr);  // Should not crash

    TEST_PASS("test_flux_dit_null_handling");
    return 0;
}

// Test FLUX context creation (without models)
static int test_flux_diffusion_ctx() {
    struct llama_diffusion_params params =
        llama_diffusion_default_params(LLAMA_DIFFUSION_FLUX);

    // Without model paths, create may fail or create empty context - both are valid
    struct llama_diffusion_ctx * ctx = llama_diffusion_create(params);

    if (ctx) {
        // If context was created, verify it's not ready (no models loaded)
        bool ready = llama_diffusion_is_ready(ctx);
        TEST_ASSERT(!ready, "Context without models should not be ready");
        printf("  Created FLUX diffusion context (not ready - no models)\n");
        llama_diffusion_free(ctx);
    } else {
        printf("  FLUX diffusion context creation deferred (no models specified)\n");
    }

    // Free with nullptr should not crash
    llama_diffusion_free(nullptr);

    TEST_PASS("test_flux_diffusion_ctx");
    return 0;
}

// Test FLUX type name
static int test_flux_type_name() {
    const char * name = llama_diffusion_type_name(LLAMA_DIFFUSION_FLUX);
    TEST_ASSERT(name != nullptr, "Name should not be null");
    TEST_ASSERT(strstr(name, "FLUX") != nullptr, "Name should contain FLUX");
    printf("  FLUX type name: %s\n", name);
    TEST_PASS("test_flux_type_name");
    return 0;
}

// Test FLUX recommended sizes
static int test_flux_recommended_size() {
    int width, height;
    llama_diffusion_get_recommended_size(LLAMA_DIFFUSION_FLUX, &width, &height);
    TEST_ASSERT(width == 1024, "FLUX recommended width should be 1024");
    TEST_ASSERT(height == 1024, "FLUX recommended height should be 1024");
    printf("  FLUX recommended size: %dx%d\n", width, height);
    TEST_PASS("test_flux_recommended_size");
    return 0;
}

// Test FLUX DiT context getters
static int test_flux_dit_getters() {
    struct llama_dit_params params = llama_dit_default_params(LLAMA_DIT_FLUX_DEV);
    struct llama_dit_ctx * ctx = llama_dit_create(params);
    TEST_ASSERT(ctx != nullptr, "Should create DiT context");

    int hidden_size = llama_dit_get_hidden_size(ctx);
    TEST_ASSERT(hidden_size == 3072, "Hidden size should be 3072");

    int num_heads = llama_dit_get_num_heads(ctx);
    TEST_ASSERT(num_heads == 24, "Num heads should be 24");

    int context_dim = llama_dit_get_context_dim(ctx);
    TEST_ASSERT(context_dim == 4096, "Context dim should be 4096");

    int patch_size = llama_dit_get_patch_size(ctx);
    TEST_ASSERT(patch_size == 2, "Patch size should be 2");

    bool uses_rope = llama_dit_uses_rope(ctx);
    TEST_ASSERT(uses_rope == true, "Should use RoPE");

    bool uses_guidance = llama_dit_uses_guidance(ctx);
    TEST_ASSERT(uses_guidance == true, "FLUX Dev should use guidance");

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
    TEST_PASS("test_flux_dit_getters");
    return 0;
}

// Test FLUX vs SD3 differences
static int test_flux_vs_sd3() {
    // FLUX uses double blocks + single blocks
    struct llama_dit_params flux_params = llama_dit_default_params(LLAMA_DIT_FLUX_DEV);
    TEST_ASSERT(flux_params.num_double_blocks == 19, "FLUX should have 19 double blocks");
    TEST_ASSERT(flux_params.num_single_blocks == 38, "FLUX should have 38 single blocks");
    TEST_ASSERT(flux_params.num_mmdit_blocks == 0, "FLUX should not use MMDiT blocks");
    TEST_ASSERT(flux_params.joint_attention == false, "FLUX uses separate double/single, not joint");

    // SD3 uses MMDiT blocks with joint attention
    struct llama_dit_params sd3_params = llama_dit_default_params(LLAMA_DIT_SD3_MEDIUM);
    // Since 2ee9d8ed5 SD3's MMDiT blocks are LOADED AS double_blocks; num_mmdit_blocks is 0.
    TEST_ASSERT(sd3_params.num_double_blocks == 24, "SD3 Medium: 24 MMDiT blocks, loaded as double_blocks");
    TEST_ASSERT(sd3_params.num_mmdit_blocks == 0, "SD3 num_mmdit_blocks is 0 -- the blocks are double_blocks");
    TEST_ASSERT(sd3_params.num_single_blocks == 0, "SD3 should not use single blocks");
    TEST_ASSERT(sd3_params.joint_attention == true, "SD3 should use joint attention");

    // Both FLUX and SD3 use QK normalization for training stability
    TEST_ASSERT(flux_params.qk_norm == true, "FLUX should use QK normalization");
    TEST_ASSERT(sd3_params.qk_norm == true, "SD3 should use QK normalization");

    printf("  FLUX: double=%d, single=%d, mmdit=%d, qk_norm=%d\n",
           flux_params.num_double_blocks, flux_params.num_single_blocks,
           flux_params.num_mmdit_blocks, flux_params.qk_norm);
    printf("  SD3:  double=%d, single=%d, mmdit=%d, qk_norm=%d\n",
           sd3_params.num_double_blocks, sd3_params.num_single_blocks,
           sd3_params.num_mmdit_blocks, sd3_params.qk_norm);

    TEST_PASS("test_flux_vs_sd3");
    return 0;
}

// Test FLUX DiT type names
static int test_flux_dit_type_names() {
    const char * dev_name = llama_dit_type_name(LLAMA_DIT_FLUX_DEV);
    TEST_ASSERT(dev_name != nullptr, "FLUX Dev name should not be null");
    TEST_ASSERT(strstr(dev_name, "FLUX") != nullptr, "Name should contain FLUX");
    TEST_ASSERT(strstr(dev_name, "Dev") != nullptr, "Name should contain Dev");

    const char * schnell_name = llama_dit_type_name(LLAMA_DIT_FLUX_SCHNELL);
    TEST_ASSERT(schnell_name != nullptr, "FLUX Schnell name should not be null");
    TEST_ASSERT(strstr(schnell_name, "FLUX") != nullptr, "Name should contain FLUX");
    TEST_ASSERT(strstr(schnell_name, "Schnell") != nullptr, "Name should contain Schnell");

    printf("  DiT type names: '%s', '%s'\n", dev_name, schnell_name);

    TEST_PASS("test_flux_dit_type_names");
    return 0;
}

// Test flow matching with FLUX-typical parameters
static int test_flux_flow_matching_step() {
    struct llama_scheduler_params params = llama_scheduler_default_params();
    params.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;
    params.shift = 3.0f;  // FLUX typical shift

    struct llama_scheduler_ctx * ctx = llama_scheduler_create(params);
    TEST_ASSERT(ctx != nullptr, "Should create flow matching scheduler");

    // Typical FLUX inference steps
    int num_steps = 28;  // FLUX Dev default
    llama_scheduler_set_timesteps(ctx, num_steps);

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
    TEST_PASS("test_flux_flow_matching_step");
    return 0;
}

// Test FLUX Dev vs Schnell guidance differences
static int test_flux_guidance_differences() {
    // FLUX Dev has guidance embedding (for CFG during training)
    struct llama_dit_params dev_params = llama_dit_default_params(LLAMA_DIT_FLUX_DEV);
    TEST_ASSERT(dev_params.guidance_embed == true, "Dev should have guidance embedding");
    TEST_ASSERT(dev_params.guidance_embed_dim == 256, "Dev guidance dim should be 256");

    // FLUX Schnell is distilled without guidance (faster inference)
    struct llama_dit_params schnell_params = llama_dit_default_params(LLAMA_DIT_FLUX_SCHNELL);
    TEST_ASSERT(schnell_params.guidance_embed == false, "Schnell should not have guidance embedding");

    // Create contexts and verify
    struct llama_dit_ctx * dev_ctx = llama_dit_create(dev_params);
    struct llama_dit_ctx * schnell_ctx = llama_dit_create(schnell_params);

    TEST_ASSERT(dev_ctx != nullptr, "Should create Dev context");
    TEST_ASSERT(schnell_ctx != nullptr, "Should create Schnell context");

    bool dev_uses_guidance = llama_dit_uses_guidance(dev_ctx);
    bool schnell_uses_guidance = llama_dit_uses_guidance(schnell_ctx);

    TEST_ASSERT(dev_uses_guidance == true, "Dev context should use guidance");
    TEST_ASSERT(schnell_uses_guidance == false, "Schnell context should not use guidance");

    printf("  FLUX Dev: guidance_embed=%d (supports CFG)\n", dev_uses_guidance);
    printf("  FLUX Schnell: guidance_embed=%d (distilled, faster)\n", schnell_uses_guidance);

    llama_dit_free(dev_ctx);
    llama_dit_free(schnell_ctx);

    TEST_PASS("test_flux_guidance_differences");
    return 0;
}

int main() {
    printf("=== FLUX Unit Tests ===\n\n");

    int failures = 0;

    // Diffusion pipeline tests
    failures += test_flux_default_params();
    failures += test_flux_type_name();
    failures += test_flux_recommended_size();
    failures += test_flux_diffusion_ctx();

    // DiT architecture tests
    failures += test_flux_dit_params();
    failures += test_flux_schnell_params();
    failures += test_flux_dit_null_handling();
    failures += test_flux_dit_getters();
    failures += test_flux_dit_type_names();
    failures += test_flux_vs_sd3();
    failures += test_flux_guidance_differences();

    // Flow matching scheduler tests
    failures += test_flux_flow_matching_scheduler();
    failures += test_flux_flow_matching_step();

    printf("\n=== Test Summary ===\n");
    if (failures == 0) {
        printf("All tests passed!\n");
    } else {
        printf("%d test(s) failed.\n", failures);
    }

    return failures > 0 ? 1 : 0;
}
