// Test program for FLUX.2 and Kontext features in the llama diffusion pipeline
// Tests FLUX.2 Dev, FLUX.2 Klein, and FLUX Kontext model types, DiT parameters, and pipeline integration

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

// Test FLUX.2 Dev default params
static int test_flux2_dev_params() {
    struct llama_diffusion_params params =
        llama_diffusion_default_params(LLAMA_DIFFUSION_FLUX2_DEV);
    TEST_ASSERT(params.type == LLAMA_DIFFUSION_FLUX2_DEV, "Type should be FLUX2_DEV");
    TEST_ASSERT(params.scheduler_type == LLAMA_SCHEDULER_FLOW_MATCH, "Should use flow matching scheduler");
    TEST_ASSERT(params.default_width == 1024, "FLUX.2 Dev default width should be 1024");
    TEST_ASSERT(params.default_height == 1024, "FLUX.2 Dev default height should be 1024");
    TEST_ASSERT(params.default_steps == 28, "FLUX.2 Dev default steps should be 28");
    TEST_ASSERT(fabsf(params.default_cfg_scale - 3.5f) < 0.01f, "FLUX.2 Dev default cfg_scale should be 3.5");
    printf("  FLUX.2 Dev defaults: %dx%d, %d steps, cfg_scale=%.1f\n",
           params.default_width, params.default_height,
           params.default_steps, params.default_cfg_scale);

    // Test DiT params
    struct llama_dit_params dit_params =
        llama_dit_default_params(LLAMA_DIT_FLUX2_DEV);
    TEST_ASSERT(dit_params.type == LLAMA_DIT_FLUX2_DEV, "DiT type should be FLUX2_DEV");
    TEST_ASSERT(dit_params.hidden_size == 3072, "FLUX.2 Dev hidden size should be 3072");
    TEST_ASSERT(dit_params.num_heads == 24, "FLUX.2 Dev num heads should be 24");
    TEST_ASSERT(dit_params.num_double_blocks == 19, "FLUX.2 Dev should have 19 double blocks");
    TEST_ASSERT(dit_params.num_single_blocks == 38, "FLUX.2 Dev should have 38 single blocks");
    TEST_ASSERT(dit_params.guidance_embed == true, "FLUX.2 Dev should use guidance embedding");
    TEST_ASSERT(dit_params.qk_norm == true, "FLUX.2 Dev should use QK normalization");
    TEST_ASSERT(dit_params.use_rope == true, "FLUX.2 Dev should use RoPE");
    printf("  FLUX.2 Dev DiT: hidden=%d, heads=%d, double=%d, single=%d, guidance=%d\n",
           dit_params.hidden_size, dit_params.num_heads,
           dit_params.num_double_blocks, dit_params.num_single_blocks,
           dit_params.guidance_embed);

    TEST_PASS("test_flux2_dev_params");
    return 0;
}

// Test FLUX.2 Klein default params (smaller/faster variant)
static int test_flux2_klein_params() {
    struct llama_diffusion_params params =
        llama_diffusion_default_params(LLAMA_DIFFUSION_FLUX2_KLEIN);
    TEST_ASSERT(params.type == LLAMA_DIFFUSION_FLUX2_KLEIN, "Type should be FLUX2_KLEIN");
    TEST_ASSERT(params.scheduler_type == LLAMA_SCHEDULER_FLOW_MATCH, "Should use flow matching scheduler");
    TEST_ASSERT(params.default_width == 1024, "FLUX.2 Klein default width should be 1024");
    TEST_ASSERT(params.default_height == 1024, "FLUX.2 Klein default height should be 1024");
    TEST_ASSERT(params.default_steps == 4, "FLUX.2 Klein is step-distilled: 4 default steps");
    TEST_ASSERT(fabsf(params.default_cfg_scale - 1.0f) < 0.01f, "FLUX.2 Klein distilled: cfg_scale 1.0, no CFG");
    printf("  FLUX.2 Klein defaults: %dx%d, %d steps, cfg_scale=%.1f\n",
           params.default_width, params.default_height,
           params.default_steps, params.default_cfg_scale);

    // Test DiT params - Klein is smaller
    struct llama_dit_params dit_params =
        llama_dit_default_params(LLAMA_DIT_FLUX2_KLEIN);
    TEST_ASSERT(dit_params.type == LLAMA_DIT_FLUX2_KLEIN, "DiT type should be FLUX2_KLEIN");
    // Klein 9B (2ee9d8ed5): hidden 4096, 32 heads, 8 double + 24 single, NO guidance embedding.
    TEST_ASSERT(dit_params.hidden_size == 4096, "FLUX.2 Klein 9B hidden size is 4096");
    TEST_ASSERT(dit_params.num_heads == 32, "FLUX.2 Klein 9B has 32 heads");
    TEST_ASSERT(dit_params.num_double_blocks == 8, "FLUX.2 Klein 9B has 8 double blocks");
    TEST_ASSERT(dit_params.num_single_blocks == 24, "FLUX.2 Klein 9B has 24 single blocks");
    TEST_ASSERT(dit_params.guidance_embed == false, "FLUX.2 Klein is distilled: no guidance embedding");
    TEST_ASSERT(dit_params.qk_norm == true, "FLUX.2 Klein should use QK normalization");
    printf("  FLUX.2 Klein DiT: hidden=%d, heads=%d, double=%d, single=%d\n",
           dit_params.hidden_size, dit_params.num_heads,
           dit_params.num_double_blocks, dit_params.num_single_blocks);

    TEST_PASS("test_flux2_klein_params");
    return 0;
}

// Test FLUX Kontext default params (image editing with conditioning)
static int test_kontext_params() {
    struct llama_diffusion_params params =
        llama_diffusion_default_params(LLAMA_DIFFUSION_FLUX_KONTEXT);
    TEST_ASSERT(params.type == LLAMA_DIFFUSION_FLUX_KONTEXT, "Type should be FLUX_KONTEXT");
    TEST_ASSERT(params.scheduler_type == LLAMA_SCHEDULER_FLOW_MATCH, "Should use flow matching scheduler");
    TEST_ASSERT(params.default_width == 1024, "FLUX Kontext default width should be 1024");
    TEST_ASSERT(params.default_height == 1024, "FLUX Kontext default height should be 1024");
    TEST_ASSERT(params.default_steps == 28, "FLUX Kontext default steps should be 28");
    TEST_ASSERT(fabsf(params.default_cfg_scale - 3.5f) < 0.01f, "FLUX Kontext default cfg_scale should be 3.5");
    printf("  FLUX Kontext defaults: %dx%d, %d steps, cfg_scale=%.1f\n",
           params.default_width, params.default_height,
           params.default_steps, params.default_cfg_scale);

    // Test DiT params - Kontext uses full FLUX architecture with image conditioning
    struct llama_dit_params dit_params =
        llama_dit_default_params(LLAMA_DIT_FLUX_KONTEXT);
    TEST_ASSERT(dit_params.type == LLAMA_DIT_FLUX_KONTEXT, "DiT type should be FLUX_KONTEXT");
    TEST_ASSERT(dit_params.hidden_size == 3072, "FLUX Kontext hidden size should be 3072");
    TEST_ASSERT(dit_params.num_heads == 24, "FLUX Kontext num heads should be 24");
    TEST_ASSERT(dit_params.num_double_blocks == 19, "FLUX Kontext should have 19 double blocks");
    TEST_ASSERT(dit_params.num_single_blocks == 38, "FLUX Kontext should have 38 single blocks");
    TEST_ASSERT(dit_params.guidance_embed == true, "FLUX Kontext should use guidance embedding");
    TEST_ASSERT(dit_params.in_channels == 16, "FLUX Kontext input channels should be 16");
    printf("  FLUX Kontext DiT: hidden=%d, heads=%d, double=%d, single=%d, guidance=%d\n",
           dit_params.hidden_size, dit_params.num_heads,
           dit_params.num_double_blocks, dit_params.num_single_blocks,
           dit_params.guidance_embed);

    TEST_PASS("test_kontext_params");
    return 0;
}

// Test FLUX.2 type names
static int test_flux2_type_names() {
    // Diffusion type names
    const char * dev_name = llama_diffusion_type_name(LLAMA_DIFFUSION_FLUX2_DEV);
    TEST_ASSERT(dev_name != nullptr, "FLUX.2 Dev name should not be null");
    TEST_ASSERT(strstr(dev_name, "FLUX.2") != nullptr, "Name should contain 'FLUX.2'");
    TEST_ASSERT(strstr(dev_name, "Dev") != nullptr, "Name should contain 'Dev'");

    const char * klein_name = llama_diffusion_type_name(LLAMA_DIFFUSION_FLUX2_KLEIN);
    TEST_ASSERT(klein_name != nullptr, "FLUX.2 Klein name should not be null");
    TEST_ASSERT(strstr(klein_name, "FLUX.2") != nullptr, "Name should contain 'FLUX.2'");
    TEST_ASSERT(strstr(klein_name, "Klein") != nullptr, "Name should contain 'Klein'");

    const char * kontext_name = llama_diffusion_type_name(LLAMA_DIFFUSION_FLUX_KONTEXT);
    TEST_ASSERT(kontext_name != nullptr, "FLUX Kontext name should not be null");
    TEST_ASSERT(strstr(kontext_name, "FLUX") != nullptr, "Name should contain 'FLUX'");
    TEST_ASSERT(strstr(kontext_name, "Kontext") != nullptr, "Name should contain 'Kontext'");

    printf("  Diffusion type names: '%s', '%s', '%s'\n", dev_name, klein_name, kontext_name);

    // DiT type names
    const char * dit_dev_name = llama_dit_type_name(LLAMA_DIT_FLUX2_DEV);
    TEST_ASSERT(dit_dev_name != nullptr, "FLUX.2 Dev DiT name should not be null");
    TEST_ASSERT(strstr(dit_dev_name, "FLUX.2") != nullptr, "DiT name should contain 'FLUX.2'");

    const char * dit_klein_name = llama_dit_type_name(LLAMA_DIT_FLUX2_KLEIN);
    TEST_ASSERT(dit_klein_name != nullptr, "FLUX.2 Klein DiT name should not be null");
    TEST_ASSERT(strstr(dit_klein_name, "Klein") != nullptr, "DiT name should contain 'Klein'");

    const char * dit_kontext_name = llama_dit_type_name(LLAMA_DIT_FLUX_KONTEXT);
    TEST_ASSERT(dit_kontext_name != nullptr, "FLUX Kontext DiT name should not be null");
    TEST_ASSERT(strstr(dit_kontext_name, "Kontext") != nullptr, "DiT name should contain 'Kontext'");

    printf("  DiT type names: '%s', '%s', '%s'\n", dit_dev_name, dit_klein_name, dit_kontext_name);

    TEST_PASS("test_flux2_type_names");
    return 0;
}

// Test FLUX.2 recommended sizes
static int test_flux2_recommended_size() {
    int width, height;

    llama_diffusion_get_recommended_size(LLAMA_DIFFUSION_FLUX2_DEV, &width, &height);
    TEST_ASSERT(width == 1024, "FLUX.2 Dev recommended width should be 1024");
    TEST_ASSERT(height == 1024, "FLUX.2 Dev recommended height should be 1024");
    printf("  FLUX.2 Dev recommended size: %dx%d\n", width, height);

    llama_diffusion_get_recommended_size(LLAMA_DIFFUSION_FLUX2_KLEIN, &width, &height);
    TEST_ASSERT(width == 1024, "FLUX.2 Klein recommended width should be 1024");
    TEST_ASSERT(height == 1024, "FLUX.2 Klein recommended height should be 1024");
    printf("  FLUX.2 Klein recommended size: %dx%d\n", width, height);

    llama_diffusion_get_recommended_size(LLAMA_DIFFUSION_FLUX_KONTEXT, &width, &height);
    TEST_ASSERT(width == 1024, "FLUX Kontext recommended width should be 1024");
    TEST_ASSERT(height == 1024, "FLUX Kontext recommended height should be 1024");
    printf("  FLUX Kontext recommended size: %dx%d\n", width, height);

    TEST_PASS("test_flux2_recommended_size");
    return 0;
}

// Test FLUX.2 vs FLUX.1 differences
static int test_flux2_vs_flux1() {
    // FLUX.1 Dev params
    struct llama_dit_params flux1_params = llama_dit_default_params(LLAMA_DIT_FLUX_DEV);

    // FLUX.2 Dev params
    struct llama_dit_params flux2_params = llama_dit_default_params(LLAMA_DIT_FLUX2_DEV);

    // Both should have same architecture
    TEST_ASSERT(flux1_params.hidden_size == flux2_params.hidden_size,
                "FLUX.1 and FLUX.2 Dev should have same hidden size");
    TEST_ASSERT(flux1_params.num_heads == flux2_params.num_heads,
                "FLUX.1 and FLUX.2 Dev should have same number of heads");
    TEST_ASSERT(flux1_params.num_double_blocks == flux2_params.num_double_blocks,
                "FLUX.1 and FLUX.2 Dev should have same double block count");
    TEST_ASSERT(flux1_params.num_single_blocks == flux2_params.num_single_blocks,
                "FLUX.1 and FLUX.2 Dev should have same single block count");

    // Both use guidance embedding
    TEST_ASSERT(flux1_params.guidance_embed == true, "FLUX.1 Dev should use guidance embedding");
    TEST_ASSERT(flux2_params.guidance_embed == true, "FLUX.2 Dev should use guidance embedding");

    printf("  FLUX.1 Dev: hidden=%d, heads=%d, double=%d, single=%d\n",
           flux1_params.hidden_size, flux1_params.num_heads,
           flux1_params.num_double_blocks, flux1_params.num_single_blocks);
    printf("  FLUX.2 Dev: hidden=%d, heads=%d, double=%d, single=%d\n",
           flux2_params.hidden_size, flux2_params.num_heads,
           flux2_params.num_double_blocks, flux2_params.num_single_blocks);

    TEST_PASS("test_flux2_vs_flux1");
    return 0;
}

// Test FLUX.2 Klein vs Dev differences
static int test_flux2_klein_vs_dev() {
    struct llama_dit_params dev_params = llama_dit_default_params(LLAMA_DIT_FLUX2_DEV);
    struct llama_dit_params klein_params = llama_dit_default_params(LLAMA_DIT_FLUX2_KLEIN);

    // Klein 9B is WIDER but SHALLOWER than Dev: hidden 4096 vs 3072 and 32 vs 24
    // heads, against 8+24 blocks vs Dev's 19+38. "Smaller" is depth, not width.
    TEST_ASSERT(klein_params.hidden_size == 4096 && dev_params.hidden_size == 3072,
                "FLUX.2 Klein 9B is wider than Dev (4096 vs 3072)");
    TEST_ASSERT(klein_params.num_heads == 32 && dev_params.num_heads == 24,
                "FLUX.2 Klein 9B has more heads than Dev (32 vs 24)");
    TEST_ASSERT(klein_params.num_double_blocks < dev_params.num_double_blocks,
                "FLUX.2 Klein has fewer double blocks than Dev");
    TEST_ASSERT(klein_params.num_single_blocks < dev_params.num_single_blocks,
                "FLUX.2 Klein has fewer single blocks than Dev");

    // But both should use same core features
    TEST_ASSERT(klein_params.qk_norm == dev_params.qk_norm, "Both should use QK normalization");
    TEST_ASSERT(klein_params.use_rope == dev_params.use_rope, "Both should use RoPE");
    TEST_ASSERT(dev_params.guidance_embed == true && klein_params.guidance_embed == false,
                "Dev has guidance embedding; distilled Klein does not");
    TEST_ASSERT(dev_params.patch_size == 2 && klein_params.patch_size == 1,
                "Dev patchifies at 2; Klein's 32-ch VAE needs no additional patchification (patch_size 1)");

    printf("  FLUX.2 Dev:   hidden=%d, heads=%d, double=%d, single=%d\n",
           dev_params.hidden_size, dev_params.num_heads,
           dev_params.num_double_blocks, dev_params.num_single_blocks);
    printf("  FLUX.2 Klein: hidden=%d, heads=%d, double=%d, single=%d\n",
           klein_params.hidden_size, klein_params.num_heads,
           klein_params.num_double_blocks, klein_params.num_single_blocks);

    TEST_PASS("test_flux2_klein_vs_dev");
    return 0;
}

// Test FLUX.2 DiT context creation
static int test_flux2_dit_context() {
    // Create FLUX.2 Dev context
    struct llama_dit_params dev_params = llama_dit_default_params(LLAMA_DIT_FLUX2_DEV);
    struct llama_dit_ctx * dev_ctx = llama_dit_create(dev_params);
    TEST_ASSERT(dev_ctx != nullptr, "Should create FLUX.2 Dev DiT context");

    int hidden_size = llama_dit_get_hidden_size(dev_ctx);
    TEST_ASSERT(hidden_size == 3072, "Hidden size should be 3072");

    int num_heads = llama_dit_get_num_heads(dev_ctx);
    TEST_ASSERT(num_heads == 24, "Num heads should be 24");

    bool uses_guidance = llama_dit_uses_guidance(dev_ctx);
    TEST_ASSERT(uses_guidance == true, "Should use guidance");

    bool uses_rope = llama_dit_uses_rope(dev_ctx);
    TEST_ASSERT(uses_rope == true, "Should use RoPE");

    printf("  FLUX.2 Dev context: hidden=%d, heads=%d, guidance=%d, rope=%d\n",
           hidden_size, num_heads, uses_guidance, uses_rope);

    llama_dit_free(dev_ctx);

    // Create FLUX.2 Klein context
    struct llama_dit_params klein_params = llama_dit_default_params(LLAMA_DIT_FLUX2_KLEIN);
    struct llama_dit_ctx * klein_ctx = llama_dit_create(klein_params);
    TEST_ASSERT(klein_ctx != nullptr, "Should create FLUX.2 Klein DiT context");

    hidden_size = llama_dit_get_hidden_size(klein_ctx);
    TEST_ASSERT(hidden_size == 4096, "Klein 9B hidden size should be 4096");

    num_heads = llama_dit_get_num_heads(klein_ctx);
    TEST_ASSERT(num_heads == 32, "Klein 9B num heads should be 32");

    printf("  FLUX.2 Klein context: hidden=%d, heads=%d\n", hidden_size, num_heads);

    llama_dit_free(klein_ctx);

    // Create FLUX Kontext context
    struct llama_dit_params kontext_params = llama_dit_default_params(LLAMA_DIT_FLUX_KONTEXT);
    struct llama_dit_ctx * kontext_ctx = llama_dit_create(kontext_params);
    TEST_ASSERT(kontext_ctx != nullptr, "Should create FLUX Kontext DiT context");

    hidden_size = llama_dit_get_hidden_size(kontext_ctx);
    TEST_ASSERT(hidden_size == 3072, "Kontext hidden size should be 3072");

    printf("  FLUX Kontext context: hidden=%d\n", hidden_size);

    llama_dit_free(kontext_ctx);

    // Free nullptr should not crash
    llama_dit_free(nullptr);

    TEST_PASS("test_flux2_dit_context");
    return 0;
}

// Test FLUX.2 flow matching scheduler
static int test_flux2_flow_matching_scheduler() {
    struct llama_scheduler_params params = llama_scheduler_default_params();
    params.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;

    struct llama_scheduler_ctx * ctx = llama_scheduler_create(params);
    TEST_ASSERT(ctx != nullptr, "Should create flow matching scheduler");

    // Test with FLUX.2 Dev default steps
    int num_steps = 28;
    llama_scheduler_set_timesteps(ctx, num_steps);

    int actual_steps = llama_scheduler_get_num_inference_steps(ctx);
    TEST_ASSERT(actual_steps == num_steps, "Steps should match requested");
    printf("  Flow matching scheduler: %d steps\n", actual_steps);

    // Get sigmas to verify flow matching schedule
    int n_sigmas;
    const float * sigmas = llama_scheduler_get_sigmas(ctx, &n_sigmas);
    TEST_ASSERT(sigmas != nullptr, "Should get sigmas");
    TEST_ASSERT(n_sigmas == num_steps + 1, "Should have num_steps + 1 sigmas");

    // First sigma should be high (noisy), last should be 0 (clean)
    TEST_ASSERT(sigmas[0] > 0.0f, "First sigma should be positive");
    TEST_ASSERT(fabsf(sigmas[n_sigmas - 1]) < 1e-6f, "Last sigma should be ~0");

    printf("  Sigmas: [%.4f ... %.4f]\n", sigmas[0], sigmas[n_sigmas - 1]);

    llama_scheduler_free(ctx);

    // Test with FLUX.2 Klein default steps (faster)
    ctx = llama_scheduler_create(params);
    TEST_ASSERT(ctx != nullptr, "Should create scheduler for Klein");

    llama_scheduler_set_timesteps(ctx, 4);
    actual_steps = llama_scheduler_get_num_inference_steps(ctx);
    TEST_ASSERT(actual_steps == 4, "Klein's step-distilled default is 4 steps");
    printf("  Klein scheduler: %d steps\n", actual_steps);

    llama_scheduler_free(ctx);

    TEST_PASS("test_flux2_flow_matching_scheduler");
    return 0;
}

// Test FLUX.2 DiT latent/patch calculations
static int test_flux2_latent_calculations() {
    struct llama_dit_params params = llama_dit_default_params(LLAMA_DIT_FLUX2_DEV);
    struct llama_dit_ctx * ctx = llama_dit_create(params);
    TEST_ASSERT(ctx != nullptr, "Should create context");

    // Test latent size calculation (1024px image -> 128 latent, divide by 8)
    int latent_size = llama_dit_get_latent_size(ctx, 1024);
    TEST_ASSERT(latent_size == 128, "1024px should give 128 latent size");

    // Test num patches calculation (128x128 latent with patch_size=2 -> 64x64 = 4096 patches)
    int num_patches = llama_dit_get_num_patches(ctx, 128, 128);
    TEST_ASSERT(num_patches == 4096, "128x128 latent should give 4096 patches");

    // Test with different sizes
    latent_size = llama_dit_get_latent_size(ctx, 512);
    TEST_ASSERT(latent_size == 64, "512px should give 64 latent size");

    num_patches = llama_dit_get_num_patches(ctx, 64, 64);
    TEST_ASSERT(num_patches == 1024, "64x64 latent should give 1024 patches");

    printf("  Latent calculations:\n");
    printf("    1024px -> %d latent -> %d patches\n",
           llama_dit_get_latent_size(ctx, 1024),
           llama_dit_get_num_patches(ctx, 128, 128));
    printf("    512px -> %d latent -> %d patches\n",
           llama_dit_get_latent_size(ctx, 512),
           llama_dit_get_num_patches(ctx, 64, 64));

    llama_dit_free(ctx);

    TEST_PASS("test_flux2_latent_calculations");
    return 0;
}

// Test FLUX.2 diffusion context (without models)
static int test_flux2_diffusion_ctx() {
    // FLUX.2 Dev
    struct llama_diffusion_params dev_params =
        llama_diffusion_default_params(LLAMA_DIFFUSION_FLUX2_DEV);

    struct llama_diffusion_ctx * dev_ctx = llama_diffusion_create(dev_params);
    if (dev_ctx) {
        bool ready = llama_diffusion_is_ready(dev_ctx);
        TEST_ASSERT(!ready, "Context without models should not be ready");
        printf("  Created FLUX.2 Dev diffusion context (not ready - no models)\n");
        llama_diffusion_free(dev_ctx);
    } else {
        printf("  FLUX.2 Dev diffusion context creation deferred (no models specified)\n");
    }

    // FLUX.2 Klein
    struct llama_diffusion_params klein_params =
        llama_diffusion_default_params(LLAMA_DIFFUSION_FLUX2_KLEIN);

    struct llama_diffusion_ctx * klein_ctx = llama_diffusion_create(klein_params);
    if (klein_ctx) {
        bool ready = llama_diffusion_is_ready(klein_ctx);
        TEST_ASSERT(!ready, "Klein context without models should not be ready");
        printf("  Created FLUX.2 Klein diffusion context\n");
        llama_diffusion_free(klein_ctx);
    } else {
        printf("  FLUX.2 Klein diffusion context creation deferred\n");
    }

    // FLUX Kontext
    struct llama_diffusion_params kontext_params =
        llama_diffusion_default_params(LLAMA_DIFFUSION_FLUX_KONTEXT);

    struct llama_diffusion_ctx * kontext_ctx = llama_diffusion_create(kontext_params);
    if (kontext_ctx) {
        bool ready = llama_diffusion_is_ready(kontext_ctx);
        TEST_ASSERT(!ready, "Kontext context without models should not be ready");
        printf("  Created FLUX Kontext diffusion context\n");
        llama_diffusion_free(kontext_ctx);
    } else {
        printf("  FLUX Kontext diffusion context creation deferred\n");
    }

    // Free nullptr should not crash
    llama_diffusion_free(nullptr);

    TEST_PASS("test_flux2_diffusion_ctx");
    return 0;
}

int main() {
    printf("=== FLUX.2 Unit Tests ===\n\n");

    int failures = 0;

    // Parameter tests
    printf("Parameter tests:\n");
    failures += test_flux2_dev_params();
    failures += test_flux2_klein_params();
    failures += test_kontext_params();

    // Type name tests
    printf("\nType name tests:\n");
    failures += test_flux2_type_names();

    // Recommended size tests
    printf("\nRecommended size tests:\n");
    failures += test_flux2_recommended_size();

    // Architecture comparison tests
    printf("\nArchitecture comparison tests:\n");
    failures += test_flux2_vs_flux1();
    failures += test_flux2_klein_vs_dev();

    // DiT context tests
    printf("\nDiT context tests:\n");
    failures += test_flux2_dit_context();
    failures += test_flux2_latent_calculations();

    // Scheduler tests
    printf("\nScheduler tests:\n");
    failures += test_flux2_flow_matching_scheduler();

    // Diffusion context tests
    printf("\nDiffusion context tests:\n");
    failures += test_flux2_diffusion_ctx();

    printf("\n=== Test Summary ===\n");
    if (failures == 0) {
        printf("All tests passed!\n");
    } else {
        printf("%d test(s) failed.\n", failures);
    }

    return failures > 0 ? 1 : 0;
}
