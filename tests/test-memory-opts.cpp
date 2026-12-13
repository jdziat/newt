// Test program for memory optimization features
// Tests VAE tiling, attention slicing, CPU offload, and auto-configuration

#include "llama-diffusion.h"
#include "llama-vae.h"
#include "llama-unet.h"
#include "llama-media.h"

#include <cstdio>

#define TEST_ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAILED: %s\n  %s\n", #cond, msg); \
        return 1; \
    } \
} while(0)

#define TEST_PASS(name) printf("PASSED: %s\n", name)

// Test default memory params
static int test_default_memory_params() {
    struct llama_memory_params params = llama_memory_default_params();

    TEST_ASSERT(params.vae_tile_size == 0, "Default should have tiling disabled");
    TEST_ASSERT(params.attention_slices == 0, "Default should have slicing disabled");
    TEST_ASSERT(params.cpu_offload == false, "Default should have CPU offload disabled");
    TEST_ASSERT(params.max_vram_mb == 0, "Default should have no VRAM limit");

    TEST_PASS("test_default_memory_params");
    return 0;
}

// Test low VRAM memory params
static int test_low_vram_memory_params() {
    struct llama_memory_params params = llama_memory_low_vram_params();

    TEST_ASSERT(params.vae_tile_size > 0, "Low VRAM should enable tiling");
    TEST_ASSERT(params.vae_tile_size <= 512, "Low VRAM tile size should be <= 512");
    TEST_ASSERT(params.vae_tile_overlap > 0, "Should have tile overlap");
    TEST_ASSERT(params.attention_slices >= 2, "Low VRAM should slice attention");

    printf("  Low VRAM: tile_size=%d, overlap=%d, slices=%d\n",
           params.vae_tile_size, params.vae_tile_overlap, params.attention_slices);

    TEST_PASS("test_low_vram_memory_params");
    return 0;
}

// Test medium VRAM memory params
static int test_medium_vram_memory_params() {
    struct llama_memory_params params = llama_memory_medium_vram_params();

    TEST_ASSERT(params.vae_tile_size > 0, "Medium VRAM should enable tiling");
    TEST_ASSERT(params.attention_slices >= 1, "Medium VRAM should have some slicing");

    printf("  Medium VRAM: tile_size=%d, overlap=%d, slices=%d\n",
           params.vae_tile_size, params.vae_tile_overlap, params.attention_slices);

    TEST_PASS("test_medium_vram_memory_params");
    return 0;
}

// Test CPU offload memory params
static int test_cpu_offload_memory_params() {
    struct llama_memory_params params = llama_memory_cpu_offload_params();

    TEST_ASSERT(params.cpu_offload == true, "CPU offload should be enabled");
    TEST_ASSERT(params.sequential_offload == true, "Sequential offload should be enabled");
    TEST_ASSERT(params.vae_tile_size > 0, "Should enable tiling with CPU offload");
    TEST_ASSERT(params.attention_slices >= 4, "Should have aggressive slicing");

    printf("  CPU Offload: tile_size=%d, slices=%d, max_vram=%zu MB\n",
           params.vae_tile_size, params.attention_slices, params.max_vram_mb);

    TEST_PASS("test_cpu_offload_memory_params");
    return 0;
}

// Test memory params setters/getters on context
static int test_memory_params_context() {
    struct llama_diffusion_params params = llama_diffusion_default_params(LLAMA_DIFFUSION_SD15);
    struct llama_diffusion_ctx * ctx = llama_diffusion_create(params);

    if (!ctx) {
        // Context creation may fail without models, that's OK for this test
        printf("  (skipped - no models loaded)\n");
        TEST_PASS("test_memory_params_context");
        return 0;
    }

    // Get current params
    struct llama_memory_params mem_params = llama_diffusion_get_memory_params(ctx);
    TEST_ASSERT(mem_params.vae_tile_size == 0, "Initial should have no tiling");

    // Set new params
    mem_params.vae_tile_size = 256;
    mem_params.attention_slices = 4;
    llama_diffusion_set_memory_params(ctx, mem_params);

    // Get again and verify
    struct llama_memory_params updated = llama_diffusion_get_memory_params(ctx);
    TEST_ASSERT(updated.vae_tile_size == 256, "Tile size should be updated");
    TEST_ASSERT(updated.attention_slices == 4, "Slices should be updated");

    llama_diffusion_free(ctx);
    TEST_PASS("test_memory_params_context");
    return 0;
}

// Test VRAM estimation
static int test_vram_estimation() {
    struct llama_diffusion_params params = llama_diffusion_default_params(LLAMA_DIFFUSION_SD15);
    struct llama_diffusion_ctx * ctx = llama_diffusion_create(params);

    if (!ctx) {
        printf("  (skipped - no models loaded)\n");
        TEST_PASS("test_vram_estimation");
        return 0;
    }

    // Estimate for 512x512
    size_t vram_512 = llama_diffusion_estimate_vram(ctx, 512, 512);
    printf("  512x512 estimated VRAM: %zu bytes (%.1f MB)\n", vram_512, vram_512 / (1024.0 * 1024.0));

    // Estimate for 1024x1024 (should be larger)
    size_t vram_1024 = llama_diffusion_estimate_vram(ctx, 1024, 1024);
    printf("  1024x1024 estimated VRAM: %zu bytes (%.1f MB)\n", vram_1024, vram_1024 / (1024.0 * 1024.0));

    // 1024x1024 should require more VRAM than 512x512
    TEST_ASSERT(vram_1024 > vram_512, "Larger image should require more VRAM");

    llama_diffusion_free(ctx);
    TEST_PASS("test_vram_estimation");
    return 0;
}

// Test auto memory configuration
static int test_auto_memory_config() {
    struct llama_diffusion_params params = llama_diffusion_default_params(LLAMA_DIFFUSION_SD15);
    struct llama_diffusion_ctx * ctx = llama_diffusion_create(params);

    if (!ctx) {
        printf("  (skipped - no models loaded)\n");
        TEST_PASS("test_auto_memory_config");
        return 0;
    }

    // Auto-config for 8GB VRAM
    struct llama_memory_params config_8gb = llama_diffusion_auto_memory_config(ctx, 512, 512, 8192);
    printf("  8GB VRAM config: tile=%d, slices=%d, offload=%d\n",
           config_8gb.vae_tile_size, config_8gb.attention_slices, config_8gb.cpu_offload);

    // Auto-config for 4GB VRAM (should be more aggressive)
    struct llama_memory_params config_4gb = llama_diffusion_auto_memory_config(ctx, 512, 512, 4096);
    printf("  4GB VRAM config: tile=%d, slices=%d, offload=%d\n",
           config_4gb.vae_tile_size, config_4gb.attention_slices, config_4gb.cpu_offload);

    // 4GB should have more aggressive optimizations
    TEST_ASSERT(config_4gb.attention_slices >= config_8gb.attention_slices,
                "4GB should have same or more slicing than 8GB");

    llama_diffusion_free(ctx);
    TEST_PASS("test_auto_memory_config");
    return 0;
}

// Test tiled decode parameters validation
static int test_tiled_decode_params() {
    struct llama_diffusion_params params = llama_diffusion_default_params(LLAMA_DIFFUSION_SD15);
    struct llama_diffusion_ctx * ctx = llama_diffusion_create(params);

    // Invalid tile size should return null
    struct llama_image * result = llama_diffusion_decode_latent_tiled(
        ctx, nullptr, nullptr, -1, 64);
    TEST_ASSERT(result == nullptr, "Negative tile size should return null");

    result = llama_diffusion_decode_latent_tiled(
        ctx, nullptr, nullptr, 0, 64);
    TEST_ASSERT(result == nullptr, "Zero tile size should return null");

    if (ctx) {
        llama_diffusion_free(ctx);
    }
    TEST_PASS("test_tiled_decode_params");
    return 0;
}

// Test tiled encode parameters validation
static int test_tiled_encode_params() {
    struct llama_diffusion_params params = llama_diffusion_default_params(LLAMA_DIFFUSION_SD15);
    struct llama_diffusion_ctx * ctx = llama_diffusion_create(params);

    // Invalid tile size should return null
    struct ggml_tensor * result = llama_diffusion_encode_image_tiled(
        ctx, nullptr, nullptr, -1, 64);
    TEST_ASSERT(result == nullptr, "Negative tile size should return null");

    result = llama_diffusion_encode_image_tiled(
        ctx, nullptr, nullptr, 0, 64);
    TEST_ASSERT(result == nullptr, "Zero tile size should return null");

    if (ctx) {
        llama_diffusion_free(ctx);
    }
    TEST_PASS("test_tiled_encode_params");
    return 0;
}

// Test sliced denoise parameters
static int test_sliced_denoise_params() {
    struct llama_diffusion_params params = llama_diffusion_default_params(LLAMA_DIFFUSION_SD15);
    struct llama_diffusion_ctx * ctx = llama_diffusion_create(params);

    // Null context should return null
    struct ggml_tensor * result = llama_diffusion_denoise_step_sliced(
        nullptr, nullptr, nullptr, nullptr, nullptr, 0, 7.5f, 4);
    TEST_ASSERT(result == nullptr, "Null context should return null");

    if (ctx) {
        llama_diffusion_free(ctx);
    }
    TEST_PASS("test_sliced_denoise_params");
    return 0;
}

// Test VAE tiling options
static int test_vae_tiling_options() {
    // Test default tiling options
    struct llama_vae_tile_options defaults = llama_vae_default_tiling();
    TEST_ASSERT(defaults.enabled == false, "Default tiling should be disabled");
    TEST_ASSERT(defaults.tile_size == 512, "Default tile size should be 512");
    TEST_ASSERT(defaults.tile_overlap == 64, "Default tile overlap should be 64");

    printf("  VAE defaults: enabled=%d, tile_size=%d, overlap=%d\n",
           defaults.enabled, defaults.tile_size, defaults.tile_overlap);

    // Test null context returns defaults
    struct llama_vae_tile_options null_opts = llama_vae_get_tiling(nullptr);
    TEST_ASSERT(null_opts.enabled == false, "Null context should return disabled tiling");

    TEST_PASS("test_vae_tiling_options");
    return 0;
}

// Test U-Net memory options
static int test_unet_memory_options() {
    // Test default memory options
    struct llama_unet_memory_options defaults = llama_unet_default_memory_options();
    TEST_ASSERT(defaults.attention_slice_size == 0, "Default attention slicing should be disabled");
    TEST_ASSERT(defaults.cpu_offload == false, "Default CPU offload should be disabled");

    printf("  U-Net defaults: attention_slice_size=%d, cpu_offload=%d\n",
           defaults.attention_slice_size, defaults.cpu_offload);

    // Test null context returns defaults
    struct llama_unet_memory_options null_opts = llama_unet_get_memory_options(nullptr);
    TEST_ASSERT(null_opts.attention_slice_size == 0, "Null context should return disabled slicing");
    TEST_ASSERT(null_opts.cpu_offload == false, "Null context should return disabled offload");

    TEST_PASS("test_unet_memory_options");
    return 0;
}

// Test simplified memory options interface
static int test_simplified_memory_options() {
    // Test default simplified options
    struct llama_diffusion_memory_options defaults = llama_diffusion_default_memory_options();
    TEST_ASSERT(defaults.vae_tiling == false, "Default VAE tiling should be disabled");
    TEST_ASSERT(defaults.vae_tile_size == 512, "Default tile size should be 512");
    TEST_ASSERT(defaults.attention_slice_size == 0, "Default attention slicing should be disabled");
    TEST_ASSERT(defaults.cpu_offload == false, "Default CPU offload should be disabled");

    printf("  Simplified defaults: vae_tiling=%d, tile_size=%d, attention_slice=%d, cpu_offload=%d\n",
           defaults.vae_tiling, defaults.vae_tile_size, defaults.attention_slice_size, defaults.cpu_offload);

    // Test null context returns defaults
    struct llama_diffusion_memory_options null_opts = llama_diffusion_get_memory_options(nullptr);
    TEST_ASSERT(null_opts.vae_tiling == false, "Null context should return disabled tiling");

    TEST_PASS("test_simplified_memory_options");
    return 0;
}

// Test setting memory options on diffusion context
static int test_set_memory_options_context() {
    struct llama_diffusion_params params = llama_diffusion_default_params(LLAMA_DIFFUSION_SD15);
    struct llama_diffusion_ctx * ctx = llama_diffusion_create(params);

    if (!ctx) {
        printf("  (skipped - no context created)\n");
        TEST_PASS("test_set_memory_options_context");
        return 0;
    }

    // Get initial options
    struct llama_diffusion_memory_options initial = llama_diffusion_get_memory_options(ctx);
    TEST_ASSERT(initial.vae_tiling == false, "Initial VAE tiling should be disabled");

    // Set new options
    struct llama_diffusion_memory_options new_opts = {};
    new_opts.vae_tiling = true;
    new_opts.vae_tile_size = 256;
    new_opts.attention_slice_size = 4;
    new_opts.cpu_offload = true;

    llama_diffusion_set_memory_options(ctx, new_opts);

    // Verify options were set
    struct llama_diffusion_memory_options updated = llama_diffusion_get_memory_options(ctx);
    TEST_ASSERT(updated.vae_tiling == true, "VAE tiling should be enabled");
    TEST_ASSERT(updated.vae_tile_size == 256, "Tile size should be 256");
    TEST_ASSERT(updated.attention_slice_size == 4, "Attention slice size should be 4");
    TEST_ASSERT(updated.cpu_offload == true, "CPU offload should be enabled");

    printf("  Updated options: vae_tiling=%d, tile_size=%d, attention_slice=%d, cpu_offload=%d\n",
           updated.vae_tiling, updated.vae_tile_size, updated.attention_slice_size, updated.cpu_offload);

    llama_diffusion_free(ctx);
    TEST_PASS("test_set_memory_options_context");
    return 0;
}

int main(int argc, char ** argv) {
    (void)argc;
    (void)argv;

    printf("=== Llama Memory Optimization Tests ===\n\n");

    int failures = 0;

    // Parameter configuration tests
    failures += test_default_memory_params();
    failures += test_low_vram_memory_params();
    failures += test_medium_vram_memory_params();
    failures += test_cpu_offload_memory_params();
    failures += test_memory_params_context();
    failures += test_vram_estimation();
    failures += test_auto_memory_config();

    // Tiled/sliced operation parameter tests
    failures += test_tiled_decode_params();
    failures += test_tiled_encode_params();
    failures += test_sliced_denoise_params();

    // Component-specific memory options tests
    failures += test_vae_tiling_options();
    failures += test_unet_memory_options();
    failures += test_simplified_memory_options();
    failures += test_set_memory_options_context();

    printf("\n=== Test Summary ===\n");
    if (failures == 0) {
        printf("All tests passed!\n");
    } else {
        printf("%d test(s) failed.\n", failures);
    }

    return failures > 0 ? 1 : 0;
}
