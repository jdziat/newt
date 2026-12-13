// Test program for llama-dit module
// Tests DiT/MMDiT denoiser for FLUX and SD3 diffusion models

#include "llama-dit.h"
#include "llama-lora.h"
#include "../src/llama-dit-internal.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>
#include <string>
#include <algorithm>
#include <map>
#include <array>

#define TEST_ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAILED: %s\n  %s\n", #cond, msg); \
        return 1; \
    } \
} while(0)

#define TEST_PASS(name) printf("PASSED: %s\n", name)

// Test default parameters for different DiT types
static int test_default_params() {
    // FLUX Dev
    {
        struct llama_dit_params params = llama_dit_default_params(LLAMA_DIT_FLUX_DEV);
        TEST_ASSERT(params.type == LLAMA_DIT_FLUX_DEV, "Wrong DiT type");
        TEST_ASSERT(params.hidden_size == 3072, "Wrong hidden_size for FLUX Dev");
        TEST_ASSERT(params.num_heads == 24, "Wrong num_heads for FLUX Dev");
        TEST_ASSERT(params.head_dim == 128, "Wrong head_dim for FLUX Dev (3072/24=128)");
        TEST_ASSERT(params.num_double_blocks == 19, "Wrong num_double_blocks for FLUX Dev");
        TEST_ASSERT(params.num_single_blocks == 38, "Wrong num_single_blocks for FLUX Dev");
        TEST_ASSERT(params.in_channels == 16, "Wrong in_channels for FLUX Dev");
        TEST_ASSERT(params.patch_size == 2, "Wrong patch_size for FLUX Dev");
        TEST_ASSERT(params.context_dim == 4096, "Wrong context_dim for FLUX Dev (T5-XXL)");
        TEST_ASSERT(params.pooled_dim == 768, "Wrong pooled_dim for FLUX Dev (CLIP)");
        TEST_ASSERT(params.use_rope == true, "FLUX Dev should use RoPE");
        TEST_ASSERT(params.qk_norm == true, "FLUX Dev should use QK norm");
        TEST_ASSERT(params.guidance_embed == true, "FLUX Dev should have guidance embedding");
        printf("  FLUX Dev: hidden=%d, heads=%d, double_blocks=%d, single_blocks=%d\n",
               params.hidden_size, params.num_heads, params.num_double_blocks, params.num_single_blocks);
    }

    // FLUX Schnell
    {
        struct llama_dit_params params = llama_dit_default_params(LLAMA_DIT_FLUX_SCHNELL);
        TEST_ASSERT(params.type == LLAMA_DIT_FLUX_SCHNELL, "Wrong DiT type");
        TEST_ASSERT(params.hidden_size == 3072, "Wrong hidden_size for FLUX Schnell");
        TEST_ASSERT(params.guidance_embed == false, "FLUX Schnell should not have guidance embedding");
        printf("  FLUX Schnell: hidden=%d, guidance_embed=%d\n",
               params.hidden_size, params.guidance_embed);
    }

    // SD3 Medium
    {
        struct llama_dit_params params = llama_dit_default_params(LLAMA_DIT_SD3_MEDIUM);
        TEST_ASSERT(params.type == LLAMA_DIT_SD3_MEDIUM, "Wrong DiT type");
        TEST_ASSERT(params.hidden_size == 1536, "Wrong hidden_size for SD3 Medium");
        TEST_ASSERT(params.num_heads == 24, "Wrong num_heads for SD3 Medium");
        TEST_ASSERT(params.head_dim == 64, "Wrong head_dim for SD3 Medium (1536/24=64)");
        TEST_ASSERT(params.num_double_blocks == 24, "Wrong num_double_blocks for SD3 Medium");
        TEST_ASSERT(params.num_single_blocks == 0, "SD3 Medium should not have single blocks");
        TEST_ASSERT(params.joint_attention == true, "SD3 Medium should use joint attention");
        printf("  SD3 Medium: hidden=%d, double_blocks=%d, joint_attention=%d\n",
               params.hidden_size, params.num_double_blocks, params.joint_attention);
    }

    // SD3 Large
    {
        struct llama_dit_params params = llama_dit_default_params(LLAMA_DIT_SD3_LARGE);
        TEST_ASSERT(params.type == LLAMA_DIT_SD3_LARGE, "Wrong DiT type");
        TEST_ASSERT(params.hidden_size == 2048, "Wrong hidden_size for SD3 Large");
        TEST_ASSERT(params.num_heads == 32, "Wrong num_heads for SD3 Large");
        TEST_ASSERT(params.num_double_blocks == 38, "Wrong num_double_blocks for SD3 Large");
        printf("  SD3 Large: hidden=%d, heads=%d, double_blocks=%d\n",
               params.hidden_size, params.num_heads, params.num_double_blocks);
    }

    // Wan (video DiT)
    {
        struct llama_dit_params params = llama_dit_default_params(LLAMA_DIT_WAN);
        TEST_ASSERT(params.type == LLAMA_DIT_WAN, "Wrong DiT type");
        TEST_ASSERT(params.hidden_size == 5120, "Wrong hidden_size for Wan");
        TEST_ASSERT(params.num_heads == 40, "Wrong num_heads for Wan");
        TEST_ASSERT(params.head_dim == 128, "Wrong head_dim for Wan (5120/40=128)");
        TEST_ASSERT(params.num_mmdit_blocks == 40, "Wrong num_mmdit_blocks for Wan");
        TEST_ASSERT(params.context_dim == 4096, "Wrong context_dim for Wan (T5-XXL)");
        TEST_ASSERT(params.patch_size == 2, "Wrong patch_size for Wan");
        TEST_ASSERT(params.use_rope == true, "Wan should use RoPE");
        TEST_ASSERT(params.qk_norm == true, "Wan should use QK norm");
        TEST_ASSERT(params.in_channels == 16, "Wrong in_channels for Wan");
        TEST_ASSERT(params.pooled_dim == 0, "Wan should not use pooled embed");
        printf("  Wan: hidden=%d, heads=%d, mmdit_blocks=%d, context_dim=%d\n",
               params.hidden_size, params.num_heads, params.num_mmdit_blocks, params.context_dim);
    }

    // Krea-2-Turbo
    {
        struct llama_dit_params p = llama_dit_default_params(LLAMA_DIT_KREA2);
        TEST_ASSERT(p.type == LLAMA_DIT_KREA2, "Wrong type for KREA2");
        TEST_ASSERT(p.hidden_size == 6144, "Wrong hidden_size for KREA2");
        TEST_ASSERT(p.num_heads == 48, "Wrong num_heads for KREA2");
        TEST_ASSERT(p.num_kv_heads == 12, "Wrong num_kv_heads for KREA2");
        TEST_ASSERT(p.head_dim == 128, "Wrong head_dim for KREA2");
        TEST_ASSERT(p.num_mmdit_blocks == 28, "Wrong num_mmdit_blocks for KREA2");
        TEST_ASSERT(p.in_channels == 16, "Wrong in_channels for KREA2");
        TEST_ASSERT(p.out_channels == 16, "Wrong out_channels for KREA2");
        TEST_ASSERT(p.patch_size == 2, "Wrong patch_size for KREA2");
        TEST_ASSERT(p.context_dim == 2560, "Wrong context_dim for KREA2");
        TEST_ASSERT(fabs(p.rope_theta - 1000.0f) < 1e-4, "Wrong rope_theta for KREA2");
        TEST_ASSERT(p.qk_norm == true, "Wrong qk_norm for KREA2");
        TEST_ASSERT(p.joint_attention == true, "Wrong joint_attention for KREA2");
        TEST_ASSERT(fabs(p.rope_axes[0] - 32.0f) < 1e-4, "Wrong rope_axes[0] for KREA2");
        TEST_ASSERT(fabs(p.rope_axes[1] - 48.0f) < 1e-4, "Wrong rope_axes[1] for KREA2");
        TEST_ASSERT(fabs(p.rope_axes[2] - 48.0f) < 1e-4, "Wrong rope_axes[2] for KREA2");
        TEST_ASSERT(p.refiner_layerwise_layers == 2, "Wrong refiner_layerwise_layers for KREA2");
        TEST_ASSERT(p.refiner_token_layers == 2, "Wrong refiner_token_layers for KREA2");
        TEST_ASSERT(p.refiner_taps == 12, "Wrong refiner_taps for KREA2");
        TEST_ASSERT(p.refiner_heads == 20, "Wrong refiner_heads for KREA2");
        TEST_ASSERT(p.refiner_kv_heads == 20, "Wrong refiner_kv_heads for KREA2");
        TEST_ASSERT(p.refiner_dim == 2560, "Wrong refiner_dim for KREA2");
        TEST_ASSERT(p.refiner_ffn_hidden == 6912, "Wrong refiner_ffn_hidden for KREA2");
        TEST_ASSERT(p.ffn_multiplier_num == 8, "Wrong ffn_multiplier_num for KREA2"); // 8/3*6144=16384
        TEST_ASSERT(p.ffn_multiplier_den == 3, "Wrong ffn_multiplier_den for KREA2");
    }

    TEST_PASS("test_default_params");
    return 0;
}

// Test DiT type names
static int test_type_names() {
    const char * names[] = {
        llama_dit_type_name(LLAMA_DIT_FLUX_DEV),
        llama_dit_type_name(LLAMA_DIT_FLUX_SCHNELL),
        llama_dit_type_name(LLAMA_DIT_SD3_MEDIUM),
        llama_dit_type_name(LLAMA_DIT_SD3_LARGE),
        llama_dit_type_name(LLAMA_DIT_WAN),
        llama_dit_type_name(LLAMA_DIT_UNKNOWN),
    };

    const char * expected[] = {
        "FLUX.1 Dev",
        "FLUX.1 Schnell",
        "SD3 Medium",
        "SD3 Large",
        "Wan",
        "Unknown",
    };

    int n = sizeof(names) / sizeof(names[0]);
    for (int i = 0; i < n; i++) {
        TEST_ASSERT(strcmp(names[i], expected[i]) == 0, "DiT type name mismatch");
        printf("  Type %d: %s\n", i, names[i]);
    }

    TEST_ASSERT(strcmp(llama_dit_type_name(LLAMA_DIT_KREA2), "krea2") == 0, "Wrong name for KREA2");

    TEST_PASS("test_type_names");
    return 0;
}

// Test DiT creation and destruction
static int test_create_free() {
    struct llama_dit_params params = llama_dit_default_params(LLAMA_DIT_FLUX_DEV);

    struct llama_dit_ctx * ctx = llama_dit_create(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create DiT context");

    // Check getters
    int hidden_size = llama_dit_get_hidden_size(ctx);
    TEST_ASSERT(hidden_size == params.hidden_size, "Hidden size mismatch");

    int num_heads = llama_dit_get_num_heads(ctx);
    TEST_ASSERT(num_heads == params.num_heads, "Num heads mismatch");

    int context_dim = llama_dit_get_context_dim(ctx);
    TEST_ASSERT(context_dim == params.context_dim, "Context dim mismatch");

    int patch_size = llama_dit_get_patch_size(ctx);
    TEST_ASSERT(patch_size == params.patch_size, "Patch size mismatch");

    bool uses_rope = llama_dit_uses_rope(ctx);
    TEST_ASSERT(uses_rope == params.use_rope, "Uses RoPE mismatch");

    bool uses_guidance = llama_dit_uses_guidance(ctx);
    TEST_ASSERT(uses_guidance == params.guidance_embed, "Uses guidance mismatch");

    int latent_size = llama_dit_get_latent_size(ctx, 1024);
    TEST_ASSERT(latent_size == 128, "Latent size should be 128 for 1024px image");

    struct llama_dit_params retrieved = llama_dit_get_params(ctx);
    TEST_ASSERT(retrieved.type == params.type, "Retrieved params DiT type mismatch");

    llama_dit_free(ctx);
    llama_dit_free(nullptr);  // Should not crash

    TEST_PASS("test_create_free");
    return 0;
}

// Test patch calculation
static int test_patch_calculation() {
    struct llama_dit_params params = llama_dit_default_params(LLAMA_DIT_FLUX_DEV);
    struct llama_dit_ctx * ctx = llama_dit_create(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create DiT context");

    // Test num patches calculation
    // For 1024x1024 image -> 128x128 latent -> 64x64 patches (patch_size=2)
    int num_patches = llama_dit_get_num_patches(ctx, 128, 128);
    TEST_ASSERT(num_patches == 64 * 64, "Num patches should be 4096 for 128x128 latent");
    printf("  128x128 latent -> %d patches\n", num_patches);

    // For 512x512 image -> 64x64 latent -> 32x32 patches
    num_patches = llama_dit_get_num_patches(ctx, 64, 64);
    TEST_ASSERT(num_patches == 32 * 32, "Num patches should be 1024 for 64x64 latent");
    printf("  64x64 latent -> %d patches\n", num_patches);

    // For 768x512 image -> 96x64 latent -> 48x32 patches
    num_patches = llama_dit_get_num_patches(ctx, 96, 64);
    TEST_ASSERT(num_patches == 48 * 32, "Num patches should be 1536 for 96x64 latent");
    printf("  96x64 latent -> %d patches\n", num_patches);

    llama_dit_free(ctx);

    TEST_PASS("test_patch_calculation");
    return 0;
}

// Test FLUX-specific parameters
static int test_flux_params() {
    // FLUX Dev
    {
        struct llama_dit_params params = llama_dit_default_params(LLAMA_DIT_FLUX_DEV);

        // FLUX uses double blocks (joint attention) + single blocks (image only)
        TEST_ASSERT(params.num_double_blocks == 19, "FLUX Dev should have 19 double blocks");
        TEST_ASSERT(params.num_single_blocks == 38, "FLUX Dev should have 38 single blocks");
        TEST_ASSERT(params.num_mmdit_blocks == 0, "FLUX Dev should have 0 MMDiT blocks");

        // FLUX uses T5-XXL for text encoding
        TEST_ASSERT(params.context_dim == 4096, "FLUX should use T5-XXL context dim");

        // FLUX uses CLIP for pooled embedding
        TEST_ASSERT(params.pooled_dim == 768, "FLUX should use CLIP pooled dim");

        // FLUX Dev has guidance embedding
        TEST_ASSERT(params.guidance_embed == true, "FLUX Dev should have guidance embedding");
        TEST_ASSERT(params.guidance_embed_dim == 256, "FLUX Dev guidance embed dim should be 256");

        printf("  FLUX Dev architecture verified\n");
    }

    // FLUX Schnell (distilled, no guidance)
    {
        struct llama_dit_params params = llama_dit_default_params(LLAMA_DIT_FLUX_SCHNELL);
        TEST_ASSERT(params.guidance_embed == false, "FLUX Schnell should not have guidance embedding");
        printf("  FLUX Schnell: no guidance embedding (distilled)\n");
    }

    TEST_PASS("test_flux_params");
    return 0;
}

// Test SD3 MMDiT parameters
static int test_sd3_params() {
    // SD3 Medium
    {
        struct llama_dit_params params = llama_dit_default_params(LLAMA_DIT_SD3_MEDIUM);

        // SD3 uses double_blocks for MMDiT-style joint text-image attention
        TEST_ASSERT(params.num_double_blocks == 24, "SD3 Medium should have 24 double blocks");
        TEST_ASSERT(params.num_single_blocks == 0, "SD3 Medium should have 0 single blocks");

        // SD3 uses joint attention
        TEST_ASSERT(params.joint_attention == true, "SD3 should use joint attention");

        printf("  SD3 Medium: %d double blocks, joint_attention=%d\n",
               params.num_double_blocks, params.joint_attention);
    }

    // SD3 Large
    {
        struct llama_dit_params params = llama_dit_default_params(LLAMA_DIT_SD3_LARGE);
        TEST_ASSERT(params.num_double_blocks == 38, "SD3 Large should have 38 double blocks");
        TEST_ASSERT(params.hidden_size == 2048, "SD3 Large hidden size should be 2048");
        printf("  SD3 Large: %d double blocks, hidden_size=%d\n",
               params.num_double_blocks, params.hidden_size);
    }

    TEST_PASS("test_sd3_params");
    return 0;
}

// Test null handling
static int test_null_handling() {
    // These should not crash with null inputs
    llama_dit_free(nullptr);

    int hs = llama_dit_get_hidden_size(nullptr);
    TEST_ASSERT(hs == 3072, "Default hidden size for null ctx");

    int nh = llama_dit_get_num_heads(nullptr);
    TEST_ASSERT(nh == 24, "Default num heads for null ctx");

    int cd = llama_dit_get_context_dim(nullptr);
    TEST_ASSERT(cd == 4096, "Default context dim for null ctx");

    int ps = llama_dit_get_patch_size(nullptr);
    TEST_ASSERT(ps == 2, "Default patch size for null ctx");

    bool ur = llama_dit_uses_rope(nullptr);
    TEST_ASSERT(ur == true, "Default uses_rope for null ctx");

    bool ug = llama_dit_uses_guidance(nullptr);
    TEST_ASSERT(ug == false, "Default uses_guidance for null ctx");

    uint64_t np = llama_dit_n_params(nullptr);
    TEST_ASSERT(np == 0, "n_params should be 0 for null ctx");

    struct llama_dit_params params = llama_dit_get_params(nullptr);
    TEST_ASSERT(params.type == LLAMA_DIT_FLUX_DEV, "Default params for null ctx");

    const char * name = llama_dit_type_name((enum llama_dit_type)999);
    TEST_ASSERT(strcmp(name, "Invalid") == 0, "Invalid type should return 'Invalid'");

    TEST_PASS("test_null_handling");
    return 0;
}

// Test all DiT types can be created
static int test_all_dit_types() {
    enum llama_dit_type types[] = {
        LLAMA_DIT_FLUX_DEV,
        LLAMA_DIT_FLUX_SCHNELL,
        LLAMA_DIT_SD3_MEDIUM,
        LLAMA_DIT_SD3_LARGE,
        LLAMA_DIT_WAN,
    };

    int n_types = sizeof(types) / sizeof(types[0]);

    for (int i = 0; i < n_types; i++) {
        struct llama_dit_params params = llama_dit_default_params(types[i]);
        struct llama_dit_ctx * ctx = llama_dit_create(params);
        TEST_ASSERT(ctx != nullptr, "Failed to create DiT context");

        const char * name = llama_dit_type_name(types[i]);
        printf("  Created DiT: %s (hidden=%d, heads=%d)\n",
               name, params.hidden_size, params.num_heads);

        llama_dit_free(ctx);
    }

    TEST_PASS("test_all_dit_types");
    return 0;
}

// Test forward API (without actual weights)
static int test_forward_api() {
    struct llama_dit_params params = llama_dit_default_params(LLAMA_DIT_FLUX_DEV);
    struct llama_dit_ctx * ctx = llama_dit_create(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create DiT context");

    // Test null inputs
    struct ggml_tensor * result = llama_dit_forward(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    TEST_ASSERT(result == nullptr, "Forward should return null for null ctx");

    result = llama_dit_forward(ctx, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    TEST_ASSERT(result == nullptr, "Forward should return null for null gctx");

    llama_dit_free(ctx);

    TEST_PASS("test_forward_api");
    return 0;
}

// Test timestep embedding
static int test_timestep_embedding() {
    // Create GGML context
    struct ggml_init_params gparams = {
        /* .mem_size   = */ 1024 * 1024,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ false,
    };
    struct ggml_context * gctx = ggml_init(gparams);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    // Create timestep tensor (flow matching uses 0-1 range)
    struct ggml_tensor * timesteps = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 2);
    float * ts_data = (float *)timesteps->data;
    ts_data[0] = 0.5f;   // Midpoint
    ts_data[1] = 0.1f;   // Near start

    // Test timestep embedding
    int dim = 3072;  // FLUX hidden size
    struct ggml_tensor * embedding = llama_dit_timestep_embedding(gctx, timesteps, dim);
    TEST_ASSERT(embedding != nullptr, "Failed to create timestep embedding");

    // Check output shape: [batch, dim]
    TEST_ASSERT(embedding->ne[0] == dim, "Embedding dim mismatch");
    TEST_ASSERT(embedding->ne[1] == 2, "Embedding batch mismatch");

    printf("  Timestep embedding shape: [%lld, %lld]\n",
           (long long)embedding->ne[0], (long long)embedding->ne[1]);

    ggml_free(gctx);

    TEST_PASS("test_timestep_embedding");
    return 0;
}

// Test latent size calculation for different image sizes
static int test_latent_size() {
    struct llama_dit_params params = llama_dit_default_params(LLAMA_DIT_FLUX_DEV);
    struct llama_dit_ctx * ctx = llama_dit_create(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create DiT context");

    // Common image sizes (FLUX supports various aspect ratios)
    int test_cases[][2] = {
        {512, 64},     // 512px -> 64 latent
        {768, 96},     // 768px -> 96 latent
        {1024, 128},   // 1024px -> 128 latent
        {1280, 160},   // 1280px -> 160 latent
        {2048, 256},   // 2048px -> 256 latent
    };

    int n_cases = sizeof(test_cases) / sizeof(test_cases[0]);
    for (int i = 0; i < n_cases; i++) {
        int image_size = test_cases[i][0];
        int expected_latent = test_cases[i][1];
        int latent_size = llama_dit_get_latent_size(ctx, image_size);
        TEST_ASSERT(latent_size == expected_latent, "Latent size mismatch");
        printf("  Image %dx%d -> Latent %dx%d\n", image_size, image_size, latent_size, latent_size);
    }

    llama_dit_free(ctx);

    TEST_PASS("test_latent_size");
    return 0;
}

// Test head dimension calculation
static int test_head_dim() {
    // FLUX: 3072 / 24 = 128
    {
        struct llama_dit_params params = llama_dit_default_params(LLAMA_DIT_FLUX_DEV);
        TEST_ASSERT(params.head_dim == 128, "FLUX head_dim should be 128");
        TEST_ASSERT(params.hidden_size / params.num_heads == params.head_dim, "head_dim calculation mismatch");
        printf("  FLUX: %d / %d = %d head_dim\n", params.hidden_size, params.num_heads, params.head_dim);
    }

    // SD3 Medium: 1536 / 24 = 64
    {
        struct llama_dit_params params = llama_dit_default_params(LLAMA_DIT_SD3_MEDIUM);
        TEST_ASSERT(params.head_dim == 64, "SD3 Medium head_dim should be 64");
        TEST_ASSERT(params.hidden_size / params.num_heads == params.head_dim, "head_dim calculation mismatch");
        printf("  SD3 Medium: %d / %d = %d head_dim\n", params.hidden_size, params.num_heads, params.head_dim);
    }

    // SD3 Large: 2048 / 32 = 64
    {
        struct llama_dit_params params = llama_dit_default_params(LLAMA_DIT_SD3_LARGE);
        TEST_ASSERT(params.head_dim == 64, "SD3 Large head_dim should be 64");
        TEST_ASSERT(params.hidden_size / params.num_heads == params.head_dim, "head_dim calculation mismatch");
        printf("  SD3 Large: %d / %d = %d head_dim\n", params.hidden_size, params.num_heads, params.head_dim);
    }

    // Wan: 5120 / 40 = 128
    {
        struct llama_dit_params params = llama_dit_default_params(LLAMA_DIT_WAN);
        TEST_ASSERT(params.head_dim == 128, "Wan head_dim should be 128");
        TEST_ASSERT(params.hidden_size / params.num_heads == params.head_dim, "head_dim calculation mismatch");
        printf("  Wan: %d / %d = %d head_dim\n", params.hidden_size, params.num_heads, params.head_dim);
    }

    TEST_PASS("test_head_dim");
    return 0;
}

// Test RoPE configuration
static int test_rope_config() {
    // All DiT models should use RoPE
    enum llama_dit_type types[] = {
        LLAMA_DIT_FLUX_DEV,
        LLAMA_DIT_FLUX_SCHNELL,
        LLAMA_DIT_SD3_MEDIUM,
        LLAMA_DIT_SD3_LARGE,
    };

    int n_types = sizeof(types) / sizeof(types[0]);
    for (int i = 0; i < n_types; i++) {
        struct llama_dit_params params = llama_dit_default_params(types[i]);
        TEST_ASSERT(params.use_rope == true, "All DiT models should use RoPE");
        TEST_ASSERT(params.rope_theta == 10000.0f, "RoPE theta should be 10000");
        printf("  %s: use_rope=%d, theta=%.0f\n",
               llama_dit_type_name(types[i]), params.use_rope, params.rope_theta);
    }

    TEST_PASS("test_rope_config");
    return 0;
}

// Test QK normalization configuration
static int test_qk_norm_config() {
    // FLUX uses QK normalization
    {
        struct llama_dit_params params = llama_dit_default_params(LLAMA_DIT_FLUX_DEV);
        TEST_ASSERT(params.qk_norm == true, "FLUX Dev should use QK normalization");
    }
    {
        struct llama_dit_params params = llama_dit_default_params(LLAMA_DIT_FLUX_SCHNELL);
        TEST_ASSERT(params.qk_norm == true, "FLUX Schnell should use QK normalization");
    }

    // SD3 uses QK normalization for training stability
    {
        struct llama_dit_params params = llama_dit_default_params(LLAMA_DIT_SD3_MEDIUM);
        TEST_ASSERT(params.qk_norm == true, "SD3 Medium should use QK normalization");
    }
    {
        struct llama_dit_params params = llama_dit_default_params(LLAMA_DIT_SD3_LARGE);
        TEST_ASSERT(params.qk_norm == true, "SD3 Large should use QK normalization");
    }

    printf("  FLUX: qk_norm=true, SD3: qk_norm=true (both use QK norm for stability)\n");

    TEST_PASS("test_qk_norm_config");
    return 0;
}

// Test patchify and unpatchify operations
static int test_patchify_unpatchify() {
    struct llama_dit_params params = llama_dit_default_params(LLAMA_DIT_FLUX_DEV);
    struct llama_dit_ctx * ctx = llama_dit_create(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create DiT context");

    // Create GGML context with enough memory for operations
    struct ggml_init_params gparams = {
        /* .mem_size   = */ 16 * 1024 * 1024,  // 16 MB
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ false,
    };
    struct ggml_context * gctx = ggml_init(gparams);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    // Create a mock latent tensor [W=64, H=64, C=16, B=1]
    // For FLUX with patch_size=2: 64/2 = 32 patches per dimension = 1024 total patches
    // Patch dimension = 16 * 2 * 2 = 64
    int W = 64, H = 64, C = 16, B = 1;
    struct ggml_tensor * latent = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, W, H, C, B);
    TEST_ASSERT(latent != nullptr, "Failed to create latent tensor");
    printf("  Latent shape: [%lld, %lld, %lld, %lld]\n",
           (long long)latent->ne[0], (long long)latent->ne[1],
           (long long)latent->ne[2], (long long)latent->ne[3]);

    // Test patchify
    struct ggml_tensor * patches = llama_dit_patchify(ctx, gctx, latent);
    TEST_ASSERT(patches != nullptr, "Patchify failed");

    // Expected: [D=64, N=1024, B=1]
    int expected_D = C * params.patch_size * params.patch_size;  // 16 * 2 * 2 = 64
    int expected_N = (W / params.patch_size) * (H / params.patch_size);  // 32 * 32 = 1024
    printf("  Patches shape: [%lld, %lld, %lld] (expected [%d, %d, %d])\n",
           (long long)patches->ne[0], (long long)patches->ne[1], (long long)patches->ne[2],
           expected_D, expected_N, B);
    TEST_ASSERT(patches->ne[0] == expected_D, "Patch dimension mismatch");
    TEST_ASSERT(patches->ne[1] == expected_N, "Number of patches mismatch");

    // Test unpatchify
    struct ggml_tensor * reconstructed = llama_dit_unpatchify(ctx, gctx, patches, H, W);
    TEST_ASSERT(reconstructed != nullptr, "Unpatchify failed");

    printf("  Reconstructed shape: [%lld, %lld, %lld, %lld] (expected [%d, %d, %d, %d])\n",
           (long long)reconstructed->ne[0], (long long)reconstructed->ne[1],
           (long long)reconstructed->ne[2], (long long)reconstructed->ne[3],
           W, H, C, B);
    TEST_ASSERT(reconstructed->ne[0] == W, "Reconstructed width mismatch");
    TEST_ASSERT(reconstructed->ne[1] == H, "Reconstructed height mismatch");
    TEST_ASSERT(reconstructed->ne[2] == C, "Reconstructed channels mismatch");

    ggml_free(gctx);
    llama_dit_free(ctx);

    TEST_PASS("test_patchify_unpatchify");
    return 0;
}

// Test RoPE 2D position embedding creation
static int test_rope_2d() {
    struct ggml_init_params gparams = {
        /* .mem_size   = */ 1024 * 1024,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ false,
    };
    struct ggml_context * gctx = ggml_init(gparams);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    // Create 2D RoPE positions for a 32x32 patch grid
    int height = 32, width = 32, dim = 128;
    float theta = 10000.0f;
    struct ggml_tensor * positions = llama_dit_rope_2d(gctx, height, width, dim, theta);
    TEST_ASSERT(positions != nullptr, "Failed to create RoPE 2D positions");

    int expected_n_positions = height * width;
    printf("  RoPE 2D positions: [%lld] (expected [%d])\n",
           (long long)positions->ne[0], expected_n_positions);
    TEST_ASSERT(positions->ne[0] == expected_n_positions, "RoPE position count mismatch");

    ggml_free(gctx);

    TEST_PASS("test_rope_2d");
    return 0;
}

// Test AdaLN modulation API exists and context can be used
static int test_adaln_modulation() {
    struct llama_dit_params params = llama_dit_default_params(LLAMA_DIT_FLUX_DEV);
    struct llama_dit_ctx * ctx = llama_dit_create(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create DiT context");

    // Just verify the API exists and context is valid
    // Full AdaLN testing requires properly initialized weights
    printf("  AdaLN modulation API verified for context type: %s\n",
           llama_dit_type_name(params.type));

    llama_dit_free(ctx);

    TEST_PASS("test_adaln_modulation");
    return 0;
}

// Test Wan video DiT parameters
static int test_wan_params() {
    struct llama_dit_params params = llama_dit_default_params(LLAMA_DIT_WAN);

    // Wan uses cross-attention blocks (stored in num_mmdit_blocks)
    TEST_ASSERT(params.num_mmdit_blocks == 40, "Wan should have 40 cross-attention blocks");
    TEST_ASSERT(params.num_double_blocks == 0, "Wan should have 0 double blocks");
    TEST_ASSERT(params.num_single_blocks == 0, "Wan should have 0 single blocks");

    // Wan uses T5-XXL for text encoding
    TEST_ASSERT(params.context_dim == 4096, "Wan should use T5-XXL context dim");

    // Wan does NOT use pooled embedding
    TEST_ASSERT(params.pooled_dim == 0, "Wan should not use pooled embedding");

    // Wan uses RoPE and QK norm
    TEST_ASSERT(params.use_rope == true, "Wan should use RoPE");
    TEST_ASSERT(params.qk_norm == true, "Wan should use QK norm");

    // Wan does NOT use guidance embedding
    TEST_ASSERT(params.guidance_embed == false, "Wan should not have guidance embedding");

    // Wan does NOT use joint attention (it uses cross-attention)
    TEST_ASSERT(params.joint_attention == false, "Wan should not use joint attention");

    // Video latent channels (Wan VAE uses 16 channels)
    TEST_ASSERT(params.in_channels == 16, "Wan should have 16 input channels");
    TEST_ASSERT(params.out_channels == 16, "Wan should have 16 output channels");

    printf("  Wan architecture: %d cross-attn blocks, hidden=%d, context_dim=%d\n",
           params.num_mmdit_blocks, params.hidden_size, params.context_dim);

    TEST_PASS("test_wan_params");
    return 0;
}

// Test set_num_frames API
static int test_set_num_frames() {
    struct llama_dit_params params = llama_dit_default_params(LLAMA_DIT_WAN);
    struct llama_dit_ctx * ctx = llama_dit_create(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create Wan DiT context");

    // Should not crash with valid num_frames
    llama_dit_set_num_frames(ctx, 16);
    llama_dit_set_num_frames(ctx, 1);

    // Should not crash with null ctx
    llama_dit_set_num_frames(nullptr, 16);

    llama_dit_free(ctx);

    TEST_PASS("test_set_num_frames");
    return 0;
}

// Test graph building for FLUX architecture
// Note: Full graph building requires substantial memory - this is a simplified test
static int test_graph_building_flux() {
    struct llama_dit_params params = llama_dit_default_params(LLAMA_DIT_FLUX_DEV);
    struct llama_dit_ctx * ctx = llama_dit_create(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create DiT context");

    // Verify FLUX-specific configuration
    printf("  FLUX Dev params: hidden=%d, heads=%d, double_blocks=%d, single_blocks=%d\n",
           params.hidden_size, params.num_heads, params.num_double_blocks, params.num_single_blocks);

    TEST_ASSERT(params.num_double_blocks == 19, "FLUX Dev should have 19 double blocks");
    TEST_ASSERT(params.num_single_blocks == 38, "FLUX Dev should have 38 single blocks");
    TEST_ASSERT(params.use_rope == true, "FLUX Dev should use RoPE");
    TEST_ASSERT(params.qk_norm == true, "FLUX Dev should use QK norm");
    TEST_ASSERT(params.guidance_embed == true, "FLUX Dev should have guidance embedding");

    llama_dit_free(ctx);

    TEST_PASS("test_graph_building_flux");
    return 0;
}

// Test graph building for SD3 MMDiT architecture
static int test_graph_building_sd3() {
    struct llama_dit_params params = llama_dit_default_params(LLAMA_DIT_SD3_MEDIUM);
    struct llama_dit_ctx * ctx = llama_dit_create(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create DiT context");

    printf("  SD3 Medium params: hidden=%d, heads=%d, mmdit_blocks=%d\n",
           params.hidden_size, params.num_heads, params.num_mmdit_blocks);

    // Verify SD3-specific configuration
    TEST_ASSERT(params.joint_attention == true, "SD3 should use joint attention");
    TEST_ASSERT(params.num_double_blocks > 0, "SD3 should have double blocks (MMDiT)");
    TEST_ASSERT(params.num_single_blocks == 0, "SD3 should not have single blocks");

    llama_dit_free(ctx);

    TEST_PASS("test_graph_building_sd3");
    return 0;
}

// Flash-attention arch policy: every architecture defaults to FA-eligible.
// The 2026 Blackwell Qwen-Image exclusion was retired on 2026-09-23 after
// Qwen-Image-2.1 mask-aware FA and krea2 FA both measured clean and faster;
// backend support and LLAMA_NO_FLASH_ATTN remain the real gates.
static int test_arch_disables_flash_attn() {
    TEST_ASSERT(!llama_dit_arch_disables_flash_attn(LLAMA_DIT_QWEN_IMAGE),
                "Qwen-Image is FA-eligible again (arch policy retired)");
    TEST_ASSERT(!llama_dit_arch_disables_flash_attn(LLAMA_DIT_QWEN_IMAGE_EDIT),
                "Qwen-Image-Edit is FA-eligible again (arch policy retired)");
    TEST_ASSERT(!llama_dit_arch_disables_flash_attn(LLAMA_DIT_QWEN_IMAGE_21),
                "Qwen-Image-2.1 keeps mask-aware flash attention");

    // Regression guard: models known to render correctly WITH flash attention
    // on the same Blackwell box must stay FA-eligible.
    TEST_ASSERT(!llama_dit_arch_disables_flash_attn(LLAMA_DIT_FLUX2_KLEIN),
                "FLUX.2 Klein must keep flash attention");
    TEST_ASSERT(!llama_dit_arch_disables_flash_attn(LLAMA_DIT_WAN),
                "Wan must keep flash attention");
    TEST_ASSERT(!llama_dit_arch_disables_flash_attn(LLAMA_DIT_LTX_VIDEO),
                "LTX-Video must keep flash attention");
    TEST_ASSERT(!llama_dit_arch_disables_flash_attn(LLAMA_DIT_FLUX_DEV),
                "FLUX Dev must keep flash attention");

    // Krea-2-Turbo came OFF the list on 2026-09-05. The bring-up gate was never
    // tested (the graph builder dropped the flag), and once the flag was wired
    // through, FA measured clean and faster on the Blackwell host at both
    // 512x512 and 1024x1024. See llama_dit_arch_disables_flash_attn.
    TEST_ASSERT(llama_dit_arch_disables_flash_attn(LLAMA_DIT_KREA2) == false,
                "KREA2 keeps flash attention (measured clean on Blackwell 2026-09-05)");

    TEST_PASS("test_arch_disables_flash_attn");
    return 0;
}

// llama_dit_resolve_flash_attn: precedence is
//   no_env > force_env > arch policy > backend support.
// LLAMA_FORCE_FLASH_ATTN is a debug-only bypass of the arch gate (for
// re-checking an arch's FA policy on new hardware, e.g. Blackwell); it must
// never win over LLAMA_NO_FLASH_ATTN, and it must never turn FA on when
// the backend does not support flash attention at all.
static int test_resolve_flash_attn() {
    TEST_ASSERT(llama_dit_resolve_flash_attn(LLAMA_DIT_QWEN_IMAGE, /*backend_supports=*/true,
                                                   /*no_env=*/false, /*force_env=*/false) == true,
                "Qwen-Image defaults to FA when the backend supports it");

    // NO_FLASH_ATTN remains an explicit fallback for an unvalidated backend.
    TEST_ASSERT(llama_dit_resolve_flash_attn(LLAMA_DIT_QWEN_IMAGE, /*backend_supports=*/true,
                                                   /*no_env=*/true, /*force_env=*/false) == false,
                "LLAMA_NO_FLASH_ATTN still wins");

    // Backend support is the hard gate: force cannot invent FA support.
    TEST_ASSERT(llama_dit_resolve_flash_attn(LLAMA_DIT_QWEN_IMAGE, /*backend_supports=*/false,
                                                   /*no_env=*/false, /*force_env=*/true) == false,
                "force_env must not override backend_supports=false");

    // KREA2 is no longer gated: FA on by default wherever the backend has it.
    TEST_ASSERT(llama_dit_resolve_flash_attn(LLAMA_DIT_KREA2, /*backend_supports=*/true,
                                                   /*no_env=*/false, /*force_env=*/false) == true,
                "KREA2 takes flash attention by default now");
    TEST_ASSERT(llama_dit_resolve_flash_attn(LLAMA_DIT_KREA2, /*backend_supports=*/true,
                                                   /*no_env=*/true, /*force_env=*/false) == false,
                "LLAMA_NO_FLASH_ATTN still turns KREA2 FA off");

    // A non-gated arch keeps its normal auto-detect behavior.
    TEST_ASSERT(llama_dit_resolve_flash_attn(LLAMA_DIT_FLUX_DEV, /*backend_supports=*/true,
                                                   /*no_env=*/false, /*force_env=*/false) == true,
                "FLUX must default to FA-enabled when the backend supports it");
    TEST_ASSERT(llama_dit_resolve_flash_attn(LLAMA_DIT_FLUX_DEV, /*backend_supports=*/true,
                                                   /*no_env=*/true, /*force_env=*/false) == false,
                "LLAMA_NO_FLASH_ATTN must disable FA even for a non-gated arch");

    TEST_PASS("test_resolve_flash_attn");
    return 0;
}

// Shape/build smoke test for the Krea-2-Turbo single-stream DiT block.
// Builds one dit_build_krea2_block over a synthetic combined [text||image]
// stream on a tiny ggml context and asserts the output keeps the input
// [hidden, seq] shape. Uses small dims (GQA 4:1, head_dim 8) so the graph is
// cheap; only op-construction shapes are checked (no compute needed). This
// exercises the GQA reshape/repeat, per-head QK-norm, 3-axis RoPE, the
// attention-internal sigmoid gate, the 6-way AdaLN split, and the SwiGLU FFN.
static int test_krea2_block_shape() {
    const int hidden       = 32;   // = num_heads * head_dim = 4 * 8
    const int num_heads    = 4;
    const int num_kv_heads = 1;    // GQA group = 4 (mirrors Krea-2's 48:12)
    const int head_dim     = 8;
    const int ffn_hidden   = 48;   // arbitrary SwiGLU hidden for the shape test
    const int seq_len      = 6;    // combined [text||image] tokens
    const float norm_eps   = 1e-6f;

    struct ggml_init_params gparams = {
        /* .mem_size   = */ 16 * 1024 * 1024,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ false,
    };
    struct ggml_context * gctx = ggml_init(gparams);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    // Synthetic combined stream and per-block weights.
    struct ggml_tensor * x = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, seq_len);

    dit_krea2_block blk = {};
    blk.norm1     = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, hidden);
    blk.norm2     = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, hidden);
    blk.q_proj    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, num_heads * head_dim);
    blk.k_proj    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, num_kv_heads * head_dim);
    blk.v_proj    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, num_kv_heads * head_dim);
    blk.out_proj  = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, num_heads * head_dim, hidden);
    blk.attn_gate = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, hidden);
    blk.norm_q    = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, head_dim);
    blk.norm_k    = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, head_dim);
    blk.ffn_w1    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, ffn_hidden);
    blk.ffn_w3    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, ffn_hidden);
    blk.ffn_w2    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, ffn_hidden, hidden);
    blk.scale_shift_table = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, 6);

    // Shared time modulation [6*hidden] and 3-axis RoPE tables [head_dim/2, seq].
    struct ggml_tensor * t_mod = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 6 * hidden);
    struct ggml_tensor * rope_cos = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, head_dim / 2, seq_len);
    struct ggml_tensor * rope_sin = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, head_dim / 2, seq_len);

    struct ggml_tensor * out = dit_build_krea2_block(
        gctx, x, t_mod, &blk, rope_cos, rope_sin,
        num_heads, num_kv_heads, head_dim, hidden, norm_eps, /*use_flash_attn=*/false,
        /*block_idx=*/0);

    TEST_ASSERT(out != nullptr, "krea2 block returned null");
    printf("  Krea2 block out shape: [%lld, %lld] (expected [%d, %d])\n",
           (long long)out->ne[0], (long long)out->ne[1], hidden, seq_len);
    TEST_ASSERT(out->ne[0] == hidden, "krea2 block hidden dim mismatch");
    TEST_ASSERT(out->ne[1] == seq_len, "krea2 block seq len mismatch");

    ggml_free(gctx);
    TEST_PASS("test_krea2_block_shape");
    return 0;
}

// The krea2 use_flash_attn flag must REACH ggml_flash_attn_ext.
//
// `llama_dit_build_graph` passed a literal `false` into
// dit_build_krea2_stream, so LLAMA_FORCE_FLASH_ATTN flipped only the
// load-time log line: the forced render on the CUDA host came back
// bit-identical to the unforced one, which looks like a passing FA test and is
// actually proof the flag was dropped. This inspects the built graph for the op
// instead of trusting a log line -- no compute, no GPU.
static int test_krea2_flash_attn_reaches_graph() {
    const int hidden       = 32;
    const int num_heads    = 4;
    const int num_kv_heads = 1;
    const int head_dim     = 8;
    const int ffn_hidden   = 48;
    const int seq_len      = 6;
    const float norm_eps   = 1e-6f;

    struct ggml_init_params gparams = {
        /* .mem_size   = */ 16 * 1024 * 1024,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ false,
    };

    // Returns how many GGML_OP_FLASH_ATTN_EXT nodes the block's graph contains.
    auto count_fa = [&](bool use_flash_attn, bool with_bias) -> int {
        struct ggml_context * gctx = ggml_init(gparams);
        if (!gctx) { return -1; }

        struct ggml_tensor * x = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, seq_len);

        dit_krea2_block blk = {};
        blk.norm1     = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, hidden);
        blk.norm2     = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, hidden);
        blk.q_proj    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, num_heads * head_dim);
        blk.k_proj    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, num_kv_heads * head_dim);
        blk.v_proj    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, num_kv_heads * head_dim);
        blk.out_proj  = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, num_heads * head_dim, hidden);
        blk.attn_gate = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, hidden);
        blk.norm_q    = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, head_dim);
        blk.norm_k    = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, head_dim);
        blk.ffn_w1    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, ffn_hidden);
        blk.ffn_w3    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, ffn_hidden);
        blk.ffn_w2    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, ffn_hidden, hidden);
        blk.scale_shift_table = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, 6);

        struct ggml_tensor * t_mod    = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 6 * hidden);
        struct ggml_tensor * rope_cos = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, head_dim / 2, seq_len);
        struct ggml_tensor * rope_sin = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, head_dim / 2, seq_len);

        struct ggml_tensor * bias = nullptr;
        if (with_bias) {
            bias = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, seq_len);
        }

        struct ggml_tensor * out = dit_build_krea2_block(
            gctx, x, t_mod, &blk, rope_cos, rope_sin,
            num_heads, num_kv_heads, head_dim, hidden, norm_eps, use_flash_attn,
            /*block_idx=*/0, bias);
        if (!out) { ggml_free(gctx); return -1; }

        struct ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, out);

        int n = 0;
        for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
            if (ggml_graph_node(gf, i)->op == GGML_OP_FLASH_ATTN_EXT) { n++; }
        }
        ggml_free(gctx);
        return n;
    };

    const int fa_off      = count_fa(/*use_flash_attn=*/false, /*with_bias=*/false);
    const int fa_on       = count_fa(/*use_flash_attn=*/true,  /*with_bias=*/false);
    const int fa_on_bias  = count_fa(/*use_flash_attn=*/true,  /*with_bias=*/true);

    printf("  Krea2 FA nodes: off=%d on=%d on+bias=%d\n", fa_off, fa_on, fa_on_bias);

    TEST_ASSERT(fa_off == 0, "FA off must build no ggml_flash_attn_ext node");
    TEST_ASSERT(fa_on == 1,  "FA on must build exactly one ggml_flash_attn_ext node");
    // A query-broadcast key-padding bias cannot be expressed by
    // ggml_flash_attn_ext, so the block must fall back to the manual path.
    TEST_ASSERT(fa_on_bias == 0,
                "a key-padding bias must force the manual attention path even with FA on");

    TEST_PASS("test_krea2_flash_attn_reaches_graph");
    return 0;
}

// ---------------------------------------------------------------------------
// Krea-2 key-padding mask: numeric unit test (no model needed).
//
// The reference masks padded TEXT keys for every query
// (`cat([encoder_attention_mask, image_ones])[:, None, None, :]` in
// Krea2Transformer2DModel.forward). Llama expresses that as an additive
// bias over the key axis, added to the attention logits before the softmax.
//
// Three things are asserted, on real computed values:
//   1. a padded key really is -inf-equivalent before the softmax: changing the
//      PAD tokens' contents leaves the valid tokens' outputs BIT-identical;
//   2. the valid tokens' outputs of the padded+masked run equal the unpadded
//      run over the same valid tokens, within 1e-5;
//   3. the same padded run WITHOUT the mask does diverge, so (1) and (2) cannot
//      be passed by a mask that is silently ignored.
// ---------------------------------------------------------------------------
static int test_krea2_pad_mask_equivalence() {
    const int hidden       = 32;
    const int num_heads    = 4;
    const int num_kv_heads = 1;    // GQA group = 4, as in the real block
    const int head_dim     = 8;
    const int ffn_hidden   = 48;
    const int n_valid      = 4;    // real tokens
    const int n_pad        = 5;    // PAD tokens appended after them
    const float norm_eps   = 1e-6f;

    struct ggml_init_params gparams = {
        /* .mem_size   = */ (size_t)64 * 1024 * 1024,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ false,
    };
    struct ggml_context * gctx = ggml_init(gparams);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    // Deterministic pseudo-random fill, so the test is reproducible.
    uint32_t rng = 12345u;
    auto frand = [&]() {
        rng = rng * 1664525u + 1013904223u;
        return ((float)(rng >> 8) / (float)(1 << 24)) * 2.0f - 1.0f;
    };
    auto fill = [&](struct ggml_tensor * t) {
        float * d = (float *)t->data;
        for (int64_t i = 0; i < ggml_nelements(t); i++) d[i] = 0.25f * frand();
        return t;
    };

    dit_krea2_block blk = {};
    blk.norm1     = fill(ggml_new_tensor_1d(gctx, GGML_TYPE_F32, hidden));
    blk.norm2     = fill(ggml_new_tensor_1d(gctx, GGML_TYPE_F32, hidden));
    blk.q_proj    = fill(ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, num_heads * head_dim));
    blk.k_proj    = fill(ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, num_kv_heads * head_dim));
    blk.v_proj    = fill(ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, num_kv_heads * head_dim));
    blk.out_proj  = fill(ggml_new_tensor_2d(gctx, GGML_TYPE_F32, num_heads * head_dim, hidden));
    blk.attn_gate = fill(ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, hidden));
    blk.norm_q    = fill(ggml_new_tensor_1d(gctx, GGML_TYPE_F32, head_dim));
    blk.norm_k    = fill(ggml_new_tensor_1d(gctx, GGML_TYPE_F32, head_dim));
    blk.ffn_w1    = fill(ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, ffn_hidden));
    blk.ffn_w3    = fill(ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, ffn_hidden));
    blk.ffn_w2    = fill(ggml_new_tensor_2d(gctx, GGML_TYPE_F32, ffn_hidden, hidden));
    blk.scale_shift_table = fill(ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, 6));

    // Shared valid-token activations, reused by every run.
    std::vector<float> valid_x((size_t)hidden * n_valid);
    for (auto & v : valid_x) v = 0.5f * frand();

    std::vector<float> pad_a((size_t)hidden * n_pad), pad_b((size_t)hidden * n_pad);
    for (auto & v : pad_a) v = 3.0f * frand();
    for (auto & v : pad_b) v = -7.0f * frand();

    // Run one block and return the first n_valid token rows.
    auto run = [&](int seq_len, const std::vector<float> & pad_fill, bool masked) {
        struct ggml_tensor * x = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, seq_len);
        memcpy(x->data, valid_x.data(), valid_x.size() * sizeof(float));
        if (seq_len > n_valid) {
            memcpy((float *)x->data + (size_t)hidden * n_valid, pad_fill.data(),
                   pad_fill.size() * sizeof(float));
        }
        struct ggml_tensor * bias = nullptr;
        if (masked) {
            bias = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, seq_len);
            float * b = (float *)bias->data;
            for (int i = 0; i < seq_len; i++) b[i] = (i < n_valid) ? 0.0f : -1e30f;
        }
        struct ggml_tensor * out = dit_build_krea2_block(
            gctx, x, /*t_mod=*/nullptr, &blk, /*rope_cos=*/nullptr, /*rope_sin=*/nullptr,
            num_heads, num_kv_heads, head_dim, hidden, norm_eps, /*use_flash_attn=*/false,
            /*block_idx=*/-1, bias);
        struct ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, out);
        ggml_graph_compute_with_ctx(gctx, gf, 2);
        std::vector<float> rows((size_t)hidden * n_valid);
        memcpy(rows.data(), out->data, rows.size() * sizeof(float));
        return rows;
    };

    const std::vector<float> unpadded = run(n_valid, {}, /*masked=*/false);
    const std::vector<float> padded_a = run(n_valid + n_pad, pad_a, /*masked=*/true);
    const std::vector<float> padded_b = run(n_valid + n_pad, pad_b, /*masked=*/true);

    // 1. Masked PAD keys contribute nothing: their contents cannot move a valid row.
    int differing = 0;
    for (size_t i = 0; i < padded_a.size(); i++) {
        if (padded_a[i] != padded_b[i]) differing++;
    }
    printf("  Krea2 pad mask: %d/%d valid outputs moved when the PAD contents changed\n",
           differing, (int)padded_a.size());
    TEST_ASSERT(differing == 0, "masked PAD keys still influenced the valid tokens");

    // 2. ...and the masked run reproduces the unpadded run.
    double max_abs = 0.0;
    for (size_t i = 0; i < unpadded.size(); i++) {
        max_abs = std::max(max_abs, (double)fabsf(padded_a[i] - unpadded[i]));
    }
    printf("  Krea2 pad mask: max |padded+masked - unpadded| over valid tokens = %.3e\n", max_abs);
    TEST_ASSERT(max_abs < 1e-5, "padded+masked valid outputs diverge from the unpadded run");

    // 3. The unmasked padded run must actually differ -- otherwise 1 and 2 would
    //    also pass with a mask that is silently ignored.
    const std::vector<float> unmasked = run(n_valid + n_pad, pad_a, /*masked=*/false);
    double max_unmasked = 0.0;
    for (size_t i = 0; i < unpadded.size(); i++) {
        max_unmasked = std::max(max_unmasked, (double)fabsf(unmasked[i] - unpadded[i]));
    }
    printf("  Krea2 pad mask: max |padded UNmasked - unpadded| = %.3e (must be large)\n", max_unmasked);
    TEST_ASSERT(max_unmasked > 1e-4, "PAD tokens did not perturb the unmasked run -- test is vacuous");

    ggml_free(gctx);
    TEST_PASS("test_krea2_pad_mask_equivalence");
    return 0;
}

// Shape/build smoke test for the Krea-2-Turbo text-fusion refiner.
// Builds dit_build_krea2_refiner over 12 synthetic Qwen3-VL taps (each
// [refiner_dim, txt_seq]) on a tiny ggml context and asserts the fused output
// keeps the [refiner_dim, txt_seq] shape. Uses small dims (full MHA 4 heads,
// head_dim 8) so the graph is cheap; only op-construction shapes are checked.
// This exercises the tap stacking, the batched layerwise stage (batch =
// txt_seq), the projector 12->1 collapse, and the token stage (batch = 1).
static int test_krea2_refiner_shape() {
    const int refiner_dim = 32;   // = num_heads * head_dim = 4 * 8
    const int num_heads   = 4;
    const int head_dim    = 8;
    const int ffn_hidden  = 48;   // arbitrary SwiGLU hidden for the shape test
    const int n_taps      = 12;
    const int txt_seq     = 3;    // text tokens
    const float norm_eps  = 1e-6f;

    struct ggml_init_params gparams = {
        /* .mem_size   = */ 32 * 1024 * 1024,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ false,
    };
    struct ggml_context * gctx = ggml_init(gparams);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    // Helper: allocate one refiner fusion block's weights.
    auto make_block = [&](dit_krea2_refiner_block & b) {
        b.prenorm   = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, refiner_dim);
        b.postnorm  = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, refiner_dim);
        b.q_proj    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, refiner_dim, refiner_dim);
        b.k_proj    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, refiner_dim, refiner_dim);
        b.v_proj    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, refiner_dim, refiner_dim);
        b.out_proj  = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, refiner_dim, refiner_dim);
        b.attn_gate = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, refiner_dim, refiner_dim);
        b.norm_q    = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, head_dim);
        b.norm_k    = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, head_dim);
        b.ffn_w1    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, refiner_dim, ffn_hidden);
        b.ffn_w3    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, refiner_dim, ffn_hidden);
        b.ffn_w2    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, ffn_hidden, refiner_dim);
    };

    dit_krea2_refiner refiner;
    refiner.layerwise.resize(2);
    refiner.token.resize(2);
    make_block(refiner.layerwise[0]);
    make_block(refiner.layerwise[1]);
    make_block(refiner.token[0]);
    make_block(refiner.token[1]);
    // Projector Linear(n_taps -> 1), no bias: weight [n_taps, 1].
    refiner.projector = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_taps, 1);

    // 12 synthetic taps, each [refiner_dim, txt_seq].
    struct ggml_tensor * taps[n_taps];
    for (int i = 0; i < n_taps; i++) {
        taps[i] = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, refiner_dim, txt_seq);
    }

    struct ggml_tensor * out = dit_build_krea2_refiner(
        gctx, &refiner, taps, n_taps,
        num_heads, head_dim, refiner_dim, ffn_hidden, norm_eps);

    TEST_ASSERT(out != nullptr, "krea2 refiner returned null");
    printf("  Krea2 refiner out shape: [%lld, %lld] (expected [%d, %d])\n",
           (long long)out->ne[0], (long long)out->ne[1], refiner_dim, txt_seq);
    TEST_ASSERT(out->ne[0] == refiner_dim, "krea2 refiner dim mismatch");
    TEST_ASSERT(out->ne[1] == txt_seq, "krea2 refiner txt_seq mismatch");

    ggml_free(gctx);
    TEST_PASS("test_krea2_refiner_shape");
    return 0;
}

// Graph-assembly smoke test for the Krea-2-Turbo single-stream body.
// Builds dit_build_krea2_stream -- the exact function llama_dit_build_graph's
// krea2 branch calls -- over a tiny [text || image] stream and asserts the returned
// velocity has the patch-space shape [out_dim, img_seq]: the text tokens have been
// dropped and only the image tokens survive the final layer (## Text-Token Update
// Policy). Tiny dims (GQA 4:1, head_dim 8, 2 blocks) keep the graph cheap; only
// op-construction shapes are checked.
static int test_krea2_build_graph_shape() {
    const int hidden       = 32;   // = num_heads * head_dim = 4 * 8
    const int num_heads    = 4;
    const int num_kv_heads = 1;    // GQA group = 4 (mirrors Krea-2's 48:12)
    const int head_dim     = 8;
    const int ffn_hidden   = 48;
    const int n_blocks     = 2;
    const int txt_seq      = 3;    // text tokens (concatenated AHEAD of the image)
    const int img_seq      = 4;    // 2x2 patch grid
    const int out_dim      = 16;   // out_channels * patch^2 = 4 * 2 * 2
    const float norm_eps   = 1e-5f;

    struct ggml_init_params gparams = {
        /* .mem_size   = */ 64 * 1024 * 1024,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ false,
    };
    struct ggml_context * gctx = ggml_init(gparams);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    dit_krea2_block blocks[n_blocks] = {};
    for (int i = 0; i < n_blocks; i++) {
        dit_krea2_block & b = blocks[i];
        b.norm1     = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, hidden);
        b.norm2     = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, hidden);
        b.q_proj    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, num_heads * head_dim);
        b.k_proj    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, num_kv_heads * head_dim);
        b.v_proj    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, num_kv_heads * head_dim);
        b.out_proj  = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, num_heads * head_dim, hidden);
        b.attn_gate = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, hidden);
        b.norm_q    = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, head_dim);
        b.norm_k    = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, head_dim);
        b.ffn_w1    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, ffn_hidden);
        b.ffn_w3    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, ffn_hidden);
        b.ffn_w2    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, ffn_hidden, hidden);
        b.scale_shift_table = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, 6);
    }

    dit_krea2_head head = {};
    head.t_mod        = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, 6 * hidden);
    head.t_mod_bias   = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 6 * hidden);
    head.final_norm   = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, hidden);
    head.final_table  = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, 2);
    head.final_proj   = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, out_dim);
    head.final_proj_b = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, out_dim);

    struct ggml_tensor * img   = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, img_seq);
    struct ggml_tensor * txt   = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, txt_seq);
    struct ggml_tensor * t_emb = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, 1);

    // Joint RoPE tables cover the FULL [text || image] sequence (text rows carry
    // position (0,0,0) -> identity rotation, filled in by the forward path).
    struct ggml_tensor * rope_cos = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, head_dim / 2, txt_seq + img_seq);
    struct ggml_tensor * rope_sin = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, head_dim / 2, txt_seq + img_seq);

    struct ggml_tensor * out = dit_build_krea2_stream(
        gctx, img, txt, t_emb, &head, blocks, n_blocks,
        rope_cos, rope_sin,
        num_heads, num_kv_heads, head_dim, hidden, norm_eps, /*use_flash_attn=*/false);

    TEST_ASSERT(out != nullptr, "krea2 stream returned null (no build_graph branch?)");
    printf("  Krea2 stream out shape: [%lld, %lld] (expected [%d, %d])\n",
           (long long)out->ne[0], (long long)out->ne[1], out_dim, img_seq);
    TEST_ASSERT(out->ne[0] == out_dim, "krea2 stream out_dim mismatch");
    TEST_ASSERT(out->ne[1] == img_seq, "krea2 stream must return image tokens only");

    ggml_free(gctx);
    TEST_PASS("test_krea2_build_graph_shape");
    return 0;
}

// Model-gated end-to-end forward check for Krea-2 (Turbo or Base -- same graph).
// Skipped unless LLAMA_KREA2_GGUF points at the Task 7 GGUF. Loads it,
// asserts the arch resolves to LLAMA_DIT_KREA2, runs one forward on a 64x64
// latent with a dummy [6144, 8] text stream, and asserts the velocity is finite,
// correctly shaped and has non-zero variance.
static int test_krea2_forward_finite() {
    const char * path = getenv("LLAMA_KREA2_GGUF");
    if (!path || !path[0]) {
        printf("SKIPPED: test_krea2_forward_finite (set LLAMA_KREA2_GGUF)\n");
        return 0;
    }
    FILE * f = fopen(path, "rb");
    if (!f) {
        printf("SKIPPED: test_krea2_forward_finite (cannot open %s)\n", path);
        return 0;
    }
    fclose(f);

    printf("  Loading Krea-2 GGUF: %s\n", path);
    struct llama_dit_ctx * dit = llama_dit_load(path);
    TEST_ASSERT(dit != nullptr, "failed to load the Krea-2 GGUF");

    // Zero missing REQUIRED tensors. Without this the rest of the test cannot
    // catch a renamed or absent tensor: every consumer is null-guarded, so a
    // partially-wired graph still returns finite output with healthy variance.
    // (The loader also refuses such a GGUF outright; this asserts the invariant
    // instead of trusting the log line.)
    TEST_ASSERT(llama_dit_krea2_missing_tensors(dit) == 0,
                "krea2 GGUF has missing required tensors");

    struct llama_dit_params p = llama_dit_get_params(dit);
    TEST_ASSERT(p.type == LLAMA_DIT_KREA2, "arch did not resolve to LLAMA_DIT_KREA2");
    TEST_ASSERT(p.hidden_size == 6144, "krea2 hidden_size should be 6144");
    TEST_ASSERT(p.num_mmdit_blocks == 28, "krea2 should have 28 blocks");

    const int64_t lat_wh  = 64;
    const int64_t txt_seq = 8;

    struct ggml_init_params gparams = {
        /* .mem_size   = */ (size_t)512 * 1024 * 1024,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ false,
    };
    struct ggml_context * gctx = ggml_init(gparams);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    struct ggml_tensor * latent = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, lat_wh, lat_wh, p.in_channels);
    {
        float * d = (float *)latent->data;
        for (int64_t i = 0; i < ggml_nelements(latent); i++) {
            d[i] = 0.01f * (float)((i * 37) % 101 - 50);
        }
    }
    struct ggml_tensor * ts = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 1);
    ggml_set_f32(ts, 1.0f);  // sigma = 1 (pure noise); the DiT rescales by 1000 internally

    // Dummy text stream: the refiner+txtmlp output width for the DiT is context_dim.
    struct ggml_tensor * txt = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, p.context_dim, txt_seq);
    {
        float * d = (float *)txt->data;
        for (int64_t i = 0; i < ggml_nelements(txt); i++) {
            d[i] = 0.02f * (float)((i * 11) % 61 - 30);
        }
    }

    struct ggml_tensor * out = llama_dit_forward(dit, gctx, latent, ts, txt, nullptr, nullptr);
    TEST_ASSERT(out != nullptr, "krea2 forward returned null");
    TEST_ASSERT(out->ne[0] == lat_wh && out->ne[1] == lat_wh && out->ne[2] == p.out_channels,
                "krea2 forward output shape mismatch");

    const float * od = (const float *)out->data;
    int64_t n = ggml_nelements(out);
    double sum = 0.0, sumsq = 0.0;
    float mn = od[0], mx = od[0];
    for (int64_t i = 0; i < n; i++) {
        TEST_ASSERT(std::isfinite(od[i]), "krea2 forward produced NaN/Inf");
        sum += od[i];
        sumsq += (double)od[i] * od[i];
        if (od[i] < mn) mn = od[i];
        if (od[i] > mx) mx = od[i];
    }
    double mean = sum / (double)n;
    double var = sumsq / (double)n - mean * mean;
    printf("  Krea2 velocity: n=%lld min=%.4f max=%.4f mean=%.6f var=%.6f\n",
           (long long)n, mn, mx, mean, var);
    TEST_ASSERT(var > 1e-8, "krea2 forward output has zero variance (dead graph?)");

    // A key-padding mask whose length disagrees with the text stream must be
    // REFUSED, not silently dropped: building the graph without it would leave
    // the PAD tokens as live keys and render plausible-looking wrong output.
    {
        std::vector<float> bad_mask((size_t)txt_seq + 3, 1.0f);
        bad_mask[0] = 0.0f;
        llama_dit_krea2_set_text_mask(dit, bad_mask.data(), (int)bad_mask.size());
        struct ggml_tensor * refused = llama_dit_forward(dit, gctx, latent, ts, txt, nullptr, nullptr);
        printf("  Krea2 mask/seq mismatch (%d vs %lld): forward returned %s\n",
               (int)bad_mask.size(), (long long)txt_seq, refused ? "a tensor" : "null (refused)");
        TEST_ASSERT(refused == nullptr, "krea2 forward accepted a mask that does not match the text stream");

        // ...and clearing it must restore the working, unmasked graph.
        llama_dit_krea2_set_text_mask(dit, nullptr, 0);
        struct ggml_tensor * again = llama_dit_forward(dit, gctx, latent, ts, txt, nullptr, nullptr);
        TEST_ASSERT(again != nullptr, "krea2 forward did not recover after the mask was cleared");
    }

    ggml_free(gctx);
    llama_dit_free(dit);
    TEST_PASS("test_krea2_forward_finite");
    return 0;
}



// Krea-2 Base CFG must not rebuild the DiT graph on every forward.
//
// The forward graph cache is keyed on input shapes; rebuilding a 28-block graph
// costs more than the forward itself. Krea-2 Base runs 28 steps x 2 forwards, and
// TWO things used to invalidate the cache on every one of those 56 forwards:
//
//   1. the conditional and unconditional text streams had different lengths
//      (compacted layout), so the shape key differed -- fixed on the pipeline
//      side by forcing the reference's padded layout (both streams 546 tokens)
//      whenever Base CFG is active;
//   2. llama_dit_krea2_set_text_mask invalidated on any mask CONTENT change,
//      and the CFG step swaps mask content around each forward -- fixed here: the
//      mask is a graph INPUT refilled from krea2_text_mask on every forward
//      (cache hit included), so only its PRESENCE and LENGTH are topology.
//
// This test asserts (2) directly, which is the half that lives in this file: one
// graph build survives a cond -> uncond -> cond mask swap at a fixed length, and
// a length change or a clear still invalidates.
//
// Model-gated: a real graph needs real weights. Set LLAMA_KREA2_GGUF.
static int test_krea2_cfg_keeps_the_graph_cached() {
    const char * path = getenv("LLAMA_KREA2_GGUF");
    if (!path || !path[0]) {
        printf("SKIPPED: test_krea2_cfg_keeps_the_graph_cached (set LLAMA_KREA2_GGUF)\n");
        return 0;
    }
    FILE * probe = fopen(path, "rb");
    if (!probe) {
        printf("SKIPPED: test_krea2_cfg_keeps_the_graph_cached (cannot open %s)\n", path);
        return 0;
    }
    fclose(probe);

    struct llama_dit_ctx * dit = llama_dit_load(path);
    TEST_ASSERT(dit != nullptr, "failed to load the Krea-2 GGUF");
    struct llama_dit_params p = llama_dit_get_params(dit);
    TEST_ASSERT(p.type == LLAMA_DIT_KREA2, "arch did not resolve to LLAMA_DIT_KREA2");

    // Deliberately TINY. This test is about graph-cache identity, not numbers,
    // and a mask forces the manual attention path (no ggml_flash_attn_ext), which
    // at test_krea2_forward_finite's 64x64 latent takes minutes per forward on CPU.
    const int64_t lat_wh  = 16;
    const int64_t txt_seq = 8;

    struct ggml_init_params gparams = {
        /* .mem_size   = */ (size_t)512 * 1024 * 1024,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ false,
    };
    struct ggml_context * gctx = ggml_init(gparams);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    struct ggml_tensor * latent = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, lat_wh, lat_wh, p.in_channels);
    for (int64_t i = 0; i < ggml_nelements(latent); i++) {
        ((float *)latent->data)[i] = 0.01f * (float)((i * 37) % 101 - 50);
    }
    struct ggml_tensor * ts = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 1);
    ggml_set_f32(ts, 0.5f);
    // context_dim (the refiner width), NOT hidden_size: the 2560 -> 6144 txtmlp
    // projection runs inside the forward, as in test_krea2_forward_finite.
    struct ggml_tensor * txt = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, p.context_dim, txt_seq);
    for (int64_t i = 0; i < ggml_nelements(txt); i++) {
        ((float *)txt->data)[i] = 0.001f * (float)((i * 17) % 61 - 30);
    }

    // The two masks a CFG step swaps between: SAME length, different content.
    std::vector<float> cond_mask((size_t)txt_seq, 1.0f);
    cond_mask[6] = 0.0f; cond_mask[7] = 0.0f;
    std::vector<float> uncond_mask((size_t)txt_seq, 1.0f);
    for (int i = 2; i < 8; i++) uncond_mask[(size_t)i] = 0.0f;  // shorter negative prompt

    int failed = 0;

    llama_dit_krea2_set_text_mask(dit, cond_mask.data(), (int)cond_mask.size());
    struct ggml_tensor * o1 = llama_dit_forward(dit, gctx, latent, ts, txt, nullptr, nullptr);
    TEST_ASSERT(o1 != nullptr, "conditional forward failed");
    TEST_ASSERT(llama_dit_graph_cache_is_valid(dit),
                "the first krea2 forward did not populate the graph cache");

    // THE REGRESSION: swapping to the unconditional mask must keep the cache.
    llama_dit_krea2_set_text_mask(dit, uncond_mask.data(), (int)uncond_mask.size());
    if (!llama_dit_graph_cache_is_valid(dit)) {
        printf("  FAIL: swapping the krea2 mask CONTENT invalidated the graph cache\n");
        failed++;
    }
    struct ggml_tensor * o2 = llama_dit_forward(dit, gctx, latent, ts, txt, nullptr, nullptr);
    TEST_ASSERT(o2 != nullptr, "unconditional forward failed");
    TEST_ASSERT(llama_dit_graph_cache_is_valid(dit),
                "the cached graph was dropped by the unconditional forward");

    // ...and back to the conditional one, which is what the next step does.
    llama_dit_krea2_set_text_mask(dit, cond_mask.data(), (int)cond_mask.size());
    TEST_ASSERT(llama_dit_graph_cache_is_valid(dit),
                "swapping back to the conditional mask invalidated the graph cache");

    // The mask is still HONOURED, not merely tolerated: the two masks must give
    // different velocities. Without this the test would pass on a build that
    // ignored the mask entirely, which is the failure mode the relaxation risks.
    {
        const int64_t n = ggml_nelements(o1);
        double diff = 0.0;
        for (int64_t i = 0; i < n; i++) {
            const double d = (double)((float *)o1->data)[i] - (double)((float *)o2->data)[i];
            diff += d * d;
        }
        if (!(diff > 0.0)) {
            printf("  FAIL: cond and uncond masks produced identical output -- the refilled "
                   "bias is being ignored\n");
            failed++;
        }
    }

    // Length change and clear are topology, and must still invalidate.
    std::vector<float> longer((size_t)txt_seq + 1, 1.0f);
    longer[0] = 0.0f;
    llama_dit_krea2_set_text_mask(dit, longer.data(), (int)longer.size());
    TEST_ASSERT(!llama_dit_graph_cache_is_valid(dit),
                "a mask LENGTH change must invalidate the cached graph");

    llama_dit_krea2_set_text_mask(dit, cond_mask.data(), (int)cond_mask.size());
    struct ggml_tensor * o3 = llama_dit_forward(dit, gctx, latent, ts, txt, nullptr, nullptr);
    TEST_ASSERT(o3 != nullptr, "forward after the length change failed");
    TEST_ASSERT(llama_dit_graph_cache_is_valid(dit), "graph cache not repopulated");
    llama_dit_krea2_set_text_mask(dit, nullptr, 0);
    TEST_ASSERT(!llama_dit_graph_cache_is_valid(dit),
                "clearing the mask must invalidate the cached graph (the bias tensor goes away)");

    // ── THE SAME CONTRACT WITH REFERENCES INSTALLED (Phase F) ───────────────
    //
    // A grounded Krea-2 Base render is the case this exists for: references on
    // the DiT, two text streams per step, 56 forwards. The cond and uncond
    // GROUNDED streams differ in length by the prompt's token count, so
    // llama_diffusion_generate() pads the shorter one with masked-off rows
    // to make them equal. What that buys is asserted here -- equal lengths keep
    // the cached graph across the swap, and the UNPADDED case (different
    // lengths) genuinely does not, which is why the padding is not optional.
    {
        const int64_t rgh = 2, rgw = 2;            // reference token grid
        std::vector<float> ref_lat((size_t)(p.in_channels * (2 * rgh) * (2 * rgw)));
        for (size_t i = 0; i < ref_lat.size(); i++) {
            ref_lat[i] = 0.005f * (float)((i * 23) % 71 - 35);
        }
        const float * ref_ptr = ref_lat.data();
        struct llama_krea2_ref_grid grid = { (int)rgh, (int)rgw };
        TEST_ASSERT(llama_dit_krea2_set_references(dit, &ref_ptr, &grid, 1) == 0,
                    "installing one reference failed");

        llama_dit_krea2_set_text_mask(dit, cond_mask.data(), (int)cond_mask.size());
        struct ggml_tensor * r1 = llama_dit_forward(dit, gctx, latent, ts, txt, nullptr, nullptr);
        TEST_ASSERT(r1 != nullptr, "conditional forward with a reference failed");
        TEST_ASSERT(llama_dit_graph_cache_is_valid(dit),
                    "the first reference-carrying forward did not populate the graph cache");

        // Equal-length masks: what the padded grounded streams produce.
        llama_dit_krea2_set_text_mask(dit, uncond_mask.data(), (int)uncond_mask.size());
        if (!llama_dit_graph_cache_is_valid(dit)) {
            printf("  FAIL: swapping the mask CONTENT with references installed "
                   "invalidated the graph cache\n");
            failed++;
        }
        struct ggml_tensor * r2 = llama_dit_forward(dit, gctx, latent, ts, txt, nullptr, nullptr);
        TEST_ASSERT(r2 != nullptr, "unconditional forward with a reference failed");
        TEST_ASSERT(llama_dit_graph_cache_is_valid(dit),
                    "the cached reference-carrying graph was dropped by the second forward");

        // The mask is still honoured with references in the sequence.
        {
            const int64_t n = ggml_nelements(r1);
            double diff = 0.0;
            for (int64_t i = 0; i < n; i++) {
                const double d = (double)((float *)r1->data)[i] - (double)((float *)r2->data)[i];
                diff += d * d;
            }
            if (!(diff > 0.0)) {
                printf("  FAIL: cond and uncond masks produced identical output with "
                       "references installed\n");
                failed++;
            }
        }

        // WHY THE PADDING EXISTS: unequal lengths do NOT share the graph.
        std::vector<float> shorter((size_t)txt_seq - 2, 1.0f);
        llama_dit_krea2_set_text_mask(dit, shorter.data(), (int)shorter.size());
        if (llama_dit_graph_cache_is_valid(dit)) {
            printf("  FAIL: a text-LENGTH change was expected to invalidate the graph "
                   "cache -- if it no longer does, the CFG padding is unnecessary\n");
            failed++;
        }

        llama_dit_krea2_set_references(dit, nullptr, nullptr, 0);
        llama_dit_krea2_set_text_mask(dit, nullptr, 0);
    }

    ggml_free(gctx);
    llama_dit_free(dit);
    TEST_ASSERT(failed == 0, "krea2 CFG graph-cache expectations failed");
    TEST_PASS("test_krea2_cfg_keeps_the_graph_cached");
    return 0;
}

// ---------------------------------------------------------------------------
// Krea-2 DiT tensor-level parity harness (model-gated, doubly).
//
// Compares the llama krea2 forward against the diffusers
// `Krea2Transformer2DModel` reference on identical synthetic inputs.
//
//   1. tests/krea2-parity-gen.py <dir>          -> latent.bin / taps.bin / meta.txt
//   2. tests/krea2-parity-ref.py <dir>          -> ref_*.bin  (needs the BF16
//                                                  diffusers checkpoint + torch)
//   3. LLAMA_KREA2_GGUF=... LLAMA_KREA2_PARITY_DIR=<dir> \
//        LLAMA_DIT_FORCE_CPU=1 build/bin/test-dit
//
// LLAMA_MAX_BLOCKS truncates the block stack on both sides (NBLOCKS= on
// the reference), which is what makes the divergence bisectable per block.
// Tolerances are loose enough for F16 weights and tight enough to reject any
// structural (wiring/ordering) defect, which is what this harness exists for.
//
// Setting both env vars IS the request for the gate, so from that point on a
// missing/short input or oracle file FAILS -- it never degrades to a pass. Only
// the absence of the env vars skips.
// ---------------------------------------------------------------------------
static bool krea2_read_bin(const std::string & path, std::vector<float> & out, int64_t n) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) { printf("  parity: missing %s\n", path.c_str()); return false; }
    out.resize((size_t)n);
    size_t got = fread(out.data(), sizeof(float), (size_t)n, f);
    fclose(f);
    if ((int64_t)got != n) { printf("  parity: short read %s (%zu of %lld)\n", path.c_str(), got, (long long)n); return false; }
    return true;
}

static void krea2_write_bin(const std::string & path, const float * d, int64_t n) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) return;
    fwrite(d, sizeof(float), (size_t)n, f);
    fclose(f);
}

// Fails the test rather than skipping it: both env vars being set IS the
// operator asking for the gate, so a missing or short oracle file is a failure
// of the harness, not a reason to report a pass.
static bool krea2_require_bin(const std::string & path, std::vector<float> & out, int64_t n) {
    if (krea2_read_bin(path, out, n)) return true;
    fprintf(stderr, "FAILED: parity oracle missing or short: %s\n"
                    "  regenerate it with the matching tests/<arch>-parity-gen.py + tests/<arch>-parity-ref.py\n",
            path.c_str());
    return false;
}

// max-abs error, relative error (||a-b|| / ||b||) and cosine similarity.
static void krea2_compare(const char * name, const std::vector<float> & a,
                          const std::vector<float> & b,
                          double & max_abs, double & rel, double & cos) {
    max_abs = 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0, dn = 0.0;
    for (size_t i = 0; i < a.size(); i++) {
        double d = (double)a[i] - (double)b[i];
        if (fabs(d) > max_abs) max_abs = fabs(d);
        dn += d * d;
        dot += (double)a[i] * b[i];
        na  += (double)a[i] * a[i];
        nb  += (double)b[i] * b[i];
    }
    rel = (nb > 0.0) ? sqrt(dn / nb) : 0.0;
    cos = (na > 0.0 && nb > 0.0) ? dot / (sqrt(na) * sqrt(nb)) : 0.0;
    printf("  parity %-22s max_abs=%.5g rel=%.5g cos=%.6f\n", name, max_abs, rel, cos);
}

static int test_krea2_reference_parity() {
    const char * gguf = getenv("LLAMA_KREA2_GGUF");
    const char * dir  = getenv("LLAMA_KREA2_PARITY_DIR");
    if (!gguf || !gguf[0] || !dir || !dir[0]) {
        printf("SKIPPED: test_krea2_reference_parity (set LLAMA_KREA2_GGUF and LLAMA_KREA2_PARITY_DIR)\n");
        return 0;
    }
    std::string d = std::string(dir) + "/";

    int lat = 0, ch = 0, txt = 0, ntaps = 0, rdim = 0;
    {
        FILE * f = fopen((d + "meta.txt").c_str(), "r");
        TEST_ASSERT(f != nullptr, "krea2 parity dir has no meta.txt (run tests/krea2-parity-gen.py)");
        char key[64]; int val;
        while (fscanf(f, "%63s %d", key, &val) == 2) {
            if (!strcmp(key, "lat")) lat = val;
            else if (!strcmp(key, "ch")) ch = val;
            else if (!strcmp(key, "txt")) txt = val;
            else if (!strcmp(key, "taps")) ntaps = val;
            else if (!strcmp(key, "rdim")) rdim = val;
        }
        fclose(f);
    }
    TEST_ASSERT(lat > 0 && ch > 0 && txt > 0 && ntaps > 0 && rdim > 0, "bad parity meta.txt");

    // The reference tag encodes the block truncation and the timestep so the
    // two sides cannot silently compare different configurations.
    const char * nb_env = getenv("LLAMA_MAX_BLOCKS");
    const char * tv_env = getenv("LLAMA_KREA2_PARITY_T");
    std::string nb  = nb_env ? nb_env : "28";
    std::string tv  = tv_env ? tv_env : "0.5";
    std::string tag = "n" + nb + "_t" + tv;
    float tval = (float)atof(tv.c_str());

    std::vector<float> latent_in, taps_in;
    TEST_ASSERT(krea2_require_bin(d + "latent.bin", latent_in, (int64_t)ch * lat * lat),
                "krea2 parity inputs missing (run tests/krea2-parity-gen.py)");
    TEST_ASSERT(krea2_require_bin(d + "taps.bin", taps_in, (int64_t)txt * ntaps * rdim),
                "krea2 parity inputs missing (run tests/krea2-parity-gen.py)");

    printf("  Krea-2 parity: gguf=%s dir=%s tag=%s\n", gguf, dir, tag.c_str());

    // ── THE ATTENTION PATH IS PINNED, NOT INHERITED ─────────────────────────
    //
    // This harness was written against the MANUAL softmax path and its oracle
    // was captured for it. Until 2026-09-05 that was also what it got for free,
    // because krea2 was in llama_dit_arch_disables_flash_attn. Taking
    // krea2 off that list silently switched this test onto ggml_flash_attn_ext
    // (the CPU backend's supports_op says yes), i.e. it would have started
    // validating a path nobody chose here.
    //
    // So both paths run, explicitly, against the same oracle: pass 1 forces the
    // manual path with LLAMA_NO_FLASH_ATTN (the env var is read at load,
    // so it is set around llama_dit_load and restored after), pass 2 lets
    // the resolved default stand. Their numbers are reported separately.
    const char * fa_env_saved = getenv("LLAMA_NO_FLASH_ATTN");
    const std::string fa_env_saved_val = fa_env_saved ? fa_env_saved : "";
    const bool fa_env_was_set = fa_env_saved != nullptr;
    auto restore_fa_env = [&]() {
        if (fa_env_was_set) { setenv("LLAMA_NO_FLASH_ATTN", fa_env_saved_val.c_str(), 1); }
        else                { unsetenv("LLAMA_NO_FLASH_ATTN"); }
    };

    // Runs the whole comparison once, against the same oracle files, with
    // flash attention forced off (`force_manual`) or left at the resolved
    // default. Returns the number of failed comparisons, or -1 on a harness
    // error (which the caller turns into a hard failure).
    auto run_pass = [&](bool force_manual, const char * label) -> int {
        if (force_manual) { setenv("LLAMA_NO_FLASH_ATTN", "1", 1); }
        else              { restore_fa_env(); }
        struct llama_dit_ctx * dit = llama_dit_load(gguf);
        restore_fa_env();
        if (!dit) { fprintf(stderr, "FAILED: could not load %s\n", gguf); return -1; }
        if (llama_dit_krea2_missing_tensors(dit) != 0) {
            fprintf(stderr, "FAILED: krea2 GGUF has missing required tensors\n");
            llama_dit_free(dit);
            return -1;
        }

        struct ggml_init_params gp = { (size_t)512 * 1024 * 1024, nullptr, false };
        struct ggml_context * gctx = ggml_init(gp);
        if (!gctx) { llama_dit_free(dit); return -1; }

        // taps: [n_taps * rdim, txt_seq] -- token-major, taps stacked in capture order.
        struct ggml_tensor * taps = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, (int64_t)ntaps * rdim, txt);
        memcpy(taps->data, taps_in.data(), taps_in.size() * sizeof(float));

        struct ggml_tensor * fused = llama_dit_krea2_fuse_text(dit, gctx, taps, /*text_mask=*/nullptr);
        if (!fused || fused->ne[0] != rdim || fused->ne[1] != txt) {
            fprintf(stderr, "FAILED: krea2 text fusion returned null or the wrong shape\n");
            ggml_free(gctx); llama_dit_free(dit); return -1;
        }

        const std::string sfx = std::string(label);
        int failed = 0;
        {
            std::vector<float> ref;
            std::vector<float> sal((size_t)rdim * txt);
            memcpy(sal.data(), fused->data, sal.size() * sizeof(float));
            krea2_write_bin(d + "sal_fused_text_" + tag + ".bin", sal.data(), (int64_t)sal.size());
            if (!krea2_require_bin(d + "ref_fused_text_" + tag + ".bin", ref, (int64_t)sal.size())) {
                failed++;
            } else {
                double ma, rel, cs;
                krea2_compare(("fused_text [" + sfx + "]").c_str(), sal, ref, ma, rel, cs);
                if (!(rel < 5e-2 && cs > 0.999)) { printf("  FAIL: fused_text parity [%s]\n", label); failed++; }
            }
        }

        struct ggml_tensor * latent = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, lat, lat, ch);
        memcpy(latent->data, latent_in.data(), latent_in.size() * sizeof(float));
        struct ggml_tensor * ts = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 1);
        ggml_set_f32(ts, tval);

        struct ggml_tensor * out = llama_dit_forward(dit, gctx, latent, ts, fused, nullptr, nullptr);
        if (!out || out->ne[0] != lat || out->ne[1] != lat || out->ne[2] != ch) {
            fprintf(stderr, "FAILED: krea2 forward returned null or the wrong shape\n");
            ggml_free(gctx); llama_dit_free(dit); return -1;
        }

        {
            std::vector<float> sal((size_t)lat * lat * ch);
            memcpy(sal.data(), out->data, sal.size() * sizeof(float));
            krea2_write_bin(d + "sal_vel_" + sfx + "_" + tag + ".bin", sal.data(), (int64_t)sal.size());
            std::vector<float> ref;
            if (!krea2_require_bin(d + "ref_vel_" + tag + ".bin", ref, (int64_t)sal.size())) {
                failed++;
            } else {
                double ma, rel, cs;
                krea2_compare(("velocity [" + sfx + "]").c_str(), sal, ref, ma, rel, cs);
                // SAME GATE FOR BOTH PATHS, and the weight type decides what
                // these numbers mean. Measured on reference host
                // (CPU backend, gfx1151) against the same diffusers oracle:
                //
                //   GGUF                        manual              resolved (FA)
                //   krea2-turbo-bf16.gguf   rel 0.00029157      rel 0.00039271
                //                           cos 1.000000        cos 1.000000
                //   krea2-turbo-q8_0.gguf   rel 0.0087297       rel 0.0081407
                //                           cos 0.999962        cos 0.999967
                //
                // The ATTENTION-PATH delta is ~1e-4 rel, visible only on the
                // BF16 weights; on Q8_0 it is swamped by quantization noise
                // thirty times larger, and which path looks "closer" flips
                // between the two builds. So do not read a quality ordering out
                // of either row -- both paths reproduce the oracle to well
                // inside the gate, which is the whole claim. Anyone re-running
                // this must say which GGUF they used.
                if (!(rel < 5e-2 && cs > 0.999)) { printf("  FAIL: velocity parity [%s]\n", label); failed++; }
            }
        }

        ggml_free(gctx);
        llama_dit_free(dit);
        return failed;
    };

    const int manual_failures = run_pass(/*force_manual=*/true,  "manual");
    TEST_ASSERT(manual_failures >= 0, "krea2 reference parity harness error (manual pass)");

    // The FA pass is not conditional on the arch gate: it asks the resolved
    // default what it is and reports it. On a backend with no flash attention
    // this is simply the manual pass again, which is a duplicate rather than a
    // hole -- and on this box (CPU supports_op says yes) it is the real thing.
    const int fa_failures = run_pass(/*force_manual=*/false, "resolved-default");
    TEST_ASSERT(fa_failures >= 0, "krea2 reference parity harness error (resolved-default pass)");

    TEST_ASSERT(manual_failures == 0, "krea2 reference parity failed on the manual softmax path");
    TEST_ASSERT(fa_failures == 0, "krea2 reference parity failed on the resolved-default attention path");
    TEST_PASS("test_krea2_reference_parity");
    return 0;
}

// ---------------------------------------------------------------------------
// Krea-2 in-context reference stream: the two weight-free unit tests.
//
// (a) POSITIONS. The frame ids and the centered fractional offsets are the one
//     part of Phase F that no shape check can catch -- a stream with the right
//     length and the wrong ids renders a plausible image that ignores the
//     reference. Pinned against the node's rule directly.
// (b) OUTPUT SLICE. Reference tokens run through every block and must then be
//     dropped: if they leaked into the final layer the caller would unpatchify
//     a longer sequence into the target's shape.
// ---------------------------------------------------------------------------
static int test_krea2_ref_positions() {
    // Two 4x4 references on an 8x8 target: frames 1 and 2, offset (8-4)/2 = 2.0
    // on both axes. This is the case named in the Task 26 brief.
    {
        struct llama_krea2_ref_grid grids[2] = { {4, 4}, {4, 4} };
        std::vector<dit_krea2_token_pos> pos;
        dit_krea2_build_ref_positions(8, 8, grids, 2, pos);
        TEST_ASSERT(pos.size() == 16 + 16 + 64, "2-ref stream has the wrong image token count");
        for (int i = 0; i < 2; i++) {
            for (int r = 0; r < 4; r++) {
                for (int c = 0; c < 4; c++) {
                    const dit_krea2_token_pos & t = pos[(size_t)(i * 16 + r * 4 + c)];
                    TEST_ASSERT(t.f == (float)(i + 1), "ref frame id must be i+1");
                    TEST_ASSERT(t.h == (float)r + 2.0f, "ref h offset must be exactly 2.0");
                    TEST_ASSERT(t.w == (float)c + 2.0f, "ref w offset must be exactly 2.0");
                }
            }
        }
        for (int r = 0; r < 8; r++) {
            for (int c = 0; c < 8; c++) {
                const dit_krea2_token_pos & t = pos[(size_t)(32 + r * 8 + c)];
                TEST_ASSERT(t.f == 0.0f, "target tokens live on frame 0");
                TEST_ASSERT(t.h == (float)r && t.w == (float)c, "target tokens are un-offset");
            }
        }
    }
    // A 4x5 reference on an 8x8 target: off_w = (8-5)/2 = 1.5. RoPE is
    // continuous, so the HALF-INTEGER position is the correct answer, not a
    // rounding candidate -- the released v1.2 weights were trained this way.
    {
        struct llama_krea2_ref_grid g = { 4, 5 };
        std::vector<dit_krea2_token_pos> pos;
        dit_krea2_build_ref_positions(8, 8, &g, 1, pos);
        TEST_ASSERT(pos.size() == 20 + 64, "1-ref stream has the wrong image token count");
        TEST_ASSERT(pos[0].f == 1.0f, "single ref sits on frame 1");
        TEST_ASSERT(pos[0].h == 2.0f, "off_h must be 2.0");
        TEST_ASSERT(pos[0].w == 1.5f, "off_w must be exactly 1.5, not rounded");
        TEST_ASSERT(pos[19].w == 4.0f + 1.5f, "last ref column keeps the fractional offset");
    }
    // A reference the same size as the target gets NO offset.
    {
        struct llama_krea2_ref_grid g = { 8, 8 };
        std::vector<dit_krea2_token_pos> pos;
        dit_krea2_build_ref_positions(8, 8, &g, 1, pos);
        TEST_ASSERT(pos[0].h == 0.0f && pos[0].w == 0.0f, "equal grids must not be offset");
    }
    // No references at all: the target grid, unchanged.
    {
        std::vector<dit_krea2_token_pos> pos;
        dit_krea2_build_ref_positions(8, 8, nullptr, 0, pos);
        TEST_ASSERT(pos.size() == 64, "n=0 must yield the plain target grid");
        TEST_ASSERT(pos[63].f == 0.0f && pos[63].h == 7.0f && pos[63].w == 7.0f,
                    "n=0 target grid is wrong");
    }
    TEST_PASS("test_krea2_ref_positions");
    return 0;
}

static int test_krea2_stream_excludes_ref_tokens() {
    const int hidden = 32, n_heads = 4, n_kv = 2, head_dim = 8, out_dim = 16;
    const int64_t txt_seq = 3, n_ref = 5, n_tgt = 7;
    const int n_blocks = 2;

    struct ggml_init_params ip = { (size_t)64 * 1024 * 1024, nullptr, false };
    struct ggml_context * ctx = ggml_init(ip);
    TEST_ASSERT(ctx != nullptr, "ggml_init failed");

    dit_krea2_block blocks[n_blocks] = {};
    for (int i = 0; i < n_blocks; i++) {
        dit_krea2_block & b = blocks[i];
        b.norm1 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden);
        b.norm2 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden);
        b.q_proj = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, n_heads * head_dim);
        b.k_proj = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, n_kv * head_dim);
        b.v_proj = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, n_kv * head_dim);
        b.out_proj = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_heads * head_dim, hidden);
        b.attn_gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, n_heads * head_dim);
        b.norm_q = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, head_dim);
        b.norm_k = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, head_dim);
        b.ffn_w1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, 2 * hidden);
        b.ffn_w3 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, 2 * hidden);
        b.ffn_w2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * hidden, hidden);
        b.scale_shift_table = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, 6);
    }
    dit_krea2_head head = {};
    head.t_mod = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, 6 * hidden);
    head.final_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden);
    head.final_table = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, 2);
    head.final_proj = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, out_dim);

    struct ggml_tensor * img = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, n_ref + n_tgt);
    struct ggml_tensor * txt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, txt_seq);
    struct ggml_tensor * t_emb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, 1);
    struct ggml_tensor * rcos = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, head_dim / 2, txt_seq + n_ref + n_tgt);
    struct ggml_tensor * rsin = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, head_dim / 2, txt_seq + n_ref + n_tgt);

    struct ggml_tensor * out = dit_build_krea2_stream(
        ctx, img, txt, t_emb, &head, blocks, n_blocks, rcos, rsin,
        n_heads, n_kv, head_dim, hidden, 1e-5f, /*use_flash_attn=*/false,
        /*attn_bias=*/nullptr, /*n_ref_tokens=*/n_ref);
    TEST_ASSERT(out != nullptr, "krea2 stream with references returned null");
    TEST_ASSERT(out->ne[0] == out_dim, "krea2 stream out_dim mismatch");
    TEST_ASSERT(out->ne[1] == n_tgt,
                "krea2 stream must return the TARGET tokens only (reference tokens leaked)");

    // n_ref_tokens == 0 must reproduce the pre-Phase-F shape exactly.
    struct ggml_tensor * img0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, n_tgt);
    struct ggml_tensor * rcos0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, head_dim / 2, txt_seq + n_tgt);
    struct ggml_tensor * rsin0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, head_dim / 2, txt_seq + n_tgt);
    struct ggml_tensor * out0 = dit_build_krea2_stream(
        ctx, img0, txt, t_emb, &head, blocks, n_blocks, rcos0, rsin0,
        n_heads, n_kv, head_dim, hidden, 1e-5f, false, nullptr, 0);
    TEST_ASSERT(out0 != nullptr && out0->ne[1] == n_tgt, "krea2 stream regressed at n_ref_tokens=0");

    // A reference count that swallows the whole stream is refused, not clamped.
    struct ggml_tensor * bad = dit_build_krea2_stream(
        ctx, img, txt, t_emb, &head, blocks, n_blocks, rcos, rsin,
        n_heads, n_kv, head_dim, hidden, 1e-5f, false, nullptr, n_ref + n_tgt);
    TEST_ASSERT(bad == nullptr, "krea2 stream accepted n_ref_tokens >= img_seq");

    ggml_free(ctx);
    TEST_PASS("test_krea2_stream_excludes_ref_tokens");
    return 0;
}

// ---------------------------------------------------------------------------
// Krea-2 IN-CONTEXT reference parity (model-gated, doubly).
//
// The Phase F claim is that llama's [text | refs | target] stream --
// clean reference latents, frame ids 1..N, centered fractional RoPE offsets,
// one shared timestep, target-only output -- reproduces the ComfyUI krea2edit
// node. The oracle is the diffusers Krea2Transformer2DModel with the SAME
// identity-edit adapter merged, so both sides carry identical weights:
//
//   1. KREA2_REF_SRC=/tmp/transformer_krea2.py \
//        python3 tests/krea2-incontext-parity-ref.py <dir>
//   2. LLAMA_KREA2_GGUF=~/models/krea2-turbo/krea2-turbo-bf16.gguf \
//      LLAMA_KREA2_LORA_GGUF=~/models/krea2-loras/krea2-identity-edit-r64.gguf \
//      LLAMA_KREA2_IC_PARITY_DIR=<dir> LLAMA_DIT_FORCE_CPU=1 \
//        build/bin/test-dit
//
// Setting the three env vars IS the request for the gate: from there on a
// missing oracle file, a refused forward or a blown tolerance FAILS. Case c0
// (no references) additionally pins the n=0 bit-identity claim: the same seed
// with references absent and with set_references(..., 0) must produce
// BYTE-identical velocities, which is what makes Phase F a pure addition.
// ---------------------------------------------------------------------------
static int test_krea2_incontext_reference_parity() {
    const char * gguf = getenv("LLAMA_KREA2_GGUF");
    const char * lora = getenv("LLAMA_KREA2_LORA_GGUF");
    const char * dir  = getenv("LLAMA_KREA2_IC_PARITY_DIR");
    if (!gguf || !gguf[0] || !lora || !lora[0] || !dir || !dir[0]) {
        printf("SKIPPED: test_krea2_incontext_reference_parity (set LLAMA_KREA2_GGUF, "
               "LLAMA_KREA2_LORA_GGUF and LLAMA_KREA2_IC_PARITY_DIR)\n");
        return 0;
    }
    const std::string d = std::string(dir) + "/";

    int lat = 0, ch = 0, txt = 0, ntaps = 0, rdim = 0;
    std::vector<std::string> cases;
    std::map<std::string, int> nrefs;
    std::map<std::string, std::vector<std::array<int, 4>>> refdims;  // W H gw gh
    {
        FILE * f = fopen((d + "meta.txt").c_str(), "r");
        TEST_ASSERT(f != nullptr, "in-context parity dir has no meta.txt "
                                  "(run tests/krea2-incontext-parity-ref.py)");
        char line[256];
        while (fgets(line, sizeof(line), f)) {
            char key[64]; int v0, v1, v2, v3;
            if (sscanf(line, "%63s %d %d %d %d", key, &v0, &v1, &v2, &v3) == 5 &&
                !strncmp(key, "ref_", 4)) {
                std::string k(key + 4);
                const size_t us = k.rfind('_');
                refdims[k.substr(0, us)].push_back({v0, v1, v2, v3});
                continue;
            }
            if (sscanf(line, "%63s %d", key, &v0) == 2) {
                if (!strcmp(key, "lat")) lat = v0;
                else if (!strcmp(key, "ch")) ch = v0;
                else if (!strcmp(key, "txt")) txt = v0;
                else if (!strcmp(key, "taps")) ntaps = v0;
                else if (!strcmp(key, "rdim")) rdim = v0;
                else if (!strncmp(key, "nrefs_", 6)) nrefs[std::string(key + 6)] = v0;
            }
            if (!strncmp(line, "cases ", 6)) {
                std::string rest(line + 6);
                size_t p0 = 0;
                while (p0 < rest.size()) {
                    size_t p1 = rest.find_first_of(" \n", p0);
                    if (p1 == std::string::npos) p1 = rest.size();
                    if (p1 > p0) cases.push_back(rest.substr(p0, p1 - p0));
                    p0 = p1 + 1;
                }
            }
        }
        fclose(f);
    }
    TEST_ASSERT(lat > 0 && ch > 0 && txt > 0 && ntaps > 0 && rdim > 0, "bad in-context meta.txt");
    TEST_ASSERT(!cases.empty(), "in-context meta.txt lists no cases");

    const char * nb_env = getenv("LLAMA_MAX_BLOCKS");
    const char * tv_env = getenv("LLAMA_KREA2_PARITY_T");
    const std::string tag = std::string("n") + (nb_env ? nb_env : "28") +
                            "_t" + (tv_env ? tv_env : "0.5");
    const float tval = (float)atof(tv_env ? tv_env : "0.5");

    std::vector<float> latent_in, taps_in;
    TEST_ASSERT(krea2_require_bin(d + "latent.bin", latent_in, (int64_t)ch * lat * lat),
                "in-context parity inputs missing (run tests/krea2-incontext-parity-ref.py)");
    TEST_ASSERT(krea2_require_bin(d + "taps.bin", taps_in, (int64_t)txt * ntaps * rdim),
                "in-context parity inputs missing (run tests/krea2-incontext-parity-ref.py)");

    printf("  Krea-2 in-context parity: gguf=%s lora=%s dir=%s tag=%s\n", gguf, lora, dir, tag.c_str());

    struct llama_dit_ctx * dit = llama_dit_load(gguf);
    TEST_ASSERT(dit != nullptr, "failed to load the Krea-2 GGUF");
    TEST_ASSERT(llama_dit_krea2_missing_tensors(dit) == 0,
                "krea2 GGUF has missing required tensors");

    // Merge the SAME adapter the oracle merged. A skipped pair would mean the
    // two sides carry different weights, so the count is asserted.
    {
        const int n_model = llama_dit_get_num_tensors(dit);
        std::vector<const char *> names((size_t)n_model);
        std::vector<struct ggml_tensor *> tensors((size_t)n_model);
        llama_dit_get_all_tensors(dit, names.data(), tensors.data());
        struct llama_lora_ctx * l = llama_lora_load(lora);
        TEST_ASSERT(l != nullptr, "failed to load the krea2 in-context LoRA GGUF");
        const int n_pairs = llama_lora_get_num_pairs(l);
        const int applied = llama_lora_apply(l, names.data(), tensors.data(), n_model, 1.0f);
        printf("  merged LoRA: pairs=%d applied=%d\n", n_pairs, applied);
        llama_lora_free(l);
        TEST_ASSERT(applied == n_pairs, "krea2 in-context LoRA merge skipped pairs");
    }

    struct ggml_init_params gp = { (size_t)1024 * 1024 * 1024, nullptr, false };
    struct ggml_context * gctx = ggml_init(gp);
    TEST_ASSERT(gctx != nullptr, "ggml_init failed");

    struct ggml_tensor * taps = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, (int64_t)ntaps * rdim, txt);
    memcpy(taps->data, taps_in.data(), taps_in.size() * sizeof(float));
    struct ggml_tensor * fused = llama_dit_krea2_fuse_text(dit, gctx, taps, nullptr);
    TEST_ASSERT(fused != nullptr && fused->ne[0] == rdim && fused->ne[1] == txt,
                "krea2 text fusion returned null or the wrong shape");

    int failed = 0;
    std::vector<float> vel_no_refs, vel_cleared;
    for (const std::string & c : cases) {
        const int n = nrefs.count(c) ? nrefs[c] : 0;
        std::vector<std::vector<float>> ref_lat((size_t)n);
        std::vector<const float *> ref_ptr((size_t)n);
        std::vector<struct llama_krea2_ref_grid> grids((size_t)n);
        bool ok = true;
        for (int i = 0; i < n; i++) {
            const auto & dims = refdims[c][(size_t)i];   // W H gw gh
            const int64_t need = (int64_t)ch * dims[0] * dims[1];
            char nm[64];
            snprintf(nm, sizeof(nm), "ref_%s_%d.bin", c.c_str(), i);
            if (!krea2_require_bin(d + nm, ref_lat[(size_t)i], need)) { ok = false; break; }
            ref_ptr[(size_t)i] = ref_lat[(size_t)i].data();
            grids[(size_t)i].gh = dims[3];
            grids[(size_t)i].gw = dims[2];
        }
        if (!ok) { failed++; continue; }

        const int rc = llama_dit_krea2_set_references(
            dit, n ? ref_ptr.data() : nullptr, n ? grids.data() : nullptr, n);
        if (rc != 0) {
            printf("  FAIL: set_references refused case %s\n", c.c_str());
            failed++;
            continue;
        }

        struct ggml_tensor * latent = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, lat, lat, ch);
        memcpy(latent->data, latent_in.data(), latent_in.size() * sizeof(float));
        struct ggml_tensor * ts = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 1);
        ggml_set_f32(ts, tval);

        struct ggml_tensor * out = llama_dit_forward(dit, gctx, latent, ts, fused, nullptr, nullptr);
        if (!out || out->ne[0] != lat || out->ne[1] != lat || out->ne[2] != ch) {
            printf("  FAIL: krea2 forward returned null or the wrong shape for case %s "
                   "(reference tokens must NOT change the output shape)\n", c.c_str());
            failed++;
            continue;
        }

        std::vector<float> sal((size_t)lat * lat * ch);
        memcpy(sal.data(), out->data, sal.size() * sizeof(float));
        krea2_write_bin(d + "sal_vel_" + c + "_" + tag + ".bin", sal.data(), (int64_t)sal.size());
        if (n == 0) vel_cleared = sal;

        std::vector<float> ref;
        if (!krea2_require_bin(d + "ref_vel_" + c + "_" + tag + ".bin", ref, (int64_t)sal.size())) {
            failed++;
            continue;
        }
        double ma, rel, cs;
        krea2_compare(("velocity[" + c + "] " + std::to_string(n) + " ref").c_str(), sal, ref, ma, rel, cs);
        if (!(rel < 5e-2 && cs > 0.999)) { printf("  FAIL: in-context velocity parity [%s]\n", c.c_str()); failed++; }
    }

    // n=0 BIT-IDENTITY: a context that never saw references, and one whose
    // references were cleared, must produce byte-identical velocities. Phase F
    // is only a pure addition if this holds.
    llama_dit_krea2_set_references(dit, nullptr, nullptr, 0);
    {
        struct ggml_tensor * latent = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, lat, lat, ch);
        memcpy(latent->data, latent_in.data(), latent_in.size() * sizeof(float));
        struct ggml_tensor * ts = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 1);
        ggml_set_f32(ts, tval);
        struct ggml_tensor * out = llama_dit_forward(dit, gctx, latent, ts, fused, nullptr, nullptr);
        if (!out) { printf("  FAIL: forward failed after clearing references\n"); failed++; }
        else {
            vel_no_refs.resize((size_t)ggml_nelements(out));
            memcpy(vel_no_refs.data(), out->data, vel_no_refs.size() * sizeof(float));
        }
    }
    if (!vel_cleared.empty() && vel_no_refs.size() == vel_cleared.size()) {
        const bool same = memcmp(vel_no_refs.data(), vel_cleared.data(),
                                 vel_cleared.size() * sizeof(float)) == 0;
        printf("  n=0 bit-identity: %s\n", same ? "IDENTICAL" : "DIFFERENT");
        if (!same) { printf("  FAIL: n=0 forward is not bit-identical to the no-reference forward\n"); failed++; }
    } else {
        printf("  FAIL: could not compare the n=0 forwards\n");
        failed++;
    }

    ggml_free(gctx);
    llama_dit_free(dit);
    TEST_ASSERT(failed == 0, "krea2 in-context reference parity failed");
    TEST_PASS("test_krea2_incontext_reference_parity");
    return 0;
}

// ---------------------------------------------------------------------------
// Krea-2 LoRA merge-on-load proof (model-gated).
//
// Converting a LoRA is only half the contract: llama_lora_apply() matches
// its merge target by EXACT tensor name and skips a non-match silently, so a
// converter that emits one wrong name still produces a LoRA that loads, logs
// success and changes nothing. This test closes that hole on the real Q8
// checkpoint:
//
//   * every pair in the GGUF finds a target -- applied == pairs, skipped 0;
//   * scale 0.0 leaves every model tensor BYTE-identical (the merge path
//     dequantizes and requantizes Q8_0 targets, so this also pins that the
//     round trip is lossless) and the forward bit-identical;
//   * scale 1.0 moves the velocity by a non-trivial relative amount, which is
//     what proves the delta actually reached the weights.
//
// Run (one line, env vars in front of the binary):
//   LLAMA_KREA2_GGUF=<krea2-turbo-q8_0.gguf>
//   LLAMA_KREA2_LORA_GGUF=<krea2-lora-retroanime.gguf>
//   LLAMA_KREA2_LORA_PAIRS=264   (264 for the official style LoRAs,
//                                      256 for the ComfyUI identity-edit ones)
//
// Setting the two GGUF env vars IS the request for the gate: from there on
// every step fails rather than skipping.
// ---------------------------------------------------------------------------
static void krea2_fill_forward_inputs(struct ggml_tensor * latent,
                                      struct ggml_tensor * txt) {
    float * d = (float *) latent->data;
    for (int64_t i = 0; i < ggml_nelements(latent); i++) {
        d[i] = 0.01f * (float)((i * 37) % 101 - 50);
    }
    d = (float *) txt->data;
    for (int64_t i = 0; i < ggml_nelements(txt); i++) {
        d[i] = 0.02f * (float)((i * 11) % 61 - 30);
    }
}

// FNV-1a over the raw bytes of every model tensor. Cheaper than keeping a copy
// of a 13 GB checkpoint, and byte-exact, which is the claim being tested.
//
// This used to need a "modulo signed zero" variant: merging a zero delta
// read each weight to F32, added +0.0, and wrote it back, and -0.0f + 0.0f
// is +0.0f under IEEE-754 -- so a zero-delta merge flipped the sign bit of
// every negative-zero weight, a numerically identical but bit-different
// tensor. llama_lora_apply() now skips the add entirely when a delta
// is exactly zero, so the checksum below can demand plain byte equality on
// every checkpoint type, floating-point included.
static void krea2_checksum_tensors(struct ggml_tensor ** tensors,
                                   int n, std::vector<uint64_t> & out) {
    out.assign((size_t)n, 0);
    std::vector<uint8_t> buf;
    for (int i = 0; i < n; i++) {
        const size_t nb = ggml_nbytes(tensors[i]);
        buf.resize(nb);
        ggml_backend_tensor_get(tensors[i], buf.data(), 0, nb);
        uint64_t h = 1469598103934665603ULL;
        for (size_t k = 0; k < nb; k++) { h ^= buf[k]; h *= 1099511628211ULL; }
        out[(size_t)i] = h;
    }
}

static int test_krea2_lora_merge() {
    const char * gguf = getenv("LLAMA_KREA2_GGUF");
    const char * lora_path = getenv("LLAMA_KREA2_LORA_GGUF");
    if (!gguf || !gguf[0] || !lora_path || !lora_path[0]) {
        printf("SKIPPED: test_krea2_lora_merge (set LLAMA_KREA2_GGUF and LLAMA_KREA2_LORA_GGUF)\n");
        return 0;
    }
    const char * pairs_env = getenv("LLAMA_KREA2_LORA_PAIRS");
    const int expect_pairs = pairs_env ? atoi(pairs_env) : 264;

    printf("  Krea-2 LoRA merge: model=%s lora=%s expect_pairs=%d\n", gguf, lora_path, expect_pairs);

    struct llama_dit_ctx * dit = llama_dit_load(gguf);
    TEST_ASSERT(dit != nullptr, "failed to load the Krea-2 GGUF");
    TEST_ASSERT(llama_dit_krea2_missing_tensors(dit) == 0,
                "krea2 GGUF has missing required tensors");

    struct llama_dit_params p = llama_dit_get_params(dit);
    TEST_ASSERT(p.type == LLAMA_DIT_KREA2, "arch did not resolve to LLAMA_DIT_KREA2");

    const int n_model = llama_dit_get_num_tensors(dit);
    TEST_ASSERT(n_model > 0, "krea2 DiT exposed no tensors to merge into");
    std::vector<const char *> names((size_t)n_model);
    std::vector<struct ggml_tensor *> tensors((size_t)n_model);
    llama_dit_get_all_tensors(dit, names.data(), tensors.data());

    // A small but real geometry: 32x32 latent -> 16x16 = 256 image tokens.
    const int64_t lat_wh  = 32;
    const int64_t txt_seq = 8;
    struct ggml_init_params gparams = {
        /* .mem_size   = */ (size_t)512 * 1024 * 1024,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ false,
    };

    // Runs one forward on freshly built inputs and returns the velocity.
    auto forward = [&](std::vector<float> & out_vel) -> bool {
        struct ggml_context * gctx = ggml_init(gparams);
        if (!gctx) return false;
        struct ggml_tensor * latent = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, lat_wh, lat_wh, p.in_channels);
        struct ggml_tensor * txt    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, p.context_dim, txt_seq);
        krea2_fill_forward_inputs(latent, txt);
        struct ggml_tensor * ts = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 1);
        ggml_set_f32(ts, 1.0f);
        struct ggml_tensor * out = llama_dit_forward(dit, gctx, latent, ts, txt, nullptr, nullptr);
        if (!out || out->ne[0] != lat_wh || out->ne[1] != lat_wh || out->ne[2] != p.out_channels) {
            ggml_free(gctx);
            return false;
        }
        out_vel.resize((size_t)ggml_nelements(out));
        memcpy(out_vel.data(), out->data, out_vel.size() * sizeof(float));
        ggml_free(gctx);
        return true;
    };

    std::vector<float> vel_base;
    TEST_ASSERT(forward(vel_base), "krea2 baseline forward failed");
    for (float v : vel_base) TEST_ASSERT(std::isfinite(v), "krea2 baseline forward produced NaN/Inf");

    std::vector<uint64_t> sums_base;
    krea2_checksum_tensors(tensors.data(), n_model, sums_base);

    struct llama_lora_ctx * lora = llama_lora_load(lora_path);
    TEST_ASSERT(lora != nullptr, "failed to load the krea2 LoRA GGUF");
    const int n_pairs = llama_lora_get_num_pairs(lora);
    printf("  LoRA pairs=%d rank=%d alpha=%.1f\n", n_pairs,
           llama_lora_get_rank(lora), llama_lora_get_alpha(lora));
    TEST_ASSERT(n_pairs == expect_pairs, "krea2 LoRA GGUF has the wrong number of weight pairs");

    // --- scale 0.0: everything applies, nothing changes ---------------------
    {
        const int applied = llama_lora_apply(lora, names.data(), tensors.data(), n_model, 0.0f);
        printf("  applied %d / skipped %d (scale 0.0)\n", applied, n_pairs - applied);
        if (applied != n_pairs) { llama_lora_free(lora); llama_dit_free(dit); }
        TEST_ASSERT(applied == n_pairs,
                    "krea2 LoRA has pairs that match no model tensor (converter emitted a wrong name)");

        std::vector<uint64_t> sums_zero;
        krea2_checksum_tensors(tensors.data(), n_model, sums_zero);
        int changed = 0;
        for (int i = 0; i < n_model; i++) {
            if (sums_zero[(size_t)i] != sums_base[(size_t)i]) {
                if (changed < 4) printf("  scale 0.0 changed tensor: %s\n", names[(size_t)i]);
                changed++;
            }
        }
        TEST_ASSERT(changed == 0, "scale 0.0 must leave every model tensor byte-identical");

        std::vector<float> vel_zero;
        TEST_ASSERT(forward(vel_zero), "krea2 forward failed after a scale-0.0 merge");
        TEST_ASSERT(vel_zero.size() == vel_base.size(), "velocity size changed after a scale-0.0 merge");
        TEST_ASSERT(memcmp(vel_zero.data(), vel_base.data(), vel_base.size() * sizeof(float)) == 0,
                    "scale 0.0 must leave the forward bit-identical");
        printf("  scale 0.0: %d model tensors byte-identical, forward bit-identical\n", n_model);
    }

    // --- scale 1.0: the delta reaches the weights ---------------------------
    {
        const int applied = llama_lora_apply(lora, names.data(), tensors.data(), n_model, 1.0f);
        printf("  applied %d / skipped %d (scale 1.0)\n", applied, n_pairs - applied);
        TEST_ASSERT(applied == n_pairs, "krea2 LoRA merge at scale 1.0 skipped pairs");

        std::vector<float> vel_lora;
        TEST_ASSERT(forward(vel_lora), "krea2 forward failed after a scale-1.0 merge");
        double dn = 0.0, nb = 0.0;
        for (size_t i = 0; i < vel_lora.size(); i++) {
            TEST_ASSERT(std::isfinite(vel_lora[i]), "krea2 forward produced NaN/Inf after the LoRA merge");
            const double d = (double)vel_lora[i] - (double)vel_base[i];
            dn += d * d;
            nb += (double)vel_base[i] * vel_base[i];
        }
        const double rel = (nb > 0.0) ? sqrt(dn / nb) : 0.0;
        printf("  scale 1.0: velocity rel change = %.6g\n", rel);
        // Well above the Q8 requantization floor the scale-0.0 leg just pinned
        // at exactly zero, and far below "the model was destroyed".
        TEST_ASSERT(rel > 1e-3, "scale 1.0 barely moved the velocity -- did the merge reach the weights?");
        TEST_ASSERT(rel < 2.0, "scale 1.0 blew up the velocity -- transpose or scaling error?");
    }

    llama_lora_free(lora);
    llama_dit_free(dit);
    TEST_PASS("test_krea2_lora_merge");
    return 0;
}

// ---------------------------------------------------------------------------
// Trainable Krea-2 LoRA pairs: step-zero identity + the save round trip.
//
// llama_dit_krea2_lora_create() attaches F32 A/B pairs to every Krea-2
// LoRA target and routes the matching matmuls through dit_mm(). With B == 0
// the injected term is identically zero, so the whole point of this test is
// that installing the pairs changes NOTHING observable:
//
//   * "official" (v1 training scope: the 28 single-stream blocks + first +
//     last.linear) resolves to exactly 226 targets on the real Q8 checkpoint,
//     and "full" (+ txtfusion / tmlp / tproj / txtmlp / projector) to 264 --
//     264 being the pair count of the shipped Krea style adapters, which is
//     what pins the enumeration against the converter's target set;
//   * the forward is BIT-identical with the pairs installed, and again after
//     freeing them;
//   * every pair the save writes finds a merge target in the same checkpoint
//     (applied == pairs, skipped 0) and merging it at scale 0.0 leaves every
//     model tensor byte-identical -- i.e. the GGUF this produces is the same
//     artefact scripts/convert-lora.py produces, not a look-alike.
//
// Model-gated: skipped unless LLAMA_KREA2_GGUF is set.
//   LLAMA_DIT_FORCE_CPU=1 LLAMA_KREA2_GGUF=<krea2-turbo-q8_0.gguf> \
//     ./build/bin/test-dit
// ---------------------------------------------------------------------------
static int test_krea2_lora_train_params_step_zero_identity() {
    const char * gguf = getenv("LLAMA_KREA2_GGUF");
    if (!gguf || !gguf[0]) {
        printf("SKIPPED: test_krea2_lora_train_params_step_zero_identity (set LLAMA_KREA2_GGUF)\n");
        return 0;
    }
    printf("  Krea-2 trainable LoRA: model=%s\n", gguf);

    struct llama_dit_ctx * dit = llama_dit_load(gguf);
    TEST_ASSERT(dit != nullptr, "failed to load the Krea-2 GGUF");
    TEST_ASSERT(llama_dit_krea2_missing_tensors(dit) == 0,
                "krea2 GGUF has missing required tensors");

    struct llama_dit_params p = llama_dit_get_params(dit);
    TEST_ASSERT(p.type == LLAMA_DIT_KREA2, "arch did not resolve to LLAMA_DIT_KREA2");

    const int n_model = llama_dit_get_num_tensors(dit);
    std::vector<const char *> names((size_t)n_model);
    std::vector<struct ggml_tensor *> tensors((size_t)n_model);
    llama_dit_get_all_tensors(dit, names.data(), tensors.data());

    const int64_t lat_wh  = 32;
    const int64_t txt_seq = 8;
    struct ggml_init_params gparams = {
        /* .mem_size   = */ (size_t)512 * 1024 * 1024,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ false,
    };
    auto forward = [&](std::vector<float> & out_vel) -> bool {
        struct ggml_context * gctx = ggml_init(gparams);
        if (!gctx) return false;
        struct ggml_tensor * latent = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, lat_wh, lat_wh, p.in_channels);
        struct ggml_tensor * txt    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, p.context_dim, txt_seq);
        krea2_fill_forward_inputs(latent, txt);
        struct ggml_tensor * ts = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 1);
        ggml_set_f32(ts, 1.0f);
        struct ggml_tensor * out = llama_dit_forward(dit, gctx, latent, ts, txt, nullptr, nullptr);
        if (!out) { ggml_free(gctx); return false; }
        out_vel.resize((size_t)ggml_nelements(out));
        memcpy(out_vel.data(), out->data, out_vel.size() * sizeof(float));
        ggml_free(gctx);
        return true;
    };

    std::vector<float> vel_base;
    TEST_ASSERT(forward(vel_base), "krea2 baseline forward failed");
    for (float v : vel_base) TEST_ASSERT(std::isfinite(v), "krea2 baseline forward produced NaN/Inf");

    std::vector<uint64_t> sums_base;
    krea2_checksum_tensors(tensors.data(), n_model, sums_base);

    // --- create: the v1 training scope ------------------------------------
    const int rank = 8;
    const int n = llama_dit_krea2_lora_create(dit, rank, 8.0f, "official", 42);
    printf("  scope=official pairs=%d\n", n);
    TEST_ASSERT(n == 226,
                "official scope must resolve to 226 targets (28 blocks x 8 + first + last.linear)");

    // --- step zero is a no-op ---------------------------------------------
    std::vector<float> vel_lora;
    TEST_ASSERT(forward(vel_lora), "krea2 forward failed with LoRA pairs installed");
    TEST_ASSERT(vel_lora.size() == vel_base.size(), "velocity size changed with LoRA pairs installed");
    TEST_ASSERT(memcmp(vel_lora.data(), vel_base.data(), vel_base.size() * sizeof(float)) == 0,
                "B == 0 must leave the forward bit-identical");

    std::vector<uint64_t> sums_lora;
    krea2_checksum_tensors(tensors.data(), n_model, sums_lora);
    for (int i = 0; i < n_model; i++) {
        TEST_ASSERT(sums_lora[(size_t)i] == sums_base[(size_t)i],
                    "creating LoRA pairs must not touch a base weight");
    }
    printf("  step zero: forward bit-identical, %d base tensors byte-identical\n", n_model);

    // --- params: A then B per target, F32, [in, rank] / [rank, out] --------
    std::vector<struct ggml_tensor *> ps(600, nullptr);
    const int np = llama_dit_krea2_lora_params(dit, ps.data(), (int)ps.size());
    TEST_ASSERT(np == 2 * n, "params must expose A and B for every pair");
    for (int i = 0; i < np; i += 2) {
        struct ggml_tensor * a = ps[(size_t)i];
        struct ggml_tensor * b = ps[(size_t)i + 1];
        TEST_ASSERT(a && b, "null LoRA parameter tensor");
        TEST_ASSERT(a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32, "LoRA parameters must be F32");
        TEST_ASSERT(a->ne[1] == rank, "A must be [in, rank]");
        TEST_ASSERT(b->ne[0] == rank, "B must be [rank, out]");
    }
    // B is exactly zero at creation; A must not be (a zero A would make the
    // whole adapter permanently dead, and B == 0 alone already kills the term).
    {
        std::vector<float> buf;
        double amax = 0.0, bmax = 0.0;
        for (int i = 0; i < np; i++) {
            buf.resize((size_t)ggml_nelements(ps[(size_t)i]));
            ggml_backend_tensor_get(ps[(size_t)i], buf.data(), 0, buf.size() * sizeof(float));
            for (float v : buf) {
                TEST_ASSERT(std::isfinite(v), "LoRA parameter init produced NaN/Inf");
                if (i % 2 == 0) amax = std::max(amax, (double)fabsf(v));
                else            bmax = std::max(bmax, (double)fabsf(v));
            }
        }
        printf("  init: |A|max=%.6g |B|max=%.6g\n", amax, bmax);
        TEST_ASSERT(bmax == 0.0, "B must be exactly zero at creation");
        TEST_ASSERT(amax > 0.0, "A must be randomly initialised, not zero");
    }

    // --- save + merge round trip ------------------------------------------
    const char * out_path = "/tmp/k2lora-zero.gguf";
    TEST_ASSERT(llama_dit_krea2_lora_save(dit, out_path, "zero", nullptr),
                "llama_dit_krea2_lora_save failed");

    llama_dit_krea2_lora_free(dit);
    std::vector<float> vel_freed;
    TEST_ASSERT(forward(vel_freed), "krea2 forward failed after freeing the LoRA pairs");
    TEST_ASSERT(memcmp(vel_freed.data(), vel_base.data(), vel_base.size() * sizeof(float)) == 0,
                "freeing the LoRA pairs must restore the bit-identical forward");

    {
        struct llama_lora_ctx * lora = llama_lora_load(out_path);
        TEST_ASSERT(lora != nullptr, "failed to load the LoRA GGUF we just wrote");
        const int n_pairs = llama_lora_get_num_pairs(lora);
        printf("  round trip: pairs=%d rank=%d alpha=%.1f\n", n_pairs,
               llama_lora_get_rank(lora), llama_lora_get_alpha(lora));
        TEST_ASSERT(n_pairs == n, "the saved GGUF has the wrong number of pairs");
        TEST_ASSERT(llama_lora_get_rank(lora) == rank, "lora.rank KV round trip failed");

        const int applied = llama_lora_apply(lora, names.data(), tensors.data(), n_model, 0.0f);
        printf("  applied %d / skipped %d (scale 0.0)\n", applied, n_pairs - applied);
        TEST_ASSERT(applied == n_pairs,
                    "a saved pair matched no model tensor -- the emitted names are wrong");

        std::vector<uint64_t> sums_zero;
        krea2_checksum_tensors(tensors.data(), n_model, sums_zero);
        int changed = 0;
        for (int i = 0; i < n_model; i++) {
            if (sums_zero[(size_t)i] != sums_base[(size_t)i]) {
                if (changed < 4) printf("  scale 0.0 changed tensor: %s\n", names[(size_t)i]);
                changed++;
            }
        }
        // llama_lora_apply() now skips the add entirely when a delta is
        // exactly zero, so a zero-delta merge leaves every tensor byte-exact
        // -- including the sign of zero, which an unconditional `w + 0.0f`
        // used to flip from -0.0 to +0.0 under IEEE-754. No more leniency.
        TEST_ASSERT(changed == 0, "scale 0.0 must leave every model tensor byte-identical");
        printf("  scale 0.0: %d model tensors byte-identical\n", n_model);
        llama_lora_free(lora);
    }
    remove(out_path);

    // The opt-in scope must create exactly the intended A/B tensors on a real
    // checkpoint, in the same ascending-name order as every other scope.
    {
        const int na = llama_dit_krea2_lora_create(dit, rank, 8.0f, "attention", 42);
        TEST_ASSERT(na == 140, "attention scope is 28 blocks x five projections");
        std::vector<std::string> expected;
        for (int block = 0; block < 28; ++block) {
            for (const char * module : {"wq", "wk", "wv", "wo", "gate"}) {
                expected.push_back("blocks." + std::to_string(block) + ".attn." + module + ".weight");
            }
        }
        std::sort(expected.begin(), expected.end());
        TEST_ASSERT(llama_dit_krea2_lora_params(dit, ps.data(), (int)ps.size()) == 280,
                    "attention returns exactly 140 A/B pairs");
        for (int i = 0; i < na; ++i) {
            TEST_ASSERT(expected[i] + ".lora_a" == ggml_get_name(ps[2*i]), "exact attention A target");
            TEST_ASSERT(expected[i] + ".lora_b" == ggml_get_name(ps[2*i+1]), "exact attention B target");
        }
        llama_dit_krea2_lora_free(dit);
    }

    // --- the follow-up scope enumerates the full official target set -------
    {
        const int nf = llama_dit_krea2_lora_create(dit, rank, 8.0f, "full", 42);
        printf("  scope=full pairs=%d\n", nf);
        TEST_ASSERT(nf == 264,
                    "full scope must resolve to 264 targets (the shipped Krea adapters' pair count)");
        llama_dit_krea2_lora_free(dit);
    }

    llama_dit_free(dit);
    TEST_PASS("test_krea2_lora_train_params_step_zero_identity");
    return 0;
}

// ---------------------------------------------------------------------------
// Lumina-Image 2.0 DiT tensor-level parity harness (model-gated, doubly).
//
// Compares the llama Lumina2 forward against the diffusers
// `Lumina2Transformer2DModel` reference on identical synthetic inputs. Same
// shape as test_krea2_reference_parity (and it reuses that test's krea2_*
// file/compare helpers, which are architecture-agnostic).
//
//   1. tests/lumina2-parity-gen.py <dir>   -> latent.bin / text.bin / meta.txt
//   2. tests/lumina2-parity-ref.py <dir>   -> ref_*.bin (needs the fp32 diffusers
//                                             checkpoint + torch)
//   3. LLAMA_LUMINA2_GGUF=... LLAMA_LUMINA2_PARITY_DIR=<dir>
//        LLAMA_LUMINA2_DUMP=<dir> LLAMA_DIT_FORCE_CPU=1 build/bin/test-dit
//
// LLAMA_MAX_BLOCKS truncates the main joint stack on both sides (NBLOCKS=
// on the reference), which is what makes the divergence bisectable per block.
// LLAMA_LUMINA2_DUMP additionally writes the per-stage taps
// (sal_l2dbg_*.bin); when they are present they are reported alongside the
// gated velocity comparison so a failure localises to a stage.
//
// The gate is the velocity: rel < 5e-2 && cos > 0.999 -- loose enough for F16
// weights, tight enough to reject any structural (wiring/ordering) defect,
// which is what this harness exists for.
//
// Setting both env vars IS the request for the gate, so from that point on a
// missing/short input or oracle file FAILS -- it never degrades to a pass. Only
// the absence of the env vars skips.
//
// TIMESTEP/SIGN CONVENTION: TVAL is the value handed to llama_dit_forward.
// llama's Lumina2 path embeds t*1000 and negates the velocity in-graph, so
// tests/lumina2-parity-ref.py feeds the reference TVAL*1000 and negates its
// output. See that script's docstring -- the sampler-level `1 - sigma` question
// is deliberately outside this graph-level harness.
// That script's SAL_T_SCALE mirrors llama-dit.cpp:7765+7772 (LUMINA2 in the
// is_flow_match_sigma list -> t_scale=1000) and the Z-Image-only `1 - sigma`
// inversion at :9915; the ledgered sampler follow-up must change SAL_T_SCALE in
// the same commit or this test goes red for a non-graph reason.
// ---------------------------------------------------------------------------

// Reads a sal_l2dbg_*.bin tap (4x int64 shape header, then F32 data).
static bool lumina2_read_tap(const std::string & path, std::vector<float> & out) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) return false;
    int64_t ne[4] = {0, 0, 0, 0};
    if (fread(ne, sizeof(int64_t), 4, f) != 4) { fclose(f); return false; }
    int64_t n = ne[0] * ne[1] * ne[2] * ne[3];
    if (n <= 0) { fclose(f); return false; }
    out.resize((size_t)n);
    size_t got = fread(out.data(), sizeof(float), (size_t)n, f);
    fclose(f);
    return (int64_t)got == n;
}

static int test_lumina2_reference_parity() {
    const char * gguf = getenv("LLAMA_LUMINA2_GGUF");
    const char * dir  = getenv("LLAMA_LUMINA2_PARITY_DIR");
    if (!gguf || !gguf[0] || !dir || !dir[0]) {
        printf("SKIPPED: test_lumina2_reference_parity (set LLAMA_LUMINA2_GGUF and LLAMA_LUMINA2_PARITY_DIR)\n");
        return 0;
    }
    std::string d = std::string(dir) + "/";

    int lat = 0, ch = 0, txt = 0, capdim = 0;
    {
        FILE * f = fopen((d + "meta.txt").c_str(), "r");
        TEST_ASSERT(f != nullptr, "lumina2 parity dir has no meta.txt (run tests/lumina2-parity-gen.py)");
        char key[64]; int val;
        while (fscanf(f, "%63s %d", key, &val) == 2) {
            if (!strcmp(key, "lat")) lat = val;
            else if (!strcmp(key, "ch")) ch = val;
            else if (!strcmp(key, "txt")) txt = val;
            else if (!strcmp(key, "capdim")) capdim = val;
        }
        fclose(f);
    }
    TEST_ASSERT(lat > 0 && ch > 0 && txt > 0 && capdim > 0, "bad lumina2 parity meta.txt");

    // The reference tag encodes the block truncation and the timestep so the
    // two sides cannot silently compare different configurations.
    const char * nb_env = getenv("LLAMA_MAX_BLOCKS");
    const char * tv_env = getenv("LLAMA_LUMINA2_PARITY_T");
    std::string nb  = nb_env ? nb_env : "26";
    std::string tv  = tv_env ? tv_env : "0.5";
    std::string tag = "n" + nb + "_t" + tv;
    float tval = (float)atof(tv.c_str());

    std::vector<float> latent_in, text_in;
    TEST_ASSERT(krea2_require_bin(d + "latent.bin", latent_in, (int64_t)ch * lat * lat),
                "lumina2 parity inputs missing (run tests/lumina2-parity-gen.py)");
    TEST_ASSERT(krea2_require_bin(d + "text.bin", text_in, (int64_t)txt * capdim),
                "lumina2 parity inputs missing (run tests/lumina2-parity-gen.py)");

    printf("  Lumina2 parity: gguf=%s dir=%s tag=%s\n", gguf, dir, tag.c_str());
    struct llama_dit_ctx * dit = llama_dit_load(gguf);
    TEST_ASSERT(dit != nullptr, "failed to load Lumina2 GGUF");
    {
        struct llama_dit_params lp = llama_dit_get_params(dit);
        TEST_ASSERT(lp.type == LLAMA_DIT_LUMINA2, "GGUF did not load as Lumina2");
    }

    struct ggml_init_params gp = { (size_t)256 * 1024 * 1024, nullptr, false };
    struct ggml_context * gctx = ggml_init(gp);
    TEST_ASSERT(gctx != nullptr, "ggml_init failed");

    struct ggml_tensor * latent = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, lat, lat, ch);
    memcpy(latent->data, latent_in.data(), latent_in.size() * sizeof(float));
    struct ggml_tensor * te = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, capdim, txt);
    memcpy(te->data, text_in.data(), text_in.size() * sizeof(float));
    struct ggml_tensor * ts = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 1);
    ggml_set_f32(ts, tval);

    struct ggml_tensor * out = llama_dit_forward(dit, gctx, latent, ts, te, nullptr, nullptr);
    TEST_ASSERT(out != nullptr, "lumina2 forward returned null");
    TEST_ASSERT(out->ne[0] == lat && out->ne[1] == lat && out->ne[2] == ch,
                "lumina2 velocity shape mismatch");

    int failures = 0;

    // Per-stage taps (only written when LLAMA_LUMINA2_DUMP is set):
    // diagnostic, not gated -- they exist to localise a velocity failure.
    {
        const char * stages[] = { "t_emb", "cap_embed", "x_embed", "ctx_refined",
                                  "noise_refined", "block0", "joint_out" };
        for (const char * st : stages) {
            std::vector<float> sal;
            if (!lumina2_read_tap(d + "sal_l2dbg_" + st + ".bin", sal)) continue;
            std::vector<float> ref;
            if (!krea2_read_bin(d + "ref_" + std::string(st) + "_" + tag + ".bin", ref,
                                (int64_t)sal.size())) continue;
            double ma, rel, cs;
            krea2_compare(st, sal, ref, ma, rel, cs);
        }
    }

    {
        std::vector<float> sal((size_t)lat * lat * ch);
        memcpy(sal.data(), out->data, sal.size() * sizeof(float));
        krea2_write_bin(d + "sal_vel_" + tag + ".bin", sal.data(), (int64_t)sal.size());
        std::vector<float> ref;
        if (!krea2_require_bin(d + "ref_vel_" + tag + ".bin", ref, (int64_t)sal.size())) {
            failures++;
        } else {
            double ma, rel, cs;
            krea2_compare("velocity", sal, ref, ma, rel, cs);
            if (!(rel < 5e-2 && cs > 0.999)) { printf("  FAIL: velocity parity\n"); failures++; }
        }
    }

    ggml_free(gctx);
    llama_dit_free(dit);
    TEST_ASSERT(failures == 0, "lumina2 reference parity failed");
    TEST_PASS("test_lumina2_reference_parity");
    return 0;
}

static int test_lora_fused_batch_fallback() {
    ggml_init_params ip = { 4 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    TEST_ASSERT(ctx != nullptr, "test context allocation");
    // Refiner-shaped 3-D input, then a 4-D input with broadcast base weights,
    // and finally an ordinary matrix which must keep the fused fast path.
    for (int mode = 0; mode < 3; ++mode) {
        const int nx2 = mode == 0 ? 3 : mode == 1 ? 4 : 1;
        const int nx3 = mode == 1 ? 2 : 1;
        const int nw2 = mode == 1 ? 2 : 1;
        ggml_tensor * w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 3, nw2);
        ggml_tensor * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 4, 2, nx2, nx3);
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 2);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 3);
        ggml_set_f32(a, 0.25f);
        ggml_set_f32(b, 0.5f);
        for (int i = 0; i < 12 * nw2; ++i) ((float *)w->data)[i] = 1.0f + i / 12;
        for (int i = 0; i < 8 * nx2 * nx3; ++i) ((float *)x->data)[i] = 0.125f * (i + 1);
        ggml_tensor * out = dit_mm_lora(ctx, w, x, a, b, 0.5f, true);
        TEST_ASSERT(out->ne[0] == 3 && out->ne[1] == 2 &&
                    out->ne[2] == nx2 && out->ne[3] == nx3, "LoRA preserves every input batch axis");
        TEST_ASSERT((out->op == GGML_OP_MUL_MAT_LORA) == (mode == 2),
                    "fused path is retained only for unbatched matrices");
        ggml_cgraph * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        TEST_ASSERT(ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS,
                    "CPU LoRA forward succeeds");
        for (int i3 = 0; i3 < nx3; ++i3) {
            for (int i2 = 0; i2 < nx2; ++i2) {
                for (int row = 0; row < 2; ++row) {
                    float sum = 0.0f;
                    for (int k = 0; k < 4; ++k) {
                        sum += ((float *)x->data)[k + 4 * (row + 2 * (i2 + nx2 * i3))];
                    }
                    const float expected = (1.125f + i2 / (nx2 / nw2)) * sum;
                    for (int col = 0; col < 3; ++col) {
                        const float actual = ((float *)out->data)[col + 3 * (row + 2 * (i2 + nx2 * i3))];
                        TEST_ASSERT(fabsf(actual - expected) < 1e-5f,
                                    "every batch matches the independent scalar LoRA calculation");
                    }
                }
            }
        }
    }
    ggml_free(ctx);
    TEST_PASS("test_lora_fused_batch_fallback");
    return 0;
}

int main() {
    printf("===== llama-dit tests =====\n\n");

    int failed = 0;

    failed += test_default_params();
    failed += test_type_names();
    failed += test_create_free();
    failed += test_patch_calculation();
    failed += test_flux_params();
    failed += test_sd3_params();
    failed += test_null_handling();
    failed += test_all_dit_types();
    failed += test_forward_api();
    failed += test_timestep_embedding();
    failed += test_latent_size();
    failed += test_head_dim();
    failed += test_rope_config();
    failed += test_qk_norm_config();
    failed += test_patchify_unpatchify();
    failed += test_rope_2d();
    failed += test_adaln_modulation();
    failed += test_wan_params();
    failed += test_set_num_frames();
    failed += test_arch_disables_flash_attn();
    failed += test_resolve_flash_attn();
    failed += test_krea2_block_shape();
    failed += test_krea2_flash_attn_reaches_graph();
    failed += test_krea2_pad_mask_equivalence();
    failed += test_krea2_refiner_shape();
    failed += test_krea2_build_graph_shape();
    failed += test_krea2_forward_finite();
    failed += test_krea2_cfg_keeps_the_graph_cached();
    failed += test_krea2_ref_positions();
    failed += test_krea2_stream_excludes_ref_tokens();
    failed += test_krea2_reference_parity();
    failed += test_krea2_incontext_reference_parity();
    failed += test_lora_fused_batch_fallback();
    failed += test_krea2_lora_merge();
    failed += test_krea2_lora_train_params_step_zero_identity();
    failed += test_lumina2_reference_parity();

    // Wan GGUF loading test (only if model file exists)
    {
        const char * wan_path = getenv("LLAMA_WAN_GGUF");
        if (!wan_path) {
            wan_path = "/path/to/models/wan/wan2.1_t2v_1.3B_f16.gguf";
        }
        FILE * f = fopen(wan_path, "r");
        if (f) {
            fclose(f);
            printf("  Loading Wan GGUF: %s\n", wan_path);
            struct llama_dit_ctx * wan_ctx = llama_dit_load(wan_path);
            if (wan_ctx) {
                struct llama_dit_params wp = llama_dit_get_params(wan_ctx);
                printf("  Wan loaded: type=%s, hidden=%d, heads=%d, blocks=%d\n",
                       llama_dit_type_name(wp.type), wp.hidden_size, wp.num_heads, wp.num_mmdit_blocks);
                if (wp.type != LLAMA_DIT_WAN) {
                    fprintf(stderr, "FAILED: Expected WAN type, got %s\n", llama_dit_type_name(wp.type));
                    failed++;
                } else if (wp.hidden_size != 1536 || wp.num_heads != 12 || wp.num_mmdit_blocks != 30) {
                    fprintf(stderr, "FAILED: Wrong Wan params: hidden=%d heads=%d blocks=%d\n",
                            wp.hidden_size, wp.num_heads, wp.num_mmdit_blocks);
                    failed++;
                } else {
                    TEST_PASS("test_wan_gguf_load");
                }
                // Forward pass smoke test: run a single denoising step
                printf("  Running Wan forward pass smoke test...\n");
                {
                    // Create a small latent: 8x8 spatial, 16 channels, batch=1
                    // This gives 4x4 = 16 patches with patch_size=2
                    struct ggml_init_params init_params = {
                        /*.mem_size   = */ 16 * 1024 * 1024,
                        /*.mem_buffer = */ nullptr,
                        /*.no_alloc   = */ false,
                    };
                    struct ggml_context * test_ctx = ggml_init(init_params);

                    struct ggml_tensor * lat = ggml_new_tensor_3d(test_ctx, GGML_TYPE_F32, 8, 8, 16);
                    struct ggml_tensor * ts = ggml_new_tensor_1d(test_ctx, GGML_TYPE_F32, 1);
                    struct ggml_tensor * te = ggml_new_tensor_2d(test_ctx, GGML_TYPE_F32, 4096, 8);

                    // Fill with small random values
                    float * lat_data = (float *)lat->data;
                    for (int i = 0; i < (int)ggml_nelements(lat); i++) {
                        lat_data[i] = ((float)(i % 100) - 50.0f) * 0.01f;
                    }
                    float * ts_data = (float *)ts->data;
                    ts_data[0] = 500.0f;  // Mid-range timestep
                    float * te_data = (float *)te->data;
                    for (int i = 0; i < (int)ggml_nelements(te); i++) {
                        te_data[i] = ((float)(i % 200) - 100.0f) * 0.001f;
                    }

                    llama_dit_set_num_frames(wan_ctx, 1);  // Image mode for simplicity
                    struct ggml_tensor * out = llama_dit_forward(wan_ctx, test_ctx, lat, ts, te, nullptr, nullptr);
                    if (out) {
                        printf("  Wan forward output shape: [%lld, %lld, %lld, %lld]\n",
                               (long long)out->ne[0], (long long)out->ne[1],
                               (long long)out->ne[2], (long long)out->ne[3]);
                        // Output is unpatchified: [W=8, H=8, C=16, B=1] for 8x8 latent
                        if (out->ne[0] == 8 && out->ne[1] == 8 && out->ne[2] == 16) {
                            // Read back a few values to verify not all zeros/NaN
                            const float * out_data = (const float *)out->data;
                            int64_t n_elem = ggml_nelements(out);
                            bool has_nonzero = false;
                            bool has_nan = false;
                            for (int64_t i = 0; i < n_elem; i++) {
                                if (out_data[i] != 0.0f) has_nonzero = true;
                                if (std::isnan(out_data[i])) has_nan = true;
                            }
                            if (!has_nonzero) {
                                fprintf(stderr, "FAILED: Wan forward output is all zeros\n");
                                failed++;
                            } else if (has_nan) {
                                fprintf(stderr, "FAILED: Wan forward output contains NaN\n");
                                failed++;
                            } else {
                                printf("  Output values: first=%.6f, last=%.6f\n",
                                       out_data[0], out_data[n_elem-1]);
                                TEST_PASS("test_wan_forward_pass");
                            }
                        } else {
                            fprintf(stderr, "FAILED: Wrong output shape [%lld, %lld, %lld], expected [8, 8, 16]\n",
                                    (long long)out->ne[0], (long long)out->ne[1], (long long)out->ne[2]);
                            failed++;
                        }
                    } else {
                        fprintf(stderr, "FAILED: Wan forward pass returned null\n");
                        failed++;
                    }
                    ggml_free(test_ctx);
                }

                llama_dit_free(wan_ctx);
            } else {
                fprintf(stderr, "FAILED: Failed to load Wan GGUF from %s\n", wan_path);
                failed++;
            }
        } else {
            printf("  SKIP: Wan GGUF not found at %s\n", wan_path);
        }
    }

    failed += test_graph_building_flux();
    failed += test_graph_building_sd3();

    printf("\n===== Results =====\n");
    if (failed == 0) {
        printf("All tests passed!\n");
        return 0;
    }
    printf("%d test(s) failed\n", failed);
    return 1;
}
