// Test program for Wan 2.1/2.2 video diffusion model support
// Tests the Wan video model types, parameters, and null safety

#include "llama-video-diffusion.h"
#include "llama-scheduler.h"

#include <cstdio>
#include <cstring>

static int tests_passed = 0;
static int tests_failed = 0;

#define ASSERT_EQ(a, b) do { \
    if ((a) != (b)) { \
        printf("FAILED: %s:%d: %s != %s (%d != %d)\n", __FILE__, __LINE__, #a, #b, (int)(a), (int)(b)); \
        tests_failed++; \
        return; \
    } \
} while(0)

#define ASSERT_STR_EQ(a, b) do { \
    if (strcmp((a), (b)) != 0) { \
        printf("FAILED: %s:%d: '%s' != '%s'\n", __FILE__, __LINE__, (a), (b)); \
        tests_failed++; \
        return; \
    } \
} while(0)

#define ASSERT_TRUE(cond) do { \
    if (!(cond)) { \
        printf("FAILED: %s:%d: %s is false\n", __FILE__, __LINE__, #cond); \
        tests_failed++; \
        return; \
    } \
} while(0)

// Test that Wan enum values exist and have expected values
static void test_wan_type_values() {
    // Verify enum values exist and are distinct
    ASSERT_EQ(LLAMA_VIDEO_WAN21, 5);
    ASSERT_EQ(LLAMA_VIDEO_WAN22, 6);
    ASSERT_EQ(LLAMA_VIDEO_UNKNOWN, 7);

    // Ensure they are different from other types
    ASSERT_TRUE(LLAMA_VIDEO_WAN21 != LLAMA_VIDEO_COGVIDEO);
    ASSERT_TRUE(LLAMA_VIDEO_WAN22 != LLAMA_VIDEO_WAN21);

    printf("PASSED: test_wan_type_values\n");
    tests_passed++;
}

// Test Wan type name strings
static void test_wan_type_names() {
    const char * name21 = llama_video_type_name(LLAMA_VIDEO_WAN21);
    const char * name22 = llama_video_type_name(LLAMA_VIDEO_WAN22);

    ASSERT_STR_EQ(name21, "Wan 2.1");
    ASSERT_STR_EQ(name22, "Wan 2.2");

    printf("PASSED: test_wan_type_names\n");
    tests_passed++;
}

// Test that null pointers are handled safely
static void test_wan_null_safety() {
    // Free with nullptr should not crash
    llama_video_diffusion_free(nullptr);

    // Get model type with null context should return UNKNOWN
    // Note: llama_video_diffusion_get_model_type doesn't exist in the API
    // Instead we test get_params with null
    struct llama_video_params params = llama_video_diffusion_get_params(nullptr);
    ASSERT_TRUE(params.default_steps > 0);

    // is_ready should return false for null
    ASSERT_TRUE(!llama_video_diffusion_is_ready(nullptr));

    printf("PASSED: test_wan_null_safety\n");
    tests_passed++;
}

// Test Wan 2.1 default parameters
static void test_wan21_default_params() {
    struct llama_video_params params =
        llama_video_diffusion_default_params(LLAMA_VIDEO_WAN21);

    ASSERT_EQ(params.type, LLAMA_VIDEO_WAN21);
    // 17, not 16: wan's VAE has temporal compression 4 and decodes 1 + 4*(F-1)
    // frames from F latent frames, so 16 is not producible. 17 = 1 + 4*4 is the
    // nearest on-grid count at or above the old default.
    ASSERT_EQ(params.num_frames, 17);
    ASSERT_TRUE((params.num_frames - 1) % 4 == 0);
    ASSERT_EQ(params.fps, 8);
    ASSERT_EQ(params.width, 832);
    ASSERT_EQ(params.height, 480);
    ASSERT_TRUE(params.default_steps > 0);
    ASSERT_TRUE(params.default_cfg_scale > 0);

    printf("  Wan 2.1: %dx%d, %d frames @ %d fps, %d steps\n",
           params.width, params.height, params.num_frames, params.fps, params.default_steps);

    printf("PASSED: test_wan21_default_params\n");
    tests_passed++;
}

// Test Wan 2.2 default parameters
static void test_wan22_default_params() {
    struct llama_video_params params =
        llama_video_diffusion_default_params(LLAMA_VIDEO_WAN22);

    ASSERT_EQ(params.type, LLAMA_VIDEO_WAN22);
    // 25 = 1 + 4*6, for the same reason as Wan 2.1 above.
    ASSERT_EQ(params.num_frames, 25);
    ASSERT_TRUE((params.num_frames - 1) % 4 == 0);
    ASSERT_EQ(params.fps, 12);
    ASSERT_EQ(params.width, 1280);
    ASSERT_EQ(params.height, 720);
    ASSERT_TRUE(params.default_steps > 0);
    ASSERT_TRUE(params.default_cfg_scale > 0);

    printf("  Wan 2.2: %dx%d, %d frames @ %d fps, %d steps\n",
           params.width, params.height, params.num_frames, params.fps, params.default_steps);

    printf("PASSED: test_wan22_default_params\n");
    tests_passed++;
}

// Test Wan recommended sizes
static void test_wan_recommended_sizes() {
    int width, height;

    llama_video_diffusion_get_recommended_size(LLAMA_VIDEO_WAN21, &width, &height);
    ASSERT_EQ(width, 832);
    ASSERT_EQ(height, 480);

    llama_video_diffusion_get_recommended_size(LLAMA_VIDEO_WAN22, &width, &height);
    ASSERT_EQ(width, 1280);
    ASSERT_EQ(height, 720);

    printf("PASSED: test_wan_recommended_sizes\n");
    tests_passed++;
}

// Test Wan recommended frame counts
static void test_wan_recommended_frames() {
    int frames21 = llama_video_diffusion_get_recommended_frames(LLAMA_VIDEO_WAN21);
    int frames22 = llama_video_diffusion_get_recommended_frames(LLAMA_VIDEO_WAN22);

    // Both on the 1 + 4*(F-1) grid wan's causal 3D VAE can decode.
    ASSERT_EQ(frames21, 17);
    ASSERT_EQ(frames22, 25);
    ASSERT_TRUE((frames21 - 1) % 4 == 0);
    ASSERT_TRUE((frames22 - 1) % 4 == 0);

    printf("  Wan 2.1: %d frames recommended\n", frames21);
    printf("  Wan 2.2: %d frames recommended\n", frames22);

    printf("PASSED: test_wan_recommended_frames\n");
    tests_passed++;
}

// Test that Wan models are distinct from other models
static void test_wan_distinct_from_others() {
    struct llama_video_params wan21 =
        llama_video_diffusion_default_params(LLAMA_VIDEO_WAN21);
    struct llama_video_params wan22 =
        llama_video_diffusion_default_params(LLAMA_VIDEO_WAN22);
    struct llama_video_params cogvideo =
        llama_video_diffusion_default_params(LLAMA_VIDEO_COGVIDEO);
    struct llama_video_params svd =
        llama_video_diffusion_default_params(LLAMA_VIDEO_SVD);

    // Wan 2.1 should differ from others
    ASSERT_TRUE(wan21.width != cogvideo.width || wan21.height != cogvideo.height);
    ASSERT_TRUE(wan21.width != svd.width || wan21.height != svd.height);

    // Wan 2.2 should differ from Wan 2.1
    ASSERT_TRUE(wan22.width != wan21.width || wan22.height != wan21.height);
    ASSERT_TRUE(wan22.num_frames != wan21.num_frames);
    ASSERT_TRUE(wan22.fps != wan21.fps);

    printf("PASSED: test_wan_distinct_from_others\n");
    tests_passed++;
}

// Test Wan model type iteration
static void test_wan_type_iteration() {
    enum llama_video_type wan_types[] = {
        LLAMA_VIDEO_WAN21,
        LLAMA_VIDEO_WAN22,
    };

    int n_types = sizeof(wan_types) / sizeof(wan_types[0]);

    for (int i = 0; i < n_types; i++) {
        const char * name = llama_video_type_name(wan_types[i]);
        ASSERT_TRUE(name != nullptr);
        ASSERT_TRUE(strstr(name, "Wan") != nullptr);

        struct llama_video_params params = llama_video_diffusion_default_params(wan_types[i]);
        ASSERT_EQ(params.type, wan_types[i]);
        ASSERT_TRUE(params.width > 0);
        ASSERT_TRUE(params.height > 0);
        ASSERT_TRUE(params.num_frames > 0);
        ASSERT_TRUE(params.fps > 0);

        printf("  Type %d: %s (%dx%d, %d frames @ %d fps)\n",
               wan_types[i], name, params.width, params.height, params.num_frames, params.fps);
    }

    printf("PASSED: test_wan_type_iteration\n");
    tests_passed++;
}

// Test Wan video latent dimensions calculation
static void test_wan_latent_dimensions() {
    // For VAE with 8x downscale factor
    int downscale = 8;

    // Wan 2.1: 832x480
    int lat_w_21 = 832 / downscale;
    int lat_h_21 = 480 / downscale;
    ASSERT_EQ(lat_w_21, 104);
    ASSERT_EQ(lat_h_21, 60);

    // Wan 2.2: 1280x720
    int lat_w_22 = 1280 / downscale;
    int lat_h_22 = 720 / downscale;
    ASSERT_EQ(lat_w_22, 160);
    ASSERT_EQ(lat_h_22, 90);

    printf("  Wan 2.1: 832x480 -> %dx%d latent\n", lat_w_21, lat_h_21);
    printf("  Wan 2.2: 1280x720 -> %dx%d latent\n", lat_w_22, lat_h_22);

    printf("PASSED: test_wan_latent_dimensions\n");
    tests_passed++;
}

// Test Wan memory estimation
static void test_wan_memory_estimation() {
    // Estimate latent memory for Wan models
    int downscale = 8;
    int latent_channels = 4;

    // Wan 2.1: 832x480, 17 frames.
    //
    // ON THE GRID (review finding F7). This arithmetic used 16 and 24, which
    // are the counts wan now refuses -- harmless here because nothing in this
    // test calls the validator, but a worked example that names a request the
    // server would 400 is a worked example pointing the wrong way.
    int w21 = 832, h21 = 480, f21 = 17;
    int lat_w_21 = w21 / downscale;
    int lat_h_21 = h21 / downscale;
    size_t latent_bytes_21 = (size_t)lat_w_21 * lat_h_21 * latent_channels * f21 * sizeof(float);

    // Wan 2.2: 1280x720, 25 frames -- likewise on the grid.
    int w22 = 1280, h22 = 720, f22 = 25;
    int lat_w_22 = w22 / downscale;
    int lat_h_22 = h22 / downscale;
    size_t latent_bytes_22 = (size_t)lat_w_22 * lat_h_22 * latent_channels * f22 * sizeof(float);

    printf("  Wan 2.1 latent: %dx%dx%dx%d = %.2f MB\n",
           lat_w_21, lat_h_21, latent_channels, f21, latent_bytes_21 / (1024.0 * 1024.0));
    printf("  Wan 2.2 latent: %dx%dx%dx%d = %.2f MB\n",
           lat_w_22, lat_h_22, latent_channels, f22, latent_bytes_22 / (1024.0 * 1024.0));

    // Wan 2.2 should use more memory than Wan 2.1
    ASSERT_TRUE(latent_bytes_22 > latent_bytes_21);

    printf("PASSED: test_wan_memory_estimation\n");
    tests_passed++;
}

// Test Wan scheduler defaults (flow matching)
static void test_wan_scheduler_defaults() {
    struct llama_video_params params21 =
        llama_video_diffusion_default_params(LLAMA_VIDEO_WAN21);
    struct llama_video_params params22 =
        llama_video_diffusion_default_params(LLAMA_VIDEO_WAN22);

    // Wan should use flow matching scheduler
    ASSERT_EQ(params21.scheduler_type, LLAMA_SCHEDULER_FLOW_MATCH);
    ASSERT_EQ(params22.scheduler_type, LLAMA_SCHEDULER_FLOW_MATCH);

    // Wan uses velocity prediction
    ASSERT_EQ(params21.prediction_type, LLAMA_PREDICTION_V);
    ASSERT_EQ(params22.prediction_type, LLAMA_PREDICTION_V);

    // Default CFG should be 5.0
    ASSERT_TRUE(params21.default_cfg_scale > 4.5f && params21.default_cfg_scale < 5.5f);
    ASSERT_TRUE(params22.default_cfg_scale > 4.5f && params22.default_cfg_scale < 5.5f);

    printf("  Wan 2.1: scheduler=%d (flow_match=%d), prediction=%d, cfg=%.1f\n",
           params21.scheduler_type, LLAMA_SCHEDULER_FLOW_MATCH,
           params21.prediction_type, params21.default_cfg_scale);

    printf("PASSED: test_wan_scheduler_defaults\n");
    tests_passed++;
}

// Test Wan latent channel count (16 channels, not 4)
static void test_wan_latent_channels() {
    // Wan uses 16-channel latents from the 3D causal VAE
    // Other models (SD, SVD, AnimateDiff) use 4 channels
    int downscale = 8;

    // Wan 2.1: 832x480, 16 frames, 16 channels
    int lat_w = 832 / downscale;
    int lat_h = 480 / downscale;
    int wan_channels = 16;
    int sd_channels = 4;

    size_t wan_bytes = (size_t)lat_w * lat_h * wan_channels * 16 * sizeof(float);
    size_t sd_bytes  = (size_t)lat_w * lat_h * sd_channels * 16 * sizeof(float);

    // Wan latents should be 4x larger than SD latents (16 vs 4 channels)
    ASSERT_TRUE(wan_bytes == sd_bytes * 4);

    printf("  Wan 16ch latent: %dx%dx%dx%d = %.2f MB\n",
           lat_w, lat_h, wan_channels, 16, wan_bytes / (1024.0 * 1024.0));
    printf("  SD 4ch latent:   %dx%dx%dx%d = %.2f MB\n",
           lat_w, lat_h, sd_channels, 16, sd_bytes / (1024.0 * 1024.0));

    printf("PASSED: test_wan_latent_channels\n");
    tests_passed++;
}

// Test Wan img2vid with null context
static void test_wan_img2vid_null() {
    // img2vid with null context should return nullptr
    struct llama_video * video = llama_video_diffusion_img2vid(
        nullptr,
        nullptr,
        16,
        30,
        5.0f,
        42
    );

    ASSERT_TRUE(video == nullptr);

    printf("PASSED: test_wan_img2vid_null\n");
    tests_passed++;
}

// Test txt2vid with null context for Wan models
static void test_wan_txt2vid_null() {
    struct llama_video * video = llama_video_diffusion_txt2vid(
        nullptr,
        "A beautiful landscape video",
        nullptr,
        16,
        30,
        7.0f,
        42
    );

    ASSERT_TRUE(video == nullptr || video->frames == nullptr);

    if (video) {
        llama_video_diffusion_free_video(video);
    }

    printf("PASSED: test_wan_txt2vid_null\n");
    tests_passed++;
}

int main() {
    printf("=== Llama Wan Video Tests ===\n\n");

    printf("--- Wan Type Tests ---\n");
    test_wan_type_values();
    test_wan_type_names();
    test_wan_null_safety();

    printf("\n--- Wan Parameter Tests ---\n");
    test_wan21_default_params();
    test_wan22_default_params();
    test_wan_recommended_sizes();
    test_wan_recommended_frames();

    printf("\n--- Wan Comparison Tests ---\n");
    test_wan_distinct_from_others();
    test_wan_type_iteration();

    printf("\n--- Wan Memory Tests ---\n");
    test_wan_latent_dimensions();
    test_wan_memory_estimation();

    printf("\n--- Wan Scheduler Tests ---\n");
    test_wan_scheduler_defaults();
    test_wan_latent_channels();

    printf("\n--- Wan API Tests ---\n");
    test_wan_txt2vid_null();
    test_wan_img2vid_null();

    printf("\n=== Test Summary ===\n");
    printf("Passed: %d, Failed: %d\n", tests_passed, tests_failed);

    return tests_failed > 0 ? 1 : 0;
}
