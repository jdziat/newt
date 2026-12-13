// Test program for llama-media module
// Usage: test-media [test_image.png]

#include "llama-media.h"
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

// Test basic image creation and freeing
static int test_image_free() {
    struct llama_image img = {0, 0, 0, LLAMA_PIXEL_FORMAT_UNKNOWN, nullptr};

    // Should not crash on empty image
    llama_image_free(&img);
    llama_image_free(nullptr);

    TEST_PASS("test_image_free");
    return 0;
}

// Test loading a non-existent file
static int test_load_missing_file() {
    struct llama_image img = llama_image_load("/nonexistent/path/image.png");

    TEST_ASSERT(img.data == nullptr, "Loading missing file should return null data");
    TEST_ASSERT(img.width == 0, "Loading missing file should return zero width");
    TEST_ASSERT(img.height == 0, "Loading missing file should return zero height");

    llama_image_free(&img);

    TEST_PASS("test_load_missing_file");
    return 0;
}

// Test loading from invalid memory
static int test_load_invalid_memory() {
    unsigned char invalid_data[] = {0x00, 0x01, 0x02, 0x03};
    struct llama_image img = llama_image_load_from_memory(invalid_data, sizeof(invalid_data));

    TEST_ASSERT(img.data == nullptr, "Loading invalid data should return null");

    llama_image_free(&img);

    // Test null buffer
    img = llama_image_load_from_memory(nullptr, 100);
    TEST_ASSERT(img.data == nullptr, "Loading null buffer should return null");

    // Test zero size
    img = llama_image_load_from_memory(invalid_data, 0);
    TEST_ASSERT(img.data == nullptr, "Loading zero-size buffer should return null");

    TEST_PASS("test_load_invalid_memory");
    return 0;
}

// Test tensor conversion with synthetic data
static int test_tensor_conversion() {
    // Create a synthetic 4x4 RGB image
    const int width = 4;
    const int height = 4;
    const int channels = 3;

    struct llama_image img;
    img.width = width;
    img.height = height;
    img.channels = channels;
    img.format = LLAMA_PIXEL_FORMAT_RGB;
    img.data = (unsigned char *)malloc(width * height * channels);

    TEST_ASSERT(img.data != nullptr, "Failed to allocate test image");

    // Fill with test pattern: R=x*16, G=y*16, B=128
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int idx = (y * width + x) * channels;
            img.data[idx + 0] = (unsigned char)(x * 64);      // R: 0, 64, 128, 192
            img.data[idx + 1] = (unsigned char)(y * 64);      // G: 0, 64, 128, 192
            img.data[idx + 2] = 128;                          // B: constant
        }
    }

    // Create GGML context for tensor
    struct ggml_init_params params;
    params.mem_size = 1024 * 1024;  // 1 MB
    params.mem_buffer = nullptr;
    params.no_alloc = false;

    struct ggml_context * ctx = ggml_init(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create GGML context");

    // Convert to tensor
    struct ggml_tensor * tensor = llama_media_to_tensor(ctx, &img);
    TEST_ASSERT(tensor != nullptr, "Failed to convert image to tensor");
    TEST_ASSERT(tensor->type == GGML_TYPE_F32, "Tensor should be F32");
    TEST_ASSERT(tensor->ne[0] == width, "Tensor width mismatch");
    TEST_ASSERT(tensor->ne[1] == height, "Tensor height mismatch");
    TEST_ASSERT(tensor->ne[2] == channels, "Tensor channels mismatch");

    // Check tensor values (should be normalized to [0, 1])
    const float * data = (const float *)tensor->data;

    // Check R channel at (1, 0) = 64/255 ~ 0.251
    float r_val = data[0 * height * width + 0 * width + 1];  // channel 0, y=0, x=1
    TEST_ASSERT(fabsf(r_val - 64.0f/255.0f) < 0.01f, "R channel value mismatch");

    // Check G channel at (0, 1) = 64/255 ~ 0.251
    float g_val = data[1 * height * width + 1 * width + 0];  // channel 1, y=1, x=0
    TEST_ASSERT(fabsf(g_val - 64.0f/255.0f) < 0.01f, "G channel value mismatch");

    // Check B channel (constant 128/255 ~ 0.502)
    float b_val = data[2 * height * width + 0 * width + 0];  // channel 2, y=0, x=0
    TEST_ASSERT(fabsf(b_val - 128.0f/255.0f) < 0.01f, "B channel value mismatch");

    // Convert back to image
    struct llama_image img2 = llama_tensor_to_media(tensor);
    TEST_ASSERT(img2.data != nullptr, "Failed to convert tensor back to image");
    TEST_ASSERT(img2.width == width, "Roundtrip width mismatch");
    TEST_ASSERT(img2.height == height, "Roundtrip height mismatch");
    TEST_ASSERT(img2.channels == channels, "Roundtrip channels mismatch");

    // Check roundtrip values (should be close to original)
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            for (int c = 0; c < channels; c++) {
                int idx = (y * width + x) * channels + c;
                int diff = abs((int)img.data[idx] - (int)img2.data[idx]);
                TEST_ASSERT(diff <= 1, "Roundtrip pixel value mismatch");
            }
        }
    }

    // Clean up
    llama_image_free(&img2);
    free(img.data);
    ggml_free(ctx);

    TEST_PASS("test_tensor_conversion");
    return 0;
}

// Test normalized tensor conversion
static int test_tensor_normalization() {
    // Create a simple 2x2 RGB image
    const int width = 2;
    const int height = 2;
    const int channels = 3;

    struct llama_image img;
    img.width = width;
    img.height = height;
    img.channels = channels;
    img.format = LLAMA_PIXEL_FORMAT_RGB;
    img.data = (unsigned char *)malloc(width * height * channels);

    TEST_ASSERT(img.data != nullptr, "Failed to allocate test image");

    // Fill with constant 127 (close to mean of 0.5)
    memset(img.data, 127, width * height * channels);

    struct ggml_init_params params;
    params.mem_size = 1024 * 1024;
    params.mem_buffer = nullptr;
    params.no_alloc = false;

    struct ggml_context * ctx = ggml_init(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create GGML context");

    // ImageNet-style normalization
    float mean[] = {0.485f, 0.456f, 0.406f};
    float std[]  = {0.229f, 0.224f, 0.225f};

    struct ggml_tensor * tensor = llama_media_to_tensor_normalized(ctx, &img, mean, std);
    TEST_ASSERT(tensor != nullptr, "Failed to convert with normalization");

    // Value should be: (127/255 - mean) / std
    const float * data = (const float *)tensor->data;
    float raw = 127.0f / 255.0f;

    float expected_r = (raw - mean[0]) / std[0];
    float actual_r = data[0];  // channel 0, first pixel
    TEST_ASSERT(fabsf(actual_r - expected_r) < 0.01f, "Normalized R value mismatch");

    // Convert back with denormalization
    struct llama_image img2 = llama_tensor_to_media_denormalized(tensor, mean, std);
    TEST_ASSERT(img2.data != nullptr, "Failed to denormalize");

    // Should get back ~127
    int diff = abs((int)img2.data[0] - 127);
    TEST_ASSERT(diff <= 1, "Denormalized value mismatch");

    llama_image_free(&img2);
    free(img.data);
    ggml_free(ctx);

    TEST_PASS("test_tensor_normalization");
    return 0;
}

// Test saving to invalid format
static int test_save_invalid() {
    struct llama_image img = {0, 0, 0, LLAMA_PIXEL_FORMAT_UNKNOWN, nullptr};

    // Should fail gracefully
    bool result = llama_image_save("/tmp/test.png", &img, LLAMA_IMAGE_FORMAT_PNG, 0);
    TEST_ASSERT(!result, "Saving invalid image should fail");

    result = llama_image_save(nullptr, &img, LLAMA_IMAGE_FORMAT_PNG, 0);
    TEST_ASSERT(!result, "Saving to null path should fail");

    result = llama_image_save("/tmp/test.png", nullptr, LLAMA_IMAGE_FORMAT_PNG, 0);
    TEST_ASSERT(!result, "Saving null image should fail");

    TEST_PASS("test_save_invalid");
    return 0;
}

// Test video availability check
static int test_video_available() {
    bool available = llama_video_available();

    // This should not crash regardless of FFmpeg support
    printf("  Video support available: %s\n", available ? "yes" : "no");

    // Opening null path should fail gracefully
    struct llama_video_ctx * ctx = llama_video_open(nullptr);
    TEST_ASSERT(ctx == nullptr, "Opening null video path should fail");

    // Opening non-existent file should fail gracefully
    ctx = llama_video_open("/nonexistent/video.mp4");
    TEST_ASSERT(ctx == nullptr, "Opening non-existent video should fail");

    TEST_PASS("test_video_available");
    return 0;
}

// --- Image Comparison Tests ---

// Helper function to create a test image with specified color
static struct llama_image create_test_image(int width, int height, unsigned char r, unsigned char g, unsigned char b) {
    struct llama_image img;
    img.width = width;
    img.height = height;
    img.channels = 3;
    img.format = LLAMA_PIXEL_FORMAT_RGB;
    img.data = (unsigned char *)malloc(width * height * 3);

    if (img.data) {
        for (int i = 0; i < width * height; i++) {
            img.data[i * 3 + 0] = r;
            img.data[i * 3 + 1] = g;
            img.data[i * 3 + 2] = b;
        }
    }

    return img;
}

// Test PSNR for identical images - should have very high or infinite PSNR
static int test_psnr_identical() {
    struct llama_image img1 = create_test_image(64, 64, 128, 128, 128);
    TEST_ASSERT(img1.data != nullptr, "Failed to create test image");

    // Create a copy of the image
    struct llama_image img2 = create_test_image(64, 64, 128, 128, 128);
    TEST_ASSERT(img2.data != nullptr, "Failed to create test image copy");

    float psnr = llama_image_psnr(&img1, &img2);
    TEST_ASSERT(psnr > 50.0f || std::isinf(psnr), "Identical images should have very high PSNR");

    free(img1.data);
    free(img2.data);

    TEST_PASS("test_psnr_identical");
    return 0;
}

// Test PSNR for different images - should have finite PSNR
static int test_psnr_different() {
    struct llama_image img1 = create_test_image(64, 64, 100, 100, 100);
    TEST_ASSERT(img1.data != nullptr, "Failed to create test image 1");

    struct llama_image img2 = create_test_image(64, 64, 150, 150, 150);
    TEST_ASSERT(img2.data != nullptr, "Failed to create test image 2");

    float psnr = llama_image_psnr(&img1, &img2);
    TEST_ASSERT(!std::isinf(psnr) && psnr > 0.0f, "Different images should have finite positive PSNR");
    TEST_ASSERT(psnr < 50.0f, "Different images should not have very high PSNR");

    free(img1.data);
    free(img2.data);

    TEST_PASS("test_psnr_different");
    return 0;
}

// Test PSNR with null inputs - should return 0
static int test_psnr_null_inputs() {
    struct llama_image img = create_test_image(64, 64, 128, 128, 128);
    TEST_ASSERT(img.data != nullptr, "Failed to create test image");

    float psnr1 = llama_image_psnr(nullptr, &img);
    TEST_ASSERT(psnr1 == 0.0f, "PSNR with null first input should return 0");

    float psnr2 = llama_image_psnr(&img, nullptr);
    TEST_ASSERT(psnr2 == 0.0f, "PSNR with null second input should return 0");

    float psnr3 = llama_image_psnr(nullptr, nullptr);
    TEST_ASSERT(psnr3 == 0.0f, "PSNR with both null inputs should return 0");

    free(img.data);

    TEST_PASS("test_psnr_null_inputs");
    return 0;
}

// Test SSIM for identical images - should be 1.0
static int test_ssim_identical() {
    struct llama_image img1 = create_test_image(64, 64, 128, 128, 128);
    TEST_ASSERT(img1.data != nullptr, "Failed to create test image");

    struct llama_image img2 = create_test_image(64, 64, 128, 128, 128);
    TEST_ASSERT(img2.data != nullptr, "Failed to create test image copy");

    float ssim = llama_image_ssim(&img1, &img2);
    TEST_ASSERT(fabsf(ssim - 1.0f) < 0.01f, "Identical images should have SSIM = 1.0");

    free(img1.data);
    free(img2.data);

    TEST_PASS("test_ssim_identical");
    return 0;
}

// Test SSIM for different images - should be < 1.0
static int test_ssim_different() {
    struct llama_image img1 = create_test_image(64, 64, 100, 100, 100);
    TEST_ASSERT(img1.data != nullptr, "Failed to create test image 1");

    struct llama_image img2 = create_test_image(64, 64, 200, 200, 200);
    TEST_ASSERT(img2.data != nullptr, "Failed to create test image 2");

    float ssim = llama_image_ssim(&img1, &img2);
    TEST_ASSERT(ssim < 1.0f, "Different images should have SSIM < 1.0");
    TEST_ASSERT(ssim >= 0.0f, "SSIM should be >= 0");

    free(img1.data);
    free(img2.data);

    TEST_PASS("test_ssim_different");
    return 0;
}

// Test SSIM with null inputs - should return 0
static int test_ssim_null_inputs() {
    struct llama_image img = create_test_image(64, 64, 128, 128, 128);
    TEST_ASSERT(img.data != nullptr, "Failed to create test image");

    float ssim1 = llama_image_ssim(nullptr, &img);
    TEST_ASSERT(ssim1 == 0.0f, "SSIM with null first input should return 0");

    float ssim2 = llama_image_ssim(&img, nullptr);
    TEST_ASSERT(ssim2 == 0.0f, "SSIM with null second input should return 0");

    float ssim3 = llama_image_ssim(nullptr, nullptr);
    TEST_ASSERT(ssim3 == 0.0f, "SSIM with both null inputs should return 0");

    free(img.data);

    TEST_PASS("test_ssim_null_inputs");
    return 0;
}

// Test dimension mismatch - should return 0
static int test_dimension_mismatch() {
    struct llama_image img1 = create_test_image(64, 64, 128, 128, 128);
    TEST_ASSERT(img1.data != nullptr, "Failed to create test image 1");

    struct llama_image img2 = create_test_image(32, 32, 128, 128, 128);
    TEST_ASSERT(img2.data != nullptr, "Failed to create test image 2");

    float psnr = llama_image_psnr(&img1, &img2);
    TEST_ASSERT(psnr == 0.0f, "PSNR with dimension mismatch should return 0");

    float ssim = llama_image_ssim(&img1, &img2);
    TEST_ASSERT(ssim == 0.0f, "SSIM with dimension mismatch should return 0");

    free(img1.data);
    free(img2.data);

    TEST_PASS("test_dimension_mismatch");
    return 0;
}

// Test with a real image file if provided
static int test_real_image(const char * path) {
    printf("Testing with real image: %s\n", path);

    struct llama_image img = llama_image_load(path);
    if (img.data == nullptr) {
        printf("  Could not load image (this is OK if file doesn't exist)\n");
        return 0;
    }

    printf("  Loaded: %dx%d, %d channels\n", img.width, img.height, img.channels);

    TEST_ASSERT(img.width > 0, "Image width should be positive");
    TEST_ASSERT(img.height > 0, "Image height should be positive");
    TEST_ASSERT(img.channels >= 1 && img.channels <= 4, "Invalid channel count");

    // Test tensor conversion
    struct ggml_init_params params;
    params.mem_size = 64 * 1024 * 1024;  // 64 MB for larger images
    params.mem_buffer = nullptr;
    params.no_alloc = false;

    struct ggml_context * ctx = ggml_init(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create GGML context");

    struct ggml_tensor * tensor = llama_media_to_tensor(ctx, &img);
    TEST_ASSERT(tensor != nullptr, "Failed to convert real image to tensor");

    printf("  Tensor: [%lld, %lld, %lld]\n",
           (long long)tensor->ne[2], (long long)tensor->ne[1], (long long)tensor->ne[0]);

    // Test roundtrip
    struct llama_image img2 = llama_tensor_to_media(tensor);
    TEST_ASSERT(img2.data != nullptr, "Failed roundtrip conversion");

    // Save to temp file
    const char * temp_path = "/tmp/llama_test_output.png";
    bool saved = llama_image_save(temp_path, &img2, LLAMA_IMAGE_FORMAT_PNG, 0);
    if (saved) {
        printf("  Saved roundtrip image to: %s\n", temp_path);
    }

    llama_image_free(&img2);
    ggml_free(ctx);
    llama_image_free(&img);

    TEST_PASS("test_real_image");
    return 0;
}

int main(int argc, char ** argv) {
    printf("=== Llama Media I/O Tests ===\n\n");

    int failures = 0;

    failures += test_image_free();
    failures += test_load_missing_file();
    failures += test_load_invalid_memory();
    failures += test_tensor_conversion();
    failures += test_tensor_normalization();
    failures += test_save_invalid();
    failures += test_video_available();

    printf("\n--- Image Comparison ---\n");
    failures += test_psnr_identical();
    failures += test_psnr_different();
    failures += test_psnr_null_inputs();
    failures += test_ssim_identical();
    failures += test_ssim_different();
    failures += test_ssim_null_inputs();
    failures += test_dimension_mismatch();

    // Test with real image if provided
    if (argc > 1) {
        printf("\n");
        failures += test_real_image(argv[1]);
    }

    printf("\n=== Test Summary ===\n");
    if (failures == 0) {
        printf("All tests passed!\n");
        return 0;
    }
    printf("%d test(s) failed.\n", failures);
    return 1;
}
