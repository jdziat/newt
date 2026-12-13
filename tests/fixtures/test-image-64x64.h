#ifndef TEST_IMAGE_64X64_H
#define TEST_IMAGE_64X64_H

// 64x64 RGB test pattern (gradient + shapes)
// Used for img2img and inpaint testing without external file dependencies

static const int TEST_IMAGE_WIDTH = 64;
static const int TEST_IMAGE_HEIGHT = 64;
static const int TEST_IMAGE_CHANNELS = 3;

// Generate test image data programmatically
static inline void generate_test_image_64x64(unsigned char * data) {
    for (int y = 0; y < TEST_IMAGE_HEIGHT; y++) {
        for (int x = 0; x < TEST_IMAGE_WIDTH; x++) {
            int idx = (y * TEST_IMAGE_WIDTH + x) * TEST_IMAGE_CHANNELS;

            // Red gradient horizontally
            data[idx + 0] = (unsigned char)(x * 4);
            // Green gradient vertically
            data[idx + 1] = (unsigned char)(y * 4);
            // Blue: checkerboard pattern
            data[idx + 2] = ((x / 8 + y / 8) % 2) ? 200 : 50;
        }
    }
}

#endif // TEST_IMAGE_64X64_H
