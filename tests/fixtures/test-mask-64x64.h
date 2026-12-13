#ifndef TEST_MASK_64X64_H
#define TEST_MASK_64X64_H

// 64x64 grayscale mask for inpaint testing
// Center region is white (repaint), edges are black (preserve)

static const int TEST_MASK_WIDTH = 64;
static const int TEST_MASK_HEIGHT = 64;
static const int TEST_MASK_CHANNELS = 1;

// Generate test mask data programmatically
// White (255) = repaint, Black (0) = preserve
static inline void generate_test_mask_64x64(unsigned char * data) {
    for (int y = 0; y < TEST_MASK_HEIGHT; y++) {
        for (int x = 0; x < TEST_MASK_WIDTH; x++) {
            int idx = y * TEST_MASK_WIDTH + x;

            // Center 32x32 region is white (to be repainted)
            bool in_center = (x >= 16 && x < 48 && y >= 16 && y < 48);
            data[idx] = in_center ? 255 : 0;
        }
    }
}

#endif // TEST_MASK_64X64_H
