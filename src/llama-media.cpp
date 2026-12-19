#include "llama-media.h"
#include "llama-impl.h"

#include "ggml.h"

#include <cstdio>
#include <cstring>
#include <climits>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <vector>

// Cross-platform strcasecmp
#ifdef _WIN32
#include <string.h>
#define strcasecmp _stricmp
#else
#include <strings.h>
#endif

// wuffs image decoder (replaces stb_image)
#include "wuffs/wuffs-image.h"

// stb_image_write implementation
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../vendor/stb/stb_image_write.h"

//
// FFmpeg support (optional)
//

#ifdef LLAMA_FFMPEG
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libswscale/swscale.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
#include <libavutil/audio_fifo.h>
#include <libavutil/channel_layout.h>
#include <libswresample/swresample.h>
}
#endif

//
// Helper functions
//

static enum llama_pixel_format channels_to_format(int channels) {
    switch (channels) {
        case 1: return LLAMA_PIXEL_FORMAT_GRAY;
        case 2: return LLAMA_PIXEL_FORMAT_GRAY_A;
        case 3: return LLAMA_PIXEL_FORMAT_RGB;
        case 4: return LLAMA_PIXEL_FORMAT_RGBA;
        default: return LLAMA_PIXEL_FORMAT_UNKNOWN;
    }
}

static enum llama_image_format detect_format_from_path(const char * path) {
    if (path == nullptr) {
        return LLAMA_IMAGE_FORMAT_UNKNOWN;
    }

    const char * ext = strrchr(path, '.');
    if (ext == nullptr) {
        return LLAMA_IMAGE_FORMAT_UNKNOWN;
    }

    ext++; // skip the dot

    if (strcasecmp(ext, "png") == 0) {
        return LLAMA_IMAGE_FORMAT_PNG;
    }
    if (strcasecmp(ext, "jpg") == 0 || strcasecmp(ext, "jpeg") == 0) {
        return LLAMA_IMAGE_FORMAT_JPEG;
    }
    if (strcasecmp(ext, "bmp") == 0) {
        return LLAMA_IMAGE_FORMAT_BMP;
    }
    if (strcasecmp(ext, "tga") == 0) {
        return LLAMA_IMAGE_FORMAT_TGA;
    }
    return LLAMA_IMAGE_FORMAT_UNKNOWN;
}

//
// Image I/O implementation
//

struct llama_image llama_image_load(const char * path) {
    return llama_image_load_channels(path, 0);
}

struct llama_image llama_image_load_channels(const char * path, int channels) {
    struct llama_image image = {0, 0, 0, LLAMA_PIXEL_FORMAT_UNKNOWN, nullptr};

    if (path == nullptr) {
        LLAMA_LOG_ERROR("%s: path is NULL\n", __func__);
        return image;
    }

    FILE * f = fopen(path, "rb");
    if (!f) {
        LLAMA_LOG_ERROR("%s: failed to open image '%s'\n", __func__, path);
        return image;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return image;
    }
    long fsize = ftell(f);
    if (fsize <= 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return image;
    }
    std::vector<unsigned char> buf((size_t) fsize);
    if (fread(buf.data(), 1, buf.size(), f) != buf.size()) {
        fclose(f);
        return image;
    }
    fclose(f);

    image = llama_image_load_from_memory_channels(buf.data(), buf.size(), channels);
    if (image.data != nullptr) {
        LLAMA_LOG_DEBUG("%s: loaded image '%s' (%dx%d, %d channels)\n",
                             __func__, path, image.width, image.height, image.channels);
    }
    return image;
}

struct llama_image llama_image_load_from_memory(const unsigned char * buffer, size_t size) {
    return llama_image_load_from_memory_channels(buffer, size, 0);
}

// Header-only dimension probe: parses the image header WITHOUT decoding pixel
// data, so a caller can refuse a decompression bomb before allocating w*h*channels.
bool llama_image_info_from_memory(
        const unsigned char * buffer, size_t size, int * width, int * height) {
    int w = 0, h = 0;
    if (buffer == nullptr || size == 0 || !wuffs_image_info_from_memory(buffer, size, &w, &h)) {
        return false;
    }
    if (width)  { *width  = w; }
    if (height) { *height = h; }
    return true;
}

struct llama_image llama_image_load_from_memory_channels(
        const unsigned char * buffer, size_t size, int channels) {
    struct llama_image image = {0, 0, 0, LLAMA_PIXEL_FORMAT_UNKNOWN, nullptr};

    if (buffer == nullptr || size == 0) {
        LLAMA_LOG_ERROR("%s: invalid buffer\n", __func__);
        return image;
    }

    int w = 0;
    int h = 0;
    unsigned char * rgb = wuffs_image_load_rgb_from_memory(buffer, size, &w, &h);

    if (rgb == nullptr) {
        LLAMA_LOG_ERROR("%s: failed to load image from memory\n", __func__);
        return image;
    }

    const int out_ch = (channels > 0) ? channels : 3;
    unsigned char * data = rgb;
    if (out_ch != 3) {
        const size_t n_pixels = (size_t) w * (size_t) h;
        data = (unsigned char *) malloc(n_pixels * (size_t) out_ch);
        if (data == nullptr) {
            wuffs_image_free(rgb);
            return image;
        }
        for (size_t i = 0; i < n_pixels; ++i) {
            const unsigned char r = rgb[3 * i + 0];
            const unsigned char g = rgb[3 * i + 1];
            const unsigned char b = rgb[3 * i + 2];
            if (out_ch == 1) {
                data[i] = (unsigned char) ((77 * r + 150 * g + 29 * b) >> 8);
            } else if (out_ch == 2) {
                data[2 * i + 0] = (unsigned char) ((77 * r + 150 * g + 29 * b) >> 8);
                data[2 * i + 1] = 255;
            } else if (out_ch == 4) {
                data[4 * i + 0] = r;
                data[4 * i + 1] = g;
                data[4 * i + 2] = b;
                data[4 * i + 3] = 255;
            }
        }
        wuffs_image_free(rgb);
    }

    image.width    = w;
    image.height   = h;
    image.channels = out_ch;
    image.format   = channels_to_format(image.channels);
    image.data     = data;

    LLAMA_LOG_DEBUG("%s: loaded image from memory (%dx%d, %d channels)\n",
                         __func__, image.width, image.height, image.channels);

    return image;
}

bool llama_image_save(
        const char                    * path,
        const struct llama_image * image,
        enum llama_image_format    format,
        int                             quality) {

    if (path == nullptr) {
        LLAMA_LOG_ERROR("%s: path is NULL\n", __func__);
        return false;
    }

    if (image == nullptr || image->data == nullptr) {
        LLAMA_LOG_ERROR("%s: invalid image\n", __func__);
        return false;
    }

    // Auto-detect format from file extension if not specified
    if (format == LLAMA_IMAGE_FORMAT_UNKNOWN) {
        format = detect_format_from_path(path);
    }

    if (format == LLAMA_IMAGE_FORMAT_UNKNOWN) {
        LLAMA_LOG_ERROR("%s: could not determine output format for '%s'\n", __func__, path);
        return false;
    }

    int result = 0;

    switch (format) {
        case LLAMA_IMAGE_FORMAT_PNG:
            result = stbi_write_png(path, image->width, image->height, image->channels,
                                    image->data, image->width * image->channels);
            break;

        case LLAMA_IMAGE_FORMAT_JPEG:
            if (quality <= 0) {
                quality = 90; // default quality
            }
            result = stbi_write_jpg(path, image->width, image->height, image->channels,
                                    image->data, quality);
            break;

        case LLAMA_IMAGE_FORMAT_BMP:
            result = stbi_write_bmp(path, image->width, image->height, image->channels,
                                    image->data);
            break;

        case LLAMA_IMAGE_FORMAT_TGA:
            result = stbi_write_tga(path, image->width, image->height, image->channels,
                                    image->data);
            break;

        default:
            LLAMA_LOG_ERROR("%s: unsupported format %d\n", __func__, format);
            return false;
    }

    if (result == 0) {
        LLAMA_LOG_ERROR("%s: failed to save image to '%s'\n", __func__, path);
        return false;
    }

    LLAMA_LOG_DEBUG("%s: saved image to '%s' (%dx%d, %d channels)\n",
                         __func__, path, image->width, image->height, image->channels);

    return true;
}

// CRC32 lookup table for PNG chunk checksums
static uint32_t crc32_table[256];
static bool crc32_table_initialized = false;

static void init_crc32_table(void) {
    if (crc32_table_initialized) return;
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int j = 0; j < 8; j++) {
            if (c & 1) {
                c = 0xEDB88320u ^ (c >> 1);
            } else {
                c >>= 1;
            }
        }
        crc32_table[i] = c;
    }
    crc32_table_initialized = true;
}

static uint32_t compute_crc32(const unsigned char * data, size_t len) {
    init_crc32_table();
    uint32_t crc = 0xFFFFFFFF;
    for (size_t i = 0; i < len; i++) {
        crc = crc32_table[(crc ^ data[i]) & 0xFF] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFF;
}

// Write a 32-bit big-endian value to buffer
static void write_be32(unsigned char * buf, uint32_t val) {
    buf[0] = (unsigned char)((val >> 24) & 0xFF);
    buf[1] = (unsigned char)((val >> 16) & 0xFF);
    buf[2] = (unsigned char)((val >>  8) & 0xFF);
    buf[3] = (unsigned char)((val      ) & 0xFF);
}

bool llama_image_save_with_metadata(
        const char                    * path,
        const struct llama_image * image,
        const char                   ** keys,
        const char                   ** values,
        int                             n_metadata) {

    if (!path || !image || !image->data) {
        LLAMA_LOG_ERROR("%s: invalid arguments\n", __func__);
        return false;
    }

    // Encode image to PNG in memory
    int png_size = 0;
    unsigned char * png_data = llama_image_encode_png(image, &png_size);
    if (!png_data || png_size <= 0) {
        LLAMA_LOG_ERROR("%s: failed to encode PNG\n", __func__);
        return false;
    }

    // If no metadata, just write the PNG directly
    if (n_metadata <= 0 || !keys || !values) {
        FILE * f = fopen(path, "wb");
        if (!f) {
            LLAMA_LOG_ERROR("%s: failed to open '%s' for writing\n", __func__, path);
            free(png_data);
            return false;
        }
        fwrite(png_data, 1, png_size, f);
        fclose(f);
        free(png_data);
        return true;
    }

    // Find the IEND chunk (last 12 bytes of valid PNG: 4 len + 4 type + 4 crc)
    // IEND chunk has 0 data bytes, so it's: 00 00 00 00 49 45 4E 44 AE 42 60 82
    int iend_offset = png_size - 12;
    if (iend_offset < 8) {
        LLAMA_LOG_ERROR("%s: PNG too small to contain IEND\n", __func__);
        free(png_data);
        return false;
    }

    // Verify IEND signature
    if (png_data[iend_offset + 4] != 'I' || png_data[iend_offset + 5] != 'E' ||
        png_data[iend_offset + 6] != 'N' || png_data[iend_offset + 7] != 'D') {
        LLAMA_LOG_ERROR("%s: could not find IEND chunk in PNG\n", __func__);
        free(png_data);
        return false;
    }

    // Build tEXt chunks
    // Each tEXt chunk: 4 bytes length + 4 bytes "tEXt" + key + '\0' + value + 4 bytes CRC
    // CRC covers "tEXt" + key + '\0' + value
    std::vector<unsigned char> text_chunks;
    for (int i = 0; i < n_metadata; i++) {
        if (!keys[i] || !values[i]) continue;

        size_t key_len = strlen(keys[i]);
        size_t val_len = strlen(values[i]);
        size_t data_len = key_len + 1 + val_len;  // key + null separator + value

        // Build chunk data (type + payload) for CRC
        std::vector<unsigned char> chunk_data(4 + data_len);
        chunk_data[0] = 't';
        chunk_data[1] = 'E';
        chunk_data[2] = 'X';
        chunk_data[3] = 't';
        memcpy(chunk_data.data() + 4, keys[i], key_len);
        chunk_data[4 + key_len] = '\0';
        memcpy(chunk_data.data() + 4 + key_len + 1, values[i], val_len);

        uint32_t crc = compute_crc32(chunk_data.data(), chunk_data.size());

        // Write: length (4 bytes BE) + type+payload + CRC (4 bytes BE)
        size_t offset = text_chunks.size();
        text_chunks.resize(offset + 4 + chunk_data.size() + 4);
        write_be32(text_chunks.data() + offset, (uint32_t)data_len);
        memcpy(text_chunks.data() + offset + 4, chunk_data.data(), chunk_data.size());
        write_be32(text_chunks.data() + offset + 4 + chunk_data.size(), crc);
    }

    // Write: PNG data before IEND + tEXt chunks + IEND
    FILE * f = fopen(path, "wb");
    if (!f) {
        LLAMA_LOG_ERROR("%s: failed to open '%s' for writing\n", __func__, path);
        free(png_data);
        return false;
    }

    // Write everything before IEND
    fwrite(png_data, 1, iend_offset, f);

    // Write tEXt chunks
    if (!text_chunks.empty()) {
        fwrite(text_chunks.data(), 1, text_chunks.size(), f);
    }

    // Write IEND chunk (last 12 bytes)
    fwrite(png_data + iend_offset, 1, 12, f);

    fclose(f);
    free(png_data);

    LLAMA_LOG_DEBUG("%s: saved PNG with %d metadata entries to '%s'\n",
                         __func__, n_metadata, path);

    return true;
}

void llama_image_free(struct llama_image * image) {
    if (image != nullptr && image->data != nullptr) {
        wuffs_image_free(image->data);
        image->data     = nullptr;
        image->width    = 0;
        image->height   = 0;
        image->channels = 0;
        image->format   = LLAMA_PIXEL_FORMAT_UNKNOWN;
    }
}

unsigned char * llama_image_encode_png(
        const struct llama_image * image,
        int                           * out_size) {

    if (image == nullptr || image->data == nullptr) {
        LLAMA_LOG_ERROR("%s: invalid image\n", __func__);
        return nullptr;
    }

    if (out_size == nullptr) {
        LLAMA_LOG_ERROR("%s: out_size is NULL\n", __func__);
        return nullptr;
    }

    int len = 0;
    unsigned char * png_data = stbi_write_png_to_mem(
        image->data,
        image->width * image->channels,  // stride in bytes
        image->width,
        image->height,
        image->channels,
        &len
    );

    if (png_data == nullptr || len <= 0) {
        LLAMA_LOG_ERROR("%s: failed to encode PNG\n", __func__);
        return nullptr;
    }

    *out_size = len;

    LLAMA_LOG_DEBUG("%s: encoded image to PNG (%dx%d, %d channels, %d bytes)\n",
                         __func__, image->width, image->height, image->channels, len);

    return png_data;
}

//
// Tensor conversion implementation
//

struct ggml_tensor * llama_media_to_tensor(
        struct ggml_context           * ctx,
        const struct llama_image * image) {
    // Default normalization: just scale to [0, 1]
    return llama_media_to_tensor_normalized(ctx, image, nullptr, nullptr);
}

struct ggml_tensor * llama_media_to_tensor_normalized(
        struct ggml_context           * ctx,
        const struct llama_image * image,
        const float                   * mean,
        const float                   * std_dev) {

    if (ctx == nullptr) {
        LLAMA_LOG_ERROR("%s: ctx is NULL\n", __func__);
        return nullptr;
    }

    if (image == nullptr || image->data == nullptr) {
        LLAMA_LOG_ERROR("%s: invalid image\n", __func__);
        return nullptr;
    }

    const int w = image->width;
    const int h = image->height;
    const int c = image->channels;

    // Create tensor with CHW layout: [channels, height, width]
    struct ggml_tensor * tensor = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w, h, c);
    if (tensor == nullptr) {
        LLAMA_LOG_ERROR("%s: failed to allocate tensor\n", __func__);
        return nullptr;
    }

    float * tensor_data = (float *)tensor->data;
    const unsigned char * img_data = image->data;

    // Convert from HWC (row-major) to CHW format with normalization
    // Image data layout: pixel[y][x][c] at offset (y * w + x) * channels + c
    // Tensor data layout: tensor[c][y][x] at offset c * h * w + y * w + x

    for (int channel = 0; channel < c; channel++) {
        const float m = (mean != nullptr) ? mean[channel] : 0.0f;
        // Avoid division by zero - use 1.0 if std_dev is zero or not provided
        const float s = (std_dev != nullptr && std_dev[channel] != 0.0f) ? std_dev[channel] : 1.0f;

        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                const int img_idx = (y * w + x) * c + channel;
                const int tensor_idx = channel * h * w + y * w + x;

                // Normalize: (pixel / 255.0 - mean) / std
                const float pixel = img_data[img_idx] / 255.0f;
                tensor_data[tensor_idx] = (pixel - m) / s;
            }
        }
    }

    LLAMA_LOG_DEBUG("%s: converted image (%dx%dx%d) to tensor [%d, %d, %d]\n",
                         __func__, w, h, c, c, h, w);

    return tensor;
}

struct llama_image llama_tensor_to_media(const struct ggml_tensor * tensor) {
    // Default denormalization: values expected to be in [0, 1]
    return llama_tensor_to_media_denormalized(tensor, nullptr, nullptr);
}

struct llama_image llama_tensor_to_media_denormalized(
        const struct ggml_tensor * tensor,
        const float              * mean,
        const float              * std_dev) {

    struct llama_image image = {0, 0, 0, LLAMA_PIXEL_FORMAT_UNKNOWN, nullptr};

    if (tensor == nullptr || tensor->data == nullptr) {
        LLAMA_LOG_ERROR("%s: invalid tensor\n", __func__);
        return image;
    }

    // Expect CHW layout: [channels, height, width]
    if (ggml_n_dims(tensor) != 3) {
        LLAMA_LOG_ERROR("%s: expected 3D tensor, got %dD\n", __func__, ggml_n_dims(tensor));
        return image;
    }

    if (tensor->type != GGML_TYPE_F32) {
        LLAMA_LOG_ERROR("%s: expected F32 tensor, got type %d\n", __func__, tensor->type);
        return image;
    }

    const int w = (int)tensor->ne[0];
    const int h = (int)tensor->ne[1];
    const int c = (int)tensor->ne[2];

    if (c < 1 || c > 4) {
        LLAMA_LOG_ERROR("%s: invalid number of channels: %d\n", __func__, c);
        return image;
    }

    // Allocate image data (use size_t to avoid integer overflow for large images)
    image.data = (unsigned char *)malloc((size_t)w * (size_t)h * (size_t)c);
    if (image.data == nullptr) {
        LLAMA_LOG_ERROR("%s: failed to allocate image data\n", __func__);
        return image;
    }

    image.width    = w;
    image.height   = h;
    image.channels = c;
    image.format   = channels_to_format(c);

    const float * tensor_data = (const float *)tensor->data;
    unsigned char * img_data = image.data;

    // Convert from CHW to HWC format with denormalization
    for (int channel = 0; channel < c; channel++) {
        const float m = (mean != nullptr) ? mean[channel] : 0.0f;
        // Use 1.0 if std_dev is zero or not provided
        const float s = (std_dev != nullptr && std_dev[channel] != 0.0f) ? std_dev[channel] : 1.0f;

        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                const int tensor_idx = channel * h * w + y * w + x;
                const int img_idx = (y * w + x) * c + channel;

                // Denormalize: clamp((value * std + mean) * 255, 0, 255)
                const float value = tensor_data[tensor_idx];
                const float denorm = (value * s + m) * 255.0f;
                const float clamped = std::max(0.0f, std::min(255.0f, denorm));
                img_data[img_idx] = (unsigned char)lroundf(clamped);
            }
        }
    }

    LLAMA_LOG_DEBUG("%s: converted tensor [%d, %d, %d] to image (%dx%dx%d)\n",
                         __func__, c, h, w, w, h, c);

    return image;
}

//
// Image comparison implementation
//

float llama_image_psnr(
        const struct llama_image * img1,
        const struct llama_image * img2) {

    // Validate inputs
    if (img1 == nullptr || img2 == nullptr ||
        img1->data == nullptr || img2->data == nullptr) {
        return 0.0f;
    }

    // Check dimensions match
    if (img1->width != img2->width ||
        img1->height != img2->height ||
        img1->channels != img2->channels) {
        LLAMA_LOG_ERROR("%s: image dimensions do not match (%dx%dx%d vs %dx%dx%d)\n",
                             __func__, img1->width, img1->height, img1->channels,
                             img2->width, img2->height, img2->channels);
        return 0.0f;
    }

    // Calculate Mean Squared Error
    double mse = 0.0;
    const size_t n = (size_t)img1->width * (size_t)img1->height * (size_t)img1->channels;

    for (size_t i = 0; i < n; i++) {
        double diff = (double)img1->data[i] - (double)img2->data[i];
        mse += diff * diff;
    }
    mse /= (double)n;

    // Identical images have infinite PSNR
    if (mse == 0.0) {
        return INFINITY;
    }

    // PSNR = 20 * log10(MAX) - 10 * log10(MSE)
    // For 8-bit images, MAX = 255
    const double max_val = 255.0;
    return (float)(20.0 * log10(max_val) - 10.0 * log10(mse));
}

float llama_image_ssim(
        const struct llama_image * img1,
        const struct llama_image * img2) {

    // Validate inputs
    if (img1 == nullptr || img2 == nullptr ||
        img1->data == nullptr || img2->data == nullptr) {
        return 0.0f;
    }

    // Check dimensions match
    if (img1->width != img2->width ||
        img1->height != img2->height ||
        img1->channels != img2->channels) {
        LLAMA_LOG_ERROR("%s: image dimensions do not match (%dx%dx%d vs %dx%dx%d)\n",
                             __func__, img1->width, img1->height, img1->channels,
                             img2->width, img2->height, img2->channels);
        return 0.0f;
    }

    // SSIM formula: (2*μx*μy + C1)(2*σxy + C2) / ((μx² + μy² + C1)(σx² + σy² + C2))
    // Constants for 8-bit images:
    // C1 = (K1*L)² where K1=0.01, L=255 (dynamic range)
    // C2 = (K2*L)² where K2=0.03
    const double L = 255.0;
    const double K1 = 0.01;
    const double K2 = 0.03;
    const double C1 = (K1 * L) * (K1 * L);  // 6.5025
    const double C2 = (K2 * L) * (K2 * L);  // 58.5225

    const size_t n = (size_t)img1->width * (size_t)img1->height * (size_t)img1->channels;

    // Calculate means
    double sum1 = 0.0;
    double sum2 = 0.0;
    for (size_t i = 0; i < n; i++) {
        sum1 += img1->data[i];
        sum2 += img2->data[i];
    }
    const double mu1 = sum1 / (double)n;
    const double mu2 = sum2 / (double)n;

    // Calculate variances and covariance
    double var1 = 0.0;
    double var2 = 0.0;
    double cov = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d1 = img1->data[i] - mu1;
        double d2 = img2->data[i] - mu2;
        var1 += d1 * d1;
        var2 += d2 * d2;
        cov += d1 * d2;
    }
    // Use population variance (divide by n, not n-1)
    var1 /= (double)n;
    var2 /= (double)n;
    cov /= (double)n;

    // Calculate SSIM
    const double numerator = (2.0 * mu1 * mu2 + C1) * (2.0 * cov + C2);
    const double denominator = (mu1 * mu1 + mu2 * mu2 + C1) * (var1 + var2 + C2);

    if (denominator == 0.0) {
        // Both images are constant and identical
        return 1.0f;
    }

    return (float)(numerator / denominator);
}

//
// Video I/O implementation
//

#ifdef LLAMA_FFMPEG

struct llama_video_ctx {
    AVFormatContext * format_ctx;
    AVCodecContext  * codec_ctx;
    int               video_stream_idx;
    AVFrame         * frame;
    AVFrame         * frame_rgb;
    AVPacket        * packet;
    struct SwsContext * sws_ctx;
    uint8_t         * rgb_buffer;
    int64_t           frame_count;
    double            fps;
    double            duration;
    bool              eof;
    bool draining = false;   // EOF reached: the decoder is being drained of buffered frames
};

struct llama_video_writer_ctx {
    AVFormatContext * format_ctx;
    AVCodecContext  * codec_ctx;
    AVStream        * stream;
    AVFrame         * frame;
    AVPacket        * packet;
    struct SwsContext * sws_ctx;
    int64_t           frame_number;
    int               width;
    int               height;

    // ---- audio (all null / zero on the video-only path) --------------------
    AVCodecContext  * a_codec_ctx;
    AVStream        * a_stream;
    AVFrame         * a_frame;
    AVPacket        * a_packet;
    struct SwrContext * swr_ctx;
    AVAudioFifo     * a_fifo;
    int64_t           a_next_pts;      // in a_codec_ctx->time_base (1/rate)
    int               a_in_rate;
    int               a_in_channels;
    bool              has_audio;
};

bool llama_video_available(void) {
    return true;
}

struct llama_video_ctx * llama_video_open(const char * path) {
    if (path == nullptr) {
        LLAMA_LOG_ERROR("%s: path is NULL\n", __func__);
        return nullptr;
    }

    struct llama_video_ctx * ctx = new llama_video_ctx();
    memset(ctx, 0, sizeof(*ctx));
    ctx->video_stream_idx = -1;

    // Open input file
    if (avformat_open_input(&ctx->format_ctx, path, nullptr, nullptr) < 0) {
        LLAMA_LOG_ERROR("%s: failed to open video file '%s'\n", __func__, path);
        delete ctx;
        return nullptr;
    }

    // Find stream info
    if (avformat_find_stream_info(ctx->format_ctx, nullptr) < 0) {
        LLAMA_LOG_ERROR("%s: failed to find stream info\n", __func__);
        avformat_close_input(&ctx->format_ctx);
        delete ctx;
        return nullptr;
    }

    // Find video stream
    for (unsigned int i = 0; i < ctx->format_ctx->nb_streams; i++) {
        if (ctx->format_ctx->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) {
            ctx->video_stream_idx = i;
            break;
        }
    }

    if (ctx->video_stream_idx < 0) {
        LLAMA_LOG_ERROR("%s: no video stream found\n", __func__);
        avformat_close_input(&ctx->format_ctx);
        delete ctx;
        return nullptr;
    }

    AVStream * video_stream = ctx->format_ctx->streams[ctx->video_stream_idx];
    AVCodecParameters * codecpar = video_stream->codecpar;

    // Find decoder
    const AVCodec * codec = avcodec_find_decoder(codecpar->codec_id);
    if (codec == nullptr) {
        LLAMA_LOG_ERROR("%s: unsupported codec\n", __func__);
        avformat_close_input(&ctx->format_ctx);
        delete ctx;
        return nullptr;
    }

    // Create codec context
    ctx->codec_ctx = avcodec_alloc_context3(codec);
    if (ctx->codec_ctx == nullptr) {
        LLAMA_LOG_ERROR("%s: failed to allocate codec context\n", __func__);
        avformat_close_input(&ctx->format_ctx);
        delete ctx;
        return nullptr;
    }

    if (avcodec_parameters_to_context(ctx->codec_ctx, codecpar) < 0) {
        LLAMA_LOG_ERROR("%s: failed to copy codec parameters\n", __func__);
        avcodec_free_context(&ctx->codec_ctx);
        avformat_close_input(&ctx->format_ctx);
        delete ctx;
        return nullptr;
    }

    // Open codec
    if (avcodec_open2(ctx->codec_ctx, codec, nullptr) < 0) {
        LLAMA_LOG_ERROR("%s: failed to open codec\n", __func__);
        avcodec_free_context(&ctx->codec_ctx);
        avformat_close_input(&ctx->format_ctx);
        delete ctx;
        return nullptr;
    }

    // Allocate frames
    ctx->frame = av_frame_alloc();
    ctx->frame_rgb = av_frame_alloc();
    ctx->packet = av_packet_alloc();

    if (ctx->frame == nullptr || ctx->frame_rgb == nullptr || ctx->packet == nullptr) {
        LLAMA_LOG_ERROR("%s: failed to allocate frames/packet\n", __func__);
        llama_video_close(ctx);
        return nullptr;
    }

    // Setup RGB conversion
    int width = ctx->codec_ctx->width;
    int height = ctx->codec_ctx->height;

    int buffer_size = av_image_get_buffer_size(AV_PIX_FMT_RGB24, width, height, 1);
    ctx->rgb_buffer = (uint8_t *)av_malloc(buffer_size);

    if (ctx->rgb_buffer == nullptr) {
        LLAMA_LOG_ERROR("%s: failed to allocate RGB buffer\n", __func__);
        llama_video_close(ctx);
        return nullptr;
    }

    av_image_fill_arrays(ctx->frame_rgb->data, ctx->frame_rgb->linesize,
                         ctx->rgb_buffer, AV_PIX_FMT_RGB24, width, height, 1);

    ctx->sws_ctx = sws_getContext(
        width, height, ctx->codec_ctx->pix_fmt,
        width, height, AV_PIX_FMT_RGB24,
        SWS_BILINEAR, nullptr, nullptr, nullptr);

    if (ctx->sws_ctx == nullptr) {
        LLAMA_LOG_ERROR("%s: failed to create sws context\n", __func__);
        llama_video_close(ctx);
        return nullptr;
    }

    // Calculate metadata
    AVRational frame_rate = av_guess_frame_rate(ctx->format_ctx, video_stream, nullptr);
    ctx->fps = (frame_rate.num > 0 && frame_rate.den > 0)
        ? (double)frame_rate.num / frame_rate.den : 30.0;

    if (video_stream->nb_frames > 0) {
        ctx->frame_count = video_stream->nb_frames;
    } else if (ctx->format_ctx->duration > 0) {
        ctx->frame_count = (int64_t)(ctx->format_ctx->duration / AV_TIME_BASE * ctx->fps);
    } else {
        ctx->frame_count = -1;
    }

    ctx->duration = (ctx->format_ctx->duration > 0)
        ? ctx->format_ctx->duration / (double)AV_TIME_BASE : -1.0;

    LLAMA_LOG_DEBUG("%s: opened video '%s' (%dx%d, %.2f fps, %" PRId64 " frames)\n",
                         __func__, path, width, height, ctx->fps, ctx->frame_count);

    return ctx;
}

int llama_video_get_width(const struct llama_video_ctx * ctx) {
    return (ctx != nullptr && ctx->codec_ctx != nullptr) ? ctx->codec_ctx->width : 0;
}

int llama_video_get_height(const struct llama_video_ctx * ctx) {
    return (ctx != nullptr && ctx->codec_ctx != nullptr) ? ctx->codec_ctx->height : 0;
}

double llama_video_get_fps(const struct llama_video_ctx * ctx) {
    return (ctx != nullptr) ? ctx->fps : 0.0;
}

int64_t llama_video_get_frame_count(const struct llama_video_ctx * ctx) {
    return (ctx != nullptr) ? ctx->frame_count : 0;
}

double llama_video_get_duration(const struct llama_video_ctx * ctx) {
    return (ctx != nullptr) ? ctx->duration : 0.0;
}

struct llama_image llama_video_read_frame(struct llama_video_ctx * ctx) {
    struct llama_image image = {0, 0, 0, LLAMA_PIXEL_FORMAT_UNKNOWN, nullptr};

    if (ctx == nullptr || ctx->eof) {
        return image;
    }

    while (true) {
        // DRAIN THE DECODER AT END OF STREAM. An H.264 decoder holds frames
        // back (reorder delay, B-frame lookahead), and returning at the
        // container's EOF without the flush handshake (a NULL packet, then
        // receive until EOF) dropped the last two frames of every clip this
        // reader opened: test-media-mux read 22 of 24 frames back from the
        // writer's own output. The writer flushes its encoder on close; the
        // reader now flushes its decoder to match.
        if (!ctx->draining) {
            int ret = av_read_frame(ctx->format_ctx, ctx->packet);
            if (ret < 0) {
                if (ret != AVERROR_EOF) {
                    return image;
                }
                ctx->draining = true;
                avcodec_send_packet(ctx->codec_ctx, nullptr);
            } else {
                if (ctx->packet->stream_index != ctx->video_stream_idx) {
                    av_packet_unref(ctx->packet);
                    continue;
                }
                ret = avcodec_send_packet(ctx->codec_ctx, ctx->packet);
                av_packet_unref(ctx->packet);
                if (ret < 0) {
                    LLAMA_LOG_ERROR("%s: error sending packet for decoding\n", __func__);
                    return image;
                }
            }
        }

        int ret = avcodec_receive_frame(ctx->codec_ctx, ctx->frame);
        if (ret == AVERROR(EAGAIN)) {
            continue;
        }
        if (ret == AVERROR_EOF) {
            ctx->eof = true;
            return image;
        }
        if (ret < 0) {
            LLAMA_LOG_ERROR("%s: error receiving frame\n", __func__);
            return image;
        }

        // Convert to RGB
        sws_scale(ctx->sws_ctx,
                  ctx->frame->data, ctx->frame->linesize, 0, ctx->codec_ctx->height,
                  ctx->frame_rgb->data, ctx->frame_rgb->linesize);

        // Create image from RGB data
        int width = ctx->codec_ctx->width;
        int height = ctx->codec_ctx->height;

        image.width = width;
        image.height = height;
        image.channels = 3;
        image.format = LLAMA_PIXEL_FORMAT_RGB;
        image.data = (unsigned char *)malloc(width * height * 3);

        if (image.data == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate image data\n", __func__);
            image.width = 0;
            image.height = 0;
            image.channels = 0;
            return image;
        }

        // Copy row by row (handle stride)
        for (int y = 0; y < height; y++) {
            memcpy(image.data + y * width * 3,
                   ctx->frame_rgb->data[0] + y * ctx->frame_rgb->linesize[0],
                   width * 3);
        }

        return image;
    }
}

bool llama_video_seek(struct llama_video_ctx * ctx, int64_t frame_number) {
    if (ctx == nullptr) {
        return false;
    }

    AVStream * stream = ctx->format_ctx->streams[ctx->video_stream_idx];

    // Convert frame number to timestamp
    int64_t timestamp = (int64_t)(frame_number * AV_TIME_BASE / ctx->fps);

    int ret = av_seek_frame(ctx->format_ctx, -1, timestamp, AVSEEK_FLAG_BACKWARD);
    if (ret < 0) {
        LLAMA_LOG_ERROR("%s: seek failed\n", __func__);
        return false;
    }

    avcodec_flush_buffers(ctx->codec_ctx);
    ctx->draining = false;
    ctx->eof = false;

    return true;
}

void llama_video_close(struct llama_video_ctx * ctx) {
    if (ctx == nullptr) {
        return;
    }

    if (ctx->sws_ctx != nullptr) {
        sws_freeContext(ctx->sws_ctx);
    }
    if (ctx->rgb_buffer != nullptr) {
        av_free(ctx->rgb_buffer);
    }
    if (ctx->packet != nullptr) {
        av_packet_free(&ctx->packet);
    }
    if (ctx->frame_rgb != nullptr) {
        av_frame_free(&ctx->frame_rgb);
    }
    if (ctx->frame != nullptr) {
        av_frame_free(&ctx->frame);
    }
    if (ctx->codec_ctx != nullptr) {
        avcodec_free_context(&ctx->codec_ctx);
    }
    if (ctx->format_ctx != nullptr) {
        avformat_close_input(&ctx->format_ctx);
    }

    delete ctx;
}

// Add an AAC stream to a writer whose container header has NOT been written yet.
//
// Returns false having freed whatever it allocated, leaving `ctx` exactly as it
// found it, so the caller can carry on and produce a video-only container. The
// audio is the optional half; the picture is not.
static bool wr_open_audio_stream(struct llama_video_writer_ctx * ctx,
                                 int sample_rate, int channels) {
    const AVCodec * a_codec = avcodec_find_encoder(AV_CODEC_ID_AAC);
    if (a_codec == nullptr) {
        LLAMA_LOG_WARN("%s: no AAC encoder in this FFmpeg build; container will be silent\n",
                            __func__);
        return false;
    }

    ctx->a_stream = avformat_new_stream(ctx->format_ctx, nullptr);
    if (ctx->a_stream == nullptr) {
        LLAMA_LOG_WARN("%s: failed to create audio stream\n", __func__);
        return false;
    }

    ctx->a_codec_ctx = avcodec_alloc_context3(a_codec);
    if (ctx->a_codec_ctx == nullptr) {
        LLAMA_LOG_WARN("%s: failed to allocate audio codec context\n", __func__);
        return false;
    }

    // The encoder's own declared capabilities decide the internal format, not a
    // guess: the native AAC encoder wants planar float, but asking it rather
    // than hardcoding AV_SAMPLE_FMT_FLTP is what keeps this working if the
    // build resolves AV_CODEC_ID_AAC to libfdk_aac (S16) instead.
    enum AVSampleFormat a_fmt = AV_SAMPLE_FMT_FLTP;
    {
        const enum AVSampleFormat * fmts = nullptr;
#if LIBAVCODEC_VERSION_INT >= AV_VERSION_INT(61, 13, 100)
        int n_fmts = 0;
        if (avcodec_get_supported_config(nullptr, a_codec, AV_CODEC_CONFIG_SAMPLE_FORMAT,
                                         0, (const void **) &fmts, &n_fmts) < 0) {
            fmts = nullptr;
        }
#else
        fmts = a_codec->sample_fmts;
#endif
        if (fmts != nullptr && fmts[0] != AV_SAMPLE_FMT_NONE) {
            a_fmt = fmts[0];
        }
    }

    ctx->a_codec_ctx->sample_fmt  = a_fmt;
    ctx->a_codec_ctx->sample_rate = sample_rate;
    ctx->a_codec_ctx->bit_rate    = 192000;
    av_channel_layout_default(&ctx->a_codec_ctx->ch_layout, channels);
    ctx->a_codec_ctx->time_base   = (AVRational){1, sample_rate};
    ctx->a_stream->time_base      = ctx->a_codec_ctx->time_base;

    if (ctx->format_ctx->oformat->flags & AVFMT_GLOBALHEADER) {
        ctx->a_codec_ctx->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    }

    int ret = avcodec_open2(ctx->a_codec_ctx, a_codec, nullptr);
    if (ret < 0) {
        LLAMA_LOG_WARN("%s: failed to open AAC encoder at %d Hz / %d ch\n",
                            __func__, sample_rate, channels);
        return false;
    }

    ret = avcodec_parameters_from_context(ctx->a_stream->codecpar, ctx->a_codec_ctx);
    if (ret < 0) {
        LLAMA_LOG_WARN("%s: failed to copy audio codec parameters\n", __func__);
        return false;
    }

    // Interleaved float in (that is what the decode chain hands us) -> whatever
    // the encoder wanted. Same rate on both sides, so this is a layout change
    // and not a resample; swresample is used anyway because it is the piece
    // that would absorb a rate change if the decoder's rate ever moved.
    AVChannelLayout in_layout;
    av_channel_layout_default(&in_layout, channels);
    ret = swr_alloc_set_opts2(&ctx->swr_ctx,
                              &ctx->a_codec_ctx->ch_layout, a_fmt, sample_rate,
                              &in_layout, AV_SAMPLE_FMT_FLT, sample_rate,
                              0, nullptr);
    av_channel_layout_uninit(&in_layout);
    if (ret < 0 || ctx->swr_ctx == nullptr || swr_init(ctx->swr_ctx) < 0) {
        LLAMA_LOG_WARN("%s: failed to initialise the resampler\n", __func__);
        return false;
    }

    // AAC wants exactly frame_size samples per call. The caller hands us the
    // whole track in one go, or in arbitrary chunks; the FIFO is what decouples
    // those two block sizes.
    ctx->a_fifo = av_audio_fifo_alloc(a_fmt, channels, 1);
    if (ctx->a_fifo == nullptr) {
        LLAMA_LOG_WARN("%s: failed to allocate the audio FIFO\n", __func__);
        return false;
    }

    ctx->a_frame = av_frame_alloc();
    ctx->a_packet = av_packet_alloc();
    if (ctx->a_frame == nullptr || ctx->a_packet == nullptr) {
        LLAMA_LOG_WARN("%s: failed to allocate audio frame/packet\n", __func__);
        return false;
    }
    ctx->a_frame->format      = a_fmt;
    ctx->a_frame->sample_rate = sample_rate;
    ctx->a_frame->nb_samples  = ctx->a_codec_ctx->frame_size > 0
                                ? ctx->a_codec_ctx->frame_size : 1024;
    if (av_channel_layout_copy(&ctx->a_frame->ch_layout, &ctx->a_codec_ctx->ch_layout) < 0 ||
        av_frame_get_buffer(ctx->a_frame, 0) < 0) {
        LLAMA_LOG_WARN("%s: failed to allocate the audio frame buffer\n", __func__);
        return false;
    }

    ctx->a_in_rate     = sample_rate;
    ctx->a_in_channels = channels;
    ctx->has_audio     = true;
    return true;
}

// Encode and mux whole frames out of the FIFO. `drain` empties it, zero-padding
// the final short frame; otherwise only complete frames are taken.
static bool wr_drain_audio(struct llama_video_writer_ctx * ctx, bool drain) {
    if (!ctx->has_audio) { return true; }

    const int fsize = ctx->a_frame->nb_samples;

    while (true) {
        const int avail = av_audio_fifo_size(ctx->a_fifo);
        if (avail <= 0) { break; }
        if (avail < fsize && !drain) { break; }

        const int take = avail < fsize ? avail : fsize;

        if (av_frame_make_writable(ctx->a_frame) < 0) { return false; }
        if (take < fsize) {
            // Zero the tail so the padding is silence and not whatever the
            // previous frame left in the buffer.
            av_samples_set_silence(ctx->a_frame->data, 0, fsize,
                                   ctx->a_frame->ch_layout.nb_channels,
                                   (enum AVSampleFormat) ctx->a_frame->format);
        }
        if (av_audio_fifo_read(ctx->a_fifo, (void **) ctx->a_frame->data, take) < take) {
            return false;
        }
        ctx->a_frame->pts = ctx->a_next_pts;
        ctx->a_next_pts += fsize;

        int ret = avcodec_send_frame(ctx->a_codec_ctx, ctx->a_frame);
        if (ret < 0) { return false; }
        while (ret >= 0) {
            ret = avcodec_receive_packet(ctx->a_codec_ctx, ctx->a_packet);
            if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) { break; }
            if (ret < 0) { return false; }
            av_packet_rescale_ts(ctx->a_packet, ctx->a_codec_ctx->time_base,
                                 ctx->a_stream->time_base);
            ctx->a_packet->stream_index = ctx->a_stream->index;
            const int wret = av_interleaved_write_frame(ctx->format_ctx, ctx->a_packet);
            av_packet_unref(ctx->a_packet);
            if (wret < 0) { return false; }
        }
    }
    return true;
}

bool llama_video_write_audio(
        struct llama_video_writer_ctx * ctx,
        const float                        * pcm,
        int                                  n_frames) {

    if (ctx == nullptr || pcm == nullptr || n_frames <= 0) {
        return false;
    }
    if (!ctx->has_audio) {
        LLAMA_LOG_ERROR("%s: this writer has no audio stream -- open it with "
                             "llama_video_write_open_av\n", __func__);
        return false;
    }

    const int ch = ctx->a_in_channels;
    const uint8_t * in[1] = { (const uint8_t *) pcm };

    // swr may hold samples back; ask it how many will actually come out.
    const int64_t want = swr_get_delay(ctx->swr_ctx, ctx->a_in_rate) + n_frames;

    uint8_t ** conv = nullptr;
    if (av_samples_alloc_array_and_samples(&conv, nullptr, ch, (int) want,
                                           (enum AVSampleFormat) ctx->a_frame->format, 0) < 0) {
        return false;
    }

    const int got = swr_convert(ctx->swr_ctx, conv, (int) want, in, n_frames);
    bool ok = got >= 0;
    if (ok && got > 0) {
        ok = av_audio_fifo_realloc(ctx->a_fifo, av_audio_fifo_size(ctx->a_fifo) + got) >= 0 &&
             av_audio_fifo_write(ctx->a_fifo, (void **) conv, got) == got;
    }

    if (conv != nullptr) {
        av_freep(&conv[0]);
        av_freep(&conv);
    }
    if (!ok) { return false; }

    return wr_drain_audio(ctx, false);
}

bool llama_video_writer_has_audio(const struct llama_video_writer_ctx * ctx) {
    return ctx != nullptr && ctx->has_audio;
}

struct llama_video_writer_ctx * llama_video_write_open(
        const char * path,
        int          width,
        int          height,
        double       fps,
        const char * codec_name,
        int          bitrate) {
    return llama_video_write_open_av(path, width, height, fps, codec_name, bitrate, 0, 0);
}

struct llama_video_writer_ctx * llama_video_write_open_av(
        const char * path,
        int          width,
        int          height,
        double       fps,
        const char * codec_name,
        int          bitrate,
        int          audio_sample_rate,
        int          audio_channels) {

    if (path == nullptr || width <= 0 || height <= 0 || fps <= 0) {
        LLAMA_LOG_ERROR("%s: invalid parameters\n", __func__);
        return nullptr;
    }

    struct llama_video_writer_ctx * ctx = new llama_video_writer_ctx();
    memset(ctx, 0, sizeof(*ctx));
    ctx->width = width;
    ctx->height = height;

    // Allocate output format context
    int ret = avformat_alloc_output_context2(&ctx->format_ctx, nullptr, nullptr, path);
    if (ret < 0 || ctx->format_ctx == nullptr) {
        LLAMA_LOG_ERROR("%s: failed to allocate output context\n", __func__);
        delete ctx;
        return nullptr;
    }

    // Find encoder
    // ---- the encoder, and HOW it is asked to spend bits ----------------------
    //
    // Until 2026-09-14 this opened libx264 with nothing but `bit_rate` set:
    // one-pass average-bitrate at 4 Mbps (the export default) or W*H*4 b/s,
    // whatever the content, whatever the resolution. libx264's ABR mode with
    // no preset and no tune is the encoder's worst look: it spends the same
    // bits on a static frame and a frame of generated texture, and a 768x512
    // diffusion clip at 4 Mbps came back visibly blocked and smeared against
    // the PNG frames of the same render. Bitrate is a DELIVERY constraint; a
    // render that will be inspected frame by frame wants a QUALITY target.
    //
    // So: an explicit `bitrate` > 0 is still honoured as ABR (a caller who
    // asked for a rate gets that rate); otherwise the encoder is driven by a
    // constant-quality knob (x264 crf / NVENC cq), default 17, which is
    // "visually lossless" territory for h264 and costs whatever it costs.
    //
    // Codec order: `codec_name` if given; LLAMA_VIDEO_CODEC if set; else
    // h264_nvenc when the build and the box can open it (the CUDA host has
    // libnvidia-encode and the decode already lives there), falling back to
    // the container's default H.264 encoder (libx264). A candidate that fails
    // to OPEN is skipped, not fatal: h264_nvenc is present in libavcodec on
    // every box and fails at open on the ones without an NVIDIA card.
    // LLAMA_MEDIA_AVLOG=1 lets libav's own diagnostics through (the mux
    // layer's "non monotonically increasing dts" and the like are otherwise
    // folded into a bare EINVAL by the time they reach this file).
    if (const char * lv = getenv("LLAMA_MEDIA_AVLOG")) {
        if (lv[0] && lv[0] != '0') { av_log_set_level(AV_LOG_VERBOSE); }
    }
    const char * env_codec  = getenv("LLAMA_VIDEO_CODEC");
    const char * env_crf    = getenv("LLAMA_VIDEO_CRF");
    const char * env_preset = getenv("LLAMA_VIDEO_PRESET");
    const int    crf        = (env_crf && env_crf[0]) ? atoi(env_crf) : 17;

    std::vector<const AVCodec *> candidates;
    auto push_named = [&](const char * name) {
        if (name == nullptr || name[0] == '\0') { return; }
        const AVCodec * c = avcodec_find_encoder_by_name(name);
        if (c != nullptr) { candidates.push_back(c); }
        else { LLAMA_LOG_WARN("%s: no encoder named '%s' in this libavcodec\n", __func__, name); }
    };
    // h264_nvenc is tried on EVERY open, not memoised: a refusal can be about
    // the clip, not the box (NVENC will not open a 64x64 frame, and the mux
    // test's tiny clips are exactly that), so "refused once" must not turn
    // into "never again" for the 768x512 render that follows. A failed open
    // costs microseconds. The warning is logged once per process.
    static bool nvenc_warned_here = false;
    push_named(codec_name);
    if (candidates.empty()) { push_named(env_codec); }
    if (candidates.empty()) { push_named("h264_nvenc"); }
    if (const AVCodec * c = avcodec_find_encoder(ctx->format_ctx->oformat->video_codec)) { candidates.push_back(c); }
    if (const AVCodec * c = avcodec_find_encoder(AV_CODEC_ID_H264)) { candidates.push_back(c); }
    if (candidates.empty()) {
        LLAMA_LOG_ERROR("%s: no suitable encoder found\n", __func__);
        avformat_free_context(ctx->format_ctx);
        delete ctx;
        return nullptr;
    }

    ctx->stream = avformat_new_stream(ctx->format_ctx, nullptr);
    if (ctx->stream == nullptr) {
        LLAMA_LOG_ERROR("%s: failed to create stream\n", __func__);
        avformat_free_context(ctx->format_ctx);
        delete ctx;
        return nullptr;
    }

    const AVCodec * opened = nullptr;
    for (const AVCodec * codec : candidates) {
        AVCodecContext * cc = avcodec_alloc_context3(codec);
        if (cc == nullptr) { continue; }
        cc->width     = width;
        cc->height    = height;
        // ONE FRAME = ONE TICK of the codec clock. The writer used to stamp
        // pts in steps of 1000 on a 1/(fps*1000) clock. libavcodec's NVENC
        // wrapper derives a B-frame's dts as "the earlier frame's pts minus
        // the reorder delay IN FRAMES", i.e. it assumes each frame advances
        // pts by one tick, so it subtracted 3 where 3000 were owed and the
        // mp4 muxer refused the first B-frame: "pts (1000) < dts (2997)",
        // frame 17 of every clip. libx264 keeps its own dts and never
        // noticed. The codec clock is now 1/fps (1000/(fps*1000) reduced,
        // which is exact for 23.976 and friends) with pts = frame index; the
        // stream keeps its 1/(fps*1000) clock and the packet rescale below
        // converts, so durations and the audio clock are unchanged.
        cc->time_base = (AVRational){1000, (int)(fps * 1000)};
        av_reduce(&cc->time_base.num, &cc->time_base.den, cc->time_base.num, cc->time_base.den, INT_MAX);
        cc->framerate = (AVRational){(int)(fps * 1000), 1000};
        cc->gop_size  = 12;
        cc->pix_fmt   = AV_PIX_FMT_YUV420P;
        if (ctx->format_ctx->oformat->flags & AVFMT_GLOBALHEADER) {
            cc->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
        }

        const bool is_nvenc = strstr(codec->name, "nvenc") != nullptr;
        const bool is_x264  = strcmp(codec->name, "libx264") == 0;
        if (bitrate > 0) {
            cc->bit_rate = bitrate;
        } else if (is_nvenc) {
            // Constant QP, not VBR+cq: NVENC's `cq` is its own scale (cq 17
            // measured 30.2 dB mean / 25.2 dB min on the mux test's textured
            // clip where x264 crf 17 gives 36.5 / 35.4), while a fixed QP of
            // 17 is the same quantiser x264 lands on at that crf and reads
            // the same to the eye. Bits are unbounded either way; that is
            // the point of a quality target.
            av_opt_set    (cc->priv_data, "preset", env_preset && env_preset[0] ? env_preset : "p5", 0);
            av_opt_set    (cc->priv_data, "tune",   "hq",      0);
            av_opt_set    (cc->priv_data, "rc",     "constqp", 0);
            av_opt_set_int(cc->priv_data, "qp",     crf,       0);
            cc->bit_rate = 0;
        } else if (is_x264) {
            av_opt_set    (cc->priv_data, "preset", env_preset && env_preset[0] ? env_preset : "medium", 0);
            av_opt_set_int(cc->priv_data, "crf",    crf, 0);
            cc->bit_rate = 0;
        } else {
            cc->bit_rate = (int64_t) width * height * 4;
        }

        const int open_ret = avcodec_open2(cc, codec, nullptr);
        if (open_ret < 0) {
            char eb[AV_ERROR_MAX_STRING_SIZE] = {0};
            av_strerror(open_ret, eb, sizeof(eb));
            if (!is_nvenc || !nvenc_warned_here) {
                LLAMA_LOG_WARN("%s: encoder '%s' would not open for %dx%d (%s); trying the next one\n",
                                    __func__, codec->name, width, height, eb);
            }
            if (is_nvenc) { nvenc_warned_here = true; }
            avcodec_free_context(&cc);
            continue;
        }
        ctx->codec_ctx = cc;
        opened = codec;
        break;
    }
    if (opened == nullptr) {
        LLAMA_LOG_ERROR("%s: no H.264 encoder could be opened\n", __func__);
        avformat_free_context(ctx->format_ctx);
        delete ctx;
        return nullptr;
    }
    ctx->stream->time_base = (AVRational){1, (int)(fps * 1000)};
    LLAMA_LOG_INFO("%s: encoder %s, %s\n", __func__, opened->name,
                        bitrate > 0 ? "average-bitrate as requested" : "constant quality");

    ret = avcodec_parameters_from_context(ctx->stream->codecpar, ctx->codec_ctx);
    if (ret < 0) {
        LLAMA_LOG_ERROR("%s: failed to copy codec parameters to stream\n", __func__);
        llama_video_write_close(ctx);
        return nullptr;
    }

    // Allocate frame
    ctx->frame = av_frame_alloc();
    if (ctx->frame == nullptr) {
        LLAMA_LOG_ERROR("%s: failed to allocate frame\n", __func__);
        llama_video_write_close(ctx);
        return nullptr;
    }

    ctx->frame->format = ctx->codec_ctx->pix_fmt;
    ctx->frame->width = width;
    ctx->frame->height = height;

    ret = av_frame_get_buffer(ctx->frame, 0);
    if (ret < 0) {
        LLAMA_LOG_ERROR("%s: failed to allocate frame buffer\n", __func__);
        llama_video_write_close(ctx);
        return nullptr;
    }

    // Allocate packet
    ctx->packet = av_packet_alloc();
    if (ctx->packet == nullptr) {
        LLAMA_LOG_ERROR("%s: failed to allocate packet\n", __func__);
        llama_video_write_close(ctx);
        return nullptr;
    }

    // Setup RGB to YUV conversion
    ctx->sws_ctx = sws_getContext(
        width, height, AV_PIX_FMT_RGB24,
        width, height, AV_PIX_FMT_YUV420P,
        SWS_BILINEAR, nullptr, nullptr, nullptr);

    if (ctx->sws_ctx == nullptr) {
        LLAMA_LOG_ERROR("%s: failed to create sws context\n", __func__);
        llama_video_write_close(ctx);
        return nullptr;
    }

    // AUDIO, if asked for. Must happen before avformat_write_header, because a
    // stream added after the header is written is not in the container.
    if (audio_sample_rate > 0 && audio_channels > 0) {
        if (!wr_open_audio_stream(ctx, audio_sample_rate, audio_channels)) {
            // Half-built audio state is torn down by write_close; what matters
            // here is that has_audio stays false, which is the single fact
            // callers (and the server's audio_in_container) read.
            ctx->has_audio = false;
            LLAMA_LOG_WARN("%s: audio was requested but no audio stream could be created; "
                                "'%s' will be video-only\n", __func__, path);
        }
    }

    // Open output file
    if (!(ctx->format_ctx->oformat->flags & AVFMT_NOFILE)) {
        ret = avio_open(&ctx->format_ctx->pb, path, AVIO_FLAG_WRITE);
        if (ret < 0) {
            LLAMA_LOG_ERROR("%s: failed to open output file '%s'\n", __func__, path);
            llama_video_write_close(ctx);
            return nullptr;
        }
    }

    // Write header
    ret = avformat_write_header(ctx->format_ctx, nullptr);
    if (ret < 0) {
        LLAMA_LOG_ERROR("%s: failed to write header\n", __func__);
        llama_video_write_close(ctx);
        return nullptr;
    }

    LLAMA_LOG_DEBUG("%s: opened video writer '%s' (%dx%d, %.2f fps, audio %s)\n",
                         __func__, path, width, height, fps,
                         ctx->has_audio ? "yes" : "no");

    return ctx;
}

bool llama_video_write(
        struct llama_video_writer_ctx * ctx,
        const struct llama_image      * frame) {

    if (ctx == nullptr || frame == nullptr || frame->data == nullptr) {
        return false;
    }

    if (frame->width != ctx->width || frame->height != ctx->height) {
        LLAMA_LOG_ERROR("%s: frame size mismatch (%dx%d vs %dx%d)\n",
                             __func__, frame->width, frame->height, ctx->width, ctx->height);
        return false;
    }

    // Validate channel count - we expect RGB (3 channels) for video encoding
    if (frame->channels != 3) {
        LLAMA_LOG_ERROR("%s: expected RGB (3 channels), got %d channels\n",
                             __func__, frame->channels);
        return false;
    }

    int ret = av_frame_make_writable(ctx->frame);
    if (ret < 0) {
        LLAMA_LOG_ERROR("%s: failed to make frame writable\n", __func__);
        return false;
    }

    // Convert RGB to YUV
    const uint8_t * src_data[1] = { frame->data };
    int src_linesize[1] = { frame->width * frame->channels };

    sws_scale(ctx->sws_ctx,
              src_data, src_linesize, 0, ctx->height,
              ctx->frame->data, ctx->frame->linesize);

    // THE VIDEO TIME BASE IS 1/(fps*1000), NOT 1/fps.
    //
    // It is set that way a few hundred lines up so a fractional fps (23.976,
    // 29.97) is representable exactly. One frame is therefore 1000 ticks, and
    // this used to advance by 1. Every mp4 this writer has ever produced
    // declared `r_frame_rate=24000/1` and a duration of 0.001 s for 25 frames:
    // a 24000 fps video that is over before it starts. Nothing caught it
    // because a video-only container with an absurd frame rate still opens,
    // still reports the right frame COUNT, and still yields the right pixels
    // frame by frame -- the defect is only in the clock.
    //
    // Muxing audio is what made it visible: a 1.024 s audio stream beside a
    // 0.001 s video stream is not a synchronised container. Fixed here rather
    // than by changing the time base, so the fractional-fps property the time
    // base was chosen for is kept.
    ctx->frame->pts = ctx->frame_number++;   // one tick per frame, see the time_base note in open

    // Encode frame
    ret = avcodec_send_frame(ctx->codec_ctx, ctx->frame);
    if (ret < 0) {
        char eb[AV_ERROR_MAX_STRING_SIZE] = {0};
        av_strerror(ret, eb, sizeof(eb));
        LLAMA_LOG_ERROR("%s: error sending frame %lld for encoding (%s)\n", __func__,
                             (long long) ctx->frame_number - 1, eb);
        return false;
    }

    while (ret >= 0) {
        ret = avcodec_receive_packet(ctx->codec_ctx, ctx->packet);
        if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) {
            break;
        }
        if (ret < 0) {
            LLAMA_LOG_ERROR("%s: error encoding frame\n", __func__);
            return false;
        }

        // Every frame lasts one codec tick. Without a duration on the packet
        // the mp4 muxer gives the LAST frame none, the container's duration
        // comes out (N-1)/fps, and a player or ffmpeg at constant frame rate
        // drops that frame: a 25-frame render decoded to 24 (avg_frame_rate
        // 25/1 against r_frame_rate 24/1).
        if (ctx->packet->duration <= 0) { ctx->packet->duration = 1; }
        av_packet_rescale_ts(ctx->packet, ctx->codec_ctx->time_base, ctx->stream->time_base);
        ctx->packet->stream_index = ctx->stream->index;

        ret = av_interleaved_write_frame(ctx->format_ctx, ctx->packet);
        av_packet_unref(ctx->packet);

        if (ret < 0) {
            char eb[AV_ERROR_MAX_STRING_SIZE] = {0};
            av_strerror(ret, eb, sizeof(eb));
            LLAMA_LOG_ERROR("%s: error writing frame %lld (%s)\n", __func__,
                                 (long long) ctx->frame_number - 1, eb);
            return false;
        }
    }

    return true;
}

void llama_video_write_close(struct llama_video_writer_ctx * ctx) {
    if (ctx == nullptr) {
        return;
    }

    // Flush the AUDIO encoder first, so its packets are still interleaved into
    // the same container before the trailer goes down. Draining after
    // av_write_trailer would silently drop the tail of the track.
    if (ctx->has_audio && ctx->format_ctx != nullptr) {
        // Anything swresample is still holding, then the FIFO, padding the last
        // short frame.
        uint8_t ** conv = nullptr;
        const int64_t left = swr_get_delay(ctx->swr_ctx, ctx->a_in_rate);
        if (left > 0 &&
            av_samples_alloc_array_and_samples(&conv, nullptr, ctx->a_in_channels, (int) left,
                                               (enum AVSampleFormat) ctx->a_frame->format, 0) >= 0) {
            const int got = swr_convert(ctx->swr_ctx, conv, (int) left, nullptr, 0);
            if (got > 0 &&
                av_audio_fifo_realloc(ctx->a_fifo, av_audio_fifo_size(ctx->a_fifo) + got) >= 0) {
                av_audio_fifo_write(ctx->a_fifo, (void **) conv, got);
            }
            av_freep(&conv[0]);
            av_freep(&conv);
        }
        wr_drain_audio(ctx, true);

        avcodec_send_frame(ctx->a_codec_ctx, nullptr);
        while (true) {
            const int ret = avcodec_receive_packet(ctx->a_codec_ctx, ctx->a_packet);
            if (ret < 0) { break; }
            av_packet_rescale_ts(ctx->a_packet, ctx->a_codec_ctx->time_base,
                                 ctx->a_stream->time_base);
            ctx->a_packet->stream_index = ctx->a_stream->index;
            av_interleaved_write_frame(ctx->format_ctx, ctx->a_packet);
            av_packet_unref(ctx->a_packet);
        }
    }

    // Flush encoder
    if (ctx->codec_ctx != nullptr && ctx->format_ctx != nullptr) {
        avcodec_send_frame(ctx->codec_ctx, nullptr);

        while (true) {
            int ret = avcodec_receive_packet(ctx->codec_ctx, ctx->packet);
            if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) {
                break;
            }
            if (ret >= 0) {
                if (ctx->packet->duration <= 0) { ctx->packet->duration = 1; }
                av_packet_rescale_ts(ctx->packet, ctx->codec_ctx->time_base, ctx->stream->time_base);
                ctx->packet->stream_index = ctx->stream->index;
                av_interleaved_write_frame(ctx->format_ctx, ctx->packet);
                av_packet_unref(ctx->packet);
            }
        }

        av_write_trailer(ctx->format_ctx);
    }

    if (ctx->sws_ctx != nullptr) {
        sws_freeContext(ctx->sws_ctx);
    }
    if (ctx->packet != nullptr) {
        av_packet_free(&ctx->packet);
    }
    if (ctx->frame != nullptr) {
        av_frame_free(&ctx->frame);
    }
    if (ctx->codec_ctx != nullptr) {
        avcodec_free_context(&ctx->codec_ctx);
    }
    // Audio teardown is unconditional on has_audio: wr_open_audio_stream can
    // fail halfway and leave some of these allocated, and that path must not
    // leak.
    if (ctx->a_packet != nullptr) {
        av_packet_free(&ctx->a_packet);
    }
    if (ctx->a_frame != nullptr) {
        av_frame_free(&ctx->a_frame);
    }
    if (ctx->a_fifo != nullptr) {
        av_audio_fifo_free(ctx->a_fifo);
    }
    if (ctx->swr_ctx != nullptr) {
        swr_free(&ctx->swr_ctx);
    }
    if (ctx->a_codec_ctx != nullptr) {
        avcodec_free_context(&ctx->a_codec_ctx);
    }
    if (ctx->format_ctx != nullptr) {
        if (!(ctx->format_ctx->oformat->flags & AVFMT_NOFILE) && ctx->format_ctx->pb != nullptr) {
            avio_closep(&ctx->format_ctx->pb);
        }
        avformat_free_context(ctx->format_ctx);
    }

    delete ctx;
}

#else // !LLAMA_FFMPEG

// Stub implementations when FFmpeg is not available

bool llama_video_available(void) {
    return false;
}

struct llama_video_ctx * llama_video_open(const char * path) {
    LLAMA_LOG_WARN("%s: FFmpeg support is not available\n", __func__);
    (void)path;
    return nullptr;
}

int llama_video_get_width(const struct llama_video_ctx * ctx) {
    (void)ctx;
    return 0;
}

int llama_video_get_height(const struct llama_video_ctx * ctx) {
    (void)ctx;
    return 0;
}

double llama_video_get_fps(const struct llama_video_ctx * ctx) {
    (void)ctx;
    return 0.0;
}

int64_t llama_video_get_frame_count(const struct llama_video_ctx * ctx) {
    (void)ctx;
    return 0;
}

double llama_video_get_duration(const struct llama_video_ctx * ctx) {
    (void)ctx;
    return 0.0;
}

struct llama_image llama_video_read_frame(struct llama_video_ctx * ctx) {
    (void)ctx;
    struct llama_image image = {0, 0, 0, LLAMA_PIXEL_FORMAT_UNKNOWN, nullptr};
    return image;
}

bool llama_video_seek(struct llama_video_ctx * ctx, int64_t frame_number) {
    (void)ctx;
    (void)frame_number;
    return false;
}

void llama_video_close(struct llama_video_ctx * ctx) {
    (void)ctx;
}

struct llama_video_writer_ctx * llama_video_write_open(
        const char * path,
        int          width,
        int          height,
        double       fps,
        const char * codec,
        int          bitrate) {
    LLAMA_LOG_WARN("%s: FFmpeg support is not available\n", __func__);
    (void)path;
    (void)width;
    (void)height;
    (void)fps;
    (void)codec;
    (void)bitrate;
    return nullptr;
}

struct llama_video_writer_ctx * llama_video_write_open_av(
        const char * path,
        int          width,
        int          height,
        double       fps,
        const char * codec,
        int          bitrate,
        int          audio_sample_rate,
        int          audio_channels) {
    LLAMA_LOG_WARN("%s: FFmpeg support is not available\n", __func__);
    (void)path;
    (void)width;
    (void)height;
    (void)fps;
    (void)codec;
    (void)bitrate;
    (void)audio_sample_rate;
    (void)audio_channels;
    return nullptr;
}

bool llama_video_write(
        struct llama_video_writer_ctx * ctx,
        const struct llama_image      * frame) {
    (void)ctx;
    (void)frame;
    return false;
}

bool llama_video_write_audio(
        struct llama_video_writer_ctx * ctx,
        const float                        * pcm,
        int                                  n_frames) {
    (void)ctx;
    (void)pcm;
    (void)n_frames;
    return false;
}

bool llama_video_writer_has_audio(const struct llama_video_writer_ctx * ctx) {
    (void)ctx;
    return false;
}

void llama_video_write_close(struct llama_video_writer_ctx * ctx) {
    (void)ctx;
}

#endif // LLAMA_FFMPEG
