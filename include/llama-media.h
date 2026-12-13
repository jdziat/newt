#ifndef LLAMA_MEDIA_H
#define LLAMA_MEDIA_H

#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

//
// Llama Media I/O Layer
//
// This module provides image and video I/O functionality for the Llama
// inference engine. It supports loading and saving images via stb_image, and
// optionally video I/O via FFmpeg when LLAMA_FFMPEG is enabled at compile time.
//

//
// Image formats
//

enum llama_image_format {
    LLAMA_IMAGE_FORMAT_UNKNOWN = 0,
    LLAMA_IMAGE_FORMAT_PNG     = 1,
    LLAMA_IMAGE_FORMAT_JPEG    = 2,
    LLAMA_IMAGE_FORMAT_BMP     = 3,
    LLAMA_IMAGE_FORMAT_TGA     = 4,
};

//
// Pixel formats for media data
//

enum llama_pixel_format {
    LLAMA_PIXEL_FORMAT_UNKNOWN = 0,
    LLAMA_PIXEL_FORMAT_GRAY    = 1,  // 1 channel, 8-bit grayscale
    LLAMA_PIXEL_FORMAT_GRAY_A  = 2,  // 2 channels, grayscale + alpha
    LLAMA_PIXEL_FORMAT_RGB     = 3,  // 3 channels, 8-bit RGB
    LLAMA_PIXEL_FORMAT_RGBA    = 4,  // 4 channels, 8-bit RGBA
};

//
// Image structure
//

struct llama_image {
    int width;
    int height;
    int channels;
    enum llama_pixel_format format;
    unsigned char * data;  // pixel data in row-major order (HWC layout)
};

//
// Video context (opaque, only available when LLAMA_FFMPEG is enabled)
//

struct llama_video_ctx;

//
// Image I/O functions
//

// Load an image from a file path
// Returns a llama_image structure with allocated data on success
// Returns an image with data=NULL on failure
// Caller must free the returned image using llama_image_free()
LLAMA_API struct llama_image llama_image_load(
    const char * path);

// Load an image from a file path, forcing a specific number of output channels
// channels: 0 = auto-detect, 1 = grayscale, 2 = gray+alpha, 3 = RGB, 4 = RGBA
// Returns a llama_image structure with allocated data on success
// Returns an image with data=NULL on failure
// Caller must free the returned image using llama_image_free()
LLAMA_API struct llama_image llama_image_load_channels(
    const char * path,
    int          channels);

// Load an image from memory buffer
// Returns a llama_image structure with allocated data on success
// Returns an image with data=NULL on failure
// Caller must free the returned image using llama_image_free()
LLAMA_API struct llama_image llama_image_load_from_memory(
    const unsigned char * buffer,
    size_t                size);

// Load an image from memory buffer, forcing a specific number of output channels
// channels: 0 = auto-detect, 1 = grayscale, 2 = gray+alpha, 3 = RGB, 4 = RGBA
// Returns a llama_image structure with allocated data on success
// Returns an image with data=NULL on failure
// Caller must free the returned image using llama_image_free()
// Parse the image header only (no pixel decode) -- for pre-decode dimension
// caps. Returns false if the header is unreadable.
LLAMA_API bool llama_image_info_from_memory(
        const unsigned char * buffer, size_t size, int * width, int * height);

LLAMA_API struct llama_image llama_image_load_from_memory_channels(
    const unsigned char * buffer,
    size_t                size,
    int                   channels);

// Save an image to a file
// The output format is determined by the file extension or the format parameter
// For JPEG, quality is 1-100 (default 90 if 0 is passed)
// Returns true on success, false on failure
LLAMA_API bool llama_image_save(
    const char                    * path,
    const struct llama_image * image,
    enum llama_image_format    format,
    int                             quality);

// Free an image structure
LLAMA_API void llama_image_free(struct llama_image * image);

// Save an image with embedded metadata (PNG tEXt chunks)
// Only works for PNG format. Metadata is stored as tEXt chunks in A1111/ComfyUI format.
// keys and values must be parallel arrays of n_metadata elements.
// Returns true on success, false on failure
LLAMA_API bool llama_image_save_with_metadata(
    const char                    * path,
    const struct llama_image * image,
    const char                   ** keys,
    const char                   ** values,
    int                             n_metadata);

// Encode an image to PNG format in memory
// Returns allocated buffer containing PNG data, caller must free() it
// out_size receives the size of the PNG data
// Returns NULL on failure
LLAMA_API unsigned char * llama_image_encode_png(
    const struct llama_image * image,
    int                           * out_size);

//
// Tensor conversion functions
//

// Convert a llama_image to a GGML tensor
// The tensor will have shape [channels, height, width] (CHW layout)
// The pixel values are normalized to [0, 1] range (float32)
// The caller is responsible for freeing the ggml_context
// Returns NULL on failure
LLAMA_API struct ggml_tensor * llama_media_to_tensor(
    struct ggml_context           * ctx,
    const struct llama_image * image);

// Convert a llama_image to a GGML tensor with custom normalization
// The tensor will have shape [channels, height, width] (CHW layout)
// Normalization: pixel = (raw_pixel / 255.0 - mean) / std
// mean and std should have 'channels' elements each
// The caller is responsible for freeing the ggml_context
// Returns NULL on failure
LLAMA_API struct ggml_tensor * llama_media_to_tensor_normalized(
    struct ggml_context           * ctx,
    const struct llama_image * image,
    const float                   * mean,
    const float                   * std);

// Convert a GGML tensor to a llama_image
// The tensor should have shape [channels, height, width] (CHW layout)
// The tensor values are expected to be in [0, 1] range and will be scaled to [0, 255]
// Caller must free the returned image using llama_image_free()
// Returns an image with data=NULL on failure
LLAMA_API struct llama_image llama_tensor_to_media(
    const struct ggml_tensor * tensor);

// Convert a GGML tensor to a llama_image with custom denormalization
// The tensor should have shape [channels, height, width] (CHW layout)
// Denormalization: raw_pixel = clamp((tensor_value * std + mean) * 255.0, 0, 255)
// mean and std should have 'channels' elements each
// Caller must free the returned image using llama_image_free()
// Returns an image with data=NULL on failure
LLAMA_API struct llama_image llama_tensor_to_media_denormalized(
    const struct ggml_tensor * tensor,
    const float              * mean,
    const float              * std);

//
// Video I/O functions (only available when LLAMA_FFMPEG is enabled)
//
// When LLAMA_FFMPEG is not enabled, these functions will return failure values
// but are still declared to maintain ABI compatibility.
//

// Check if FFmpeg support is available
LLAMA_API bool llama_video_available(void);

// Open a video file for reading
// Returns NULL on failure or if FFmpeg support is not available
LLAMA_API struct llama_video_ctx * llama_video_open(
    const char * path);

// Get video metadata
LLAMA_API int llama_video_get_width(const struct llama_video_ctx * ctx);
LLAMA_API int llama_video_get_height(const struct llama_video_ctx * ctx);
LLAMA_API double llama_video_get_fps(const struct llama_video_ctx * ctx);
LLAMA_API int64_t llama_video_get_frame_count(const struct llama_video_ctx * ctx);
LLAMA_API double llama_video_get_duration(const struct llama_video_ctx * ctx);

// Read the next frame from the video
// Returns a llama_image with the frame data
// Returns an image with data=NULL if there are no more frames or on error
// Caller must free the returned image using llama_image_free()
LLAMA_API struct llama_image llama_video_read_frame(
    struct llama_video_ctx * ctx);

// Seek to a specific frame number
// Returns true on success, false on failure
LLAMA_API bool llama_video_seek(
    struct llama_video_ctx * ctx,
    int64_t                       frame_number);

// Close the video context and free resources
LLAMA_API void llama_video_close(struct llama_video_ctx * ctx);

//
// Image comparison functions
//

// Calculate Peak Signal-to-Noise Ratio between two images
// Returns: PSNR in dB (higher is better, >30 is good, >40 is excellent)
// Returns 0.0 on invalid inputs, INFINITY for identical images
LLAMA_API float llama_image_psnr(
    const struct llama_image * img1,
    const struct llama_image * img2);

// Calculate Structural Similarity Index between two images
// Returns: SSIM value 0-1 (higher is better, >0.9 is good)
// Returns 0.0 on invalid inputs, 1.0 for identical images
LLAMA_API float llama_image_ssim(
    const struct llama_image * img1,
    const struct llama_image * img2);

//
// Video writing functions
//

struct llama_video_writer_ctx;

// Create a video writer
// codec: codec name (e.g., "libx264", "libx265", "vp9", NULL for default)
// Returns NULL on failure or if FFmpeg support is not available
LLAMA_API struct llama_video_writer_ctx * llama_video_write_open(
    const char * path,
    int          width,
    int          height,
    double       fps,
    const char * codec,
    int          bitrate);

// Create a writer that ALSO carries a soundtrack.
//
// This is additive: llama_video_write_open is exactly this call with
// audio_sample_rate = 0, and every existing caller keeps the video-only
// behaviour byte for byte. It exists as a separate entry point rather than as
// two more parameters on the old one because the old one has callers in
// architectures that produce no audio at all, and widening their signature
// would make them declare an answer to a question they do not have.
//
// audio_sample_rate <= 0 or audio_channels <= 0 selects the video-only path.
// Otherwise a second AVStream is added, encoded as AAC. The audio stream is
// created BEFORE the container header is written, which is why the rate and
// channel count have to be known here and cannot be supplied later.
//
// If the audio stream cannot be created -- no AAC encoder in this FFmpeg build,
// a rate the encoder refuses -- the writer is still returned and still writes
// video; llama_video_writer_has_audio() then reports false. Losing the
// soundtrack must not lose the picture.
LLAMA_API struct llama_video_writer_ctx * llama_video_write_open_av(
    const char * path,
    int          width,
    int          height,
    double       fps,
    const char * codec,
    int          bitrate,
    int          audio_sample_rate,
    int          audio_channels);

// Write a frame to the video
// Returns true on success, false on failure
LLAMA_API bool llama_video_write(
    struct llama_video_writer_ctx * ctx,
    const struct llama_image      * frame);

// Append interleaved float PCM to the writer's audio stream.
//
// pcm is n_frames * audio_channels floats in [-1, 1], interleaved, at the rate
// given to llama_video_write_open_av. n_frames counts PER CHANNEL.
//
// Returns false -- and says why -- on a writer that has no audio stream, so a
// caller that believed it opened an AV writer cannot silently drop the track.
LLAMA_API bool llama_video_write_audio(
    struct llama_video_writer_ctx * ctx,
    const float                        * pcm,
    int                                  n_frames);

// Did this writer actually get an audio stream?
//
// This is the fact the server's `audio_in_container` field is derived from.
// It is a query on real writer state, not a restatement of what the caller
// asked for: a request for audio that the AAC encoder refused reports false
// here, which is the case a hardcoded literal would have got wrong.
LLAMA_API bool llama_video_writer_has_audio(
    const struct llama_video_writer_ctx * ctx);

// Close the video writer and finalize the file
LLAMA_API void llama_video_write_close(struct llama_video_writer_ctx * ctx);

#ifdef __cplusplus
}
#endif

#endif // LLAMA_MEDIA_H
