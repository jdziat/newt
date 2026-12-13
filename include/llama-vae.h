#ifndef LLAMA_VAE_H
#define LLAMA_VAE_H

#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

//
// Llama VAE (Variational Autoencoder)
//
// Implements the VAE encoder and decoder for Stable Diffusion style models.
// The VAE compresses images to a latent space (encoder) and reconstructs
// them back to pixel space (decoder).
//
// Typical compression ratios:
// - SD 1.5/2.x/XL: 8x spatial compression (512x512 -> 64x64 latent)
// - Latent channels: 4 (for SD models)
//
// Architecture:
// - Encoder: Conv_in -> DownBlocks (ResNet + optional Attention) -> Mid Block -> Conv_out
// - Decoder: Conv_in -> Mid Block -> UpBlocks (ResNet + optional Attention) -> Conv_out
//
// Key operations:
// - ResNet Block: conv -> group_norm -> silu -> conv -> group_norm -> residual add
// - Attention Block: group_norm -> q/k/v projections -> attention -> output projection
// - Down Block: ResNet blocks + optional attention + downsample (stride-2 conv)
// - Up Block: ResNet blocks + optional attention + upsample (interpolate + conv)
//

//
// VAE context (opaque)
//

struct llama_vae_ctx;

//
// VAE model type
//

enum llama_vae_type {
    LLAMA_VAE_TYPE_SD15       = 0,  // SD 1.5 VAE
    LLAMA_VAE_TYPE_SD20       = 1,  // SD 2.0/2.1 VAE
    LLAMA_VAE_TYPE_SDXL       = 2,  // SDXL VAE
    LLAMA_VAE_TYPE_SD3        = 3,  // SD3 VAE
    LLAMA_VAE_TYPE_FLUX       = 4,  // FLUX VAE (16 channels)
    LLAMA_VAE_TYPE_FLUX2      = 5,  // FLUX2 VAE (32 channels + BatchNorm patchification)
    LLAMA_VAE_TYPE_QWEN_IMAGE = 6,  // Qwen-Image 3D causal VAE
    LLAMA_VAE_TYPE_DCAE       = 7,  // DC-AE (Deep Compression Autoencoder) for Sana
    LLAMA_VAE_TYPE_UNKNOWN    = 8,
    LLAMA_VAE_TYPE_QWEN_IMAGE_21 = 9, // Qwen-Image-2.1 3D causal VAE (64-ch latents, 4-ch image I/O, RGBA)
};

//
// VAE parameters (from GGUF metadata or explicit configuration)
//

struct llama_vae_params {
    enum llama_vae_type vae_type;        // VAE variant

    int in_channels;                          // Input channels (3 for RGB)
    int out_channels;                         // Output channels (3 for RGB)
    int latent_channels;                      // Latent channels (4 for SD/SDXL)
    int block_out_channels[5];                // Output channels for each down/up block (Qwen-Image-2.1 has five)
    int n_blocks;                             // Number of down/up blocks (typically 4)
    int layers_per_block;                     // ResNet blocks per down/up block (typically 2)
    int norm_num_groups;                      // Group norm groups (typically 32)
    bool double_z;                            // If true, encoder outputs mean and logvar

    float scaling_factor;                     // Latent scaling factor (0.18215 for SD, 0.13025 for SDXL)
    float shift_factor;                       // Latent shift factor (for FLUX/SD3)

    bool is_3d;                               // 3D causal VAE (for video models like Qwen-Image)
    int temporal_frames;                      // Number of temporal frames for 3D VAE convolutions

    // Attention configuration
    bool mid_block_add_attention;             // Add attention in mid block (typically true)
    int attention_head_dim;                   // Attention head dimension (typically 1)
};

//
// Default parameters
//

// Get default VAE parameters for a specific model type
LLAMA_API struct llama_vae_params llama_vae_default_params(enum llama_vae_type type);

//
// VAE lifecycle
//

// Load VAE from a GGUF model file
// Returns NULL on failure
LLAMA_API struct llama_vae_ctx * llama_vae_load(
    const char * model_path);

// Load VAE from a GGUF model file with custom parameters
// Returns NULL on failure
LLAMA_API struct llama_vae_ctx * llama_vae_load_with_params(
    const char * model_path,
    struct llama_vae_params params);

// Create VAE context without loading weights (for building graphs)
// Returns NULL on failure
LLAMA_API struct llama_vae_ctx * llama_vae_create(
    struct llama_vae_params params);

// Free the VAE context
LLAMA_API void llama_vae_free(struct llama_vae_ctx * ctx);

//
// VAE encoding (image -> latent)
//

// Encode an image to latent space
// image: Input image tensor [C, H, W] float, normalized to [-1, 1]
// Returns: Latent tensor [latent_channels, H/8, W/8] float
// Note: Caller is responsible for freeing the ggml_context containing the result
LLAMA_API struct ggml_tensor * llama_vae_encode(
    struct llama_vae_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * image);

// Encode an image batch to latent space
// images: Input images tensor [C, H, W, N] float, normalized to [-1, 1]
// Returns: Latent tensor [latent_channels, H/8, W/8, N] float
LLAMA_API struct ggml_tensor * llama_vae_encode_batch(
    struct llama_vae_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * images);

//
// VAE decoding (latent -> image)
//

// Decode a latent to an image
// latent: Latent tensor [latent_channels, H, W] float
// Returns: Image tensor [C, H*8, W*8] float, range [-1, 1]
// Note: Caller is responsible for freeing the ggml_context containing the result
LLAMA_API struct ggml_tensor * llama_vae_decode(
    struct llama_vae_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * latent);

// Decode a latent batch to images
// latents: Latent tensor [latent_channels, H, W, N] float
// Returns: Images tensor [C, H*8, W*8, N] float, range [-1, 1]
LLAMA_API struct ggml_tensor * llama_vae_decode_batch(
    struct llama_vae_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * latents);

// Is this VAE the 3D causal kind with a 4x TEMPORAL upsampling decoder?
//
// True for the wan / Qwen-Image conv VAE once its `decoder.up.{3,7}.time_conv`
// tensors are present. False means the caller must keep decoding frame by frame,
// which is what every caller did before the temporal path existed.
LLAMA_API bool llama_vae_has_temporal_upsampling(
    const struct llama_vae_ctx * ctx);

// How many PIXEL frames `latent_frames` latent frames decode to.
//
// 1 + 4*(F-1), not 4*F. Wan's VAE is CAUSAL: the reference
// (`WanResample.forward`, diffusers 0.40) skips the temporal doubling entirely
// on the first chunk -- `feat_cache[idx] is None` writes the "Rep" sentinel and
// falls through to the spatial resample -- so latent frame 0 decodes to exactly
// one pixel frame and every later latent frame decodes to four. That asymmetry
// is the whole reason frame 0 was already correct before this path existed.
//
// Returns `latent_frames` unchanged for a VAE with no temporal upsampling, so a
// caller can use this unconditionally.
LLAMA_API int llama_vae_video_frames_for_latents(
    const struct llama_vae_ctx * ctx,
    int latent_frames);

// The inverse: how many latent frames to denoise for `pixel_frames` output.
// Returns 0 if `pixel_frames` is not on the 1 + 4*(F-1) grid -- it is NOT
// rounded, because a clip of a different length than was asked for comes back
// with nothing to signal it.
LLAMA_API int llama_vae_latents_for_video_frames(
    const struct llama_vae_ctx * ctx,
    int pixel_frames);

// Decode a whole CLIP through the 3D causal decoder, streaming the temporal
// feature cache across latent frames.
//
// latents: [W, H, C, F] -- F LATENT frames, already denormalized.
// Returns: [W*8, H*8, 3, 1 + 4*(F-1)] float in [-1, 1], or null on failure.
//
// This is not `decode_batch` with a loop: each latent frame is one causal chunk
// whose temporal convolutions read the PREVIOUS chunk's activations as their
// causal history. Decoding the frames independently -- which is what the video
// pipeline did before this existed -- makes every frame decode as if it were
// frame 0, which is the measured cause of the contrast clipping past frame 0.
LLAMA_API struct ggml_tensor * llama_vae_decode_video_3d(
    struct llama_vae_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * latents);

//
// VAE graph building (for advanced users)
//

// Build the encoder computation graph
// Returns the output tensor of the graph
LLAMA_API struct ggml_tensor * llama_vae_build_encoder_graph(
    struct llama_vae_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_cgraph * graph,
    struct ggml_tensor * image);

// Build the decoder computation graph
// Returns the output tensor of the graph
LLAMA_API struct ggml_tensor * llama_vae_build_decoder_graph(
    struct llama_vae_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_cgraph * graph,
    struct ggml_tensor * latent);

//
// Utility functions
//

// Get VAE type name as string
LLAMA_API const char * llama_vae_type_name(enum llama_vae_type type);

// Get the latent scaling factor for a VAE
LLAMA_API float llama_vae_get_scaling_factor(const struct llama_vae_ctx * ctx);

// Get the latent shift factor for a VAE (non-zero for FLUX/SD3)
LLAMA_API float llama_vae_get_shift_factor(const struct llama_vae_ctx * ctx);

// Get the spatial downscale factor (typically 8)
LLAMA_API int llama_vae_get_downscale_factor(const struct llama_vae_ctx * ctx);

// Get the number of latent channels
LLAMA_API int llama_vae_get_latent_channels(const struct llama_vae_ctx * ctx);

// Get VAE parameters
LLAMA_API struct llama_vae_params llama_vae_get_params(const struct llama_vae_ctx * ctx);

//
// VAE tiling options
//
// Tiled VAE decoding allows processing large images that don't fit in VRAM
// by splitting the latent into overlapping tiles and blending the results.
//

struct llama_vae_tile_options {
    bool enabled;           // Enable tiling
    int tile_size;          // Tile size in pixels (default 512)
    int tile_overlap;       // Overlap between tiles (default 64)
};

// Set VAE tiling options
LLAMA_API void llama_vae_set_tiling(
    struct llama_vae_ctx * ctx,
    struct llama_vae_tile_options options);

// Get current tiling options
LLAMA_API struct llama_vae_tile_options llama_vae_get_tiling(
    const struct llama_vae_ctx * ctx);

// Get default tiling options (disabled by default)
LLAMA_API struct llama_vae_tile_options llama_vae_default_tiling(void);

//
// Latent space utilities
//

// Scale latents from model output to VAE input (multiply by scaling_factor)
LLAMA_API void llama_vae_scale_latents(
    struct llama_vae_ctx * ctx,
    struct ggml_tensor * latents);

// Unscale latents from VAE output to model input (divide by scaling_factor)
LLAMA_API void llama_vae_unscale_latents(
    struct llama_vae_ctx * ctx,
    struct ggml_tensor * latents);

// Apply shift to latents (for FLUX/SD3: latents = latents - shift_factor)
LLAMA_API void llama_vae_shift_latents(
    struct llama_vae_ctx * ctx,
    struct ggml_tensor * latents);

// Remove shift from latents (for FLUX/SD3: latents = latents + shift_factor)
LLAMA_API void llama_vae_unshift_latents(
    struct llama_vae_ctx * ctx,
    struct ggml_tensor * latents);

//
// FLUX2 batch norm utilities (for Klein patchified latent normalization)
//

// Check if VAE has batch norm statistics (FLUX2)
LLAMA_API bool llama_vae_has_batch_norm(const struct llama_vae_ctx * ctx);

// Get batch norm running mean (128 values for FLUX2 patchified channels)
LLAMA_API const float * llama_vae_get_bn_mean(const struct llama_vae_ctx * ctx);

// Get batch norm running var (128 values for FLUX2 patchified channels)
LLAMA_API const float * llama_vae_get_bn_var(const struct llama_vae_ctx * ctx);

//
// The 3D VAE's ggml_conv_3d dispatch bound (Qwen-Image). Exposed so it can be
// tested; the graph builders call it themselves.
//

// Bytes of im2col ONE ggml_conv_3d dispatch may materialise on `backend`.
// SIZE_MAX means "no ceiling" and is what CUDA and the CPU report; a device
// that declares a real max_buffer_size (Vulkan/amdgpu) gets a 256 MiB cap
// derived from the ~2 s compute-ring timeout. 0 when `backend` is null.
// MUST return the same number as ltx2_vae_device_im2col_budget for the same
// backend -- test-vae asserts it.
LLAMA_API size_t llama_vae_device_im2col_budget(ggml_backend_t backend);

// The per-dispatch im2col ceiling this build applies, BEFORE it is min-ed with
// the device's own max_buffer_size. 256 MiB unless LLAMA_VAE_CONV_DISPATCH_MS
// re-derives it. Exposed so a test can pin the shipped number on a machine
// whose devices all report SIZE_MAX and would therefore never exercise it.
LLAMA_API size_t llama_vae_conv3d_dispatch_cap_bytes(void);

// How many output rows one conv chunk may cover, given the bytes of im2col one
// output row costs and the budget. Returns `oh` (no split) when the budget is 0
// or SIZE_MAX; never returns less than 1 or more than `oh`.
LLAMA_API int64_t llama_vae_conv3d_chunk_rows(int64_t oh, size_t per_row_bytes,
                                                        size_t budget);

// Largest number of ELEMENTS one ggml_conv_3d dispatch's im2col may hold.
//
// This is not a memory budget -- it is an INDEX-SPACE budget, and it binds on
// every backend including the ones that report SIZE_MAX. ggml_conv_3d lowers to
// im2col + ggml_mul_mat, and on CUDA that mul_mat is `cublasSgemm(OP_T, OP_N,
// m=OC, n=OW*OH*OD, k=IC*KD*KH*KW)` with the im2col as B at `ldb = k`. cuBLAS's
// GEMM API takes m/n/k/ld as `int`, so B is addressed in a 32-bit element
// space: once `n * ldb` passes INT32_MAX the offsets wrap and the kernel reads
// and writes outside the buffer. That is what the Qwen-Image 3D VAE decode did
// at 1024x1024 -- the six 96-channel 3x3x3 convs of the last up-block and
// conv_out each have `n*ldb = 1024*1024 * 96*27 = 2,717,908,992` elements
// (10.1 GiB of F32) -- and the CUDA host aborted with an illegal memory access
// inside the decode graph. At 512x512 the same convs are 679,477,248 elements,
// which is why 512x512 was always fine.
//
// 2^30 leaves a 2x margin under INT32_MAX and, deliberately, does NOT bite at
// 512x512: the largest im2col there is 679,477,248 elements, so every geometry
// that already worked keeps the exact graph it had. The split is along output
// height and is exact (see vae_causal_conv3d), so nothing about the result
// changes at the geometries where it does bite.
//
// ATTRIBUTION IS INFERRED, NOT CONFIRMED. What is established is the element
// count and that ggml's own im2col_3d CUDA kernel is 64-bit clean throughout;
// cuBLAS's int-dimensioned B addressing is the remaining candidate, reached by
// elimination. No `compute-sanitizer` run has named the faulting kernel -- the
// abort only reproduces on the CUDA host, where extra GPU jobs are not allowed.
// The FIX is verified end to end there (1024x1024 renders, decode buffer
// 12,683 -> 9,154 MiB); the mechanism behind the fault is not.
//
// LLAMA_VAE_CONV_MAX_IM2COL_ELEMENTS overrides this for measurement; 0
// removes the ceiling and restores the crash on CUDA. Debug only.
LLAMA_API int64_t llama_vae_conv3d_max_im2col_elements(void);

// The per-dispatch im2col budget in BYTES actually used for a conv whose im2col
// element type is `type_size` bytes wide, given what the device asked for.
// It is `device_budget` clamped by the index-space ceiling above; 0 or SIZE_MAX
// for `device_budget` mean "the device asked for no ceiling", and the
// index-space ceiling still applies.
LLAMA_API size_t llama_vae_conv3d_effective_budget(size_t device_budget,
                                                             size_t type_size);

// Whether an environment variable's VALUE turns a llama flag on.
//
// `nullptr` (unset) is off. Everything else is parsed: "1", "t", "true", "y",
// "yes", "on", "enabled" (any case) are on; every other value -- including "0",
// "false", "off" and the empty string -- is off. Presence alone is NOT enough:
// `LLAMA_VAE_GPU=0` used to enable the GPU VAE because the code only
// checked that getenv returned non-null.
// How many times a VAE graph that could not be placed on the device was retried
// on the CPU instead. Non-zero means renders were CORRECT but slower, because
// something else (typically a resident video model) had filled the device. It
// is the signal that used to be a silent switch to tiled decoding.
LLAMA_API uint64_t llama_vae_host_fallback_count(void);

LLAMA_API bool llama_vae_env_enabled(const char * value);

#ifdef __cplusplus
}
#endif

#endif // LLAMA_VAE_H
