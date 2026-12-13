#ifndef LLAMA_TAESD_H
#define LLAMA_TAESD_H

#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

//
// Llama TAESD (Tiny AutoEncoder for Stable Diffusion)
//
// TAESD is a lightweight VAE (~2.5M params vs ~80M for full VAE) that provides
// fast preview generation during diffusion steps. It trades off quality for
// speed, making it ideal for real-time previews during sampling.
//
// Architecture (based on madebyollin/taesd):
// - Decoder: 4 stages, 10 residual blocks total [3,3,3,1], nearest-neighbor upsampling
// - Encoder: 4 stages, 10 residual blocks total [1,3,3,3], strided conv downsampling
// - Each block: 3 conv3x3 layers with ReLU + residual skip
// - No attention, no group norm, simple ReLU activations
//
// References:
// - https://github.com/madebyollin/taesd
// - https://huggingface.co/madebyollin/taesd (SD), taesdxl, taesd3, taef1
//

//
// TAESD variants
//

enum llama_taesd_type {
    LLAMA_TAESD_SD   = 0,  // For SD1.5, SD2.x (4 latent channels)
    LLAMA_TAESD_SDXL = 1,  // For SDXL (4 latent channels)
    LLAMA_TAESD_SD3  = 2,  // For SD3 (16 latent channels)
    LLAMA_TAESD_FLUX = 3,  // For FLUX.1 (16 latent channels)
    LLAMA_TAESD_UNKNOWN = 4,
};

//
// TAESD context (opaque)
//

struct llama_taesd_ctx;

//
// TAESD lifecycle
//

// Load TAESD from a GGUF model file
// Returns NULL on failure
LLAMA_API struct llama_taesd_ctx * llama_taesd_load(
    const char * path);

// Free the TAESD context
LLAMA_API void llama_taesd_free(struct llama_taesd_ctx * ctx);

//
// TAESD info
//

// Get TAESD variant type
LLAMA_API enum llama_taesd_type llama_taesd_get_type(
    const struct llama_taesd_ctx * ctx);

// Get type name as string
LLAMA_API const char * llama_taesd_type_name(
    enum llama_taesd_type type);

// Get number of latent channels (4 for SD/SDXL, 16 for SD3/FLUX)
LLAMA_API int llama_taesd_get_latent_channels(
    const struct llama_taesd_ctx * ctx);

//
// TAESD decode (latent -> image)
//
// Fast preview generation from latent space to RGB image.
// Input: [W/8, H/8, latent_channels] or [W/8, H/8, latent_channels, N] latent tensor
// Output: [W, H, 3] or [W, H, 3, N] RGB image (0-1 range)
//
// Note: Caller is responsible for freeing the ggml_context containing the result
//
LLAMA_API struct ggml_tensor * llama_taesd_decode(
    struct llama_taesd_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * latent);

//
// TAESD encode (image -> latent)
//
// Fast encoding from RGB image to latent space.
// Input: [W, H, 3] or [W, H, 3, N] RGB image (0-1 range)
// Output: [W/8, H/8, latent_channels] or [W/8, H/8, latent_channels, N] latent tensor
//
// Note: Caller is responsible for freeing the ggml_context containing the result
//
LLAMA_API struct ggml_tensor * llama_taesd_encode(
    struct llama_taesd_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * image);

#ifdef __cplusplus
}
#endif

#endif // LLAMA_TAESD_H
