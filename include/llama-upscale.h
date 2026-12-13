#ifndef LLAMA_UPSCALE_H
#define LLAMA_UPSCALE_H

#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

// Upscaler types
enum llama_upscaler_type {
    LLAMA_UPSCALER_ESRGAN = 0,       // RealESRGAN x4
    LLAMA_UPSCALER_ESRGAN_ANIME = 1, // RealESRGAN x4 anime
    LLAMA_UPSCALER_UNKNOWN = 2,
};

struct llama_upscaler_ctx;

// Load upscaler from GGUF file
LLAMA_API struct llama_upscaler_ctx * llama_upscaler_load(
    const char * path);

// Free upscaler context
LLAMA_API void llama_upscaler_free(struct llama_upscaler_ctx * ctx);

// Get upscaler info
LLAMA_API enum llama_upscaler_type llama_upscaler_get_type(
    const struct llama_upscaler_ctx * ctx);
LLAMA_API const char * llama_upscaler_type_name(
    enum llama_upscaler_type type);
LLAMA_API int llama_upscaler_get_scale(
    const struct llama_upscaler_ctx * ctx);

// Upscale image
// Input: [W, H, 3] RGB image tensor (0-1 range)
// Output: [W*scale, H*scale, 3] upscaled image
LLAMA_API struct ggml_tensor * llama_upscaler_forward(
    struct llama_upscaler_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * image);

#ifdef __cplusplus
}
#endif
#endif // LLAMA_UPSCALE_H
