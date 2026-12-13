#ifndef LLAMA_CONTROLNET_H
#define LLAMA_CONTROLNET_H

#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

// ControlNet conditioning types
enum llama_controlnet_type {
    LLAMA_CONTROLNET_CANNY = 0,
    LLAMA_CONTROLNET_DEPTH = 1,
    LLAMA_CONTROLNET_POSE = 2,
    LLAMA_CONTROLNET_NORMAL = 3,
    LLAMA_CONTROLNET_MLSD = 4,
    LLAMA_CONTROLNET_SCRIBBLE = 5,
    LLAMA_CONTROLNET_SOFTEDGE = 6,
    LLAMA_CONTROLNET_SEG = 7,
    LLAMA_CONTROLNET_TILE = 8,
    LLAMA_CONTROLNET_UNKNOWN = 9,
};

struct llama_controlnet_ctx;

// Load ControlNet from GGUF file
LLAMA_API struct llama_controlnet_ctx * llama_controlnet_load(
    const char * path);

// Free ControlNet context
LLAMA_API void llama_controlnet_free(struct llama_controlnet_ctx * ctx);

// Get ControlNet type
LLAMA_API enum llama_controlnet_type llama_controlnet_get_type(
    const struct llama_controlnet_ctx * ctx);

// Get ControlNet type name
LLAMA_API const char * llama_controlnet_type_name(
    enum llama_controlnet_type type);

// Get ControlNet info
LLAMA_API const char * llama_controlnet_get_name(
    const struct llama_controlnet_ctx * ctx);
LLAMA_API int llama_controlnet_get_num_blocks(
    const struct llama_controlnet_ctx * ctx);

// Compute ControlNet forward pass, storing residuals internally
// latent:        Noisy latent [W/8, H/8, 4, batch]
// timestep:      Current timestep [1]
// text_embed:    Text conditioning [context_dim, seq_len]
// control_image: Preprocessed control image [W, H, 3, batch] (0-1 range)
// strength:      ControlNet strength 0-1
// Returns:       0 on success, -1 on failure
LLAMA_API int llama_controlnet_compute(
    struct llama_controlnet_ctx * ctx,
    const struct ggml_tensor * latent,
    const struct ggml_tensor * timestep,
    const struct ggml_tensor * text_embed,
    const struct ggml_tensor * control_image,
    float strength);

// Get number of residuals (13 for SD1.5: 12 skip + 1 middle)
LLAMA_API int llama_controlnet_get_num_residuals(
    const struct llama_controlnet_ctx * ctx);

// Get residual data by index (returns raw float array)
LLAMA_API const float * llama_controlnet_get_residual_data(
    const struct llama_controlnet_ctx * ctx, int index);

// Get residual shape
LLAMA_API void llama_controlnet_get_residual_shape(
    const struct llama_controlnet_ctx * ctx, int index,
    int64_t * ne0, int64_t * ne1, int64_t * ne2, int64_t * ne3);

#ifdef __cplusplus
}
#endif
#endif
