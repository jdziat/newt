#ifndef LLAMA_PHOTOMAKER_H
#define LLAMA_PHOTOMAKER_H

#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

// PhotoMaker version types
enum llama_photomaker_type {
    LLAMA_PHOTOMAKER_V1 = 0,      // Original PhotoMaker
    LLAMA_PHOTOMAKER_V2 = 1,      // PhotoMaker V2 (improved)
    LLAMA_PHOTOMAKER_UNKNOWN = 2,
};

struct llama_photomaker_ctx;

// Load PhotoMaker from GGUF file
LLAMA_API struct llama_photomaker_ctx * llama_photomaker_load(
    const char * path);

// Free PhotoMaker context
LLAMA_API void llama_photomaker_free(struct llama_photomaker_ctx * ctx);

// Get PhotoMaker info
LLAMA_API enum llama_photomaker_type llama_photomaker_get_type(
    const struct llama_photomaker_ctx * ctx);
LLAMA_API const char * llama_photomaker_type_name(
    enum llama_photomaker_type type);
LLAMA_API int llama_photomaker_get_num_id_tokens(
    const struct llama_photomaker_ctx * ctx);

// Extract identity embeddings from reference image(s)
// Input: Array of reference images [W, H, 3] RGB tensors
// Output: Identity embedding tensor [num_id_tokens, hidden_size]
LLAMA_API struct ggml_tensor * llama_photomaker_encode_id(
    struct llama_photomaker_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor ** reference_images,
    int num_images);

// Fuse identity embeddings with text embeddings
// Input: text_embed [seq_len, hidden_size], id_embed [num_id_tokens, hidden_size]
// Output: fused_embed [seq_len + num_id_tokens, hidden_size]
LLAMA_API struct ggml_tensor * llama_photomaker_fuse_embeddings(
    struct llama_photomaker_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * text_embed,
    struct ggml_tensor * id_embed,
    float id_strength);  // 0-1, typically 0.8

#ifdef __cplusplus
}
#endif
#endif
