#ifndef LLAMA_IP_ADAPTER_H
#define LLAMA_IP_ADAPTER_H

#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

// IP-Adapter variant types
enum llama_ip_adapter_type {
    LLAMA_IP_ADAPTER_SD15       = 0,  // SD1.5 IP-Adapter (ViT-H, global CLS, MLP projection)
    LLAMA_IP_ADAPTER_SD15_PLUS  = 1,  // SD1.5 IP-Adapter Plus (ViT-H, patch features, Resampler)
    LLAMA_IP_ADAPTER_SDXL       = 2,  // SDXL IP-Adapter (ViT-bigG or ViT-H, MLP projection)
    LLAMA_IP_ADAPTER_SDXL_PLUS  = 3,  // SDXL IP-Adapter Plus (ViT-H, patch features, Resampler)
    LLAMA_IP_ADAPTER_FLUX       = 4,  // FLUX IP-Adapter (SigLIP, MLP projection)
    LLAMA_IP_ADAPTER_UNKNOWN    = 5,
};

struct llama_ip_adapter_ctx;

// Pre-computed per-layer IP-Adapter K,V features (float data, ready for UNet/DiT injection)
// Created by llama_ip_adapter_compute(), passed to forward functions.
struct llama_ip_adapter_features {
    int n_layers;           // Number of cross-attention layers with K,V features
    int cross_attn_dim;     // Cross-attention hidden dimension
    int n_image_tokens;     // Number of image tokens per layer
    float ** ip_keys_data;  // [n_layers] float arrays, each [cross_attn_dim * n_image_tokens]
    float ** ip_values_data;// [n_layers] float arrays, each [cross_attn_dim * n_image_tokens]
    float scale;            // IP-Adapter contribution scale (0-1, typically 0.6)
};

// Load IP-Adapter from GGUF file
// Contains: image projection weights + per-layer to_k_ip/to_v_ip weights
LLAMA_API struct llama_ip_adapter_ctx * llama_ip_adapter_load(
    const char * path);

// Free IP-Adapter context
LLAMA_API void llama_ip_adapter_free(struct llama_ip_adapter_ctx * ctx);

// Get IP-Adapter info
LLAMA_API enum llama_ip_adapter_type llama_ip_adapter_get_type(
    const struct llama_ip_adapter_ctx * ctx);
LLAMA_API const char * llama_ip_adapter_type_name(
    enum llama_ip_adapter_type type);
LLAMA_API int llama_ip_adapter_get_n_layers(
    const struct llama_ip_adapter_ctx * ctx);
LLAMA_API int llama_ip_adapter_get_n_image_tokens(
    const struct llama_ip_adapter_ctx * ctx);
LLAMA_API int llama_ip_adapter_get_cross_attn_dim(
    const struct llama_ip_adapter_ctx * ctx);

// Set/get IP-Adapter scale
LLAMA_API void llama_ip_adapter_set_scale(
    struct llama_ip_adapter_ctx * ctx, float scale);
LLAMA_API float llama_ip_adapter_get_scale(
    const struct llama_ip_adapter_ctx * ctx);

// Compute IP-Adapter features from CLIP image embedding
// Runs the image projection MLP and per-layer K,V projections in a single graph.
// The CLIP image embedding should come from a CLIP ViT model (via mtmd or standalone).
//
// image_embed_data: CLIP image embedding float data
//   Standard IP-Adapter: [clip_embed_dim] (global CLS token), n_embed_tokens=1
//   IP-Adapter Plus:     [clip_embed_dim * n_patches] (patch features), n_embed_tokens=n_patches
// embed_dim: CLIP embedding dimension (1024 for ViT-H, 1280 for ViT-bigG)
// n_embed_tokens: number of tokens in the embedding (1 for CLS, n_patches for Plus)
//
// Returns heap-allocated features struct with pre-computed per-layer K,V data.
// Caller must free with llama_ip_adapter_features_free().
LLAMA_API struct llama_ip_adapter_features * llama_ip_adapter_compute(
    struct llama_ip_adapter_ctx * ctx,
    const float * image_embed_data,
    int embed_dim,
    int n_embed_tokens);

// Free features struct and all associated float data
LLAMA_API void llama_ip_adapter_features_free(
    struct llama_ip_adapter_features * features);

#ifdef __cplusplus
}
#endif
#endif
