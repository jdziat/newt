#ifndef LLAMA_UNET_H
#define LLAMA_UNET_H

#include "llama.h"

// Forward declaration for IP-Adapter features (defined in llama-ip-adapter.h)
struct llama_ip_adapter_features;

// Resolution levels a U-Net's channel ladder carries. This is the length of
// `llama_unet_params::channel_mult`; anything that walks that array by a
// level count must clamp to it rather than to a larger notional depth.
#define LLAMA_UNET_MAX_LEVELS 4

#ifdef __cplusplus
extern "C" {
#endif

//
// Llama U-Net Denoiser
//
// Implements the U-Net denoising model for Stable Diffusion style image generation.
// The U-Net predicts noise at each diffusion step, conditioned on:
// - Noisy latent input from the previous step
// - Timestep embedding (sinusoidal + MLP projection)
// - Text conditioning from CLIP/T5 encoders
// - Additional conditioning (size/crop embeddings for SDXL)
//
// Architecture overview:
// Input: noisy_latent [B, 4, H, W] + timestep + text_embeddings
//
// time_embed = MLP(sinusoidal_embedding(timestep))
// x = conv_in(noisy_latent)  # [B, 320, H, W]
//
// # Down blocks (with skip connections saved)
// for down_block in down_blocks:
//     x, skips = down_block(x, time_embed, text_embed)
//
// # Mid block
// x = mid_block(x, time_embed, text_embed)
//
// # Up blocks (with skip connections from down blocks)
// for up_block in up_blocks:
//     x = up_block(x, time_embed, text_embed, skip)
//
// x = conv_out(group_norm(x))  # [B, 4, H, W]
//
// Key components:
// - ResNet Block: conv -> group_norm -> silu -> conv -> time_embed_proj -> residual
// - Attention Block:
//   - Self-attention: q=k=v from spatial features
//   - Cross-attention: q from spatial, k/v from text embeddings
// - Down Block: ResNets + Attention + Downsample (stride-2 conv)
// - Up Block: ResNets + Attention + Upsample (interpolate + conv)
// - Time Embedding: sinusoidal -> linear -> silu -> linear
//
// Model specifications:
// - SD 1.5:  860M params, single CLIP text encoder, context_dim=768
// - SD 2.x:  Same architecture, context_dim=1024
// - SDXL:    2.6B params, dual text encoder, context_dim=2048, additional conditioning
//

//
// U-Net context (opaque)
//

struct llama_unet_ctx;

//
// U-Net model type
//

enum llama_unet_type {
    LLAMA_UNET_SD15    = 0,  // Stable Diffusion 1.5
    LLAMA_UNET_SD20    = 1,  // Stable Diffusion 2.0/2.1
    LLAMA_UNET_SDXL    = 2,  // Stable Diffusion XL
    LLAMA_UNET_KOLORS         = 3,  // Kolors (SDXL U-Net + ChatGLM3 text encoder)
    LLAMA_UNET_UNKNOWN        = 4,
    LLAMA_UNET_SDXL_TURBO     = 5,  // SDXL Turbo (distilled, 1 step)
    LLAMA_UNET_SDXL_LIGHTNING = 6,  // SDXL Lightning (distilled, 4 steps)
    LLAMA_UNET_MODELSCOPE     = 7,  // ModelScope T2V (3D UNet with temporal conv/attn)
    LLAMA_UNET_CASCADE_C      = 8,  // Stable Cascade Stage C (latent generator with GRN)
    LLAMA_UNET_CASCADE_B      = 9,  // Stable Cascade Stage B (latent decoder with GRN)
    LLAMA_UNET_IF_STAGE1      = 10, // DeepFloyd IF Stage I (64x64, pixel-space, 3ch in)
    LLAMA_UNET_IF_STAGE2      = 11, // DeepFloyd IF Stage II (64→256, 6ch in)
    LLAMA_UNET_IF_STAGE3      = 12, // DeepFloyd IF Stage III (256→1024, 6ch in)
    LLAMA_UNET_KANDINSKY3     = 13, // Kandinsky 3 (ResNet-50 blocks + attention pooling)
};

//
// U-Net parameters (from GGUF metadata or explicit configuration)
//

struct llama_unet_params {
    enum llama_unet_type type;

    // Input/output configuration
    int in_channels;              // Input latent channels (4 for SD models)
    int out_channels;             // Output channels (4 for SD models)
    int model_channels;           // Base model channels (320 for SD1.5/SDXL)

    // Block configuration
    int num_res_blocks;           // ResNet blocks per down/up stage (2 for SD)
    int n_down_blocks;            // Number of down blocks (4 for SD)
    // Channel multiplier per block [1, 2, 4, 4] for SD. LLAMA_UNET_MAX_LEVELS
    // entries, and anything that indexes it by a level count must clamp to that
    // (Phase-4 review finding 2).
    int channel_mult[LLAMA_UNET_MAX_LEVELS];
    int attention_resolutions[4]; // Spatial resolutions where attention is applied

    // Attention configuration
    int num_heads;                // Number of attention heads (8 for SD1.5)
    int head_dim;                 // Dimension per head (use num_heads or head_dim, not both)
    int context_dim;              // Text conditioning dimension (768 for SD1.5, 2048 for SDXL)
    int transformer_depth[4];     // Transformer depth per block (1 for SD1.5, varies for SDXL)
    bool use_linear_projection;   // Use linear instead of conv for q/k/v (true for SD2.x+)

    // Time embedding
    int time_embed_dim;           // Time embedding dimension (1280 for SD1.5/SDXL)

    // SDXL additional conditioning
    int adm_in_channels;          // Additional conditioning input channels (2816 for SDXL)
    int encoder_hid_dim;          // Encoder hidden projection dim (4096 for Kolors, 0 = disabled)
    bool use_additional_cond;     // Whether to use size/crop conditioning (SDXL)

    // Normalization
    int norm_num_groups;          // Number of groups for group norm (32)
    float norm_eps;               // Group norm epsilon (1e-5)
};

//
// Default parameters
//

// Get default U-Net parameters for a specific model type
LLAMA_API struct llama_unet_params llama_unet_default_params(enum llama_unet_type type);

//
// U-Net lifecycle
//

// Load U-Net from a GGUF model file
// Returns NULL on failure
LLAMA_API struct llama_unet_ctx * llama_unet_load(const char * model_path);

// Load U-Net from a GGUF model file with custom parameters
// Returns NULL on failure
LLAMA_API struct llama_unet_ctx * llama_unet_load_with_params(
    const char * model_path,
    struct llama_unet_params params);

// Create U-Net context without loading weights (for building graphs)
// Returns NULL on failure
LLAMA_API struct llama_unet_ctx * llama_unet_create(struct llama_unet_params params);

// Free the U-Net context
LLAMA_API void llama_unet_free(struct llama_unet_ctx * ctx);

//
// U-Net forward pass
//

// Predict noise for a single timestep
// latent:       Noisy latent tensor [B, 4, H, W] or [4, H, W]
// timestep:     Current timestep value(s) [B] or scalar
// text_embed:   Text conditioning [B, seq_len, context_dim] or [seq_len, context_dim]
// text_embed_2: Second text encoder output for SDXL (NULL for SD1.5/2.x)
// added_cond:   Additional conditioning for SDXL [B, adm_in_channels] (NULL for SD1.5/2.x)
// Returns:      Predicted noise tensor [B, 4, H, W] or [4, H, W]
LLAMA_API struct ggml_tensor * llama_unet_forward(
    struct llama_unet_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * latent,
    const struct ggml_tensor * timestep,
    const struct ggml_tensor * text_embed,
    const struct ggml_tensor * text_embed_2,
    const struct ggml_tensor * added_cond);

// Predict noise for a batch of latents
LLAMA_API struct ggml_tensor * llama_unet_forward_batch(
    struct llama_unet_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * latents,
    const struct ggml_tensor * timesteps,
    const struct ggml_tensor * text_embeds,
    const struct ggml_tensor * text_embeds_2,
    const struct ggml_tensor * added_conds);

//
// Graph building (for advanced users)
//

// Build the U-Net computation graph
// Returns the output tensor of the graph
LLAMA_API struct ggml_tensor * llama_unet_build_graph(
    struct llama_unet_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_cgraph * graph,
    struct ggml_tensor * latent,
    struct ggml_tensor * timestep,
    struct ggml_tensor * text_embed,
    struct ggml_tensor * text_embed_2,
    struct ggml_tensor * added_cond,
    struct ggml_tensor ** cn_residuals,    // Optional ControlNet residuals (NULL = disabled)
    int n_cn_residuals);                   // Number of ControlNet residuals (0 = disabled)

//
// Time embedding utilities
//

// Create sinusoidal timestep embedding
// timesteps: [B] tensor of timestep values
// dim: embedding dimension
// max_period: maximum period for sinusoidal encoding (default 10000)
// Returns: [B, dim] sinusoidal embedding
LLAMA_API struct ggml_tensor * llama_unet_sinusoidal_embedding(
    struct ggml_context * gctx,
    struct ggml_tensor * timesteps,
    int dim,
    int max_period);

// Apply time embedding MLP projection
// embedding: [B, dim] sinusoidal embedding
// Returns: [B, time_embed_dim] projected embedding
LLAMA_API struct ggml_tensor * llama_unet_time_embedding(
    struct llama_unet_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * embedding);

//
// SDXL additional conditioning
//

// SDXL-specific conditioning parameters
struct llama_unet_sdxl_cond {
    // Size/crop conditioning (6 values)
    float original_height;
    float original_width;
    float crop_top;
    float crop_left;
    float target_height;
    float target_width;

    // Pooled text embedding from OpenCLIP-G [1280]
    struct ggml_tensor * pooled_embeds;
};

// Create default SDXL conditioning (for specified size with no cropping)
// width:  target image width
// height: target image height
// Returns: SDXL conditioning with original_size = target_size, no cropping
// Note: pooled_embeds is set to nullptr and must be provided by caller
LLAMA_API struct llama_unet_sdxl_cond llama_unet_sdxl_cond_default(
    int width, int height);

// Create add_time_ids tensor from SDXL conditioning
// Returns: [6] tensor containing [orig_h, orig_w, crop_top, crop_left, tgt_h, tgt_w]
LLAMA_API struct ggml_tensor * llama_unet_create_time_ids(
    struct ggml_context * gctx,
    const struct llama_unet_sdxl_cond * cond);

// SDXL U-Net forward pass with additional conditioning
// latent:       Noisy latent tensor [B, 4, H, W] or [4, H, W]
// timestep_emb: Scalar F32 diffusion timestep; projected inside the backend graph
// text_emb:     Concatenated text conditioning [B, seq_len, context_dim]
// cond:         SDXL-specific conditioning (size/crop info + pooled text)
// Returns:      Predicted noise tensor [B, 4, H, W] or [4, H, W]
LLAMA_API struct ggml_tensor * llama_unet_forward_sdxl(
    struct llama_unet_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * latent,
    struct ggml_tensor * timestep_emb,
    struct ggml_tensor * text_emb,
    const struct llama_unet_sdxl_cond * cond);

// Create SDXL size/crop conditioning embeddings
// original_size:  [B, 2] original image size (height, width)
// crop_coords:    [B, 2] crop coordinates (top, left)
// target_size:    [B, 2] target image size (height, width)
// Returns: [B, adm_in_channels] conditioning embedding
LLAMA_API struct ggml_tensor * llama_unet_sdxl_size_cond(
    struct llama_unet_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * original_size,
    const struct ggml_tensor * crop_coords,
    const struct ggml_tensor * target_size,
    const struct ggml_tensor * pooled_text_embed);

//
// Utility functions
//

// Get U-Net type name as string
LLAMA_API const char * llama_unet_type_name(enum llama_unet_type type);

// Get the number of parameters in the model
LLAMA_API uint64_t llama_unet_n_params(const struct llama_unet_ctx * ctx);

// Get the context dimension (text conditioning size)
LLAMA_API int llama_unet_get_context_dim(const struct llama_unet_ctx * ctx);

// Get the model channels
LLAMA_API int llama_unet_get_model_channels(const struct llama_unet_ctx * ctx);

// Get the time embedding dimension
LLAMA_API int llama_unet_get_time_embed_dim(const struct llama_unet_ctx * ctx);

// The compute backend this U-Net was loaded onto, or NULL. Exposed for device
// admission (Phase 4, review finding 18): the video paths that drive a U-Net
// must be able to ask the same "will the graph fit" question the DiT path asks,
// through the same policy, rather than falling through uncosted.
LLAMA_API ggml_backend_t llama_unet_get_backend(const struct llama_unet_ctx * ctx);

// Get U-Net parameters
LLAMA_API struct llama_unet_params llama_unet_get_params(const struct llama_unet_ctx * ctx);

// Check if U-Net uses SDXL additional conditioning
LLAMA_API bool llama_unet_uses_additional_cond(const struct llama_unet_ctx * ctx);

// Get the expected latent spatial size for a given image size
// image_size: image dimension (assumes square images)
// Returns: latent spatial size (image_size / 8 for SD models)
LLAMA_API int llama_unet_get_latent_size(const struct llama_unet_ctx * ctx, int image_size);

//
// Memory optimization options
//
// These options allow trading computation speed for reduced memory usage,
// enabling large models to run on GPUs with limited VRAM.
//

struct llama_unet_memory_options {
    int attention_slice_size;  // 0=disabled, >0=slice attention to this many heads at a time
    bool cpu_offload;          // Offload weights to CPU between layers
};

// Get default memory options (no optimizations)
LLAMA_API struct llama_unet_memory_options llama_unet_default_memory_options(void);

// Set memory optimization options
LLAMA_API void llama_unet_set_memory_options(
    struct llama_unet_ctx * ctx,
    struct llama_unet_memory_options options);

// Get current memory optimization options
LLAMA_API struct llama_unet_memory_options llama_unet_get_memory_options(
    const struct llama_unet_ctx * ctx);

//
// Step caching
//
// Cache U-Net forward pass outputs between diffusion steps.
// On "full" steps, all blocks are computed and the output cached.
// On "cached" steps, the cached output is reused directly.
//

// Initialize step cache for a generation session
LLAMA_API void llama_unet_cache_init(
    struct llama_unet_ctx * ctx,
    int total_steps,
    int cache_interval,
    float start_ratio,
    float end_ratio);

// Check if this step should use cached output
LLAMA_API bool llama_unet_cache_should_skip(
    const struct llama_unet_ctx * ctx,
    int step);

// Reset step cache state
LLAMA_API void llama_unet_cache_reset(struct llama_unet_ctx * ctx);

// Forward pass with caching support
// On full steps: computes normally, caches output
// On cached steps: returns cached output
LLAMA_API struct ggml_tensor * llama_unet_forward_cached(
    struct llama_unet_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * latent,
    const struct ggml_tensor * timestep,
    const struct ggml_tensor * text_embed,
    const struct ggml_tensor * pooled_embed,
    const struct ggml_tensor * additional_cond,
    int step);

// Forward pass with ControlNet residuals
// cn_residual_data: array of float arrays (one per residual, from ControlNet compute)
// cn_residual_shapes: array of [ne0, ne1, ne2, ne3] per residual
// n_cn_residuals: number of residuals (13 for SD1.5)
LLAMA_API struct ggml_tensor * llama_unet_forward_controlnet(
    struct llama_unet_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * latent,
    const struct ggml_tensor * timestep,
    const struct ggml_tensor * text_embed,
    const struct ggml_tensor * text_embed_2,
    const struct ggml_tensor * added_cond,
    const float ** cn_residual_data,
    const int64_t (* cn_residual_shapes)[4],
    int n_cn_residuals);

// Forward pass with IP-Adapter image conditioning
// ip_features: pre-computed per-layer K,V features from llama_ip_adapter_compute()
//              Pass NULL to disable IP-Adapter (equivalent to regular forward)
LLAMA_API struct ggml_tensor * llama_unet_forward_ip_adapter(
    struct llama_unet_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * latent,
    const struct ggml_tensor * timestep,
    const struct ggml_tensor * text_embed,
    const struct ggml_tensor * text_embed_2,
    const struct ggml_tensor * added_cond,
    const struct llama_ip_adapter_features * ip_features);

// Get number of named tensors in the model (for LoRA application)
LLAMA_API int llama_unet_get_num_tensors(const struct llama_unet_ctx * ctx);

// Get all named tensors (caller provides arrays of size get_num_tensors)
// names[i] points to internal storage, valid for lifetime of ctx
LLAMA_API void llama_unet_get_all_tensors(
    const struct llama_unet_ctx * ctx,
    const char ** names,
    struct ggml_tensor ** tensors);

#ifdef __cplusplus
}
#endif

#endif // LLAMA_UNET_H
