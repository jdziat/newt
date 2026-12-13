#ifndef LLAMA_DIT_H
#define LLAMA_DIT_H

#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

//
// Llama DiT/MMDiT Denoiser
//
// Implements the Diffusion Transformer (DiT) and Multimodal DiT (MMDiT) architectures
// for FLUX and Stable Diffusion 3 models.
//
// Key differences from U-Net:
// - No convolutions in main path - pure attention-based
// - Patchify input: Convert image to sequence of patches (like ViT)
// - AdaLN conditioning: Modulate LayerNorm with timestep (Adaptive Layer Norm)
// - Rotary embeddings (RoPE): For positional encoding
//
// Architecture overview:
// Input: noisy_latent [B, C, H, W] + timestep + text_embeddings
//
// x = patchify(noisy_latent)           # [B, N, D] where N = (H/p) * (W/p)
// x = x + pos_embed                    # Add positional embedding (RoPE or learned)
// t_emb = timestep_embedding(timestep) # [B, D]
//
// # For FLUX: Double blocks (joint text-image) then single blocks (image only)
// for block in double_blocks:
//     x, txt = block(x, txt, t_emb)    # Joint attention
//
// for block in single_blocks:
//     x = block(x, t_emb)              # Image self-attention
//
// # For SD3 MMDiT: Joint attention throughout
// for block in mmdit_blocks:
//     x = block(x, txt, t_emb)         # Multimodal attention
//
// x = unpatchify(x)                    # [B, C, H, W]
//
// Key components:
// - Patchify/Unpatchify: Convert between spatial and sequence representations
// - AdaLN-Zero: Adaptive LayerNorm modulated by timestep embedding
// - RoPE: Rotary position embeddings for attention
// - FLUX: 19 double blocks + 38 single blocks, 12B params
// - SD3: MMDiT blocks with joint text-image attention
//
// Model specifications:
// - FLUX.1 Dev:     12B params, 3072 hidden, 24 heads, flow matching
// - FLUX.1 Schnell: 12B params, distilled for fast inference
// - SD3 Medium:     2B params, 1536 hidden, 24 heads, joint attention
// - SD3 Large:      8B params, 2048 hidden, 38 layers
//

//
// DiT context (opaque)
//

struct llama_dit_ctx;

//
// DiT model type
//

enum llama_dit_type {
    LLAMA_DIT_FLUX_DEV     = 0,  // FLUX.1 Dev (12B params)
    LLAMA_DIT_FLUX_SCHNELL = 1,  // FLUX.1 Schnell (distilled)
    LLAMA_DIT_SD3_MEDIUM   = 2,  // Stable Diffusion 3 Medium (2B)
    LLAMA_DIT_SD3_LARGE    = 3,  // Stable Diffusion 3 Large (8B)
    LLAMA_DIT_UNKNOWN      = 4,
    LLAMA_DIT_FLUX2_DEV    = 5,  // FLUX.2 Dev (improved architecture)
    LLAMA_DIT_FLUX2_KLEIN  = 6,  // FLUX.2 Klein (smaller/faster variant)
    LLAMA_DIT_FLUX_KONTEXT = 7,  // FLUX Kontext (image editing with conditioning)
    LLAMA_DIT_QWEN_IMAGE   = 8,  // Qwen-Image (20B MMDiT txt2img)
    LLAMA_DIT_QWEN_IMAGE_EDIT = 9,  // Qwen-Image-Edit (20B MMDiT img2img)
    LLAMA_DIT_CHROMA       = 10, // Chroma (8.9B, FLUX-like with distilled guidance)
    LLAMA_DIT_Z_IMAGE      = 11, // Z-Image (6.15B, S3-DiT single-stream)
    LLAMA_DIT_WAN          = 12, // Wan 2.1/2.2 (40-layer cross-attention DiT for video)
    LLAMA_DIT_PIXART_SIGMA = 13, // PixArt-Sigma (600M, cross-attention DiT with AdaLN-Single)
    LLAMA_DIT_HUNYUAN_VIDEO = 14, // HunyuanVideo 1.0 (13B, FLUX-like dual+single for video)
    LLAMA_DIT_HUNYUAN_DIT   = 15, // Hunyuan-DiT (1.5B, encoder-decoder cross-attn DiT for image)
    LLAMA_DIT_LTX_VIDEO     = 16, // LTX Video v1 (2B, cross-attention DiT for video)
    LLAMA_DIT_LUMINA2       = 17, // Lumina-Image 2.0 (2.6B, single-stream joint DiT)
    LLAMA_DIT_MOCHI         = 18, // Mochi (10B, asymmetric dual-stream DiT for video)
    LLAMA_DIT_SANA          = 19, // Sana (600M-4.8B, linear attention DiT with GLUMBConv)
    LLAMA_DIT_AURAFLOW      = 20, // AuraFlow v0.3 (6.8B, hybrid MMDiT+single-stream)
    LLAMA_DIT_SD35_MEDIUM       = 21, // Stable Diffusion 3.5 Medium (2.5B)
    LLAMA_DIT_SD35_LARGE        = 22, // Stable Diffusion 3.5 Large (8B)
    LLAMA_DIT_SD35_LARGE_TURBO  = 23, // Stable Diffusion 3.5 Large Turbo (8B, distilled)
    LLAMA_DIT_PIXART_ALPHA      = 24, // PixArt-Alpha (600M, cross-attention DiT)
    LLAMA_DIT_OPENSORA          = 25, // OpenSora STDiT (1.2B, spatial-temporal factored attention)
    LLAMA_DIT_LATTE             = 26, // Latte (700M, alternating spatial/temporal DiT for video)
    LLAMA_DIT_KREA2             = 27, // Krea-2-Turbo (12.9B single-stream DiT, GQA 48:12, text-fusion refiner)
    LLAMA_DIT_QWEN_IMAGE_21     = 28, // Qwen-Image-2.1 (7B single-stream DiT, 32 blocks, shared modulation, 64-ch latents)
};

//
// Backend preference
//
// Which ggml backend the DiT should run on. AUTO is 0, so a caller that
// zero-initialises `llama_dit_params` -- or takes it from
// `llama_dit_default_params` and never touches this field -- keeps the
// historical behaviour exactly: pick the best available device, unless the
// LLAMA_DIT_FORCE_CPU environment variable is set.
//
// CPU is the in-process equivalent of that environment variable, for callers
// (the LoRA trainer) that need a CPU context for one load without imposing it
// on every other DiT load in the process. It is checked BEFORE the environment
// variable; the variable stays an operator-facing override on the AUTO path.
enum llama_dit_backend {
    LLAMA_DIT_BACKEND_AUTO = 0,   // ggml_backend_init_best(), env may force CPU
    LLAMA_DIT_BACKEND_CPU  = 1,   // CPU, regardless of the environment
};

//
// DiT parameters (from GGUF metadata or explicit configuration)
//

struct llama_dit_params {
    enum llama_dit_type type;

    // Backend selection. Defaults to AUTO (value 0) for every existing caller.
    enum llama_dit_backend backend_pref;

    // Model dimensions
    int hidden_size;              // Model hidden dimension (3072 for FLUX, 1536 for SD3-Medium)
    int num_heads;                // Number of attention heads (24 for FLUX/SD3)
    int head_dim;                 // Dimension per head (hidden_size / num_heads)

    // Block configuration
    int num_double_blocks;        // Number of double (joint) blocks (19 for FLUX)
    int num_single_blocks;        // Number of single (image-only) blocks (38 for FLUX)
    int num_mmdit_blocks;         // Number of MMDiT blocks (for SD3)

    // Input/output configuration
    int in_channels;              // Input latent channels (16 for FLUX/SD3)
    int out_channels;             // Output latent channels (16 for FLUX/SD3)
    int patch_size;               // Patch size for patchify (2 typically)

    // Text conditioning
    int context_dim;              // Text embedding dimension (4096 for FLUX T5, 2048 for SD3)
    int pooled_dim;               // Pooled text embedding dimension (768 for CLIP)

    // Position embedding
    bool use_rope;                // Use rotary position embeddings (true for FLUX)
    int max_seq_len;              // Maximum sequence length for position embeddings
    float rope_theta;             // RoPE theta base (10000.0 default)

    // MLP configuration
    int mlp_ratio;                // MLP hidden dim = hidden_size * mlp_ratio (4 default)
    float mlp_dropout;            // Dropout rate (0.0 for inference)

    // Normalization
    float norm_eps;               // LayerNorm epsilon (1e-6)
    bool qk_norm;                 // Apply QK normalization (true for FLUX)

    // FLUX-specific
    bool guidance_embed;          // Use guidance embedding for classifier-free guidance
    int guidance_embed_dim;       // Guidance embedding dimension

    // SD3-specific
    bool joint_attention;         // Use joint text-image attention (true for SD3)

    // Skip-Layer Guidance
    const int * skip_layers;      // Layer indices to skip for SLG (NULL = none)
    int n_skip_layers;            // Number of layers to skip

    // Chroma-specific
    int chroma_approx_layers;     // Number of ChromaApproximator MLP layers (5)
    bool chroma_use_t5_mask;      // Mask T5 padding tokens
    bool chroma_use_dit_mask;     // Mask in DiT attention

    // Z-Image-specific
    int num_refine_layers;        // Refinement layers (2 each for text and image)
    int num_kv_heads;             // Grouped query attention KV heads
    float rope_axes[3];           // RoPE axes dimensions [32, 48, 48]
    int ffn_multiplier_num;       // FFN ratio numerator (8)
    int ffn_multiplier_den;       // FFN ratio denominator (3)

    // Krea-2-specific text-fusion refiner (two-stage small stack; see ## Refiner Fusion)
    int refiner_layerwise_layers; // fusion blocks across the tap axis (Krea-2: 2)
    int refiner_token_layers;     // refiner blocks across the token seq  (Krea-2: 2)
    int refiner_taps;             // # Qwen3-VL taps stacked & projected  (Krea-2: 12)
    int refiner_heads;            // refiner attention heads (Krea-2: 20)
    int refiner_kv_heads;         // refiner KV heads (Krea-2: 20, full MHA)
    int refiner_dim;              // refiner width == conditioning dim (Krea-2: 2560)
    int refiner_ffn_hidden;       // refiner SwiGLU hidden (Krea-2: 6912)

    // Sana-specific
    int cross_attn_heads;         // Cross-attention head count (differs from self-attn)
    int cross_attn_head_dim;      // Cross-attention head dim
    float glumbconv_expand_ratio; // GLUMBConv expansion ratio (2.5 default)
};

//
// Default parameters
//

// Get default DiT parameters for a specific model type
LLAMA_API struct llama_dit_params llama_dit_default_params(enum llama_dit_type type);

//
// DiT lifecycle
//

// Load DiT from a GGUF model file
// Returns NULL on failure
LLAMA_API struct llama_dit_ctx * llama_dit_load(const char * model_path);

// Load DiT from a GGUF model file with custom parameters
// Returns NULL on failure
LLAMA_API struct llama_dit_ctx * llama_dit_load_with_params(
    const char * model_path,
    struct llama_dit_params params);

// Create DiT context without loading weights (for building graphs)
// Returns NULL on failure
LLAMA_API struct llama_dit_ctx * llama_dit_create(struct llama_dit_params params);

// Free the DiT context
LLAMA_API void llama_dit_free(struct llama_dit_ctx * ctx);

//
// DiT forward pass
//

// Predict noise/velocity for a single timestep
// latent:       Noisy latent tensor [B, C, H, W] or [C, H, W]
// timestep:     Current timestep value(s) [B] or scalar (range 0-1 for flow matching)
// text_embed:   Text conditioning [B, seq_len, context_dim] or [seq_len, context_dim]
// pooled_embed: Pooled text embedding [B, pooled_dim] or [pooled_dim] (for AdaLN)
// guidance:     Guidance scale for classifier-free guidance (FLUX only, optional)
// Returns:      Predicted noise/velocity tensor [B, C, H, W] or [C, H, W]
LLAMA_API struct ggml_tensor * llama_dit_forward(
    struct llama_dit_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * latent,
    const struct ggml_tensor * timestep,
    const struct ggml_tensor * text_embed,
    const struct ggml_tensor * pooled_embed,
    const struct ggml_tensor * guidance);

// Predict noise/velocity with reference image conditioning (Qwen-Image Edit mode)
// ref_latent:      Reference image latent [C, H, W] (VAE-encoded)
// modulate_index:  Per-patch modulation selector [N_total] (0.0=current, 1.0=reference)
//                  N_total = num_current_patches + num_ref_patches
// When ref_latent is provided, the model uses dual timestep embedding:
//   - Current patches: actual timestep embedding
//   - Reference patches: zero timestep embedding (fully denoised)
// Returns: Predicted noise/velocity for current patches only [C, H, W]
LLAMA_API struct ggml_tensor * llama_dit_forward_edit(
    struct llama_dit_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * latent,
    const struct ggml_tensor * timestep,
    const struct ggml_tensor * text_embed,
    const struct ggml_tensor * pooled_embed,
    const struct ggml_tensor * guidance,
    const struct ggml_tensor * ref_latent,
    const struct ggml_tensor * modulate_index);

// Install Qwen 2.1 reference conditioning. Each VLM row has slot_id -1 for
// text or the reference index for a visual slot (four latent tokens per slot).
// Latents are normalized planar [W,H,64] tensors. Data is copied and remains
// installed until cleared with n_images=0. A change invalidates the DiT graph.
LLAMA_API int llama_dit_qwen21_set_references(
    struct llama_dit_ctx * ctx,
    const struct ggml_tensor * const * latents, int n_images,
    const int32_t * slot_ids, int n_slots);

// Predict noise/velocity for a batch of latents
LLAMA_API struct ggml_tensor * llama_dit_forward_batch(
    struct llama_dit_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * latents,
    const struct ggml_tensor * timesteps,
    const struct ggml_tensor * text_embeds,
    const struct ggml_tensor * pooled_embeds,
    const struct ggml_tensor * guidances);

//
// Graph building (for advanced users)
//

// Build the DiT computation graph
// Returns the output tensor of the graph
LLAMA_API struct ggml_tensor * llama_dit_build_graph(
    struct llama_dit_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_cgraph * graph,
    struct ggml_tensor * latent,
    struct ggml_tensor * timestep,
    struct ggml_tensor * text_embed,
    struct ggml_tensor * pooled_embed,
    struct ggml_tensor * guidance);

//
// Patchify/Unpatchify utilities
//

// Convert spatial latent to sequence of patches
// latent: [B, C, H, W]
// Returns: [B, N, D] where N = (H/p) * (W/p), D = C * p * p
LLAMA_API struct ggml_tensor * llama_dit_patchify(
    struct llama_dit_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * latent);

// Convert sequence of patches back to spatial latent
// patches: [B, N, D]
// height, width: target spatial dimensions
// Returns: [B, C, H, W]
LLAMA_API struct ggml_tensor * llama_dit_unpatchify(
    struct llama_dit_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * patches,
    int height,
    int width);

//
// Timestep/conditioning utilities
//

// Create sinusoidal timestep embedding
// timesteps: [B] tensor of timestep values (0-1 for flow matching)
// dim: embedding dimension
// Returns: [B, dim] embedding
LLAMA_API struct ggml_tensor * llama_dit_timestep_embedding(
    struct ggml_context * gctx,
    struct ggml_tensor * timesteps,
    int dim,
    float scale
#ifdef __cplusplus
        = 1000.0f
#endif
    );

// Apply AdaLN modulation
// Computes: x = norm(x) * (1 + scale) + shift
// Where scale, shift come from the conditioning MLP
LLAMA_API struct ggml_tensor * llama_dit_adaln_modulation(
    struct llama_dit_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * x,
    struct ggml_tensor * shift,
    struct ggml_tensor * scale);

//
// RoPE utilities
//

// Create 2D rotary position embeddings for patches
// height, width: spatial dimensions after patchify
// dim: embedding dimension per head
// Returns: position embeddings for RoPE application
LLAMA_API struct ggml_tensor * llama_dit_rope_2d(
    struct ggml_context * gctx,
    int height,
    int width,
    int dim,
    float theta);

//
// Utility functions
//

// Get DiT type name as string
LLAMA_API const char * llama_dit_type_name(enum llama_dit_type type);

// True for DiT architectures whose attention must not use ggml_flash_attn_ext.
// Qwen-Image's joint attention produces NaN under the CUDA flash-attention
// kernel on Blackwell (sm_120) even with GGML_PREC_F32; the manual softmax path
// is correct and ~equally fast for its small image sequence. Flash attention is
// still auto-detected per backend for every other arch.
//
// Krea-2-Turbo was on this list as a bring-up precaution and came OFF on
// 2026-09-05, after FA was measured end to end on the Blackwell host: it is a
// different attention path (single-stream GQA, no joint cross-attention), it
// renders clean at 512x512 and 1024x1024 (PSNR 44.1 / 44.0 dB against the
// manual path, no NaN), and it is ~12% faster. A key-padding mask still forces
// the manual path -- ggml_flash_attn_ext cannot take a query-broadcast bias.
LLAMA_API bool llama_dit_arch_disables_flash_attn(enum llama_dit_type type);

// Resolves the flash-attention decision at DiT load. Precedence:
//   no_env (LLAMA_NO_FLASH_ATTN)  > force_env (LLAMA_FORCE_FLASH_ATTN) > arch policy > backend support.
// backend_supports=false always wins (there is nothing to force); force_env
// bypasses llama_dit_arch_disables_flash_attn and is debug-only, meant
// for re-checking an arch's FA policy on new hardware (e.g. Blackwell).
LLAMA_API bool llama_dit_resolve_flash_attn(enum llama_dit_type type, bool backend_supports, bool no_env, bool force_env);

// Get the number of parameters in the model
LLAMA_API uint64_t llama_dit_n_params(const struct llama_dit_ctx * ctx);

// Get the hidden size
LLAMA_API int llama_dit_get_hidden_size(const struct llama_dit_ctx * ctx);

// Get the number of attention heads
LLAMA_API int llama_dit_get_num_heads(const struct llama_dit_ctx * ctx);

// Get the context dimension (text conditioning size)
LLAMA_API int llama_dit_get_context_dim(const struct llama_dit_ctx * ctx);

// Get the patch size
LLAMA_API int llama_dit_get_patch_size(const struct llama_dit_ctx * ctx);

// ── WILL THE BACKEND BE ABLE TO ALLOCATE THIS GRAPH? ────────────────────────
//
// Phase 3 review, the merge blocker. Admission costed the HOST-side working
// arena and nothing costed the DEVICE-side graph buffer, so a request could be
// admitted on 1.2 GiB of host arithmetic and then fail every one of its forward
// passes on an 11 GB Vulkan allocation. The two constraints had been decoupled.
//
// `tokens` is the patchified sequence length the forward pass will build a
// graph over. Returns false when the graph is beyond what this DiT's backend
// can allocate, and writes an explanation naming the device memory it has.
//
// A BOUND DERIVED FROM THE MODEL'S WIDTH, ANCHORED ON ONE MEASUREMENT. The
// per-token cost is `llama_dit_graph_bytes_per_token` below; it scales
// with `hidden_size`, so a wider DiT is costed as a wider DiT rather than
// sharing the narrow one's constant (Phase 4, review finding 19). It is still
// the *second* line of defence, not the only one -- a forward pass that fails
// anyway now fails the render loudly (that is the Phase-3 review's finding 2),
// so being wrong here costs an honest 500 rather than a silent 200.
//
// Returns true when there is no device to ask (CPU backend, or no backend yet):
// a host-memory render is bounded by the arena arithmetic that already ran.
LLAMA_API bool llama_dit_backend_can_fit(
    const struct llama_dit_ctx * ctx,
    int64_t tokens,
    char * err,
    size_t err_size);

// The device graph cost of ONE patchified token, for this DiT and for a DiT of
// a given width. Pure, and exposed so a test can pin the calibration against
// the measurement it came from rather than let it drift silently (Phase 4,
// review finding 19). `hidden_size <= 0` assumes the model the residency was
// measured on (Wan 2.1 1.3B, hidden 1536), so the calibration point is
// reproducible without loading anything.
LLAMA_API size_t llama_dit_graph_bytes_per_token_for_width(int hidden_size);
LLAMA_API size_t llama_dit_graph_bytes_per_token(
    const struct llama_dit_ctx * ctx);

// The device-side admission policy itself, taking bytes rather than tokens, so
// architectures that are not DiTs can be admitted by the SAME headroom rule
// (Phase 4, review finding 18 -- CogVideoX, SVD and the plain U-Net video path
// were not costed at all). `what` names the graph in the refusal text.
//
// Returns true when there is no backend or no device memory figure to refuse
// against; a caller that wants a different default must not call this.
LLAMA_API bool llama_graph_backend_fits(
    ggml_backend_t backend,
    size_t need_bytes,
    const char * what,
    char * err,
    size_t err_size);

// The patchified token count a video latent of this geometry produces, which is
// what the graph is built over. Exposed so admission can ask the question
// without reproducing the patch arithmetic.
LLAMA_API int64_t llama_dit_video_tokens(
    const struct llama_dit_ctx * ctx,
    int latent_w,
    int latent_h,
    int num_frames);

// Get DiT parameters
LLAMA_API struct llama_dit_params llama_dit_get_params(const struct llama_dit_ctx * ctx);

// Check if DiT uses RoPE
LLAMA_API bool llama_dit_uses_rope(const struct llama_dit_ctx * ctx);

// Check if DiT uses guidance embedding (FLUX)
LLAMA_API bool llama_dit_uses_guidance(const struct llama_dit_ctx * ctx);

// Get the expected latent spatial size for a given image size
// image_size: image dimension (assumes square images)
// Returns: latent spatial size (image_size / 8 for FLUX/SD3)
LLAMA_API int llama_dit_get_latent_size(const struct llama_dit_ctx * ctx, int image_size);

// Get the number of patches for a given latent size
// latent_h, latent_w: latent spatial dimensions
// Returns: number of patches (latent_h / patch_size) * (latent_w / patch_size)
LLAMA_API int llama_dit_get_num_patches(const struct llama_dit_ctx * ctx, int latent_h, int latent_w);

// Set the number of temporal frames for 3D RoPE (video generation)
// Must be called before llama_dit_forward() for video DiT models (Wan)
// For image models, this is 1 (default)
LLAMA_API void llama_dit_set_num_frames(struct llama_dit_ctx * ctx, int num_frames);

//
// Step caching (easycache)
//
// Cache transformer block outputs between diffusion steps.
// On "full" steps, all blocks are computed and outputs cached.
// On "cached" steps, specified blocks are skipped and cached outputs reused.
//

// Initialize step cache for a generation session
// total_steps:     Total denoising steps
// cache_interval:  Full step every N steps (2 = every other step is cached)
// start_ratio:     Start caching after this fraction (0.0 = from start)
// end_ratio:       Stop caching after this fraction (1.0 = until end)
LLAMA_API void llama_dit_cache_init(
    struct llama_dit_ctx * ctx,
    int total_steps,
    int cache_interval,
    float start_ratio,
    float end_ratio);

// Check if this step should use cached block outputs
// Returns true if this is a "cached" step (blocks can be skipped)
LLAMA_API bool llama_dit_cache_should_skip(
    const struct llama_dit_ctx * ctx,
    int step);

// Reset/free step cache state (call after generation completes)
LLAMA_API void llama_dit_cache_reset(struct llama_dit_ctx * ctx);

// Forward pass with block caching support
// On full steps: computes all blocks, caches outputs
// On cached steps: skips cacheable blocks, uses cached outputs
// step: current denoising step index
LLAMA_API struct ggml_tensor * llama_dit_forward_cached(
    struct llama_dit_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * latent,
    const struct ggml_tensor * timestep,
    const struct ggml_tensor * text_embed,
    const struct ggml_tensor * pooled_embed,
    const struct ggml_tensor * guidance,
    int step);

// Get number of named tensors in the model (for LoRA application)
LLAMA_API int llama_dit_get_num_tensors(const struct llama_dit_ctx * ctx);

// Get all named tensors (caller provides arrays of size get_num_tensors)
// names[i] points to internal storage, valid for lifetime of ctx
LLAMA_API void llama_dit_get_all_tensors(
    const struct llama_dit_ctx * ctx,
    const char ** names,
    struct ggml_tensor ** tensors);

// ── FLUX.2 Klein reference conditioning ─────────────────────────────────────
// Reference images ride the DiT sequence as extra CLEAN tokens: each reference
// is VAE-encoded, 2x2-patchified, batch-norm normalized, packed to (h*w) rows
// of 128 channels, and given its own RoPE grid at T = 10 + 10*i (the generated
// latent is T=0). diffusers Flux2KleinPipeline._prepare_image_ids, scale=10.
//
// The DiT only needs the true GRID GEOMETRY: the caller concatenates the clean
// reference tokens onto the latent itself (planar, [N_total, 1, 128]) and this
// setter tells the forward how that flat sequence decomposes into grids so the
// RoPE table can be built per grid. grids[0] MUST be the generated latent's
// grid (t_pos 0); references follow with t_pos 10, 20, ... Set before a
// forward; cleared with n_grids=0. The forward returns the full sequence's
// output -- the caller slices the first grid's tokens back out.
struct llama_klein_ref_grid { int t_pos; int h; int w; };

LLAMA_API void llama_dit_set_klein_ref_grids(
    struct llama_dit_ctx * ctx,
    const struct llama_klein_ref_grid * grids, int n_grids);

// ── Krea-2-Turbo text conditioning ──────────────────────────────────────────
// Runs the co-located text-fusion refiner (2 layerwise blocks across the tap
// axis -> learned 12->1 projector -> 2 refiner blocks across the token
// sequence) on the stack of Qwen3-VL layer taps. The refiner weights live
// inside the DiT context, so the conditioning path calls in here rather than
// building the graph itself.
//
// `taps` is [n_taps * refiner_dim, txt_seq] F32 -- exactly the layout the
// text encoder's multi-layer capture produces (per token, the taps stacked in
// capture order). Returns the fused [refiner_dim, txt_seq] F32 stream
// allocated in `gctx`, or NULL. Text is fixed across the sampling steps, so
// call this ONCE per generation and reuse the result; the 2560 -> 6144 txtmlp
// projection is applied inside the DiT forward.
// Number of REQUIRED Krea-2 tensor groups the loader could not resolve: 0 on a
// healthy krea2 context, -1 for any other arch (which does not track this) or a
// NULL context. `llama_dit_load*` already REFUSES a krea2 GGUF with a
// non-zero count -- this accessor exists so the invariant can be asserted
// rather than only logged, since every consumer of these tensors is
// null-guarded and a partially-wired graph still yields finite output.
// `last.down` / `last.up` are dead weights and are not part of the required set.
LLAMA_API int llama_dit_krea2_missing_tensors(
    const struct llama_dit_ctx * ctx);

// `text_mask` (optional) is the reference's `prompt_embeds_mask` over the same
// txt_seq axis: 1.0 for a real token, 0.0 for a PAD token of the padded
// [prefix | prompt | PAD... | suffix] layout. When non-NULL the refiner's TOKEN
// blocks mask the padded keys (the layerwise blocks never do -- the reference
// passes no mask there). NULL reproduces the unpadded behaviour exactly.
LLAMA_API struct ggml_tensor * llama_dit_krea2_fuse_text(
    struct llama_dit_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * taps,
    const float * text_mask);

// Install the Krea-2 text key-padding mask used by every subsequent
// llama_dit_forward: `mask[i]` is 1.0 for a real text token and 0.0 for a
// PAD token, over the txt_seq axis of the text stream handed to the forward.
// Padded TEXT keys are then masked for every query in all 28 single-stream
// blocks; image keys are never masked. Pass mask=NULL (or n_tokens=0) to clear
// it, which restores the unmasked graph exactly.
LLAMA_API void llama_dit_krea2_set_text_mask(
    struct llama_dit_ctx * ctx,
    const float * mask,
    int n_tokens);

// ── Krea-2 in-context REFERENCE tokens ──────────────────────────────────────
// 1..N reference images ride the Krea-2 stream as extra CLEAN tokens between
// the text and the target latent:  [ text | ref_1 ... ref_N | target ].
// Reproduces the ComfyUI `krea2edit` node the community identity-edit adapter
// was trained against (see Krea-2 in-context notes; 
// 2026-09-05-krea2-incontext-resolved-facts.md, `## Stream layout & ids`):
//
//   * refs go through the SAME patch embed as the target and share the target's
//     single timestep vector -- they are never noised and never re-timestamped;
//   * 3-axis RoPE ids are FLOAT triples: text (0,0,0), target (0, r, c), and
//     ref i (1-based) (i, r + off_h, c + off_w) with
//         off = max(0, (target_grid - ref_grid) / 2)
//     which is HALF-INTEGER when the difference is odd. RoPE is continuous, so
//     the fractional centering is exact rather than an approximation;
//   * only the target rows leave the final layer -- the caller's output tensor
//     is the target's shape, unchanged from a no-reference forward.
//
// `latents[i]` is one reference's VAE latent in the same ggml [W, H, C] layout
// llama_dit_forward takes for the target (W fastest), already scaled into
// the model's latent space by the caller; W = 2*grids[i].gw, H = 2*grids[i].gh,
// C = params.in_channels. A ref grid may not exceed the target grid on either
// axis (the fit geometry guarantees it); a forward whose target is smaller is
// REFUSED rather than silently re-centered.
//
// At most LLAMA_KREA2_MAX_REFS references are accepted. NOTE the shipped
// adapter (krea2_identity_edit v1.2) was TRAINED with at most 2; 3 and 4 are
// allowed by the stream but are outside what the weights ever saw.
//
// Set once per generation; every subsequent llama_dit_forward carries the
// same references, which is what makes the Krea-2 Base CFG uncond forward see
// them too. Pass n=0 (or latents=NULL) to clear -- a cleared context is
// BIT-IDENTICAL to one that never had references set.
// Returns 0 on success, -1 on refusal (the reference state is then cleared).
#define LLAMA_KREA2_MAX_REFS 4

struct llama_krea2_ref_grid { int gh; int gw; };  // TOKEN grid (latent/2)

LLAMA_API int llama_dit_krea2_set_references(
    struct llama_dit_ctx * ctx,
    const float * const * latents,
    const struct llama_krea2_ref_grid * grids,
    int n);

// ── Trainable Krea-2 LoRA adapters ─────────────────────────────────────────
//
// These attach F32 low-rank A/B pairs to the Krea-2 LoRA target weights and
// route the matching matmuls through them, so a training loop can mark A and B
// as the only ggml_opt parameters while the quantized base weights stay frozen
// and byte-identical. The pairs live on the DiT's own backend and are freed by
// llama_dit_krea2_lora_free (and by llama_dit_free).
//
// Init is the standard LoRA one: A ~ N(0, 1/rank), B = 0. B == 0 makes the
// injected term identically zero, so a forward with the pairs installed is
// BIT-identical to one without them -- that is the step-zero contract the
// merge formula W' = W + (alpha/rank)*scale*(B@A) requires.
//
// `scope` selects the target set:
//   "official" -- the v1 training scope: blocks.N.attn.{wq,wk,wv,wo,gate} and
//                 blocks.N.mlp.{gate,up,down} for every block, plus
//                 `first.weight` and `last.linear.weight` (226 targets on the
//                 shipped 28-block checkpoint).
//   "attention" -- experimental, only blocks.N.attn.{wq,wk,wv,wo,gate};
//                  140 targets on the shipped 28-block checkpoint.
//   "full"     -- "official" plus the text side: txtfusion.{layerwise,refiner}
//                 blocks' same sub-modules, txtfusion.projector, tmlp.*,
//                 tproj.1 and txtmlp.* (264 targets -- the pair count of the
//                 shipped Krea style adapters).
// NOTE: v1 trains with "official". "full" enumerates and saves the text-side
// pairs, but the text-fusion refiner runs OUTSIDE the v1 training graph (its
// text stream is cached pre-fused), so those pairs receive no gradient there.
//
// Returns the number of pairs created, or -1 (not a krea2 context, bad rank,
// unknown scope, allocation failure). Creating pairs invalidates the cached
// forward graph; so does freeing them.
LLAMA_API int llama_dit_krea2_lora_create(
    struct llama_dit_ctx * ctx,
    int rank,
    float alpha,
    const char * scope,
    uint32_t seed);

// Fill `out` (capacity `cap`) with the A/B tensors in a stable order -- A then
// B for each target, targets in ascending GGUF-name order. Returns the number
// written (2 * pairs), or -1 if `cap` is too small.
LLAMA_API int llama_dit_krea2_lora_params(
    struct llama_dit_ctx * ctx,
    struct ggml_tensor ** out,
    int cap);

// Write the pairs as a LoRA GGUF that llama_lora_load/apply reads:
// tensors `<gguf weight name>.lora_a` [in, rank] and `.lora_b` [rank, out] in
// F32, KVs general.architecture="lora", lora.base_arch="krea2", lora.rank,
// lora.alpha, lora.name. `extra_kv` is an optional NULL-terminated array of
// key/value string pairs written verbatim as string KVs.
LLAMA_API bool llama_dit_krea2_lora_save(
    struct llama_dit_ctx * ctx,
    const char * path,
    const char * lora_name,
    const char ** extra_kv);

// Detach and free every LoRA pair. Base weights are untouched, so the forward
// returns to the bit-identical pre-create result.
LLAMA_API void llama_dit_krea2_lora_free(struct llama_dit_ctx * ctx);

#ifdef __cplusplus
}
#endif

#endif // LLAMA_DIT_H
