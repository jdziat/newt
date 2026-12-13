#ifndef LLAMA_DIFFUSION_H
#define LLAMA_DIFFUSION_H

#include "llama.h"
#include "llama-vae.h"
#include "llama-text-encoder.h"
#include "llama-unet.h"
#include "llama-scheduler.h"
#include "llama-media.h"

#include <stddef.h>
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

//
// Memory Optimization Parameters
//
// These settings allow trading off computation speed for reduced memory usage,
// enabling large models like FLUX (12B params) to run on consumer GPUs.
//
// VAE Tiling:
//   - Decodes large latents in overlapping tiles instead of all at once
//   - Reduces peak memory from O(H*W) to O(tile_size^2)
//   - Tiles are blended at boundaries to avoid visible seams
//   - Typical tile sizes: 256 (aggressive), 512 (balanced)
//
// Attention Slicing:
//   - Splits attention computation into sequential chunks
//   - Reduces peak VRAM by processing attention in parts
//   - Trade-off: slower but uses less memory
//   - Auto mode (0) calculates optimal slice count based on available memory
//
// CPU Offloading:
//   - Keeps model weights on CPU, transfers to GPU per-layer
//   - Essential for models that don't fit in GPU VRAM
//   - Significant performance impact but enables running large models
//

//
// Step Caching Configuration
//
// Step caching accelerates multi-step diffusion by reusing intermediate results:
//
// ucache: Caches the unconditional (negative prompt) model output.
//   Instead of running the model twice per step (cond + uncond for CFG),
//   the uncond output is recomputed every cache_interval steps and reused
//   in between. Nearly 2x speedup with minimal quality loss.
//
// easycache: Caches DiT transformer block outputs between steps.
//   On "full" steps, all blocks are computed and their outputs cached.
//   On "cached" steps, specified blocks are skipped and cached outputs
//   are reused. Effective for large DiT models (FLUX, Qwen-Image, SD3).
//

enum llama_cache_mode {
    LLAMA_CACHE_NONE       = 0,  // No caching (default)
    LLAMA_CACHE_UCACHE     = 1,  // Cache unconditional output
    LLAMA_CACHE_EASYCACHE  = 2,  // Cache DiT block outputs (includes ucache)
};

struct llama_cache_params {
    enum llama_cache_mode mode;  // Cache mode (default: NONE)
    int cache_interval;               // Recompute cached items every N steps (default: 2)
    float start_ratio;                // Start caching after this fraction of steps (default: 0.0)
    float end_ratio;                  // Stop caching after this fraction (default: 1.0)
};

// Get the cache mode name as a string
LLAMA_API const char * llama_cache_mode_name(enum llama_cache_mode mode);

struct llama_memory_params {
    // VAE tiling configuration
    int vae_tile_size;                // Tile size for VAE decode (0 = disabled, 256/512 typical)
    int vae_tile_overlap;             // Overlap between tiles in pixels (default: 64)

    // Denoiser tiling (MultiDiffusion) configuration
    int denoise_tile_size;            // Tile size in pixels for denoiser tiling (0 = disabled, 512 for SD1.5, 1024 for SDXL)
    int denoise_tile_overlap;         // Overlap in pixels between denoiser tiles (default: 128)

    // Attention slicing configuration
    int attention_slices;             // Number of slices (0 = auto, >0 = manual slice count)

    // CPU offloading
    bool cpu_offload;                 // Enable layer-by-layer CPU offloading

    // Memory limits
    size_t max_vram_mb;               // Target VRAM limit in MB (0 = unlimited)

    // Advanced options
    bool sequential_offload;          // Offload each layer immediately after use (more aggressive)
    bool enable_vae_slicing;          // Process VAE in latent channel slices (for very large images)
    int  vae_channel_slice_size;      // Number of latent channels per slice (default: 4, all at once)
};

//
// Default memory parameters
//

// Get default memory parameters (no optimizations enabled)
LLAMA_API struct llama_memory_params llama_memory_default_params(void);

// Get memory parameters optimized for low VRAM (8GB or less)
LLAMA_API struct llama_memory_params llama_memory_low_vram_params(void);

// Get memory parameters optimized for medium VRAM (8-16GB)
LLAMA_API struct llama_memory_params llama_memory_medium_vram_params(void);

// Get memory parameters for CPU offloading (runs on any system)
LLAMA_API struct llama_memory_params llama_memory_cpu_offload_params(void);

//
// Simplified memory management options
//
// This is a simplified interface to the memory optimization settings.
// For more fine-grained control, use llama_memory_params directly.
//

struct llama_diffusion_memory_options {
    bool vae_tiling;              // Enable VAE tiling
    int vae_tile_size;            // Tile size (default 512)
    int attention_slice_size;     // Attention slicing (0=disabled)
    bool cpu_offload;             // Keep weights on CPU, copy as needed
};

// Get default memory options (no optimizations)
LLAMA_API struct llama_diffusion_memory_options llama_diffusion_default_memory_options(void);

// Set the control image for ControlNet conditioning
// The image is copied internally and can be freed after this call
// Pass NULL to clear the control image
LLAMA_API void llama_diffusion_set_control_image(
    struct llama_diffusion_ctx * ctx,
    const struct llama_image * image);

// Set CLIP image embedding for IP-Adapter conditioning
// Must be called after pipeline creation and before image generation.
// The embedding data is copied and processed internally.
// embed_data: float array of CLIP image embedding [embed_dim * n_tokens]
// embed_dim:  CLIP embedding dimension (1024 for ViT-H, 1280 for ViT-bigG)
// n_tokens:   number of tokens (1 for global CLS, or n_patches for Plus)
// Returns 0 on success, -1 on failure
LLAMA_API int llama_diffusion_set_ip_image_embed(
    struct llama_diffusion_ctx * ctx,
    const float * embed_data, int embed_dim, int n_tokens);

// Set memory optimization options for an existing context (simplified interface)
LLAMA_API void llama_diffusion_set_memory_options(
    struct llama_diffusion_ctx * ctx,
    struct llama_diffusion_memory_options options);

// Get current memory optimization options (simplified interface)
LLAMA_API struct llama_diffusion_memory_options llama_diffusion_get_memory_options(
    const struct llama_diffusion_ctx * ctx);

//
// Llama Image Diffusion Pipeline
//
// Implements a complete image generation pipeline that integrates:
// - Text Encoders (CLIP/T5) for prompt conditioning
// - U-Net denoiser for iterative denoising
// - VAE encoder/decoder for latent space operations
// - Noise schedulers for controlling the diffusion process
//
// Supported operations:
// - Text-to-image (txt2img): Generate images from text prompts
// - Image-to-image (img2img): Transform images guided by text prompts
// - Inpainting: Selectively regenerate masked regions
//
// Pipeline stages:
// 1. Text encoding: prompt -> text embeddings
// 2. (Optional) Image encoding: input image -> latent (for img2img/inpaint)
// 3. Denoising loop: noisy latent -> clean latent (N steps with scheduler)
// 4. VAE decoding: clean latent -> RGB image
//
// Classifier-Free Guidance (CFG):
// - Runs the denoiser twice per step: with and without text conditioning
// - Interpolates: output = uncond + cfg_scale * (cond - uncond)
// - Higher cfg_scale (7.5-15) = stronger prompt adherence
//

//
// Diffusion pipeline context (opaque)
//

struct llama_diffusion_ctx;

//
// Diffusion model type
//

enum llama_diffusion_type {
    LLAMA_DIFFUSION_SD15        = 0,  // Stable Diffusion 1.5
    LLAMA_DIFFUSION_SD20        = 1,  // Stable Diffusion 2.0/2.1
    LLAMA_DIFFUSION_SDXL        = 2,  // Stable Diffusion XL
    LLAMA_DIFFUSION_FLUX        = 3,  // FLUX.1
    LLAMA_DIFFUSION_UNKNOWN     = 4,
    LLAMA_DIFFUSION_SD3_MEDIUM  = 5,  // Stable Diffusion 3 Medium (2B)
    LLAMA_DIFFUSION_SD3_LARGE   = 6,  // Stable Diffusion 3 Large (8B)
    LLAMA_DIFFUSION_FLUX2_DEV   = 7,  // FLUX.2 Dev (improved architecture)
    LLAMA_DIFFUSION_FLUX2_KLEIN = 8,  // FLUX.2 Klein (smaller/faster variant)
    LLAMA_DIFFUSION_FLUX_KONTEXT = 9,  // FLUX Kontext (image editing with conditioning)
    LLAMA_DIFFUSION_QWEN_IMAGE   = 10, // Qwen-Image (20B MMDiT txt2img)
    LLAMA_DIFFUSION_QWEN_IMAGE_EDIT = 11, // Qwen-Image-Edit (20B MMDiT img2img)
    LLAMA_DIFFUSION_CHROMA       = 12, // Chroma (8.9B, FLUX-like with distilled guidance)
    LLAMA_DIFFUSION_Z_IMAGE      = 13, // Z-Image (6.15B, S3-DiT single-stream)
    LLAMA_DIFFUSION_WAN          = 14, // Wan 2.1/2.2 (1.3B/14B cross-attention DiT)
    LLAMA_DIFFUSION_PIXART_SIGMA = 15, // PixArt-Sigma (600M, cross-attention DiT)
    LLAMA_DIFFUSION_HUNYUAN_VIDEO = 16, // HunyuanVideo 1.0 (13B, text-to-video)
    LLAMA_DIFFUSION_HUNYUAN_DIT   = 17, // Hunyuan-DiT (1.5B, text-to-image)
    LLAMA_DIFFUSION_LTX_VIDEO     = 18, // LTX Video v1 (2B, text-to-video)
    LLAMA_DIFFUSION_LUMINA2       = 19, // Lumina-Image 2.0 (2.6B, text-to-image)
    LLAMA_DIFFUSION_MOCHI         = 20, // Mochi (10B, text-to-video)
    LLAMA_DIFFUSION_SANA          = 21, // Sana (600M-4.8B, linear attention DiT)
    LLAMA_DIFFUSION_WAN_MOE       = 22, // Wan 2.2 MoE (27B, dual-expert timestep routing)
    LLAMA_DIFFUSION_AURAFLOW      = 23, // AuraFlow v0.3 (6.8B, hybrid MMDiT+single-stream)
    LLAMA_DIFFUSION_KOLORS        = 24, // Kolors (SDXL U-Net + ChatGLM3, bilingual)
    LLAMA_DIFFUSION_SD35_MEDIUM       = 25, // Stable Diffusion 3.5 Medium (2.5B)
    LLAMA_DIFFUSION_SD35_LARGE        = 26, // Stable Diffusion 3.5 Large (8B)
    LLAMA_DIFFUSION_SD35_LARGE_TURBO  = 27, // Stable Diffusion 3.5 Large Turbo (8B, distilled)
    LLAMA_DIFFUSION_SDXL_TURBO        = 28, // SDXL Turbo (distilled, 1 step)
    LLAMA_DIFFUSION_SDXL_LIGHTNING    = 29, // SDXL Lightning (distilled, 4 steps)
    LLAMA_DIFFUSION_PIXART_ALPHA      = 30, // PixArt-Alpha (600M, cross-attention DiT)
    LLAMA_DIFFUSION_PLAYGROUND_V25    = 31, // Playground v2.5 (SDXL variant)
    LLAMA_DIFFUSION_OPENSORA          = 32, // OpenSora (1.2B STDiT, text-to-video)
    LLAMA_DIFFUSION_LATTE             = 33, // Latte (700M DiT, text-to-video)
    LLAMA_DIFFUSION_MODELSCOPE        = 34, // ModelScope T2V (1.7B 3D UNet, text-to-video)
    LLAMA_DIFFUSION_CASCADE           = 35, // Stable Cascade (3-stage cascaded diffusion)
    LLAMA_DIFFUSION_DEEPFLOYD_IF      = 36, // DeepFloyd IF (3-stage pixel-space cascade)
    LLAMA_DIFFUSION_KANDINSKY3        = 37, // Kandinsky 3 (single-stage UNet + MoVQ VAE)
    LLAMA_DIFFUSION_KREA2_TURBO       = 38, // Krea-2-Turbo (single-stream DiT + text-fusion refiner, 8-step distilled)
    LLAMA_DIFFUSION_KREA2_BASE        = 39, // Krea-2 Base (same architecture, non-distilled: 28 steps, CFG 4.5, dynamic shift)
    LLAMA_DIFFUSION_QWEN_IMAGE_21     = 40, // Qwen-Image-2.1 (7B single-stream DiT, 64-ch latents, RGBA, up to 10 references)
};

//
// Generation progress callback
//

// Returns true to continue, false to cancel generation
typedef bool (*llama_diffusion_progress_callback)(
    int step,           // Current step (0 to steps-1)
    int total_steps,    // Total number of steps
    void * user_data    // User-provided context
);

// Preview callback - called with TAESD-decoded preview images during denoising
// preview is NULL if no preview is available for this step
typedef void (*llama_diffusion_preview_callback)(
    int step,
    int total_steps,
    const struct llama_image * preview,  // TAESD-decoded preview (may be NULL)
    void * user_data
);

//
// Diffusion pipeline parameters
//

struct llama_diffusion_params {
    enum llama_diffusion_type type;          // Model type

    // Component model paths (all GGUF format)
    const char * vae_path;                        // Path to VAE model
    const char * text_encoder_path;               // Path to primary text encoder
    const char * text_encoder_2_path;             // Path to secondary text encoder (SDXL)
    const char * unet_path;                       // Path to U-Net model

    // Unified model path (if using single-file format)
    const char * unified_model_path;

    // Tokenizer paths (for CLIP tokenization)
    const char * vocab_path;                      // Path to vocab.json (optional)
    const char * merges_path;                     // Path to merges.txt (optional)

    // Scheduler configuration
    enum llama_scheduler_type scheduler_type;     // Scheduler algorithm
    enum llama_prediction_type prediction_type;   // What the model predicts
    enum llama_sigma_schedule sigma_schedule;     // Sigma schedule (default: native)

    // Text encoder configuration
    int clip_skip;                                    // CLIP skip layers (1=last, 2=penultimate, etc.)

    // Generation defaults
    int default_steps;                            // Default number of inference steps
    float default_cfg_scale;                      // Default classifier-free guidance scale
    int default_width;                            // Default output width
    int default_height;                           // Default output height

    // Progress callback
    llama_diffusion_progress_callback progress_callback;
    void * progress_callback_user_data;

    // Preview callback (TAESD-decoded intermediate results)
    llama_diffusion_preview_callback preview_callback;
    void * preview_callback_user_data;
    int preview_interval;                         // Preview every N steps (0=never)

    // Skip-Layer Guidance (SLG) for SD3/SD3.5
    float slg_scale;                              // SLG scale (0=disabled, 2.5 typical)
    float slg_start;                              // Start SLG at this fraction of steps (0.01)
    float slg_end;                                // End SLG at this fraction of steps (0.2)
    const int * slg_skip_layers;                  // Layer indices to skip (NULL = default {7,8,9})
    int n_slg_skip_layers;                        // Number of layers to skip

    // Prediction type override (-1 = auto from model metadata)
    int prediction_type_override;

    // Step caching configuration
    struct llama_cache_params cache;         // Step caching parameters

    // CFG batching: combine conditional + unconditional into batch=2 single forward pass
    bool cfg_batch;

    // CFG rescale: reduce grid artifacts from CFG by rescaling std deviation
    // 0.0 = disabled, 0.7 = recommended for Wan (Common Diffusion Noise Schedules, Sec 3.4)
    float cfg_rescale;

    // Computation settings
    int n_threads;                                // Number of CPU threads

    // Memory optimization settings
    struct llama_memory_params memory;       // Memory optimization parameters

    // LoRA adapter (merge-on-load)
    const char * lora_path;                       // Path to LoRA GGUF file (NULL = none)
    float lora_scale;                             // LoRA scaling factor (1.0 = full strength)

    // ControlNet conditioning
    const char * controlnet_path;                 // Path to ControlNet GGUF file (NULL = none)
    float controlnet_strength;                    // ControlNet strength (0.0-1.0, default 1.0)

    // IP-Adapter conditioning
    const char * ip_adapter_path;                 // Path to IP-Adapter GGUF file (NULL = none)
    float ip_adapter_scale;                       // IP-Adapter scale (0.0-1.0, default 0.6)
};

//
// Default parameters
//

// Get default diffusion parameters for a specific model type
LLAMA_API struct llama_diffusion_params llama_diffusion_default_params(
    enum llama_diffusion_type type);

//
// Diffusion pipeline lifecycle
//

// Create a diffusion pipeline from parameters
// All component models must be loaded successfully
// Returns NULL on failure
LLAMA_API struct llama_diffusion_ctx * llama_diffusion_create(
    struct llama_diffusion_params params);

// Load a diffusion pipeline from a single GGUF file containing all components
// The GGUF file should have metadata indicating component locations
// Returns NULL on failure
LLAMA_API struct llama_diffusion_ctx * llama_diffusion_load(
    const char * path);

// Load a diffusion pipeline from a unified GGUF and MERGE a LoRA into it.
//
// Merge-on-load is the only LoRA mechanism this tree has: the adapter is folded
// into the weights while they are read, so the forward path is untouched and a
// merged model is a plain model. Changing (or dropping) the LoRA therefore means
// loading the base file again -- there is no unmerge.
//
// lora_path NULL/empty is exactly llama_diffusion_load(path).
// Returns NULL when the file is not a unified diffusion GGUF, when the LoRA
// cannot be read, or when the type's load path does not merge (see
// llama_diffusion_capabilities::lora) -- never a base model quietly
// standing in for a LoRA render.
LLAMA_API struct llama_diffusion_ctx * llama_diffusion_load_with_lora(
    const char * path,
    const char * lora_path,
    float lora_scale);

// Load a CLIP tokenizer into the diffusion context (overrides auto-discovered tokenizer)
// Returns true on success
LLAMA_API bool llama_diffusion_load_tokenizer(
    struct llama_diffusion_ctx * ctx,
    const char * vocab_path,
    const char * merges_path);

// Free the diffusion pipeline context and all component models
LLAMA_API void llama_diffusion_free(struct llama_diffusion_ctx * ctx);

// Clear cached text embeddings (call between batches with different prompts)
LLAMA_API void llama_diffusion_clear_embed_cache(struct llama_diffusion_ctx * ctx);

//
// Text-to-Image generation
//

// Generate an image from a text prompt
// prompt:          The text prompt describing the desired image
// negative_prompt: Text describing what to avoid (can be NULL for no negative)
// width:           Output image width (must be multiple of 8, 0 = use default)
// height:          Output image height (must be multiple of 8, 0 = use default)
// steps:           Number of denoising steps (0 = use default)
// cfg_scale:       Classifier-free guidance scale (0 = use default)
// seed:            Random seed (-1 = random)
// Returns: Newly allocated image that must be freed with llama_image_free()
//          Returns image with data=NULL on failure
LLAMA_API struct llama_image * llama_diffusion_txt2img(
    struct llama_diffusion_ctx * ctx,
    const char * prompt,
    const char * negative_prompt,
    int width,
    int height,
    int steps,
    float cfg_scale,
    int64_t seed);

// Optional request-local Krea2 text-to-image integrator. Null options retain
// the existing deterministic flow Euler path; other model types reject a
// non-null options pointer. Ancestral is experimental; eta must be in [0,1].
struct llama_krea2_sampling_options {
    float ancestral_eta;
};
LLAMA_API struct llama_image * llama_diffusion_txt2img_with_sampling(
    struct llama_diffusion_ctx * ctx,
    const char * prompt, const char * negative_prompt,
    int width, int height, int steps, float cfg_scale, int64_t seed,
    const struct llama_krea2_sampling_options * sampling);

//
// Image-to-Image generation
//

// Transform an existing image guided by a text prompt
// init_image:      Starting image (will be encoded to latent space)
// prompt:          The text prompt describing the desired transformation
// negative_prompt: Text describing what to avoid (can be NULL)
// strength:        How much to transform (0.0 = no change, 1.0 = full generation)
//                  Lower values preserve more of the original image
// steps:           Number of denoising steps (0 = use default)
// cfg_scale:       Classifier-free guidance scale (0 = use default)
// seed:            Random seed (-1 = random)
// Returns: Newly allocated image that must be freed with llama_image_free()
//          Returns image with data=NULL on failure
// ── FLUX.2 Klein reference conditioning ────────────────────────────────────
// Supply reference images that condition the NEXT text-to-image generation:
// each is VAE-encoded (distribution mode, not sampled), 2x2-patchified,
// batch-norm normalized, and rides the DiT sequence as clean tokens at
// T = 10 + 10*i while the generated latent stays at T=0 (the diffusers
// Flux2KleinPipeline contract). This is EDITING-BY-ATTENTION, not img2img:
// there is no strength, nothing is noised, and generation starts from pure
// noise that attends to the references.
//
// Supported for LLAMA_DIFFUSION_FLUX2_KLEIN and, since Task 26, for
// LLAMA_DIFFUSION_KREA2_TURBO / _BASE (in-context reference tokens, frame
// ids 1..N, cap LLAMA_KREA2_MAX_REFS) -- returns -1 (with a loud stderr
// line) for any other type rather than silently ignoring the images. Pass
// n_images=0 to clear. References persist until cleared or the context is
// freed. Klein images larger than 1024x1024 are resized to that area and
// cropped to multiples of 16, as the reference pipeline does; Krea-2 keeps the
// pixels and fits them to the target geometry at generate() time.
// Returns 0 on success.
LLAMA_API int llama_diffusion_set_reference_images(
    struct llama_diffusion_ctx * ctx,
    const struct llama_image * images, int n_images);

// ── Krea-2 grounded references: the vision tower's input resolution ────────
//
// The longest side a reference image is downscaled to before the Qwen3-VL
// vision tower sees it (`grounding_px` on the reference node). The adapter was
// trained at 384..768 with per-step jitter, so nearby values are in
// distribution; the bounds below are what the library accepts, and a caller
// outside them is CLAMPED with a warning rather than refused (the API layer
// refuses instead, so a client learns it asked for something out of range).
// Bigger costs quadratically: a 768px reference is 576 encoder rows, 1024px is
// 1024 rows, and the text encoder context holds 4096.
// How many reference images ONE Krea-2 request may carry. The same number as
// LLAMA_KREA2_MAX_REFS (llama-dit.h), which the DiT enforces on the
// token stream; src/llama-diffusion.cpp static_asserts that the two agree,
// so a client and the model cannot be told different caps. Named here as well
// because a server should not have to include the DiT header to answer an HTTP
// request. The shipped adapter was TRAINED with at most 2 references; 3 and 4
// are structurally valid and outside its training distribution.
#define LLAMA_KREA2_MAX_REFERENCE_IMAGES 4

#define LLAMA_KREA2_GROUNDING_PX_DEFAULT 768
#define LLAMA_KREA2_GROUNDING_PX_MIN     256
#define LLAMA_KREA2_GROUNDING_PX_MAX     1024

// Set the grounding resolution used by the NEXT generation's grounded prompt
// encode. `px` <= 0 restores the default. Out-of-range values are clamped by
// the encoder; see the constants above. No-op for non-Krea-2 contexts.
LLAMA_API void llama_diffusion_krea2_set_grounding_px(
    struct llama_diffusion_ctx * ctx, int px);

// Would this prompt + these references fit the Krea-2 text encoder's context?
//
// The grounded encode refuses an over-capacity request (it would otherwise fail
// opaquely inside llama_decode), but it does so on stderr -- a server
// needs the numbers to put in a 4xx. This runs the SAME prompt budget and the
// SAME pre-flight row estimate the encode runs, before any image is
// preprocessed and before any decode, and writes the refusal into `err`.
//
// Returns 0 when the request fits, -1 when it does not (or when a precondition
// fails: not a Krea-2 context, no text encoder, no vision tower, too many
// references). `err` may be NULL. `grounding_px` <= 0 means the default.
LLAMA_API int llama_diffusion_krea2_reference_preflight(
    struct llama_diffusion_ctx * ctx,
    const char * prompt,
    const struct llama_image * images, int n_images,
    int grounding_px,
    char * err, int err_size);

// ── Per-type capability contract ───────────────────────────────────────────
// What the SERVER can actually do with a model of this type, so a client can
// be told BEFORE it uploads anything -- and so a request the pipeline cannot
// honour is refused with a named 400 instead of running into a missing U-Net
// and reporting HTTP 500 "Image editing failed" (what a reference image sent
// to a loaded Krea-2-Turbo did, 2026-09-05).
//
//   txt2img              -- text-to-image generation is wired for this type
//   edit                 -- /v1/images/edits (img2img, inpaint, or reference
//                           conditioning) has a type-aware path for it
//   max_reference_images -- how many images one edit request may carry;
//                           0 when edit is false, 1 for the single-init-image
//                           img2img/inpaint types, 4 for FLUX.2 Klein, whose
//                           references ride the DiT sequence as clean tokens
//   lora                 -- THIS TYPE'S LOAD PATH MERGES A LoRA GGUF. Not
//                           "LoRA exists for this architecture" and not "a
//                           LoRA would be nice here": the answer is read off
//                           the loader. llama_diffusion_load_unified()
//                           returns early for most DiT types, so the generic
//                           merge in llama_diffusion_create() is only
//                           reached by the types that fall through to it; Wan
//                           and Krea-2 merge inside their own branches. A type
//                           that returns early with no merge of its own would
//                           silently ignore params.lora_path -- exactly what
//                           Krea-2 did until Task 22 -- so publishing false
//                           for it is the honest answer and the server refuses
//                           the request instead of rendering a base model and
//                           calling it a LoRA render.
//
// Serialized on each /v1/diffusion/models entry as
//   "capabilities": {"txt2img": bool, "edit": bool,
//                    "max_reference_images": int, "lora": bool}
//
// The implementation is a switch with no `default:` -- a new enum value fails
// to compile until it is classified here on purpose. `lora` is a SECOND such
// switch (llama_diffusion_type_capabilities reads both), because "what
// the pipeline can render" and "what the loader merges" are independent facts
// that drift apart for different reasons.
struct llama_diffusion_capabilities {
    bool txt2img;
    bool edit;
    int  max_reference_images;
    bool lora;
};

LLAMA_API struct llama_diffusion_capabilities llama_diffusion_type_capabilities(
    enum llama_diffusion_type type);

// What the LOADED context can do, which is NOT always what its type can do.
//
// Krea-2 is text-to-image only as a type, and gains reference images only from
// an IN-CONTEXT adapter -- a LoRA GGUF carrying `lora.in_context = true`,
// written by scripts/convert-lora.py --in-context for the identity-edit /
// style-reference family. Merge-on-load means the adapter is part of the
// resident weights, so "can this context take reference images?" is a property
// of what was merged, not of the file on disk:
//
//   krea2, no LoRA or an ordinary style LoRA -> {true, false, 0, true}
//   krea2 + in-context adapter + a vision tower (mmproj) loaded
//                                            -> {true, true, LLAMA_KREA2_MAX_REFS, true}
//
// The mmproj term is not pedantry: the references are SEEN by the prompt
// encoder (Task 25's grounded encode), so a bundle without a vision tower can
// hold the adapter and still have no path for an image. Publishing edit:true
// there would promise an edit that 500s.
//
// Every other type answers exactly llama_diffusion_type_capabilities().
// A NULL context answers all-false: nothing is loaded, so nothing is promised.
LLAMA_API struct llama_diffusion_capabilities llama_diffusion_context_capabilities(
    const struct llama_diffusion_ctx * ctx);

// WHY this context cannot take reference images, in the caller's words.
//
// llama_diffusion_context_capabilities() reports edit:false for several
// independent reasons -- no in-context adapter merged, no vision tower, a DiT
// that did not load, or a type with no edit path at all -- and a caller turning
// that into an error message cannot tell them apart. Guessing produces a
// confidently wrong diagnosis (telling someone to install an mmproj they
// already have). This names the term that is actually missing.
//
// Returns NULL when reference images ARE available, a static string otherwise.
LLAMA_API const char * llama_diffusion_reference_unavailable_reason(
    const struct llama_diffusion_ctx * ctx);

LLAMA_API struct llama_image * llama_diffusion_img2img(
    struct llama_diffusion_ctx * ctx,
    const struct llama_image * init_image,
    const char * prompt,
    const char * negative_prompt,
    float strength,
    int steps,
    float cfg_scale,
    int64_t seed);

//
// Inpainting
//

// Regenerate masked regions of an image
// image:           The image to inpaint
// mask:            Binary mask (white = repaint, black = preserve)
//                  Must have same dimensions as image
// prompt:          The text prompt describing the desired content
// negative_prompt: Text describing what to avoid (can be NULL)
// steps:           Number of denoising steps (0 = use default)
// cfg_scale:       Classifier-free guidance scale (0 = use default)
// seed:            Random seed (-1 = random)
// Returns: Newly allocated image that must be freed with llama_image_free()
//          Returns image with data=NULL on failure
LLAMA_API struct llama_image * llama_diffusion_inpaint(
    struct llama_diffusion_ctx * ctx,
    const struct llama_image * image,
    const struct llama_image * mask,
    const char * prompt,
    const char * negative_prompt,
    int steps,
    float cfg_scale,
    int64_t seed);

//
// Utility functions
//

// Get the diffusion model type name as a string
LLAMA_API const char * llama_diffusion_type_name(enum llama_diffusion_type type);

// Get the diffusion pipeline parameters
LLAMA_API struct llama_diffusion_params llama_diffusion_get_params(
    const struct llama_diffusion_ctx * ctx);

// Get the recommended image dimensions for a model type
LLAMA_API void llama_diffusion_get_recommended_size(
    enum llama_diffusion_type type,
    int * width,
    int * height);

// Check if the pipeline is ready for generation
LLAMA_API bool llama_diffusion_is_ready(const struct llama_diffusion_ctx * ctx);

// Check if the pipeline is configured for SDXL (dual text encoder mode)
LLAMA_API bool llama_diffusion_is_sdxl(const struct llama_diffusion_ctx * ctx);

// Check if a GGUF file is a unified diffusion model (contains VAE + text encoder + denoiser)
LLAMA_API bool llama_diffusion_is_unified_gguf(const char * path);

//
// Unified GGUF model information
//
// Use llama_diffusion_get_info() to inspect a unified GGUF file
// without fully loading it. This is useful for:
// - Displaying model information to users
// - Determining which components are available
// - Validating files before loading
//

struct llama_diffusion_model_info {
    enum llama_diffusion_type type;      // Model type (SD15, SDXL, FLUX, etc.)
    const char * name;                        // Model name from metadata (may be NULL)
    const char * type_string;                 // Type as string ("sd15", "sdxl", etc.)
    bool has_vae;                             // True if VAE component is present
    bool has_unet;                            // True if U-Net denoiser is present
    bool has_dit;                             // True if DiT denoiser is present (FLUX/SD3)
    bool has_text_encoder;                    // True if primary text encoder is present
    bool has_text_encoder_2;                  // True if secondary text encoder is present
    int  version;                             // Unified format version (currently 1)
};

// Identify a GGUF's diffusion architecture the way the LOADER does.
//
// This is the same detection `llama_diffusion_load_unified` uses, exposed
// so that things which only have a path -- the server's model registry and the
// /v1/diffusion/models capability listing -- can answer the same question the
// loader will answer later, instead of guessing from an architecture string.
//
// It matters because the two disagree. A FLUX.2 Klein GGUF carries
// `diffusion.type = "flux"`, and the loader REFINES that to FLUX2_KLEIN from a
// tensor name (`double_stream_modulation_img.lin.weight`, the shared modulation
// FLUX.1 does not have). A caller that stops at the string publishes FLUX.1's
// capabilities -- `max_reference_images: 1` -- for a model whose edits endpoint
// accepts four.
//
// Returns LLAMA_DIFFUSION_UNKNOWN for a file it cannot identify, and for
// a null or unreadable path.
LLAMA_API enum llama_diffusion_type llama_diffusion_detect_type(
    const char * path);

// The same detection on a gguf_context the caller has ALREADY parsed. Use this
// one wherever the file is open: `llama_diffusion_detect_type(path)`
// re-opens and re-parses it, and a caller that inspects every GGUF in a models
// directory would otherwise parse each of them -- LLM weights included -- twice
// at startup. The context is not freed.
struct gguf_context;
LLAMA_API enum llama_diffusion_type llama_diffusion_detect_type_gguf(
    struct gguf_context * gguf_ctx);

// Get model info from a unified GGUF file without full loading
// Returns info struct with type=LLAMA_DIFFUSION_UNKNOWN if file is not a valid unified GGUF
// The name pointer is only valid until the next call to this function or until the file is closed
LLAMA_API struct llama_diffusion_model_info llama_diffusion_get_info(
    const char * path);

// Load all components from a unified GGUF file
LLAMA_API struct llama_diffusion_ctx * llama_diffusion_load_unified(
    const char * path,
    struct llama_diffusion_params params);

// Set progress callback
LLAMA_API void llama_diffusion_set_progress_callback(
    struct llama_diffusion_ctx * ctx,
    llama_diffusion_progress_callback callback,
    void * user_data);

// Cancel any in-progress generation
LLAMA_API void llama_diffusion_cancel(struct llama_diffusion_ctx * ctx);

// Set preview callback for TAESD-decoded intermediate images
// taesd: TAESD context for fast decoding (NULL = no preview)
// preview_interval: invoke callback every N steps (0 = disabled)
LLAMA_API void llama_diffusion_set_preview_callback(
    struct llama_diffusion_ctx * ctx,
    llama_diffusion_preview_callback callback,
    void * user_data,
    struct llama_taesd_ctx * taesd,
    int preview_interval);

//
// Memory optimization configuration
//

// Set memory optimization parameters for an existing context
LLAMA_API void llama_diffusion_set_memory_params(
    struct llama_diffusion_ctx * ctx,
    struct llama_memory_params params);

// Get current memory optimization parameters
LLAMA_API struct llama_memory_params llama_diffusion_get_memory_params(
    const struct llama_diffusion_ctx * ctx);

// Get estimated VRAM usage for generation with current settings
// Returns estimated peak VRAM in bytes, or 0 if cannot be estimated
LLAMA_API size_t llama_diffusion_estimate_vram(
    const struct llama_diffusion_ctx * ctx,
    int width,
    int height);

// Auto-configure memory settings based on available VRAM
// available_vram_mb: Available VRAM in MB (0 = auto-detect)
// Returns configured memory parameters
LLAMA_API struct llama_memory_params llama_diffusion_auto_memory_config(
    const struct llama_diffusion_ctx * ctx,
    int width,
    int height,
    size_t available_vram_mb);

//
// SDXL dual encoder output
//

struct llama_sdxl_text_output {
    struct ggml_tensor * hidden_states;  // [77, 2048] concatenated CLIP-L + OpenCLIP-G
    struct ggml_tensor * pooled_output;  // [1280] pooled from OpenCLIP-G
};

//
// Low-level API (for advanced users)
//

// Encode text prompts to embeddings
// Returns the text embeddings tensor, caller owns the ggml_context
LLAMA_API struct ggml_tensor * llama_diffusion_encode_prompt(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    const char * prompt);

// Encode text using SDXL dual encoder (CLIP-L + OpenCLIP-G)
// Returns concatenated hidden states [77, 2048] and pooled output [1280]
// Returns nullptrs if ctx is null, not SDXL type, or encoders not loaded
LLAMA_API struct llama_sdxl_text_output llama_diffusion_encode_prompt_sdxl(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    const char * prompt);

// Encode an image to latent space
LLAMA_API struct ggml_tensor * llama_diffusion_encode_image(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    const struct llama_image * image);

// Decode a latent to an image
LLAMA_API struct llama_image * llama_diffusion_decode_latent(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * latent);

// Create initial noise latent
LLAMA_API struct ggml_tensor * llama_diffusion_create_noise(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    int width,
    int height,
    int64_t seed);

// Perform a single denoising step with CFG
// Returns the denoised latent
LLAMA_API struct ggml_tensor * llama_diffusion_denoise_step(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * latent,
    struct ggml_tensor * text_embed,
    struct ggml_tensor * uncond_embed,
    int timestep,
    float cfg_scale);

//
// Memory-optimized operations
//

// Decode a latent to an image using tiled decoding
// Reduces peak memory usage for large images
// tile_size: Size of each tile (e.g., 512)
// overlap:   Overlap between tiles in pixels (e.g., 64)
// Returns: Newly allocated image that must be freed with llama_image_free()
LLAMA_API struct llama_image * llama_diffusion_decode_latent_tiled(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * latent,
    int tile_size,
    int overlap);

// Encode an image to latent space using tiled encoding
// Reduces peak memory usage for large images
LLAMA_API struct ggml_tensor * llama_diffusion_encode_image_tiled(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    const struct llama_image * image,
    int tile_size,
    int overlap);

// Perform a single denoising step with attention slicing
// Reduces peak VRAM by processing attention in chunks
// num_slices: Number of slices (0 = auto based on memory_params)
LLAMA_API struct ggml_tensor * llama_diffusion_denoise_step_sliced(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * latent,
    struct ggml_tensor * text_embed,
    struct ggml_tensor * uncond_embed,
    int timestep,
    float cfg_scale,
    int num_slices);

#ifdef __cplusplus
}
#endif

#endif // LLAMA_DIFFUSION_H
