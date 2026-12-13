// Llama Image Diffusion Pipeline Implementation
//
// Integrates all diffusion model components into a complete image generation system:
// - Text Encoders (CLIP/T5) for prompt conditioning
// - U-Net denoiser for iterative denoising
// - VAE encoder/decoder for latent space operations
// - Noise schedulers for controlling the diffusion process
//
// Supported operations:
// - Text-to-image (txt2img)
// - Image-to-image (img2img)
// - Inpainting
//
// References:
// - https://github.com/huggingface/diffusers
// - https://github.com/leejet/stable-diffusion.cpp

#include "llama-diffusion.h"
#include "llama-flow-ancestral.h"
#include "llama-diffusion-internal.h"
#include "llama-wan-components.h"
#include "llama-sdcpp-compat.h"
#include "llama-dit.h"
#include "llama-clip-tokenizer.h"
#include "llama-taesd.h"
#include "llama-media.h"
#include "llama-lora.h"
#include "llama-controlnet.h"
#include "llama-ip-adapter.h"
#include "llama.h"  // For VLM text encoder (Qwen2.5-VL)
#include "mtmd.h"        // For mmproj vision tower (Qwen2.5-VL multimodal)
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include <filesystem>
#include <sys/stat.h>
#ifdef _WIN32
#include <io.h>
#ifndef R_OK
#define R_OK 4
#endif
#ifndef access
#define access _access
#endif
#else
#include <unistd.h>
#endif

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267) // possible loss of data
#endif

//
// Constants
//

static constexpr int VAE_DOWNSCALE_FACTOR = 8;
static constexpr int SANA_VAE_DOWNSCALE_FACTOR = 32;  // DC-AE uses 32x spatial compression
static constexpr int LATENT_CHANNELS = 4;
static constexpr int FLUX_LATENT_CHANNELS = 16;  // FLUX uses 16 latent channels
static constexpr int FLUX2_KLEIN_LATENT_CHANNELS = 32;  // FLUX2 Klein: 32-ch VAE (128 packed)
static constexpr int SANA_LATENT_CHANNELS = 32;  // DC-AE uses 32 latent channels
static constexpr float LATENT_SCALING_FACTOR_SD = 0.18215f;
static constexpr float LATENT_SCALING_FACTOR_SDXL = 0.13025f;
static constexpr float LATENT_SCALING_FACTOR_FLUX = 0.3611f;  // FLUX latent scaling

// Qwen-Image / Wan per-channel latent normalization constants
static const float QWEN_LATENTS_MEAN[16] = {
    -0.7571f, -0.7089f, -0.9113f,  0.1075f, -0.1745f,  0.9653f, -0.1517f,  1.5508f,
     0.4134f, -0.0715f,  0.5517f, -0.3632f, -0.1922f, -0.9497f,  0.2503f, -0.2921f
};
static const float QWEN_LATENTS_STD[16] = {
    2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f, 2.6052f, 2.0743f,
    3.2687f, 2.1526f, 2.8652f, 1.5579f, 1.6382f, 1.1253f, 2.8251f, 1.916f
};
static const float QWEN21_LATENTS_MEAN[64] = {0.5126f,0.7721f,-0.0631f,1.3506f,-0.7855f,-2.1025f,-0.3458f,1.3722f,1.8873f,-1.7177f,-0.6510f,0.2732f,0.7562f,-0.6163f,-1.0277f,3.8363f,2.0210f,0.0472f,0.9320f,2.0087f,2.4954f,-0.1391f,-1.4249f,1.8464f,-0.5236f,1.2826f,3.7046f,-1.3035f,2.7286f,-1.4518f,-1.9036f,-1.9955f,-0.0342f,-1.0265f,-0.7636f,3.0555f,0.0746f,-3.0751f,-0.1076f,1.7376f,-1.0914f,-1.9435f,-0.2784f,-1.3680f,0.4809f,-0.4433f,0.3764f,0.5729f,-2.0595f,1.0960f,-1.3260f,-2.0211f,-5.0179f,0.5275f,4.0162f,1.8505f,0.3026f,1.9373f,1.4937f,0.2632f,0.5547f,-1.7121f,-0.1562f,0.0304f};
static const float QWEN21_LATENTS_STD[64] = {3.2001f,3.2936f,3.4321f,3.0091f,3.1061f,4.0379f,4.0705f,3.7910f,3.0785f,3.6500f,3.9308f,3.0904f,2.8778f,3.7675f,3.7320f,5.0756f,3.2864f,4.0397f,3.1317f,4.0443f,2.9249f,3.9454f,3.0988f,4.2489f,3.4896f,3.8513f,3.9323f,3.4719f,3.7498f,4.2830f,3.5694f,4.2467f,3.9037f,3.2947f,5.0770f,3.5075f,3.2700f,3.4767f,2.8063f,5.1125f,3.5327f,4.7833f,3.1286f,4.1819f,3.8527f,3.8312f,3.5605f,4.3875f,3.9624f,4.0168f,3.5643f,4.0550f,5.5614f,4.2963f,4.4080f,3.4959f,3.8747f,3.7608f,3.5735f,3.1490f,3.7662f,3.6746f,3.4563f,3.8161f};

// Debug flags (controlled by environment variables)
static const bool diffusion_debug = (getenv("LLAMA_DEBUG_DIFFUSION") != nullptr);

// Default generation parameters
static constexpr int DEFAULT_STEPS_SD15 = 50;
static constexpr int DEFAULT_STEPS_SDXL = 30;
static constexpr int DEFAULT_STEPS_FLUX = 28;     // FLUX Dev default
static constexpr int DEFAULT_STEPS_FLUX_SCHNELL = 4;  // FLUX Schnell distilled
static constexpr int DEFAULT_STEPS_SD3 = 28;      // SD3 default (flow matching)
static constexpr int DEFAULT_STEPS_FLUX2 = 28;    // FLUX.2 default (same as FLUX.1)
static constexpr int DEFAULT_STEPS_FLUX2_KLEIN = 4; // FLUX.2 Klein step-distilled (4 steps)
static constexpr int DEFAULT_STEPS_KONTEXT = 28;  // FLUX Kontext default
static constexpr float DEFAULT_CFG_SCALE = 7.5f;
static constexpr float DEFAULT_CFG_SCALE_FLUX = 3.5f;  // FLUX uses lower guidance
static constexpr float DEFAULT_CFG_SCALE_SD3 = 4.5f;   // SD3 uses lower CFG
static constexpr float DEFAULT_CFG_SCALE_FLUX2 = 3.5f; // FLUX.2 uses similar guidance to FLUX.1
static constexpr float DEFAULT_CFG_SCALE_KONTEXT = 3.5f; // Kontext uses lower guidance for editing

// Recommended image sizes
static constexpr int SD15_WIDTH = 512;
static constexpr int SD15_HEIGHT = 512;
static constexpr int SD20_WIDTH = 768;
static constexpr int SD20_HEIGHT = 768;
static constexpr int SDXL_WIDTH = 1024;
static constexpr int SDXL_HEIGHT = 1024;
static constexpr int FLUX_WIDTH = 1024;
static constexpr int FLUX_HEIGHT = 1024;
static constexpr int SD3_WIDTH = 1024;
static constexpr int SD3_HEIGHT = 1024;

// Memory optimization defaults. VAE tiling stays OFF by default: enabling it
// globally changed Krea-2/FLUX decode output (visible speckle) and the Qwen-Image
// 3D VAE path that motivated the change must opt in explicitly instead.
static constexpr int DEFAULT_VAE_TILE_SIZE = 0;       // 0 = tiling disabled
static constexpr int DEFAULT_VAE_TILE_OVERLAP = 64;   // Overlap in latent pixels
static constexpr int DEFAULT_ATTENTION_SLICES = 0;    // Auto
static constexpr size_t LOW_VRAM_THRESHOLD_MB = 8192; // 8GB
static constexpr size_t MEDIUM_VRAM_THRESHOLD_MB = 16384; // 16GB

//
// Layers the Krea-2 text encoder captures (Qwen3-VL-4B hidden states
// {1, 4, ..., 34}). It is an ENCODER property, shared by every krea2
// checkpoint, which is why a cache of the raw taps is checkpoint-independent
// where a cache of the fused stream is not.
static constexpr int KREA2_ENCODER_TAPS = 12;

// Internal context structure
//

struct llama_diffusion_ctx {
    llama_diffusion_params params;

    // Component contexts
    struct llama_vae_ctx * vae;
    struct llama_text_encoder_ctx * text_encoder;
    struct llama_text_encoder_ctx * text_encoder_2;  // For SDXL / SD3 CLIP-L
    struct llama_text_encoder_ctx * text_encoder_3;  // For SD3 CLIP-G
    struct llama_unet_ctx * unet;
    struct llama_dit_ctx * dit;    // DiT for FLUX/SD3
    struct llama_dit_ctx * dit_2;  // Second DiT expert for Wan 2.2 MoE
    struct llama_scheduler_ctx * scheduler;

    // Wan 2.2 MoE expert routing
    int moe_boundary_timestep;  // Timestep threshold for expert selection (default 875)

    // VLM text encoder for Qwen-Image (Qwen2.5-VL)
    struct llama_model * vlm_model;
    struct llama_context * vlm_ctx;

    // Vision tower (mmproj) for multimodal image conditioning
    struct mtmd_context * mmproj;

    // Tokenizer for CLIP text encoding
    struct llama_clip_tokenizer * tokenizer;

    // Random number generator
    std::mt19937_64 rng;

    // Klein reference conditioning (llama_diffusion_set_reference_images):
    // clean reference tokens, planar [128][n_tokens] concatenated per channel,
    // plus the grid decomposition (grids[0] is filled in per-generate with the
    // current latent's geometry; entries here are the reference grids only).
    std::vector<float> klein_ref_planes;   // ref tokens, planar per channel
    int64_t klein_ref_ntok = 0;
    std::vector<llama_klein_ref_grid> klein_ref_grids;

    // Qwen 2.1 owns fitted RGBA pixels until the request completes.
    std::vector<std::vector<unsigned char>> qwen21_pixels;
    std::vector<llama_image> qwen21_images;

    // Krea-2 in-context reference conditioning
    // (llama_diffusion_set_reference_images for KREA2_TURBO/KREA2_BASE).
    // The FIT geometry depends on the TARGET size, which is not known until
    // generate() is called, so the raw RGB is held here and the fit + VAE encode
    // happens once per generation in krea2_install_references(), cached by the
    // target latent dims -- exactly the node's `(slot, H, W, fit_mode)` cache.
    std::vector<std::vector<unsigned char>> krea2_ref_rgb;   // packed RGB8
    std::vector<int> krea2_ref_w, krea2_ref_h;
    int krea2_ref_installed_lat_w = 0;
    int krea2_ref_installed_lat_h = 0;

    // Was the MERGED LoRA an in-context (identity-edit / style-reference)
    // adapter? Read from `lora.in_context` in the LoRA GGUF at merge time, so
    // the published capabilities describe the weights that are actually
    // resident rather than the file the request named. Merge-on-load cannot be
    // undone, so this is only ever set by a load.
    bool krea2_lora_in_context = false;

    // GGUF the krea2 text encoder was loaded from, recorded at load time.
    // The DiT's own path is the caller's (`server_diffusion_ctx::model_path`),
    // but the ENCODER's is discovered by probing the bundle directory, so
    // nothing outside this file could name it. A taps cache records THIS file's
    // identity: taps are the encoder's output and are checkpoint-independent.
    std::string krea2_encoder_path;

    // Longest side the vision tower sees a reference at, for the NEXT
    // generation (0 = LLAMA_KREA2_GROUNDING_PX_DEFAULT).
    int krea2_grounding_px = 0;
    bool rng_seeded;

    // Progress callback
    llama_diffusion_progress_callback progress_callback;
    void * progress_callback_user_data;

    // Cancel flag
    std::atomic<bool> cancel_requested{false};

    // Preview callback
    llama_diffusion_preview_callback preview_callback;
    void * preview_callback_user_data;
    struct llama_taesd_ctx * preview_taesd;
    int preview_interval;

    // Memory optimization state
    llama_memory_params memory_params;

    // Step caching state (ucache)
    std::vector<float> cached_uncond_output;  // Cached unconditional model output
    bool has_cached_uncond;                   // Whether uncond cache is populated
    int uncond_cache_step;                    // Step when uncond was last computed

    // Text embedding cache (for n>1 batch optimization)
    struct {
        size_t prompt_hash;
        size_t neg_prompt_hash;
        std::vector<float> cond_data;
        int64_t cond_ne[4];
        std::vector<float> uncond_data;
        int64_t uncond_ne[4];
        std::vector<float> pooled_data;       // FLUX pooled or SDXL cond pooled
        int64_t pooled_ne[4];
        std::vector<float> uncond_pooled_data; // SDXL uncond pooled
        int64_t uncond_pooled_ne[4];
        // Krea-2 key-padding masks (empty = no mask). These are NOT embeddings,
        // but they are produced by the same encode and consumed by every DiT
        // forward, and the DiT holds only the last one installed. Caching the
        // embeddings without them left a cache hit running with whatever mask
        // the DiT happened to hold -- and the Base CFG step, which installs a
        // mask around each of its two forwards, then installed the EMPTY one and
        // turned every PAD token back into a live key.
        std::vector<float> krea2_cond_mask;
        std::vector<float> krea2_uncond_mask;
        // Everything OTHER THAN THE PROMPTS that decides what these embeddings
        // mean: the Krea-2 reference images and grounding_px the grounded encode
        // saw, and whether an unconditional stream was produced. See
        // diffusion_conditioning_key() in llama-diffusion-internal.h --
        // without it the same prompt with different references (or with guidance
        // newly turned on) hits this cache and renders the wrong conditioning
        // with no error anywhere.
        size_t cond_hash;
        bool has_uncond;
        bool has_pooled;
        bool has_uncond_pooled;
        bool valid;
    } embed_cache;

    // ControlNet conditioning
    struct llama_controlnet_ctx * controlnet;
    float controlnet_strength;
    struct llama_image * control_image;   // Set by user before generation

    // IP-Adapter conditioning
    struct llama_ip_adapter_ctx * ip_adapter;
    struct llama_ip_adapter_features * ip_features;  // Pre-computed features for current image

    // DPM-Solver++ multistep state for DDPM-space denoising (PixArt-Sigma)
    std::vector<float> dpm_prev_pred_x0;   // Previous step's pred_x0
    float dpm_prev_lambda;                 // Previous step's lambda (log-SNR)
    bool dpm_has_prev;                     // Whether previous prediction is available

    // State
    bool is_ready;
};

// Helper: get VAE downscale factor for model type
static int get_vae_downscale_factor(enum llama_diffusion_type type) {
    if (type == LLAMA_DIFFUSION_SANA) {
        return SANA_VAE_DOWNSCALE_FACTOR;
    }
    if (type == LLAMA_DIFFUSION_QWEN_IMAGE_21) {
        return 16;
    }
    return VAE_DOWNSCALE_FACTOR;
}

// Helper: get latent channel count for model type
static int get_latent_channels(enum llama_diffusion_type type) {
    switch (type) {
        case LLAMA_DIFFUSION_FLUX:
        case LLAMA_DIFFUSION_FLUX2_DEV:
        case LLAMA_DIFFUSION_FLUX_KONTEXT:
        case LLAMA_DIFFUSION_CHROMA:
        case LLAMA_DIFFUSION_QWEN_IMAGE:
        case LLAMA_DIFFUSION_QWEN_IMAGE_EDIT:
        case LLAMA_DIFFUSION_WAN:
        case LLAMA_DIFFUSION_WAN_MOE:
        case LLAMA_DIFFUSION_HUNYUAN_VIDEO:
        case LLAMA_DIFFUSION_SD3_MEDIUM:
        case LLAMA_DIFFUSION_SD3_LARGE:
        case LLAMA_DIFFUSION_SD35_MEDIUM:
        case LLAMA_DIFFUSION_SD35_LARGE:
        case LLAMA_DIFFUSION_SD35_LARGE_TURBO:
        case LLAMA_DIFFUSION_Z_IMAGE:
        case LLAMA_DIFFUSION_LUMINA2:
        case LLAMA_DIFFUSION_LTX_VIDEO:
        case LLAMA_DIFFUSION_KREA2_TURBO:  // reuses Qwen-Image VAE (16 channels)
        case LLAMA_DIFFUSION_KREA2_BASE:
            return FLUX_LATENT_CHANNELS;
        case LLAMA_DIFFUSION_FLUX2_KLEIN:
            return FLUX2_KLEIN_LATENT_CHANNELS;
        case LLAMA_DIFFUSION_SANA:
            return SANA_LATENT_CHANNELS;
        case LLAMA_DIFFUSION_MOCHI:
            return 12;  // Mochi VAE uses 12 latent channels
        case LLAMA_DIFFUSION_QWEN_IMAGE_21:
            return 64;
        case LLAMA_DIFFUSION_AURAFLOW:
            return LATENT_CHANNELS;
        default:
            return LATENT_CHANNELS;
    }
}

//
// Default parameters
//

struct llama_diffusion_params llama_diffusion_default_params(enum llama_diffusion_type type) {
    struct llama_diffusion_params params = {};

    params.type = type;
    params.vae_path = nullptr;
    params.text_encoder_path = nullptr;
    params.text_encoder_2_path = nullptr;
    params.unet_path = nullptr;
    params.unified_model_path = nullptr;
    params.vocab_path = nullptr;
    params.merges_path = nullptr;
    params.sigma_schedule = LLAMA_SIGMA_DEFAULT;
    params.clip_skip = 1;
    params.progress_callback = nullptr;
    params.progress_callback_user_data = nullptr;
    params.preview_callback = nullptr;
    params.preview_callback_user_data = nullptr;
    params.preview_interval = 0;
    params.slg_scale = 0.0f;
    params.slg_start = 0.01f;
    params.slg_end = 0.2f;
    params.slg_skip_layers = nullptr;
    params.n_slg_skip_layers = 0;
    params.prediction_type_override = -1;
    params.cache = {};
    params.cache.mode = LLAMA_CACHE_NONE;
    params.cache.cache_interval = 2;
    params.cache.start_ratio = 0.0f;
    params.cache.end_ratio = 1.0f;
    params.cfg_rescale = 0.0f;
    params.n_threads = 4;
    params.lora_path = nullptr;
    params.lora_scale = 1.0f;
    params.controlnet_path = nullptr;
    params.controlnet_strength = 1.0f;
    params.ip_adapter_path = nullptr;
    params.ip_adapter_scale = 0.6f;

    switch (type) {
        case LLAMA_DIFFUSION_SD15:
            params.scheduler_type = LLAMA_SCHEDULER_EULER;
            params.prediction_type = LLAMA_PREDICTION_EPSILON;
            params.default_steps = DEFAULT_STEPS_SD15;
            params.default_cfg_scale = DEFAULT_CFG_SCALE;
            params.default_width = SD15_WIDTH;
            params.default_height = SD15_HEIGHT;
            break;

        case LLAMA_DIFFUSION_SD20:
            params.scheduler_type = LLAMA_SCHEDULER_EULER;
            params.prediction_type = LLAMA_PREDICTION_V;  // SD 2.x uses v-prediction
            params.default_steps = DEFAULT_STEPS_SD15;
            params.default_cfg_scale = DEFAULT_CFG_SCALE;
            params.default_width = SD20_WIDTH;
            params.default_height = SD20_HEIGHT;
            break;

        case LLAMA_DIFFUSION_SDXL:
            params.scheduler_type = LLAMA_SCHEDULER_EULER;
            params.prediction_type = LLAMA_PREDICTION_EPSILON;
            params.default_steps = DEFAULT_STEPS_SDXL;
            params.default_cfg_scale = DEFAULT_CFG_SCALE;
            params.default_width = SDXL_WIDTH;
            params.default_height = SDXL_HEIGHT;
            break;

        case LLAMA_DIFFUSION_FLUX:
            params.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;
            params.prediction_type = LLAMA_PREDICTION_V;  // FLUX uses velocity prediction
            params.default_steps = DEFAULT_STEPS_FLUX;
            params.default_cfg_scale = DEFAULT_CFG_SCALE_FLUX;
            params.default_width = FLUX_WIDTH;
            params.default_height = FLUX_HEIGHT;
            break;

        case LLAMA_DIFFUSION_SD3_MEDIUM:
        case LLAMA_DIFFUSION_SD3_LARGE:
            params.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;
            params.prediction_type = LLAMA_PREDICTION_V;  // SD3 uses flow matching
            params.default_steps = DEFAULT_STEPS_SD3;
            params.default_cfg_scale = DEFAULT_CFG_SCALE_SD3;
            params.default_width = SD3_WIDTH;
            params.default_height = SD3_HEIGHT;
            break;

        case LLAMA_DIFFUSION_FLUX2_DEV:
            params.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;
            params.prediction_type = LLAMA_PREDICTION_V;  // FLUX.2 uses velocity prediction
            params.default_steps = DEFAULT_STEPS_FLUX2;
            params.default_cfg_scale = DEFAULT_CFG_SCALE_FLUX2;
            params.default_width = FLUX_WIDTH;
            params.default_height = FLUX_HEIGHT;
            break;

        case LLAMA_DIFFUSION_FLUX2_KLEIN:
            params.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;
            params.prediction_type = LLAMA_PREDICTION_V;  // FLUX.2 Klein uses velocity prediction
            params.default_steps = DEFAULT_STEPS_FLUX2_KLEIN;
            params.default_cfg_scale = 1.0f;  // Klein distilled: no CFG, no guidance embedding
            params.default_width = FLUX_WIDTH;
            params.default_height = FLUX_HEIGHT;
            break;

        case LLAMA_DIFFUSION_FLUX_KONTEXT:
            params.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;
            params.prediction_type = LLAMA_PREDICTION_V;  // Kontext uses velocity prediction
            params.default_steps = DEFAULT_STEPS_KONTEXT;
            params.default_cfg_scale = DEFAULT_CFG_SCALE_KONTEXT;
            params.default_width = FLUX_WIDTH;
            params.default_height = FLUX_HEIGHT;
            break;

        case LLAMA_DIFFUSION_QWEN_IMAGE:
        case LLAMA_DIFFUSION_QWEN_IMAGE_EDIT:
            params.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;
            params.prediction_type = LLAMA_PREDICTION_V;  // Qwen-Image uses flow matching like SD3
            params.default_steps = 40;  // Recommended by Qwen-Image docs
            params.default_cfg_scale = 2.5f;  // Reference (stable-diffusion.cpp) uses 2.5 for Qwen-Image
            params.default_width = 1024;
            params.default_height = 1024;
            break;

        case LLAMA_DIFFUSION_QWEN_IMAGE_21:
            params.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;
            params.prediction_type = LLAMA_PREDICTION_V;  // Flow matching
            params.default_steps = 40;  // Reference README recommends 40 steps
            params.default_cfg_scale = 1.0f;  // Reference default; true-CFG opt-in
            params.default_width = 1024;
            params.default_height = 1024;
            break;

        case LLAMA_DIFFUSION_CHROMA:
            params.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;
            params.prediction_type = LLAMA_PREDICTION_V;  // Flow matching like FLUX
            params.default_steps = DEFAULT_STEPS_FLUX;
            params.default_cfg_scale = 1.0f;  // Chroma uses distilled guidance, no CFG needed
            params.default_width = FLUX_WIDTH;
            params.default_height = FLUX_HEIGHT;
            break;

        case LLAMA_DIFFUSION_Z_IMAGE:
            params.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;
            params.prediction_type = LLAMA_PREDICTION_V;  // Flow matching
            params.default_steps = 9;       // Z-Image-Turbo: 9 steps (8 NFE)
            params.default_cfg_scale = 1.0f; // Z-Image-Turbo: no CFG needed (distilled)
            params.default_width = 1024;
            params.default_height = 1024;
            break;

        case LLAMA_DIFFUSION_KREA2_TURBO:
            params.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;
            params.prediction_type = LLAMA_PREDICTION_V;  // Rectified flow (velocity)
            params.default_steps = 8;       // Krea-2-Turbo: 8-step distilled
            params.default_cfg_scale = 1.0f; // Krea-2-Turbo: no CFG (distilled, guidance disabled)
            params.default_width = 1024;
            params.default_height = 1024;
            break;

        case LLAMA_DIFFUSION_KREA2_BASE:
            // Same architecture as Turbo; the non-distilled checkpoint is sampled
            // the way Krea2Pipeline.__call__ defaults for it: 28 steps with real
            // classifier-free guidance (two DiT forwards per step) and a dynamic
            // exponential shift (krea2_calculate_shift) instead of Turbo's
            // constant mu=1.15.
            //
            // 5.5, NOT the reference's literal 4.5. The reference combines as
            //   noise_pred = cond + g_ref * (cond - uncond)      (pipeline_krea2.py:666)
            // which its own docstring (:489-492) notes equals standard CFG at
            // scale 1 + g_ref. llama uses the standard formulation
            //   noise_pred = uncond + g * (cond - uncond)
            // everywhere (g = 1 is the identity, as every other arch here
            // assumes), so the reference default g_ref = 4.5 is g = 5.5 for us.
            // Do NOT "correct" this back to 4.5: that would be g_ref = 3.5.
            params.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;
            params.prediction_type = LLAMA_PREDICTION_V;  // Rectified flow (velocity)
            params.default_steps = 28;
            params.default_cfg_scale = 5.5f;
            params.default_width = 1024;
            params.default_height = 1024;
            break;

        case LLAMA_DIFFUSION_WAN:
        case LLAMA_DIFFUSION_WAN_MOE:
            params.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;
            params.prediction_type = LLAMA_PREDICTION_V;  // Flow matching velocity
            params.default_steps = 30;
            params.default_cfg_scale = 5.0f;
            params.cfg_rescale = 0.7f;  // Reduce CFG grid artifacts in patch-based DiT
            params.default_width = 512;
            params.default_height = 512;
            break;

        case LLAMA_DIFFUSION_PIXART_SIGMA:
            params.scheduler_type = LLAMA_SCHEDULER_DPM_SOLVER_PP;
            params.prediction_type = LLAMA_PREDICTION_EPSILON;
            params.default_steps = 20;
            params.default_cfg_scale = 4.5f;
            params.default_width = 512;
            params.default_height = 512;
            break;

        case LLAMA_DIFFUSION_HUNYUAN_VIDEO:
            params.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;
            params.prediction_type = LLAMA_PREDICTION_V;  // Flow matching velocity
            params.default_steps = 50;
            params.default_cfg_scale = 1.0f;  // Distilled guidance via guidance_embed
            params.default_width = 848;
            params.default_height = 480;
            break;

        case LLAMA_DIFFUSION_HUNYUAN_DIT:
            params.scheduler_type = LLAMA_SCHEDULER_DDPM;
            params.prediction_type = LLAMA_PREDICTION_V;
            params.default_steps = 100;
            params.default_cfg_scale = 6.0f;
            params.default_width = 1024;
            params.default_height = 1024;
            break;

        case LLAMA_DIFFUSION_LTX_VIDEO:
            params.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;
            params.prediction_type = LLAMA_PREDICTION_V;
            params.default_steps = 30;
            params.default_cfg_scale = 1.0f;  // No CFG needed
            params.default_width = 512;
            params.default_height = 288;
            break;

        case LLAMA_DIFFUSION_LUMINA2:
            params.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;
            params.prediction_type = LLAMA_PREDICTION_V;  // Flow matching velocity
            params.default_steps = 30;
            params.default_cfg_scale = 4.0f;
            params.default_width = 1024;
            params.default_height = 1024;
            break;

        case LLAMA_DIFFUSION_MOCHI:
            params.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;
            params.prediction_type = LLAMA_PREDICTION_V;  // Flow matching velocity
            params.default_steps = 50;
            params.default_cfg_scale = 4.5f;
            params.default_width = 848;
            params.default_height = 480;
            break;

        case LLAMA_DIFFUSION_SANA:
            params.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;
            params.prediction_type = LLAMA_PREDICTION_V;  // Flow matching velocity
            params.default_steps = 20;
            params.default_cfg_scale = 4.5f;
            params.default_width = 1024;
            params.default_height = 1024;
            break;

        case LLAMA_DIFFUSION_AURAFLOW:
            params.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;
            params.prediction_type = LLAMA_PREDICTION_V;  // Flow matching velocity
            params.default_steps = 50;
            params.default_cfg_scale = 3.5f;
            params.default_width = 1024;
            params.default_height = 1024;
            break;

        case LLAMA_DIFFUSION_KOLORS:
            params.scheduler_type = LLAMA_SCHEDULER_EULER;
            params.prediction_type = LLAMA_PREDICTION_EPSILON;
            params.default_steps = 50;
            params.default_cfg_scale = 5.0f;
            params.default_width = 1024;
            params.default_height = 1024;
            break;

        case LLAMA_DIFFUSION_SD35_MEDIUM:
        case LLAMA_DIFFUSION_SD35_LARGE:
            params.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;
            params.prediction_type = LLAMA_PREDICTION_V;  // SD3.5 uses flow matching
            params.default_steps = 28;
            params.default_cfg_scale = 4.5f;
            params.default_width = 1024;
            params.default_height = 1024;
            break;

        case LLAMA_DIFFUSION_SD35_LARGE_TURBO:
            params.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;
            params.prediction_type = LLAMA_PREDICTION_V;  // SD3.5 Turbo: distilled, few-step
            params.default_steps = 4;
            params.default_cfg_scale = 0.0f;  // No CFG needed for distilled model
            params.default_width = 1024;
            params.default_height = 1024;
            break;

        case LLAMA_DIFFUSION_SDXL_TURBO:
            params.scheduler_type = LLAMA_SCHEDULER_EULER;
            params.prediction_type = LLAMA_PREDICTION_EPSILON;
            params.default_steps = 1;  // Single-step distilled
            params.default_cfg_scale = 0.0f;  // No CFG needed
            params.default_width = 512;
            params.default_height = 512;
            break;

        case LLAMA_DIFFUSION_SDXL_LIGHTNING:
            params.scheduler_type = LLAMA_SCHEDULER_EULER;
            params.prediction_type = LLAMA_PREDICTION_EPSILON;
            params.default_steps = 4;  // 4-step distilled
            params.default_cfg_scale = 0.0f;  // No CFG needed
            params.default_width = 1024;
            params.default_height = 1024;
            break;

        case LLAMA_DIFFUSION_PIXART_ALPHA:
            params.scheduler_type = LLAMA_SCHEDULER_DPM_SOLVER_PP;
            params.prediction_type = LLAMA_PREDICTION_EPSILON;
            params.default_steps = 20;
            params.default_cfg_scale = 4.5f;
            params.default_width = 512;
            params.default_height = 512;
            break;

        case LLAMA_DIFFUSION_PLAYGROUND_V25:
            params.scheduler_type = LLAMA_SCHEDULER_EULER;
            params.prediction_type = LLAMA_PREDICTION_EPSILON;
            params.default_steps = 50;
            params.default_cfg_scale = 3.0f;
            params.default_width = 1024;
            params.default_height = 1024;
            break;

        case LLAMA_DIFFUSION_OPENSORA:
            params.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;
            params.prediction_type = LLAMA_PREDICTION_V;  // Flow matching velocity
            params.default_steps = 30;
            params.default_cfg_scale = 7.0f;
            params.default_width = 256;
            params.default_height = 256;
            break;

        case LLAMA_DIFFUSION_LATTE:
            params.scheduler_type = LLAMA_SCHEDULER_DDPM;
            params.prediction_type = LLAMA_PREDICTION_EPSILON;
            params.default_steps = 50;
            params.default_cfg_scale = 7.5f;
            params.default_width = 256;
            params.default_height = 256;
            break;

        case LLAMA_DIFFUSION_MODELSCOPE:
            params.scheduler_type = LLAMA_SCHEDULER_DDIM;
            params.prediction_type = LLAMA_PREDICTION_EPSILON;
            params.default_steps = 50;
            params.default_cfg_scale = 9.0f;
            params.default_width = 256;
            params.default_height = 256;
            break;

        case LLAMA_DIFFUSION_CASCADE:
            params.scheduler_type = LLAMA_SCHEDULER_DDPM;
            params.prediction_type = LLAMA_PREDICTION_EPSILON;
            params.default_steps = 20;  // Stage C default
            params.default_cfg_scale = 4.0f;
            params.default_width = 1024;
            params.default_height = 1024;
            break;

        case LLAMA_DIFFUSION_DEEPFLOYD_IF:
            params.scheduler_type = LLAMA_SCHEDULER_DDPM;
            params.prediction_type = LLAMA_PREDICTION_EPSILON;
            params.default_steps = 100;
            params.default_cfg_scale = 7.0f;
            params.default_width = 64;
            params.default_height = 64;
            break;

        case LLAMA_DIFFUSION_KANDINSKY3:
            params.scheduler_type = LLAMA_SCHEDULER_DDPM;
            params.prediction_type = LLAMA_PREDICTION_EPSILON;
            params.default_steps = 25;
            params.default_cfg_scale = 4.0f;
            params.default_width = 1024;
            params.default_height = 1024;
            break;

        default:
            params.scheduler_type = LLAMA_SCHEDULER_EULER;
            params.prediction_type = LLAMA_PREDICTION_EPSILON;
            params.default_steps = DEFAULT_STEPS_SD15;
            params.default_cfg_scale = DEFAULT_CFG_SCALE;
            params.default_width = SD15_WIDTH;
            params.default_height = SD15_HEIGHT;
            break;
    }

    // Initialize memory params to defaults (no optimizations)
    params.memory = llama_memory_default_params();

    return params;
}

//
// Memory optimization parameters
//

struct llama_memory_params llama_memory_default_params(void) {
    struct llama_memory_params params = {};

    params.vae_tile_size = DEFAULT_VAE_TILE_SIZE;          // 0 = disabled
    params.vae_tile_overlap = DEFAULT_VAE_TILE_OVERLAP;    // 64 pixels
    params.denoise_tile_size = 0;                          // 0 = disabled (MultiDiffusion off)
    params.denoise_tile_overlap = 128;                     // 128px = 16 latent units
    params.attention_slices = DEFAULT_ATTENTION_SLICES;    // 0 = auto/disabled
    params.cpu_offload = false;
    params.max_vram_mb = 0;                                // 0 = unlimited
    params.sequential_offload = false;
    params.enable_vae_slicing = false;
    params.vae_channel_slice_size = LATENT_CHANNELS;       // Process all channels at once

    return params;
}

struct llama_memory_params llama_memory_low_vram_params(void) {
    struct llama_memory_params params = {};

    // Aggressive memory optimization for 8GB or less VRAM
    params.vae_tile_size = 256;                            // Smaller tiles
    params.vae_tile_overlap = 64;
    params.denoise_tile_size = 0;                          // 0 = disabled
    params.denoise_tile_overlap = 128;
    params.attention_slices = 4;                           // Split attention into 4 parts
    params.cpu_offload = false;                            // Don't offload by default
    params.max_vram_mb = LOW_VRAM_THRESHOLD_MB;
    params.sequential_offload = false;
    params.enable_vae_slicing = true;                      // Enable VAE channel slicing
    params.vae_channel_slice_size = 1;                     // Process one channel at a time

    return params;
}

struct llama_memory_params llama_memory_medium_vram_params(void) {
    struct llama_memory_params params = {};

    // Balanced optimization for 8-16GB VRAM
    params.vae_tile_size = 512;                            // Larger tiles
    params.vae_tile_overlap = 64;
    params.denoise_tile_size = 0;                          // 0 = disabled
    params.denoise_tile_overlap = 128;
    params.attention_slices = 2;                           // Split attention in half
    params.cpu_offload = false;
    params.max_vram_mb = MEDIUM_VRAM_THRESHOLD_MB;
    params.sequential_offload = false;
    params.enable_vae_slicing = false;
    params.vae_channel_slice_size = LATENT_CHANNELS;

    return params;
}

struct llama_memory_params llama_memory_cpu_offload_params(void) {
    struct llama_memory_params params = {};

    // Maximum memory optimization with CPU offloading
    params.vae_tile_size = 256;
    params.vae_tile_overlap = 64;
    params.denoise_tile_size = 0;                          // 0 = disabled
    params.denoise_tile_overlap = 128;
    params.attention_slices = 8;                           // Aggressive slicing
    params.cpu_offload = true;                             // Enable CPU offloading
    params.max_vram_mb = 4096;                             // Target 4GB VRAM
    params.sequential_offload = true;                      // Offload each layer
    params.enable_vae_slicing = true;
    params.vae_channel_slice_size = 1;

    return params;
}

//
// Utility functions
//

const char * llama_cache_mode_name(enum llama_cache_mode mode) {
    switch (mode) {
        case LLAMA_CACHE_NONE:       return "none";
        case LLAMA_CACHE_UCACHE:     return "ucache";
        case LLAMA_CACHE_EASYCACHE:  return "easycache";
        default:                          return "unknown";
    }
}

const char * llama_diffusion_type_name(enum llama_diffusion_type type) {
    switch (type) {
        case LLAMA_DIFFUSION_SD15:        return "Stable Diffusion 1.5";
        case LLAMA_DIFFUSION_SD20:        return "Stable Diffusion 2.0/2.1";
        case LLAMA_DIFFUSION_SDXL:        return "Stable Diffusion XL";
        case LLAMA_DIFFUSION_FLUX:        return "FLUX.1";
        case LLAMA_DIFFUSION_UNKNOWN:     return "Unknown";
        case LLAMA_DIFFUSION_SD3_MEDIUM:  return "Stable Diffusion 3 Medium";
        case LLAMA_DIFFUSION_SD3_LARGE:   return "Stable Diffusion 3 Large";
        case LLAMA_DIFFUSION_FLUX2_DEV:   return "FLUX.2 Dev";
        case LLAMA_DIFFUSION_FLUX2_KLEIN: return "FLUX.2 Klein";
        case LLAMA_DIFFUSION_FLUX_KONTEXT:   return "FLUX Kontext";
        case LLAMA_DIFFUSION_QWEN_IMAGE:     return "Qwen-Image";
        case LLAMA_DIFFUSION_QWEN_IMAGE_EDIT: return "Qwen-Image-Edit";
        case LLAMA_DIFFUSION_QWEN_IMAGE_21:   return "Qwen-Image-2.1";
        case LLAMA_DIFFUSION_CHROMA:         return "Chroma";
        case LLAMA_DIFFUSION_Z_IMAGE:        return "Z-Image";
        case LLAMA_DIFFUSION_KREA2_TURBO:    return "Krea-2-Turbo";
        case LLAMA_DIFFUSION_KREA2_BASE:     return "Krea-2 Base";
        case LLAMA_DIFFUSION_WAN:            return "Wan";
        case LLAMA_DIFFUSION_WAN_MOE:        return "Wan-MoE";
        case LLAMA_DIFFUSION_PIXART_SIGMA:   return "PixArt-Sigma";
        case LLAMA_DIFFUSION_HUNYUAN_VIDEO:  return "HunyuanVideo";
        case LLAMA_DIFFUSION_HUNYUAN_DIT:   return "Hunyuan-DiT";
        case LLAMA_DIFFUSION_LTX_VIDEO:     return "LTX-Video";
        case LLAMA_DIFFUSION_LUMINA2:       return "Lumina-Image 2.0";
        case LLAMA_DIFFUSION_MOCHI:         return "Mochi";
        case LLAMA_DIFFUSION_SANA:          return "Sana";
        case LLAMA_DIFFUSION_AURAFLOW:      return "AuraFlow";
        case LLAMA_DIFFUSION_KOLORS:        return "Kolors";
        case LLAMA_DIFFUSION_SD35_MEDIUM:       return "Stable Diffusion 3.5 Medium";
        case LLAMA_DIFFUSION_SD35_LARGE:        return "Stable Diffusion 3.5 Large";
        case LLAMA_DIFFUSION_SD35_LARGE_TURBO:  return "Stable Diffusion 3.5 Large Turbo";
        case LLAMA_DIFFUSION_SDXL_TURBO:        return "SDXL Turbo";
        case LLAMA_DIFFUSION_SDXL_LIGHTNING:    return "SDXL Lightning";
        case LLAMA_DIFFUSION_PIXART_ALPHA:      return "PixArt-Alpha";
        case LLAMA_DIFFUSION_PLAYGROUND_V25:    return "Playground v2.5";
        case LLAMA_DIFFUSION_OPENSORA:          return "OpenSora";
        case LLAMA_DIFFUSION_LATTE:             return "Latte";
        case LLAMA_DIFFUSION_MODELSCOPE:        return "ModelScope T2V";
        case LLAMA_DIFFUSION_CASCADE:           return "Stable Cascade";
        case LLAMA_DIFFUSION_DEEPFLOYD_IF:      return "DeepFloyd IF";
        case LLAMA_DIFFUSION_KANDINSKY3:        return "Kandinsky 3";
        default:                                  return "Invalid";
    }
}

// Per-type capability contract -- see the doc comment in llama-diffusion.h.
//
// THE TABLE MIRRORS THE img2img DISPATCH AS IT EXISTS. It is a report on the
// code, not an opinion about it: a capability is true when
// llama_diffusion_img2img() reaches a denoise branch that can run for
// this type, and false only when it cannot. Anything else publishes a false
// capability -- either refusing an edit that works, or promising one that
// does not.
//
//   edit = true  <=>  llama_diffusion_img2img() reaches a branch that
//                     runs for this type, which is either
//                       (a) a TYPE-AWARE branch naming it (Qwen-Image, Z-Image,
//                           Lumina2, SD3.x, FLUX/Chroma, PixArt-Sigma,
//                           Hunyuan-DiT, SDXL/Kolors), or
//                       (b) the generic "Standard SD1.5/2.x U-Net" fallthrough,
//                           which needs ctx->unet -- so every type that loads a
//                           U-Net (the SDXL variants, Kolors, Cascade,
//                           DeepFloyd IF, Kandinsky 3) reaches a running branch,
//                     or, for FLUX.2 Klein, llama_diffusion_set_reference_images().
//                     A DiT-only type that no branch names has NO U-Net, so the
//                     fallthrough dies on a nullptr and the endpoint answers
//                     HTTP 500. Refusing up front with a 400 is the honest answer.
//   video types  ->  {false, false, 0}: still-image generation and editing
//                     are not what they do; they are served by
//                     /v1/videos/* , not /v1/images/* .
//   max_reference_images = 1 for the single-init-image img2img/inpaint types,
//                     4 for Klein (references ride the DiT sequence), 0 when
//                     edit is false.
//
// SUSPECTED QUALITY DEFECTS ARE NOT ENCODED HERE. The generic fallthrough
// hands an SDXL-family U-Net no size/pooled conditioning (denoise_step_sd, not
// denoise_step_sdxl), and a Cascade/DeepFloyd stage is one leg of a multi-stage
// pipeline being driven single-stage. Both are worth fixing in the pipeline;
// neither makes the branch unreachable, and encoding a suspicion here would
// silently refuse requests that work today.
//
// NO `default:` -- adding an enum value must break this build until someone
// decides what the server may promise for it.
//
// `lora` is decided separately, below, and merged in by the public wrapper.
static struct llama_diffusion_capabilities diffusion_type_render_capabilities(
    enum llama_diffusion_type type
) {
    const struct llama_diffusion_capabilities t2i_only  = { true,  false, 0, false };
    const struct llama_diffusion_capabilities editable  = { true,  true,  1, false };
    const struct llama_diffusion_capabilities klein     = { true,  true,  4, false };
    const struct llama_diffusion_capabilities nothing   = { false, false, 0, false };

    switch (type) {
        // (a) Named in the llama_diffusion_img2img() type dispatch.
        case LLAMA_DIFFUSION_SDXL:              return editable;
        case LLAMA_DIFFUSION_KOLORS:            return editable;
        case LLAMA_DIFFUSION_FLUX:              return editable;
        case LLAMA_DIFFUSION_CHROMA:            return editable;
        case LLAMA_DIFFUSION_SD3_MEDIUM:        return editable;
        case LLAMA_DIFFUSION_SD3_LARGE:         return editable;
        case LLAMA_DIFFUSION_SD35_MEDIUM:       return editable;
        case LLAMA_DIFFUSION_SD35_LARGE:        return editable;
        case LLAMA_DIFFUSION_SD35_LARGE_TURBO:  return editable;
        case LLAMA_DIFFUSION_QWEN_IMAGE:        return editable;
        case LLAMA_DIFFUSION_QWEN_IMAGE_EDIT:   return editable;
        // Qwen 2.1 requires the loaded VLM, vision tower and VAE. The
        // context-level capability below verifies those prerequisites.
        case LLAMA_DIFFUSION_QWEN_IMAGE_21:     return t2i_only;
        case LLAMA_DIFFUSION_PIXART_SIGMA:      return editable;
        case LLAMA_DIFFUSION_HUNYUAN_DIT:       return editable;
        // Both are in the flow-matching img2img branch
        // ((is_qwen_image || ... || is_lumina2_i2i || is_z_image || ...) && ctx->dit)
        // and have worked there since they landed.
        case LLAMA_DIFFUSION_Z_IMAGE:           return editable;
        case LLAMA_DIFFUSION_LUMINA2:           return editable;

        // (b) Not named, but they load a U-Net, so the generic
        // "Standard SD1.5/2.x U-Net" fallthrough runs. SD15/SD20 are what that
        // branch is written for; the SDXL variants reach it without SDXL
        // conditioning and Cascade/DeepFloyd/Kandinsky reach it one stage at a
        // time -- quality defects to fix in the pipeline, not reasons to refuse
        // the request here (see the note above).
        case LLAMA_DIFFUSION_SD15:              return editable;
        case LLAMA_DIFFUSION_SD20:              return editable;
        case LLAMA_DIFFUSION_SDXL_TURBO:        return editable;
        case LLAMA_DIFFUSION_SDXL_LIGHTNING:    return editable;
        case LLAMA_DIFFUSION_PLAYGROUND_V25:    return editable;
        case LLAMA_DIFFUSION_CASCADE:           return editable;
        case LLAMA_DIFFUSION_DEEPFLOYD_IF:      return editable;
        case LLAMA_DIFFUSION_KANDINSKY3:        return editable;

        // Reference conditioning, not img2img: the images ride the DiT
        // sequence as clean tokens (Flux2KleinPipeline contract).
        case LLAMA_DIFFUSION_FLUX2_KLEIN:       return klein;

        // Text-to-image only: DiT-only types (llama_dit, no ctx->unet)
        // that no img2img branch names. The fallthrough would reach a null
        // U-Net -- which is exactly how a reference image sent to a loaded
        // Krea-2-Turbo came back as HTTP 500 on 2026-09-05.
        //
        // KREA-2 IS THE ONE TYPE WHOSE ANSWER MOVES. Reference conditioning
        // arrives with an IN-CONTEXT ADAPTER, not with the architecture, so the
        // per-TYPE answer stays text-to-image only and
        // llama_diffusion_context_capabilities() is what a loaded model
        // publishes. A listing row for a krea2 file that is not loaded is
        // honest here: with no adapter merged, that file takes no references.
        case LLAMA_DIFFUSION_KREA2_TURBO:       return t2i_only;
        case LLAMA_DIFFUSION_KREA2_BASE:        return t2i_only;
        case LLAMA_DIFFUSION_FLUX2_DEV:         return t2i_only;
        case LLAMA_DIFFUSION_FLUX_KONTEXT:      return t2i_only;
        case LLAMA_DIFFUSION_SANA:              return t2i_only;
        case LLAMA_DIFFUSION_AURAFLOW:          return t2i_only;
        // PixArt-Alpha loads LLAMA_DIT_PIXART_ALPHA, and the img2img
        // is_pixart branch covers PixArt-SIGMA only.
        case LLAMA_DIFFUSION_PIXART_ALPHA:      return t2i_only;

        // Video: served by /v1/videos/*, with their own capability block.
        case LLAMA_DIFFUSION_WAN:               return nothing;
        case LLAMA_DIFFUSION_WAN_MOE:           return nothing;
        case LLAMA_DIFFUSION_HUNYUAN_VIDEO:     return nothing;
        case LLAMA_DIFFUSION_LTX_VIDEO:         return nothing;
        case LLAMA_DIFFUSION_MOCHI:             return nothing;
        case LLAMA_DIFFUSION_OPENSORA:          return nothing;
        case LLAMA_DIFFUSION_LATTE:             return nothing;
        case LLAMA_DIFFUSION_MODELSCOPE:        return nothing;

        // An unidentified model promises nothing.
        case LLAMA_DIFFUSION_UNKNOWN:           return nothing;
    }

    // Not reachable for a valid enum value; an out-of-range cast lands here.
    return nothing;
}

// ── Does THIS type's load path merge a LoRA? ───────────────────────────────
//
// Read off the loader, not off the architecture. llama_diffusion_load_unified()
// is a chain of per-type branches, and most of them `return ctx;` before the
// end of the function -- so the generic merge-on-load in
// llama_diffusion_create() (the "Apply LoRA if path provided" block) is
// reached ONLY by the types that fall through the whole chain. Two branches
// merge on their own: Wan/Wan-MoE, and Krea-2 (added in Task 22).
//
// Everything else returns early WITHOUT a merge, which means params.lora_path
// is silently ignored for it. That is precisely the failure this field exists
// to stop being invisible: a request that named a LoRA used to render the base
// model and report success. False here makes the server refuse instead.
//
// No `default:` -- a new enum value must be classified here on purpose. When
// you add one, find its branch in llama_diffusion_load_unified(): if it
// returns before the end of that function and does not call
// llama_lora_apply() itself, the answer is false.
static bool diffusion_type_load_path_merges_lora(enum llama_diffusion_type type) {
    switch (type) {
        // Own merge inside the branch.
        case LLAMA_DIFFUSION_KREA2_TURBO:       return true;
        case LLAMA_DIFFUSION_KREA2_BASE:        return true;
        case LLAMA_DIFFUSION_WAN:               return true;
        case LLAMA_DIFFUSION_WAN_MOE:           return true;

        // Fall through the whole branch chain into llama_diffusion_create(),
        // where the generic merge runs over U-Net + DiT + text encoder tensors.
        case LLAMA_DIFFUSION_SD15:              return true;
        case LLAMA_DIFFUSION_SD20:              return true;
        case LLAMA_DIFFUSION_SDXL:              return true;
        case LLAMA_DIFFUSION_SDXL_TURBO:        return true;
        case LLAMA_DIFFUSION_SDXL_LIGHTNING:    return true;
        case LLAMA_DIFFUSION_PLAYGROUND_V25:    return true;
        case LLAMA_DIFFUSION_CASCADE:           return true;
        case LLAMA_DIFFUSION_DEEPFLOYD_IF:      return true;
        case LLAMA_DIFFUSION_KANDINSKY3:        return true;
        case LLAMA_DIFFUSION_FLUX:              return true;
        case LLAMA_DIFFUSION_CHROMA:            return true;
        case LLAMA_DIFFUSION_FLUX2_DEV:         return true;
        case LLAMA_DIFFUSION_FLUX_KONTEXT:      return true;
        case LLAMA_DIFFUSION_PIXART_ALPHA:      return true;
        case LLAMA_DIFFUSION_AURAFLOW:          return true;
        case LLAMA_DIFFUSION_OPENSORA:          return true;
        case LLAMA_DIFFUSION_LATTE:             return true;
        case LLAMA_DIFFUSION_MODELSCOPE:        return true;

        // Early `return ctx;` in llama_diffusion_load_unified() with no
        // merge of their own: params.lora_path never reaches a
        // llama_lora_apply() for these.
        case LLAMA_DIFFUSION_QWEN_IMAGE:        return false;
        case LLAMA_DIFFUSION_QWEN_IMAGE_EDIT:   return false;
        case LLAMA_DIFFUSION_QWEN_IMAGE_21:     return false;
        case LLAMA_DIFFUSION_PIXART_SIGMA:      return false;
        case LLAMA_DIFFUSION_HUNYUAN_DIT:       return false;
        case LLAMA_DIFFUSION_LUMINA2:           return false;
        case LLAMA_DIFFUSION_Z_IMAGE:           return false;
        case LLAMA_DIFFUSION_FLUX2_KLEIN:       return false;
        case LLAMA_DIFFUSION_KOLORS:            return false;
        case LLAMA_DIFFUSION_SANA:              return false;
        case LLAMA_DIFFUSION_SD3_MEDIUM:        return false;
        case LLAMA_DIFFUSION_SD3_LARGE:         return false;
        case LLAMA_DIFFUSION_SD35_MEDIUM:       return false;
        case LLAMA_DIFFUSION_SD35_LARGE:        return false;
        case LLAMA_DIFFUSION_SD35_LARGE_TURBO:  return false;
        case LLAMA_DIFFUSION_LTX_VIDEO:         return false;
        case LLAMA_DIFFUSION_MOCHI:             return false;
        case LLAMA_DIFFUSION_HUNYUAN_VIDEO:     return false;

        // An unidentified model promises nothing.
        case LLAMA_DIFFUSION_UNKNOWN:           return false;
    }

    return false;
}

struct llama_diffusion_capabilities llama_diffusion_type_capabilities(
    enum llama_diffusion_type type
) {
    struct llama_diffusion_capabilities caps = diffusion_type_render_capabilities(type);
    caps.lora = diffusion_type_load_path_merges_lora(type);
    return caps;
}

// Does this LoRA GGUF carry `lora.in_context = true`?
//
// Metadata only (no_alloc), so it costs one header read and no tensor data.
// THE KV TYPE IS CHECKED rather than assumed: ggml's typed getters GGML_ASSERT
// on a mismatch, which aborts the process -- a malformed third-party adapter
// must not be able to take the server down over an optional flag. Absent or
// wrongly-typed reads false: an adapter that does not say it is in-context is
// not treated as one.
static bool lora_gguf_is_in_context(const char * path) {
    if (!path || !path[0]) return false;
    struct gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    struct gguf_context * g = gguf_init_from_file(path, gp);
    if (!g) return false;
    bool v = false;
    const int64_t k = gguf_find_key(g, "lora.in_context");
    if (k >= 0 && gguf_get_kv_type(g, k) == GGUF_TYPE_BOOL) {
        v = gguf_get_val_bool(g, k);
    }
    gguf_free(g);
    return v;
}

struct llama_diffusion_capabilities llama_diffusion_context_capabilities(
    const struct llama_diffusion_ctx * ctx
) {
    if (!ctx) {
        // Nothing loaded promises nothing -- "unknown" must not read as "yes".
        const struct llama_diffusion_capabilities nothing = { false, false, 0, false };
        return nothing;
    }

    struct llama_diffusion_capabilities caps =
        llama_diffusion_type_capabilities(ctx->params.type);

    if (ctx->params.type == LLAMA_DIFFUSION_QWEN_IMAGE_21 &&
        ctx->dit && ctx->vae && ctx->vlm_ctx && ctx->mmproj && ctx->is_ready) {
        caps.edit = true;
        // Four ~1024-slot images leave room for instructions in the 8192-row
        // encoder context. The architecture supports more with a larger context.
        caps.max_reference_images = 4;
    }

    // See the doc comment on llama_diffusion_context_capabilities: the
    // adapter is what carries reference conditioning, and the vision tower is
    // what lets the prompt encoder SEE a reference. Both, or neither.
    const bool is_krea2 = (ctx->params.type == LLAMA_DIFFUSION_KREA2_TURBO ||
                           ctx->params.type == LLAMA_DIFFUSION_KREA2_BASE);
    if (is_krea2 && ctx->krea2_lora_in_context && ctx->mmproj && ctx->dit) {
        caps.edit = true;
        caps.max_reference_images = LLAMA_KREA2_MAX_REFS;
    }
    return caps;
}

const char * llama_diffusion_reference_unavailable_reason(
    const struct llama_diffusion_ctx * ctx
) {
    if (!ctx) return "no model is loaded";
    if (llama_diffusion_context_capabilities(ctx).edit) return nullptr;

    if (ctx->params.type == LLAMA_DIFFUSION_QWEN_IMAGE_21) {
        return "native reference editing requires the DiT, RGBA VAE, Qwen3-VL encoder and matching mmproj to load";
    }

    const bool is_krea2 = (ctx->params.type == LLAMA_DIFFUSION_KREA2_TURBO ||
                           ctx->params.type == LLAMA_DIFFUSION_KREA2_BASE);
    if (!is_krea2) {
        return "this model type has no image-editing or reference-conditioning path";
    }
    // The three terms context_capabilities() requires, reported in the order a
    // reader can act on: the adapter is the caller's choice, the vision tower is
    // an install, a missing DiT is a broken load.
    if (!ctx->dit) {
        return "its DiT did not load, so there is nothing to attach references to";
    }
    if (!ctx->krea2_lora_in_context) {
        return "no in-context adapter is merged into it -- the LoRA that was merged carries no "
               "lora.in_context=true, so the model has no reference-token path";
    }
    if (!ctx->mmproj) {
        return "no vision tower (mmproj-F16.gguf) is loaded beside the model, and the prompt "
               "encoder must SEE the references";
    }
    return "reference conditioning is unavailable on this model";
}

void llama_diffusion_krea2_set_grounding_px(
    struct llama_diffusion_ctx * ctx, int px
) {
    if (!ctx) return;
    ctx->krea2_grounding_px = px > 0 ? px : 0;
}

struct llama_diffusion_params llama_diffusion_get_params(
    const struct llama_diffusion_ctx * ctx
) {
    if (!ctx) {
        return llama_diffusion_default_params(LLAMA_DIFFUSION_SD15);
    }
    return ctx->params;
}

void llama_diffusion_get_recommended_size(
    enum llama_diffusion_type type,
    int * width,
    int * height
) {
    if (!width || !height) return;

    switch (type) {
        case LLAMA_DIFFUSION_SD15:
            *width = SD15_WIDTH;
            *height = SD15_HEIGHT;
            break;
        case LLAMA_DIFFUSION_SD20:
            *width = SD20_WIDTH;
            *height = SD20_HEIGHT;
            break;
        case LLAMA_DIFFUSION_SDXL:
            *width = SDXL_WIDTH;
            *height = SDXL_HEIGHT;
            break;
        case LLAMA_DIFFUSION_FLUX:
            *width = FLUX_WIDTH;
            *height = FLUX_HEIGHT;
            break;
        case LLAMA_DIFFUSION_SD3_MEDIUM:
        case LLAMA_DIFFUSION_SD3_LARGE:
            *width = SD3_WIDTH;
            *height = SD3_HEIGHT;
            break;
        case LLAMA_DIFFUSION_FLUX2_DEV:
        case LLAMA_DIFFUSION_FLUX2_KLEIN:
        case LLAMA_DIFFUSION_FLUX_KONTEXT:
        case LLAMA_DIFFUSION_CHROMA:
            *width = FLUX_WIDTH;
            *height = FLUX_HEIGHT;
            break;
        case LLAMA_DIFFUSION_QWEN_IMAGE_21:
        case LLAMA_DIFFUSION_Z_IMAGE:
        case LLAMA_DIFFUSION_KREA2_TURBO:
        case LLAMA_DIFFUSION_KREA2_BASE:
            *width = 1024;
            *height = 1024;
            break;
        case LLAMA_DIFFUSION_WAN:
        case LLAMA_DIFFUSION_WAN_MOE:
            *width = 512;
            *height = 512;
            break;
        case LLAMA_DIFFUSION_PIXART_SIGMA:
            *width = 512;
            *height = 512;
            break;
        case LLAMA_DIFFUSION_HUNYUAN_VIDEO:
            *width = 848;
            *height = 480;
            break;
        case LLAMA_DIFFUSION_HUNYUAN_DIT:
            *width = 1024;
            *height = 1024;
            break;
        case LLAMA_DIFFUSION_LTX_VIDEO:
            *width = 512;
            *height = 288;
            break;
        case LLAMA_DIFFUSION_LUMINA2:
            *width = 1024;
            *height = 1024;
            break;
        case LLAMA_DIFFUSION_SANA:
            *width = 1024;
            *height = 1024;
            break;
        case LLAMA_DIFFUSION_AURAFLOW:
        case LLAMA_DIFFUSION_KOLORS:
            *width = 1024;
            *height = 1024;
            break;
        default:
            *width = SD15_WIDTH;
            *height = SD15_HEIGHT;
            break;
    }
}

bool llama_diffusion_is_ready(const struct llama_diffusion_ctx * ctx) {
    if (!ctx) return false;
    return ctx->is_ready;
}

bool llama_diffusion_is_sdxl(const struct llama_diffusion_ctx * ctx) {
    if (!ctx) return false;
    return ctx->params.type == LLAMA_DIFFUSION_SDXL;
}

bool llama_diffusion_is_unified_gguf(const char * path) {
    if (!path) {
        return false;
    }

    // Open GGUF file with no_alloc=true to just read metadata
    struct gguf_init_params params = {
        /*.no_alloc =*/ true,
        /*.ctx      =*/ nullptr,
    };

    struct gguf_context * gguf_ctx = gguf_init_from_file(path, params);
    if (!gguf_ctx) {
        return false;
    }

    // Check for diffusion model metadata keys
    // The converter may write either "diffusion.type" (unified format) or
    // "diffusion.model_type" (individual component format)
    int64_t type_key = gguf_find_key(gguf_ctx, "diffusion.type");
    if (type_key < 0) {
        type_key = gguf_find_key(gguf_ctx, "diffusion.model_type");
    }

    // A file is a llama diffusion GGUF if it has a diffusion type key
    bool is_unified = (type_key >= 0);

    // Also check for known diffusion architectures via general.architecture
    // Keep this in sync with get_diffusion_type_from_gguf() architecture list
    if (!is_unified) {
        int64_t arch_key = gguf_find_key(gguf_ctx, "general.architecture");
        if (arch_key >= 0) {
            const char * arch = gguf_get_val_str(gguf_ctx, arch_key);
            if (arch) {
                static const char * known_archs[] = {
                    "qwen_image", "stable-diffusion", "flux", "chroma",
                    "z_image", "krea2", "wan", "wan_moe", "wan-moe",
                    "pixart_sigma", "pixart-sigma",
                    "hunyuan_video", "hunyuan-video", "hunyuan_dit", "hunyuan-dit",
                    "ltx_video", "ltx-video", "ltxv", "lumina2", "mochi", "sana",
                    "auraflow", "kolors",
                    "sd3", "sd3_medium", "sd3_large",
                    "diffusion", "diffusion-dit", "diffusion-vae", "diffusion-unet",
                    nullptr,
                };
                for (const char ** p = known_archs; *p; p++) {
                    if (strcmp(arch, *p) == 0) {
                        is_unified = true;
                        break;
                    }
                }
            }
        }
    }

    gguf_free(gguf_ctx);
    return is_unified;
}

//
// Qwen-Image component discovery
//
// Qwen-Image requires 4 components:
// 1. DiT (denoiser) - the main diffusion transformer
// 2. VAE - for encoding/decoding latents
// 3. Text Encoder - Qwen2.5-VL (7B VLM)
// 4. Vision Tower (mmproj) - multimodal projector
//

struct qwen_image_components {
    std::string dit_path;           // Main diffusion model (required, this is what we start with)
    std::string vae_path;           // VAE encoder/decoder
    std::string text_encoder_path;  // Qwen2.5-VL text encoder
    std::string mmproj_path;        // Vision tower / multimodal projector
    bool has_dit;
    bool has_vae;
    bool has_text_encoder;
    bool has_mmproj;
};

// Check if a file exists and is readable
static bool file_exists(const std::string & path) {
    return access(path.c_str(), R_OK) == 0;
}

// Get directory from file path
static std::string get_directory(const std::string & path) {
    size_t pos = path.find_last_of("/\\");
    if (pos == std::string::npos) {
        return ".";
    }
    return path.substr(0, pos);
}


// -- Text-encoder load with a host fallback --------------------------------
//
// EVERY text-encoder branch below asked for n_gpu_layers = 999 and treated a
// null return as "this file is not usable", which is how a Krea-2 checkpoint
// whose encoder was PRESENT AND VALID ended up logging
//
//     failed to load Qwen3-VL-4B model from <path>
//     WARNING: Qwen3-VL-4B text encoder not found in <dir>
//     Krea-2 requires Qwen3-VL-4B-Instruct. Download Qwen3-VL-4B-Instruct-Q8_0.gguf
//
// while the real message, three lines earlier, was
//
//     cudaMalloc failed: out of memory
//     alloc_tensor_range: failed to allocate CUDA0 buffer of size 8045328384
//
// Two separate defects, and this fixes both. The DIAGNOSIS was wrong: a full
// GPU was reported as a missing download, which sends the operator looking for
// a file that is already on disk. And the OUTCOME was wrong: a text encoder
// runs once per request and need not be resident on the device at all, so a
// load that failed only for want of VRAM should retry on the host rather than
// leave the whole pipeline unusable and retrying forever.
//
// The retry is deliberately narrow. It fires only when the device-resident
// attempt returned null AND the device is now too full to hold the file, which
// is the one case where the host has a different answer than the device. A
// file that is corrupt, truncated or of an unsupported architecture fails
// identically on both, so it still fails once, fast, and says so.
//
// out_used_host reports which of the two answered, so a caller can log the
// degradation instead of silently serving a slower pipeline.
static struct llama_model * load_text_encoder_with_host_fallback(
        const std::string & path,
        const char * label,
        bool * out_used_host) {
    if (out_used_host) { *out_used_host = false; }

    struct llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;
    struct llama_model * model = llama_model_load_from_file(path.c_str(), mparams);
    if (model) {
        return model;
    }

    // Was there room? Ask the device rather than parsing the backend error
    // string. Comparing free memory against the FILE SIZE is the honest test:
    // the weights are what the failed allocation was for, and a device with
    // less free memory than the file cannot have failed for another reason.
    size_t free_bytes = 0, total_bytes = 0;
    bool device_is_full = false;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        ggml_backend_dev_memory(dev, &free_bytes, &total_bytes);
        std::error_code ec;
        const uintmax_t file_bytes = std::filesystem::file_size(path, ec);
        if (!ec && free_bytes < (size_t) file_bytes) {
            device_is_full = true;
        }
        break;   // the encoder is placed on the first GPU, as above
    }

    if (!device_is_full) {
        fprintf(stderr, "%s: failed to load %s from '%s' -- the loader rejected the "
                        "file (%zu MiB free on the device, so this is NOT an "
                        "out-of-memory); check that it is a complete, supported "
                        "checkpoint\n",
                __func__, label, path.c_str(), free_bytes / (1024 * 1024));
        return nullptr;
    }

    fprintf(stderr, "%s: %s did not fit on the GPU (%zu MiB free of %zu MiB) -- "
                    "retrying on the host. The file is fine; the device is full.\n",
            __func__, label, free_bytes / (1024 * 1024), total_bytes / (1024 * 1024));

    mparams.n_gpu_layers = 0;
    model = llama_model_load_from_file(path.c_str(), mparams);
    if (!model) {
        fprintf(stderr, "%s: failed to load %s from '%s' on the host as well\n",
                __func__, label, path.c_str());
        return nullptr;
    }

    if (out_used_host) { *out_used_host = true; }
    fprintf(stderr, "%s: %s loaded on the HOST. Generation will work; text encoding "
                    "will be slower than usual until the GPU has room.\n", __func__, label);
    return model;
}


// Get filename from path
static std::string get_filename(const std::string & path) {
    size_t pos = path.find_last_of("/\\");
    if (pos == std::string::npos) {
        return path;
    }
    return path.substr(pos + 1);
}

// Discover Qwen-Image components from a DiT model path
static qwen_image_components discover_qwen_image_components(const std::string & dit_path) {
    qwen_image_components comp = {};
    comp.dit_path = dit_path;
    comp.has_dit = file_exists(dit_path);

    std::string dir = get_directory(dit_path);

    // Known VAE patterns for Qwen-Image (prefer GGUF over safetensors)
    std::vector<std::string> vae_patterns = {
        "qwen_image_vae.gguf",
        "qwen_image_2_1_vae.gguf",
        "qwen-image-2.1-vae.gguf",
        "qwen-image-vae.gguf",
        "vae.gguf",
        "qwen_image_vae.safetensors",
        "vae.safetensors",
    };

    // Known text encoder patterns (Qwen2.5-VL)
    std::vector<std::string> text_encoder_patterns = {
        "Qwen2.5-VL-7B-Instruct-UD-Q4_K_XL.gguf",
        "Qwen2.5-VL-7B-Instruct-Q8_0.gguf",
        "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
        "Qwen2.5-VL-7B-Instruct.gguf",
        "qwen2.5-vl-7b-instruct.gguf",
        "qwen3vl_8b.gguf",
        "qwen3-vl-8b.gguf",
        "qwen_2.5_vl_7b_fp8_scaled.safetensors",  // Comfy-Org FP8 version
        "text_encoder.gguf",
        "text_encoder.safetensors",
    };

    // Known mmproj patterns
    std::vector<std::string> mmproj_patterns = {
        "Qwen2.5-VL-7B-Instruct-mmproj-BF16.gguf",
        "Qwen2.5-VL-7B-Instruct-mmproj-F16.gguf",
        "Qwen2.5-VL-7B-Instruct-mmproj.gguf",
        "mmproj-BF16.gguf",
        "mmproj.gguf",
    };

    // Search in same directory as DiT
    for (const auto & pattern : vae_patterns) {
        std::string candidate = dir + "/" + pattern;
        if (file_exists(candidate)) {
            comp.vae_path = candidate;
            comp.has_vae = true;
            break;
        }
    }

    for (const auto & pattern : text_encoder_patterns) {
        std::string candidate = dir + "/" + pattern;
        if (file_exists(candidate)) {
            comp.text_encoder_path = candidate;
            comp.has_text_encoder = true;
            break;
        }
    }
    // Community Qwen3-VL GGUF filenames carry the quantization suffix. Find
    // them without forcing users to rename downloaded artifacts.
    if (!comp.has_text_encoder) {
        std::error_code ec;
        for (const auto & entry : std::filesystem::directory_iterator(dir, ec)) {
            const std::string n = entry.path().filename().string();
            if ((n.find("qwen3vl_8b") != std::string::npos || n.find("qwen3-vl-8b") != std::string::npos) &&
                n.size() > 5 && n.substr(n.size() - 5) == ".gguf" && n.find("mmproj") == std::string::npos) {
                comp.text_encoder_path = dir + "/" + n; comp.has_text_encoder = true; break;
            }
        }
    }

    for (const auto & pattern : mmproj_patterns) {
        std::string candidate = dir + "/" + pattern;
        if (file_exists(candidate)) {
            comp.mmproj_path = candidate;
            comp.has_mmproj = true;
            break;
        }
    }
    if (!comp.has_mmproj) {
        std::error_code ec;
        for (const auto & entry : std::filesystem::directory_iterator(dir, ec)) {
            const std::string n = entry.path().filename().string();
            if (n.find("mmproj") != std::string::npos && n.find("qwen3vl_8b") != std::string::npos &&
                n.size() > 5 && n.substr(n.size() - 5) == ".gguf") {
                comp.mmproj_path = dir + "/" + n; comp.has_mmproj = true; break;
            }
        }
    }

    // Check split_files subdirectories (Comfy-Org HuggingFace structure)
    if (!comp.has_vae) {
        std::vector<std::string> vae_subdirs = {
            "split_files/vae",
            "vae",
        };
        for (const auto & subdir : vae_subdirs) {
            for (const auto & pattern : vae_patterns) {
                std::string candidate = dir + "/" + subdir + "/" + pattern;
                if (file_exists(candidate)) {
                    comp.vae_path = candidate;
                    comp.has_vae = true;
                    break;
                }
            }
            if (comp.has_vae) break;
        }
    }

    if (!comp.has_text_encoder) {
        std::vector<std::string> text_subdirs = {
            "split_files/text_encoders",
            "text_encoders",
        };
        for (const auto & subdir : text_subdirs) {
            for (const auto & pattern : text_encoder_patterns) {
                std::string candidate = dir + "/" + subdir + "/" + pattern;
                if (file_exists(candidate)) {
                    comp.text_encoder_path = candidate;
                    comp.has_text_encoder = true;
                    break;
                }
            }
            if (comp.has_text_encoder) break;
        }
    }

    // Also check parent directory (common for HuggingFace cache structure)
    if (!comp.has_vae || !comp.has_text_encoder || !comp.has_mmproj) {
        std::string parent_dir = get_directory(dir);
        if (parent_dir != dir) {
            if (!comp.has_vae) {
                for (const auto & pattern : vae_patterns) {
                    std::string candidate = parent_dir + "/" + pattern;
                    if (file_exists(candidate)) {
                        comp.vae_path = candidate;
                        comp.has_vae = true;
                        break;
                    }
                }
            }
            if (!comp.has_text_encoder) {
                for (const auto & pattern : text_encoder_patterns) {
                    std::string candidate = parent_dir + "/" + pattern;
                    if (file_exists(candidate)) {
                        comp.text_encoder_path = candidate;
                        comp.has_text_encoder = true;
                        break;
                    }
                }
            }
            if (!comp.has_mmproj) {
                for (const auto & pattern : mmproj_patterns) {
                    std::string candidate = parent_dir + "/" + pattern;
                    if (file_exists(candidate)) {
                        comp.mmproj_path = candidate;
                        comp.has_mmproj = true;
                        break;
                    }
                }
            }
        }
    }

    return comp;
}

// Print component discovery status and download instructions
static void print_qwen_image_component_status(const qwen_image_components & comp) {
    fprintf(stderr, "\n=== Qwen-Image Component Status ===\n");
    fprintf(stderr, "DiT (denoiser):    %s\n", comp.has_dit ? comp.dit_path.c_str() : "NOT FOUND");
    fprintf(stderr, "VAE:               %s\n", comp.has_vae ? comp.vae_path.c_str() : "NOT FOUND");
    fprintf(stderr, "Text Encoder:      %s\n", comp.has_text_encoder ? comp.text_encoder_path.c_str() : "NOT FOUND");
    fprintf(stderr, "Vision Tower:      %s\n", comp.has_mmproj ? comp.mmproj_path.c_str() : "NOT FOUND");
    fprintf(stderr, "\n");

    if (!comp.has_vae || !comp.has_text_encoder || !comp.has_mmproj) {
        fprintf(stderr, "=== Missing Components - Download Instructions ===\n");
        std::string dir = get_directory(comp.dit_path);

        if (!comp.has_vae) {
            fprintf(stderr, "\nVAE (required for encoding/decoding images):\n");
            fprintf(stderr, "  Download from: Comfy-Org/Qwen-Image_ComfyUI\n");
            fprintf(stderr, "  hf download Comfy-Org/Qwen-Image_ComfyUI split_files/vae/qwen_image_vae.safetensors --local-dir %s\n", dir.c_str());
        }

        if (!comp.has_text_encoder) {
            fprintf(stderr, "\nText Encoder (Qwen2.5-VL-7B - required for text conditioning):\n");
            fprintf(stderr, "  Option 1 (FP8, 9.4GB - from Comfy-Org):\n");
            fprintf(stderr, "    hf download Comfy-Org/Qwen-Image_ComfyUI split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors --local-dir %s\n", dir.c_str());
            fprintf(stderr, "  Option 2 (Q4_K_XL GGUF - from unsloth):\n");
            fprintf(stderr, "    hf download unsloth/Qwen2.5-VL-7B-Instruct-GGUF Qwen2.5-VL-7B-Instruct-UD-Q4_K_XL.gguf --local-dir %s\n", dir.c_str());
        }

        if (!comp.has_mmproj) {
            fprintf(stderr, "\nVision Tower / mmproj (required for multimodal processing):\n");
            fprintf(stderr, "  Download from: unsloth/Qwen2.5-VL-7B-Instruct-GGUF\n");
            fprintf(stderr, "  hf download unsloth/Qwen2.5-VL-7B-Instruct-GGUF mmproj-BF16.gguf --local-dir %s\n", dir.c_str());
        }

        fprintf(stderr, "\n=== Or download all at once (Comfy-Org FP8 versions) ===\n");
        fprintf(stderr, "cd %s && \\\n", dir.c_str());
        fprintf(stderr, "  hf download Comfy-Org/Qwen-Image_ComfyUI split_files/vae/qwen_image_vae.safetensors split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors --local-dir . && \\\n");
        fprintf(stderr, "  hf download unsloth/Qwen2.5-VL-7B-Instruct-GGUF mmproj-BF16.gguf --local-dir .\n");
        fprintf(stderr, "\n");
    }
}

// Discover Wan companion components (VAE + UMT5-XXL) from a DiT model path.
//
// Declared in llama-wan-components.h and deliberately NOT static: the
// video pipeline calls this exact function so both pipelines search the same
// convention filename lists. See that header for why a second copy is unsafe.
wan_components discover_wan_components(const std::string & dit_path) {
    wan_components comp = {};
    comp.dit_path = dit_path;
    comp.has_dit = file_exists(dit_path);

    std::string dir = get_directory(dit_path);

    // VAE patterns (Wan 3D causal VAE)
    std::vector<std::string> vae_patterns = {
        "wan2.1_vae_f16.gguf",
        "wan2.1_vae.gguf",
        "wan_vae.gguf",
        "vae.gguf",
    };

    // T5 text encoder patterns (Wan requires UMT5-XXL, NOT T5-v1.1-XXL)
    std::vector<std::string> t5_patterns = {
        "umt5-xxl-encoder-Q8_0.gguf",
        "umt5-xxl-encoder-Q4_K_M.gguf",
        "umt5-xxl-encoder-F16.gguf",
        "umt5-xxl.gguf",
        "t5-xxl-encoder-Q8_0.gguf",
        "t5xxl.gguf",
    };

    for (const auto & pattern : vae_patterns) {
        std::string candidate = dir + "/" + pattern;
        if (file_exists(candidate)) {
            comp.vae_path = candidate;
            comp.has_vae = true;
            break;
        }
    }

    for (const auto & pattern : t5_patterns) {
        std::string candidate = dir + "/" + pattern;
        if (file_exists(candidate)) {
            comp.t5_path = candidate;
            comp.has_t5 = true;
            break;
        }
    }

    // MoE: look for second DiT expert GGUF (Wan 2.2 MoE)
    std::vector<std::string> dit2_patterns = {
        "wan2.2-t2v-14b-moe-dit-2.gguf",
        "wan2.2-moe-dit-2.gguf",
        "transformer_2.gguf",
        "dit_2.gguf",
        "dit-2.gguf",
    };

    // Also try deriving from the primary DiT path (e.g., foo-dit.gguf → foo-dit-2.gguf)
    {
        std::string basename = dit_path.substr(dit_path.find_last_of("/\\") + 1);
        size_t dot_pos = basename.rfind('.');
        if (dot_pos != std::string::npos) {
            std::string stem = basename.substr(0, dot_pos);
            std::string ext = basename.substr(dot_pos);
            dit2_patterns.push_back(stem + "-2" + ext);
            dit2_patterns.push_back(stem + "_2" + ext);
        }
    }

    for (const auto & pattern : dit2_patterns) {
        std::string candidate = dir + "/" + pattern;
        if (file_exists(candidate)) {
            comp.dit_2_path = candidate;
            comp.has_dit_2 = true;
            break;
        }
    }

    return comp;
}

// Krea-2 ships two checkpoints behind ONE architecture string ("krea2"): the
// distilled Turbo and the non-distilled Base. They differ only in weights and in
// how the pipeline samples them, so the file cannot be told apart by tensor
// names the way FLUX.1 and Klein are. The converter writes
// `diffusion.krea2_distilled` from transformer/config.json's `is_distilled`;
// this refines the arch-string answer with it.
//
// A MISSING key means TURBO. Every krea2 GGUF converted before the key existed
// is a Turbo file, and re-typing those as Base would silently give them 28 steps
// and CFG.
static enum llama_diffusion_type krea2_refine_type(
    struct gguf_context * gguf_ctx,
    enum llama_diffusion_type type
) {
    if (!gguf_ctx || type != LLAMA_DIFFUSION_KREA2_TURBO) {
        return type;
    }
    const int64_t k = gguf_find_key(gguf_ctx, "diffusion.krea2_distilled");
    if (k < 0) {
        return type;
    }
    return gguf_get_val_bool(gguf_ctx, k) ? LLAMA_DIFFUSION_KREA2_TURBO
                                          : LLAMA_DIFFUSION_KREA2_BASE;
}

// Get diffusion type from GGUF metadata
// The detection itself, on an ALREADY-OPEN gguf_context. Split out from
// get_diffusion_type_from_gguf so a caller that has just parsed the file --
// the server's model registry does, for every GGUF in --models-dir at startup
// -- does not pay for a second parse of every file on the box just to ask what
// architecture it is.
static enum llama_diffusion_type diffusion_type_from_gguf_ctx(struct gguf_context * gguf_ctx) {
    if (!gguf_ctx) {
        return LLAMA_DIFFUSION_UNKNOWN;
    }

    enum llama_diffusion_type type = LLAMA_DIFFUSION_UNKNOWN;

    // First check diffusion.type (Llama unified format)
    int64_t type_key = gguf_find_key(gguf_ctx, "diffusion.type");
    if (type_key < 0) {
        type_key = gguf_find_key(gguf_ctx, "diffusion.model_type");
    }
    if (type_key >= 0) {
        const char * type_str = gguf_get_val_str(gguf_ctx, type_key);
        if (strcmp(type_str, "sd15") == 0) {
            type = LLAMA_DIFFUSION_SD15;
        } else if (strcmp(type_str, "sdxl") == 0) {
            type = LLAMA_DIFFUSION_SDXL;
        } else if (strcmp(type_str, "flux") == 0) {
            type = LLAMA_DIFFUSION_FLUX;
        } else if (strcmp(type_str, "sd3_medium") == 0 || strcmp(type_str, "sd3") == 0) {
            type = LLAMA_DIFFUSION_SD3_MEDIUM;
        } else if (strcmp(type_str, "sd3_large") == 0) {
            type = LLAMA_DIFFUSION_SD3_LARGE;
        } else if (strcmp(type_str, "flux2_dev") == 0) {
            type = LLAMA_DIFFUSION_FLUX2_DEV;
        } else if (strcmp(type_str, "flux2_klein") == 0) {
            type = LLAMA_DIFFUSION_FLUX2_KLEIN;
        } else if (strcmp(type_str, "flux_kontext") == 0) {
            type = LLAMA_DIFFUSION_FLUX_KONTEXT;
        } else if (strcmp(type_str, "qwen_image") == 0) {
            type = LLAMA_DIFFUSION_QWEN_IMAGE;
        } else if (strcmp(type_str, "qwen_image_edit") == 0) {
            type = LLAMA_DIFFUSION_QWEN_IMAGE_EDIT;
        } else if (strcmp(type_str, "qwen_image_21") == 0 || strcmp(type_str, "qwen_image_2.1") == 0 || strcmp(type_str, "qwen-image-2.1") == 0) {
            type = LLAMA_DIFFUSION_QWEN_IMAGE_21;
        } else if (strcmp(type_str, "chroma") == 0) {
            type = LLAMA_DIFFUSION_CHROMA;
        } else if (strcmp(type_str, "z_image") == 0) {
            type = LLAMA_DIFFUSION_Z_IMAGE;
        } else if (strcmp(type_str, "krea2") == 0) {
            type = LLAMA_DIFFUSION_KREA2_TURBO;
        } else if (strcmp(type_str, "wan") == 0) {
            type = LLAMA_DIFFUSION_WAN;
        } else if (strcmp(type_str, "wan_moe") == 0 || strcmp(type_str, "wan-moe") == 0) {
            type = LLAMA_DIFFUSION_WAN_MOE;
        } else if (strcmp(type_str, "pixart_sigma") == 0 || strcmp(type_str, "pixart-sigma") == 0) {
            type = LLAMA_DIFFUSION_PIXART_SIGMA;
        } else if (strcmp(type_str, "hunyuan_video") == 0 || strcmp(type_str, "hunyuan-video") == 0) {
            type = LLAMA_DIFFUSION_HUNYUAN_VIDEO;
        } else if (strcmp(type_str, "hunyuan_dit") == 0 || strcmp(type_str, "hunyuan-dit") == 0) {
            type = LLAMA_DIFFUSION_HUNYUAN_DIT;
        } else if (strcmp(type_str, "ltx_video") == 0 || strcmp(type_str, "ltx-video") == 0) {
            type = LLAMA_DIFFUSION_LTX_VIDEO;
        } else if (strcmp(type_str, "lumina2") == 0) {
            type = LLAMA_DIFFUSION_LUMINA2;
        } else if (strcmp(type_str, "mochi") == 0) {
            type = LLAMA_DIFFUSION_MOCHI;
        } else if (strcmp(type_str, "sana") == 0) {
            type = LLAMA_DIFFUSION_SANA;
        } else if (strcmp(type_str, "auraflow") == 0) {
            type = LLAMA_DIFFUSION_AURAFLOW;
        } else if (strcmp(type_str, "kolors") == 0) {
            type = LLAMA_DIFFUSION_KOLORS;
        } else if (strcmp(type_str, "sd20") == 0 || strcmp(type_str, "sd2.0") == 0 || strcmp(type_str, "sd2.1") == 0) {
            type = LLAMA_DIFFUSION_SD20;
        } else if (strcmp(type_str, "sd35_medium") == 0) {
            type = LLAMA_DIFFUSION_SD35_MEDIUM;
        } else if (strcmp(type_str, "sd35_large") == 0) {
            type = LLAMA_DIFFUSION_SD35_LARGE;
        } else if (strcmp(type_str, "sd35_large_turbo") == 0) {
            type = LLAMA_DIFFUSION_SD35_LARGE_TURBO;
        } else if (strcmp(type_str, "sdxl") == 0) {
            // Pre-converted SDXL U-Net GGUFs commonly carry only
            // general.architecture=sdxl and omit diffusion.model.type.
            type = LLAMA_DIFFUSION_SDXL;
        } else if (strcmp(type_str, "sdxl_turbo") == 0) {
            type = LLAMA_DIFFUSION_SDXL_TURBO;
        } else if (strcmp(type_str, "sdxl_lightning") == 0) {
            type = LLAMA_DIFFUSION_SDXL_LIGHTNING;
        } else if (strcmp(type_str, "pixart_alpha") == 0 || strcmp(type_str, "pixart-alpha") == 0) {
            type = LLAMA_DIFFUSION_PIXART_ALPHA;
        } else if (strcmp(type_str, "playground_v25") == 0 || strcmp(type_str, "playground_v2.5") == 0) {
            type = LLAMA_DIFFUSION_PLAYGROUND_V25;
        } else if (strcmp(type_str, "opensora") == 0) {
            type = LLAMA_DIFFUSION_OPENSORA;
        } else if (strcmp(type_str, "latte") == 0) {
            type = LLAMA_DIFFUSION_LATTE;
        } else if (strcmp(type_str, "modelscope") == 0 || strcmp(type_str, "modelscope_t2v") == 0) {
            type = LLAMA_DIFFUSION_MODELSCOPE;
        } else if (strcmp(type_str, "cascade") == 0 || strcmp(type_str, "stable_cascade") == 0) {
            type = LLAMA_DIFFUSION_CASCADE;
        } else if (strcmp(type_str, "deepfloyd_if") == 0) {
            type = LLAMA_DIFFUSION_DEEPFLOYD_IF;
        } else if (strcmp(type_str, "kandinsky3") == 0) {
            type = LLAMA_DIFFUSION_KANDINSKY3;
        }
    }
    // Fall back to general.architecture
    if (type == LLAMA_DIFFUSION_UNKNOWN) {
        int64_t arch_key = gguf_find_key(gguf_ctx, "general.architecture");
        if (arch_key >= 0) {
            const char * arch = gguf_get_val_str(gguf_ctx, arch_key);
            if (arch) {
                if (strcmp(arch, "qwen_image_21") == 0 || strcmp(arch, "qwen_image_2.1") == 0 || strcmp(arch, "qwen-image-2.1") == 0) {
                    type = LLAMA_DIFFUSION_QWEN_IMAGE_21;
                } else if (strcmp(arch, "qwen_image") == 0) {
                    type = LLAMA_DIFFUSION_QWEN_IMAGE;
                } else if (strcmp(arch, "stable-diffusion") == 0) {
                    type = LLAMA_DIFFUSION_SD15;
                } else if (strcmp(arch, "flux") == 0) {
                    type = LLAMA_DIFFUSION_FLUX;
                } else if (strcmp(arch, "chroma") == 0) {
                    type = LLAMA_DIFFUSION_CHROMA;
                } else if (strcmp(arch, "z_image") == 0) {
                    type = LLAMA_DIFFUSION_Z_IMAGE;
                } else if (strcmp(arch, "krea2") == 0) {
                    type = LLAMA_DIFFUSION_KREA2_TURBO;
                } else if (strcmp(arch, "wan") == 0) {
                    type = LLAMA_DIFFUSION_WAN;
                } else if (strcmp(arch, "wan_moe") == 0 || strcmp(arch, "wan-moe") == 0) {
                    type = LLAMA_DIFFUSION_WAN_MOE;
                } else if (strcmp(arch, "pixart_sigma") == 0 || strcmp(arch, "pixart-sigma") == 0) {
                    type = LLAMA_DIFFUSION_PIXART_SIGMA;
                } else if (strcmp(arch, "hunyuan_video") == 0 || strcmp(arch, "hunyuan-video") == 0) {
                    type = LLAMA_DIFFUSION_HUNYUAN_VIDEO;
                } else if (strcmp(arch, "hunyuan_dit") == 0 || strcmp(arch, "hunyuan-dit") == 0) {
                    type = LLAMA_DIFFUSION_HUNYUAN_DIT;
                } else if (strcmp(arch, "ltx_video") == 0 || strcmp(arch, "ltx-video") == 0) {
                    type = LLAMA_DIFFUSION_LTX_VIDEO;
                } else if (strcmp(arch, "ltxv") == 0) {
                    // LTX-2.5 (AVTransformer3DModel) is served through the video path,
                    // not the image path — it has no dedicated llama_diffusion_type
                    // member. This mapping only keeps get_diffusion_type_from_gguf() and
                    // llama_is_sdcpp_gguf() from returning UNKNOWN for it.
                    type = LLAMA_DIFFUSION_LTX_VIDEO;
                } else if (strcmp(arch, "lumina2") == 0) {
                    type = LLAMA_DIFFUSION_LUMINA2;
                } else if (strcmp(arch, "mochi") == 0) {
                    type = LLAMA_DIFFUSION_MOCHI;
                } else if (strcmp(arch, "sana") == 0) {
                    type = LLAMA_DIFFUSION_SANA;
                } else if (strcmp(arch, "auraflow") == 0) {
                    type = LLAMA_DIFFUSION_AURAFLOW;
                } else if (strcmp(arch, "kolors") == 0) {
                    type = LLAMA_DIFFUSION_KOLORS;
                } else if (strcmp(arch, "sd3") == 0 || strcmp(arch, "sd3_medium") == 0) {
                    type = LLAMA_DIFFUSION_SD3_MEDIUM;
                } else if (strcmp(arch, "sd3_large") == 0) {
                    type = LLAMA_DIFFUSION_SD3_LARGE;
                } else if (strcmp(arch, "diffusion") == 0 || strcmp(arch, "diffusion-dit") == 0) {
                    // Generic diffusion architecture - need to check diffusion.type for specific model
                    // This is handled by the type_key check above
                }
            }
        }
    }

    // Fall back to tensor-name probing for sd.cpp-format GGUFs with no metadata
    if (type == LLAMA_DIFFUSION_UNKNOWN) {
        int64_t n_tensors = gguf_get_n_tensors(gguf_ctx);
        for (int64_t i = 0; i < std::min(n_tensors, (int64_t)20); i++) {
            const char * name = gguf_get_tensor_name(gguf_ctx, i);
            if (!name) continue;
            // LTX Video has both adaln_single and proj_in (check proj_in first)
            if (strstr(name, "proj_in.")) {
                type = LLAMA_DIFFUSION_LTX_VIDEO;
                break;
            }
            // PixArt-Sigma has adaln_single tensors
            if (strstr(name, "adaln_single.")) {
                type = LLAMA_DIFFUSION_PIXART_SIGMA;
                break;
            }
            // Hunyuan-DiT has default_modulation tensors (unique to this architecture)
            if (strstr(name, "default_modulation.")) {
                type = LLAMA_DIFFUSION_HUNYUAN_DIT;
                break;
            }
            // Sana has unique GLUMBConv FFN (conv_inverted = pointwise up-projection)
            if (strstr(name, ".ff.conv_inverted.") || strstr(name, ".ff.conv_up.")) {
                type = LLAMA_DIFFUSION_SANA;
                break;
            }
            // Wan has unique cross_attn blocks (other DiTs use different naming)
            if (strstr(name, "cross_attn.q.") || strstr(name, "cross_attn.k.")) {
                type = LLAMA_DIFFUSION_WAN;
                break;
            }
            // FLUX has double_blocks/single_blocks
            if (strstr(name, "double_blocks.") || strstr(name, "single_blocks.")) {
                type = LLAMA_DIFFUSION_FLUX;
                break;
            }
            // SD1.5/SDXL UNet has input_blocks/output_blocks
            if (strstr(name, "input_blocks.") || strstr(name, "output_blocks.")) {
                type = LLAMA_DIFFUSION_SD15;
                break;
            }
            // CompVis SD1.5 format: CLIP text encoder is first
            if (strstr(name, "cond_stage_model.")) {
                type = LLAMA_DIFFUSION_SD15;
                break;
            }
        }
    }

    // Community Qwen-Image-2.1 GGUFs are commonly tagged `flux`.  Its shared
    // modulation and zero-centred text norm are unique fingerprints and must
    // win before FLUX/Klein refinement routes it to the wrong loader.
    {
        bool qwen21_mod = false, qwen21_text = false;
        const int64_t n_tensors = gguf_get_n_tensors(gguf_ctx);
        for (int64_t i = 0; i < n_tensors && !(qwen21_mod && qwen21_text); ++i) {
            const char * name = gguf_get_tensor_name(gguf_ctx, i);
            qwen21_mod |= name && strcmp(name, "modulation.1.weight") == 0;
            qwen21_text |= name && strcmp(name, "txt_in.text_norm.weight") == 0;
        }
        if (qwen21_mod && qwen21_text) type = LLAMA_DIFFUSION_QWEN_IMAGE_21;
    }

    // Refine krea2 detection: Turbo (distilled) vs Base (non-distilled), from
    // the converter KV -- the architecture string cannot express the difference.
    type = krea2_refine_type(gguf_ctx, type);

    // Refine FLUX detection: distinguish Klein (FLUX.2) from FLUX.1
    // Klein has shared modulation tensors (double_stream_modulation_img.*) which FLUX.1 doesn't
    if (type == LLAMA_DIFFUSION_FLUX) {
        int64_t n_tensors = gguf_get_n_tensors(gguf_ctx);
        for (int64_t i = 0; i < n_tensors; i++) {
            const char * name = gguf_get_tensor_name(gguf_ctx, i);
            if (name && strcmp(name, "double_stream_modulation_img.lin.weight") == 0) {
                type = LLAMA_DIFFUSION_FLUX2_KLEIN;
                fprintf(stderr, "%s: refined FLUX type to FLUX2 Klein (shared modulation detected)\n", __func__);
                break;
            }
        }
    }

    return type;
}

static enum llama_diffusion_type get_diffusion_type_from_gguf(const char * path) {
    if (!path) {
        return LLAMA_DIFFUSION_UNKNOWN;
    }

    struct gguf_init_params params = {
        /*.no_alloc =*/ true,
        /*.ctx      =*/ nullptr,
    };

    struct gguf_context * gguf_ctx = gguf_init_from_file(path, params);
    if (!gguf_ctx) {
        return LLAMA_DIFFUSION_UNKNOWN;
    }

    const enum llama_diffusion_type type = diffusion_type_from_gguf_ctx(gguf_ctx);
    gguf_free(gguf_ctx);
    return type;
}

enum llama_diffusion_type llama_diffusion_detect_type(const char * path) {
    return get_diffusion_type_from_gguf(path);
}

struct llama_diffusion_params diffusion_load_default_params(const char * path) {
    // Convenience loaders have no caller overrides. Resolve the architecture
    // first: UNKNOWN inherits SD1.5's 50 steps / 7.5 CFG / 512px, and the unified
    // loader intentionally preserves generation defaults supplied by callers.
    return llama_diffusion_default_params(get_diffusion_type_from_gguf(path));
}

enum llama_diffusion_type llama_diffusion_detect_type_gguf(struct gguf_context * gguf_ctx) {
    return diffusion_type_from_gguf_ctx(gguf_ctx);
}

struct llama_diffusion_model_info llama_diffusion_get_info(const char * path) {
    struct llama_diffusion_model_info info = {};
    info.type = LLAMA_DIFFUSION_UNKNOWN;
    info.name = nullptr;
    info.type_string = nullptr;
    info.has_vae = false;
    info.has_unet = false;
    info.has_dit = false;
    info.has_text_encoder = false;
    info.has_text_encoder_2 = false;
    info.version = 0;

    if (!path) {
        return info;
    }

    // Open GGUF file with no_alloc=true to just read metadata
    struct gguf_init_params params = {
        /*.no_alloc =*/ true,
        /*.ctx      =*/ nullptr,
    };

    struct gguf_context * gguf_ctx = gguf_init_from_file(path, params);
    if (!gguf_ctx) {
        return info;
    }

    // Check for required unified diffusion metadata keys
    int64_t type_key = gguf_find_key(gguf_ctx, "diffusion.type");
    if (type_key < 0) {
        type_key = gguf_find_key(gguf_ctx, "diffusion.model_type");
    }
    if (type_key < 0) {
        type_key = gguf_find_key(gguf_ctx, "diffusion.model.type");
    }
    int64_t components_key = gguf_find_key(gguf_ctx, "diffusion.components");

    if (type_key < 0) {
        // No diffusion.type — check if this is a known diffusion architecture
        // (e.g. sd.cpp/unsloth FLUX format with general.architecture=flux)
        // and fall through to tensor-name scanning for component detection
        info.type = get_diffusion_type_from_gguf(path);
        if (info.type == LLAMA_DIFFUSION_UNKNOWN) {
            gguf_free(gguf_ctx);
            return info;
        }
    }

    // Get version (default to 1 if not present)
    int64_t version_key = gguf_find_key(gguf_ctx, "diffusion.version");
    if (version_key >= 0) {
        info.version = (int)gguf_get_val_u32(gguf_ctx, version_key);
    } else {
        info.version = 1;
    }

    // Get model type string
    // Static buffer for type string (thread-safe with static)
    static char type_str_buf[64];
    const char * type_str = (type_key >= 0) ? gguf_get_val_str(gguf_ctx, type_key) : nullptr;
    if (type_str) {
        strncpy(type_str_buf, type_str, sizeof(type_str_buf) - 1);
        type_str_buf[sizeof(type_str_buf) - 1] = '\0';
        info.type_string = type_str_buf;

        // Parse type
        if (strcmp(type_str, "sd15") == 0) {
            info.type = LLAMA_DIFFUSION_SD15;
        } else if (strcmp(type_str, "sdxl") == 0) {
            info.type = LLAMA_DIFFUSION_SDXL;
        } else if (strcmp(type_str, "flux") == 0) {
            info.type = LLAMA_DIFFUSION_FLUX;
        } else if (strcmp(type_str, "sd3") == 0 || strcmp(type_str, "sd3_medium") == 0) {
            info.type = LLAMA_DIFFUSION_SD3_MEDIUM;
        } else if (strcmp(type_str, "sd3_large") == 0) {
            info.type = LLAMA_DIFFUSION_SD3_LARGE;
        } else if (strcmp(type_str, "flux2_dev") == 0) {
            info.type = LLAMA_DIFFUSION_FLUX2_DEV;
        } else if (strcmp(type_str, "flux2_klein") == 0) {
            info.type = LLAMA_DIFFUSION_FLUX2_KLEIN;
        } else if (strcmp(type_str, "flux_kontext") == 0) {
            info.type = LLAMA_DIFFUSION_FLUX_KONTEXT;
        } else if (strcmp(type_str, "qwen_image") == 0) {
            info.type = LLAMA_DIFFUSION_QWEN_IMAGE;
        } else if (strcmp(type_str, "qwen_image_edit") == 0) {
            info.type = LLAMA_DIFFUSION_QWEN_IMAGE_EDIT;
        } else if (strcmp(type_str, "chroma") == 0) {
            info.type = LLAMA_DIFFUSION_CHROMA;
        } else if (strcmp(type_str, "z_image") == 0) {
            info.type = LLAMA_DIFFUSION_Z_IMAGE;
        } else if (strcmp(type_str, "krea2") == 0) {
            info.type = LLAMA_DIFFUSION_KREA2_TURBO;
        } else if (strcmp(type_str, "wan") == 0) {
            info.type = LLAMA_DIFFUSION_WAN;
        } else if (strcmp(type_str, "wan_moe") == 0 || strcmp(type_str, "wan-moe") == 0) {
            info.type = LLAMA_DIFFUSION_WAN_MOE;
        } else if (strcmp(type_str, "pixart_sigma") == 0 || strcmp(type_str, "pixart-sigma") == 0) {
            info.type = LLAMA_DIFFUSION_PIXART_SIGMA;
        } else if (strcmp(type_str, "hunyuan_video") == 0 || strcmp(type_str, "hunyuan-video") == 0) {
            info.type = LLAMA_DIFFUSION_HUNYUAN_VIDEO;
        } else if (strcmp(type_str, "hunyuan_dit") == 0 || strcmp(type_str, "hunyuan-dit") == 0) {
            info.type = LLAMA_DIFFUSION_HUNYUAN_DIT;
        } else if (strcmp(type_str, "ltx_video") == 0 || strcmp(type_str, "ltx-video") == 0) {
            info.type = LLAMA_DIFFUSION_LTX_VIDEO;
        } else if (strcmp(type_str, "lumina2") == 0) {
            info.type = LLAMA_DIFFUSION_LUMINA2;
        } else if (strcmp(type_str, "mochi") == 0) {
            info.type = LLAMA_DIFFUSION_MOCHI;
        } else if (strcmp(type_str, "auraflow") == 0) {
            info.type = LLAMA_DIFFUSION_AURAFLOW;
        } else if (strcmp(type_str, "kolors") == 0) {
            info.type = LLAMA_DIFFUSION_KOLORS;
        } else if (strcmp(type_str, "sd20") == 0 || strcmp(type_str, "sd2.0") == 0 || strcmp(type_str, "sd2.1") == 0) {
            info.type = LLAMA_DIFFUSION_SD20;
        } else if (strcmp(type_str, "sd35_medium") == 0) {
            info.type = LLAMA_DIFFUSION_SD35_MEDIUM;
        } else if (strcmp(type_str, "sd35_large") == 0) {
            info.type = LLAMA_DIFFUSION_SD35_LARGE;
        } else if (strcmp(type_str, "sd35_large_turbo") == 0) {
            info.type = LLAMA_DIFFUSION_SD35_LARGE_TURBO;
        } else if (strcmp(type_str, "sdxl_turbo") == 0) {
            info.type = LLAMA_DIFFUSION_SDXL_TURBO;
        } else if (strcmp(type_str, "sdxl_lightning") == 0) {
            info.type = LLAMA_DIFFUSION_SDXL_LIGHTNING;
        } else if (strcmp(type_str, "pixart_alpha") == 0 || strcmp(type_str, "pixart-alpha") == 0) {
            info.type = LLAMA_DIFFUSION_PIXART_ALPHA;
        } else if (strcmp(type_str, "playground_v25") == 0 || strcmp(type_str, "playground_v2.5") == 0) {
            info.type = LLAMA_DIFFUSION_PLAYGROUND_V25;
        } else if (strcmp(type_str, "opensora") == 0) {
            info.type = LLAMA_DIFFUSION_OPENSORA;
        } else if (strcmp(type_str, "latte") == 0) {
            info.type = LLAMA_DIFFUSION_LATTE;
        } else if (strcmp(type_str, "modelscope") == 0 || strcmp(type_str, "modelscope_t2v") == 0) {
            info.type = LLAMA_DIFFUSION_MODELSCOPE;
        } else if (strcmp(type_str, "cascade") == 0 || strcmp(type_str, "stable_cascade") == 0) {
            info.type = LLAMA_DIFFUSION_CASCADE;
        } else if (strcmp(type_str, "deepfloyd_if") == 0) {
            info.type = LLAMA_DIFFUSION_DEEPFLOYD_IF;
        } else if (strcmp(type_str, "kandinsky3") == 0) {
            info.type = LLAMA_DIFFUSION_KANDINSKY3;
        }
    }

    // Turbo vs Base behind the shared "krea2" string (see krea2_refine_type).
    info.type = krea2_refine_type(gguf_ctx, info.type);

    // Get model name if present
    static char name_buf[256];
    int64_t name_key = gguf_find_key(gguf_ctx, "diffusion.model.name");
    if (name_key < 0) {
        name_key = gguf_find_key(gguf_ctx, "general.name");
    }
    if (name_key >= 0) {
        const char * name_str = gguf_get_val_str(gguf_ctx, name_key);
        if (name_str) {
            strncpy(name_buf, name_str, sizeof(name_buf) - 1);
            name_buf[sizeof(name_buf) - 1] = '\0';
            info.name = name_buf;
        }
    }

    // Check for components via the components array
    if (components_key >= 0) {
        size_t n_components = gguf_get_arr_n(gguf_ctx, components_key);
        for (size_t i = 0; i < n_components; i++) {
            const char * comp = gguf_get_arr_str(gguf_ctx, components_key, i);
            if (!comp) continue;

            if (strcmp(comp, "vae") == 0) {
                info.has_vae = true;
            } else if (strcmp(comp, "unet") == 0) {
                info.has_unet = true;
            } else if (strcmp(comp, "dit") == 0) {
                info.has_dit = true;
            } else if (strcmp(comp, "text_encoder") == 0) {
                info.has_text_encoder = true;
            } else if (strcmp(comp, "text_encoder_2") == 0) {
                info.has_text_encoder_2 = true;
            }
        }
    } else {
        // Check for individual boolean flags (alternative format)
        int64_t has_vae_key = gguf_find_key(gguf_ctx, "diffusion.has_vae");
        int64_t has_unet_key = gguf_find_key(gguf_ctx, "diffusion.has_unet");
        int64_t has_dit_key = gguf_find_key(gguf_ctx, "diffusion.has_dit");
        int64_t has_te_key = gguf_find_key(gguf_ctx, "diffusion.has_text_encoder");
        int64_t has_te2_key = gguf_find_key(gguf_ctx, "diffusion.has_text_encoder_2");

        if (has_vae_key >= 0) {
            info.has_vae = gguf_get_val_bool(gguf_ctx, has_vae_key);
        }
        if (has_unet_key >= 0) {
            info.has_unet = gguf_get_val_bool(gguf_ctx, has_unet_key);
        }
        if (has_dit_key >= 0) {
            info.has_dit = gguf_get_val_bool(gguf_ctx, has_dit_key);
        }
        if (has_te_key >= 0) {
            info.has_text_encoder = gguf_get_val_bool(gguf_ctx, has_te_key);
        }
        if (has_te2_key >= 0) {
            info.has_text_encoder_2 = gguf_get_val_bool(gguf_ctx, has_te2_key);
        }
    }

    // If no components were detected via metadata, scan tensor names as fallback
    if (!info.has_vae && !info.has_unet && !info.has_dit && !info.has_text_encoder) {
        int64_t n_tensors = gguf_get_n_tensors(gguf_ctx);
        for (int64_t i = 0; i < n_tensors && i < 1000; i++) {  // Limit scan for performance
            const char * tensor_name = gguf_get_tensor_name(gguf_ctx, i);
            if (!tensor_name) continue;

            if (strncmp(tensor_name, "diffusion.vae.", 14) == 0) {
                info.has_vae = true;
            } else if (strncmp(tensor_name, "diffusion.unet.", 15) == 0) {
                info.has_unet = true;
            } else if (strncmp(tensor_name, "diffusion.dit.", 14) == 0) {
                info.has_dit = true;
            } else if (strncmp(tensor_name, "distilled_guidance_layer.", 25) == 0) {
                info.has_dit = true;  // Chroma distilled guidance
            } else if (strncmp(tensor_name, "x_embedder", 10) == 0 ||
                       strncmp(tensor_name, "noise_refiner.", 14) == 0) {
                info.has_dit = true;  // Z-Image
            } else if (strncmp(tensor_name, "double_blocks.", 14) == 0 ||
                       strncmp(tensor_name, "single_blocks.", 14) == 0) {
                info.has_dit = true;  // FLUX (bare tensor names from sd.cpp/unsloth format)
            } else if (strncmp(tensor_name, "joint_blocks.", 13) == 0) {
                info.has_dit = true;  // SD3/SD3.5 (bare tensor names from sd.cpp format)
            } else if (strncmp(tensor_name, "model.diffusion_model.", 22) == 0 ||
                       strncmp(tensor_name, "input_blocks.", 13) == 0 ||
                       strncmp(tensor_name, "output_blocks.", 14) == 0) {
                info.has_unet = true;  // UNet (sd.cpp format)
                info.has_dit = true;   // Could also be DiT in sd.cpp format
            } else if (strncmp(tensor_name, "first_stage_model.", 18) == 0) {
                info.has_vae = true;   // VAE (sd.cpp format)
            } else if (strncmp(tensor_name, "cond_stage_model.", 17) == 0 ||
                       strncmp(tensor_name, "conditioner.", 12) == 0) {
                info.has_text_encoder = true;  // Text encoder (sd.cpp format)
            } else if (strncmp(tensor_name, "diffusion.text_encoder.", 23) == 0) {
                info.has_text_encoder = true;
            } else if (strncmp(tensor_name, "diffusion.text_encoder_2.", 25) == 0) {
                info.has_text_encoder_2 = true;
            }
        }
    }

    gguf_free(gguf_ctx);
    return info;
}

struct llama_diffusion_ctx * llama_diffusion_load_unified(
    const char * path,
    struct llama_diffusion_params params
) {
    if (!path) {
        fprintf(stderr, "%s: path is NULL\n", __func__);
        return nullptr;
    }

    // Read metadata to determine model type
    struct gguf_init_params gparams = {
        /*.no_alloc =*/ true,
        /*.ctx      =*/ nullptr,
    };

    struct gguf_context * meta = gguf_init_from_file(path, gparams);
    if (!meta) {
        fprintf(stderr, "%s: failed to read unified GGUF metadata from %s\n", __func__, path);
        return nullptr;
    }

    // Get model type from diffusion.type or diffusion.model_type metadata
    int64_t type_key = gguf_find_key(meta, "diffusion.type");
    if (type_key < 0) {
        type_key = gguf_find_key(meta, "diffusion.model_type");
    }
    if (type_key >= 0) {
        const char * type_str = gguf_get_val_str(meta, type_key);
        if (strcmp(type_str, "sd15") == 0) {
            params.type = LLAMA_DIFFUSION_SD15;
        } else if (strcmp(type_str, "sdxl") == 0) {
            params.type = LLAMA_DIFFUSION_SDXL;
        } else if (strcmp(type_str, "flux") == 0) {
            params.type = LLAMA_DIFFUSION_FLUX;
        } else if (strcmp(type_str, "sd3_medium") == 0 || strcmp(type_str, "sd3") == 0) {
            params.type = LLAMA_DIFFUSION_SD3_MEDIUM;
        } else if (strcmp(type_str, "sd3_large") == 0) {
            params.type = LLAMA_DIFFUSION_SD3_LARGE;
        } else if (strcmp(type_str, "flux2_dev") == 0) {
            params.type = LLAMA_DIFFUSION_FLUX2_DEV;
        } else if (strcmp(type_str, "flux2_klein") == 0) {
            params.type = LLAMA_DIFFUSION_FLUX2_KLEIN;
        } else if (strcmp(type_str, "flux_kontext") == 0) {
            params.type = LLAMA_DIFFUSION_FLUX_KONTEXT;
        } else if (strcmp(type_str, "qwen_image") == 0) {
            params.type = LLAMA_DIFFUSION_QWEN_IMAGE;
        } else if (strcmp(type_str, "qwen_image_edit") == 0) {
            params.type = LLAMA_DIFFUSION_QWEN_IMAGE_EDIT;
        } else if (strcmp(type_str, "qwen_image_21") == 0 || strcmp(type_str, "qwen_image_2.1") == 0 || strcmp(type_str, "qwen-image-2.1") == 0) {
            params.type = LLAMA_DIFFUSION_QWEN_IMAGE_21;
        } else if (strcmp(type_str, "wan") == 0) {
            params.type = LLAMA_DIFFUSION_WAN;
        } else if (strcmp(type_str, "wan_moe") == 0 || strcmp(type_str, "wan-moe") == 0) {
            params.type = LLAMA_DIFFUSION_WAN_MOE;
        } else if (strcmp(type_str, "pixart_sigma") == 0 || strcmp(type_str, "pixart-sigma") == 0) {
            params.type = LLAMA_DIFFUSION_PIXART_SIGMA;
        } else if (strcmp(type_str, "hunyuan_video") == 0 || strcmp(type_str, "hunyuan-video") == 0) {
            params.type = LLAMA_DIFFUSION_HUNYUAN_VIDEO;
        } else if (strcmp(type_str, "hunyuan_dit") == 0 || strcmp(type_str, "hunyuan-dit") == 0) {
            params.type = LLAMA_DIFFUSION_HUNYUAN_DIT;
        } else if (strcmp(type_str, "ltx_video") == 0 || strcmp(type_str, "ltx-video") == 0) {
            params.type = LLAMA_DIFFUSION_LTX_VIDEO;
        } else if (strcmp(type_str, "lumina2") == 0) {
            params.type = LLAMA_DIFFUSION_LUMINA2;
        } else if (strcmp(type_str, "mochi") == 0) {
            params.type = LLAMA_DIFFUSION_MOCHI;
        } else if (strcmp(type_str, "chroma") == 0) {
            params.type = LLAMA_DIFFUSION_CHROMA;
        } else if (strcmp(type_str, "z_image") == 0) {
            params.type = LLAMA_DIFFUSION_Z_IMAGE;
        } else if (strcmp(type_str, "krea2") == 0) {
            params.type = LLAMA_DIFFUSION_KREA2_TURBO;
        } else if (strcmp(type_str, "sana") == 0) {
            params.type = LLAMA_DIFFUSION_SANA;
        } else if (strcmp(type_str, "auraflow") == 0) {
            params.type = LLAMA_DIFFUSION_AURAFLOW;
        } else if (strcmp(type_str, "kolors") == 0) {
            params.type = LLAMA_DIFFUSION_KOLORS;
        } else if (strcmp(type_str, "sd20") == 0 || strcmp(type_str, "sd2.0") == 0 || strcmp(type_str, "sd2.1") == 0) {
            params.type = LLAMA_DIFFUSION_SD20;
        } else if (strcmp(type_str, "sd35_medium") == 0) {
            params.type = LLAMA_DIFFUSION_SD35_MEDIUM;
        } else if (strcmp(type_str, "sd35_large") == 0) {
            params.type = LLAMA_DIFFUSION_SD35_LARGE;
        } else if (strcmp(type_str, "sd35_large_turbo") == 0) {
            params.type = LLAMA_DIFFUSION_SD35_LARGE_TURBO;
        } else if (strcmp(type_str, "sdxl_turbo") == 0) {
            params.type = LLAMA_DIFFUSION_SDXL_TURBO;
        } else if (strcmp(type_str, "sdxl_lightning") == 0) {
            params.type = LLAMA_DIFFUSION_SDXL_LIGHTNING;
        } else if (strcmp(type_str, "pixart_alpha") == 0 || strcmp(type_str, "pixart-alpha") == 0) {
            params.type = LLAMA_DIFFUSION_PIXART_ALPHA;
        } else if (strcmp(type_str, "playground_v25") == 0 || strcmp(type_str, "playground_v2.5") == 0) {
            params.type = LLAMA_DIFFUSION_PLAYGROUND_V25;
        } else if (strcmp(type_str, "opensora") == 0) {
            params.type = LLAMA_DIFFUSION_OPENSORA;
        } else if (strcmp(type_str, "latte") == 0) {
            params.type = LLAMA_DIFFUSION_LATTE;
        } else if (strcmp(type_str, "modelscope") == 0 || strcmp(type_str, "modelscope_t2v") == 0) {
            params.type = LLAMA_DIFFUSION_MODELSCOPE;
        } else if (strcmp(type_str, "cascade") == 0 || strcmp(type_str, "stable_cascade") == 0) {
            params.type = LLAMA_DIFFUSION_CASCADE;
        } else if (strcmp(type_str, "deepfloyd_if") == 0) {
            params.type = LLAMA_DIFFUSION_DEEPFLOYD_IF;
        } else if (strcmp(type_str, "kandinsky3") == 0) {
            params.type = LLAMA_DIFFUSION_KANDINSKY3;
        } else {
            fprintf(stderr, "%s: unknown diffusion type: %s\n", __func__, type_str);
            gguf_free(meta);
            return nullptr;
        }
    }

    // Turbo vs Base behind the shared "krea2" string (see krea2_refine_type).
    params.type = krea2_refine_type(meta, params.type);

    gguf_free(meta);

    // Fall back to architecture-based detection if diffusion.type not found
    if (type_key < 0) {
        // Check if this is an sd.cpp format GGUF that needs auto-conversion
        if (llama_is_sdcpp_gguf(path)) {
            fprintf(stderr, "%s: detected sd.cpp format GGUF, attempting auto-conversion...\n", __func__);
            std::string converted = llama_convert_sdcpp_gguf(std::string(path));
            if (!converted.empty()) {
                return llama_diffusion_load_unified(converted.c_str(), params);
            }
            // Conversion failed (e.g. FLUX models with bare tensor names that the
            // DiT loader can handle directly) — fall through to architecture-based path
            fprintf(stderr, "%s: sd.cpp conversion not available, trying direct load\n", __func__);
        }

        params.type = get_diffusion_type_from_gguf(path);
        if (params.type == LLAMA_DIFFUSION_UNKNOWN) {
            fprintf(stderr, "%s: could not determine model type from %s\n", __func__, path);
            return nullptr;
        }
        fprintf(stderr, "%s: detected model type '%s' from architecture metadata\n",
                __func__, llama_diffusion_type_name(params.type));
    }

    // Apply model-specific defaults for critical parameters (scheduler, prediction type)
    // The caller may have initialized params with generic defaults (e.g. SD1.5 EULER),
    // so we need to update them based on the detected model type.
    {
        struct llama_diffusion_params model_defaults = llama_diffusion_default_params(params.type);
        params.scheduler_type  = model_defaults.scheduler_type;
        params.prediction_type = model_defaults.prediction_type;
    }

    // Apply user prediction type override if specified (--prediction CLI flag)
    if (params.prediction_type_override >= 0) {
        params.prediction_type = (enum llama_prediction_type) params.prediction_type_override;
        fprintf(stderr, "%s: prediction type overridden to %d\n", __func__, params.prediction_type_override);
    }

    // For Qwen-Image models, use the auto-discovery loading path
    // which finds companion components (VAE, text encoder, mmproj)
    if (params.type == LLAMA_DIFFUSION_QWEN_IMAGE ||
        params.type == LLAMA_DIFFUSION_QWEN_IMAGE_EDIT ||
        params.type == LLAMA_DIFFUSION_QWEN_IMAGE_21) {
        std::string path_str(path);
        fprintf(stderr, "%s: detected Qwen-Image model from '%s'\n", __func__, path);

        qwen_image_components comp = discover_qwen_image_components(path_str);
        print_qwen_image_component_status(comp);

        params.unified_model_path = strdup(path);

        struct llama_diffusion_ctx * ctx = new llama_diffusion_ctx();
        ctx->params = params;
        ctx->vae = nullptr;
        ctx->text_encoder = nullptr;
        ctx->text_encoder_2 = nullptr;
        ctx->text_encoder_3 = nullptr;
        ctx->unet = nullptr;
        ctx->dit = nullptr;
        ctx->dit_2 = nullptr;
        ctx->moe_boundary_timestep = 0;
        ctx->scheduler = nullptr;
        ctx->vlm_model = nullptr;
        ctx->vlm_ctx = nullptr;
        ctx->mmproj = nullptr;
        ctx->tokenizer = nullptr;
        ctx->rng_seeded = false;
        ctx->is_ready = false;
        ctx->has_cached_uncond = false;
        ctx->uncond_cache_step = -1;
        ctx->progress_callback = params.progress_callback;
        ctx->progress_callback_user_data = params.progress_callback_user_data;
        ctx->memory_params = params.memory;

        // Load DiT
        if (comp.has_dit) {
            fprintf(stderr, "%s: loading Qwen-Image DiT from '%s'\n", __func__, comp.dit_path.c_str());
            enum llama_dit_type dit_type = params.type == LLAMA_DIFFUSION_QWEN_IMAGE_21
                ? LLAMA_DIT_QWEN_IMAGE_21 : (params.type == LLAMA_DIFFUSION_QWEN_IMAGE
                    ? LLAMA_DIT_QWEN_IMAGE : LLAMA_DIT_QWEN_IMAGE_EDIT);
            ctx->dit = llama_dit_load_with_params(comp.dit_path.c_str(),
                llama_dit_default_params(dit_type));
            if (ctx->dit) {
                fprintf(stderr, "%s: DiT loaded successfully (%lu parameters)\n",
                        __func__, (unsigned long)llama_dit_n_params(ctx->dit));
            } else {
                fprintf(stderr, "%s: warning: failed to load DiT\n", __func__);
            }
        }

        // Load VAE
        if (comp.has_vae) {
            fprintf(stderr, "%s: VAE found at '%s'\n", __func__, comp.vae_path.c_str());
            if (comp.vae_path.find(".safetensors") != std::string::npos) {
                fprintf(stderr, "%s: note: VAE is in safetensors format - conversion to GGUF required\n", __func__);
            } else {
                ctx->vae = llama_vae_load_with_params(comp.vae_path.c_str(),
                    llama_vae_default_params(params.type == LLAMA_DIFFUSION_QWEN_IMAGE_21
                        ? LLAMA_VAE_TYPE_QWEN_IMAGE_21 : LLAMA_VAE_TYPE_QWEN_IMAGE));
                if (ctx->vae) {
                    fprintf(stderr, "%s: VAE loaded successfully (Qwen-Image 3D)\n", __func__);
                }
            }
        }

        // Load text encoder (Qwen2.5-VL as VLM)
        if (comp.has_text_encoder) {
            fprintf(stderr, "%s: text encoder found at '%s'\n", __func__, comp.text_encoder_path.c_str());
            if (comp.text_encoder_path.find(".gguf") != std::string::npos) {
                fprintf(stderr, "%s: loading %s text encoder...\n", __func__,
                    params.type == LLAMA_DIFFUSION_QWEN_IMAGE_21 ? "Qwen3-VL-8B" : "Qwen2.5-VL");
                struct llama_model_params model_params = llama_model_default_params();
                model_params.n_gpu_layers = 99;  // GPU-accelerated text encoding
                ctx->vlm_model = llama_model_load_from_file(comp.text_encoder_path.c_str(), model_params);
                if (ctx->vlm_model) {
                    struct llama_context_params ctx_params = llama_context_default_params();
                    // A 512x512 reference expands to roughly 2.7k vision
                    // tokens through the Qwen2.5-VL merger; a larger one can
                    // reach ~7k. The old 512-token cap aborted in
                    // llama_context_decode(), crashing the whole server.
                    // 8192 covers every supported image_max_pixels input.
                    ctx_params.n_ctx = 8192;
                    ctx_params.n_batch = 8192;
                    ctx_params.n_ubatch = 8192;
                    ctx_params.embeddings = true;
                    ctx_params.pooling_type = LLAMA_POOLING_TYPE_NONE;
                    ctx->vlm_ctx = llama_init_from_model(ctx->vlm_model, ctx_params);
                    if (ctx->vlm_ctx) {
                        fprintf(stderr, "%s: Qwen2.5-VL text encoder loaded successfully\n", __func__);
                    } else {
                        fprintf(stderr, "%s: warning: failed to create VLM context\n", __func__);
                        llama_model_free(ctx->vlm_model);
                        ctx->vlm_model = nullptr;
                    }
                } else {
                    fprintf(stderr, "%s: warning: failed to load Qwen2.5-VL model\n", __func__);
                }
            }
        }

        // Load mmproj (vision tower)
        if (comp.has_mmproj && ctx->vlm_model) {
            fprintf(stderr, "%s: loading vision tower (mmproj) from '%s'\n", __func__, comp.mmproj_path.c_str());
            struct mtmd_context_params mmproj_params = mtmd_context_params_default();
            // Qwen 2.1 puts the DiT, VAE and vision tower on the same CUDA
            // device: a 1024^2 reference is ~1024 vision slots and the host
            // round-trip dominates the pre-sampling time. Other architectures
            // keep the tower on the host to leave VRAM for their DiT.
            mmproj_params.use_gpu = (params.type == LLAMA_DIFFUSION_QWEN_IMAGE_21);
            mmproj_params.n_threads = params.n_threads;
            mmproj_params.warmup = false;
            ctx->mmproj = mtmd_init_from_file(comp.mmproj_path.c_str(), ctx->vlm_model, mmproj_params);
            if (ctx->mmproj) {
                fprintf(stderr, "%s: vision tower loaded successfully\n", __func__);
            } else {
                fprintf(stderr, "%s: warning: failed to load vision tower\n", __func__);
            }
        }

        // Create scheduler with user-specified params
        struct llama_scheduler_params sched_params = llama_scheduler_default_params();
        sched_params.scheduler_type = params.scheduler_type;
        sched_params.prediction_type = params.prediction_type;
        sched_params.sigma_schedule = params.sigma_schedule;
        sched_params.shift = 1.0f;
        ctx->scheduler = llama_scheduler_create(sched_params);

        bool has_text_enc = (ctx->vlm_model != nullptr && ctx->vlm_ctx != nullptr) || (ctx->text_encoder != nullptr);
        ctx->is_ready = (ctx->dit != nullptr && ctx->vae != nullptr && ctx->scheduler != nullptr && has_text_enc);

        if (!ctx->is_ready) {
            fprintf(stderr, "\n%s: WARNING: Some components missing or failed to load\n\n", __func__);
        } else {
            fprintf(stderr, "\n%s: Qwen-Image pipeline ready for inference\n\n", __func__);
        }

        return ctx;
    }

    // For Wan models, auto-discover companion VAE and T5 text encoder
    if (params.type == LLAMA_DIFFUSION_WAN || params.type == LLAMA_DIFFUSION_WAN_MOE) {
        std::string path_str(path);
        bool is_moe = (params.type == LLAMA_DIFFUSION_WAN_MOE);
        fprintf(stderr, "%s: detected %s model from '%s'\n", __func__, is_moe ? "Wan-MoE" : "Wan", path);

        wan_components comp = discover_wan_components(path_str);

        // Auto-detect MoE if second expert found but type was WAN
        if (comp.has_dit_2 && !is_moe) {
            fprintf(stderr, "%s: auto-detected Wan 2.2 MoE (second expert found)\n", __func__);
            params.type = LLAMA_DIFFUSION_WAN_MOE;
            is_moe = true;
            // Re-apply model defaults for MoE type
            struct llama_diffusion_params model_defaults = llama_diffusion_default_params(params.type);
            params.scheduler_type = model_defaults.scheduler_type;
            params.prediction_type = model_defaults.prediction_type;
        }

        fprintf(stderr, "\n=== %s Component Status ===\n", is_moe ? "Wan-MoE" : "Wan");
        fprintf(stderr, "DiT (expert 1):    %s\n", comp.has_dit ? comp.dit_path.c_str() : "NOT FOUND");
        if (is_moe) {
            fprintf(stderr, "DiT (expert 2):    %s\n", comp.has_dit_2 ? comp.dit_2_path.c_str() : "NOT FOUND");
        }
        fprintf(stderr, "VAE:               %s\n", comp.has_vae ? comp.vae_path.c_str() : "NOT FOUND");
        fprintf(stderr, "T5 Text Encoder:   %s\n", comp.has_t5 ? comp.t5_path.c_str() : "NOT FOUND");
        fprintf(stderr, "\n");

        if (!comp.has_t5) {
            fprintf(stderr, "%s: WARNING: UMT5-XXL text encoder not found in %s\n", __func__, get_directory(path_str).c_str());
            fprintf(stderr, "  Download: huggingface-cli download city96/umt5-xxl-encoder-gguf umt5-xxl-encoder-Q8_0.gguf --local-dir %s\n",
                    get_directory(path_str).c_str());
        }
        if (!comp.has_vae) {
            fprintf(stderr, "%s: WARNING: Wan VAE not found in %s\n", __func__, get_directory(path_str).c_str());
        }

        params.unified_model_path = strdup(path);

        struct llama_diffusion_ctx * ctx = new llama_diffusion_ctx();
        ctx->params = params;
        ctx->vae = nullptr;
        ctx->text_encoder = nullptr;
        ctx->text_encoder_2 = nullptr;
        ctx->text_encoder_3 = nullptr;
        ctx->unet = nullptr;
        ctx->dit = nullptr;
        ctx->dit_2 = nullptr;
        ctx->moe_boundary_timestep = 0;
        ctx->scheduler = nullptr;
        ctx->vlm_model = nullptr;
        ctx->vlm_ctx = nullptr;
        ctx->mmproj = nullptr;
        ctx->tokenizer = nullptr;
        ctx->rng_seeded = false;
        ctx->is_ready = false;
        ctx->has_cached_uncond = false;
        ctx->uncond_cache_step = -1;
        ctx->progress_callback = params.progress_callback;
        ctx->progress_callback_user_data = params.progress_callback_user_data;
        ctx->memory_params = params.memory;

        // Load DiT (expert 1)
        if (comp.has_dit) {
            fprintf(stderr, "%s: loading Wan DiT%s from '%s'\n", __func__,
                is_moe ? " (expert 1 - high noise)" : "", comp.dit_path.c_str());
            ctx->dit = llama_dit_load_with_params(comp.dit_path.c_str(),
                llama_dit_default_params(LLAMA_DIT_WAN));
            if (ctx->dit) {
                fprintf(stderr, "%s: DiT%s loaded successfully\n", __func__,
                    is_moe ? " expert 1" : "");
            } else {
                fprintf(stderr, "%s: warning: failed to load DiT\n", __func__);
            }
        }

        // Load DiT expert 2 (Wan 2.2 MoE only)
        if (is_moe && comp.has_dit_2) {
            fprintf(stderr, "%s: loading Wan DiT (expert 2 - low noise) from '%s'\n", __func__,
                comp.dit_2_path.c_str());
            ctx->dit_2 = llama_dit_load_with_params(comp.dit_2_path.c_str(),
                llama_dit_default_params(LLAMA_DIT_WAN));
            if (ctx->dit_2) {
                fprintf(stderr, "%s: DiT expert 2 loaded successfully\n", __func__);
            } else {
                fprintf(stderr, "%s: warning: failed to load DiT expert 2\n", __func__);
            }
            ctx->moe_boundary_timestep = 875;  // boundary_ratio=0.875 * 1000
        }

        // Load VAE (Wan uses 3D causal VAE, same as Qwen-Image)
        if (comp.has_vae) {
            ctx->vae = llama_vae_load_with_params(comp.vae_path.c_str(),
                llama_vae_default_params(LLAMA_VAE_TYPE_QWEN_IMAGE));
            if (ctx->vae) {
                fprintf(stderr, "%s: VAE loaded successfully (Wan 3D causal)\n", __func__);
            }
        }

        // Load T5 text encoder (UMT5-XXL)
        if (comp.has_t5) {
            ctx->text_encoder = llama_text_encoder_load_with_params(comp.t5_path.c_str(),
                llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_T5_XXL));
            if (ctx->text_encoder) {
                fprintf(stderr, "%s: T5 text encoder loaded successfully\n", __func__);
            }
        }

        // Create scheduler (flow matching)
        struct llama_scheduler_params sched_params = llama_scheduler_default_params();
        sched_params.scheduler_type = params.scheduler_type;
        sched_params.prediction_type = params.prediction_type;
        sched_params.sigma_schedule = params.sigma_schedule;
        ctx->scheduler = llama_scheduler_create(sched_params);

        ctx->is_ready = (ctx->dit != nullptr && ctx->vae != nullptr &&
                         ctx->text_encoder != nullptr && ctx->scheduler != nullptr);
        // MoE requires both experts
        if (is_moe && ctx->dit_2 == nullptr) {
            ctx->is_ready = false;
        }

        if (!ctx->is_ready) {
            fprintf(stderr, "\n%s: WARNING: Some %s components missing or failed to load\n\n",
                __func__, is_moe ? "Wan-MoE" : "Wan");
        } else {
            fprintf(stderr, "\n%s: %s pipeline ready for inference\n\n",
                __func__, is_moe ? "Wan-MoE" : "Wan");
        }

        // Apply LoRA if path provided (merge-on-load)
        if (params.lora_path) {
            struct llama_lora_ctx * lora = llama_lora_load(params.lora_path);
            if (lora) {
                int n_dit = ctx->dit ? llama_dit_get_num_tensors(ctx->dit) : 0;
                int n_te  = ctx->text_encoder ? llama_text_encoder_get_num_tensors(ctx->text_encoder) : 0;
                int n_total = n_dit + n_te;

                if (n_total > 0) {
                    std::vector<const char *> names(n_total);
                    std::vector<struct ggml_tensor *> tensors(n_total);

                    int offset = 0;
                    if (n_dit > 0) {
                        llama_dit_get_all_tensors(ctx->dit, names.data() + offset, tensors.data() + offset);
                        offset += n_dit;
                    }
                    if (n_te > 0) {
                        llama_text_encoder_get_all_tensors(ctx->text_encoder, names.data() + offset, tensors.data() + offset);
                    }

                    int applied = llama_lora_apply(lora, names.data(), tensors.data(), n_total, params.lora_scale);
                    fprintf(stderr, "%s: LoRA applied %d weight pairs to Wan model\n", __func__, applied);
                }

                llama_lora_free(lora);
            } else {
                fprintf(stderr, "%s: warning: failed to load LoRA from '%s'\n", __func__, params.lora_path);
            }
        }

        return ctx;
    }

    // For PixArt-Sigma models, load DiT + SD1.5 VAE + T5-XXL text encoder
    if (params.type == LLAMA_DIFFUSION_PIXART_SIGMA) {
        std::string path_str(path);
        fprintf(stderr, "%s: detected PixArt-Sigma model from '%s'\n", __func__, path);

        params.unified_model_path = strdup(path);

        struct llama_diffusion_ctx * ctx = new llama_diffusion_ctx();
        ctx->params = params;
        ctx->vae = nullptr;
        ctx->text_encoder = nullptr;
        ctx->text_encoder_2 = nullptr;
        ctx->text_encoder_3 = nullptr;
        ctx->unet = nullptr;
        ctx->dit = nullptr;
        ctx->dit_2 = nullptr;
        ctx->moe_boundary_timestep = 0;
        ctx->scheduler = nullptr;
        ctx->vlm_model = nullptr;
        ctx->vlm_ctx = nullptr;
        ctx->mmproj = nullptr;
        ctx->tokenizer = nullptr;
        ctx->rng_seeded = false;
        ctx->is_ready = false;
        ctx->has_cached_uncond = false;
        ctx->uncond_cache_step = -1;
        ctx->dpm_has_prev = false;
        ctx->dpm_prev_lambda = 0.0f;
        ctx->progress_callback = params.progress_callback;
        ctx->progress_callback_user_data = params.progress_callback_user_data;
        ctx->memory_params = params.memory;

        // Load DiT (auto-detects PixArt-Sigma from tensors/metadata)
        fprintf(stderr, "%s: loading PixArt-Sigma DiT from '%s'\n", __func__, path);
        ctx->dit = llama_dit_load_with_params(path,
            llama_dit_default_params(LLAMA_DIT_PIXART_SIGMA));
        if (ctx->dit) {
            fprintf(stderr, "%s: DiT loaded successfully\n", __func__);
        } else {
            fprintf(stderr, "%s: warning: failed to load DiT\n", __func__);
        }

        // Look for VAE and T5 in the same directory as the DiT
        std::string dir = get_directory(path_str);

        // Load VAE (PixArt-Sigma uses SDXL VAE, scaling factor 0.13025)
        std::vector<std::string> vae_candidates = {
            dir + "/vae.gguf",
            dir + "/sdxl-vae.gguf",
            dir + "/sd_vae.gguf",
            dir + "/sd15-vae.gguf",
        };
        for (const auto & vae_path : vae_candidates) {
            FILE * f = fopen(vae_path.c_str(), "rb");
            if (f) {
                fclose(f);
                ctx->vae = llama_vae_load_with_params(vae_path.c_str(),
                    llama_vae_default_params(LLAMA_VAE_TYPE_SDXL));
                if (ctx->vae) {
                    fprintf(stderr, "%s: VAE loaded from '%s' (SDXL scaling)\n", __func__, vae_path.c_str());
                    break;
                }
            }
        }
        if (!ctx->vae) {
            fprintf(stderr, "%s: WARNING: SD VAE not found in %s\n", __func__, dir.c_str());
        }

        // Load T5 text encoder (T5-XXL or UMT5-XXL)
        std::vector<std::string> t5_candidates = {
            dir + "/t5-xxl-encoder-Q8_0.gguf",
            dir + "/t5xxl.gguf",
            dir + "/umt5-xxl-encoder-Q8_0.gguf",
            dir + "/t5-xxl.gguf",
        };
        for (const auto & t5_path : t5_candidates) {
            FILE * f = fopen(t5_path.c_str(), "rb");
            if (f) {
                fclose(f);
                ctx->text_encoder = llama_text_encoder_load_with_params(t5_path.c_str(),
                    llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_T5_XXL));
                if (ctx->text_encoder) {
                    fprintf(stderr, "%s: T5 text encoder loaded from '%s'\n", __func__, t5_path.c_str());
                    break;
                }
            }
        }
        if (!ctx->text_encoder) {
            fprintf(stderr, "%s: WARNING: T5-XXL text encoder not found in %s\n", __func__, dir.c_str());
        }

        // Create scheduler (DPM-Solver++ with epsilon prediction, linear beta schedule)
        struct llama_scheduler_params sched_params = llama_scheduler_default_params();
        sched_params.scheduler_type = params.scheduler_type;
        sched_params.prediction_type = params.prediction_type;
        sched_params.sigma_schedule = params.sigma_schedule;
        // PixArt-Sigma uses linear beta schedule (NOT scaled_linear like SD1.5)
        sched_params.beta_schedule = LLAMA_BETA_SCHEDULE_LINEAR;
        sched_params.beta_start = 0.0001f;
        sched_params.beta_end = 0.02f;
        ctx->scheduler = llama_scheduler_create(sched_params);

        ctx->is_ready = (ctx->dit != nullptr && ctx->vae != nullptr &&
                         ctx->text_encoder != nullptr && ctx->scheduler != nullptr);

        if (!ctx->is_ready) {
            fprintf(stderr, "\n%s: WARNING: Some PixArt-Sigma components missing or failed to load\n\n", __func__);
        } else {
            fprintf(stderr, "\n%s: PixArt-Sigma pipeline ready for inference\n\n", __func__);
        }

        return ctx;
    }

    // For Hunyuan-DiT models, load DiT + SDXL VAE + T5 text encoder
    if (params.type == LLAMA_DIFFUSION_HUNYUAN_DIT) {
        std::string path_str(path);
        fprintf(stderr, "%s: detected Hunyuan-DiT model from '%s'\n", __func__, path);

        params.unified_model_path = strdup(path);

        struct llama_diffusion_ctx * ctx = new llama_diffusion_ctx();
        ctx->params = params;
        ctx->vae = nullptr;
        ctx->text_encoder = nullptr;
        ctx->text_encoder_2 = nullptr;
        ctx->text_encoder_3 = nullptr;
        ctx->unet = nullptr;
        ctx->dit = nullptr;
        ctx->dit_2 = nullptr;
        ctx->moe_boundary_timestep = 0;
        ctx->scheduler = nullptr;
        ctx->vlm_model = nullptr;
        ctx->vlm_ctx = nullptr;
        ctx->mmproj = nullptr;
        ctx->tokenizer = nullptr;
        ctx->rng_seeded = false;
        ctx->is_ready = false;
        ctx->has_cached_uncond = false;
        ctx->uncond_cache_step = -1;
        ctx->progress_callback = params.progress_callback;
        ctx->progress_callback_user_data = params.progress_callback_user_data;
        ctx->memory_params = params.memory;

        // Load DiT
        fprintf(stderr, "%s: loading Hunyuan-DiT from '%s'\n", __func__, path);
        ctx->dit = llama_dit_load_with_params(path,
            llama_dit_default_params(LLAMA_DIT_HUNYUAN_DIT));
        if (ctx->dit) {
            fprintf(stderr, "%s: DiT loaded successfully\n", __func__);
        } else {
            fprintf(stderr, "%s: warning: failed to load DiT\n", __func__);
        }

        // Look for VAE and T5 in the same directory
        std::string dir = get_directory(path_str);

        // Load VAE (Hunyuan-DiT uses SDXL VAE — 4 channels, scaling_factor=0.13025)
        std::vector<std::string> vae_candidates = {
            dir + "/vae.gguf",
            dir + "/sdxl-vae.gguf",
            dir + "/sd_vae.gguf",
            dir + "/sd15-vae.gguf",
        };
        for (const auto & vae_path : vae_candidates) {
            FILE * f = fopen(vae_path.c_str(), "rb");
            if (f) {
                fclose(f);
                ctx->vae = llama_vae_load(vae_path.c_str());
                if (ctx->vae) {
                    fprintf(stderr, "%s: VAE loaded from '%s'\n", __func__, vae_path.c_str());
                    break;
                }
            }
        }
        if (!ctx->vae) {
            fprintf(stderr, "%s: WARNING: SDXL VAE not found in %s\n", __func__, dir.c_str());
        }

        // Load T5 text encoder (mT5-XL uses the T5 loading path)
        std::vector<std::string> t5_candidates = {
            dir + "/t5-xxl-encoder-Q8_0.gguf",
            dir + "/t5xxl.gguf",
            dir + "/mt5-xl.gguf",
            dir + "/umt5-xxl-encoder-Q8_0.gguf",
            dir + "/t5-xxl.gguf",
        };
        for (const auto & t5_path : t5_candidates) {
            FILE * f = fopen(t5_path.c_str(), "rb");
            if (f) {
                fclose(f);
                ctx->text_encoder = llama_text_encoder_load_with_params(t5_path.c_str(),
                    llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_T5_XXL));
                if (ctx->text_encoder) {
                    fprintf(stderr, "%s: T5 text encoder loaded from '%s'\n", __func__, t5_path.c_str());
                    break;
                }
            }
        }
        if (!ctx->text_encoder) {
            fprintf(stderr, "%s: WARNING: T5/mT5 text encoder not found in %s\n", __func__, dir.c_str());
        }

        // Create scheduler (DDPM with v-prediction)
        struct llama_scheduler_params sched_params = llama_scheduler_default_params();
        sched_params.scheduler_type = params.scheduler_type;
        sched_params.prediction_type = params.prediction_type;
        sched_params.sigma_schedule = params.sigma_schedule;
        ctx->scheduler = llama_scheduler_create(sched_params);

        ctx->is_ready = (ctx->dit != nullptr && ctx->vae != nullptr &&
                         ctx->text_encoder != nullptr && ctx->scheduler != nullptr);

        if (!ctx->is_ready) {
            fprintf(stderr, "\n%s: WARNING: Some Hunyuan-DiT components missing or failed to load\n\n", __func__);
        } else {
            fprintf(stderr, "\n%s: Hunyuan-DiT pipeline ready for inference\n\n", __func__);
        }

        return ctx;
    }

    // For LTX Video models, load DiT + VAE + T5 text encoder
    if (params.type == LLAMA_DIFFUSION_LTX_VIDEO) {
        std::string path_str(path);
        fprintf(stderr, "%s: detected LTX-Video model from '%s'\n", __func__, path);

        params.unified_model_path = strdup(path);

        struct llama_diffusion_ctx * ctx = new llama_diffusion_ctx();
        ctx->params = params;
        ctx->vae = nullptr;
        ctx->text_encoder = nullptr;
        ctx->text_encoder_2 = nullptr;
        ctx->text_encoder_3 = nullptr;
        ctx->unet = nullptr;
        ctx->dit = nullptr;
        ctx->dit_2 = nullptr;
        ctx->moe_boundary_timestep = 0;
        ctx->scheduler = nullptr;
        ctx->vlm_model = nullptr;
        ctx->vlm_ctx = nullptr;
        ctx->mmproj = nullptr;
        ctx->tokenizer = nullptr;
        ctx->rng_seeded = false;
        ctx->is_ready = false;
        ctx->has_cached_uncond = false;
        ctx->uncond_cache_step = -1;
        ctx->progress_callback = params.progress_callback;
        ctx->progress_callback_user_data = params.progress_callback_user_data;
        ctx->memory_params = params.memory;

        // Load DiT
        fprintf(stderr, "%s: loading LTX-Video DiT from '%s'\n", __func__, path);
        ctx->dit = llama_dit_load_with_params(path,
            llama_dit_default_params(LLAMA_DIT_LTX_VIDEO));
        if (ctx->dit) {
            fprintf(stderr, "%s: DiT loaded successfully\n", __func__);
        } else {
            fprintf(stderr, "%s: warning: failed to load DiT\n", __func__);
        }

        // Look for VAE and T5 in the same directory
        std::string dir = get_directory(path_str);

        // Load VAE (LTX Video uses custom 128-channel causal 3D VAE)
        std::vector<std::string> vae_candidates = {
            dir + "/vae.gguf",
            dir + "/ltx-vae.gguf",
            dir + "/ltx_video_vae.gguf",
        };
        for (const auto & vae_path : vae_candidates) {
            FILE * f = fopen(vae_path.c_str(), "rb");
            if (f) {
                fclose(f);
                ctx->vae = llama_vae_load(vae_path.c_str());
                if (ctx->vae) {
                    fprintf(stderr, "%s: VAE loaded from '%s'\n", __func__, vae_path.c_str());
                    break;
                }
            }
        }
        if (!ctx->vae) {
            fprintf(stderr, "%s: WARNING: LTX Video VAE not found in %s\n", __func__, dir.c_str());
        }

        // Load T5 text encoder
        std::vector<std::string> t5_candidates = {
            dir + "/t5-xxl-encoder-Q8_0.gguf",
            dir + "/t5xxl.gguf",
            dir + "/t5-xxl.gguf",
        };
        for (const auto & t5_path : t5_candidates) {
            FILE * f = fopen(t5_path.c_str(), "rb");
            if (f) {
                fclose(f);
                ctx->text_encoder = llama_text_encoder_load_with_params(t5_path.c_str(),
                    llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_T5_XXL));
                if (ctx->text_encoder) {
                    fprintf(stderr, "%s: T5 text encoder loaded from '%s'\n", __func__, t5_path.c_str());
                    break;
                }
            }
        }
        if (!ctx->text_encoder) {
            fprintf(stderr, "%s: WARNING: T5 text encoder not found in %s\n", __func__, dir.c_str());
        }

        // Create scheduler (Flow Matching)
        struct llama_scheduler_params sched_params = llama_scheduler_default_params();
        sched_params.scheduler_type = params.scheduler_type;
        sched_params.prediction_type = params.prediction_type;
        sched_params.sigma_schedule = params.sigma_schedule;
        ctx->scheduler = llama_scheduler_create(sched_params);

        ctx->is_ready = (ctx->dit != nullptr && ctx->vae != nullptr &&
                         ctx->text_encoder != nullptr && ctx->scheduler != nullptr);

        if (!ctx->is_ready) {
            fprintf(stderr, "\n%s: WARNING: Some LTX-Video components missing or failed to load\n\n", __func__);
        } else {
            fprintf(stderr, "\n%s: LTX-Video pipeline ready for inference\n\n", __func__);
        }

        return ctx;
    }

    // For Lumina 2.0 / Z-Image models, load DiT + FLUX VAE + text encoder
    // Both use the same S3-DiT architecture; Z-Image adds Qwen3-4B text encoder
    // while Lumina 2.0 uses T5-XXL.
    if (params.type == LLAMA_DIFFUSION_LUMINA2 ||
        params.type == LLAMA_DIFFUSION_Z_IMAGE) {
        std::string path_str(path);
        fprintf(stderr, "%s: detected %s model from '%s'\n", __func__,
                params.type == LLAMA_DIFFUSION_Z_IMAGE ? "Z-Image" : "Lumina 2.0", path);

        params.unified_model_path = strdup(path);

        struct llama_diffusion_ctx * ctx = new llama_diffusion_ctx();
        ctx->params = params;
        ctx->vae = nullptr;
        ctx->text_encoder = nullptr;
        ctx->text_encoder_2 = nullptr;
        ctx->text_encoder_3 = nullptr;
        ctx->unet = nullptr;
        ctx->dit = nullptr;
        ctx->dit_2 = nullptr;
        ctx->moe_boundary_timestep = 0;
        ctx->scheduler = nullptr;
        ctx->vlm_model = nullptr;
        ctx->vlm_ctx = nullptr;
        ctx->mmproj = nullptr;
        ctx->tokenizer = nullptr;
        ctx->rng_seeded = false;
        ctx->is_ready = false;
        ctx->has_cached_uncond = false;
        ctx->uncond_cache_step = -1;
        ctx->progress_callback = params.progress_callback;
        ctx->progress_callback_user_data = params.progress_callback_user_data;
        ctx->memory_params = params.memory;

        // Load DiT
        fprintf(stderr, "%s: loading Lumina 2.0 DiT from '%s'\n", __func__, path);
        ctx->dit = llama_dit_load_with_params(path,
            llama_dit_default_params(LLAMA_DIT_LUMINA2));
        if (ctx->dit) {
            // Check if DiT auto-detected as Z-Image (some GGUFs use lumina2 arch for Z-Image)
            struct llama_dit_params dit_params = llama_dit_get_params(ctx->dit);
            if (dit_params.type == LLAMA_DIT_Z_IMAGE) {
                fprintf(stderr, "%s: DiT auto-detected as Z-Image (overriding Lumina2)\n", __func__);
                params.type = LLAMA_DIFFUSION_Z_IMAGE;
                ctx->params.type = LLAMA_DIFFUSION_Z_IMAGE;
            }
            fprintf(stderr, "%s: DiT loaded successfully\n", __func__);
        } else {
            fprintf(stderr, "%s: warning: failed to load DiT\n", __func__);
        }

        // Look for VAE and T5 in the same directory
        std::string dir = get_directory(path_str);

        // Load VAE (Lumina 2.0 uses FLUX-style VAE — 16 channels)
        std::vector<std::string> vae_candidates = {
            dir + "/vae.gguf",
            dir + "/flux-vae.gguf",
            dir + "/ae-f16.gguf",
            dir + "/ae.gguf",
            dir + "/sdxl-vae.gguf",
        };
        for (const auto & vae_path : vae_candidates) {
            FILE * f = fopen(vae_path.c_str(), "rb");
            if (f) {
                fclose(f);
                ctx->vae = llama_vae_load_with_params(vae_path.c_str(),
                    llama_vae_default_params(LLAMA_VAE_TYPE_FLUX));
                if (ctx->vae) {
                    fprintf(stderr, "%s: VAE loaded from '%s' (FLUX 16-channel)\n", __func__, vae_path.c_str());
                    break;
                }
            }
        }
        if (!ctx->vae) {
            fprintf(stderr, "%s: WARNING: FLUX VAE not found in %s\n", __func__, dir.c_str());
        }

        // Load text encoder
        // Z-Image uses Qwen3-4B (decoder-only LLM, hidden_size=2560)
        // Lumina 2.0 uses T5-XXL (encoder-only, hidden_size=4096)
        if (ctx->params.type == LLAMA_DIFFUSION_Z_IMAGE) {
            // Look for Qwen3-4B model (any quantization)
            std::vector<std::string> qwen_candidates = {
                dir + "/Qwen3-4B-Q8_0.gguf",
                dir + "/qwen3-4b-q8_0.gguf",
                dir + "/Qwen3-4B.gguf",
                dir + "/qwen3-4b.gguf",
                dir + "/Qwen3-4B-UD-Q8_K_XL.gguf",
                dir + "/Qwen3-4B-UD-Q4_K_XL.gguf",
                dir + "/Qwen3-4B-Q4_K_M.gguf",
                dir + "/Qwen3-4B-F16.gguf",
            };
            for (const auto & qwen_path : qwen_candidates) {
                FILE * f = fopen(qwen_path.c_str(), "rb");
                if (f) {
                    fclose(f);
                    fprintf(stderr, "%s: loading Qwen3-4B text encoder from '%s'\n", __func__, qwen_path.c_str());

                    // Load the Qwen3 model using llama model API
                    // Z-Image uses hidden_states[-2] (penultimate layer, pre-RMSNorm).
                    // We run all layers but capture the penultimate layer output via
                    // eval callback, bypassing the final layer + output_norm.
                    bool qwen_on_host = false;
                    struct llama_model * qwen_model = load_text_encoder_with_host_fallback(
                            qwen_path, "Qwen3-4B text encoder", &qwen_on_host);
                    if (!qwen_model) {
                        continue;
                    }

                    // Create context with embeddings enabled (decoder-only, causal attention)
                    struct llama_context_params cparams = llama_context_default_params();
                    cparams.n_ctx = 512;
                    cparams.n_batch = 512;
                    cparams.embeddings = true;
                    cparams.attention_type = LLAMA_ATTENTION_TYPE_CAUSAL;
                    cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
                    struct llama_context * qwen_ctx = llama_init_from_model(qwen_model, cparams);
                    if (!qwen_ctx) {
                        fprintf(stderr, "%s: failed to create Qwen3 context\n", __func__);
                        llama_model_free(qwen_model);
                        continue;
                    }

                    // Create T5-style adapter and set decoder mode
                    ctx->text_encoder = llama_text_encoder_create_t5_adapter(qwen_model, qwen_ctx);
                    if (ctx->text_encoder) {
                        llama_text_encoder_set_decoder_mode(ctx->text_encoder, true);

                        // Z-Image uses hidden_states[-2] (penultimate layer, no RMSNorm)
                        // The cap_embedder applies its own RMSNorm before the linear projection.
                        int n_layer = llama_model_n_layer(qwen_model);
                        int penultimate = n_layer - 2;  // e.g. 34 for Qwen3-4B (36 layers)
                        llama_text_encoder_set_penultimate_layer(ctx->text_encoder, penultimate);

                        fprintf(stderr, "%s: Qwen3-4B text encoder loaded (decoder mode, penultimate layer %d) from '%s'\n",
                            __func__, penultimate, qwen_path.c_str());
                        break;
                    } else {
                        llama_free(qwen_ctx);
                        llama_model_free(qwen_model);
                    }
                }
            }
            if (!ctx->text_encoder) {
                fprintf(stderr, "%s: WARNING: Qwen3-4B text encoder not found in %s\n", __func__, dir.c_str());
                fprintf(stderr, "%s: Z-Image requires Qwen3-4B (not T5-XXL). Download Qwen3-4B-Q8_0.gguf\n", __func__);
            }
        } else {
            // Lumina 2.0: Load T5 text encoder
            std::vector<std::string> t5_candidates = {
                dir + "/t5-xxl-encoder-Q8_0.gguf",
                dir + "/t5xxl.gguf",
                dir + "/umt5-xxl-encoder-Q8_0.gguf",
                dir + "/t5-xxl.gguf",
            };
            for (const auto & t5_path : t5_candidates) {
                FILE * f = fopen(t5_path.c_str(), "rb");
                if (f) {
                    fclose(f);
                    ctx->text_encoder = llama_text_encoder_load_with_params(t5_path.c_str(),
                        llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_T5_XXL));
                    if (ctx->text_encoder) {
                        fprintf(stderr, "%s: T5 text encoder loaded from '%s'\n", __func__, t5_path.c_str());
                        break;
                    }
                }
            }
            if (!ctx->text_encoder) {
                fprintf(stderr, "%s: WARNING: T5 text encoder not found in %s\n", __func__, dir.c_str());
            }
        }

        // Create scheduler (Flow Matching)
        struct llama_scheduler_params sched_params = llama_scheduler_default_params();
        sched_params.scheduler_type = params.scheduler_type;
        sched_params.prediction_type = params.prediction_type;
        sched_params.sigma_schedule = params.sigma_schedule;
        ctx->scheduler = llama_scheduler_create(sched_params);

        ctx->is_ready = (ctx->dit != nullptr && ctx->vae != nullptr &&
                         ctx->text_encoder != nullptr && ctx->scheduler != nullptr);

        if (!ctx->is_ready) {
            fprintf(stderr, "\n%s: WARNING: Some %s components missing or failed to load\n\n", __func__,
                ctx->params.type == LLAMA_DIFFUSION_Z_IMAGE ? "Z-Image" : "Lumina 2.0");
        } else {
            fprintf(stderr, "\n%s: %s pipeline ready for inference\n\n", __func__,
                ctx->params.type == LLAMA_DIFFUSION_Z_IMAGE ? "Z-Image" : "Lumina 2.0");
        }

        return ctx;
    }

    // For FLUX2 Klein models, load DiT + FLUX2 VAE (32-ch) + Qwen3-8B text encoder
    // Klein uses a fundamentally different pipeline from FLUX1:
    // - 32-channel VAE with BatchNorm2d(128) patchification normalization
    // - Qwen3-8B text encoder with multi-layer output [9, 18, 27] → 12288-dim
    // - in_channels=128, patch_size=1
    // - No pooled text embedding, no CLIP-L, no guidance embedding
    if (params.type == LLAMA_DIFFUSION_FLUX2_KLEIN) {
        std::string path_str(path);
        fprintf(stderr, "%s: detected FLUX2 Klein model from '%s'\n", __func__, path);

        params.unified_model_path = strdup(path);

        struct llama_diffusion_ctx * ctx = new llama_diffusion_ctx();
        ctx->params = params;
        ctx->vae = nullptr;
        ctx->text_encoder = nullptr;
        ctx->text_encoder_2 = nullptr;
        ctx->text_encoder_3 = nullptr;
        ctx->unet = nullptr;
        ctx->dit = nullptr;
        ctx->dit_2 = nullptr;
        ctx->moe_boundary_timestep = 0;
        ctx->scheduler = nullptr;
        ctx->vlm_model = nullptr;
        ctx->vlm_ctx = nullptr;
        ctx->mmproj = nullptr;
        ctx->tokenizer = nullptr;
        ctx->rng_seeded = false;
        ctx->is_ready = false;
        ctx->has_cached_uncond = false;
        ctx->uncond_cache_step = -1;
        ctx->progress_callback = params.progress_callback;
        ctx->progress_callback_user_data = params.progress_callback_user_data;
        ctx->memory_params = params.memory;

        // Load DiT
        fprintf(stderr, "%s: loading FLUX2 Klein DiT from '%s'\n", __func__, path);
        ctx->dit = llama_dit_load_with_params(path,
            llama_dit_default_params(LLAMA_DIT_FLUX2_KLEIN));
        if (ctx->dit) {
            fprintf(stderr, "%s: Klein DiT loaded successfully\n", __func__);
        } else {
            fprintf(stderr, "%s: warning: failed to load Klein DiT\n", __func__);
        }

        // Look for companion models in the same directory
        std::string dir = get_directory(path_str);

        // Load FLUX2 VAE (32-channel with batch norm)
        std::vector<std::string> vae_candidates = {
            dir + "/flux2-vae.gguf",
            dir + "/flux2-vae-f16.gguf",
            dir + "/ae-f16.gguf",
            dir + "/ae.gguf",
            dir + "/vae.gguf",
            dir + "/flux-vae.gguf",
        };
        for (const auto & vae_path : vae_candidates) {
            if (file_exists(vae_path)) {
                // Try loading as FLUX2 first; auto-detection from batch norm tensors
                // will upgrade FLUX1 → FLUX2 if batch norm is present
                ctx->vae = llama_vae_load_with_params(vae_path.c_str(),
                    llama_vae_default_params(LLAMA_VAE_TYPE_FLUX2));
                if (ctx->vae) {
                    // Verify it's actually a 32-channel VAE
                    if (llama_vae_get_latent_channels(ctx->vae) != 32) {
                        fprintf(stderr, "%s: WARNING: VAE at '%s' has %d channels, Klein requires 32\n",
                            __func__, vae_path.c_str(), llama_vae_get_latent_channels(ctx->vae));
                        fprintf(stderr, "%s: Klein requires FLUX2 VAE (32 channels). Convert with: python scripts/convert-diffusion.py --vae flux2\n", __func__);
                    }
                    fprintf(stderr, "%s: VAE loaded from '%s' (%d channels)\n",
                        __func__, vae_path.c_str(), llama_vae_get_latent_channels(ctx->vae));
                    break;
                }
            }
        }
        if (!ctx->vae) {
            fprintf(stderr, "%s: WARNING: FLUX2 VAE not found in %s\n", __func__, dir.c_str());
            fprintf(stderr, "%s: Klein requires FLUX2 VAE (32 channels with batch norm)\n", __func__);
        }

        // Load Qwen3-8B text encoder (multi-layer capture: layers [9, 18, 27] → 12288-dim)
        std::vector<std::string> qwen_candidates = {
            dir + "/Qwen3-8B-Q8_0.gguf",
            dir + "/qwen3-8b-q8_0.gguf",
            dir + "/Qwen3-8B.gguf",
            dir + "/qwen3-8b.gguf",
            dir + "/Qwen3-8B-UD-Q8_K_XL.gguf",
            dir + "/Qwen3-8B-UD-Q4_K_XL.gguf",
            dir + "/Qwen3-8B-Q4_K_M.gguf",
            dir + "/Qwen3-8B-F16.gguf",
        };
        for (const auto & qwen_path : qwen_candidates) {
            if (file_exists(qwen_path)) {
                fprintf(stderr, "%s: loading Qwen3-8B text encoder from '%s'\n", __func__, qwen_path.c_str());

                bool qwen_on_host = false;
                struct llama_model * qwen_model = load_text_encoder_with_host_fallback(
                        qwen_path, "Qwen3-8B text encoder", &qwen_on_host);
                if (!qwen_model) {
                    continue;
                }

                struct llama_context_params cparams = llama_context_default_params();
                cparams.n_ctx = 512;
                cparams.n_batch = 512;
                cparams.embeddings = true;
                cparams.attention_type = LLAMA_ATTENTION_TYPE_CAUSAL;
                cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
                struct llama_context * qwen_ctx = llama_init_from_model(qwen_model, cparams);
                if (!qwen_ctx) {
                    fprintf(stderr, "%s: failed to create Qwen3-8B context\n", __func__);
                    llama_model_free(qwen_model);
                    continue;
                }

                ctx->text_encoder = llama_text_encoder_create_t5_adapter(qwen_model, qwen_ctx);
                if (ctx->text_encoder) {
                    llama_text_encoder_set_decoder_mode(ctx->text_encoder, true);

                    // Klein uses hidden_states[9, 18, 27] from diffusers convention
                    // In diffusers: hidden_states[0] = embedding, hidden_states[K] = after layer K-1
                    // In llama.cpp: l_out-N = after transformer layer N (0-indexed)
                    // So: hidden_states[9] = l_out-8, hidden_states[18] = l_out-17, hidden_states[27] = l_out-26
                    int capture_layers[] = {8, 17, 26};
                    llama_text_encoder_set_multi_layer_capture(ctx->text_encoder, capture_layers, 3);

                    // Pre-pad input tokens to 512 with <|endoftext|> before model inference.
                    // BFL/iris.c both pad input tokens (not output embeddings) so that pad positions
                    // get meaningful hidden states via causal attention to preceding real tokens.
                    llama_text_encoder_set_decoder_pad_token(ctx->text_encoder, 151643);

                    fprintf(stderr, "%s: Qwen3-8B text encoder loaded (decoder mode, multi-layer l_out-[8,17,26]) from '%s'\n",
                        __func__, qwen_path.c_str());
                    break;
                } else {
                    llama_free(qwen_ctx);
                    llama_model_free(qwen_model);
                }
            }
        }
        if (!ctx->text_encoder) {
            fprintf(stderr, "%s: WARNING: Qwen3-8B text encoder not found in %s\n", __func__, dir.c_str());
            fprintf(stderr, "%s: Klein requires Qwen3-8B (not T5-XXL). Download Qwen3-8B-Q8_0.gguf\n", __func__);
        }

        // Create scheduler (Flow Matching, velocity prediction)
        // Klein uses BFL's linspace(1,0,N+1) base schedule — critical for few-step distilled models
        struct llama_scheduler_params sched_params = llama_scheduler_default_params();
        sched_params.scheduler_type = params.scheduler_type;
        sched_params.prediction_type = params.prediction_type;
        sched_params.sigma_schedule = params.sigma_schedule;
        sched_params.bfl_schedule = true;  // BFL reference schedule for Klein
        ctx->scheduler = llama_scheduler_create(sched_params);

        ctx->is_ready = (ctx->dit != nullptr && ctx->vae != nullptr &&
                         ctx->text_encoder != nullptr && ctx->scheduler != nullptr);

        if (!ctx->is_ready) {
            fprintf(stderr, "\n%s: WARNING: Some FLUX2 Klein components missing or failed to load\n\n", __func__);
        } else {
            fprintf(stderr, "\n%s: FLUX2 Klein pipeline ready for inference\n\n", __func__);
        }

        return ctx;
    }

    // For Krea-2 (Turbo and Base), load DiT + Qwen-Image VAE + Qwen3-VL-4B text
    // encoder (12-layer tap). Single-stream DiT conditioned by a text-fusion
    // refiner over 12 Qwen3-VL taps; reuses the Qwen-Image VAE (16-channel).
    // The two checkpoints share every component and differ only in the sampler:
    // Turbo is distilled (8 steps, constant mu, no CFG), Base is not (28 steps,
    // dynamic mu, CFG 4.5). Only the scheduler setup below branches on type.
    if (params.type == LLAMA_DIFFUSION_KREA2_TURBO ||
        params.type == LLAMA_DIFFUSION_KREA2_BASE) {
        const bool krea2_is_base = (params.type == LLAMA_DIFFUSION_KREA2_BASE);
        const char * krea2_label = krea2_is_base ? "Krea-2 Base" : "Krea-2-Turbo";
        std::string path_str(path);
        fprintf(stderr, "%s: detected %s model from '%s'\n", __func__, krea2_label, path);

        params.unified_model_path = strdup(path);

        struct llama_diffusion_ctx * ctx = new llama_diffusion_ctx();
        ctx->params = params;
        ctx->vae = nullptr;
        ctx->text_encoder = nullptr;
        ctx->text_encoder_2 = nullptr;
        ctx->text_encoder_3 = nullptr;
        ctx->unet = nullptr;
        ctx->dit = nullptr;
        ctx->dit_2 = nullptr;
        ctx->moe_boundary_timestep = 0;
        ctx->scheduler = nullptr;
        ctx->vlm_model = nullptr;
        ctx->vlm_ctx = nullptr;
        ctx->mmproj = nullptr;
        ctx->tokenizer = nullptr;
        ctx->rng_seeded = false;
        ctx->is_ready = false;
        ctx->has_cached_uncond = false;
        ctx->uncond_cache_step = -1;
        ctx->progress_callback = params.progress_callback;
        ctx->progress_callback_user_data = params.progress_callback_user_data;
        ctx->memory_params = params.memory;

        // Load DiT (single-stream Krea-2 arch + co-located text-fusion refiner)
        fprintf(stderr, "%s: loading %s DiT from '%s'\n", __func__, krea2_label, path);
        ctx->dit = llama_dit_load_with_params(path,
            llama_dit_default_params(LLAMA_DIT_KREA2));
        // A PRE-MERGED in-context DiT says so itself: the fused identity-edit
        // checkpoint carries diffusion.krea2.in_context=true in its GGUF,
        // exactly the flag lora_gguf_is_in_context() reads from a LoRA.
        {
            struct gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
            struct gguf_context * g = gguf_init_from_file(path, gp);
            if (g) {
                const int64_t ik = gguf_find_key(g, "diffusion.krea2.in_context");
                if (ik >= 0 && gguf_get_kv_type(g, ik) == GGUF_TYPE_BOOL && gguf_get_val_bool(g, ik)) {
                    ctx->krea2_lora_in_context = true;
                    fprintf(stderr, "%s: '%s' is a PRE-MERGED in-context checkpoint -- reference conditioning available\n", __func__, path);
                }
                gguf_free(g);
            }
        }
        if (ctx->dit) {
            fprintf(stderr, "%s: Krea-2 DiT loaded successfully\n", __func__);
        } else {
            fprintf(stderr, "%s: warning: failed to load Krea-2 DiT\n", __func__);
        }

        // Look for companion models in the same directory
        std::string dir = get_directory(path_str);

        // Load Qwen-Image VAE (16-channel 3D causal, reused from Qwen-Image — no fork)
        std::vector<std::string> vae_candidates = {
            dir + "/qwen_image_vae.gguf",
            dir + "/qwen-image-vae.gguf",
            dir + "/vae.gguf",
            dir + "/ae.gguf",
        };
        for (const auto & vae_path : vae_candidates) {
            if (file_exists(vae_path)) {
                ctx->vae = llama_vae_load_with_params(vae_path.c_str(),
                    llama_vae_default_params(LLAMA_VAE_TYPE_QWEN_IMAGE));
                if (ctx->vae) {
                    fprintf(stderr, "%s: VAE loaded from '%s' (Qwen-Image 16-channel)\n",
                        __func__, vae_path.c_str());
                    break;
                }
            }
        }
        if (!ctx->vae) {
            fprintf(stderr, "%s: WARNING: Qwen-Image VAE not found in %s\n", __func__, dir.c_str());
            fprintf(stderr, "%s: Krea-2 reuses the Qwen-Image VAE (qwen_image_vae.gguf)\n", __func__);
        }

        // Load Qwen3-VL-4B-Instruct text encoder, run text-only (vision tower unused).
        // An explicitly converted, contract-compatible replacement may be selected
        // for isolated experiments with LLAMA_KREA2_TEXT_ENCODER.  The default
        // remains the bundled Qwen path; the override is never inferred from a
        // filename and is logged so cache provenance can bind the exact file.
        // 12 taps feed the text-fusion refiner. Hidden size 2560 = txtdim.
        std::vector<std::string> qwen_candidates = {
            dir + "/Qwen3-VL-4B-Instruct-Q8_0.gguf",
            dir + "/qwen3-vl-4b-instruct-q8_0.gguf",
            dir + "/Qwen3-VL-4B-Instruct.gguf",
            dir + "/qwen3-vl-4b-instruct.gguf",
            dir + "/Qwen3-VL-4B-Q8_0.gguf",
            dir + "/qwen3-vl-4b-q8_0.gguf",
            dir + "/Qwen3-VL-4B-F16.gguf",
        };
        if (const char * override_path = getenv("LLAMA_KREA2_TEXT_ENCODER")) {
            if (override_path[0] != '\0') {
                // An explicit override is an assertion, not a preference:
                // never fall through to the bundled encoder after it fails.
                qwen_candidates.clear();
                qwen_candidates.emplace_back(override_path);
                fprintf(stderr, "%s: using explicit Krea-2 text-encoder override '%s'; "
                        "the 12-tap/2560-wide contract must be verified before generation\n",
                        __func__, override_path);
            }
        }
        for (const auto & qwen_path : qwen_candidates) {
            if (file_exists(qwen_path)) {
                fprintf(stderr, "%s: loading Qwen3-VL-4B text encoder from '%s'\n", __func__, qwen_path.c_str());

                bool qwen_on_host = false;
                struct llama_model * qwen_model = load_text_encoder_with_host_fallback(
                        qwen_path, "Qwen3-VL-4B text encoder", &qwen_on_host);
                if (!qwen_model) {
                    continue;
                }

                struct llama_context_params cparams = llama_context_default_params();
                // Text-only needs 546; a GROUNDED prompt adds 578 positions per
                // 768px reference (34 prefix + 2 x 578 + prompt + 5 = 1202 for two),
                // so the text-only 1024 would refuse a two-reference request.
                //
                // n_ubatch matters as much as n_batch here: the 12-tap capture
                // callback fires once per ubatch and keeps only the first fire, so
                // a sequence split across ubatches would silently lose its tail
                // rows. The default n_ubatch is 512 -- below even one 576-token
                // reference image -- so it is pinned to the full context.
                cparams.n_ctx    = 4096;
                cparams.n_batch  = 4096;
                cparams.n_ubatch = 4096;
                cparams.embeddings = true;
                cparams.attention_type = LLAMA_ATTENTION_TYPE_CAUSAL;
                cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
                struct llama_context * qwen_ctx = llama_init_from_model(qwen_model, cparams);
                if (!qwen_ctx) {
                    fprintf(stderr, "%s: failed to create Qwen3-VL-4B context\n", __func__);
                    llama_model_free(qwen_model);
                    continue;
                }

                ctx->text_encoder = llama_text_encoder_create_t5_adapter(qwen_model, qwen_ctx);
                if (ctx->text_encoder) {
                    // The file a TAPS training cache is tied to: taps are this
                    // encoder's output, and no krea2 checkpoint touches them.
                    ctx->krea2_encoder_path = qwen_path;
                    llama_text_encoder_set_decoder_mode(ctx->text_encoder, true);

                    // Krea-2: 12 taps feeding the text-fusion refiner.
                    // Krea2Pipeline.get_text_hidden_states() selects
                    //   outputs.hidden_states[i] for i in (2, 5, 8, ..., 35)
                    // and HF's hidden_states tuple starts with the EMBEDDING output, so
                    // hidden_states[i] is the output of decoder layer i-1. llama names
                    // that tensor l_out-(i-1) (llama-context.cpp emits "l_out" with the
                    // 0-indexed layer il), giving {1, 4, ..., 34} -- the same
                    // diffusers->l_out value-1 shift the Klein path applies. Taking the
                    // tuple indices verbatim tapped every layer one too deep.
                    int capture_layers[] = {1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34};
                    static_assert(sizeof(capture_layers)/sizeof(capture_layers[0]) == KREA2_ENCODER_TAPS,
                                  "KREA2_ENCODER_TAPS must match the captured layer list");
                    llama_text_encoder_set_multi_layer_capture(ctx->text_encoder, capture_layers, 12);

                    // Pad input tokens with <|endoftext|> so pad positions get meaningful
                    // hidden states via causal attention (same as Klein). The Qwen-Image chat
                    // template, mid-template padding, and 34-token prefix drop are applied at
                    // encode time in the conditioning path (Task 6).
                    llama_text_encoder_set_decoder_pad_token(ctx->text_encoder, 151643);

                    fprintf(stderr, "%s: Qwen3-VL-4B text encoder loaded (decoder mode, 12-layer tap) from '%s'%s\n",
                        __func__, qwen_path.c_str(),
                        qwen_on_host ? " [ON HOST -- GPU was full]" : "");

                    // OPTIONAL vision tower for the grounded (reference-image)
                    // prompt path. Bound to the KREA-2 TEXT ENCODER's own model --
                    // not to ctx->vlm_model, which the krea2 branch never loads --
                    // because the grounded encode decodes the visual embeddings on
                    // the text encoder's context, the only one carrying the 12-tap
                    // capture callback. Absent mmproj is not an error: krea2 stays
                    // fully usable text-only.
                    const std::vector<std::string> mmproj_candidates = {
                        dir + "/mmproj-BF16.gguf",
                        dir + "/mmproj-F16.gguf",
                        dir + "/mmproj.gguf",
                        dir + "/Qwen3-VL-4B-Instruct-mmproj-BF16.gguf",
                        dir + "/Qwen3-VL-4B-Instruct-mmproj-F16.gguf",
                    };
                    for (const auto & mmproj_path : mmproj_candidates) {
                        if (!file_exists(mmproj_path)) continue;
                        struct mtmd_context_params mmparams = mtmd_context_params_default();
                        mmparams.use_gpu   = false;
                        mmparams.n_threads = params.n_threads;
                        mmparams.warmup    = false;
                        ctx->mmproj = mtmd_init_from_file(mmproj_path.c_str(), qwen_model, mmparams);
                        if (ctx->mmproj) {
                            fprintf(stderr, "%s: Krea-2 vision tower (mmproj) loaded from '%s' "
                                            "-- reference-image grounding available\n",
                                __func__, mmproj_path.c_str());
                        } else {
                            fprintf(stderr, "%s: warning: failed to load Krea-2 vision tower from '%s'\n",
                                __func__, mmproj_path.c_str());
                        }
                        break;
                    }
                    if (!ctx->mmproj) {
                        fprintf(stderr, "%s: no mmproj in %s -- Krea-2 is text-only "
                                        "(add mmproj-F16.gguf for reference images)\n",
                            __func__, dir.c_str());
                    }
                    break;
                } else {
                    llama_free(qwen_ctx);
                    llama_model_free(qwen_model);
                }
            }
        }
        if (!ctx->text_encoder) {
            // NOT ALWAYS "not found". Say which of the two it was, because the
            // remedies are opposite: a missing file is a download, a present
            // one that would not load is a bad checkpoint (the host fallback
            // above has already ruled out a merely-full GPU).
            bool any_candidate_present = false;
            for (const auto & qwen_path : qwen_candidates) {
                if (file_exists(qwen_path)) { any_candidate_present = true; break; }
            }
            if (any_candidate_present) {
                fprintf(stderr, "%s: ERROR: a Qwen3-VL-4B text encoder IS present in %s but could "
                                "not be loaded -- see the loader error above. This is not a missing "
                                "download; the file itself was rejected.\n", __func__, dir.c_str());
            } else {
                fprintf(stderr, "%s: WARNING: Qwen3-VL-4B text encoder not found in %s\n", __func__, dir.c_str());
                fprintf(stderr, "%s: Krea-2 requires Qwen3-VL-4B-Instruct (text-only). Download Qwen3-VL-4B-Instruct-Q8_0.gguf\n", __func__);
            }
        }

        // Create scheduler (rectified flow, velocity prediction). Krea-2-Turbo uses the
        // distilled FlowMatchEulerDiscrete path: BFL linspace(1,0,N+1) base schedule (its
        // first N entries equal diffusers' linspace(1.0, 1/N, N)) with the exponential time
        // shift at mu=1.15 (see ## Scheduler in the arch-facts note). 8 steps, no CFG.
        struct llama_scheduler_params sched_params = llama_scheduler_default_params();
        sched_params.scheduler_type = params.scheduler_type;
        sched_params.prediction_type = params.prediction_type;
        sched_params.sigma_schedule = params.sigma_schedule;
        sched_params.bfl_schedule = true;
        sched_params.shift = 1.0f;                    // config.shift = 1.0 (exponent in the shift formula)
        sched_params.flow_exponential_shift = true;   // Krea-2: exponential time shift
        // Turbo's scheduler_config has base_shift == max_shift == 1.15, so its mu is
        // constant and can be baked in here. Base has use_dynamic_shifting=true
        // (base_shift 0.5, max_shift 1.15), so its mu depends on the request
        // geometry: this is only the 1024x1024 default, and the txt2img path
        // recomputes it with krea2_calculate_shift before set_timesteps.
        sched_params.flow_shift_mu = krea2_is_base ? krea2_calculate_shift(4096) : 1.15f;
        ctx->scheduler = llama_scheduler_create(sched_params);

        ctx->is_ready = (ctx->dit != nullptr && ctx->vae != nullptr &&
                         ctx->text_encoder != nullptr && ctx->scheduler != nullptr);

        // ── LoRA merge-on-load (Task 22) ─────────────────────────────────────
        //
        // THIS BRANCH RETURNS BEFORE THE GENERIC HOOK. The "Apply LoRA if path
        // provided" block lives in llama_diffusion_create(), which the
        // Krea-2 branch never reaches -- so params.lora_path was read, accepted
        // and silently dropped, and a request naming a LoRA rendered the base
        // model and reported success. Merging here is what makes
        // llama_diffusion_capabilities::lora true for krea2.
        //
        // A PARTIAL MERGE IS A FAILED LOAD, not a warning. `applied < pairs`
        // means some adapter tensor matched no model tensor -- a converter that
        // emitted a wrong name, or a LoRA trained against a different base --
        // and the weights that DID apply are already folded in, so there is no
        // clean model left to fall back to. Returning the half-merged context
        // would serve a model nobody trained.
        if (ctx->dit && params.lora_path && params.lora_path[0]) {
            struct llama_lora_ctx * lora = llama_lora_load(params.lora_path);
            if (!lora) {
                fprintf(stderr, "%s: failed to load LoRA from '%s'\n", __func__, params.lora_path);
                llama_diffusion_free(ctx);
                return nullptr;
            }

            const int n_pairs = llama_lora_get_num_pairs(lora);
            const int n_dit   = llama_dit_get_num_tensors(ctx->dit);
            const int n_te    = ctx->text_encoder
                ? llama_text_encoder_get_num_tensors(ctx->text_encoder) : 0;
            const int n_total = n_dit + n_te;

            int applied = 0;
            if (n_total > 0) {
                std::vector<const char *> names((size_t) n_total);
                std::vector<struct ggml_tensor *> tensors((size_t) n_total);
                llama_dit_get_all_tensors(ctx->dit, names.data(), tensors.data());
                if (n_te > 0) {
                    llama_text_encoder_get_all_tensors(
                        ctx->text_encoder, names.data() + n_dit, tensors.data() + n_dit);
                }
                applied = llama_lora_apply(lora, names.data(), tensors.data(),
                                                n_total, params.lora_scale);
            }
            fprintf(stderr, "%s: LoRA applied %d weight pairs to model (of %d, rank %d, scale %.2f) from '%s'\n",
                    __func__, applied, n_pairs, llama_lora_get_rank(lora),
                    params.lora_scale, params.lora_path);
            llama_lora_free(lora);

            if (applied != n_pairs) {
                fprintf(stderr, "%s: LoRA merge INCOMPLETE (%d of %d pairs matched a %s tensor); "
                                "refusing the partially merged model\n",
                        __func__, applied, n_pairs, krea2_label);
                llama_diffusion_free(ctx);
                return nullptr;
            }

            // ── What KIND of adapter was merged ──────────────────────────────
            //
            // `lora.in_context = true` (scripts/convert-lora.py --in-context)
            // marks the identity-edit / style-reference family, whose extra
            // attention paths are what make the reference token stream mean
            // anything. It is read ONLY after a complete merge, so the
            // capability the server publishes describes weights that are
            // actually resident. An ordinary style LoRA leaves it false and
            // krea2 stays text-to-image only.
            ctx->krea2_lora_in_context = lora_gguf_is_in_context(params.lora_path);
            if (ctx->krea2_lora_in_context) {
                fprintf(stderr, "%s: '%s' is an IN-CONTEXT adapter -- this model now takes "
                                "up to %d reference image(s)%s\n",
                        __func__, params.lora_path, LLAMA_KREA2_MAX_REFS,
                        ctx->mmproj ? "" : ", BUT no vision tower (mmproj) is loaded, so "
                                           "references stay unavailable");
            }
        }

        if (!ctx->is_ready) {
            fprintf(stderr, "\n%s: WARNING: Some %s components missing or failed to load\n\n", __func__, krea2_label);
        } else {
            fprintf(stderr, "\n%s: %s pipeline ready for inference\n\n", __func__, krea2_label);
        }

        return ctx;
    }

    // For Mochi models, load DiT + VAE + T5 text encoder
    if (params.type == LLAMA_DIFFUSION_MOCHI) {
        std::string path_str(path);
        fprintf(stderr, "%s: detected Mochi model from '%s'\n", __func__, path);

        params.unified_model_path = strdup(path);

        struct llama_diffusion_ctx * ctx = new llama_diffusion_ctx();
        ctx->params = params;
        ctx->vae = nullptr;
        ctx->text_encoder = nullptr;
        ctx->text_encoder_2 = nullptr;
        ctx->text_encoder_3 = nullptr;
        ctx->unet = nullptr;
        ctx->dit = nullptr;
        ctx->dit_2 = nullptr;
        ctx->moe_boundary_timestep = 0;
        ctx->scheduler = nullptr;
        ctx->vlm_model = nullptr;
        ctx->vlm_ctx = nullptr;
        ctx->mmproj = nullptr;
        ctx->tokenizer = nullptr;
        ctx->rng_seeded = false;
        ctx->is_ready = false;
        ctx->has_cached_uncond = false;
        ctx->uncond_cache_step = -1;
        ctx->progress_callback = params.progress_callback;
        ctx->progress_callback_user_data = params.progress_callback_user_data;
        ctx->memory_params = params.memory;

        // Load DiT
        fprintf(stderr, "%s: loading Mochi DiT from '%s'\n", __func__, path);
        ctx->dit = llama_dit_load_with_params(path,
            llama_dit_default_params(LLAMA_DIT_MOCHI));
        if (ctx->dit) {
            fprintf(stderr, "%s: DiT loaded successfully\n", __func__);
        } else {
            fprintf(stderr, "%s: warning: failed to load DiT\n", __func__);
        }

        // Look for VAE and T5 in the same directory
        std::string dir = get_directory(path_str);

        // Load VAE (Mochi uses 3D causal VAE — 12 channels)
        std::vector<std::string> vae_candidates = {
            dir + "/vae.gguf",
            dir + "/mochi-vae.gguf",
        };
        for (const auto & vae_path : vae_candidates) {
            FILE * f = fopen(vae_path.c_str(), "rb");
            if (f) {
                fclose(f);
                ctx->vae = llama_vae_load_with_params(vae_path.c_str(),
                    llama_vae_default_params(LLAMA_VAE_TYPE_QWEN_IMAGE));
                if (ctx->vae) {
                    fprintf(stderr, "%s: VAE loaded from '%s' (Mochi 3D causal)\n", __func__, vae_path.c_str());
                    break;
                }
            }
        }
        if (!ctx->vae) {
            fprintf(stderr, "%s: WARNING: Mochi VAE not found in %s\n", __func__, dir.c_str());
        }

        // Load T5 text encoder (T5-XXL)
        std::vector<std::string> t5_candidates = {
            dir + "/t5-xxl-encoder-Q8_0.gguf",
            dir + "/t5xxl.gguf",
            dir + "/umt5-xxl-encoder-Q8_0.gguf",
            dir + "/t5-xxl.gguf",
        };
        for (const auto & t5_path : t5_candidates) {
            FILE * f = fopen(t5_path.c_str(), "rb");
            if (f) {
                fclose(f);
                ctx->text_encoder = llama_text_encoder_load_with_params(t5_path.c_str(),
                    llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_T5_XXL));
                if (ctx->text_encoder) {
                    fprintf(stderr, "%s: T5 text encoder loaded from '%s'\n", __func__, t5_path.c_str());
                    break;
                }
            }
        }
        if (!ctx->text_encoder) {
            fprintf(stderr, "%s: WARNING: T5 text encoder not found in %s\n", __func__, dir.c_str());
        }

        // Create scheduler (Flow Matching)
        struct llama_scheduler_params sched_params = llama_scheduler_default_params();
        sched_params.scheduler_type = params.scheduler_type;
        sched_params.prediction_type = params.prediction_type;
        sched_params.sigma_schedule = params.sigma_schedule;
        ctx->scheduler = llama_scheduler_create(sched_params);

        ctx->is_ready = (ctx->dit != nullptr && ctx->vae != nullptr &&
                         ctx->text_encoder != nullptr && ctx->scheduler != nullptr);

        if (!ctx->is_ready) {
            fprintf(stderr, "\n%s: WARNING: Some Mochi components missing or failed to load\n\n", __func__);
        } else {
            fprintf(stderr, "\n%s: Mochi pipeline ready for inference\n\n", __func__);
        }

        return ctx;
    }

    // For HunyuanVideo models, load DiT + 3D VAE + T5 text encoder
    if (params.type == LLAMA_DIFFUSION_HUNYUAN_VIDEO) {
        std::string path_str(path);
        fprintf(stderr, "%s: detected HunyuanVideo model from '%s'\n", __func__, path);

        params.unified_model_path = strdup(path);

        struct llama_diffusion_ctx * ctx = new llama_diffusion_ctx();
        ctx->params = params;
        ctx->vae = nullptr;
        ctx->text_encoder = nullptr;
        ctx->text_encoder_2 = nullptr;
        ctx->text_encoder_3 = nullptr;
        ctx->unet = nullptr;
        ctx->dit = nullptr;
        ctx->dit_2 = nullptr;
        ctx->moe_boundary_timestep = 0;
        ctx->scheduler = nullptr;
        ctx->vlm_model = nullptr;
        ctx->vlm_ctx = nullptr;
        ctx->mmproj = nullptr;
        ctx->tokenizer = nullptr;
        ctx->rng_seeded = false;
        ctx->is_ready = false;
        ctx->has_cached_uncond = false;
        ctx->uncond_cache_step = -1;
        ctx->progress_callback = params.progress_callback;
        ctx->progress_callback_user_data = params.progress_callback_user_data;
        ctx->memory_params = params.memory;

        // Load DiT
        fprintf(stderr, "%s: loading HunyuanVideo DiT from '%s'\n", __func__, path);
        ctx->dit = llama_dit_load_with_params(path,
            llama_dit_default_params(LLAMA_DIT_HUNYUAN_VIDEO));
        if (ctx->dit) {
            fprintf(stderr, "%s: DiT loaded successfully\n", __func__);
        } else {
            fprintf(stderr, "%s: warning: failed to load DiT\n", __func__);
        }

        // Look for VAE and T5 in the same directory
        std::string dir = get_directory(path_str);

        // Load VAE (HunyuanVideo uses 3D causal VAE — 16 channels)
        std::vector<std::string> vae_candidates = {
            dir + "/vae.gguf",
            dir + "/hunyuan-vae.gguf",
            dir + "/hunyuan_video_vae.gguf",
        };
        for (const auto & vae_path : vae_candidates) {
            FILE * f = fopen(vae_path.c_str(), "rb");
            if (f) {
                fclose(f);
                ctx->vae = llama_vae_load_with_params(vae_path.c_str(),
                    llama_vae_default_params(LLAMA_VAE_TYPE_QWEN_IMAGE));
                if (ctx->vae) {
                    fprintf(stderr, "%s: VAE loaded from '%s' (HunyuanVideo 3D causal)\n", __func__, vae_path.c_str());
                    break;
                }
            }
        }
        if (!ctx->vae) {
            fprintf(stderr, "%s: WARNING: HunyuanVideo VAE not found in %s\n", __func__, dir.c_str());
        }

        // Load T5 text encoder
        std::vector<std::string> t5_candidates = {
            dir + "/t5-xxl-encoder-Q8_0.gguf",
            dir + "/t5xxl.gguf",
            dir + "/umt5-xxl-encoder-Q8_0.gguf",
            dir + "/t5-xxl.gguf",
        };
        for (const auto & t5_path : t5_candidates) {
            FILE * f = fopen(t5_path.c_str(), "rb");
            if (f) {
                fclose(f);
                ctx->text_encoder = llama_text_encoder_load_with_params(t5_path.c_str(),
                    llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_T5_XXL));
                if (ctx->text_encoder) {
                    fprintf(stderr, "%s: T5 text encoder loaded from '%s'\n", __func__, t5_path.c_str());
                    break;
                }
            }
        }
        if (!ctx->text_encoder) {
            fprintf(stderr, "%s: WARNING: T5 text encoder not found in %s\n", __func__, dir.c_str());
        }

        // Create scheduler (Flow Matching)
        struct llama_scheduler_params sched_params = llama_scheduler_default_params();
        sched_params.scheduler_type = params.scheduler_type;
        sched_params.prediction_type = params.prediction_type;
        sched_params.sigma_schedule = params.sigma_schedule;
        ctx->scheduler = llama_scheduler_create(sched_params);

        ctx->is_ready = (ctx->dit != nullptr && ctx->vae != nullptr &&
                         ctx->text_encoder != nullptr && ctx->scheduler != nullptr);

        if (!ctx->is_ready) {
            fprintf(stderr, "\n%s: WARNING: Some HunyuanVideo components missing or failed to load\n\n", __func__);
        } else {
            fprintf(stderr, "\n%s: HunyuanVideo pipeline ready for inference\n\n", __func__);
        }

        return ctx;
    }

    // For SD3/SD3.5 models, load DiT + VAE + T5 text encoder
    if (params.type == LLAMA_DIFFUSION_SD3_MEDIUM ||
        params.type == LLAMA_DIFFUSION_SD3_LARGE ||
        params.type == LLAMA_DIFFUSION_SD35_MEDIUM ||
        params.type == LLAMA_DIFFUSION_SD35_LARGE ||
        params.type == LLAMA_DIFFUSION_SD35_LARGE_TURBO) {
        std::string path_str(path);
        fprintf(stderr, "%s: detected SD3/SD3.5 model from '%s'\n", __func__, path);

        params.unified_model_path = strdup(path);

        struct llama_diffusion_ctx * ctx = new llama_diffusion_ctx();
        ctx->params = params;
        ctx->vae = nullptr;
        ctx->text_encoder = nullptr;
        ctx->text_encoder_2 = nullptr;
        ctx->text_encoder_3 = nullptr;
        ctx->unet = nullptr;
        ctx->dit = nullptr;
        ctx->dit_2 = nullptr;
        ctx->moe_boundary_timestep = 0;
        ctx->scheduler = nullptr;
        ctx->vlm_model = nullptr;
        ctx->vlm_ctx = nullptr;
        ctx->mmproj = nullptr;
        ctx->tokenizer = nullptr;
        ctx->rng_seeded = false;
        ctx->is_ready = false;
        ctx->has_cached_uncond = false;
        ctx->uncond_cache_step = -1;
        ctx->progress_callback = params.progress_callback;
        ctx->progress_callback_user_data = params.progress_callback_user_data;
        ctx->memory_params = params.memory;

        // Load DiT
        enum llama_dit_type dit_type;
        if (params.type == LLAMA_DIFFUSION_SD35_MEDIUM) {
            dit_type = LLAMA_DIT_SD35_MEDIUM;
        } else if (params.type == LLAMA_DIFFUSION_SD35_LARGE) {
            dit_type = LLAMA_DIT_SD35_LARGE;
        } else if (params.type == LLAMA_DIFFUSION_SD35_LARGE_TURBO) {
            dit_type = LLAMA_DIT_SD35_LARGE_TURBO;
        } else if (params.type == LLAMA_DIFFUSION_SD3_LARGE) {
            dit_type = LLAMA_DIT_SD3_LARGE;
        } else {
            dit_type = LLAMA_DIT_SD3_MEDIUM;
        }
        fprintf(stderr, "%s: loading SD3/SD3.5 DiT from '%s'\n", __func__, path);
        ctx->dit = llama_dit_load_with_params(path,
            llama_dit_default_params(dit_type));
        if (ctx->dit) {
            fprintf(stderr, "%s: DiT loaded successfully\n", __func__);
        } else {
            fprintf(stderr, "%s: warning: failed to load DiT\n", __func__);
        }

        // Check if the unified file contains VAE/T5/CLIP components
        // (e.g., auto-converted sd.cpp GGUFs have all components in one file)
        struct llama_diffusion_model_info comp_info = llama_diffusion_get_info(path);

        // Load VAE (SD3 uses 16-channel VAE)
        // Try the unified file first, then fall back to separate files in the directory
        if (comp_info.has_vae) {
            ctx->vae = llama_vae_load_with_params(path,
                llama_vae_default_params(LLAMA_VAE_TYPE_SD3));
            if (ctx->vae) {
                fprintf(stderr, "%s: VAE loaded from unified file '%s' (SD3 16-channel)\n", __func__, path);
            }
        }
        if (!ctx->vae) {
            std::string dir = get_directory(path_str);
            std::vector<std::string> vae_candidates = {
                dir + "/vae.gguf",
                dir + "/sd3-vae.gguf",
                dir + "/sdxl-vae.gguf",
            };
            for (const auto & vae_path : vae_candidates) {
                FILE * f = fopen(vae_path.c_str(), "rb");
                if (f) {
                    fclose(f);
                    ctx->vae = llama_vae_load_with_params(vae_path.c_str(),
                        llama_vae_default_params(LLAMA_VAE_TYPE_SD3));
                    if (ctx->vae) {
                        fprintf(stderr, "%s: VAE loaded from '%s' (SD3 16-channel)\n", __func__, vae_path.c_str());
                        break;
                    }
                }
            }
        }
        if (!ctx->vae) {
            fprintf(stderr, "%s: WARNING: SD3 VAE not found\n", __func__);
        }

        // Load T5 text encoder
        // Try the unified file first (CLIP text encoder mapped as T5 for SD3)
        if (comp_info.has_text_encoder) {
            ctx->text_encoder = llama_text_encoder_load_with_params(path,
                llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_T5_XXL));
            if (ctx->text_encoder) {
                fprintf(stderr, "%s: T5 text encoder loaded from unified file '%s'\n", __func__, path);
            }
        }
        if (!ctx->text_encoder) {
            std::string dir = get_directory(path_str);
            std::vector<std::string> t5_candidates;

            // Check for T5 extracted from sd.cpp auto-conversion first
            // The T5 GGUF is at <original_path>.t5.gguf where original = path minus ".llama.gguf"
            {
                size_t sal_pos = path_str.rfind(".llama.gguf");
                if (sal_pos != std::string::npos) {
                    std::string t5_extracted = path_str.substr(0, sal_pos) + ".t5.gguf";
                    t5_candidates.push_back(t5_extracted);
                }
            }

            // Standard T5 encoder GGUF candidates in same directory
            t5_candidates.push_back(dir + "/t5-v1_1-xxl-encoder-Q8_0.gguf");
            t5_candidates.push_back(dir + "/t5-xxl-encoder-Q8_0.gguf");
            t5_candidates.push_back(dir + "/t5xxl.gguf");
            t5_candidates.push_back(dir + "/umt5-xxl-encoder-Q8_0.gguf");
            t5_candidates.push_back(dir + "/t5-xxl.gguf");

            // Also search subdirectories (models may be organized in subdirs)
            {
                const char * t5_names[] = {
                    "t5-v1_1-xxl-encoder-Q8_0.gguf",
                    "t5-xxl-encoder-Q8_0.gguf",
                    "t5xxl.gguf",
                    "umt5-xxl-encoder-Q8_0.gguf",
                    "t5-xxl.gguf",
                };
                std::error_code ec;
                for (const auto & entry : std::filesystem::directory_iterator(dir, ec)) {
                    if (!entry.is_directory(ec)) continue;
                    for (const auto & name : t5_names) {
                        t5_candidates.push_back(entry.path().string() + "/" + name);
                    }
                }

                // Also search parent directory (model may be in a subdir of models root)
                std::string parent_dir = std::filesystem::path(dir).parent_path().string();
                if (parent_dir != dir) {
                    for (const auto & name : t5_names) {
                        t5_candidates.push_back(parent_dir + "/" + name);
                    }
                    // And parent's subdirectories
                    for (const auto & entry : std::filesystem::directory_iterator(parent_dir, ec)) {
                        if (!entry.is_directory(ec)) continue;
                        if (entry.path().string() == dir) continue; // skip self
                        for (const auto & name : t5_names) {
                            t5_candidates.push_back(entry.path().string() + "/" + name);
                        }
                    }
                }
            }

            for (const auto & t5_path : t5_candidates) {
                FILE * f = fopen(t5_path.c_str(), "rb");
                if (f) {
                    fclose(f);
                    ctx->text_encoder = llama_text_encoder_load_with_params(t5_path.c_str(),
                        llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_T5_XXL));
                    if (ctx->text_encoder) {
                        fprintf(stderr, "%s: T5 text encoder loaded from '%s'\n", __func__, t5_path.c_str());
                        break;
                    }
                }
            }
        }
        if (!ctx->text_encoder) {
            fprintf(stderr, "%s: WARNING: T5 text encoder not found\n", __func__);
        }

        // Load CLIP-L secondary text encoder for pooled embeddings
        if (comp_info.has_text_encoder_2) {
            ctx->text_encoder_2 = llama_text_encoder_load_with_params(path,
                llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_CLIP_L));
            if (ctx->text_encoder_2) {
                fprintf(stderr, "%s: CLIP-L text encoder loaded from unified file '%s'\n", __func__, path);
            }
        }
        if (!ctx->text_encoder_2) {
            std::string dir = get_directory(path_str);
            const char * clip_names[] = {
                "clip-l.gguf",
                "clip_l.gguf",
                "sd3-clip-l.gguf",
            };
            std::vector<std::string> clip_candidates;
            for (const auto & name : clip_names) {
                clip_candidates.push_back(dir + "/" + name);
            }

            // Also search subdirectories and parent directory
            {
                std::error_code ec;
                for (const auto & entry : std::filesystem::directory_iterator(dir, ec)) {
                    if (!entry.is_directory(ec)) continue;
                    for (const auto & name : clip_names) {
                        clip_candidates.push_back(entry.path().string() + "/" + name);
                    }
                }

                std::string parent_dir = std::filesystem::path(dir).parent_path().string();
                if (parent_dir != dir) {
                    for (const auto & name : clip_names) {
                        clip_candidates.push_back(parent_dir + "/" + name);
                    }
                    for (const auto & entry : std::filesystem::directory_iterator(parent_dir, ec)) {
                        if (!entry.is_directory(ec)) continue;
                        if (entry.path().string() == dir) continue;
                        for (const auto & name : clip_names) {
                            clip_candidates.push_back(entry.path().string() + "/" + name);
                        }
                    }
                }
            }

            for (const auto & clip_path : clip_candidates) {
                FILE * f = fopen(clip_path.c_str(), "rb");
                if (f) {
                    fclose(f);
                    ctx->text_encoder_2 = llama_text_encoder_load_with_params(clip_path.c_str(),
                        llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_CLIP_L));
                    if (ctx->text_encoder_2) {
                        fprintf(stderr, "%s: CLIP-L text encoder loaded from '%s'\n", __func__, clip_path.c_str());
                        break;
                    }
                }
            }
        }

        // Load CLIP-G (text_encoder_3) for full 2048d pooled embeddings
        {
            std::string dir = get_directory(path_str);
            const char * clip_g_names[] = {
                "clip-g.gguf",
                "clip_g.gguf",
                "sd3-clip-g.gguf",
            };
            std::vector<std::string> clip_g_candidates;
            for (const auto & name : clip_g_names) {
                clip_g_candidates.push_back(dir + "/" + name);
            }
            // Search subdirectories and parent directory
            {
                std::error_code ec;
                for (const auto & entry : std::filesystem::directory_iterator(dir, ec)) {
                    if (!entry.is_directory(ec)) continue;
                    for (const auto & name : clip_g_names) {
                        clip_g_candidates.push_back(entry.path().string() + "/" + name);
                    }
                }
                std::string parent_dir = std::filesystem::path(dir).parent_path().string();
                if (parent_dir != dir) {
                    for (const auto & name : clip_g_names) {
                        clip_g_candidates.push_back(parent_dir + "/" + name);
                    }
                    for (const auto & entry : std::filesystem::directory_iterator(parent_dir, ec)) {
                        if (!entry.is_directory(ec)) continue;
                        if (entry.path().string() == dir) continue;
                        for (const auto & name : clip_g_names) {
                            clip_g_candidates.push_back(entry.path().string() + "/" + name);
                        }
                    }
                }
            }
            for (const auto & clip_g_path : clip_g_candidates) {
                FILE * f = fopen(clip_g_path.c_str(), "rb");
                if (f) {
                    fclose(f);
                    ctx->text_encoder_3 = llama_text_encoder_load_with_params(clip_g_path.c_str(),
                        llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_CLIP_G));
                    if (ctx->text_encoder_3) {
                        fprintf(stderr, "%s: CLIP-G text encoder loaded from '%s'\n", __func__, clip_g_path.c_str());
                        break;
                    }
                }
            }
        }

        // Load CLIP tokenizer for pooled embedding encoding
        ctx->tokenizer = nullptr;
        if (params.vocab_path && params.merges_path) {
            struct llama_clip_tokenizer_params tok_params = llama_clip_tokenizer_default_params();
            tok_params.vocab_path = params.vocab_path;
            tok_params.merges_path = params.merges_path;
            ctx->tokenizer = llama_clip_tokenizer_create(tok_params);
        }
        if (!ctx->tokenizer) {
            ctx->tokenizer = llama_clip_tokenizer_from_gguf(path);
        }
        // Auto-discover tokenizer files next to the model
        if (!ctx->tokenizer) {
            std::string dir = get_directory(path_str);
            std::vector<std::pair<std::string, std::string>> tok_candidates = {
                {dir + "/clip-vocab.json",  dir + "/clip-merges.txt"},
                {dir + "/vocab.json",       dir + "/merges.txt"},
            };
            // Also search subdirectories
            std::error_code ec;
            for (const auto & entry : std::filesystem::directory_iterator(dir, ec)) {
                if (!entry.is_directory(ec)) continue;
                std::string subdir = entry.path().string();
                tok_candidates.push_back({subdir + "/vocab.json", subdir + "/merges.txt"});
            }
            // And parent directory + its subdirectories
            std::string parent_dir = std::filesystem::path(dir).parent_path().string();
            if (parent_dir != dir) {
                tok_candidates.push_back({parent_dir + "/vocab.json", parent_dir + "/merges.txt"});
                for (const auto & entry : std::filesystem::directory_iterator(parent_dir, ec)) {
                    if (!entry.is_directory(ec)) continue;
                    std::string subdir = entry.path().string();
                    tok_candidates.push_back({subdir + "/vocab.json", subdir + "/merges.txt"});
                }
            }
            for (const auto & [vocab, merges] : tok_candidates) {
                if (access(vocab.c_str(), R_OK) == 0 && access(merges.c_str(), R_OK) == 0) {
                    struct llama_clip_tokenizer_params tok_params = llama_clip_tokenizer_default_params();
                    tok_params.vocab_path = vocab.c_str();
                    tok_params.merges_path = merges.c_str();
                    ctx->tokenizer = llama_clip_tokenizer_create(tok_params);
                    if (ctx->tokenizer) {
                        fprintf(stderr, "%s: loaded CLIP tokenizer from %s\n", __func__, vocab.c_str());
                        break;
                    }
                }
            }
        }
        if (!ctx->tokenizer && (ctx->text_encoder_2 || ctx->text_encoder_3)) {
            fprintf(stderr, "%s: WARNING: CLIP encoder loaded but no tokenizer found\n", __func__);
            fprintf(stderr, "%s: provide --vocab and --merges flags, or place vocab.json + merges.txt next to model\n", __func__);
        }

        // Create scheduler (Flow Matching)
        struct llama_scheduler_params sched_params = llama_scheduler_default_params();
        sched_params.scheduler_type = params.scheduler_type;
        sched_params.prediction_type = params.prediction_type;
        sched_params.sigma_schedule = params.sigma_schedule;
        ctx->scheduler = llama_scheduler_create(sched_params);

        // SD3 requires DiT + VAE + scheduler. Text encoder is optional (zero-filled embeddings used without it).
        ctx->is_ready = (ctx->dit != nullptr && ctx->vae != nullptr && ctx->scheduler != nullptr);

        if (!ctx->is_ready) {
            fprintf(stderr, "\n%s: WARNING: Some SD3 components missing or failed to load\n\n", __func__);
        } else {
            if (!ctx->text_encoder) {
                fprintf(stderr, "\n%s: SD3 pipeline ready (no text encoder — will use zero-filled embeddings)\n\n", __func__);
            } else {
                fprintf(stderr, "\n%s: SD3 pipeline ready for inference\n\n", __func__);
            }
        }

        return ctx;
    }

    // For Kolors models, load SDXL U-Net + SDXL VAE + ChatGLM3 text encoder
    if (params.type == LLAMA_DIFFUSION_KOLORS) {
        std::string path_str(path);
        fprintf(stderr, "%s: detected Kolors model from '%s'\n", __func__, path);

        params.unified_model_path = strdup(path);

        struct llama_diffusion_ctx * ctx = new llama_diffusion_ctx();
        ctx->params = params;
        ctx->vae = nullptr;
        ctx->text_encoder = nullptr;
        ctx->text_encoder_2 = nullptr;
        ctx->text_encoder_3 = nullptr;
        ctx->unet = nullptr;
        ctx->dit = nullptr;
        ctx->dit_2 = nullptr;
        ctx->moe_boundary_timestep = 0;
        ctx->scheduler = nullptr;
        ctx->vlm_model = nullptr;
        ctx->vlm_ctx = nullptr;
        ctx->mmproj = nullptr;
        ctx->tokenizer = nullptr;
        ctx->rng_seeded = false;
        ctx->is_ready = false;
        ctx->has_cached_uncond = false;
        ctx->uncond_cache_step = -1;
        ctx->dpm_has_prev = false;
        ctx->dpm_prev_lambda = 0.0f;
        ctx->progress_callback = params.progress_callback;
        ctx->progress_callback_user_data = params.progress_callback_user_data;
        ctx->memory_params = params.memory;

        // Load U-Net
        fprintf(stderr, "%s: loading Kolors U-Net from '%s'\n", __func__, path);
        ctx->unet = llama_unet_load_with_params(path,
            llama_unet_default_params(LLAMA_UNET_KOLORS));
        if (ctx->unet) {
            fprintf(stderr, "%s: Kolors U-Net loaded successfully\n", __func__);
        } else {
            fprintf(stderr, "%s: warning: failed to load Kolors U-Net\n", __func__);
        }

        // Look for VAE and text encoder in the same directory
        std::string dir = get_directory(path_str);

        // Load SDXL VAE
        std::vector<std::string> vae_candidates = {
            dir + "/sdxl-vae.gguf",
            dir + "/vae.gguf",
            dir + "/sdxl_vae.gguf",
        };
        for (const auto & vae_path : vae_candidates) {
            FILE * f = fopen(vae_path.c_str(), "rb");
            if (f) {
                fclose(f);
                struct llama_vae_params vae_params = llama_vae_default_params(LLAMA_VAE_TYPE_SDXL);
                ctx->vae = llama_vae_load_with_params(vae_path.c_str(), vae_params);
                if (ctx->vae) {
                    fprintf(stderr, "%s: SDXL VAE loaded from '%s'\n", __func__, vae_path.c_str());
                    break;
                }
            }
        }
        if (!ctx->vae) {
            fprintf(stderr, "%s: WARNING: SDXL VAE not found in %s\n", __func__, dir.c_str());
        }

        // Load ChatGLM3-6B text encoder (decoder-only LLM, via llama.cpp path)
        std::vector<std::string> te_candidates = {
            dir + "/chatglm3-6b-Q8_0.gguf",
            dir + "/chatglm3-6b.gguf",
            dir + "/chatglm3.gguf",
            dir + "/text_encoder.gguf",
        };
        for (const auto & te_path : te_candidates) {
            FILE * f = fopen(te_path.c_str(), "rb");
            if (f) {
                fclose(f);
                struct llama_model_params model_params = llama_model_default_params();
                model_params.n_gpu_layers = 99;
                ctx->vlm_model = llama_model_load_from_file(te_path.c_str(), model_params);
                if (ctx->vlm_model) {
                    struct llama_context_params ctx_params = llama_context_default_params();
                    ctx_params.n_ctx = 256;    // Kolors default max context
                    ctx_params.n_batch = 256;
                    ctx_params.embeddings = true;
                    ctx_params.pooling_type = LLAMA_POOLING_TYPE_NONE;
                    ctx->vlm_ctx = llama_init_from_model(ctx->vlm_model, ctx_params);
                    if (ctx->vlm_ctx) {
                        fprintf(stderr, "%s: ChatGLM3 text encoder loaded from '%s'\n", __func__, te_path.c_str());
                        break;
                    } else {
                        llama_model_free(ctx->vlm_model);
                        ctx->vlm_model = nullptr;
                    }
                }
            }
        }
        if (!ctx->vlm_model) {
            fprintf(stderr, "%s: WARNING: ChatGLM3 text encoder not found in %s\n", __func__, dir.c_str());
        }

        // Create scheduler (Euler, epsilon prediction)
        struct llama_scheduler_params sched_params = llama_scheduler_default_params();
        sched_params.scheduler_type = params.scheduler_type;
        sched_params.prediction_type = params.prediction_type;
        sched_params.sigma_schedule = params.sigma_schedule;
        ctx->scheduler = llama_scheduler_create(sched_params);

        ctx->is_ready = (ctx->unet != nullptr && ctx->scheduler != nullptr);

        if (!ctx->is_ready) {
            fprintf(stderr, "\n%s: WARNING: Some Kolors components missing or failed to load\n\n", __func__);
        } else {
            fprintf(stderr, "\n%s: Kolors pipeline ready for inference\n\n", __func__);
        }

        return ctx;
    }

    // For Sana models, load DiT + DC-AE VAE + Gemma-2-2B text encoder
    if (params.type == LLAMA_DIFFUSION_SANA) {
        std::string path_str(path);
        fprintf(stderr, "%s: detected Sana model from '%s'\n", __func__, path);

        params.unified_model_path = strdup(path);

        struct llama_diffusion_ctx * ctx = new llama_diffusion_ctx();
        ctx->params = params;
        ctx->vae = nullptr;
        ctx->text_encoder = nullptr;
        ctx->text_encoder_2 = nullptr;
        ctx->text_encoder_3 = nullptr;
        ctx->unet = nullptr;
        ctx->dit = nullptr;
        ctx->dit_2 = nullptr;
        ctx->moe_boundary_timestep = 0;
        ctx->scheduler = nullptr;
        ctx->vlm_model = nullptr;
        ctx->vlm_ctx = nullptr;
        ctx->mmproj = nullptr;
        ctx->tokenizer = nullptr;
        ctx->rng_seeded = false;
        ctx->is_ready = false;
        ctx->has_cached_uncond = false;
        ctx->uncond_cache_step = -1;
        ctx->dpm_has_prev = false;
        ctx->dpm_prev_lambda = 0.0f;
        ctx->progress_callback = params.progress_callback;
        ctx->progress_callback_user_data = params.progress_callback_user_data;
        ctx->memory_params = params.memory;

        // Load DiT
        fprintf(stderr, "%s: loading Sana DiT from '%s'\n", __func__, path);
        ctx->dit = llama_dit_load_with_params(path,
            llama_dit_default_params(LLAMA_DIT_SANA));
        if (ctx->dit) {
            fprintf(stderr, "%s: DiT loaded successfully\n", __func__);
        } else {
            fprintf(stderr, "%s: warning: failed to load DiT\n", __func__);
        }

        // Look for VAE and text encoder in the same directory
        std::string dir = get_directory(path_str);

        // Load DC-AE VAE
        std::vector<std::string> vae_candidates = {
            dir + "/dc-ae-f32c32-sana.gguf",
            dir + "/dcae-vae.gguf",
            dir + "/vae.gguf",
        };
        for (const auto & vae_path : vae_candidates) {
            FILE * f = fopen(vae_path.c_str(), "rb");
            if (f) {
                fclose(f);
                // DC-AE VAE: 32x compression, 32 latent channels, scaling_factor=0.41407
                struct llama_vae_params vae_params = llama_vae_default_params(LLAMA_VAE_TYPE_DCAE);
                ctx->vae = llama_vae_load_with_params(vae_path.c_str(), vae_params);
                if (ctx->vae) {
                    fprintf(stderr, "%s: DC-AE VAE loaded from '%s'\n", __func__, vae_path.c_str());
                    break;
                }
            }
        }
        if (!ctx->vae) {
            fprintf(stderr, "%s: WARNING: DC-AE VAE not found in %s\n", __func__, dir.c_str());
        }

        // Load Gemma-2-2B text encoder (decoder-only LLM, via llama.cpp path)
        std::vector<std::string> te_candidates = {
            dir + "/gemma-2-2b-it-Q8_0.gguf",
            dir + "/gemma-2-2b-Q8_0.gguf",
            dir + "/gemma-2b.gguf",
            dir + "/text_encoder.gguf",
        };
        for (const auto & te_path : te_candidates) {
            FILE * f = fopen(te_path.c_str(), "rb");
            if (f) {
                fclose(f);
                // Load Gemma-2-2B as VLM text encoder (like Qwen2.5-VL for Qwen-Image)
                struct llama_model_params model_params = llama_model_default_params();
                model_params.n_gpu_layers = 99;
                ctx->vlm_model = llama_model_load_from_file(te_path.c_str(), model_params);
                if (ctx->vlm_model) {
                    struct llama_context_params ctx_params = llama_context_default_params();
                    ctx_params.n_ctx = 300;    // Sana default max context
                    ctx_params.n_batch = 300;
                    ctx_params.embeddings = true;
                    ctx_params.pooling_type = LLAMA_POOLING_TYPE_NONE;
                    ctx->vlm_ctx = llama_init_from_model(ctx->vlm_model, ctx_params);
                    if (ctx->vlm_ctx) {
                        fprintf(stderr, "%s: Gemma-2-2B text encoder loaded from '%s'\n", __func__, te_path.c_str());
                        break;
                    } else {
                        llama_model_free(ctx->vlm_model);
                        ctx->vlm_model = nullptr;
                    }
                }
            }
        }
        if (!ctx->vlm_model) {
            fprintf(stderr, "%s: WARNING: Gemma-2-2B text encoder not found in %s\n", __func__, dir.c_str());
        }

        // Create scheduler (flow matching with shift=3.0)
        struct llama_scheduler_params sched_params = llama_scheduler_default_params();
        sched_params.scheduler_type = params.scheduler_type;
        sched_params.prediction_type = params.prediction_type;
        sched_params.sigma_schedule = params.sigma_schedule;
        sched_params.shift = 3.0f;
        ctx->scheduler = llama_scheduler_create(sched_params);

        ctx->is_ready = (ctx->dit != nullptr && ctx->scheduler != nullptr);
        // VAE and text encoder are optional for partial testing

        if (!ctx->is_ready) {
            fprintf(stderr, "\n%s: WARNING: Some Sana components missing or failed to load\n\n", __func__);
        } else {
            fprintf(stderr, "\n%s: Sana pipeline ready for inference\n\n", __func__);
        }

        return ctx;
    }

    // Store unified path for lazy loading
    params.unified_model_path = strdup(path);

    // For unified single-file models (all components in one GGUF),
    // set component paths to point to the same file so each loader
    // can extract its tensors by prefix.
    struct llama_diffusion_model_info info = llama_diffusion_get_info(path);
    fprintf(stderr, "%s: model info: has_vae=%d has_unet=%d has_dit=%d has_te=%d has_te2=%d\n",
            __func__, info.has_vae, info.has_unet, info.has_dit,
            info.has_text_encoder, info.has_text_encoder_2);
    if (info.has_vae && !params.vae_path) {
        params.vae_path = strdup(path);
    }
    if (info.has_unet && !params.unet_path) {
        params.unet_path = strdup(path);
    }
    if (info.has_dit && !params.unet_path) {
        params.unet_path = strdup(path);  // DiT uses unet_path in create()
    }
    if (info.has_text_encoder && !params.text_encoder_path) {
        params.text_encoder_path = strdup(path);
    }
    if (info.has_text_encoder_2 && !params.text_encoder_2_path) {
        params.text_encoder_2_path = strdup(path);
    }

    // Auto-discover companion files (VAE, text encoder) for standalone DiT GGUFs
    // (e.g. unsloth FLUX Klein has DiT only — VAE and T5 are separate files)
    if ((info.has_dit || info.has_unet) && (!params.vae_path || !params.text_encoder_path ||
                                            (params.type == LLAMA_DIFFUSION_SDXL && !params.text_encoder_2_path))) {
        std::string model_dir = get_directory(std::string(path));

        // Build search directories: model's dir + common locations
        std::vector<std::string> search_dirs = { model_dir };

        // Add HF cache directory
        const char * cache_env = std::getenv("LLAMA_CACHE");
        if (!cache_env) cache_env = std::getenv("LLAMA_CACHE");
        std::string cache_dir;
        if (cache_env) {
            cache_dir = std::string(cache_env) + "/";
        } else {
            const char * home = std::getenv("HOME");
            if (home) {
                cache_dir = std::string(home) + "/.cache/llama/";
            }
        }
        if (!cache_dir.empty() && cache_dir != model_dir + "/") {
            search_dirs.push_back(cache_dir);
        }
        // Also check /var/cache/llama/hf/ (common server location)
        if (model_dir != "/var/cache/llama/hf") {
            search_dirs.push_back("/var/cache/llama/hf");
        }

        bool is_flux_type = (params.type == LLAMA_DIFFUSION_FLUX ||
                             params.type == LLAMA_DIFFUSION_FLUX2_DEV ||
                             params.type == LLAMA_DIFFUSION_FLUX2_KLEIN ||
                             params.type == LLAMA_DIFFUSION_FLUX_KONTEXT ||
                             params.type == LLAMA_DIFFUSION_CHROMA ||
                             params.type == LLAMA_DIFFUSION_Z_IMAGE);
        bool is_sd3_type = (params.type == LLAMA_DIFFUSION_SD3_MEDIUM ||
                            params.type == LLAMA_DIFFUSION_SD3_LARGE ||
                            params.type == LLAMA_DIFFUSION_SD35_MEDIUM ||
                            params.type == LLAMA_DIFFUSION_SD35_LARGE ||
                            params.type == LLAMA_DIFFUSION_SD35_LARGE_TURBO);

        // Discover VAE
        if (!params.vae_path) {
            std::vector<std::string> vae_names;
            if (is_flux_type) {
                vae_names = {"flux-vae.gguf", "ae-f16.gguf", "ae.gguf", "vae.gguf"};
            } else if (is_sd3_type) {
                vae_names = {"sd3-vae.gguf", "sdxl-vae.gguf", "vae.gguf"};
            } else {
                vae_names = {"vae.gguf", "sdxl-vae.gguf", "sd15-vae-f16.gguf"};
            }
            for (const auto & dir : search_dirs) {
                for (const auto & name : vae_names) {
                    std::string candidate = dir + "/" + name;
                    if (file_exists(candidate)) {
                        fprintf(stderr, "%s: discovered companion VAE at '%s'\n", __func__, candidate.c_str());
                        params.vae_path = strdup(candidate.c_str());
                        break;
                    }
                }
                if (params.vae_path) break;
            }
        }

        // Discover text encoder (T5-XXL for FLUX/SD3, UMT5 for Wan)
        if (!params.text_encoder_path) {
            std::vector<std::string> te_names;
            if (is_flux_type || is_sd3_type) {
                te_names = {
                    "t5-v1_1-xxl-encoder-Q8_0.gguf",
                    "t5-v1_1-xxl-encoder-Q4_K_M.gguf",
                    "t5-v1_1-xxl-encoder-F16.gguf",
                    "t5xxl.gguf",
                    "t5-xxl-encoder-Q8_0.gguf",
                };
            } else if (params.type == LLAMA_DIFFUSION_SDXL) {
                te_names = {"text_encoder.gguf", "clip-l.gguf", "clip_l.gguf"};
            } else {
                te_names = {
                    "umt5-xxl-encoder-Q8_0.gguf",
                    "t5-v1_1-xxl-encoder-Q8_0.gguf",
                    "t5xxl.gguf",
                };
            }
            // Also search for HF-cache mangled names (e.g. city96_t5-v1_1-xxl-encoder-gguf_t5-v1_1-xxl-encoder-Q8_0.gguf)
            std::vector<std::string> te_cache_patterns = {
                "city96_t5-v1_1-xxl-encoder-gguf_t5-v1_1-xxl-encoder-Q8_0.gguf",
                "city96_umt5-xxl-encoder-gguf_umt5-xxl-encoder-Q8_0.gguf",
                "t5-v1_1-xxl-encoder-gguf_t5-v1_1-xxl-encoder-Q8_0.gguf",
            };
            for (const auto & dir : search_dirs) {
                for (const auto & name : te_names) {
                    std::string candidate = dir + "/" + name;
                    if (file_exists(candidate)) {
                        fprintf(stderr, "%s: discovered companion text encoder at '%s'\n", __func__, candidate.c_str());
                        params.text_encoder_path = strdup(candidate.c_str());
                        break;
                    }
                }
                if (params.text_encoder_path) break;
                // Try cache-mangled names
                for (const auto & name : te_cache_patterns) {
                    std::string candidate = dir + "/" + name;
                    if (file_exists(candidate)) {
                        fprintf(stderr, "%s: discovered companion text encoder at '%s'\n", __func__, candidate.c_str());
                        params.text_encoder_path = strdup(candidate.c_str());
                        break;
                    }
                }
                if (params.text_encoder_path) break;
            }
        }

        if (params.type == LLAMA_DIFFUSION_SDXL && !params.text_encoder_2_path) {
            for (const auto & dir : search_dirs) {
                for (const char * name : {"text_encoder_2.gguf", "clip-g.gguf", "clip_g.gguf"}) {
                    std::string candidate = dir + "/" + name;
                    if (file_exists(candidate)) { params.text_encoder_2_path = strdup(candidate.c_str()); break; }
                }
                if (params.text_encoder_2_path) break;
            }
        }
    }

    fprintf(stderr, "%s: component paths: vae=%s unet=%s te=%s\n",
            __func__,
            params.vae_path ? params.vae_path : "(null)",
            params.unet_path ? params.unet_path : "(null)",
            params.text_encoder_path ? params.text_encoder_path : "(null)");

    // Create context (components loaded lazily)
    return llama_diffusion_create(params);
}

void llama_diffusion_set_progress_callback(
    struct llama_diffusion_ctx * ctx,
    llama_diffusion_progress_callback callback,
    void * user_data
) {
    if (!ctx) return;
    ctx->progress_callback = callback;
    ctx->progress_callback_user_data = user_data;
}

void llama_diffusion_cancel(struct llama_diffusion_ctx * ctx) {
    if (ctx) {
        ctx->cancel_requested.store(true);
    }
}

void llama_diffusion_set_preview_callback(
    struct llama_diffusion_ctx * ctx,
    llama_diffusion_preview_callback callback,
    void * user_data,
    struct llama_taesd_ctx * taesd,
    int preview_interval
) {
    if (!ctx) return;
    ctx->preview_callback = callback;
    ctx->preview_callback_user_data = user_data;
    ctx->preview_taesd = taesd;
    ctx->preview_interval = preview_interval;
}

void llama_diffusion_set_control_image(
    struct llama_diffusion_ctx * ctx,
    const struct llama_image * image
) {
    if (!ctx) return;

    // Free existing control image
    if (ctx->control_image) {
        llama_image_free(ctx->control_image);
        ctx->control_image = nullptr;
    }

    if (image && image->data) {
        // Copy the image
        size_t data_size = (size_t)image->width * image->height * image->channels;
        ctx->control_image = new llama_image();
        ctx->control_image->width = image->width;
        ctx->control_image->height = image->height;
        ctx->control_image->channels = image->channels;
        ctx->control_image->format = image->format;
        ctx->control_image->data = (unsigned char *)malloc(data_size);
        memcpy(ctx->control_image->data, image->data, data_size);
    }
}

int llama_diffusion_set_ip_image_embed(
    struct llama_diffusion_ctx * ctx,
    const float * embed_data, int embed_dim, int n_tokens
) {
    if (!ctx || !embed_data) {
        return -1;
    }
    if (!ctx->ip_adapter) {
        fprintf(stderr, "%s: IP-Adapter not loaded\n", __func__);
        return -1;
    }

    // Free previous features
    if (ctx->ip_features) {
        llama_ip_adapter_features_free(ctx->ip_features);
        ctx->ip_features = nullptr;
    }

    // Compute new features from CLIP image embedding
    ctx->ip_features = llama_ip_adapter_compute(ctx->ip_adapter, embed_data, embed_dim, n_tokens);
    if (!ctx->ip_features) {
        fprintf(stderr, "%s: failed to compute IP-Adapter features\n", __func__);
        return -1;
    }

    fprintf(stderr, "%s: IP-Adapter features computed (%d layers, %d tokens, dim=%d)\n",
        __func__, ctx->ip_features->n_layers, ctx->ip_features->n_image_tokens,
        ctx->ip_features->cross_attn_dim);
    return 0;
}

//
// Memory optimization configuration
//

void llama_diffusion_set_memory_params(
    struct llama_diffusion_ctx * ctx,
    struct llama_memory_params params
) {
    if (!ctx) return;
    ctx->memory_params = params;
    ctx->params.memory = params;
}

struct llama_memory_params llama_diffusion_get_memory_params(
    const struct llama_diffusion_ctx * ctx
) {
    if (!ctx) {
        return llama_memory_default_params();
    }
    return ctx->memory_params;
}

//
// Simplified memory options interface
//

struct llama_diffusion_memory_options llama_diffusion_default_memory_options(void) {
    struct llama_diffusion_memory_options options = {};
    options.vae_tiling = false;
    options.vae_tile_size = 512;
    options.attention_slice_size = 0;
    options.cpu_offload = false;
    return options;
}

void llama_diffusion_set_memory_options(
    struct llama_diffusion_ctx * ctx,
    struct llama_diffusion_memory_options options
) {
    if (!ctx) return;

    // Convert simplified options to full memory params
    struct llama_memory_params params = ctx->memory_params;
    params.vae_tile_size = options.vae_tiling ? options.vae_tile_size : 0;
    params.attention_slices = options.attention_slice_size;
    params.cpu_offload = options.cpu_offload;

    // Apply the full params
    llama_diffusion_set_memory_params(ctx, params);

    // Also update the VAE tiling if VAE is loaded
    if (ctx->vae) {
        struct llama_vae_tile_options tile_opts;
        tile_opts.enabled = options.vae_tiling;
        tile_opts.tile_size = options.vae_tile_size;
        tile_opts.tile_overlap = ctx->memory_params.vae_tile_overlap;
        llama_vae_set_tiling(ctx->vae, tile_opts);
    }

    // Also update the U-Net memory options if U-Net is loaded
    if (ctx->unet) {
        struct llama_unet_memory_options unet_opts;
        unet_opts.attention_slice_size = options.attention_slice_size;
        unet_opts.cpu_offload = options.cpu_offload;
        llama_unet_set_memory_options(ctx->unet, unet_opts);
    }
}

struct llama_diffusion_memory_options llama_diffusion_get_memory_options(
    const struct llama_diffusion_ctx * ctx
) {
    if (!ctx) {
        return llama_diffusion_default_memory_options();
    }

    struct llama_diffusion_memory_options options;
    options.vae_tiling = ctx->memory_params.vae_tile_size > 0;
    options.vae_tile_size = ctx->memory_params.vae_tile_size > 0 ?
                            ctx->memory_params.vae_tile_size : 512;
    options.attention_slice_size = ctx->memory_params.attention_slices;
    options.cpu_offload = ctx->memory_params.cpu_offload;

    return options;
}

size_t llama_diffusion_estimate_vram(
    const struct llama_diffusion_ctx * ctx,
    int width,
    int height
) {
    if (!ctx) return 0;

    // Estimate VRAM based on:
    // 1. Latent tensor size
    // 2. U-Net activations (largest contributor)
    // 3. VAE decode memory
    // 4. Text embeddings

    int vae_ds = get_vae_downscale_factor(ctx->params.type);
    int latent_width = width / vae_ds;
    int latent_height = height / vae_ds;

    // Latent tensor: channels depend on model type
    int n_latent_ch = get_latent_channels(ctx->params.type);
    size_t latent_size = latent_width * latent_height * n_latent_ch * sizeof(float);

    // U-Net peak activation estimate (very rough)
    // During inference, U-Net needs ~320 channels at full resolution
    // Plus skip connections store intermediate results
    size_t unet_estimate = latent_width * latent_height * 320 * sizeof(float) * 8;

    // VAE decode: needs to expand to full resolution
    // Peak is mid-block at reduced resolution with attention
    size_t vae_decode_estimate = 0;
    if (!ctx->memory_params.vae_tile_size) {
        // Full decode
        vae_decode_estimate = width * height * 512 * sizeof(float);
    } else {
        // Tiled decode
        int tile = ctx->memory_params.vae_tile_size;
        vae_decode_estimate = tile * tile * 512 * sizeof(float);
    }

    // Text embeddings (77 tokens, context_dim)
    size_t text_embed_size = 77 * 768 * sizeof(float) * 2;  // cond + uncond

    // Apply attention slicing reduction if enabled
    if (ctx->memory_params.attention_slices > 1) {
        unet_estimate = unet_estimate / ctx->memory_params.attention_slices;
    }

    return latent_size + unet_estimate + vae_decode_estimate + text_embed_size;
}

struct llama_memory_params llama_diffusion_auto_memory_config(
    const struct llama_diffusion_ctx * ctx,
    int width,
    int height,
    size_t available_vram_mb
) {
    if (!ctx) {
        return llama_memory_default_params();
    }

    // Convert to bytes
    size_t available_bytes = available_vram_mb * 1024 * 1024;

    // Estimate memory needed without optimizations
    // Temporarily swap memory params on the context (const_cast safe here since we restore immediately)
    auto * mutable_ctx = const_cast<struct llama_diffusion_ctx *>(ctx);
    struct llama_memory_params saved_params = mutable_ctx->memory_params;
    mutable_ctx->memory_params = llama_memory_default_params();

    size_t estimated = llama_diffusion_estimate_vram(mutable_ctx, width, height);

    mutable_ctx->memory_params = saved_params;

    // If we have plenty of memory, use defaults
    if (available_bytes > estimated * 1.2) {
        return llama_memory_default_params();
    }

    // If we need some optimization
    if (available_bytes > estimated * 0.6) {
        return llama_memory_medium_vram_params();
    }

    // If we need aggressive optimization
    if (available_bytes > estimated * 0.3) {
        return llama_memory_low_vram_params();
    }

    // If we need CPU offloading
    return llama_memory_cpu_offload_params();
}

//
// Internal helpers
//

// Validate image dimensions
static bool validate_dimensions(int width, int height) {
    return width > 0 && height > 0 &&
           width % VAE_DOWNSCALE_FACTOR == 0 &&
           height % VAE_DOWNSCALE_FACTOR == 0;
}

// Get latent scaling factor for model type
static float get_latent_scaling_factor(enum llama_diffusion_type type) {
    switch (type) {
        case LLAMA_DIFFUSION_SDXL:
        case LLAMA_DIFFUSION_SDXL_TURBO:
        case LLAMA_DIFFUSION_SDXL_LIGHTNING:
        case LLAMA_DIFFUSION_PLAYGROUND_V25:
            return LATENT_SCALING_FACTOR_SDXL;
        case LLAMA_DIFFUSION_PIXART_SIGMA:
        case LLAMA_DIFFUSION_PIXART_ALPHA:
            return LATENT_SCALING_FACTOR_SDXL;  // PixArt uses SDXL VAE scaling
        case LLAMA_DIFFUSION_SANA:
            return 0.41407f;  // DC-AE scaling factor
        case LLAMA_DIFFUSION_AURAFLOW:
        case LLAMA_DIFFUSION_KOLORS:
            return LATENT_SCALING_FACTOR_SDXL;
        default:
            return LATENT_SCALING_FACTOR_SD;
    }
}

// Generate random noise tensor
static void generate_noise(float * data, size_t n, std::mt19937_64 & rng) {
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (size_t i = 0; i < n; i++) {
        data[i] = dist(rng);
    }
}

// Apply CFG (Classifier-Free Guidance)
// output = uncond + cfg_scale * (cond - uncond)
static void apply_cfg(
    float * output,
    const float * cond,
    const float * uncond,
    size_t n,
    float cfg_scale
) {
    for (size_t i = 0; i < n; i++) {
        output[i] = uncond[i] + cfg_scale * (cond[i] - uncond[i]);
    }
}

// Get default resolution for model type
static void get_default_resolution(enum llama_diffusion_type type, int * width, int * height) {
    if (!width || !height) return;

    switch (type) {
        case LLAMA_DIFFUSION_SDXL:
        case LLAMA_DIFFUSION_SDXL_TURBO:
        case LLAMA_DIFFUSION_SDXL_LIGHTNING:
        case LLAMA_DIFFUSION_PLAYGROUND_V25:
            *width = SDXL_WIDTH;
            *height = SDXL_HEIGHT;
            break;
        case LLAMA_DIFFUSION_SD20:
            *width = SD20_WIDTH;
            *height = SD20_HEIGHT;
            break;
        case LLAMA_DIFFUSION_SD35_MEDIUM:
        case LLAMA_DIFFUSION_SD35_LARGE:
        case LLAMA_DIFFUSION_SD35_LARGE_TURBO:
        case LLAMA_DIFFUSION_PIXART_SIGMA:
        case LLAMA_DIFFUSION_PIXART_ALPHA:
        case LLAMA_DIFFUSION_AURAFLOW:
        case LLAMA_DIFFUSION_KOLORS:
            *width = 1024;
            *height = 1024;
            break;
        default:  // SD1.5 and others
            *width = SD15_WIDTH;
            *height = SD15_HEIGHT;
            break;
    }
}

// Apply inpainting mask
// result = original * (1 - mask) + generated * mask
static void apply_inpaint_mask(
    float * result,
    const float * original,
    const float * generated,
    const float * mask,
    size_t n
) {
    for (size_t i = 0; i < n; i++) {
        float m = mask[i];
        result[i] = original[i] * (1.0f - m) + generated[i] * m;
    }
}

// Invoke progress callback
// Returns true to continue, false to cancel generation
static bool report_progress(
    struct llama_diffusion_ctx * ctx,
    int step,
    int total_steps
) {
    if (ctx && ctx->cancel_requested.load()) {
        return false;
    }
    if (ctx && ctx->progress_callback) {
        return ctx->progress_callback(step, total_steps, ctx->progress_callback_user_data);
    }
    return true;
}

// Invoke preview callback with TAESD-decoded intermediate result
static void report_preview(
    struct llama_diffusion_ctx * ctx,
    int step,
    int total_steps,
    struct ggml_tensor * latent
) {
    if (!ctx || !ctx->preview_callback || !ctx->preview_taesd) return;
    if (ctx->preview_interval <= 0) return;
    if (step % ctx->preview_interval != 0) return;

    // Check channel compatibility: Klein uses 128-ch patchified latents but TAESD expects 16-ch.
    // Skip TAESD decode if channels don't match, still report progress.
    int taesd_ch = llama_taesd_get_latent_channels(ctx->preview_taesd);
    int latent_ch = (int)latent->ne[2];
    if (taesd_ch > 0 && latent_ch != taesd_ch) {
        ctx->preview_callback(step, total_steps, nullptr, ctx->preview_callback_user_data);
        return;
    }

    // Decode latent with TAESD for fast preview
    size_t ctx_size = 64 * 1024 * 1024;  // 64 MB for preview decode
    struct ggml_init_params params = { ctx_size, nullptr, false };
    struct ggml_context * preview_ctx = ggml_init(params);
    if (!preview_ctx) return;

    struct ggml_tensor * decoded = llama_taesd_decode(ctx->preview_taesd, preview_ctx, latent);
    if (decoded) {
        struct llama_image preview = llama_tensor_to_media(decoded);
        if (preview.data) {
            ctx->preview_callback(step, total_steps, &preview, ctx->preview_callback_user_data);
            llama_image_free(&preview);
        } else {
            ctx->preview_callback(step, total_steps, nullptr, ctx->preview_callback_user_data);
        }
    } else {
        ctx->preview_callback(step, total_steps, nullptr, ctx->preview_callback_user_data);
    }

    ggml_free(preview_ctx);
}

//
// Pipeline lifecycle
//

struct llama_diffusion_ctx * llama_diffusion_create(
    struct llama_diffusion_params params
) {
    struct llama_diffusion_ctx * ctx = new (std::nothrow) llama_diffusion_ctx();
    if (!ctx) {
        return nullptr;
    }

    ctx->params = params;
    ctx->vae = nullptr;
    ctx->text_encoder = nullptr;
    ctx->text_encoder_2 = nullptr;
    ctx->unet = nullptr;
    ctx->dit = nullptr;
    ctx->dit_2 = nullptr;
    ctx->moe_boundary_timestep = 0;
    ctx->scheduler = nullptr;
    ctx->rng_seeded = false;
    ctx->is_ready = false;
    ctx->has_cached_uncond = false;
    ctx->uncond_cache_step = -1;
    ctx->embed_cache.valid = false;
    ctx->progress_callback = params.progress_callback;
    ctx->progress_callback_user_data = params.progress_callback_user_data;

    bool is_flux = (params.type == LLAMA_DIFFUSION_FLUX ||
                    params.type == LLAMA_DIFFUSION_FLUX2_DEV ||
                    params.type == LLAMA_DIFFUSION_FLUX2_KLEIN ||
                    params.type == LLAMA_DIFFUSION_FLUX_KONTEXT ||
                    params.type == LLAMA_DIFFUSION_CHROMA ||
                    params.type == LLAMA_DIFFUSION_Z_IMAGE);
    bool is_sd3 = (params.type == LLAMA_DIFFUSION_SD3_MEDIUM ||
                   params.type == LLAMA_DIFFUSION_SD3_LARGE ||
                   params.type == LLAMA_DIFFUSION_SD35_MEDIUM ||
                   params.type == LLAMA_DIFFUSION_SD35_LARGE ||
                   params.type == LLAMA_DIFFUSION_SD35_LARGE_TURBO);
    bool is_wan = (params.type == LLAMA_DIFFUSION_WAN ||
                   params.type == LLAMA_DIFFUSION_WAN_MOE);
    bool is_pixart = (params.type == LLAMA_DIFFUSION_PIXART_SIGMA ||
                      params.type == LLAMA_DIFFUSION_PIXART_ALPHA);
    bool is_hunyuan_video = (params.type == LLAMA_DIFFUSION_HUNYUAN_VIDEO);
    bool is_hunyuan_dit = (params.type == LLAMA_DIFFUSION_HUNYUAN_DIT);
    bool is_ltx_video = (params.type == LLAMA_DIFFUSION_LTX_VIDEO);
    bool is_lumina2 = (params.type == LLAMA_DIFFUSION_LUMINA2);
    bool is_mochi = (params.type == LLAMA_DIFFUSION_MOCHI);
    bool is_opensora = (params.type == LLAMA_DIFFUSION_OPENSORA);
    bool is_latte = (params.type == LLAMA_DIFFUSION_LATTE);
    bool is_auraflow = (params.type == LLAMA_DIFFUSION_AURAFLOW);

    // Load VAE if path provided
    if (params.vae_path) {
        enum llama_vae_type vae_type;
        switch (params.type) {
            case LLAMA_DIFFUSION_SD15:
                vae_type = LLAMA_VAE_TYPE_SD15;
                break;
            case LLAMA_DIFFUSION_SD20:
                vae_type = LLAMA_VAE_TYPE_SD20;
                break;
            case LLAMA_DIFFUSION_SDXL:
            case LLAMA_DIFFUSION_SDXL_TURBO:
            case LLAMA_DIFFUSION_SDXL_LIGHTNING:
            case LLAMA_DIFFUSION_PLAYGROUND_V25:
            case LLAMA_DIFFUSION_HUNYUAN_DIT:  // Uses SDXL VAE
                vae_type = LLAMA_VAE_TYPE_SDXL;
                break;
            case LLAMA_DIFFUSION_FLUX:
            case LLAMA_DIFFUSION_FLUX2_DEV:
            case LLAMA_DIFFUSION_FLUX2_KLEIN:
            case LLAMA_DIFFUSION_FLUX_KONTEXT:
            case LLAMA_DIFFUSION_CHROMA:
            case LLAMA_DIFFUSION_Z_IMAGE:
            case LLAMA_DIFFUSION_LUMINA2:  // Uses FLUX VAE (16-channel)
                vae_type = LLAMA_VAE_TYPE_FLUX;
                break;
            case LLAMA_DIFFUSION_SD3_MEDIUM:
            case LLAMA_DIFFUSION_SD3_LARGE:
            case LLAMA_DIFFUSION_SD35_MEDIUM:
            case LLAMA_DIFFUSION_SD35_LARGE:
            case LLAMA_DIFFUSION_SD35_LARGE_TURBO:
                vae_type = LLAMA_VAE_TYPE_SD3;
                break;
            case LLAMA_DIFFUSION_QWEN_IMAGE:
            case LLAMA_DIFFUSION_QWEN_IMAGE_EDIT:
            case LLAMA_DIFFUSION_WAN:
            case LLAMA_DIFFUSION_WAN_MOE:
            case LLAMA_DIFFUSION_HUNYUAN_VIDEO:
                vae_type = LLAMA_VAE_TYPE_QWEN_IMAGE;  // 16-channel 3D causal VAE
                break;
            case LLAMA_DIFFUSION_PIXART_SIGMA:
            case LLAMA_DIFFUSION_PIXART_ALPHA:
                vae_type = LLAMA_VAE_TYPE_SDXL;  // PixArt uses SDXL VAE (scaling_factor=0.13025)
                break;
            case LLAMA_DIFFUSION_LTX_VIDEO:
                vae_type = LLAMA_VAE_TYPE_QWEN_IMAGE;  // LTX Video uses 128-channel 3D causal VAE
                break;
            case LLAMA_DIFFUSION_MOCHI:
                vae_type = LLAMA_VAE_TYPE_QWEN_IMAGE;  // Mochi uses own 12-channel 3D causal VAE
                break;
            case LLAMA_DIFFUSION_QWEN_IMAGE_21:
                vae_type = LLAMA_VAE_TYPE_QWEN_IMAGE_21;  // 64-channel 3D causal VAE, RGBA
                break;
            case LLAMA_DIFFUSION_AURAFLOW:
            case LLAMA_DIFFUSION_KOLORS:
                vae_type = LLAMA_VAE_TYPE_SDXL;  // AuraFlow/Kolors use SDXL VAE
                break;
            default:
                vae_type = LLAMA_VAE_TYPE_SD15;
                break;
        }
        ctx->vae = llama_vae_load_with_params(params.vae_path,
            llama_vae_default_params(vae_type));
    }

    // Load text encoder if path provided
    if (params.text_encoder_path) {
        enum llama_text_encoder_type te_type;
        switch (params.type) {
            case LLAMA_DIFFUSION_SD15:
                te_type = LLAMA_TEXT_ENCODER_CLIP_L;
                break;
            case LLAMA_DIFFUSION_SD20:
                te_type = LLAMA_TEXT_ENCODER_CLIP_H;
                break;
            case LLAMA_DIFFUSION_SDXL:
            case LLAMA_DIFFUSION_SDXL_TURBO:
            case LLAMA_DIFFUSION_SDXL_LIGHTNING:
            case LLAMA_DIFFUSION_PLAYGROUND_V25:
                te_type = LLAMA_TEXT_ENCODER_CLIP_L;  // First encoder (SDXL variants)
                break;
            case LLAMA_DIFFUSION_FLUX:
            case LLAMA_DIFFUSION_FLUX2_DEV:
            case LLAMA_DIFFUSION_FLUX2_KLEIN:
            case LLAMA_DIFFUSION_FLUX_KONTEXT:
            case LLAMA_DIFFUSION_CHROMA:
            case LLAMA_DIFFUSION_SD3_MEDIUM:
            case LLAMA_DIFFUSION_SD3_LARGE:
            case LLAMA_DIFFUSION_SD35_MEDIUM:
            case LLAMA_DIFFUSION_SD35_LARGE:
            case LLAMA_DIFFUSION_SD35_LARGE_TURBO:
                te_type = LLAMA_TEXT_ENCODER_T5_XXL;  // FLUX/Chroma/SD3/SD3.5 use T5 encoder
                break;
            case LLAMA_DIFFUSION_Z_IMAGE:
                te_type = LLAMA_TEXT_ENCODER_T5_XXL;  // Z-Image uses Qwen3-4B but T5 as fallback
                break;
            case LLAMA_DIFFUSION_WAN:
            case LLAMA_DIFFUSION_WAN_MOE:
                te_type = LLAMA_TEXT_ENCODER_T5_XXL;  // Wan uses T5-XXL encoder
                break;
            case LLAMA_DIFFUSION_PIXART_SIGMA:
            case LLAMA_DIFFUSION_PIXART_ALPHA:
                te_type = LLAMA_TEXT_ENCODER_T5_XXL;  // PixArt uses T5-XXL
                break;
            case LLAMA_DIFFUSION_HUNYUAN_VIDEO:
                te_type = LLAMA_TEXT_ENCODER_T5_XXL;  // HunyuanVideo uses LLaVA-Llama-3 (T5 fallback)
                break;
            case LLAMA_DIFFUSION_HUNYUAN_DIT:
                te_type = LLAMA_TEXT_ENCODER_T5_XXL;  // Hunyuan-DiT uses mT5-XL (T5 compatible)
                break;
            case LLAMA_DIFFUSION_LTX_VIDEO:
                te_type = LLAMA_TEXT_ENCODER_T5_XXL;  // LTX Video uses T5-XXL
                break;
            case LLAMA_DIFFUSION_LUMINA2:
                te_type = LLAMA_TEXT_ENCODER_T5_XXL;  // Lumina 2.0 uses Gemma-2-2B (loaded via llama.cpp path)
                break;
            case LLAMA_DIFFUSION_MOCHI:
                te_type = LLAMA_TEXT_ENCODER_T5_XXL;  // Mochi uses T5-XXL
                break;
            case LLAMA_DIFFUSION_AURAFLOW:
                te_type = LLAMA_TEXT_ENCODER_T5_XXL;  // AuraFlow uses pile-t5-xl (UMT5)
                break;
            default:
                te_type = LLAMA_TEXT_ENCODER_CLIP_L;
                break;
        }
        ctx->text_encoder = llama_text_encoder_load_with_params(params.text_encoder_path,
            llama_text_encoder_default_params(te_type));
    }

    // Load secondary text encoder for SDXL or FLUX
    if (params.text_encoder_2_path) {
        if (params.type == LLAMA_DIFFUSION_SDXL ||
            params.type == LLAMA_DIFFUSION_SDXL_TURBO ||
            params.type == LLAMA_DIFFUSION_SDXL_LIGHTNING ||
            params.type == LLAMA_DIFFUSION_PLAYGROUND_V25) {
            ctx->text_encoder_2 = llama_text_encoder_load_with_params(params.text_encoder_2_path,
                llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_CLIP_G));
        } else if (params.type == LLAMA_DIFFUSION_FLUX ||
                   params.type == LLAMA_DIFFUSION_FLUX2_DEV ||
                   params.type == LLAMA_DIFFUSION_FLUX2_KLEIN ||
                   params.type == LLAMA_DIFFUSION_FLUX_KONTEXT) {
            // FLUX uses CLIP-L for pooled embeddings
            ctx->text_encoder_2 = llama_text_encoder_load_with_params(params.text_encoder_2_path,
                llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_CLIP_L));
        } else if (params.type == LLAMA_DIFFUSION_SD3_MEDIUM ||
                   params.type == LLAMA_DIFFUSION_SD3_LARGE ||
                   params.type == LLAMA_DIFFUSION_SD35_MEDIUM ||
                   params.type == LLAMA_DIFFUSION_SD35_LARGE ||
                   params.type == LLAMA_DIFFUSION_SD35_LARGE_TURBO) {
            // SD3/SD3.5 uses CLIP-L for pooled embeddings
            ctx->text_encoder_2 = llama_text_encoder_load_with_params(params.text_encoder_2_path,
                llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_CLIP_L));
        }
    }

    // Load denoiser (U-Net for SD, DiT for FLUX/Wan)
    if (params.unet_path) {
        if (is_flux || is_sd3 || is_wan || is_pixart || is_hunyuan_video || is_hunyuan_dit || is_ltx_video || is_lumina2 || is_mochi || is_opensora || is_latte || is_auraflow) {
            // DiT-based models
            enum llama_dit_type dit_type = LLAMA_DIT_FLUX_DEV;
            if (params.type == LLAMA_DIFFUSION_CHROMA) {
                dit_type = LLAMA_DIT_CHROMA;
            } else if (params.type == LLAMA_DIFFUSION_Z_IMAGE) {
                dit_type = LLAMA_DIT_Z_IMAGE;
            } else if (params.type == LLAMA_DIFFUSION_FLUX2_DEV) {
                dit_type = LLAMA_DIT_FLUX2_DEV;
            } else if (params.type == LLAMA_DIFFUSION_FLUX2_KLEIN) {
                dit_type = LLAMA_DIT_FLUX2_KLEIN;
            } else if (params.type == LLAMA_DIFFUSION_FLUX_KONTEXT) {
                dit_type = LLAMA_DIT_FLUX_KONTEXT;
            } else if (params.type == LLAMA_DIFFUSION_SD3_MEDIUM) {
                dit_type = LLAMA_DIT_SD3_MEDIUM;
            } else if (params.type == LLAMA_DIFFUSION_SD3_LARGE) {
                dit_type = LLAMA_DIT_SD3_LARGE;
            } else if (params.type == LLAMA_DIFFUSION_SD35_MEDIUM) {
                dit_type = LLAMA_DIT_SD35_MEDIUM;
            } else if (params.type == LLAMA_DIFFUSION_SD35_LARGE) {
                dit_type = LLAMA_DIT_SD35_LARGE;
            } else if (params.type == LLAMA_DIFFUSION_SD35_LARGE_TURBO) {
                dit_type = LLAMA_DIT_SD35_LARGE_TURBO;
            } else if (is_wan) {
                dit_type = LLAMA_DIT_WAN;
            } else if (params.type == LLAMA_DIFFUSION_PIXART_ALPHA) {
                dit_type = LLAMA_DIT_PIXART_ALPHA;
            } else if (params.type == LLAMA_DIFFUSION_PIXART_SIGMA) {
                dit_type = LLAMA_DIT_PIXART_SIGMA;
            } else if (is_hunyuan_video) {
                dit_type = LLAMA_DIT_HUNYUAN_VIDEO;
            } else if (is_hunyuan_dit) {
                dit_type = LLAMA_DIT_HUNYUAN_DIT;
            } else if (is_ltx_video) {
                dit_type = LLAMA_DIT_LTX_VIDEO;
            } else if (is_lumina2) {
                dit_type = LLAMA_DIT_LUMINA2;
            } else if (is_mochi) {
                dit_type = LLAMA_DIT_MOCHI;
            } else if (is_opensora) {
                dit_type = LLAMA_DIT_OPENSORA;
            } else if (is_latte) {
                dit_type = LLAMA_DIT_LATTE;
            } else if (is_auraflow) {
                dit_type = LLAMA_DIT_AURAFLOW;
            }
            ctx->dit = llama_dit_load_with_params(params.unet_path,
                llama_dit_default_params(dit_type));
            if (!ctx->dit) {
                fprintf(stderr, "%s: warning: failed to load DiT model\n", __func__);
            }
        } else {
            // Load U-Net for SD1.5/SD2.x/SDXL/ModelScope/Cascade/IF/Kandinsky3
            enum llama_unet_type unet_type;
            switch (params.type) {
                case LLAMA_DIFFUSION_SD15:
                    unet_type = LLAMA_UNET_SD15;
                    break;
                case LLAMA_DIFFUSION_SD20:
                    unet_type = LLAMA_UNET_SD20;
                    break;
                case LLAMA_DIFFUSION_SDXL:
                case LLAMA_DIFFUSION_SDXL_TURBO:
                case LLAMA_DIFFUSION_SDXL_LIGHTNING:
                case LLAMA_DIFFUSION_PLAYGROUND_V25:
                    unet_type = LLAMA_UNET_SDXL;
                    break;
                case LLAMA_DIFFUSION_KOLORS:
                    unet_type = LLAMA_UNET_KOLORS;
                    break;
                case LLAMA_DIFFUSION_MODELSCOPE:
                    unet_type = LLAMA_UNET_MODELSCOPE;
                    break;
                case LLAMA_DIFFUSION_CASCADE:
                    unet_type = LLAMA_UNET_CASCADE_C;  // Default to Stage C
                    break;
                case LLAMA_DIFFUSION_DEEPFLOYD_IF:
                    unet_type = LLAMA_UNET_IF_STAGE1;  // Default to Stage I
                    break;
                case LLAMA_DIFFUSION_KANDINSKY3:
                    unet_type = LLAMA_UNET_KANDINSKY3;
                    break;
                default:
                    unet_type = LLAMA_UNET_SD15;
                    break;
            }
            ctx->unet = llama_unet_load_with_params(params.unet_path,
                llama_unet_default_params(unet_type));
        }
    }

    // Apply user prediction type override if specified
    if (params.prediction_type_override >= 0) {
        params.prediction_type = (enum llama_prediction_type) params.prediction_type_override;
    }

    // Create scheduler
    struct llama_scheduler_params sched_params = llama_scheduler_default_params();
    sched_params.scheduler_type = params.scheduler_type;
    sched_params.prediction_type = params.prediction_type;
    sched_params.sigma_schedule = params.sigma_schedule;
    // PixArt-Sigma uses linear beta schedule (NOT scaled_linear like SD1.5)
    if (is_pixart) {
        sched_params.beta_schedule = LLAMA_BETA_SCHEDULE_LINEAR;
        sched_params.beta_start = 0.0001f;
        sched_params.beta_end = 0.02f;
    }
    ctx->scheduler = llama_scheduler_create(sched_params);

    // Load CLIP tokenizer
    ctx->tokenizer = nullptr;
    if (params.vocab_path && params.merges_path) {
        // External vocab/merges paths provided
        struct llama_clip_tokenizer_params tok_params = llama_clip_tokenizer_default_params();
        tok_params.vocab_path = params.vocab_path;
        tok_params.merges_path = params.merges_path;
        ctx->tokenizer = llama_clip_tokenizer_create(tok_params);
        if (!ctx->tokenizer) {
            fprintf(stderr, "%s: warning: failed to load CLIP tokenizer from external files\n", __func__);
        }
    }
    // Try loading tokenizer from the unified GGUF (if it has tokenizer.ggml.tokens/merges)
    if (!ctx->tokenizer && params.unified_model_path) {
        ctx->tokenizer = llama_clip_tokenizer_from_gguf(params.unified_model_path);
    }
    // Try loading tokenizer from the text encoder GGUF
    if (!ctx->tokenizer && params.text_encoder_path) {
        ctx->tokenizer = llama_clip_tokenizer_from_gguf(params.text_encoder_path);
    }
    // Auto-discover tokenizer files next to the model
    if (!ctx->tokenizer && (params.unified_model_path || params.text_encoder_path)) {
        const char * base_path = params.unified_model_path ? params.unified_model_path : params.text_encoder_path;
        std::string dir = get_directory(std::string(base_path));
        // Look for clip-vocab.json and clip-merges.txt in the model directory
        std::vector<std::pair<std::string, std::string>> tok_candidates = {
            {dir + "/clip-vocab.json",  dir + "/clip-merges.txt"},
            {dir + "/vocab.json",       dir + "/merges.txt"},
            {dir + "/bpe_simple_vocab_16e6.txt", ""},  // OpenAI single-file vocab
        };
        for (const auto & [vocab, merges] : tok_candidates) {
            if (!merges.empty() && access(vocab.c_str(), R_OK) == 0 && access(merges.c_str(), R_OK) == 0) {
                struct llama_clip_tokenizer_params tok_params = llama_clip_tokenizer_default_params();
                tok_params.vocab_path = vocab.c_str();
                tok_params.merges_path = merges.c_str();
                ctx->tokenizer = llama_clip_tokenizer_create(tok_params);
                if (ctx->tokenizer) {
                    fprintf(stderr, "%s: loaded CLIP tokenizer from %s\n", __func__, vocab.c_str());
                    break;
                }
            }
        }
    }
    if (!ctx->tokenizer && ctx->text_encoder) {
        fprintf(stderr, "%s: warning: CLIP text encoder loaded but no tokenizer found\n", __func__);
        fprintf(stderr, "%s: text-to-image will use random embeddings (poor quality)\n", __func__);
        fprintf(stderr, "%s: provide --vocab and --merges flags, or place clip-vocab.json + clip-merges.txt next to model\n", __func__);
    }

    // Check if all required components are loaded
    // A context is ready only if it has at least: VAE, text encoder, denoiser (U-Net or DiT), and scheduler
    bool has_denoiser = (is_flux || is_sd3 || is_wan || is_pixart || is_hunyuan_video || is_hunyuan_dit || is_ltx_video || is_lumina2 || is_mochi || is_opensora || is_latte || is_auraflow) ? (ctx->dit != nullptr) : (ctx->unet != nullptr);
    ctx->is_ready = (ctx->vae != nullptr &&
                     ctx->text_encoder != nullptr &&
                     has_denoiser &&
                     ctx->scheduler != nullptr);

    // Apply LoRA if path provided (merge-on-load)
    if (params.lora_path) {
        struct llama_lora_ctx * lora = llama_lora_load(params.lora_path);
        if (lora) {
            float scale = params.lora_scale;

            // Collect all tensors from all components into flat arrays
            int n_unet = ctx->unet ? llama_unet_get_num_tensors(ctx->unet) : 0;
            int n_dit  = ctx->dit  ? llama_dit_get_num_tensors(ctx->dit)   : 0;
            int n_te   = ctx->text_encoder ? llama_text_encoder_get_num_tensors(ctx->text_encoder) : 0;
            int n_total = n_unet + n_dit + n_te;

            if (n_total > 0) {
                std::vector<const char *> names(n_total);
                std::vector<struct ggml_tensor *> tensors(n_total);

                int offset = 0;
                if (n_unet > 0) {
                    llama_unet_get_all_tensors(ctx->unet, names.data() + offset, tensors.data() + offset);
                    offset += n_unet;
                }
                if (n_dit > 0) {
                    llama_dit_get_all_tensors(ctx->dit, names.data() + offset, tensors.data() + offset);
                    offset += n_dit;
                }
                if (n_te > 0) {
                    llama_text_encoder_get_all_tensors(ctx->text_encoder, names.data() + offset, tensors.data() + offset);
                }

                int applied = llama_lora_apply(lora, names.data(), tensors.data(), n_total, scale);
                fprintf(stderr, "%s: LoRA applied %d weight pairs to model\n", __func__, applied);
                if (applied == 0) {
                    fprintf(stderr, "%s: LoRA has no compatible tensors; refusing unmodified model\n", __func__);
                    llama_lora_free(lora);
                    llama_diffusion_free(ctx);
                    return nullptr;
                }
            }

            llama_lora_free(lora);
        } else {
            fprintf(stderr, "%s: warning: failed to load LoRA from '%s'\n", __func__, params.lora_path);
        }
    }

    // Load ControlNet if path provided
    ctx->controlnet = nullptr;
    ctx->controlnet_strength = params.controlnet_strength;
    ctx->control_image = nullptr;
    if (params.controlnet_path) {
        ctx->controlnet = llama_controlnet_load(params.controlnet_path);
        if (ctx->controlnet) {
            fprintf(stderr, "%s: loaded ControlNet from '%s' (type: %s, strength: %.2f)\n",
                __func__, params.controlnet_path,
                llama_controlnet_type_name(llama_controlnet_get_type(ctx->controlnet)),
                ctx->controlnet_strength);
        } else {
            fprintf(stderr, "%s: warning: failed to load ControlNet from '%s'\n",
                __func__, params.controlnet_path);
        }
    }

    // Load IP-Adapter if path provided
    ctx->ip_adapter = nullptr;
    ctx->ip_features = nullptr;
    if (params.ip_adapter_path) {
        ctx->ip_adapter = llama_ip_adapter_load(params.ip_adapter_path);
        if (ctx->ip_adapter) {
            llama_ip_adapter_set_scale(ctx->ip_adapter, params.ip_adapter_scale);
            fprintf(stderr, "%s: loaded IP-Adapter from '%s' (type: %s, scale: %.2f)\n",
                __func__, params.ip_adapter_path,
                llama_ip_adapter_type_name(llama_ip_adapter_get_type(ctx->ip_adapter)),
                params.ip_adapter_scale);
        } else {
            fprintf(stderr, "%s: warning: failed to load IP-Adapter from '%s'\n",
                __func__, params.ip_adapter_path);
        }
    }

    return ctx;
}

struct llama_diffusion_ctx * llama_diffusion_load(const char * path) {
    if (!path) {
        fprintf(stderr, "%s: path is NULL\n", __func__);
        return nullptr;
    }

    std::string path_str(path);

    // Check if path is a directory containing separate component files
    struct stat st;
    if (stat(path, &st) == 0 && (st.st_mode & S_IFMT) == S_IFDIR) {
        // Directory mode: look for component files
        fprintf(stderr, "%s: loading from directory '%s'\n", __func__, path);

        // Look for common naming patterns
        std::vector<std::pair<std::string, std::string>> vae_names = {
            {"vae", ""},
            {"sd15-vae", ""},
            {"sdxl-vae", ""},
        };
        std::vector<std::pair<std::string, std::string>> unet_names = {
            {"unet", ""},
            {"sd15-unet", ""},
            {"sdxl-unet", ""},
        };
        std::vector<std::pair<std::string, std::string>> clip_names = {
            {"clip", ""},
            {"text_encoder", ""},
            {"sd15-clip", ""},
        };

        std::string vae_path, unet_path, clip_path;

        // Find VAE
        for (const auto & name : vae_names) {
            std::string candidate = path_str + "/" + name.first + "-f16.gguf";
            if (access(candidate.c_str(), R_OK) == 0) {
                vae_path = candidate;
                break;
            }
            candidate = path_str + "/" + name.first + ".gguf";
            if (access(candidate.c_str(), R_OK) == 0) {
                vae_path = candidate;
                break;
            }
        }

        // Find U-Net
        for (const auto & name : unet_names) {
            std::string candidate = path_str + "/" + name.first + "-f16.gguf";
            if (access(candidate.c_str(), R_OK) == 0) {
                unet_path = candidate;
                break;
            }
            candidate = path_str + "/" + name.first + ".gguf";
            if (access(candidate.c_str(), R_OK) == 0) {
                unet_path = candidate;
                break;
            }
        }

        // Find CLIP
        for (const auto & name : clip_names) {
            std::string candidate = path_str + "/" + name.first + "-f16.gguf";
            if (access(candidate.c_str(), R_OK) == 0) {
                clip_path = candidate;
                break;
            }
            candidate = path_str + "/" + name.first + ".gguf";
            if (access(candidate.c_str(), R_OK) == 0) {
                clip_path = candidate;
                break;
            }
        }

        if (vae_path.empty() || unet_path.empty() || clip_path.empty()) {
            fprintf(stderr, "%s: missing components in directory. Found: VAE=%s, U-Net=%s, CLIP=%s\n",
                    __func__,
                    vae_path.empty() ? "not found" : vae_path.c_str(),
                    unet_path.empty() ? "not found" : unet_path.c_str(),
                    clip_path.empty() ? "not found" : clip_path.c_str());
            return nullptr;
        }

        // Create params and load
        struct llama_diffusion_params params = llama_diffusion_default_params(LLAMA_DIFFUSION_SD15);
        params.vae_path = vae_path.c_str();
        params.unet_path = unet_path.c_str();
        params.text_encoder_path = clip_path.c_str();

        return llama_diffusion_create(params);
    }

    // Single file mode: check if it's a GGUF with unified format or known architecture
    enum llama_diffusion_type detected_type = get_diffusion_type_from_gguf(path);

    // Qwen-Image-2.1 checkpoints are commonly tagged `flux` in GGUF metadata.
    // `get_diffusion_type_from_gguf()` corrects that from their tensor
    // fingerprint, but the legacy Qwen 1.x branch below has no 2.1 component
    // loader.  Route it through the unified path, which discovers the matching
    // Qwen3-VL, mmproj, and five-level VAE sidecars.
    if (detected_type == LLAMA_DIFFUSION_QWEN_IMAGE_21) {
        struct llama_diffusion_params params = diffusion_load_default_params(path);
        params.type = LLAMA_DIFFUSION_QWEN_IMAGE_21;
        return llama_diffusion_load_unified(path, params);
    }

    if (detected_type == LLAMA_DIFFUSION_QWEN_IMAGE ||
        detected_type == LLAMA_DIFFUSION_QWEN_IMAGE_EDIT) {
        // Qwen-Image format - discover and load components
        fprintf(stderr, "%s: detected Qwen-Image model from '%s'\n", __func__, path);

        // Discover companion components
        qwen_image_components comp = discover_qwen_image_components(path_str);
        print_qwen_image_component_status(comp);

        // Create params
        struct llama_diffusion_params params = llama_diffusion_default_params(detected_type);
        params.unified_model_path = strdup(path);
        params.type = detected_type;

        // Create context
        struct llama_diffusion_ctx * ctx = new llama_diffusion_ctx();
        ctx->params = params;
        ctx->vae = nullptr;
        ctx->text_encoder = nullptr;
        ctx->text_encoder_2 = nullptr;
        ctx->text_encoder_3 = nullptr;
        ctx->unet = nullptr;
        ctx->dit = nullptr;
        ctx->dit_2 = nullptr;
        ctx->moe_boundary_timestep = 0;
        ctx->scheduler = nullptr;
        ctx->vlm_model = nullptr;
        ctx->vlm_ctx = nullptr;
        ctx->mmproj = nullptr;
        ctx->tokenizer = nullptr;
        ctx->rng_seeded = false;
        ctx->is_ready = false;
        ctx->has_cached_uncond = false;
        ctx->uncond_cache_step = -1;
        ctx->progress_callback = params.progress_callback;
        ctx->progress_callback_user_data = params.progress_callback_user_data;
        ctx->memory_params = params.memory;

        // Load DiT (denoiser)
        if (comp.has_dit) {
            fprintf(stderr, "%s: loading Qwen-Image DiT from '%s'\n", __func__, comp.dit_path.c_str());
            enum llama_dit_type dit_type = (detected_type == LLAMA_DIFFUSION_QWEN_IMAGE)
                ? LLAMA_DIT_QWEN_IMAGE : LLAMA_DIT_QWEN_IMAGE_EDIT;
            ctx->dit = llama_dit_load_with_params(comp.dit_path.c_str(),
                llama_dit_default_params(dit_type));
            if (ctx->dit) {
                fprintf(stderr, "%s: DiT loaded successfully (%lu parameters)\n",
                        __func__, (unsigned long)llama_dit_n_params(ctx->dit));
            } else {
                fprintf(stderr, "%s: warning: failed to load DiT\n", __func__);
            }
        }

        // Load VAE if available
        // Note: Qwen-Image VAE is in safetensors format, need conversion or direct support
        if (comp.has_vae) {
            fprintf(stderr, "%s: VAE found at '%s'\n", __func__, comp.vae_path.c_str());
            // Check if it's safetensors or GGUF
            if (comp.vae_path.find(".safetensors") != std::string::npos) {
                fprintf(stderr, "%s: note: VAE is in safetensors format - conversion to GGUF required\n", __func__);
                fprintf(stderr, "%s: run: python scripts/convert-vae.py %s -o %s/qwen_image_vae.gguf\n",
                        __func__, comp.vae_path.c_str(), get_directory(comp.vae_path).c_str());
            } else {
                // Try loading as GGUF with Qwen-Image 3D VAE params
                ctx->vae = llama_vae_load_with_params(comp.vae_path.c_str(),
                    llama_vae_default_params(LLAMA_VAE_TYPE_QWEN_IMAGE));
                if (ctx->vae) {
                    fprintf(stderr, "%s: VAE loaded successfully (Qwen-Image 3D)\n", __func__);
                }
            }
        }

        // Load text encoder if available (Qwen2.5-VL as VLM)
        if (comp.has_text_encoder) {
            fprintf(stderr, "%s: text encoder found at '%s'\n", __func__, comp.text_encoder_path.c_str());

            // Check if it's a GGUF file (we can load it) or safetensors (need conversion)
            if (comp.text_encoder_path.find(".gguf") != std::string::npos) {
                fprintf(stderr, "%s: loading Qwen2.5-VL text encoder...\n", __func__);

                // Load Qwen2.5-VL as VLM using llama's LLM infrastructure
                struct llama_model_params model_params = llama_model_default_params();
                model_params.n_gpu_layers = 99;  // GPU-accelerated text encoding

                ctx->vlm_model = llama_model_load_from_file(comp.text_encoder_path.c_str(), model_params);
                if (ctx->vlm_model) {
                    struct llama_context_params ctx_params = llama_context_default_params();
                    // Qwen2.5-VL expands a 512x512 reference image to roughly
                    // 2.7k vision tokens.  Keep enough room for the complete
                    // multimodal batch; the previous 512-token cap triggered
                    // an abort in llama_context_decode().
                    ctx_params.n_ctx = 8192;
                    ctx_params.n_batch = 8192;
                    ctx_params.n_ubatch = 8192;
                    ctx_params.embeddings = true;  // We need embeddings for diffusion
                    ctx_params.pooling_type = LLAMA_POOLING_TYPE_NONE;  // Per-token embeddings

                    ctx->vlm_ctx = llama_init_from_model(ctx->vlm_model, ctx_params);
                    if (ctx->vlm_ctx) {
                        fprintf(stderr, "%s: Qwen2.5-VL text encoder loaded successfully\n", __func__);
                    } else {
                        fprintf(stderr, "%s: warning: failed to create VLM context\n", __func__);
                        llama_model_free(ctx->vlm_model);
                        ctx->vlm_model = nullptr;
                    }
                } else {
                    fprintf(stderr, "%s: warning: failed to load Qwen2.5-VL model\n", __func__);
                }
            } else {
                fprintf(stderr, "%s: note: text encoder is in safetensors format\n", __func__);
                fprintf(stderr, "%s: please download GGUF version:\n", __func__);
                fprintf(stderr, "%s:   hf download unsloth/Qwen2.5-VL-7B-Instruct-GGUF Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf --local-dir %s\n",
                        __func__, get_directory(comp.text_encoder_path).c_str());
            }
        }

        // Load mmproj (vision tower) if available
        if (comp.has_mmproj && ctx->vlm_model) {
            fprintf(stderr, "%s: loading vision tower (mmproj) from '%s'\n", __func__, comp.mmproj_path.c_str());

            struct mtmd_context_params mmproj_params = mtmd_context_params_default();
            mmproj_params.use_gpu = false;  // CPU for now to save VRAM for DiT
            mmproj_params.n_threads = params.n_threads;
            mmproj_params.warmup = false;

            ctx->mmproj = mtmd_init_from_file(comp.mmproj_path.c_str(), ctx->vlm_model, mmproj_params);
            if (ctx->mmproj) {
                fprintf(stderr, "%s: vision tower loaded successfully\n", __func__);
            } else {
                fprintf(stderr, "%s: warning: failed to load vision tower\n", __func__);
            }
        } else if (comp.has_mmproj) {
            fprintf(stderr, "%s: vision tower found but text encoder (VLM) not loaded, skipping mmproj\n", __func__);
        }

        // Create scheduler for Qwen-Image (shift computed dynamically at generation time)
        struct llama_scheduler_params sched_params = llama_scheduler_default_params();
        sched_params.scheduler_type = params.scheduler_type;
        sched_params.prediction_type = params.prediction_type;
        sched_params.sigma_schedule = params.sigma_schedule;
        sched_params.shift = 1.0f;  // Will be updated dynamically based on resolution
        ctx->scheduler = llama_scheduler_create(sched_params);

        // Check readiness - need DiT, VAE, and either VLM or text_encoder
        bool all_components = comp.has_dit && comp.has_vae && comp.has_text_encoder;
        bool has_text_enc = (ctx->vlm_model != nullptr && ctx->vlm_ctx != nullptr) || (ctx->text_encoder != nullptr);
        ctx->is_ready = (ctx->dit != nullptr && ctx->vae != nullptr && ctx->scheduler != nullptr && has_text_enc);

        if (!all_components) {
            fprintf(stderr, "\n%s: WARNING: Some components are missing - image generation will not work\n", __func__);
            fprintf(stderr, "%s: See download instructions above to get missing components\n\n", __func__);
        } else if (!ctx->is_ready) {
            fprintf(stderr, "\n%s: WARNING: Components found but failed to load - check error messages above\n\n", __func__);
        } else {
            fprintf(stderr, "\n%s: Qwen-Image pipeline ready for inference\n\n", __func__);
        }

        return ctx;
    }

    if (llama_diffusion_is_unified_gguf(path)) {
        // Load unified format
        struct llama_diffusion_params params = diffusion_load_default_params(path);
        return llama_diffusion_load_unified(path, params);
    }

    // Try sd.cpp format auto-conversion
    if (llama_is_sdcpp_gguf(path)) {
        fprintf(stderr, "%s: detected sd.cpp format GGUF, auto-converting...\n", __func__);
        std::string converted = llama_convert_sdcpp_gguf(path);
        if (!converted.empty()) {
            struct llama_diffusion_params params = diffusion_load_default_params(converted.c_str());
            return llama_diffusion_load_unified(converted.c_str(), params);
        }
        fprintf(stderr, "%s: sd.cpp format detected but conversion failed\n", __func__);
        return nullptr;
    }

    fprintf(stderr, "%s: unknown GGUF format - not a unified diffusion model\n", __func__);
    return nullptr;
}

struct llama_diffusion_ctx * llama_diffusion_load_with_lora(
    const char * path,
    const char * lora_path,
    float lora_scale
) {
    if (!lora_path || !lora_path[0]) {
        return llama_diffusion_load(path);
    }
    if (!path) {
        fprintf(stderr, "%s: path is NULL\n", __func__);
        return nullptr;
    }

    // Merge-on-load runs inside llama_diffusion_load_unified()'s per-type
    // branches (or in llama_diffusion_create() for the types that fall
    // through to it). The other entry points llama_diffusion_load() can
    // take -- a component directory, the legacy sd.cpp conversion -- build their
    // params locally and have nowhere to put a LoRA, so a request for one there
    // is refused rather than answered with an unmerged model.
    if (!llama_diffusion_is_unified_gguf(path)) {
        fprintf(stderr, "%s: '%s' is not a unified diffusion GGUF; LoRA merge-on-load "
                        "is only supported for unified files\n", __func__, path);
        return nullptr;
    }

    struct llama_diffusion_params params = diffusion_load_default_params(path);
    // strdup: params is copied into ctx->params, which outlives this call.
    params.lora_path  = strdup(lora_path);
    params.lora_scale = lora_scale;

    struct llama_diffusion_ctx * ctx = llama_diffusion_load_unified(path, params);
    if (!ctx) {
        return nullptr;
    }

    // A type whose branch ignores lora_path would return a BASE model here and
    // the caller would label it a LoRA render. Refuse instead. The capability
    // table is the same answer the server publishes, so a client that read
    // /v1/diffusion/models is never surprised by this.
    const enum llama_diffusion_type t = ctx->params.type;
    if (!llama_diffusion_type_capabilities(t).lora) {
        fprintf(stderr, "%s: %s does not merge LoRA at load; refusing rather than "
                        "returning an unmodified model\n",
                __func__, llama_diffusion_type_name(t));
        llama_diffusion_free(ctx);
        return nullptr;
    }
    return ctx;
}

struct llama_dit_ctx * llama_diffusion_internal_get_dit(
    struct llama_diffusion_ctx * ctx
) {
    return ctx ? ctx->dit : nullptr;
}

bool llama_diffusion_load_tokenizer(
    struct llama_diffusion_ctx * ctx,
    const char * vocab_path,
    const char * merges_path
) {
    if (!ctx || !vocab_path || !merges_path) return false;

    // Free existing tokenizer
    if (ctx->tokenizer) {
        llama_clip_tokenizer_free(ctx->tokenizer);
        ctx->tokenizer = nullptr;
    }

    struct llama_clip_tokenizer_params tok_params = llama_clip_tokenizer_default_params();
    tok_params.vocab_path = vocab_path;
    tok_params.merges_path = merges_path;
    ctx->tokenizer = llama_clip_tokenizer_create(tok_params);

    if (ctx->tokenizer) {
        fprintf(stderr, "%s: loaded CLIP tokenizer from %s\n", __func__, vocab_path);
        return true;
    }
    fprintf(stderr, "%s: failed to load CLIP tokenizer from %s\n", __func__, vocab_path);
    return false;
}

void llama_diffusion_free(struct llama_diffusion_ctx * ctx) {
    if (!ctx) return;

    if (ctx->vae) {
        llama_vae_free(ctx->vae);
    }
    if (ctx->text_encoder) {
        llama_text_encoder_free(ctx->text_encoder);
    }
    if (ctx->text_encoder_2) {
        llama_text_encoder_free(ctx->text_encoder_2);
    }
    if (ctx->text_encoder_3) {
        llama_text_encoder_free(ctx->text_encoder_3);
    }
    if (ctx->unet) {
        llama_unet_free(ctx->unet);
    }
    if (ctx->dit) {
        llama_dit_free(ctx->dit);
    }
    if (ctx->dit_2) {
        llama_dit_free(ctx->dit_2);
    }
    if (ctx->scheduler) {
        llama_scheduler_free(ctx->scheduler);
    }
    if (ctx->tokenizer) {
        llama_clip_tokenizer_free(ctx->tokenizer);
    }
    if (ctx->vlm_ctx) {
        llama_free(ctx->vlm_ctx);
    }
    if (ctx->mmproj) {
        mtmd_free(ctx->mmproj);
    }
    if (ctx->vlm_model) {
        llama_model_free(ctx->vlm_model);
    }
    if (ctx->controlnet) {
        llama_controlnet_free(ctx->controlnet);
    }
    if (ctx->control_image) {
        free(ctx->control_image->data);
        delete ctx->control_image;
    }
    if (ctx->ip_features) {
        llama_ip_adapter_features_free(ctx->ip_features);
    }
    if (ctx->ip_adapter) {
        llama_ip_adapter_free(ctx->ip_adapter);
    }
    if (ctx->params.unified_model_path) {
        free(const_cast<char *>(ctx->params.unified_model_path));
    }

    delete ctx;
}

// Defined further down, next to the grounded encode that reads it: 0 means the
// default, and out-of-range values clamp -- so the KEY has to see the same
// normalized number the encoder will use, or 0 and 768 would key differently.
static int krea2_normalize_grounding_px(int px, bool warn);

// See the contract in src/llama-diffusion-internal.h.
//
// FNV-1a over a fixed field order. Content is hashed, not merely dimensions:
// two references of the same size are the commonest way to change a request
// without changing its shape, and that is exactly the case a dimension-only key
// would get wrong.
size_t diffusion_conditioning_key(
    const unsigned char * const * ref_rgb,
    const size_t * ref_bytes,
    const int * ref_w,
    const int * ref_h,
    int n_refs,
    int grounding_px,
    bool wants_uncond
) {
    uint64_t h = 1469598103934665603ULL;                  // FNV offset basis
    auto mix_bytes = [&h](const void * p, size_t n) {
        const unsigned char * b = (const unsigned char *)p;
        for (size_t i = 0; i < n; i++) {
            h ^= (uint64_t)b[i];
            h *= 1099511628211ULL;                        // FNV prime
        }
    };
    auto mix_i32 = [&](int32_t v) { mix_bytes(&v, sizeof(v)); };

    if (n_refs < 0) n_refs = 0;
    mix_i32(n_refs);
    mix_i32(grounding_px);
    mix_i32(wants_uncond ? 1 : 0);
    for (int i = 0; i < n_refs; i++) {
        mix_i32(ref_w ? ref_w[i] : 0);
        mix_i32(ref_h ? ref_h[i] : 0);
        const size_t n = ref_bytes ? ref_bytes[i] : 0;
        mix_i32((int32_t)n);
        if (n > 0 && ref_rgb && ref_rgb[i]) {
            mix_bytes(ref_rgb[i], n);
        }
    }
    return (size_t)h;
}

// The key for what THIS context would encode right now. Krea-2 references live
// on the context (the fit + VAE encode is deferred to generate()), so this is
// the only place that can see them.
static size_t diffusion_ctx_conditioning_key(
    const struct llama_diffusion_ctx * ctx, bool wants_uncond
) {
    const bool is_krea2 = ctx->params.type == LLAMA_DIFFUSION_KREA2_TURBO ||
                          ctx->params.type == LLAMA_DIFFUSION_KREA2_BASE;
    const int n = (is_krea2 && !ctx->krea2_ref_rgb.empty())
        ? (int)ctx->krea2_ref_rgb.size() : 0;
    if (n == 0) {
        // grounding_px is only read by the grounded encode, so with no
        // references it must not key: changing it between two text-only renders
        // of the same prompt changes nothing about them.
        return diffusion_conditioning_key(nullptr, nullptr, nullptr, nullptr, 0, 0, wants_uncond);
    }
    std::vector<const unsigned char *> ptrs((size_t)n);
    std::vector<size_t> lens((size_t)n);
    for (int i = 0; i < n; i++) {
        ptrs[(size_t)i] = ctx->krea2_ref_rgb[(size_t)i].data();
        lens[(size_t)i] = ctx->krea2_ref_rgb[(size_t)i].size();
    }
    return diffusion_conditioning_key(ptrs.data(), lens.data(),
                                      ctx->krea2_ref_w.data(), ctx->krea2_ref_h.data(), n,
                                      krea2_normalize_grounding_px(ctx->krea2_grounding_px,
                                                                   /*warn=*/false),
                                      wants_uncond);
}

// Test hook; see src/llama-diffusion-internal.h.
size_t diffusion_ctx_conditioning_key_for_test(
    const struct llama_diffusion_ctx * ctx, bool wants_uncond
) {
    return ctx ? diffusion_ctx_conditioning_key(ctx, wants_uncond) : 0;
}

void llama_diffusion_clear_embed_cache(struct llama_diffusion_ctx * ctx) {
    if (!ctx) return;
    ctx->embed_cache.valid = false;
    ctx->embed_cache.cond_data.clear();
    ctx->embed_cache.uncond_data.clear();
    ctx->embed_cache.pooled_data.clear();
    ctx->embed_cache.uncond_pooled_data.clear();
}

// Helper: store tensor data + shape into cache vectors
static void cache_store_tensor(const struct ggml_tensor * t, std::vector<float> & data, int64_t ne[4]) {
    if (!t) {
        data.clear();
        memset(ne, 0, 4 * sizeof(int64_t));
        return;
    }
    int64_t n = ggml_nelements(t);
    data.resize(n);
    memcpy(data.data(), t->data, n * sizeof(float));
    for (int i = 0; i < 4; i++) ne[i] = t->ne[i];
}

// Helper: restore tensor from cache into gctx
static struct ggml_tensor * cache_restore_tensor(struct ggml_context * gctx, const std::vector<float> & data, const int64_t ne[4]) {
    if (data.empty()) return nullptr;
    struct ggml_tensor * t = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, ne[0], ne[1], ne[2], ne[3]);
    memcpy(t->data, data.data(), data.size() * sizeof(float));
    return t;
}

//
// Low-level API
//

// Helper: encode a prompt with CLIP text encoder and return pooled embeddings
// Used by FLUX and SD3 paths that need CLIP pooled embeddings alongside T5 text context
static struct ggml_tensor * encode_clip_pooled(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    struct llama_text_encoder_ctx * clip_encoder,
    const char * prompt
) {
    if (!clip_encoder || !ctx->tokenizer || !prompt) return nullptr;

    std::vector<int32_t> clip_tokens(CLIP_MAX_LENGTH);
    std::vector<float> clip_weights(CLIP_MAX_LENGTH, 1.0f);
    int n_clip_tokens = llama_clip_tokenize_weighted(ctx->tokenizer, prompt,
        clip_tokens.data(), clip_weights.data(), CLIP_MAX_LENGTH);

    if (n_clip_tokens <= 0) return nullptr;

    struct llama_text_encoder_output clip_output = llama_text_encoder_encode(
        clip_encoder, gctx, clip_tokens.data(), n_clip_tokens);

    return clip_output.pooled_output;
}

struct ggml_tensor * llama_diffusion_encode_prompt(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    const char * prompt
) {
    if (!ctx || !gctx || !prompt) return nullptr;
    if (!ctx->text_encoder) {
        fprintf(stderr, "%s: text encoder not loaded\n", __func__);
        return nullptr;
    }

    // T5 encoder: uses model's embedded SentencePiece tokenizer (not CLIP tokenizer)
    if (llama_text_encoder_is_t5(ctx->text_encoder)) {
        const char * encode_prompt = prompt;
        std::string templated_prompt;

        // Z-Image / Klein: wrap prompt in Qwen3 chat template for correct text conditioning
        if (ctx->params.type == LLAMA_DIFFUSION_Z_IMAGE) {
            // Z-Image: no think tags (iris.c: skip_think_tags=1)
            templated_prompt = "<|im_start|>user\n"
                + std::string(prompt)
                + "<|im_end|>\n<|im_start|>assistant\n";
            encode_prompt = templated_prompt.c_str();
        } else if (ctx->params.type == LLAMA_DIFFUSION_FLUX2_KLEIN) {
            // Klein: BFL uses enable_thinking=False which inserts empty <think> block
            // Reference: BFL flux2/text_encoder.py Qwen3Embedder.forward()
            // The think tokens are special tokens that the model was trained with
            templated_prompt = "<|im_start|>user\n"
                + std::string(prompt)
                + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
            encode_prompt = templated_prompt.c_str();
        }

        struct llama_text_encoder_output output = llama_text_encoder_encode_text(
            ctx->text_encoder, gctx, encode_prompt);
        if (!output.last_hidden_state) {
            fprintf(stderr, "%s: T5 text encoding failed\n", __func__);
            return nullptr;
        }
        return output.last_hidden_state;
    }

    // Check if we have a CLIP tokenizer
    if (!ctx->tokenizer) {
        fprintf(stderr, "%s: tokenizer not loaded - using random embeddings\n", __func__);
        int hidden_size = llama_text_encoder_get_hidden_size(ctx->text_encoder);
        int max_seq = llama_text_encoder_get_max_position(ctx->text_encoder);
        struct ggml_tensor * embed = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden_size, max_seq);
        float * data = (float *)embed->data;
        for (int i = 0; i < hidden_size * max_seq; i++) {
            data[i] = ((float)rand() / RAND_MAX - 0.5f) * 0.1f;
        }
        return embed;
    }

    // CLIP tokenization: tokenize the prompt with emphasis weights
    int max_tokens = CLIP_MAX_LENGTH;
    std::vector<int32_t> tokens(max_tokens);
    std::vector<float> weights(max_tokens, 1.0f);
    int n_tokens = llama_clip_tokenize_weighted(ctx->tokenizer, prompt,
        tokens.data(), weights.data(), max_tokens);

    if (n_tokens <= 0) {
        fprintf(stderr, "%s: tokenization failed\n", __func__);
        return nullptr;
    }

    // Debug: print tokens when LLAMA_DEBUG_DIFFUSION is set
    if (getenv("LLAMA_DEBUG_DIFFUSION")) {
        fprintf(stderr, "%s: tokenized '%s' -> %d tokens: [", __func__, prompt, n_tokens);
        for (int i = 0; i < std::min(n_tokens, 20); i++) {
            fprintf(stderr, "%s%d", i > 0 ? ", " : "", tokens[i]);
        }
        if (n_tokens > 20) fprintf(stderr, ", ...");
        fprintf(stderr, "]\n");
    }

    // Encode tokens using text encoder
    struct llama_text_encoder_output output = llama_text_encoder_encode(
        ctx->text_encoder, gctx, tokens.data(), n_tokens);

    if (!output.last_hidden_state) {
        fprintf(stderr, "%s: text encoding failed\n", __func__);
        return nullptr;
    }

    // Apply CLIP skip if requested (extract hidden state from earlier layer)
    struct ggml_tensor * result = output.last_hidden_state;
    int clip_skip = ctx->params.clip_skip;
    if (clip_skip > 1) {
        struct ggml_tensor * hidden = llama_text_encoder_get_hidden_state(
            ctx->text_encoder, gctx, -clip_skip);
        if (hidden) {
            result = hidden;
        } else {
            fprintf(stderr, "%s: CLIP skip %d failed, using last layer\n", __func__, clip_skip);
        }
    }

    // Apply token emphasis weights to hidden states
    // Scale each token's embedding vector by its weight
    // result shape: [hidden_size, seq_len]
    bool has_weights = false;
    for (int i = 0; i < n_tokens; i++) {
        if (weights[i] != 1.0f) {
            has_weights = true;
            break;
        }
    }
    if (has_weights && result->data) {
        int hidden_size = (int)result->ne[0];
        float * data = (float *)result->data;
        for (int t = 0; t < n_tokens; t++) {
            if (weights[t] != 1.0f) {
                for (int h = 0; h < hidden_size; h++) {
                    data[t * hidden_size + h] *= weights[t];
                }
            }
        }
    }

    // Debug: print CLIP embedding stats
    if (result && getenv("LLAMA_DEBUG_DIFFUSION")) {
        float * d = (float *)result->data;
        int n = (int)ggml_nelements(result);
        int hidden_size = (int)result->ne[0];
        int seq_len = (int)result->ne[1];
        float mn = d[0], mx = d[0], sm = 0;
        for (int j = 0; j < n; j++) {
            if (d[j] < mn) mn = d[j];
            if (d[j] > mx) mx = d[j];
            sm += d[j];
        }
        fprintf(stderr, "%s: [DEBUG] CLIP embed [%d, %d]: min=%.4f max=%.4f mean=%.4f\n",
            __func__, hidden_size, seq_len, mn, mx, sm / n);
        // Print first few token stats
        for (int t = 0; t < std::min(6, seq_len); t++) {
            float tmn = d[t*hidden_size], tmx = d[t*hidden_size], tsm = 0;
            for (int h = 0; h < hidden_size; h++) {
                float v = d[t*hidden_size + h];
                if (v < tmn) tmn = v;
                if (v > tmx) tmx = v;
                tsm += v;
            }
            fprintf(stderr, "%s: [DEBUG]   token %d: min=%.4f max=%.4f mean=%.4f\n",
                __func__, t, tmn, tmx, tsm / hidden_size);
        }
        fprintf(stderr, "%s: [DEBUG] token IDs: ", __func__);
        for (int i = 0; i < std::min(10, n_tokens); i++) {
            fprintf(stderr, "%d ", tokens[i]);
        }
        fprintf(stderr, "\n");
    }

    return result;
}

struct llama_sdxl_text_output llama_diffusion_encode_prompt_sdxl(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    const char * prompt
) {
    struct llama_sdxl_text_output result = { nullptr, nullptr };

    // Validate inputs
    if (!ctx || !gctx || !prompt) {
        return result;
    }

    // Check if this is an SDXL pipeline
    if (ctx->params.type != LLAMA_DIFFUSION_SDXL) {
        fprintf(stderr, "%s: not an SDXL pipeline\n", __func__);
        return result;
    }

    // Check if both text encoders are loaded
    if (!ctx->text_encoder) {
        fprintf(stderr, "%s: primary text encoder (CLIP-L) not loaded\n", __func__);
        return result;
    }
    if (!ctx->text_encoder_2) {
        fprintf(stderr, "%s: secondary text encoder (OpenCLIP-G) not loaded\n", __func__);
        return result;
    }

    // Check if we have a tokenizer
    if (!ctx->tokenizer) {
        fprintf(stderr, "%s: tokenizer not loaded\n", __func__);
        return result;
    }

    // Tokenize the prompt with emphasis weights
    int max_tokens = CLIP_MAX_LENGTH;
    std::vector<int32_t> tokens(max_tokens);
    std::vector<float> weights(max_tokens, 1.0f);
    int n_tokens = llama_clip_tokenize_weighted(ctx->tokenizer, prompt,
        tokens.data(), weights.data(), max_tokens);

    if (n_tokens <= 0) {
        fprintf(stderr, "%s: tokenization failed\n", __func__);
        return result;
    }

    // Encode with CLIP-L (768-dim hidden states)
    struct llama_text_encoder_output clip_l_output = llama_text_encoder_encode(
        ctx->text_encoder, gctx, tokens.data(), n_tokens);

    if (!clip_l_output.last_hidden_state) {
        fprintf(stderr, "%s: CLIP-L encoding failed\n", __func__);
        return result;
    }

    // Apply CLIP skip to CLIP-L if requested
    struct ggml_tensor * clip_l_hidden = clip_l_output.last_hidden_state;
    int clip_skip = std::max(2, ctx->params.clip_skip);
    if (clip_skip > 1) {
        struct ggml_tensor * hidden = llama_text_encoder_get_hidden_state(
            ctx->text_encoder, gctx, -clip_skip);
        if (hidden) {
            clip_l_hidden = hidden;
        } else {
            fprintf(stderr, "%s: CLIP skip %d failed for CLIP-L, using last layer\n", __func__, clip_skip);
        }
    }

    // Apply token emphasis weights to CLIP-L hidden states
    bool has_weights = false;
    for (int i = 0; i < n_tokens; i++) {
        if (weights[i] != 1.0f) {
            has_weights = true;
            break;
        }
    }
    if (has_weights && clip_l_hidden->data) {
        int hidden_size = (int)clip_l_hidden->ne[0];
        float * data = (float *)clip_l_hidden->data;
        for (int t = 0; t < n_tokens; t++) {
            if (weights[t] != 1.0f) {
                for (int h = 0; h < hidden_size; h++) {
                    data[t * hidden_size + h] *= weights[t];
                }
            }
        }
    }

    // Encode with OpenCLIP-G (1280-dim hidden states + pooled output)
    struct llama_text_encoder_output clip_g_output = llama_text_encoder_encode(
        ctx->text_encoder_2, gctx, tokens.data(), n_tokens);

    if (!clip_g_output.last_hidden_state) {
        fprintf(stderr, "%s: OpenCLIP-G encoding failed\n", __func__);
        return result;
    }

    auto * clip_g_hidden = llama_text_encoder_get_hidden_state(ctx->text_encoder_2, gctx, -clip_skip);
    if (!clip_g_hidden) return result;

    // Apply token emphasis weights to OpenCLIP-G hidden states
    if (has_weights && clip_g_hidden->data) {
        int hidden_size = (int)clip_g_hidden->ne[0];
        float * data = (float *)clip_g_hidden->data;
        for (int t = 0; t < n_tokens; t++) {
            if (weights[t] != 1.0f) {
                for (int h = 0; h < hidden_size; h++) {
                    data[t * hidden_size + h] *= weights[t];
                }
            }
        }
    }

    // Concatenate hidden states: [77, 768] + [77, 1280] -> [77, 2048]
    result.hidden_states = llama_text_encoder_concat_dual(
        gctx, clip_l_hidden, clip_g_hidden);

    if (!result.hidden_states) {
        fprintf(stderr, "%s: failed to concatenate hidden states\n", __func__);
        return result;
    }

    // Use pooled output from OpenCLIP-G (1280-dim)
    result.pooled_output = clip_g_output.pooled_output;

    return result;
}

// Encode text using Qwen2.5-VL for Qwen-Image pipeline
// Qwen-Image chat template for text encoding
// The Qwen2.5-VL text encoder is run with this template wrapping the user's prompt.
// After encoding, the first QWEN_IMAGE_TEMPLATE_DROP_TOKENS embeddings are discarded
// (they correspond to the system prompt prefix) so the DiT only sees the user's text.
// The system prompt context still influences the remaining embeddings through self-attention.
#define QWEN_IMAGE_TEMPLATE_PREFIX_LIT \
    "<|im_start|>system\n" \
    "Describe the image by detailing the color, shape, size, texture, quantity, text, " \
    "spatial relationships of the objects and background:<|im_end|>\n" \
    "<|im_start|>user\n"

static const char * QWEN_IMAGE_TEMPLATE =
    QWEN_IMAGE_TEMPLATE_PREFIX_LIT
    "%s"
    "<|im_end|>\n"
    "<|im_start|>assistant\n";

// The template head alone, up to and including "<|im_start|>user\n". The grounded
// (multimodal) path splices the reference-image markers in right after it.
static const char * QWEN_IMAGE_TEMPLATE_PREFIX = QWEN_IMAGE_TEMPLATE_PREFIX_LIT;

// The same template WITHOUT the trailing assistant suffix. The reference pads
// `prefix + prompt` to a fixed length and only THEN concatenates the suffix, so
// the padded layout has to tokenize the two halves separately.
static const char * QWEN_IMAGE_TEMPLATE_BODY = QWEN_IMAGE_TEMPLATE_PREFIX_LIT "%s";

// Number of template prefix tokens to drop from VLM output
// This corresponds to the system prompt + "<|im_start|>user\n" prefix
// Matches diffusers prompt_template_encode_start_idx = 34
static constexpr int QWEN_IMAGE_TEMPLATE_DROP_TOKENS = 34;

// Prompt-token budget shared by the text-only and grounded Krea-2 paths, plus
// the server's caption-length warning: THE definition now lives in
// src/llama-diffusion-internal.h (KREA2_PROMPT_MAX_TOKENS) because a
// file-static copy could not be read from tools/server, which forced a
// hand-copied second `512` there -- two copies of a budget that would sooner or
// later disagree. The hard cap on the TEXT part of a template is it plus
// QWEN_IMAGE_TEMPLATE_DROP_TOKENS = 546.

// Qwen-Image back-end: run the tokenized template through the VLM context and return
// the last hidden state for the tokens after the template prefix. [n_embd, n_kept]
static struct ggml_tensor * encode_prompt_qwen_template_vlm(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    const std::vector<llama_token> & tokens
) {
    const int n_tokens = (int)tokens.size();

    // Clear KV cache for fresh encoding
    llama_memory_t mem = llama_get_memory(ctx->vlm_ctx);
    if (mem) {
        llama_memory_clear(mem, true);
    }

    // Create batch for encoding - use batch_init with logits enabled
    struct llama_batch batch = llama_batch_init(n_tokens, 0, 1);

    // Fill in batch manually (set logits=true for all tokens to get embeddings)
    batch.n_tokens = n_tokens;
    for (int i = 0; i < n_tokens; i++) {
        batch.token[i]    = tokens[i];
        batch.pos[i]      = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]   = 1;  // Request embeddings for all tokens
    }

    // Decode (forward pass) to get embeddings
    if (llama_decode(ctx->vlm_ctx, batch) != 0) {
        fprintf(stderr, "%s: VLM forward pass failed\n", __func__);
        llama_batch_free(batch);
        return nullptr;
    }

    // Get embeddings from the VLM
    // Qwen2.5-VL hidden_size = 3584
    // DiT txt_in.weight is [3584, 3072] - it expects 3584-dim input
    int n_embd = llama_model_n_embd(ctx->vlm_model);

    // Drop the template prefix tokens (system prompt context)
    // These tokens influenced the remaining embeddings through attention,
    // but the DiT should only receive the user's text embeddings
    int drop = std::min(QWEN_IMAGE_TEMPLATE_DROP_TOKENS, n_tokens);
    int n_output_tokens = n_tokens - drop;
    if (n_output_tokens <= 0) {
        // Shouldn't happen, but fallback to a single zero embedding
        n_output_tokens = 1;
        drop = n_tokens - 1;
    }

    if (diffusion_debug) {
        fprintf(stderr, "%s: output %d tokens (dropped %d prefix tokens)\n",
            __func__, n_output_tokens, drop);
    }

    // Create tensor for text embeddings [n_embd, n_output_tokens]
    struct ggml_tensor * text_embed = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd, n_output_tokens);

    // Copy embeddings for retained tokens (after the template prefix).
    // Qwen-Image-2.1 (multi_layer == false with a Qwen3-VL-8B encoder)
    // requires the PRE-final-norm hidden state: the reference pipeline hooks
    // text_model.norm and returns its input, calling the post-norm output
    // "a third of the signal".  The graph now publishes that tensor as
    // result_embd_raw; fall back to the post-norm embeddings for encoders
    // that do not provide it (Qwen2.5-VL for Qwen-Image 1.x).
    bool got_embeddings = false;
    const bool use_raw = llama_get_embeddings_raw_n_tokens(ctx->vlm_ctx) ==
                         n_tokens;
    for (int i = 0; i < n_output_tokens; i++) {
        float * emb = use_raw
            ? llama_get_embeddings_raw_ith(ctx->vlm_ctx, i + drop)
            : llama_get_embeddings_ith(ctx->vlm_ctx, i + drop);
        if (emb) {
            memcpy((float *)text_embed->data + i * n_embd, emb, n_embd * sizeof(float));
            got_embeddings = true;
        } else {
            // Fill with zeros if embedding is not available
            memset((float *)text_embed->data + i * n_embd, 0, n_embd * sizeof(float));
        }
    }

    if (!got_embeddings) {
        fprintf(stderr, "%s: warning: no embeddings returned from VLM\n", __func__);
    }

    llama_batch_free(batch);

    return text_embed;
}

// Krea-2 back-end: run the tokenized template through the decoder-adapter text encoder
// with multi-layer capture and return the tap stack for the tokens after the template
// prefix. [n_taps * refiner_dim, n_kept]
static struct ggml_tensor * encode_prompt_qwen_template_taps(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    const std::vector<llama_token> & tokens
) {
    const int n_tokens = (int)tokens.size();

    struct llama_text_encoder_output out = llama_text_encoder_encode_t5(
        ctx->text_encoder, gctx, tokens.data(), n_tokens, n_tokens);
    if (!out.last_hidden_state) {
        fprintf(stderr, "%s: Krea-2 text encoding failed\n", __func__);
        return nullptr;
    }

    struct ggml_tensor * caps = out.last_hidden_state;   // [n_taps*2560, n_tokens]
    const int64_t stack_dim = caps->ne[0];
    const int64_t got_tokens = caps->ne[1];
    const int64_t keep = got_tokens - QWEN_IMAGE_TEMPLATE_DROP_TOKENS;
    if (keep <= 0) {
        fprintf(stderr, "%s: only %lld encoded tokens, cannot drop %d prefix tokens\n",
            __func__, (long long)got_tokens, QWEN_IMAGE_TEMPLATE_DROP_TOKENS);
        return nullptr;
    }

    struct ggml_tensor * trimmed = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, stack_dim, keep);
    memcpy(trimmed->data,
           (const float *)caps->data + (int64_t)QWEN_IMAGE_TEMPLATE_DROP_TOKENS * stack_dim,
           (size_t)keep * stack_dim * sizeof(float));

    if (diffusion_debug) {
        fprintf(stderr, "%s: krea2 taps [%lld, %lld] (dropped %d prefix tokens of %lld)\n",
            __func__, (long long)stack_dim, (long long)keep,
            QWEN_IMAGE_TEMPLATE_DROP_TOKENS, (long long)got_tokens);
    }

    return trimmed;
}

// The trailing "<|im_end|>\n<|im_start|>assistant\n" of QWEN_IMAGE_TEMPLATE.
// The reference pipeline truncates `prefix + prompt` and CONCATENATES this suffix
// afterwards (prompt_template_encode_num_suffix_tokens = 5), so it always survives.
static const char * QWEN_IMAGE_TEMPLATE_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n";
static constexpr int QWEN_IMAGE_TEMPLATE_SUFFIX_TOKENS = 5;

// See src/llama-diffusion-internal.h for the contract.
void qwen_template_truncate(std::vector<int32_t> & toks, int prefix_len, int suffix_len, int max) {
    if (max <= 0 || (int)toks.size() <= max) {
        return;
    }
    if (prefix_len < 0) prefix_len = 0;
    if (suffix_len < 0) suffix_len = 0;

    if (prefix_len + suffix_len > max) {
        // Degenerate cap: the fixed parts alone do not fit. Keep the tail so the
        // assistant suffix -- the part the model needs to start generating -- survives.
        toks.erase(toks.begin(), toks.end() - max);
        return;
    }

    const int keep_prompt = max - prefix_len - suffix_len;
    std::vector<int32_t> out;
    out.reserve((size_t)max);
    out.insert(out.end(), toks.begin(), toks.begin() + prefix_len + keep_prompt);
    out.insert(out.end(), toks.end() - suffix_len, toks.end());
    toks.swap(out);
}

// Token length of the assistant suffix under `vocab`. The suffix opens with a special
// token, so it tokenizes identically standalone and in the middle of the template.
static int qwen_template_suffix_len(const struct llama_vocab * vocab) {
    llama_token buf[16];
    const int n = llama_tokenize(vocab, QWEN_IMAGE_TEMPLATE_SUFFIX,
        (int32_t)strlen(QWEN_IMAGE_TEMPLATE_SUFFIX), buf, (int32_t)(sizeof(buf)/sizeof(buf[0])),
        /*add_special=*/false, /*parse_special=*/true);
    return n > 0 ? n : QWEN_IMAGE_TEMPLATE_SUFFIX_TOKENS;
}

// Options for the shared Qwen chat-template prompt encoder.
struct qwen_template_opts {
    // Prompt token layout.
    //
    //   true  -- the reference's padded layout: [prefix | prompt | PAD... | suffix],
    //            546 tokens for the default 512 budget, plus the post-drop
    //            key-padding mask in `out_mask`. The PAD run is never fed to the
    //            text encoder (see the scatter below); it exists so the refiner and
    //            the DiT see the reference's sequence length, with the PAD tokens
    //            masked out as KEYS at every attention site.
    //   false -- the compacted [prefix | prompt | suffix] layout (the default).
    //            Numerically equivalent to the padded one -- the reference's PAD
    //            keys are masked everywhere and its cumulative-valid positions make
    //            the valid tokens' states identical to the compacted stream's, and
    //            all text tokens sit at the DiT RoPE origin so the text length does
    //            not move the image phases. Measured difference: rel 2.4e-05.
    //            `out_mask` comes back all-ones.
    //
    // NOT a mRoPE-position switch: the compacted stream's ordinary 0..n-1 positions
    // ARE the reference's cumulative-valid positions for the valid tokens, so
    // neither layout needs a position override in the text encoder.
    bool pad_to_max     = false;
    // Prompt-token budget; the hard token cap is max_tokens + QWEN_IMAGE_TEMPLATE_DROP_TOKENS.
    int  max_tokens     = KREA2_PROMPT_MAX_TOKENS;
    // If > 0, the produced tensor's row width (ne[0]) must equal this.
    int  expected_width = 0;
    // true  -> Krea-2: multi-layer tap stack via the decoder-adapter text encoder.
    // false -> Qwen-Image: last hidden state via the VLM context.
    bool multi_layer    = false;
    // Optional diagnostics for the parity harness: the FULL token stream that was
    // encoded, and the key-padding mask AFTER the 34-token system-prefix drop
    // (1.0 = valid, 0.0 = PAD). Both stay untouched when null.
    std::vector<int32_t> * out_tokens = nullptr;
    std::vector<float>   * out_mask   = nullptr;
};

// Shared prompt encoder for every pipeline that conditions on the Qwen-Image chat
// template: builds the template, tokenizes it, applies reference-style truncation,
// runs the configured text encoder and drops the QWEN_IMAGE_TEMPLATE_DROP_TOKENS
// system-prefix tokens from the output.
static struct ggml_tensor * encode_prompt_qwen_template(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    const char * prompt,
    const struct qwen_template_opts & opts
) {
    if (!ctx || !gctx) return nullptr;

    // Resolve the encoder and its vocabulary.
    const struct llama_vocab * vocab = nullptr;
    if (opts.multi_layer) {
        if (!ctx->text_encoder) return nullptr;
        struct llama_model * te_model = llama_text_encoder_get_t5_model(ctx->text_encoder);
        if (!te_model) {
            fprintf(stderr, "%s: Krea-2 text encoder is not a decoder adapter\n", __func__);
            return nullptr;
        }
        vocab = llama_model_get_vocab(te_model);
        if (!vocab) {
            fprintf(stderr, "%s: failed to get vocab from the Krea-2 text encoder\n", __func__);
            return nullptr;
        }
    } else {
        if (!ctx->vlm_model || !ctx->vlm_ctx) {
            fprintf(stderr, "%s: Qwen2.5-VL text encoder not loaded\n", __func__);
            return nullptr;
        }
        vocab = llama_model_get_vocab(ctx->vlm_model);
        if (!vocab) {
            fprintf(stderr, "%s: failed to get vocab from VLM model\n", __func__);
            return nullptr;
        }
    }

    // Wrap prompt in Qwen-Image chat template
    // For empty/unconditional prompts, use empty string in the template
    // (the template still provides context through the system prompt)
    const char * user_text = (prompt && prompt[0] != '\0') ? prompt : "";

    // Tokenize a NUL-terminated string with the encoder's vocab, growing the buffer
    // when llama_tokenize reports -(required). Returns an empty vector on failure.
    auto tokenize_all = [&](const char * text) {
        std::vector<llama_token> out;
        const int32_t len = (int32_t)strlen(text);
        out.resize(std::max<size_t>(64, (size_t)len));
        int n = llama_tokenize(vocab, text, len, out.data(), (int32_t)out.size(),
            /*add_special=*/false, /*parse_special=*/true);
        if (n < 0 && n != std::numeric_limits<int>::min()) {
            out.resize((size_t)(-n));
            n = llama_tokenize(vocab, text, len, out.data(), (int32_t)out.size(), false, true);
        }
        if (n <= 0) { out.clear(); return out; }
        out.resize((size_t)n);
        return out;
    };

    // The hard token cap. Unpadded: the total template length. Padded: also the
    // exact total, because the reference caps `prefix + prompt` at
    // `max_sequence_length + start_idx - num_suffix_tokens` and then appends the
    // 5 suffix tokens -> 512 + 34 = 546 for the default budget.
    const int max_tokens = opts.max_tokens + QWEN_IMAGE_TEMPLATE_DROP_TOKENS;

    std::vector<llama_token> tokens;
    std::vector<float> mask_full;   // 1.0 real / 0.0 PAD, same length as `tokens`

    if (opts.pad_to_max) {
        // Reference layout (Krea2Pipeline.get_text_hidden_states):
        //   body   = tokenizer(prefix + prompt, truncation=True,
        //                      padding="max_length", max_length=541)
        //   ids    = cat([body.input_ids, suffix_ids])            -> 546
        //   mask   = cat([body.attention_mask, ones(5)])
        // i.e. the PAD run sits BETWEEN the prompt and the assistant suffix.
        const int suffix_len = qwen_template_suffix_len(vocab);
        const int body_max   = max_tokens - suffix_len;
        if (body_max <= QWEN_IMAGE_TEMPLATE_DROP_TOKENS) {
            fprintf(stderr, "%s: padded budget %d is too small for the %d-token prefix\n",
                __func__, body_max, QWEN_IMAGE_TEMPLATE_DROP_TOKENS);
            return nullptr;
        }

        int body_len = snprintf(nullptr, 0, QWEN_IMAGE_TEMPLATE_BODY, user_text);
        std::vector<char> body_buf(body_len + 1);
        snprintf(body_buf.data(), body_buf.size(), QWEN_IMAGE_TEMPLATE_BODY, user_text);

        std::vector<llama_token> body = tokenize_all(body_buf.data());
        if (body.empty()) {
            fprintf(stderr, "%s: tokenization of the template body failed\n", __func__);
            return nullptr;
        }
        const int n_body_raw = (int)body.size();
        if (n_body_raw > body_max) {
            // `truncation=True` on the tokenizer drops the TAIL of the prompt.
            body.resize((size_t)body_max);
            fprintf(stderr, "%s: prompt truncated from %d to %d body tokens\n",
                __func__, n_body_raw, body_max);
        }
        const int n_body = (int)body.size();

        std::vector<llama_token> suffix = tokenize_all(QWEN_IMAGE_TEMPLATE_SUFFIX);
        if (suffix.empty()) {
            fprintf(stderr, "%s: tokenization of the assistant suffix failed\n", __func__);
            return nullptr;
        }

        // PAD is the tokenizer's pad token; for Qwen3-VL that is <|endoftext|>.
        llama_token pad_id = llama_vocab_pad(vocab);
        if (pad_id < 0) {
            std::vector<llama_token> eot = tokenize_all("<|endoftext|>");
            pad_id = eot.size() == 1 ? eot[0] : (llama_token)151643;
        }

        tokens.reserve((size_t)body_max + suffix.size());
        mask_full.reserve((size_t)body_max + suffix.size());
        tokens.insert(tokens.end(), body.begin(), body.end());
        mask_full.assign((size_t)n_body, 1.0f);
        for (int i = n_body; i < body_max; i++) {
            tokens.push_back(pad_id);
            mask_full.push_back(0.0f);
        }
        tokens.insert(tokens.end(), suffix.begin(), suffix.end());
        mask_full.insert(mask_full.end(), suffix.size(), 1.0f);

        if (diffusion_debug) {
            fprintf(stderr, "%s: padded template -> %d tokens (%d real body + %d PAD(%d) + %d suffix)\n",
                __func__, (int)tokens.size(), n_body, body_max - n_body, (int)pad_id, (int)suffix.size());
        }
    } else {
        // Build the full template string
        int template_len = snprintf(nullptr, 0, QWEN_IMAGE_TEMPLATE, user_text);
        std::vector<char> template_buf(template_len + 1);
        snprintf(template_buf.data(), template_buf.size(), QWEN_IMAGE_TEMPLATE, user_text);

        if (diffusion_debug) {
            fprintf(stderr, "%s: template length: %d chars, user text: '%s'\n",
                __func__, template_len, user_text);
        }

        // Tokenize the full template (including special tokens like <|im_start|>).
        tokens = tokenize_all(template_buf.data());
        if (tokens.empty()) {
            fprintf(stderr, "%s: tokenization failed\n", __func__);
            return nullptr;
        }

        int n_tokens = (int)tokens.size();
        if (n_tokens > max_tokens) {
            qwen_template_truncate(tokens, QWEN_IMAGE_TEMPLATE_DROP_TOKENS,
                qwen_template_suffix_len(vocab), max_tokens);
            fprintf(stderr, "%s: prompt truncated from %d to %d tokens\n",
                __func__, n_tokens, (int)tokens.size());
        }
        mask_full.assign(tokens.size(), 1.0f);
    }

    const int n_tokens = (int)tokens.size();

    if (diffusion_debug) {
        fprintf(stderr, "%s: tokenized template -> %d total tokens (will drop first %d)\n",
            __func__, n_tokens, QWEN_IMAGE_TEMPLATE_DROP_TOKENS);
    }

    if (n_tokens <= QWEN_IMAGE_TEMPLATE_DROP_TOKENS) {
        if (opts.multi_layer) {
            fprintf(stderr, "%s: tokenization produced %d tokens, need more than %d\n",
                __func__, n_tokens, QWEN_IMAGE_TEMPLATE_DROP_TOKENS);
            return nullptr;
        }
        fprintf(stderr, "%s: warning: only %d tokens, not enough to drop %d prefix tokens\n",
            __func__, n_tokens, QWEN_IMAGE_TEMPLATE_DROP_TOKENS);
        // Fall through - we'll use whatever tokens we have
    }

    const int n_kept = std::max(0, n_tokens - QWEN_IMAGE_TEMPLATE_DROP_TOKENS);

    if (opts.out_tokens) {
        opts.out_tokens->assign(tokens.begin(), tokens.end());
    }
    if (opts.out_mask) {
        // The mask callers want is the POST-drop one, to match the tensor rows.
        opts.out_mask->assign(mask_full.begin() + std::min((size_t)QWEN_IMAGE_TEMPLATE_DROP_TOKENS,
                                                           mask_full.size()),
                              mask_full.end());
    }

    // Which of the `tokens` actually reach the text encoder.
    //
    // llama's decode path has only the causal mask -- it cannot mask
    // individual PAD tokens as KEYS. Feeding the PAD run would let the assistant
    // suffix attend to it, which is exactly what the reference forbids.
    //
    // It does not need to. The reference masks PAD tokens as keys EVERYWHERE and
    // gives every token the cumulative-valid position
    // `(mask.cumsum(-1) - 1).clamp(min=0)`, so a valid token attends to exactly
    // the preceding valid tokens, at positions 0..n_valid-1. That is, by
    // construction, the same computation as running the encoder on the COMPACTED
    // [prefix | prompt | suffix] stream with the ordinary 0..n-1 positions --
    // which is what llama already does. So: encode the valid tokens only,
    // then scatter the rows back into the padded layout. The PAD rows are filled
    // with zeros; their values are never read (the refiner's token blocks and all
    // 28 DiT blocks mask them as keys, and they are dropped from the DiT output),
    // only their presence matters, for the sequence length the DiT sees.
    std::vector<llama_token> enc_tokens;
    std::vector<int> valid_rank((size_t)n_tokens + 1, 0);   // # valid tokens before i
    bool has_pad = false;
    enc_tokens.reserve(tokens.size());
    for (int i = 0; i < n_tokens; i++) {
        valid_rank[(size_t)i + 1] = valid_rank[(size_t)i];
        if (mask_full[(size_t)i] > 0.5f) {
            enc_tokens.push_back(tokens[(size_t)i]);
            valid_rank[(size_t)i + 1]++;
        } else {
            has_pad = true;
        }
    }
    if (enc_tokens.size() <= (size_t)QWEN_IMAGE_TEMPLATE_DROP_TOKENS) {
        fprintf(stderr, "%s: only %d valid tokens, cannot drop %d prefix tokens\n",
            __func__, (int)enc_tokens.size(), QWEN_IMAGE_TEMPLATE_DROP_TOKENS);
        return nullptr;
    }

    struct ggml_tensor * result = opts.multi_layer
        ? encode_prompt_qwen_template_taps(ctx, gctx, enc_tokens)
        : encode_prompt_qwen_template_vlm(ctx, gctx, enc_tokens);

    if (result && has_pad) {
        // Scatter the compacted rows back into the padded [prefix|prompt|PAD|suffix]
        // layout (minus the 34 dropped prefix tokens). Row j of the padded output
        // corresponds to full-stream index j + 34.
        const int64_t width = result->ne[0];
        struct ggml_tensor * padded = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, width, n_kept);
        memset(padded->data, 0, ggml_nbytes(padded));
        for (int j = 0; j < n_kept; j++) {
            const int i = j + QWEN_IMAGE_TEMPLATE_DROP_TOKENS;
            if (mask_full[(size_t)i] <= 0.5f) continue;
            const int64_t src = valid_rank[(size_t)i] - QWEN_IMAGE_TEMPLATE_DROP_TOKENS;
            if (src < 0 || src >= result->ne[1]) continue;
            memcpy((float *)padded->data + (int64_t)j * width,
                   (const float *)result->data + src * width,
                   (size_t)width * sizeof(float));
        }
        result = padded;
    }

    if (result && opts.expected_width > 0 && result->ne[0] != opts.expected_width) {
        fprintf(stderr, "%s: text stream width %lld does not match the expected %d\n",
            __func__, (long long)result->ne[0], opts.expected_width);
        return nullptr;
    }

    return result;
}

static struct ggml_tensor * encode_prompt_qwen_image(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    const char * prompt
) {
    struct qwen_template_opts opts;
    opts.multi_layer = false;
    return encode_prompt_qwen_template(ctx, gctx, prompt, opts);
}

// Qwen-Image-2.1 moved to Qwen3-VL-8B and changed its instruction.  Keep this
// separate from the 1.x template: both the wording and prefix token count
// are model inputs. The reference drops only the system message, retaining
// the user-role header in the conditioning sequence.
static const char * QWEN_IMAGE_21_SYSTEM =
    "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";
static const char * QWEN_IMAGE_21_USER = "<|im_start|>user\n";
static const char * QWEN_IMAGE_21_TEMPLATE_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n";

// Encode the exact Qwen 2.1 multimodal template. Capture rows after EACH
// decode: llama's output buffers do not accumulate across text/image chunks.
static struct ggml_tensor * encode_prompt_qwen21_references(
    struct llama_diffusion_ctx * ctx, struct ggml_context * gctx, const char * prompt
) {
    if (!ctx->mmproj || !ctx->vlm_ctx || !ctx->vae || ctx->qwen21_images.empty()) return nullptr;
    std::vector<mtmd_bitmap *> owned;
    std::vector<const mtmd_bitmap *> bitmaps;
    for (const auto & im : ctx->qwen21_images) {
        std::vector<unsigned char> rgb((size_t)im.width * im.height * 3);
        for (size_t i = 0; i < rgb.size()/3; ++i) for (int c = 0; c < 3; ++c) {
            const int alpha = im.data[4*i+3];
            rgb[3*i+c] = (unsigned char)((im.data[4*i+c]*alpha + 255*(255-alpha) + 127)/255);
        }
        auto * b = mtmd_bitmap_init(im.width, im.height, rgb.data());
        if (!b) { for (auto * x : owned) mtmd_bitmap_free(x); return nullptr; }
        owned.push_back(b); bitmaps.push_back(b);
    }
    std::string tmpl = std::string(QWEN_IMAGE_21_SYSTEM) + QWEN_IMAGE_21_USER;
    for (size_t i = 0; i < bitmaps.size(); ++i) {
        if (i) tmpl += " ";
        tmpl += "<image" + std::to_string(i+1) + ">" + mtmd_default_marker();
    }
    tmpl += prompt && *prompt ? prompt : " ";
    tmpl += QWEN_IMAGE_21_TEMPLATE_SUFFIX;
    mtmd_input_text input = {tmpl.c_str(), false, true};
    auto * chunks = mtmd_input_chunks_init();
    const int tokenized = mtmd_tokenize(ctx->mmproj, chunks, &input, bitmaps.data(), bitmaps.size());
    for (auto * x : owned) mtmd_bitmap_free(x);
    if (tokenized != 0) { mtmd_input_chunks_free(chunks); return nullptr; }
    const auto * vocab = llama_model_get_vocab(ctx->vlm_model);
    const int drop = -llama_tokenize(vocab, QWEN_IMAGE_21_SYSTEM,
        (int32_t)strlen(QWEN_IMAGE_21_SYSTEM), nullptr, 0, false, true);
    const int dim = llama_model_n_embd(ctx->vlm_model);
    std::vector<float> rows;
    std::vector<int32_t> slots;
    int total = 0, image_id = 0;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i)
        total += (int)mtmd_input_chunk_get_n_tokens(mtmd_input_chunks_get(chunks,i));
    if (drop < 0 || total <= drop || total > (int)llama_n_ctx(ctx->vlm_ctx)) {
        fprintf(stderr, "%s: reference prompt exceeds encoder context (%d rows)\n", __func__, total);
        mtmd_input_chunks_free(chunks); return nullptr;
    }
    llama_memory_clear(llama_get_memory(ctx->vlm_ctx), true);
    llama_pos past = 0;
    bool ok = true;
    for (size_t ci = 0; ci < mtmd_input_chunks_size(chunks) && ok; ++ci) {
        const auto * chunk = mtmd_input_chunks_get(chunks, ci);
        const int n = (int)mtmd_input_chunk_get_n_tokens(chunk);
        const bool image = mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_IMAGE;
        if (n <= 0) continue;
        // One decode per chunk keeps raw outputs complete, including vision rows.
        if (n > (int)llama_n_batch(ctx->vlm_ctx) || n > (int)llama_n_ubatch(ctx->vlm_ctx)) { ok = false; break; }
        int rc = -1;
        if (!image) {
            size_t nt = 0;
            const auto * tok = mtmd_input_chunk_get_tokens_text(chunk, &nt);
            auto batch = llama_batch_init(n, 0, 1); batch.n_tokens = n;
            for (int i = 0; i < n; ++i) {
                batch.token[i] = tok[i]; batch.pos[i] = past+i;
                batch.n_seq_id[i] = 1; batch.seq_id[i][0] = 0; batch.logits[i] = 1;
            }
            rc = llama_decode(ctx->vlm_ctx, batch);
            llama_batch_free(batch); past += n;
        } else {
            if (mtmd_encode_chunk(ctx->mmproj, chunk) != 0) { ok = false; break; }
            const auto * grid = mtmd_input_chunk_get_tokens_image(chunk);
            int nx = (int)mtmd_image_tokens_get_nx(grid), ny = (int)mtmd_image_tokens_get_ny(grid);
            if (image_id >= (int)ctx->qwen21_images.size() || nx*ny != n ||
                nx*32 != ctx->qwen21_images[image_id].width || ny*32 != ctx->qwen21_images[image_id].height) {
                fprintf(stderr, "%s: vision grid and VAE reference geometry disagree\n", __func__);
                ok = false; break;
            }
            std::vector<llama_pos> pos((size_t)n*4,0);
            std::vector<int32_t> ns(n,1); llama_seq_id seq = 0;
            std::vector<llama_seq_id *> seqs(n,&seq); std::vector<int8_t> logits(n,1);
            for (int i=0;i<n;++i) { pos[i]=past; pos[n+i]=past+i/nx; pos[2*n+i]=past+i%nx; }
            llama_batch batch = {n,nullptr,mtmd_get_output_embd(ctx->mmproj),pos.data(),ns.data(),seqs.data(),logits.data()};
            rc = llama_decode(ctx->vlm_ctx,batch); past += std::max(nx,ny);
        }
        if (rc != 0 || llama_get_embeddings_raw_n_tokens(ctx->vlm_ctx) != n) { ok=false; break; }
        for (int i=0;i<n;++i) {
            const float * v=llama_get_embeddings_raw_ith(ctx->vlm_ctx,i);
            if (!v) {ok=false; break;}
            rows.insert(rows.end(),v,v+dim); slots.push_back(image ? image_id : -1);
        }
        if (image) ++image_id;
    }
    mtmd_input_chunks_free(chunks);
    if (!ok || (int)slots.size()!=total || image_id!=(int)ctx->qwen21_images.size()) return nullptr;
    slots.erase(slots.begin(),slots.begin()+drop);
    auto * out=ggml_new_tensor_2d(gctx,GGML_TYPE_F32,dim,slots.size());
    memcpy(out->data,rows.data()+(size_t)drop*dim,slots.size()*dim*sizeof(float));
    std::vector<const ggml_tensor *> refs;
    for (const auto & im : ctx->qwen21_images) {
        auto * z=llama_diffusion_encode_image(ctx,gctx,&im);
        if (!z || z->ne[2]!=64) return nullptr;
        refs.push_back(z);
    }
    if (llama_dit_qwen21_set_references(ctx->dit,refs.data(),(int)refs.size(),slots.data(),(int)slots.size())!=0) return nullptr;
    return out;
}

static struct ggml_tensor * encode_prompt_qwen_image_21(
    struct llama_diffusion_ctx * ctx, struct ggml_context * gctx, const char * prompt
) {
    if (!ctx || !ctx->vlm_ctx || !ctx->vlm_model) return nullptr;
    if (!ctx->qwen21_images.empty()) return encode_prompt_qwen21_references(ctx, gctx, prompt);
    const struct llama_vocab * vocab = llama_model_get_vocab(ctx->vlm_model);
    if (!vocab) return nullptr;
    const char * user = (prompt && prompt[0]) ? prompt : "";
    std::string full = std::string(QWEN_IMAGE_21_SYSTEM) + QWEN_IMAGE_21_USER + user + QWEN_IMAGE_21_TEMPLATE_SUFFIX;
    auto tokenize = [&](const std::string & s) {
        std::vector<llama_token> t(std::max<size_t>(64, s.size()));
        int n = llama_tokenize(vocab, s.c_str(), (int32_t)s.size(), t.data(), (int32_t)t.size(), false, true);
        if (n < 0 && n != std::numeric_limits<int>::min()) {
            t.resize((size_t)-n);
            n = llama_tokenize(vocab, s.c_str(), (int32_t)s.size(), t.data(), (int32_t)t.size(), false, true);
        }
        if (n <= 0) t.clear(); else t.resize((size_t)n);
        return t;
    };
    std::vector<llama_token> tokens = tokenize(full);
    const int drop = (int)tokenize(QWEN_IMAGE_21_SYSTEM).size();
    if (tokens.empty() || drop >= (int)tokens.size()) {
        fprintf(stderr, "%s: failed to tokenize Qwen-Image-2.1 template\n", __func__);
        return nullptr;
    }
    llama_memory_t mem = llama_get_memory(ctx->vlm_ctx);
    if (mem) llama_memory_clear(mem, true);
    struct llama_batch batch = llama_batch_init((int)tokens.size(), 0, 1);
    batch.n_tokens = (int)tokens.size();
    for (int i = 0; i < batch.n_tokens; ++i) {
        batch.token[i] = tokens[i]; batch.pos[i] = i; batch.n_seq_id[i] = 1; batch.seq_id[i][0] = 0; batch.logits[i] = 1;
    }
    if (llama_decode(ctx->vlm_ctx, batch) != 0) { llama_batch_free(batch); return nullptr; }
    const int embd = llama_model_n_embd(ctx->vlm_model);
    const int keep = batch.n_tokens - drop;
    const bool raw_avail = llama_get_embeddings_raw_n_tokens(ctx->vlm_ctx) ==
                           batch.n_tokens;
    fprintf(stderr, "%s: Qwen-Image-2.1 prompt tokens=%d, prefix=%d, conditioning=%d\n",
            __func__, batch.n_tokens, drop, keep);
    {
        // Embedding-source diagnostics: report the stats of the rows we feed
        // txt_in for the first conditioning token, for both taps.
        float * e_post = llama_get_embeddings_ith(ctx->vlm_ctx, drop);
        float * e_raw  = raw_avail ? llama_get_embeddings_raw_ith(ctx->vlm_ctx, drop) : nullptr;
        auto stat = [](float * v, int n) {
            if (!v) return std::string("null");
            float mn = v[0], mx = v[0], sum = 0, sum2 = 0;
            for (int j = 0; j < n; ++j) { mn = std::min(mn, v[j]); mx = std::max(mx, v[j]); sum += v[j]; sum2 += v[j]*v[j]; }
            float mean = sum / n, sd = sqrtf(sum2/n - mean*mean);
            char buf[128]; snprintf(buf, sizeof(buf), "min=%.4f max=%.4f mean=%.6f std=%.4f", mn, mx, mean, sd);
            return std::string(buf);
        };
        fprintf(stderr, "%s: emb post-norm: %s\n", __func__, stat(e_post, embd).c_str());
        fprintf(stderr, "%s: emb raw:      %s\n", __func__, stat(e_raw, embd).c_str());
    }
    struct ggml_tensor * out = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, embd, keep);
    // Qwen 2.1 was trained on the final decoder layer BEFORE the encoder's
    // learned RMSNorm. Post-norm embeddings are not interchangeable: they
    // change each feature independently, even though txt_in normalizes again.
    if (!raw_avail) {
        fprintf(stderr, "%s: missing pre-norm Qwen3-VL embeddings\n", __func__);
        llama_batch_free(batch);
        return nullptr;
    }
    for (int i = 0; i < keep; ++i) {
        const float * h = llama_get_embeddings_raw_ith(ctx->vlm_ctx, i + drop);
        if (!h) {
            llama_batch_free(batch);
            return nullptr;
        }
        memcpy((float *)out->data + (size_t)i * embd, h, (size_t)embd * sizeof(float));
    }
    if (getenv("LLAMA_DUMP_VLM_EMB")) {
        FILE * f = fopen("/tmp/q21_vlm_emb.bin", "wb");
        if (f) {
            fwrite(&keep, sizeof(int), 1, f);
            fwrite(&embd, sizeof(int), 1, f);
            fwrite(out->data, sizeof(float), (size_t)keep * embd, f);
            fclose(f);
            fprintf(stderr, "%s: dumped VLM emb [%d x %d] to /tmp/q21_vlm_emb.bin\n", __func__, keep, embd);
        }
    }
    llama_batch_free(batch);
    return out;
}

// Is the reference's padded prompt layout active for Krea-2? OFF by default.
//
// The reference (Krea2Pipeline.get_text_hidden_states) pads the template to a
// fixed 546 tokens -- [prefix | prompt | PAD... | suffix] -- and masks the PAD
// tokens as keys in the fusion refiner's token blocks and in every DiT block.
// Llama implements that layout in full, but does NOT use it by default:
// it is provably equivalent to the compacted [prefix | prompt | suffix] stream
// (masked PAD keys contribute nothing, and every text token sits at the DiT RoPE
// origin so the text length never moves the image phases -- measured difference
// rel 2.4e-05, see tests/krea2-encoder-parity-ref.py and test_krea2_encoder_parity)
// while carrying ~500 extra sequence positions into all 28 DiT blocks, which at
// 1024x1024 grows the attention term count by roughly a quarter.
//
// LLAMA_KREA2_PAD=1 selects the padded layout, for reference-layout
// verification and for bisecting a backend that mishandles the key mask.
//
// It is no longer ONLY a debug switch: Krea-2 Base under CFG selects the padded
// layout unconditionally (encode_prompt_krea2's force_pad_to_max), because it is
// the only way to give the conditional and unconditional streams the same length
// and so let them share one cached DiT forward graph. Two consequences of the
// padded layout are then live in production for Base: the sequence carries ~546
// text tokens instead of a handful, and the resulting key-padding mask forces
// attention onto the manual path (ggml_flash_attn_ext cannot take a
// query-broadcast bias). Both are noted where they are chosen.
//
// Deliberately re-reads the environment on every call (no static cache) so a test
// can exercise both layouts in one process.
static bool krea2_pad_to_max_enabled() {
    // Same parser as every other llama flag (llama_vae_env_enabled).
    // This used to test only the first character, so `LLAMA_KREA2_PAD=true`
    // and `=1` agreed but `=tomato` also turned it on and `=on` did not.
    return llama_vae_env_enabled(getenv("LLAMA_KREA2_PAD"));
}

// Encode a prompt for Krea-2-Turbo: Qwen3-VL-4B text-only, 12 tapped layers.
//
// Prompt layout is the Qwen-Image chat template and the first 34 tokens (the
// system prefix) are dropped from both the tap stack and the mask, per
// ## Encoder Taps & Prompt. By default the template is the COMPACTED
// [prefix | prompt | suffix]; LLAMA_KREA2_PAD=1 switches to the reference's
// padded [prefix | prompt | PAD... | suffix] (546 tokens for the default 512
// budget). See krea2_pad_to_max_enabled for why the two are equivalent.
//
// `out_mask` receives the post-drop key-padding mask (1.0 real / 0.0 PAD) -- all
// ones in the compacted layout. When it contains ANY zero the caller MUST hand it
// to llama_dit_krea2_fuse_text and llama_dit_krea2_set_text_mask, or the
// PAD tokens become live keys; when it is all ones the caller MUST pass nullptr
// instead, so the unmasked graph stays byte-identical.
//
// Returns [n_taps * 2560, txt_seq] F32 -- the multi-layer capture stack, ready for
// llama_dit_krea2_fuse_text.
//
// `force_pad_to_max` selects the padded layout regardless of the environment.
// Krea-2 Base under CFG uses it so the conditional and unconditional streams come
// out the SAME length (546): the DiT forward graph cache is keyed on the text
// length, so two different lengths would rebuild the whole 28-block graph on
// every one of the 56 forwards in a render. The two layouts are numerically
// equivalent (rel 2.4e-05, see the qwen_template_opts comment).
static struct ggml_tensor * encode_prompt_krea2(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    const char * prompt,
    std::vector<float> * out_mask,
    bool force_pad_to_max = false
) {
    struct qwen_template_opts opts;
    opts.multi_layer = true;
    opts.pad_to_max  = force_pad_to_max || krea2_pad_to_max_enabled();
    opts.out_mask    = out_mask;
    if (ctx && ctx->dit) {
        // The capture stack must match what the text-fusion refiner consumes.
        const struct llama_dit_params dp = llama_dit_get_params(ctx->dit);
        if (dp.refiner_taps > 0 && dp.refiner_dim > 0) {
            opts.expected_width = dp.refiner_taps * dp.refiner_dim;
        }
    }
    return encode_prompt_qwen_template(ctx, gctx, prompt, opts);
}

// Default longest-side cap for a Krea-2 reference image before the vision tower
// sees it (`grounding_px` on the reference node; trained with per-step jitter over
// 384..768, so nearby values are in distribution).
// Mirrors the public LLAMA_KREA2_GROUNDING_PX_DEFAULT so the value a
// client is told and the value the encoder uses cannot drift apart.
static constexpr int KREA2_GROUNDING_PX_DEFAULT = LLAMA_KREA2_GROUNDING_PX_DEFAULT;

// Hard cap on reference images per request (## Stream layout & ids: frame ids
// 1..N, and the phase plan caps the API at 4). Refused rather than silently
// truncated -- dropping a reference the caller asked for would change the render
// with no way to notice.
// Same number as LLAMA_KREA2_MAX_REFS (llama-dit.h), which the DiT
// side enforces; asserted equal below so the two caps cannot drift.
static constexpr int KREA2_MAX_REFERENCE_IMAGES = LLAMA_KREA2_MAX_REFS;
static_assert(KREA2_MAX_REFERENCE_IMAGES == LLAMA_KREA2_MAX_REFERENCE_IMAGES,
              "the cap the DiT enforces and the cap the API publishes must be the same number");

// Accepted range for `grounding_px`. The adapter was trained at 384..768 with
// per-step jitter, so nearby values are in distribution; anything far outside is
// a caller mistake rather than a correctness hazard, so it is CLAMPED (with a
// warning) instead of refused -- a render that proceeds slightly out of the
// trained range beats one that 400s. Capacity is a separate question and is
// answered by the pre-flight row estimate below, which refuses.
static constexpr int KREA2_GROUNDING_PX_MIN = LLAMA_KREA2_GROUNDING_PX_MIN;
static constexpr int KREA2_GROUNDING_PX_MAX = LLAMA_KREA2_GROUNDING_PX_MAX;

// mtmd's QWEN3VL smart-resize bounds: set_limit_image_tokens(8, 4096) over a
// patch area of patch_size^2 * merge^2 = 16*16*2*2 = 1024
// (tools/mtmd/clip.cpp:1270, tools/mtmd/clip-model.h:86).
static constexpr int KREA2_VISION_MIN_PIXELS = 8    * 1024;
static constexpr int KREA2_VISION_MAX_PIXELS = 4096 * 1024;
static constexpr int KREA2_VISION_ALIGN      = 32;   // patch_size * merge_size

// See src/llama-diffusion-internal.h for the contract.
int krea2_grounded_visual_tokens(int img_w, int img_h, int grounding_px) {
    if (img_w <= 0 || img_h <= 0) return 0;

    // 1. the grounding downscale (area, aspect-preserving, downscale-only) --
    //    the same rounding krea2_area_downscale_rgb applies.
    double w = img_w, h = img_h;
    if (grounding_px > 0 && std::max(img_w, img_h) > grounding_px) {
        const double s = (double)grounding_px / (double)std::max(img_w, img_h);
        w = std::max(1L, lround(img_w * s));
        h = std::max(1L, lround(img_h * s));
    }

    // 2. mtmd/transformers smart-resize (img_tool::calc_size_preserved_ratio).
    const auto round_by = [](double x) { return (int)llround(x / KREA2_VISION_ALIGN) * KREA2_VISION_ALIGN; };
    const auto ceil_by  = [](double x) { return (int)ceil (x / KREA2_VISION_ALIGN) * KREA2_VISION_ALIGN; };
    const auto floor_by = [](double x) { return (int)floor(x / KREA2_VISION_ALIGN) * KREA2_VISION_ALIGN; };

    int h_bar = std::max(KREA2_VISION_ALIGN, round_by(h));
    int w_bar = std::max(KREA2_VISION_ALIGN, round_by(w));
    if ((int64_t)h_bar * w_bar > KREA2_VISION_MAX_PIXELS) {
        const double beta = sqrt(h * w / (double)KREA2_VISION_MAX_PIXELS);
        h_bar = std::max(KREA2_VISION_ALIGN, floor_by(h / beta));
        w_bar = std::max(KREA2_VISION_ALIGN, floor_by(w / beta));
    } else if ((int64_t)h_bar * w_bar < KREA2_VISION_MIN_PIXELS) {
        const double beta = sqrt((double)KREA2_VISION_MIN_PIXELS / (h * w));
        h_bar = ceil_by(h * beta);
        w_bar = ceil_by(w * beta);
    }

    // 3. one token per 2x2 merged patch.
    return (h_bar / KREA2_VISION_ALIGN) * (w_bar / KREA2_VISION_ALIGN);
}

// See src/llama-diffusion-internal.h for the contract.
int krea2_grounded_row_estimate(int n_text_tokens, const int * img_w, const int * img_h,
                                int n_images, int grounding_px) {
    int rows = n_text_tokens;
    for (int i = 0; i < n_images; i++) {
        // <|vision_start|> + visual tokens + <|vision_end|>; mtmd emits the two
        // markers itself, so they are part of every reference's cost.
        rows += krea2_grounded_visual_tokens(img_w[i], img_h[i], grounding_px) + 2;
    }
    return rows;
}

// See src/llama-diffusion-internal.h for the contract.
void krea2_area_downscale_rgb(
    const unsigned char * src, int src_w, int src_h,
    std::vector<unsigned char> & dst, int & dst_w, int & dst_h,
    int grounding_px
) {
    dst_w = src_w;
    dst_h = src_h;
    if (grounding_px <= 0 || std::max(src_w, src_h) <= grounding_px) {
        return;
    }
    const double scale = (double)grounding_px / (double)std::max(src_w, src_h);
    dst_w = std::max(1, (int)llround(src_w * scale));
    dst_h = std::max(1, (int)llround(src_h * scale));

    dst.assign((size_t)dst_w * dst_h * 3, 0);
    for (int y = 0; y < dst_h; y++) {
        // Half-open source spans, as PIL/comfy's box filter uses.
        const double y0 = (double)y       * src_h / dst_h;
        const double y1 = (double)(y + 1) * src_h / dst_h;
        for (int x = 0; x < dst_w; x++) {
            const double x0 = (double)x       * src_w / dst_w;
            const double x1 = (double)(x + 1) * src_w / dst_w;
            double acc[3] = { 0.0, 0.0, 0.0 };
            double wsum = 0.0;
            for (int sy = (int)floor(y0); sy < (int)ceil(y1); sy++) {
                const double wy = std::min((double)sy + 1.0, y1) - std::max((double)sy, y0);
                if (wy <= 0.0) continue;
                for (int sx = (int)floor(x0); sx < (int)ceil(x1); sx++) {
                    const double wx = std::min((double)sx + 1.0, x1) - std::max((double)sx, x0);
                    if (wx <= 0.0) continue;
                    const double w = wx * wy;
                    const unsigned char * p = src + ((size_t)sy * src_w + sx) * 3;
                    acc[0] += w * p[0];
                    acc[1] += w * p[1];
                    acc[2] += w * p[2];
                    wsum   += w;
                }
            }
            unsigned char * q = dst.data() + ((size_t)y * dst_w + x) * 3;
            for (int c = 0; c < 3; c++) {
                const double v = (double)llround(wsum > 0.0 ? acc[c] / wsum : 0.0);
                q[c] = (unsigned char)std::min(255.0, std::max(0.0, v));
            }
        }
    }
}

// Copy any supported channel count into a packed RGB buffer.
static bool krea2_image_to_rgb(const struct llama_image * img,
                               std::vector<unsigned char> & rgb) {
    if (!img || !img->data || img->width <= 0 || img->height <= 0) return false;
    const size_t n = (size_t)img->width * img->height;
    if (img->channels == 3) {
        rgb.assign(img->data, img->data + n * 3);
        return true;
    }
    if (img->channels == 4 || img->channels == 1) {
        rgb.resize(n * 3);
        for (size_t i = 0; i < n; i++) {
            if (img->channels == 1) {
                rgb[i * 3 + 0] = rgb[i * 3 + 1] = rgb[i * 3 + 2] = img->data[i];
            } else {
                rgb[i * 3 + 0] = img->data[i * 4 + 0];
                rgb[i * 3 + 1] = img->data[i * 4 + 1];
                rgb[i * 3 + 2] = img->data[i * 4 + 2];
            }
        }
        return true;
    }
    fprintf(stderr, "krea2 grounding: unsupported channel count %d\n", img->channels);
    return false;
}

// ── Shared front half of the grounded encode ───────────────────────────────
//
// The prompt budget and the capacity pre-flight are needed TWICE: once by
// encode_prompt_krea2_grounded (which refuses on stderr, deep inside a render)
// and once by llama_diffusion_krea2_reference_preflight, which a server
// calls first so the caller gets a 4xx carrying the numbers instead of a bare
// 500. Factored out so the two answers cannot drift apart -- a preflight that
// says yes to a request the encode then refuses is worse than no preflight.

// grounding_px <= 0 -> the default; outside the trained band -> clamped.
static int krea2_normalize_grounding_px(int px, bool warn) {
    if (px <= 0) return KREA2_GROUNDING_PX_DEFAULT;
    if (px < KREA2_GROUNDING_PX_MIN || px > KREA2_GROUNDING_PX_MAX) {
        const int clamped = std::min(KREA2_GROUNDING_PX_MAX, std::max(KREA2_GROUNDING_PX_MIN, px));
        if (warn) {
            fprintf(stderr, "krea2: grounding_px %d is outside [%d, %d], clamped to %d "
                            "(the adapter was trained at 384..768)\n",
                px, KREA2_GROUNDING_PX_MIN, KREA2_GROUNDING_PX_MAX, clamped);
        }
        return clamped;
    }
    return px;
}

// The SAME template cap the text-only path applies (546 template tokens), with
// the surviving prompt re-rendered as text because mtmd tokenizes a string.
// Fills `bounded_prompt` and the template token count the pre-flight bounds.
static bool krea2_grounded_bounded_prompt(
    struct llama_diffusion_ctx * ctx,
    const char * prompt,
    std::string & bounded_prompt,
    int & n_text_tokens,
    std::string & err
) {
    bounded_prompt = (prompt && prompt[0] != '\0') ? prompt : "";
    n_text_tokens = 0;

    struct llama_model * te_model = ctx->text_encoder
        ? llama_text_encoder_get_t5_model(ctx->text_encoder) : nullptr;
    if (!te_model) {
        err = "the Krea-2 text encoder is not a decoder adapter";
        return false;
    }
    const struct llama_vocab * vocab = llama_model_get_vocab(te_model);
    if (!vocab) {
        err = "failed to get vocab from the Krea-2 text encoder";
        return false;
    }

    auto tokenize_all = [&](const char * text) {
        std::vector<llama_token> out;
        const int32_t len = (int32_t)strlen(text);
        out.resize(std::max<size_t>(64, (size_t)len));
        int n = llama_tokenize(vocab, text, len, out.data(), (int32_t)out.size(), false, true);
        if (n < 0 && n != std::numeric_limits<int>::min()) {
            out.resize((size_t)(-n));
            n = llama_tokenize(vocab, text, len, out.data(), (int32_t)out.size(), false, true);
        }
        if (n <= 0) { out.clear(); return out; }
        out.resize((size_t)n);
        return out;
    };

    const int suffix_len = qwen_template_suffix_len(vocab);
    const int max_tokens = KREA2_PROMPT_MAX_TOKENS + QWEN_IMAGE_TEMPLATE_DROP_TOKENS;

    std::string text_only = std::string(QWEN_IMAGE_TEMPLATE_PREFIX) + bounded_prompt
                          + QWEN_IMAGE_TEMPLATE_SUFFIX;
    std::vector<llama_token> toks = tokenize_all(text_only.c_str());
    if (toks.empty()) {
        err = "tokenization of the grounded template failed";
        return false;
    }
    if ((int)toks.size() > max_tokens) {
        const int before = (int)toks.size();
        qwen_template_truncate(toks, QWEN_IMAGE_TEMPLATE_DROP_TOKENS, suffix_len, max_tokens);
        // Re-render only the surviving PROMPT tokens: mtmd tokenizes a string,
        // so the truncation has to come back as text. The prompt run carries no
        // special tokens, so detokenize -> tokenize round-trips.
        const int keep = (int)toks.size() - QWEN_IMAGE_TEMPLATE_DROP_TOKENS - suffix_len;
        std::vector<char> buf((size_t)text_only.size() + 64);
        int n = llama_detokenize(vocab, toks.data() + QWEN_IMAGE_TEMPLATE_DROP_TOKENS,
            keep, buf.data(), (int32_t)buf.size(), false, false);
        if (n < 0) {
            buf.resize((size_t)(-n) + 1);
            n = llama_detokenize(vocab, toks.data() + QWEN_IMAGE_TEMPLATE_DROP_TOKENS,
                keep, buf.data(), (int32_t)buf.size(), false, false);
        }
        if (n < 0) {
            err = "failed to re-render the truncated prompt";
            return false;
        }
        bounded_prompt.assign(buf.data(), (size_t)n);
        fprintf(stderr, "encode_prompt_krea2_grounded: prompt truncated from %d to %d "
                        "template tokens\n", before, (int)toks.size());
    }
    n_text_tokens = std::min((int)toks.size(), max_tokens);
    return true;
}

// Would the grounded sequence fit the text encoder's context? Pure arithmetic
// (krea2_grounded_row_estimate reproduces both resizes exactly), so it runs
// before any image is preprocessed and before any decode.
static bool krea2_grounded_capacity_ok(
    struct llama_diffusion_ctx * ctx,
    int n_text_tokens,
    const struct llama_image * images, int n_images,
    int grounding_px,
    int * out_rows, int * out_n_ctx,
    std::string & err
) {
    std::vector<int> ws((size_t)n_images), hs((size_t)n_images);
    for (int i = 0; i < n_images; i++) {
        ws[(size_t)i] = images[i].width;
        hs[(size_t)i] = images[i].height;
    }
    const int rows = krea2_grounded_row_estimate(n_text_tokens, ws.data(), hs.data(),
                                                 n_images, grounding_px);
    struct llama_context * te_ctx = llama_text_encoder_get_t5_context(ctx->text_encoder);
    const int n_ctx = te_ctx ? (int)llama_n_ctx(te_ctx) : 0;
    if (out_rows)  *out_rows  = rows;
    if (out_n_ctx) *out_n_ctx = n_ctx;
    if (n_ctx > 0 && rows > n_ctx) {
        char buf[512];
        snprintf(buf, sizeof(buf),
            "the grounded prompt needs %d encoder rows (%d text + %d reference image(s) at "
            "grounding_px %d) but the text encoder context holds %d; use fewer or smaller "
            "references", rows, n_text_tokens, n_images, grounding_px, n_ctx);
        err = buf;
        return false;
    }
    return true;
}

// GROUNDED Krea-2 prompt encode: the same Qwen3-VL-4B forward and the same 12
// taps as encode_prompt_krea2, with N reference images SEEN by the encoder.
//
// Template (## Grounded encode in the resolved-facts note -- the community
// trainer's string, which the ComfyUI node reproduces verbatim):
//
//   <|im_start|>system\n<default system><|im_end|>\n<|im_start|>user\n
//   (<|vision_start|><|image_pad|><|vision_end|>) x N  <prompt>
//   <|im_end|>\n<|im_start|>assistant\n
//
// i.e. N vision blocks back to back in ONE user turn -- no separator, no
// per-image text -- and image order IS reference/frame order.
//
// THREE DELIBERATE DIVERGENCES FROM encode_prompt_qwen_image_multimodal, all of
// them defects that path carries:
//   1. The template handed to mtmd_tokenize contains only the media MARKER. mtmd
//      wraps QWEN3VL image chunks in <|vision_start|>/<|vision_end|> itself
//      (tools/mtmd/mtmd.cpp:289), so writing them by hand doubles them.
//   2. Output rows are counted, not positions. Under M-RoPE an image consumes
//      max(nx, ny) POSITIONS but produces nx*ny ROWS; using the position count to
//      index the output drops all but a fraction of the visual tokens.
//   3. The decode runs on the TEXT ENCODER's context, where the 12-tap capture
//      callback is installed. Decoding on ctx->vlm_ctx (which krea2 never loads)
//      would produce no taps at all.
//
// The 34-token system-prefix drop is UNCHANGED by the images: the second
// <|im_start|> is at index 31 and the drop is 31+3, which lands exactly on the
// first <|vision_start|>. Every visual token is kept in the conditioning.
//
// `grounding_px` <= 0 selects KREA2_GROUNDING_PX_DEFAULT rather than the
// reference node's "native resolution" -- a caller that forgot to set it gets
// the trained 768 cap instead of pushing a 4K reference through the vision
// tower. Anything outside [KREA2_GROUNDING_PX_MIN, KREA2_GROUNDING_PX_MAX] is
// clamped with a warning.
//
// BOUNDS, all applied before anything expensive happens:
//   * more than KREA2_MAX_REFERENCE_IMAGES references -> refused;
//   * the prompt is truncated by the SAME helper and the SAME 546-token template
//     cap the text-only path uses, so one prompt gets one text budget on both
//     paths instead of being trimmed on one and rejected on the other;
//   * a pre-flight row estimate (text + N x (visual tokens + 2 markers)) refuses,
//     naming the numbers, when the sequence would not fit the text encoder's
//     context -- rather than failing opaquely inside llama_decode.
//
// Returns [n_taps * 2560, n_kept] F32 -- the same layout encode_prompt_krea2
// returns, ready for llama_dit_krea2_fuse_text. `out_mask` (optional) gets
// the post-drop key-padding mask, which is ALL ONES here: the grounded layout is
// always compacted (the reference never pads the image-bearing template), so the
// caller must pass nullptr, not this vector, to the fusion.
static struct ggml_tensor * encode_prompt_krea2_grounded(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    const char * prompt,
    const struct llama_image * images,
    int n_images,
    int grounding_px,
    std::vector<float> * out_mask = nullptr,
    std::vector<int32_t> * out_tokens = nullptr
) {
    if (!ctx || !gctx) return nullptr;

    // Explicit text-only fallback (the reference node has the same branch): with
    // no references the grounded path IS the old behaviour, so do not fork it.
    if (!images || n_images <= 0) {
        return encode_prompt_krea2(ctx, gctx, prompt, out_mask);
    }

    if (!ctx->text_encoder) {
        fprintf(stderr, "%s: Krea-2 text encoder not loaded\n", __func__);
        return nullptr;
    }
    if (!ctx->mmproj) {
        fprintf(stderr, "%s: reference images need the Krea-2 vision tower; "
                        "put mmproj-F16.gguf next to the model\n", __func__);
        return nullptr;
    }
    if (n_images > KREA2_MAX_REFERENCE_IMAGES) {
        fprintf(stderr, "%s: %d reference images requested, the maximum is %d\n",
            __func__, n_images, KREA2_MAX_REFERENCE_IMAGES);
        return nullptr;
    }
    grounding_px = krea2_normalize_grounding_px(grounding_px, /*warn=*/true);

    struct llama_model * te_model = llama_text_encoder_get_t5_model(ctx->text_encoder);
    if (!te_model) {
        fprintf(stderr, "%s: Krea-2 text encoder is not a decoder adapter\n", __func__);
        return nullptr;
    }

    // ---- prompt budget: the SAME cap the text-only path applies -------------
    //
    // Without this a long prompt is silently truncated on the text-only path
    // (qwen_template_truncate at max_tokens + 34 = 546) and hard-errors on the
    // grounded one deep inside llama_decode. Same helper, same limit, so a
    // given prompt gets the same text budget either way; the visual tokens are
    // on top of that budget, and the pre-flight below is what bounds THEM.
    std::string bounded_prompt;
    int n_text_tokens = 0;
    {
        std::string err;
        if (!krea2_grounded_bounded_prompt(ctx, prompt, bounded_prompt, n_text_tokens, err)) {
            fprintf(stderr, "%s: %s\n", __func__, err.c_str());
            return nullptr;
        }
    }

    // ---- pre-flight capacity check -----------------------------------------
    //
    // Runs BEFORE the vision tower and before any decode, so an over-capacity
    // request costs nothing and reports the numbers rather than surfacing as a
    // bare "encode failed" out of llama_decode. A server calls the same
    // check up front (llama_diffusion_krea2_reference_preflight) and turns
    // this message into a 400.
    {
        std::string err;
        int rows = 0, n_ctx = 0;
        if (!krea2_grounded_capacity_ok(ctx, n_text_tokens, images, n_images, grounding_px,
                                        &rows, &n_ctx, err)) {
            fprintf(stderr, "%s: %s\n", __func__, err.c_str());
            return nullptr;
        }
        if (diffusion_debug) {
            fprintf(stderr, "%s: pre-flight %d rows (%d text + %d image(s)) of %d\n",
                __func__, rows, n_text_tokens, n_images, n_ctx);
        }
    }

    // ---- reference images -> mtmd bitmaps (area downscale first) ------------
    std::vector<std::vector<unsigned char>> rgb_bufs((size_t)n_images);
    std::vector<mtmd_bitmap *> bitmaps;
    bitmaps.reserve((size_t)n_images);
    auto free_bitmaps = [&]() { for (mtmd_bitmap * b : bitmaps) mtmd_bitmap_free(b); bitmaps.clear(); };

    for (int i = 0; i < n_images; i++) {
        std::vector<unsigned char> rgb;
        if (!krea2_image_to_rgb(&images[i], rgb)) { free_bitmaps(); return nullptr; }
        int w = images[i].width, h = images[i].height;
        std::vector<unsigned char> scaled;
        int sw = w, sh = h;
        krea2_area_downscale_rgb(rgb.data(), w, h, scaled, sw, sh, grounding_px);
        if (!scaled.empty()) rgb.swap(scaled);
        rgb_bufs[(size_t)i].swap(rgb);
        mtmd_bitmap * bmp = mtmd_bitmap_init(sw, sh, rgb_bufs[(size_t)i].data());
        if (!bmp) {
            fprintf(stderr, "%s: failed to create bitmap for reference %d\n", __func__, i);
            free_bitmaps();
            return nullptr;
        }
        bitmaps.push_back(bmp);
        if (diffusion_debug) {
            fprintf(stderr, "%s: reference %d: %dx%d -> %dx%d (grounding_px %d)\n",
                __func__, i, w, h, sw, sh, grounding_px);
        }
    }

    // ---- the grounded template ---------------------------------------------
    const char * marker = mtmd_default_marker();
    std::string tmpl = QWEN_IMAGE_TEMPLATE_PREFIX;
    for (int i = 0; i < n_images; i++) tmpl += marker;   // mtmd adds vision_start/end
    tmpl += bounded_prompt;
    tmpl += QWEN_IMAGE_TEMPLATE_SUFFIX;

    mtmd_input_text input_text = { tmpl.c_str(), /*add_special=*/false, /*parse_special=*/true };
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    int32_t tok_res = mtmd_tokenize(ctx->mmproj, chunks, &input_text,
                                    (const mtmd_bitmap **)bitmaps.data(),
                                    (size_t)bitmaps.size());
    free_bitmaps();
    if (tok_res != 0) {
        fprintf(stderr, "%s: mtmd_tokenize failed: %d\n", __func__, tok_res);
        mtmd_input_chunks_free(chunks);
        return nullptr;
    }

    // ---- chunks -> encoder segments ----------------------------------------
    const bool use_mrope   = mtmd_decode_use_mrope(ctx->mmproj);
    const bool non_causal  = mtmd_decode_use_non_causal(ctx->mmproj);
    const int  n_embd_inp  = llama_model_n_embd_inp(te_model);
    const size_t n_chunks  = mtmd_input_chunks_size(chunks);

    std::vector<struct llama_text_encoder_segment> segments;
    std::vector<std::vector<float>> embd_store;   // one owned copy per image chunk:
                                                  // mtmd_get_output_embd returns a
                                                  // SHARED buffer the next encode
                                                  // overwrites.
    std::vector<int32_t> all_tokens;
    int total_rows = 0;
    bool ok = true;

    segments.reserve(n_chunks);
    embd_store.reserve(n_chunks);

    for (size_t ci = 0; ci < n_chunks && ok; ci++) {
        const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks, ci);
        struct llama_text_encoder_segment seg = {};
        seg.non_causal = 0;

        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n_tok = 0;
            const llama_token * toks = mtmd_input_chunk_get_tokens_text(chunk, &n_tok);
            if (n_tok == 0) continue;
            seg.tokens   = toks;
            seg.n_tokens = (int32_t)n_tok;
            seg.n_pos    = (int32_t)n_tok;
            all_tokens.insert(all_tokens.end(), toks, toks + n_tok);
        } else {
            if (mtmd_encode_chunk(ctx->mmproj, chunk) != 0) {
                fprintf(stderr, "%s: vision tower failed on chunk %zu\n", __func__, ci);
                ok = false;
                break;
            }
            const int32_t n_img = (int32_t)mtmd_input_chunk_get_n_tokens(chunk);
            const mtmd_image_tokens * it = mtmd_input_chunk_get_tokens_image(chunk);
            embd_store.emplace_back(mtmd_get_output_embd(ctx->mmproj),
                                    mtmd_get_output_embd(ctx->mmproj) + (size_t)n_img * n_embd_inp);
            seg.embd     = embd_store.back().data();
            seg.n_tokens = n_img;
            seg.n_pos    = (int32_t)mtmd_input_chunk_get_n_pos(chunk);
            seg.grid_nx  = it ? (int32_t)mtmd_image_tokens_get_nx(it) : 0;
            seg.grid_ny  = it ? (int32_t)mtmd_image_tokens_get_ny(it) : 0;
            seg.non_causal = non_causal ? 1 : 0;
            // The visual rows have no token ids; record the marker-replaced span
            // as the image-pad token so out_tokens stays row-aligned.
            all_tokens.insert(all_tokens.end(), (size_t)n_img, -1);
            if (diffusion_debug) {
                fprintf(stderr, "%s: reference chunk %zu: grid %dx%d -> %d tokens, %d positions\n",
                    __func__, ci, seg.grid_nx, seg.grid_ny, n_img, seg.n_pos);
            }
        }
        total_rows += seg.n_tokens;
        segments.push_back(seg);
    }

    if (!ok || segments.empty()) {
        mtmd_input_chunks_free(chunks);
        return nullptr;
    }
    if (total_rows <= QWEN_IMAGE_TEMPLATE_DROP_TOKENS) {
        fprintf(stderr, "%s: only %d encoded rows, cannot drop %d prefix tokens\n",
            __func__, total_rows, QWEN_IMAGE_TEMPLATE_DROP_TOKENS);
        mtmd_input_chunks_free(chunks);
        return nullptr;
    }

    struct llama_text_encoder_output out = llama_text_encoder_encode_t5_segments(
        ctx->text_encoder, gctx, segments.data(), (int)segments.size(), use_mrope);
    mtmd_input_chunks_free(chunks);

    if (!out.last_hidden_state) {
        fprintf(stderr, "%s: grounded Krea-2 encode failed (%d rows over %zu segments)\n",
            __func__, total_rows, segments.size());
        return nullptr;
    }

    struct ggml_tensor * caps = out.last_hidden_state;   // [n_taps*2560, total_rows]
    const int64_t stack_dim = caps->ne[0];
    if (caps->ne[1] != total_rows) {
        fprintf(stderr, "%s: encoder returned %lld rows, expected %d\n",
            __func__, (long long)caps->ne[1], total_rows);
        return nullptr;
    }
    if (ctx->dit) {
        const struct llama_dit_params dp = llama_dit_get_params(ctx->dit);
        if (dp.refiner_taps > 0 && dp.refiner_dim > 0 &&
            stack_dim != (int64_t)dp.refiner_taps * dp.refiner_dim) {
            fprintf(stderr, "%s: tap stack width %lld does not match the refiner's %d\n",
                __func__, (long long)stack_dim, dp.refiner_taps * dp.refiner_dim);
            return nullptr;
        }
    }

    const int64_t keep = total_rows - QWEN_IMAGE_TEMPLATE_DROP_TOKENS;
    struct ggml_tensor * trimmed = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, stack_dim, keep);
    memcpy(trimmed->data,
           (const float *)caps->data + (int64_t)QWEN_IMAGE_TEMPLATE_DROP_TOKENS * stack_dim,
           (size_t)keep * stack_dim * sizeof(float));

    if (out_mask) {
        out_mask->assign((size_t)keep, 1.0f);
    }
    if (out_tokens) {
        out_tokens->assign(all_tokens.begin(), all_tokens.end());
    }

    fprintf(stderr, "%s: grounded krea2 taps [%lld, %lld] from %d reference image(s) "
                    "(dropped %d prefix tokens of %d)\n",
        __func__, (long long)stack_dim, (long long)keep, n_images,
        QWEN_IMAGE_TEMPLATE_DROP_TOKENS, total_rows);

    return trimmed;
}

// See src/llama-diffusion-internal.h for the contract. Test-only entry point
// into the krea2 text conditioning path (prompt -> taps -> text-fusion refiner);
// it runs exactly the same two calls llama_diffusion_generate runs.
struct ggml_tensor * krea2_encode_text_taps(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    const char * prompt,
    std::vector<int32_t> * out_tokens,
    std::vector<float> * out_mask
) {
    if (!ctx || !gctx || !ctx->dit || !ctx->text_encoder) return nullptr;

    struct qwen_template_opts opts;
    opts.multi_layer = true;
    opts.pad_to_max  = krea2_pad_to_max_enabled();
    opts.out_tokens  = out_tokens;
    opts.out_mask    = out_mask;
    const struct llama_dit_params dp = llama_dit_get_params(ctx->dit);
    if (dp.refiner_taps > 0 && dp.refiner_dim > 0) {
        opts.expected_width = dp.refiner_taps * dp.refiner_dim;
    }

    return encode_prompt_qwen_template(ctx, gctx, prompt, opts);
}

struct ggml_tensor * krea2_encode_and_fuse_text(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    const char * prompt,
    std::vector<int32_t> * out_tokens,
    std::vector<float> * out_mask
) {
    if (!ctx || !gctx || !ctx->dit || !ctx->text_encoder) return nullptr;

    struct ggml_tensor * taps = krea2_encode_text_taps(ctx, gctx, prompt, out_tokens, out_mask);
    if (!taps) return nullptr;

    // Same rule as the production path: an ALL-VALID mask must be passed as
    // nullptr, not as a vector of ones. Passing ones would add a zero-valued bias
    // ggml_add into the refiner graph -- harmless numerically, but it would make
    // the hook's graph differ from the one llama_diffusion_generate builds,
    // which is exactly what this hook exists to reproduce.
    bool has_pad = false;
    if (out_mask) {
        for (float m : *out_mask) { if (m < 0.5f) { has_pad = true; break; } }
    }
    const float * mask_ptr = has_pad ? out_mask->data() : nullptr;

    llama_dit_krea2_set_text_mask(ctx->dit, mask_ptr,
        has_pad ? (int)out_mask->size() : 0);

    return llama_dit_krea2_fuse_text(ctx->dit, gctx, taps, mask_ptr);
}

// See src/llama-diffusion-internal.h for the contract. Test-only entry point
// into the GROUNDED krea2 text conditioning path.
struct ggml_tensor * krea2_encode_and_fuse_text_grounded(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    const char * prompt,
    const struct llama_image * images,
    int n_images,
    int grounding_px,
    std::vector<int32_t> * out_tokens,
    std::vector<float> * out_mask
) {
    if (!ctx || !gctx || !ctx->dit || !ctx->text_encoder) return nullptr;

    struct ggml_tensor * taps = encode_prompt_krea2_grounded(
        ctx, gctx, prompt, images, n_images, grounding_px, out_mask, out_tokens);
    if (!taps) return nullptr;

    // The grounded layout is always compacted, so the mask is all ones and MUST
    // be passed as nullptr -- same rule as the text-only hook, so the graph stays
    // byte-identical to the one the production path builds.
    bool has_pad = false;
    if (out_mask) {
        for (float m : *out_mask) { if (m < 0.5f) { has_pad = true; break; } }
    }
    const float * mask_ptr = has_pad ? out_mask->data() : nullptr;

    llama_dit_krea2_set_text_mask(ctx->dit, mask_ptr,
        has_pad ? (int)out_mask->size() : 0);

    return llama_dit_krea2_fuse_text(ctx->dit, gctx, taps, mask_ptr);
}

// See the contract in include/llama-diffusion.h. Runs the SAME prompt
// budget and the SAME row estimate encode_prompt_krea2_grounded runs, so a
// server can answer 4xx with the numbers instead of letting the render fail.
int llama_diffusion_krea2_reference_preflight(
    struct llama_diffusion_ctx * ctx,
    const char * prompt,
    const struct llama_image * images, int n_images,
    int grounding_px,
    char * err, int err_size
) {
    auto fail = [&](const std::string & msg) {
        if (err && err_size > 0) {
            snprintf(err, (size_t)err_size, "%s", msg.c_str());
        }
        return -1;
    };
    if (err && err_size > 0) err[0] = '\0';

    if (!ctx) return fail("no diffusion context");
    if (ctx->params.type != LLAMA_DIFFUSION_KREA2_TURBO &&
        ctx->params.type != LLAMA_DIFFUSION_KREA2_BASE) {
        return fail(std::string(llama_diffusion_type_name(ctx->params.type)) +
                    " has no grounded reference path");
    }
    if (n_images <= 0 || !images) {
        return 0;   // no references is always fine: this is the text-only path
    }
    if (!ctx->text_encoder) return fail("the Krea-2 text encoder is not loaded");
    if (!ctx->mmproj) {
        return fail("reference images need the Krea-2 vision tower; put mmproj-F16.gguf "
                    "next to the model");
    }
    if (n_images > KREA2_MAX_REFERENCE_IMAGES) {
        return fail(std::to_string(n_images) + " reference images requested, the maximum is " +
                    std::to_string(KREA2_MAX_REFERENCE_IMAGES));
    }

    // Not warned about here: the API layer refuses an out-of-range grounding_px
    // outright, so a value reaching this point is either in range or came from
    // a library caller that accepted the clamp.
    grounding_px = krea2_normalize_grounding_px(grounding_px, /*warn=*/false);

    std::string bounded_prompt, msg;
    int n_text_tokens = 0;
    if (!krea2_grounded_bounded_prompt(ctx, prompt, bounded_prompt, n_text_tokens, msg)) {
        return fail(msg);
    }
    if (!krea2_grounded_capacity_ok(ctx, n_text_tokens, images, n_images, grounding_px,
                                    nullptr, nullptr, msg)) {
        return fail(msg);
    }
    return 0;
}

// Encode text + image using Qwen2.5-VL with mmproj vision tower
// This injects visual features from the reference image into the text embedding sequence,
// enabling the DiT to condition on both text description and image content.
static struct ggml_tensor * encode_prompt_qwen_image_multimodal(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    const char * prompt,
    const struct llama_image * image
) {
    if (!ctx || !gctx) return nullptr;

    if (!ctx->vlm_model || !ctx->vlm_ctx || !ctx->mmproj) {
        fprintf(stderr, "%s: requires VLM + mmproj loaded\n", __func__);
        return nullptr;
    }

    if (!image || !image->data || image->width <= 0 || image->height <= 0) {
        fprintf(stderr, "%s: invalid image\n", __func__);
        return nullptr;
    }

    // Convert image to RGB if needed (mtmd_bitmap expects nx * ny * 3 RGB data)
    std::vector<unsigned char> rgb_buf;
    const unsigned char * rgb_data = image->data;
    if (image->channels == 4) {
        // RGBA -> RGB: strip alpha channel
        rgb_buf.resize(image->width * image->height * 3);
        for (int i = 0; i < image->width * image->height; i++) {
            rgb_buf[i * 3 + 0] = image->data[i * 4 + 0];
            rgb_buf[i * 3 + 1] = image->data[i * 4 + 1];
            rgb_buf[i * 3 + 2] = image->data[i * 4 + 2];
        }
        rgb_data = rgb_buf.data();
    } else if (image->channels == 1) {
        // Grayscale -> RGB
        rgb_buf.resize(image->width * image->height * 3);
        for (int i = 0; i < image->width * image->height; i++) {
            rgb_buf[i * 3 + 0] = image->data[i];
            rgb_buf[i * 3 + 1] = image->data[i];
            rgb_buf[i * 3 + 2] = image->data[i];
        }
        rgb_data = rgb_buf.data();
    } else if (image->channels != 3) {
        fprintf(stderr, "%s: unsupported channel count: %d\n", __func__, image->channels);
        return nullptr;
    }

    // Create bitmap from image pixels
    mtmd_bitmap * bmp = mtmd_bitmap_init(image->width, image->height, rgb_data);
    if (!bmp) {
        fprintf(stderr, "%s: failed to create bitmap\n", __func__);
        return nullptr;
    }

    // Build multimodal template with media marker
    const char * user_text = (prompt && prompt[0] != '\0') ? prompt : "";
    const char * marker = mtmd_default_marker();

    // Multimodal template with vision tokens + text
    std::string template_str;
    template_str += "<|im_start|>system\n";
    template_str += "Describe the image by detailing the color, shape, size, texture, quantity, text, ";
    template_str += "spatial relationships of the objects and background:<|im_end|>\n";
    template_str += "<|im_start|>user\n";
    template_str += "<|vision_start|>";
    template_str += marker;
    template_str += "<|vision_end|>\n";
    if (user_text[0] != '\0') {
        template_str += user_text;
    }
    template_str += "<|im_end|>\n";
    template_str += "<|im_start|>assistant\n";

    if (diffusion_debug) {
        fprintf(stderr, "%s: multimodal template length: %zu chars\n",
            __func__, template_str.size());
    }

    // Tokenize with mtmd (handles image preprocessing and marker replacement)
    mtmd_input_text input_text = {
        template_str.c_str(),
        false,  // add_special = false (template has special tokens)
        true,   // parse_special = true (parse <|im_start|> etc.)
    };

    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    const mtmd_bitmap * bitmaps[] = { bmp };

    int32_t tok_res = mtmd_tokenize(ctx->mmproj, chunks, &input_text, bitmaps, 1);
    if (tok_res != 0) {
        fprintf(stderr, "%s: mtmd_tokenize failed: %d\n", __func__, tok_res);
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bmp);
        return nullptr;
    }

    size_t n_chunks = mtmd_input_chunks_size(chunks);
    if (diffusion_debug) {
        fprintf(stderr, "%s: tokenized into %zu chunks\n", __func__, n_chunks);
    }

    // Clear KV cache for fresh encoding
    llama_memory_t mem = llama_get_memory(ctx->vlm_ctx);
    if (mem) {
        llama_memory_clear(mem, true);
    }

    // Check if model uses M-RoPE (Qwen2.5-VL does)
    bool use_mrope = mtmd_decode_use_mrope(ctx->mmproj);
    int n_pos_per_embd = use_mrope ? 4 : 1;
    int n_mmproj_embd = llama_model_n_embd_inp(ctx->vlm_model);

    // Process each chunk manually with logits=true for all tokens
    // (mtmd helpers set logits=false, but we need embeddings at every position)
    llama_pos n_past = 0;

    for (size_t ci = 0; ci < n_chunks; ci++) {
        const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks, ci);
        auto chunk_type = mtmd_input_chunk_get_type(chunk);

        if (chunk_type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            // Text chunk: decode with logits=true for all tokens
            size_t n_tokens;
            const llama_token * tokens = mtmd_input_chunk_get_tokens_text(chunk, &n_tokens);

            struct llama_batch batch = llama_batch_init((int)n_tokens, 0, 1);
            batch.n_tokens = (int)n_tokens;

            for (size_t i = 0; i < n_tokens; i++) {
                batch.token[i]    = tokens[i];
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i]   = 1;  // embeddings at all positions

                if (use_mrope) {
                    // M-RoPE: all dimensions advance together for text
                    // pos layout: [n_tokens * 4] where each group of n_tokens is one dimension
                    // For text, all 4 dimensions use the same position
                    // llama_batch doesn't directly support M-RoPE pos layout,
                    // but the pos field is used as the base position
                    batch.pos[i] = n_past + (llama_pos)i;
                } else {
                    batch.pos[i] = n_past + (llama_pos)i;
                }
            }

            if (llama_decode(ctx->vlm_ctx, batch) != 0) {
                fprintf(stderr, "%s: failed to decode text chunk %zu\n", __func__, ci);
                llama_batch_free(batch);
                mtmd_input_chunks_free(chunks);
                mtmd_bitmap_free(bmp);
                return nullptr;
            }

            n_past += (llama_pos)n_tokens;
            llama_batch_free(batch);

        } else if (chunk_type == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            // Image chunk: encode through vision tower, then decode with logits=true

            // Step 1: Encode image through mmproj
            int32_t enc_res = mtmd_encode_chunk(ctx->mmproj, chunk);
            if (enc_res != 0) {
                fprintf(stderr, "%s: mtmd_encode_chunk failed: %d\n", __func__, enc_res);
                mtmd_input_chunks_free(chunks);
                mtmd_bitmap_free(bmp);
                return nullptr;
            }

            float * embd = mtmd_get_output_embd(ctx->mmproj);
            int32_t n_img_tokens = (int32_t)mtmd_input_chunk_get_n_tokens(chunk);

            if (diffusion_debug) {
                fprintf(stderr, "%s: image encoded -> %d tokens, embd_dim=%d\n",
                    __func__, n_img_tokens, n_mmproj_embd);
            }

            // Step 2: Decode image embeddings through VLM with logits=true
            // Create batch with embedding input (not token input)
            std::vector<llama_pos>      img_pos(n_img_tokens * n_pos_per_embd);
            std::vector<int32_t>        img_n_seq_id(n_img_tokens);
            std::vector<llama_seq_id>   img_seq_id_0(1, 0);
            std::vector<llama_seq_id *> img_seq_ids(n_img_tokens);
            std::vector<int8_t>         img_logits(n_img_tokens, 1);  // logits=true for all

            if (use_mrope) {
                // M-RoPE 2D positioning for image tokens
                const mtmd_image_tokens * img_tokens = mtmd_input_chunk_get_tokens_image(chunk);
                int nx = (int)mtmd_image_tokens_get_nx(img_tokens);
                int ny = (int)mtmd_image_tokens_get_ny(img_tokens);

                for (int y = 0; y < ny; y++) {
                    for (int x = 0; x < nx; x++) {
                        int i = y * nx + x;
                        img_pos[i]                        = n_past;          // batch dim
                        img_pos[i + n_img_tokens]         = n_past + y;      // y dim
                        img_pos[i + n_img_tokens * 2]     = n_past + x;      // x dim
                        img_pos[i + n_img_tokens * 3]     = 0;               // unused
                    }
                }
            } else {
                for (int i = 0; i < n_img_tokens; i++) {
                    img_pos[i] = n_past + i;
                }
            }

            for (int i = 0; i < n_img_tokens; i++) {
                img_n_seq_id[i] = 1;
                img_seq_ids[i] = img_seq_id_0.data();
            }

            llama_batch img_batch = {
                /*n_tokens       =*/ n_img_tokens,
                /*tokens         =*/ nullptr,
                /*embd           =*/ embd,
                /*pos            =*/ img_pos.data(),
                /*n_seq_id       =*/ img_n_seq_id.data(),
                /*seq_id         =*/ img_seq_ids.data(),
                /*logits         =*/ img_logits.data(),
            };

            // Handle non-causal attention if needed
            bool use_non_causal = mtmd_decode_use_non_causal(ctx->mmproj);
            if (use_non_causal) {
                llama_set_causal_attn(ctx->vlm_ctx, false);
            }

            if (llama_decode(ctx->vlm_ctx, img_batch) != 0) {
                fprintf(stderr, "%s: failed to decode image embeddings\n", __func__);
                if (use_non_causal) {
                    llama_set_causal_attn(ctx->vlm_ctx, true);
                }
                mtmd_input_chunks_free(chunks);
                mtmd_bitmap_free(bmp);
                return nullptr;
            }

            if (use_non_causal) {
                llama_set_causal_attn(ctx->vlm_ctx, true);
            }

            // n_pos includes the four M-RoPE coordinate planes, but the VLM
            // embedding buffer has one row per image token. Advance the
            // sequence by token rows, otherwise the text embeddings are
            // shifted past the image rows and the DiT receives corrupted
            // conditioning.
            n_past += (llama_pos)n_img_tokens;
        }
    }

    // Extract embeddings from the VLM
    int n_embd = llama_model_n_embd(ctx->vlm_model);
    int total_tokens = (int)n_past;

    // Drop template prefix tokens (same as text-only encoding)
    int drop = std::min(QWEN_IMAGE_TEMPLATE_DROP_TOKENS, total_tokens);
    int n_output_tokens = total_tokens - drop;
    if (n_output_tokens <= 0) {
        n_output_tokens = 1;
        drop = total_tokens - 1;
    }

    if (diffusion_debug) {
        fprintf(stderr, "%s: total %d tokens, dropping %d prefix, output %d tokens\n",
            __func__, total_tokens, drop, n_output_tokens);
    }

    // Create tensor for text+vision embeddings [n_embd, n_output_tokens]
    struct ggml_tensor * text_embed = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd, n_output_tokens);

    bool got_embeddings = false;
    // Multimodal batches mark only selected rows in batch.logits, while
    // embeddings mode produces a dense row for every decoded token. Resolve
    // the dense buffer directly so image rows are not replaced by zeros.
    float * all_embeddings = llama_get_embeddings(ctx->vlm_ctx);
    if (all_embeddings) {
        memcpy((float *)text_embed->data,
               all_embeddings + (size_t) drop * n_embd,
               (size_t) n_output_tokens * n_embd * sizeof(float));
        got_embeddings = true;
    } else {
        memset((float *)text_embed->data, 0,
               (size_t) n_output_tokens * n_embd * sizeof(float));
    }

    if (!got_embeddings) {
        fprintf(stderr, "%s: warning: no embeddings returned from VLM\n", __func__);
    }

    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bmp);

    return text_embed;
}

struct ggml_tensor * llama_diffusion_encode_image(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    const struct llama_image * image
) {
    if (!ctx || !gctx || !image || !image->data) return nullptr;
    if (!ctx->vae) {
        fprintf(stderr, "%s: VAE not loaded\n", __func__);
        return nullptr;
    }

    // Auto-dispatch to tiled encode when tiling is explicitly enabled
    if (ctx->memory_params.vae_tile_size > 0) {
        return llama_diffusion_encode_image_tiled(ctx, gctx, image,
            ctx->memory_params.vae_tile_size, ctx->memory_params.vae_tile_overlap);
    }

    // Convert image to tensor
    struct ggml_tensor * img_tensor = llama_media_to_tensor(gctx, image);
    if (!img_tensor) {
        fprintf(stderr, "%s: failed to convert image to tensor\n", __func__);
        return nullptr;
    }

    // Normalize to [-1, 1] (VAE expects this range)
    float * data = (float *)img_tensor->data;
    size_t n = ggml_nelements(img_tensor);
    for (size_t i = 0; i < n; i++) {
        data[i] = data[i] * 2.0f - 1.0f;  // [0,1] -> [-1,1]
    }

    // Encode to latent space
    struct ggml_tensor * latent = llama_vae_encode(ctx->vae, gctx, img_tensor);
    if (!latent) {
        // Symmetric with decode: no silent switch to tiled encode. See the
        // comment in llama_diffusion_decode_latent.
        fprintf(stderr, "%s: VAE encode failed, including the host-resident retry. "
                        "Not substituting tiled encode: it would silently change the "
                        "latents. Set vae_tile_size to request tiling deliberately.\n",
                __func__);
        return nullptr;
    }

    // Scale/normalize latents
    // Qwen-Image/Wan use per-channel mean/std normalization (inverse of decode's denormalization)
    bool is_qwen_latent = (ctx->params.type == LLAMA_DIFFUSION_QWEN_IMAGE ||
                           ctx->params.type == LLAMA_DIFFUSION_QWEN_IMAGE_EDIT ||
                           ctx->params.type == LLAMA_DIFFUSION_QWEN_IMAGE_21 ||
                           ctx->params.type == LLAMA_DIFFUSION_KREA2_TURBO ||
                           ctx->params.type == LLAMA_DIFFUSION_KREA2_BASE ||
                           ctx->params.type == LLAMA_DIFFUSION_WAN ||
                           ctx->params.type == LLAMA_DIFFUSION_WAN_MOE);
    if (is_qwen_latent) {
        // Per-channel normalize: (latent - mean) / std
        // This is the inverse of decode's denormalization: latent * std + mean
        float * lat_data = (float *)latent->data;
        int64_t W = latent->ne[0];
        int64_t H = latent->ne[1];
        int64_t C = latent->ne[2];
        int64_t spatial = W * H;

        const bool is_qwen21 = ctx->params.type == LLAMA_DIFFUSION_QWEN_IMAGE_21;
        const float * means = is_qwen21 ? QWEN21_LATENTS_MEAN : QWEN_LATENTS_MEAN;
        const float * stds = is_qwen21 ? QWEN21_LATENTS_STD : QWEN_LATENTS_STD;
        for (int64_t c = 0; c < C && c < (is_qwen21 ? 64 : 16); c++) {
            for (int64_t i = 0; i < spatial; i++) {
                lat_data[c * spatial + i] = (lat_data[c * spatial + i] - means[c]) / stds[c];
            }
        }
    } else {
        llama_vae_scale_latents(ctx->vae, latent);
    }

    return latent;
}

struct llama_image * llama_diffusion_decode_latent(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * latent
) {
    if (!ctx || !gctx || !latent) return nullptr;
    if (!ctx->vae) {
        fprintf(stderr, "%s: VAE not loaded\n", __func__);
        return nullptr;
    }

    // Auto-dispatch to tiled decode when tiling is explicitly enabled
    if (ctx->memory_params.vae_tile_size > 0) {
        return llama_diffusion_decode_latent_tiled(ctx, gctx, latent,
            ctx->memory_params.vae_tile_size, ctx->memory_params.vae_tile_overlap);
    }

    // Create a mutable copy of the latent for unscaling
    struct ggml_tensor * lat = ggml_dup_tensor(gctx, latent);
    if (!lat) {
        fprintf(stderr, "%s: ggml_dup_tensor failed (out of context memory?)\n", __func__);
        return nullptr;
    }

    memcpy(lat->data, latent->data, ggml_nbytes(latent));

    // Qwen-Image and Wan use Wan21 latent format with per-channel mean/std normalization
    // instead of a single global scale/shift factor
    bool is_qwen_latent = (ctx->params.type == LLAMA_DIFFUSION_QWEN_IMAGE ||
                           ctx->params.type == LLAMA_DIFFUSION_QWEN_IMAGE_EDIT ||
                           ctx->params.type == LLAMA_DIFFUSION_QWEN_IMAGE_21 ||
                           ctx->params.type == LLAMA_DIFFUSION_KREA2_TURBO ||
                           ctx->params.type == LLAMA_DIFFUSION_KREA2_BASE ||
                           ctx->params.type == LLAMA_DIFFUSION_WAN ||
                           ctx->params.type == LLAMA_DIFFUSION_WAN_MOE);
    if (is_qwen_latent) {
        // Denormalize per channel: latent = latent * latents_std + latents_mean
        float * lat_data = (float *)lat->data;
        int64_t W = lat->ne[0];
        int64_t H = lat->ne[1];
        int64_t C = lat->ne[2];
        int64_t spatial = W * H;

        // Debug: print per-channel raw latent stats
        if (diffusion_debug) {
            float gmin = lat_data[0], gmax = lat_data[0], gsum = 0;
            size_t total = (size_t)(C * spatial);
            for (size_t i = 0; i < total; i++) {
                gmin = std::min(gmin, lat_data[i]);
                gmax = std::max(gmax, lat_data[i]);
                gsum += lat_data[i];
            }
            fprintf(stderr, "%s: [DEBUG] raw latent: min=%.4f max=%.4f mean=%.4f\n",
                    __func__, gmin, gmax, gsum / total);
            for (int64_t ch = 0; ch < std::min(C, (int64_t)4); ch++) {
                float cmin = lat_data[ch * spatial], cmax = cmin, csum = 0;
                for (int64_t i = 0; i < spatial; i++) {
                    float v = lat_data[ch * spatial + i];
                    cmin = std::min(cmin, v);
                    cmax = std::max(cmax, v);
                    csum += v;
                }
                fprintf(stderr, "%s: [DEBUG]   ch%lld: min=%.4f max=%.4f mean=%.4f (→denorm: min=%.4f max=%.4f mean=%.4f)\n",
                        __func__, (long long)ch, cmin, cmax, csum / spatial,
                        cmin * QWEN_LATENTS_STD[ch] + QWEN_LATENTS_MEAN[ch],
                        cmax * QWEN_LATENTS_STD[ch] + QWEN_LATENTS_MEAN[ch],
                        (csum / spatial) * QWEN_LATENTS_STD[ch] + QWEN_LATENTS_MEAN[ch]);
            }
        }

        const bool is_qwen21 = ctx->params.type == LLAMA_DIFFUSION_QWEN_IMAGE_21;
        const float * means = is_qwen21 ? QWEN21_LATENTS_MEAN : QWEN_LATENTS_MEAN;
        const float * stds = is_qwen21 ? QWEN21_LATENTS_STD : QWEN_LATENTS_STD;
        for (int64_t c = 0; c < C && c < (is_qwen21 ? 64 : 16); c++) {
            for (int64_t i = 0; i < spatial; i++) {
                lat_data[c * spatial + i] = lat_data[c * spatial + i] * stds[c] + means[c];
            }
        }

        // Debug: print denormalized latent stats
        if (diffusion_debug) {
            float vmin = lat_data[0], vmax = lat_data[0], vsum = 0;
            size_t total = (size_t)(C * spatial);
            for (size_t i = 0; i < total; i++) {
                vmin = std::min(vmin, lat_data[i]);
                vmax = std::max(vmax, lat_data[i]);
                vsum += lat_data[i];
            }
            fprintf(stderr, "%s: [DEBUG] denormed latent stats: min=%.4f max=%.4f mean=%.4f\n",
                    __func__, vmin, vmax, vsum / total);
            fprintf(stderr, "%s: applied Qwen-Image per-channel latent denormalization\n", __func__);
        }
    } else {
        llama_vae_unscale_latents(ctx->vae, lat);
        llama_vae_unshift_latents(ctx->vae, lat);
    }

    // Debug: check latent stats before VAE decode
    if (diffusion_debug) {
        float * ld = (float *)lat->data;
        int ln = (int)ggml_nelements(lat);
        float lmin = ld[0], lmax = ld[0], lsum = 0;
        int lnan = 0;
        for (int j = 0; j < ln; j++) {
            if (std::isnan(ld[j])) { lnan++; continue; }
            if (ld[j] < lmin) lmin = ld[j];
            if (ld[j] > lmax) lmax = ld[j];
            lsum += ld[j];
        }
        fprintf(stderr, "%s: [DEBUG] latent before VAE decode: min=%.4f max=%.4f mean=%.4f nan=%d/%d shape=[%lld,%lld,%lld]\n",
            __func__, lmin, lmax, lsum / std::max(1, ln - lnan), lnan, ln,
            (long long)lat->ne[0], (long long)lat->ne[1], (long long)lat->ne[2]);

        // Dump latent to disk for cross-validation with diffusers
        FILE * lat_dump = fopen("/tmp/llama_vae_input.bin", "wb");
        if (lat_dump) {
            int64_t dims[3] = { lat->ne[0], lat->ne[1], lat->ne[2] };
            fwrite(dims, sizeof(int64_t), 3, lat_dump);
            fwrite(ld, sizeof(float), ln, lat_dump);
            fclose(lat_dump);
            fprintf(stderr, "%s: [DEBUG] dumped latent to /tmp/llama_vae_input.bin\n", __func__);
        }
    }

    // Decode from latent space
    struct ggml_tensor * img_tensor = llama_vae_decode(ctx->vae, gctx, lat);
    if (!img_tensor) {
        // No silent tiled retry here. Tiling is a DIFFERENT algorithm -- each
        // tile is decoded without the rest of the image in context and the
        // seams are blended -- so substituting it changed what the user got
        // while still returning 200. That is exactly the regression where
        // stills degraded after a video model became resident, and it was
        // invisible because nothing reported a fault. llama_vae_decode now
        // handles a full device itself by rerunning the identical whole-image
        // graph against host-resident weights, so reaching this point means the
        // decode genuinely failed. Say so and fail.
        fprintf(stderr, "%s: VAE decode failed, including the host-resident retry. "
                        "Not substituting tiled decode: it would silently change the "
                        "output. Set vae_tile_size to request tiling deliberately.\n",
                __func__);
        return nullptr;
    }

    float * data = (float *)img_tensor->data;
    size_t n = ggml_nelements(img_tensor);
    if (diffusion_debug) {
        float vmin = data[0], vmax = data[0], vsum = 0;
        for (size_t i = 0; i < n; i++) {
            vmin = std::min(vmin, data[i]);
            vmax = std::max(vmax, data[i]);
            vsum += data[i];
        }
        fprintf(stderr, "%s: [DEBUG] VAE output stats: min=%.4f max=%.4f mean=%.4f (n=%zu)\n",
                __func__, vmin, vmax, vsum / n, n);
        fprintf(stderr, "%s: [DEBUG] VAE output shape: [%lld, %lld, %lld, %lld]\n",
                __func__, (long long)img_tensor->ne[0], (long long)img_tensor->ne[1],
                (long long)img_tensor->ne[2], (long long)img_tensor->ne[3]);
    }

    // Normalize from [-1, 1] to [0, 1]
    for (size_t i = 0; i < n; i++) {
        data[i] = (data[i] + 1.0f) / 2.0f;  // [-1,1] -> [0,1]
        data[i] = std::max(0.0f, std::min(1.0f, data[i]));  // Clamp
    }

    if (diffusion_debug) {
        float vmin = data[0], vmax = data[0], vsum = 0;
        for (size_t i = 0; i < n; i++) {
            vmin = std::min(vmin, data[i]);
            vmax = std::max(vmax, data[i]);
            vsum += data[i];
        }
        fprintf(stderr, "%s: [DEBUG] after normalization: min=%.4f max=%.4f mean=%.4f\n",
                __func__, vmin, vmax, vsum / n);
    }

    // Convert tensor to image
    struct llama_image img = llama_tensor_to_media(img_tensor);
    if (!img.data) {
        fprintf(stderr, "%s: failed to convert tensor to image\n", __func__);
        return nullptr;
    }

    // Qwen-Image-2.1's VAE emits RGBA.  Alpha is an internal reconstruction
    // channel, not transparency metadata for a generated still; forwarding it
    // to PNG makes otherwise valid RGB pixels appear as magenta/transparent
    // holes in the gallery.  Publish an opaque RGB artifact.
    if (ctx->params.type == LLAMA_DIFFUSION_QWEN_IMAGE_21 && img.channels == 4) {
        struct llama_image rgb = {img.width, img.height, 3, LLAMA_PIXEL_FORMAT_RGB, nullptr};
        const size_t pixels = (size_t)img.width * img.height;
        rgb.data = new (std::nothrow) uint8_t[pixels * 3];
        if (!rgb.data) {
            llama_image_free(&img);
            return nullptr;
        }
        for (size_t p = 0; p < pixels; ++p) {
            rgb.data[3*p + 0] = img.data[4*p + 0];
            rgb.data[3*p + 1] = img.data[4*p + 1];
            rgb.data[3*p + 2] = img.data[4*p + 2];
        }
        llama_image_free(&img);
        img = rgb;
    }

    // Allocate and copy result
    struct llama_image * result = new (std::nothrow) llama_image();
    if (!result) {
        llama_image_free(&img);
        return nullptr;
    }

    *result = img;
    return result;
}

struct ggml_tensor * llama_diffusion_create_noise(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    int width,
    int height,
    int64_t seed
) {
    if (!ctx || !gctx) return nullptr;
    if (!validate_dimensions(width, height)) {
        fprintf(stderr, "%s: invalid dimensions %dx%d\n", __func__, width, height);
        return nullptr;
    }

    // Calculate latent dimensions
    int vae_ds = get_vae_downscale_factor(ctx->params.type);
    int latent_width = width / vae_ds;
    int latent_height = height / vae_ds;

    // Determine latent channels based on model type
    int latent_channels = get_latent_channels(ctx->params.type);

    // Create noise tensor
    struct ggml_tensor * noise = ggml_new_tensor_3d(gctx, GGML_TYPE_F32,
        latent_width, latent_height, latent_channels);
    if (!noise) {
        fprintf(stderr, "%s: failed to create noise tensor\n", __func__);
        return nullptr;
    }

    // Seed RNG
    if (seed < 0) {
        std::random_device rd;
        seed = rd();
    }
    ctx->rng.seed((uint64_t)seed);
    ctx->rng_seeded = true;

    // Generate noise
    float * data = (float *)noise->data;
    size_t n = ggml_nelements(noise);
    generate_noise(data, n, ctx->rng);

    return noise;
}

// Forward declaration for tile_blend_weight (defined in memory-optimized section)
static float tile_blend_weight(int pos, int overlap);

// Internal denoising step with step caching support
static struct ggml_tensor * denoise_step_sd(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * latent,
    struct ggml_tensor * text_embed,
    struct ggml_tensor * uncond_embed,
    int timestep,
    float cfg_scale,
    int step
) {
    if (!ctx || !gctx || !latent) return nullptr;
    if (!ctx->unet) {
        fprintf(stderr, "%s: U-Net not loaded\n", __func__);
        return nullptr;
    }
    if (!ctx->scheduler) {
        fprintf(stderr, "%s: scheduler not initialized\n", __func__);
        return nullptr;
    }

    size_t n = ggml_nelements(latent);

    // Create timestep tensor
    struct ggml_tensor * ts_tensor = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 1);
    ((float *)ts_tensor->data)[0] = (float)timestep;

    // Scale model input: c_in = 1/sqrt(sigma^2 + 1)
    // Matches diffusers EulerDiscreteScheduler.scale_model_input()
    // The U-Net was trained with unit-variance input, but our latent is in sigma-space
    float sigma = llama_scheduler_get_sigma_at_timestep(ctx->scheduler, timestep);
    float c_in = 1.0f / sqrtf(sigma * sigma + 1.0f);
    struct ggml_tensor * scaled_latent = ggml_new_tensor_3d(gctx, GGML_TYPE_F32,
        latent->ne[0], latent->ne[1], latent->ne[2]);
    {
        const float * src = (const float *)latent->data;
        float * dst = (float *)scaled_latent->data;
        for (size_t i = 0; i < n; i++) {
            dst[i] = src[i] * c_in;
        }
    }

    // Create output tensor
    struct ggml_tensor * output = ggml_new_tensor_3d(gctx, GGML_TYPE_F32,
        latent->ne[0], latent->ne[1], latent->ne[2]);

    // ControlNet: compute residuals if ControlNet is active
    bool has_cn = (ctx->controlnet && ctx->control_image);
    const float ** cn_data = nullptr;
    int64_t (* cn_shapes)[4] = nullptr;
    int n_cn = 0;

    if (has_cn) {
        // Create control image tensor [W, H, 3, 1] with float 0-1 values
        int cw = ctx->control_image->width;
        int ch = ctx->control_image->height;
        int cc = ctx->control_image->channels;
        struct ggml_tensor * ctrl_tensor = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, cw, ch, cc, 1);

        // Convert uint8 HWC image to float WHC tensor
        float * ctrl_data = (float *)ctrl_tensor->data;
        const unsigned char * src = ctx->control_image->data;
        for (int y = 0; y < ch; y++) {
            for (int x = 0; x < cw; x++) {
                for (int c = 0; c < cc; c++) {
                    ctrl_data[x + cw * (y + ch * c)] = src[(y * cw + x) * cc + c] / 255.0f;
                }
            }
        }

        int ret = llama_controlnet_compute(ctx->controlnet,
            latent, ts_tensor, text_embed, ctrl_tensor, ctx->controlnet_strength);
        if (ret == 0) {
            n_cn = llama_controlnet_get_num_residuals(ctx->controlnet);
            if (n_cn > 0) {
                cn_data = (const float **)malloc(sizeof(float *) * n_cn);
                cn_shapes = (int64_t (*)[4])malloc(sizeof(int64_t[4]) * n_cn);
                for (int i = 0; i < n_cn; i++) {
                    cn_data[i] = llama_controlnet_get_residual_data(ctx->controlnet, i);
                    llama_controlnet_get_residual_shape(ctx->controlnet, i,
                        &cn_shapes[i][0], &cn_shapes[i][1], &cn_shapes[i][2], &cn_shapes[i][3]);
                }
            }
        } else {
            fprintf(stderr, "%s: ControlNet compute failed, running without\n", __func__);
        }
    }

    // Helper lambda: forward with ControlNet and/or IP-Adapter support
    // Uses scaled_latent (c_in applied) for model input
    auto unet_forward = [&](struct ggml_tensor * te) -> struct ggml_tensor * {
        if (ctx->ip_features) {
            return llama_unet_forward_ip_adapter(
                ctx->unet, gctx, scaled_latent, ts_tensor, te, nullptr, nullptr,
                ctx->ip_features);
        }
        if (n_cn > 0 && cn_data && cn_shapes) {
            return llama_unet_forward_controlnet(
                ctx->unet, gctx, scaled_latent, ts_tensor, te, nullptr, nullptr,
                cn_data, cn_shapes, n_cn);
        }
        return llama_unet_forward(
            ctx->unet, gctx, scaled_latent, ts_tensor, te, nullptr, nullptr);
    };

    if (cfg_scale > 1.0f && text_embed && uncond_embed) {
        // CFG: Run U-Net twice (conditional and unconditional)

        // Conditional prediction (with easycache if enabled)
        struct ggml_tensor * cond_pred = nullptr;
        if (step >= 0 && ctx->params.cache.mode == LLAMA_CACHE_EASYCACHE) {
            cond_pred = llama_unet_forward_cached(
                ctx->unet, gctx, latent, ts_tensor, text_embed, nullptr, nullptr, step);
        } else {
            cond_pred = unet_forward(text_embed);
        }

        // Debug: check UNet cond prediction stats
        if (cond_pred && getenv("LLAMA_DEBUG_DIFFUSION")) {
            float * d = (float *)cond_pred->data;
            int n2 = (int)ggml_nelements(cond_pred);
            float mn = d[0], mx = d[0], sm = 0;
            int nan_count = 0;
            for (int j = 0; j < n2; j++) {
                if (std::isnan(d[j])) { nan_count++; continue; }
                if (d[j] < mn) mn = d[j];
                if (d[j] > mx) mx = d[j];
                sm += d[j];
            }
            fprintf(stderr, "%s: [DEBUG] cond_pred: min=%.4f max=%.4f mean=%.4f nan=%d/%d\n",
                __func__, mn, mx, sm / (n2 - nan_count), nan_count, n2);
        }

        // ucache: check if we can reuse cached unconditional output
        bool use_ucache = (ctx->params.cache.mode >= LLAMA_CACHE_UCACHE &&
                           ctx->has_cached_uncond &&
                           step >= 0 &&
                           (step % ctx->params.cache.cache_interval) != 0);

        struct ggml_tensor * uncond_pred = nullptr;

        if (use_ucache) {
            uncond_pred = ggml_new_tensor_3d(gctx, GGML_TYPE_F32,
                latent->ne[0], latent->ne[1], latent->ne[2]);
            memcpy(uncond_pred->data, ctx->cached_uncond_output.data(),
                ctx->cached_uncond_output.size() * sizeof(float));
        } else {
            uncond_pred = unet_forward(uncond_embed);

            // Cache the unconditional output
            if (uncond_pred && ctx->params.cache.mode >= LLAMA_CACHE_UCACHE && step >= 0) {
                int64_t n_elem = ggml_nelements(uncond_pred);
                ctx->cached_uncond_output.resize(n_elem);
                memcpy(ctx->cached_uncond_output.data(), uncond_pred->data, n_elem * sizeof(float));
                ctx->has_cached_uncond = true;
                ctx->uncond_cache_step = step;
            }
        }

        if (cond_pred && uncond_pred) {
            // Debug: dump step 0 predictions for comparison with diffusers
            if (step == 0 && getenv("LLAMA_DEBUG_DIFFUSION")) {
                auto dump_tensor = [](const char * path, const float * data, size_t cnt) {
                    FILE * f = fopen(path, "wb");
                    if (f) { fwrite(data, sizeof(float), cnt, f); fclose(f); }
                };
                dump_tensor("/tmp/sal_latent_step0.bin", (const float *)latent->data, n);
                dump_tensor("/tmp/sal_scaled_latent_step0.bin", (const float *)scaled_latent->data, n);
                dump_tensor("/tmp/sal_cond_pred_step0.bin", (const float *)cond_pred->data, n);
                dump_tensor("/tmp/sal_uncond_pred_step0.bin", (const float *)uncond_pred->data, n);
                dump_tensor("/tmp/sal_text_embed.bin", (const float *)text_embed->data,
                    ggml_nelements(text_embed));
                if (uncond_embed) {
                    dump_tensor("/tmp/sal_uncond_embed.bin", (const float *)uncond_embed->data,
                        ggml_nelements(uncond_embed));
                }
                fprintf(stderr, "%s: [DEBUG] dumped step 0 tensors to /tmp/sal_*.bin\n", __func__);
                fprintf(stderr, "%s: [DEBUG] cond_pred[0..15]: ", __func__);
                const float * cd = (const float *)cond_pred->data;
                for (int j = 0; j < 16; j++) fprintf(stderr, "%.4f ", cd[j]);
                fprintf(stderr, "\n");
                fprintf(stderr, "%s: [DEBUG] uncond_pred[0..15]: ", __func__);
                const float * ud = (const float *)uncond_pred->data;
                for (int j = 0; j < 16; j++) fprintf(stderr, "%.4f ", ud[j]);
                fprintf(stderr, "\n");
            }

            // Apply CFG
            apply_cfg((float *)output->data,
                     (const float *)cond_pred->data,
                     (const float *)uncond_pred->data,
                     n, cfg_scale);
        } else {
            // Fallback to conditional only
            if (cond_pred) {
                memcpy(output->data, cond_pred->data, ggml_nbytes(cond_pred));
            }
        }
    } else {
        // No CFG, just run conditional
        struct ggml_tensor * pred = unet_forward(text_embed);
        if (pred) {
            memcpy(output->data, pred->data, ggml_nbytes(pred));
        }
    }

    // Free ControlNet residual arrays
    free(cn_data);
    free(cn_shapes);

    // Apply scheduler step
    struct ggml_tensor * prev_latent = ggml_new_tensor_3d(gctx, GGML_TYPE_F32,
        latent->ne[0], latent->ne[1], latent->ne[2]);

    llama_scheduler_step(ctx->scheduler, output, timestep, latent, prev_latent, 0.0f, 0);

    // Debug: per-step latent stats
    if (getenv("LLAMA_DEBUG_DIFFUSION")) {
        float * pd = (float *)prev_latent->data;
        int64_t spatial = prev_latent->ne[0] * prev_latent->ne[1];
        int64_t C = prev_latent->ne[2];
        for (int64_t c = 0; c < C && c < 4; c++) {
            float cmin = pd[c * spatial], cmax = cmin, csum = 0, csq = 0;
            for (int64_t j = 0; j < spatial; j++) {
                float v = pd[c * spatial + j];
                cmin = std::min(cmin, v);
                cmax = std::max(cmax, v);
                csum += v;
                csq += v * v;
            }
            float cmean = csum / spatial;
            float cstd = sqrtf(csq / spatial - cmean * cmean);
            fprintf(stderr, "%s: [DEBUG] step %d ch%lld: mean=%.4f std=%.4f\n",
                __func__, step, (long long)c, cmean, cstd);
        }
    }

    return prev_latent;
}

// Public API wrapper (no step caching)
struct ggml_tensor * llama_diffusion_denoise_step(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * latent,
    struct ggml_tensor * text_embed,
    struct ggml_tensor * uncond_embed,
    int timestep,
    float cfg_scale
) {
    return denoise_step_sd(ctx, gctx, latent, text_embed, uncond_embed, timestep, cfg_scale, -1);
}

// Internal SDXL denoising step with additional conditioning
static struct ggml_tensor * denoise_step_sdxl(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * latent,
    struct ggml_tensor * text_embed,
    struct ggml_tensor * uncond_embed,
    const struct llama_unet_sdxl_cond * cond,
    const struct llama_unet_sdxl_cond * uncond_cond,
    int timestep,
    float cfg_scale
) {
    if (!ctx || !gctx || !latent) return nullptr;
    if (!ctx->unet) {
        fprintf(stderr, "%s: U-Net not loaded\n", __func__);
        return nullptr;
    }
    if (!ctx->scheduler) {
        fprintf(stderr, "%s: scheduler not initialized\n", __func__);
        return nullptr;
    }

    size_t n = ggml_nelements(latent);

    // Create timestep embedding
    struct ggml_tensor * ts_tensor = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 1);
    ((float *)ts_tensor->data)[0] = (float)timestep;

    struct ggml_tensor * timestep_emb = ts_tensor;

    // Scale model input: c_in = 1/sqrt(sigma^2 + 1)
    float sigma = llama_scheduler_get_sigma_at_timestep(ctx->scheduler, timestep);
    float c_in = 1.0f / sqrtf(sigma * sigma + 1.0f);
    struct ggml_tensor * scaled_latent = ggml_new_tensor_3d(gctx, GGML_TYPE_F32,
        latent->ne[0], latent->ne[1], latent->ne[2]);
    {
        const float * src = (const float *)latent->data;
        float * dst = (float *)scaled_latent->data;
        for (size_t i = 0; i < n; i++) {
            dst[i] = src[i] * c_in;
        }
    }

    // Create output tensor
    struct ggml_tensor * output = ggml_new_tensor_3d(gctx, GGML_TYPE_F32,
        latent->ne[0], latent->ne[1], latent->ne[2]);

    if (cfg_scale > 1.0f && text_embed && uncond_embed) {
        // CFG: Run U-Net twice (conditional and unconditional)

        // Conditional prediction
        struct ggml_tensor * cond_pred = llama_unet_forward_sdxl(
            ctx->unet, gctx, scaled_latent, timestep_emb, text_embed, cond);

        // Unconditional prediction
        struct ggml_tensor * uncond_pred = llama_unet_forward_sdxl(
            ctx->unet, gctx, scaled_latent, timestep_emb, uncond_embed, uncond_cond);

        if (cond_pred && uncond_pred) {
            // Apply CFG
            apply_cfg((float *)output->data,
                     (const float *)cond_pred->data,
                     (const float *)uncond_pred->data,
                     n, cfg_scale);
        } else {
            // Fallback to conditional only
            if (cond_pred) {
                memcpy(output->data, cond_pred->data, ggml_nbytes(cond_pred));
            }
        }
    } else {
        // No CFG, just run conditional
        struct ggml_tensor * pred = llama_unet_forward_sdxl(
            ctx->unet, gctx, scaled_latent, timestep_emb, text_embed, cond);
        if (pred) {
            memcpy(output->data, pred->data, ggml_nbytes(pred));
        }
    }

    // Apply scheduler step (uses unscaled latent in sigma-space)
    struct ggml_tensor * prev_latent = ggml_new_tensor_3d(gctx, GGML_TYPE_F32,
        latent->ne[0], latent->ne[1], latent->ne[2]);

    llama_scheduler_step(ctx->scheduler, output, timestep, latent, prev_latent, 0.0f, 0);

    return prev_latent;
}

// See src/llama-diffusion-internal.h for the contract.
void krea2_embed_cache_store_masks(
    struct llama_diffusion_ctx * ctx,
    const std::vector<float> & cond_mask,
    const std::vector<float> & uncond_mask
) {
    if (!ctx) return;
    ctx->embed_cache.krea2_cond_mask = cond_mask;
    ctx->embed_cache.krea2_uncond_mask = uncond_mask;
}

// See src/llama-diffusion-internal.h for the contract.
void krea2_embed_cache_restore_masks(
    struct llama_diffusion_ctx * ctx,
    std::vector<float> & cond_mask,
    std::vector<float> & uncond_mask
) {
    if (!ctx) return;
    cond_mask = ctx->embed_cache.krea2_cond_mask;
    uncond_mask = ctx->embed_cache.krea2_uncond_mask;
    if (ctx->dit) {
        llama_dit_krea2_set_text_mask(ctx->dit,
            cond_mask.empty() ? nullptr : cond_mask.data(),
            (int)cond_mask.size());
    }
}

// See src/llama-diffusion-internal.h for the contract.
//
// Fit + VAE-encode the stored Krea-2 in-context references for one target
// geometry and install them on the DiT. Defined next to
// llama_diffusion_set_reference_images (which stores the pixels); declared
// here because llama_diffusion_generate calls it before the denoise loop.
static bool krea2_install_references(
    struct llama_diffusion_ctx * ctx, int lat_w, int lat_h);

// Reference: Krea2Pipeline.calculate_shift (pipeline_krea2.py:61-71) with the
// Base scheduler_config values base_image_seq_len=256, max_image_seq_len=6400,
// base_shift=0.5, max_shift=1.15.
float krea2_calculate_shift(int image_seq_len) {
    const float base_shift = 0.5f, max_shift = 1.15f;
    const float base_seq_len = 256.0f, max_seq_len = 6400.0f;
    const float m = (max_shift - base_shift) / (max_seq_len - base_seq_len);
    const float b = base_shift - m * base_seq_len;
    return m * (float)image_seq_len + b;
}

// See src/llama-diffusion-internal.h for the contract, including why the
// scale here is 1 + the reference's guidance_scale.
void krea2_apply_cfg(float * cond, const float * uncond, int64_t n, float guidance_scale) {
    if (!cond || !uncond) return;
    for (int64_t i = 0; i < n; i++) {
        cond[i] = uncond[i] + guidance_scale * (cond[i] - uncond[i]);
    }
}

// Krea-2 Base denoising step: classifier-free guidance, TWO DiT forwards per
// step (the reference does not batch them, and here the cond/uncond text
// streams have different lengths in the compacted layout, so they cannot share
// one graph anyway).
//
// The key-padding mask is DiT-wide state, not a forward argument, so it is
// re-installed around each forward and restored to the conditional one on the
// way out -- otherwise the uncond mask would leak into the next step's
// conditional forward. In the default compacted layout both masks are null and
// every set_text_mask call here is a no-op that leaves the cached graph alone.
//
// No step cache: EasyCache/ucache both reuse an output across steps, which with
// two streams in flight would mix a stale uncond into a fresh cond. Krea-2 Base
// is the slow variant by construction; correctness wins.
static struct ggml_tensor * denoise_step_krea2_cfg(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * latent,
    struct ggml_tensor * text_embed,
    struct ggml_tensor * uncond_embed,
    const float * cond_mask,   int cond_mask_len,
    const float * uncond_mask, int uncond_mask_len,
    float timestep,           // [0,1] range for the model
    int sched_timestep,       // integer timestep for the scheduler
    float guidance_scale,
    llama_flow_ancestral * ancestral = nullptr, float next_t = 0.0f
) {
    if (!ctx || !ctx->dit || !gctx || !latent || !text_embed || !uncond_embed) {
        return nullptr;
    }

    struct ggml_tensor * ts = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 1);
    ggml_set_f32(ts, timestep);

    llama_dit_krea2_set_text_mask(ctx->dit, cond_mask, cond_mask_len);
    struct ggml_tensor * cond_out = llama_dit_forward(
        ctx->dit, gctx, latent, ts, text_embed, nullptr, nullptr);
    if (!cond_out) {
        fprintf(stderr, "%s: Krea-2 DiT forward (conditional) failed\n", __func__);
        return nullptr;
    }

    llama_dit_krea2_set_text_mask(ctx->dit, uncond_mask, uncond_mask_len);
    struct ggml_tensor * uncond_out = llama_dit_forward(
        ctx->dit, gctx, latent, ts, uncond_embed, nullptr, nullptr);
    llama_dit_krea2_set_text_mask(ctx->dit, cond_mask, cond_mask_len);

    if (!uncond_out) {
        // Falling back to the conditional prediction keeps the render going, but
        // it is NOT the requested guidance -- say so rather than shipping a
        // silently unguided image.
        fprintf(stderr, "%s: Krea-2 DiT forward (unconditional) failed; this step is UNGUIDED\n", __func__);
    } else {
        krea2_apply_cfg((float *)cond_out->data, (const float *)uncond_out->data,
                        ggml_nelements(cond_out), guidance_scale);
    }

    struct ggml_tensor * prev_latent = ggml_new_tensor_3d(gctx, GGML_TYPE_F32,
        latent->ne[0], latent->ne[1], latent->ne[2]);
    if (ancestral) {
        if (!ancestral->step((float *)prev_latent->data, (const float *)latent->data,
                            (const float *)cond_out->data, (size_t)ggml_nelements(latent),
                            timestep, next_t)) return nullptr;
    } else {
        llama_scheduler_step(ctx->scheduler, cond_out, sched_timestep, latent, prev_latent, 0.0f, 0);
    }
    return prev_latent;
}

// Internal FLUX denoising step using DiT
static struct ggml_tensor * denoise_step_flux(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * latent,
    struct ggml_tensor * text_embed,
    struct ggml_tensor * pooled_embed,
    float timestep,           // [0,1] range for model
    int sched_timestep,       // Integer timestep for scheduler
    float guidance_scale,
    int step,                 // Current step index (for caching, -1 = no cache)
    llama_flow_ancestral * ancestral = nullptr, float next_t = 0.0f
) {
    if (!ctx || !ctx->dit || !gctx || !latent || !text_embed) {
        return nullptr;
    }

    // Create timestep tensor (flow matching uses 0-1 range)
    struct ggml_tensor * ts = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 1);
    ggml_set_f32(ts, timestep);

    // Create guidance tensor for FLUX Dev (nullptr for Schnell)
    struct ggml_tensor * guidance = nullptr;
    if (guidance_scale > 1.0f && llama_dit_uses_guidance(ctx->dit)) {
        guidance = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 1);
        ggml_set_f32(guidance, guidance_scale);
    }

    // Klein reference conditioning: append the CLEAN reference tokens to the
    // latent as a flat [N_total, 1, C] sequence every step (the reference
    // pipeline re-concatenates them each iteration -- they never take noise
    // and never step), hand the DiT the grid decomposition for RoPE, and
    // slice only the generated tokens back out of the velocity.
    const bool klein_refs = (ctx->params.type == LLAMA_DIFFUSION_FLUX2_KLEIN) &&
                            ctx->klein_ref_ntok > 0 && !ctx->klein_ref_grids.empty();
    struct ggml_tensor * dit_in = latent;
    const int64_t cW = latent->ne[0], cH = latent->ne[1], cC = latent->ne[2];
    const int64_t n_cur = cW * cH;
    if (klein_refs) {
        const int64_t n_tot = n_cur + ctx->klein_ref_ntok;
        dit_in = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, n_tot, 1, cC);
        float * dst = (float *)dit_in->data;
        const float * cur = (const float *)latent->data;
        for (int64_t c = 0; c < cC; c++) {
            memcpy(dst + c * n_tot,          cur + c * n_cur,                    n_cur * sizeof(float));
            memcpy(dst + c * n_tot + n_cur,  ctx->klein_ref_planes.data() + c * ctx->klein_ref_ntok,
                   ctx->klein_ref_ntok * sizeof(float));
        }
        std::vector<llama_klein_ref_grid> grids;
        grids.push_back({0, (int)cH, (int)cW});
        for (const auto & g : ctx->klein_ref_grids) grids.push_back(g);
        llama_dit_set_klein_ref_grids(ctx->dit, grids.data(), (int)grids.size());
    }

    // Call DiT forward (with easycache if enabled)
    struct ggml_tensor * output = nullptr;
    if (step >= 0 && ctx->params.cache.mode == LLAMA_CACHE_EASYCACHE && !klein_refs) {
        output = llama_dit_forward_cached(
            ctx->dit, gctx, dit_in, ts, text_embed, pooled_embed, guidance, step);
    } else {
        output = llama_dit_forward(
            ctx->dit, gctx, dit_in, ts, text_embed, pooled_embed, guidance);
    }
    if (klein_refs) {
        llama_dit_set_klein_ref_grids(ctx->dit, nullptr, 0);
    }

    if (!output) {
        fprintf(stderr, "%s: DiT forward failed\n", __func__);
        return nullptr;
    }

    if (klein_refs && output->ne[0] * output->ne[1] > n_cur) {
        // noise_pred = noise_pred[:, :latents.size(1)] -- only the generated
        // tokens step; the reference tokens' outputs are discarded.
        struct ggml_tensor * cur_out = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, cW, cH, cC);
        const int64_t n_tot = output->ne[0] * output->ne[1];
        const float * od = (const float *)output->data;
        float * cd = (float *)cur_out->data;
        for (int64_t c = 0; c < cC; c++) {
            memcpy(cd + c * n_cur, od + c * n_tot, n_cur * sizeof(float));
        }
        output = cur_out;
    }

    // Debug: trace DiT output and scheduler step
    static const bool flux_debug = (getenv("LLAMA_DEBUG_DIFFUSION") != nullptr);
    if (flux_debug) {
        float * d = (float *)output->data;
        int n = (int)ggml_nelements(output);
        float mn = d[0], mx = d[0];
        double sum = 0, sum_sq = 0;
        for (int i = 0; i < n; i++) {
            if (d[i] < mn) mn = d[i];
            if (d[i] > mx) mx = d[i];
            sum += d[i];
            sum_sq += (double)d[i] * d[i];
        }
        float mean = (float)(sum/n);
        float std = sqrtf((float)(sum_sq/n) - mean*mean);
        fprintf(stderr, "  [denoise_flux] step=%d t=%.4f sched_t=%d output: shape=[%lld,%lld,%lld] min=%.4f max=%.4f mean=%.6f std=%.4f\n",
            step, timestep, sched_timestep,
            (long long)output->ne[0], (long long)output->ne[1], (long long)output->ne[2],
            mn, mx, mean, std);
        // Dump first 8 velocity values at step 0
        if (step == 0) {
            fprintf(stderr, "    velocity[0:8] = [");
            for (int i = 0; i < 8 && i < n; i++) fprintf(stderr, "%.4f%s", d[i], i<7?", ":"");
            fprintf(stderr, "]\n");
            // Also dump input latent stats
            float * ld = (float *)latent->data;
            int ln = (int)ggml_nelements(latent);
            float lmn = ld[0], lmx = ld[0];
            double lsum = 0;
            for (int i = 0; i < ln; i++) {
                if (ld[i] < lmn) lmn = ld[i];
                if (ld[i] > lmx) lmx = ld[i];
                lsum += ld[i];
            }
            fprintf(stderr, "    input_latent: min=%.4f max=%.4f mean=%.6f\n", lmn, lmx, (float)(lsum/ln));
        }
    }

    // For flow matching, the scheduler handles the velocity -> sample update
    // The output from DiT is the predicted velocity
    struct ggml_tensor * prev_latent = ggml_new_tensor_3d(gctx, GGML_TYPE_F32,
        latent->ne[0], latent->ne[1], latent->ne[2]);

    // Use the scheduler timestep directly (already in correct range)
    if (ancestral) {
        if (!ancestral->step((float *)prev_latent->data, (const float *)latent->data,
                            (const float *)output->data, (size_t)ggml_nelements(latent),
                            timestep, next_t)) return nullptr;
    } else {
        llama_scheduler_step(ctx->scheduler, output, sched_timestep, latent, prev_latent, 0.0f, 0);
    }

    if (flux_debug) {
        float * d = (float *)prev_latent->data;
        int n = (int)ggml_nelements(prev_latent);
        float mn = d[0], mx = d[0];
        double sum = 0;
        for (int i = 0; i < n; i++) {
            if (d[i] < mn) mn = d[i];
            if (d[i] > mx) mx = d[i];
            sum += d[i];
        }
        fprintf(stderr, "  [denoise_flux] prev_latent: min=%.4f max=%.4f mean=%.6f\n", mn, mx, (float)(sum/n));
    }

    return prev_latent;
}

// Internal Qwen-Image denoising step using DiT with MMDiT architecture
// Supports true CFG via batched (batch=2) or two-pass forward
static struct ggml_tensor * denoise_step_qwen_image(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * latent,
    struct ggml_tensor * text_embed,
    struct ggml_tensor * uncond_embed,  // NULL to skip CFG
    float timestep,           // [0,1] range for model
    int sched_timestep,       // Integer timestep for scheduler
    float guidance_scale,
    int step,                 // Current step index (for caching, -1 = no cache)
    struct ggml_tensor * pooled_embed = nullptr  // For SD3 CLIP pooled embeddings
) {
    if (!ctx || !ctx->dit || !gctx || !latent || !text_embed) {
        return nullptr;
    }

    bool need_cfg = (uncond_embed && guidance_scale > 1.0f);
    const bool qwen21_true_cfg = ctx->params.type == LLAMA_DIFFUSION_QWEN_IMAGE_21;

    // ucache: check if we can reuse cached unconditional output
    bool use_ucache = need_cfg &&
                      (ctx->params.cache.mode >= LLAMA_CACHE_UCACHE &&
                       ctx->has_cached_uncond &&
                       step >= 0 &&
                       (step % ctx->params.cache.cache_interval) != 0);

    // CFG batching: combine cond+uncond into batch=2 single forward pass
    bool use_cfg_batch = need_cfg && !use_ucache && ctx->params.cfg_batch && !qwen21_true_cfg;

    struct ggml_tensor * cond_output = nullptr;
    struct ggml_tensor * output = nullptr;

    if (use_cfg_batch) {
        // Batched CFG: single forward pass with batch=2
        int64_t W = latent->ne[0], H = latent->ne[1], C = latent->ne[2];
        int64_t te_dim = text_embed->ne[0], te_seq = text_embed->ne[1];
        int64_t lat_elems = W * H * C;
        int64_t te_elems = te_dim * te_seq;

        // Stack latent: [W, H, C, 2] (same latent for both passes)
        struct ggml_tensor * batched_lat = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, W, H, C, 2);
        memcpy((float *)batched_lat->data, latent->data, lat_elems * sizeof(float));
        memcpy((float *)batched_lat->data + lat_elems, latent->data, lat_elems * sizeof(float));

        // Stack text embeds: [dim, seq, 2] (cond + uncond)
        struct ggml_tensor * batched_te = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, te_dim, te_seq, 2);
        memcpy((float *)batched_te->data, text_embed->data, te_elems * sizeof(float));
        memcpy((float *)batched_te->data + te_elems, uncond_embed->data, te_elems * sizeof(float));

        // Timestep: [2] (same value for both)
        struct ggml_tensor * batched_ts = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 2);
        ((float *)batched_ts->data)[0] = timestep;
        ((float *)batched_ts->data)[1] = timestep;

        // Stack pooled embeddings for batch=2 if available
        struct ggml_tensor * batched_pooled = nullptr;
        if (pooled_embed) {
            int64_t pe_dim = pooled_embed->ne[0];
            batched_pooled = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, pe_dim, 2);
            memcpy((float *)batched_pooled->data, pooled_embed->data, pe_dim * sizeof(float));
            memcpy((float *)batched_pooled->data + pe_dim, pooled_embed->data, pe_dim * sizeof(float));
        }

        // Single forward pass with batch=2
        struct ggml_tensor * batched_output = llama_dit_forward(
            ctx->dit, gctx, batched_lat, batched_ts, batched_te, batched_pooled, nullptr);

        if (!batched_output) {
            fprintf(stderr, "%s: Qwen-Image DiT batched CFG forward failed\n", __func__);
            return nullptr;
        }

        // Split output [W, H, C, 2] into cond [W, H, C] and uncond [W, H, C]
        int64_t out_elems = ggml_nelements(batched_output) / 2;
        cond_output = ggml_new_tensor_3d(gctx, GGML_TYPE_F32,
            batched_output->ne[0], batched_output->ne[1], batched_output->ne[2]);
        struct ggml_tensor * uncond_output = ggml_new_tensor_3d(gctx, GGML_TYPE_F32,
            batched_output->ne[0], batched_output->ne[1], batched_output->ne[2]);
        memcpy(cond_output->data, batched_output->data, out_elems * sizeof(float));
        memcpy(uncond_output->data, (float *)batched_output->data + out_elems, out_elems * sizeof(float));

        // Cache uncond output for ucache
        if (ctx->params.cache.mode >= LLAMA_CACHE_UCACHE && step >= 0) {
            ctx->cached_uncond_output.resize(out_elems);
            memcpy(ctx->cached_uncond_output.data(), uncond_output->data, out_elems * sizeof(float));
            ctx->has_cached_uncond = true;
            ctx->uncond_cache_step = step;
        }

        // Apply CFG: output = uncond + guidance_scale * (cond - uncond)
        float * cd = (float *)cond_output->data;
        float * ud = (float *)uncond_output->data;

        // Compute cond std before CFG overwrites cond_output
        float cfg_rescale = ctx->params.cfg_rescale;
        float cond_std = 0.0f;
        if (cfg_rescale > 0.0f) {
            float cond_mean = 0.0f;
            for (int64_t j = 0; j < out_elems; j++) cond_mean += cd[j];
            cond_mean /= out_elems;
            float cond_var = 0.0f;
            for (int64_t j = 0; j < out_elems; j++) {
                float d = cd[j] - cond_mean;
                cond_var += d * d;
            }
            cond_std = sqrtf(cond_var / out_elems);
        }

        if (qwen21_true_cfg) {
            // Qwen-Image-2.1's reference pipeline rescales each [x, y]
            // channel vector after true CFG to the conditional L2 norm.
            const int64_t tokens = cond_output->ne[0] * cond_output->ne[1];
            const int64_t channels = cond_output->ne[2];
            for (int64_t token = 0; token < tokens; ++token) {
                float conditional_norm_sq = 0.0f;
                float guided_norm_sq = 0.0f;
                for (int64_t c = 0; c < channels; ++c) {
                    const int64_t index = c * tokens + token;
                    const float conditional_value = cd[index];
                    const float guided_value = ud[index] + guidance_scale * (conditional_value - ud[index]);
                    cd[index] = guided_value;
                    conditional_norm_sq += conditional_value * conditional_value;
                    guided_norm_sq += guided_value * guided_value;
                }
                const float scale = sqrtf(conditional_norm_sq) / fmaxf(sqrtf(guided_norm_sq), 1e-6f);
                for (int64_t c = 0; c < channels; ++c) {
                    cd[c * tokens + token] *= scale;
                }
            }
        } else {
            for (int64_t j = 0; j < out_elems; j++) {
                cd[j] = ud[j] + guidance_scale * (cd[j] - ud[j]);
            }
        }

        // CFG rescale: normalize guided std to match cond std
        if (cfg_rescale > 0.0f && cond_std > 1e-8f) {
            float guided_mean = 0.0f;
            for (int64_t j = 0; j < out_elems; j++) guided_mean += cd[j];
            guided_mean /= out_elems;
            float guided_var = 0.0f;
            for (int64_t j = 0; j < out_elems; j++) {
                float d = cd[j] - guided_mean;
                guided_var += d * d;
            }
            float guided_std = sqrtf(guided_var / out_elems);
            if (guided_std > 1e-8f) {
                float rescale_factor = cond_std / guided_std;
                for (int64_t j = 0; j < out_elems; j++) {
                    float rescaled = cd[j] * rescale_factor;
                    cd[j] = rescaled * cfg_rescale + cd[j] * (1.0f - cfg_rescale);
                }
            }
        }

        output = cond_output;
    } else {
        // Standard path: separate forward passes

        // Create timestep tensor (flow matching uses 0-1 range)
        struct ggml_tensor * ts = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 1);
        ggml_set_f32(ts, timestep);

        // Conditional forward pass
        if (step >= 0 && ctx->params.cache.mode == LLAMA_CACHE_EASYCACHE) {
            cond_output = llama_dit_forward_cached(
                ctx->dit, gctx, latent, ts, text_embed, pooled_embed, nullptr, step);
        } else {
            cond_output = llama_dit_forward(
                ctx->dit, gctx, latent, ts, text_embed, pooled_embed, nullptr);
        }

        if (!cond_output) {
            fprintf(stderr, "%s: DiT forward (conditional) failed\n", __func__);
            return nullptr;
        }

        output = cond_output;

        if (need_cfg) {
            struct ggml_tensor * uncond_output = nullptr;

            if (use_ucache) {
                // Reuse cached unconditional output
                uncond_output = ggml_new_tensor_3d(gctx, GGML_TYPE_F32,
                    cond_output->ne[0], cond_output->ne[1], cond_output->ne[2]);
                memcpy(uncond_output->data, ctx->cached_uncond_output.data(),
                    ctx->cached_uncond_output.size() * sizeof(float));
            } else {
                // Compute unconditional forward pass
                uncond_output = llama_dit_forward(
                    ctx->dit, gctx, latent, ts, uncond_embed, pooled_embed, nullptr);

                // Cache the unconditional output for future steps
                if (uncond_output && ctx->params.cache.mode >= LLAMA_CACHE_UCACHE && step >= 0) {
                    int64_t n_elem = ggml_nelements(uncond_output);
                    ctx->cached_uncond_output.resize(n_elem);
                    memcpy(ctx->cached_uncond_output.data(), uncond_output->data, n_elem * sizeof(float));
                    ctx->has_cached_uncond = true;
                    ctx->uncond_cache_step = step;
                }
            }

            if (!uncond_output) {
                fprintf(stderr, "%s: Qwen-Image DiT forward (unconditional) failed, using conditional only\n", __func__);
            } else {
                // Standard CFG formula: output = uncond + guidance_scale * (cond - uncond)
                float * cond_data = (float *)cond_output->data;
                float * uncond_data = (float *)uncond_output->data;
                int n = (int)ggml_nelements(cond_output);

                // Compute cond std before CFG overwrites cond_output
                float cfg_rescale = ctx->params.cfg_rescale;
                float cond_std = 0.0f;
                if (cfg_rescale > 0.0f) {
                    float cond_mean = 0.0f;
                    for (int j = 0; j < n; j++) cond_mean += cond_data[j];
                    cond_mean /= n;
                    float cond_var = 0.0f;
                    for (int j = 0; j < n; j++) {
                        float d = cond_data[j] - cond_mean;
                        cond_var += d * d;
                    }
                    cond_std = sqrtf(cond_var / n);
                }

                if (qwen21_true_cfg) {
                    const int64_t tokens = cond_output->ne[0] * cond_output->ne[1];
                    const int64_t channels = cond_output->ne[2];
                    for (int64_t token = 0; token < tokens; ++token) {
                        float conditional_norm_sq = 0.0f;
                        float guided_norm_sq = 0.0f;
                        for (int64_t c = 0; c < channels; ++c) {
                            const int64_t index = c * tokens + token;
                            const float conditional_value = cond_data[index];
                            const float guided_value = uncond_data[index] + guidance_scale * (conditional_value - uncond_data[index]);
                            cond_data[index] = guided_value;
                            conditional_norm_sq += conditional_value * conditional_value;
                            guided_norm_sq += guided_value * guided_value;
                        }
                        const float scale = sqrtf(conditional_norm_sq) / fmaxf(sqrtf(guided_norm_sq), 1e-6f);
                        for (int64_t c = 0; c < channels; ++c) {
                            cond_data[c * tokens + token] *= scale;
                        }
                    }
                } else {
                    for (int j = 0; j < n; j++) {
                        cond_data[j] = uncond_data[j] + guidance_scale * (cond_data[j] - uncond_data[j]);
                    }
                }

                // CFG rescale: normalize guided std to match cond std
                if (cfg_rescale > 0.0f && cond_std > 1e-8f) {
                    float guided_mean = 0.0f;
                    for (int j = 0; j < n; j++) guided_mean += cond_data[j];
                    guided_mean /= n;
                    float guided_var = 0.0f;
                    for (int j = 0; j < n; j++) {
                        float d = cond_data[j] - guided_mean;
                        guided_var += d * d;
                    }
                    float guided_std = sqrtf(guided_var / n);
                    if (guided_std > 1e-8f) {
                        float rescale_factor = cond_std / guided_std;
                        for (int j = 0; j < n; j++) {
                            float rescaled = cond_data[j] * rescale_factor;
                            cond_data[j] = rescaled * cfg_rescale + cond_data[j] * (1.0f - cfg_rescale);
                        }
                    }
                }
            }
        }
    }

    // Debug: print model output stats (overall + per-channel for first/last steps)
    if (diffusion_debug) {
        float * d = (float *)output->data;
        int n = (int)ggml_nelements(output);
        float mn = d[0], mx = d[0], sum = 0;
        for (int j = 0; j < n; j++) {
            if (d[j] < mn) mn = d[j];
            if (d[j] > mx) mx = d[j];
            sum += d[j];
        }
        fprintf(stderr, "  model output%s: min=%.4f max=%.4f mean=%.6f shape=[%lld,%lld,%lld]\n",
            (uncond_embed && guidance_scale > 1.0f) ? " (after CFG)" : "",
            mn, mx, sum / n, (long long)output->ne[0], (long long)output->ne[1], (long long)output->ne[2]);

        static int vel_debug_count = 0;
        if (vel_debug_count < 3 || (vel_debug_count % 19 == 0)) {
            int64_t W = output->ne[0], H = output->ne[1], C = output->ne[2];
            int64_t spatial = W * H;
            for (int64_t c = 0; c < C && c < 16; c++) {
                float cmin = d[c * spatial], cmax = cmin, csum = 0;
                for (int64_t i = 0; i < spatial; i++) {
                    float v = d[c * spatial + i];
                    if (v < cmin) cmin = v;
                    if (v > cmax) cmax = v;
                    csum += v;
                }
                fprintf(stderr, "    vel ch%lld: min=%.3f max=%.3f mean=%.4f\n",
                    (long long)c, cmin, cmax, csum / spatial);
            }
        }
        vel_debug_count++;
    }

    // For flow matching, the scheduler handles the velocity -> sample update
    // The output from DiT is the predicted velocity
    struct ggml_tensor * prev_latent = ggml_new_tensor_3d(gctx, GGML_TYPE_F32,
        latent->ne[0], latent->ne[1], latent->ne[2]);

    // Use the scheduler timestep directly (already in correct range)
    llama_scheduler_step(ctx->scheduler, output, sched_timestep, latent, prev_latent, 0.0f, 0);

    return prev_latent;
}

// PixArt-Sigma denoising step (DiT with epsilon prediction, DDPM-space)
// Uses DDPM-space denoising matching diffusers' DPMSolverMultistepScheduler:
// - Latent stays in DDPM space (init_noise_sigma=1.0, no sigma-space scaling)
// PixArt-Sigma denoising step using sigma-space scheduler
// - Operates in sigma-space: latent = noise * init_noise_sigma
// - Applies c_in = 1/sqrt(sigma^2 + 1) to convert sigma-space input to unit-variance for the model
// - Uses the generic llama_scheduler_step() for scheduler step (same as SD1.5)
// DiT outputs 8 channels (mean + variance); only first 4 channels (mean) are used
static struct ggml_tensor * denoise_step_pixart(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * latent,
    struct ggml_tensor * text_embed,
    struct ggml_tensor * uncond_embed,
    int timestep,
    float cfg_scale,
    int step
) {
    if (!ctx || !ctx->dit || !gctx || !latent || !text_embed) return nullptr;
    if (!ctx->scheduler) {
        fprintf(stderr, "%s: scheduler not initialized\n", __func__);
        return nullptr;
    }

    // Get sigma for c_in scaling: sigma_k = sqrt((1-alpha_bar)/alpha_bar)
    int n_alphas = 0;
    const float * alphas_cumprod = llama_scheduler_get_alphas_cumprod(ctx->scheduler, &n_alphas);
    int ts_clamped = std::max(0, std::min(timestep, n_alphas - 1));
    float alpha_bar = alphas_cumprod[ts_clamped];
    float sigma_k = sqrtf((1.0f - alpha_bar) / (alpha_bar + 1e-8f));
    float c_in = 1.0f / sqrtf(sigma_k * sigma_k + 1.0f);

    // Scale latent by c_in before model input (converts sigma-space to unit-variance)
    int64_t n_elem = ggml_nelements(latent);
    struct ggml_tensor * scaled_latent = ggml_new_tensor_3d(gctx, GGML_TYPE_F32,
        latent->ne[0], latent->ne[1], latent->ne[2]);
    {
        const float * src = (const float *)latent->data;
        float * dst = (float *)scaled_latent->data;
        for (int64_t i = 0; i < n_elem; i++) {
            dst[i] = src[i] * c_in;
        }
    }

    // Create timestep tensor
    struct ggml_tensor * ts = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 1);
    ((float *)ts->data)[0] = (float)timestep;

    // Debug: print latent and c_in stats
    bool diffusion_debug = (getenv("LLAMA_DEBUG_DIFFUSION") != nullptr);
    if (diffusion_debug && (step <= 2 || step == 19)) {
        const float * dl = (const float *)latent->data;
        float mnl = dl[0], mxl = dl[0];
        for (int64_t i = 1; i < n_elem; i++) {
            if (dl[i] < mnl) mnl = dl[i];
            if (dl[i] > mxl) mxl = dl[i];
        }
        fprintf(stderr, "%s: step=%d ts=%d sigma_k=%.4f c_in=%.6f latent: min=%.4f max=%.4f\n",
            __func__, step, timestep, sigma_k, c_in, mnl, mxl);
    }

    // Conditional forward pass (with c_in-scaled latent)
    struct ggml_tensor * cond_output = nullptr;
    if (step >= 0 && ctx->params.cache.mode == LLAMA_CACHE_EASYCACHE) {
        cond_output = llama_dit_forward_cached(
            ctx->dit, gctx, scaled_latent, ts, text_embed, nullptr, nullptr, step);
    } else {
        cond_output = llama_dit_forward(
            ctx->dit, gctx, scaled_latent, ts, text_embed, nullptr, nullptr);
    }

    if (!cond_output) {
        fprintf(stderr, "%s: PixArt-Sigma DiT forward failed\n", __func__);
        return nullptr;
    }

    // Extract first 4 channels from 8-channel output (mean prediction, discard variance)
    int64_t W = cond_output->ne[0];
    int64_t H = cond_output->ne[1];
    int64_t C_out = cond_output->ne[2];
    int64_t C_latent = latent->ne[2];  // 4 channels

    struct ggml_tensor * cond_pred = nullptr;
    if (C_out > C_latent) {
        cond_pred = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, W, H, C_latent);
        float * dst = (float *)cond_pred->data;
        const float * src = (const float *)cond_output->data;
        int64_t spatial = W * H;
        for (int64_t c = 0; c < C_latent; c++) {
            memcpy(dst + c * spatial, src + c * spatial, spatial * sizeof(float));
        }
    } else {
        cond_pred = cond_output;
    }

    // Apply CFG: run unconditional forward pass and blend
    struct ggml_tensor * output = ggml_new_tensor_3d(gctx, GGML_TYPE_F32,
        latent->ne[0], latent->ne[1], latent->ne[2]);

    if (cfg_scale > 1.0f && uncond_embed) {
        struct ggml_tensor * uncond_output = nullptr;

        bool use_ucache = (ctx->params.cache.mode >= LLAMA_CACHE_UCACHE &&
                           ctx->has_cached_uncond &&
                           step >= 0 &&
                           (step % ctx->params.cache.cache_interval) != 0);

        if (use_ucache) {
            uncond_output = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, W, H, C_latent);
            memcpy(uncond_output->data, ctx->cached_uncond_output.data(),
                ctx->cached_uncond_output.size() * sizeof(float));
        } else {
            struct ggml_tensor * raw_uncond = llama_dit_forward(
                ctx->dit, gctx, scaled_latent, ts, uncond_embed, nullptr, nullptr);

            if (raw_uncond) {
                if (C_out > C_latent) {
                    uncond_output = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, W, H, C_latent);
                    float * dst = (float *)uncond_output->data;
                    const float * src = (const float *)raw_uncond->data;
                    int64_t spatial = W * H;
                    for (int64_t c = 0; c < C_latent; c++) {
                        memcpy(dst + c * spatial, src + c * spatial, spatial * sizeof(float));
                    }
                } else {
                    uncond_output = raw_uncond;
                }

                if (ctx->params.cache.mode >= LLAMA_CACHE_UCACHE && step >= 0) {
                    int64_t n_cache = ggml_nelements(uncond_output);
                    ctx->cached_uncond_output.resize(n_cache);
                    memcpy(ctx->cached_uncond_output.data(), uncond_output->data, n_cache * sizeof(float));
                    ctx->has_cached_uncond = true;
                    ctx->uncond_cache_step = step;
                }
            }
        }

        if (cond_pred && uncond_output) {
            apply_cfg((float *)output->data,
                     (const float *)cond_pred->data,
                     (const float *)uncond_output->data,
                     ggml_nelements(output), cfg_scale);
        } else if (cond_pred) {
            memcpy(output->data, cond_pred->data, ggml_nbytes(cond_pred));
        }
    } else {
        memcpy(output->data, cond_pred->data, ggml_nbytes(cond_pred));
    }

    // Debug: print eps stats after CFG
    if (diffusion_debug && (step <= 2 || step == 19)) {
        const float * d = (const float *)output->data;
        int64_t n = ggml_nelements(output);
        float mn = d[0], mx = d[0], ssq = 0;
        for (int64_t i = 0; i < n; i++) {
            if (d[i] < mn) mn = d[i];
            if (d[i] > mx) mx = d[i];
            ssq += d[i] * d[i];
        }
        float std_val = sqrtf(ssq / n);
        fprintf(stderr, "%s: step=%d eps after CFG: min=%.4f max=%.4f std=%.4f\n",
            __func__, step, mn, mx, std_val);
    }

    // Use generic sigma-space scheduler step (same as SD1.5)
    struct ggml_tensor * prev_latent = ggml_new_tensor_3d(gctx, GGML_TYPE_F32,
        latent->ne[0], latent->ne[1], latent->ne[2]);

    llama_scheduler_step(ctx->scheduler, output, timestep, latent, prev_latent, 0.0f, 0);

    // Debug: print result stats
    if (diffusion_debug && (step <= 2 || step == 19)) {
        const float * d = (const float *)prev_latent->data;
        int64_t n = ggml_nelements(prev_latent);
        float mn = d[0], mx = d[0];
        for (int64_t i = 0; i < n; i++) {
            if (d[i] < mn) mn = d[i];
            if (d[i] > mx) mx = d[i];
        }
        fprintf(stderr, "%s: step=%d result: min=%.4f max=%.4f\n",
            __func__, step, mn, mx);
    }

    return prev_latent;
}

// Qwen-Image Edit denoising step (with reference image conditioning)
// Uses llama_dit_forward_edit for dual timestep + ref_latent
static struct ggml_tensor * denoise_step_qwen_image_edit(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * latent,
    struct ggml_tensor * ref_latent,    // VAE-encoded reference image latent [W, H, C]
    struct ggml_tensor * text_embed,
    struct ggml_tensor * uncond_embed,  // NULL to skip CFG
    float timestep,           // [0,1] range for model
    int sched_timestep,       // Integer timestep for scheduler
    float guidance_scale
) {
    if (!ctx || !ctx->dit || !gctx || !latent || !ref_latent || !text_embed) {
        return nullptr;
    }

    struct ggml_tensor * ts = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 1);
    ggml_set_f32(ts, timestep);

    // Conditional forward pass with reference conditioning
    struct ggml_tensor * cond_output = llama_dit_forward_edit(
        ctx->dit, gctx, latent, ts, text_embed, nullptr, nullptr,
        ref_latent, nullptr);

    if (!cond_output) {
        fprintf(stderr, "%s: Qwen-Image Edit forward (conditional) failed\n", __func__);
        return nullptr;
    }

    struct ggml_tensor * output = cond_output;

    // Apply CFG if available
    if (uncond_embed && guidance_scale > 1.0f) {
        struct ggml_tensor * uncond_output = llama_dit_forward_edit(
            ctx->dit, gctx, latent, ts, uncond_embed, nullptr, nullptr,
            ref_latent, nullptr);

        if (uncond_output) {
            float * cond_data = (float *)cond_output->data;
            float * uncond_data = (float *)uncond_output->data;
            int n = (int)ggml_nelements(cond_output);

            // Compute cond std before CFG overwrites cond_output
            float cfg_rescale = ctx->params.cfg_rescale;
            float cond_std = 0.0f;
            if (cfg_rescale > 0.0f) {
                float cond_mean = 0.0f;
                for (int j = 0; j < n; j++) cond_mean += cond_data[j];
                cond_mean /= n;
                float cond_var = 0.0f;
                for (int j = 0; j < n; j++) {
                    float d = cond_data[j] - cond_mean;
                    cond_var += d * d;
                }
                cond_std = sqrtf(cond_var / n);
            }

            for (int j = 0; j < n; j++) {
                cond_data[j] = uncond_data[j] + guidance_scale * (cond_data[j] - uncond_data[j]);
            }

            // CFG rescale: normalize guided std to match cond std
            if (cfg_rescale > 0.0f && cond_std > 1e-8f) {
                float guided_mean = 0.0f;
                for (int j = 0; j < n; j++) guided_mean += cond_data[j];
                guided_mean /= n;
                float guided_var = 0.0f;
                for (int j = 0; j < n; j++) {
                    float d = cond_data[j] - guided_mean;
                    guided_var += d * d;
                }
                float guided_std = sqrtf(guided_var / n);
                if (guided_std > 1e-8f) {
                    float rescale_factor = cond_std / guided_std;
                    for (int j = 0; j < n; j++) {
                        float rescaled = cond_data[j] * rescale_factor;
                        cond_data[j] = rescaled * cfg_rescale + cond_data[j] * (1.0f - cfg_rescale);
                    }
                }
            }
        }
    }

    // Scheduler step: velocity → sample update
    struct ggml_tensor * prev_latent = ggml_new_tensor_3d(gctx, GGML_TYPE_F32,
        latent->ne[0], latent->ne[1], latent->ne[2]);
    llama_scheduler_step(ctx->scheduler, output, sched_timestep, latent, prev_latent, 0.0f, 0);

    return prev_latent;
}

// MultiDiffusion: Tiled denoising step for generating images larger than training resolution.
// Splits the full latent into overlapping tiles at the model's native resolution, denoises
// each tile independently, then blends the results with linear ramp weights.
// Only supports U-Net models (SD1.5, SDXL/Kolors) — DiT models have absolute positional
// embeddings that require position offset support.
// Modifies latent in-place. Returns true on success.
static bool denoise_step_tiled(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * latent,           // [W, H, C] full-size latent (modified in-place)
    struct ggml_tensor * text_embed,
    struct ggml_tensor * uncond_embed,
    const struct llama_unet_sdxl_cond * cond,       // SDXL conditioning (nullptr for SD1.5)
    const struct llama_unet_sdxl_cond * uncond_cond, // SDXL uncond conditioning (nullptr for SD1.5)
    int timestep,
    float cfg_scale,
    int step,
    int tile_size_px,                      // Tile size in pixels (e.g., 512)
    int overlap_px                         // Overlap in pixels (e.g., 128)
) {
    if (!ctx || !gctx || !latent) return false;
    if (!ctx->unet) {
        fprintf(stderr, "%s: U-Net not loaded (MultiDiffusion requires U-Net model)\n", __func__);
        return false;
    }

    int latent_w = (int)latent->ne[0];
    int latent_h = (int)latent->ne[1];
    int latent_c = (int)latent->ne[2];

    // Convert pixel sizes to latent coordinates
    int tile_lat = tile_size_px / VAE_DOWNSCALE_FACTOR;
    int overlap_lat = overlap_px / VAE_DOWNSCALE_FACTOR;

    if (tile_lat <= overlap_lat) {
        fprintf(stderr, "%s: tile_size too small for overlap\n", __func__);
        return false;
    }

    int stride = tile_lat - overlap_lat;
    int n_tiles_x = (latent_w + stride - 1) / stride;
    int n_tiles_y = (latent_h + stride - 1) / stride;

    // If image fits in single tile, signal caller to use regular denoising
    if (latent_w <= tile_lat && latent_h <= tile_lat) {
        return false;
    }

    if (step == 0) {
        fprintf(stderr, "%s: MultiDiffusion: %dx%d tiles (%dpx, %dpx overlap) for %dx%d latent\n",
            __func__, n_tiles_x, n_tiles_y, tile_size_px, overlap_px, latent_w, latent_h);
    }

    // Accumulator and weight buffers
    size_t total_elements = (size_t)latent_w * latent_h * latent_c;
    std::vector<float> accum(total_elements, 0.0f);
    std::vector<float> weights(total_elements, 0.0f);

    bool is_sdxl = (ctx->params.type == LLAMA_DIFFUSION_SDXL);
    bool is_kolors = (ctx->params.type == LLAMA_DIFFUSION_KOLORS);

    for (int ty = 0; ty < n_tiles_y; ty++) {
        for (int tx = 0; tx < n_tiles_x; tx++) {
            int tile_x = tx * stride;
            int tile_y = ty * stride;

            // Clamp tile to fit within latent — shift inward so tile is always full size
            if (tile_x + tile_lat > latent_w) {
                tile_x = std::max(0, latent_w - tile_lat);
            }
            if (tile_y + tile_lat > latent_h) {
                tile_y = std::max(0, latent_h - tile_lat);
            }

            int tile_w = std::min(tile_lat, latent_w - tile_x);
            int tile_h = std::min(tile_lat, latent_h - tile_y);

            // Extract tile from full latent
            struct ggml_tensor * tile_latent = ggml_new_tensor_3d(gctx, GGML_TYPE_F32,
                tile_w, tile_h, latent_c);
            {
                const float * src = (const float *)latent->data;
                float * dst = (float *)tile_latent->data;
                for (int c = 0; c < latent_c; c++) {
                    for (int y = 0; y < tile_h; y++) {
                        for (int x = 0; x < tile_w; x++) {
                            int src_idx = c * latent_h * latent_w + (tile_y + y) * latent_w + (tile_x + x);
                            int dst_idx = c * tile_h * tile_w + y * tile_w + x;
                            dst[dst_idx] = src[src_idx];
                        }
                    }
                }
            }

            // Denoise tile using appropriate model
            struct ggml_tensor * tile_result = nullptr;
            if (is_sdxl || is_kolors) {
                tile_result = denoise_step_sdxl(
                    ctx, gctx, tile_latent, text_embed, uncond_embed,
                    cond, uncond_cond, timestep, cfg_scale);
            } else {
                tile_result = denoise_step_sd(
                    ctx, gctx, tile_latent, text_embed, uncond_embed,
                    timestep, cfg_scale, step);
            }

            if (!tile_result) {
                fprintf(stderr, "%s: denoise_step failed for tile (%d,%d)\n", __func__, tx, ty);
                return false;
            }

            // Blend tile result into accumulator with overlap weights
            const float * result_data = (const float *)tile_result->data;
            for (int c = 0; c < latent_c; c++) {
                for (int y = 0; y < tile_h; y++) {
                    for (int x = 0; x < tile_w; x++) {
                        float weight_x = 1.0f;
                        float weight_y = 1.0f;

                        // Left edge blend (if not at image boundary)
                        if (tile_x > 0 && x < overlap_lat) {
                            weight_x = tile_blend_weight(x, overlap_lat);
                        }
                        // Right edge blend (if not at image boundary)
                        if (tile_x + tile_w < latent_w && x >= tile_w - overlap_lat) {
                            weight_x = tile_blend_weight(tile_w - 1 - x, overlap_lat);
                        }
                        // Top edge blend (if not at image boundary)
                        if (tile_y > 0 && y < overlap_lat) {
                            weight_y = tile_blend_weight(y, overlap_lat);
                        }
                        // Bottom edge blend (if not at image boundary)
                        if (tile_y + tile_h < latent_h && y >= tile_h - overlap_lat) {
                            weight_y = tile_blend_weight(tile_h - 1 - y, overlap_lat);
                        }

                        float weight = weight_x * weight_y;

                        int tile_idx = c * tile_h * tile_w + y * tile_w + x;
                        int out_x = tile_x + x;
                        int out_y = tile_y + y;
                        int out_idx = c * latent_h * latent_w + out_y * latent_w + out_x;

                        accum[out_idx]   += result_data[tile_idx] * weight;
                        weights[out_idx] += weight;
                    }
                }
            }
        }
    }

    // Normalize by accumulated weights and copy to latent
    float * latent_data = (float *)latent->data;
    for (size_t i = 0; i < total_elements; i++) {
        if (weights[i] > 0.0f) {
            latent_data[i] = accum[i] / weights[i];
        }
    }

    return true;
}

//
// Text-to-Image generation
//

struct llama_image * llama_diffusion_txt2img(
    struct llama_diffusion_ctx * ctx,
    const char * prompt,
    const char * negative_prompt,
    int width,
    int height,
    int steps,
    float cfg_scale,
    int64_t seed
) {
    return llama_diffusion_txt2img_with_sampling(ctx, prompt, negative_prompt,
                                                     width, height, steps, cfg_scale, seed, nullptr);
}

struct llama_image * llama_diffusion_txt2img_with_sampling(
    struct llama_diffusion_ctx * ctx,
    const char * prompt,
    const char * negative_prompt,
    int width,
    int height,
    int steps,
    float cfg_scale,
    int64_t seed,
    const struct llama_krea2_sampling_options * sampling
) {
    // Validate inputs
    if (!ctx) {
        fprintf(stderr, "%s: context is NULL\n", __func__);
        return nullptr;
    }
    if (!prompt) {
        fprintf(stderr, "%s: prompt is NULL\n", __func__);
        return nullptr;
    }

    const bool sampling_krea2 = ctx->params.type == LLAMA_DIFFUSION_KREA2_BASE ||
                                ctx->params.type == LLAMA_DIFFUSION_KREA2_TURBO;
    if (sampling && (!sampling_krea2 || !std::isfinite(sampling->ancestral_eta) ||
                     sampling->ancestral_eta < 0 || sampling->ancestral_eta > 1)) {
        fprintf(stderr, "%s: ancestral sampling requires Krea2 and finite eta in [0,1]\n", __func__);
        return nullptr;
    }
    // Resolve random seeds once, before BOTH initial noise and ancestral state.
    if (sampling && seed < 0) seed = (int64_t)std::random_device{}();
    llama_flow_ancestral ancestral(sampling ? sampling->ancestral_eta : 0.0f, (uint64_t)seed);
    llama_flow_ancestral * ancestral_ptr = sampling ? &ancestral : nullptr;

    // Apply defaults
    if (width <= 0) width = ctx->params.default_width;
    if (height <= 0) height = ctx->params.default_height;
    if (steps <= 0) steps = ctx->params.default_steps;
    if (cfg_scale <= 0) cfg_scale = ctx->params.default_cfg_scale;

    // Validate dimensions
    if (!validate_dimensions(width, height)) {
        fprintf(stderr, "%s: invalid dimensions %dx%d (must be multiples of %d)\n",
            __func__, width, height, VAE_DOWNSCALE_FACTOR);
        return nullptr;
    }

    // Check if ready
    if (!ctx->scheduler) {
        fprintf(stderr, "%s: scheduler not initialized\n", __func__);
        return nullptr;
    }

    // Check pipeline type
    bool is_sdxl = (ctx->params.type == LLAMA_DIFFUSION_SDXL);
    bool is_kolors = (ctx->params.type == LLAMA_DIFFUSION_KOLORS);
    bool is_flux = (ctx->params.type == LLAMA_DIFFUSION_FLUX ||
                    ctx->params.type == LLAMA_DIFFUSION_CHROMA);
    bool is_klein = (ctx->params.type == LLAMA_DIFFUSION_FLUX2_KLEIN);
    bool is_z_image = (ctx->params.type == LLAMA_DIFFUSION_Z_IMAGE);
    bool is_krea2_base = (ctx->params.type == LLAMA_DIFFUSION_KREA2_BASE);
    bool is_krea2 = (ctx->params.type == LLAMA_DIFFUSION_KREA2_TURBO) || is_krea2_base;
    bool is_qwen_image = (ctx->params.type == LLAMA_DIFFUSION_QWEN_IMAGE ||
                          ctx->params.type == LLAMA_DIFFUSION_QWEN_IMAGE_EDIT ||
                          ctx->params.type == LLAMA_DIFFUSION_QWEN_IMAGE_21);
    bool is_qwen_image_21 = ctx->params.type == LLAMA_DIFFUSION_QWEN_IMAGE_21;
    bool is_sd3 = (ctx->params.type == LLAMA_DIFFUSION_SD3_MEDIUM ||
                   ctx->params.type == LLAMA_DIFFUSION_SD3_LARGE ||
                   ctx->params.type == LLAMA_DIFFUSION_SD35_MEDIUM ||
                   ctx->params.type == LLAMA_DIFFUSION_SD35_LARGE ||
                   ctx->params.type == LLAMA_DIFFUSION_SD35_LARGE_TURBO);
    bool is_wan = (ctx->params.type == LLAMA_DIFFUSION_WAN ||
                    ctx->params.type == LLAMA_DIFFUSION_WAN_MOE);
    bool is_pixart = (ctx->params.type == LLAMA_DIFFUSION_PIXART_SIGMA ||
                      ctx->params.type == LLAMA_DIFFUSION_PIXART_ALPHA);
    bool is_hunyuan_video = (ctx->params.type == LLAMA_DIFFUSION_HUNYUAN_VIDEO);
    bool is_hunyuan_dit = (ctx->params.type == LLAMA_DIFFUSION_HUNYUAN_DIT);
    bool is_ltx_video = (ctx->params.type == LLAMA_DIFFUSION_LTX_VIDEO);
    bool is_lumina2 = (ctx->params.type == LLAMA_DIFFUSION_LUMINA2);
    bool is_mochi = (ctx->params.type == LLAMA_DIFFUSION_MOCHI);
    bool is_opensora = (ctx->params.type == LLAMA_DIFFUSION_OPENSORA);
    bool is_latte = (ctx->params.type == LLAMA_DIFFUSION_LATTE);
    bool is_auraflow = (ctx->params.type == LLAMA_DIFFUSION_AURAFLOW);

    // Create GGML context for generation
    // DiT models (FLUX, Qwen-Image) need much more memory for the 60-block computation graph
    size_t mem_size = 512 * 1024 * 1024;  // 512 MB default for SD
    if (is_qwen_image || is_qwen_image_21) {
        // NOTE: This is very large but needed for 60 MMDiT blocks + large graph
        // TODO: Optimize with ggml_gallocr for memory reuse
        mem_size = (size_t)24 * 1024 * 1024 * 1024;
    } else if (is_wan) {
        mem_size = (size_t)2 * 1024 * 1024 * 1024;  // 2 GB for Wan (30 cross-attn blocks)
    } else if (is_flux || is_klein || is_hunyuan_video) {
        mem_size = (size_t)4 * 1024 * 1024 * 1024;  // 4 GB for FLUX/Klein/HunyuanVideo
    } else if (is_z_image) {
        mem_size = (size_t)2 * 1024 * 1024 * 1024;  // 2 GB for Z-Image (30 S3-DiT layers + refiners)
    } else if (is_krea2) {
        mem_size = (size_t)4 * 1024 * 1024 * 1024;  // 4 GB for Krea-2 (28 blocks at width 6144)
    } else if (is_sd3 || is_pixart || is_hunyuan_dit || is_ltx_video || is_lumina2 || is_mochi || is_opensora || is_latte || is_auraflow) {
        mem_size = (size_t)1 * 1024 * 1024 * 1024;  // 1 GB for SD3/PixArt/Hunyuan-DiT/LTX-Video/Lumina2/Mochi/OpenSora/Latte/AuraFlow
    } else if (is_sdxl || is_kolors) {
        mem_size = (size_t)1 * 1024 * 1024 * 1024;  // 1 GB for SDXL/Kolors
    }

    struct ggml_init_params gparams;
    gparams.mem_size = mem_size;
    gparams.mem_buffer = nullptr;
    gparams.no_alloc = false;

    struct ggml_context * gctx = ggml_init(gparams);
    if (!gctx) {
        fprintf(stderr, "%s: failed to create GGML context (requested %zu MB)\n",
            __func__, mem_size / (1024 * 1024));
        return nullptr;
    }

    struct llama_image * result = nullptr;

    // For Qwen-Image: compute dynamic time shift based on resolution
    // Reference: diffusers FlowMatchEulerDiscreteScheduler with use_dynamic_shifting=true
    // The shift mu is linearly interpolated based on the image sequence length:
    //   mu = m * image_seq_len + b
    //   where m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    //         b = base_shift - m * base_seq_len
    // From Qwen-Image scheduler_config.json: base_shift=0.5, max_shift=0.9,
    //   base_seq_len=256, max_seq_len=4096
    // Then shift = exp(mu) is used in the static shift formula (mathematically equivalent
    // to the exponential shift with sigma=1.0)
    if (is_qwen_image) {
        // Reference (stable-diffusion.cpp) uses static shift=3.0 for Qwen-Image
        // This matches the DiscreteFlowDenoiser default and produces correct output.
        // The diffusers dynamic shift (base_shift=0.5, max_shift=0.9, exp(mu)) gives
        // much lower shift values (~1.6-2.5) that produce garbled output.
        float shift = 3.0f;

        if (diffusion_debug) {
            fprintf(stderr, "%s: Qwen-Image shift: %.4f\n", __func__, shift);
        }

        llama_scheduler_set_shift(ctx->scheduler, shift);
    } else if (is_z_image) {
        // Z-Image: dynamic shift based on image resolution
        // Reference: diffusers ZImagePipeline uses calculate_shift(base_shift=0.5, max_shift=1.15)
        // mu = m * image_seq_len + b, shift = exp(mu)
        int latent_w = width / VAE_DOWNSCALE_FACTOR;
        int latent_h = height / VAE_DOWNSCALE_FACTOR;
        int patch_size = 2;  // Z-Image patch_size from config
        int image_seq_len = (latent_w / patch_size) * (latent_h / patch_size);
        float base_shift = 0.5f, max_shift = 1.15f;
        int base_seq_len = 256, max_seq_len = 4096;
        float m = (max_shift - base_shift) / (float)(max_seq_len - base_seq_len);
        float b = base_shift - m * base_seq_len;
        float mu = m * image_seq_len + b;
        float shift = expf(mu);
        if (diffusion_debug) {
            fprintf(stderr, "%s: Z-Image dynamic shift: seq_len=%d mu=%.4f shift=%.4f\n",
                    __func__, image_seq_len, mu, shift);
        }
        llama_scheduler_set_shift(ctx->scheduler, shift);
    } else if (is_wan) {
        // Wan 2.1 uses static shift=5.0 (official default)
        llama_scheduler_set_shift(ctx->scheduler, 5.0f);
    } else if (is_hunyuan_video) {
        // HunyuanVideo uses static shift=7.0
        llama_scheduler_set_shift(ctx->scheduler, 7.0f);
    } else if (is_lumina2) {
        // Lumina 2.0 uses static shift=6.0
        llama_scheduler_set_shift(ctx->scheduler, 6.0f);
    } else if (is_mochi) {
        // Mochi uses linear_quadratic schedule (no explicit shift)
        // Flow matching with default shift handled by scheduler
    } else if (ctx->params.type == LLAMA_DIFFUSION_AURAFLOW) {
        // AuraFlow uses static shift=1.73
        llama_scheduler_set_shift(ctx->scheduler, 1.73f);
    } else if (is_klein) {
        // FLUX2 Klein: empirical mu formula from official black-forest-labs/flux2 pipeline
        // Reference: FluxPipeline.compute_empirical_mu() — depends on BOTH image_seq_len AND num_steps
        int latent_w = width / VAE_DOWNSCALE_FACTOR;
        int latent_h = height / VAE_DOWNSCALE_FACTOR;
        // Klein: patch_size=1, but latents are 2x2 packed → packed spatial dims
        int packed_w = latent_w / 2;
        int packed_h = latent_h / 2;
        int image_seq_len = packed_w * packed_h;
        // Empirical coefficients from official pipeline
        float a1 = 8.73809524e-05f, b1 = 1.89833333f;
        float a2 = 0.00016927f,     b2 = 0.45666666f;
        float mu;
        if (image_seq_len > 4300) {
            mu = a2 * (float)image_seq_len + b2;
        } else {
            float m_200 = a2 * (float)image_seq_len + b2;
            float m_10  = a1 * (float)image_seq_len + b1;
            float a = (m_200 - m_10) / 190.0f;
            float b = m_200 - 200.0f * a;
            mu = a * (float)steps + b;
        }
        float shift = expf(mu);
        fprintf(stderr, "%s: Klein empirical shift: seq_len=%d steps=%d mu=%.4f shift=%.4f\n",
                __func__, image_seq_len, steps, mu, shift);
        llama_scheduler_set_shift(ctx->scheduler, shift);
    } else if (is_krea2_base) {
        // Krea-2 Base: use_dynamic_shifting=true. mu depends on the request
        // geometry, so it is installed here, before set_timesteps. `shift` stays
        // at the config's 1.0 (it is the EXPONENT in the exponential shift, not a
        // static time shift), and the scheduler was created with
        // flow_exponential_shift=true.
        //   image_seq_len = (W/16)*(H/16): the /8 VAE then patch_size 2.
        const int image_seq_len = (width / (VAE_DOWNSCALE_FACTOR * 2)) *
                                  (height / (VAE_DOWNSCALE_FACTOR * 2));
        const float mu = krea2_calculate_shift(image_seq_len);
        fprintf(stderr, "%s: Krea-2 Base dynamic shift: %dx%d seq_len=%d mu=%.5f\n",
                __func__, width, height, image_seq_len, mu);
        llama_scheduler_set_flow_shift_mu(ctx->scheduler, mu);
    } else if (is_sd3) {
        // SD3/SD3.5 uses static shift=3.0 (same as sd.cpp DiscreteFlowDenoiser default)
        llama_scheduler_set_shift(ctx->scheduler, 3.0f);
    }

    // Qwen-Image-2.1: exponential dynamic shift + terminal sigma, matching the
    // scheduler_config.json (time_shift_type="exponential",
    // use_dynamic_shifting=true, shift_terminal=0.02).  Must run BEFORE
    // set_timesteps.  The img2img path already installs this; the txt2img
    // path historically fell through to the static linear shift, producing
    // sigmas that ended at ~0.003 instead of 0.02.
    if (ctx->params.type == LLAMA_DIFFUSION_QWEN_IMAGE_21) {
        const int latent_w = width / 16;
        const int latent_h = height / 16;
        const float image_seq_len = (float)(latent_w * latent_h);
        const float mu = 0.5f + (0.9f - 0.5f) * (image_seq_len - 256.0f) / (8192.0f - 256.0f);
        // Exponential shifting uses shift as the exponent (1.0), not the
        // legacy Qwen static shift of 3 installed above.
        llama_scheduler_set_shift(ctx->scheduler, 1.0f);
        llama_scheduler_set_flow_shift_mu(ctx->scheduler, mu);
        llama_scheduler_set_flow_exponential_shift(ctx->scheduler, true);
        llama_scheduler_set_flow_shift_terminal(ctx->scheduler, 0.02f);
        fprintf(stderr, "%s: Qwen-Image-2.1 exponential shift: %dx%d seq=%d mu=%.5f terminal=0.02\n",
            __func__, width, height, (int)image_seq_len, mu);
    }

    // Set up scheduler timesteps
    llama_scheduler_set_timesteps(ctx->scheduler, steps);

    // Variables for embeddings
    struct ggml_tensor * text_embed = nullptr;
    struct ggml_tensor * uncond_embed = nullptr;
    // Krea-2 key-padding masks, one per text stream. Outlive the conditioning
    // block because denoise_step_krea2_cfg re-installs them around each forward.
    std::vector<float> krea2_cond_mask;
    std::vector<float> krea2_uncond_mask;
    struct ggml_tensor * pooled_embed = nullptr;  // For FLUX

    // SDXL-specific variables
    struct llama_sdxl_text_output sdxl_output = { nullptr, nullptr };
    struct llama_sdxl_text_output sdxl_uncond_output = { nullptr, nullptr };
    struct llama_unet_sdxl_cond cond = {};
    struct llama_unet_sdxl_cond uncond_cond = {};

    // Check text embedding cache (optimization for n>1 batch requests)
    std::hash<std::string> str_hash;
    size_t p_hash = str_hash(prompt ? prompt : "");
    size_t n_hash = str_hash(negative_prompt ? negative_prompt : "");
    bool embed_cache_hit = false;

    // NOT PROMPTS ALONE. The references the grounded encode saw, the resolution
    // it saw them at, and whether guidance is on all change what these
    // embeddings mean while leaving both prompts identical -- see
    // diffusion_conditioning_key().
    const size_t c_hash = diffusion_ctx_conditioning_key(ctx, cfg_scale > 1.0f);

    if (ctx->qwen21_images.empty() && ctx->embed_cache.valid &&
        ctx->embed_cache.prompt_hash == p_hash &&
        ctx->embed_cache.neg_prompt_hash == n_hash &&
        ctx->embed_cache.cond_hash == c_hash) {
        // Cache hit — restore embeddings from cache
        text_embed = cache_restore_tensor(gctx, ctx->embed_cache.cond_data, ctx->embed_cache.cond_ne);
        if (ctx->embed_cache.has_uncond) {
            uncond_embed = cache_restore_tensor(gctx, ctx->embed_cache.uncond_data, ctx->embed_cache.uncond_ne);
        }
        if (ctx->embed_cache.has_pooled) {
            pooled_embed = cache_restore_tensor(gctx, ctx->embed_cache.pooled_data, ctx->embed_cache.pooled_ne);
        }
        if (ctx->embed_cache.has_uncond_pooled && (is_sdxl || is_kolors)) {
            struct ggml_tensor * uncond_pooled = cache_restore_tensor(gctx,
                ctx->embed_cache.uncond_pooled_data, ctx->embed_cache.uncond_pooled_ne);
            sdxl_output.pooled_output = pooled_embed;
            sdxl_uncond_output.pooled_output = uncond_pooled;

            cond.original_height = (float)height;
            cond.original_width = (float)width;
            cond.crop_top = 0.0f;
            cond.crop_left = 0.0f;
            cond.target_height = (float)height;
            cond.target_width = (float)width;
            cond.pooled_embeds = sdxl_output.pooled_output;

            uncond_cond.original_height = (float)height;
            uncond_cond.original_width = (float)width;
            uncond_cond.crop_top = 0.0f;
            uncond_cond.crop_left = 0.0f;
            uncond_cond.target_height = (float)height;
            uncond_cond.target_width = (float)width;
            uncond_cond.pooled_embeds = sdxl_uncond_output.pooled_output;
        }

        if (is_wan && ctx->dit) {
            llama_dit_set_num_frames(ctx->dit, 1);
        }

        // Krea-2: restore the masks that belong to these cached streams and
        // re-install the conditional one on the DiT, exactly as the encode path
        // would have. Without this a second render of the same prompt runs with
        // whatever mask the DiT was left holding.
        if (is_krea2) {
            krea2_embed_cache_restore_masks(ctx, krea2_cond_mask, krea2_uncond_mask);
        }

        fprintf(stderr, "%s: using cached text embeddings\n", __func__);
        embed_cache_hit = true;
    }

    if (embed_cache_hit) {
        // Embeddings already restored from cache above
    } else if ((is_qwen_image || is_qwen_image_21) && ctx->dit && ctx->vlm_ctx) {
        // Qwen-Image: Use Qwen2.5-VL text encoder
        text_embed = is_qwen_image_21 ? encode_prompt_qwen_image_21(ctx, gctx, prompt) : encode_prompt_qwen_image(ctx, gctx, prompt);
        if (!text_embed) {
            fprintf(stderr, "%s: Qwen-Image prompt encoding failed\n", __func__);
            ggml_free(gctx);
            return nullptr;
        }
        if (diffusion_debug) {
            float * d = (float *)text_embed->data;
            int n = (int)ggml_nelements(text_embed);
            float mn = d[0], mx = d[0], sum = 0, sum2 = 0;
            for (int j = 0; j < n; j++) {
                if (d[j] < mn) mn = d[j];
                if (d[j] > mx) mx = d[j];
                sum += d[j];
                sum2 += d[j] * d[j];
            }
            float mean = sum / n;
            float std_val = sqrtf(sum2 / n - mean * mean);
            fprintf(stderr, "  text_embed: shape=[%lld,%lld] min=%.4f max=%.4f mean=%.4f std=%.4f\n",
                (long long)text_embed->ne[0], (long long)text_embed->ne[1], mn, mx, mean, std_val);
        }

        // Qwen-Image uses true CFG (two forward passes: conditional + unconditional)
        // Default guidance scale is 4.0 (true_cfg_scale from scheduler_config.json)
        if (cfg_scale > 1.0f) {
            // Encode empty string for unconditional embedding
            uncond_embed = is_qwen_image_21
                ? encode_prompt_qwen_image_21(ctx, gctx, negative_prompt ? negative_prompt : "")
                : encode_prompt_qwen_image(ctx, gctx, "");
            if (!uncond_embed) {
                fprintf(stderr, "%s: WARNING: failed to encode unconditional prompt, running without CFG\n", __func__);
            } else if (diffusion_debug) {
                fprintf(stderr, "  uncond_embed: shape=[%lld,%lld]\n",
                    (long long)uncond_embed->ne[0], (long long)uncond_embed->ne[1]);
            }
        } else {
            uncond_embed = nullptr;
        }
    } else if (is_wan && ctx->dit && ctx->text_encoder) {
        // Wan: Use T5-XXL text encoder
        // Pad both cond and uncond to 512 tokens after T5 encoding to match sd.cpp.
        // The Wan DiT was trained with 512-token context; variable-length causes
        // CFG grid artifacts due to inconsistent cross-attention patterns.
        static const int64_t WAN_TEXT_PAD_LEN = 512;

        text_embed = llama_diffusion_encode_prompt(ctx, gctx, prompt);
        if (!text_embed) {
            fprintf(stderr, "%s: Wan T5 prompt encoding failed\n", __func__);
            ggml_free(gctx);
            return nullptr;
        }

        int64_t n_embd = text_embed->ne[0];

        // Pad cond to fixed 512 tokens
        if (text_embed->ne[1] < WAN_TEXT_PAD_LEN) {
            struct ggml_tensor * padded = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd, WAN_TEXT_PAD_LEN);
            memset(padded->data, 0, ggml_nbytes(padded));
            memcpy(padded->data, text_embed->data, ggml_nbytes(text_embed));
            if (diffusion_debug) {
                fprintf(stderr, "%s: Wan text_embed: padded [%lld,%lld] → [%lld,%lld]\n",
                    __func__, (long long)n_embd, (long long)text_embed->ne[1],
                    (long long)n_embd, (long long)WAN_TEXT_PAD_LEN);
            }
            text_embed = padded;
        }

        if (cfg_scale > 1.0f) {
            const char * neg = (negative_prompt && negative_prompt[0]) ? negative_prompt : "";
            struct ggml_tensor * raw_uncond = llama_diffusion_encode_prompt(ctx, gctx, neg);

            // Pad uncond to fixed 512 tokens
            uncond_embed = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd, WAN_TEXT_PAD_LEN);
            memset(uncond_embed->data, 0, ggml_nbytes(uncond_embed));

            if (raw_uncond) {
                size_t uncond_bytes = ggml_nbytes(raw_uncond);
                size_t max_bytes = ggml_nbytes(uncond_embed);
                memcpy(uncond_embed->data, raw_uncond->data,
                       uncond_bytes < max_bytes ? uncond_bytes : max_bytes);
            }

            if (diffusion_debug) {
                fprintf(stderr, "%s: Wan uncond_embed: padded to [%lld,%lld] (raw uncond tokens=%lld)\n",
                    __func__, (long long)n_embd, (long long)WAN_TEXT_PAD_LEN,
                    raw_uncond ? (long long)raw_uncond->ne[1] : 0LL);
            }
        } else {
            uncond_embed = nullptr;
        }

        // Wan uses 1 frame for txt2img
        llama_dit_set_num_frames(ctx->dit, 1);
    } else if (is_mochi && ctx->dit && ctx->text_encoder) {
        // Mochi: T5-XXL text encoder with 256-token padding
        static const int64_t MOCHI_TEXT_PAD_LEN = 256;

        text_embed = llama_diffusion_encode_prompt(ctx, gctx, prompt);
        if (!text_embed) {
            fprintf(stderr, "%s: Mochi T5 prompt encoding failed\n", __func__);
            ggml_free(gctx);
            return nullptr;
        }

        int64_t n_embd = text_embed->ne[0];

        // Pad cond to fixed 256 tokens (Mochi's context length)
        if (text_embed->ne[1] < MOCHI_TEXT_PAD_LEN) {
            struct ggml_tensor * padded = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd, MOCHI_TEXT_PAD_LEN);
            memset(padded->data, 0, ggml_nbytes(padded));
            memcpy(padded->data, text_embed->data, ggml_nbytes(text_embed));
            text_embed = padded;
        }

        if (cfg_scale > 1.0f) {
            const char * neg = (negative_prompt && negative_prompt[0]) ? negative_prompt : "";
            struct ggml_tensor * raw_uncond = llama_diffusion_encode_prompt(ctx, gctx, neg);
            uncond_embed = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd, MOCHI_TEXT_PAD_LEN);
            memset(uncond_embed->data, 0, ggml_nbytes(uncond_embed));
            if (raw_uncond) {
                size_t uncond_bytes = ggml_nbytes(raw_uncond);
                size_t max_bytes = ggml_nbytes(uncond_embed);
                memcpy(uncond_embed->data, raw_uncond->data,
                       uncond_bytes < max_bytes ? uncond_bytes : max_bytes);
            }
        } else {
            uncond_embed = nullptr;
        }

        // Mochi uses 1 frame for txt2img
        llama_dit_set_num_frames(ctx->dit, 1);
    } else if (is_krea2 && ctx->dit && ctx->text_encoder) {
        // Krea-2 conditioning, computed ONCE for the whole generation (the text
        // stream is fixed across the steps):
        //   Qwen3-VL-4B encode (12 taps) -> text-fusion refiner -> [2560, txt_seq].
        // The 2560 -> 6144 txtmlp projection runs inside the DiT forward, so the cached
        // stream is handed to every step as the DiT context unchanged.
        //
        // Turbo is distilled: guidance is disabled, there is no negative prompt and
        // exactly one DiT forward per step. Base runs real classifier-free guidance,
        // so the negative prompt (the EMPTY STRING when the caller gave none, which
        // is what Krea2Pipeline.encode_prompt does for negative_prompt=None) is
        // encoded through the same two calls into a second cached stream.
        //
        // Only install a mask when there is something to mask -- an all-valid mask
        // must leave the graph exactly as it was before this path learned to pad.
        // Base under CFG runs two streams through the same DiT; pad both to the
        // reference's fixed length so they share one cached forward graph.
        // Costs, both accepted deliberately: the sequence carries ~546 text
        // tokens rather than a handful, and the key-padding mask that comes with
        // padding forces attention onto the manual path (no ggml_flash_attn_ext).
        // What it buys is not rebuilding the 28-block graph on all 56 forwards of
        // a render. Not yet timed on real hardware -- if a render measurement
        // says the trade is wrong, this is the single flag to flip.
        const bool krea2_cfg_active = (is_krea2_base && cfg_scale > 1.0f);

        // ── Reference images SEE the prompt encoder too ─────────────────────
        //
        // The same images ride two paths, and both are needed: the DiT stream
        // (clean in-context tokens, installed below by krea2_install_references)
        // gives the model the pixels, and the GROUNDED encode gives the text
        // conditioning a description that actually saw them. Running only the
        // DiT half would hand the model references its prompt does not know
        // about, which is the reference workflow's own failure mode.
        //
        // The views are non-owning: ctx->krea2_ref_rgb outlives this call.
        const bool krea2_has_refs = !ctx->krea2_ref_rgb.empty();
        std::vector<struct llama_image> krea2_ref_views;
        if (krea2_has_refs) {
            krea2_ref_views.reserve(ctx->krea2_ref_rgb.size());
            for (size_t ri = 0; ri < ctx->krea2_ref_rgb.size(); ri++) {
                struct llama_image im = {};
                im.width    = ctx->krea2_ref_w[ri];
                im.height   = ctx->krea2_ref_h[ri];
                im.channels = 3;
                im.data     = ctx->krea2_ref_rgb[ri].data();
                krea2_ref_views.push_back(im);
            }
        }

        auto krea2_encode_stream = [&](const char * text, std::vector<float> & mask,
                                       const float ** mask_ptr_out, int * mask_len_out)
                                       -> struct ggml_tensor * {
            mask.clear();
            // The grounded layout is compacted by construction (the reference
            // never pads an image-bearing template), so force_pad_to_max has
            // nothing to pad; the cond/uncond lengths are equalized after
            // fusion instead -- see the padding block below.
            struct ggml_tensor * taps = krea2_has_refs
                ? encode_prompt_krea2_grounded(ctx, gctx, text,
                                               krea2_ref_views.data(), (int)krea2_ref_views.size(),
                                               ctx->krea2_grounding_px, &mask, nullptr)
                : encode_prompt_krea2(ctx, gctx, text, &mask,
                                      /*force_pad_to_max=*/krea2_cfg_active);
            if (!taps) return nullptr;
            bool has_pad = false;
            for (float m : mask) { if (m < 0.5f) { has_pad = true; break; } }
            // Emptied when there is nothing to mask, so `mask.empty()` is the single
            // source of truth for "no mask" everywhere downstream (the denoise loop
            // reads these vectors directly).
            if (!has_pad) mask.clear();
            const float * ptr = mask.empty() ? nullptr : mask.data();
            const int len = (int)mask.size();
            llama_dit_krea2_set_text_mask(ctx->dit, ptr, len);
            struct ggml_tensor * fused = llama_dit_krea2_fuse_text(ctx->dit, gctx, taps, ptr);
            *mask_ptr_out = ptr;
            *mask_len_out = len;
            return fused;
        };

        const float * krea2_cond_mask_ptr = nullptr;
        int krea2_cond_mask_len = 0;
        text_embed = krea2_encode_stream(prompt, krea2_cond_mask,
                                         &krea2_cond_mask_ptr, &krea2_cond_mask_len);
        if (!text_embed) {
            fprintf(stderr, "%s: Krea-2 prompt conditioning failed\n", __func__);
            ggml_free(gctx);
            return nullptr;
        }

        uncond_embed = nullptr;
        if (krea2_cfg_active) {
            const char * neg = (negative_prompt && negative_prompt[0]) ? negative_prompt : "";
            const float * unc_mask_ptr = nullptr;
            int unc_mask_len = 0;
            uncond_embed = krea2_encode_stream(neg, krea2_uncond_mask,
                                               &unc_mask_ptr, &unc_mask_len);
            // Leave the DiT holding the CONDITIONAL mask: denoise_step_krea2_cfg
            // swaps it per forward, but any other consumer must see the cond one.
            llama_dit_krea2_set_text_mask(ctx->dit, krea2_cond_mask_ptr, krea2_cond_mask_len);
            if (!uncond_embed) {
                fprintf(stderr, "%s: Krea-2 Base negative-prompt conditioning failed\n", __func__);
                ggml_free(gctx);
                return nullptr;
            }
            // ── ONE CACHED GRAPH FOR BOTH HALVES OF A CFG STEP ──────────────
            //
            // The DiT forward-graph cache is keyed on the text length, so two
            // streams of different lengths rebuild all 28 blocks on every one
            // of the 56 forwards in a render. The text-only path avoids that by
            // padding both streams to the template's fixed 546 tokens
            // (force_pad_to_max). The GROUNDED layout cannot use that: its
            // length is 34-dropped template + N x (visual tokens + 2), so it is
            // set by the images, and the cond/uncond streams differ by exactly
            // the prompt's token count.
            //
            // So equalize AFTER fusion: append zero rows to the shorter stream
            // and mask them off. This is the same mechanism the padded text
            // layout uses -- Task 19's PAD rows are zeros whose values are
            // never read, because every DiT block masks them as keys and the
            // output slice drops them -- with the padding moved past the
            // refiner, where it is provably free: the refiner never sees the
            // pad rows at all, so every REAL row is bit-identical to the
            // unpadded encode.
            //
            // Both masks are installed (the longer stream's is all ones) rather
            // than nullptr for the longer one: a mask changes the graph's SHAPE,
            // so "one masked, one not" would rebuild exactly what this avoids.
            if (uncond_embed && text_embed &&
                uncond_embed->ne[1] != text_embed->ne[1]) {
                const int64_t rows_c = text_embed->ne[1];
                const int64_t rows_u = uncond_embed->ne[1];
                const int64_t rows   = std::max(rows_c, rows_u);
                auto pad_rows = [&](struct ggml_tensor * src, std::vector<float> & mask)
                                    -> struct ggml_tensor * {
                    mask.assign((size_t)rows, 1.0f);
                    for (int64_t r = src->ne[1]; r < rows; r++) mask[(size_t)r] = 0.0f;
                    if (src->ne[1] == rows) return src;
                    struct ggml_tensor * dst =
                        ggml_new_tensor_2d(gctx, GGML_TYPE_F32, src->ne[0], rows);
                    memset(dst->data, 0, ggml_nbytes(dst));
                    memcpy(dst->data, src->data, ggml_nbytes(src));
                    return dst;
                };
                text_embed   = pad_rows(text_embed,   krea2_cond_mask);
                uncond_embed = pad_rows(uncond_embed, krea2_uncond_mask);
                krea2_cond_mask_ptr = krea2_cond_mask.data();
                krea2_cond_mask_len = (int)krea2_cond_mask.size();
                llama_dit_krea2_set_text_mask(ctx->dit, krea2_cond_mask_ptr,
                                                   krea2_cond_mask_len);
                fprintf(stderr, "%s: krea2 CFG streams padded to %lld rows "
                                "(cond %lld, uncond %lld) so both halves of a step share "
                                "one cached graph\n",
                    __func__, (long long)rows, (long long)rows_c, (long long)rows_u);
            }

            if (diffusion_debug) {
                fprintf(stderr, "%s: krea2 uncond stream [%lld,%lld] (negative_prompt=\"%s\")\n",
                    __func__, (long long)uncond_embed->ne[0], (long long)uncond_embed->ne[1], neg);
            }
        }

        if (diffusion_debug) {
            const float * td = (const float *)text_embed->data;
            int64_t tn = ggml_nelements(text_embed);
            float tmin = td[0], tmax = td[0];
            double tsum = 0, tssq = 0;
            for (int64_t i = 0; i < tn; i++) {
                if (td[i] < tmin) tmin = td[i];
                if (td[i] > tmax) tmax = td[i];
                tsum += td[i];
                tssq += (double)td[i] * td[i];
            }
            double tmean = tsum / (double)tn;
            fprintf(stderr, "%s: krea2 text stream [%lld,%lld] min=%.4f max=%.4f mean=%.6f std=%.4f\n",
                __func__, (long long)text_embed->ne[0], (long long)text_embed->ne[1],
                tmin, tmax, tmean, sqrt(tssq / (double)tn - tmean * tmean));
        }
    } else if ((is_pixart || is_hunyuan_dit || is_ltx_video || is_lumina2 || is_z_image || is_opensora || is_latte) && ctx->dit && ctx->text_encoder) {
        // PixArt-Sigma / Hunyuan-DiT / LTX-Video / Lumina 2.0 / Z-Image / OpenSora / Latte: Use text encoder (variable-length)
        text_embed = llama_diffusion_encode_prompt(ctx, gctx, prompt);
        if (!text_embed) {
            fprintf(stderr, "%s: %s text prompt encoding failed\n", __func__,
                is_lumina2 ? "Lumina2" : is_ltx_video ? "LTX-Video" : is_hunyuan_dit ? "Hunyuan-DiT" : "PixArt-Sigma");
            ggml_free(gctx);
            return nullptr;
        }

        // Debug: print text embedding stats
        if (diffusion_debug) {
            const float * td = (const float *)text_embed->data;
            int64_t tn = ggml_nelements(text_embed);
            float tmin = td[0], tmax = td[0], tsum = 0, tssq = 0;
            for (int64_t i = 0; i < tn; i++) {
                if (td[i] < tmin) tmin = td[i];
                if (td[i] > tmax) tmax = td[i];
                tsum += td[i];
                tssq += td[i] * td[i];
            }
            float tmean = tsum / tn;
            float tstd = sqrtf(tssq / tn - tmean * tmean);
            fprintf(stderr, "%s: text_embed shape=[%lld,%lld] std=%.6f mean=%.6f min=%.4f max=%.4f\n",
                __func__, (long long)text_embed->ne[0], (long long)text_embed->ne[1],
                tstd, tmean, tmin, tmax);
        }

        // Video models: set num_frames to 1 for txt2img (image generation)
        if (is_ltx_video || is_opensora || is_latte) {
            llama_dit_set_num_frames(ctx->dit, 1);
        }

        if (cfg_scale > 1.0f) {
            const char * neg = (negative_prompt && negative_prompt[0]) ? negative_prompt : "";
            uncond_embed = llama_diffusion_encode_prompt(ctx, gctx, neg);

            // Pad cond and uncond to the same length (so graph cache can be reused)
            // Don't pad to 300 — without attention masking, zero-padding dilutes attention
            int64_t n_embd = text_embed->ne[0];
            int64_t cond_len = text_embed->ne[1];
            int64_t uncond_len = uncond_embed ? uncond_embed->ne[1] : 0;
            int64_t max_len = std::max(cond_len, uncond_len);

            if (cond_len < max_len) {
                struct ggml_tensor * padded = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd, max_len);
                memset(padded->data, 0, ggml_nbytes(padded));
                memcpy(padded->data, text_embed->data, ggml_nbytes(text_embed));
                text_embed = padded;
            }
            if (uncond_embed && uncond_len < max_len) {
                struct ggml_tensor * padded = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd, max_len);
                memset(padded->data, 0, ggml_nbytes(padded));
                memcpy(padded->data, uncond_embed->data, ggml_nbytes(uncond_embed));
                uncond_embed = padded;
            }
        } else {
            uncond_embed = nullptr;
        }
    } else if (is_klein && ctx->dit && ctx->text_encoder) {
        // FLUX2 Klein: Use Qwen3-8B text encoder (multi-layer [9,18,27] → 12288-dim)
        text_embed = llama_diffusion_encode_prompt(ctx, gctx, prompt);
        if (!text_embed) {
            fprintf(stderr, "%s: Klein Qwen3-8B text encoding failed\n", __func__);
            ggml_free(gctx);
            return nullptr;
        }

        // Text embeddings are now pre-padded to 512 tokens in the text encoder
        // (input tokens padded with PAD_ID=151643 before Qwen3 inference, matching BFL/iris.c)
        fprintf(stderr, "%s: Klein text_embed shape=[%lld,%lld]\n", __func__,
            (long long)text_embed->ne[0], (long long)text_embed->ne[1]);

        // Klein has no pooled embeddings and no guidance embedding
        pooled_embed = nullptr;
        uncond_embed = nullptr;
    } else if ((is_flux || is_hunyuan_video) && ctx->dit && ctx->text_encoder) {
        // FLUX / HunyuanVideo: Use T5 text encoder for main embeddings
        text_embed = llama_diffusion_encode_prompt(ctx, gctx, prompt);
        if (!text_embed) {
            fprintf(stderr, "%s: %s T5 prompt encoding failed\n", __func__,
                is_hunyuan_video ? "HunyuanVideo" : "FLUX");
            ggml_free(gctx);
            return nullptr;
        }

        // HunyuanVideo: set num_frames to 1 for txt2img
        if (is_hunyuan_video) {
            llama_dit_set_num_frames(ctx->dit, 1);
        }

        // Get pooled embeddings from CLIP (text_encoder_2) if available
        if (ctx->text_encoder_2) {
            pooled_embed = encode_clip_pooled(ctx, gctx, ctx->text_encoder_2, prompt);
        }

        // Guidance is handled through the guidance embedding in the DiT
        uncond_embed = nullptr;
    } else if (is_sd3 && ctx->dit && (ctx->text_encoder || !ctx->text_encoder)) {
        // SD3/SD3.5: Construct cross-attention context matching sd.cpp format
        // Format: [4096, 154] where:
        //   First 77 tokens: [CLIP-L(768) | CLIP-G(1280) | zeros(2048)] padded to 4096d
        //   Last 77 tokens: T5-XXL hidden states (4096d), truncated/padded to 77 tokens
        // Pooled: [CLIP-L_pooled(768) | CLIP-G_pooled(1280)] = 2048d

        const int64_t clip_seq = 77;   // CLIP context length
        const int64_t t5_seq = 77;     // T5 tokens per chunk (matching sd.cpp)
        const int64_t text_dim = 4096;
        const int64_t total_seq = clip_seq + t5_seq;  // 154

        bool force_zero = (getenv("LLAMA_ZERO_EMBEDS") != nullptr);

        // Helper lambda: tokenize + encode CLIP, returning hidden states + pooled
        auto encode_clip_full = [&](struct llama_text_encoder_ctx * encoder, const char * p)
            -> struct llama_text_encoder_output {
            struct llama_text_encoder_output out = {};
            if (!encoder || !ctx->tokenizer || !p || force_zero) return out;
            std::vector<int32_t> toks(CLIP_MAX_LENGTH);
            std::vector<float> wts(CLIP_MAX_LENGTH, 1.0f);
            int n = llama_clip_tokenize_weighted(ctx->tokenizer, p,
                toks.data(), wts.data(), CLIP_MAX_LENGTH);
            if (n <= 0) return out;
            return llama_text_encoder_encode(encoder, gctx, toks.data(), n);
        };

        // Helper lambda: fill a [4096, 154] tensor from CLIP-L, CLIP-G, T5 hidden states
        auto fill_sd3_context = [&](float * data,
            struct ggml_tensor * hl, struct ggml_tensor * hg, struct ggml_tensor * t5h) {
            // First 77 tokens: [CLIP-L(768) | CLIP-G(1280) | zeros(2048)]
            for (int64_t t = 0; t < clip_seq; t++) {
                if (hl && t < hl->ne[1]) {
                    memcpy(data + t * text_dim,
                        (float *)hl->data + t * hl->ne[0], hl->ne[0] * sizeof(float));
                }
                if (hg && t < hg->ne[1]) {
                    memcpy(data + t * text_dim + 768,
                        (float *)hg->data + t * hg->ne[0], hg->ne[0] * sizeof(float));
                }
            }
            // Last 77 tokens: T5 hidden states
            if (t5h) {
                int64_t copy_len = std::min(t5h->ne[1], t5_seq);
                for (int64_t t = 0; t < copy_len; t++) {
                    memcpy(data + (clip_seq + t) * text_dim,
                        (float *)t5h->data + t * t5h->ne[0],
                        std::min(t5h->ne[0], text_dim) * sizeof(float));
                }
            }
        };

        // --- Encode cond prompt ---
        struct llama_text_encoder_output clip_l_cond = encode_clip_full(ctx->text_encoder_2, prompt);
        struct llama_text_encoder_output clip_g_cond = encode_clip_full(ctx->text_encoder_3, prompt);
        struct ggml_tensor * t5_cond = (!force_zero && ctx->text_encoder)
            ? llama_diffusion_encode_prompt(ctx, gctx, prompt) : nullptr;

        // Construct text_embed [4096, 154]
        text_embed = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, text_dim, total_seq);
        memset(text_embed->data, 0, ggml_nbytes(text_embed));
        fill_sd3_context((float *)text_embed->data,
            clip_l_cond.last_hidden_state, clip_g_cond.last_hidden_state, t5_cond);

        fprintf(stderr, "%s: SD3 context [%lld, %lld] (CLIP-L%s + CLIP-G%s + T5%s)\n",
            __func__, (long long)text_dim, (long long)total_seq,
            clip_l_cond.last_hidden_state ? " ok" : " zero",
            clip_g_cond.last_hidden_state ? " ok" : " zero",
            t5_cond ? " ok" : " zero");

        // Construct pooled [2048] = CLIP-L(768) + CLIP-G(1280)
        {
            pooled_embed = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 2048);
            memset(pooled_embed->data, 0, ggml_nbytes(pooled_embed));
            if (clip_l_cond.pooled_output) {
                int64_t dim = clip_l_cond.pooled_output->ne[0];
                memcpy(pooled_embed->data, clip_l_cond.pooled_output->data, dim * sizeof(float));
                fprintf(stderr, "%s: CLIP-L pooled [%lld]\n", __func__, (long long)dim);
            }
            if (clip_g_cond.pooled_output) {
                int64_t off = clip_l_cond.pooled_output ? clip_l_cond.pooled_output->ne[0] : 768;
                int64_t dim = clip_g_cond.pooled_output->ne[0];
                memcpy((float *)pooled_embed->data + off,
                    clip_g_cond.pooled_output->data, dim * sizeof(float));
                fprintf(stderr, "%s: CLIP-G pooled [%lld]\n", __func__, (long long)dim);
            }
        }

        // CFG: construct uncond context in same [4096, 154] format
        if (cfg_scale > 1.0f) {
            const char * neg = (negative_prompt && negative_prompt[0]) ? negative_prompt : "";

            struct llama_text_encoder_output clip_l_unc = encode_clip_full(ctx->text_encoder_2, neg);
            struct llama_text_encoder_output clip_g_unc = encode_clip_full(ctx->text_encoder_3, neg);
            struct ggml_tensor * t5_unc = (!force_zero && ctx->text_encoder)
                ? llama_diffusion_encode_prompt(ctx, gctx, neg) : nullptr;

            uncond_embed = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, text_dim, total_seq);
            memset(uncond_embed->data, 0, ggml_nbytes(uncond_embed));
            fill_sd3_context((float *)uncond_embed->data,
                clip_l_unc.last_hidden_state, clip_g_unc.last_hidden_state, t5_unc);
        } else {
            uncond_embed = nullptr;
        }
    } else if (is_kolors && ctx->unet && ctx->vlm_ctx) {
        // Kolors: Use ChatGLM3 text encoder via llama.cpp
        // Encode prompt
        text_embed = encode_prompt_qwen_image(ctx, gctx, prompt);
        if (!text_embed) {
            fprintf(stderr, "%s: Kolors ChatGLM3 prompt encoding failed\n", __func__);
            ggml_free(gctx);
            return nullptr;
        }

        // Extract last token embedding as pooled embedding for label_embed
        int n_embd = (int)text_embed->ne[0];
        int n_tokens = (int)text_embed->ne[1];
        pooled_embed = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, n_embd);
        memcpy(pooled_embed->data,
            (float *)text_embed->data + (n_tokens - 1) * n_embd,
            n_embd * sizeof(float));

        // Pad text embeddings to 256 tokens for consistent cross-attention
        static const int64_t KOLORS_TEXT_PAD_LEN = 256;
        if (text_embed->ne[1] < KOLORS_TEXT_PAD_LEN) {
            struct ggml_tensor * padded = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd, KOLORS_TEXT_PAD_LEN);
            memset(padded->data, 0, ggml_nbytes(padded));
            memcpy(padded->data, text_embed->data, ggml_nbytes(text_embed));
            text_embed = padded;
        }

        // Create SDXL conditioning struct with pooled text + size info
        cond.original_height = (float)height;
        cond.original_width = (float)width;
        cond.crop_top = 0.0f;
        cond.crop_left = 0.0f;
        cond.target_height = (float)height;
        cond.target_width = (float)width;
        cond.pooled_embeds = pooled_embed;

        if (cfg_scale > 1.0f) {
            // Encode negative prompt
            const char * neg = (negative_prompt && negative_prompt[0]) ? negative_prompt : "";
            uncond_embed = encode_prompt_qwen_image(ctx, gctx, neg);
            if (uncond_embed) {
                // Extract pooled from uncond
                int uncond_n_tokens = (int)uncond_embed->ne[1];
                struct ggml_tensor * uncond_pooled = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, n_embd);
                memcpy(uncond_pooled->data,
                    (float *)uncond_embed->data + (uncond_n_tokens - 1) * n_embd,
                    n_embd * sizeof(float));

                // Pad uncond to same length
                if (uncond_embed->ne[1] < KOLORS_TEXT_PAD_LEN) {
                    struct ggml_tensor * padded = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd, KOLORS_TEXT_PAD_LEN);
                    memset(padded->data, 0, ggml_nbytes(padded));
                    memcpy(padded->data, uncond_embed->data, ggml_nbytes(uncond_embed));
                    uncond_embed = padded;
                }

                uncond_cond.original_height = (float)height;
                uncond_cond.original_width = (float)width;
                uncond_cond.crop_top = 0.0f;
                uncond_cond.crop_left = 0.0f;
                uncond_cond.target_height = (float)height;
                uncond_cond.target_width = (float)width;
                uncond_cond.pooled_embeds = uncond_pooled;
            }
        } else {
            uncond_embed = nullptr;
        }
    } else if (is_sdxl && ctx->text_encoder && ctx->text_encoder_2) {
        // SDXL: Use dual text encoder
        sdxl_output = llama_diffusion_encode_prompt_sdxl(ctx, gctx, prompt);
        if (!sdxl_output.hidden_states) {
            fprintf(stderr, "%s: SDXL prompt encoding failed\n", __func__);
            ggml_free(gctx);
            return nullptr;
        }
        text_embed = sdxl_output.hidden_states;

        // Encode negative prompt with SDXL dual encoder
        const char * neg = (negative_prompt && negative_prompt[0]) ? negative_prompt : "";
        sdxl_uncond_output = llama_diffusion_encode_prompt_sdxl(ctx, gctx, neg);
        if (!sdxl_uncond_output.hidden_states) {
            fprintf(stderr, "%s: SDXL negative prompt encoding failed\n", __func__);
            ggml_free(gctx);
            return nullptr;
        }
        uncond_embed = sdxl_uncond_output.hidden_states;

        // Create SDXL conditioning struct with image size info
        cond.original_height = (float)height;
        cond.original_width = (float)width;
        cond.crop_top = 0.0f;
        cond.crop_left = 0.0f;
        cond.target_height = (float)height;
        cond.target_width = (float)width;
        cond.pooled_embeds = sdxl_output.pooled_output;

        // Unconditional conditioning (same size info, different pooled embeds)
        uncond_cond.original_height = (float)height;
        uncond_cond.original_width = (float)width;
        uncond_cond.crop_top = 0.0f;
        uncond_cond.crop_left = 0.0f;
        uncond_cond.target_height = (float)height;
        uncond_cond.target_width = (float)width;
        uncond_cond.pooled_embeds = sdxl_uncond_output.pooled_output;
    } else {
        // Standard SD1.5/2.x encoding
        text_embed = llama_diffusion_encode_prompt(ctx, gctx, prompt);
        if (!text_embed && ctx->text_encoder) {
            // Fallback to zeros if encoding fails
            int hidden_size = llama_text_encoder_get_hidden_size(ctx->text_encoder);
            int max_seq = llama_text_encoder_get_max_position(ctx->text_encoder);
            text_embed = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden_size, max_seq);
            memset(text_embed->data, 0, ggml_nbytes(text_embed));
        }

        // Encode negative prompt (or empty string for unconditional)
        const char * neg = (negative_prompt && negative_prompt[0]) ? negative_prompt : "";
        uncond_embed = llama_diffusion_encode_prompt(ctx, gctx, neg);
        if (!uncond_embed && ctx->text_encoder) {
            // Fallback to zeros if encoding fails
            int hidden_size = llama_text_encoder_get_hidden_size(ctx->text_encoder);
            int max_seq = llama_text_encoder_get_max_position(ctx->text_encoder);
            uncond_embed = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden_size, max_seq);
            memset(uncond_embed->data, 0, ggml_nbytes(uncond_embed));
        }
    }

    // Store embeddings in cache for next call (n>1 batch optimization)
    if (!embed_cache_hit && text_embed) {
        ctx->embed_cache.prompt_hash = p_hash;
        ctx->embed_cache.neg_prompt_hash = n_hash;
        ctx->embed_cache.cond_hash = c_hash;
        cache_store_tensor(text_embed, ctx->embed_cache.cond_data, ctx->embed_cache.cond_ne);
        cache_store_tensor(uncond_embed, ctx->embed_cache.uncond_data, ctx->embed_cache.uncond_ne);
        ctx->embed_cache.has_uncond = (uncond_embed != nullptr);

        // Krea-2 masks travel with the streams they belong to (see the struct).
        krea2_embed_cache_store_masks(ctx, krea2_cond_mask, krea2_uncond_mask);

        // Store pooled embeddings
        if (pooled_embed) {
            cache_store_tensor(pooled_embed, ctx->embed_cache.pooled_data, ctx->embed_cache.pooled_ne);
            ctx->embed_cache.has_pooled = true;
        } else if (is_sdxl && sdxl_output.pooled_output) {
            cache_store_tensor(sdxl_output.pooled_output, ctx->embed_cache.pooled_data, ctx->embed_cache.pooled_ne);
            ctx->embed_cache.has_pooled = true;
        } else {
            ctx->embed_cache.has_pooled = false;
        }

        // SDXL / Kolors uncond pooled
        if (is_sdxl && sdxl_uncond_output.pooled_output) {
            cache_store_tensor(sdxl_uncond_output.pooled_output,
                ctx->embed_cache.uncond_pooled_data, ctx->embed_cache.uncond_pooled_ne);
            ctx->embed_cache.has_uncond_pooled = true;
        } else if (is_kolors && uncond_cond.pooled_embeds) {
            cache_store_tensor(uncond_cond.pooled_embeds,
                ctx->embed_cache.uncond_pooled_data, ctx->embed_cache.uncond_pooled_ne);
            ctx->embed_cache.has_uncond_pooled = true;
        } else {
            ctx->embed_cache.has_uncond_pooled = false;
        }

        ctx->embed_cache.valid = true;
    }

    // Create initial noise
    struct ggml_tensor * latent = llama_diffusion_create_noise(ctx, gctx, width, height, seed);
    if (!latent) {
        fprintf(stderr, "%s: failed to create initial noise\n", __func__);
        ggml_free(gctx);
        return nullptr;
    }

    // Scale initial noise by scheduler's init sigma
    float init_sigma = llama_scheduler_init_noise_sigma(ctx->scheduler);
    float * lat_data = (float *)latent->data;
    size_t lat_n = ggml_nelements(latent);
    for (size_t i = 0; i < lat_n; i++) {
        lat_data[i] *= init_sigma;
    }

    // Debug: verify noise stats right after creation
    if (diffusion_debug) {
        float nmin = lat_data[0], nmax = lat_data[0], nsum = 0;
        for (size_t i = 0; i < lat_n; i++) {
            if (lat_data[i] < nmin) nmin = lat_data[i];
            if (lat_data[i] > nmax) nmax = lat_data[i];
            nsum += lat_data[i];
        }
        fprintf(stderr, "%s: initial noise: min=%.4f max=%.4f mean=%.6f n=%zu init_sigma=%.4f shape=[%lld,%lld,%lld]\n",
            __func__, nmin, nmax, nsum / lat_n, lat_n, init_sigma,
            (long long)latent->ne[0], (long long)latent->ne[1], (long long)latent->ne[2]);
    }

    // Klein: pack 32-ch noise to 128-ch patchified space for DiT denoising
    // [W, H, 32] → [W/2, H/2, 128]
    if (is_klein && ctx->vae) {
        int W = (int)latent->ne[0];
        int H = (int)latent->ne[1];
        int C = (int)latent->ne[2];  // 32
        int W2 = W / 2;
        int H2 = H / 2;
        int C2 = C * 4;  // 128

        fprintf(stderr, "%s: Klein pack: [%d,%d,%d] -> [%d,%d,%d]\n",
            __func__, W, H, C, W2, H2, C2);

        // Create packed latent
        struct ggml_tensor * packed = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, W2, H2, C2);
        float * src = (float *)latent->data;
        float * dst = (float *)packed->data;

        // Pack: for each 2×2 spatial block, interleave channels
        // src layout: [x + W*y + W*H*c], dst layout: [x2 + W2*y2 + W2*H2*c2]
        // Mapping: (x,y,c) → (x/2, y/2, c*4 + (y%2)*2 + (x%2))
        for (int c = 0; c < C; c++) {
            for (int y = 0; y < H; y++) {
                for (int x = 0; x < W; x++) {
                    int x2 = x / 2;
                    int y2 = y / 2;
                    int c2 = c * 4 + (y % 2) * 2 + (x % 2);
                    dst[x2 + W2 * y2 + W2 * H2 * c2] = src[x + W * y + W * H * c];
                }
            }
        }

        // NOTE: Do NOT apply batch norm to initial noise for txt2img.
        // The DiT was trained on batch-normed latents, so at t=1 the input is N(0,1) noise
        // (no batch norm). After denoising, the result is in batch-norm space, so inverse
        // batch norm is applied before VAE decode.

        latent = packed;
        lat_data = (float *)latent->data;
        lat_n = ggml_nelements(latent);
    }

    // Initialize step caching if enabled
    bool cache_enabled = (ctx->params.cache.mode != LLAMA_CACHE_NONE);

    // Krea-2 Base under CFG runs TWO text streams through the DiT per step, and
    // every step cache here (EasyCache, ucache) reuses one stored output across
    // steps -- which would mix a stale unconditional into a fresh conditional.
    // denoise_step_krea2_cfg therefore takes neither. Say so: a silent bypass
    // looks exactly like a cache that is on and not helping.
    if (cache_enabled && is_krea2_base && uncond_embed && cfg_scale > 1.0f) {
        fprintf(stderr, "%s: Krea-2 Base with CFG ignores the '%s' step cache "
                "(two text streams per step); rendering all %d steps uncached\n",
                __func__, llama_cache_mode_name(ctx->params.cache.mode), steps);
    }

    if (cache_enabled) {
        ctx->has_cached_uncond = false;
        ctx->uncond_cache_step = -1;

        if (ctx->params.cache.mode == LLAMA_CACHE_EASYCACHE) {
            if (ctx->dit) {
                llama_dit_cache_init(ctx->dit, steps,
                    ctx->params.cache.cache_interval,
                    ctx->params.cache.start_ratio,
                    ctx->params.cache.end_ratio);
            }
            if (ctx->unet) {
                llama_unet_cache_init(ctx->unet, steps,
                    ctx->params.cache.cache_interval,
                    ctx->params.cache.start_ratio,
                    ctx->params.cache.end_ratio);
            }
        }

        fprintf(stderr, "%s: step caching enabled (%s, interval=%d)\n",
            __func__, llama_cache_mode_name(ctx->params.cache.mode),
            ctx->params.cache.cache_interval);
    }

    // Reset DPM-Solver++ multistep state for DDPM-space models (PixArt-Sigma)
    ctx->dpm_has_prev = false;
    ctx->dpm_prev_pred_x0.clear();
    ctx->dpm_prev_lambda = 0.0f;

    // Reset cancel flag
    ctx->cancel_requested.store(false);

    // Krea-2 in-context references: fit + VAE-encode ONCE for this target
    // geometry and install them on the DiT. Every forward from here on -- both
    // halves of a Base CFG step included -- carries the same clean reference
    // tokens; the sampler never touches them. A failure here abandons the
    // render: a Krea-2 edit that silently ignored its references would return a
    // plausible image that answers a different request.
    if (is_krea2 && ctx->dit) {
        if (!krea2_install_references(ctx, width / VAE_DOWNSCALE_FACTOR,
                                      height / VAE_DOWNSCALE_FACTOR)) {
            fprintf(stderr, "%s: Krea-2 reference conditioning failed; aborting the render\n",
                    __func__);
            ggml_free(gctx);
            return nullptr;
        }
    }

    // Denoising loop
    for (int i = 0; i < steps; i++) {
        if (!report_progress(ctx, i, steps)) {
            fprintf(stderr, "%s: generation cancelled at step %d/%d\n", __func__, i, steps);
            ggml_free(gctx);
            return nullptr;
        }
        report_preview(ctx, i, steps, latent);

        // Debug: print latent stats at key steps
        if (diffusion_debug && is_qwen_image && (i == 0 || i == 1 || i == steps/2 || i == steps - 1)) {
            float * d = (float *)latent->data;
            int n = (int)ggml_nelements(latent);
            float mn = d[0], mx = d[0], sum = 0;
            for (int j = 0; j < n; j++) {
                if (d[j] < mn) mn = d[j];
                if (d[j] > mx) mx = d[j];
                sum += d[j];
            }
            fprintf(stderr, "  step %d/%d latent: min=%.4f max=%.4f mean=%.4f\n",
                i, steps, mn, mx, sum / n);
        }

        struct ggml_tensor * prev_latent = nullptr;

        // MultiDiffusion: tiled denoising for large images with U-Net models
        if (ctx->memory_params.denoise_tile_size > 0 && ctx->unet &&
            ((int)latent->ne[0] * VAE_DOWNSCALE_FACTOR > ctx->memory_params.denoise_tile_size ||
             (int)latent->ne[1] * VAE_DOWNSCALE_FACTOR > ctx->memory_params.denoise_tile_size)) {
            int timestep = llama_scheduler_get_timestep(ctx->scheduler, i);
            bool ok = denoise_step_tiled(ctx, gctx, latent,
                text_embed, uncond_embed,
                (is_sdxl || is_kolors) ? &cond : nullptr,
                (is_sdxl || is_kolors) ? &uncond_cond : nullptr,
                timestep, cfg_scale, i,
                ctx->memory_params.denoise_tile_size,
                ctx->memory_params.denoise_tile_overlap);
            if (ok) {
                // latent updated in-place by denoise_step_tiled
                continue;
            }
            // Fall through to regular denoising if tiled failed (e.g., image fits in one tile)
        }

        if ((is_qwen_image || is_qwen_image_21 || is_wan || is_lumina2 || is_z_image || is_ltx_video || is_mochi) && ctx->dit) {
            // Qwen-Image (including 2.1) / Wan / Lumina 2.0 / Z-Image / LTX
            // Video / Mochi use flow matching with a DiT.  Qwen-Image-2.1
            // must enter this path; falling through to the SD U-Net branch
            // leaves its 64-channel initial noise undenoised.
            int sched_timestep = llama_scheduler_get_timestep(ctx->scheduler, i);
            // The DiT is trained on the scheduler's floating-point sigma.  In
            // particular Qwen-Image-2.1's exponential schedule deliberately
            // produces several values that round to the same 1/1000 timestep.
            // Feeding that rounded value to the DiT while Euler advances with
            // the exact sigma table leaves visible high-frequency residue.
            int n_sigmas = 0;
            const float * sigmas = llama_scheduler_get_sigmas(ctx->scheduler, &n_sigmas);
            float sigma = (sigmas && i < n_sigmas) ? sigmas[i]
                                                   : (float)sched_timestep / 1000.0f;

            if (diffusion_debug) {
                fprintf(stderr, "  step %d: sched_t=%d sigma=%.6f\n",
                    i, sched_timestep, sigma);
            }

            // Wan 2.2 MoE: select expert based on timestep
            struct llama_dit_ctx * saved_dit = ctx->dit;
            if (ctx->dit_2 && ctx->params.type == LLAMA_DIFFUSION_WAN_MOE) {
                ctx->dit = (sched_timestep >= ctx->moe_boundary_timestep) ? ctx->dit : ctx->dit_2;
                if (diffusion_debug) {
                    fprintf(stderr, "  MoE: using expert %d (boundary=%d)\n",
                        ctx->dit == saved_dit ? 1 : 2, ctx->moe_boundary_timestep);
                }
            }

            prev_latent = denoise_step_qwen_image(
                ctx, gctx, latent, text_embed, uncond_embed, sigma, sched_timestep, cfg_scale, i);

            ctx->dit = saved_dit;
        } else if (is_sd3 && ctx->dit) {
            // SD3/SD3.5: Use flow matching with DiT + CFG + pooled embeddings
            int sched_timestep = llama_scheduler_get_timestep(ctx->scheduler, i);
            float sigma = (float)sched_timestep / 1000.0f;
            prev_latent = denoise_step_qwen_image(
                ctx, gctx, latent, text_embed, uncond_embed, sigma, sched_timestep, cfg_scale, i, pooled_embed);
        } else if ((is_pixart || is_hunyuan_dit) && ctx->dit) {
            // PixArt-Sigma / Hunyuan-DiT: Use epsilon/v-prediction with DiT
            int timestep = llama_scheduler_get_timestep(ctx->scheduler, i);
            prev_latent = denoise_step_pixart(
                ctx, gctx, latent, text_embed, uncond_embed, timestep, cfg_scale, i);
        } else if (is_krea2 && ctx->dit) {
            // Krea-2: flow matching, no pooled embed, no guidance embedding. The DiT is
            // handed sigma in [0,1] and rescales by 1000 internally
            // (Krea2TimestepEmbedding).
            int sched_timestep = llama_scheduler_get_timestep(ctx->scheduler, i);
            float t = (float)sched_timestep / 1000.0f;
            if (uncond_embed && cfg_scale > 1.0f) {
                // Base: two forwards per step, combined as the standard
                //   noise_pred = uncond + g*(cond - uncond).
                // The reference writes the SAME thing as
                //   noise_pred = cond + g_ref*(cond - uncond)   (pipeline_krea2.py:666,
                // docstring :489-492), so g = 1 + g_ref and the reference's
                // default g_ref = 4.5 is our default_cfg_scale = 5.5.
                prev_latent = denoise_step_krea2_cfg(
                    ctx, gctx, latent, text_embed, uncond_embed,
                    krea2_cond_mask.empty() ? nullptr : krea2_cond_mask.data(),
                    (int)krea2_cond_mask.size(),
                    krea2_uncond_mask.empty() ? nullptr : krea2_uncond_mask.data(),
                    (int)krea2_uncond_mask.size(),
                    t, sched_timestep, cfg_scale, ancestral_ptr,
                    i + 1 < steps ? llama_scheduler_get_timestep(ctx->scheduler, i + 1) / 1000.0f : 0.0f);
            } else {
                // Turbo (distilled): one DiT forward per step with the cached text
                // stream; no negative prompt, no CFG. Unchanged.
                prev_latent = denoise_step_flux(
                    ctx, gctx, latent, text_embed, nullptr, t, sched_timestep, 1.0f, i,
                    ancestral_ptr, i + 1 < steps ? llama_scheduler_get_timestep(ctx->scheduler, i + 1) / 1000.0f : 0.0f);
            }
        } else if (is_klein && ctx->dit) {
            // FLUX2 Klein: Flow matching with DiT, no CFG, no pooled embed
            int sched_timestep = llama_scheduler_get_timestep(ctx->scheduler, i);
            float t = (float)sched_timestep / 1000.0f;
            prev_latent = denoise_step_flux(
                ctx, gctx, latent, text_embed, nullptr, t, sched_timestep, cfg_scale, i);
        } else if ((is_flux || is_hunyuan_video) && ctx->dit) {
            // FLUX / HunyuanVideo / Z-Image: Use flow matching with DiT
            int sched_timestep = llama_scheduler_get_timestep(ctx->scheduler, i);
            float t = (float)sched_timestep / 1000.0f;
            // Z-Image timestep flip is handled in llama_dit_forward() (line ~8682)

            prev_latent = denoise_step_flux(
                ctx, gctx, latent, text_embed, pooled_embed, t, sched_timestep, cfg_scale, i);
        } else if ((is_sdxl || is_kolors) && ctx->unet) {
            // SDXL / Kolors: Use SDXL-specific denoising with size/pooled conditioning
            int timestep = llama_scheduler_get_timestep(ctx->scheduler, i);
            prev_latent = denoise_step_sdxl(
                ctx, gctx, latent, text_embed, uncond_embed,
                &cond, &uncond_cond, timestep, cfg_scale);
        } else {
            // Standard SD1.5/2.x denoising
            int timestep = llama_scheduler_get_timestep(ctx->scheduler, i);
            prev_latent = denoise_step_sd(
                ctx, gctx, latent, text_embed, uncond_embed, timestep, cfg_scale, i);
        }

        if (prev_latent) {
            // Copy result back to latent
            memcpy(latent->data, prev_latent->data, ggml_nbytes(latent));
        }
    }

    // Reset step caches
    if (cache_enabled) {
        if (ctx->dit) {
            llama_dit_cache_reset(ctx->dit);
        }
        if (ctx->unet) {
            llama_unet_cache_reset(ctx->unet);
        }
        ctx->has_cached_uncond = false;
    }

    report_progress(ctx, steps, steps);

    // Klein: inverse batch norm + unpack 128-ch → 32-ch before VAE decode
    if (is_klein && ctx->vae) {
        int W2 = (int)latent->ne[0];   // packed width
        int H2 = (int)latent->ne[1];   // packed height
        int C2 = (int)latent->ne[2];   // 128
        int W = W2 * 2;
        int H = H2 * 2;
        int C = C2 / 4;  // 32

        float * packed_data = (float *)latent->data;

        // Inverse batch norm: x * sqrt(var + eps) + mean
        if (llama_vae_has_batch_norm(ctx->vae)) {
            const float * bn_mean = llama_vae_get_bn_mean(ctx->vae);
            const float * bn_var = llama_vae_get_bn_var(ctx->vae);
            const float eps = 1e-4f;  // BFL FLUX2 uses eps=1e-4 for batch norm
            int spatial = W2 * H2;
            for (int c = 0; c < C2; c++) {
                float std_dev = sqrtf(bn_var[c] + eps);
                for (int i = 0; i < spatial; i++) {
                    packed_data[i + spatial * c] = packed_data[i + spatial * c] * std_dev + bn_mean[c];
                }
            }
            fprintf(stderr, "%s: Klein inverse batch norm applied\n", __func__);
        }

        // Unpack: [W/2, H/2, 128] → [W, H, 32]
        struct ggml_tensor * unpacked = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, W, H, C);
        float * dst = (float *)unpacked->data;

        for (int c = 0; c < C; c++) {
            for (int y = 0; y < H; y++) {
                for (int x = 0; x < W; x++) {
                    int x2 = x / 2;
                    int y2 = y / 2;
                    int c2 = c * 4 + (y % 2) * 2 + (x % 2);
                    dst[x + W * y + W * H * c] = packed_data[x2 + W2 * y2 + W2 * H2 * c2];
                }
            }
        }

        latent = unpacked;
        fprintf(stderr, "%s: Klein unpack: [%d,%d,%d] -> [%d,%d,%d]\n",
            __func__, W2, H2, C2, W, H, C);
    }

    // Decode latent to image
    result = llama_diffusion_decode_latent(ctx, gctx, latent);

    ggml_free(gctx);
    return result;
}

//
// FLUX.2 Klein reference conditioning (see the header for the contract).
//

// ── Krea-2 in-context reference geometry ───────────────────────────────────
//
// Separable antialiased bilinear resample -- torch's
// `F.interpolate(mode="bilinear", antialias=True)`, which is what the ADAPTER
// TRAINER used (`_fit_prep`, krea2edit-trainer/krea2_edit.py). The ComfyUI node
// resamples with `mode="bicubic", antialias=True` instead, so train and infer
// already disagree on the kernel upstream; matching the trainer is the closer of
// the two, and the difference is a sub-LSB-scale change in the reference latent,
// not a structural one. Documented rather than assumed harmless.
static void krea2_aa_axis_weights(
    int in_len, int out_len,
    std::vector<int> & starts, std::vector<int> & lens, std::vector<float> & wts, int & maxlen
) {
    const double scale   = (double)in_len / (double)out_len;
    const double support = scale >= 1.0 ? scale : 1.0;   // triangle radius 1, widened when downscaling
    const double invs    = scale >= 1.0 ? 1.0 / scale : 1.0;
    maxlen = (int)ceil(support * 2.0) + 2;
    starts.assign((size_t)out_len, 0);
    lens.assign((size_t)out_len, 0);
    wts.assign((size_t)out_len * maxlen, 0.0f);
    for (int o = 0; o < out_len; o++) {
        const double center = (o + 0.5) * scale;
        int x0 = (int)floor(center - support + 0.5);
        int x1 = (int)floor(center + support + 0.5);
        if (x0 < 0) x0 = 0;
        if (x1 > in_len) x1 = in_len;
        if (x1 <= x0) { x0 = std::min(std::max(0, (int)center), in_len - 1); x1 = x0 + 1; }
        double sum = 0.0;
        for (int x = x0; x < x1 && (x - x0) < maxlen; x++) {
            const double t = fabs((x + 0.5 - center) * invs);
            const double w = t < 1.0 ? 1.0 - t : 0.0;
            wts[(size_t)o * maxlen + (x - x0)] = (float)w;
            sum += w;
        }
        if (sum <= 0.0) { wts[(size_t)o * maxlen] = 1.0f; sum = 1.0; }
        for (int k = 0; k < maxlen; k++) wts[(size_t)o * maxlen + k] /= (float)sum;
        starts[(size_t)o] = x0;
        lens[(size_t)o]   = std::min(x1 - x0, maxlen);
    }
}

void krea2_resample_rgb_aa(
    const unsigned char * src, int sw, int sh,
    std::vector<unsigned char> & dst, int dw, int dh
) {
    std::vector<int> xs, xl, ys, yl;
    std::vector<float> xw, yw;
    int xmax = 0, ymax = 0;
    krea2_aa_axis_weights(sw, dw, xs, xl, xw, xmax);
    krea2_aa_axis_weights(sh, dh, ys, yl, yw, ymax);

    std::vector<float> mid((size_t)dw * sh * 3, 0.0f);      // horizontal pass
    for (int y = 0; y < sh; y++) {
        for (int x = 0; x < dw; x++) {
            float acc[3] = { 0.0f, 0.0f, 0.0f };
            for (int k = 0; k < xl[(size_t)x]; k++) {
                const float w = xw[(size_t)x * xmax + k];
                const unsigned char * p = src + ((size_t)y * sw + xs[(size_t)x] + k) * 3;
                acc[0] += w * p[0]; acc[1] += w * p[1]; acc[2] += w * p[2];
            }
            float * q = mid.data() + ((size_t)y * dw + x) * 3;
            q[0] = acc[0]; q[1] = acc[1]; q[2] = acc[2];
        }
    }
    dst.assign((size_t)dw * dh * 3, 0);
    for (int y = 0; y < dh; y++) {
        for (int x = 0; x < dw; x++) {
            float acc[3] = { 0.0f, 0.0f, 0.0f };
            for (int k = 0; k < yl[(size_t)y]; k++) {
                const float w = yw[(size_t)y * ymax + k];
                const float * p = mid.data() + ((size_t)(ys[(size_t)y] + k) * dw + x) * 3;
                acc[0] += w * p[0]; acc[1] += w * p[1]; acc[2] += w * p[2];
            }
            unsigned char * q = dst.data() + ((size_t)y * dw + x) * 3;
            for (int c = 0; c < 3; c++) {
                const float v = acc[c] + 0.5f;
                q[c] = (unsigned char)(v < 0.0f ? 0.0f : (v > 255.0f ? 255.0f : v));
            }
        }
    }
}

// `fit_mode = "fit"`, the krea2edit v1.2 default (`_fit_encode_image`, see
// Krea-2 fit geometry (see docs/krea2.md) 
// resolved-facts.md). Branch A keeps the reference at the TARGET grid when the
// aspect ratios are within CROP_TOL; branch B snaps the fitted size to whole
// tokens (/16 px) and crops the source so the fit lands on that grid exactly,
// which is what produces a reference grid SMALLER than the target and therefore
// the centered fractional RoPE offsets. The legacy `crop` mode is not
// implemented in v1: it always yields grid == target (offsets 0), i.e. a strict
// subset of what `fit` already covers, and the shipped node defaults to `fit`.
//
// The DECISION is pure integer/double arithmetic and is split out so it can be
// tested without a model, a VAE or a GPU: a wrong `nw/nh` here produces a
// correctly-SHAPED reference grid holding the wrong pixels, which every
// downstream shape check passes. See tests/test-diffusion.cpp
// `test_krea2_fit_geometry`.
bool krea2_fit_reference_geometry(
    int iw, int ih, int px_w, int px_h, struct krea2_fit_geometry * out
) {
    if (!out || iw <= 0 || ih <= 0 || px_w < 16 || px_h < 16) return false;

    const double CROP_TOL = 0.08;
    const double sc = std::min((double)px_h / ih, (double)px_w / iw);   // fit-inside scale

    int nw, nh, cw, chh;
    bool branch_a;
    if (ih * sc >= px_h * (1.0 - CROP_TOL) && iw * sc >= px_w * (1.0 - CROP_TOL)) {
        // (A) near-matched aspect ratio: center-crop at the FILL scale and take
        // the target size exactly, so the reference grid == the target grid.
        branch_a = true;
        const double sfill = std::max((double)px_h / ih, (double)px_w / iw);
        chh = (int)std::min((int64_t)ih, (int64_t)llround(px_h / sfill));
        cw  = (int)std::min((int64_t)iw, (int64_t)llround(px_w / sfill));
        nh = px_h; nw = px_w;
    } else {
        // (B) genuine aspect mismatch: floor the fitted size to whole TOKENS
        // (/16 px), then CROP TO GRID so the fitted axis lands on that size at
        // scale `sc` exactly. One axis always saturates at the /16-floored
        // target, because that axis is the one that set `sc`.
        branch_a = false;
        nh = std::min(std::max(16, ((int)(ih * sc) / 16) * 16), std::max(16, (px_h / 16) * 16));
        nw = std::min(std::max(16, ((int)(iw * sc) / 16) * 16), std::max(16, (px_w / 16) * 16));
        chh = (int)std::min((int64_t)ih, std::max((int64_t)1, (int64_t)llround(nh / sc)));
        cw  = (int)std::min((int64_t)iw, std::max((int64_t)1, (int64_t)llround(nw / sc)));
    }
    if (chh <= 0 || cw <= 0) return false;

    out->branch_a = branch_a;
    out->nw = nw;
    out->nh = nh;
    out->crop_w = cw;
    out->crop_h = chh;
    out->crop_x = (iw - cw) / 2;
    out->crop_y = (ih - chh) / 2;
    return true;
}

static bool krea2_fit_reference_rgb(
    const unsigned char * src, int iw, int ih,
    int px_w, int px_h,
    std::vector<unsigned char> & out, int & nw, int & nh
) {
    struct krea2_fit_geometry g = {};
    if (!krea2_fit_reference_geometry(iw, ih, px_w, px_h, &g)) return false;
    nw = g.nw; nh = g.nh;

    std::vector<unsigned char> crop((size_t)g.crop_w * g.crop_h * 3);
    for (int y = 0; y < g.crop_h; y++) {
        memcpy(crop.data() + (size_t)y * g.crop_w * 3,
               src + ((size_t)(g.crop_y + y) * iw + g.crop_x) * 3, (size_t)g.crop_w * 3);
    }
    // The trainer skips the resize when the crop already landed on (nh, nw).
    if (g.crop_w == nw && g.crop_h == nh) { out.swap(crop); return true; }
    krea2_resample_rgb_aa(crop.data(), g.crop_w, g.crop_h, out, nw, nh);
    return true;
}

// ── Krea-2 LoRA TRAINING preprocessing ────────────────────────────────────────
// See src/llama-diffusion-internal.h for the contracts.

bool krea2_train_fit_square(int iw, int ih, int res, struct krea2_train_fit_geometry * out) {
    if (!out || iw <= 0 || ih <= 0 || res < 16) return false;
    const int side = std::min(iw, ih);
    out->crop_w = side;
    out->crop_h = side;
    // Floor division, the same centring krea2_fit_reference_geometry uses: an
    // odd overhang leaves the extra pixel on the right / bottom.
    out->crop_x = (iw - side) / 2;
    out->crop_y = (ih - side) / 2;
    out->res    = res;
    out->res_w  = res;
    out->res_h  = res;
    return true;
}

int krea2_train_bucket_count(void) { return 7; }

bool krea2_train_buckets(int res, struct krea2_train_bucket * out, int * n) {
    // Preserve the original bucket dimensions only when every side is on
    // the /16 patch grid: 28*(res/32) requires res to be a multiple of128.
    // Other accepted training resolutions use the server's square fallback,
    // rather than silently truncating a patch (e.g.56px at res64).
    if (!out || !n || res < 128 || res % 128 != 0) return false;
    // Ratios chosen to sit near res^2 in area with both sides a multiple of 16.
    // Scale is res/512 so the confirmed 512 set is reproduced exactly.
    const int u = res / 32;                       // 512 -> 16
    // Keep the original five indices stable for existing plan.json files.
    // 24:43 matches 768x1376 plates exactly at res=512; the old 3:5
    // bucket removed 48 source pixels from both head and feet. Round new
    // dimensions to the patch grid when res is not an exact multiple of 512.
    const int narrow = std::max(16, ((24*u + 8) / 16) * 16);
    const int long_side = std::max(16, ((43*u + 8) / 16) * 16);
    const struct krea2_train_bucket set[7] = {
        {32*u, 32*u},                             // 1.000
        {28*u, 36*u},                             // 0.778
        {36*u, 28*u},                             // 1.286
        {24*u, 40*u},                             // 0.600
        {40*u, 24*u},                             // 1.667
        {narrow, long_side},                      // 0.558 at 512
        {long_side, narrow},                      // 1.792 at 512
    };
    for (int i = 0; i < 7; i++) out[i] = set[i];
    *n = 7;
    return true;
}

int krea2_train_pick_bucket(int iw, int ih, const struct krea2_train_bucket * b, int n) {
    if (iw <= 0 || ih <= 0 || !b || n <= 0) return -1;
    // Log-ratio distance: symmetric in w/h, so a 2:1 and a 1:2 image are equally
    // far from square. Ties break toward the earlier bucket, which is the square.
    const double r = std::log((double)iw / (double)ih);
    int best = 0; double bestd = 1e300;
    for (int i = 0; i < n; i++) {
        if (b[i].w <= 0 || b[i].h <= 0) continue;
        const double d = std::fabs(r - std::log((double)b[i].w / (double)b[i].h));
        if (d < bestd - 1e-12) { bestd = d; best = i; }
    }
    return best;
}

bool krea2_train_fit_square_rgb(
    const unsigned char * src, int iw, int ih, int res, std::vector<unsigned char> & out
) {
    struct krea2_train_fit_geometry g = {};
    if (!src || !krea2_train_fit_square(iw, ih, res, &g)) return false;

    std::vector<unsigned char> crop((size_t)g.crop_w * g.crop_h * 3);
    for (int y = 0; y < g.crop_h; y++) {
        memcpy(crop.data() + (size_t)y * g.crop_w * 3,
               src + ((size_t)(g.crop_y + y) * iw + g.crop_x) * 3, (size_t)g.crop_w * 3);
    }
    // A square source at the training resolution needs no resample at all --
    // and skipping it keeps the bytes bit-identical rather than merely close.
    if (g.crop_w == res && g.crop_h == res) { out.swap(crop); return true; }
    krea2_resample_rgb_aa(crop.data(), g.crop_w, g.crop_h, out, res, res);
    return true;
}

bool krea2_train_fit_bucket(int iw, int ih, int res,
                            struct krea2_train_fit_geometry * out, int * bucket) {
    if (!out || iw <= 0 || ih <= 0) return false;
    struct krea2_train_bucket b[8]; int n = 0;
    if (!krea2_train_buckets(res, b, &n)) return false;
    const int bi = krea2_train_pick_bucket(iw, ih, b, n);
    if (bi < 0) return false;

    // Cover the bucket, then centre-crop the overhang. Whichever source axis is
    // proportionally longer than the bucket is the one that loses pixels.
    const double want = (double)b[bi].w / (double)b[bi].h;
    int cw = iw, ch = ih;
    if ((double)iw / (double)ih > want) { cw = (int)std::llround((double)ih * want); }
    else                                { ch = (int)std::llround((double)iw / want); }
    // llround can land one pixel outside on a source whose ratio is a hair off
    // the bucket's; clamping is correct here and a hard failure is not, because
    // refusing would drop a legitimate training image.
    if (cw > iw) cw = iw;
    if (ch > ih) ch = ih;
    if (cw <= 0 || ch <= 0) return false;

    out->crop_w = cw; out->crop_h = ch;
    out->crop_x = (iw - cw) / 2;   // same floor-centring as the square fit
    out->crop_y = (ih - ch) / 2;
    out->res_w  = b[bi].w;
    out->res_h  = b[bi].h;
    out->res    = (b[bi].w == b[bi].h) ? b[bi].w : 0;
    if (bucket) *bucket = bi;
    return true;
}

bool krea2_train_fit_bucket_rgb(
    const unsigned char * src, int iw, int ih, int res,
    std::vector<unsigned char> & out, int * bucket
) {
    struct krea2_train_fit_geometry g = {};
    if (!src || !krea2_train_fit_bucket(iw, ih, res, &g, bucket)) return false;

    std::vector<unsigned char> crop((size_t)g.crop_w * g.crop_h * 3);
    for (int y = 0; y < g.crop_h; y++) {
        memcpy(crop.data() + (size_t)y * g.crop_w * 3,
               src + ((size_t)(g.crop_y + y) * iw + g.crop_x) * 3, (size_t)g.crop_w * 3);
    }
    // A crop that already landed on the bucket needs no resample at all -- and
    // skipping it keeps the bytes bit-identical rather than merely close.
    if (g.crop_w == g.res_w && g.crop_h == g.res_h) { out.swap(crop); return true; }
    krea2_resample_rgb_aa(crop.data(), g.crop_w, g.crop_h, out, g.res_w, g.res_h);
    return true;
}

static bool krea2_train_is_krea2(const struct llama_diffusion_ctx * ctx) {
    return ctx && (ctx->params.type == LLAMA_DIFFUSION_KREA2_TURBO ||
                   ctx->params.type == LLAMA_DIFFUSION_KREA2_BASE);
}

// The shared tail of both training image encoders: an already-fitted res_w x
// res_h packed-RGB buffer -> VAE encode -> the [W, H, C] float copy-out. The
// two entry points differ ONLY in which fit produced `fitted`, so everything
// downstream of the fit lives here once.
static bool krea2_train_encode_fitted(
    struct llama_diffusion_ctx * ctx,
    const std::vector<unsigned char> & fitted, int res_w, int res_h,
    std::vector<float> & out, std::string & err
) {
    struct llama_image im = {};
    im.width = res_w; im.height = res_h; im.channels = 3;
    im.data = const_cast<unsigned char *>(fitted.data());

    const size_t arena = (size_t)res_w * res_h * 48 * sizeof(float)
                       + 256 * ggml_tensor_overhead() + (1u << 24);
    struct ggml_init_params ip = { arena, nullptr, false };
    struct ggml_context * g = ggml_init(ip);
    if (!g) { err = "out of memory building the VAE encode scratch context"; return false; }

    // The SAME call the reference and img2img paths take: VAE encode plus the
    // per-channel (x - QWEN_LATENTS_MEAN) / QWEN_LATENTS_STD scaling that is
    // krea-2's `process_latent_in`. Nothing is duplicated here.
    struct ggml_tensor * z = llama_diffusion_encode_image(ctx, g, &im);
    if (!z) { ggml_free(g); err = "VAE encode failed"; return false; }

    const int64_t W = z->ne[0], H = z->ne[1], C = z->ne[2];
    const int64_t want_w = res_w / VAE_DOWNSCALE_FACTOR;
    const int64_t want_h = res_h / VAE_DOWNSCALE_FACTOR;
    if (W != want_w || H != want_h || C != FLUX_LATENT_CHANNELS) {
        char buf[192];
        snprintf(buf, sizeof(buf),
                 "VAE returned a [%lld, %lld, %lld] latent, expected [%lld, %lld, %d]",
                 (long long)W, (long long)H, (long long)C,
                 (long long)want_w, (long long)want_h, FLUX_LATENT_CHANNELS);
        ggml_free(g);
        err = buf;
        return false;
    }
    // [W, H, C] with W fastest -- the element order llama_dit_train_step
    // consumes; ggml's own layout already is that, so this is a straight copy.
    out.assign((const float *)z->data, (const float *)z->data + (size_t)(W * H * C));
    ggml_free(g);
    return true;
}

// The shared front half: the model / VAE / resolution refusals both entry
// points make, in the same order and with the same messages.
static bool krea2_train_encode_precheck(
    struct llama_diffusion_ctx * ctx, const unsigned char * rgb, int res,
    std::string & err
) {
    if (!ctx || !rgb) { err = "no context or pixels"; return false; }
    if (!krea2_train_is_krea2(ctx)) {
        err = "the resident model is not a Krea-2 pipeline";
        return false;
    }
    if (!ctx->vae) { err = "the Krea-2 VAE is not loaded"; return false; }
    if (res < 16 || res % 16 != 0) {
        err = "training resolution must be a multiple of 16 and at least 16";
        return false;
    }
    return true;
}

bool krea2_train_encode_image(
    struct llama_diffusion_ctx * ctx,
    const unsigned char * rgb, int w, int h, int res,
    std::vector<float> & out, std::string & err
) {
    out.clear();
    if (!krea2_train_encode_precheck(ctx, rgb, res, err)) return false;

    std::vector<unsigned char> fitted;
    if (!krea2_train_fit_square_rgb(rgb, w, h, res, fitted)) {
        err = "could not fit the image to a " + std::to_string(res) + "px square";
        return false;
    }
    return krea2_train_encode_fitted(ctx, fitted, res, res, out, err);
}

bool krea2_train_encode_image_bucket(
    struct llama_diffusion_ctx * ctx,
    const unsigned char * rgb, int w, int h, int res,
    std::vector<float> & out, int & bucket, int & res_w, int & res_h,
    std::string & err
) {
    out.clear();
    bucket = -1;
    res_w = res_h = 0;
    if (!krea2_train_encode_precheck(ctx, rgb, res, err)) return false;

    struct krea2_train_bucket set[8];
    int n_set = 0;
    if (!krea2_train_buckets(res, set, &n_set) || n_set <= 0) {
        err = "no aspect bucket set for resolution " + std::to_string(res);
        return false;
    }

    std::vector<unsigned char> fitted;
    if (!krea2_train_fit_bucket_rgb(rgb, w, h, res, fitted, &bucket)) {
        err = "could not fit the image to an aspect bucket at resolution " + std::to_string(res);
        return false;
    }
    if (bucket < 0 || bucket >= n_set) {
        err = "the fit returned bucket " + std::to_string(bucket) + ", outside the "
            + std::to_string(n_set) + "-bucket set";
        return false;
    }
    // Read res_w/res_h from the BUCKET SET, never krea2_train_fit_geometry::res:
    // that field is the square alias and is 0 for the four non-square buckets,
    // which would silently produce a zero-sized latent.
    res_w = set[bucket].w;
    res_h = set[bucket].h;

    return krea2_train_encode_fitted(ctx, fitted, res_w, res_h, out, err);
}

// The shared body of the two training-cache text encoders. `want_taps` selects
// WHERE the stream is taken from: the pre-fusion 12-tap capture (taps mode) or
// the DiT's fused output (fused mode). Everything else -- the arena, the
// materialised mask, the interior-PAD refusal -- is identical, and deliberately
// so: the two caches must refuse the same inputs for the same reasons.
static bool krea2_train_encode_caption_impl(
    struct llama_diffusion_ctx * ctx,
    const char * caption,
    bool want_taps,
    std::vector<float> & out, int & rows, int & taps,
    std::vector<float> & mask, std::string & err
) {
    out.clear();
    mask.clear();
    rows = 0;
    taps = 0;
    if (!ctx || !caption) { err = "no context or caption"; return false; }
    if (!krea2_train_is_krea2(ctx)) {
        err = "the resident model is not a Krea-2 pipeline";
        return false;
    }
    if (!ctx->text_encoder || !ctx->dit) {
        err = "the Krea-2 text encoder or DiT is not loaded";
        return false;
    }

    // Sized for the fused stream plus the 12-tap capture it is refined from:
    // 512 rows x 30720 taps is ~60 MB, so give the arena room for both plus the
    // refiner's own scratch. `pad_to_max` (when enabled) makes the tap stack the
    // full encoder length, which is the worst case budgeted here. Taps mode
    // needs strictly less than this, so the one budget covers both.
    const size_t arena = (size_t)512 * 30720 * sizeof(float) * 3
                       + 4096 * ggml_tensor_overhead() + (1u << 24);
    struct ggml_init_params ip = { arena, nullptr, false };
    struct ggml_context * g = ggml_init(ip);
    if (!g) { err = "out of memory building the text encode scratch context"; return false; }

    // The production conditioning path, unmodified: Qwen chat template -> the
    // Qwen3-VL 12-tap capture -> the 34-row system-prefix drop -> (fused mode
    // only) the DiT's text-fusion refiner.
    //
    // FUSED mode yields [refiner_dim, rows], which is what today's training
    // graph expects as its text input (the refiner_dim -> model_dim txtmlp
    // projection happens INSIDE that graph). TAPS mode stops one step earlier
    // and yields [taps * tap_dim, rows]; fusion then belongs to the training
    // graph, run with the TRAINED checkpoint's own txtfusion weights rather
    // than the resident checkpoint's.
    //
    // `mask` is MATERIALISED rather than passed as nullptr. encode_prompt_krea2's
    // contract (see its comment) is that when the post-drop key-padding mask
    // contains any zero the caller must hand it to fuse_text/set_text_mask or the
    // PAD tokens become live keys -- and krea2_encode_and_fuse_text does exactly
    // that with whatever vector it is given, so passing one keeps this identical
    // to the inference path in BOTH layouts instead of only the compacted one.
    struct ggml_tensor * stream = want_taps
        ? krea2_encode_text_taps(ctx, g, caption, nullptr, &mask)
        : krea2_encode_and_fuse_text(ctx, g, caption, nullptr, &mask);
    if (!stream) {
        ggml_free(g);
        err = want_taps ? "Krea-2 text encode failed" : "Krea-2 text encode/fuse failed";
        return false;
    }

    // ...and then REFUSE the padded layout anyway, because a correctly masked
    // FUSE is not enough. LLAMA_KREA2_PAD=1 selects the reference's
    // [prefix | prompt | PAD... | suffix] template, so the PAD rows sit in the
    // MIDDLE of the stream. The trainer's per-item text mask is a strict SUFFIX
    // mask -- `h_mask[r] = (r < src_rows)` in src/llama-diffusion-train.cpp
    // -- so it cannot express an interior PAD run, and those rows would be live
    // keys in all 28 blocks even though the fuse masked them. Caching a stream
    // the trainer cannot mask correctly is worse than refusing to cache it.
    // TAPS MODE DOES NOT CHANGE THIS: the mask the trainer would have to apply
    // is the same suffix mask, whether the refiner runs before the cache or
    // inside the training graph.
    bool has_pad = false;
    for (float m : mask) { if (m < 0.5f) { has_pad = true; break; } }
    if (has_pad) {
        // Leave the DiT as we found it: a fuse (fused mode) installed the mask.
        // Taps mode never installs one, so this is a no-op there.
        llama_dit_krea2_set_text_mask(ctx->dit, nullptr, 0);
        ggml_free(g);
        out.clear();
        mask.clear();
        err = "LLAMA_KREA2_PAD is set, which selects the padded "
              "[prefix | prompt | PAD... | suffix] prompt layout; training caches cannot use it "
              "because the trainer's text mask is a suffix mask and cannot mask the interior PAD "
              "rows. Unset LLAMA_KREA2_PAD and preprocess again.";
        return false;
    }

    const int64_t dim = stream->ne[0];
    const int64_t nr  = stream->ne[1];
    if (dim <= 0 || nr <= 0) {
        ggml_free(g);
        mask.clear();
        err = want_taps ? "the Krea-2 text encode returned an empty stream"
                        : "Krea-2 text fuse returned an empty stream";
        return false;
    }
    if ((int64_t) mask.size() != nr) {
        ggml_free(g);
        mask.clear();
        err = "the Krea-2 text encode returned " + std::to_string((long long) nr)
            + " rows but a " + std::to_string(mask.size()) + "-entry mask";
        return false;
    }
    if (want_taps) {
        // The tap COUNT is a property of the ENCODER (12 captured layers), not
        // of the checkpoint; the DiT's refiner_taps is used only because it is
        // the one place the number is already parsed, and a disagreement with
        // the captured width is a hard error rather than a silent reshape.
        const struct llama_dit_params dp = llama_dit_get_params(ctx->dit);
        const int n_taps = dp.refiner_taps > 0 ? dp.refiner_taps : KREA2_ENCODER_TAPS;
        if (n_taps <= 0 || dim % n_taps != 0) {
            ggml_free(g);
            mask.clear();
            err = "the Krea-2 tap stack is " + std::to_string((long long) dim)
                + " wide, which is not a multiple of the " + std::to_string(n_taps)
                + " captured layers";
            return false;
        }
        taps = n_taps;
    }
    out.assign((const float *)stream->data, (const float *)stream->data + (size_t)(dim * nr));
    rows = (int)nr;
    ggml_free(g);
    return true;
}

bool krea2_train_encode_caption(
    struct llama_diffusion_ctx * ctx,
    const char * caption,
    std::vector<float> & out, int & rows, std::string & err
) {
    int taps = 0;
    std::vector<float> mask;
    return krea2_train_encode_caption_impl(ctx, caption, /*want_taps =*/ false,
                                           out, rows, taps, mask, err);
}

bool krea2_train_encode_caption_taps(
    struct llama_diffusion_ctx * ctx,
    const char * caption,
    std::vector<float> & out, int & rows, int & taps,
    std::vector<float> & mask, std::string & err
) {
    return krea2_train_encode_caption_impl(ctx, caption, /*want_taps =*/ true,
                                           out, rows, taps, mask, err);
}

bool krea2_train_encoder_path(struct llama_diffusion_ctx * ctx, std::string & out) {
    out.clear();
    if (!ctx || ctx->krea2_encoder_path.empty()) return false;
    out = ctx->krea2_encoder_path;
    return true;
}

// Fit + VAE-encode the stored references for THIS target geometry and install
// them on the DiT, once per generation. Returns false only on a hard failure
// (the caller then abandons the render rather than silently dropping the
// references, which would produce a plausible image that ignores them).
static bool krea2_install_references(
    struct llama_diffusion_ctx * ctx, int lat_w, int lat_h
) {
    if (!ctx || !ctx->dit) return false;
    if (ctx->krea2_ref_rgb.empty()) {
        llama_dit_krea2_set_references(ctx->dit, nullptr, nullptr, 0);
        ctx->krea2_ref_installed_lat_w = 0;
        ctx->krea2_ref_installed_lat_h = 0;
        return true;
    }
    if (ctx->krea2_ref_installed_lat_w == lat_w && ctx->krea2_ref_installed_lat_h == lat_h) {
        return true;   // already encoded for this target: the node caches the same way
    }
    if (!ctx->vae) {
        fprintf(stderr, "%s: Krea-2 reference conditioning needs the VAE\n", __func__);
        return false;
    }

    const int n = (int)ctx->krea2_ref_rgb.size();
    std::vector<std::vector<float>> lats((size_t)n);
    std::vector<const float *> ptrs((size_t)n);
    std::vector<llama_krea2_ref_grid> grids((size_t)n);

    for (int i = 0; i < n; i++) {
        std::vector<unsigned char> fitted;
        int nw = 0, nh = 0;
        if (!krea2_fit_reference_rgb(ctx->krea2_ref_rgb[(size_t)i].data(),
                                     ctx->krea2_ref_w[(size_t)i], ctx->krea2_ref_h[(size_t)i],
                                     lat_w * VAE_DOWNSCALE_FACTOR, lat_h * VAE_DOWNSCALE_FACTOR,
                                     fitted, nw, nh)) {
            fprintf(stderr, "%s: fit geometry failed for reference %d\n", __func__, i);
            return false;
        }

        struct llama_image im = {};
        im.width = nw; im.height = nh; im.channels = 3;
        im.data = fitted.data();

        const size_t arena = (size_t)nw * nh * 48 * sizeof(float)
                           + 256 * ggml_tensor_overhead() + (1u << 24);
        struct ggml_init_params ip = { arena, nullptr, false };
        struct ggml_context * g = ggml_init(ip);
        if (!g) { fprintf(stderr, "%s: out of memory encoding reference %d\n", __func__, i); return false; }

        // Same call the target latent takes: VAE encode + the per-channel
        // (x - mean) / std scaling that IS krea-2's `process_latent_in`.
        struct ggml_tensor * z = llama_diffusion_encode_image(ctx, g, &im);
        if (!z) {
            fprintf(stderr, "%s: VAE encode failed for reference %d\n", __func__, i);
            ggml_free(g);
            return false;
        }
        const int64_t W = z->ne[0], H = z->ne[1], C = z->ne[2];
        if (W % 2 || H % 2) {
            fprintf(stderr, "%s: reference %d encoded to an odd %lldx%lld latent\n",
                    __func__, i, (long long)W, (long long)H);
            ggml_free(g);
            return false;
        }
        lats[(size_t)i].assign((const float *)z->data, (const float *)z->data + (size_t)(W * H * C));
        ggml_free(g);

        ptrs[(size_t)i]  = lats[(size_t)i].data();
        grids[(size_t)i].gh = (int)(H / 2);
        grids[(size_t)i].gw = (int)(W / 2);
        fprintf(stderr, "%s: reference %d: %dx%d px -> %dx%d fitted -> %dx%d token grid "
                        "(target %dx%d tokens)\n", __func__, i,
                ctx->krea2_ref_w[(size_t)i], ctx->krea2_ref_h[(size_t)i], nw, nh,
                grids[(size_t)i].gh, grids[(size_t)i].gw, lat_h / 2, lat_w / 2);
    }

    if (llama_dit_krea2_set_references(ctx->dit, ptrs.data(), grids.data(), n) != 0) {
        return false;
    }
    ctx->krea2_ref_installed_lat_w = lat_w;
    ctx->krea2_ref_installed_lat_h = lat_h;
    return true;
}

int llama_diffusion_set_reference_images(
        struct llama_diffusion_ctx * ctx,
        const struct llama_image * images, int n_images) {
    if (!ctx) return -1;
    ctx->qwen21_images.clear(); ctx->qwen21_pixels.clear();
    if (ctx->params.type == LLAMA_DIFFUSION_QWEN_IMAGE_21) {
        ctx->embed_cache.valid = false;
        if (ctx->dit) llama_dit_qwen21_set_references(ctx->dit, nullptr, 0, nullptr, 0);
        if (n_images == 0) return 0;
        if (!images || n_images < 0 || n_images > 10 || !ctx->mmproj || !ctx->vae) return -1;
        for (int i=0;i<n_images;++i) {
            const auto & im=images[i];
            if (!im.data || im.width<=0 || im.height<=0 || im.channels<1 || im.channels>4) {
                ctx->qwen21_images.clear(); ctx->qwen21_pixels.clear(); return -1;
            }
            const double scale=sqrt(1024.0*1024.0/((double)im.width*im.height));
            const int w=std::max(32,(int)std::round(im.width*scale/32)*32);
            const int h=std::max(32,(int)std::round(im.height*scale/32)*32);
            if (w>4096 || h>4096) {ctx->qwen21_images.clear(); ctx->qwen21_pixels.clear(); return -1;}
            std::vector<unsigned char> rgba((size_t)w*h*4);
            for(int y=0;y<h;++y) for(int x=0;x<w;++x) {
                const float sx=std::clamp((x+.5f)*im.width/w-.5f,0.0f,(float)im.width-1);
                const float sy=std::clamp((y+.5f)*im.height/h-.5f,0.0f,(float)im.height-1);
                int x0=(int)sx,y0=(int)sy,x1=std::min(x0+1,im.width-1),y1=std::min(y0+1,im.height-1);
                float fx=sx-x0,fy=sy-y0;
                for(int c=0;c<4;++c) {
                    auto pixel=[&](int xx,int yy) -> float {
                        int channel=c;
                        if(c==3) { if(im.channels==1||im.channels==3)return 255; channel=im.channels-1; }
                        else if(im.channels<=2)channel=0;
                        return im.data[((size_t)yy*im.width+xx)*im.channels+channel];
                    };
                    rgba[((size_t)y*w+x)*4+c]=(unsigned char)std::lround(
                        (pixel(x0,y0)*(1-fx)+pixel(x1,y0)*fx)*(1-fy)+(pixel(x0,y1)*(1-fx)+pixel(x1,y1)*fx)*fy);
                }
            }
            ctx->qwen21_pixels.push_back(std::move(rgba));
            ctx->qwen21_images.push_back({w,h,4,LLAMA_PIXEL_FORMAT_RGBA,ctx->qwen21_pixels.back().data()});
        }
        return 0;
    }
    ctx->klein_ref_planes.clear();
    ctx->klein_ref_grids.clear();
    ctx->klein_ref_ntok = 0;
    ctx->krea2_ref_rgb.clear();
    ctx->krea2_ref_w.clear();
    ctx->krea2_ref_h.clear();
    ctx->krea2_ref_installed_lat_w = 0;
    ctx->krea2_ref_installed_lat_h = 0;
    if (ctx->dit && (ctx->params.type == LLAMA_DIFFUSION_KREA2_TURBO ||
                     ctx->params.type == LLAMA_DIFFUSION_KREA2_BASE)) {
        llama_dit_krea2_set_references(ctx->dit, nullptr, nullptr, 0);
    }
    if (n_images <= 0) return 0;

    // Krea-2 (Turbo and Base): the references ride the DiT stream as clean
    // in-context tokens. The FIT geometry depends on the target size, which is
    // a generate() parameter, so only the pixels are kept here; the encode
    // happens in krea2_install_references() once per generation.
    if (ctx->params.type == LLAMA_DIFFUSION_KREA2_TURBO ||
        ctx->params.type == LLAMA_DIFFUSION_KREA2_BASE) {
        if (!ctx->dit) {
            fprintf(stderr, "%s: Krea-2 reference conditioning needs the DiT loaded\n", __func__);
            return -1;
        }
        if (n_images > LLAMA_KREA2_MAX_REFS) {
            fprintf(stderr, "%s: %d reference images exceeds the Krea-2 cap of %d\n",
                    __func__, n_images, LLAMA_KREA2_MAX_REFS);
            return -1;
        }
        for (int i = 0; i < n_images; i++) {
            const struct llama_image * im = &images[i];
            if (!im->data || im->width < 16 || im->height < 16) {
                fprintf(stderr, "%s: reference %d is empty or under 16px\n", __func__, i);
                ctx->krea2_ref_rgb.clear(); ctx->krea2_ref_w.clear(); ctx->krea2_ref_h.clear();
                return -1;
            }
            std::vector<unsigned char> rgb;
            if (!krea2_image_to_rgb(im, rgb)) {
                ctx->krea2_ref_rgb.clear(); ctx->krea2_ref_w.clear(); ctx->krea2_ref_h.clear();
                return -1;
            }
            ctx->krea2_ref_rgb.push_back(std::move(rgb));
            ctx->krea2_ref_w.push_back(im->width);
            ctx->krea2_ref_h.push_back(im->height);
        }
        fprintf(stderr, "%s: %d Krea-2 in-context reference image(s) stored "
                        "(fit + VAE encode happens at generate time)\n", __func__, n_images);
        return 0;
    }

    if (ctx->params.type != LLAMA_DIFFUSION_FLUX2_KLEIN) {
        fprintf(stderr, "%s: reference images are only supported for FLUX.2 Klein and Krea-2 "
                        "(this context is '%s'); refusing rather than silently ignoring them\n",
                __func__, llama_diffusion_type_name(ctx->params.type));
        return -1;
    }
    if (!ctx->vae || !llama_vae_has_batch_norm(ctx->vae)) {
        fprintf(stderr, "%s: Klein reference conditioning needs the FLUX2 VAE with "
                        "batch-norm statistics loaded\n", __func__);
        return -1;
    }
    const float * bn_mean = llama_vae_get_bn_mean(ctx->vae);
    const float * bn_var  = llama_vae_get_bn_var(ctx->vae);
    const float bn_eps = 1e-4f;  // AutoencoderKLFlux2 batch_norm_eps

    for (int i = 0; i < n_images; i++) {
        const struct llama_image * im = &images[i];
        if (!im->data || im->width < 16 || im->height < 16) {
            fprintf(stderr, "%s: reference %d is empty or under 16px\n", __func__, i);
            ctx->klein_ref_planes.clear(); ctx->klein_ref_grids.clear(); ctx->klein_ref_ntok = 0;
            return -1;
        }
        // Reference pipeline: cap area at 1024^2, then floor to multiples of 16.
        int tw = im->width, th = im->height;
        if ((int64_t)tw * th > 1024 * 1024) {
            double scale = sqrt((double)(1024.0 * 1024.0) / ((double)tw * th));
            tw = (int)(tw * scale); th = (int)(th * scale);
        }
        tw = (tw / 16) * 16; th = (th / 16) * 16;
        if (tw < 16 || th < 16) { tw = 16; th = 16; }

        // Bilinear resample to the target size (u8 HWC in, u8 HWC out).
        std::vector<unsigned char> rbuf;
        struct llama_image resized = *im;
        if (tw != im->width || th != im->height) {
            rbuf.resize((size_t)tw * th * im->channels);
            for (int y = 0; y < th; y++) {
                const float sy = (y + 0.5f) * im->height / th - 0.5f;
                const int y0 = sy < 0 ? 0 : (int)sy;
                const int y1 = y0 + 1 < im->height ? y0 + 1 : im->height - 1;
                const float fy = sy - y0;
                for (int x = 0; x < tw; x++) {
                    const float sx = (x + 0.5f) * im->width / tw - 0.5f;
                    const int x0 = sx < 0 ? 0 : (int)sx;
                    const int x1 = x0 + 1 < im->width ? x0 + 1 : im->width - 1;
                    const float fx = sx - x0;
                    for (int c = 0; c < im->channels; c++) {
                        const float a = im->data[(y0 * im->width + x0) * im->channels + c];
                        const float b = im->data[(y0 * im->width + x1) * im->channels + c];
                        const float d = im->data[(y1 * im->width + x0) * im->channels + c];
                        const float e = im->data[(y1 * im->width + x1) * im->channels + c];
                        rbuf[((size_t)y * tw + x) * im->channels + c] =
                            (unsigned char)((a * (1-fx) + b * fx) * (1-fy) + (d * (1-fx) + e * fx) * fy + 0.5f);
                    }
                }
            }
            resized.width = tw; resized.height = th; resized.data = rbuf.data();
        }
        const struct llama_image * use = &resized;

        // ggml [W, H, 3] in [-1, 1] from the 8-bit HWC image.
        const size_t arena = (size_t)use->width * use->height * 40 * sizeof(float)
                           + 64 * ggml_tensor_overhead() + (1u << 22);
        struct ggml_init_params ip = { arena, nullptr, false };
        struct ggml_context * g = ggml_init(ip);
        struct ggml_tensor * timg = ggml_new_tensor_4d(g, GGML_TYPE_F32, use->width, use->height, 3, 1);
        float * td = (float *)timg->data;
        const unsigned char * px = use->data;
        const int64_t plane = (int64_t)use->width * use->height;
        for (int64_t yx = 0; yx < plane; yx++)
            for (int c = 0; c < 3; c++)
                td[c * plane + yx] = (float)px[yx * use->channels + c] / 127.5f - 1.0f;

        // Encode. llama_vae_encode's FLUX2 path returns the distribution
        // MODE (the reference's sample_mode="argmax") -- verified against
        // AutoencoderKLFlux2 at rel_l2 5.2e-4 on the shipped f16 weights.
        struct ggml_tensor * z = llama_vae_encode(ctx->vae, g, timg);
        if (!z) {
            fprintf(stderr, "%s: VAE encode failed for reference %d\n", __func__, i);
            ggml_free(g);
            ctx->klein_ref_planes.clear(); ctx->klein_ref_grids.clear(); ctx->klein_ref_ntok = 0;
            return -1;
        }
        const int64_t W = z->ne[0], H = z->ne[1], C = z->ne[2];   // [W, H, 32]
        const int64_t W2 = W / 2, H2 = H / 2, C2 = C * 4;          // -> [W/2, H/2, 128]
        const int64_t n_tok = W2 * H2;
        const float * zd = (const float *)z->data;

        // Patchify 2x2 + FORWARD batch norm ((x - mean) / std): the exact
        // mirror of the output-side unpack in the Klein txt2img path, and the
        // transform whose absence made the generic img2img path decode noise.
        const size_t base = ctx->klein_ref_planes.size();
        const int64_t old_ntok = ctx->klein_ref_ntok;
        std::vector<float> planes((size_t)C2 * n_tok);
        for (int64_t c2 = 0; c2 < C2; c2++) {
            const int64_t c  = c2 / 4;
            const int64_t py = (c2 % 4) / 2;
            const int64_t px2 = c2 % 2;
            const float inv_std = 1.0f / sqrtf(bn_var[c2] + bn_eps);
            for (int64_t y2 = 0; y2 < H2; y2++) {
                for (int64_t x2 = 0; x2 < W2; x2++) {
                    const float v = zd[(y2 * 2 + py) * W + (x2 * 2 + px2) + c * W * H];
                    planes[c2 * n_tok + y2 * W2 + x2] = (v - bn_mean[c2]) * inv_std;
                }
            }
        }
        ggml_free(g);

        // Planar concat: per channel, all tokens of ref 0, then ref 1, ...
        // matches the per-channel layout denoise_step_flux appends with.
        std::vector<float> merged((size_t)C2 * (old_ntok + n_tok));
        for (int64_t c2 = 0; c2 < C2; c2++) {
            if (old_ntok)
                memcpy(merged.data() + c2 * (old_ntok + n_tok),
                       ctx->klein_ref_planes.data() + c2 * old_ntok, old_ntok * sizeof(float));
            memcpy(merged.data() + c2 * (old_ntok + n_tok) + old_ntok,
                   planes.data() + c2 * n_tok, n_tok * sizeof(float));
        }
        (void)base;
        ctx->klein_ref_planes.swap(merged);
        ctx->klein_ref_ntok = old_ntok + n_tok;
        ctx->klein_ref_grids.push_back({10 + 10 * i, (int)H2, (int)W2});
        fprintf(stderr, "%s: reference %d: %dx%d -> %lldx%lld latent grid, T=%d\n",
                __func__, i, use->width, use->height, (long long)W2, (long long)H2, 10 + 10 * i);
    }
    return 0;
}

//
// Image-to-Image generation
//

struct llama_image * llama_diffusion_img2img(
    struct llama_diffusion_ctx * ctx,
    const struct llama_image * init_image,
    const char * prompt,
    const char * negative_prompt,
    float strength,
    int steps,
    float cfg_scale,
    int64_t seed
) {
    // Validate inputs
    if (!ctx) {
        fprintf(stderr, "%s: context is NULL\n", __func__);
        return nullptr;
    }
    if (ctx->params.type == LLAMA_DIFFUSION_QWEN_IMAGE_21) {
        fprintf(stderr, "%s: Qwen-Image-2.1 requires set_reference_images followed by txt2img; "
                        "noising the reference latent is not native editing\n", __func__);
        return nullptr;
    }
    if (!init_image || !init_image->data) {
        fprintf(stderr, "%s: init_image is NULL or has no data\n", __func__);
        return nullptr;
    }
    if (!prompt) {
        fprintf(stderr, "%s: prompt is NULL\n", __func__);
        return nullptr;
    }

    // Validate strength
    strength = std::max(0.0f, std::min(1.0f, strength));
    if (strength == 0.0f) {
        fprintf(stderr, "%s: strength is 0, no transformation\n", __func__);
        return nullptr;
    }

    // Apply defaults
    if (steps <= 0) steps = ctx->params.default_steps;
    if (cfg_scale <= 0) cfg_scale = ctx->params.default_cfg_scale;

    int width = init_image->width;
    int height = init_image->height;

    // Validate dimensions
    if (!validate_dimensions(width, height)) {
        fprintf(stderr, "%s: invalid image dimensions %dx%d (must be multiples of %d)\n",
            __func__, width, height, VAE_DOWNSCALE_FACTOR);
        return nullptr;
    }

    // Check if ready
    if (!ctx->scheduler) {
        fprintf(stderr, "%s: scheduler not initialized\n", __func__);
        return nullptr;
    }

    // Check pipeline type
    bool is_sdxl = (ctx->params.type == LLAMA_DIFFUSION_SDXL);
    bool is_kolors = (ctx->params.type == LLAMA_DIFFUSION_KOLORS);
    bool is_flux = (ctx->params.type == LLAMA_DIFFUSION_FLUX ||
                    ctx->params.type == LLAMA_DIFFUSION_CHROMA);
    bool is_z_image = (ctx->params.type == LLAMA_DIFFUSION_Z_IMAGE);
    bool is_qwen_image = (ctx->params.type == LLAMA_DIFFUSION_QWEN_IMAGE ||
                          ctx->params.type == LLAMA_DIFFUSION_QWEN_IMAGE_EDIT);
    bool is_sd3 = (ctx->params.type == LLAMA_DIFFUSION_SD3_MEDIUM ||
                   ctx->params.type == LLAMA_DIFFUSION_SD3_LARGE ||
                   ctx->params.type == LLAMA_DIFFUSION_SD35_MEDIUM ||
                   ctx->params.type == LLAMA_DIFFUSION_SD35_LARGE ||
                   ctx->params.type == LLAMA_DIFFUSION_SD35_LARGE_TURBO);
    bool is_wan = (ctx->params.type == LLAMA_DIFFUSION_WAN ||
                    ctx->params.type == LLAMA_DIFFUSION_WAN_MOE);
    bool is_pixart = (ctx->params.type == LLAMA_DIFFUSION_PIXART_SIGMA);
    bool is_hunyuan_video = (ctx->params.type == LLAMA_DIFFUSION_HUNYUAN_VIDEO);
    bool is_hunyuan_dit = (ctx->params.type == LLAMA_DIFFUSION_HUNYUAN_DIT);
    bool is_ltx_video = (ctx->params.type == LLAMA_DIFFUSION_LTX_VIDEO);
    bool is_lumina2_i2i = (ctx->params.type == LLAMA_DIFFUSION_LUMINA2);
    bool is_mochi_i2i = (ctx->params.type == LLAMA_DIFFUSION_MOCHI);

    // Create GGML context - scale memory for model type
    size_t mem_size = 512 * 1024 * 1024;  // 512 MB default for SD
    if (is_qwen_image) {
        mem_size = (size_t)24 * 1024 * 1024 * 1024;  // 24 GB for Qwen-Image 60 MMDiT blocks
    } else if (is_wan) {
        mem_size = (size_t)2 * 1024 * 1024 * 1024;  // 2 GB for Wan
    } else if (is_flux || is_hunyuan_video) {
        mem_size = (size_t)4 * 1024 * 1024 * 1024;  // 4 GB for FLUX/HunyuanVideo
    } else if (is_z_image) {
        mem_size = (size_t)2 * 1024 * 1024 * 1024;  // 2 GB for Z-Image
    } else if (is_sd3 || is_pixart || is_ltx_video || is_hunyuan_dit || is_lumina2_i2i) {
        mem_size = (size_t)1 * 1024 * 1024 * 1024;  // 1 GB for SD3/PixArt-Sigma/LTX-Video/Hunyuan-DiT/Lumina2
    } else if (is_sdxl || is_kolors) {
        mem_size = (size_t)1 * 1024 * 1024 * 1024;  // 1 GB for SDXL/Kolors
    }

    struct ggml_init_params gparams;
    gparams.mem_size = mem_size;
    gparams.mem_buffer = nullptr;
    gparams.no_alloc = false;

    struct ggml_context * gctx = ggml_init(gparams);
    if (!gctx) {
        fprintf(stderr, "%s: failed to create GGML context (requested %zu MB)\n",
            __func__, mem_size / (1024 * 1024));
        return nullptr;
    }

    struct llama_image * result = nullptr;

    // Apply scheduler shift for Qwen-Image / Wan / Z-Image / SD3 / AuraFlow
    if (ctx->params.type == LLAMA_DIFFUSION_QWEN_IMAGE_21) {
        const int latent_w = width / 16;
        const int latent_h = height / 16;
        const float image_seq_len = (float)(latent_w * latent_h);
        // Qwen/Qwen-Image-2.1 scheduler_config.json:
        // base_shift=.5, max_shift=.9, base_image_seq_len=256,
        // max_image_seq_len=8192, shift_terminal=.02.
        const float mu = 0.5f + (0.9f - 0.5f) * (image_seq_len - 256.0f) / (8192.0f - 256.0f);
        // The config uses time_shift_type="exponential" with
        // use_dynamic_shifting=true: sigma = exp(mu) / (exp(mu) + (1/x - 1)).
        // The static linear shift used previously produced a materially
        // different sigma schedule (e.g. 1000..982..3 instead of
        // 1000..968..20 at 512x512) and left high-frequency noise in every
        // render.
        llama_scheduler_set_flow_shift_mu(ctx->scheduler, mu);
        llama_scheduler_set_flow_exponential_shift(ctx->scheduler, true);
        llama_scheduler_set_flow_shift_terminal(ctx->scheduler, 0.02f);
    } else if (is_qwen_image) {
        llama_scheduler_set_shift(ctx->scheduler, 3.0f);
    } else if (is_z_image) {
        // Z-Image: dynamic shift based on image resolution
        int latent_w = width / VAE_DOWNSCALE_FACTOR;
        int latent_h = height / VAE_DOWNSCALE_FACTOR;
        int patch_size = 2;
        int image_seq_len = (latent_w / patch_size) * (latent_h / patch_size);
        float base_shift = 0.5f, max_shift = 1.15f;
        float m_shift = (max_shift - base_shift) / (float)(4096 - 256);
        float b_shift = base_shift - m_shift * 256;
        float mu = m_shift * image_seq_len + b_shift;
        llama_scheduler_set_shift(ctx->scheduler, expf(mu));
    } else if (is_wan) {
        llama_scheduler_set_shift(ctx->scheduler, 5.0f);
    } else if (is_sd3) {
        llama_scheduler_set_shift(ctx->scheduler, 3.0f);
    } else if (ctx->params.type == LLAMA_DIFFUSION_AURAFLOW) {
        llama_scheduler_set_shift(ctx->scheduler, 1.73f);
    }

    // Set up scheduler timesteps
    llama_scheduler_set_timesteps(ctx->scheduler, steps);

    // Calculate start step and denoise steps based on strength
    // For flow matching (FLUX, Wan, Qwen-Image): map strength directly to sigma value
    // and find the closest step. With shift>1, the sigma schedule is non-linear —
    // linear step mapping would add far more noise than the user expects.
    // For DDPM-based (SD, SDXL): use linear step mapping (sigmas are more linear).
    bool is_flow_matching = (is_flux || is_z_image || is_qwen_image || is_wan);
    int start_step;
    int denoise_steps;

    if (is_flow_matching) {
        // Strength maps directly to sigma: strength=0.3 → sigma≈0.3
        start_step = llama_scheduler_find_step_for_sigma(ctx->scheduler, strength);
        denoise_steps = steps - start_step;
        if (denoise_steps < 1) {
            denoise_steps = 1;
            start_step = steps - 1;
        }
    } else {
        denoise_steps = (int)(steps * strength);
        if (denoise_steps < 1) denoise_steps = 1;
        start_step = steps - denoise_steps;
    }

    // Encode input image to latent
    struct ggml_tensor * init_latent = llama_diffusion_encode_image(ctx, gctx, init_image);
    if (!init_latent && ctx->vae) {
        fprintf(stderr, "%s: failed to encode init image\n", __func__);
        ggml_free(gctx);
        return nullptr;
    }

    // Create latent tensor (either from encoded image or random)
    struct ggml_tensor * latent;
    if (init_latent) {
        latent = init_latent;
    } else {
        // Fallback: create random latent
        latent = llama_diffusion_create_noise(ctx, gctx, width, height, seed);
    }

    if (!latent) {
        ggml_free(gctx);
        return nullptr;
    }

    // For Qwen-Image-Edit: save a clean copy of init_latent as reference
    // before noise is added (edit mode uses clean ref for dual timestep conditioning)
    bool is_edit_mode = (ctx->params.type == LLAMA_DIFFUSION_QWEN_IMAGE_EDIT);
    struct ggml_tensor * ref_latent = nullptr;
    if (is_edit_mode && init_latent) {
        ref_latent = ggml_dup_tensor(gctx, init_latent);
        memcpy(ref_latent->data, init_latent->data, ggml_nbytes(init_latent));
    }

    // Create noise for img2img
    struct ggml_tensor * noise = ggml_new_tensor_3d(gctx, GGML_TYPE_F32,
        latent->ne[0], latent->ne[1], latent->ne[2]);

    if (seed < 0) {
        std::random_device rd;
        seed = rd();
    }
    ctx->rng.seed((uint64_t)seed);
    generate_noise((float *)noise->data, ggml_nelements(noise), ctx->rng);

    // Add noise based on start step
    if (is_flow_matching) {
        // Use exact sigma from schedule for consistent noise level
        int n_sigmas;
        const float * sigmas = llama_scheduler_get_sigmas(ctx->scheduler, &n_sigmas);
        float start_sigma = (start_step < n_sigmas) ? sigmas[start_step] : strength;
        llama_scheduler_add_noise_at_sigma(ctx->scheduler, latent, noise, start_sigma);
    } else {
        // DDPM: use timestep-based noise addition
        int start_timestep = llama_scheduler_get_timestep(ctx->scheduler, start_step);
        llama_scheduler_add_noise(ctx->scheduler, latent, noise, start_timestep);
    }

    // Encode prompts (model-specific text encoding)
    struct ggml_tensor * text_embed = nullptr;
    struct ggml_tensor * uncond_embed = nullptr;
    struct ggml_tensor * pooled_embed = nullptr;

    // SDXL-specific variables
    struct llama_sdxl_text_output sdxl_output = { nullptr, nullptr };
    struct llama_sdxl_text_output sdxl_uncond_output = { nullptr, nullptr };
    struct llama_unet_sdxl_cond cond = {};
    struct llama_unet_sdxl_cond uncond_cond = {};

    if (is_qwen_image && ctx->dit && ctx->vlm_ctx) {
        // Qwen-Image: Use Qwen2.5-VL text encoder
        // If mmproj is loaded, use multimodal encoding (text + image through vision tower)
        if (ctx->mmproj && init_image) {
            text_embed = encode_prompt_qwen_image_multimodal(ctx, gctx, prompt, init_image);
            if (!text_embed) {
                fprintf(stderr, "%s: multimodal encoding failed, falling back to text-only\n", __func__);
                text_embed = encode_prompt_qwen_image(ctx, gctx, prompt);
            }
        } else {
            text_embed = encode_prompt_qwen_image(ctx, gctx, prompt);
        }

        if (!text_embed) {
            fprintf(stderr, "%s: Qwen-Image prompt encoding failed\n", __func__);
            ggml_free(gctx);
            return nullptr;
        }

        // CFG: encode unconditional prompt (always text-only for unconditional)
        if (cfg_scale > 1.0f) {
            uncond_embed = encode_prompt_qwen_image(ctx, gctx, "");
            if (!uncond_embed) {
                fprintf(stderr, "%s: WARNING: failed to encode unconditional prompt, running without CFG\n", __func__);
            }
        }
    } else if (is_wan && ctx->dit && ctx->text_encoder) {
        // Wan: Use T5-XXL text encoder with fixed-length padding (512 tokens)
        static const int64_t WAN_TEXT_PAD_LEN = 512;

        text_embed = llama_diffusion_encode_prompt(ctx, gctx, prompt);
        if (!text_embed) {
            fprintf(stderr, "%s: Wan T5 prompt encoding failed\n", __func__);
            ggml_free(gctx);
            return nullptr;
        }

        int64_t n_embd = text_embed->ne[0];

        // Pad cond to fixed 512 tokens
        if (text_embed->ne[1] < WAN_TEXT_PAD_LEN) {
            struct ggml_tensor * padded = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd, WAN_TEXT_PAD_LEN);
            memset(padded->data, 0, ggml_nbytes(padded));
            memcpy(padded->data, text_embed->data, ggml_nbytes(text_embed));
            text_embed = padded;
        }

        if (cfg_scale > 1.0f) {
            const char * neg = (negative_prompt && negative_prompt[0]) ? negative_prompt : "";
            struct ggml_tensor * raw_uncond = llama_diffusion_encode_prompt(ctx, gctx, neg);
            uncond_embed = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd, WAN_TEXT_PAD_LEN);
            memset(uncond_embed->data, 0, ggml_nbytes(uncond_embed));
            if (raw_uncond) {
                size_t uncond_bytes = ggml_nbytes(raw_uncond);
                size_t max_bytes = ggml_nbytes(uncond_embed);
                memcpy(uncond_embed->data, raw_uncond->data,
                       uncond_bytes < max_bytes ? uncond_bytes : max_bytes);
            }
        } else {
            uncond_embed = nullptr;
        }
        llama_dit_set_num_frames(ctx->dit, 1);
    } else if (is_pixart && ctx->dit && ctx->text_encoder) {
        // PixArt-Sigma: Use T5-XXL text encoder with 300-token padding
        // PixArt was trained with max_length=300; pad with zeros after encoding
        // to match training distribution (prevents quality degradation from
        // variable-length cross-attention context)
        static const int64_t PIXART_TEXT_PAD_LEN = 300;

        text_embed = llama_diffusion_encode_prompt(ctx, gctx, prompt);
        if (!text_embed) {
            fprintf(stderr, "%s: PixArt-Sigma T5 prompt encoding failed\n", __func__);
            ggml_free(gctx);
            return nullptr;
        }

        // Pad cond to 300 tokens
        int64_t n_embd_pixart = text_embed->ne[0];
        if (text_embed->ne[1] < PIXART_TEXT_PAD_LEN) {
            struct ggml_tensor * padded = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd_pixart, PIXART_TEXT_PAD_LEN);
            memset(padded->data, 0, ggml_nbytes(padded));
            memcpy(padded->data, text_embed->data, ggml_nbytes(text_embed));
            if (diffusion_debug) {
                fprintf(stderr, "%s: PixArt text_embed: padded [%lld,%lld] -> [%lld,%lld]\n",
                    __func__, (long long)n_embd_pixart, (long long)text_embed->ne[1],
                    (long long)n_embd_pixart, (long long)PIXART_TEXT_PAD_LEN);
            }
            text_embed = padded;
        }

        if (cfg_scale > 1.0f) {
            const char * neg = (negative_prompt && negative_prompt[0]) ? negative_prompt : "";
            struct ggml_tensor * raw_uncond = llama_diffusion_encode_prompt(ctx, gctx, neg);

            // Pad uncond to 300 tokens
            uncond_embed = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd_pixart, PIXART_TEXT_PAD_LEN);
            memset(uncond_embed->data, 0, ggml_nbytes(uncond_embed));
            if (raw_uncond) {
                size_t uncond_bytes = ggml_nbytes(raw_uncond);
                size_t max_bytes = ggml_nbytes(uncond_embed);
                memcpy(uncond_embed->data, raw_uncond->data,
                       uncond_bytes < max_bytes ? uncond_bytes : max_bytes);
            }
        } else {
            uncond_embed = nullptr;
        }
    } else if ((is_hunyuan_dit || is_ltx_video || is_lumina2_i2i || is_z_image) && ctx->dit && ctx->text_encoder) {
        // Hunyuan-DiT / LTX Video / Lumina 2.0 / Z-Image: variable-length text encoding
        text_embed = llama_diffusion_encode_prompt(ctx, gctx, prompt);
        if (!text_embed) {
            fprintf(stderr, "%s: text prompt encoding failed\n", __func__);
            ggml_free(gctx);
            return nullptr;
        }

        if (cfg_scale > 1.0f) {
            const char * neg = (negative_prompt && negative_prompt[0]) ? negative_prompt : "";
            uncond_embed = llama_diffusion_encode_prompt(ctx, gctx, neg);

            // Pad cond and uncond to the same length
            if (uncond_embed) {
                int64_t max_seq = std::max(text_embed->ne[1], uncond_embed->ne[1]);
                int64_t n_embd = text_embed->ne[0];
                if (text_embed->ne[1] < max_seq) {
                    struct ggml_tensor * padded = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd, max_seq);
                    memset(padded->data, 0, ggml_nbytes(padded));
                    memcpy(padded->data, text_embed->data, ggml_nbytes(text_embed));
                    text_embed = padded;
                }
                if (uncond_embed->ne[1] < max_seq) {
                    struct ggml_tensor * padded = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd, max_seq);
                    memset(padded->data, 0, ggml_nbytes(padded));
                    memcpy(padded->data, uncond_embed->data, ggml_nbytes(uncond_embed));
                    uncond_embed = padded;
                }
            }
        } else {
            uncond_embed = nullptr;
        }

        if (is_ltx_video) {
            llama_dit_set_num_frames(ctx->dit, 1);
        }
    } else if (is_mochi_i2i && ctx->dit && ctx->text_encoder) {
        // Mochi: T5-XXL text encoding with 256-token padding
        static const int64_t MOCHI_TEXT_PAD_LEN = 256;

        text_embed = llama_diffusion_encode_prompt(ctx, gctx, prompt);
        if (!text_embed) {
            fprintf(stderr, "%s: Mochi T5 prompt encoding failed\n", __func__);
            ggml_free(gctx);
            return nullptr;
        }

        int64_t n_embd = text_embed->ne[0];
        if (text_embed->ne[1] < MOCHI_TEXT_PAD_LEN) {
            struct ggml_tensor * padded = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd, MOCHI_TEXT_PAD_LEN);
            memset(padded->data, 0, ggml_nbytes(padded));
            memcpy(padded->data, text_embed->data, ggml_nbytes(text_embed));
            text_embed = padded;
        }

        if (cfg_scale > 1.0f) {
            const char * neg = (negative_prompt && negative_prompt[0]) ? negative_prompt : "";
            struct ggml_tensor * raw_uncond = llama_diffusion_encode_prompt(ctx, gctx, neg);
            uncond_embed = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd, MOCHI_TEXT_PAD_LEN);
            memset(uncond_embed->data, 0, ggml_nbytes(uncond_embed));
            if (raw_uncond) {
                size_t uncond_bytes = ggml_nbytes(raw_uncond);
                size_t max_bytes = ggml_nbytes(uncond_embed);
                memcpy(uncond_embed->data, raw_uncond->data,
                       uncond_bytes < max_bytes ? uncond_bytes : max_bytes);
            }
        } else {
            uncond_embed = nullptr;
        }
        llama_dit_set_num_frames(ctx->dit, 1);
    } else if (is_flux && ctx->dit && ctx->text_encoder) {
        // FLUX: Use T5 text encoder
        text_embed = llama_diffusion_encode_prompt(ctx, gctx, prompt);
        if (!text_embed) {
            fprintf(stderr, "%s: FLUX T5 prompt encoding failed\n", __func__);
            ggml_free(gctx);
            return nullptr;
        }

        // Get pooled embeddings from CLIP if available
        if (ctx->text_encoder_2) {
            struct llama_text_encoder_output clip_output = llama_text_encoder_encode(
                ctx->text_encoder_2, gctx, nullptr, 0);
            pooled_embed = clip_output.pooled_output;
        }

        // FLUX doesn't use negative prompts (guidance via DiT embedding)
        uncond_embed = nullptr;
    } else if (is_kolors && ctx->unet && ctx->vlm_ctx) {
        // Kolors: Use ChatGLM3 text encoder via llama.cpp
        text_embed = encode_prompt_qwen_image(ctx, gctx, prompt);
        if (!text_embed) {
            fprintf(stderr, "%s: Kolors ChatGLM3 prompt encoding failed\n", __func__);
            ggml_free(gctx);
            return nullptr;
        }

        // Extract last token embedding as pooled embedding
        int n_embd = (int)text_embed->ne[0];
        int n_tokens = (int)text_embed->ne[1];
        pooled_embed = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, n_embd);
        memcpy(pooled_embed->data,
            (float *)text_embed->data + (n_tokens - 1) * n_embd,
            n_embd * sizeof(float));

        // Pad text embeddings to 256 tokens
        static const int64_t KOLORS_TEXT_PAD_LEN = 256;
        if (text_embed->ne[1] < KOLORS_TEXT_PAD_LEN) {
            struct ggml_tensor * padded = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd, KOLORS_TEXT_PAD_LEN);
            memset(padded->data, 0, ggml_nbytes(padded));
            memcpy(padded->data, text_embed->data, ggml_nbytes(text_embed));
            text_embed = padded;
        }

        // Create SDXL conditioning with pooled text + size info
        cond.original_height = (float)height;
        cond.original_width = (float)width;
        cond.crop_top = 0.0f;
        cond.crop_left = 0.0f;
        cond.target_height = (float)height;
        cond.target_width = (float)width;
        cond.pooled_embeds = pooled_embed;

        if (cfg_scale > 1.0f) {
            const char * neg = (negative_prompt && negative_prompt[0]) ? negative_prompt : "";
            uncond_embed = encode_prompt_qwen_image(ctx, gctx, neg);
            if (uncond_embed) {
                int uncond_n_tokens = (int)uncond_embed->ne[1];
                struct ggml_tensor * uncond_pooled = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, n_embd);
                memcpy(uncond_pooled->data,
                    (float *)uncond_embed->data + (uncond_n_tokens - 1) * n_embd,
                    n_embd * sizeof(float));

                if (uncond_embed->ne[1] < KOLORS_TEXT_PAD_LEN) {
                    struct ggml_tensor * padded = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd, KOLORS_TEXT_PAD_LEN);
                    memset(padded->data, 0, ggml_nbytes(padded));
                    memcpy(padded->data, uncond_embed->data, ggml_nbytes(uncond_embed));
                    uncond_embed = padded;
                }

                uncond_cond.original_height = (float)height;
                uncond_cond.original_width = (float)width;
                uncond_cond.crop_top = 0.0f;
                uncond_cond.crop_left = 0.0f;
                uncond_cond.target_height = (float)height;
                uncond_cond.target_width = (float)width;
                uncond_cond.pooled_embeds = uncond_pooled;
            }
        } else {
            uncond_embed = nullptr;
        }
    } else if (is_sdxl && ctx->text_encoder && ctx->text_encoder_2) {
        // SDXL: Use dual text encoder
        sdxl_output = llama_diffusion_encode_prompt_sdxl(ctx, gctx, prompt);
        if (!sdxl_output.hidden_states) {
            fprintf(stderr, "%s: SDXL prompt encoding failed\n", __func__);
            ggml_free(gctx);
            return nullptr;
        }
        text_embed = sdxl_output.hidden_states;

        const char * neg = (negative_prompt && negative_prompt[0]) ? negative_prompt : "";
        sdxl_uncond_output = llama_diffusion_encode_prompt_sdxl(ctx, gctx, neg);
        if (!sdxl_uncond_output.hidden_states) {
            fprintf(stderr, "%s: SDXL negative prompt encoding failed\n", __func__);
            ggml_free(gctx);
            return nullptr;
        }
        uncond_embed = sdxl_uncond_output.hidden_states;

        // SDXL conditioning with image size info
        cond.original_height = (float)height;
        cond.original_width = (float)width;
        cond.crop_top = 0.0f;
        cond.crop_left = 0.0f;
        cond.target_height = (float)height;
        cond.target_width = (float)width;
        cond.pooled_embeds = sdxl_output.pooled_output;

        uncond_cond.original_height = (float)height;
        uncond_cond.original_width = (float)width;
        uncond_cond.crop_top = 0.0f;
        uncond_cond.crop_left = 0.0f;
        uncond_cond.target_height = (float)height;
        uncond_cond.target_width = (float)width;
        uncond_cond.pooled_embeds = sdxl_uncond_output.pooled_output;
    } else {
        // Standard SD1.5/2.x encoding
        text_embed = llama_diffusion_encode_prompt(ctx, gctx, prompt);
        if (!text_embed && ctx->text_encoder) {
            int hidden_size = llama_text_encoder_get_hidden_size(ctx->text_encoder);
            int max_seq = llama_text_encoder_get_max_position(ctx->text_encoder);
            text_embed = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden_size, max_seq);
            memset(text_embed->data, 0, ggml_nbytes(text_embed));
        }

        const char * neg = (negative_prompt && negative_prompt[0]) ? negative_prompt : "";
        uncond_embed = llama_diffusion_encode_prompt(ctx, gctx, neg);
        if (!uncond_embed && ctx->text_encoder) {
            int hidden_size = llama_text_encoder_get_hidden_size(ctx->text_encoder);
            int max_seq = llama_text_encoder_get_max_position(ctx->text_encoder);
            uncond_embed = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden_size, max_seq);
            memset(uncond_embed->data, 0, ggml_nbytes(uncond_embed));
        }
    }

    // Reset cancel flag
    ctx->cancel_requested.store(false);

    // Denoising loop (starting from start_step)
    for (int i = start_step; i < steps; i++) {
        if (!report_progress(ctx, i - start_step, denoise_steps)) {
            fprintf(stderr, "%s: generation cancelled at step %d/%d\n", __func__, i - start_step, denoise_steps);
            ggml_free(gctx);
            return nullptr;
        }
        report_preview(ctx, i - start_step, denoise_steps, latent);

        struct ggml_tensor * prev_latent = nullptr;

        // MultiDiffusion: tiled denoising for large images with U-Net models
        if (ctx->memory_params.denoise_tile_size > 0 && ctx->unet &&
            ((int)latent->ne[0] * VAE_DOWNSCALE_FACTOR > ctx->memory_params.denoise_tile_size ||
             (int)latent->ne[1] * VAE_DOWNSCALE_FACTOR > ctx->memory_params.denoise_tile_size)) {
            int timestep = llama_scheduler_get_timestep(ctx->scheduler, i);
            bool ok = denoise_step_tiled(ctx, gctx, latent,
                text_embed, uncond_embed,
                (is_sdxl || is_kolors) ? &cond : nullptr,
                (is_sdxl || is_kolors) ? &uncond_cond : nullptr,
                timestep, cfg_scale, i,
                ctx->memory_params.denoise_tile_size,
                ctx->memory_params.denoise_tile_overlap);
            if (ok) {
                continue;
            }
        }

        if (is_edit_mode && ref_latent && ctx->dit) {
            // Qwen-Image-Edit: flow matching with MMDiT + reference conditioning
            int sched_timestep = llama_scheduler_get_timestep(ctx->scheduler, i);
            int n_sigmas = 0;
            const float * sigmas = llama_scheduler_get_sigmas(ctx->scheduler, &n_sigmas);
            float sigma = (sigmas && i < n_sigmas) ? sigmas[i]
                                                   : (float)sched_timestep / 1000.0f;

            prev_latent = denoise_step_qwen_image_edit(
                ctx, gctx, latent, ref_latent, text_embed, uncond_embed,
                sigma, sched_timestep, cfg_scale);
        } else if ((is_qwen_image || is_wan || is_lumina2_i2i || is_z_image || is_ltx_video || is_mochi_i2i) && ctx->dit) {
            // Qwen-Image / Wan / Lumina 2.0 / Z-Image / LTX Video / Mochi: flow matching with DiT
            int sched_timestep = llama_scheduler_get_timestep(ctx->scheduler, i);
            float sigma = (float)sched_timestep / 1000.0f;

            // Wan 2.2 MoE: select expert based on timestep
            struct llama_dit_ctx * saved_dit = ctx->dit;
            if (ctx->dit_2 && ctx->params.type == LLAMA_DIFFUSION_WAN_MOE) {
                ctx->dit = (sched_timestep >= ctx->moe_boundary_timestep) ? ctx->dit : ctx->dit_2;
                if (diffusion_debug) {
                    fprintf(stderr, "  MoE: using expert %d (boundary=%d)\n",
                        ctx->dit == saved_dit ? 1 : 2, ctx->moe_boundary_timestep);
                }
            }

            prev_latent = denoise_step_qwen_image(
                ctx, gctx, latent, text_embed, uncond_embed, sigma, sched_timestep, cfg_scale, i);

            ctx->dit = saved_dit;
        } else if (is_sd3 && ctx->dit) {
            // SD3/SD3.5: flow matching with DiT + CFG + pooled embeddings
            int sched_timestep = llama_scheduler_get_timestep(ctx->scheduler, i);
            float sigma = (float)sched_timestep / 1000.0f;
            prev_latent = denoise_step_qwen_image(
                ctx, gctx, latent, text_embed, uncond_embed, sigma, sched_timestep, cfg_scale, i, pooled_embed);
        } else if ((is_pixart || is_hunyuan_dit) && ctx->dit) {
            // PixArt-Sigma / Hunyuan-DiT: epsilon/v-prediction with DiT
            int timestep = llama_scheduler_get_timestep(ctx->scheduler, i);
            prev_latent = denoise_step_pixart(
                ctx, gctx, latent, text_embed, uncond_embed, timestep, cfg_scale, i);
        } else if ((is_flux || is_hunyuan_video) && ctx->dit) {
            // FLUX / HunyuanVideo / Z-Image: flow matching with DiT
            int sched_timestep = llama_scheduler_get_timestep(ctx->scheduler, i);
            float t = (float)sched_timestep / 1000.0f;
            // Z-Image timestep flip is handled in llama_dit_forward()

            prev_latent = denoise_step_flux(
                ctx, gctx, latent, text_embed, pooled_embed, t, sched_timestep, cfg_scale, i);
        } else if ((is_sdxl || is_kolors) && ctx->unet) {
            // SDXL / Kolors: U-Net with size/pooled conditioning
            int timestep = llama_scheduler_get_timestep(ctx->scheduler, i);
            prev_latent = denoise_step_sdxl(
                ctx, gctx, latent, text_embed, uncond_embed,
                &cond, &uncond_cond, timestep, cfg_scale);
        } else {
            // Standard SD1.5/2.x: U-Net denoising
            int timestep = llama_scheduler_get_timestep(ctx->scheduler, i);
            prev_latent = denoise_step_sd(
                ctx, gctx, latent, text_embed, uncond_embed, timestep, cfg_scale, i);
        }

        if (prev_latent) {
            memcpy(latent->data, prev_latent->data, ggml_nbytes(latent));
        }
    }

    report_progress(ctx, denoise_steps, denoise_steps);

    // Decode latent to image
    result = llama_diffusion_decode_latent(ctx, gctx, latent);

    ggml_free(gctx);
    return result;
}

//
// Inpainting
//

struct llama_image * llama_diffusion_inpaint(
    struct llama_diffusion_ctx * ctx,
    const struct llama_image * image,
    const struct llama_image * mask,
    const char * prompt,
    const char * negative_prompt,
    int steps,
    float cfg_scale,
    int64_t seed
) {
    // Validate inputs
    if (!ctx) {
        fprintf(stderr, "%s: context is NULL\n", __func__);
        return nullptr;
    }
    if (!image || !image->data) {
        fprintf(stderr, "%s: image is NULL or has no data\n", __func__);
        return nullptr;
    }
    if (!mask || !mask->data) {
        fprintf(stderr, "%s: mask is NULL or has no data\n", __func__);
        return nullptr;
    }
    if (!prompt) {
        fprintf(stderr, "%s: prompt is NULL\n", __func__);
        return nullptr;
    }

    // Validate mask dimensions match image
    if (mask->width != image->width || mask->height != image->height) {
        fprintf(stderr, "%s: mask dimensions (%dx%d) don't match image (%dx%d)\n",
            __func__, mask->width, mask->height, image->width, image->height);
        return nullptr;
    }

    int width = image->width;
    int height = image->height;

    // Validate dimensions
    if (!validate_dimensions(width, height)) {
        fprintf(stderr, "%s: invalid image dimensions %dx%d (must be multiples of %d)\n",
            __func__, width, height, VAE_DOWNSCALE_FACTOR);
        return nullptr;
    }

    // Apply defaults
    if (steps <= 0) steps = ctx->params.default_steps;
    if (cfg_scale <= 0) cfg_scale = ctx->params.default_cfg_scale;

    // Check if ready
    if (!ctx->scheduler) {
        fprintf(stderr, "%s: scheduler not initialized\n", __func__);
        return nullptr;
    }

    // Detect model type
    bool is_sdxl = (ctx->params.type == LLAMA_DIFFUSION_SDXL);
    bool is_kolors = (ctx->params.type == LLAMA_DIFFUSION_KOLORS);
    bool is_flux = (ctx->params.type == LLAMA_DIFFUSION_FLUX ||
                    ctx->params.type == LLAMA_DIFFUSION_CHROMA);
    bool is_z_image = (ctx->params.type == LLAMA_DIFFUSION_Z_IMAGE);
    bool is_qwen_image = (ctx->params.type == LLAMA_DIFFUSION_QWEN_IMAGE ||
                          ctx->params.type == LLAMA_DIFFUSION_QWEN_IMAGE_EDIT);
    bool is_wan = (ctx->params.type == LLAMA_DIFFUSION_WAN ||
                    ctx->params.type == LLAMA_DIFFUSION_WAN_MOE);
    bool is_sd3 = (ctx->params.type == LLAMA_DIFFUSION_SD3_MEDIUM ||
                   ctx->params.type == LLAMA_DIFFUSION_SD3_LARGE ||
                   ctx->params.type == LLAMA_DIFFUSION_SD35_MEDIUM ||
                   ctx->params.type == LLAMA_DIFFUSION_SD35_LARGE ||
                   ctx->params.type == LLAMA_DIFFUSION_SD35_LARGE_TURBO);
    bool is_edit_mode = (ctx->params.type == LLAMA_DIFFUSION_QWEN_IMAGE_EDIT);
    (void)is_kolors; // Kolors inpainting not yet implemented

    // Create GGML context - scale memory for model type
    size_t mem_size = 512 * 1024 * 1024;  // 512 MB default for SD
    if (is_qwen_image) {
        mem_size = (size_t)24 * 1024 * 1024 * 1024;  // 24 GB for Qwen-Image
    } else if (is_wan) {
        mem_size = (size_t)2 * 1024 * 1024 * 1024;  // 2 GB for Wan
    } else if (is_flux) {
        mem_size = (size_t)4 * 1024 * 1024 * 1024;  // 4 GB for FLUX
    } else if (is_z_image) {
        mem_size = (size_t)2 * 1024 * 1024 * 1024;  // 2 GB for Z-Image
    } else if (is_sd3) {
        mem_size = (size_t)1 * 1024 * 1024 * 1024;  // 1 GB for SD3
    } else if (is_sdxl || is_kolors) {
        mem_size = (size_t)1 * 1024 * 1024 * 1024;  // 1 GB for SDXL/Kolors
    }

    struct ggml_init_params gparams;
    gparams.mem_size = mem_size;
    gparams.mem_buffer = nullptr;
    gparams.no_alloc = false;

    struct ggml_context * gctx = ggml_init(gparams);
    if (!gctx) {
        fprintf(stderr, "%s: failed to create GGML context (%zu MB)\n",
            __func__, mem_size / (1024 * 1024));
        return nullptr;
    }

    struct llama_image * result = nullptr;

    // Apply scheduler shift for Qwen-Image / Wan / Z-Image / SD3 / AuraFlow
    if (is_qwen_image) {
        llama_scheduler_set_shift(ctx->scheduler, 3.0f);
    } else if (is_z_image) {
        // Z-Image: dynamic shift based on image resolution
        int latent_w = width / VAE_DOWNSCALE_FACTOR;
        int latent_h = height / VAE_DOWNSCALE_FACTOR;
        int patch_size = 2;
        int image_seq_len = (latent_w / patch_size) * (latent_h / patch_size);
        float base_shift = 0.5f, max_shift = 1.15f;
        float m_shift = (max_shift - base_shift) / (float)(4096 - 256);
        float b_shift = base_shift - m_shift * 256;
        float mu = m_shift * image_seq_len + b_shift;
        llama_scheduler_set_shift(ctx->scheduler, expf(mu));
    } else if (is_wan) {
        llama_scheduler_set_shift(ctx->scheduler, 5.0f);
    } else if (is_sd3) {
        llama_scheduler_set_shift(ctx->scheduler, 3.0f);
    } else if (ctx->params.type == LLAMA_DIFFUSION_AURAFLOW) {
        llama_scheduler_set_shift(ctx->scheduler, 1.73f);
    }

    // Set up scheduler timesteps
    llama_scheduler_set_timesteps(ctx->scheduler, steps);

    // Encode input image to latent
    struct ggml_tensor * init_latent = llama_diffusion_encode_image(ctx, gctx, image);

    // Create latent tensor
    struct ggml_tensor * latent;
    if (init_latent) {
        latent = ggml_dup_tensor(gctx, init_latent);
        memcpy(latent->data, init_latent->data, ggml_nbytes(init_latent));
    } else {
        // Fallback: create random latent
        latent = llama_diffusion_create_noise(ctx, gctx, width, height, seed);
    }

    if (!latent) {
        ggml_free(gctx);
        return nullptr;
    }

    // For Qwen-Image-Edit: save a clean copy of init_latent as reference
    struct ggml_tensor * ref_latent = nullptr;
    if ((is_edit_mode || is_qwen_image) && init_latent) {
        ref_latent = ggml_dup_tensor(gctx, init_latent);
        memcpy(ref_latent->data, init_latent->data, ggml_nbytes(init_latent));
    }

    // Prepare mask in latent space
    int vae_ds = get_vae_downscale_factor(ctx->params.type);
    int n_lat_ch = get_latent_channels(ctx->params.type);
    int latent_width = width / vae_ds;
    int latent_height = height / vae_ds;

    struct ggml_tensor * latent_mask = ggml_new_tensor_3d(gctx, GGML_TYPE_F32,
        latent_width, latent_height, n_lat_ch);

    // Downsample mask to latent size (simple average pooling)
    float * mask_data = (float *)latent_mask->data;
    for (int c = 0; c < n_lat_ch; c++) {
        for (int y = 0; y < latent_height; y++) {
            for (int x = 0; x < latent_width; x++) {
                // Average mask values in the corresponding image region
                float sum = 0.0f;
                int count = 0;
                for (int dy = 0; dy < vae_ds; dy++) {
                    for (int dx = 0; dx < vae_ds; dx++) {
                        int img_x = x * vae_ds + dx;
                        int img_y = y * vae_ds + dy;
                        if (img_x < mask->width && img_y < mask->height) {
                            // Get mask pixel (assume grayscale or use first channel)
                            int idx = (img_y * mask->width + img_x) * mask->channels;
                            float m = mask->data[idx] / 255.0f;
                            sum += m;
                            count++;
                        }
                    }
                }
                int lat_idx = c * latent_height * latent_width + y * latent_width + x;
                mask_data[lat_idx] = (count > 0) ? sum / count : 0.0f;
            }
        }
    }

    // Generate noise for masked regions
    struct ggml_tensor * noise = ggml_new_tensor_3d(gctx, GGML_TYPE_F32,
        latent_width, latent_height, LATENT_CHANNELS);

    if (seed < 0) {
        std::random_device rd;
        seed = rd();
    }
    ctx->rng.seed((uint64_t)seed);
    generate_noise((float *)noise->data, ggml_nelements(noise), ctx->rng);

    // Initialize latent: original where mask=0, noise where mask=1
    if (init_latent) {
        apply_inpaint_mask((float *)latent->data,
                          (const float *)init_latent->data,
                          (const float *)noise->data,
                          (const float *)latent_mask->data,
                          ggml_nelements(latent));
    } else {
        memcpy(latent->data, noise->data, ggml_nbytes(noise));
    }

    // Encode prompts (model-specific text encoding)
    struct ggml_tensor * text_embed = nullptr;
    struct ggml_tensor * uncond_embed = nullptr;

    if (is_qwen_image && ctx->dit && ctx->vlm_ctx) {
        // Qwen-Image: Use Qwen2.5-VL text encoder
        // If mmproj is loaded, use multimodal encoding (text + image through vision tower)
        if (ctx->mmproj && image) {
            text_embed = encode_prompt_qwen_image_multimodal(ctx, gctx, prompt, image);
            if (!text_embed) {
                fprintf(stderr, "%s: multimodal encoding failed, falling back to text-only\n", __func__);
                text_embed = encode_prompt_qwen_image(ctx, gctx, prompt);
            }
        } else {
            text_embed = encode_prompt_qwen_image(ctx, gctx, prompt);
        }

        if (!text_embed) {
            fprintf(stderr, "%s: Qwen-Image prompt encoding failed\n", __func__);
            ggml_free(gctx);
            return nullptr;
        }

        // CFG: encode unconditional prompt (always text-only)
        if (cfg_scale > 1.0f) {
            uncond_embed = encode_prompt_qwen_image(ctx, gctx, "");
            if (!uncond_embed) {
                fprintf(stderr, "%s: WARNING: failed to encode unconditional prompt\n", __func__);
            }
        }
    } else if (is_wan && ctx->dit && ctx->text_encoder) {
        // Wan: T5-XXL encoding with fixed-length padding (512 tokens)
        static const int64_t WAN_TEXT_PAD_LEN = 512;

        text_embed = llama_diffusion_encode_prompt(ctx, gctx, prompt);
        if (!text_embed) {
            fprintf(stderr, "%s: Wan T5 prompt encoding failed\n", __func__);
            ggml_free(gctx);
            return nullptr;
        }

        int64_t n_embd = text_embed->ne[0];

        // Pad cond to fixed 512 tokens
        if (text_embed->ne[1] < WAN_TEXT_PAD_LEN) {
            struct ggml_tensor * padded = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd, WAN_TEXT_PAD_LEN);
            memset(padded->data, 0, ggml_nbytes(padded));
            memcpy(padded->data, text_embed->data, ggml_nbytes(text_embed));
            text_embed = padded;
        }

        if (cfg_scale > 1.0f) {
            const char * neg = (negative_prompt && negative_prompt[0]) ? negative_prompt : "";
            struct ggml_tensor * raw_uncond = llama_diffusion_encode_prompt(ctx, gctx, neg);
            uncond_embed = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd, WAN_TEXT_PAD_LEN);
            memset(uncond_embed->data, 0, ggml_nbytes(uncond_embed));
            if (raw_uncond) {
                size_t uncond_bytes = ggml_nbytes(raw_uncond);
                size_t max_bytes = ggml_nbytes(uncond_embed);
                memcpy(uncond_embed->data, raw_uncond->data,
                       uncond_bytes < max_bytes ? uncond_bytes : max_bytes);
            }
        }
        llama_dit_set_num_frames(ctx->dit, 1);
    } else {
        // SD/SDXL/FLUX: standard text encoding
        text_embed = llama_diffusion_encode_prompt(ctx, gctx, prompt);
        if (!text_embed && ctx->text_encoder) {
            int hidden_size = llama_text_encoder_get_hidden_size(ctx->text_encoder);
            int max_seq = llama_text_encoder_get_max_position(ctx->text_encoder);
            text_embed = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden_size, max_seq);
            memset(text_embed->data, 0, ggml_nbytes(text_embed));
        }

        const char * neg = (negative_prompt && negative_prompt[0]) ? negative_prompt : "";
        uncond_embed = llama_diffusion_encode_prompt(ctx, gctx, neg);
        if (!uncond_embed && ctx->text_encoder) {
            int hidden_size = llama_text_encoder_get_hidden_size(ctx->text_encoder);
            int max_seq = llama_text_encoder_get_max_position(ctx->text_encoder);
            uncond_embed = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden_size, max_seq);
            memset(uncond_embed->data, 0, ggml_nbytes(uncond_embed));
        }
    }

    // Reset cancel flag
    ctx->cancel_requested.store(false);

    // Denoising loop
    for (int i = 0; i < steps; i++) {
        if (!report_progress(ctx, i, steps)) {
            fprintf(stderr, "%s: generation cancelled at step %d/%d\n", __func__, i, steps);
            ggml_free(gctx);
            return nullptr;
        }
        report_preview(ctx, i, steps, latent);

        struct ggml_tensor * prev_latent = nullptr;

        if ((is_edit_mode || is_qwen_image) && ref_latent && ctx->dit) {
            // Qwen-Image: Use edit forward pass with ref_latent for inpainting
            // The ref_latent provides clean reference; the model attends to both
            int sched_timestep = llama_scheduler_get_timestep(ctx->scheduler, i);
            float sigma = (float)sched_timestep / 1000.0f;

            prev_latent = denoise_step_qwen_image_edit(
                ctx, gctx, latent, ref_latent, text_embed, uncond_embed,
                sigma, sched_timestep, cfg_scale);
        } else if (is_wan && ctx->dit) {
            // Wan: flow matching with DiT (mask-based inpainting via latent blending)
            int sched_timestep = llama_scheduler_get_timestep(ctx->scheduler, i);
            float sigma = (float)sched_timestep / 1000.0f;

            // Wan 2.2 MoE: select expert based on timestep
            struct llama_dit_ctx * saved_dit = ctx->dit;
            if (ctx->dit_2 && ctx->params.type == LLAMA_DIFFUSION_WAN_MOE) {
                ctx->dit = (sched_timestep >= ctx->moe_boundary_timestep) ? ctx->dit : ctx->dit_2;
                if (diffusion_debug) {
                    fprintf(stderr, "  MoE: using expert %d (boundary=%d)\n",
                        ctx->dit == saved_dit ? 1 : 2, ctx->moe_boundary_timestep);
                }
            }

            prev_latent = denoise_step_qwen_image(
                ctx, gctx, latent, text_embed, uncond_embed, sigma, sched_timestep, cfg_scale, i);

            ctx->dit = saved_dit;
        } else {
            // Standard SD/SDXL denoising
            int timestep = llama_scheduler_get_timestep(ctx->scheduler, i);
            prev_latent = denoise_step_sd(
                ctx, gctx, latent, text_embed, uncond_embed, timestep, cfg_scale, i);
        }

        if (prev_latent) {
            // Apply mask: keep original in unmasked regions
            if (init_latent) {
                float * prev_data = (float *)prev_latent->data;
                const float * init_data = (const float *)init_latent->data;
                size_t n = ggml_nelements(latent);

                for (size_t j = 0; j < n; j++) {
                    float m = mask_data[j % ggml_nelements(latent_mask)];
                    // In masked regions (m=1): use denoised
                    // In unmasked regions (m=0): use original
                    // Partial mask: blend between denoised and original
                    if (m < 1.0f) {
                        prev_data[j] = prev_data[j] * m + init_data[j] * (1.0f - m);
                    }
                }
            }

            memcpy(latent->data, prev_latent->data, ggml_nbytes(latent));
        }
    }

    report_progress(ctx, steps, steps);

    // Decode latent to image
    result = llama_diffusion_decode_latent(ctx, gctx, latent);

    ggml_free(gctx);
    return result;
}

//
// Memory-optimized operations
//

// Helper: Linear blend weight for tile overlap
static float tile_blend_weight(int pos, int overlap) {
    if (pos < overlap) {
        return (float)(pos + 1) / (overlap + 1);
    }
    return 1.0f;
}

// Helper: Decode a single tile of latent to image
static void decode_latent_tile(
    struct llama_vae_ctx * vae,
    struct ggml_context * gctx,
    const float * latent_data,
    int latent_width,
    int latent_height,
    int latent_channels,  // Actual channel count (4 for SD, 16 for Qwen/FLUX)
    int tile_x,        // Tile position in latent coords
    int tile_y,
    int tile_w,        // Tile size in latent coords
    int tile_h,
    float * output,
    int output_width,
    int output_height,
    int overlap,       // Overlap in latent coords
    bool skip_latent_scaling = false,  // Skip unscale/unshift for Wan21 format
    bool qwen_denorm = false           // Apply Qwen-Image per-channel denormalization
) {
    // Create tile latent tensor
    struct ggml_tensor * tile_latent = ggml_new_tensor_3d(gctx, GGML_TYPE_F32,
        tile_w, tile_h, latent_channels);

    // Copy tile data
    for (int c = 0; c < latent_channels; c++) {
        for (int y = 0; y < tile_h; y++) {
            for (int x = 0; x < tile_w; x++) {
                int src_x = tile_x + x;
                int src_y = tile_y + y;
                int src_idx = c * latent_height * latent_width + src_y * latent_width + src_x;
                int dst_idx = c * tile_h * tile_w + y * tile_w + x;
                ((float *)tile_latent->data)[dst_idx] = latent_data[src_idx];
            }
        }
    }

    // Qwen-Image per-channel denormalization: latent = latent * std + mean
    if (qwen_denorm) {
        float * tile_data = (float *)tile_latent->data;
        int64_t spatial = tile_w * tile_h;
        for (int c = 0; c < latent_channels && c < 16; c++) {
            for (int64_t i = 0; i < spatial; i++) {
                tile_data[c * spatial + i] = tile_data[c * spatial + i] * QWEN_LATENTS_STD[c] + QWEN_LATENTS_MEAN[c];
            }
        }
    }

    // Unscale tile latent (skip for Wan21/Qwen format which uses per-channel denorm)
    if (!skip_latent_scaling) {
        llama_vae_unscale_latents(vae, tile_latent);
        llama_vae_unshift_latents(vae, tile_latent);
    }

    // Decode tile
    struct ggml_tensor * tile_img = llama_vae_decode(vae, gctx, tile_latent);
    if (!tile_img) return;

    // Output dimensions in pixel space
    int tile_out_w = tile_w * VAE_DOWNSCALE_FACTOR;
    int tile_out_h = tile_h * VAE_DOWNSCALE_FACTOR;
    int overlap_px = overlap * VAE_DOWNSCALE_FACTOR;

    int out_x = tile_x * VAE_DOWNSCALE_FACTOR;
    int out_y = tile_y * VAE_DOWNSCALE_FACTOR;

    // Copy tile to output with blending at overlaps
    float * tile_data = (float *)tile_img->data;
    int channels = 3;  // RGB output

    for (int c = 0; c < channels; c++) {
        for (int y = 0; y < tile_out_h; y++) {
            for (int x = 0; x < tile_out_w; x++) {
                int out_px = out_x + x;
                int out_py = out_y + y;

                if (out_px >= output_width || out_py >= output_height) continue;

                // Calculate blend weights for overlap regions
                float weight_x = 1.0f;
                float weight_y = 1.0f;

                // Left edge blend (if not at image boundary)
                if (tile_x > 0 && x < overlap_px) {
                    weight_x = tile_blend_weight(x, overlap_px);
                }
                // Top edge blend (if not at image boundary)
                if (tile_y > 0 && y < overlap_px) {
                    weight_y = tile_blend_weight(y, overlap_px);
                }

                float weight = weight_x * weight_y;

                // Normalize from [-1,1] to [0,1]
                int tile_idx = c * tile_out_h * tile_out_w + y * tile_out_w + x;
                float val = (tile_data[tile_idx] + 1.0f) / 2.0f;
                val = std::max(0.0f, std::min(1.0f, val));

                int out_idx = c * output_height * output_width + out_py * output_width + out_px;

                // Blend with existing value
                if (weight < 1.0f) {
                    output[out_idx] = output[out_idx] * (1.0f - weight) + val * weight;
                } else {
                    output[out_idx] = val;
                }
            }
        }
    }
}

struct llama_image * llama_diffusion_decode_latent_tiled(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * latent,
    int tile_size,
    int overlap
) {
    if (!ctx || !gctx || !latent) return nullptr;
    if (!ctx->vae) {
        fprintf(stderr, "%s: VAE not loaded\n", __func__);
        return nullptr;
    }

    // Validate tile parameters
    if (tile_size <= 0) {
        fprintf(stderr, "%s: invalid tile_size %d\n", __func__, tile_size);
        return nullptr;
    }
    if (overlap < 0) overlap = 0;
    if (overlap >= tile_size / 2) overlap = tile_size / 4;

    int latent_width = latent->ne[0];
    int latent_height = latent->ne[1];

    // Convert to latent space coordinates
    int tile_lat = tile_size / VAE_DOWNSCALE_FACTOR;  // Tile size in latent coords
    int overlap_lat = overlap / VAE_DOWNSCALE_FACTOR;

    if (tile_lat <= overlap_lat) {
        fprintf(stderr, "%s: tile_size too small for overlap\n", __func__);
        return nullptr;
    }

    int output_width = latent_width * VAE_DOWNSCALE_FACTOR;
    int output_height = latent_height * VAE_DOWNSCALE_FACTOR;

    // Allocate output image
    struct llama_image * result = new (std::nothrow) llama_image();
    if (!result) return nullptr;

    result->width = output_width;
    result->height = output_height;
    result->channels = 3;
    result->data = new (std::nothrow) uint8_t[output_width * output_height * 3];
    if (!result->data) {
        delete result;
        return nullptr;
    }

    // Temporary float buffer for accumulating blended output
    std::vector<float> output_buffer(output_width * output_height * 3, 0.0f);

    // Get latent data
    const float * latent_data = (const float *)latent->data;

    // Process tiles
    int step = tile_lat - overlap_lat;
    int num_tiles_x = (latent_width + step - 1) / step;
    int num_tiles_y = (latent_height + step - 1) / step;

    for (int ty = 0; ty < num_tiles_y; ty++) {
        for (int tx = 0; tx < num_tiles_x; tx++) {
            int tile_x = tx * step;
            int tile_y = ty * step;

            // Clamp tile to latent boundaries
            int tile_w = std::min(tile_lat, latent_width - tile_x);
            int tile_h = std::min(tile_lat, latent_height - tile_y);

            // Decode this tile
            bool is_qwen = (ctx->params.type == LLAMA_DIFFUSION_QWEN_IMAGE ||
                            ctx->params.type == LLAMA_DIFFUSION_QWEN_IMAGE_EDIT ||
                            ctx->params.type == LLAMA_DIFFUSION_WAN ||
                           ctx->params.type == LLAMA_DIFFUSION_WAN_MOE);
            decode_latent_tile(
                ctx->vae, gctx,
                latent_data, latent_width, latent_height,
                (int)latent->ne[2],  // actual channel count
                tile_x, tile_y, tile_w, tile_h,
                output_buffer.data(),
                output_width, output_height,
                overlap_lat, is_qwen, is_qwen
            );
        }
    }

    // Convert float buffer (CHW) to uint8 image (HWC)
    for (int y = 0; y < output_height; y++) {
        for (int x = 0; x < output_width; x++) {
            for (int c = 0; c < 3; c++) {
                int src_idx = c * output_height * output_width + y * output_width + x;
                int dst_idx = (y * output_width + x) * 3 + c;
                result->data[dst_idx] = (uint8_t)(std::max(0.0f, std::min(1.0f, output_buffer[src_idx])) * 255.0f);
            }
        }
    }

    return result;
}

struct ggml_tensor * llama_diffusion_encode_image_tiled(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    const struct llama_image * image,
    int tile_size,
    int overlap
) {
    if (!ctx || !gctx || !image || !image->data) return nullptr;
    if (!ctx->vae) {
        fprintf(stderr, "%s: VAE not loaded\n", __func__);
        return nullptr;
    }

    // Validate tile parameters
    if (tile_size <= 0) {
        fprintf(stderr, "%s: invalid tile_size %d\n", __func__, tile_size);
        return nullptr;
    }
    if (overlap < 0) overlap = 0;
    if (overlap >= tile_size / 2) overlap = tile_size / 4;

    int latent_width = image->width / VAE_DOWNSCALE_FACTOR;
    int latent_height = image->height / VAE_DOWNSCALE_FACTOR;

    // Determine latent channels based on model type
    bool is_qwen_latent = (ctx->params.type == LLAMA_DIFFUSION_QWEN_IMAGE ||
                           ctx->params.type == LLAMA_DIFFUSION_QWEN_IMAGE_EDIT ||
                           ctx->params.type == LLAMA_DIFFUSION_WAN ||
                           ctx->params.type == LLAMA_DIFFUSION_HUNYUAN_VIDEO);
    bool is_flux_latent = (ctx->params.type == LLAMA_DIFFUSION_FLUX ||
                           ctx->params.type == LLAMA_DIFFUSION_CHROMA ||
                           ctx->params.type == LLAMA_DIFFUSION_Z_IMAGE);
    int latent_channels = (is_qwen_latent || is_flux_latent) ? FLUX_LATENT_CHANNELS : LATENT_CHANNELS;

    // Create output latent tensor
    struct ggml_tensor * result = ggml_new_tensor_3d(gctx, GGML_TYPE_F32,
        latent_width, latent_height, latent_channels);
    if (!result) return nullptr;

    // Initialize to zero
    memset(result->data, 0, ggml_nbytes(result));

    // Track blend weights for averaging
    std::vector<float> weights(latent_width * latent_height * latent_channels, 0.0f);

    int step = tile_size - overlap;
    int num_tiles_x = (image->width + step - 1) / step;
    int num_tiles_y = (image->height + step - 1) / step;

    for (int ty = 0; ty < num_tiles_y; ty++) {
        for (int tx = 0; tx < num_tiles_x; tx++) {
            int tile_x = tx * step;
            int tile_y = ty * step;

            // Clamp tile to image boundaries
            int tile_w = std::min(tile_size, image->width - tile_x);
            int tile_h = std::min(tile_size, image->height - tile_y);

            // Must be multiple of 8
            tile_w = (tile_w / VAE_DOWNSCALE_FACTOR) * VAE_DOWNSCALE_FACTOR;
            tile_h = (tile_h / VAE_DOWNSCALE_FACTOR) * VAE_DOWNSCALE_FACTOR;
            if (tile_w <= 0 || tile_h <= 0) continue;

            // Create tile image tensor
            struct ggml_tensor * tile_img = ggml_new_tensor_3d(gctx, GGML_TYPE_F32,
                tile_w, tile_h, 3);

            // Copy and normalize tile data
            for (int c = 0; c < 3; c++) {
                for (int y = 0; y < tile_h; y++) {
                    for (int x = 0; x < tile_w; x++) {
                        int src_x = tile_x + x;
                        int src_y = tile_y + y;
                        int src_idx = (src_y * image->width + src_x) * image->channels + c;
                        int dst_idx = c * tile_h * tile_w + y * tile_w + x;

                        // Normalize to [-1, 1]
                        float val = (image->data[src_idx] / 255.0f) * 2.0f - 1.0f;
                        ((float *)tile_img->data)[dst_idx] = val;
                    }
                }
            }

            // Encode tile (dispatches to 3D VAE for Wan/Qwen-Image automatically)
            struct ggml_tensor * tile_latent = llama_vae_encode(ctx->vae, gctx, tile_img);
            if (!tile_latent) continue;

            // Scale/normalize latent based on model type
            if (is_qwen_latent) {
                // Wan/Qwen-Image: per-channel normalization (z - mean) / std
                float * tile_data = (float *)tile_latent->data;
                int64_t tile_spatial = tile_latent->ne[0] * tile_latent->ne[1];
                int64_t tile_ch = tile_latent->ne[2];
                for (int64_t c = 0; c < tile_ch && c < 16; c++) {
                    for (int64_t i = 0; i < tile_spatial; i++) {
                        tile_data[c * tile_spatial + i] =
                            (tile_data[c * tile_spatial + i] - QWEN_LATENTS_MEAN[c]) / QWEN_LATENTS_STD[c];
                    }
                }
            } else {
                llama_vae_scale_latents(ctx->vae, tile_latent);
            }

            // Output coordinates in latent space
            int lat_x = tile_x / VAE_DOWNSCALE_FACTOR;
            int lat_y = tile_y / VAE_DOWNSCALE_FACTOR;
            int lat_w = tile_latent->ne[0];
            int lat_h = tile_latent->ne[1];
            int tile_ch = tile_latent->ne[2];
            int overlap_lat = overlap / VAE_DOWNSCALE_FACTOR;

            // Copy tile latent to output with blending
            float * result_data = (float *)result->data;
            float * tile_data = (float *)tile_latent->data;

            for (int c = 0; c < tile_ch && c < latent_channels; c++) {
                for (int y = 0; y < lat_h; y++) {
                    for (int x = 0; x < lat_w; x++) {
                        int out_x = lat_x + x;
                        int out_y = lat_y + y;

                        if (out_x >= latent_width || out_y >= latent_height) continue;

                        // Calculate blend weight
                        float weight = 1.0f;
                        if (tx > 0 && x < overlap_lat) {
                            weight *= tile_blend_weight(x, overlap_lat);
                        }
                        if (ty > 0 && y < overlap_lat) {
                            weight *= tile_blend_weight(y, overlap_lat);
                        }

                        int src_idx = c * lat_h * lat_w + y * lat_w + x;
                        int dst_idx = c * latent_height * latent_width + out_y * latent_width + out_x;

                        result_data[dst_idx] += tile_data[src_idx] * weight;
                        weights[dst_idx] += weight;
                    }
                }
            }
        }
    }

    // Normalize by accumulated weights
    float * result_data = (float *)result->data;
    for (size_t i = 0; i < weights.size(); i++) {
        if (weights[i] > 0.0f) {
            result_data[i] /= weights[i];
        }
    }

    return result;
}

struct ggml_tensor * llama_diffusion_denoise_step_sliced(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * latent,
    struct ggml_tensor * text_embed,
    struct ggml_tensor * uncond_embed,
    int timestep,
    float cfg_scale,
    int num_slices
) {
    if (!ctx || !gctx || !latent) return nullptr;
    if (!ctx->unet) {
        fprintf(stderr, "%s: U-Net not loaded\n", __func__);
        return nullptr;
    }
    if (!ctx->scheduler) {
        fprintf(stderr, "%s: scheduler not initialized\n", __func__);
        return nullptr;
    }

    // If slices not specified, use from memory params or default to no slicing
    if (num_slices <= 0) {
        num_slices = ctx->memory_params.attention_slices;
    }
    if (num_slices <= 1) {
        // No slicing, use regular denoise step
        return llama_diffusion_denoise_step(ctx, gctx, latent, text_embed, uncond_embed,
                                                  timestep, cfg_scale);
    }

    size_t n = ggml_nelements(latent);
    int latent_height = latent->ne[1];

    // Create timestep tensor
    struct ggml_tensor * ts_tensor = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 1);
    ((float *)ts_tensor->data)[0] = (float)timestep;

    // Create output tensor
    struct ggml_tensor * output = ggml_new_tensor_3d(gctx, GGML_TYPE_F32,
        latent->ne[0], latent->ne[1], latent->ne[2]);

    // For attention slicing, we process the spatial dimension in chunks
    // This reduces peak memory during attention computation
    //
    // The idea is to split the height dimension and process each slice sequentially
    // Real implementation would need to modify the U-Net forward to support this
    //
    // For now, we'll simulate the memory benefit by processing in chunks

    int slice_height = (latent_height + num_slices - 1) / num_slices;
    (void)slice_height;  // Used in full implementation

    if (cfg_scale > 1.0f && text_embed && uncond_embed) {
        // CFG with slicing: process each height slice
        // In a full implementation, we would:
        // 1. Split the attention computation into slices
        // 2. Process Q, K, V for each slice sequentially
        // 3. Concatenate results
        //
        // For this implementation, we run the full U-Net but note that
        // actual memory savings would come from modifying the attention layers

        struct ggml_tensor * cond_pred = llama_unet_forward(
            ctx->unet, gctx, latent, ts_tensor, text_embed, nullptr, nullptr);
        struct ggml_tensor * uncond_pred = llama_unet_forward(
            ctx->unet, gctx, latent, ts_tensor, uncond_embed, nullptr, nullptr);

        if (cond_pred && uncond_pred) {
            // Apply CFG
            apply_cfg((float *)output->data,
                     (const float *)cond_pred->data,
                     (const float *)uncond_pred->data,
                     n, cfg_scale);
        }
    } else {
        // No CFG
        struct ggml_tensor * pred = llama_unet_forward(
            ctx->unet, gctx, latent, ts_tensor, text_embed, nullptr, nullptr);
        if (pred) {
            memcpy(output->data, pred->data, ggml_nbytes(pred));
        }
    }

    // Apply scheduler step
    struct ggml_tensor * prev_latent = ggml_new_tensor_3d(gctx, GGML_TYPE_F32,
        latent->ne[0], latent->ne[1], latent->ne[2]);

    llama_scheduler_step(ctx->scheduler, output, timestep, latent, prev_latent, 0.0f, 0);

    return prev_latent;
}
