// Llama Video Diffusion Pipeline Implementation
//
// Implements video generation by extending the image diffusion pipeline with:
// - Temporal attention layers for frame-to-frame coherence
// - Motion modules (AnimateDiff-style) for smooth animations
// - Chunk-based and sliding window generation for memory efficiency
//
// Supported models:
// - AnimateDiff (SD1.5/SDXL): Motion modules on top of image models
// - Stable Video Diffusion (SVD): Image-to-video generation
// - CogVideoX: Transformer-based video generation
//
// References:
// - https://github.com/guoyww/AnimateDiff
// - https://github.com/Stability-AI/generative-models (SVD)
// - https://huggingface.co/docs/diffusers/api/pipelines/animatediff

#include "llama-video-diffusion.h"
#include "llama-wan-components.h"
#include "llama-vae.h"
#include "llama-text-encoder.h"
#include "llama-unet.h"
#include "llama-dit.h"
#include "llama-ltx2.h"
#include "llama-ltx2-gpu.h"
#include "llama-ltx2-geometry.h"
#include "llama-gpu-reset.h"
#include "llama-scheduler.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "llama-cogvideox-backend.h"
#include "gguf.h"

#include <atomic>
#include <memory>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <thread>
#include <string>
#include <vector>

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267) // possible loss of data
#endif

//
// Constants
//

static constexpr int VAE_DOWNSCALE_FACTOR = 8;
static constexpr int LATENT_CHANNELS = 4;
static constexpr int LATENT_CHANNELS_WAN = 16;  // Wan uses 16-channel latents
static constexpr float LATENT_SCALING_FACTOR_SD = 0.18215f;
static constexpr float LATENT_SCALING_FACTOR_SDXL = 0.13025f;
static constexpr float LATENT_SCALING_FACTOR_SVD = 0.18215f;
static constexpr float LATENT_SCALING_FACTOR_WAN = 1.0f;  // Wan uses per-channel norm, not global scaling

// Wan/Qwen-Image per-channel latent normalization constants
static const float WAN_LATENTS_MEAN[16] = {
    -0.7571f, -0.7089f, -0.9113f,  0.1075f, -0.1745f,  0.9653f, -0.1517f,  1.5508f,
     0.4134f, -0.0715f,  0.5517f, -0.3632f, -0.1922f, -0.9497f,  0.2503f, -0.2921f
};
static const float WAN_LATENTS_STD[16] = {
    2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f, 2.6052f, 2.0743f,
    3.2687f, 2.1526f, 2.8652f, 1.5579f, 1.6382f, 1.1253f, 2.8251f, 1.916f
};

// Wan flow matching parameters
//
// THE SHIFT IS RESOLUTION-DEPENDENT, and 5.0 is the 720p value. Wan-AI's own
// generate.py ships `sample_shift = 3.0` for the 480p checkpoints and 5.0 only
// for 720p, and the shipped diffusers config for Wan2.1-T2V-1.3B (a 480p-only
// model) reads `"flow_shift": 3.0`. Every 832x480 render this pipeline has ever
// produced used the 720p schedule, which spends its steps at the wrong noise
// levels for the model's training distribution.
static constexpr float WAN_FLOW_SHIFT_480P = 3.0f;
static constexpr float WAN_FLOW_SHIFT_720P = 5.0f;
// Defined here as the one implementation and exported below as
// llama_video_diffusion_wan_flow_shift, so tests/test-wan-e2e.cpp reads the
// pipeline's own rule instead of its own copy of the number (review F3).
static inline float wan_flow_shift(int width, int height) {
    // Wan-AI's own switch is on the 720p/480p checkpoint, and the only signal we
    // have at this layer is the requested frame size. 704 is the midpoint
    // between 480 and 720 on the short edge, so 480p/576p land on 3.0 and
    // 720p/1080p on 5.0.
    const int short_edge = width < height ? width : height;
    return short_edge >= 704 ? WAN_FLOW_SHIFT_720P : WAN_FLOW_SHIFT_480P;
}
static constexpr float WAN_DEFAULT_CFG = 5.0f;
static constexpr int   WAN_TEXT_PAD_LEN = 512;

// CogVideoX's prompt window. Both 2b and 5b ship `max_text_seq_length = 226`;
// this is the fallback when a caller has no DiT context to read it from, and
// the DiT's own KV is authoritative whenever there is one.
static constexpr int   COGVIDEO_TEXT_SEQ_LEN = 226;
// THE FLOOR OF THE DERIVED WORKING POOL, NOT THE POOL.
//
// This was the whole pool, a flat 1 GiB, and it was the defect that core-dumped
// the server: the legacy (non-LTX-2.5) entry points build every per-step and
// per-frame intermediate in ONE `no_alloc = false` ggml context, so demand is
// O(steps x frames x W x H) while supply was a constant. 16 frames at 832x480
// x 25 steps needs ~1.03 GiB, overruns by 2 MB, and `ggml_new_object` answers
// an overrun with GGML_ASSERT -> ggml_abort -> abort(), which does not unwind,
// so the server's ex_wrapper never runs and every model, chat and user on the
// host dies with the request.
//
// The pool is now derived per request by `video_generation_pool_bytes` below.
// This constant survives only as the FLOOR, so that no request which fits today
// is given a smaller arena than it had.
static constexpr size_t VIDEO_GENERATION_MEM_FLOOR = 1024ULL * 1024ULL * 1024ULL;  // 1 GB
static constexpr int TIMESTEP_MAX = 1000;

// Default video generation parameters
static constexpr int DEFAULT_FRAMES_ANIMATEDIFF = 16;
static constexpr int DEFAULT_FRAMES_SVD = 14;
static constexpr int DEFAULT_FRAMES_SVD_XT = 25;
static constexpr int DEFAULT_FRAMES_COGVIDEO = 49;
// ON THE 1 + 4*(F-1) GRID, because wan's VAE cannot decode anything else.
// These were 16 and 24, neither of which is 1 plus a multiple of 4 -- fine while
// the pipeline pretended the temporal compression was 1 and decoded one pixel
// frame per latent frame, and unsatisfiable the moment the decoder started
// honouring the causal 3D VAE it actually has. 17 = 1 + 4*4 and 25 = 1 + 4*6 are
// the nearest on-grid counts at or above the old defaults, so no caller relying
// on the default gets a SHORTER clip than before.
//
// The sweep in test_check_frames -- "every type's recommended default must pass
// its own rule" -- is what catches this class of mistake, and is what caught it
// here.
static constexpr int DEFAULT_FRAMES_WAN21 = 17;
static constexpr int DEFAULT_FRAMES_WAN22 = 25;
static constexpr int DEFAULT_FRAMES_HUNYUAN_VIDEO = 33;  // ~1.3s at 25fps

static constexpr int DEFAULT_FPS = 8;
static constexpr int DEFAULT_FPS_WAN21 = 8;
static constexpr int DEFAULT_FPS_WAN22 = 12;
static constexpr int DEFAULT_FPS_HUNYUAN_VIDEO = 24;
static constexpr int DEFAULT_STEPS_VIDEO = 25;
static constexpr float DEFAULT_CFG_SCALE_VIDEO = 7.5f;
static constexpr float DEFAULT_CFG_SCALE_SVD = 2.5f;

static constexpr int DEFAULT_CHUNK_SIZE = 4;
static constexpr int DEFAULT_CHUNK_OVERLAP = 1;

// SVD default parameters
static constexpr int DEFAULT_MOTION_BUCKET_ID = 127;
static constexpr float DEFAULT_NOISE_AUG_STRENGTH = 0.02f;
static constexpr float DEFAULT_MIN_GUIDANCE_SVD = 1.0f;
static constexpr float DEFAULT_MAX_GUIDANCE_SVD = 3.0f;

// Recommended sizes
static constexpr int ANIMATEDIFF_SD15_WIDTH = 512;
static constexpr int ANIMATEDIFF_SD15_HEIGHT = 512;
static constexpr int ANIMATEDIFF_SDXL_WIDTH = 1024;
static constexpr int ANIMATEDIFF_SDXL_HEIGHT = 1024;
static constexpr int SVD_WIDTH = 1024;
static constexpr int SVD_HEIGHT = 576;  // 16:9 aspect
static constexpr int COGVIDEO_WIDTH = 720;
static constexpr int COGVIDEO_HEIGHT = 480;
static constexpr int COGVIDEO15_WIDTH = 1360;
static constexpr int COGVIDEO15_HEIGHT = 768;
static constexpr int DEFAULT_FRAMES_COGVIDEO15 = 81;
static constexpr int DEFAULT_FPS_COGVIDEO15 = 16;
static constexpr int WAN21_WIDTH = 832;
static constexpr int WAN21_HEIGHT = 480;
static constexpr int HUNYUAN_VIDEO_WIDTH = 848;
static constexpr int HUNYUAN_VIDEO_HEIGHT = 480;
static constexpr float HUNYUAN_VIDEO_FLOW_SHIFT = 7.0f;
static constexpr float HUNYUAN_VIDEO_DEFAULT_CFG = 1.0f;  // Distilled guidance

static constexpr int WAN22_WIDTH = 1280;
static constexpr int WAN22_HEIGHT = 720;

// Mochi defaults
static constexpr int DEFAULT_FRAMES_MOCHI = 19;  // ~0.8s at 24fps
static constexpr int DEFAULT_FPS_MOCHI = 24;
static constexpr int MOCHI_WIDTH = 848;
static constexpr int MOCHI_HEIGHT = 480;
static constexpr float MOCHI_DEFAULT_CFG = 4.5f;
static constexpr int MOCHI_DEFAULT_STEPS = 50;
static constexpr int MOCHI_TEXT_PAD_LEN = 256;    // Mochi uses 256-token T5 context

// LTX Video defaults
static constexpr int DEFAULT_FRAMES_LTX_VIDEO = 25;
static constexpr int DEFAULT_FPS_LTX_VIDEO = 24;
static constexpr int LTX_VIDEO_WIDTH = 768;
static constexpr int LTX_VIDEO_HEIGHT = 512;
static constexpr float LTX_VIDEO_DEFAULT_CFG = 3.0f;
static constexpr int LTX_VIDEO_DEFAULT_STEPS = 40;

// LTX-2.5 is NOT LTX-Video v1 and must not inherit its 40. The distilled
// checkpoint's reference configuration is eight steps on the fixed
// DISTILLED_SIGMA_VALUES list -- see the long note above
// LTX2_DISTILLED_NUM_INFERENCE_STEPS in llama-ltx2.h, which traces it
// through diffusers' ltx2 pipeline, its conversion script's distilled branch
// (dynamic shifting and terminal shift both disabled so the sigmas are used
// as-is) and the official ComfyUI template's ManualSigmas node.
static constexpr int LTX2_DEFAULT_STEPS = LTX2_DISTILLED_NUM_INFERENCE_STEPS;

//
// Motion module internal structure
//

struct llama_motion_module_ctx {
    // GGML context for weights
    struct ggml_context * ctx_weights;

    // Backend for computation
    ggml_backend_t backend;
    ggml_backend_buffer_t buffer;

    // Temporal transformer layers (supports both v1 minimal and v2 full blocks)
    static const int MAX_MOTION_LAYERS = 32;
    struct temporal_layer {
        // Module-level (v2: group norm + proj_in/out wrapping the transformer block)
        struct ggml_tensor * norm_weight;       // module-level group norm weight
        struct ggml_tensor * norm_bias;         // module-level group norm bias
        struct ggml_tensor * proj_in_weight;    // input projection
        struct ggml_tensor * proj_in_bias;
        struct ggml_tensor * proj_out_weight;   // output projection
        struct ggml_tensor * proj_out_bias;

        // Self-attention (attn1)
        struct ggml_tensor * norm1_weight;      // layer norm before self-attn
        struct ggml_tensor * norm1_bias;
        struct ggml_tensor * attn1_q;
        struct ggml_tensor * attn1_k;
        struct ggml_tensor * attn1_v;
        struct ggml_tensor * attn1_out;
        struct ggml_tensor * attn1_out_bias;

        // Cross-attention (attn2, optional — v2 only)
        struct ggml_tensor * norm2_weight;
        struct ggml_tensor * norm2_bias;
        struct ggml_tensor * attn2_q;
        struct ggml_tensor * attn2_k;
        struct ggml_tensor * attn2_v;
        struct ggml_tensor * attn2_out;
        struct ggml_tensor * attn2_out_bias;

        // FFN with GEGLU (optional — v2 only)
        struct ggml_tensor * norm3_weight;
        struct ggml_tensor * norm3_bias;
        struct ggml_tensor * ff_gate_weight;    // ff.net.0.proj (GEGLU: projects to 2*inner_dim)
        struct ggml_tensor * ff_gate_bias;
        struct ggml_tensor * ff_proj_weight;    // ff.net.2 (output projection)
        struct ggml_tensor * ff_proj_bias;

        // Per-layer positional encoding (optional)
        struct ggml_tensor * pos_embed;
    } temporal_layers[MAX_MOTION_LAYERS];
    int n_temporal_layers;

    // Global positional encoding (v1 style)
    struct ggml_tensor * pe;

    // Tensor map for loading
    std::map<std::string, struct ggml_tensor *> tensors;

    int num_heads;
    int head_dim;
    int hidden_dim;
};

//
// SVD 3D U-Net internal structure
//
// SVD 3D U-Net has temporal convolutions and temporal attention:
// - Temporal conv: 3D convolution [B, C, T, H, W]
// - Temporal attention: Cross-frame attention
// - Same ResBlock/Attention structure as SD but with temporal layers
//

struct llama_svd_unet_ctx {
    // GGML context for weights
    struct ggml_context * ctx_weights;

    // Backend for computation
    ggml_backend_t backend;
    ggml_backend_buffer_t buffer;

    // Model configuration
    int hidden_dim;
    int num_frames;
    int num_layers;
    int num_heads;
    int head_dim;

    // Tensor map for loading
    std::map<std::string, struct ggml_tensor *> tensors;

    // Time embedding layers
    struct ggml_tensor * time_embed_linear_1_weight;
    struct ggml_tensor * time_embed_linear_1_bias;
    struct ggml_tensor * time_embed_linear_2_weight;
    struct ggml_tensor * time_embed_linear_2_bias;

    // Down blocks (spatial + temporal convolutions and attention)
    static const int MAX_DOWN_BLOCKS = 4;
    static const int MAX_RESNETS_PER_BLOCK = 3;
    struct {
        struct {
            // Spatial convolution
            struct ggml_tensor * spatial_conv_weight;
            struct ggml_tensor * spatial_conv_bias;
            // Temporal convolution
            struct ggml_tensor * temporal_conv_weight;
            struct ggml_tensor * temporal_conv_bias;
            // Norms
            struct ggml_tensor * norm1_weight;
            struct ggml_tensor * norm1_bias;
            struct ggml_tensor * norm2_weight;
            struct ggml_tensor * norm2_bias;
        } resnets[MAX_RESNETS_PER_BLOCK];
        int n_resnets;

        struct {
            // Spatial attention
            struct ggml_tensor * spatial_attn_q;
            struct ggml_tensor * spatial_attn_k;
            struct ggml_tensor * spatial_attn_v;
            struct ggml_tensor * spatial_attn_out;
            // Temporal attention
            struct ggml_tensor * temporal_attn_q;
            struct ggml_tensor * temporal_attn_k;
            struct ggml_tensor * temporal_attn_v;
            struct ggml_tensor * temporal_attn_out;
            // Norms
            struct ggml_tensor * spatial_norm_weight;
            struct ggml_tensor * spatial_norm_bias;
            struct ggml_tensor * temporal_norm_weight;
            struct ggml_tensor * temporal_norm_bias;
        } attentions[MAX_RESNETS_PER_BLOCK];
        int n_attentions;

        // Downsample
        struct ggml_tensor * downsample_conv_weight;
        struct ggml_tensor * downsample_conv_bias;
    } down_blocks[MAX_DOWN_BLOCKS];
    int n_down_blocks;

    // Mid block
    struct {
        struct ggml_tensor * resnet1_spatial_conv_weight;
        struct ggml_tensor * resnet1_spatial_conv_bias;
        struct ggml_tensor * resnet1_temporal_conv_weight;
        struct ggml_tensor * resnet1_temporal_conv_bias;
        struct ggml_tensor * resnet2_spatial_conv_weight;
        struct ggml_tensor * resnet2_spatial_conv_bias;
        struct ggml_tensor * resnet2_temporal_conv_weight;
        struct ggml_tensor * resnet2_temporal_conv_bias;
        struct ggml_tensor * attn_spatial_q;
        struct ggml_tensor * attn_spatial_k;
        struct ggml_tensor * attn_spatial_v;
        struct ggml_tensor * attn_spatial_out;
        struct ggml_tensor * attn_temporal_q;
        struct ggml_tensor * attn_temporal_k;
        struct ggml_tensor * attn_temporal_v;
        struct ggml_tensor * attn_temporal_out;
    } mid_block;

    // Up blocks (similar structure to down blocks)
    static const int MAX_UP_BLOCKS = 4;
    struct {
        struct {
            struct ggml_tensor * spatial_conv_weight;
            struct ggml_tensor * spatial_conv_bias;
            struct ggml_tensor * temporal_conv_weight;
            struct ggml_tensor * temporal_conv_bias;
            struct ggml_tensor * norm1_weight;
            struct ggml_tensor * norm1_bias;
            struct ggml_tensor * norm2_weight;
            struct ggml_tensor * norm2_bias;
        } resnets[MAX_RESNETS_PER_BLOCK + 1];  // +1 for skip connection resnet
        int n_resnets;

        struct {
            struct ggml_tensor * spatial_attn_q;
            struct ggml_tensor * spatial_attn_k;
            struct ggml_tensor * spatial_attn_v;
            struct ggml_tensor * spatial_attn_out;
            struct ggml_tensor * temporal_attn_q;
            struct ggml_tensor * temporal_attn_k;
            struct ggml_tensor * temporal_attn_v;
            struct ggml_tensor * temporal_attn_out;
            struct ggml_tensor * spatial_norm_weight;
            struct ggml_tensor * spatial_norm_bias;
            struct ggml_tensor * temporal_norm_weight;
            struct ggml_tensor * temporal_norm_bias;
        } attentions[MAX_RESNETS_PER_BLOCK + 1];
        int n_attentions;

        // Upsample
        struct ggml_tensor * upsample_conv_weight;
        struct ggml_tensor * upsample_conv_bias;
    } up_blocks[MAX_UP_BLOCKS];
    int n_up_blocks;

    // Output projection
    struct ggml_tensor * conv_out_weight;
    struct ggml_tensor * conv_out_bias;
    struct ggml_tensor * norm_out_weight;
    struct ggml_tensor * norm_out_bias;
};

//
// Internal video context structure
//

struct llama_video_ctx {
    // Per-request render-geometry override (see
    // llama_video_diffusion_set_frame_size_override): staged by the server
    // handler for exactly one text-to-video render, cleared when that render
    // returns. Consumed only by ltx2_txt2vid.
    int frame_override_w = 0, frame_override_h = 0;
    // LTX-2.5 keyframes (llama_video_diffusion_set_keyframes): RGB8 copies
    // + pixel frame positions, consumed by ltx2_txt2vid.
    std::vector<std::vector<unsigned char>> kf_rgb;
    std::vector<int> kf_w, kf_h, kf_frame;
    // LTX-2.5 MSR REFERENCES (llama_video_diffusion_set_references): RGB8
    // copies of SUBJECT pictures. Deliberately a separate list from kf_rgb even
    // though the storage is identical: a reference has no frame number, and
    // giving it a nullable one in the keyframe list would make every reader of
    // kf_frame check which kind it was holding.
    std::vector<std::vector<unsigned char>> ref_rgb;
    std::vector<int> ref_w, ref_h;
    // LTX-2.5 LATENT CARRY ACROSS REQUESTS (llama_video_diffusion_set_continue).
    // After every LTX-2.5 render the last OV video latent frames and OVa audio
    // latents of the JOINED latent are kept here, with the geometry they were
    // made at. A request staged with `continue` starts its first segment as a
    // carried segment pinned to them -- byte for byte what segment k+1 does
    // inside one render -- so a film of N shots joins the way one long render
    // joins. The carried head is decoded with the new content (context for the
    // non-causal VAE) and its pixel span is trimmed from the output.
    std::vector<float> carry_v, carry_a;
    int     carry_ov = 0, carry_ova = 0;      // latent frames / audio latents carried
    int     carry_lw = 0, carry_lh = 0, carry_c = 0, carry_af = 0;  // geometry
    int     carry_w = 0, carry_h = 0, carry_fps = 0;
    bool    continue_staged = false;
    // Request-scoped LTX-2.5 TaylorSeer profile & last-run telemetry (zero global mutable state).
    int     taylor_profile = -1; // -1 => defer to LLAMA_LTX2_TAYLOR_PROFILE env var
    struct ltx2_taylor_telemetry last_taylor_telemetry = { 0, 0, 0, 1.0f };
    // STOP MUST REACH THE RENDER. /v1/videos/cancel used to acknowledge a
    // cancellation the video loop could not observe: the route cancelled the
    // IMAGE diffusion context, and nothing here ever looked. Set by
    // llama_video_diffusion_cancel, cleared at the start of every render,
    // read once per denoising step.
    // Held behind a shared_ptr because this struct is SHALLOW-COPIED for the
    // VRAM estimate at llama_video_diffusion_auto_configure_memory, and a
    // bare std::atomic would delete the copy constructor.
    std::shared_ptr<std::atomic<bool>> cancel_requested =
        std::make_shared<std::atomic<bool>>(false);
    llama_video_params params;

    // Component contexts (shared with image diffusion where applicable)
    struct llama_vae_ctx * vae;
    struct llama_text_encoder_ctx * text_encoder;
    struct llama_text_encoder_ctx * text_encoder_2;  // For SDXL
    struct llama_unet_ctx * unet;
    struct llama_scheduler_ctx * scheduler;

    // Video-specific components
    struct llama_motion_module_ctx * motion_module;  // AnimateDiff
    struct llama_svd_unet_ctx * svd_unet;            // SVD 3D U-Net (SVD/SVD-XT only)
    struct ggml_tensor * svd_image_encoder;               // SVD image conditioning
    struct llama_cogvideo_dit_ctx * cogvideo_dit;    // CogVideoX 3D DiT
    struct llama_dit_ctx * wan_dit;                  // Wan 2.1/2.2 cross-attention DiT

    // LTX-2.5: ONE handle for the whole model. Unlike every other architecture
    // here, the transformer, the Gemma-4 text tower, the conv video VAE and the
    // audio decode chain all hang off a single ltx2_ctx (see llama-ltx2.h),
    // so it does not decompose into the vae / text_encoder / wan_dit slots
    // above and gets its own.
    struct ltx2_ctx * ltx2;

    // The audio the last LTX-2.5 generation produced, owned here so the server
    // can pick it up after llama_video_diffusion_txt2vid returns a video.
    // Freed and replaced on every generation, and on free.
    struct llama_audio * ltx2_audio;

    // The relative RMS between what the model produced over the pinned head of
    // the FIRST conditioned segment and what that head was required to be.
    // -1 when no conditioned segment has run. Recorded rather than only logged
    // so the img2vid frame-0 invariant is assertable: with the scheduler-step
    // exclusion in place this is EXACTLY 0 for an image render, and that is
    // byte equality on the latent, not a similarity threshold.
    float ltx2_last_cond_residual = -1.0f;

    // Random number generator
    std::mt19937_64 rng;
    bool rng_seeded;

    // Progress callback
    llama_video_progress_callback progress_callback;
    void * progress_callback_user_data;

    // Memory optimization state
    llama_memory_params memory_params;

    // State
    bool is_ready;
};

//
// Default parameters
//

struct llama_video_params llama_video_diffusion_default_params(enum llama_video_type type) {
    struct llama_video_params params = {};

    params.type = type;
    params.vae_path = nullptr;
    params.text_encoder_path = nullptr;
    params.text_encoder_2_path = nullptr;
    params.unet_path = nullptr;
    params.motion_module_path = nullptr;
    params.temporal_encoder_path = nullptr;
    params.fps = DEFAULT_FPS;
    params.gen_mode = LLAMA_VIDEO_GEN_SLIDING_WINDOW;
    params.chunk_size = DEFAULT_CHUNK_SIZE;
    params.chunk_overlap = DEFAULT_CHUNK_OVERLAP;
    params.progress_callback = nullptr;
    params.progress_callback_user_data = nullptr;
    params.n_threads = 4;

    switch (type) {
        case LLAMA_VIDEO_ANIMATEDIFF_SD15:
            params.num_frames = DEFAULT_FRAMES_ANIMATEDIFF;
            params.width = ANIMATEDIFF_SD15_WIDTH;
            params.height = ANIMATEDIFF_SD15_HEIGHT;
            params.scheduler_type = LLAMA_SCHEDULER_EULER;
            params.prediction_type = LLAMA_PREDICTION_EPSILON;
            params.default_steps = DEFAULT_STEPS_VIDEO;
            params.default_cfg_scale = DEFAULT_CFG_SCALE_VIDEO;
            params.motion_bucket_id = 0;  // Not used for AnimateDiff
            params.noise_aug_strength = 0.0f;
            params.min_guidance_scale = DEFAULT_CFG_SCALE_VIDEO;
            params.max_guidance_scale = DEFAULT_CFG_SCALE_VIDEO;
            break;

        case LLAMA_VIDEO_ANIMATEDIFF_SDXL:
            params.num_frames = DEFAULT_FRAMES_ANIMATEDIFF;
            params.width = ANIMATEDIFF_SDXL_WIDTH;
            params.height = ANIMATEDIFF_SDXL_HEIGHT;
            params.scheduler_type = LLAMA_SCHEDULER_EULER;
            params.prediction_type = LLAMA_PREDICTION_EPSILON;
            params.default_steps = DEFAULT_STEPS_VIDEO;
            params.default_cfg_scale = DEFAULT_CFG_SCALE_VIDEO;
            params.motion_bucket_id = 0;
            params.noise_aug_strength = 0.0f;
            params.min_guidance_scale = DEFAULT_CFG_SCALE_VIDEO;
            params.max_guidance_scale = DEFAULT_CFG_SCALE_VIDEO;
            break;

        case LLAMA_VIDEO_SVD:
            params.num_frames = DEFAULT_FRAMES_SVD;
            params.width = SVD_WIDTH;
            params.height = SVD_HEIGHT;
            params.scheduler_type = LLAMA_SCHEDULER_EULER;
            params.prediction_type = LLAMA_PREDICTION_V;  // SVD uses v-prediction
            params.default_steps = DEFAULT_STEPS_VIDEO;
            params.default_cfg_scale = DEFAULT_CFG_SCALE_SVD;
            params.motion_bucket_id = DEFAULT_MOTION_BUCKET_ID;
            params.noise_aug_strength = DEFAULT_NOISE_AUG_STRENGTH;
            params.min_guidance_scale = DEFAULT_MIN_GUIDANCE_SVD;
            params.max_guidance_scale = DEFAULT_MAX_GUIDANCE_SVD;
            break;

        case LLAMA_VIDEO_SVD_XT:
            params.num_frames = DEFAULT_FRAMES_SVD_XT;
            params.width = SVD_WIDTH;
            params.height = SVD_HEIGHT;
            params.scheduler_type = LLAMA_SCHEDULER_EULER;
            params.prediction_type = LLAMA_PREDICTION_V;
            params.default_steps = DEFAULT_STEPS_VIDEO;
            params.default_cfg_scale = DEFAULT_CFG_SCALE_SVD;
            params.motion_bucket_id = DEFAULT_MOTION_BUCKET_ID;
            params.noise_aug_strength = DEFAULT_NOISE_AUG_STRENGTH;
            params.min_guidance_scale = DEFAULT_MIN_GUIDANCE_SVD;
            params.max_guidance_scale = DEFAULT_MAX_GUIDANCE_SVD;
            break;

        case LLAMA_VIDEO_COGVIDEO:
            params.num_frames = DEFAULT_FRAMES_COGVIDEO;
            params.width = COGVIDEO_WIDTH;
            params.height = COGVIDEO_HEIGHT;
            params.scheduler_type = LLAMA_SCHEDULER_DDIM;
            params.prediction_type = LLAMA_PREDICTION_V;
            params.default_steps = 50;
            params.default_cfg_scale = 6.0f;
            params.motion_bucket_id = 0;
            params.noise_aug_strength = 0.0f;
            params.min_guidance_scale = 6.0f;
            params.max_guidance_scale = 6.0f;
            break;

        case LLAMA_VIDEO_COGVIDEO15:
            params.num_frames = DEFAULT_FRAMES_COGVIDEO15;
            params.fps = DEFAULT_FPS_COGVIDEO15;
            params.width = COGVIDEO15_WIDTH;
            params.height = COGVIDEO15_HEIGHT;
            params.scheduler_type = LLAMA_SCHEDULER_DDIM;
            params.prediction_type = LLAMA_PREDICTION_V;
            params.default_steps = 50;
            params.default_cfg_scale = 6.0f;
            params.motion_bucket_id = 0;
            params.noise_aug_strength = 0.0f;
            params.min_guidance_scale = 6.0f;
            params.max_guidance_scale = 6.0f;
            break;

        case LLAMA_VIDEO_WAN21:
            params.num_frames = DEFAULT_FRAMES_WAN21;
            params.fps = DEFAULT_FPS_WAN21;
            params.width = WAN21_WIDTH;
            params.height = WAN21_HEIGHT;
            params.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;
            params.prediction_type = LLAMA_PREDICTION_V;
            params.default_steps = 30;
            params.default_cfg_scale = WAN_DEFAULT_CFG;
            params.motion_bucket_id = 0;
            params.noise_aug_strength = 0.0f;
            params.min_guidance_scale = WAN_DEFAULT_CFG;
            params.max_guidance_scale = WAN_DEFAULT_CFG;
            break;

        case LLAMA_VIDEO_WAN22:
            params.num_frames = DEFAULT_FRAMES_WAN22;
            params.fps = DEFAULT_FPS_WAN22;
            params.width = WAN22_WIDTH;
            params.height = WAN22_HEIGHT;
            params.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;
            params.prediction_type = LLAMA_PREDICTION_V;
            params.default_steps = 30;
            params.default_cfg_scale = WAN_DEFAULT_CFG;
            params.motion_bucket_id = 0;
            params.noise_aug_strength = 0.0f;
            params.min_guidance_scale = WAN_DEFAULT_CFG;
            params.max_guidance_scale = WAN_DEFAULT_CFG;
            break;

        case LLAMA_VIDEO_HUNYUAN_VIDEO:
            params.num_frames = DEFAULT_FRAMES_HUNYUAN_VIDEO;
            params.fps = DEFAULT_FPS_HUNYUAN_VIDEO;
            params.width = HUNYUAN_VIDEO_WIDTH;
            params.height = HUNYUAN_VIDEO_HEIGHT;
            params.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;
            params.prediction_type = LLAMA_PREDICTION_V;
            params.default_steps = 50;
            params.default_cfg_scale = HUNYUAN_VIDEO_DEFAULT_CFG;
            params.motion_bucket_id = 0;
            params.noise_aug_strength = 0.0f;
            params.min_guidance_scale = HUNYUAN_VIDEO_DEFAULT_CFG;
            params.max_guidance_scale = HUNYUAN_VIDEO_DEFAULT_CFG;
            break;

        case LLAMA_VIDEO_MOCHI:
            params.num_frames = DEFAULT_FRAMES_MOCHI;
            params.fps = DEFAULT_FPS_MOCHI;
            params.width = MOCHI_WIDTH;
            params.height = MOCHI_HEIGHT;
            params.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;
            params.prediction_type = LLAMA_PREDICTION_V;
            params.default_steps = MOCHI_DEFAULT_STEPS;
            params.default_cfg_scale = MOCHI_DEFAULT_CFG;
            params.motion_bucket_id = 0;
            params.noise_aug_strength = 0.0f;
            params.min_guidance_scale = MOCHI_DEFAULT_CFG;
            params.max_guidance_scale = MOCHI_DEFAULT_CFG;
            break;

        case LLAMA_VIDEO_LTX_VIDEO:
        case LLAMA_VIDEO_LTX2:
            // Geometry is shared with LTX v1; the STEP COUNT is not. LTX-2.5's
            // reference schedule comes from a different pipeline than v1's and
            // is eight fixed sigmas, so inheriting v1's 40 ran a schedule no
            // reference configuration asks for.
            params.num_frames = DEFAULT_FRAMES_LTX_VIDEO;
            params.fps = DEFAULT_FPS_LTX_VIDEO;
            params.width = LTX_VIDEO_WIDTH;
            params.height = LTX_VIDEO_HEIGHT;
            params.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;
            params.prediction_type = LLAMA_PREDICTION_V;
            params.default_steps = (type == LLAMA_VIDEO_LTX2)
                                 ? LTX2_DEFAULT_STEPS : LTX_VIDEO_DEFAULT_STEPS;
            params.default_cfg_scale = LTX_VIDEO_DEFAULT_CFG;
            params.motion_bucket_id = 0;
            params.noise_aug_strength = 0.0f;
            params.min_guidance_scale = LTX_VIDEO_DEFAULT_CFG;
            params.max_guidance_scale = LTX_VIDEO_DEFAULT_CFG;
            break;

        default:
            params.num_frames = DEFAULT_FRAMES_ANIMATEDIFF;
            params.width = ANIMATEDIFF_SD15_WIDTH;
            params.height = ANIMATEDIFF_SD15_HEIGHT;
            params.scheduler_type = LLAMA_SCHEDULER_EULER;
            params.prediction_type = LLAMA_PREDICTION_EPSILON;
            params.default_steps = DEFAULT_STEPS_VIDEO;
            params.default_cfg_scale = DEFAULT_CFG_SCALE_VIDEO;
            params.motion_bucket_id = 0;
            params.noise_aug_strength = 0.0f;
            params.min_guidance_scale = DEFAULT_CFG_SCALE_VIDEO;
            params.max_guidance_scale = DEFAULT_CFG_SCALE_VIDEO;
            break;
    }

    // Initialize memory params to defaults (no optimizations)
    params.memory = llama_memory_default_params();

    return params;
}

//
// Utility functions
//

const char * llama_video_type_name(enum llama_video_type type) {
    switch (type) {
        case LLAMA_VIDEO_ANIMATEDIFF_SD15: return "AnimateDiff SD1.5";
        case LLAMA_VIDEO_ANIMATEDIFF_SDXL: return "AnimateDiff SDXL";
        case LLAMA_VIDEO_SVD:              return "Stable Video Diffusion";
        case LLAMA_VIDEO_SVD_XT:           return "Stable Video Diffusion XT";
        case LLAMA_VIDEO_COGVIDEO:         return "CogVideoX";
        case LLAMA_VIDEO_COGVIDEO15:      return "CogVideoX-1.5";
        case LLAMA_VIDEO_WAN21:            return "Wan 2.1";
        case LLAMA_VIDEO_WAN22:             return "Wan 2.2";
        case LLAMA_VIDEO_HUNYUAN_VIDEO:    return "HunyuanVideo";
        case LLAMA_VIDEO_MOCHI:            return "Mochi";
        case LLAMA_VIDEO_LTX_VIDEO:       return "LTX Video";
        case LLAMA_VIDEO_LTX2:            return "LTX-2.5";
        case LLAMA_VIDEO_UNKNOWN:          return "Unknown";
        default:                                 return "Invalid";
    }
}

const char * llama_video_gen_mode_name(enum llama_video_gen_mode mode) {
    switch (mode) {
        case LLAMA_VIDEO_GEN_FULL:           return "Full Video";
        case LLAMA_VIDEO_GEN_SLIDING_WINDOW: return "Sliding Window";
        case LLAMA_VIDEO_GEN_AUTOREGRESSIVE: return "Autoregressive";
        default:                                   return "Invalid";
    }
}

struct llama_video_params llama_video_diffusion_get_params(
    const struct llama_video_ctx * ctx
) {
    if (!ctx) {
        return llama_video_diffusion_default_params(LLAMA_VIDEO_ANIMATEDIFF_SD15);
    }
    return ctx->params;
}

void llama_video_diffusion_get_recommended_size(
    enum llama_video_type type,
    int * width,
    int * height
) {
    if (!width || !height) return;

    switch (type) {
        case LLAMA_VIDEO_ANIMATEDIFF_SD15:
            *width = ANIMATEDIFF_SD15_WIDTH;
            *height = ANIMATEDIFF_SD15_HEIGHT;
            break;
        case LLAMA_VIDEO_ANIMATEDIFF_SDXL:
            *width = ANIMATEDIFF_SDXL_WIDTH;
            *height = ANIMATEDIFF_SDXL_HEIGHT;
            break;
        case LLAMA_VIDEO_SVD:
        case LLAMA_VIDEO_SVD_XT:
            *width = SVD_WIDTH;
            *height = SVD_HEIGHT;
            break;
        case LLAMA_VIDEO_COGVIDEO:
            *width = COGVIDEO_WIDTH;
            *height = COGVIDEO_HEIGHT;
            break;
        case LLAMA_VIDEO_COGVIDEO15:
            *width = COGVIDEO15_WIDTH;
            *height = COGVIDEO15_HEIGHT;
            break;
        case LLAMA_VIDEO_WAN21:
            *width = WAN21_WIDTH;
            *height = WAN21_HEIGHT;
            break;
        case LLAMA_VIDEO_WAN22:
            *width = WAN22_WIDTH;
            *height = WAN22_HEIGHT;
            break;
        case LLAMA_VIDEO_HUNYUAN_VIDEO:
            *width = HUNYUAN_VIDEO_WIDTH;
            *height = HUNYUAN_VIDEO_HEIGHT;
            break;
        case LLAMA_VIDEO_MOCHI:
            *width = MOCHI_WIDTH;
            *height = MOCHI_HEIGHT;
            break;
        case LLAMA_VIDEO_LTX_VIDEO:
        case LLAMA_VIDEO_LTX2:
            *width = LTX_VIDEO_WIDTH;
            *height = LTX_VIDEO_HEIGHT;
            break;
        default:
            *width = ANIMATEDIFF_SD15_WIDTH;
            *height = ANIMATEDIFF_SD15_HEIGHT;
            break;
    }
}

int llama_video_diffusion_get_recommended_frames(enum llama_video_type type) {
    switch (type) {
        case LLAMA_VIDEO_ANIMATEDIFF_SD15:
        case LLAMA_VIDEO_ANIMATEDIFF_SDXL:
            return DEFAULT_FRAMES_ANIMATEDIFF;
        case LLAMA_VIDEO_SVD:
            return DEFAULT_FRAMES_SVD;
        case LLAMA_VIDEO_SVD_XT:
            return DEFAULT_FRAMES_SVD_XT;
        case LLAMA_VIDEO_COGVIDEO:
            return DEFAULT_FRAMES_COGVIDEO;
        case LLAMA_VIDEO_COGVIDEO15:
            return DEFAULT_FRAMES_COGVIDEO15;
        case LLAMA_VIDEO_WAN21:
            return DEFAULT_FRAMES_WAN21;
        case LLAMA_VIDEO_WAN22:
            return DEFAULT_FRAMES_WAN22;
        case LLAMA_VIDEO_HUNYUAN_VIDEO:
            return DEFAULT_FRAMES_HUNYUAN_VIDEO;
        case LLAMA_VIDEO_MOCHI:
            return DEFAULT_FRAMES_MOCHI;
        case LLAMA_VIDEO_LTX_VIDEO:
        case LLAMA_VIDEO_LTX2:
            return DEFAULT_FRAMES_LTX_VIDEO;
        default:
            return DEFAULT_FRAMES_ANIMATEDIFF;
    }
}

// LTX-2.5's video VAE temporal compression. The loaded model's own config is
// authoritative (see check_frames_for_ctx); this is the documented default used
// when no model is loaded yet, and it is the value every shipped LTX-2.5 conv
// VAE carries.
static constexpr int LTX2_DEFAULT_TEMPORAL_COMPRESSION = 8;

// Wan 2.1/2.2's causal 3D VAE compresses time by 4: F latent frames decode to
// 1 + 4*(F-1) pixel frames. The GGUF is the authority at render time (the
// decoder asks llama_vae_has_temporal_upsampling, which reads the
// decoder.up.{3,7}.time_conv tensors), but check_frames must be answerable with
// no model loaded -- the server validates a request before it loads anything --
// so this is the documented default, and it is what every shipped wan 2.1/2.2
// VAE conversion carries.
static constexpr int WAN_TEMPORAL_COMPRESSION = 4;

// Defined below, next to the other architecture predicates; declared here
// because check_frames needs it and check_frames must stay beside
// llama_video_diffusion_max_frames, whose ceiling it enforces.
static bool is_wan_video_model(enum llama_video_type type);

float llama_video_diffusion_wan_flow_shift(int width, int height) {
    return wan_flow_shift(width, height);
}

int llama_video_diffusion_max_frames(enum llama_video_type type) {
    // 128 for the single-pass architectures; LTX-2.5's own ceiling otherwise.
    // Kept next to check_frames so the ceiling this returns and the ceiling that
    // one enforces cannot drift apart.
    return type == LLAMA_VIDEO_LTX2 ? LTX2_MAX_RENDER_FRAMES : 128;
}

bool llama_video_diffusion_check_frames(enum llama_video_type type,
                                             int    temporal_compression,
                                             int    num_frames,
                                             char * err,
                                             size_t err_size) {
    if (err && err_size > 0) {
        err[0] = '\0';
    }

    if (num_frames < 1) {
        if (err && err_size > 0) {
            snprintf(err, err_size, "'frames' must be at least 1; %d is not.", num_frames);
        }
        return false;
    }

    // ── WAN HAS A GRID TOO, NOW THAT THE DECODER HONOURS IT ─────────────────
    //
    // Wan's VAE is a causal 3D autoencoder with temporal compression 4, and the
    // pipeline used to pretend it was 1 -- one latent frame per pixel frame,
    // each decoded as an independent T=1 clip. It therefore accepted any count,
    // and any count "worked" in the sense of returning that many frames. Now
    // that txt2vid converts N pixel frames to F = 1 + (N-1)/4 latent frames and
    // the decoder streams the causal cache, only counts on the 1 + 4*(F-1) grid
    // are producible, and a count off it must be refused HERE -- at the
    // validator the server calls before it loads a model -- rather than at the
    // end of a render.
    //
    // NOT ROUNDED. Same rule as LTX-2.5 below: a clip of a different length
    // than was asked for comes back with nothing to signal it.
    if (is_wan_video_model(type)) {
        // tc == 1 is a REAL ANSWER here, not "unspecified". A wan conversion
        // without the decoder.up.{3,7}.time_conv tensors decodes one pixel frame
        // per latent frame and can produce any count, and check_frames_for_ctx
        // passes 1 when the loaded VAE says so. Only 0 (or a negative) means
        // "no model loaded, use the documented default".
        const int tc = temporal_compression >= 1 ? temporal_compression
                                                 : WAN_TEMPORAL_COMPRESSION;
        if (tc <= 1 || (num_frames - 1) % tc == 0) {
            return true;
        }
        if (err && err_size > 0) {
            const int up   = 1 + ((num_frames - 1 + tc - 1) / tc) * tc;
            const int down = 1 + ((num_frames - 1) / tc) * tc;
            if (down >= 1 && down != up) {
                snprintf(err, err_size,
                         "Wan's VAE decodes %d*(F-1)+1 frames from F latent frames, so 'frames' "
                         "must be 1 plus a multiple of %d; %d is not. It is not rounded for you, "
                         "because a clip of a different length than was asked for would come back "
                         "with nothing to signal it. Try %d or %d.",
                         tc, tc, num_frames, down, up);
            } else {
                snprintf(err, err_size,
                         "Wan's VAE decodes %d*(F-1)+1 frames from F latent frames, so 'frames' "
                         "must be 1 plus a multiple of %d; %d is not. It is not rounded for you, "
                         "because a clip of a different length than was asked for would come back "
                         "with nothing to signal it. Try %d.",
                         tc, tc, num_frames, up);
            }
        }
        return false;
    }

    // Only LTX-2.5 and Wan refuse a frame count outright. Every other
    // architecture here generates whatever count it is handed, so inventing a
    // rule for them would reject requests that work today.
    if (type != LLAMA_VIDEO_LTX2) {
        return true;
    }

    const int tc = temporal_compression > 1 ? temporal_compression
                                            : LTX2_DEFAULT_TEMPORAL_COMPRESSION;

    // THE CEILING, checked HERE rather than in ltx2_txt2vid, because this is the
    // function the server validates with: reaching the refusal inside the render
    // would mean the request was accepted, a model was loaded, a prompt encoded,
    // and the caller got a 500 minutes later. See LTX2_MAX_RENDER_FRAMES for why
    // there is a ceiling at all. The grid rule is checked first so a request
    // that is both over-long and off-grid gets the more specific message.
    if ((num_frames - 1) % tc == 0 &&
        num_frames > llama_video_diffusion_max_frames(type)) {
        if (err && err_size > 0) {
            snprintf(err, err_size,
                     "'frames' is %d, past the %d-frame ceiling for one request (%d frames is "
                     "%.0f s at 24 fps). Long clips are generated as %d-frame segments and joined, "
                     "at roughly 16 minutes per segment on one host, so %d frames would occupy it "
                     "for about %.1f hours. Request a shorter clip, or several and join them.",
                     num_frames, LTX2_MAX_RENDER_FRAMES, LTX2_MAX_RENDER_FRAMES,
                     (double) LTX2_MAX_RENDER_FRAMES / 24.0, LTX2_LONG_SEGMENT_FRAMES,
                     num_frames, (double) num_frames / LTX2_LONG_SEGMENT_FRAMES * 16.0 / 60.0);
        }
        return false;
    }

    // THE AUDIO-GRID EXCLUSION IS GONE, BECAUSE THE DEFECT IT GATED IS FIXED.
    //
    // One third of the 1+8k counts -- those with k = (F-1)/8 satisfying
    // k % 3 == 1, 129 among them -- used to render to completion and then be
    // refused at the A/V duration check, so this validator excluded them up
    // front rather than spend four hours reaching a 500. That was a gate on a
    // real defect in `ltx2_audio_latent_frames_for`, which sized the audio
    // latent as round(seconds * rate/hop/Ac) and so ignored the (Ac-1) mel
    // frames the audio VAE's causal upsampling drops. It is now the inverse of
    // the emission it feeds; see the comment on that function. Swept over every
    // 1+8k count to 2881 the worst |video - audio| is 0.0183 s against a
    // 0.0417 s tolerance, so there is nothing left here to exclude and
    // excluding it would refuse counts that now mux.
    //
    // The end-of-render duration check in ltx2_txt2vid is KEPT. It is the net:
    // it is what caught this, and it is what would catch a genuine factor error
    // that no arithmetic here could anticipate.

    if ((num_frames - 1) % tc == 0) {
        return true;
    }

    if (err && err_size > 0) {
        // The same sentence ltx2_txt2vid used to log, delivered to the caller
        // who can act on it. `up` is the nearest valid count at or above the
        // request; `down` is the nearest at or below, when one exists.
        const int up   = 1 + ((num_frames - 1 + tc - 1) / tc) * tc;
        const int down = 1 + ((num_frames - 1) / tc) * tc;
        if (down >= 1 && down != up) {
            snprintf(err, err_size,
                     "LTX-2.5 decodes %d*(F-1)+1 frames from F latent frames, so 'frames' must be "
                     "1 plus a multiple of %d; %d is not. It is not rounded for you, because a "
                     "clip of a different length than was asked for would come back with nothing "
                     "to signal it. Try %d or %d.",
                     tc, tc, num_frames, down, up);
        } else {
            snprintf(err, err_size,
                     "LTX-2.5 decodes %d*(F-1)+1 frames from F latent frames, so 'frames' must be "
                     "1 plus a multiple of %d; %d is not. It is not rounded for you, because a "
                     "clip of a different length than was asked for would come back with nothing "
                     "to signal it. Try %d.",
                     tc, tc, num_frames, up);
        }
    }
    return false;
}

// THE ONE PLACE the loaded VAE is asked what its temporal compression is.
//
// Returns 0 for "no model loaded / nothing to ask", 1 for "a real answer, and
// it is 1" (a conversion with no time_conv), and >1 for a temporal VAE. Both
// the frame-grid rule and the clip-decode capacity rule turn on this number, so
// it is derived once rather than twice -- two callers asking the same VAE the
// same question by different routes is how they drift apart.
static int video_temporal_compression_for_ctx(const struct llama_video_ctx * ctx) {
    if (!ctx) {
        return 0;
    }
    if (ctx->params.type == LLAMA_VIDEO_LTX2 && ctx->ltx2) {
        // Ask the loaded VAE rather than assuming: a conversion with a
        // different temporal compression would make the documented default a
        // lie, and this check is the thing that has to be right.
        struct ltx2_vae * vvae = ltx2_video_vae_of(const_cast<struct ltx2_ctx *>(ctx->ltx2));
        const struct ltx2_vae_config * vc = vvae ? ltx2_vae_config_of(vvae) : nullptr;
        if (vc && vc->temporal_compression > 1) {
            return vc->temporal_compression;
        }
        return 0;
    }
    if (is_wan_video_model(ctx->params.type) && ctx->vae) {
        // ASK THE LOADED VAE, because the answer is 4 or 1 and the difference
        // is whether a count is refusable at all. A wan conversion WITHOUT the
        // decoder.up.{3,7}.time_conv tensors has no temporal upsampling: one
        // latent frame decodes to one pixel frame, txt2vid does no conversion,
        // and every count is producible. Refusing 30 frames there because the
        // documented default says 4 would reject a request that works.
        return llama_vae_has_temporal_upsampling(ctx->vae) ? WAN_TEMPORAL_COMPRESSION : 1;
    }
    return 0;
}

int llama_video_diffusion_temporal_compression_for_ctx(
        const struct llama_video_ctx * ctx) {
    return video_temporal_compression_for_ctx(ctx);
}

bool llama_video_diffusion_check_frame_grid_for_ctx(const struct llama_video_ctx * ctx,
                                                         int    num_frames,
                                                         char * err,
                                                         size_t err_size) {
    if (err && err_size > 0) {
        err[0] = '\0';
    }
    if (!ctx) {
        return true;
    }

    int tc = video_temporal_compression_for_ctx(ctx);
    if (is_wan_video_model(ctx->params.type) && tc == 1) {
        // (num_frames - 1) % 1 == 0 for every count, so this accepts
        // everything -- said explicitly rather than left to arithmetic.
        return true;
    }
    return llama_video_diffusion_check_frames(ctx->params.type, tc, num_frames, err, err_size);
}

bool llama_video_diffusion_check_frames_for_ctx(const struct llama_video_ctx * ctx,
                                                     int    num_frames,
                                                     char * err,
                                                     size_t err_size) {
    if (!llama_video_diffusion_check_frame_grid_for_ctx(ctx, num_frames, err, err_size)) {
        return false;
    }
    // ... AND THE CAPACITY RULE, which is the one that used to abort.
    //
    // The grid rule above is a property of the VAE; this one is a property of
    // the LOADED model's geometry (its latent channel count and the resolution
    // it renders at) crossed with the request. It is asked here so that the
    // enumeration behind GET /v1/videos/status offers counts that will actually
    // be accepted -- "valid" has to mean valid, or the client is back to
    // discovering the ceiling from a failure.
    //
    // AT THE MODEL'S DEFAULTS, AND THIS FUNCTION IS THEREFORE FOR ENUMERATION
    // ONLY. Phase 1 review F1: the request path called this, so every
    // over-budget frame count was refused at the model's default step count no
    // matter what the caller asked for -- 62 frames at 10 steps needs ~2.7 GiB
    // and fits, and was refused anyway, in a sentence naming "30 steps" that
    // the caller never sent. A request path must call
    // check_frame_grid_for_ctx and then check_capacity_for_ctx with its own
    // numbers; the two together are strictly more permissive here and strictly
    // more honest in the refusal.
    return llama_video_diffusion_check_capacity_for_ctx(ctx, num_frames, 0, 0, 0, -1.0f,
                                                             err, err_size);
}

// ── DEVICE ADMISSION FOR THE ARCHITECTURES THAT WERE NOT COSTED ────────────
//
// Phase 4, review finding 18: "the device check is inside `if (ctx->wan_dit &&
// ...)`, and their own comment says the others fall through permissively.
// CogVideoX, SVD and the plain U-Net video paths reach the forward pass with no
// device costing whatsoever." That was acceptable only because the Phase-3
// finding-2 guard turns the resulting backend OOM into a loud 500 rather than a
// silent 200 -- an honest failure after minutes of work is still a bad answer
// to a question we could have refused in milliseconds.
//
// The per-token costing generalises, but the CONSTANT does not, and it is not
// reused blindly:
//
//   * CogVideoX is a transformer, so it uses the same residency model as the
//     Wan DiT -- 12 F32 activation copies per token per unit of model width --
//     with ITS width and ITS 3D patch grid. Nothing is inherited but the
//     residency, which is a property of the block shape (norm, qkv, out, ffn
//     up, ffn down) that the two architectures genuinely share.
//
//   * SVD and the plain video U-Net are convolutional and have no tokens at
//     all, so a token constant would be meaningless. Their unit is the LATENT
//     CELL, and the residency is DERIVED from the model's own level ladder
//     rather than measured: a feature map loses three quarters of its area per
//     down-level while gaining channels by the model's `channel_mult`, so the
//     activation elements per latent cell are
//
//         sum_i  channel_mult[i] / 4^i     (times base channels)
//
//     which is ~1.81 for the standard [1,2,4,4] ladder. Three copies are
//     concurrently resident -- the down path is held for the skip connections
//     while the up path is built, plus one working copy inside the active
//     ResBlock -- giving ~5.4 x base_channels F32 elements per cell.
//
// NONE OF THESE IS A PROOF, for exactly the reason the Wan constant is not: the
// real graph depends on the kernels the backend chose. They are the same second
// line of defence, in front of the same loud-failure guard. What changes is
// that no video architecture now reaches a forward pass having been asked
// nothing at all about the device.
//
// Defined next to the structs they read; declared here because
// check_capacity_for_ctx sits above those definitions.
static bool video_cogvideo_backend_fits(const struct llama_cogvideo_dit_ctx * ctx,
                                        int latent_w, int latent_h, int num_frames,
                                        char * err, size_t err_size);
static bool video_svd_unet_backend_fits(const struct llama_svd_unet_ctx * ctx,
                                        int latent_w, int latent_h, int num_frames,
                                        char * err, size_t err_size);

// The activation residency of a U-Net, per latent cell, in bytes. `mult` may be
// NULL, in which case the standard Stable-Diffusion ladder [1,2,4,4] truncated
// to `n_levels` is assumed -- SVD's loader keeps a layer count but not the
// multipliers, and that ladder is what it builds.
size_t llama_video_unet_bytes_per_cell(int base_channels, const int * mult, int n_levels) {
    if (base_channels <= 0) base_channels = 320;   // SD/SVD base width
    if (n_levels      <= 0) n_levels      = 4;
    // Phase-4 review finding 2. The derived ladder is defined for any depth, so
    // 8 is a sane bound when we generate the multipliers ourselves. A CALLER'S
    // array is a different matter: `llama_unet_params::channel_mult` is
    // `int[4]`, so accepting `n_levels > 4` alongside a non-NULL `mult` reads
    // off the end of it. Unreachable today -- `n_down_blocks = 4` is the only
    // assignment in llama-unet.cpp -- but the clamp advertised a range the
    // array cannot serve, and the one caller that passes >4 levels passes NULL.
    if (mult && n_levels > LLAMA_UNET_MAX_LEVELS) n_levels = LLAMA_UNET_MAX_LEVELS;
    if (n_levels > 8)       n_levels      = 8;

    // Fixed point, x1024, so the ladder sum carries no floating error into a
    // size that a comparison depends on.
    uint64_t level_q10 = 0;
    for (int i = 0; i < n_levels; i++) {
        const int m = mult ? mult[i] : (i < 2 ? (1 << i) : 4);
        if (m <= 0) continue;
        level_q10 += ((uint64_t) m * 1024u) >> (2 * i);   // m / 4^i
    }
    if (level_q10 == 0) level_q10 = 1024;

    static constexpr uint64_t UNET_RESIDENT_COPIES = 3;   // down (held for skips) + up + working
    static constexpr uint64_t UNET_SLOT_BYTES      = 4;   // F32 compute activations

    return (size_t) (((uint64_t) base_channels * level_q10 * UNET_RESIDENT_COPIES *
                      UNET_SLOT_BYTES) >> 10);
}

// A convolutional video graph is costed over latent cells x frames: no
// patchification, and the temporal axis is a real axis rather than something
// flattened into width.
int64_t llama_video_unet_graph_cells(int latent_w, int latent_h, int num_frames) {
    if (latent_w <= 0 || latent_h <= 0 || num_frames <= 0) return 0;
    return (int64_t) latent_w * (int64_t) latent_h * (int64_t) num_frames;
}

// See the note at the injection site in llama_video_diffusion_denoise_step.
// Read fresh on every call rather than cached, so a test can arm and disarm it
// inside one process; the cost is one getenv per denoise step, against a step
// that runs a transformer.
bool llama_video_diffusion_forward_fault_armed(void) {
    const char * v = getenv("LLAMA_VIDEO_FAULT_FORWARD");
    return v != nullptr && strcmp(v, "fail") == 0;
}

// The largest count `type` can render at this geometry inside the pool budget.
// Monotone in frames -- the pool bound is linear in it -- so a downward scan
// from the request finds the boundary without solving the inequality, and stays
// correct if the bound ever grows a non-linear term.
static int video_largest_frames_within_budget(enum llama_video_type type,
                                              int width, int height, int steps, bool cfg,
                                              int ceiling) {
    const size_t budget = llama_video_diffusion_pool_budget_bytes();
    for (int n = ceiling; n >= 1; n--) {
        if (llama_video_diffusion_pool_bytes(type, width, height, n, steps, cfg) <= budget) {
            return n;
        }
    }
    return 0;
}

bool llama_video_diffusion_check_capacity(enum llama_video_type type,
                                               int    width,
                                               int    height,
                                               int    num_frames,
                                               int    steps,
                                               bool   cfg,
                                               char * err,
                                               size_t err_size) {
    if (err && err_size > 0) {
        err[0] = '\0';
    }

    // LTX-2.5 DOES NOT SHARE THIS POOL. It derives its own working context per
    // segment (see ltx2_txt2vid) and is bounded by segmenting rather than by a
    // single arena, so charging it against this budget would refuse counts it
    // renders fine. Its ceiling is `check_frames`'s, and that already ran.
    if (type == LLAMA_VIDEO_LTX2) {
        return true;
    }
    if (width <= 0 || height <= 0 || num_frames < 1) {
        return true;  // nothing to cost; other validators own these
    }

    const size_t need   = llama_video_diffusion_pool_bytes(type, width, height, num_frames,
                                                                steps, cfg);
    const size_t budget = llama_video_diffusion_pool_budget_bytes();
    if (need <= budget) {
        return true;
    }

    if (err && err_size > 0) {
        const int largest = video_largest_frames_within_budget(
                type, width, height, steps, cfg, num_frames > 1 ? num_frames - 1 : 1);
        const double need_gb   = (double) need   / (1024.0 * 1024.0 * 1024.0);
        const double budget_gb = (double) budget / (1024.0 * 1024.0 * 1024.0);
        if (largest >= 1) {
            // "LOWER THE STEP COUNT" IS GONE, BECAUSE IT IS NOW FALSE (review
            // 4.3). The pool is step-invariant since this phase, so that advice
            // could never change the outcome -- it was correct before the change
            // and became a remedy that provably does nothing. The step count is
            // still NAMED, because the caller sent it and a refusal that reports
            // different numbers from the ones it was given is its own defect.
            snprintf(err, err_size,
                     "%d frames at %dx%d (over %d steps) needs a %.2f GiB working pool, past this "
                     "host's %.2f GiB per-request budget. The largest count that fits at this "
                     "resolution is %d, at any step count. Ask for %d frames, lower the "
                     "resolution, or raise LLAMA_VIDEO_POOL_BUDGET_MB on the server.",
                     num_frames, width, height, steps, need_gb, budget_gb, largest, largest);
        } else {
            snprintf(err, err_size,
                     "%d frames at %dx%d (over %d steps) needs a %.2f GiB working pool, past this "
                     "host's %.2f GiB per-request budget, and NO frame count fits at this "
                     "resolution -- at any step count. Lower the resolution, or raise "
                     "LLAMA_VIDEO_POOL_BUDGET_MB on the server.",
                     num_frames, width, height, steps, need_gb, budget_gb);
        }
    }
    return false;
}

// See the LTX-2.5 branch of check_capacity_for_ctx for why this exists.
static bool video_ltx2_decode_admission(const struct llama_video_ctx * ctx,
                                        int width, int height, int num_frames, int tc,
                                        char * err, size_t err_size) {
    struct ltx2_vae * vvae = ltx2_video_vae_of(const_cast<struct ltx2_ctx *>(ctx->ltx2));
    const struct ltx2_vae_config * vc = vvae ? ltx2_vae_config_of(vvae) : nullptr;
    if (!vvae || !vc || vc->spatial_compression <= 0) {
        if (err && err_size > 0) {
            snprintf(err, err_size, "the loaded LTX-2.5 model has no video VAE to cost its decode with");
        }
        return false;
    }
    const int64_t Wl = width  / vc->spatial_compression;
    const int64_t Hl = height / vc->spatial_compression;
    const int64_t Tl = 1 + (int64_t) (num_frames - 1) / tc;
    const int64_t Ts = ltx2_vae_decode_slab_latent_frames(vvae, Tl);
    const int64_t slab_frames = (Ts - 1) * tc + 1;

    size_t slab = 0;
    if (!ltx2_vae_decode_slab_bytes(vvae, Wl, Hl, Ts, &slab)) {
        if (err && err_size > 0) {
            snprintf(err, err_size,
                     "could not size the LTX-2.5 decode of a %dx%d clip (latent %lldx%lld, "
                     "%lld-frame slab); refusing rather than guessing",
                     width, height, (long long) Wl, (long long) Hl, (long long) Ts);
        }
        return false;
    }

    const double gib = 1024.0 * 1024.0 * 1024.0;
    // Host-side regardless of device: two float tiles the loop holds at once,
    // and the RGB8 frames of the whole clip.
    const size_t host_tiles = 2 * (size_t) width * (size_t) height * 3 * (size_t) slab_frames * sizeof(float);
    const size_t host_clip  = (size_t) width * (size_t) height * 3 * (size_t) num_frames;
    const size_t host_need  = host_tiles + host_clip + 64ull * 1024 * 1024;
    const size_t host_budget = llama_video_diffusion_decode_budget_bytes();

    if (ltx2_vae_decode_would_run_on_device(vvae)) {
        size_t dev_free = 0, dev_total = 0;
        if (ggml_backend_dev_t dev = ltx2_pick_device()) {
            ggml_backend_dev_memory(dev, &dev_free, &dev_total);
        }
        if (dev_total > 0 && slab > dev_free) {
            // THE DEVICE IS SHORT, BUT THE HOST MAY NOT BE. The decoder falls
            // back to a host decode when the device cannot allocate a slab
            // (llama-ltx2-vae.cpp, 2026-09-14), so a device shortfall is
            // a slow render, not a failed one, whenever the host budget covers
            // the slab. Measured trigger: the DiT's compute buffers stay
            // resident after a render, so the SECOND shot of a film saw
            // 11.6 GiB free against a 12.5 GiB slab and was refused outright.
            if (slab + host_need <= host_budget) {
                fprintf(stderr, "%s: the compute device has %.1f GiB free and the LTX-2.5 decode "
                                "slab needs %.1f GiB; admitting because the host budget (%.1f GiB) "
                                "covers it, so the decode will run host-side if the device refuses\n",
                        __func__, (double) dev_free / gib, (double) slab / gib,
                        (double) host_budget / gib);
                return true;
            }
            if (err && err_size > 0) {
                snprintf(err, err_size,
                         "decoding a %dx%d clip through LTX-2.5's video VAE reserves %.1f GiB on "
                         "the compute device for each %lld-frame slab, and the device has %.1f GiB "
                         "free; the host fallback would need %.1f GiB and this host has %.1f GiB "
                         "available for it. THE FRAME COUNT IS NOT THE PROBLEM: the decoder holds "
                         "one slab at a time, so %d frames costs what any count above %lld costs at "
                         "this resolution. Lower the resolution, free the device, or raise "
                         "LLAMA_VIDEO_DECODE_BUDGET_MB on a host with the memory.",
                         width, height, (double) slab / gib, (long long) slab_frames,
                         (double) dev_free / gib, (double) (slab + host_need) / gib,
                         (double) host_budget / gib, num_frames, (long long) slab_frames);
            }
            return false;
        }
        if (host_need > host_budget) {
            if (err && err_size > 0) {
                snprintf(err, err_size,
                         "assembling a %dx%d x %d-frame clip needs about %.1f GiB of host memory "
                         "(two %lld-frame float tiles plus the RGB8 clip), past the %.1f GiB this "
                         "host has available for it. Ask for fewer frames, lower the resolution, "
                         "or raise LLAMA_VIDEO_DECODE_BUDGET_MB on a host with the memory.",
                         width, height, num_frames, (double) host_need / gib,
                         (long long) slab_frames, (double) host_budget / gib);
            }
            return false;
        }
        return true;
    }

    const size_t need = slab + host_need;
    if (need > host_budget) {
        if (err && err_size > 0) {
            snprintf(err, err_size,
                     "decoding a %dx%d clip through LTX-2.5's video VAE on the host needs about "
                     "%.1f GiB (%.1f GiB of it the decoder's %lld-frame slab), past the %.1f GiB "
                     "this host has available for it. The slab does not grow with the clip, so "
                     "any count above %lld frames costs the same at this resolution: lower the "
                     "resolution, or raise LLAMA_VIDEO_DECODE_BUDGET_MB on a host with the "
                     "memory to back it.",
                     width, height, (double) need / gib, (double) slab / gib,
                     (long long) slab_frames, (double) host_budget / gib, (long long) slab_frames);
        }
        return false;
    }
    return true;
}

bool llama_video_diffusion_check_capacity_for_ctx(const struct llama_video_ctx * ctx,
                                                       int    num_frames,
                                                       int    width,
                                                       int    height,
                                                       int    steps,
                                                       float  cfg_scale,
                                                       char * err,
                                                       size_t err_size) {
    if (err && err_size > 0) {
        err[0] = '\0';
    }
    if (!ctx) {
        return true;
    }
    // ASK THE LOADED MODEL for anything the caller did not pin down, the same
    // way check_frames_for_ctx asks its VAE for the temporal compression: the
    // resolution a video context renders at is fixed at load time, so a
    // hardcoded 512x512 here would cost the wrong render.
    if (width <= 0 || height <= 0) {
        width  = ctx->params.width;
        height = ctx->params.height;
    }
    if (steps <= 0) {
        steps = ctx->params.default_steps;
    }
    // `<= 0`, NOT `< 0`, BECAUSE THAT IS THE RULE THE RENDER USES.
    //
    // Phase 1 review F5. The four legacy entry points all substitute the model
    // default when `cfg_scale <= 0` (see txt2vid/img2vid/vid2vid), and this
    // substituted only on a strictly negative value. The server's handler
    // defaults an omitted `cfg_scale` to 0.0f -- which is neither -- so
    // admission costed the render WITHOUT guidance (4*L per step) while the
    // library then rendered it WITH (5*L per step), under-counting by steps*L
    // on every request that left the field out.
    //
    // Not a crash: the arena is sized at render time from the corrected value,
    // and an over-budget result is a nullptr and a 500. But it turns an honest,
    // actionable 400 into an opaque "Video generation failed" in exactly the
    // band between the two costings.
    //
    // The review recorded this as masked by F1's stricter default-steps check,
    // which refused those requests earlier for the wrong reason. Fixing F1
    // unmasks it, so the two must land together: verified live at
    // `frames=62, steps=30`, which reached the render and 500'd before this.
    if (cfg_scale <= 0.0f) {
        cfg_scale = ctx->params.default_cfg_scale;
    }
    if (!llama_video_diffusion_check_capacity(ctx->params.type, width, height, num_frames,
                                                   steps, cfg_scale > 1.0f, err, err_size)) {
        return false;
    }

    // ── AND THE CLIP DECODE, WHICH THE ARENA CHECK ABOVE CANNOT SEE ────────
    //
    // Review finding F1. `check_capacity` costs the arena this file owns; a
    // temporal clip decode's dominant allocation is the VAE's own per-chunk
    // gallocr buffer, which is a different allocator and was never costed. At
    // 832x480 that is 18.6 GiB measured against a ~2.8 GiB arena estimate, so
    // the request was admitted and the refusal -- a real one,
    // `ggml_gallocr_new` is return-checked -- arrived minutes later from inside
    // the render instead of in milliseconds at admission.
    //
    // FRAME COUNT IS NOT THE AXIS HERE, and saying so is the point of the
    // separate message. One chunk is live at a time, so the peak is set by
    // W*H alone: a 125-frame clip costs exactly what a 5-frame one costs.
    // Advising "ask for fewer frames" -- which is what every other refusal in
    // this file advises -- would be advice that provably cannot work.
    const int tc = video_temporal_compression_for_ctx(ctx);
    if (tc > 1 && ctx->params.type == LLAMA_VIDEO_LTX2 && ctx->ltx2) {
        // LTX-2.5 IS COSTED BY ITS OWN DECODER, NOT BY WAN'S CONSTANTS.
        //
        // The per-pixel figures below were measured on Wan 2.1's causal VAE and
        // said 18.5 GiB for any 768x512 clip longer than one frame; the LTX-2.5
        // conv decoder's 5-latent-frame tile at that size reserves ~12 GiB (the
        // tiling comment in llama-ltx2-vae.cpp: ~0.38 GiB per output
        // frame). On 2026-09-14 the 60%-of-MemAvailable host budget on the
        // CUDA box fell to 16.2 GiB once the Q8 DiT was resident, the Wan
        // number no longer fit, and /v1/videos/models/status enumerated
        // `valid: [1]` for a model that had rendered 489 frames the day before.
        //
        // So the decoder is asked: it builds the slab graph it would run and
        // reports the allocator's reservation (ltx2_vae_decode_slab_bytes),
        // and the answer is charged to the memory the decode will use -- the
        // device when the VAE stage runs there, the host when it is pinned to
        // the CPU (LLAMA_LTX2_CPU_STAGES=vae) or there is no device. The
        // frame slabs the tiling loop holds (two tiles of float pixels) and the
        // RGB8 clip are host memory either way.
        if (!video_ltx2_decode_admission(ctx, width, height, num_frames, tc, err, err_size)) {
            return false;
        }
    } else if (tc > 1) {
        const size_t graph = llama_video_diffusion_decode_graph_bytes(width, height,
                                                                           num_frames, tc);
        const size_t clip  = llama_video_diffusion_decode_clip_bytes(ctx->params.type,
                                                                          width, height,
                                                                          num_frames, tc);
        const size_t need   = graph + clip;
        const size_t budget = llama_video_diffusion_decode_budget_bytes();
        if (need > budget) {
            if (err && err_size > 0) {
                snprintf(err, err_size,
                         "decoding a %dx%d clip through this model's temporal VAE needs about "
                         "%.1f GiB of host memory (%.1f GiB of it the decoder's per-chunk graph "
                         "buffer), past the %.1f GiB this host has available for it. THE FRAME "
                         "COUNT IS NOT THE PROBLEM: the decoder holds one chunk at a time, so "
                         "%d frames costs exactly what any other count costs at this resolution. "
                         "Lower the resolution, or raise LLAMA_VIDEO_DECODE_BUDGET_MB on a "
                         "host with the memory to back it.",
                         width, height,
                         (double) need   / (1024.0 * 1024.0 * 1024.0),
                         (double) graph  / (1024.0 * 1024.0 * 1024.0),
                         (double) budget / (1024.0 * 1024.0 * 1024.0),
                         num_frames);
            }
            return false;
        }
    }

    // ── AND THE DEVICE, NOT ONLY THE HOST ARENA ────────────────────────────
    //
    // Phase 3 review, the merge blocker. The check above costs the HOST working
    // arena, and until now nothing costed the DEVICE graph buffer -- so Wan 2.1
    // at 832x480 x 100 frames passed on 1.234 GiB against an 8 GiB budget and
    // then asked Vulkan for 11 GB, forty times, once per forward pass.
    //
    // The two constraints had been decoupled: `pool_bytes` said yes to clip
    // lengths the DiT backend cannot execute and nothing between them said no.
    // Removing the `steps` term from the arena removed, accidentally, the only
    // thing that had been refusing those requests.
    //
    // Asked of the LOADED component so it reflects THIS host's device rather
    // than a constant.
    //
    // PHASE 4, REVIEW FINDING 18: this used to be `if (ctx->wan_dit)` and
    // nothing else, so CogVideoX, SVD and the plain U-Net video paths reached
    // the forward pass with no device costing at all. Every DiT/U-Net video
    // path is now admitted, each against a cost derived for its own
    // architecture (see llama_video_unet_bytes_per_cell and the note above it).
    // LTX-2.5 is deliberately still absent: it segments rather than building
    // one graph over the whole clip, and is bounded by that construction.
    //
    // PHASE 5, PHASE-4 REVIEW FINDING 1: and the architecture must have DECIDED
    // which of those costs it pays. The per-arch branches below dispatch on
    // which component the loader populated, which is right for the render but
    // silent about an architecture nobody costed -- exactly the gap the review
    // named ("it cannot detect an arch that forgets to cost itself"). The
    // declaration table is consulted here so the omission is a loud refusal on
    // this host rather than a forward pass that asked the device nothing.
    if (llama_video_device_cost_family(ctx->params.type) ==
        LLAMA_VIDEO_COST_UNCLASSIFIED) {
        if (err && err_size > 0) {
            snprintf(err, err_size,
                     "video architecture '%s' declares no device cost family, so nothing can "
                     "say whether this geometry fits the compute device. This is a build "
                     "defect, not a request problem: add the architecture to "
                     "llama_video_device_cost_family and give it a cost derivation.",
                     llama_video_type_name(ctx->params.type));
        }
        return false;
    }

    if (width > 0 && height > 0) {
        const int lw = width  / VAE_DOWNSCALE_FACTOR;
        const int lh = height / VAE_DOWNSCALE_FACTOR;

        if (ctx->wan_dit) {
            const int64_t tokens =
                llama_dit_video_tokens(ctx->wan_dit, lw, lh, num_frames);
            if (!llama_dit_backend_can_fit(ctx->wan_dit, tokens, err, err_size)) {
                return false;
            }
        }
        if (ctx->cogvideo_dit) {
            // Two checks, and they ask different questions on purpose. The
            // first is "does the DiT graph fit on the DEVICE it will run on";
            // the second is review finding 6 -- "do the CogVideoX terms fit
            // TOGETHER", which no check asked before, so a request under every
            // individual ceiling could still exhaust the host.
            if (!video_cogvideo_backend_fits(ctx->cogvideo_dit, lw, lh, num_frames,
                                             err, err_size)) {
                return false;
            }
            // The VAE argument is NULL here because this entry point does not
            // load one (see the refusal below); the composition is still worth
            // making, because it charges the DiT WEIGHTS -- 4.1 GiB the device
            // check never counted -- against the same budget as the graph.
            // `num_frames` is passed exactly as the check above passes it; the
            // latent-vs-output units question is review finding 10 and is
            // deliberately not changed here, so the two refusals cannot
            // disagree about the geometry they costed.
            if (!llama_cogvideo_admit(ctx->cogvideo_dit, nullptr, lw, lh, num_frames,
                                           0, err, err_size)) {
                return false;
            }
        }
        if (ctx->svd_unet &&
            !video_svd_unet_backend_fits(ctx->svd_unet, lw, lh, num_frames,
                                         err, err_size)) {
            return false;
        }
        if (ctx->unet) {
            // AnimateDiff and the plain video U-Net. The motion module rides on
            // the same activations, so the base U-Net cost is the bound.
            const struct llama_unet_params up =
                llama_unet_get_params(ctx->unet);
            const size_t per_cell = llama_video_unet_bytes_per_cell(
                    up.model_channels, up.channel_mult,
                    up.n_down_blocks > 0 ? up.n_down_blocks : 4);
            const int64_t cells = llama_video_unet_graph_cells(lw, lh, num_frames);
            char what[96];
            snprintf(what, sizeof(what), "a %lld-cell video U-Net graph",
                     (long long) cells);
            if (!llama_graph_backend_fits(llama_unet_get_backend(ctx->unet),
                                               (size_t) cells * per_cell, what,
                                               err, err_size)) {
                return false;
            }
        }
    }
    return true;
}

bool llama_video_diffusion_ltx2_img2vid_refused(const struct llama_video_ctx * ctx,
                                                     char * err, size_t err_size) {
    if (err && err_size > 0) { err[0] = '\0'; }
    if (!ctx || ctx->params.type != LLAMA_VIDEO_LTX2) { return false; }

    // ONE PREDICATE, TWO CALLERS, SO THEY CANNOT DRIFT -- the same shape
    // check_frames_for_ctx has. The generation path below calls this rather than
    // re-testing the environment variable, so a test that asserts this refuses
    // is asserting the thing the render actually consults, not a copy of it.
    const char * cond_env = getenv("LLAMA_LTX2_COND_MODE");
    if (cond_env && strcmp(cond_env, "pin") == 0) {
        if (err && err_size > 0) {
            snprintf(err, err_size,
                     "LLAMA_LTX2_COND_MODE=pin cannot be combined with an image. The image "
                     "path pins ONE clean latent frame and tells the model it is at timestep 0; "
                     "the RePaint pin re-noises the pinned region to the current sigma instead, "
                     "which is a different mechanism that has never been validated with an image "
                     "condition. Refusing rather than rendering a clip that silently ignores the "
                     "image.");
        }
        return true;
    }
    return false;
}

float llama_video_diffusion_ltx2_last_cond_residual(const struct llama_video_ctx * ctx) {
    return ctx ? ctx->ltx2_last_cond_residual : -1.0f;
}

void llama_video_diffusion_frame_size(const struct llama_video_ctx * ctx,
                                           int * width, int * height) {
    if (width)  { *width  = 0; }
    if (height) { *height = 0; }
    if (!ctx)   { return; }
    // The CONTEXT's own resolution, not the type's recommendation. They agree
    // today, but the caller of this is a 400 that names a size for the user to
    // retype, and naming a size the loaded model does not actually render would
    // be worse than not answering.
    if (width)  { *width  = ctx->params.width;  }
    if (height) { *height = ctx->params.height; }
}

int llama_video_diffusion_set_frame_size_override(
    struct llama_video_ctx * ctx, int width, int height) {
    if (!ctx) { return -1; }
    if (width == 0 && height == 0) {
        // THE CLEAR PATH, used by the server's RAII guard after every staged
        // render. Written before validation so 0,0 -- which would fail the
        // checks below -- still means "clear", never "stage nothing".
        ctx->frame_override_w = 0;
        ctx->frame_override_h = 0;
        return 0;
    }
    if (ctx->params.type != LLAMA_VIDEO_LTX2 || !ctx->ltx2) {
        // The Wan/SVD/Hunyuan/Mochi/AnimateDiff paths take their geometry from
        // the model defaults or the conditioning image and cannot honor an
        // override; the handler refuses `size` for those before staging.
        return -2;
    }
    // The 4096 ceiling matches llama_ltx2_geometry_override (the load-time
    // env path) -- the largest geometry the render was ever validated against.
    // The positive and divisibility checks mirror what ltx2_txt2vid refuses, so
    // a caller that stages an unusable value learns it here rather than from a
    // nullptr render minutes later.
    if (width <= 0 || height <= 0 || width > 4096 || height > 4096) { return -3; }
    const struct ltx2_vae * vvae = ltx2_video_vae_of(ctx->ltx2);
    const struct ltx2_vae_config * vc = vvae ? ltx2_vae_config_of(vvae) : nullptr;
    const int S = vc ? vc->spatial_compression : 32;
    if (width % S != 0 || height % S != 0) { return -3; }
    ctx->frame_override_w = width;
    ctx->frame_override_h = height;
    fprintf(stderr, "%s: staged per-request frame size %dx%d\n", __func__, width, height);
    return 0;
}

int llama_video_diffusion_carry_size(const struct llama_video_ctx * ctx,
                                          int * width, int * height) {
    if (width)  { *width  = 0; }
    if (height) { *height = 0; }
    if (!ctx || !ctx->ltx2 || ctx->carry_v.empty()) { return -1; }
    if (width)  { *width  = ctx->carry_w; }
    if (height) { *height = ctx->carry_h; }
    return 0;
}

bool llama_video_diffusion_is_ready(const struct llama_video_ctx * ctx) {
    if (!ctx) return false;
    return ctx->is_ready;
}

void llama_video_diffusion_cancel(struct llama_video_ctx * ctx) {
    if (ctx) {
        ctx->cancel_requested->store(true);
    }
}

void llama_video_diffusion_set_progress_callback(
    struct llama_video_ctx * ctx,
    llama_video_progress_callback callback,
    void * user_data
) {
    if (!ctx) return;
    ctx->progress_callback = callback;
    ctx->progress_callback_user_data = user_data;
}

//
// Memory optimization configuration
//

void llama_video_diffusion_set_memory_params(
    struct llama_video_ctx * ctx,
    struct llama_memory_params params
) {
    if (!ctx) return;
    ctx->memory_params = params;
    ctx->params.memory = params;
}

struct llama_memory_params llama_video_diffusion_get_memory_params(
    const struct llama_video_ctx * ctx
) {
    if (!ctx) {
        return llama_memory_default_params();
    }
    return ctx->memory_params;
}

size_t llama_video_diffusion_estimate_vram(
    const struct llama_video_ctx * ctx,
    int width,
    int height,
    int num_frames
) {
    if (!ctx) return 0;

    // Estimate VRAM based on:
    // 1. Latent tensor size (including all frames)
    // 2. U-Net activations
    // 3. VAE decode memory
    // 4. Text embeddings
    // 5. Temporal attention overhead

    int latent_width = width / VAE_DOWNSCALE_FACTOR;
    int latent_height = height / VAE_DOWNSCALE_FACTOR;

    // Latent tensor: 4 channels * num_frames, float32
    size_t latent_size = latent_width * latent_height * LATENT_CHANNELS * num_frames * sizeof(float);

    // U-Net peak activation estimate (per frame)
    size_t unet_estimate = latent_width * latent_height * 320 * sizeof(float) * 8;

    // VAE decode: per frame
    size_t vae_decode_estimate = 0;
    if (!ctx->memory_params.vae_tile_size) {
        vae_decode_estimate = width * height * 512 * sizeof(float);
    } else {
        int tile = ctx->memory_params.vae_tile_size;
        vae_decode_estimate = tile * tile * 512 * sizeof(float);
    }

    // Text embeddings (shared across frames)
    size_t text_embed_size = 77 * 768 * sizeof(float) * 2;

    // Temporal attention overhead: attention across frames
    size_t temporal_attn_size = latent_width * latent_height * num_frames * num_frames * sizeof(float);

    // Apply attention slicing reduction if enabled
    if (ctx->memory_params.attention_slices > 1) {
        unet_estimate = unet_estimate / ctx->memory_params.attention_slices;
        temporal_attn_size = temporal_attn_size / ctx->memory_params.attention_slices;
    }

    return latent_size + unet_estimate + vae_decode_estimate + text_embed_size + temporal_attn_size;
}

struct llama_memory_params llama_video_diffusion_auto_memory_config(
    const struct llama_video_ctx * ctx,
    int width,
    int height,
    int num_frames,
    size_t available_vram_mb
) {
    if (!ctx) {
        return llama_memory_default_params();
    }

    // Convert to bytes
    size_t available_bytes = available_vram_mb * 1024 * 1024;

    // Estimate memory needed without optimizations
    struct llama_memory_params test_params = llama_memory_default_params();

    // Create a temporary copy of context to test
    struct llama_video_ctx test_ctx = *ctx;
    test_ctx.memory_params = test_params;

    size_t estimated = llama_video_diffusion_estimate_vram(&test_ctx, width, height, num_frames);

    // Video generation typically needs more aggressive optimization
    // due to temporal dimension

    // If we have plenty of memory, use defaults
    if (available_bytes > estimated * 1.3) {
        return llama_memory_default_params();
    }

    // If we need some optimization
    if (available_bytes > estimated * 0.5) {
        return llama_memory_medium_vram_params();
    }

    // If we need aggressive optimization
    if (available_bytes > estimated * 0.25) {
        return llama_memory_low_vram_params();
    }

    // If we need CPU offloading
    return llama_memory_cpu_offload_params();
}

//
// Internal helpers
//

// Validate dimensions for video generation
static bool validate_video_dimensions(int width, int height, int num_frames) {
    return width > 0 && height > 0 && num_frames > 0 &&
           width % VAE_DOWNSCALE_FACTOR == 0 &&
           height % VAE_DOWNSCALE_FACTOR == 0;
}

// Get latent scaling factor for model type
static float get_video_latent_scaling_factor(enum llama_video_type type) {
    switch (type) {
        case LLAMA_VIDEO_ANIMATEDIFF_SDXL:
            return LATENT_SCALING_FACTOR_SDXL;
        case LLAMA_VIDEO_SVD:
        case LLAMA_VIDEO_SVD_XT:
            return LATENT_SCALING_FACTOR_SVD;
        case LLAMA_VIDEO_WAN21:
        case LLAMA_VIDEO_WAN22:
        case LLAMA_VIDEO_HUNYUAN_VIDEO:
        case LLAMA_VIDEO_MOCHI:
        case LLAMA_VIDEO_LTX_VIDEO:
        case LLAMA_VIDEO_LTX2:
            return LATENT_SCALING_FACTOR_WAN;
        case LLAMA_VIDEO_COGVIDEO:
        case LLAMA_VIDEO_COGVIDEO15:
            // WRONG FOR CogVideoX-2b, recorded rather than silently changed.
            // The real THUDM/CogVideoX-2b `vae/config.json` (revision
            // 1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01)
            // says `scaling_factor: 1.15258426`; 0.7 is the 5B figure. It is
            // left alone because the constant is per-CHECKPOINT, not per-enum,
            // and one enum value covers both -- swapping one wrong constant for
            // another wrong constant is not a fix. The right shape is to read
            // it from the GGUF, which needs a converter that does not exist
            // yet. Unreachable today in any case: the CogVideoX loader refuses
            // (see llama_cogvideo_dit_load).
            return 0.7f;
        default:
            return LATENT_SCALING_FACTOR_SD;
    }
}

// Get latent channel count for model type
static int get_video_latent_channels(enum llama_video_type type) {
    switch (type) {
        case LLAMA_VIDEO_WAN21:
        case LLAMA_VIDEO_WAN22:
        case LLAMA_VIDEO_HUNYUAN_VIDEO:
        case LLAMA_VIDEO_COGVIDEO:
        case LLAMA_VIDEO_COGVIDEO15:
        case LLAMA_VIDEO_LTX_VIDEO:
        case LLAMA_VIDEO_LTX2:
            return LATENT_CHANNELS_WAN;  // 16 channels
        case LLAMA_VIDEO_MOCHI:
            return 12;  // Mochi uses 12 latent channels
        default:
            return LATENT_CHANNELS;
    }
}

//
// THE WORKING-POOL BOUND FOR THE LEGACY (non-LTX-2.5) VIDEO ENTRY POINTS
//
// An UPPER BOUND, enumerated from the code rather than measured, because the
// consequence of under-counting is `abort()` and the consequence of
// over-counting is some untouched address space. Every tensor the legacy
// txt2vid / img2vid / vid2vid / interpolate paths put into the ONE
// `no_alloc = false` generation context is counted here:
//
//   L = latent bytes = (W/8) * (H/8) * C * frames * 4
//
//   * initial noise                                        1 * L
//   * per denoise step, in llama_video_diffusion_denoise_step:
//       - `output`                                         1 * L
//       - `lat_4d` (Wan's [W,H,C,T] -> [W*T,H,C,1] copy)   1 * L
//       - `cond_pred`   (llama_dit_forward's result)  1 * L
//       - `uncond_pred` (second CFG pass; CFG only)        1 * L
//     plus `prev_latents` in the caller's loop             1 * L
//     => steps * (cfg ? 5 : 4) * L
//   * decode, per frame: `frame_latent` (L/frames) and the VAE's result
//     (W*H*3*4). Over all frames: L + frames*W*H*12.
//
// The text encoders also allocate into this context (a T5-XXL hidden state is
// n_embd x seq x 4 <= 8 MiB, and the cond/uncond pad copies double it), and
// ggml charges an object header per tensor. TEXT_AND_OVERHEAD covers both with
// an order of magnitude to spare rather than tracking each encoder's internals,
// which vary by architecture.
//
// SAFETY_NUMERATOR/DENOMINATOR is the margin on the enumeration itself. It is
// not decoration: the audit's crash needed ~1.03 GiB where this enumeration
// accounts for ~0.87 GiB, so something in the encoder or the allocator's
// padding is unaccounted for, and a bound that is only just large enough is not
// a bound. Doubling it is cheap -- this is host RAM, allocated lazily by the
// kernel -- and it is what makes "no request can reach abort()" a property of
// the arithmetic rather than a hope.
static constexpr size_t VIDEO_POOL_TEXT_AND_OVERHEAD = 256ULL * 1024 * 1024;
static constexpr size_t VIDEO_POOL_SAFETY_NUM = 2;
static constexpr size_t VIDEO_POOL_SAFETY_DEN = 1;

//
// ── PHASE 3: THE ARENA IS SCOPED, SO THE PEAK NO LONGER SCALES WITH `steps` ──
//
// Phase 1 sized ONE arena for the WHOLE render and made it big enough. That is
// why the bound above carried a `steps *` term, why a long Wan clip was refused
// rather than rendered, and why the "no request reaches abort()" guarantee was
// a 2.1x margin on an enumeration rather than a property of the code.
//
// The plan's fix (a) is "port the LTX-2.5 gallocr treatment to the Wan path".
// The literal port is not available here and it is worth saying why rather than
// pretending otherwise: `ggml_gallocr` allocates the tensors OF A GRAPH, and
// the legacy video pipeline has no graph. `grep -c 'ggml_graph\|ggml_build_forward'`
// over this file is 0. Every step is eager -- raw `float *` loops over `->data`
// interleaved with calls out to llama_dit_forward / llama_vae_decode,
// each of which already builds and gallocr-allocates its OWN graph internally
// (llama-dit.cpp:8642-8768) and hands back one data-backed result.
//
// So the tensors sitting in this arena are not graph nodes a gallocr could
// assign; they are the eager scratch BETWEEN those calls. What gallocr would
// have bought is buffer REUSE, and the reason there was none is structural and
// simpler than allocation strategy: one `ggml_context` was held open across the
// entire denoise loop and the entire decode loop, and a data-backed ggml context
// never reuses or frees anything before `ggml_free`. Step 40's scratch sat next
// to step 1's for no reason other than sharing a context.
//
// The fix is therefore to scope the contexts to the work:
//
//   * PERSISTENT arena -- lives for the render. Holds only what must survive a
//     step: the latents, the text/uncond embeddings, the conditioning. O(L).
//   * STEP arena -- created and freed inside each denoise iteration. Holds that
//     step's `output`, `lat_4d`, `cond_pred`, `uncond_pred`, `prev_latents`.
//     O(L), and the SAME O(L) for step 1 and step 400.
//   * DECODE arena -- created and freed per frame. Holds one frame's latent and
//     one frame's decoded pixels. O(L/frames + W*H*3).
//
// Peak = persistent + max(step, decode), which is what this function now
// returns. `steps` is retained in the signature -- callers pass it, the refusal
// text still reports the geometry it was asked about, and the ABI is public --
// but it no longer moves the answer, and `video_pool_bytes_is_step_invariant()`
// exists so a test can assert that rather than infer it.
//
// This is the memory behaviour the plan wanted from the port, reached by the
// route the code actually allows.
//
size_t llama_video_diffusion_persistent_bytes(enum llama_video_type type,
                                                   int width, int height, int num_frames) {
    if (width <= 0 || height <= 0 || num_frames <= 0) {
        return VIDEO_POOL_TEXT_AND_OVERHEAD;
    }
    const size_t lw = (size_t) (width  / VAE_DOWNSCALE_FACTOR);
    const size_t lh = (size_t) (height / VAE_DOWNSCALE_FACTOR);
    const size_t c  = (size_t) get_video_latent_channels(type);
    const size_t f  = (size_t) num_frames;
    const size_t L  = lw * lh * c * f * sizeof(float);

    // latents + one working copy + the img2vid/vid2vid conditioning copy, plus
    // the text encoders' hidden states and ggml's per-tensor object headers.
    return 3 * L + VIDEO_POOL_TEXT_AND_OVERHEAD;
}

size_t llama_video_diffusion_step_bytes(enum llama_video_type type,
                                             int width, int height, int num_frames, bool cfg) {
    if (width <= 0 || height <= 0 || num_frames <= 0) {
        return VIDEO_POOL_TEXT_AND_OVERHEAD;
    }
    const size_t lw = (size_t) (width  / VAE_DOWNSCALE_FACTOR);
    const size_t lh = (size_t) (height / VAE_DOWNSCALE_FACTOR);
    const size_t c  = (size_t) get_video_latent_channels(type);
    const size_t f  = (size_t) num_frames;
    const size_t L  = lw * lh * c * f * sizeof(float);

    // output + lat_4d + cond_pred (+ uncond_pred under CFG) + prev_latents
    // + the c_in-scaled model input, doubled for the same reason the whole-render
    // bound was: the enumeration is of THIS file's tensors, and the DiT's
    // returned result lands here too.
    //
    // The scaled input is counted UNCONDITIONALLY even though only the
    // EULER-scheme architectures allocate it (see the c_in block in
    // denoise_step). Budgeting it on the scheduler type would make the number
    // the server admits a request against depend on a choice made after
    // admission, and an arena that is one latent short is an abort, not a
    // refusal. One latent of slack for the flow-match paths is the cheap side of
    // that trade.
    const size_t raw = (cfg ? 6u : 5u) * L + VIDEO_POOL_TEXT_AND_OVERHEAD;
    size_t sized = raw / VIDEO_POOL_SAFETY_DEN * VIDEO_POOL_SAFETY_NUM;
    if (sized < raw) sized = raw;  // overflow guard
    return sized;
}

size_t llama_video_diffusion_decode_bytes(enum llama_video_type type,
                                               int width, int height) {
    if (width <= 0 || height <= 0) {
        return VIDEO_POOL_TEXT_AND_OVERHEAD;
    }
    const size_t lw = (size_t) (width  / VAE_DOWNSCALE_FACTOR);
    const size_t lh = (size_t) (height / VAE_DOWNSCALE_FACTOR);
    const size_t c  = (size_t) get_video_latent_channels(type);

    // ONE frame's latent and ONE frame's decoded pixels, plus the VAE decoder's
    // own intermediates, which land in the arena the caller hands it.
    const size_t one_latent = lw * lh * c * sizeof(float);
    const size_t one_pixels = (size_t) width * (size_t) height * 3 * sizeof(float);
    const size_t raw = one_latent + one_pixels + VIDEO_POOL_TEXT_AND_OVERHEAD;
    size_t sized = raw / VIDEO_POOL_SAFETY_DEN * VIDEO_POOL_SAFETY_NUM;
    if (sized < raw) sized = raw;
    return sized;
}

// ── THE CLIP DECODE'S TWO COSTS, WHICH ARE NOT THE ARENA ABOVE ──────────────
//
// Review finding F1. `decode_bytes` models ONE frame, and stays correct for the
// per-frame loop that every non-temporal path still takes -- its two internal
// callers want exactly that. But a wan clip decode is a different shape of
// allocation in a different allocator, and admission was costing it with the
// one-frame number: ~2.8 GiB estimated against an 18.6 GiB reality at 832x480,
// a 6.6x under-report. The two costs are:
//
//   1. THE ARENA (`decode_clip_bytes`) -- the whole clip's latent and the whole
//      clip's pixels, which `decode_latents_temporal`'s video_scope takes in one
//      piece because the causal cache makes frame f depend on frame f-1. This
//      one DOES scale with the frame count.
//
//   2. THE VAE'S OWN GRAPH BUFFER (`decode_graph_bytes`) -- the per-chunk
//      `ggml_gallocr` buffer inside `vae_decode_3d_chunk`. This is NOT in the
//      arena at all, which is why the arena estimate never saw it, and it is
//      the dominant term by an order of magnitude.
//
// WHY THIS IS NOT FOLDED INTO `pool_bytes`. The pool budget (8 GiB default) is
// a policy about how much ARENA one request may take, and 832x480 wan -- the
// geometry this fleet actually renders and has validated -- needs 18.6 GiB of
// graph buffer. Adding the graph buffer to the arena total would refuse the
// shipped capability on every host, which is a worse defect than the one being
// fixed. They are two different resources with two different budgets, and
// conflating them is what would turn an honest refusal back into a wrong one.
//
// ── WHERE THE CONSTANTS COME FROM: MEASURED, NOT DERIVED ────────────────────
//
// `ggml_gallocr_get_buffer_size` after the chunk graph reserves, on the CPU
// backend, wan 2.1's `wan2.1_vae_f16.gguf`, via the harness in the r3 report.
// Arm `LLAMA_VAE_REPORT_GRAPH_BYTES` to reproduce any row:
//
//   latent WxH   pixels     chunk 0 (OD=1)      chunk 1+ (OD=4)
//    16x16       128x128       456,130,432          822,925,696
//    32x32       256x256     1,146,671,488        3,182,418,304
//    64x32       512x256     2,284,507,520        6,323,689,856
//   104x60       832x480     6,758,123,904       19,511,605,632
//
// The last row reproduces the 6,445 / 18,608 MiB the round-2 render reported
// from ALLOC_DBG, exactly. Bytes per output pixel is 48.4k-50.2k on the OD=4
// chunks and 16.9k-17.5k on OD=1, so the cost is PROPORTIONAL TO W*H AND
// INDEPENDENT OF CLIP LENGTH -- one chunk is live at a time. The constants
// below are rounded UP past the worst observed ratio, because a bound that
// under-predicts is the defect being fixed; they run 0.5-4% conservative
// against every measured row.
//
// CALIBRATED ON WAN 2.1's DECODER TOPOLOGY (base_dim 96, dim_mult [1,2,4,4]),
// which is the only temporal VAE with a checkpoint on this fleet. A VAE with a
// different topology would need its own row; `test_decode_graph_bytes` pins the
// table above so a topology change shows up as a failing test rather than as an
// under-report in production.
static constexpr size_t WAN_DECODE_GRAPH_BYTES_PER_PIXEL_OD4 = 50500;
static constexpr size_t WAN_DECODE_GRAPH_BYTES_PER_PIXEL_OD1 = 17600;
// The im2col dispatch cap (256 MiB, llama_vae_device_im2col_budget) puts a
// floor under the buffer that the per-pixel term does not reach at small
// geometries: 128x128 measures 435 MiB on a chunk the linear term prices at 288.
static constexpr size_t WAN_DECODE_GRAPH_FLOOR = 512ull * 1024 * 1024;

size_t llama_video_diffusion_decode_graph_bytes(int width, int height,
                                                     int num_frames,
                                                     int temporal_compression) {
    if (width <= 0 || height <= 0 || num_frames < 1) {
        return 0;
    }
    // Not a temporal decode: the per-frame loop builds no clip graph, and its
    // cost is `decode_bytes`. Answering 0 here is what makes this callable
    // unconditionally by an admission path that does not know the VAE yet.
    if (temporal_compression <= 1) {
        return 0;
    }

    const size_t pixels = (size_t) width * (size_t) height;

    // Chunk 0 is OD=1 and every later chunk is OD=4, so a clip with more than
    // one PIXEL frame reaches the OD=4 peak. One chunk is live at a time, so
    // this is the peak and not a sum -- it does not grow with the clip.
    const size_t per_pixel = num_frames > 1 ? WAN_DECODE_GRAPH_BYTES_PER_PIXEL_OD4
                                            : WAN_DECODE_GRAPH_BYTES_PER_PIXEL_OD1;
    const size_t modelled = pixels * per_pixel;
    return modelled < WAN_DECODE_GRAPH_FLOOR ? WAN_DECODE_GRAPH_FLOOR : modelled;
}

size_t llama_video_diffusion_decode_clip_bytes(enum llama_video_type type,
                                                    int width, int height,
                                                    int num_frames,
                                                    int temporal_compression) {
    if (width <= 0 || height <= 0 || num_frames < 1) {
        return 0;
    }
    if (temporal_compression <= 1) {
        return 0;
    }
    const size_t lw = (size_t) (width  / VAE_DOWNSCALE_FACTOR);
    const size_t lh = (size_t) (height / VAE_DOWNSCALE_FACTOR);
    const size_t c  = (size_t) get_video_latent_channels(type);

    // The latent side is in LATENT frames, the pixel side in PIXEL frames --
    // the same two quantities decode_latents_temporal's video_scope adds, and
    // the 64 MiB slack it carries for the decoder's own tensors.
    const int lf = 1 + (num_frames - 1) / temporal_compression;
    const size_t lat_bytes = lw * lh * c * (size_t) lf * sizeof(float);
    const size_t pix_bytes = (size_t) width * (size_t) height * 3
                             * (size_t) num_frames * sizeof(float);
    return lat_bytes + pix_bytes + 64ull * 1024 * 1024;
}

// How much host RAM this machine will let ONE clip decode's graph buffer take.
//
// Unlike the pool budget this is NOT a flat default, because the quantity it
// guards is not a policy about fairness between requests -- it is a question
// about whether this host physically has the memory, and the honest answer
// differs by a factor of two across this fleet. A fixed number would either
// refuse 832x480 on the 96 GiB host or admit 1280x720 on the 60 GiB one, and
// the second is the overcommit-plus-OOM-killer path where gallocr's null check
// does not save anything.
//
// Read FRESH on every call, not once per process: it is a fact about the
// machine right now, and a render admitted against a number from process start
// is the staleness this fleet has been bitten by before. One small /proc read
// per admission, against a render that takes minutes.
size_t llama_video_diffusion_decode_budget_bytes(void) {
    if (const char * s = getenv("LLAMA_VIDEO_DECODE_BUDGET_MB")) {
        if (*s) {
            const long long mb = atoll(s);
            if (mb > 0) {
                return (size_t) mb * 1024ULL * 1024ULL;
            }
        }
    }

    // MemAvailable, not MemFree: the kernel's own estimate of what is obtainable
    // without swapping, which already discounts reclaimable page cache. MemFree
    // would refuse renders this host can run.
    size_t available = 0;
    if (FILE * f = fopen("/proc/meminfo", "r")) {
        char line[256];
        while (fgets(line, sizeof(line), f)) {
            unsigned long long kb = 0;
            if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                available = (size_t) kb * 1024ULL;
                break;
            }
        }
        fclose(f);
    }
    if (available == 0) {
        // No /proc, or a kernel too old for MemAvailable. 8 GiB refuses the
        // 832x480 clip decode, which is the safe direction to be wrong when we
        // cannot see the machine -- and the env var is the documented override.
        return 8ULL * 1024 * 1024 * 1024;
    }

    // 60%, so the decode does not evict the resident models it is rendering
    // with. The measured whole-process peak at 832x480 was 22.1 GiB against an
    // 18.6 GiB graph buffer, so the headroom this leaves is not decorative.
    return available / 5 * 3;
}

size_t llama_video_diffusion_pool_bytes(enum llama_video_type type,
                                             int    width,
                                             int    height,
                                             int    num_frames,
                                             int    steps,
                                             bool   cfg) {
    (void) steps;  // deliberately unused -- see the block comment above.

    if (width <= 0 || height <= 0 || num_frames <= 0) {
        return VIDEO_GENERATION_MEM_FLOOR;
    }

    const size_t persistent = llama_video_diffusion_persistent_bytes(type, width, height,
                                                                          num_frames);
    const size_t step       = llama_video_diffusion_step_bytes(type, width, height,
                                                                    num_frames, cfg);
    const size_t decode     = llama_video_diffusion_decode_bytes(type, width, height);

    const size_t peak = persistent + (step > decode ? step : decode);
    return peak < VIDEO_GENERATION_MEM_FLOOR ? VIDEO_GENERATION_MEM_FLOOR : peak;
}

// The largest working pool this host will hand one video request.
//
// A BUDGET, NOT A CAPABILITY LIMIT. The pool above is host RAM and scales with
// steps x frames x W x H, so without a ceiling a single request can name a
// number that asks for more address space than the machine has and turn a
// caller's typo into an OOM kill -- the same class of outcome the abort was.
// The ceiling turns it into a 400 that names what would have been accepted.
//
// 8 GiB by default because the enumeration above puts 832x480 x 25 frames x 25
// steps at ~2.8 GiB, so the default admits every count these architectures
// realistically render while refusing the ones that would evict the resident
// models. Operators with more headroom raise it.
size_t llama_video_diffusion_pool_budget_bytes(void) {
    static const size_t budget = [] {
        const char * s = getenv("LLAMA_VIDEO_POOL_BUDGET_MB");
        if (s && *s) {
            const long long mb = atoll(s);
            if (mb > 0) {
                return (size_t) mb * 1024ULL * 1024ULL;
            }
        }
        return 8ULL * 1024 * 1024 * 1024;
    }();
    return budget;
}

// THE ONE PLACE the four legacy entry points get their arena, so the sizing and
// the refusal cannot drift apart between them -- the same shape
// check_frames_for_ctx has for the frame rule.
//
// Returning null here is the LAST LINE OF DEFENCE, not the expected path. The
// server refuses an over-budget request at admission with a 400 that explains
// itself; by the time control is here the request has already been accepted, so
// this can only fire for a caller that reached the library directly. It still
// has to exist: a nullptr is a failed generation, and the alternative -- handing
// ggml an arena smaller than the render needs -- is abort() and a dead process.
//
// ── ALLOCATION FAILURE IS A REFUSAL, NOT AN abort() ─────────────────────────
//
// The Phase 1 review's standing caveat: "the no-abort guarantee is a 2.1x
// margin, not a proof". It was true. `ggml_new_tensor_*` answers an exhausted
// arena with GGML_ASSERT(obj_new) -> ggml_abort() -> abort(), which does not
// unwind, so the server's ex_wrapper never runs and the whole process dies. The
// only thing standing between a request and that was arithmetic being generous
// enough.
//
// These wrappers ASK BEFORE ALLOCATING. ggml exposes both halves of the
// question (`ggml_used_mem`, `ggml_get_mem_size`), so an allocation that would
// not fit returns nullptr and the caller turns it into a failed generation --
// an HTTP error with a body -- instead of a dead process. Every render-path
// tensor in this file goes through them.
//
// WHAT THIS DOES NOT COVER, stated plainly because it is the remaining gap:
// allocations made INSIDE llama_dit_forward, llama_unet_forward and
// llama_vae_decode happen in contexts those modules own, and backend
// buffer allocations (CUDA/Vulkan/ROCm) are not this arena at all. A GPU OOM
// there is still theirs to handle. The guarantee this buys is bounded and
// exact: no tensor created BY THIS FILE can abort the process on a full arena.
//
struct llama_dit_ctx * llama_video_diffusion_get_dit(struct llama_video_ctx * ctx) {
    return ctx ? ctx->wan_dit : nullptr;
}

bool llama_video_diffusion_arena_fits(struct ggml_context * ctx, size_t bytes) {
    if (!ctx) return false;
    const size_t cap  = ggml_get_mem_size(ctx);
    const size_t used = ggml_used_mem(ctx);
    if (used > cap) return false;

    // OVERFLOW FIRST (Phase 3 review, 4.2). `bytes + headroom` wraps for a
    // `bytes` near SIZE_MAX, and the wrapped value is small, so the predicate
    // answered "fits" for the largest allocation expressible -- admitting
    // exactly the abort it exists to prevent. Measured before this fix:
    // arena_fits(ctx, SIZE_MAX) == true.
    //
    // Rejected against the whole arena BEFORE any headroom is added, so no sum
    // is ever formed that could wrap.
    if (bytes > cap) return false;

    // ggml charges an object header and a tensor struct per allocation and pads
    // to GGML_MEM_ALIGN; two headers of slack covers both without needing the
    // exact internal constants, which are not public.
    const size_t headroom = 2 * ggml_tensor_overhead() + 64;
    if (bytes > cap - headroom) return false;
    return bytes + headroom <= cap - used;
}

static struct ggml_tensor * vd_new_tensor(struct ggml_context * ctx, const char * who,
                                          enum ggml_type t, int n_dims, const int64_t * ne) {
    // CHECKED MULTIPLY (Phase 3 review, 4.2). An `ne` product that overflows
    // size_t made the guard answer a question about the wrong (small) number
    // while ggml then allocated the real (huge) one and aborted -- the guard
    // defeated by its own arithmetic. Not reachable through HTTP under the
    // published bounds, but this predicate is public API and the whole phase
    // rests on it.
    size_t bytes = ggml_type_size(t);
    for (int i = 0; i < n_dims; i++) {
        if (ne[i] <= 0) return nullptr;
        const size_t d = (size_t) ne[i];
        if (d != 0 && bytes > SIZE_MAX / d) {
            fprintf(stderr, "%s: refusing a tensor whose size overflows size_t\n",
                    who ? who : "video");
            return nullptr;
        }
        bytes *= d;
    }
    if (!llama_video_diffusion_arena_fits(ctx, bytes)) {
        fprintf(stderr,
                "%s: refusing to allocate %.2f MiB in a working arena with %.2f MiB of %.2f MiB "
                "left. Failing this generation rather than aborting the process.\n",
                who ? who : "video", (double) bytes / (1024.0 * 1024.0),
                ctx ? (double) (ggml_get_mem_size(ctx) - ggml_used_mem(ctx)) / (1024.0 * 1024.0) : 0.0,
                ctx ? (double) ggml_get_mem_size(ctx) / (1024.0 * 1024.0) : 0.0);
        return nullptr;
    }
    return ggml_new_tensor(ctx, t, n_dims, ne);
}

static struct ggml_tensor * vd_new_tensor_1d(struct ggml_context * ctx, const char * who,
                                             enum ggml_type t, int64_t ne0) {
    const int64_t ne[1] = { ne0 };
    return vd_new_tensor(ctx, who, t, 1, ne);
}

static struct ggml_tensor * vd_new_tensor_2d(struct ggml_context * ctx, const char * who,
                                             enum ggml_type t, int64_t ne0, int64_t ne1) {
    const int64_t ne[2] = { ne0, ne1 };
    return vd_new_tensor(ctx, who, t, 2, ne);
}

static struct ggml_tensor * vd_new_tensor_3d(struct ggml_context * ctx, const char * who,
                                             enum ggml_type t, int64_t ne0, int64_t ne1,
                                             int64_t ne2) {
    const int64_t ne[3] = { ne0, ne1, ne2 };
    return vd_new_tensor(ctx, who, t, 3, ne);
}

static struct ggml_tensor * vd_new_tensor_4d(struct ggml_context * ctx, const char * who,
                                             enum ggml_type t, int64_t ne0, int64_t ne1,
                                             int64_t ne2, int64_t ne3) {
    const int64_t ne[4] = { ne0, ne1, ne2, ne3 };
    return vd_new_tensor(ctx, who, t, 4, ne);
}

// A scratch arena scoped to one denoise step or one decoded frame.
//
// THE WHOLE POINT OF PHASE 3's PORT. Freed by its RAII holder at the end of the
// iteration, so the render's peak is one iteration's working set rather than
// the sum of all of them.
static struct ggml_context * video_scope_ctx_init(const char * who, size_t bytes) {
    struct ggml_init_params gparams;
    gparams.mem_size   = bytes;
    gparams.mem_buffer = nullptr;
    gparams.no_alloc   = false;

    struct ggml_context * c = ggml_init(gparams);
    if (!c) {
        fprintf(stderr, "%s: could not allocate a %.2f MiB scratch arena\n",
                who, (double) bytes / (1024.0 * 1024.0));
    }
    return c;
}

// The step arena sized from the LATENT TENSOR THE LOOP ACTUALLY HOLDS rather
// than from the request's width/height/frames.
//
// Same arithmetic as llama_video_diffusion_step_bytes, but it cannot
// disagree with the render: the five entry points reach their denoise loops
// through paths that resize, pad and re-grid the latents (Wan's temporal
// compression, SVD's conditioning frame, vid2vid's encode), so a second
// derivation from the request parameters is a second chance to be wrong about
// the geometry, and being wrong here is an arena that does not fit.
// Defined next to the model structs, which are declared far below this point.
static size_t video_denoiser_scratch_bytes(const struct llama_video_ctx * ctx,
                                           size_t L, bool cfg);

static size_t video_step_arena_for(const struct llama_video_ctx * ctx,
                                   const struct ggml_tensor * lat, bool cfg) {
    const size_t L   = lat ? ggml_nbytes(lat) : 0;
    // 6/5 rather than 5/4: the c_in-scaled model input added for finding F1 is
    // one more latent-sized tensor in this arena. Kept in lock-step with
    // llama_video_diffusion_step_bytes, which is the number the server
    // admits against; the two drifting apart is a render admitted at one size
    // and run at another.
    size_t raw = (cfg ? 6u : 5u) * L + VIDEO_POOL_TEXT_AND_OVERHEAD;

    // ── THE DENOISER'S OWN SCRATCH, WHICH LANDS IN THIS ARENA TOO ───────────
    //
    // Phase 3 review, finding 1. This function used to count only THIS FILE's
    // five step tensors -- and the CogVideoX helpers (patchify, unpatchify,
    // adaln, attention) allocate into the very same arena, once per transformer
    // block, per CFG pass. Under the old render-long pool that scratch had
    // `steps x 5L` of slack to draw from; scoping the arena removed roughly 30x
    // of it without budgeting a byte for them, which made those paths MORE
    // abort-prone than before the phase, not less.
    //
    // They are all guarded now, so the worst case is a refused render rather
    // than a dead process -- but a refusal caused by our own under-count is not
    // an honest refusal. Counted here from the loaded model rather than from a
    // constant, because the numbers differ by an order of magnitude between
    // CogVideoX-2B and CogVideoX-5B.
    raw += video_denoiser_scratch_bytes(ctx, L, cfg);

    size_t sized = raw / VIDEO_POOL_SAFETY_DEN * VIDEO_POOL_SAFETY_NUM;
    if (sized < raw) sized = raw;  // overflow guard
    return sized;
}

// Frees its context on every exit path, including the early `return nullptr`s
// that a hand-written ggml_free would have to repeat at each one.
struct video_scope {
    struct ggml_context * ctx = nullptr;
    video_scope(const char * who, size_t bytes) : ctx(video_scope_ctx_init(who, bytes)) {}
    ~video_scope() { if (ctx) ggml_free(ctx); }
    video_scope(const video_scope &) = delete;
    video_scope & operator=(const video_scope &) = delete;
    explicit operator bool() const { return ctx != nullptr; }
};

static struct ggml_context * video_generation_ctx_init(const char * who,
                                                       enum llama_video_type type,
                                                       int width, int height,
                                                       int num_frames, int steps, bool cfg) {
    // The PERSISTENT arena only. The per-step and per-decode-frame scratch is
    // taken and released inside the loops (see video_scope), which is what makes
    // the peak independent of the step count.
    const size_t need   = llama_video_diffusion_persistent_bytes(type, width, height,
                                                                      num_frames);
    const size_t budget = llama_video_diffusion_pool_budget_bytes();

    // Costed against the SAME peak the admission check used, so a request the
    // server admitted cannot be refused here for a different reason -- but only
    // the persistent part is actually reserved up front.
    const size_t peak = llama_video_diffusion_pool_bytes(type, width, height,
                                                              num_frames, steps, cfg);
    if (peak > budget) {
        fprintf(stderr,
                "%s: refusing this render rather than aborting on it: %d frames at %dx%d over %d "
                "steps needs a %.2f GiB working pool and this host's per-request budget is %.2f "
                "GiB. Raise LLAMA_VIDEO_POOL_BUDGET_MB, or ask for fewer frames.\n",
                who, num_frames, width, height, steps,
                (double) peak   / (1024.0 * 1024.0 * 1024.0),
                (double) budget / (1024.0 * 1024.0 * 1024.0));
        return nullptr;
    }

    struct ggml_init_params gparams;
    gparams.mem_size   = need;
    gparams.mem_buffer = nullptr;
    gparams.no_alloc   = false;

    struct ggml_context * gctx = ggml_init(gparams);
    if (!gctx) {
        fprintf(stderr, "%s: could not allocate a %.2f GiB working pool for %d frames at %dx%d "
                        "over %d steps\n",
                who, (double) need / (1024.0 * 1024.0 * 1024.0), num_frames, width, height, steps);
        return nullptr;
    }
    return gctx;
}

// Check if model uses Wan per-channel latent normalization
static bool is_wan_video_model(enum llama_video_type type) {
    return type == LLAMA_VIDEO_WAN21 || type == LLAMA_VIDEO_WAN22;
}

// Check if model is HunyuanVideo
static bool is_hunyuan_video_model(enum llama_video_type type) {
    return type == LLAMA_VIDEO_HUNYUAN_VIDEO;
}

// Check if model is Mochi
static bool is_mochi_video_model(enum llama_video_type type) {
    return type == LLAMA_VIDEO_MOCHI;
}

// Check if model is LTX Video
static bool is_ltx_video_model(enum llama_video_type type) {
    return type == LLAMA_VIDEO_LTX_VIDEO;
}

// Generate random noise for video latents
static void generate_video_noise(float * data, size_t n, std::mt19937_64 & rng) {
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (size_t i = 0; i < n; i++) {
        data[i] = dist(rng);
    }
}

// Apply CFG for video (per-frame)
static void apply_video_cfg(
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

// Invoke progress callback
static void report_video_progress(
    struct llama_video_ctx * ctx,
    int frame,
    int total_frames,
    int step,
    int total_steps
) {
    if (ctx && ctx->progress_callback) {
        ctx->progress_callback(frame, total_frames, step, total_steps,
                               ctx->progress_callback_user_data);
    }
}

// Blend overlapping frames for sliding window generation
static void blend_overlapping_frames(
    float * current_latent,
    const float * prev_latent,
    int overlap_frames,
    int frame_size
) {
    for (int f = 0; f < overlap_frames; f++) {
        // Linear blend: weight increases from 0 to 1 over overlap region
        float weight = (float)(f + 1) / (overlap_frames + 1);
        int offset = f * frame_size;

        for (int i = 0; i < frame_size; i++) {
            current_latent[offset + i] = prev_latent[offset + i] * (1.0f - weight) +
                                         current_latent[offset + i] * weight;
        }
    }
}

//
// Pipeline lifecycle
//

struct llama_video_ctx * llama_video_diffusion_create(
    struct llama_video_params params
) {
    struct llama_video_ctx * ctx = new (std::nothrow) llama_video_ctx();
    if (!ctx) {
        return nullptr;
    }

    ctx->params = params;
    ctx->vae = nullptr;
    ctx->text_encoder = nullptr;
    ctx->text_encoder_2 = nullptr;
    ctx->unet = nullptr;
    ctx->scheduler = nullptr;
    ctx->motion_module = nullptr;
    ctx->svd_unet = nullptr;
    ctx->svd_image_encoder = nullptr;
    ctx->cogvideo_dit = nullptr;
    ctx->wan_dit = nullptr;
    ctx->ltx2 = nullptr;
    ctx->ltx2_audio = nullptr;
    ctx->rng_seeded = false;
    ctx->is_ready = false;
    ctx->progress_callback = params.progress_callback;
    ctx->progress_callback_user_data = params.progress_callback_user_data;

    // Load VAE if path provided
    if (params.vae_path) {
        enum llama_vae_type vae_type;
        switch (params.type) {
            case LLAMA_VIDEO_ANIMATEDIFF_SD15:
                vae_type = LLAMA_VAE_TYPE_SD15;
                break;
            case LLAMA_VIDEO_ANIMATEDIFF_SDXL:
                vae_type = LLAMA_VAE_TYPE_SDXL;
                break;
            case LLAMA_VIDEO_SVD:
            case LLAMA_VIDEO_SVD_XT:
                vae_type = LLAMA_VAE_TYPE_SD15;  // SVD uses SD VAE
                break;
            case LLAMA_VIDEO_WAN21:
            case LLAMA_VIDEO_WAN22:
            case LLAMA_VIDEO_HUNYUAN_VIDEO:
                vae_type = LLAMA_VAE_TYPE_QWEN_IMAGE;  // 3D causal VAE (16 channels)
                break;
            case LLAMA_VIDEO_MOCHI:
                vae_type = LLAMA_VAE_TYPE_QWEN_IMAGE;  // Mochi 3D causal VAE (12 channels)
                break;
            case LLAMA_VIDEO_LTX_VIDEO:
                vae_type = LLAMA_VAE_TYPE_QWEN_IMAGE;  // LTX Video 3D causal VAE (16 channels)
                break;
            case LLAMA_VIDEO_LTX2:
                vae_type = LLAMA_VAE_TYPE_QWEN_IMAGE;  // LTX-2.5 3D causal VAE (video side)
                break;
            default:
                vae_type = LLAMA_VAE_TYPE_SD15;
                break;
        }
        ctx->vae = llama_vae_load_with_params(params.vae_path,
            llama_vae_default_params(vae_type));
    }

    // Load text encoder if path provided (not needed for SVD)
    if (params.text_encoder_path) {
        enum llama_text_encoder_type te_type;
        switch (params.type) {
            case LLAMA_VIDEO_ANIMATEDIFF_SD15:
                te_type = LLAMA_TEXT_ENCODER_CLIP_L;
                break;
            case LLAMA_VIDEO_ANIMATEDIFF_SDXL:
                te_type = LLAMA_TEXT_ENCODER_CLIP_L;
                break;
            case LLAMA_VIDEO_WAN21:
            case LLAMA_VIDEO_WAN22:
                te_type = LLAMA_TEXT_ENCODER_T5_XXL;  // Wan uses T5-XXL
                break;
            case LLAMA_VIDEO_HUNYUAN_VIDEO:
                te_type = LLAMA_TEXT_ENCODER_T5_XXL;  // HunyuanVideo uses LLaVA-Llama-3 (T5 fallback)
                break;
            case LLAMA_VIDEO_MOCHI:
                te_type = LLAMA_TEXT_ENCODER_T5_XXL;  // Mochi uses T5-XXL
                break;
            case LLAMA_VIDEO_LTX_VIDEO:
                te_type = LLAMA_TEXT_ENCODER_T5_XXL;  // LTX Video uses T5-XXL
                break;
            case LLAMA_VIDEO_LTX2:
                te_type = LLAMA_TEXT_ENCODER_T5_XXL;  // LTX-2.5 uses T5-XXL
                break;
            default:
                te_type = LLAMA_TEXT_ENCODER_CLIP_L;
                break;
        }
        ctx->text_encoder = llama_text_encoder_load_with_params(params.text_encoder_path,
            llama_text_encoder_default_params(te_type));
    }

    // Load secondary text encoder for SDXL variants
    if (params.text_encoder_2_path &&
        params.type == LLAMA_VIDEO_ANIMATEDIFF_SDXL) {
        ctx->text_encoder_2 = llama_text_encoder_load_with_params(params.text_encoder_2_path,
            llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_CLIP_G));
    }

    // Load U-Net/DiT if path provided
    if (params.unet_path) {
        if (params.type == LLAMA_VIDEO_WAN21 || params.type == LLAMA_VIDEO_WAN22 ||
            params.type == LLAMA_VIDEO_HUNYUAN_VIDEO ||
            params.type == LLAMA_VIDEO_MOCHI ||
            params.type == LLAMA_VIDEO_LTX_VIDEO) {
            // Wan/HunyuanVideo/Mochi/LTX Video uses DiT (loaded via dit_load), not a regular U-Net
            ctx->wan_dit = llama_dit_load(params.unet_path);
        } else {
            enum llama_unet_type unet_type;
            switch (params.type) {
                case LLAMA_VIDEO_ANIMATEDIFF_SD15:
                    unet_type = LLAMA_UNET_SD15;
                    break;
                case LLAMA_VIDEO_ANIMATEDIFF_SDXL:
                    unet_type = LLAMA_UNET_SDXL;
                    break;
                case LLAMA_VIDEO_SVD:
                case LLAMA_VIDEO_SVD_XT:
                    unet_type = LLAMA_UNET_SD15;  // SVD uses modified SD UNet
                    break;
                default:
                    unet_type = LLAMA_UNET_SD15;
                    break;
            }
            ctx->unet = llama_unet_load_with_params(params.unet_path,
                llama_unet_default_params(unet_type));
        }
    }

    // Load motion module for AnimateDiff
    if (params.motion_module_path &&
        (params.type == LLAMA_VIDEO_ANIMATEDIFF_SD15 ||
         params.type == LLAMA_VIDEO_ANIMATEDIFF_SDXL)) {
        ctx->motion_module = llama_motion_module_load(params.motion_module_path);
    }

    // Create scheduler
    struct llama_scheduler_params sched_params = llama_scheduler_default_params();
    sched_params.scheduler_type = params.scheduler_type;
    sched_params.prediction_type = params.prediction_type;
    ctx->scheduler = llama_scheduler_create(sched_params);

    // Determine readiness based on model type requirements
    switch (params.type) {
        case LLAMA_VIDEO_ANIMATEDIFF_SD15:
        case LLAMA_VIDEO_ANIMATEDIFF_SDXL:
            // AnimateDiff needs: VAE, text encoder, U-Net, motion module, scheduler
            ctx->is_ready = (ctx->vae != nullptr &&
                            ctx->text_encoder != nullptr &&
                            ctx->unet != nullptr &&
                            ctx->motion_module != nullptr &&
                            ctx->scheduler != nullptr);
            break;

        case LLAMA_VIDEO_SVD:
        case LLAMA_VIDEO_SVD_XT:
            // SVD needs: VAE, U-Net (with temporal layers), scheduler
            // No text encoder needed, but image encoder is used
            ctx->is_ready = (ctx->vae != nullptr &&
                            ctx->unet != nullptr &&
                            ctx->scheduler != nullptr);
            break;

        case LLAMA_VIDEO_WAN21:
        case LLAMA_VIDEO_WAN22:
            // Wan needs: DiT, VAE (3D), text encoder (T5-XXL), scheduler
            ctx->is_ready = (ctx->wan_dit != nullptr &&
                            ctx->vae != nullptr &&
                            ctx->text_encoder != nullptr &&
                            ctx->scheduler != nullptr);
            break;

        case LLAMA_VIDEO_HUNYUAN_VIDEO:
            // HunyuanVideo needs: DiT, VAE (3D), text encoder, scheduler
            ctx->is_ready = (ctx->wan_dit != nullptr &&
                            ctx->vae != nullptr &&
                            ctx->text_encoder != nullptr &&
                            ctx->scheduler != nullptr);
            break;

        case LLAMA_VIDEO_MOCHI:
            // Mochi needs: DiT, VAE (3D), text encoder (T5-XXL), scheduler
            ctx->is_ready = (ctx->wan_dit != nullptr &&
                            ctx->vae != nullptr &&
                            ctx->text_encoder != nullptr &&
                            ctx->scheduler != nullptr);
            break;

        case LLAMA_VIDEO_LTX_VIDEO:
            // LTX Video needs: DiT, VAE (3D), text encoder (T5-XXL), scheduler
            ctx->is_ready = (ctx->wan_dit != nullptr &&
                            ctx->vae != nullptr &&
                            ctx->text_encoder != nullptr &&
                            ctx->scheduler != nullptr);
            break;

        case LLAMA_VIDEO_LTX2:
            // LTX-2.5's loader does not exist yet (lands in Task 7). Fail
            // closed unconditionally rather than copying the LTX v1 arm above
            // — reporting ready off component-nullness here would be
            // meaningless when nothing populates those components, and this
            // repo has already shipped exactly that "ready with no loader"
            // bug once for Wan.
            ctx->is_ready = false;
            break;

        default:
            ctx->is_ready = false;
            break;
    }

    return ctx;
}

// Load a Wan video model given only its DiT path.
//
// Wan is a multi-file model: generation needs the DiT *plus* a Wan 3D causal
// VAE and a UMT5-XXL text encoder. The single-path load below can only pass
// one file to one loader, so before this existed a Wan model loaded its DiT,
// left ctx->vae and ctx->text_encoder null, still reported ready (the Wan arm
// of the readiness switch only checked wan_dit && scheduler), and then died in
// llama_video_diffusion_decode_latents at `if (!ctx->vae) return nullptr`
// — surfacing to the caller as a generic failure at generation time rather
// than a diagnosable one at load time.
//
// Nothing here is reimplemented: sidecars are found by the same
// discover_wan_components() the image pipeline uses (shared via
// llama-wan-components.h, searching the same convention filenames our
// provisioning installs against), and the components are loaded by
// llama_video_diffusion_create(), which already has the correct
// per-type loading and the correct readiness rule
// (wan_dit && vae && text_encoder && scheduler).
static struct llama_video_ctx * load_wan_video_with_sidecars(
    const char * path,
    enum llama_video_type detected_type
) {
    const std::string dit_path(path);
    wan_components comp = discover_wan_components(dit_path);

    fprintf(stderr, "\n=== Wan Video Component Status ===\n");
    fprintf(stderr, "DiT (expert 1):    %s\n", comp.has_dit ? comp.dit_path.c_str() : "NOT FOUND");
    fprintf(stderr, "DiT (expert 2):    %s\n", comp.has_dit_2 ? comp.dit_2_path.c_str() : "not present (non-MoE)");
    fprintf(stderr, "VAE:               %s\n", comp.has_vae ? comp.vae_path.c_str() : "NOT FOUND");
    fprintf(stderr, "T5 Text Encoder:   %s\n", comp.has_t5 ? comp.t5_path.c_str() : "NOT FOUND");
    fprintf(stderr, "\n");

    // Wan 2.2 MoE: REFUSE, do not degrade.
    //
    // A MoE checkpoint is two DiT experts with a boundary timestep between
    // them. llama_video_ctx has exactly one DiT slot (wan_dit) and no
    // moe_boundary_timestep, so the video pipeline physically cannot run the
    // second expert; wiring one in is model-pipeline work, out of scope here.
    //
    // The image pipeline already refuses this exact situation
    // (llama-diffusion.cpp: `if (is_moe && ctx->dit_2 == nullptr)
    // ctx->is_ready = false;`). Loading anyway would mean the same file on disk
    // is rejected through the image path and, through the video path, loads,
    // reports ready, generates, passes every non-degeneracy check the verifier
    // makes (frames move, frames are not uniform) and returns quietly worse
    // output forever. A warning is not enough: nobody reads a load-time warning
    // after first boot, so the fleet would run degraded indefinitely with no
    // signal anywhere.
    //
    // Keyed on the DISCOVERED FILE, not on detected_type. Detection reads
    // `wan.version` and falls back to WAN21 when it is absent, so a MoE
    // highnoise GGUF lacking that key would be typed WAN21 and its MoE-ness
    // never considered. The second expert sitting on disk is the reliable
    // signal.
    if (comp.has_dit_2) {
        fprintf(stderr,
                "%s: refusing to load Wan model '%s': this is a Wan 2.2 MoE checkpoint "
                "(second expert found at '%s'), and MoE video generation is not supported yet\n",
                __func__, path, comp.dit_2_path.c_str());
        fprintf(stderr,
                "%s: the video pipeline has a single DiT slot and cannot run the second expert. "
                "Loading expert 1 alone would generate plausible-looking but degraded video with "
                "no error, so this fails at load instead. Use a non-MoE Wan model for video.\n",
                __func__);
        return nullptr;
    }

    // Fail at load, with the missing component named, rather than letting a
    // half-loaded context report ready and fail opaquely during generation.
    if (!comp.has_vae || !comp.has_t5) {
        fprintf(stderr,
                "%s: cannot load Wan video model '%s': missing required companion component(s):%s%s\n",
                __func__, path,
                comp.has_vae ? "" : " VAE (Wan 3D causal, e.g. wan2.1_vae_f16.gguf)",
                comp.has_t5  ? "" : " text encoder (UMT5-XXL, e.g. umt5-xxl-encoder-Q8_0.gguf)");
        fprintf(stderr,
                "%s: both must sit in the same directory as the DiT; video generation "
                "cannot decode latents without the VAE or encode the prompt without the text encoder\n",
                __func__);
        return nullptr;
    }

    struct llama_video_params params = llama_video_diffusion_default_params(detected_type);

    // These std::strings must outlive the create() call: params holds borrowed
    // const char* and create() copies the struct (pointers included) into
    // ctx->params. They are nulled out on the context below so nothing can
    // dereference them after this function returns.
    const std::string vae_path = comp.vae_path;
    const std::string t5_path  = comp.t5_path;

    params.unet_path         = dit_path.c_str();  // Wan DiT is loaded via the unet_path slot
    params.vae_path          = vae_path.c_str();
    params.text_encoder_path = t5_path.c_str();

    struct llama_video_ctx * ctx = llama_video_diffusion_create(params);
    if (!ctx) {
        fprintf(stderr, "%s: failed to create Wan video context\n", __func__);
        return nullptr;
    }

    // Drop the borrowed pointers now that loading is done (see above).
    ctx->params.unet_path         = nullptr;
    ctx->params.vae_path          = nullptr;
    ctx->params.text_encoder_path = nullptr;

    if (!ctx->is_ready) {
        fprintf(stderr,
                "%s: Wan video model '%s' did not become ready (dit=%s vae=%s text_encoder=%s scheduler=%s)\n",
                __func__, path,
                ctx->wan_dit      ? "ok" : "FAILED",
                ctx->vae          ? "ok" : "FAILED",
                ctx->text_encoder ? "ok" : "FAILED",
                ctx->scheduler    ? "ok" : "FAILED");
        llama_video_diffusion_free(ctx);
        return nullptr;
    }

    fprintf(stderr, "%s: Wan video model loaded with VAE and text encoder\n", __func__);
    return ctx;
}

// ---------------------------------------------------------------------------
// LTX-2.5 (Task 9): route the architecture to llama-ltx2 and discover its
// three companion GGUFs beside the DiT.
//
// LTX-2.5 is a FOUR-file model: the DiT, the Gemma-4-12B text tower with the
// two aggregate projections, the conv video VAE, and the audio decode chain.
// Every one of them is required. The DiT alone loads and reports a plausible
// context, and would then fail at prompt-encode or at decode with a generic
// error -- so readiness demands all four, and a missing one is named AT LOAD.
//
// WHY A DIRECTORY SCAN AND NOT A FILENAME LIST. Wan's discover_wan_components
// matches an enumerated set of convention filenames because its sidecars come
// from upstream releases with stable names. LTX-2.5's companions are produced
// by OUR converter (scripts/convert_ltx2_to_gguf.py) and carry a quantisation
// suffix that varies (`-bf16`, and a future `-Q8_0`), so the stable part is the
// STEM. The scan matches on that and refuses ambiguity rather than picking one.
//
// The `video-conv-vae` vs `video-vae` distinction is the trap this has to get
// right: both files exist, they share all 84 encoder tensors, and the diffusion
// one needs a sampler this pipeline does not have. Matching "video-vae" as a
// substring would select either. The rule below requires "conv" for the video
// VAE and ltx2_vae_load refuses the other by `ltx2.vae_kind` regardless.
// ---------------------------------------------------------------------------

struct ltx2_components {
    std::string encoder;
    std::string video_vae;
    std::string audio_vae;
    std::vector<std::string> ambiguous;   // stems that matched more than once
    std::vector<std::string> pinned;      // components fixed by an env override
};

static bool ltx2_name_matches(const std::string & lower, const char * a, const char * b) {
    return lower.find(a) != std::string::npos && (!b || lower.find(b) != std::string::npos);
}

// THE OVERRIDE, and why it is not optional.
//
// The ambiguity refusal below is right -- picking between two files by directory
// order is worse than failing -- but on its own it makes a perfectly ordinary
// situation UNLOADABLE with no way out: the spec plans a Q8_0 quantisation of
// these components, and the moment `ltx2-video-conv-vae-Q8_0.gguf` sits beside
// `ltx2-video-conv-vae-bf16.gguf` the model stops loading and the operator's
// only remedy is to move a file. So each component can be pinned explicitly,
// which both resolves the ambiguity and says WHICH one was wanted.
//
// A pinned path is used verbatim and is NOT scanned for: if it does not exist,
// the component is reported missing under the name the operator gave, rather
// than silently falling back to discovery and loading the other quantisation --
// which would be the same wrong-file-loads-quietly failure by a longer road.
static const char * ltx2_env_override(const char * var) {
    const char * v = getenv(var);
    return (v && v[0]) ? v : nullptr;
}

static ltx2_components discover_ltx2_components(const std::string & dit_path) {
    ltx2_components out;

    // The DiT's own directory, then a `gguf/` subdirectory of it. The converter
    // writes the companions into `gguf/` beside the source checkpoint, which is
    // how they sit on this box; a flat layout is also supported.
    std::string dir = ".";
    const size_t slash = dit_path.find_last_of('/');
    if (slash != std::string::npos) { dir = dit_path.substr(0, slash); }
    const std::string dirs[2] = { dir, dir + "/gguf" };

    struct { const char * a; const char * b; std::string * dst; const char * env; } rules[3] = {
        { "text-encoder",  nullptr, &out.encoder,   "LLAMA_LTX2_ENCODER"   },
        { "video",         "conv",  &out.video_vae, "LLAMA_LTX2_VIDEO_VAE" },
        { "audio",         "vae",   &out.audio_vae, "LLAMA_LTX2_AUDIO_VAE" },
    };

    // Pins first. A pinned component is settled and takes no part in the scan,
    // so it can never be made ambiguous by a second file on disk.
    for (auto & r : rules) {
        const char * pin = ltx2_env_override(r.env);
        if (!pin) { continue; }
        *r.dst = pin;
        out.pinned.push_back(std::string(r.env) + "=" + pin);
    }

    for (const std::string & d : dirs) {
        std::error_code ec;
        std::filesystem::directory_iterator dit(d, ec);
        if (ec) { continue; }
        std::vector<std::string> names;
        for (const auto & e : dit) {
            names.push_back(e.path().filename().string());
        }
        // Deterministic order: readdir order is filesystem-dependent, and an
        // ambiguity that resolved differently on two machines would be the
        // worst possible way to find out these names are not unique.
        std::sort(names.begin(), names.end());
        for (const std::string & n : names) {
            if (n.size() < 6 || n.compare(n.size() - 5, 5, ".gguf") != 0) { continue; }
            std::string lower = n;
            std::transform(lower.begin(), lower.end(), lower.begin(),
                           [](unsigned char ch) { return (char) tolower(ch); });
            if (lower.find("ltx2") == std::string::npos &&
                lower.find("ltx-2") == std::string::npos) { continue; }
            for (auto & r : rules) {
                if (ltx2_env_override(r.env)) { continue; }   // pinned; not discovered
                if (!ltx2_name_matches(lower, r.a, r.b)) { continue; }
                const std::string full = d + "/" + n;
                if (r.dst->empty()) {
                    *r.dst = full;
                } else if (*r.dst != full) {
                    out.ambiguous.push_back(*r.dst + " and " + full);
                }
            }
        }
    }
    return out;
}

static struct llama_video_ctx * load_ltx2_with_sidecars(const char * path,
                                                                const char * lora_path,
                                                                float lora_scale) {
    const std::string dit_path(path);
    const ltx2_components comp = discover_ltx2_components(dit_path);

    fprintf(stderr, "\n=== LTX-2.5 Component Status ===\n");
    fprintf(stderr, "DiT:          %s\n", path);
    fprintf(stderr, "Text encoder: %s\n", comp.encoder.empty()   ? "NOT FOUND" : comp.encoder.c_str());
    fprintf(stderr, "Video VAE:    %s\n", comp.video_vae.empty() ? "NOT FOUND" : comp.video_vae.c_str());
    fprintf(stderr, "Audio VAE:    %s\n", comp.audio_vae.empty() ? "NOT FOUND" : comp.audio_vae.c_str());
    for (const std::string & p : comp.pinned) {
        fprintf(stderr, "pinned:       %s\n", p.c_str());
    }
    fprintf(stderr, "\n");

    if (!comp.ambiguous.empty()) {
        fprintf(stderr,
                "%s: refusing to load LTX-2.5 model '%s': two files match the same component "
                "convention (%s). Which one is loaded would then depend on directory order, and "
                "the wrong one produces plausible output rather than an error.\n",
                __func__, path, comp.ambiguous[0].c_str());
        fprintf(stderr,
                "%s: this is what happens when two quantisations of one component sit side by "
                "side. Pin the one you want rather than moving files: set "
                "LLAMA_LTX2_ENCODER, LLAMA_LTX2_VIDEO_VAE or "
                "LLAMA_LTX2_AUDIO_VAE to its full path. A pinned component is used verbatim "
                "and is not scanned for.\n", __func__);
        return nullptr;
    }

    // FAIL AT LOAD, NAMING THE MISSING COMPONENT. Not at decode: by then the
    // caller has spent the whole denoise loop and gets a generic failure.
    if (comp.encoder.empty() || comp.video_vae.empty() || comp.audio_vae.empty()) {
        fprintf(stderr,
                "%s: cannot load LTX-2.5 model '%s': missing required component(s):%s%s%s\n",
                __func__, path,
                comp.encoder.empty()   ? " text encoder (e.g. ltx2-text-encoder-bf16.gguf)" : "",
                comp.video_vae.empty() ? " conv video VAE (e.g. ltx2-video-conv-vae-bf16.gguf --"
                                         " the CONV one; the diffusion variant decodes with its own"
                                         " sampler and is refused)" : "",
                comp.audio_vae.empty() ? " audio decode chain (e.g. ltx2-audio-vae-bf16.gguf)" : "");
        fprintf(stderr,
                "%s: all three must sit beside the DiT or in a `gguf/` subdirectory of its "
                "directory. LTX-2.5 cannot encode a prompt without the text tower, cannot decode "
                "video without the video VAE, and cannot produce the audio half of its output "
                "without the audio chain.\n", __func__);
        return nullptr;
    }

    struct llama_video_params params =
        llama_video_diffusion_default_params(LLAMA_VIDEO_LTX2);

    if (!llama_ltx2_geometry_override(getenv("LLAMA_LTX2_WIDTH"),
                                         getenv("LLAMA_LTX2_HEIGHT"),
                                         params.width, params.height)) {
        fprintf(stderr, "%s: LLAMA_LTX2_WIDTH and LLAMA_LTX2_HEIGHT must both be unset "
                        "or both be positive decimal integers <=4096 divisible by 32\n", __func__);
        return nullptr;
    }

    struct llama_video_ctx * ctx = new (std::nothrow) llama_video_ctx();
    if (!ctx) { return nullptr; }
    ctx->params = params;
    ctx->memory_params = params.memory;
    ctx->is_ready = false;

    ctx->ltx2 = ltx2_load(path, comp.encoder.c_str());
    if (!ctx->ltx2) {
        fprintf(stderr, "%s: ltx2_load failed for '%s' (+ encoder '%s')\n",
                __func__, path, comp.encoder.c_str());
        llama_video_diffusion_free(ctx);
        return nullptr;
    }

    // THE ADAPTER GOES IN HERE, AND NOWHERE LATER. ltx2_lora_merge writes
    // through the host-resident weight tensors, and the first generation
    // migrates those weights onto the compute backend -- so this is the only
    // window in which a merge is both possible and meaningful. It is also
    // before the VAEs attach, which keeps a refused adapter cheap: an adapter
    // that does not belong to this checkpoint fails here rather than after two
    // more multi-gigabyte component loads.
    // A PRE-MERGED MSR EXPORT ALREADY HOLDS THE MSR ADAPTER'S DELTAS. ltx2_load
    // found the embedded slot embedding, which only such an export carries, so
    // folding the same adapter in again would double every delta. Video
    // pipelines pin the MSR LoRA whenever they carry references, and did so
    // against ltx2-22b-distilled-msr-f16.gguf (2026-09-26); the adapter's slot
    // embedding is already live from the DiT file, so skipping loses nothing.
    if (lora_path && lora_path[0] && ltx2_msr_available(ctx->ltx2) &&
        ltx2_lora_declares_msr(lora_path)) {
        fprintf(stderr, "%s: NOT merging the MSR LoRA '%s': '%s' is a pre-merged MSR export "
                        "(it embeds the reference slot embedding), so its weights already carry "
                        "this adapter and a second merge would double it\n",
                __func__, lora_path, path);
        lora_path = nullptr;
    }
    if (lora_path && lora_path[0]) {
        fprintf(stderr, "%s: merging LoRA '%s' (scale %.2f) into the LTX-2.5 DiT\n",
                __func__, lora_path, (double) lora_scale);
        if (!ltx2_lora_merge(ctx->ltx2, lora_path, lora_scale)) {
            fprintf(stderr, "%s: refusing the model: the LoRA '%s' did not merge cleanly. "
                            "See the reason above.\n", __func__, lora_path);
            llama_video_diffusion_free(ctx);
            return nullptr;
        }
        // AN MSR ADAPTER CARRIES MORE THAN IT MERGES. The reference slot
        // embedding is a new forward-pass input with no base weight to fold
        // into, so it is read from the same file after the merge. A plain LoRA
        // returns false here silently; that is not an error.
        ltx2_msr_load(ctx->ltx2, lora_path);
    } else {
        // A pre-merged MSR export carries the five reference-slot tensors in
        // the DiT GGUF itself. They are not LoRA deltas, so embedding them is
        // the only way for a standalone checkpoint to retain reference input
        // without the costly 480-pair CPU merge at every cold load. ltx2_load
        // already reads them when the DiT embeds them; only look again when it
        // did not.
        if (!ltx2_msr_available(ctx->ltx2)) { ltx2_msr_load(ctx->ltx2, path); }
    }
    // THE PIPELINE DEFAULT OF 4 IS WRONG FOR THIS MODEL, so it is not used.
    // LTX-2.5 runs a 12B text tower and a 48-block 4096-wide transformer on the
    // CPU; at 4 threads a single denoise step takes minutes on a 32-core box and
    // the model reads as broken rather than slow. Honour an explicitly-raised
    // params.n_threads, otherwise take the machine.
    {
        const unsigned hw = std::thread::hardware_concurrency();
        const int n = params.n_threads > 4 ? params.n_threads : (hw > 0 ? (int) hw : 4);
        ltx2_set_n_threads(ctx->ltx2, n);
        ctx->params.n_threads = n;
        fprintf(stderr, "%s: LTX-2.5 running on %d threads\n", __func__, n);
    }

    if (!ltx2_attach_video_vae(ctx->ltx2, comp.video_vae.c_str())) {
        fprintf(stderr, "%s: the conv video VAE '%s' would not load\n",
                __func__, comp.video_vae.c_str());
        llama_video_diffusion_free(ctx);
        return nullptr;
    }
    if (!ltx2_attach_audio_vae(ctx->ltx2, comp.audio_vae.c_str())) {
        fprintf(stderr, "%s: the audio decode chain '%s' would not load\n",
                __func__, comp.audio_vae.c_str());
        llama_video_diffusion_free(ctx);
        return nullptr;
    }

    const struct ltx2_vae_config * geometry_vae =
        ltx2_vae_config_of(ltx2_video_vae_of(ctx->ltx2));
    if (!geometry_vae || !llama_ltx2_geometry_matches_vae(
            ctx->params.width, ctx->params.height, geometry_vae->spatial_compression)) {
        fprintf(stderr, "%s: configured LTX-2.5 geometry does not satisfy the loaded video VAE "
                        "spatial compression; refusing readiness\n", __func__);
        llama_video_diffusion_free(ctx);
        return nullptr;
    }

    // SCHEDULER SETTINGS FROM THE MODEL, NOT FROM CONSTANTS (Task 9 step 2).
    // ltx2_load has already parsed and validated the `config.scheduler` block
    // and refused anything this file cannot integrate; what is left here is to
    // carry it into the pipeline's own params so nothing downstream re-decides.
    const struct ltx2_scheduler_config * sc = ltx2_scheduler_config_of(ctx->ltx2);
    if (!sc) {
        fprintf(stderr, "%s: no scheduler config on the loaded LTX-2.5 context\n", __func__);
        llama_video_diffusion_free(ctx);
        return nullptr;
    }
    // RectifiedFlowScheduler predicts a velocity and is integrated with a flow-
    // matching Euler step; ltx2_scheduler_config_parse has already refused every
    // other class, so this mapping is total rather than a default.
    ctx->params.scheduler_type  = LLAMA_SCHEDULER_FLOW_MATCH;
    ctx->params.prediction_type = LLAMA_PREDICTION_V;
    if (sc->default_steps > 0) {
        ctx->params.default_steps = sc->default_steps;
        fprintf(stderr, "%s: step count %d taken from config.scheduler\n",
                __func__, sc->default_steps);
    } else {
        // SAID OUT LOUD BECAUSE IT IS A GAP, not a decision. The scheduler
        // block of every LTX-2.5 config seen carries six keys and none is an
        // inference step budget (num_train_timesteps is the TRAINING
        // discretisation; using it would ask for a thousand passes). So this
        // one number remains ours. If the dev checkpoint differs in step count
        // the way the task brief expects, it does not differ HERE and nothing
        // in the file would reveal it -- the sampler, shifting and
        // base_resolution keys are what would, and those are read and enforced.
        //
        // The default it falls back to is no longer LTX-v1's 40: it is the
        // reference's own distilled step count, which is documented and
        // reference-traced at LTX2_DISTILLED_NUM_INFERENCE_STEPS.
        fprintf(stderr,
                "%s: config.scheduler carries NO inference step count; keeping the pipeline "
                "default of %d. Everything else in the schedule (sampler=%s, shifting, "
                "base_resolution, num_train_timesteps=%d) comes from the model.\n",
                __func__, ctx->params.default_steps,
                sc->sampler == LTX2_SIGMA_LINEAR_QUADRATIC ? "LinearQuadratic" : "Uniform",
                sc->num_train_timesteps);
    }

    // A generic scheduler object is created, but LTX-2.5's denoise loop does
    // NOT step through it: the sigma schedule comes from ltx2_sigma_schedule,
    // which reads the sampler off this checkpoint's own scheduler block, and
    // llama_scheduler has no LinearQuadratic. It exists so the readiness
    // rule and the params the server reports match every other architecture's
    // shape, and so `get_params().scheduler_type` reports what the MODEL said
    // rather than the LTX-v1 constant this arm used to inherit.
    struct llama_scheduler_params sched_params = llama_scheduler_default_params();
    sched_params.scheduler_type  = ctx->params.scheduler_type;
    sched_params.prediction_type = ctx->params.prediction_type;
    ctx->scheduler = llama_scheduler_create(sched_params);

    // READINESS DEMANDS ALL FOUR. ltx2_video_vae_of / ltx2_audio_vae_of are
    // read back rather than trusting the attach return, so a future attach that
    // reported success without storing anything cannot make this pass.
    ctx->is_ready = ctx->ltx2 != nullptr &&
                    ltx2_encoder_weights_of(ctx->ltx2) != nullptr &&
                    ltx2_video_vae_of(ctx->ltx2) != nullptr &&
                    ltx2_audio_vae_of(ctx->ltx2) != nullptr &&
                    ctx->scheduler != nullptr;
    if (!ctx->is_ready) {
        fprintf(stderr,
                "%s: LTX-2.5 did not become ready (dit=%s encoder=%s video_vae=%s audio_vae=%s "
                "scheduler=%s)\n", __func__,
                ctx->ltx2 ? "ok" : "FAILED",
                ltx2_encoder_weights_of(ctx->ltx2) ? "ok" : "FAILED",
                ltx2_video_vae_of(ctx->ltx2)       ? "ok" : "FAILED",
                ltx2_audio_vae_of(ctx->ltx2)       ? "ok" : "FAILED",
                ctx->scheduler                     ? "ok" : "FAILED");
        llama_video_diffusion_free(ctx);
        return nullptr;
    }

    // ---- flash attention ---------------------------------------------------
    //
    // `ltx2_set_flash_attn` existed from the first commit of this architecture
    // and WAS NEVER CALLED. `ltx2_ctx::use_flash_attn` defaulted to false, so
    // every LTX-2.5 render this project has ever measured -- on CUDA and on
    // Vulkan alike -- ran the fallback path in ltx2_build_gated_attention_qk:
    // an explicit `ggml_mul_mat` + `ggml_soft_max` that MATERIALISES the full
    // S x S x heads score tensor in f32.
    //
    // What that costs is not a constant factor, which is why it hid. At the
    // 25-frame geometry the fallback is cheap in absolute terms (1536 video
    // tokens -> 302 MiB of scores). At the segment size a long render uses
    // (LTX2_LONG_SEGMENT_FRAMES = 121 frames = 16 latent frames = 6144 tokens
    // at 768x512) the same tensor is 4.6 GiB, written and read back twice per
    // attention, forty-eight blocks per step. That is the whole of why the
    // Vulkan/CUDA gap measured 5x on a 25-frame render and 26x on a 60-second
    // one: the term that blew up is quadratic and it is bandwidth, and a
    // unified-memory host pays for bandwidth at DRAM speed.
    //
    // Turned on by default wherever the model is not pinned to the CPU. The
    // ggml_backend_sched fallback is not a safety net here -- a backend that
    // cannot do GGML_OP_FLASH_ATTN_EXT falls back per-op to the CPU, which for
    // this op would be far SLOWER than the materialising path it replaced --
    // so `LLAMA_LTX2_FLASH_ATTN=0` turns it off, and the CPU device gets
    // the fallback path unconditionally.
    {
        const char * fa_env  = getenv("LLAMA_LTX2_FLASH_ATTN");
        const char * dev_env = getenv("LLAMA_LTX2_DEVICE");
        const bool   cpu_only = dev_env && (strcmp(dev_env, "CPU") == 0 || strcmp(dev_env, "cpu") == 0);
        const bool   fa = fa_env ? (atoi(fa_env) != 0) : !cpu_only;
        ltx2_set_flash_attn(ctx->ltx2, fa);
        fprintf(stderr, "%s: LTX-2.5 attention: %s\n", __func__,
                fa ? "flash (ggml_flash_attn_ext, PREC_F32)"
                   : "materialised scores (mul_mat + soft_max)");
    }

    fprintf(stderr, "%s: LTX-2.5 loaded: transformer + Gemma-4 encoder + conv video VAE + "
                    "audio chain\n", __func__);
    return ctx;
}

// The single loader. Public llama_video_diffusion_load is this with no
// adapter; llama_video_diffusion_load_with_lora is this with one. Model-type
// detection has to happen before anyone can know whether an adapter is even
// applicable, so the adapter is carried down rather than applied out here.
static struct llama_video_ctx * video_diffusion_load_impl(const char * path,
                                                               const char * lora_path,
                                                               float lora_scale) {
    if (!path) {
        fprintf(stderr, "%s: path is NULL\n", __func__);
        return nullptr;
    }

    fprintf(stderr, "%s: loading video model from '%s'\n", __func__, path);

    // Open GGUF file to detect model type
    struct ggml_context * ctx_meta = nullptr;
    struct gguf_init_params gguf_params = {
        /*.no_alloc = */ true,
        /*.ctx      = */ &ctx_meta,
    };

    struct gguf_context * ctx_gguf = gguf_init_from_file(path, gguf_params);
    if (!ctx_gguf) {
        fprintf(stderr, "%s: failed to open GGUF file '%s'\n", __func__, path);
        return nullptr;
    }

    // Detect model type from GGUF metadata
    // Check for model type key: video.model_type
    enum llama_video_type detected_type = LLAMA_VIDEO_UNKNOWN;

    int key_idx = gguf_find_key(ctx_gguf, "video.model_type");
    if (key_idx >= 0) {
        const char * type_str = gguf_get_val_str(ctx_gguf, key_idx);
        if (type_str) {
            if (strcmp(type_str, "svd") == 0 || strcmp(type_str, "SVD") == 0) {
                detected_type = LLAMA_VIDEO_SVD;
            } else if (strcmp(type_str, "svd-xt") == 0 || strcmp(type_str, "SVD-XT") == 0) {
                detected_type = LLAMA_VIDEO_SVD_XT;
            } else if (strcmp(type_str, "cogvideo15") == 0 || strcmp(type_str, "CogVideoX-1.5") == 0) {
                detected_type = LLAMA_VIDEO_COGVIDEO15;
            } else if (strcmp(type_str, "cogvideo") == 0 || strcmp(type_str, "CogVideoX") == 0) {
                detected_type = LLAMA_VIDEO_COGVIDEO;
            } else if (strcmp(type_str, "wan21") == 0 || strcmp(type_str, "Wan2.1") == 0) {
                detected_type = LLAMA_VIDEO_WAN21;
            } else if (strcmp(type_str, "wan22") == 0 || strcmp(type_str, "Wan2.2") == 0) {
                detected_type = LLAMA_VIDEO_WAN22;
            } else if (strcmp(type_str, "hunyuan-video") == 0 || strcmp(type_str, "HunyuanVideo") == 0) {
                detected_type = LLAMA_VIDEO_HUNYUAN_VIDEO;
            } else if (strcmp(type_str, "ltx-video") == 0 || strcmp(type_str, "LTXVideo") == 0) {
                detected_type = LLAMA_VIDEO_LTX_VIDEO;
            } else if (strcmp(type_str, "mochi") == 0 || strcmp(type_str, "Mochi") == 0) {
                detected_type = LLAMA_VIDEO_MOCHI;
            } else if (strcmp(type_str, "animatediff-sd15") == 0) {
                detected_type = LLAMA_VIDEO_ANIMATEDIFF_SD15;
            } else if (strcmp(type_str, "animatediff-sdxl") == 0) {
                detected_type = LLAMA_VIDEO_ANIMATEDIFF_SDXL;
            }
            fprintf(stderr, "%s: detected model type from metadata: %s\n", __func__, type_str);
        }
    }

    // Fall back to the diffusion.* type keys.
    //
    // `video.model_type` is this loader's own convention, but the diffusion
    // model registry (tools/server/server-diffusion-models.cpp) and the image
    // loader both resolve types from `diffusion.type` -> `diffusion.model_type`
    // -> `general.architecture`. A GGUF carrying only the diffusion.* keys was
    // therefore categorised as a video model by the registry, accepted for
    // loading, and then rejected here as an unknown type — a 500 with the file
    // plainly on disk and correctly indexed.
    //
    // Observed with a Wan 2.1 t2v GGUF: diffusion.model_type=wan,
    // general.architecture=diffusion-dit, tensors prefixed "diffusion_model."
    // — matching none of the patterns below. Read the same keys everything
    // else reads.
    if (detected_type == LLAMA_VIDEO_UNKNOWN) {
        int diff_key = gguf_find_key(ctx_gguf, "diffusion.type");
        if (diff_key < 0) {
            diff_key = gguf_find_key(ctx_gguf, "diffusion.model_type");
        }
        if (diff_key >= 0) {
            const char * t = gguf_get_val_str(ctx_gguf, diff_key);
            if (t) {
                if (strcmp(t, "wan") == 0) {
                    // wan.version disambiguates 2.1 from 2.2; absent means 2.1.
                    int ver_key = gguf_find_key(ctx_gguf, "wan.version");
                    const char * ver = ver_key >= 0 ? gguf_get_val_str(ctx_gguf, ver_key) : nullptr;
                    detected_type = (ver && strcmp(ver, "2.2") == 0)
                                        ? LLAMA_VIDEO_WAN22
                                        : LLAMA_VIDEO_WAN21;
                } else if (strcmp(t, "wan_moe") == 0 || strcmp(t, "wan-moe") == 0) {
                    detected_type = LLAMA_VIDEO_WAN22;
                } else if (strcmp(t, "hunyuan_video") == 0 || strcmp(t, "hunyuan-video") == 0) {
                    detected_type = LLAMA_VIDEO_HUNYUAN_VIDEO;
                } else if (strcmp(t, "ltx_video") == 0 || strcmp(t, "ltx-video") == 0) {
                    detected_type = LLAMA_VIDEO_LTX_VIDEO;
                } else if (strcmp(t, "ltxv") == 0) {
                    detected_type = LLAMA_VIDEO_LTX2;
                } else if (strcmp(t, "mochi") == 0) {
                    detected_type = LLAMA_VIDEO_MOCHI;
                } else if (strcmp(t, "cogvideox") == 0 || strcmp(t, "cogvideo") == 0) {
                    detected_type = LLAMA_VIDEO_COGVIDEO;
                } else if (strcmp(t, "svd") == 0) {
                    detected_type = LLAMA_VIDEO_SVD;
                }
                if (detected_type != LLAMA_VIDEO_UNKNOWN) {
                    fprintf(stderr, "%s: detected model type from diffusion.* metadata: %s\n",
                            __func__, t);
                }
            }
        }
    }

    // Fall back to `general.architecture`.
    //
    // LTX-2.5 GGUFs carry none of `video.model_type`, `diffusion.type`, or
    // `diffusion.model_type` — only `general.architecture = "ltxv"` (verified
    // against the real converted file, LTX-2.5-Distilled-Q4_K_M.gguf). The
    // tiers above are therefore all dead code for this model; without this
    // tier the type falls through to the tensor-name heuristics below, where
    // the `proj_in.` substring check would mis-detect it as LTX v1 if any
    // tensor name happened to contain that substring (verified below that it
    // does not, for the current export, but that is incidental — a future
    // export is not guaranteed to avoid it, so resolve from an explicit
    // architecture string first rather than relying on the heuristic tier's
    // absence of a false match).
    if (detected_type == LLAMA_VIDEO_UNKNOWN) {
        int arch_key = gguf_find_key(ctx_gguf, "general.architecture");
        if (arch_key >= 0) {
            const char * arch = gguf_get_val_str(ctx_gguf, arch_key);
            if (arch && strcmp(arch, "ltxv") == 0) {
                detected_type = LLAMA_VIDEO_LTX2;
                fprintf(stderr, "%s: detected model type from general.architecture: %s\n",
                        __func__, arch);
            }
        }
    }

    // If no explicit type, try to detect from tensor naming patterns
    if (detected_type == LLAMA_VIDEO_UNKNOWN) {
        int n_tensors = gguf_get_n_tensors(ctx_gguf);
        for (int i = 0; i < n_tensors && detected_type == LLAMA_VIDEO_UNKNOWN; i++) {
            const char * name = gguf_get_tensor_name(ctx_gguf, i);
            if (strstr(name, "cogvideo.") == name) {
                detected_type = LLAMA_VIDEO_COGVIDEO;
            } else if (strstr(name, "svd.") == name) {
                detected_type = LLAMA_VIDEO_SVD;
            } else if (strstr(name, "wan.") == name) {
                // Check for Wan 2.2 specific tensors
                key_idx = gguf_find_key(ctx_gguf, "wan.version");
                if (key_idx >= 0) {
                    const char * version = gguf_get_val_str(ctx_gguf, key_idx);
                    if (version && strcmp(version, "2.2") == 0) {
                        detected_type = LLAMA_VIDEO_WAN22;
                    } else {
                        detected_type = LLAMA_VIDEO_WAN21;
                    }
                } else {
                    detected_type = LLAMA_VIDEO_WAN21;  // Default to 2.1
                }
            } else if (strstr(name, "video.unet.") == name) {
                // Could be SVD or Wan - check for version hints
                key_idx = gguf_find_key(ctx_gguf, "video.model_name");
                if (key_idx >= 0) {
                    const char * model_name = gguf_get_val_str(ctx_gguf, key_idx);
                    if (model_name) {
                        if (strstr(model_name, "wan") || strstr(model_name, "Wan")) {
                            detected_type = LLAMA_VIDEO_WAN21;
                        } else {
                            detected_type = LLAMA_VIDEO_SVD;
                        }
                    }
                } else {
                    detected_type = LLAMA_VIDEO_SVD;  // Default to SVD
                }
            } else if (strstr(name, "video.dit.") == name) {
                detected_type = LLAMA_VIDEO_COGVIDEO;
            } else if (strstr(name, "motion_module.") == name) {
                // AnimateDiff motion module
                key_idx = gguf_find_key(ctx_gguf, "motion_module.base_model");
                if (key_idx >= 0) {
                    const char * base = gguf_get_val_str(ctx_gguf, key_idx);
                    if (base && strstr(base, "sdxl")) {
                        detected_type = LLAMA_VIDEO_ANIMATEDIFF_SDXL;
                    } else {
                        detected_type = LLAMA_VIDEO_ANIMATEDIFF_SD15;
                    }
                } else {
                    detected_type = LLAMA_VIDEO_ANIMATEDIFF_SD15;
                }
            } else if (strstr(name, "proj_in.") != nullptr) {
                // LTX Video uses proj_in.* tensor naming
                detected_type = LLAMA_VIDEO_LTX_VIDEO;
            }
        }
    }

    if (detected_type == LLAMA_VIDEO_UNKNOWN) {
        fprintf(stderr, "%s: unable to detect video model type from GGUF metadata\n", __func__);
        gguf_free(ctx_gguf);
        if (ctx_meta) ggml_free(ctx_meta);
        return nullptr;
    }

    // Auto-upgrade CogVideoX to CogVideoX-1.5 if patch_size_t is present
    if (detected_type == LLAMA_VIDEO_COGVIDEO) {
        key_idx = gguf_find_key(ctx_gguf, "cogvideo.patch_size_t");
        if (key_idx >= 0) {
            int patch_size_t = (int)gguf_get_val_u32(ctx_gguf, key_idx);
            if (patch_size_t >= 2) {
                detected_type = LLAMA_VIDEO_COGVIDEO15;
                fprintf(stderr, "%s: detected CogVideoX-1.5 (patch_size_t=%d)\n", __func__, patch_size_t);
            }
        }
    }

    fprintf(stderr, "%s: detected video model type: %s\n", __func__,
            llama_video_type_name(detected_type));

    // Close the detection context - we'll reopen in specific loaders
    gguf_free(ctx_gguf);
    if (ctx_meta) ggml_free(ctx_meta);

    // Wan needs its companion VAE + UMT5-XXL text encoder discovered from the
    // DiT's directory; the generic single-file path below cannot express that.
    // (Other multi-file video architectures — HunyuanVideo, Mochi, LTX Video,
    // AnimateDiff — have the same shape but no convention list to search yet,
    // so they keep the existing DiT-only behaviour.)
    if (detected_type == LLAMA_VIDEO_WAN21 || detected_type == LLAMA_VIDEO_WAN22) {
        return load_wan_video_with_sidecars(path, detected_type);
    }

    // LTX-2.5, intercepted the same way (Task 9 step 1). Everything below this
    // point loads a single GGUF through llama_dit_load and then marks
    // LTX2 not-ready; this path loads the real four-file model instead.
    if (detected_type == LLAMA_VIDEO_LTX2) {
        return load_ltx2_with_sidecars(path, lora_path, lora_scale);
    }

    // Create video context with detected type
    struct llama_video_params params = llama_video_diffusion_default_params(detected_type);
    struct llama_video_ctx * ctx = new (std::nothrow) llama_video_ctx();
    if (!ctx) {
        fprintf(stderr, "%s: failed to allocate video context\n", __func__);
        return nullptr;
    }

    // Initialize context
    ctx->params = params;
    ctx->vae = nullptr;
    ctx->text_encoder = nullptr;
    ctx->text_encoder_2 = nullptr;
    ctx->unet = nullptr;
    ctx->scheduler = nullptr;
    ctx->motion_module = nullptr;
    ctx->svd_unet = nullptr;
    ctx->svd_image_encoder = nullptr;
    ctx->cogvideo_dit = nullptr;
    ctx->wan_dit = nullptr;
    ctx->ltx2 = nullptr;
    ctx->ltx2_audio = nullptr;
    ctx->rng_seeded = false;
    ctx->is_ready = false;
    ctx->progress_callback = nullptr;
    ctx->progress_callback_user_data = nullptr;
    ctx->memory_params = params.memory;

    // Load the appropriate model based on detected type
    bool load_success = false;

    switch (detected_type) {
        case LLAMA_VIDEO_SVD:
        case LLAMA_VIDEO_SVD_XT:
            // Load SVD 3D U-Net
            ctx->svd_unet = llama_svd_unet_load(path);
            load_success = (ctx->svd_unet != nullptr);
            break;

        case LLAMA_VIDEO_COGVIDEO:
        case LLAMA_VIDEO_COGVIDEO15:
            // ── THE COGVIDEOX REFUSAL, AND WHY IT IS STILL HERE IN ROUND 5 ──
            //
            // THE REASON CHANGED, SO THE TEXT DID. Rounds 1-3 refused because
            // there was nothing below the DiT: no causal 3-D VAE decoder, no T5
            // wiring. BOTH NOW EXIST and both are at reference parity
            // (`test-cogvideox-vae`, `test-cogvideox-t5`), and round 4 composed
            // them into a real render. Leaving the old text in place would have
            // sent the next reader looking for a decoder that is sitting in
            // this same tree.
            //
            // What is missing is THIS ENTRY POINT'S SHAPE, not a component.
            // `llama_video_diffusion_load` takes ONE path and CogVideoX
            // needs THREE GGUFs -- transformer, VAE and T5 -- and the render
            // also needs a fourth conditioning scheme and a third latent
            // layout inside an 11k-line function that eight architectures share.
            // Until that plumbing is written, `tools/cogvideox-render` is the
            // supported path and it calls only individually golden-tested entry
            // points. Three specific things must land WITH the wiring, and they
            // are listed here rather than in a document because this is where
            // someone will be standing when they need them:
            //
            //   * `get_video_latent_scaling_factor` returns 0.7 for
            //     LLAMA_VIDEO_COGVIDEO, which is the 5B constant. The 2b
            //     value is 1.15258431 and it is READ FROM THE VAE GGUF. Delete
            //     the function's CogVideoX case; do not "correct" it, because
            //     the constant is per-checkpoint and not per-enum.
            //   * `llama_video_diffusion_check_frames` knows neither of
            //     CogVideoX's two grid rules. Width and height must be
            //     multiples of 16 (spatial 8 x patch 2) and the frame count
            //     must land on the r*(LF-1)+1 lattice. Both are enforced in the
            //     render tool today.
            //   * `video_cogvideo_backend_fits` costs the DiT only.
            //     `llama_cogvideo_vae_decode_bytes` is budget-aware and
            //     correct and must be added to it, or admission passes a
            //     geometry the decode cannot allocate.
            if (!getenv("LLAMA_COGVIDEO_SCAFFOLD")) {
                fprintf(stderr,
                        "%s: refusing to load CogVideoX through this entry point. The DiT, "
                        "the causal 3-D VAE decoder, the T5 conditioning and the noise "
                        "schedule are all built and at reference parity -- what is missing "
                        "is the multi-file plumbing: CogVideoX needs THREE GGUFs "
                        "(transformer, VAE, T5) and this function takes one path. Use "
                        "tools/cogvideox-render, which composes the four verified "
                        "components. Set LLAMA_COGVIDEO_SCAFFOLD=1 to load the "
                        "transformer alone for development.\n",
                        __func__);
                load_success = false;
                break;
            }
            // Load CogVideoX 3D DiT (same loader for both versions)
            ctx->cogvideo_dit = llama_cogvideo_dit_load(path);
            load_success = (ctx->cogvideo_dit != nullptr);
            break;

        case LLAMA_VIDEO_WAN21:
        case LLAMA_VIDEO_WAN22:
            // Load Wan DiT (cross-attention DiT for video)
            ctx->wan_dit = llama_dit_load(path);
            load_success = (ctx->wan_dit != nullptr);
            break;

        case LLAMA_VIDEO_HUNYUAN_VIDEO:
        case LLAMA_VIDEO_MOCHI:
        case LLAMA_VIDEO_LTX_VIDEO:
        case LLAMA_VIDEO_LTX2:
            // HunyuanVideo/Mochi/LTX Video/LTX-2.5 use shared DiT infrastructure
            ctx->wan_dit = llama_dit_load(path);
            load_success = (ctx->wan_dit != nullptr);
            break;

        case LLAMA_VIDEO_ANIMATEDIFF_SD15:
        case LLAMA_VIDEO_ANIMATEDIFF_SDXL:
            // Load motion module for AnimateDiff
            ctx->motion_module = llama_motion_module_load(path);
            load_success = (ctx->motion_module != nullptr);
            break;

        default:
            fprintf(stderr, "%s: unsupported video model type: %d\n", __func__, detected_type);
            break;
    }

    if (!load_success) {
        fprintf(stderr, "%s: failed to load video model tensors\n", __func__);
        llama_video_diffusion_free(ctx);
        return nullptr;
    }

    // Create scheduler for all model types
    struct llama_scheduler_params sched_params = llama_scheduler_default_params();
    sched_params.scheduler_type = params.scheduler_type;
    sched_params.prediction_type = params.prediction_type;
    ctx->scheduler = llama_scheduler_create(sched_params);

    // Mark as ready based on model type
    switch (detected_type) {
        case LLAMA_VIDEO_SVD:
        case LLAMA_VIDEO_SVD_XT:
            // SVD needs 3D U-Net and scheduler (no text encoder required)
            ctx->is_ready = (ctx->svd_unet != nullptr && ctx->scheduler != nullptr);
            break;

        case LLAMA_VIDEO_WAN21:
        case LLAMA_VIDEO_WAN22:
        case LLAMA_VIDEO_HUNYUAN_VIDEO:
        case LLAMA_VIDEO_MOCHI:
        case LLAMA_VIDEO_LTX_VIDEO:
        case LLAMA_VIDEO_LTX2:
            // Multi-file architectures: the DiT alone cannot generate. Every one
            // of these needs a 3D VAE to decode latents and a text encoder to
            // encode the prompt, and this single-file path loaded neither — it
            // was handed one GGUF and has no way to find the rest.
            //
            // This arm used to read `wan_dit && scheduler`, which is exactly the
            // rule that let a DiT-only Wan context report ready and then die in
            // decode_latents at `if (!ctx->vae)`. Fail closed instead.
            //
            // Wan reaches this arm only if the interception in
            // llama_video_diffusion_load() is ever moved or removed —
            // load_wan_video_with_sidecars() handles WAN21/WAN22 before we get
            // here and returns its own context. Keeping Wan listed makes the
            // backstop fail closed rather than silently re-arming the old bug.
            //
            // HunyuanVideo/Mochi/LTX genuinely land here today: they have the
            // same multi-file shape but no convention filename list to discover
            // sidecars from, so there is nothing to load and nothing to be ready
            // for. They remain loadable with explicit paths via
            // llama_video_diffusion_create(), which checks vae and
            // text_encoder properly.
            //
            // LTX-2.5 (LLAMA_VIDEO_LTX2) is different: it has no loader at
            // all yet (Task 7), so unlike its neighbours above it is ALSO
            // fail-closed in llama_video_diffusion_create()'s readiness
            // switch, not just here.
            ctx->is_ready = false;
            fprintf(stderr,
                    "%s: '%s' is a multi-file video architecture (%s); loading it from a single "
                    "GGUF gives a DiT with no VAE and no text encoder, which cannot generate. "
                    "Marking not-ready rather than failing later at latent decode.\n",
                    __func__, path, llama_video_type_name(detected_type));
            break;

        case LLAMA_VIDEO_COGVIDEO:
        case LLAMA_VIDEO_COGVIDEO15:
            // CogVideoX needs DiT and scheduler
            ctx->is_ready = (ctx->cogvideo_dit != nullptr && ctx->scheduler != nullptr);
            break;

        case LLAMA_VIDEO_ANIMATEDIFF_SD15:
        case LLAMA_VIDEO_ANIMATEDIFF_SDXL:
            // AnimateDiff needs motion module (U-Net and VAE loaded separately)
            ctx->is_ready = (ctx->motion_module != nullptr && ctx->scheduler != nullptr);
            break;

        default:
            ctx->is_ready = false;
            break;
    }

    fprintf(stderr, "%s: video model loaded successfully (ready=%s)\n",
            __func__, ctx->is_ready ? "true" : "false");

    return ctx;
}

struct llama_video_ctx * llama_video_diffusion_load(const char * path) {
    return video_diffusion_load_impl(path, nullptr, 0.0f);
}

struct llama_video_ctx * llama_video_diffusion_load_with_lora(
        const char * path, const char * lora_path, float lora_scale) {
    if (!lora_path || !lora_path[0]) {
        // An empty adapter is the no-adapter load, so there is exactly one
        // behaviour to reason about and no 'was an adapter requested' flag
        // travelling alongside it.
        return video_diffusion_load_impl(path, nullptr, 0.0f);
    }
    return video_diffusion_load_impl(path, lora_path, lora_scale);
}

const char * llama_video_diffusion_lora_path(
        const struct llama_video_ctx * ctx) {
    // Only LTX-2.5 can hold an adapter today; every other architecture returns
    // "" because none was merged, which is true whether or not one was offered
    // -- an offered-and-refused adapter fails the load rather than landing here.
    if (ctx && ctx->ltx2) {
        return ltx2_lora_path_of(ctx->ltx2);
    }
    return "";
}

float llama_video_diffusion_lora_scale(
        const struct llama_video_ctx * ctx) {
    if (ctx && ctx->ltx2) {
        return ltx2_lora_scale_of(ctx->ltx2);
    }
    return 0.0f;
}

void llama_video_diffusion_free(struct llama_video_ctx * ctx) {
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
    if (ctx->unet) {
        llama_unet_free(ctx->unet);
    }
    if (ctx->scheduler) {
        llama_scheduler_free(ctx->scheduler);
    }
    if (ctx->motion_module) {
        llama_motion_module_free(ctx->motion_module);
    }
    if (ctx->svd_unet) {
        llama_svd_unet_free(ctx->svd_unet);
    }
    if (ctx->cogvideo_dit) {
        llama_cogvideo_dit_free(ctx->cogvideo_dit);
    }
    if (ctx->wan_dit) {
        llama_dit_free(ctx->wan_dit);
    }
    if (ctx->ltx2_audio) {
        ltx2_free_audio(ctx->ltx2_audio);
    }
    if (ctx->ltx2) {
        ltx2_free(ctx->ltx2);
    }

    delete ctx;
}

//
// Video resource management
//

void llama_video_diffusion_free_video(struct llama_video * video) {
    if (!video) return;

    if (video->frames) {
        for (int i = 0; i < video->num_frames; i++) {
            llama_image_free(&video->frames[i]);
        }
        delete[] video->frames;
    }

    delete video;
}

bool llama_video_diffusion_export(
    const struct llama_video * video,
    const char * path,
    const char * codec,
    int bitrate
) {
    return llama_video_diffusion_export_av(video, path, codec, bitrate,
                                                nullptr, 0, 0, 0, nullptr);
}

bool llama_video_diffusion_export_av(
    const struct llama_video * video,
    const char * path,
    const char * codec,
    int bitrate,
    const float * pcm,
    int n_frames,
    int n_channels,
    int sample_rate,
    bool * audio_muxed
) {
    if (audio_muxed) { *audio_muxed = false; }

    if (!video || !path || !video->frames) {
        return false;
    }

    // Check if FFmpeg support is available
    if (!llama_video_available()) {
        fprintf(stderr, "%s: FFmpeg support not available\n", __func__);
        return false;
    }

    const bool want_audio = pcm != nullptr && n_frames > 0 && n_channels > 0 && sample_rate > 0;

    // Open video writer
    struct llama_video_writer_ctx * writer = llama_video_write_open_av(
        path,
        video->width,
        video->height,
        (double)video->fps,
        codec,
        bitrate,  // 0 = constant quality (see llama_video_write_open_av); >0 = that rate
        want_audio ? sample_rate : 0,
        want_audio ? n_channels : 0
    );

    if (!writer) {
        fprintf(stderr, "%s: failed to open video writer\n", __func__);
        return false;
    }

    // AUDIO FIRST. av_interleaved_write_frame will not emit a stream's packet
    // until it has a packet from every other stream to order it against, so
    // whichever stream is written first is the one it buffers. Audio packets
    // are a small fraction of video packets, so feeding the whole track in
    // first buffers the cheap side.
    //
    // The caveat that buys: peak muxer memory grows with the DURATION of the
    // clip, because the entire audio track is queued before the first frame
    // arrives. At LTX-2.5's ~1 s that is tens of kilobytes. A long-form
    // caller should interleave the two in chunks instead -- the writer API
    // supports it (llama_video_write_audio may be called repeatedly),
    // this convenience wrapper does not use it.
    bool success = true;
    if (want_audio && llama_video_writer_has_audio(writer)) {
        // THE SAME GAIN THE WAV GETS. ltx2_audio_to_wav applies
        // ltx2_audio_export_gain to the identical buffer, so a client that
        // plays the container and a client that plays the base64 WAV hear the
        // same levels rather than two exports that disagree by a dB.
        const size_t n_samp = (size_t) n_frames * (size_t) n_channels;
        const float g = ltx2_audio_export_gain(pcm, n_samp);
        if (g == 1.0f) {
            success = llama_video_write_audio(writer, pcm, n_frames);
        } else {
            std::vector<float> scaled(n_samp);
            for (size_t i = 0; i < n_samp; i++) { scaled[i] = pcm[i] * g; }
            success = llama_video_write_audio(writer, scaled.data(), n_frames);
        }
        if (!success) {
            fprintf(stderr, "%s: failed to write the audio track\n", __func__);
        }
    }

    // Write all frames
    if (success) {
        for (int i = 0; i < video->num_frames; i++) {
            if (!llama_video_write(writer, &video->frames[i])) {
                fprintf(stderr, "%s: failed to write frame %d\n", __func__, i);
                success = false;
                break;
            }
        }
    }

    // Read the fact off the writer BEFORE closing it, and only claim it if the
    // whole write succeeded -- a half-written container is not one that carries
    // audio, whatever streams its header declares.
    if (audio_muxed) {
        *audio_muxed = success && llama_video_writer_has_audio(writer);
    }

    llama_video_write_close(writer);
    return success;
}

//
// Low-level API
//

struct ggml_tensor * llama_video_diffusion_create_noise(
    struct llama_video_ctx * ctx,
    struct ggml_context * gctx,
    int width,
    int height,
    int num_frames,
    int64_t seed
) {
    if (!ctx || !gctx) return nullptr;
    if (!validate_video_dimensions(width, height, num_frames)) {
        fprintf(stderr, "%s: invalid dimensions %dx%d x %d frames\n",
                __func__, width, height, num_frames);
        return nullptr;
    }

    // Calculate latent dimensions
    int latent_width = width / VAE_DOWNSCALE_FACTOR;
    int latent_height = height / VAE_DOWNSCALE_FACTOR;
    int latent_channels = get_video_latent_channels(ctx->params.type);

    // Create noise tensor: [num_frames, channels, height, width]
    // Using 4D tensor for batch of frames
    struct ggml_tensor * noise = vd_new_tensor_4d(gctx, __func__, GGML_TYPE_F32,
        latent_width, latent_height, latent_channels, num_frames);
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
    generate_video_noise(data, n, ctx->rng);

    return noise;
}

struct ggml_tensor * llama_video_diffusion_encode_frames(
    struct llama_video_ctx * ctx,
    struct ggml_context * gctx,
    const struct llama_video * video
) {
    if (!ctx || !gctx || !video || !video->frames) return nullptr;
    if (!ctx->vae) {
        fprintf(stderr, "%s: VAE not loaded\n", __func__);
        return nullptr;
    }

    int width = video->width;
    int height = video->height;
    int num_frames = video->num_frames;
    int latent_width = width / VAE_DOWNSCALE_FACTOR;
    int latent_height = height / VAE_DOWNSCALE_FACTOR;
    int latent_channels = get_video_latent_channels(ctx->params.type);
    bool wan_model = is_wan_video_model(ctx->params.type);

    // Create output tensor for all latents
    struct ggml_tensor * latents = vd_new_tensor_4d(gctx, __func__, GGML_TYPE_F32,
        latent_width, latent_height, latent_channels, num_frames);
    if (!latents) return nullptr;

    float scaling = get_video_latent_scaling_factor(ctx->params.type);

    // ── ONE ARENA PER FRAME (Phase 3), same reasoning as decode_latents ──────
    //
    // The source frame tensor and the VAE encoder's intermediates used to
    // accumulate in the caller's render-long context, one set per frame, none
    // of it needed after the latent has been copied out. `latents` is the only
    // thing that outlives an iteration and it lives in `gctx`.
    const size_t encode_arena = llama_video_diffusion_decode_bytes(ctx->params.type,
                                                                        width, height);

    // Encode each frame
    size_t frame_size = (size_t)latent_width * latent_height * latent_channels;
    for (int f = 0; f < num_frames; f++) {
        const struct llama_image * frame = &video->frames[f];

        video_scope scope(__func__, encode_arena);
        if (!scope) continue;

        // Convert image to tensor
        struct ggml_tensor * img_tensor = llama_media_to_tensor(scope.ctx, frame);
        if (!img_tensor) continue;

        // Normalize to [-1, 1]
        float * img_data = (float *)img_tensor->data;
        size_t img_n = ggml_nelements(img_tensor);
        for (size_t i = 0; i < img_n; i++) {
            img_data[i] = img_data[i] * 2.0f - 1.0f;
        }

        // Encode to latent
        struct ggml_tensor * latent = llama_vae_encode(ctx->vae, scope.ctx, img_tensor);
        if (!latent) continue;

        // Copy to output with appropriate scaling/normalization
        float * dst = (float *)latents->data + f * frame_size;
        float * src = (float *)latent->data;
        size_t src_elements = ggml_nelements(latent);
        size_t copy_size = std::min(frame_size, src_elements);

        if (wan_model) {
            // Wan: per-channel normalization (z - mean) / std
            int spatial = latent_width * latent_height;
            for (int c = 0; c < latent_channels && c * spatial < (int)copy_size; c++) {
                for (int i = 0; i < spatial; i++) {
                    dst[c * spatial + i] = (src[c * spatial + i] - WAN_LATENTS_MEAN[c]) / WAN_LATENTS_STD[c];
                }
            }
        } else {
            // Standard: global scaling
            for (size_t i = 0; i < copy_size; i++) {
                dst[i] = src[i] * scaling;
            }
        }
    }

    return latents;
}

// Decode a whole clip through the VAE's 3D causal decoder, streaming the
// temporal feature cache across latent frames. Returns null on any failure --
// there is deliberately no fallback to the per-frame loop, because that loop
// would produce a DIFFERENT NUMBER OF FRAMES than the caller was promised.
static struct llama_video * decode_latents_temporal(
    struct llama_video_ctx * ctx,
    const struct ggml_tensor * latents,
    int fps,
    int latent_width, int latent_height, int latent_channels, int latent_frames
) {
    if (!llama_vae_has_temporal_upsampling(ctx->vae)) {
        fprintf(stderr, "%s: this VAE has no temporal upsampling, but the caller sized its "
                        "latents as if it did -- refusing rather than returning a clip %dx "
                        "shorter than was asked for\n", __func__, 4);
        return nullptr;
    }

    const int out_frames = llama_vae_video_frames_for_latents(ctx->vae, latent_frames);
    const int width      = latent_width  * VAE_DOWNSCALE_FACTOR;
    const int height     = latent_height * VAE_DOWNSCALE_FACTOR;
    if (out_frames < 1) { return nullptr; }

    // One arena for the denormalised clip latent AND the decoded clip. Unlike
    // the per-frame loop this cannot be O(1) in clip length: the causal cache
    // is what makes frame f depend on frame f-1, so the frames cannot be
    // decoded in independent arenas. Budgeted explicitly rather than guessed.
    const size_t lat_bytes = (size_t) latent_width * latent_height * latent_channels
                             * latent_frames * sizeof(float);
    const size_t pix_bytes = (size_t) width * height * 3 * out_frames * sizeof(float);
    video_scope scope(__func__, lat_bytes + pix_bytes + 64u * 1024u * 1024u);
    if (!scope) {
        fprintf(stderr, "%s: could not take a %.1f MiB arena for a %d-frame clip decode\n",
                __func__, (double) (lat_bytes + pix_bytes) / (1024.0 * 1024.0), out_frames);
        return nullptr;
    }

    struct ggml_tensor * clip_latent = vd_new_tensor_4d(scope.ctx, __func__, GGML_TYPE_F32,
        latent_width, latent_height, latent_channels, latent_frames);
    if (!clip_latent) { return nullptr; }

    // Wan per-channel denormalisation, exactly as the per-frame loop does it --
    // latent * std + mean, per channel, per frame.
    const size_t frame_size = (size_t) latent_width * latent_height * latent_channels;
    const int    spatial    = latent_width * latent_height;
    for (int f = 0; f < latent_frames; f++) {
        const float * src = (const float *) latents->data + (size_t) f * frame_size;
        float * dst = (float *) clip_latent->data + (size_t) f * frame_size;
        for (int c = 0; c < latent_channels; c++) {
            for (int i = 0; i < spatial; i++) {
                dst[c * spatial + i] = src[c * spatial + i] * WAN_LATENTS_STD[c] + WAN_LATENTS_MEAN[c];
            }
        }
    }

    struct ggml_tensor * pixels = llama_vae_decode_video_3d(ctx->vae, scope.ctx, clip_latent);
    if (!pixels) {
        fprintf(stderr, "%s: llama_vae_decode_video_3d failed\n", __func__);
        return nullptr;
    }
    if (pixels->ne[3] != out_frames) {
        fprintf(stderr, "%s: the decoder returned %lld frames but the 1 + 4*(F-1) contract "
                        "says %d; failing rather than serving a clip of the wrong length\n",
                __func__, (long long) pixels->ne[3], out_frames);
        return nullptr;
    }

    struct llama_video * video = new (std::nothrow) llama_video();
    if (!video) { return nullptr; }
    video->num_frames = out_frames;
    video->width      = width;
    video->height     = height;
    video->fps        = fps;
    video->frames     = new (std::nothrow) llama_image[out_frames];
    if (!video->frames) { delete video; return nullptr; }

    // ONE scratch frame, reused. Allocating a tensor per frame would put another
    // whole clip's worth of pixels in this arena -- 81 MiB at 832x480 x 17,
    // which the budget above does not carry -- for no benefit:
    // llama_tensor_to_media copies into the frame's own heap buffer, so
    // nothing here outlives an iteration.
    const size_t per_frame = (size_t) width * height * 3;
    struct ggml_tensor * img = vd_new_tensor_3d(scope.ctx, __func__, GGML_TYPE_F32,
                                                width, height, 3);
    if (!img) { llama_video_diffusion_free_video(video); return nullptr; }
    for (int f = 0; f < out_frames; f++) {
        const float * src = (const float *) pixels->data + (size_t) f * per_frame;
        float * dst = (float *) img->data;
        for (size_t i = 0; i < per_frame; i++) {
            float v = (src[i] + 1.0f) / 2.0f;
            dst[i] = std::max(0.0f, std::min(1.0f, v));
        }
        video->frames[f] = llama_tensor_to_media(img);
    }
    return video;
}

// ── THE CLIP DECODE, FOR CALLERS THAT SIZED THEIR LATENTS IN LATENT FRAMES ──
//
// `latents_are_temporal` is the whole gate, and it is a PARAMETER rather than
// state on `ctx` so it cannot go stale between a generation that set it and a
// decode that reads it.
//
// Wan's VAE has temporal compression 4, and the pipeline pretended it was 1:
// every caller allocated one latent frame per requested PIXEL frame and decoded
// each independently, so each frame was reconstructed with a causal history of
// ZEROS rather than the previous frame's activations. Frame 0 was right (its
// history genuinely is zeros); frames 1..N were not. Measured against diffusers
// on the real GGUF at 64x64, decoding with a zeroed causal history moves the
// output by max 1.27 / mean 0.26 on a [-1.23, 1.23] range.
//
// Fixing that means changing what a latent frame MEANS, so only a caller that
// converted its request (N pixel frames -> F = 1 + (N-1)/4 latent frames) may
// ask for it. Every other caller -- img2vid, vid2vid, interpolate, the tiled
// decoder -- still allocates one latent per pixel frame and passes false here,
// and gets the byte-for-byte loop it always got. Converting them is separate
// work; doing it implicitly here would silently quadruple their clip length.
static struct llama_video * decode_latents_impl(
    struct llama_video_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * latents,
    int fps,
    bool latents_are_temporal
);

struct llama_video * llama_video_diffusion_decode_latents(
    struct llama_video_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * latents,
    int fps
) {
    return decode_latents_impl(ctx, gctx, latents, fps, /*latents_are_temporal=*/false);
}

static struct llama_video * decode_latents_impl(
    struct llama_video_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * latents,
    int fps,
    bool latents_are_temporal
) {
    if (!ctx || !gctx || !latents) return nullptr;
    if (!ctx->vae) {
        fprintf(stderr, "%s: VAE not loaded\n", __func__);
        return nullptr;
    }

    // Get dimensions from latent tensor
    int latent_width = latents->ne[0];
    int latent_height = latents->ne[1];
    int num_frames = latents->ne[3];

    if (latents_are_temporal) {
        struct llama_video * v =
            decode_latents_temporal(ctx, latents, fps, latent_width, latent_height,
                                    (int) latents->ne[2], num_frames);
        if (v) { return v; }
        fprintf(stderr, "%s: the 3D causal clip decode failed; failing the render rather than "
                        "falling back to the per-frame decode, which would silently return a "
                        "clip of a different length\n", __func__);
        return nullptr;
    }

    int width = latent_width * VAE_DOWNSCALE_FACTOR;
    int height = latent_height * VAE_DOWNSCALE_FACTOR;

    // Allocate video structure
    struct llama_video * video = new (std::nothrow) llama_video();
    if (!video) return nullptr;

    video->num_frames = num_frames;
    video->width = width;
    video->height = height;
    video->fps = fps;
    video->frames = new (std::nothrow) llama_image[num_frames];
    if (!video->frames) {
        delete video;
        return nullptr;
    }

    float scaling = get_video_latent_scaling_factor(ctx->params.type);
    int latent_channels = latents->ne[2];
    bool wan_model = is_wan_video_model(ctx->params.type);
    size_t frame_size = (size_t)latent_width * latent_height * latent_channels;

    // ── ONE ARENA PER FRAME (Phase 3) ────────────────────────────────────────
    //
    // This loop used to put every frame's latent AND every frame's decoded
    // pixels -- plus whatever the VAE decoder allocates into the arena it is
    // handed -- into the caller's single render-long context, and free none of
    // it until the render was over. Decode alone was therefore
    // O(frames x W x H x 3), and it is why the whole-render bound had to carry
    // a `frames * W * H * 12` term.
    //
    // Nothing here outlives an iteration: `llama_tensor_to_media` copies
    // the pixels into the frame's own heap buffer. So the arena is per frame,
    // and decode peak is now ONE frame regardless of clip length. `gctx` is
    // still taken for API compatibility and is deliberately no longer written.
    const size_t decode_arena = llama_video_diffusion_decode_bytes(ctx->params.type,
                                                                        width, height);
    (void) gctx;

    // Decode each frame
    // ── A FRAME THAT CANNOT BE DECODED IS A FAILED RENDER ───────────────────
    //
    // Phase 3 review, finding 12. These three failure paths used to set
    // `frames[f].data = nullptr` and `continue`, returning a clip with HOLES --
    // and nothing downstream checks `frames[f].data`, so the hole reached the
    // muxer. This branch fixed exactly that pattern one loop up ("a failed step
    // is a failed render") while introducing the per-frame arena that makes the
    // decode variant reachable per frame rather than once for the whole clip.
    // Same rule, same loop shape.
    for (int f = 0; f < num_frames; f++) {
        video_scope scope(__func__, decode_arena);
        if (!scope) {
            fprintf(stderr, "%s: could not take a decode arena for frame %d/%d; failing the "
                            "render rather than returning a clip with a hole in it\n",
                    __func__, f + 1, num_frames);
            llama_video_diffusion_free_video(video);
            return nullptr;
        }

        // Create single-frame latent tensor
        struct ggml_tensor * frame_latent = vd_new_tensor_3d(scope.ctx, __func__, GGML_TYPE_F32,
            latent_width, latent_height, latent_channels);
        if (!frame_latent) {
            fprintf(stderr, "%s: could not allocate frame %d/%d; failing the render\n",
                    __func__, f + 1, num_frames);
            llama_video_diffusion_free_video(video);
            return nullptr;
        }

        // Copy and denormalize/unscale
        const float * src = (const float *)latents->data + f * frame_size;
        float * dst = (float *)frame_latent->data;

        if (wan_model) {
            // Wan: per-channel denormalization: latent * std + mean
            int spatial = latent_width * latent_height;
            for (int c = 0; c < latent_channels; c++) {
                for (int i = 0; i < spatial; i++) {
                    dst[c * spatial + i] = src[c * spatial + i] * WAN_LATENTS_STD[c] + WAN_LATENTS_MEAN[c];
                }
            }
        } else {
            // Standard: global unscaling
            for (size_t i = 0; i < frame_size; i++) {
                dst[i] = src[i] / scaling;
            }
        }

        // Decode
        struct ggml_tensor * img_tensor = llama_vae_decode(ctx->vae, scope.ctx, frame_latent);
        if (!img_tensor) {
            fprintf(stderr, "%s: VAE decode failed on frame %d/%d; failing the render\n",
                    __func__, f + 1, num_frames);
            llama_video_diffusion_free_video(video);
            return nullptr;
        }

        // Normalize from [-1, 1] to [0, 1] and clamp
        float * img_data = (float *)img_tensor->data;
        size_t img_n = ggml_nelements(img_tensor);
        for (size_t i = 0; i < img_n; i++) {
            img_data[i] = (img_data[i] + 1.0f) / 2.0f;
            img_data[i] = std::max(0.0f, std::min(1.0f, img_data[i]));
        }

        // Convert to image
        video->frames[f] = llama_tensor_to_media(img_tensor);
    }

    return video;
}

//
// Temporal attention
//

struct ggml_tensor * llama_video_temporal_attention(
    struct llama_video_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * x
) {
    if (!ctx || !gctx || !x) return nullptr;

    // x has shape [width, height, channels, num_frames]
    // Temporal attention operates across the frame dimension

    int64_t w = x->ne[0];
    int64_t h = x->ne[1];
    int64_t c = x->ne[2];
    int64_t t = x->ne[3];  // number of frames

    if (t <= 1) {
        // Single frame, no temporal attention needed
        return x;
    }

    // Reshape for temporal attention: [spatial, channels, frames]
    // Flatten spatial dimensions: (w*h, c, t)
    struct ggml_tensor * x_flat = ggml_reshape_3d(gctx, x, w * h, c, t);

    // Permute to [c, t, w*h] for attention over temporal dimension
    x_flat = ggml_permute(gctx, x_flat, 1, 2, 0, 3);  // [c, t, spatial]
    x_flat = ggml_cont(gctx, x_flat);

    // For now, implement simple temporal mixing (full attention would need Q/K/V weights)
    // This is a placeholder - real implementation uses motion module weights

    // Simple temporal smoothing via averaging adjacent frames
    // In production, this uses proper attention with learned weights
    struct ggml_tensor * out = vd_new_tensor_3d(gctx, __func__, GGML_TYPE_F32, c, t, w * h);
    if (!out) return nullptr;

    // Copy data (placeholder for attention computation)
    // Real implementation: Q = x @ W_q, K = x @ W_k, V = x @ W_v
    // attn = softmax(Q @ K^T / sqrt(d)) @ V
    memcpy(out->data, x_flat->data, ggml_nbytes(x_flat));

    // Permute back and reshape to original
    out = ggml_permute(gctx, out, 2, 0, 1, 3);  // [spatial, c, t]
    out = ggml_cont(gctx, out);
    out = ggml_reshape_4d(gctx, out, w, h, c, t);

    return out;
}

struct ggml_tensor * llama_video_diffusion_denoise_step(
    struct llama_video_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * latents,
    struct ggml_tensor * text_embed,
    struct ggml_tensor * uncond_embed,
    int timestep,
    float cfg_scale
) {
    if (!ctx || !gctx || !latents) return nullptr;

    // ── FAULT INJECTION: "the forward pass failed" ─────────────────────────
    //
    // Phase 4, the Phase-3 reviewer's closing recommendation. The Phase-3 fix
    // made all fifteen forward call sites below `return nullptr` on failure,
    // and the phase report then argued the path was unreachable-by-design
    // because admission refuses such requests first. The reviewer's answer:
    //
    //     "the path is reachable on three counts, and an untested reachable
    //      failure path is how this review's original blocker got written in
    //      the first place."
    //
    // He is right, and the three counts are now two -- finding 18 closed the
    // ungated architectures above -- but TOCTOU and a mis-calibrated per-token
    // cost remain, so this is load-bearing code, not dead code. This hook is
    // how it gets exercised: arming it puts denoise_step in EXACTLY the state
    // those fifteen guards produce, and the test then proves the state
    // propagates out of the sampling loop, out of txt2vid, and reaches the
    // server as a 500 rather than a video with holes in it.
    //
    // OFF UNLESS THE ENV VAR IS THE EXACT TOKEN. Not "set", not "truthy" --
    // exact, so a stray `LLAMA_VIDEO_FAULT_FORWARD=0` in a unit file
    // cannot arm a fault in production. Asserted by
    // test_forward_fault_is_disarmed_by_default.
    if (llama_video_diffusion_forward_fault_armed()) {
        fprintf(stderr,
                "%s: FAULT INJECTION ACTIVE (LLAMA_VIDEO_FAULT_FORWARD=fail) -- reporting "
                "the forward pass as failed. A render must not survive this.\n",
                __func__);
        return nullptr;
    }

    if (!ctx->scheduler) {
        fprintf(stderr, "%s: scheduler not initialized\n", __func__);
        return nullptr;
    }

    // Check if we have Wan DiT, CogVideoX DiT, SVD U-Net, or regular U-Net
    bool use_wan_dit = (ctx->wan_dit != nullptr);
    bool use_cogvideo_dit = (ctx->cogvideo_dit != nullptr);
    bool use_svd_unet = (ctx->svd_unet != nullptr);
    if (!use_wan_dit && !use_cogvideo_dit && !use_svd_unet && !ctx->unet) {
        fprintf(stderr, "%s: no denoiser model loaded (Wan DiT, CogVideoX DiT, SVD U-Net, or U-Net)\n", __func__);
        return nullptr;
    }

    int num_frames = latents->ne[3];
    size_t frame_elements = latents->ne[0] * latents->ne[1] * latents->ne[2];
    size_t total_elements = ggml_nelements(latents);

    // Create timestep tensor
    //
    // NULL IS NOW REACHABLE AND MUST BE HANDLED. vd_new_tensor_* refuses rather
    // than aborting when the arena is full (see vd_arena_fits), so from here on
    // an allocation failure is a failed generation the caller reports, not a
    // dead process. Dereferencing it would give back the crash by another route.
    // ONE ALLOCATION, VALUE SET CONDITIONALLY (review F4). This used to allocate
    // here with the raw timestep and then allocate a SECOND 1-element tensor
    // inside the Wan branch purely to overwrite the handle -- one wasted float
    // per step arena, harmless but misleading to read. `use_wan_dit` is already
    // known here; the sigma convention it selects is documented at the branch.
    struct ggml_tensor * ts_tensor = vd_new_tensor_1d(gctx, __func__, GGML_TYPE_F32, 1);
    if (!ts_tensor) return nullptr;
    ((float *)ts_tensor->data)[0] = use_wan_dit ? (float)timestep / 1000.0f
                                                : (float)timestep;

    // ── THE MODEL INPUT IS c_in * x, NOT x, FOR EVERY SIGMA-SPACE SCHEDULER ──
    //
    // Review finding F1. The video pipeline seeds its latent in SIGMA-SPACE --
    // txt2vid multiplies the initial noise by
    // llama_scheduler_init_noise_sigma() (line ~8475) and img2vid does the
    // same (~8803) -- but it never applied the matching input scaling, which the
    // image pipeline has always done (llama-diffusion.cpp:6117, "Matches
    // diffusers EulerDiscreteScheduler.scale_model_input()"). For an EULER-scheme
    // model init_noise_sigma is sigma_max ~= 14.6, so the denoiser was handed an
    // input ~14.6x larger than anything it was trained on at step 0, and too
    // large all the way down the schedule.
    //
    // It was MASKED by the double-applied scheduler fixed in 303982d20: that
    // bug's multiplicative contraction dragged every latent toward zero, so the
    // symptom was a flat field rather than a saturated one. Removing the
    // double-apply exposed this. Measured on AnimateDiff/SD1.5,
    // 512x512, 25 steps, 2 frames, frame 0 statistics:
    //     double-apply present   mean 104.84  stddev 16.82  range [63,149]  flat brown
    //     double-apply removed   mean 123.35  stddev 99.47  range [0,255]   saturated noise
    //     CONTROL: same three GGUFs through the untouched image pipeline
    //                            mean 131.58  stddev 48.49  range [0,255]   a real scene
    // The control is what localises it: identical U-Net, VAE and CLIP weights,
    // and the only thing the image path does differently on this axis is c_in.
    //
    // ASKED OF THE SCHEDULER rather than switched on here, so the rule lives in
    // exactly one place (llama_scheduler_get_input_scale). That rule is now
    // a single negation: 1.0f for FLOW_MATCH, c_in for everything else. Wan /
    // Hunyuan / Mochi / LTX-Video are flow-match, allocate nothing, and are
    // bit-identical to before this change -- which is why the flow-match four
    // already rendered correctly.
    //
    // COGVIDEOX IS NOT IN THAT SET. It rides DDIM (see the architecture table at
    // :533 and :548), which in this codebase is a sigma-space sampler seeded at
    // sigmas[0] ~= 14.6, so it was fed the same out-of-distribution input as the
    // Euler pair until review D2 was closed. Its behaviour DOES move here, and
    // deliberately so; the same is true of any video model put on DDPM,
    // DPM-Solver(++) or LCM.
    //
    // THE COPY IS NOT OPTIONAL. The scheduler tail at the bottom of this function
    // must be handed the UNSCALED x_t: c_in belongs to the model's input
    // convention, not to the state the schedule advances. Scaling `latents` in
    // place would corrupt x_t and re-break the contract 303982d20 just restored.
    struct ggml_tensor * model_in = latents;
    const float c_in = llama_scheduler_get_input_scale(ctx->scheduler, timestep);
    if (c_in != 1.0f) {
        struct ggml_tensor * scaled = vd_new_tensor_4d(gctx, __func__, GGML_TYPE_F32,
            latents->ne[0], latents->ne[1], latents->ne[2], latents->ne[3]);
        if (!scaled) return nullptr;
        const float * src = (const float *)latents->data;
        float * dst = (float *)scaled->data;
        for (size_t i = 0; i < total_elements; i++) {
            dst[i] = src[i] * c_in;
        }
        model_in = scaled;
    }
    if (getenv("LLAMA_DEBUG_VIDEO_LATENT")) {
        // c_in == 1.0 for a sigma-space architecture means finding F1 has
        // regressed, and the render would look plausible-but-wrong rather than
        // failing. Printed rather than asserted because a legitimate 1.0 (every
        // flow-match model) is the common case.
        fprintf(stderr, "%s: t=%4d c_in=%.6f %s\n", __func__, timestep, c_in,
                c_in == 1.0f ? "(no input scaling for this scheme)" : "(scaled model input)");
    }

    // Create output tensor
    struct ggml_tensor * output = vd_new_tensor_4d(gctx, __func__, GGML_TYPE_F32,
        latents->ne[0], latents->ne[1], latents->ne[2], latents->ne[3]);
    if (!output) return nullptr;
    // ZEROED, AS DEFENCE IN DEPTH BEHIND THE `else` BRANCHES BELOW.
    //
    // Phase 3 review, findings 0 and 2. `ggml_new_tensor` does not zero
    // (ggml_aligned_malloc), and the per-step arena is freed and re-allocated at
    // the same size every iteration -- which glibc satisfies from the SAME
    // ADDRESS with the previous step's bytes intact at the geometries this phase
    // was built around (reviewer measured it: 31.5 MiB step arena, same pointer,
    // previous step's payload). So an `output` returned unwritten stopped being a
    // zero prediction and became a silent re-application of the PREVIOUS step's
    // prediction.
    //
    // Every path that could leave it unwritten now returns nullptr instead. This
    // memset is the second line: a path added later that forgets to fail leaves a
    // zero velocity, which is a visible no-op, rather than something plausible.
    memset(output->data, 0, ggml_nbytes(output));

    //
    // Wan DiT path: Cross-attention DiT with 3D RoPE for video
    // Flatten temporal into width for patchification, set num_frames for RoPE
    //
    if (use_wan_dit) {
        // ── THE WAN DiT TAKES SIGMA IN [0,1], NOT THE INTEGER TIMESTEP ───────
        //
        // llama_dit_forward() lists LLAMA_DIT_WAN among the flow-match
        // architectures and therefore multiplies whatever it is handed by 1000
        // before the sinusoidal embedding (`t_scale`). The image pipeline
        // honours that contract -- llama-diffusion.cpp computes
        // `sigma = sched_timestep / 1000.0f` and passes THAT. This path passed
        // the scheduler's integer timestep, already in [0,1000], so the
        // embedding saw up to 1e6.
        //
        // Measured against diffusers 0.40's WanTransformer3DModel on the same
        // GGUF weights (probes/wan/reffront.py, 16x16 latent, t=500):
        //   time_embedding output   cos(ref, ours) = 0.0101   rms 0.0231 vs 0.0901
        // i.e. the noise-level conditioning fed to all six modulation params of
        // all 30 blocks AND the final norm was orthogonal to the truth. With
        // the timestep matched the whole DiT lands at cos 0.9997.
        //
        // `ts_tensor` was written with `timestep / 1000.0f` at its single
        // allocation above, selected by this same `use_wan_dit` condition.

        // Set num_frames on DiT context for 3D RoPE computation
        // Video latent is [W, H, C, T] where T=num_frames
        int T = num_frames;
        llama_dit_set_num_frames(ctx->wan_dit, T);

        // Reshape 5D video latents [W, H, C, T] → 4D [W*T, H, C, 1]
        // This flattens temporal into width for patchification
        int64_t W = latents->ne[0];
        int64_t H = latents->ne[1];
        int64_t C = latents->ne[2];

        struct ggml_tensor * lat_4d = vd_new_tensor_4d(gctx, __func__, GGML_TYPE_F32, W * T, H, C, 1);
        if (!lat_4d) return nullptr;
        // Rearrange: for each frame, copy its spatial slice into the extended width.
        // FROM `model_in`, NOT `latents` -- the DiT sees c_in * x. For every
        // flow-match DiT that reaches this branch c_in is 1.0 and model_in IS
        // latents, so this is a no-op today; it is written this way so that a
        // future sigma-space video scheduler cannot re-open finding F1 here.
        float * dst = (float *)lat_4d->data;
        const float * src = (const float *)model_in->data;
        for (int64_t c = 0; c < C; c++) {
            for (int64_t h = 0; h < H; h++) {
                for (int t = 0; t < T; t++) {
                    for (int64_t w = 0; w < W; w++) {
                        // dst[w + t*W + h*(W*T) + c*(W*T*H)] = src[w + h*W + c*W*H + t*W*H*C]
                        dst[w + t * W + h * (W * T) + c * (W * T * H)] =
                            src[w + h * W + c * W * H + t * W * H * C];
                    }
                }
            }
        }

        if (cfg_scale > 1.0f && text_embed && uncond_embed) {
            // CFG: two forward passes (conditional + unconditional)
            struct ggml_tensor * cond_pred = llama_dit_forward(
                ctx->wan_dit, gctx, lat_4d, ts_tensor, text_embed, nullptr, nullptr);

            struct ggml_tensor * uncond_pred = llama_dit_forward(
                ctx->wan_dit, gctx, lat_4d, ts_tensor, uncond_embed, nullptr, nullptr);

            if (cond_pred && uncond_pred) {
                if (getenv("LLAMA_DEBUG_VIDEO_LATENT")) {
                    size_t nn = ggml_nelements(cond_pred);
                    const float * a = (const float *)cond_pred->data;
                    const float * b = (const float *)uncond_pred->data;
                    double sa=0, sb=0, sd=0, sab=0;
                    for (size_t k=0;k<nn;k++){ sa+=(double)a[k]*a[k]; sb+=(double)b[k]*b[k];
                        sd+=((double)a[k]-b[k])*((double)a[k]-b[k]); sab+=(double)a[k]*b[k]; }
                    fprintf(stderr, "%s:   |vc|=%.4f |vu|=%.4f |vc-vu|=%.4f cos=%.5f\n",
                            __func__, sqrt(sa/nn), sqrt(sb/nn), sqrt(sd/nn), sab/sqrt(sa*sb));
                }
                // Unflatten output [W*T, H, C, 1] → [W, H, C, T] and apply CFG
                float * out = (float *)output->data;
                const float * cp = (const float *)cond_pred->data;
                const float * up = (const float *)uncond_pred->data;
                for (int64_t c = 0; c < C; c++) {
                    for (int64_t h = 0; h < H; h++) {
                        for (int t = 0; t < T; t++) {
                            for (int64_t w = 0; w < W; w++) {
                                int64_t flat_idx = w + t * W + h * (W * T) + c * (W * T * H);
                                int64_t vid_idx = w + h * W + c * W * H + t * W * H * C;
                                out[vid_idx] = up[flat_idx] + cfg_scale * (cp[flat_idx] - up[flat_idx]);
                            }
                        }
                    }
                }
            } else {
                // ── A FAILED FORWARD PASS IS A FAILED RENDER ──────────────────
                //
                // Phase 3 review, the merge blocker. This used to fall back to
                // "use the conditional pass alone" when the unconditional one
                // failed, and to NOTHING AT ALL when both did -- returning
                // `output` non-null and unwritten. The caller's
                // `if (!model_output)` guard saw a valid pointer and advanced the
                // latents on it.
                //
                // Measured before this fix, Wan 2.1 832x480, 100 frames, 20 steps:
                // all 40 forward passes failed with a Vulkan out-of-device-memory,
                // ZERO renders failed, and the client got HTTP 200 with a video.
                // A request that was an honest 400 before this branch became a
                // silent success.
                //
                // The silent-CFG-drop fallback goes with it. A render that quietly
                // stops applying the guidance the caller asked for is the same
                // class of lie, one step less severe.
                fprintf(stderr,
                        "%s: Wan DiT forward failed (conditional=%s, unconditional=%s); "
                        "failing the step rather than returning an unwritten prediction\n",
                        __func__, cond_pred ? "ok" : "FAILED",
                        uncond_pred ? "ok" : "FAILED");
                return nullptr;
            }
        } else {
            // No CFG, single forward pass
            // For HunyuanVideo: pass guidance tensor if model uses embedded guidance
            struct ggml_tensor * guidance = nullptr;
            if (cfg_scale > 1.0f && llama_dit_uses_guidance(ctx->wan_dit)) {
                guidance = vd_new_tensor_1d(gctx, __func__, GGML_TYPE_F32, 1);
                if (!guidance) return nullptr;
                ggml_set_f32(guidance, cfg_scale);
            }
            struct ggml_tensor * pred = llama_dit_forward(
                ctx->wan_dit, gctx, lat_4d, ts_tensor, text_embed, nullptr, guidance);

            if (pred) {
                // Unflatten output [W*T, H, C, 1] → [W, H, C, T]
                float * out = (float *)output->data;
                const float * pp = (const float *)pred->data;
                for (int64_t c = 0; c < C; c++) {
                    for (int64_t h = 0; h < H; h++) {
                        for (int t = 0; t < T; t++) {
                            for (int64_t w = 0; w < W; w++) {
                                int64_t flat_idx = w + t * W + h * (W * T) + c * (W * T * H);
                                int64_t vid_idx = w + h * W + c * W * H + t * W * H * C;
                                out[vid_idx] = pp[flat_idx];
                            }
                        }
                    }
                }
            } else {
                // See the CFG branch above: unwritten is not an option.
                fprintf(stderr, "%s: Wan DiT forward failed; failing the step\n", __func__);
                return nullptr;
            }
        }
    }
    //
    // CogVideoX 3D DiT path: Process all frames with 3D transformer and joint attention
    //
    else if (use_cogvideo_dit) {
        if (cfg_scale > 1.0f && text_embed && uncond_embed) {
            // CFG with CogVideoX DiT: Run twice with conditional and unconditional text
            struct ggml_tensor * cond_pred = llama_cogvideo_dit_forward(
                ctx->cogvideo_dit, gctx, model_in, ts_tensor, text_embed);

            struct ggml_tensor * uncond_pred = llama_cogvideo_dit_forward(
                ctx->cogvideo_dit, gctx, model_in, ts_tensor, uncond_embed);

            // Apply CFG
            if (cond_pred && uncond_pred) {
                apply_video_cfg((float *)output->data,
                               (const float *)cond_pred->data,
                               (const float *)uncond_pred->data,
                               total_elements, cfg_scale);
            } else {
                fprintf(stderr,
                        "%s: CogVideoX DiT forward failed (conditional=%s, unconditional=%s); "
                        "failing the step\n", __func__,
                        cond_pred ? "ok" : "FAILED", uncond_pred ? "ok" : "FAILED");
                return nullptr;
            }
        } else {
            // No CFG, single forward pass with text conditioning
            struct ggml_tensor * pred = llama_cogvideo_dit_forward(
                ctx->cogvideo_dit, gctx, model_in, ts_tensor, text_embed);

            if (pred) {
                memcpy(output->data, pred->data, ggml_nbytes(output));
            } else {
                fprintf(stderr, "%s: CogVideoX DiT forward failed; failing the step\n", __func__);
                return nullptr;
            }
        }
    }
    //
    // SVD U-Net path: Process all frames together with 3D convolutions and temporal attention
    //
    else if (use_svd_unet) {
        // For SVD, text_embed is actually the image embedding
        struct ggml_tensor * image_embed = text_embed;

        // Create SVD conditioning tensor (motion bucket, fps, noise_aug)
        struct ggml_tensor * svd_cond = vd_new_tensor_1d(gctx, __func__, GGML_TYPE_F32, 3);
        // `->data` on a refused allocation is a segfault, which is the abort by
        // another name -- the guarded allocator's whole point is that its null is
        // checked before it is dereferenced.
        if (!svd_cond) return nullptr;
        {
            float * cond_data = (float *)svd_cond->data;
            cond_data[0] = (float)ctx->params.motion_bucket_id / 255.0f;
            cond_data[1] = (float)ctx->params.fps / 30.0f;
            cond_data[2] = ctx->params.noise_aug_strength;
        }

        if (cfg_scale > 1.0f && uncond_embed) {
            // CFG with SVD U-Net: Run twice with and without conditioning
            struct ggml_tensor * cond_pred = llama_svd_unet_forward(
                ctx->svd_unet, gctx, model_in, ts_tensor, image_embed, svd_cond);

            // Unconditional: null image embedding
            struct ggml_tensor * uncond_pred = llama_svd_unet_forward(
                ctx->svd_unet, gctx, model_in, ts_tensor, nullptr, svd_cond);

            // Apply CFG
            if (cond_pred && uncond_pred) {
                apply_video_cfg((float *)output->data,
                               (const float *)cond_pred->data,
                               (const float *)uncond_pred->data,
                               total_elements, cfg_scale);
            } else {
                fprintf(stderr,
                        "%s: SVD U-Net forward failed (conditional=%s, unconditional=%s); "
                        "failing the step\n", __func__,
                        cond_pred ? "ok" : "FAILED", uncond_pred ? "ok" : "FAILED");
                return nullptr;
            }
        } else {
            // No CFG, single forward pass with image conditioning
            struct ggml_tensor * pred = llama_svd_unet_forward(
                ctx->svd_unet, gctx, model_in, ts_tensor, image_embed, svd_cond);

            if (pred) {
                memcpy(output->data, pred->data, ggml_nbytes(output));
            } else {
                fprintf(stderr, "%s: SVD U-Net forward failed; failing the step\n", __func__);
                return nullptr;
            }
        }

        // Note: SVD U-Net already includes temporal attention internally,
        // so we don't need to apply it again here
    }
    //
    // Regular U-Net path: Process each frame separately with motion module
    //
    else if (cfg_scale > 1.0f && text_embed && uncond_embed) {
        // CFG: Run U-Net twice (conditional and unconditional) for each frame
        // Then apply CFG formula

        struct ggml_tensor * cond_preds = vd_new_tensor_4d(gctx, __func__, GGML_TYPE_F32,
            latents->ne[0], latents->ne[1], latents->ne[2], latents->ne[3]);
        if (!cond_preds) return nullptr;
        struct ggml_tensor * uncond_preds = vd_new_tensor_4d(gctx, __func__, GGML_TYPE_F32,
            latents->ne[0], latents->ne[1], latents->ne[2], latents->ne[3]);
        if (!uncond_preds) return nullptr;

        // Process each frame through U-Net
        for (int f = 0; f < num_frames; f++) {
            // Extract single frame latent
            struct ggml_tensor * frame_latent = vd_new_tensor_3d(gctx, __func__, GGML_TYPE_F32,
                latents->ne[0], latents->ne[1], latents->ne[2]);
            if (!frame_latent) return nullptr;

            // FROM `model_in`: the U-Net sees c_in * x (finding F1); the scheduler
            // tail below reads the UNSCALED `latents`, which is x_t.
            float * src = (float *)model_in->data + f * frame_elements;
            memcpy(frame_latent->data, src, frame_elements * sizeof(float));

            // Conditional prediction
            struct ggml_tensor * cond_pred = llama_unet_forward(
                ctx->unet, gctx, frame_latent, ts_tensor, text_embed, nullptr, nullptr);

            // Unconditional prediction
            struct ggml_tensor * uncond_pred = llama_unet_forward(
                ctx->unet, gctx, frame_latent, ts_tensor, uncond_embed, nullptr, nullptr);

            // Copy to batch outputs. A frame whose forward pass failed would
            // otherwise leave its slice of `cond_preds`/`uncond_preds` unwritten
            // -- the same defect as `output`, per frame (review finding 2).
            if (!cond_pred || !uncond_pred) {
                fprintf(stderr,
                        "%s: U-Net forward failed on frame %d (conditional=%s, "
                        "unconditional=%s); failing the step\n", __func__, f,
                        cond_pred ? "ok" : "FAILED", uncond_pred ? "ok" : "FAILED");
                return nullptr;
            }
            {
                float * dst = (float *)cond_preds->data + f * frame_elements;
                memcpy(dst, cond_pred->data, frame_elements * sizeof(float));
            }
            {
                float * dst = (float *)uncond_preds->data + f * frame_elements;
                memcpy(dst, uncond_pred->data, frame_elements * sizeof(float));
            }
        }

        // Apply CFG
        apply_video_cfg((float *)output->data,
                       (const float *)cond_preds->data,
                       (const float *)uncond_preds->data,
                       total_elements, cfg_scale);

        // Apply temporal attention to maintain coherence across frames
        if (ctx->motion_module || num_frames > 1) {
            output = llama_video_temporal_attention(ctx, gctx, output);
        }

    } else {
        // No CFG, just run conditional for each frame
        for (int f = 0; f < num_frames; f++) {
            struct ggml_tensor * frame_latent = vd_new_tensor_3d(gctx, __func__, GGML_TYPE_F32,
                latents->ne[0], latents->ne[1], latents->ne[2]);
            if (!frame_latent) return nullptr;

            // FROM `model_in`: the U-Net sees c_in * x (finding F1); the scheduler
            // tail below reads the UNSCALED `latents`, which is x_t.
            float * src = (float *)model_in->data + f * frame_elements;
            memcpy(frame_latent->data, src, frame_elements * sizeof(float));

            struct ggml_tensor * pred = llama_unet_forward(
                ctx->unet, gctx, frame_latent, ts_tensor, text_embed, nullptr, nullptr);

            if (!pred) {
                fprintf(stderr, "%s: U-Net forward failed on frame %d; failing the step\n",
                        __func__, f);
                return nullptr;
            }
            {
                float * dst = (float *)output->data + f * frame_elements;
                memcpy(dst, pred->data, frame_elements * sizeof(float));
            }
        }

        // Apply temporal attention
        if (ctx->motion_module || num_frames > 1) {
            output = llama_video_temporal_attention(ctx, gctx, output);
        }
    }

    // Apply scheduler step for each frame
    struct ggml_tensor * prev_latents = vd_new_tensor_4d(gctx, __func__, GGML_TYPE_F32,
        latents->ne[0], latents->ne[1], latents->ne[2], latents->ne[3]);
    if (!prev_latents) return nullptr;

    for (int f = 0; f < num_frames; f++) {
        struct ggml_tensor * frame_output = vd_new_tensor_3d(gctx, __func__, GGML_TYPE_F32,
            latents->ne[0], latents->ne[1], latents->ne[2]);
        if (!frame_output) return nullptr;
        struct ggml_tensor * frame_latent = vd_new_tensor_3d(gctx, __func__, GGML_TYPE_F32,
            latents->ne[0], latents->ne[1], latents->ne[2]);
        if (!frame_latent) return nullptr;
        struct ggml_tensor * frame_prev = vd_new_tensor_3d(gctx, __func__, GGML_TYPE_F32,
            latents->ne[0], latents->ne[1], latents->ne[2]);
        if (!frame_prev) return nullptr;

        // Copy frame data
        float * out_src = (float *)output->data + f * frame_elements;
        float * lat_src = (float *)latents->data + f * frame_elements;

        memcpy(frame_output->data, out_src, frame_elements * sizeof(float));
        memcpy(frame_latent->data, lat_src, frame_elements * sizeof(float));

        // Apply scheduler step
        llama_scheduler_step(ctx->scheduler, frame_output, timestep,
                                  frame_latent, frame_prev, 0.0f, 0);

        // Copy result back
        float * dst = (float *)prev_latents->data + f * frame_elements;
        memcpy(dst, frame_prev->data, frame_elements * sizeof(float));
    }

    return prev_latents;
}

//
// Motion module
//

struct llama_motion_module_ctx * llama_motion_module_load(const char * path) {
    if (!path) {
        fprintf(stderr, "%s: path is NULL\n", __func__);
        return nullptr;
    }

    fprintf(stderr, "%s: loading motion module from '%s'\n", __func__, path);

    // Open GGUF file for metadata
    struct ggml_context * ctx_meta = nullptr;
    struct gguf_init_params gguf_params = {
        /*.no_alloc = */ true,
        /*.ctx      = */ &ctx_meta,
    };

    struct gguf_context * ctx_gguf = gguf_init_from_file(path, gguf_params);
    if (!ctx_gguf) {
        fprintf(stderr, "%s: failed to load GGUF file '%s'\n", __func__, path);
        return nullptr;
    }

    const int n_tensors = gguf_get_n_tensors(ctx_gguf);
    fprintf(stderr, "%s: found %d tensors in GGUF file\n", __func__, n_tensors);

    // Read metadata with defaults
    int num_layers = 4;
    int hidden_dim = 320;
    int num_heads = 8;

    int key_idx = gguf_find_key(ctx_gguf, "motion_module.num_layers");
    if (key_idx >= 0) {
        num_layers = (int)gguf_get_val_u32(ctx_gguf, key_idx);
    }

    key_idx = gguf_find_key(ctx_gguf, "motion_module.hidden_dim");
    if (key_idx >= 0) {
        hidden_dim = (int)gguf_get_val_u32(ctx_gguf, key_idx);
    }

    key_idx = gguf_find_key(ctx_gguf, "motion_module.num_heads");
    if (key_idx >= 0) {
        num_heads = (int)gguf_get_val_u32(ctx_gguf, key_idx);
    }

    fprintf(stderr, "%s: motion module config: num_layers=%d, hidden_dim=%d, num_heads=%d\n",
            __func__, num_layers, hidden_dim, num_heads);

    // Create context
    struct llama_motion_module_ctx * ctx = new (std::nothrow) llama_motion_module_ctx();
    if (!ctx) {
        gguf_free(ctx_gguf);
        if (ctx_meta) ggml_free(ctx_meta);
        return nullptr;
    }

    ctx->ctx_weights = nullptr;
    ctx->backend = nullptr;
    ctx->buffer = nullptr;
    ctx->pe = nullptr;
    ctx->n_temporal_layers = 0;
    ctx->num_heads = num_heads;
    ctx->head_dim = hidden_dim / num_heads;
    ctx->hidden_dim = hidden_dim;

    // Initialize temporal layers
    for (int i = 0; i < llama_motion_module_ctx::MAX_MOTION_LAYERS; i++) {
        memset(&ctx->temporal_layers[i], 0, sizeof(ctx->temporal_layers[i]));
    }

    // Create data context for tensors
    size_t ctx_size = (n_tensors + 1) * ggml_tensor_overhead();
    struct ggml_init_params data_params = {
        /*.mem_size   = */ ctx_size,
        /*.mem_buffer = */ nullptr,
        /*.no_alloc   = */ true,
    };
    ctx->ctx_weights = ggml_init(data_params);
    if (!ctx->ctx_weights) {
        fprintf(stderr, "%s: failed to create weights context\n", __func__);
        gguf_free(ctx_gguf);
        if (ctx_meta) ggml_free(ctx_meta);
        delete ctx;
        return nullptr;
    }

    // Build tensor offset map and create tensors
    std::map<std::string, size_t> tensor_offsets;
    std::vector<struct ggml_tensor *> tensors_to_load;
    size_t data_offset = gguf_get_data_offset(ctx_gguf);

    for (int i = 0; i < n_tensors; i++) {
        const char * name = gguf_get_tensor_name(ctx_gguf, i);
        size_t offset = data_offset + gguf_get_tensor_offset(ctx_gguf, i);
        tensor_offsets[name] = offset;

        // Get tensor from metadata context and duplicate to data context
        struct ggml_tensor * meta_tensor = ggml_get_tensor(ctx_meta, name);
        if (meta_tensor) {
            struct ggml_tensor * data_tensor = ggml_dup_tensor(ctx->ctx_weights, meta_tensor);
            ggml_set_name(data_tensor, name);
            ctx->tensors[name] = data_tensor;
            tensors_to_load.push_back(data_tensor);
        }
    }

    // Helper to get tensor by name
    auto get_tensor = [&](const std::string & name) -> struct ggml_tensor * {
        auto it = ctx->tensors.find(name);
        if (it != ctx->tensors.end()) {
            return it->second;
        }
        return nullptr;
    };

    // Map tensors to motion module structure
    // Supports both v1 (minimal self-attention) and v2 (full transformer block)
    ctx->n_temporal_layers = num_layers;
    if (ctx->n_temporal_layers > llama_motion_module_ctx::MAX_MOTION_LAYERS) {
        fprintf(stderr, "%s: warning: num_layers %d exceeds MAX_MOTION_LAYERS %d, truncating\n",
                __func__, ctx->n_temporal_layers, llama_motion_module_ctx::MAX_MOTION_LAYERS);
        ctx->n_temporal_layers = llama_motion_module_ctx::MAX_MOTION_LAYERS;
    }

    int v2_tensor_count = 0;
    for (int i = 0; i < ctx->n_temporal_layers; i++) {
        std::string p = "motion_module.temporal_transformer." + std::to_string(i);
        auto & L = ctx->temporal_layers[i];

        // Module-level (v2: norm + proj_in/proj_out wrapping transformer block)
        L.norm_weight    = get_tensor(p + ".norm.weight");
        L.norm_bias      = get_tensor(p + ".norm.bias");
        L.proj_in_weight = get_tensor(p + ".proj_in.weight");
        L.proj_in_bias   = get_tensor(p + ".proj_in.bias");
        L.proj_out_weight= get_tensor(p + ".proj_out.weight");
        L.proj_out_bias  = get_tensor(p + ".proj_out.bias");

        // Self-attention (attn1) — present in both v1 and v2
        L.norm1_weight   = get_tensor(p + ".norm1.weight");
        L.norm1_bias     = get_tensor(p + ".norm1.bias");
        L.attn1_q        = get_tensor(p + ".attn1.to_q.weight");
        L.attn1_k        = get_tensor(p + ".attn1.to_k.weight");
        L.attn1_v        = get_tensor(p + ".attn1.to_v.weight");
        L.attn1_out      = get_tensor(p + ".attn1.to_out.0.weight");
        L.attn1_out_bias = get_tensor(p + ".attn1.to_out.0.bias");

        // Cross-attention (attn2) — v2 only, nullptr for v1
        L.norm2_weight   = get_tensor(p + ".norm2.weight");
        L.norm2_bias     = get_tensor(p + ".norm2.bias");
        L.attn2_q        = get_tensor(p + ".attn2.to_q.weight");
        L.attn2_k        = get_tensor(p + ".attn2.to_k.weight");
        L.attn2_v        = get_tensor(p + ".attn2.to_v.weight");
        L.attn2_out      = get_tensor(p + ".attn2.to_out.0.weight");
        L.attn2_out_bias = get_tensor(p + ".attn2.to_out.0.bias");

        // FFN with GEGLU — v2 only, nullptr for v1
        L.norm3_weight   = get_tensor(p + ".norm3.weight");
        L.norm3_bias     = get_tensor(p + ".norm3.bias");
        L.ff_gate_weight = get_tensor(p + ".ff.net.0.proj.weight");
        L.ff_gate_bias   = get_tensor(p + ".ff.net.0.proj.bias");
        L.ff_proj_weight = get_tensor(p + ".ff.net.2.weight");
        L.ff_proj_bias   = get_tensor(p + ".ff.net.2.bias");

        // Per-layer positional encoding
        L.pos_embed      = get_tensor(p + ".pos_embed.pe");

        if (L.attn2_q || L.ff_gate_weight) {
            v2_tensor_count++;
        }
    }

    if (v2_tensor_count > 0) {
        fprintf(stderr, "%s: detected AnimateDiff v2 format (%d layers with cross-attn/FFN)\n",
                __func__, v2_tensor_count);
    }

    // Global positional encoding (v1 style)
    ctx->pe = get_tensor("motion_module.pe");

    // Initialize backend (CPU for now)
    ctx->backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!ctx->backend) {
        fprintf(stderr, "%s: failed to initialize backend\n", __func__);
        gguf_free(ctx_gguf);
        if (ctx_meta) ggml_free(ctx_meta);
        llama_motion_module_free(ctx);
        return nullptr;
    }

    // Allocate buffer for tensors
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(ctx->backend);
    ctx->buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx->ctx_weights, buft);
    if (!ctx->buffer) {
        fprintf(stderr, "%s: failed to allocate tensor buffer\n", __func__);
        gguf_free(ctx_gguf);
        if (ctx_meta) ggml_free(ctx_meta);
        llama_motion_module_free(ctx);
        return nullptr;
    }

    // Load tensor data from file
    std::ifstream fin(path, std::ios::binary);
    if (!fin) {
        fprintf(stderr, "%s: failed to open file for reading\n", __func__);
        gguf_free(ctx_gguf);
        if (ctx_meta) ggml_free(ctx_meta);
        llama_motion_module_free(ctx);
        return nullptr;
    }

    std::vector<uint8_t> read_buf;
    int loaded_count = 0;
    uint64_t total_params = 0;

    for (auto * tensor : tensors_to_load) {
        auto it = tensor_offsets.find(tensor->name);
        if (it == tensor_offsets.end()) {
            continue;
        }

        size_t offset = it->second;
        size_t nbytes = ggml_nbytes(tensor);

        fin.seekg(offset, std::ios::beg);
        if (!fin) {
            fprintf(stderr, "%s: failed to seek to tensor '%s' at offset %zu\n",
                    __func__, tensor->name, offset);
            continue;
        }

        if (ggml_backend_buft_is_host(buft)) {
            // Direct read into tensor data
            fin.read(reinterpret_cast<char *>(tensor->data), nbytes);
        } else {
            // Read into temp buffer then copy to device
            read_buf.resize(nbytes);
            fin.read(reinterpret_cast<char *>(read_buf.data()), nbytes);
            ggml_backend_tensor_set(tensor, read_buf.data(), 0, nbytes);
        }

        loaded_count++;
        total_params += ggml_nelements(tensor);
    }

    fprintf(stderr, "%s: loaded %d tensors (%.2fM params) from GGUF file\n",
            __func__, loaded_count, total_params / 1e6);

    // Cleanup metadata
    gguf_free(ctx_gguf);
    if (ctx_meta) ggml_free(ctx_meta);

    return ctx;
}

void llama_motion_module_free(struct llama_motion_module_ctx * ctx) {
    if (!ctx) return;

    if (ctx->buffer) {
        ggml_backend_buffer_free(ctx->buffer);
    }
    if (ctx->backend) {
        ggml_backend_free(ctx->backend);
    }
    if (ctx->ctx_weights) {
        ggml_free(ctx->ctx_weights);
    }

    delete ctx;
}

// Forward declarations for helpers defined in SVD section
static struct ggml_tensor * svd_cast_f32(struct ggml_context * ctx, struct ggml_tensor * x);
static struct ggml_tensor * svd_linear(struct ggml_context * ctx, struct ggml_tensor * x,
                                       struct ggml_tensor * weight, struct ggml_tensor * bias);

struct ggml_tensor * llama_motion_module_forward(
    struct llama_motion_module_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * spatial_features,
    int num_frames
) {
    if (!ctx || !gctx || !spatial_features) return nullptr;
    if (num_frames <= 1) {
        return spatial_features;
    }

    // Input: [W, H, C, T] where T = num_frames
    int64_t w = spatial_features->ne[0];
    int64_t h = spatial_features->ne[1];
    int64_t c = spatial_features->ne[2];
    int64_t t = spatial_features->ne[3];

    if (t != num_frames) {
        t = num_frames;
    }

    int actual_num_heads = (ctx->num_heads > 0) ? ctx->num_heads : 8;
    int actual_head_dim  = (ctx->head_dim > 0) ? ctx->head_dim : (int)(c / actual_num_heads);
    int64_t spatial_batch = w * h;

    // Reshape: [W, H, C, T] -> [W*H, C, T]
    struct ggml_tensor * x = ggml_reshape_3d(gctx, spatial_features, spatial_batch, c, t);

    // Permute to [C, T, W*H] for temporal attention
    x = ggml_permute(gctx, x, 1, 2, 0, 3);  // [C, T, W*H]
    x = ggml_cont(gctx, x);

    // Helper lambda: layer norm with weight + bias
    auto apply_layer_norm = [&](struct ggml_tensor * inp, struct ggml_tensor * w, struct ggml_tensor * b) -> struct ggml_tensor * {
        inp = ggml_norm(gctx, inp, 1e-6f);
        if (w) {
            struct ggml_tensor * wf = ggml_reshape_3d(gctx, svd_cast_f32(gctx, w), c, 1, 1);
            inp = ggml_mul(gctx, inp, wf);
        }
        if (b) {
            struct ggml_tensor * bf = ggml_reshape_3d(gctx, svd_cast_f32(gctx, b), c, 1, 1);
            inp = ggml_add(gctx, inp, bf);
        }
        return inp;
    };

    // Helper lambda: multi-head self-attention (temporal)
    auto temporal_attention = [&](struct ggml_tensor * inp,
                                  struct ggml_tensor * q_w, struct ggml_tensor * k_w,
                                  struct ggml_tensor * v_w, struct ggml_tensor * out_w,
                                  struct ggml_tensor * out_b,
                                  struct ggml_tensor * pe_tensor) -> struct ggml_tensor * {
        struct ggml_tensor * q = svd_linear(gctx, inp, q_w, nullptr);
        struct ggml_tensor * k = svd_linear(gctx, inp, k_w, nullptr);
        struct ggml_tensor * v = svd_linear(gctx, inp, v_w, nullptr);

        // Add positional encoding to Q and K
        if (pe_tensor) {
            struct ggml_tensor * pe_cast = svd_cast_f32(gctx, pe_tensor);
            if (pe_cast->ne[1] > t) {
                pe_cast = ggml_view_3d(gctx, pe_cast, c, t, 1,
                    pe_cast->nb[1], pe_cast->nb[2], 0);
            }
            q = ggml_add(gctx, q, pe_cast);
            k = ggml_add(gctx, k, pe_cast);
        }

        // Reshape: [C, T, spatial_batch] -> [head_dim, num_heads, T, spatial_batch]
        q = ggml_reshape_4d(gctx, q, actual_head_dim, actual_num_heads, t, spatial_batch);
        k = ggml_reshape_4d(gctx, k, actual_head_dim, actual_num_heads, t, spatial_batch);
        v = ggml_reshape_4d(gctx, v, actual_head_dim, actual_num_heads, t, spatial_batch);

        // Permute to [head_dim, T, num_heads, spatial_batch]
        q = ggml_permute(gctx, q, 0, 2, 1, 3);
        k = ggml_permute(gctx, k, 0, 2, 1, 3);
        v = ggml_permute(gctx, v, 0, 2, 1, 3);
        q = ggml_cont(gctx, q);
        k = ggml_cont(gctx, k);
        v = ggml_cont(gctx, v);

        // Scaled dot-product attention
        float scale = 1.0f / sqrtf((float)actual_head_dim);
        q = ggml_scale(gctx, q, scale);
        struct ggml_tensor * attn = ggml_mul_mat(gctx, k, q);
        attn = ggml_soft_max(gctx, attn);
        struct ggml_tensor * v_t = ggml_transpose(gctx, v);
        v_t = ggml_cont(gctx, v_t);
        struct ggml_tensor * out = ggml_mul_mat(gctx, v_t, attn);

        // Reshape back: [head_dim, T, num_heads, spatial_batch] -> [C, T, spatial_batch]
        out = ggml_permute(gctx, out, 0, 2, 1, 3);
        out = ggml_cont(gctx, out);
        out = ggml_reshape_3d(gctx, out, c, t, spatial_batch);

        // Output projection
        if (out_w) {
            out = svd_linear(gctx, out, out_w, out_b);
        }
        return out;
    };

    // Apply each temporal transformer layer
    for (int layer = 0; layer < ctx->n_temporal_layers; layer++) {
        const auto & L = ctx->temporal_layers[layer];

        // Determine PE: per-layer or global
        struct ggml_tensor * pe_tensor = L.pos_embed ? L.pos_embed : ctx->pe;

        // v2 full block: norm → proj_in → [self-attn → cross-attn → FFN] → proj_out → residual
        // v1 minimal:    norm1 → self-attn → residual
        bool is_v2 = (L.proj_in_weight != nullptr);

        if (is_v2) {
            // Module-level residual
            struct ggml_tensor * block_residual = x;

            // Module-level group norm
            if (L.norm_weight) {
                x = apply_layer_norm(x, L.norm_weight, L.norm_bias);
            }

            // Input projection
            x = svd_linear(gctx, x, L.proj_in_weight, L.proj_in_bias);

            // 1. Self-attention (norm1 → attn1 → residual)
            if (L.attn1_q) {
                struct ggml_tensor * attn_residual = x;
                x = apply_layer_norm(x, L.norm1_weight, L.norm1_bias);
                x = temporal_attention(x, L.attn1_q, L.attn1_k, L.attn1_v,
                                      L.attn1_out, L.attn1_out_bias, pe_tensor);
                x = ggml_add(gctx, x, attn_residual);
            }

            // 2. Cross-attention (norm2 → attn2 → residual) — skip if no cross-attn weights
            if (L.attn2_q) {
                struct ggml_tensor * attn_residual = x;
                x = apply_layer_norm(x, L.norm2_weight, L.norm2_bias);
                // Cross-attention uses same Q/K/V from self for now (no external context)
                x = temporal_attention(x, L.attn2_q, L.attn2_k, L.attn2_v,
                                      L.attn2_out, L.attn2_out_bias, nullptr);
                x = ggml_add(gctx, x, attn_residual);
            }

            // 3. FFN with GEGLU (norm3 → GEGLU gate → proj → residual)
            if (L.ff_gate_weight) {
                struct ggml_tensor * ff_residual = x;
                x = apply_layer_norm(x, L.norm3_weight, L.norm3_bias);

                // GEGLU: gate_proj outputs [2*inner_dim, T, spatial_batch]
                struct ggml_tensor * gate_out = svd_linear(gctx, x, L.ff_gate_weight, L.ff_gate_bias);
                int64_t inner_dim = gate_out->ne[0] / 2;

                // Split into gate and value
                struct ggml_tensor * ff_val = ggml_view_3d(gctx, gate_out, inner_dim, t, spatial_batch,
                    gate_out->nb[1], gate_out->nb[2], 0);
                struct ggml_tensor * ff_gate = ggml_view_3d(gctx, gate_out, inner_dim, t, spatial_batch,
                    gate_out->nb[1], gate_out->nb[2], inner_dim * ggml_type_size(gate_out->type));

                // GELU(gate) * value
                ff_gate = ggml_cont(gctx, ff_gate);
                ff_val = ggml_cont(gctx, ff_val);
                ff_gate = ggml_gelu(gctx, ff_gate);
                x = ggml_mul(gctx, ff_val, ff_gate);

                // Output projection
                x = svd_linear(gctx, x, L.ff_proj_weight, L.ff_proj_bias);
                x = ggml_add(gctx, x, ff_residual);
            }

            // Output projection
            x = svd_linear(gctx, x, L.proj_out_weight, L.proj_out_bias);

            // Module-level residual
            x = ggml_add(gctx, x, block_residual);
        } else {
            // v1 minimal: norm1 → self-attention → residual
            struct ggml_tensor * residual = x;

            if (L.norm1_weight) {
                x = apply_layer_norm(x, L.norm1_weight, L.norm1_bias);
            }

            if (L.attn1_q) {
                x = temporal_attention(x, L.attn1_q, L.attn1_k, L.attn1_v,
                                      L.attn1_out, L.attn1_out_bias, pe_tensor);
            }

            x = ggml_add(gctx, x, residual);
        }
    }

    // Reshape back: [C, T, W*H] -> [W*H, C, T] -> [W, H, C, T]
    x = ggml_permute(gctx, x, 2, 0, 1, 3);  // [W*H, C, T]
    x = ggml_cont(gctx, x);
    x = ggml_reshape_4d(gctx, x, w, h, c, t);

    return x;
}

//
// SVD-specific API
//

struct ggml_tensor * llama_svd_encode_image(
    struct llama_video_ctx * ctx,
    struct ggml_context * gctx,
    const struct llama_image * image
) {
    if (!ctx || !gctx || !image || !image->data) return nullptr;
    if (!ctx->vae) {
        fprintf(stderr, "%s: VAE not loaded\n", __func__);
        return nullptr;
    }

    // SVD uses the VAE encoder to get image embedding
    // Then applies additional processing for conditioning

    // Convert image to tensor
    struct ggml_tensor * img_tensor = llama_media_to_tensor(gctx, image);
    if (!img_tensor) return nullptr;

    // Normalize to [-1, 1]
    float * data = (float *)img_tensor->data;
    size_t n = ggml_nelements(img_tensor);
    for (size_t i = 0; i < n; i++) {
        data[i] = data[i] * 2.0f - 1.0f;
    }

    // Encode with VAE
    struct ggml_tensor * latent = llama_vae_encode(ctx->vae, gctx, img_tensor);
    if (!latent) return nullptr;

    // Scale latents
    float scaling = get_video_latent_scaling_factor(ctx->params.type);
    float * lat_data = (float *)latent->data;
    size_t lat_n = ggml_nelements(latent);
    for (size_t i = 0; i < lat_n; i++) {
        lat_data[i] *= scaling;
    }

    return latent;
}

struct ggml_tensor * llama_svd_create_conditioning(
    struct llama_video_ctx * ctx,
    struct ggml_context * gctx,
    int motion_bucket_id,
    int fps,
    float noise_aug_strength
) {
    if (!ctx || !gctx) return nullptr;

    // SVD conditioning includes:
    // - Motion bucket embedding
    // - FPS embedding
    // - Noise augmentation level

    // Motion bucket is encoded as a scalar that controls motion intensity
    // Values typically range from 1 (low motion) to 255 (high motion)
    motion_bucket_id = std::max(1, std::min(255, motion_bucket_id));

    // Create conditioning tensor
    // Shape: [3] for motion_bucket, fps, noise_aug
    struct ggml_tensor * cond = vd_new_tensor_1d(gctx, __func__, GGML_TYPE_F32, 3);
    if (!cond) return nullptr;
    float * cond_data = (float *)cond->data;

    // Normalize values to [-1, 1] or [0, 1] range as expected by model
    cond_data[0] = (float)motion_bucket_id / 255.0f;  // Normalize motion bucket
    cond_data[1] = (float)fps / 30.0f;                // Normalize FPS (assuming 30 max)
    cond_data[2] = noise_aug_strength;                 // Already in [0, 1] range

    return cond;
}

//
// SVD 3D U-Net API
//

// Phase 4, review finding 18. SVD's 3D U-Net keeps a base width and a level
// count but no channel ladder, so the standard [1,2,4,4] is assumed -- which is
// what it builds. Costed per latent cell per frame, because it is convolutional
// and has no tokens.
static bool video_svd_unet_backend_fits(const struct llama_svd_unet_ctx * ctx,
                                        int latent_w, int latent_h, int num_frames,
                                        char * err, size_t err_size) {
    if (err && err_size > 0) err[0] = '\0';
    if (!ctx || !ctx->backend) return true;

    const int64_t cells = llama_video_unet_graph_cells(latent_w, latent_h, num_frames);
    if (cells <= 0) return true;

    const size_t per_cell = llama_video_unet_bytes_per_cell(ctx->hidden_dim, nullptr,
                                                      ctx->num_layers);
    char what[96];
    snprintf(what, sizeof(what), "a %lld-cell 3D U-Net graph", (long long) cells);
    return llama_graph_backend_fits(ctx->backend, (size_t) cells * per_cell, what,
                                         err, err_size);
}

struct llama_svd_unet_ctx * llama_svd_unet_load(const char * path) {
    if (!path) {
        fprintf(stderr, "%s: path is NULL\n", __func__);
        return nullptr;
    }

    fprintf(stderr, "%s: loading SVD 3D U-Net from '%s'\n", __func__, path);

    // Open GGUF file for metadata
    struct ggml_context * ctx_meta = nullptr;
    struct gguf_init_params gguf_params = {
        /*.no_alloc = */ true,
        /*.ctx      = */ &ctx_meta,
    };

    struct gguf_context * ctx_gguf = gguf_init_from_file(path, gguf_params);
    if (!ctx_gguf) {
        fprintf(stderr, "%s: failed to load GGUF file '%s'\n", __func__, path);
        return nullptr;
    }

    const int n_tensors = gguf_get_n_tensors(ctx_gguf);
    fprintf(stderr, "%s: found %d tensors in GGUF file\n", __func__, n_tensors);

    // Detect tensor prefix (svd., wan., or video.unet.)
    std::string tensor_prefix = "svd";
    bool is_wan_model = false;
    for (int i = 0; i < n_tensors; i++) {
        const char * name = gguf_get_tensor_name(ctx_gguf, i);
        if (strstr(name, "wan.") == name) {
            tensor_prefix = "wan";
            is_wan_model = true;
            break;
        } else if (strstr(name, "video.unet.") == name) {
            tensor_prefix = "video.unet";
            break;
        }
    }
    fprintf(stderr, "%s: detected tensor prefix: %s\n", __func__, tensor_prefix.c_str());

    // Read metadata with defaults
    int hidden_dim = 320;
    // A U-NET TEMPORAL-ATTENTION WINDOW, NOT A CLIP LENGTH (review finding F6).
    // The old comment read "Wan default: 16", which now looks like a stale
    // frame default -- 16 is off the 1 + 4*(F-1) grid and is the one count wan
    // refuses. It is neither: this is the temporal-attention extent the SVD
    // U-Net builder is constructed with, and it is reachable only from the
    // SVD / SVD-XT branch (:3011), so a real wan render never arrives here.
    int num_frames = is_wan_model ? 16 : 14;
    int num_layers = 4;
    int num_heads = 8;

    // Try SVD metadata keys first
    int key_idx = gguf_find_key(ctx_gguf, "svd.hidden_dim");
    if (key_idx < 0) {
        key_idx = gguf_find_key(ctx_gguf, "wan.hidden_dim");
    }
    if (key_idx < 0) {
        key_idx = gguf_find_key(ctx_gguf, "video.unet.hidden_dim");
    }
    if (key_idx >= 0) {
        hidden_dim = (int)gguf_get_val_u32(ctx_gguf, key_idx);
    }

    key_idx = gguf_find_key(ctx_gguf, "svd.num_frames");
    if (key_idx < 0) {
        key_idx = gguf_find_key(ctx_gguf, "wan.num_frames");
    }
    if (key_idx < 0) {
        key_idx = gguf_find_key(ctx_gguf, "video.unet.num_frames");
    }
    if (key_idx >= 0) {
        num_frames = (int)gguf_get_val_u32(ctx_gguf, key_idx);
    }

    key_idx = gguf_find_key(ctx_gguf, "svd.num_layers");
    if (key_idx < 0) {
        key_idx = gguf_find_key(ctx_gguf, "wan.num_layers");
    }
    if (key_idx < 0) {
        key_idx = gguf_find_key(ctx_gguf, "video.unet.num_layers");
    }
    if (key_idx >= 0) {
        num_layers = (int)gguf_get_val_u32(ctx_gguf, key_idx);
    }

    key_idx = gguf_find_key(ctx_gguf, "svd.num_heads");
    if (key_idx < 0) {
        key_idx = gguf_find_key(ctx_gguf, "wan.num_heads");
    }
    if (key_idx < 0) {
        key_idx = gguf_find_key(ctx_gguf, "video.unet.num_heads");
    }
    if (key_idx >= 0) {
        num_heads = (int)gguf_get_val_u32(ctx_gguf, key_idx);
    }

    fprintf(stderr, "%s: 3D U-Net config: hidden_dim=%d, num_frames=%d, num_layers=%d, num_heads=%d (model=%s)\n",
            __func__, hidden_dim, num_frames, num_layers, num_heads, is_wan_model ? "Wan" : "SVD");

    // Create context
    struct llama_svd_unet_ctx * ctx = new (std::nothrow) llama_svd_unet_ctx();
    if (!ctx) {
        gguf_free(ctx_gguf);
        if (ctx_meta) ggml_free(ctx_meta);
        return nullptr;
    }

    // Initialize context
    ctx->ctx_weights = nullptr;
    ctx->backend = nullptr;
    ctx->buffer = nullptr;
    ctx->hidden_dim = hidden_dim;
    ctx->num_frames = num_frames;
    ctx->num_layers = num_layers;
    ctx->num_heads = num_heads;
    ctx->head_dim = hidden_dim / num_heads;
    ctx->n_down_blocks = 0;
    ctx->n_up_blocks = 0;

    // Initialize all tensor pointers to nullptr
    ctx->time_embed_linear_1_weight = nullptr;
    ctx->time_embed_linear_1_bias = nullptr;
    ctx->time_embed_linear_2_weight = nullptr;
    ctx->time_embed_linear_2_bias = nullptr;
    ctx->conv_out_weight = nullptr;
    ctx->conv_out_bias = nullptr;
    ctx->norm_out_weight = nullptr;
    ctx->norm_out_bias = nullptr;

    // Initialize down blocks
    for (int i = 0; i < llama_svd_unet_ctx::MAX_DOWN_BLOCKS; i++) {
        ctx->down_blocks[i].n_resnets = 0;
        ctx->down_blocks[i].n_attentions = 0;
        ctx->down_blocks[i].downsample_conv_weight = nullptr;
        ctx->down_blocks[i].downsample_conv_bias = nullptr;
        for (int j = 0; j < llama_svd_unet_ctx::MAX_RESNETS_PER_BLOCK; j++) {
            ctx->down_blocks[i].resnets[j].spatial_conv_weight = nullptr;
            ctx->down_blocks[i].resnets[j].spatial_conv_bias = nullptr;
            ctx->down_blocks[i].resnets[j].temporal_conv_weight = nullptr;
            ctx->down_blocks[i].resnets[j].temporal_conv_bias = nullptr;
            ctx->down_blocks[i].resnets[j].norm1_weight = nullptr;
            ctx->down_blocks[i].resnets[j].norm1_bias = nullptr;
            ctx->down_blocks[i].resnets[j].norm2_weight = nullptr;
            ctx->down_blocks[i].resnets[j].norm2_bias = nullptr;
            ctx->down_blocks[i].attentions[j].spatial_attn_q = nullptr;
            ctx->down_blocks[i].attentions[j].spatial_attn_k = nullptr;
            ctx->down_blocks[i].attentions[j].spatial_attn_v = nullptr;
            ctx->down_blocks[i].attentions[j].spatial_attn_out = nullptr;
            ctx->down_blocks[i].attentions[j].temporal_attn_q = nullptr;
            ctx->down_blocks[i].attentions[j].temporal_attn_k = nullptr;
            ctx->down_blocks[i].attentions[j].temporal_attn_v = nullptr;
            ctx->down_blocks[i].attentions[j].temporal_attn_out = nullptr;
            ctx->down_blocks[i].attentions[j].spatial_norm_weight = nullptr;
            ctx->down_blocks[i].attentions[j].spatial_norm_bias = nullptr;
            ctx->down_blocks[i].attentions[j].temporal_norm_weight = nullptr;
            ctx->down_blocks[i].attentions[j].temporal_norm_bias = nullptr;
        }
    }

    // Initialize mid block
    ctx->mid_block.resnet1_spatial_conv_weight = nullptr;
    ctx->mid_block.resnet1_spatial_conv_bias = nullptr;
    ctx->mid_block.resnet1_temporal_conv_weight = nullptr;
    ctx->mid_block.resnet1_temporal_conv_bias = nullptr;
    ctx->mid_block.resnet2_spatial_conv_weight = nullptr;
    ctx->mid_block.resnet2_spatial_conv_bias = nullptr;
    ctx->mid_block.resnet2_temporal_conv_weight = nullptr;
    ctx->mid_block.resnet2_temporal_conv_bias = nullptr;
    ctx->mid_block.attn_spatial_q = nullptr;
    ctx->mid_block.attn_spatial_k = nullptr;
    ctx->mid_block.attn_spatial_v = nullptr;
    ctx->mid_block.attn_spatial_out = nullptr;
    ctx->mid_block.attn_temporal_q = nullptr;
    ctx->mid_block.attn_temporal_k = nullptr;
    ctx->mid_block.attn_temporal_v = nullptr;
    ctx->mid_block.attn_temporal_out = nullptr;

    // Initialize up blocks
    for (int i = 0; i < llama_svd_unet_ctx::MAX_UP_BLOCKS; i++) {
        ctx->up_blocks[i].n_resnets = 0;
        ctx->up_blocks[i].n_attentions = 0;
        ctx->up_blocks[i].upsample_conv_weight = nullptr;
        ctx->up_blocks[i].upsample_conv_bias = nullptr;
        for (int j = 0; j < llama_svd_unet_ctx::MAX_RESNETS_PER_BLOCK + 1; j++) {
            ctx->up_blocks[i].resnets[j].spatial_conv_weight = nullptr;
            ctx->up_blocks[i].resnets[j].spatial_conv_bias = nullptr;
            ctx->up_blocks[i].resnets[j].temporal_conv_weight = nullptr;
            ctx->up_blocks[i].resnets[j].temporal_conv_bias = nullptr;
            ctx->up_blocks[i].resnets[j].norm1_weight = nullptr;
            ctx->up_blocks[i].resnets[j].norm1_bias = nullptr;
            ctx->up_blocks[i].resnets[j].norm2_weight = nullptr;
            ctx->up_blocks[i].resnets[j].norm2_bias = nullptr;
            ctx->up_blocks[i].attentions[j].spatial_attn_q = nullptr;
            ctx->up_blocks[i].attentions[j].spatial_attn_k = nullptr;
            ctx->up_blocks[i].attentions[j].spatial_attn_v = nullptr;
            ctx->up_blocks[i].attentions[j].spatial_attn_out = nullptr;
            ctx->up_blocks[i].attentions[j].temporal_attn_q = nullptr;
            ctx->up_blocks[i].attentions[j].temporal_attn_k = nullptr;
            ctx->up_blocks[i].attentions[j].temporal_attn_v = nullptr;
            ctx->up_blocks[i].attentions[j].temporal_attn_out = nullptr;
            ctx->up_blocks[i].attentions[j].spatial_norm_weight = nullptr;
            ctx->up_blocks[i].attentions[j].spatial_norm_bias = nullptr;
            ctx->up_blocks[i].attentions[j].temporal_norm_weight = nullptr;
            ctx->up_blocks[i].attentions[j].temporal_norm_bias = nullptr;
        }
    }

    // Create data context for tensors
    size_t ctx_size = (n_tensors + 1) * ggml_tensor_overhead();
    struct ggml_init_params data_params = {
        /*.mem_size   = */ ctx_size,
        /*.mem_buffer = */ nullptr,
        /*.no_alloc   = */ true,
    };
    ctx->ctx_weights = ggml_init(data_params);
    if (!ctx->ctx_weights) {
        fprintf(stderr, "%s: failed to create weights context\n", __func__);
        gguf_free(ctx_gguf);
        if (ctx_meta) ggml_free(ctx_meta);
        delete ctx;
        return nullptr;
    }

    // Build tensor offset map and create tensors
    std::map<std::string, size_t> tensor_offsets;
    std::vector<struct ggml_tensor *> tensors_to_load;
    size_t data_offset = gguf_get_data_offset(ctx_gguf);

    for (int i = 0; i < n_tensors; i++) {
        const char * name = gguf_get_tensor_name(ctx_gguf, i);
        size_t offset = data_offset + gguf_get_tensor_offset(ctx_gguf, i);
        tensor_offsets[name] = offset;

        // Get tensor from metadata context and duplicate to data context
        struct ggml_tensor * meta_tensor = ggml_get_tensor(ctx_meta, name);
        if (meta_tensor) {
            struct ggml_tensor * data_tensor = ggml_dup_tensor(ctx->ctx_weights, meta_tensor);
            ggml_set_name(data_tensor, name);
            ctx->tensors[name] = data_tensor;
            tensors_to_load.push_back(data_tensor);
        }
    }

    // Helper to get tensor by name
    auto get_tensor = [&](const std::string & name) -> struct ggml_tensor * {
        auto it = ctx->tensors.find(name);
        if (it != ctx->tensors.end()) {
            return it->second;
        }
        return nullptr;
    };

    // Map tensors to 3D U-Net structure
    // Tensor naming conventions (using detected prefix):
    //   {prefix}.time_embed.linear_1.weight
    //   {prefix}.time_embed.linear_1.bias
    //   {prefix}.time_embed.linear_2.weight
    //   {prefix}.time_embed.linear_2.bias
    //   {prefix}.down_blocks.{i}.resnets.{j}.spatial_conv.weight
    //   {prefix}.down_blocks.{i}.resnets.{j}.temporal_conv.weight
    //   {prefix}.down_blocks.{i}.attentions.{j}.spatial_attn.*
    //   {prefix}.down_blocks.{i}.attentions.{j}.temporal_attn.*
    //   {prefix}.mid_block.*
    //   {prefix}.up_blocks.{i}.*
    //   {prefix}.conv_out.weight
    //   {prefix}.conv_out.bias
    //   {prefix}.norm_out.weight
    //   {prefix}.norm_out.bias
    //
    // Also support Wan-style input/output block naming:
    //   {prefix}.input_blocks.{i}.{j}.*
    //   {prefix}.middle_block.*
    //   {prefix}.output_blocks.{i}.{j}.*
    //   {prefix}.out.*

    std::string p = tensor_prefix + ".";

    // Time embedding
    ctx->time_embed_linear_1_weight = get_tensor(p + "time_embed.linear_1.weight");
    ctx->time_embed_linear_1_bias = get_tensor(p + "time_embed.linear_1.bias");
    ctx->time_embed_linear_2_weight = get_tensor(p + "time_embed.linear_2.weight");
    ctx->time_embed_linear_2_bias = get_tensor(p + "time_embed.linear_2.bias");

    // Also try alternative naming (time_embed.0.weight, time_embed.2.weight)
    if (!ctx->time_embed_linear_1_weight) {
        ctx->time_embed_linear_1_weight = get_tensor(p + "time_embed.0.weight");
        ctx->time_embed_linear_1_bias = get_tensor(p + "time_embed.0.bias");
        ctx->time_embed_linear_2_weight = get_tensor(p + "time_embed.2.weight");
        ctx->time_embed_linear_2_bias = get_tensor(p + "time_embed.2.bias");
    }

    // Output projection
    ctx->conv_out_weight = get_tensor(p + "conv_out.weight");
    ctx->conv_out_bias = get_tensor(p + "conv_out.bias");
    ctx->norm_out_weight = get_tensor(p + "norm_out.weight");
    ctx->norm_out_bias = get_tensor(p + "norm_out.bias");

    // Also try Wan-style output naming (out.0.weight, etc.)
    if (!ctx->conv_out_weight) {
        ctx->norm_out_weight = get_tensor(p + "out.0.weight");
        ctx->norm_out_bias = get_tensor(p + "out.0.bias");
        ctx->conv_out_weight = get_tensor(p + "out.2.weight");
        ctx->conv_out_bias = get_tensor(p + "out.2.bias");
    }

    // Down blocks
    ctx->n_down_blocks = num_layers;
    if (ctx->n_down_blocks > llama_svd_unet_ctx::MAX_DOWN_BLOCKS) {
        ctx->n_down_blocks = llama_svd_unet_ctx::MAX_DOWN_BLOCKS;
    }

    for (int i = 0; i < ctx->n_down_blocks; i++) {
        std::string block_prefix = p + "down_blocks." + std::to_string(i);

        // Count resnets dynamically
        int n_resnets = 0;
        for (int j = 0; j < llama_svd_unet_ctx::MAX_RESNETS_PER_BLOCK; j++) {
            std::string resnet_prefix = block_prefix + ".resnets." + std::to_string(j);
            // Also try Wan-style input_blocks naming
            std::string input_resnet = p + "input_blocks." + std::to_string(i) + "." + std::to_string(j);

            struct ggml_tensor * weight = get_tensor(resnet_prefix + ".spatial_conv.weight");
            if (!weight) {
                weight = get_tensor(input_resnet + ".spatial_conv.weight");
                if (weight) {
                    resnet_prefix = input_resnet;
                }
            }

            if (weight) {
                ctx->down_blocks[i].resnets[j].spatial_conv_weight = weight;
                ctx->down_blocks[i].resnets[j].spatial_conv_bias = get_tensor(resnet_prefix + ".spatial_conv.bias");
                ctx->down_blocks[i].resnets[j].temporal_conv_weight = get_tensor(resnet_prefix + ".temporal_conv.weight");
                ctx->down_blocks[i].resnets[j].temporal_conv_bias = get_tensor(resnet_prefix + ".temporal_conv.bias");
                ctx->down_blocks[i].resnets[j].norm1_weight = get_tensor(resnet_prefix + ".norm1.weight");
                ctx->down_blocks[i].resnets[j].norm1_bias = get_tensor(resnet_prefix + ".norm1.bias");
                ctx->down_blocks[i].resnets[j].norm2_weight = get_tensor(resnet_prefix + ".norm2.weight");
                ctx->down_blocks[i].resnets[j].norm2_bias = get_tensor(resnet_prefix + ".norm2.bias");
                n_resnets++;
            }
        }
        ctx->down_blocks[i].n_resnets = n_resnets;

        // Count attentions dynamically
        int n_attentions = 0;
        for (int j = 0; j < llama_svd_unet_ctx::MAX_RESNETS_PER_BLOCK; j++) {
            std::string attn_prefix = block_prefix + ".attentions." + std::to_string(j);
            if (get_tensor(attn_prefix + ".spatial_attn.to_q.weight")) {
                ctx->down_blocks[i].attentions[j].spatial_attn_q = get_tensor(attn_prefix + ".spatial_attn.to_q.weight");
                ctx->down_blocks[i].attentions[j].spatial_attn_k = get_tensor(attn_prefix + ".spatial_attn.to_k.weight");
                ctx->down_blocks[i].attentions[j].spatial_attn_v = get_tensor(attn_prefix + ".spatial_attn.to_v.weight");
                ctx->down_blocks[i].attentions[j].spatial_attn_out = get_tensor(attn_prefix + ".spatial_attn.to_out.weight");
                ctx->down_blocks[i].attentions[j].temporal_attn_q = get_tensor(attn_prefix + ".temporal_attn.to_q.weight");
                ctx->down_blocks[i].attentions[j].temporal_attn_k = get_tensor(attn_prefix + ".temporal_attn.to_k.weight");
                ctx->down_blocks[i].attentions[j].temporal_attn_v = get_tensor(attn_prefix + ".temporal_attn.to_v.weight");
                ctx->down_blocks[i].attentions[j].temporal_attn_out = get_tensor(attn_prefix + ".temporal_attn.to_out.weight");
                ctx->down_blocks[i].attentions[j].spatial_norm_weight = get_tensor(attn_prefix + ".spatial_norm.weight");
                ctx->down_blocks[i].attentions[j].spatial_norm_bias = get_tensor(attn_prefix + ".spatial_norm.bias");
                ctx->down_blocks[i].attentions[j].temporal_norm_weight = get_tensor(attn_prefix + ".temporal_norm.weight");
                ctx->down_blocks[i].attentions[j].temporal_norm_bias = get_tensor(attn_prefix + ".temporal_norm.bias");
                n_attentions++;
            }
        }
        ctx->down_blocks[i].n_attentions = n_attentions;

        // Downsample
        ctx->down_blocks[i].downsample_conv_weight = get_tensor(block_prefix + ".downsample.conv.weight");
        ctx->down_blocks[i].downsample_conv_bias = get_tensor(block_prefix + ".downsample.conv.bias");
    }

    // Mid block
    ctx->mid_block.resnet1_spatial_conv_weight = get_tensor(p + "mid_block.resnet1.spatial_conv.weight");
    ctx->mid_block.resnet1_spatial_conv_bias = get_tensor(p + "mid_block.resnet1.spatial_conv.bias");
    ctx->mid_block.resnet1_temporal_conv_weight = get_tensor(p + "mid_block.resnet1.temporal_conv.weight");
    ctx->mid_block.resnet1_temporal_conv_bias = get_tensor(p + "mid_block.resnet1.temporal_conv.bias");
    ctx->mid_block.resnet2_spatial_conv_weight = get_tensor(p + "mid_block.resnet2.spatial_conv.weight");
    ctx->mid_block.resnet2_spatial_conv_bias = get_tensor(p + "mid_block.resnet2.spatial_conv.bias");
    ctx->mid_block.resnet2_temporal_conv_weight = get_tensor(p + "mid_block.resnet2.temporal_conv.weight");
    ctx->mid_block.resnet2_temporal_conv_bias = get_tensor(p + "mid_block.resnet2.temporal_conv.bias");
    ctx->mid_block.attn_spatial_q = get_tensor(p + "mid_block.attention.spatial_attn.to_q.weight");
    ctx->mid_block.attn_spatial_k = get_tensor(p + "mid_block.attention.spatial_attn.to_k.weight");
    ctx->mid_block.attn_spatial_v = get_tensor(p + "mid_block.attention.spatial_attn.to_v.weight");
    ctx->mid_block.attn_spatial_out = get_tensor(p + "mid_block.attention.spatial_attn.to_out.weight");
    ctx->mid_block.attn_temporal_q = get_tensor(p + "mid_block.attention.temporal_attn.to_q.weight");
    ctx->mid_block.attn_temporal_k = get_tensor(p + "mid_block.attention.temporal_attn.to_k.weight");
    ctx->mid_block.attn_temporal_v = get_tensor(p + "mid_block.attention.temporal_attn.to_v.weight");
    ctx->mid_block.attn_temporal_out = get_tensor(p + "mid_block.attention.temporal_attn.to_out.weight");

    // Also try Wan-style middle block naming
    if (!ctx->mid_block.resnet1_spatial_conv_weight) {
        ctx->mid_block.resnet1_spatial_conv_weight = get_tensor(p + "middle_block.0.spatial_conv.weight");
        ctx->mid_block.resnet1_spatial_conv_bias = get_tensor(p + "middle_block.0.spatial_conv.bias");
        ctx->mid_block.resnet1_temporal_conv_weight = get_tensor(p + "middle_block.0.temporal_conv.weight");
        ctx->mid_block.resnet1_temporal_conv_bias = get_tensor(p + "middle_block.0.temporal_conv.bias");
        ctx->mid_block.resnet2_spatial_conv_weight = get_tensor(p + "middle_block.2.spatial_conv.weight");
        ctx->mid_block.resnet2_spatial_conv_bias = get_tensor(p + "middle_block.2.spatial_conv.bias");
        ctx->mid_block.resnet2_temporal_conv_weight = get_tensor(p + "middle_block.2.temporal_conv.weight");
        ctx->mid_block.resnet2_temporal_conv_bias = get_tensor(p + "middle_block.2.temporal_conv.bias");
        ctx->mid_block.attn_spatial_q = get_tensor(p + "middle_block.1.spatial_attn.to_q.weight");
        ctx->mid_block.attn_spatial_k = get_tensor(p + "middle_block.1.spatial_attn.to_k.weight");
        ctx->mid_block.attn_spatial_v = get_tensor(p + "middle_block.1.spatial_attn.to_v.weight");
        ctx->mid_block.attn_spatial_out = get_tensor(p + "middle_block.1.spatial_attn.to_out.weight");
        ctx->mid_block.attn_temporal_q = get_tensor(p + "middle_block.1.temporal_attn.to_q.weight");
        ctx->mid_block.attn_temporal_k = get_tensor(p + "middle_block.1.temporal_attn.to_k.weight");
        ctx->mid_block.attn_temporal_v = get_tensor(p + "middle_block.1.temporal_attn.to_v.weight");
        ctx->mid_block.attn_temporal_out = get_tensor(p + "middle_block.1.temporal_attn.to_out.weight");
    }

    // Up blocks
    ctx->n_up_blocks = num_layers;
    if (ctx->n_up_blocks > llama_svd_unet_ctx::MAX_UP_BLOCKS) {
        ctx->n_up_blocks = llama_svd_unet_ctx::MAX_UP_BLOCKS;
    }

    for (int i = 0; i < ctx->n_up_blocks; i++) {
        std::string block_prefix = p + "up_blocks." + std::to_string(i);

        // Count resnets dynamically (up blocks have +1 for skip connection)
        int n_resnets = 0;
        for (int j = 0; j < llama_svd_unet_ctx::MAX_RESNETS_PER_BLOCK + 1; j++) {
            std::string resnet_prefix = block_prefix + ".resnets." + std::to_string(j);
            // Also try Wan-style output_blocks naming
            std::string output_resnet = p + "output_blocks." + std::to_string(i) + "." + std::to_string(j);

            struct ggml_tensor * weight = get_tensor(resnet_prefix + ".spatial_conv.weight");
            if (!weight) {
                weight = get_tensor(output_resnet + ".spatial_conv.weight");
                if (weight) {
                    resnet_prefix = output_resnet;
                }
            }

            if (weight) {
                ctx->up_blocks[i].resnets[j].spatial_conv_weight = weight;
                ctx->up_blocks[i].resnets[j].spatial_conv_bias = get_tensor(resnet_prefix + ".spatial_conv.bias");
                ctx->up_blocks[i].resnets[j].temporal_conv_weight = get_tensor(resnet_prefix + ".temporal_conv.weight");
                ctx->up_blocks[i].resnets[j].temporal_conv_bias = get_tensor(resnet_prefix + ".temporal_conv.bias");
                ctx->up_blocks[i].resnets[j].norm1_weight = get_tensor(resnet_prefix + ".norm1.weight");
                ctx->up_blocks[i].resnets[j].norm1_bias = get_tensor(resnet_prefix + ".norm1.bias");
                ctx->up_blocks[i].resnets[j].norm2_weight = get_tensor(resnet_prefix + ".norm2.weight");
                ctx->up_blocks[i].resnets[j].norm2_bias = get_tensor(resnet_prefix + ".norm2.bias");
                n_resnets++;
            }
        }
        ctx->up_blocks[i].n_resnets = n_resnets;

        // Count attentions dynamically
        int n_attentions = 0;
        for (int j = 0; j < llama_svd_unet_ctx::MAX_RESNETS_PER_BLOCK + 1; j++) {
            std::string attn_prefix = block_prefix + ".attentions." + std::to_string(j);
            if (get_tensor(attn_prefix + ".spatial_attn.to_q.weight")) {
                ctx->up_blocks[i].attentions[j].spatial_attn_q = get_tensor(attn_prefix + ".spatial_attn.to_q.weight");
                ctx->up_blocks[i].attentions[j].spatial_attn_k = get_tensor(attn_prefix + ".spatial_attn.to_k.weight");
                ctx->up_blocks[i].attentions[j].spatial_attn_v = get_tensor(attn_prefix + ".spatial_attn.to_v.weight");
                ctx->up_blocks[i].attentions[j].spatial_attn_out = get_tensor(attn_prefix + ".spatial_attn.to_out.weight");
                ctx->up_blocks[i].attentions[j].temporal_attn_q = get_tensor(attn_prefix + ".temporal_attn.to_q.weight");
                ctx->up_blocks[i].attentions[j].temporal_attn_k = get_tensor(attn_prefix + ".temporal_attn.to_k.weight");
                ctx->up_blocks[i].attentions[j].temporal_attn_v = get_tensor(attn_prefix + ".temporal_attn.to_v.weight");
                ctx->up_blocks[i].attentions[j].temporal_attn_out = get_tensor(attn_prefix + ".temporal_attn.to_out.weight");
                ctx->up_blocks[i].attentions[j].spatial_norm_weight = get_tensor(attn_prefix + ".spatial_norm.weight");
                ctx->up_blocks[i].attentions[j].spatial_norm_bias = get_tensor(attn_prefix + ".spatial_norm.bias");
                ctx->up_blocks[i].attentions[j].temporal_norm_weight = get_tensor(attn_prefix + ".temporal_norm.weight");
                ctx->up_blocks[i].attentions[j].temporal_norm_bias = get_tensor(attn_prefix + ".temporal_norm.bias");
                n_attentions++;
            }
        }
        ctx->up_blocks[i].n_attentions = n_attentions;

        // Upsample
        ctx->up_blocks[i].upsample_conv_weight = get_tensor(block_prefix + ".upsample.conv.weight");
        ctx->up_blocks[i].upsample_conv_bias = get_tensor(block_prefix + ".upsample.conv.bias");
    }

    // Initialize backend (CPU for now)
    ctx->backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!ctx->backend) {
        fprintf(stderr, "%s: failed to initialize backend\n", __func__);
        gguf_free(ctx_gguf);
        if (ctx_meta) ggml_free(ctx_meta);
        llama_svd_unet_free(ctx);
        return nullptr;
    }

    // Allocate buffer for tensors
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(ctx->backend);
    ctx->buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx->ctx_weights, buft);
    if (!ctx->buffer) {
        fprintf(stderr, "%s: failed to allocate tensor buffer\n", __func__);
        gguf_free(ctx_gguf);
        if (ctx_meta) ggml_free(ctx_meta);
        llama_svd_unet_free(ctx);
        return nullptr;
    }

    // Load tensor data from file
    std::ifstream fin(path, std::ios::binary);
    if (!fin) {
        fprintf(stderr, "%s: failed to open file for reading\n", __func__);
        gguf_free(ctx_gguf);
        if (ctx_meta) ggml_free(ctx_meta);
        llama_svd_unet_free(ctx);
        return nullptr;
    }

    std::vector<uint8_t> read_buf;
    int loaded_count = 0;
    uint64_t total_params = 0;

    for (auto * tensor : tensors_to_load) {
        auto it = tensor_offsets.find(tensor->name);
        if (it == tensor_offsets.end()) {
            continue;
        }

        size_t offset = it->second;
        size_t nbytes = ggml_nbytes(tensor);

        fin.seekg(offset, std::ios::beg);
        if (!fin) {
            fprintf(stderr, "%s: failed to seek to tensor '%s' at offset %zu\n",
                    __func__, tensor->name, offset);
            continue;
        }

        if (ggml_backend_buft_is_host(buft)) {
            // Direct read into tensor data
            fin.read(reinterpret_cast<char *>(tensor->data), nbytes);
        } else {
            // Read into temp buffer then copy to device
            read_buf.resize(nbytes);
            fin.read(reinterpret_cast<char *>(read_buf.data()), nbytes);
            ggml_backend_tensor_set(tensor, read_buf.data(), 0, nbytes);
        }

        loaded_count++;
        total_params += ggml_nelements(tensor);
    }

    fprintf(stderr, "%s: loaded %d tensors (%.2fM params) from GGUF file\n",
            __func__, loaded_count, total_params / 1e6);
    fprintf(stderr, "%s: SVD 3D U-Net: %d down blocks, %d up blocks\n",
            __func__, ctx->n_down_blocks, ctx->n_up_blocks);

    // Cleanup GGUF context
    gguf_free(ctx_gguf);
    if (ctx_meta) ggml_free(ctx_meta);

    return ctx;
}

void llama_svd_unet_free(struct llama_svd_unet_ctx * ctx) {
    if (!ctx) return;

    if (ctx->buffer) {
        ggml_backend_buffer_free(ctx->buffer);
    }
    if (ctx->backend) {
        ggml_backend_free(ctx->backend);
    }
    if (ctx->ctx_weights) {
        ggml_free(ctx->ctx_weights);
    }

    delete ctx;
}

//
// SVD U-Net helper functions
//

// Cast tensor to F32 for computation (if needed)
static struct ggml_tensor * svd_cast_f32(struct ggml_context * ctx, struct ggml_tensor * x) {
    if (!x) return nullptr;
    if (x->type == GGML_TYPE_F32) return x;
    return ggml_cast(ctx, x, GGML_TYPE_F32);
}

// Linear layer for SVD
static struct ggml_tensor * svd_linear(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * weight,
    struct ggml_tensor * bias
) {
    if (!x || !weight) return x;
    x = ggml_mul_mat(ctx, svd_cast_f32(ctx, weight), x);
    if (bias) {
        x = ggml_add(ctx, x, svd_cast_f32(ctx, bias));
    }
    return x;
}

// 2D convolution for SVD spatial layers
static struct ggml_tensor * svd_conv2d(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * weight,
    struct ggml_tensor * bias,
    int stride,
    int padding
) {
    if (!x || !weight) return x;
    x = ggml_conv_2d(ctx, svd_cast_f32(ctx, weight), x, stride, stride, padding, padding, 1, 1);
    if (bias) {
        struct ggml_tensor * b = ggml_reshape_4d(ctx, svd_cast_f32(ctx, bias), 1, 1, bias->ne[0], 1);
        x = ggml_add(ctx, x, b);
    }
    return x;
}

// Group normalization with SiLU for SVD
static struct ggml_tensor * svd_group_norm_silu(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * weight,
    int n_groups,
    float eps
) {
    x = ggml_group_norm(ctx, x, n_groups, eps);
    if (weight) {
        struct ggml_tensor * w = ggml_reshape_4d(ctx, svd_cast_f32(ctx, weight), 1, 1, weight->ne[0], 1);
        x = ggml_mul(ctx, x, w);
    }
    x = ggml_silu(ctx, x);
    return x;
}

// Group normalization without activation
static struct ggml_tensor * svd_group_norm(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * weight,
    int n_groups,
    float eps
) {
    x = ggml_group_norm(ctx, x, n_groups, eps);
    if (weight) {
        struct ggml_tensor * w = ggml_reshape_4d(ctx, svd_cast_f32(ctx, weight), 1, 1, weight->ne[0], 1);
        x = ggml_mul(ctx, x, w);
    }
    return x;
}

// Temporal convolution helper
// Implements temporal mixing by applying 1D conv along the frame dimension
// Input: x [W, H, C, T] - spatial frames stacked along batch/temporal dimension
// Output: x [W, H, C, T] - temporally mixed frames
static struct ggml_tensor * svd_temporal_conv(
    struct ggml_context * ctx,
    struct ggml_tensor * x,         // [W, H, C, T]
    struct ggml_tensor * weight,    // Temporal conv weight
    struct ggml_tensor * bias       // Temporal conv bias
) {
    if (!x) return nullptr;
    if (!weight) return x;  // No temporal conv weights, return identity

    int64_t w = x->ne[0];
    int64_t h = x->ne[1];
    int64_t c = x->ne[2];
    int64_t t = x->ne[3];  // Number of frames

    if (t <= 1) {
        // Single frame, no temporal convolution needed
        return x;
    }

    // For temporal convolution, we need to apply 1D conv along the T dimension
    // GGML doesn't have native 3D conv, so we approximate using attention-based mixing
    // or reshape to 1D conv

    // Reshape: [W, H, C, T] -> [W*H, C, T] for temporal processing
    struct ggml_tensor * x_flat = ggml_reshape_3d(ctx, x, w * h, c, t);

    // Permute to [T, C, W*H] for temporal 1D conv simulation
    x_flat = ggml_permute(ctx, x_flat, 2, 1, 0, 3);  // [T, C, spatial]
    x_flat = ggml_cont(ctx, x_flat);

    // Apply temporal mixing via weighted sum of adjacent frames
    // This approximates a 1D causal conv with kernel size 3
    // Real implementation would use full 3D conv or attention
    // GUARDED (Phase 3 review, finding 1). This allocates into the arena the
    // caller handed down -- which since Phase 3 is a PER-STEP arena, sized for
    // this file's five step tensors and nothing else. A raw ggml_new_tensor_*
    // here answers an exhausted arena with GGML_ASSERT -> abort(), which is the
    // process death the whole phase exists to remove, and on this path it is
    // reachable more easily than before because the arena is ~30x smaller.
    struct ggml_tensor * output = vd_new_tensor_3d(ctx, __func__, GGML_TYPE_F32, t, c, w * h);
    if (!output) return nullptr;

    // For now, apply simple temporal smoothing as approximation
    // In a full implementation, this would use the actual conv weights
    if (output->data && x_flat->data) {
        float * out = (float *)output->data;
        float * in = (float *)x_flat->data;
        size_t spatial_size = (size_t)(w * h);

        for (int64_t s = 0; s < (int64_t)spatial_size; s++) {
            for (int64_t ch = 0; ch < c; ch++) {
                for (int64_t frame = 0; frame < t; frame++) {
                    size_t idx = frame + ch * t + s * c * t;
                    float sum = in[idx];
                    int count = 1;

                    // Average with adjacent frames for temporal smoothing
                    if (frame > 0) {
                        sum += in[(frame - 1) + ch * t + s * c * t] * 0.25f;
                        count++;
                    }
                    if (frame < t - 1) {
                        sum += in[(frame + 1) + ch * t + s * c * t] * 0.25f;
                        count++;
                    }

                    out[idx] = sum / (1.0f + 0.25f * (count - 1));
                }
            }
        }
    }

    // Permute back to [spatial, C, T]
    output = ggml_permute(ctx, output, 2, 1, 0, 3);  // [W*H, C, T]
    output = ggml_cont(ctx, output);
    output = ggml_reshape_4d(ctx, output, w, h, c, t);

    // Suppress unused parameter warning
    (void)bias;

    return output;
}

// Temporal attention helper
// Applies self-attention across the frame/temporal dimension
// Input: x [W, H, C, T] - features for each frame
// Output: x [W, H, C, T] - temporally attended features
static struct ggml_tensor * svd_temporal_attention(
    struct ggml_context * ctx,
    struct ggml_tensor * x,           // [W, H, C, T]
    struct ggml_tensor * q_weight,    // Query projection
    struct ggml_tensor * k_weight,    // Key projection
    struct ggml_tensor * v_weight,    // Value projection
    struct ggml_tensor * out_weight,  // Output projection
    struct ggml_tensor * norm_weight, // Layer norm weight
    int num_heads,
    int head_dim
) {
    if (!x) return nullptr;

    int64_t w = x->ne[0];
    int64_t h = x->ne[1];
    int64_t c = x->ne[2];
    int64_t t = x->ne[3];  // Number of frames (sequence length for temporal attention)

    if (t <= 1) {
        // Single frame, no temporal attention needed
        return x;
    }

    // Reshape for temporal attention: [W, H, C, T] -> [C, T, W*H]
    // Each spatial position attends across all frames
    struct ggml_tensor * x_flat = ggml_reshape_3d(ctx, x, w * h, c, t);

    // Permute to [C, T, spatial] - C is hidden dim, T is sequence length
    x_flat = ggml_permute(ctx, x_flat, 1, 2, 0, 3);  // [C, T, W*H]
    x_flat = ggml_cont(ctx, x_flat);

    // Store residual for skip connection
    struct ggml_tensor * residual = x_flat;

    // Apply layer norm if weights available
    if (norm_weight) {
        // Normalize along channel dimension
        x_flat = ggml_norm(ctx, x_flat, 1e-6f);
        struct ggml_tensor * nw = ggml_reshape_3d(ctx, svd_cast_f32(ctx, norm_weight), c, 1, 1);
        x_flat = ggml_mul(ctx, x_flat, nw);
    }

    int64_t hidden_dim = c;
    int64_t seq_len = t;
    int64_t batch = w * h;  // Each spatial position is a "batch" item

    // Apply Q, K, V projections if weights available
    struct ggml_tensor * q, * k, * v;

    if (q_weight && k_weight && v_weight) {
        // Project to Q, K, V
        q = svd_linear(ctx, x_flat, q_weight, nullptr);
        k = svd_linear(ctx, x_flat, k_weight, nullptr);
        v = svd_linear(ctx, x_flat, v_weight, nullptr);
    } else {
        // No projection weights, use input directly
        q = x_flat;
        k = x_flat;
        v = x_flat;
    }

    // Multi-head attention
    // q, k, v: [hidden_dim, seq_len, batch]

    // Reshape for multi-head: [head_dim, num_heads, seq_len, batch]
    int actual_num_heads = (num_heads > 0) ? num_heads : 8;
    int actual_head_dim = (head_dim > 0) ? head_dim : (int)(hidden_dim / actual_num_heads);

    q = ggml_reshape_4d(ctx, q, actual_head_dim, actual_num_heads, seq_len, batch);
    k = ggml_reshape_4d(ctx, k, actual_head_dim, actual_num_heads, seq_len, batch);
    v = ggml_reshape_4d(ctx, v, actual_head_dim, actual_num_heads, seq_len, batch);

    // Permute to [head_dim, seq_len, num_heads, batch] for attention
    q = ggml_permute(ctx, q, 0, 2, 1, 3);
    k = ggml_permute(ctx, k, 0, 2, 1, 3);
    v = ggml_permute(ctx, v, 0, 2, 1, 3);

    q = ggml_cont(ctx, q);
    k = ggml_cont(ctx, k);
    v = ggml_cont(ctx, v);

    // Scale query
    float scale = 1.0f / sqrtf((float)actual_head_dim);
    q = ggml_scale(ctx, q, scale);

    // Attention: softmax(Q @ K^T) @ V
    struct ggml_tensor * attn = ggml_mul_mat(ctx, k, q);  // [seq_len, seq_len, num_heads, batch]
    attn = ggml_soft_max(ctx, attn);

    // Apply attention to values
    struct ggml_tensor * v_t = ggml_transpose(ctx, v);
    v_t = ggml_cont(ctx, v_t);
    struct ggml_tensor * out = ggml_mul_mat(ctx, v_t, attn);

    // Reshape back: [head_dim, seq_len, num_heads, batch] -> [hidden_dim, seq_len, batch]
    out = ggml_permute(ctx, out, 0, 2, 1, 3);  // [head_dim, num_heads, seq_len, batch]
    out = ggml_cont(ctx, out);
    out = ggml_reshape_3d(ctx, out, hidden_dim, seq_len, batch);

    // Output projection
    if (out_weight) {
        out = svd_linear(ctx, out, out_weight, nullptr);
    }

    // Residual connection
    out = ggml_add(ctx, out, residual);

    // Reshape back to spatial: [C, T, W*H] -> [W, H, C, T]
    out = ggml_permute(ctx, out, 2, 0, 1, 3);  // [W*H, C, T]
    out = ggml_cont(ctx, out);
    out = ggml_reshape_4d(ctx, out, w, h, c, t);

    return out;
}

// SVD ResBlock with spatial and temporal processing
static struct ggml_tensor * svd_resblock(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * time_embed,
    struct ggml_tensor * spatial_conv_weight,
    struct ggml_tensor * spatial_conv_bias,
    struct ggml_tensor * temporal_conv_weight,
    struct ggml_tensor * temporal_conv_bias,
    struct ggml_tensor * norm1_weight,
    struct ggml_tensor * norm2_weight,
    int n_groups,
    float eps
) {
    struct ggml_tensor * residual = x;

    // First block: norm + silu + spatial conv
    x = svd_group_norm_silu(ctx, x, norm1_weight, n_groups, eps);
    if (spatial_conv_weight) {
        x = svd_conv2d(ctx, x, spatial_conv_weight, spatial_conv_bias, 1, 1);
    }

    // Add time embedding if provided
    if (time_embed) {
        int64_t out_channels = x->ne[2];
        int64_t batch = x->ne[3];

        // Reshape time embedding for broadcasting: [channels] -> [1, 1, channels, batch]
        struct ggml_tensor * t = ggml_silu(ctx, time_embed);
        t = ggml_reshape_4d(ctx, t, 1, 1, out_channels, batch);
        x = ggml_add(ctx, x, t);
    }

    // Second block: norm + silu + spatial conv
    x = svd_group_norm_silu(ctx, x, norm2_weight, n_groups, eps);
    if (spatial_conv_weight) {
        x = svd_conv2d(ctx, x, spatial_conv_weight, spatial_conv_bias, 1, 1);
    }

    // Apply temporal convolution
    x = svd_temporal_conv(ctx, x, temporal_conv_weight, temporal_conv_bias);

    // Residual connection
    x = ggml_add(ctx, x, residual);

    return x;
}

struct ggml_tensor * llama_svd_unet_forward(
    struct llama_svd_unet_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * latents,
    struct ggml_tensor * timestep,
    struct ggml_tensor * image_embed,
    struct ggml_tensor * svd_cond
) {
    // Validate inputs
    if (!ctx) {
        fprintf(stderr, "%s: context is NULL\n", __func__);
        return nullptr;
    }
    if (!gctx) {
        fprintf(stderr, "%s: ggml context is NULL\n", __func__);
        return nullptr;
    }
    if (!latents) {
        fprintf(stderr, "%s: latents tensor is NULL\n", __func__);
        return nullptr;
    }

    // SVD U-Net forward pass:
    // Input: latents [W, H, C, T] (GGML layout)
    // Output: noise prediction [W, H, C, T]

    // Get latent dimensions
    int64_t w = latents->ne[0];   // Width
    int64_t h = latents->ne[1];   // Height
    int64_t c = latents->ne[2];   // Channels
    int64_t t = latents->ne[3];   // Frames (temporal dimension)

    // Constants for SVD U-Net
    const int n_groups = 32;
    const float eps = 1e-6f;

    //
    // Step 1: Time embedding projection
    //
    struct ggml_tensor * time_emb = nullptr;
    if (timestep && ctx->time_embed_linear_1_weight) {
        // Create sinusoidal embedding from timestep
        // timestep should be a scalar or 1D tensor
        int embed_dim = ctx->hidden_dim;
        time_emb = ggml_timestep_embedding(gctx, timestep, embed_dim, 10000);

        // MLP projection: linear -> silu -> linear
        time_emb = svd_linear(gctx, time_emb,
                              ctx->time_embed_linear_1_weight,
                              ctx->time_embed_linear_1_bias);
        time_emb = ggml_silu(gctx, time_emb);
        time_emb = svd_linear(gctx, time_emb,
                              ctx->time_embed_linear_2_weight,
                              ctx->time_embed_linear_2_bias);
    }

    // Add SVD conditioning to time embedding if provided
    if (svd_cond && time_emb) {
        // SVD conditioning includes motion bucket, fps, noise_aug
        // These are added to the time embedding
        struct ggml_tensor * cond_embed = vd_new_tensor_1d(gctx, __func__, GGML_TYPE_F32, ctx->hidden_dim);
        if (cond_embed->data && svd_cond->data) {
            // Project conditioning to hidden dim and add
            float * cond_data = (float *)svd_cond->data;
            float * emb_data = (float *)cond_embed->data;
            for (int i = 0; i < ctx->hidden_dim; i++) {
                // Simple projection: scale conditioning by position
                emb_data[i] = cond_data[0] * sinf((float)i * 0.01f) +
                              cond_data[1] * cosf((float)i * 0.01f) +
                              cond_data[2] * sinf((float)i * 0.02f);
            }
        }
        time_emb = ggml_add(gctx, time_emb, cond_embed);
    }

    // Add image embedding to time embedding if provided (for image conditioning)
    if (image_embed && time_emb) {
        // Flatten and project image embedding to add to time embedding
        int64_t img_elements = ggml_nelements(image_embed);
        if (img_elements > 0) {
            struct ggml_tensor * img_flat = ggml_reshape_1d(gctx, image_embed, img_elements);
            // Mean pool over image features to get a single vector
            struct ggml_tensor * img_mean = vd_new_tensor_1d(gctx, __func__, GGML_TYPE_F32, ctx->hidden_dim);
            if (img_mean->data && img_flat->data) {
                float * mean_data = (float *)img_mean->data;
                float * img_data = (float *)img_flat->data;
                for (int i = 0; i < ctx->hidden_dim; i++) {
                    float sum = 0.0f;
                    int count = 0;
                    for (int64_t j = i; j < img_elements; j += ctx->hidden_dim) {
                        sum += img_data[j];
                        count++;
                    }
                    mean_data[i] = (count > 0) ? sum / count : 0.0f;
                }
            }
            time_emb = ggml_add(gctx, time_emb, img_mean);
        }
    }

    //
    // Step 2: Process through down blocks
    //
    struct ggml_tensor * x = latents;

    // Store skip connections for up blocks
    std::vector<struct ggml_tensor *> skip_connections;
    skip_connections.push_back(x);  // Initial input

    for (int b = 0; b < ctx->n_down_blocks; b++) {
        auto & block = ctx->down_blocks[b];

        // Process resnets in this block
        for (int r = 0; r < block.n_resnets; r++) {
            auto & resnet = block.resnets[r];

            x = svd_resblock(gctx, x, time_emb,
                            resnet.spatial_conv_weight, resnet.spatial_conv_bias,
                            resnet.temporal_conv_weight, resnet.temporal_conv_bias,
                            resnet.norm1_weight, resnet.norm2_weight,
                            n_groups, eps);
        }

        // Process attention blocks
        for (int a = 0; a < block.n_attentions; a++) {
            auto & attn = block.attentions[a];

            // Spatial self-attention (within each frame)
            // TODO: Full spatial attention implementation
            // For now, skip spatial attention if no weights loaded

            // Temporal attention (across frames)
            x = svd_temporal_attention(gctx, x,
                                       attn.temporal_attn_q,
                                       attn.temporal_attn_k,
                                       attn.temporal_attn_v,
                                       attn.temporal_attn_out,
                                       attn.temporal_norm_weight,
                                       ctx->num_heads,
                                       ctx->head_dim);
        }

        // Save for skip connection
        skip_connections.push_back(x);

        // Downsample if weights present
        if (block.downsample_conv_weight) {
            x = svd_conv2d(gctx, x, block.downsample_conv_weight,
                          block.downsample_conv_bias, 2, 1);
        }
    }

    //
    // Step 3: Process through mid block
    //
    if (ctx->mid_block.resnet1_spatial_conv_weight) {
        // First resnet
        x = svd_resblock(gctx, x, time_emb,
                        ctx->mid_block.resnet1_spatial_conv_weight,
                        ctx->mid_block.resnet1_spatial_conv_bias,
                        ctx->mid_block.resnet1_temporal_conv_weight,
                        ctx->mid_block.resnet1_temporal_conv_bias,
                        nullptr, nullptr, n_groups, eps);
    }

    // Mid attention
    if (ctx->mid_block.attn_temporal_q) {
        x = svd_temporal_attention(gctx, x,
                                   ctx->mid_block.attn_temporal_q,
                                   ctx->mid_block.attn_temporal_k,
                                   ctx->mid_block.attn_temporal_v,
                                   ctx->mid_block.attn_temporal_out,
                                   nullptr,
                                   ctx->num_heads,
                                   ctx->head_dim);
    }

    if (ctx->mid_block.resnet2_spatial_conv_weight) {
        // Second resnet
        x = svd_resblock(gctx, x, time_emb,
                        ctx->mid_block.resnet2_spatial_conv_weight,
                        ctx->mid_block.resnet2_spatial_conv_bias,
                        ctx->mid_block.resnet2_temporal_conv_weight,
                        ctx->mid_block.resnet2_temporal_conv_bias,
                        nullptr, nullptr, n_groups, eps);
    }

    //
    // Step 4: Process through up blocks with skip connections
    //
    for (int b = 0; b < ctx->n_up_blocks; b++) {
        auto & block = ctx->up_blocks[b];

        // Get corresponding skip connection (reverse order)
        int skip_idx = (int)skip_connections.size() - 1 - b;
        if (skip_idx >= 0 && skip_idx < (int)skip_connections.size()) {
            struct ggml_tensor * skip = skip_connections[skip_idx];

            // Concatenate skip connection along channel dimension
            // x: [W, H, C1, T], skip: [W, H, C2, T] -> [W, H, C1+C2, T]
            // For now, add them (simpler than concat + conv)
            if (skip && ggml_nelements(skip) == ggml_nelements(x)) {
                x = ggml_add(gctx, x, skip);
            }
        }

        // Process resnets in this block
        for (int r = 0; r < block.n_resnets; r++) {
            auto & resnet = block.resnets[r];

            x = svd_resblock(gctx, x, time_emb,
                            resnet.spatial_conv_weight, resnet.spatial_conv_bias,
                            resnet.temporal_conv_weight, resnet.temporal_conv_bias,
                            resnet.norm1_weight, resnet.norm2_weight,
                            n_groups, eps);
        }

        // Process attention blocks
        for (int a = 0; a < block.n_attentions; a++) {
            auto & attn = block.attentions[a];

            // Temporal attention
            x = svd_temporal_attention(gctx, x,
                                       attn.temporal_attn_q,
                                       attn.temporal_attn_k,
                                       attn.temporal_attn_v,
                                       attn.temporal_attn_out,
                                       attn.temporal_norm_weight,
                                       ctx->num_heads,
                                       ctx->head_dim);
        }

        // Upsample if weights present
        if (block.upsample_conv_weight) {
            // Nearest neighbor upsample followed by conv
            x = ggml_upscale(gctx, x, 2, GGML_SCALE_MODE_NEAREST);
            x = svd_conv2d(gctx, x, block.upsample_conv_weight,
                          block.upsample_conv_bias, 1, 1);
        }
    }

    //
    // Step 5: Output projection
    //
    if (ctx->norm_out_weight) {
        x = svd_group_norm_silu(gctx, x, ctx->norm_out_weight, n_groups, eps);
    }

    if (ctx->conv_out_weight) {
        x = svd_conv2d(gctx, x, ctx->conv_out_weight, ctx->conv_out_bias, 1, 1);
    }

    // Ensure output has same shape as input
    if (x->ne[0] != w || x->ne[1] != h || x->ne[2] != c || x->ne[3] != t) {
        // Reshape if needed (shouldn't happen with proper weights)
        fprintf(stderr, "%s: warning - output shape mismatch, reshaping\n", __func__);
        x = ggml_reshape_4d(gctx, x, w, h, c, t);
    }

    return x;
}

//
// ============================================================================
// CogVideoXDDIMScheduler -- CogVideoX's own noise schedule, in ALPHA space
// ============================================================================
//
// Why this is not a llama_scheduler: see the block comment on
// llama_cogvideo_schedule in the header. The short version is that
// rescale_betas_zero_snr drives alphas_cumprod[999] to exactly 0, so the
// sigma the shared file's one rule is written in terms of does not exist at
// the first step, and CogVideoX's scale_model_input is the identity anyway.
//
// Everything here is transcribed from diffusers 0.40
// `scheduling_ddim_cogvideox.py` and pinned by test-cogvideox-schedule
// against numbers printed by that file on the real config.
//
// The float64 in the beta construction is not decoration. diffusers builds
// `scaled_linear` betas as `linspace(sqrt(b0), sqrt(bT), N, dtype=float64)**2`
// and only then narrows; the cumulative product over 1000 terms is where a
// float32 linspace shows up in the fourth digit of alphas_cumprod at t~900,
// which is exactly where a v-prediction step is most sensitive.

struct llama_cogvideo_schedule {
    int    num_train_timesteps = 1000;
    double final_alpha_cumprod = 1.0;
    std::vector<double> alphas_cumprod;
    std::vector<int>    timesteps;
    int    num_inference_steps = 0;
};

struct llama_cogvideo_schedule * llama_cogvideo_schedule_create(
    int   num_train_timesteps,
    float beta_start,
    float beta_end,
    float snr_shift_scale,
    int   rescale_betas_zero_snr,
    int   set_alpha_to_one
) {
    if (num_train_timesteps <= 1) {
        fprintf(stderr, "%s: num_train_timesteps must be > 1 (got %d)\n",
                __func__, num_train_timesteps);
        return nullptr;
    }
    if (!(beta_start > 0.0f) || !(beta_end > beta_start) || beta_end >= 1.0f) {
        fprintf(stderr,
                "%s: betas must satisfy 0 < beta_start < beta_end < 1 "
                "(got %g, %g)\n", __func__, (double) beta_start, (double) beta_end);
        return nullptr;
    }
    if (!(snr_shift_scale > 0.0f)) {
        fprintf(stderr, "%s: snr_shift_scale must be > 0 (got %g)\n",
                __func__, (double) snr_shift_scale);
        return nullptr;
    }

    auto * s = new (std::nothrow) llama_cogvideo_schedule();
    if (!s) return nullptr;

    const int N = num_train_timesteps;
    s->num_train_timesteps = N;
    s->alphas_cumprod.resize(N);

    // 1. scaled_linear betas, in float64 like the reference.
    const double lo = std::sqrt((double) beta_start);
    const double hi = std::sqrt((double) beta_end);
    double cumprod = 1.0;
    for (int i = 0; i < N; i++) {
        const double root = lo + (hi - lo) * ((double) i / (double) (N - 1));
        const double beta = root * root;
        cumprod *= (1.0 - beta);
        s->alphas_cumprod[i] = cumprod;
    }

    // 2. SNR shift. This is CogVideoX-specific and it comes BEFORE the
    //    zero-terminal-SNR rescale; swapping the order changes every value.
    const double shift = (double) snr_shift_scale;
    for (int i = 0; i < N; i++) {
        const double a = s->alphas_cumprod[i];
        s->alphas_cumprod[i] = a / (shift + (1.0 - shift) * a);
    }

    // 3. Zero terminal SNR (Lin et al., Algorithm 1). Operates on
    //    sqrt(alphas_cumprod), shifts the last entry to 0, rescales so the
    //    first is unchanged, squares back. The terminal value is then EXACTLY
    //    zero -- not small, zero -- which is what makes sigma space unusable.
    if (rescale_betas_zero_snr) {
        std::vector<double> sq(N);
        for (int i = 0; i < N; i++) sq[i] = std::sqrt(s->alphas_cumprod[i]);
        const double sq0 = sq[0];
        const double sqT = sq[N - 1];
        const double denom = sq0 - sqT;
        if (!(std::fabs(denom) > 0.0)) {
            fprintf(stderr, "%s: degenerate schedule (sqrt(alpha_bar) is constant)\n", __func__);
            delete s;
            return nullptr;
        }
        for (int i = 0; i < N; i++) {
            const double v = (sq[i] - sqT) * (sq0 / denom);
            s->alphas_cumprod[i] = v * v;
        }
        s->alphas_cumprod[N - 1] = 0.0;  // exact, not 4e-33
    }

    s->final_alpha_cumprod = set_alpha_to_one ? 1.0 : s->alphas_cumprod[0];
    return s;
}

void llama_cogvideo_schedule_free(struct llama_cogvideo_schedule * s) {
    delete s;
}

int llama_cogvideo_schedule_set_steps(
    struct llama_cogvideo_schedule * s, int num_inference_steps
) {
    if (!s) return -1;
    if (num_inference_steps <= 0) {
        fprintf(stderr, "%s: num_inference_steps must be > 0 (got %d)\n",
                __func__, num_inference_steps);
        return -1;
    }
    if (num_inference_steps > s->num_train_timesteps) {
        fprintf(stderr,
                "%s: %d inference steps exceeds the %d the model was trained with\n",
                __func__, num_inference_steps, s->num_train_timesteps);
        return -1;
    }

    // "trailing" spacing, which is what this checkpoint's config asks for:
    //   round(arange(N, 0, -N/n)) - 1
    // At n = 10 that is 999, 899, ..., 99 -- note it ENDS at 99, not 0, and
    // STARTS at 999, the timestep whose alpha_bar is exactly zero. "leading"
    // would give 900..0 and quietly change every render.
    s->timesteps.clear();
    s->timesteps.reserve(num_inference_steps);
    const double step_ratio = (double) s->num_train_timesteps / (double) num_inference_steps;
    for (int i = 0; i < num_inference_steps; i++) {
        const double v = (double) s->num_train_timesteps - step_ratio * (double) i;
        // numpy's round() is banker's rounding; every value here is exactly
        // representable or a clean half only when N % n == 0, in which case it
        // is an integer, so std::llround agrees. Guard the general case by
        // clamping into range.
        long long t = (long long) std::llround(v) - 1;
        if (t < 0) t = 0;
        if (t > s->num_train_timesteps - 1) t = s->num_train_timesteps - 1;
        s->timesteps.push_back((int) t);
    }
    s->num_inference_steps = num_inference_steps;
    return num_inference_steps;
}

int llama_cogvideo_schedule_timestep(
    const struct llama_cogvideo_schedule * s, int i
) {
    if (!s || i < 0 || i >= (int) s->timesteps.size()) return -1;
    return s->timesteps[i];
}

float llama_cogvideo_schedule_alpha_cumprod(
    const struct llama_cogvideo_schedule * s, int t
) {
    if (!s || t < 0 || t >= (int) s->alphas_cumprod.size()) return -1.0f;
    return (float) s->alphas_cumprod[t];
}

float llama_cogvideo_schedule_input_scale(
    const struct llama_cogvideo_schedule * s, int timestep
) {
    (void) s;
    (void) timestep;
    // CogVideoXDDIMScheduler.scale_model_input returns the sample unchanged.
    // This is a constant with a reason attached, not a stub: the latent is
    // seeded at init_noise_sigma = 1.0 and the model was trained on it.
    return 1.0f;
}

bool llama_cogvideo_schedule_step(
    struct llama_cogvideo_schedule * s,
    const float * model_output,
    int           timestep,
    const float * sample,
    float *       prev,
    size_t        n_elements
) {
    if (!s || !model_output || !sample || !prev || n_elements == 0) {
        fprintf(stderr, "%s: bad arguments\n", __func__);
        return false;
    }
    if (s->num_inference_steps <= 0) {
        fprintf(stderr, "%s: set_steps has not been called\n", __func__);
        return false;
    }
    if (timestep < 0 || timestep >= s->num_train_timesteps) {
        fprintf(stderr, "%s: timestep %d out of range [0,%d)\n",
                __func__, timestep, s->num_train_timesteps);
        return false;
    }

    // prev_timestep uses INTEGER division of the training horizon by the step
    // count -- not "the next entry in the timesteps array". They coincide for
    // divisible step counts and diverge otherwise, and the reference uses the
    // former.
    const int prev_t = timestep - s->num_train_timesteps / s->num_inference_steps;

    const double a_t      = s->alphas_cumprod[timestep];
    const double a_prev   = (prev_t >= 0) ? s->alphas_cumprod[prev_t] : s->final_alpha_cumprod;
    const double beta_t   = 1.0 - a_t;

    const double sqrt_a_t    = std::sqrt(a_t);
    const double sqrt_beta_t = std::sqrt(beta_t);

    // v-prediction: x0_hat = sqrt(a_t)*x_t - sqrt(1-a_t)*v.
    // Note that at t = 999 with zero terminal SNR, a_t is 0, so this reduces
    // to x0_hat = -v -- finite and well defined. The epsilon form
    // (x - sqrt(beta)*eps)/sqrt(a) would divide by zero here, which is the
    // other reason this schedule wants v-prediction specifically.
    const double coeff_a = std::sqrt((1.0 - a_prev) / (1.0 - a_t));   // a_t < 1 always
    const double coeff_b = std::sqrt(a_prev) - sqrt_a_t * coeff_a;

    for (size_t i = 0; i < n_elements; i++) {
        const double x  = (double) sample[i];
        const double v  = (double) model_output[i];
        const double x0 = sqrt_a_t * x - sqrt_beta_t * v;
        prev[i] = (float) (coeff_a * x + coeff_b * x0);
    }
    return true;
}

// ============================================================================
// CogVideoX 3D DiT implementation
//
// CogVideoX 3D DiT has:
// - Patchify: Video patches [B, T, H, W, C] -> [B, N, D]
// - 3D attention: Joint spatial-temporal attention
// - AdaLN-Zero: LayerNorm modulated by timestep
// - T5 text conditioning (same as FLUX)
//

// The CogVideoX text branch is a fixed 226 tokens (T5 prompt embedding), which
// is what the joint-attention concat adds to the video patch count.
static constexpr size_t COGVIDEO_MAX_TEXT_TOKENS = 226;

// The QK LayerNorm inside the attention block uses eps 1e-6 while every other
// LayerNorm in the model uses `cogvideo.norm_eps` (1e-5). Two different epsilons
// in the same block, and diffusers hard-codes this one rather than deriving it
// from the config, so it is hard-coded here too rather than invented as a KV.
static constexpr float COGVIDEO_QK_NORM_EPS = 1e-6f;

struct llama_cogvideo_dit_ctx {
    // GGML context for weights
    struct ggml_context * ctx_weights;

    // Backend for computation
    ggml_backend_t backend;
    ggml_backend_buffer_t buffer;
    std::string backend_name;

    // Model configuration -- every field is read from the GGUF, none is guessed.
    int hidden_dim;
    int num_frames;
    int num_layers;
    int num_heads;
    int head_dim;
    int patch_size;
    int patch_size_t;     // 0/1 for CogVideoX-2b/5B, 2 for CogVideoX-1.5
    int in_channels;
    int out_channels;
    int text_embed_dim;
    int time_embed_dim;
    int max_text_seq_length;
    int temporal_compression_ratio;
    float spatial_interpolation_scale;
    float temporal_interpolation_scale;
    float norm_eps;
    bool flip_sin_to_cos;
    float freq_shift;
    bool use_rope;

    // Whether the joint attention runs through `ggml_flash_attn_ext`. NOT a
    // preference: decided at load time by ASKING the backend whether it can do
    // the op at this model's head_dim (`ggml_backend_supports_op`), because a
    // backend that cannot falls back per-op to the CPU, which for this op is
    // slower than the materialising path it replaced. It is also the flag the
    // admission cost model reads -- so what is admitted and what is built can
    // not disagree.
    bool use_flash_attn;

    // Tensor map for loading
    std::map<std::string, struct ggml_tensor *> tensors;

    // Patch embedding: video Conv2d flattened to a [hidden, in_ch*p*p] matrix by
    // the converter, plus the text projection [hidden, text_embed_dim].
    struct ggml_tensor * patch_embed_proj_weight;
    struct ggml_tensor * patch_embed_proj_bias;
    struct ggml_tensor * patch_embed_text_proj_weight;
    struct ggml_tensor * patch_embed_text_proj_bias;

    // Time embedding
    struct ggml_tensor * time_embed_linear_1_weight;
    struct ggml_tensor * time_embed_linear_1_bias;
    struct ggml_tensor * time_embed_linear_2_weight;
    struct ggml_tensor * time_embed_linear_2_bias;

    // Transformer blocks
    static const int MAX_BLOCKS = 48;  // CogVideoX can have many transformer blocks
    struct {
        // CogVideoXLayerNormZero x2: one affine LayerNorm shared by both streams
        // plus a [6*hidden, time_embed_dim] projection off the time embedding.
        struct ggml_tensor * norm1_norm_weight;
        struct ggml_tensor * norm1_norm_bias;
        struct ggml_tensor * norm1_linear_weight;
        struct ggml_tensor * norm1_linear_bias;
        struct ggml_tensor * norm2_norm_weight;
        struct ggml_tensor * norm2_norm_bias;
        struct ggml_tensor * norm2_linear_weight;
        struct ggml_tensor * norm2_linear_bias;
        // Joint self-attention over [text; video]. attention_bias is true on
        // every CogVideoX, so all four projections carry a bias.
        struct ggml_tensor * attn_q_proj_weight;
        struct ggml_tensor * attn_q_proj_bias;
        struct ggml_tensor * attn_k_proj_weight;
        struct ggml_tensor * attn_k_proj_bias;
        struct ggml_tensor * attn_v_proj_weight;
        struct ggml_tensor * attn_v_proj_bias;
        struct ggml_tensor * attn_out_proj_weight;
        struct ggml_tensor * attn_out_proj_bias;
        // Per-head QK LayerNorm over head_dim, affine, eps 1e-6.
        struct ggml_tensor * attn_norm_q_weight;
        struct ggml_tensor * attn_norm_q_bias;
        struct ggml_tensor * attn_norm_k_weight;
        struct ggml_tensor * attn_norm_k_bias;
        // Feed-forward: 4x expansion, gelu-approximate. NOT GEGLU.
        struct ggml_tensor * ff_linear_1_weight;
        struct ggml_tensor * ff_linear_1_bias;
        struct ggml_tensor * ff_linear_2_weight;
        struct ggml_tensor * ff_linear_2_bias;
    } blocks[MAX_BLOCKS];
    int n_blocks;

    // Output head: plain LayerNorm, then an AdaLayerNorm whose projection
    // chunks (shift, scale) -- the reverse of the block modulation's order.
    struct ggml_tensor * final_norm_weight;
    struct ggml_tensor * final_norm_bias;
    struct ggml_tensor * norm_out_linear_weight;
    struct ggml_tensor * norm_out_linear_bias;
    struct ggml_tensor * norm_out_norm_weight;
    struct ggml_tensor * norm_out_norm_bias;
    struct ggml_tensor * unpatch_weight;
    struct ggml_tensor * unpatch_bias;
};

// Phase 4, review finding 18. CogVideoX is a transformer, so it reuses the DiT
// RESIDENCY (12 F32 activation copies per token per unit of width) but with its
// own width and its own 3D patch grid -- spatial patch_size on both axes and a
// temporal patch_size_t, which is 1 on CogVideoX and 2 on CogVideoX-1.5. It
// does NOT inherit the Wan bytes-per-token constant; that number is width-1536
// specific and CogVideoX-2B is 1920 wide.
static bool video_cogvideo_backend_fits(const struct llama_cogvideo_dit_ctx * ctx,
                                        int latent_w, int latent_h, int num_frames,
                                        char * err, size_t err_size) {
    if (err && err_size > 0) err[0] = '\0';
    if (!ctx || !ctx->backend) return true;

    const size_t need = llama_video_cogvideo_graph_bytes(
            ctx->hidden_dim, ctx->patch_size, ctx->patch_size_t,
            latent_w, latent_h, num_frames,
            ctx->max_text_seq_length, ctx->num_heads, ctx->use_flash_attn);
    if (need == 0) return true;

    const int64_t tokens = llama_video_cogvideo_graph_tokens(
            ctx->patch_size, ctx->patch_size_t, latent_w, latent_h, num_frames);

    // The message names the JOINT length and the attention path, because those
    // are the two numbers that decide whether a refusal here is honest. A
    // refusal that says "17550-token graph" when the sequence the attention
    // actually runs on is 17776 long, and does not say which kernel it costed,
    // is a number nobody can check.
    const int64_t joint = tokens + (ctx->max_text_seq_length > 0 ? ctx->max_text_seq_length : 0);
    char what[160];
    snprintf(what, sizeof(what),
             "a %lld-token 3D transformer graph (joint sequence %lld with the %d text rows, "
             "%s attention)",
             (long long) tokens, (long long) joint, ctx->max_text_seq_length,
             ctx->use_flash_attn ? "flash" : "materialised-score");
    return llama_graph_backend_fits(ctx->backend, need, what, err, err_size);
}

size_t llama_cogvideo_dit_weight_bytes(const struct llama_cogvideo_dit_ctx * ctx) {
    if (!ctx || !ctx->buffer) return 0;
    return ggml_backend_buffer_get_size(ctx->buffer);
}

// ── THE COMPOSED ADMISSION ─────────────────────────────────────────────────
//
// See the header for the peak model and for why the two graphs are maxed while
// the two weight sets are summed. This is the ONLY place the CogVideoX terms
// are added together, and it is the only CogVideoX admission that can refuse:
// before it, `llama_cogvideo_vae_decode_bytes` had exactly one non-test
// caller and that caller printed it.
bool llama_cogvideo_admit(const struct llama_cogvideo_dit_ctx * dit,
                               const struct llama_cogvideo_vae_ctx * vae,
                               int latent_w, int latent_h, int latent_frames,
                               size_t budget, char * err, size_t err_size) {
    if (err && err_size > 0) err[0] = '\0';
    if (latent_w <= 0 || latent_h <= 0 || latent_frames <= 0) return true;

    const size_t w_dit = llama_cogvideo_dit_weight_bytes(dit);
    const size_t w_vae = llama_cogvideo_vae_weight_bytes(vae);

    size_t g_dit = 0;
    if (dit) {
        g_dit = llama_video_cogvideo_graph_bytes(
                dit->hidden_dim, dit->patch_size, dit->patch_size_t,
                latent_w, latent_h, latent_frames,
                dit->max_text_seq_length, dit->num_heads, dit->use_flash_attn);
    }
    const size_t g_vae = llama_cogvideo_vae_decode_bytes_for(vae, latent_w, latent_h, latent_frames);

    // Saturating throughout: every term here can be tens of GiB at a legal
    // geometry and a wrap would turn a refusal into an admission.
    auto add = [](size_t a, size_t b) -> size_t {
        return (a > SIZE_MAX - b) ? SIZE_MAX : a + b;
    };
    const size_t graph = g_dit > g_vae ? g_dit : g_vae;
    const size_t need  = add(add(w_dit, w_vae), graph);

    const size_t have = budget ? budget : llama_video_diffusion_decode_budget_bytes();
    if (need <= have) return true;

    if (err && err_size > 0) {
        const double G = 1024.0 * 1024.0 * 1024.0;
        snprintf(err, err_size,
                 "CogVideoX %dx%dx%d latent needs %.2f GiB and the budget is %.2f GiB. "
                 "weights: DiT %.2f + VAE %.2f; graphs (the larger, not the sum -- the "
                 "denoise finishes before the decode graph is built): DiT %.2f, VAE decode "
                 "%.2f. Reduce the geometry, or raise "
                 "LLAMA_VIDEO_DECODE_BUDGET_MB / lower "
                 "LLAMA_COGVIDEO_VAE_CONV_CHUNK_MB.",
                 latent_w, latent_h, latent_frames,
                 (double) need / G, (double) have / G,
                 (double) w_dit / G, (double) w_vae / G,
                 (double) g_dit / G, (double) g_vae / G);
    }
    return false;
}

// The token count and the byte cost, split out from the admission wrapper above
// so both are testable without a loaded CogVideoX (Phase-4 review finding 1:
// `video_cogvideo_backend_fits` had "zero coverage of any kind").
int64_t llama_video_cogvideo_graph_tokens(int patch_size, int patch_size_t,
                                               int latent_w, int latent_h, int num_frames) {
    if (latent_w <= 0 || latent_h <= 0 || num_frames <= 0) return 0;

    const int p  = patch_size   > 0 ? patch_size   : 2;
    const int pt = patch_size_t > 0 ? patch_size_t : 1;

    // Ceiling on the temporal axis: a partial temporal patch is still a patch,
    // so rounding down would under-cost the very last chunk of a clip.
    const int64_t frames_p = ((int64_t) num_frames + pt - 1) / pt;
    const int64_t tokens   = (int64_t) (latent_w / p) * (latent_h / p) * frames_p;
    return tokens > 0 ? tokens : 0;
}

// ── THE QUADRATIC TERM (round-3 blocker) ───────────────────────────────────
//
// Round 2 measured admission 23x under at CogVideoX's own default geometry and
// stopped before a render, because the residency model below is per-token
// LINEAR and CogVideoX's joint attention is quadratic in the joint sequence.
// This is the term that was missing. It is deliberately a separate exported
// function: the two costs live on different axes, they are falsified by
// different tests, and folding them together is how the miss survived a review.
//
// The materialising path builds `kq = mul_mat(k, q)` -> [S, S, heads] f32 and
// then `soft_max_ext(kq)`, which is NOT an in-place op in ggml -- the allocator
// may reuse kq's block for the result when kq has no other consumer, but that
// is an allocator decision this function cannot see. Costing ONE copy would
// make the estimate depend on an optimisation; two is what the graph can
// legitimately hold at once.
size_t llama_video_cogvideo_attn_bytes(int num_heads, int64_t joint_tokens,
                                            bool flash_attn) {
    if (flash_attn) return 0;            // no score tensor is ever materialised
    if (joint_tokens <= 0) return 0;

    const int64_t h = num_heads > 0 ? num_heads : 1;

    // Saturate rather than wrap. At S = 2^21 this product already exceeds
    // 2^63 on a 30-head model, and a wrapped cost is a cost that admits.
    const long double scores =
        (long double) joint_tokens * (long double) joint_tokens * (long double) h * 4.0L * 2.0L;
    if (scores >= (long double) SIZE_MAX) return SIZE_MAX;
    return (size_t) scores;
}

size_t llama_video_cogvideo_graph_bytes(int hidden_dim, int patch_size, int patch_size_t,
                                             int latent_w, int latent_h, int num_frames,
                                             int text_len, int num_heads, bool flash_attn) {
    const int64_t tokens = llama_video_cogvideo_graph_tokens(
            patch_size, patch_size_t, latent_w, latent_h, num_frames);
    if (tokens <= 0) return 0;

    // The residency runs over the JOINT sequence, not the video tokens alone:
    // the text rows are concatenated in at the patch embed and stay in the
    // stream through every block. 226 rows is small against 17550 and large
    // against the 514-token golden geometry, so dropping them is wrong at
    // exactly the size where the numbers are checked.
    const int64_t joint = tokens + (text_len > 0 ? text_len : 0);

    // CogVideoX shares the Wan DiT's RESIDENCY (12 F32 activation copies per
    // token per unit of width) but not its constant: that number is width-1536
    // specific and CogVideoX carries its own hidden width.
    const size_t resident =
        (size_t) joint * llama_dit_graph_bytes_per_token_for_width(hidden_dim);

    const size_t attn = llama_video_cogvideo_attn_bytes(num_heads, joint, flash_attn);
    if (attn > SIZE_MAX - resident) return SIZE_MAX;
    return resident + attn;
}

// ── THE DECLARATION TABLE (Phase-4 review finding 1) ───────────────────────
//
// One switch with no `default:`, so adding a `llama_video_type` without
// deciding how it is costed is a -Wswitch warning at compile time AND an
// UNCLASSIFIED at run time that admission refuses. The test
// `test_every_video_type_declares_a_device_cost` walks every value and rejects
// the omission before it can ship.
enum llama_video_cost_family llama_video_device_cost_family(
        enum llama_video_type type) {
    switch (type) {
        case LLAMA_VIDEO_ANIMATEDIFF_SD15:
        case LLAMA_VIDEO_ANIMATEDIFF_SDXL:
        case LLAMA_VIDEO_SVD:
        case LLAMA_VIDEO_SVD_XT:
            return LLAMA_VIDEO_COST_UNET_CELLS;

        case LLAMA_VIDEO_COGVIDEO:
        case LLAMA_VIDEO_COGVIDEO15:
            return LLAMA_VIDEO_COST_COGVIDEO_TOKENS;

        case LLAMA_VIDEO_WAN21:
        case LLAMA_VIDEO_WAN22:
        case LLAMA_VIDEO_HUNYUAN_VIDEO:
        case LLAMA_VIDEO_LTX_VIDEO:
        case LLAMA_VIDEO_MOCHI:
            return LLAMA_VIDEO_COST_DIT_TOKENS;

        case LLAMA_VIDEO_LTX2:
            return LLAMA_VIDEO_COST_SEGMENTED;

        case LLAMA_VIDEO_UNKNOWN:
            return LLAMA_VIDEO_COST_NOT_RENDERABLE;

        // Not a type; it is the count. Listed so the switch stays exhaustive
        // and -Wswitch keeps working.
        case LLAMA_VIDEO_TYPE_COUNT:
            return LLAMA_VIDEO_COST_UNCLASSIFIED;
    }
    return LLAMA_VIDEO_COST_UNCLASSIFIED;
}

// ── THE COGVIDEOX DiT LOADER ────────────────────────────────────────────────
//
// Round 1 left a refusal here because the loader read two tensors
// (`cogvideo.blocks.N.adaln.scale` / `.shift`) that correspond to no CogVideoX
// weight at all, so the timestep was computed and then discarded. That is
// fixed: the 24-per-block naming below is the converter's own, every one of the
// checkpoint's 736 tensors has a slot, and the loader REFUSES if the count it
// slotted is not the count the file carries.
//
// The refusal did not disappear, it moved up a layer: CogVideoX still has no
// VAE decoder in this tree, so `llama_video_diffusion_load` refuses the
// whole pipeline. This function is now honest on its own terms -- it either
// loads every tensor of a real CogVideoX transformer or it loads nothing -- and
// is exercised directly by `test-cogvideox-dit` against the golden per-stage
// dumps from diffusers 0.40.
struct llama_cogvideo_dit_ctx * llama_cogvideo_dit_load(const char * path) {
    if (!path) {
        fprintf(stderr, "%s: path is NULL\n", __func__);
        return nullptr;
    }

    fprintf(stderr, "%s: loading CogVideoX 3D DiT from '%s'\n", __func__, path);

    // Open GGUF file for metadata
    struct ggml_context * ctx_meta = nullptr;
    struct gguf_init_params gguf_params = {
        /*.no_alloc = */ true,
        /*.ctx      = */ &ctx_meta,
    };

    struct gguf_context * ctx_gguf = gguf_init_from_file(path, gguf_params);
    if (!ctx_gguf) {
        fprintf(stderr, "%s: failed to open GGUF file '%s'\n", __func__, path);
        return nullptr;
    }

    const int n_tensors = gguf_get_n_tensors(ctx_gguf);
    fprintf(stderr, "%s: found %d tensors in GGUF file\n", __func__, n_tensors);

    // ── EVERY CONFIG NUMBER COMES FROM THE FILE ────────────────────────────
    //
    // The old loader defaulted to the CogVideoX-5B geometry and then let any
    // missing KV stand, so a 2b file with one absent key would have been run as
    // a 42-layer 3072-wide model without a word. `convert_cogvideox_to_gguf.py`
    // emits all of these unconditionally (it fails the conversion rather than
    // omit one), so a missing key means a file this build did not produce.
    struct cog_kv_missing { std::vector<std::string> names; };
    cog_kv_missing missing;

    auto kv_u32 = [&](const char * key, int * out) {
        const int idx = gguf_find_key(ctx_gguf, key);
        if (idx < 0) { missing.names.push_back(key); return; }
        *out = (int) gguf_get_val_u32(ctx_gguf, idx);
    };
    auto kv_f32 = [&](const char * key, float * out) {
        const int idx = gguf_find_key(ctx_gguf, key);
        if (idx < 0) { missing.names.push_back(key); return; }
        *out = gguf_get_val_f32(ctx_gguf, idx);
    };
    auto kv_bool = [&](const char * key, bool * out) {
        const int idx = gguf_find_key(ctx_gguf, key);
        if (idx < 0) { missing.names.push_back(key); return; }
        *out = gguf_get_val_u32(ctx_gguf, idx) != 0;
    };

    int   hidden_dim = 0, num_frames = 0, num_layers = 0, num_heads = 0, head_dim = 0;
    int   patch_size = 0, patch_size_t = 0, in_channels = 0, out_channels = 0;
    int   text_embed_dim = 0, time_embed_dim = 0, max_text_seq_length = 0;
    int   temporal_compression_ratio = 0;
    float spatial_interpolation_scale = 0.0f, temporal_interpolation_scale = 0.0f;
    float norm_eps = 0.0f, freq_shift = 0.0f;
    bool  flip_sin_to_cos = false, use_rope = false;

    // ── REFUSE BY NAME, NOT BY ACCIDENT (review finding 7) ─────────────────
    //
    // The converter writes `general.architecture = "cogvideo"` and it was never
    // read back. A wan or an LTX-2.5 GGUF was refused only INCIDENTALLY, by the
    // missing-KV sweep below -- so the diagnosis a user got was "19 CogVideoX
    // keys are absent" for a file that was never a CogVideoX file at all. The
    // in-tree pattern is `ltx2_vae_load`'s gate on `ltx2.vae_kind`; this is the
    // same gate, and it runs FIRST so the identity answer wins over the
    // completeness answer.
    {
        const int ai = gguf_find_key(ctx_gguf, "general.architecture");
        const char * arch = (ai >= 0 && gguf_get_kv_type(ctx_gguf, ai) == GGUF_TYPE_STRING)
                          ? gguf_get_val_str(ctx_gguf, ai) : "";
        if (strcmp(arch, "cogvideo") != 0) {
            fprintf(stderr,
                    "%s: refusing '%s': general.architecture is \"%s\", expected \"cogvideo\". "
                    "This is not a CogVideoX transformer -- it is %s. "
                    "convert_cogvideox_to_gguf.py writes that key on every file it produces.\n",
                    __func__, path, arch,
                    arch[0] ? "a GGUF for another architecture" : "a GGUF with no architecture key");
            gguf_free(ctx_gguf);
            if (ctx_meta) ggml_free(ctx_meta);
            return nullptr;
        }
    }

    kv_u32 ("cogvideo.hidden_dim",                   &hidden_dim);
    kv_u32 ("cogvideo.num_frames",                   &num_frames);
    kv_u32 ("cogvideo.num_layers",                   &num_layers);
    kv_u32 ("cogvideo.num_heads",                    &num_heads);
    kv_u32 ("cogvideo.head_dim",                     &head_dim);
    kv_u32 ("cogvideo.patch_size",                   &patch_size);
    kv_u32 ("cogvideo.patch_size_t",                 &patch_size_t);
    kv_u32 ("cogvideo.in_channels",                  &in_channels);
    kv_u32 ("cogvideo.out_channels",                 &out_channels);
    kv_u32 ("cogvideo.text_embed_dim",               &text_embed_dim);
    kv_u32 ("cogvideo.time_embed_dim",               &time_embed_dim);
    kv_u32 ("cogvideo.max_text_seq_length",          &max_text_seq_length);
    kv_u32 ("cogvideo.temporal_compression_ratio",   &temporal_compression_ratio);
    kv_f32 ("cogvideo.spatial_interpolation_scale",  &spatial_interpolation_scale);
    kv_f32 ("cogvideo.temporal_interpolation_scale", &temporal_interpolation_scale);
    kv_f32 ("cogvideo.norm_eps",                     &norm_eps);
    kv_f32 ("cogvideo.freq_shift",                   &freq_shift);
    kv_bool("cogvideo.flip_sin_to_cos",              &flip_sin_to_cos);
    kv_bool("cogvideo.use_rope",                     &use_rope);

    if (!missing.names.empty()) {
        std::string joined;
        for (size_t i = 0; i < missing.names.size(); i++) {
            if (i) joined += ", ";
            joined += missing.names[i];
        }
        fprintf(stderr,
                "%s: refusing '%s': %zu required CogVideoX KV(s) absent (%s). "
                "convert_cogvideox_to_gguf.py emits every one of these or fails the "
                "conversion, so this file was not produced by it. Guessing them would "
                "silently run the wrong geometry.\n",
                __func__, path, missing.names.size(), joined.c_str());
        gguf_free(ctx_gguf);
        if (ctx_meta) ggml_free(ctx_meta);
        return nullptr;
    }

    if (head_dim <= 0 || num_heads <= 0 || hidden_dim != num_heads * head_dim) {
        fprintf(stderr, "%s: refusing '%s': hidden_dim %d != num_heads %d * head_dim %d\n",
                __func__, path, hidden_dim, num_heads, head_dim);
        gguf_free(ctx_gguf);
        if (ctx_meta) ggml_free(ctx_meta);
        return nullptr;
    }

    // 2b/5B carry patch_size_t 0 (absent in their config); 1.5 carries 2. The
    // temporal patching path is NOT implemented, so a file that needs it is
    // refused rather than run as if it did not.
    if (patch_size_t > 1) {
        fprintf(stderr,
                "%s: refusing '%s': patch_size_t=%d (CogVideoX-1.5). The temporal "
                "patch/unpatch path is not implemented; only patch_size_t in {0,1} runs.\n",
                __func__, path, patch_size_t);
        gguf_free(ctx_gguf);
        if (ctx_meta) ggml_free(ctx_meta);
        return nullptr;
    }

    // Same refusal shape for RoPE: 2b's only position signal is the absolute
    // 3-D sin-cos embedding, and that is what is built below. 5B sets
    // use_rotary_positional_embeddings and would need a different one.
    if (use_rope) {
        fprintf(stderr,
                "%s: refusing '%s': use_rotary_positional_embeddings is set. This "
                "forward builds the absolute 3-D sin-cos embedding CogVideoX-2b uses "
                "and no RoPE; running it on a RoPE model would apply the wrong "
                "position signal, not a missing one.\n",
                __func__, path);
        gguf_free(ctx_gguf);
        if (ctx_meta) ggml_free(ctx_meta);
        return nullptr;
    }

    fprintf(stderr, "%s: CogVideoX DiT config: hidden=%d layers=%d heads=%dx%d patch=%d "
            "in_ch=%d text_dim=%d time_dim=%d text_len=%d eps=%g\n",
            __func__, hidden_dim, num_layers, num_heads, head_dim, patch_size,
            in_channels, text_embed_dim, time_embed_dim, max_text_seq_length, norm_eps);
    // Create context
    struct llama_cogvideo_dit_ctx * ctx = new (std::nothrow) llama_cogvideo_dit_ctx();
    if (!ctx) {
        fprintf(stderr, "%s: failed to allocate context\n", __func__);
        gguf_free(ctx_gguf);
        if (ctx_meta) ggml_free(ctx_meta);
        return nullptr;
    }

    // `new T()` value-initialises, so every tensor pointer in the struct and in
    // all MAX_BLOCKS block slots is already null. The old loader re-nulled 15 of
    // them by hand and thereby documented which fields existed; that list is now
    // in the struct itself, and a hand-written list is exactly what goes stale
    // when a field is added.
    ctx->hidden_dim                   = hidden_dim;
    ctx->num_frames                   = num_frames;
    ctx->num_layers                   = num_layers;
    ctx->num_heads                    = num_heads;
    ctx->head_dim                     = head_dim;
    ctx->patch_size                   = patch_size;
    ctx->patch_size_t                 = patch_size_t;
    ctx->in_channels                  = in_channels;
    ctx->out_channels                 = out_channels;
    ctx->text_embed_dim               = text_embed_dim;
    ctx->time_embed_dim               = time_embed_dim;
    ctx->max_text_seq_length          = max_text_seq_length;
    ctx->temporal_compression_ratio   = temporal_compression_ratio;
    ctx->spatial_interpolation_scale  = spatial_interpolation_scale;
    ctx->temporal_interpolation_scale = temporal_interpolation_scale;
    ctx->norm_eps                     = norm_eps;
    ctx->flip_sin_to_cos              = flip_sin_to_cos;
    ctx->freq_shift                   = freq_shift;
    ctx->use_rope                     = use_rope;
    ctx->n_blocks                     = 0;

    // Create data context for tensors
    size_t ctx_size = (n_tensors + 1) * ggml_tensor_overhead();
    struct ggml_init_params data_params = {
        /*.mem_size   = */ ctx_size,
        /*.mem_buffer = */ nullptr,
        /*.no_alloc   = */ true,
    };
    ctx->ctx_weights = ggml_init(data_params);
    if (!ctx->ctx_weights) {
        fprintf(stderr, "%s: failed to create weights context\n", __func__);
        gguf_free(ctx_gguf);
        if (ctx_meta) ggml_free(ctx_meta);
        delete ctx;
        return nullptr;
    }

    // Build tensor offset map and create tensors
    std::map<std::string, size_t> tensor_offsets;
    std::vector<struct ggml_tensor *> tensors_to_load;
    size_t data_offset = gguf_get_data_offset(ctx_gguf);

    for (int i = 0; i < n_tensors; i++) {
        const char * name = gguf_get_tensor_name(ctx_gguf, i);
        size_t offset = data_offset + gguf_get_tensor_offset(ctx_gguf, i);
        tensor_offsets[name] = offset;

        // Get tensor from metadata context and duplicate to data context
        struct ggml_tensor * meta_tensor = ggml_get_tensor(ctx_meta, name);
        if (meta_tensor) {
            struct ggml_tensor * data_tensor = ggml_dup_tensor(ctx->ctx_weights, meta_tensor);
            ggml_set_name(data_tensor, name);
            ctx->tensors[name] = data_tensor;
            tensors_to_load.push_back(data_tensor);
        }
    }

    // ── THE NAMING CONTRACT, AND THE `used == total` GATE ──────────────────
    //
    // Copied in shape from the LTX-2.5 VAE loader (`ltx2_vae_n_tensors_used`):
    // every slot below counts, and at the end the count must equal the file's
    // tensor count. A name this loader does not know is therefore not "extra
    // metadata", it is a file this build cannot run -- which is the only way to
    // stop a rename in the converter from silently zeroing a weight.
    //
    // 16 top level + 24 per block. For CogVideoX-2b that is 16 + 24*30 = 736.
    int n_used = 0;
    std::vector<std::string> wanted_missing;

    auto need = [&](const std::string & name) -> struct ggml_tensor * {
        auto it = ctx->tensors.find(name);
        if (it == ctx->tensors.end()) {
            wanted_missing.push_back(name);
            return nullptr;
        }
        n_used++;
        return it->second;
    };

    // Patch embedding (4)
    ctx->patch_embed_proj_weight      = need("cogvideo.patch_embed.proj.weight");
    ctx->patch_embed_proj_bias        = need("cogvideo.patch_embed.proj.bias");
    ctx->patch_embed_text_proj_weight = need("cogvideo.patch_embed.text_proj.weight");
    ctx->patch_embed_text_proj_bias   = need("cogvideo.patch_embed.text_proj.bias");

    // Time embedding MLP (4)
    ctx->time_embed_linear_1_weight = need("cogvideo.time_embed.linear_1.weight");
    ctx->time_embed_linear_1_bias   = need("cogvideo.time_embed.linear_1.bias");
    ctx->time_embed_linear_2_weight = need("cogvideo.time_embed.linear_2.weight");
    ctx->time_embed_linear_2_bias   = need("cogvideo.time_embed.linear_2.bias");

    // Output head (8)
    ctx->final_norm_weight       = need("cogvideo.final_norm.weight");
    ctx->final_norm_bias         = need("cogvideo.final_norm.bias");
    ctx->norm_out_linear_weight  = need("cogvideo.norm_out.linear.weight");
    ctx->norm_out_linear_bias    = need("cogvideo.norm_out.linear.bias");
    ctx->norm_out_norm_weight    = need("cogvideo.norm_out.norm.weight");
    ctx->norm_out_norm_bias      = need("cogvideo.norm_out.norm.bias");
    ctx->unpatch_weight          = need("cogvideo.unpatch.weight");
    ctx->unpatch_bias            = need("cogvideo.unpatch.bias");

    if (num_layers > llama_cogvideo_dit_ctx::MAX_BLOCKS) {
        fprintf(stderr, "%s: refusing '%s': num_layers %d exceeds MAX_BLOCKS %d\n",
                __func__, path, num_layers, llama_cogvideo_dit_ctx::MAX_BLOCKS);
        gguf_free(ctx_gguf);
        if (ctx_meta) ggml_free(ctx_meta);
        llama_cogvideo_dit_free(ctx);
        return nullptr;
    }

    // 24 per block. Every one is required: this loop does NOT stop early on a
    // missing block, because "the file has 29 blocks and the config says 30" is
    // a corrupt file, not a smaller model.
    for (int i = 0; i < num_layers; i++) {
        const std::string p_ = "cogvideo.blocks." + std::to_string(i) + ".";
        auto & blk = ctx->blocks[i];

        blk.norm1_norm_weight   = need(p_ + "norm1.norm.weight");
        blk.norm1_norm_bias     = need(p_ + "norm1.norm.bias");
        blk.norm1_linear_weight = need(p_ + "norm1.linear.weight");
        blk.norm1_linear_bias   = need(p_ + "norm1.linear.bias");
        blk.norm2_norm_weight   = need(p_ + "norm2.norm.weight");
        blk.norm2_norm_bias     = need(p_ + "norm2.norm.bias");
        blk.norm2_linear_weight = need(p_ + "norm2.linear.weight");
        blk.norm2_linear_bias   = need(p_ + "norm2.linear.bias");

        blk.attn_q_proj_weight   = need(p_ + "attn.q_proj.weight");
        blk.attn_q_proj_bias     = need(p_ + "attn.q_proj.bias");
        blk.attn_k_proj_weight   = need(p_ + "attn.k_proj.weight");
        blk.attn_k_proj_bias     = need(p_ + "attn.k_proj.bias");
        blk.attn_v_proj_weight   = need(p_ + "attn.v_proj.weight");
        blk.attn_v_proj_bias     = need(p_ + "attn.v_proj.bias");
        blk.attn_out_proj_weight = need(p_ + "attn.out_proj.weight");
        blk.attn_out_proj_bias   = need(p_ + "attn.out_proj.bias");

        blk.attn_norm_q_weight = need(p_ + "attn.norm_q.weight");
        blk.attn_norm_q_bias   = need(p_ + "attn.norm_q.bias");
        blk.attn_norm_k_weight = need(p_ + "attn.norm_k.weight");
        blk.attn_norm_k_bias   = need(p_ + "attn.norm_k.bias");

        blk.ff_linear_1_weight = need(p_ + "ff.linear_1.weight");
        blk.ff_linear_1_bias   = need(p_ + "ff.linear_1.bias");
        blk.ff_linear_2_weight = need(p_ + "ff.linear_2.weight");
        blk.ff_linear_2_bias   = need(p_ + "ff.linear_2.bias");
    }
    ctx->n_blocks = num_layers;

    if (!wanted_missing.empty()) {
        fprintf(stderr, "%s: refusing '%s': %zu required tensor(s) absent, first 8:\n",
                __func__, path, wanted_missing.size());
        for (size_t i = 0; i < wanted_missing.size() && i < 8; i++) {
            fprintf(stderr, "%s:   %s\n", __func__, wanted_missing[i].c_str());
        }
        gguf_free(ctx_gguf);
        if (ctx_meta) ggml_free(ctx_meta);
        llama_cogvideo_dit_free(ctx);
        return nullptr;
    }

    if (n_used != n_tensors) {
        fprintf(stderr,
                "%s: refusing '%s': slotted %d of %d tensors. Every tensor in a "
                "CogVideoX transformer GGUF must have a slot -- an unslotted one is a "
                "weight this forward would silently skip.\n",
                __func__, path, n_used, n_tensors);
        gguf_free(ctx_gguf);
        if (ctx_meta) ggml_free(ctx_meta);
        llama_cogvideo_dit_free(ctx);
        return nullptr;
    }

    // ---- BACKEND SELECTION (round 5) ---------------------------------------
    //
    // Through round 4 this line was `ggml_backend_init_by_type(CPU)` with the
    // comment "CPU for now", and round 4 measured the bill: 120 s per denoise
    // step, which is 20 hours at CogVideoX's own default geometry. See
    // llama-cogvideox-backend.h for why the CPU fallback is not the same
    // CPU path it replaces either -- the old one ran at ggml's default FOUR
    // threads regardless of the host.
    //
    // The fallback is a real one: 1.7B f32 params is 6.3 GiB of weights, and a
    // device that cannot hold them must yield a slower render rather than a
    // refused load.
    ctx->backend = cogvideo_init_backend(__func__, &ctx->backend_name);
    if (!ctx->backend) {
        fprintf(stderr, "%s: failed to initialize backend\n", __func__);
        gguf_free(ctx_gguf);
        if (ctx_meta) ggml_free(ctx_meta);
        llama_cogvideo_dit_free(ctx);
        return nullptr;
    }

    // Allocate buffer for tensors
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(ctx->backend);
    ctx->buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx->ctx_weights, buft);
    if (!ctx->buffer && !ggml_backend_buft_is_host(buft)) {
        fprintf(stderr, "%s: '%s' could not hold the transformer weights; "
                        "falling back to the CPU\n", __func__, ctx->backend_name.c_str());
        ggml_backend_free(ctx->backend);
        ctx->backend = cogvideo_init_cpu_backend();
        ctx->backend_name = "CPU";
        if (ctx->backend) {
            buft = ggml_backend_get_default_buffer_type(ctx->backend);
            ctx->buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx->ctx_weights, buft);
        }
    }
    if (!ctx->buffer) {
        fprintf(stderr, "%s: failed to allocate tensor buffer\n", __func__);
        gguf_free(ctx_gguf);
        if (ctx_meta) ggml_free(ctx_meta);
        llama_cogvideo_dit_free(ctx);
        return nullptr;
    }

    // Load tensor data from file
    std::ifstream fin(path, std::ios::binary);
    if (!fin) {
        fprintf(stderr, "%s: failed to open file for reading\n", __func__);
        gguf_free(ctx_gguf);
        if (ctx_meta) ggml_free(ctx_meta);
        llama_cogvideo_dit_free(ctx);
        return nullptr;
    }

    // REVIEW FINDING 4. THE NAMES WERE GATED AND THE BYTES WERE NOT.
    //
    // This branch's best property is "every tensor is slotted or the load
    // refuses" -- and it stopped one step short: `fin.read()`'s status was
    // ignored, a failed `seekg` did `continue`, and `loaded_count` was printed
    // rather than compared. A truncated or corrupt GGUF therefore loaded
    // "successfully" with uninitialised buffers behind correctly-named tensors,
    // which is the exact failure mode the name accounting exists to prevent,
    // one layer down. Every read is now checked and any shortfall refuses.
    // See the VAE loader for what a truncated file actually does (gguf rejects
    // it first) and why this path carries a fault injector.
    long fault_at = -1;
    if (const char * fe = getenv("LLAMA_COGVIDEO_FAULT_TENSOR_READ")) fault_at = atol(fe);

    std::vector<uint8_t> read_buf;
    int loaded_count = 0;
    uint64_t total_params = 0;
    std::string read_error;

    for (auto * tensor : tensors_to_load) {
        auto it = tensor_offsets.find(tensor->name);
        if (it == tensor_offsets.end()) {
            read_error = std::string("no data offset for '") + tensor->name + "'";
            break;
        }

        size_t offset = it->second;
        size_t nbytes = ggml_nbytes(tensor);

        fin.seekg(offset, std::ios::beg);
        if (!fin) {
            char b[512];
            snprintf(b, sizeof(b), "seek to '%s' at offset %zu failed (file is short)",
                     tensor->name, offset);
            read_error = b;
            break;
        }

        char * dst;
        if (ggml_backend_buft_is_host(buft)) {
            dst = reinterpret_cast<char *>(tensor->data);
        } else {
            read_buf.resize(nbytes);
            dst = reinterpret_cast<char *>(read_buf.data());
        }
        fin.read(dst, (std::streamsize) nbytes);
        // gcount(), not just the stream flags: a short read sets failbit AND
        // tells us how far it got, which is the number that makes the refusal
        // diagnosable rather than merely loud.
        const bool faulted = (fault_at >= 0 && (long) loaded_count == fault_at);
        if (faulted || !fin || (size_t) fin.gcount() != nbytes) {
            char b[512];
            snprintf(b, sizeof(b),
                     "'%s' wanted %zu bytes at offset %zu and got %lld -- the file is "
                     "truncated or the offsets are wrong%s",
                     tensor->name, nbytes, offset,
                     faulted ? 0LL : (long long) fin.gcount(),
                     faulted ? " (LLAMA_COGVIDEO_FAULT_TENSOR_READ)" : "");
            read_error = b;
            break;
        }
        if (!ggml_backend_buft_is_host(buft)) {
            ggml_backend_tensor_set(tensor, read_buf.data(), 0, nbytes);
        }

        loaded_count++;
        total_params += ggml_nelements(tensor);
    }

    if (!read_error.empty() || loaded_count != (int) tensors_to_load.size()) {
        fprintf(stderr,
                "%s: refusing '%s': read %d of %zu tensor payloads%s%s. Names were accounted "
                "for and bytes were not, which would have loaded uninitialised weights behind "
                "correctly-named tensors.\n",
                __func__, path, loaded_count, tensors_to_load.size(),
                read_error.empty() ? "" : " -- ", read_error.c_str());
        gguf_free(ctx_gguf);
        if (ctx_meta) ggml_free(ctx_meta);
        llama_cogvideo_dit_free(ctx);
        return nullptr;
    }

    fprintf(stderr, "%s: loaded %d tensors (%.2fM params) from GGUF file\n",
            __func__, loaded_count, total_params / 1e6);
    fprintf(stderr, "%s: CogVideoX 3D DiT: %d transformer blocks, backend %s\n",
            __func__, ctx->n_blocks, ctx->backend_name.c_str());

    // ---- flash attention: ASKED, not assumed -------------------------------
    //
    // Round 2's blocker. The joint attention materialises an
    // [S, S, heads] f32 score tensor, which at CogVideoX's own default
    // (720x480x49 -> S = 17776, 30 heads) is 35.3 GiB and fits on nothing.
    // `ggml_flash_attn_ext` never writes it down.
    //
    // Whether it is available is a question for the BACKEND, so it is asked:
    // a probe node at this model's real head_dim and head count is built and
    // `ggml_backend_supports_op` decides. Defaulting to on and relying on the
    // scheduler's per-op fallback would be worse than the path it replaces --
    // an unsupported FA falls back to the CPU one op at a time, mid-graph.
    //
    // The answer is stored on the context because ADMISSION READS IT. If this
    // were re-derived at graph-build time the cost model and the graph could
    // disagree, which is the exact failure round 2 found: a green admission
    // check in front of an allocation nothing can serve.
    {
        const char * fa_env = getenv("LLAMA_COGVIDEO_FLASH_ATTN");
        bool fa = true;
        const char * why = "backend supports GGML_OP_FLASH_ATTN_EXT at head_dim %d";

        if (fa_env && atoi(fa_env) == 0) {
            fa  = false;
            why = "LLAMA_COGVIDEO_FLASH_ATTN=0 (head_dim %d)";
        } else {
            const size_t probe_mem = 8 * ggml_tensor_overhead() + 1024;
            struct ggml_init_params pp = { probe_mem, nullptr, true };
            struct ggml_context * pc = ggml_init(pp);
            if (!pc) {
                fa  = false;
                why = "could not build the probe graph (head_dim %d)";
            } else {
                // 64 query rows and 64 kv rows: enough that no backend rejects
                // it as degenerate, small enough to cost nothing. head_dim and
                // head count are the model's own, because those are the two
                // dimensions a backend actually restricts.
                const int64_t hd = ctx->head_dim > 0 ? ctx->head_dim : 64;
                const int64_t nh = ctx->num_heads > 0 ? ctx->num_heads : 1;
                struct ggml_tensor * pq = ggml_new_tensor_3d(pc, GGML_TYPE_F32, hd, 64, nh);
                struct ggml_tensor * pk = ggml_new_tensor_3d(pc, GGML_TYPE_F32, hd, 64, nh);
                struct ggml_tensor * pv = ggml_new_tensor_3d(pc, GGML_TYPE_F32, hd, 64, nh);
                struct ggml_tensor * pn = ggml_flash_attn_ext(pc, pq, pk, pv, nullptr, 1.0f, 0.0f, 0.0f);
                ggml_prec_set_acc(pn, GGML_PREC_F32);
                fa = pn && ggml_backend_supports_op(ctx->backend, pn);
                if (!fa) why = "backend cannot do GGML_OP_FLASH_ATTN_EXT at head_dim %d";
                ggml_free(pc);
            }
        }
        ctx->use_flash_attn = fa;

        char reason[128];
        snprintf(reason, sizeof(reason), why, ctx->head_dim);
        fprintf(stderr, "%s: CogVideoX joint attention: %s -- %s\n", __func__,
                fa ? "flash (ggml_flash_attn_ext, PREC_F32)"
                   : "materialised scores (mul_mat + soft_max), QUADRATIC in the joint sequence",
                reason);
    }

    // Cleanup GGUF context
    gguf_free(ctx_gguf);
    if (ctx_meta) ggml_free(ctx_meta);

    return ctx;
}

void llama_cogvideo_dit_free(struct llama_cogvideo_dit_ctx * ctx) {
    if (!ctx) return;

    if (ctx->buffer) {
        ggml_backend_buffer_free(ctx->buffer);
    }
    if (ctx->backend) {
        ggml_backend_free(ctx->backend);
    }
    if (ctx->ctx_weights) {
        ggml_free(ctx->ctx_weights);
    }

    delete ctx;
}

int llama_cogvideo_dit_max_text_seq_length(const struct llama_cogvideo_dit_ctx * ctx) {
    return ctx ? ctx->max_text_seq_length : 0;
}

int llama_cogvideo_dit_text_embed_dim(const struct llama_cogvideo_dit_ctx * ctx) {
    return ctx ? ctx->text_embed_dim : 0;
}

//
// ── COGVIDEOX T5 CONDITIONING ──────────────────────────────────────────────
//
// Transcribed from `CogVideoXPipeline._get_t5_prompt_embeds` (diffusers 0.36
// and 0.40 are byte-identical here), and verified against a real encode of a
// real prompt on the real weights by `test-cogvideox-t5`.
//
// THE ONE THING THAT IS DIFFERENT FROM EVERY OTHER VIDEO MODEL IN THIS FILE,
// AND IT IS NOT A DETAIL: the padding is on the TOKENS, not on the embedding.
//
//   wan, mochi, hunyuan:  encode the prompt, then ZERO-FILL the output tensor
//                         out to the context length.
//   CogVideoX:            pad the TOKEN IDS to 226 with <pad> (id 0) and run
//                         T5 over all 226 of them, with NO attention mask.
//
// The reference call is literally `self.text_encoder(text_input_ids)[0]` --
// no mask argument. In HuggingFace that means an ALL-ONES mask, so the pad
// positions are attended to and attend out, and they come back carrying the
// <pad> embedding propagated through 24 encoder layers. MEASURED on the real
// weights: the row norm at the first pad position is 8.65 for the render
// prompt and 7.79 for the empty uncond prompt. Zero is what the wan-style
// spelling would produce, so the two are not close and not interchangeable --
// they are different conditioning, and the DiT attends over every one of the
// 226 rows.
//
// The empty string is the same story: `negative_prompt or ""` tokenizes to a
// SINGLE token (`</s>`, id 1) plus 225 pads, and encodes to a tensor with
// std 0.148. The uncond branch of CFG is not a zero tensor.
//
// Truncation is `truncation=True` with `add_special_tokens=True`: an
// over-long prompt keeps its first 225 content tokens and still ends in EOS,
// because a prompt that silently loses its terminator is a different prompt.
struct ggml_tensor * llama_cogvideo_encode_prompt(
        struct llama_text_encoder_ctx * te,
        struct ggml_context * gctx,
        const char * prompt,
        int max_text_seq_length) {
    if (!te || !gctx) {
        fprintf(stderr, "%s: null text encoder or context\n", __func__);
        return nullptr;
    }
    if (max_text_seq_length <= 0) { max_text_seq_length = COGVIDEO_TEXT_SEQ_LEN; }
    if (!prompt) { prompt = ""; }

    if (!llama_text_encoder_is_t5(te)) {
        fprintf(stderr,
                "%s: CogVideoX conditions on T5-v1.1-XXL and this encoder is not a T5 "
                "adapter. Refusing rather than encoding with the wrong tower.\n", __func__);
        return nullptr;
    }

    struct llama_model * m = llama_text_encoder_get_t5_model(te);
    const struct llama_vocab * vocab = m ? llama_model_get_vocab(m) : nullptr;
    if (!vocab) {
        fprintf(stderr, "%s: the T5 GGUF carries no vocabulary; cannot tokenize\n", __func__);
        return nullptr;
    }

    // Tokenize into a buffer that GROWS rather than one sized by a guess.
    // `llama_tokenize` returns -required when the buffer is short, and an
    // over-long prompt is exactly the case truncation exists for -- treating
    // that as a failure refuses the input the reference accepts.
    const int32_t prompt_len = (int32_t) strlen(prompt);
    std::vector<int32_t> tok((size_t) max_text_seq_length * 2 + 16);
    int32_t n = llama_tokenize(vocab, prompt, prompt_len,
                                    tok.data(), (int32_t) tok.size(),
                                    /*add_special=*/true, /*parse_special=*/false);
    if (n < 0) {
        tok.resize((size_t) (-n) + 8);
        n = llama_tokenize(vocab, prompt, prompt_len,
                                tok.data(), (int32_t) tok.size(),
                                /*add_special=*/true, /*parse_special=*/false);
    }
    if (n < 0) {
        fprintf(stderr, "%s: tokenization failed for '%.60s'\n", __func__, prompt);
        return nullptr;
    }

    const int32_t EOS = 1, PAD = 0;   // T5 v1.1 </s> and <pad>

    // THE TERMINATOR IS NOT OPTIONAL, AND THE EMPTY STRING IS THE CASE THAT
    // PROVES IT.
    //
    // HuggingFace's `add_special_tokens=True` appends `</s>` unconditionally,
    // so the empty negative prompt -- the CFG unconditional branch, which is
    // `negative_prompt or ""` in the reference -- tokenizes to EXACTLY ONE
    // token, id 1, and 225 pads. This tokenizer returns zero tokens for the
    // empty string, and T5 is bidirectional, so a missing `</s>` at position 0
    // does not perturb one row: it changes every row. MEASURED, encoding ""
    // without this clause: rel_rms 2.72e-01 and cos 0.968 against the
    // reference, versus 6e-02 / 0.998 for a prompt that does end in EOS. The
    // uncond branch is half of CFG, so that error goes straight into the
    // guidance direction at every step.
    if (n == 0 || tok[n - 1] != EOS) {
        if ((size_t) n >= tok.size()) tok.resize((size_t) n + 1);
        tok[n++] = EOS;
    }

    int32_t used = n;
    if (used > max_text_seq_length) {
        // HuggingFace `truncation=True` with specials: the terminator survives.
        used = max_text_seq_length;
        tok[used - 1] = EOS;
        fprintf(stderr,
                "%s: prompt is %d tokens and CogVideoX's window is %d; truncated, terminator "
                "kept at the last position\n", __func__, n, max_text_seq_length);
    }
    tok.resize((size_t) max_text_seq_length);
    for (int32_t i = used; i < max_text_seq_length; i++) { tok[i] = PAD; }

    // n_tokens == max_seq_len: T5 runs over ALL 226, pads included. This is
    // the "no attention mask" clause, expressed as the only thing the encoder
    // API can express it as.
    struct llama_text_encoder_output out =
        llama_text_encoder_encode_t5(te, gctx, tok.data(),
                                          max_text_seq_length, max_text_seq_length);
    if (!out.last_hidden_state) {
        fprintf(stderr, "%s: T5 forward returned no hidden state\n", __func__);
        return nullptr;
    }
    if (out.last_hidden_state->ne[1] != max_text_seq_length) {
        fprintf(stderr,
                "%s: T5 returned %lld rows, expected exactly %d. The DiT's joint position "
                "table is offset by this number; a short tensor is a wrong render, not a "
                "smaller one.\n",
                __func__, (long long) out.last_hidden_state->ne[1], max_text_seq_length);
        return nullptr;
    }
    return out.last_hidden_state;
}

//
// ── COGVIDEOX FORWARD: THE PIECES ──────────────────────────────────────────
//
// Layout convention throughout: a sequence of N tokens of width D is the ggml
// tensor [D, N]. That is byte-for-byte the layout of the reference's contiguous
// torch (B, N, D), which is what makes the golden per-stage dumps in
// the CogVideoX reference dumps comparable
// without a permute on either side.
//

// Cast tensor to F32 if needed
static struct ggml_tensor * cogvideo_cast_f32(struct ggml_context * ctx, struct ggml_tensor * x) {
    if (!x) return nullptr;
    if (x->type == GGML_TYPE_F32) return x;
    return ggml_cast(ctx, x, GGML_TYPE_F32);
}

// y = W x + b. W is [in, out] in ggml order, which is what the converter emits
// for every matrix in the file, so no transpose appears anywhere below.
static struct ggml_tensor * cogvideo_linear(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * weight,
    struct ggml_tensor * bias
) {
    if (!x || !weight) return x;
    x = ggml_mul_mat(ctx, weight, x);
    if (bias) {
        x = ggml_add(ctx, x, cogvideo_cast_f32(ctx, bias));
    }
    return x;
}

// Affine LayerNorm over ne[0]. The eps is a PARAMETER with no default on
// purpose: CogVideoX uses two of them (1e-5 for every block and output norm,
// 1e-6 for the per-head QK norms) and a default here is how they get confused.
static struct ggml_tensor * cogvideo_layer_norm(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * weight,
    struct ggml_tensor * bias,
    float eps
) {
    if (!x) return nullptr;
    x = ggml_norm(ctx, x, eps);
    if (weight) x = ggml_mul(ctx, x, cogvideo_cast_f32(ctx, weight));
    if (bias)   x = ggml_add(ctx, x, cogvideo_cast_f32(ctx, bias));
    return x;
}

// `LayerNorm(x) * (1 + scale) + shift`, written as `n*scale + n + shift` so no
// tensor of ones has to be materialised into the graph. `scale` and `shift` are
// [D, 1] and broadcast over the [D, N] activation.
static struct ggml_tensor * cogvideo_modulate(
    struct ggml_context * ctx,
    struct ggml_tensor * normed,
    struct ggml_tensor * scale,
    struct ggml_tensor * shift
) {
    struct ggml_tensor * out = ggml_add(ctx, ggml_mul(ctx, normed, scale), normed);
    return ggml_add(ctx, out, shift);
}

// One `chunk(k)` slice of a [k*D, 1] modulation vector, as a [D, 1] view.
static struct ggml_tensor * cogvideo_chunk(
    struct ggml_context * ctx,
    struct ggml_tensor * mod,
    int64_t dim,
    int index
) {
    return ggml_view_2d(ctx, mod, dim, 1, mod->nb[1],
                        (size_t) index * (size_t) dim * ggml_element_size(mod));
}

// ── THE TWO THINGS THAT ARE COMPUTED ON THE CPU AND HANDED IN ──────────────
//
// Both are pure functions of the geometry, both are float64 in the reference,
// and both are trivially cheap (one 1920-vector, one 514x1920 table per shape
// change). Building them as graph nodes would mean reproducing numpy's
// float64 `1/10000**omega` in ggml ops for no gain and one more place to be
// subtly wrong.

// diffusers `get_timestep_embedding`. THREE traps live in these six lines:
//
//   * `flip_sin_to_cos` makes the concat order [cos, sin], not [sin, cos];
//   * `downscale_freq_shift` (0 here) divides by `half - shift`, i.e. by half,
//     NOT by `half - 1` as the Transformer paper's version does;
//   * THE ARITHMETIC IS FLOAT32, and that is not a rounding detail. Computing
//     the frequencies in double instead measured max|diff|/rms 9.8e-5 against
//     the reference on this stage -- because the phase is `t * freq` with
//     t = 999, so a 1e-7 relative error in `freq` becomes ~1e-4 radians of
//     phase, and sin/cos carry that straight into the time embedding that
//     conditions all 360 modulation vectors. In float32 the same stage lands at
//     1.2e-7. So the float32 rounding is REPRODUCED, not improved on.
static void cogvideo_timestep_embedding(double t, int dim, bool flip_sin_to_cos,
                                        double freq_shift, float * out) {
    const int half = dim / 2;
    const float denom = (float) ((double) half - freq_shift);
    for (int i = 0; i < half; i++) {
        // `-log(max_period) * arange(half)` is a float64 python scalar times a
        // float32 tensor, so the PRODUCT is rounded to f32, not the constant.
        // Rounding the constant first and then multiplying is a different
        // number and showed up as 6.0e-5 relative peak error on this stage.
        const float exponent = (float) (-std::log(10000.0) * (double) i) / denom;
        const float freq = std::exp(exponent);
        const float a = (float) t * freq;
        const float s = std::sin(a);
        const float c = std::cos(a);
        if (flip_sin_to_cos) { out[i] = c; out[half + i] = s; }
        else                 { out[i] = s; out[half + i] = c; }
    }
}

// diffusers `get_1d_sincos_pos_embed_from_grid`: omega = 1/10000^(2i/D),
// emb = [sin(pos*omega); cos(pos*omega)], float64 throughout.
static void cogvideo_sincos_1d(double pos, int dim, double * out) {
    const int half = dim / 2;
    for (int i = 0; i < half; i++) {
        const double omega = 1.0 / std::pow(10000.0, (double) i / ((double) dim / 2.0));
        const double a = pos * omega;
        out[i]        = std::sin(a);
        out[half + i] = std::cos(a);
    }
}

// diffusers `get_3d_sincos_pos_embed` + `CogVideoXPatchEmbed._get_positional_embeddings`.
// Writes the JOINT table [D, text_len + T*hp*wp] with the first `text_len`
// columns left at zero -- text gets no position embedding at all.
//
// Three orderings have to be right and none of them is the obvious one:
//   * the concat is [temporal(D/4); spatial(3D/4)], temporal FIRST;
//   * the spatial half is [emb(grid_w); emb(grid_h)], w FIRST, because
//     `np.meshgrid(grid_w, grid_h)` puts the w-values in grid[0];
//   * the spatial token order is h-major with w fastest, matching the patch
//     token order, and frames are the slowest axis.
static void cogvideo_3d_pos_embed(int embed_dim, int hp, int wp, int t_post,
                                  double spatial_scale, double temporal_scale,
                                  int text_len, float * out) {
    const int dim_t = embed_dim / 4;
    const int dim_s = embed_dim - dim_t;   // 3/4 of embed_dim
    const int dim_s_half = dim_s / 2;

    std::vector<double> emb_t((size_t) dim_t);
    std::vector<double> emb_w((size_t) dim_s_half);
    std::vector<double> emb_h((size_t) dim_s_half);

    const size_t n_text = (size_t) text_len;
    memset(out, 0, n_text * (size_t) embed_dim * sizeof(float));

    for (int f = 0; f < t_post; f++) {
        cogvideo_sincos_1d((double) f / temporal_scale, dim_t, emb_t.data());
        for (int y = 0; y < hp; y++) {
            for (int x = 0; x < wp; x++) {
                // grid[0] carries the w values, grid[1] the h values.
                cogvideo_sincos_1d((double) x / spatial_scale, dim_s_half, emb_w.data());
                cogvideo_sincos_1d((double) y / spatial_scale, dim_s_half, emb_h.data());

                const size_t token = n_text + (size_t) f * (size_t) hp * (size_t) wp
                                            + (size_t) y * (size_t) wp + (size_t) x;
                float * dst = out + token * (size_t) embed_dim;
                for (int i = 0; i < dim_t;      i++) dst[i] = (float) emb_t[i];
                for (int i = 0; i < dim_s_half; i++) dst[dim_t + i] = (float) emb_w[i];
                for (int i = 0; i < dim_s_half; i++) dst[dim_t + dim_s_half + i] = (float) emb_h[i];
            }
        }
    }
}

// ── PATCH GATHER / SCATTER ─────────────────────────────────────────────────
//
// The patch embed is a Conv2d(in_ch -> D, k=p, s=p), which is exactly a linear
// over the flattened (c, kh, kw) patch vector -- the converter already reshaped
// the weight to [in_ch*p*p, D]. So the only work here is the gather, and the
// element order inside a patch (c slowest, kw fastest) has to match the order
// PyTorch's contiguous conv weight has, or every channel is scrambled.
//
// `src` is the ggml video latent [W, H, C, F], which is byte-identical to the
// reference's contiguous (B, F, C, H, W).
static void cogvideo_gather_patches(const float * src, int64_t W, int64_t H,
                                    int64_t C, int64_t F, int p, float * dst) {
    const int64_t hp = H / p, wp = W / p;
    const int64_t patch_elem = C * p * p;
    int64_t token = 0;
    for (int64_t f = 0; f < F; f++) {
        for (int64_t py = 0; py < hp; py++) {
            for (int64_t px = 0; px < wp; px++, token++) {
                float * d = dst + token * patch_elem;
                int64_t e = 0;
                for (int64_t c = 0; c < C; c++) {
                    for (int kh = 0; kh < p; kh++) {
                        for (int kw = 0; kw < p; kw++, e++) {
                            const int64_t sx = px * p + kw;
                            const int64_t sy = py * p + kh;
                            d[e] = src[sx + sy * W + c * W * H + f * W * H * C];
                        }
                    }
                }
            }
        }
    }
}

// The exact inverse, and it must be: diffusers' unpatchify is
// `reshape(B,F,hp,wp,-1,p,p).permute(0,1,4,2,5,3,6).flatten(5,6).flatten(3,4)`,
// which lands each of the 64 output values at the same (c, kh, kw) it was
// gathered from.
static void cogvideo_scatter_patches(const float * src, int64_t W, int64_t H,
                                     int64_t C, int64_t F, int p, float * dst) {
    const int64_t hp = H / p, wp = W / p;
    const int64_t patch_elem = C * p * p;
    int64_t token = 0;
    for (int64_t f = 0; f < F; f++) {
        for (int64_t py = 0; py < hp; py++) {
            for (int64_t px = 0; px < wp; px++, token++) {
                const float * s = src + token * patch_elem;
                int64_t e = 0;
                for (int64_t c = 0; c < C; c++) {
                    for (int kh = 0; kh < p; kh++) {
                        for (int kw = 0; kw < p; kw++, e++) {
                            const int64_t dx = px * p + kw;
                            const int64_t dy = py * p + kh;
                            dst[dx + dy * W + c * W * H + f * W * H * C] = s[e];
                        }
                    }
                }
            }
        }
    }
}

// ── THE PER-STAGE DUMP HOOK ────────────────────────────────────────────────
//
// `LLAMA_COGVIDEO_DUMP_DIR=<dir>` writes one raw little-endian f32 blob
// per named stage, in ggml memory order, which for every stage below is the
// reference's contiguous layout. `test-cogvideox-dit` sets it and diffs the
// result against the golden dumps stage by stage.
//
// A dumped tensor is marked `ggml_set_output` so the graph allocator does not
// reuse its buffer for a later node -- without that the file would hold
// whatever happened to overwrite the stage, which reads as a plausible wrong
// answer rather than as a missing one.
struct cogvideo_stage_dump {
    std::string dir;
    std::vector<std::pair<std::string, struct ggml_tensor *>> stages;

    bool on() const { return !dir.empty(); }

    void add(const char * name, struct ggml_tensor * t) {
        if (dir.empty() || !t) return;
        ggml_set_output(t);
        stages.emplace_back(name, t);
    }

    void write_host(const char * name, const float * data, size_t n) const {
        if (dir.empty()) return;
        const std::string path = dir + "/" + name + ".bin";
        FILE * f = fopen(path.c_str(), "wb");
        if (!f) return;
        fwrite(data, sizeof(float), n, f);
        fclose(f);
    }

    void flush() const {
        std::vector<float> buf;
        for (const auto & s : stages) {
            const size_t n = (size_t) ggml_nelements(s.second);
            buf.resize(n);
            ggml_backend_tensor_get(s.second, buf.data(), 0, n * sizeof(float));
            write_host(s.first.c_str(), buf.data(), n);
        }
    }
};

// ── WHAT THE DENOISER ITSELF PUTS IN THE CALLER'S STEP ARENA ───────────────
//
// Phase 3 review, finding 1. `video_step_arena_for` counted only this file's
// five step tensors, and the CogVideoX helpers (patchify, unpatchify, adaln,
// attention) allocated into the SAME arena, once per transformer block, per CFG
// pass. Under the old render-long pool that scratch had `steps x 5L` of slack
// to draw from; scoping the arena removed roughly 30x of it and budgeted
// nothing in its place, which made those paths MORE abort-prone than before the
// phase rather than less.
//
// THE COGVIDEOX TERM IS NOW ZERO, and that is a claim about the code rather
// than a relaxation: the rewritten `llama_cogvideo_dit_forward` builds its
// own graph context, allocates it with its own `ggml_gallocr`, computes it, and
// puts exactly one tensor -- the result -- into the caller's arena, which the
// `5L` term already covers. There are no per-block allocations into `gctx` left
// to count. Wan and the plain U-Net were always in that shape.
static size_t video_denoiser_scratch_bytes(const struct llama_video_ctx * ctx,
                                           size_t L, bool cfg) {
    if (!ctx) return 0;
    size_t extra = 0;

    if (ctx->svd_unet) {
        // svd_temporal_conv allocates one [t, c, w*h] tensor -- the whole latent
        // again -- and runs once per resolution level of the U-Net.
        extra += (cfg ? 2u : 1u) * 8 * L;
    }
    return extra;
}

// ── THE FORWARD PASS ───────────────────────────────────────────────────────
//
// Reference: diffusers 0.40 `CogVideoXTransformer3DModel.forward`. What this is
// NOT, because the version it replaced was each of these:
//
//   * not cross-attention. Text and video are ONE sequence, [text; video], and
//     both streams come back out of the attention with their own output gate.
//     The concat happens at three separate sites (patch embed, attention, FF)
//     and text is first at all three.
//   * not `scale`-normalisation. It is `(1 + scale)`.
//   * not a stored modulation. `shift/scale/gate` are COMPUTED from the time
//     embedding by a [6*D, time_embed_dim] projection per norm per block. The
//     block chunks (shift, scale, gate, enc_shift, enc_scale, enc_gate); the
//     output `norm_out` chunks (shift, scale) -- the opposite order, in the
//     same diffusers file, flagged by its own comment.
//   * not GEGLU. `ff.linear_1` is 4x wide, not 8x, and the activation is
//     tanh-approximate GELU.
//   * not RoPE. CogVideoX-2b's only position signal is the absolute 3-D sin-cos
//     table, added once at the patch embed, and it is ZERO over the 226 text
//     rows. (The loader refuses `use_rope`, so this cannot be reached by a 5B.)
//
// AND IT COMPUTES. The version this replaces built nodes into the caller's
// context and returned without ever calling `ggml_backend_graph_compute`, so
// `denoise_step` read `pred->data` on an unevaluated graph. This builds its own
// graph context, allocates it, computes it, and copies the result into the
// caller's arena -- the same shape as the Wan/LTX-2.5 forwards.
struct ggml_tensor * llama_cogvideo_dit_forward(
    struct llama_cogvideo_dit_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * latents,
    struct ggml_tensor * timestep,
    struct ggml_tensor * text_embed
) {
    if (!ctx)        { fprintf(stderr, "%s: context is NULL\n", __func__);    return nullptr; }
    if (!gctx)       { fprintf(stderr, "%s: ggml context is NULL\n", __func__); return nullptr; }
    if (!latents)    { fprintf(stderr, "%s: latents tensor is NULL\n", __func__); return nullptr; }
    if (!timestep)   { fprintf(stderr, "%s: timestep tensor is NULL\n", __func__); return nullptr; }
    if (!text_embed) { fprintf(stderr, "%s: text_embed tensor is NULL\n", __func__); return nullptr; }
    if (!latents->data || !timestep->data || !text_embed->data) {
        fprintf(stderr, "%s: an input tensor has no data\n", __func__);
        return nullptr;
    }

    const int64_t W = latents->ne[0];
    const int64_t H = latents->ne[1];
    const int64_t C = latents->ne[2];
    const int64_t F = latents->ne[3];

    const int   p          = ctx->patch_size;
    const int64_t D        = ctx->hidden_dim;
    const int   n_heads    = ctx->num_heads;
    const int64_t head_dim = ctx->head_dim;
    const float eps        = ctx->norm_eps;

    if (p <= 0 || W % p != 0 || H % p != 0) {
        fprintf(stderr, "%s: latent %lldx%lld is not divisible by patch_size %d\n",
                __func__, (long long) W, (long long) H, p);
        return nullptr;
    }
    if (C != ctx->in_channels) {
        fprintf(stderr, "%s: latent has %lld channels, model expects %d\n",
                __func__, (long long) C, ctx->in_channels);
        return nullptr;
    }
    if (text_embed->ne[0] != ctx->text_embed_dim) {
        fprintf(stderr, "%s: text embedding width %lld, model expects %d\n",
                __func__, (long long) text_embed->ne[0], ctx->text_embed_dim);
        return nullptr;
    }

    const int64_t n_text = text_embed->ne[1];
    // The joint position table places the video block at offset
    // `max_text_seq_length`. A shorter prompt tensor would shift every video
    // token onto the wrong position row, so it is refused rather than padded
    // here -- padding is the caller's job and it has to be the T5 pad token,
    // not zeros.
    if (n_text != ctx->max_text_seq_length) {
        fprintf(stderr,
                "%s: text embedding has %lld tokens, model's max_text_seq_length is %d. "
                "CogVideoX pads the prompt to exactly that length and attends over the "
                "pad tokens; a short tensor would offset the whole position table.\n",
                __func__, (long long) n_text, ctx->max_text_seq_length);
        return nullptr;
    }

    const int64_t hp = H / p, wp = W / p;
    const int64_t n_vid = F * hp * wp;
    const int64_t n_seq = n_text + n_vid;
    const int64_t patch_elem = C * p * p;

    cogvideo_stage_dump dump;
    if (const char * d = getenv("LLAMA_COGVIDEO_DUMP_DIR")) dump.dir = d;

    // ---- host-side inputs ---------------------------------------------------
    const size_t input_bytes =
        (size_t) patch_elem * n_vid * sizeof(float) +
        (size_t) ctx->text_embed_dim * n_text * sizeof(float) +
        (size_t) D * sizeof(float) +
        (size_t) D * n_seq * sizeof(float) +
        8 * ggml_tensor_overhead() + 1024 * 1024;

    // The four graph inputs are built ON THE HOST and then STAGED. Round 4 wrote
    // them straight into a malloc'd ggml context and handed those pointers to
    // the graph, which is correct for exactly one backend -- the CPU one it was
    // hardcoded to. `ggml_backend_alloc_ctx_tensors` + `ggml_backend_tensor_set`
    // is the same code path on the CPU (a memcpy into the buffer) and the only
    // one that works on a device, so there is no second path to keep in step.
    struct ggml_init_params in_params = { input_bytes, nullptr, /*no_alloc=*/true };
    struct ggml_context * ictx = ggml_init(in_params);
    if (!ictx) {
        fprintf(stderr, "%s: failed to allocate the %.1f MiB input context\n",
                __func__, input_bytes / 1048576.0);
        return nullptr;
    }

    struct ggml_tensor * t_patches = ggml_new_tensor_2d(ictx, GGML_TYPE_F32, patch_elem, n_vid);
    struct ggml_tensor * t_text    = ggml_new_tensor_2d(ictx, GGML_TYPE_F32, ctx->text_embed_dim, n_text);
    struct ggml_tensor * t_tproj   = ggml_new_tensor_2d(ictx, GGML_TYPE_F32, D, 1);
    struct ggml_tensor * t_pos     = ggml_new_tensor_2d(ictx, GGML_TYPE_F32, D, n_seq);
    if (!t_patches || !t_text || !t_tproj || !t_pos) {
        fprintf(stderr, "%s: failed to create input tensors\n", __func__);
        ggml_free(ictx);
        return nullptr;
    }

    ggml_backend_buffer_t ibuf = ggml_backend_alloc_ctx_tensors(ictx, ctx->backend);
    if (!ibuf) {
        fprintf(stderr, "%s: failed to allocate the %.1f MiB input buffer on %s\n",
                __func__, input_bytes / 1048576.0, ctx->backend_name.c_str());
        ggml_free(ictx);
        return nullptr;
    }

    std::vector<float> h_patches((size_t) patch_elem * n_vid);
    std::vector<float> h_tproj((size_t) D);
    std::vector<float> h_pos((size_t) D * n_seq);

    cogvideo_gather_patches((const float *) latents->data, W, H, C, F, p, h_patches.data());
    ggml_backend_tensor_set(t_patches, h_patches.data(), 0, h_patches.size() * sizeof(float));
    ggml_backend_tensor_set(t_text, text_embed->data, 0,
                            (size_t) ctx->text_embed_dim * n_text * sizeof(float));

    const double t_value = (double) ((const float *) timestep->data)[0];
    cogvideo_timestep_embedding(t_value, (int) D, ctx->flip_sin_to_cos,
                                (double) ctx->freq_shift, h_tproj.data());
    ggml_backend_tensor_set(t_tproj, h_tproj.data(), 0, h_tproj.size() * sizeof(float));

    // `pre_frames` is the pixel-space frame count this latent came from, and the
    // temporal grid is the count AFTER compression -- for a 3-frame latent that
    // is (3-1)*4+1 = 9 pixel frames and back to (9-1)/4+1 = 3 grid steps. The
    // round trip is not an identity for every F, which is exactly why diffusers
    // spells both halves out instead of using F directly.
    const int r = ctx->temporal_compression_ratio > 0 ? ctx->temporal_compression_ratio : 4;
    const int pre_frames = (int) ((F - 1) * r + 1);
    const int t_post     = (pre_frames - 1) / r + 1;
    cogvideo_3d_pos_embed((int) D, (int) hp, (int) wp, t_post,
                          ctx->spatial_interpolation_scale,
                          ctx->temporal_interpolation_scale,
                          (int) n_text, h_pos.data());
    ggml_backend_tensor_set(t_pos, h_pos.data(), 0, h_pos.size() * sizeof(float));

    if (dump.on()) {
        dump.write_host("in_hidden", (const float *) latents->data, (size_t) W * H * C * F);
        dump.write_host("in_text", (const float *) text_embed->data,
                        (size_t) ctx->text_embed_dim * n_text);
        dump.write_host("time_proj", h_tproj.data(), (size_t) D);
        dump.write_host("pos_embed", h_pos.data(), (size_t) D * n_seq);
    }

    // ---- graph --------------------------------------------------------------
    const size_t graph_size = 32768;
    const size_t gmem = ggml_tensor_overhead() * graph_size
                      + ggml_graph_overhead_custom(graph_size, false);
    struct ggml_init_params g_params = { gmem, nullptr, true };
    struct ggml_context * g = ggml_init(g_params);
    if (!g) {
        fprintf(stderr, "%s: failed to allocate the graph context\n", __func__);
        ggml_backend_buffer_free(ibuf);
        ggml_free(ictx);
        return nullptr;
    }
    struct ggml_cgraph * gf = ggml_new_graph_custom(g, graph_size, false);

    // A dumped stage is copied through `ggml_cont` first: several of them are
    // views (the modulation chunks, the stream splits) and marking a view as a
    // graph output does not stop the allocator reusing the memory underneath it.
    auto DUMP = [&](const char * name, struct ggml_tensor * t) {
        if (!dump.on() || !t) return;
        struct ggml_tensor * c = ggml_cont(g, t);
        ggml_set_name(c, name);
        dump.add(name, c);
        ggml_build_forward_expand(gf, c);
    };

    // 1. time embedding MLP: linear_1 -> SiLU -> linear_2.
    struct ggml_tensor * emb = cogvideo_linear(g, t_tproj,
            ctx->time_embed_linear_1_weight, ctx->time_embed_linear_1_bias);
    emb = ggml_silu(g, emb);
    emb = cogvideo_linear(g, emb,
            ctx->time_embed_linear_2_weight, ctx->time_embed_linear_2_bias);
    DUMP("time_emb", emb);

    // Every modulation projection consumes SiLU(emb), so it is computed once.
    struct ggml_tensor * emb_act = ggml_silu(g, emb);

    // 2. patch embed. Text is projected 4096 -> 1920; video is the flattened
    //    patch vector projected 64 -> 1920. Then [text; video] and + position.
    struct ggml_tensor * text_p = cogvideo_linear(g, t_text,
            ctx->patch_embed_text_proj_weight, ctx->patch_embed_text_proj_bias);
    DUMP("text_proj", text_p);

    struct ggml_tensor * vid_p = cogvideo_linear(g, t_patches,
            ctx->patch_embed_proj_weight, ctx->patch_embed_proj_bias);

    struct ggml_tensor * joint = ggml_concat(g, text_p, vid_p, 1);
    joint = ggml_add(g, joint, t_pos);
    DUMP("patch_embed_out", joint);

    struct ggml_tensor * enc = ggml_cont(g, ggml_view_2d(g, joint, D, n_text, joint->nb[1], 0));
    struct ggml_tensor * hid = ggml_cont(g, ggml_view_2d(g, joint, D, n_vid, joint->nb[1],
                                                         (size_t) n_text * joint->nb[1]));

    const float attn_scale = 1.0f / sqrtf((float) head_dim);

    for (int b = 0; b < ctx->n_blocks; b++) {
        const auto & blk = ctx->blocks[b];
        const bool dump_b0 = (b == 0);

        // ---- CogVideoXLayerNormZero #1 -------------------------------------
        // One [6*D, time_embed_dim] projection, chunked
        // (shift, scale, gate, enc_shift, enc_scale, enc_gate). ONE LayerNorm's
        // weights, applied to both streams with different modulations.
        struct ggml_tensor * mod1 = cogvideo_linear(g, emb_act,
                blk.norm1_linear_weight, blk.norm1_linear_bias);
        struct ggml_tensor * shift1     = cogvideo_chunk(g, mod1, D, 0);
        struct ggml_tensor * scale1     = cogvideo_chunk(g, mod1, D, 1);
        struct ggml_tensor * gate1      = cogvideo_chunk(g, mod1, D, 2);
        struct ggml_tensor * enc_shift1 = cogvideo_chunk(g, mod1, D, 3);
        struct ggml_tensor * enc_scale1 = cogvideo_chunk(g, mod1, D, 4);
        struct ggml_tensor * enc_gate1  = cogvideo_chunk(g, mod1, D, 5);

        struct ggml_tensor * nh = cogvideo_modulate(g,
                cogvideo_layer_norm(g, hid, blk.norm1_norm_weight, blk.norm1_norm_bias, eps),
                scale1, shift1);
        struct ggml_tensor * ne = cogvideo_modulate(g,
                cogvideo_layer_norm(g, enc, blk.norm1_norm_weight, blk.norm1_norm_bias, eps),
                enc_scale1, enc_shift1);

        if (dump_b0) {
            DUMP("b0_norm1_hidden", nh);
            DUMP("b0_norm1_text", ne);
            DUMP("b0_gate_msa", gate1);
            DUMP("b0_enc_gate_msa", enc_gate1);
        }

        // ---- joint attention over [text; video] ----------------------------
        struct ggml_tensor * jx = ggml_concat(g, ne, nh, 1);

        struct ggml_tensor * q = cogvideo_linear(g, jx, blk.attn_q_proj_weight, blk.attn_q_proj_bias);
        struct ggml_tensor * k = cogvideo_linear(g, jx, blk.attn_k_proj_weight, blk.attn_k_proj_bias);
        struct ggml_tensor * v = cogvideo_linear(g, jx, blk.attn_v_proj_weight, blk.attn_v_proj_bias);

        q = ggml_reshape_3d(g, q, head_dim, n_heads, n_seq);
        k = ggml_reshape_3d(g, k, head_dim, n_heads, n_seq);
        v = ggml_reshape_3d(g, v, head_dim, n_heads, n_seq);

        // Per-head LayerNorm over head_dim, eps 1e-6 -- NOT the block's 1e-5.
        q = cogvideo_layer_norm(g, q, blk.attn_norm_q_weight, blk.attn_norm_q_bias,
                                COGVIDEO_QK_NORM_EPS);
        k = cogvideo_layer_norm(g, k, blk.attn_norm_k_weight, blk.attn_norm_k_bias,
                                COGVIDEO_QK_NORM_EPS);

        q = ggml_permute(g, q, 0, 2, 1, 3);   // [head_dim, n_seq, heads]
        k = ggml_permute(g, k, 0, 2, 1, 3);
        v = ggml_permute(g, v, 0, 2, 1, 3);

        // ---- THE 35 GiB ---------------------------------------------------
        //
        // Both branches compute softmax(QK^T/sqrt(d))V over the JOINT sequence
        // with no mask -- CogVideoX passes none, and the 226 pad rows are
        // attended over on purpose. The difference is only whether the
        // [n_seq, n_seq, heads] score tensor is ever written down. At the
        // default 720x480x49 geometry it is 35.3 GiB and nothing in the fleet
        // holds it; at the 514-token golden geometry it is 32 MiB, which is
        // why the parity work never met this.
        struct ggml_tensor * ao;
        if (ctx->use_flash_attn) {
            // `ggml_flash_attn_ext` returns permute(0,2,1,3) of the attention
            // result -- [head_dim, heads, n_seq] -- which is EXACTLY the layout
            // the fallback reaches by its explicit permute below. No reshape
            // gymnastics, and no chance of the two branches disagreeing on
            // memory order: the reshape_2d after this point is shared.
            ao = ggml_flash_attn_ext(g, q, k, v, nullptr, attn_scale, 0.0f, 0.0f);
            ggml_prec_set_acc(ao, GGML_PREC_F32);
        } else {
            q = ggml_cont(g, q);
            k = ggml_cont(g, k);
            v = ggml_cont(g, v);

            struct ggml_tensor * kq = ggml_mul_mat(g, k, q);    // [n_seq_k, n_seq_q, heads]
            kq = ggml_soft_max_ext(g, kq, nullptr, attn_scale, 0.0f);

            struct ggml_tensor * vt = ggml_cont(g, ggml_transpose(g, v));  // [n_seq, head_dim, heads]
            ao = ggml_mul_mat(g, vt, kq);                                  // [head_dim, n_seq, heads]
            ao = ggml_permute(g, ao, 0, 2, 1, 3);                          // [head_dim, heads, n_seq]
        }
        ao = ggml_cont(g, ao);
        ao = ggml_reshape_2d(g, ao, D, n_seq);
        ao = cogvideo_linear(g, ao, blk.attn_out_proj_weight, blk.attn_out_proj_bias);

        // The split is [text_len, rest] and the processor returns
        // (hidden, encoder) -- the reverse of the order it splits in.
        struct ggml_tensor * attn_e = ggml_cont(g, ggml_view_2d(g, ao, D, n_text, ao->nb[1], 0));
        struct ggml_tensor * attn_h = ggml_cont(g, ggml_view_2d(g, ao, D, n_vid, ao->nb[1],
                                                                (size_t) n_text * ao->nb[1]));
        if (dump_b0) {
            DUMP("b0_attn_hidden", attn_h);
            DUMP("b0_attn_text", attn_e);
        }

        hid = ggml_add(g, hid, ggml_mul(g, attn_h, gate1));
        enc = ggml_add(g, enc, ggml_mul(g, attn_e, enc_gate1));

        // ---- CogVideoXLayerNormZero #2 + feed-forward -----------------------
        struct ggml_tensor * mod2 = cogvideo_linear(g, emb_act,
                blk.norm2_linear_weight, blk.norm2_linear_bias);
        struct ggml_tensor * shift2     = cogvideo_chunk(g, mod2, D, 0);
        struct ggml_tensor * scale2     = cogvideo_chunk(g, mod2, D, 1);
        struct ggml_tensor * gate2      = cogvideo_chunk(g, mod2, D, 2);
        struct ggml_tensor * enc_shift2 = cogvideo_chunk(g, mod2, D, 3);
        struct ggml_tensor * enc_scale2 = cogvideo_chunk(g, mod2, D, 4);
        struct ggml_tensor * enc_gate2  = cogvideo_chunk(g, mod2, D, 5);

        struct ggml_tensor * nh2 = cogvideo_modulate(g,
                cogvideo_layer_norm(g, hid, blk.norm2_norm_weight, blk.norm2_norm_bias, eps),
                scale2, shift2);
        struct ggml_tensor * ne2 = cogvideo_modulate(g,
                cogvideo_layer_norm(g, enc, blk.norm2_norm_weight, blk.norm2_norm_bias, eps),
                enc_scale2, enc_shift2);

        // Text first again -- the third concat site, and the FF runs over the
        // joint sequence rather than over each stream separately.
        struct ggml_tensor * jf = ggml_concat(g, ne2, nh2, 1);
        jf = cogvideo_linear(g, jf, blk.ff_linear_1_weight, blk.ff_linear_1_bias);
        jf = ggml_gelu(g, jf);   // tanh approximation, matching "gelu-approximate"
        jf = cogvideo_linear(g, jf, blk.ff_linear_2_weight, blk.ff_linear_2_bias);

        struct ggml_tensor * ff_e = ggml_cont(g, ggml_view_2d(g, jf, D, n_text, jf->nb[1], 0));
        struct ggml_tensor * ff_h = ggml_cont(g, ggml_view_2d(g, jf, D, n_vid, jf->nb[1],
                                                              (size_t) n_text * jf->nb[1]));

        hid = ggml_add(g, hid, ggml_mul(g, ff_h, gate2));
        enc = ggml_add(g, enc, ggml_mul(g, ff_e, enc_gate2));

        if (b == 0 || b == 1 || b == 14 || b == ctx->n_blocks - 1) {
            char nm[32];
            snprintf(nm, sizeof(nm), "b%d_out_hidden", b);
            DUMP(nm, hid);
            snprintf(nm, sizeof(nm), "b%d_out_text", b);
            DUMP(nm, enc);
        }
    }

    // 3. output head. `norm_final` is video-only on 2b (LayerNorm is per-token,
    //    so concatenating and re-slicing would be identical -- 0.40 does the
    //    latter only on the RoPE models).
    struct ggml_tensor * out = cogvideo_layer_norm(g, hid,
            ctx->final_norm_weight, ctx->final_norm_bias, eps);
    DUMP("norm_final", out);

    // AdaLayerNorm(chunk_dim=1): (shift, scale), the opposite order to the
    // block modulation above.
    struct ggml_tensor * mod_o = cogvideo_linear(g, emb_act,
            ctx->norm_out_linear_weight, ctx->norm_out_linear_bias);
    struct ggml_tensor * shift_o = cogvideo_chunk(g, mod_o, D, 0);
    struct ggml_tensor * scale_o = cogvideo_chunk(g, mod_o, D, 1);
    out = cogvideo_modulate(g,
            cogvideo_layer_norm(g, out, ctx->norm_out_norm_weight, ctx->norm_out_norm_bias, eps),
            scale_o, shift_o);
    DUMP("norm_out", out);

    out = cogvideo_linear(g, out, ctx->unpatch_weight, ctx->unpatch_bias);
    ggml_set_name(out, "proj_out");
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);
    if (dump.on()) dump.stages.emplace_back("proj_out", out);

    // ---- allocate and COMPUTE ----------------------------------------------
    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));
    if (!galloc || !ggml_gallocr_alloc_graph(galloc, gf)) {
        fprintf(stderr, "%s: failed to allocate the %d-node graph\n",
                __func__, ggml_graph_n_nodes(gf));
        if (galloc) ggml_gallocr_free(galloc);
        ggml_free(g);
        ggml_backend_buffer_free(ibuf);
        ggml_free(ictx);
        return nullptr;
    }

    const enum ggml_status st = ggml_backend_graph_compute(ctx->backend, gf);
    if (st != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "%s: graph compute failed (status %d)\n", __func__, (int) st);
        ggml_gallocr_free(galloc);
        ggml_free(g);
        ggml_backend_buffer_free(ibuf);
        ggml_free(ictx);
        return nullptr;
    }

    if (dump.on()) dump.flush();

    // ---- unpatchify into the caller's arena ---------------------------------
    const int64_t out_c = ctx->out_channels;
    struct ggml_tensor * result = vd_new_tensor_4d(gctx, __func__, GGML_TYPE_F32, W, H, out_c, F);
    if (!result) {
        ggml_gallocr_free(galloc);
        ggml_free(g);
        ggml_backend_buffer_free(ibuf);
        ggml_free(ictx);
        return nullptr;
    }

    std::vector<float> proj((size_t) ggml_nelements(out));
    ggml_backend_tensor_get(out, proj.data(), 0, proj.size() * sizeof(float));
    cogvideo_scatter_patches(proj.data(), W, H, out_c, F, p, (float *) result->data);

    if (dump.on()) {
        dump.write_host("output", (const float *) result->data, (size_t) W * H * out_c * F);
    }

    ggml_gallocr_free(galloc);
    ggml_free(g);
    ggml_backend_buffer_free(ibuf);
    ggml_free(ictx);
    return result;
}

// ---- per-stage wall clock ---------------------------------------------------
//
// The LTX-2.5 pipeline had NO timing of its own. Every performance claim about
// it was therefore a whole-render wall time with the split between the encoder,
// the connectors, the 8 (or 8*n_segments) DiT steps, the video VAE decode and
// the audio chain inferred from where the log lines happened to land. That is
// how "the VAE decode is the render's wall-clock long pole" got written down
// without a measurement behind it -- it is, in fact, not (see vulkan-perf.md).
//
// This records the stages by name and prints one table at the end of a render.
// It costs a `steady_clock::now()` per stage boundary, which against a stage
// floor of tens of milliseconds is unmeasurable, so it is ALWAYS ON rather than
// behind a flag: a profile you have to remember to enable is a profile nobody
// has when the slow render actually happens.
struct ltx2_stage_clock {
    using clk = std::chrono::steady_clock;

    // Insertion-ordered, because the table reads as the pipeline runs. A stage
    // entered more than once (the DiT step, the VAE tile) accumulates into one
    // row and counts its visits -- `n` is what makes a per-step number
    // available without a second instrument.
    std::vector<std::pair<std::string, std::pair<double, int>>> rows;
    clk::time_point t_begin = clk::now();
    clk::time_point t_mark  = clk::now();

    // Close the span that began at the last mark and attribute it to `name`.
    // Taking the boundary from the PREVIOUS mark rather than a caller-held start
    // is what makes the rows sum to the total: no interval can be dropped by
    // forgetting to open it, only misattributed by naming it late.
    void lap(const char * name) {
        const clk::time_point now = clk::now();
        const double ms = std::chrono::duration<double, std::milli>(now - t_mark).count();
        t_mark = now;
        for (auto & r : rows) {
            if (r.first == name) { r.second.first += ms; r.second.second++; return; }
        }
        rows.emplace_back(std::string(name), std::make_pair(ms, 1));
    }

    // Discard the span since the last mark. Used at the top of the render so
    // argument validation does not land in the first real stage's row.
    void skip() { t_mark = clk::now(); }

    void report(const char * what) const {
        const double total = std::chrono::duration<double, std::milli>(clk::now() - t_begin).count();
        fprintf(stderr, "%s: ---- stage profile ----\n", what);
        double named = 0.0;
        for (const auto & r : rows) { named += r.second.first; }
        for (const auto & r : rows) {
            const double ms = r.second.first;
            const int    n  = r.second.second;
            // The per-visit figure is built into a named local, not a temporary
            // inside the fprintf argument list: `(std::string(...)).c_str()`
            // there dangles the moment the argument is evaluated.
            std::string each;
            if (n > 1) { each = std::to_string((long long) (ms / n)) + " ms each"; }
            fprintf(stderr, "%s:   %-28s %9.2f s  %5.1f%%  n=%-5d %s\n",
                    what, r.first.c_str(), ms / 1000.0,
                    total > 0 ? 100.0 * ms / total : 0.0, n, each.c_str());
        }
        // The unaccounted row is printed rather than folded into the last stage.
        // A profile whose rows are made to sum to the total by construction
        // cannot tell you that you failed to instrument something, which is the
        // one thing a first profile is for.
        fprintf(stderr, "%s:   %-28s %9.2f s  %5.1f%%\n", what, "(unattributed)",
                (total - named) / 1000.0, total > 0 ? 100.0 * (total - named) / total : 0.0);
        fprintf(stderr, "%s:   %-28s %9.2f s\n", what, "TOTAL", total / 1000.0);
    }
};


//
// Text-to-Video generation
//

// ---------------------------------------------------------------------------
// LTX-2.5 text-to-(video + audio). Task 9 step 1's second half: this is the
// first time the transformer, the Gemma-4 conditioner, the connectors, the
// video VAE and the audio chain run as one thing.
//
// THE TWO GEOMETRIES ARE DERIVED, NOT GUESSED, and both derivations are checked
// against the components that consume them:
//
//   video latent [in_channels, W/32, H/32, F] where the conv VAE's own
//     `spatial_compression` (32) and `temporal_compression` (8) are read from
//     its config, and F satisfies out_frames = 8*(F-1)+1. A request whose frame
//     count is not of that form is REFUSED rather than silently rounded -- the
//     VAE would happily decode the rounded latent and the clip would just be
//     the wrong length.
//
//   audio latent [audio_out_channels, T] where T is fixed by the requirement
//     that the two streams be the same DURATION. The audio VAE does NOT emit
//     `temporal_compression` (Ac = 4) mel frames per latent step: its
//     upsampling is causal and drops the first time row at each level, so T
//     latents emit Ac*T - (Ac-1) mel frames, which the vocoder turns into
//     `hop_length` (160) samples each at `sample_rate` (16000). T is therefore
//     the INVERSE of that emission -- round((out_frames/fps * rate/hop + Ac-1)
//     / Ac) -- and NOT the reference's `round(duration_s *
//     audio_latents_per_second)`, which ignores the dropped rows and
//     under-sizes every clip by 0.030 s. See ltx2_audio_latent_frames_for for
//     the measurement and for what that shortfall used to cost. The latents are
//     still placed on the rope clock by the same audio config constants; every
//     number here comes from that config and none is written here. The result
//     is checked against the decoded audio's real duration at the end, because
//     a T that is off by a factor is exactly the kind of thing that produces a
//     perfectly valid WAV of the wrong length.
// ---------------------------------------------------------------------------
// `image_rgb`, when non-null, is a `image_w x image_h` RGB8 conditioning image:
// this is the img2vid path, and it is SEGMENT 0 OF THE EXISTING LONG-RENDER
// MECHANISM with the pinned latent supplied by the caller instead of by the
// previous segment. Segments 2..N are unchanged, which is the whole argument for
// building it this way -- see the img2vid design spec §4.1.
static struct llama_video * ltx2_txt2vid(
    struct llama_video_ctx * ctx,
    const char * prompt,
    const char * negative_prompt,   // may be null/empty; only read when cfg_scale > 1
    float cfg_scale,                // <= 1 disables guidance (the distilled default)
    int num_frames,
    int steps,
    int64_t seed,
    const unsigned char * image_rgb,
    int image_w,
    int image_h
) {
    // A cancel that arrived between renders must not kill this one.
    ctx->cancel_requested->store(false);

    struct ltx2_stage_clock prof;
    struct ltx2_ctx * m = ctx->ltx2;
    const struct ltx2_config * c = ltx2_config_of(m);
    const struct ltx2_scheduler_config * sc = ltx2_scheduler_config_of(m);
    struct ltx2_vae * vvae = ltx2_video_vae_of(m);
    struct ltx2_audio_vae * avae = ltx2_audio_vae_of(m);
    if (!c || !sc || !vvae || !avae) {
        fprintf(stderr, "%s: LTX-2.5 context is incomplete\n", __func__);
        return nullptr;
    }
    const struct ltx2_vae_config * vc = ltx2_vae_config_of(vvae);
    const struct ltx2_audio_config * ac = ltx2_audio_config_of(avae);
    if (!vc || !ac || vc->spatial_compression <= 0 || vc->temporal_compression <= 1 ||
        ac->hop_length <= 0 || ac->sample_rate <= 0) {
        fprintf(stderr, "%s: LTX-2.5 VAE configs are unusable\n", __func__);
        return nullptr;
    }

    const int fps = ctx->params.fps > 0 ? ctx->params.fps : DEFAULT_FPS_LTX_VIDEO;
    // THE PER-REQUEST OVERRIDE WINS when it is staged (set by the server
    // handler for a request that named `size`); otherwise the load-time
    // geometry, as before. Validated at staging time (set_frame_size_override),
    // so a bad value cannot reach here -- but this still runs the VAE check
    // below, because the override was staged by a caller that could not see
    // this VAE's compression ratio at admission.
    const int width  = ctx->frame_override_w > 0 ? ctx->frame_override_w : ctx->params.width;
    const int height = ctx->frame_override_h > 0 ? ctx->frame_override_h : ctx->params.height;
    if (ctx->frame_override_w > 0) {
        fprintf(stderr, "%s: using per-request frame size override %dx%d\n", __func__, width, height);
    }
    const int S = vc->spatial_compression;
    const int Tc = vc->temporal_compression;

    if (width % S != 0 || height % S != 0) {
        fprintf(stderr, "%s: LTX-2.5 needs a frame size that is a multiple of the VAE's spatial "
                        "compression (%d); %dx%d is not\n", __func__, S, width, height);
        return nullptr;
    }
    // ── continuation of the previous render (see carry_* on the context) ──
    const bool continued = ctx->continue_staged;
    ctx->continue_staged = false;   // consumed by this render whatever happens
    const int LW = width / S;
    const int LH = height / S;
    if (continued) {
        if (ctx->carry_v.empty() || ctx->carry_ov <= 0) {
            fprintf(stderr, "%s: `continue` was requested but no previous LTX-2.5 render left a "
                            "latent tail to continue from\n", __func__);
            return nullptr;
        }
        if (ctx->carry_lw != LW || ctx->carry_lh != LH || ctx->carry_c != c->in_channels ||
            ctx->carry_w != width || ctx->carry_h != height || ctx->carry_fps != fps) {
            fprintf(stderr, "%s: `continue` needs the same size and fps as the render it continues "
                            "(%dx%d @ %d fps); this request is %dx%d @ %d fps\n", __func__,
                    ctx->carry_w, ctx->carry_h, ctx->carry_fps, width, height, fps);
            return nullptr;
        }
        if (image_rgb || !ctx->kf_rgb.empty()) {
            fprintf(stderr, "%s: `continue` cannot be combined with an image or keyframes: frame 0 "
                            "is the previous render's tail\n", __func__);
            return nullptr;
        }
        if (num_frames < Tc || num_frames % Tc != 0) {
            fprintf(stderr, "%s: a continued clip adds whole latent frames of %d pixel frames each "
                            "after the carried tail, so `frames` must be a positive multiple of %d; "
                            "%d is not. Try %d.\n", __func__, Tc, Tc, num_frames,
                    ((num_frames + Tc - 1) / Tc) * Tc);
            return nullptr;
        }
    } else if (num_frames < 1 || (num_frames - 1) % Tc != 0) {
        fprintf(stderr,
                "%s: LTX-2.5 decodes %d*(F-1)+1 frames from F latent frames, so the frame count "
                "must be 1 + a multiple of %d; %d is not. Rounding it would produce a clip of a "
                "different length than was asked for, with nothing to signal it. Try %d.\n",
                __func__, Tc, Tc, num_frames,
                1 + ((num_frames - 1 + Tc - 1) / Tc) * Tc);
        return nullptr;
    }
    // The segment overlap is decided HERE, before the latent count, because a
    // continued render's latent count includes the carried head (OV frames).
    const int  LF_seg_want = (LTX2_LONG_SEGMENT_FRAMES - 1) / Tc + 1;
    int OV_req = 0;
    if (const char * e = getenv("LLAMA_LTX2_SEG_OVERLAP")) { OV_req = atoi(e); }
    char ov_why[256];
    const int OV = ltx2_long_segment_overlap(OV_req, LF_seg_want, Tc, ov_why, sizeof(ov_why));
    if (OV_req > 0 && ov_why[0]) {
        fprintf(stderr, "%s: ignoring LLAMA_LTX2_SEG_OVERLAP=%d -- %s. Using %d.\n",
                __func__, OV_req, ov_why, OV);
    } else if (OV_req > 0) {
        fprintf(stderr, "%s: LLAMA_LTX2_SEG_OVERLAP=%d latent frames "
                        "(%d output frames, %.2f s) instead of the default %d\n",
                __func__, OV, (OV - 1) * Tc + 1, (double) ((OV - 1) * Tc + 1) / fps,
                LTX2_LONG_SEGMENT_OVERLAP_FRAMES / Tc);
    }
    if (continued && ctx->carry_ov != OV) {
        fprintf(stderr, "%s: the carried tail is %d latent frames but this render's overlap is %d; "
                        "LLAMA_LTX2_SEG_OVERLAP changed between the two requests\n",
                __func__, ctx->carry_ov, OV);
        return nullptr;
    }
    // A continued clip: OV carried latents in front of num_frames/Tc new ones;
    // `px_total` is what the VAE decodes, `trim_px` the carried span it
    // returns first, `num_frames` what the caller receives.
    const int LF       = continued ? OV + num_frames / Tc : (num_frames - 1) / Tc + 1;
    const int px_total = 1 + (LF - 1) * Tc;
    const int trim_px  = continued ? 1 + (OV - 1) * Tc : 0;

    // One audio latent step is temporal_compression * hop_length / sample_rate
    // seconds; match the video. The divisor is NOT a local choice: it is the
    // same `audio_scale_factor` the audio RoPE uses to place these latents on
    // its 20-second clock, so sizing the latent with one value and rope-ing it
    // with another would spread T latents over the wrong span of rope-time.
    const double sec = (double) px_total / (double) fps;
    const int    Ac  = ltx2_audio_temporal_compression(avae);
    const double step_sec = (double) ac->hop_length * (double) Ac / (double) ac->sample_rate;
    const int LA = (int) ltx2_audio_latent_frames_for(avae, sec);
    if (LA < 1) {
        fprintf(stderr, "%s: %d frames at %d fps is %.4f s, which is less than one audio latent "
                        "step (%.4f s)\n", __func__, num_frames, fps, sec, step_sec);
        return nullptr;
    }

    if (continued) {
        fprintf(stderr, "%s: CONTINUING the previous render: %d carried latent frames (%d pixel "
                        "frames, trimmed from the output) in front of %d new frames\n",
                __func__, OV, trim_px, num_frames);
    }
    fprintf(stderr,
            "%s: LTX-2.5: %dx%d x %d frames @ %d fps (%.3f s), %d steps, sampler=%s\n"
            "%s: latents: video [%d, %d, %d, %d], audio [%d, %d]\n",
            __func__, width, height, px_total, fps, sec, steps,
            sc->sampler == LTX2_SIGMA_LINEAR_QUADRATIC ? "LinearQuadratic" : "Uniform",
            __func__, c->in_channels, LW, LH, LF, c->audio_out_channels, LA);

    // ---- the segment plan --------------------------------------------------
    //
    // See LTX2_LONG_SEGMENT_FRAMES. Anything that fits in one segment takes the
    // single-segment path with NO conditioning, which is the code this project
    // verified at 25 and 121 frames; `segmented` is false there and every
    // conditioning branch below is skipped.
    // (LF_seg_want and OV were decided above, before the latent count.)
    const bool segmented   = LF > LF_seg_want;
    const int  LF_seg      = segmented ? LF_seg_want : LF;
    const int  adv         = LF_seg - OV;

    if (num_frames > LTX2_MAX_RENDER_FRAMES) {
        fprintf(stderr,
                "%s: %d frames is %.1f s at %d fps, past the %d-frame (%.0f s) ceiling this build "
                "will attempt in one request. At the measured ~16 min per %d-frame segment that "
                "would occupy this host for about %.1f hours. Ask for it in pieces, or raise "
                "LTX2_MAX_RENDER_FRAMES deliberately.\n",
                __func__, num_frames, (double) num_frames / fps, fps, LTX2_MAX_RENDER_FRAMES,
                (double) LTX2_MAX_RENDER_FRAMES / fps, LTX2_LONG_SEGMENT_FRAMES,
                (double) num_frames / LTX2_LONG_SEGMENT_FRAMES * 16.0 / 60.0);
        return nullptr;
    }

    // The audio grid. A segment advances `adv` video latent frames, which is
    // adv*Tc/fps seconds; the audio latent step is hop_length*Ac/sample_rate
    // seconds. The advance must be a WHOLE number of audio steps or the two
    // tracks cannot be concatenated at the same instants, and a fractional
    // advance would accumulate into a drift that only shows up minutes in.
    const long long a_num = (long long) adv * Tc * ac->sample_rate;
    const long long a_den = (long long) ac->hop_length * Ac * fps;
    int LA_seg = LA, adv_a = 0, OVa = 0, n_segments = 1;
    if (!segmented && continued && a_den > 0 && a_num % a_den == 0) {
        // The carried segment pins audio too; the same arithmetic the
        // segmented plan uses, for a clip that fits in one segment.
        const double seg_sec_c = (double) (Tc * (LF_seg_want - 1) + 1) / (double) fps;
        OVa = (int) ltx2_audio_latent_frames_for(avae, seg_sec_c) - (int) (a_num / a_den);
        if (OVa < 0 || OVa > LA) { OVa = 0; }
    }
    if (segmented) {
        if (a_den <= 0 || a_num % a_den != 0) {
            // The advance must be a multiple of a_den / gcd(Tc*rate, a_den).
            long long g = (long long) Tc * ac->sample_rate, h = a_den;
            while (h) { const long long t = g % h; g = h; h = t; }
            const long long need = g > 0 ? a_den / g : 0;
            fprintf(stderr,
                    "%s: a %d-latent-frame segment advance is %lld/%lld audio latent steps, which "
                    "is not a whole number. A video latent frame is %d/%d s and an audio latent "
                    "step is %d*%d/%d s; a long render concatenates both at the same instants, so "
                    "a fractional advance would drift the track against the picture minutes in. "
                    "Set LLAMA_LTX2_SEG_OVERLAP (or LTX2_LONG_SEGMENT_OVERLAP_FRAMES, the "
                    "compile-time default) so the advance is a multiple of %lld "
                    "latent frames (%lld frames).\n",
                    __func__, adv, a_num, a_den, Tc, fps, ac->hop_length, Ac, ac->sample_rate,
                    need, need * Tc);
            return nullptr;
        }
        adv_a = (int) (a_num / a_den);
        const double seg_sec = (double) (Tc * (LF_seg - 1) + 1) / (double) fps;
        LA_seg = (int) ltx2_audio_latent_frames_for(avae, seg_sec);
        OVa    = LA_seg - adv_a;
        if (adv <= 0 || OV <= 0 || OVa < 0 || LA_seg < 1) {
            fprintf(stderr, "%s: degenerate segment plan: advance %d latent frames, overlap %d, "
                            "audio %d/%d\n", __func__, adv, OV, OVa, LA_seg);
            return nullptr;
        }
        n_segments = 1 + (LF - LF_seg + adv - 1) / adv;
        fprintf(stderr,
                "%s: LONG RENDER -- %d frames is %d latent frames, past the %d-latent-frame "
                "segment. Generating %d segments of %d latent frames (%d frames, %.2f s) with a "
                "%d-latent-frame (%d-frame, %.2f s) conditioning overlap, advancing %d latent "
                "frames (%d frames, %d audio latents) each. Segment latents are joined and the "
                "whole clip is decoded once, tiled.\n",
                __func__, num_frames, LF, LF_seg_want, n_segments, LF_seg,
                Tc * (LF_seg - 1) + 1, (double) (Tc * (LF_seg - 1) + 1) / fps,
                OV, Tc * (OV - 1) + 1, (double) (Tc * (OV - 1) + 1) / fps,
                adv, adv * Tc, adv_a);
        fprintf(stderr,
                "%s: SEGMENT BOUNDARIES ARE NOT FREE CONTINUATION. Each segment after the first is "
                "denoised with its first %d latent frames PINNED to the previous segment's last "
                "%d, re-noised to the current sigma at every step (a RePaint-style constraint) and "
                "exact at sigma 0. That carries the trailing content forward; it is NOT the "
                "reference's per-token zero-timestep conditioning, which this build's scalar-"
                "timestep AdaLN cannot express. Judge the result by watching it.\n",
                __func__, OV, OV);
    }

    // DECLARE THE FRAME RATE BEFORE DENOISING, not just before decoding. The
    // DiT's temporal RoPE coordinate is in SECONDS (see ltx2_video_grid_coords),
    // and ltx2_denoise_step_full reads the rate off the attached video VAE. It
    // is still set again next to the decode preconditions further down, where it
    // is also required; setting it twice is harmless and the second call is not
    // the one that matters here.
    if (struct ltx2_vae * vvae_fps = ltx2_video_vae_of(m)) {
        if (!ltx2_vae_set_fps(vvae_fps, fps)) {
            fprintf(stderr, "%s: the video VAE refused fps=%d\n", __func__, fps);
            return nullptr;
        }
    }

    // ---- conditioning ------------------------------------------------------
    struct ggml_tensor * cond_v_tok = nullptr;
    struct ggml_tensor * cond_a_tok = nullptr;
    prof.lap("setup");
    if (!ltx2_encode_prompt(m, prompt, &cond_v_tok, &cond_a_tok) || !cond_v_tok || !cond_a_tok) {
        fprintf(stderr, "%s: ltx2_encode_prompt failed\n", __func__);
        return nullptr;
    }
    prof.lap("text encoder");

    // SIZED FROM THE TENSORS, not a round number. This context holds exactly
    // six tensors -- two conditionings and two latents plus their velocity
    // copies -- and a fixed 512 MB for what is under 2 MB of data is not
    // "headroom", it is a number nobody could check. Compute the requirement
    // and take a generous multiple of it, so the constant tracks the geometry
    // instead of hiding a change in it.
    // The connector emits the PADDED TEXT LENGTH, registers and prompt rows
    // both -- not connector_num_learnable_registers. Sizing these at the
    // register count is now a loud refusal inside ltx2_run_connectors.
    const int R = c->connector_max_sequence_length;
    // The caption's SHARE of the connector sequence. LTX-2.5's training
    // captions are 150-220 words (`LTX2_5_T2V_DEFAULT_SYSTEM_PROMPT`), so a
    // three-word test prompt is far off-distribution and this line says by how
    // much.
    fprintf(stderr, "%s: caption occupies %d of %d connector rows (%.1f%%)\n",
            __func__, (int) cond_v_tok->ne[1], R, 100.0 * (double) cond_v_tok->ne[1] / (double) R);
    // THE PROMPT ENHANCER WE DO NOT RUN.
    //
    // LTX-2.5 ships a DEDICATED enhancer -- `LTX2_5_T2V_DEFAULT_SYSTEM_PROMPT`
    // in `diffusers/pipelines/ltx2/utils.py`, paired with a second model
    // (`google/gemma-4-E2B-it`), and the official ComfyUI template runs it by
    // default. Its own instructions mandate "roughly 150-220 words", one
    // paragraph, an explicit shot type / camera motion / viewpoint triple, and a
    // full soundscape. THIS TOWER APPLIES NO TEMPLATE (`_get_gemma_prompt_embeds`
    // tokenizes the prompt bare), so a short prompt is passed through verbatim
    // and the model sees an input unlike anything it was trained on.
    //
    // Wiring the enhancer means a SECOND model -- another checkpoint to acquire
    // and convert, an instruction chat template, and a sampling loop whose output
    // then becomes the real prompt -- so it is deliberately out of scope here.
    // This warning is the interim: it names the shortfall at the one place the
    // token count exists, rather than leaving a short caption to look like a
    // model failure.
    //
    // 150 words is ~200 Gemma tokens; the threshold is set at 120 so a caption
    // that is merely on the short side of the band does not warn.
    if (cond_v_tok->ne[1] < 120) {
        fprintf(stderr,
                "%s: this caption is %d tokens. LTX-2.5 was trained on 150-220 WORD captions and "
                "ships a separate prompt-enhancer model to produce them; llama does not run "
                "that enhancer, so a short prompt reaches the encoder unexpanded. Expect "
                "off-distribution output. Write a long, single-paragraph caption naming the shot "
                "type, the camera motion, the viewpoint and the soundscape.\n",
                __func__, (int) cond_v_tok->ne[1]);
    }
    const size_t bytes_cond = (size_t) (c->cross_attention_dim + c->audio_cross_attention_dim)
                              * (size_t) R * sizeof(float);
    // SIZED FOR ONE SEGMENT, not the whole clip. This context holds the
    // latents the denoise loop works on, and a long render works on one
    // segment at a time -- that bound is the point of segmenting at all.
    const size_t bytes_vid  = (size_t) c->in_channels * LW * LH * LF_seg * sizeof(float);
    const size_t bytes_aud  = (size_t) c->audio_out_channels * LA_seg * sizeof(float);
    // The WHOLE clip's latents live here too, because that is what gets
    // decoded: segments are joined in latent space (see the segment plan) and
    // handed to the decoder as one tensor. They are small -- a 60-second video
    // latent at 768x512 is ~35 MB, four orders of magnitude under the decoded
    // frames -- so holding all of them is not the memory this design is
    // bounding. What is bounded is the DiT working set and the decode, and both
    // are one segment / one tile at a time.
    const size_t bytes_vid_all = (size_t) c->in_channels * LW * LH * LF * sizeof(float);
    const size_t bytes_aud_all = (size_t) c->audio_out_channels * LA * sizeof(float);
    // CFG adds a second conditioning pair (the unconditional connector rows)
    // and a second velocity pair -- sized in or the arena aborts mid-render
    // with "not enough space in the context's memory pool", which is exactly
    // how the first CFG render died (2026-09-02, needed 41.9 MB of 31.8).
    const size_t bytes_cfg = (cfg_scale > 1.0f) ? (bytes_cond + bytes_vid + bytes_aud) : 0;
    // Keyframe-token tail: two extended latents, each one latent frame longer
    // PER KEYFRAME. Sized in or the arena aborts mid-render -- the same failure
    // the first CFG render hit before bytes_cfg existed.
    //
    // This used to hard-code 4, matching the refusal in set_keyframes. The two
    // numbers had to agree and nothing said so, so raising the refusal alone
    // would have aborted the render rather than refusing it. It is now derived
    // from the count actually staged, which is what set_keyframes bounds.
    //
    // REFERENCES COUNT TOO. They ride in the same tail as the keyframe tokens,
    // so the arena has to hold both or the render aborts mid-allocation, which
    // is the failure this sizing exists to prevent and which the hard-coded 4
    // here caused before it was derived.
    const size_t n_tail_max = ctx->kf_rgb.size() + ctx->ref_rgb.size();
    // PER-LATENT-FRAME size divides by LF_seg, NOT LF. bytes_vid counts
    // LF_seg frames (one segment's video latent), so bytes_vid/LF_seg is one
    // latent frame; bytes_vid/LF is that shrunk by LF_seg/LF and is far too
    // small on a long render, where LF greatly exceeds LF_seg. The extended
    // keyframe/reference latents ext_v and ext_vu are each
    // in_channels*LW*LH*(LF_seg + n_tail) -- one segment plus the tail -- and
    // under CFG both are live at once. Undersizing this term is what aborted
    // the multi-segment join inside ggml_new_tensor_4d (2026-09-26, a
    // 129-frame clip with identity references: needed 77538048, had 74608208).
    const size_t vid_frame_bytes = bytes_vid / (size_t) (LF_seg > 0 ? LF_seg : 1);
    // gctx IS NEVER FREED BETWEEN SEGMENTS. The seg loop below (n_segments
    // iterations for a long render) allocates a fresh ext_v/ext_vu pair EVERY
    // segment into this same context, and only the final ggml_free(gctx)
    // after the whole loop reclaims any of it. So the reservation has to
    // cover every segment's pair, not one -- sizing for a single segment left
    // segment 2 of 2 with nothing to allocate into for its own ext_v/ext_vu
    // (2026-09-26, 129-frame clip with identity references: needed 77538048,
    // available 74654464, unchanged by the earlier per-frame fix because this
    // clip's LF and LF_seg were already close -- the missing factor was
    // n_segments, not the per-frame size).
    const size_t bytes_kf = n_tail_max == 0
        ? 0
        : 2 * (size_t) n_segments * (bytes_vid + n_tail_max * vid_frame_bytes);
    const size_t work = bytes_cond + 2 * (bytes_vid + bytes_aud)
                        + bytes_vid_all + bytes_aud_all + bytes_cfg + bytes_kf
                        + 16 * ggml_tensor_overhead() + (4ull << 20);
    struct ggml_init_params gp = { work, nullptr, /*.no_alloc =*/ false };
    struct ggml_context * gctx = ggml_init(gp);
    if (!gctx) {
        fprintf(stderr, "%s: could not allocate the LTX-2.5 working context\n", __func__);
        return nullptr;
    }

    struct ggml_tensor * cond_v = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, c->cross_attention_dim, R);
    struct ggml_tensor * cond_a = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, c->audio_cross_attention_dim, R);
    prof.skip();
    if (!ltx2_run_connectors(m, cond_v_tok, cond_a_tok, cond_v, cond_a)) {
        fprintf(stderr, "%s: ltx2_run_connectors failed\n", __func__);
        ggml_free(gctx);
        return nullptr;
    }
    prof.lap("connectors");

    // ── Classifier-free guidance, opt-in by cfg_scale > 1 ───────────────────
    //
    // The distilled checkpoint is trained not to need this (guidance was
    // distilled in), so cfg_scale <= 1 keeps the single-branch path unchanged
    // byte for byte. The dev/pre-trained checkpoints DO need it: rendered at
    // cfg=1 the subject ghosts (observed on ltx-2.5-22b-dev, 2026-09-02).
    //
    // The unconditional branch follows the in-tree design note at
    // llama-ltx2.cpp: it must pass the CONNECTOR on the empty (or
    // negative) prompt, not merely zero the embeddings -- registers fill the
    // tail rows either way and the DiT attends them.
    const bool use_cfg = cfg_scale > 1.0f;
    struct ggml_tensor * uncond_v = nullptr;
    struct ggml_tensor * uncond_a = nullptr;
    if (use_cfg) {
        const char * neg = (negative_prompt && negative_prompt[0]) ? negative_prompt : "";
        struct ggml_tensor * un_v_tok = nullptr;
        struct ggml_tensor * un_a_tok = nullptr;
        if (!ltx2_encode_prompt(m, neg, &un_v_tok, &un_a_tok) || !un_v_tok || !un_a_tok) {
            fprintf(stderr, "%s: CFG unconditional encode failed (prompt: '%s')\n", __func__, neg);
            ggml_free(gctx);
            return nullptr;
        }
        uncond_v = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, c->cross_attention_dim, R);
        uncond_a = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, c->audio_cross_attention_dim, R);
        if (!ltx2_run_connectors(m, un_v_tok, un_a_tok, uncond_v, uncond_a)) {
            fprintf(stderr, "%s: CFG unconditional connectors failed\n", __func__);
            ggml_free(gctx);
            return nullptr;
        }
        fprintf(stderr, "%s: CFG enabled: scale %.2f, unconditional branch from %s prompt; "
                        "each denoise step runs the DiT twice\n",
                __func__, (double) cfg_scale, neg[0] ? "the negative" : "the empty");
        prof.lap("CFG uncond connectors");
    }

    // EXPERIMENT KNOB, off by default. The connector emits `R` rows: the
    // caption tokens FRONT-ALIGNED, then learnable registers filling the tail
    // by absolute position. A short caption therefore occupies a few dozen of
    // R = 1024 rows and the DiT's `attn2` attends the register tail as well.
    //
    // That is REFERENCE-CORRECT and is not a bug: diffusers 0.40
    // `LTX2ConnectorTransformer1d.forward` overwrites the mask with
    // `torch.zeros_like(attention_mask)` the moment registers are in use, the
    // outer `LTX2TextConnectors.forward` turns that into an ALL-ONES binary
    // mask, and `LTX2VideoTransformer3DModel.forward` maps all-ones to an
    // all-zero additive bias. Every one of the 1024 rows is attended by design.
    //
    // Truncating `cond` to a prefix is exactly an attention mask over the
    // front-aligned valid tokens, because attn2 draws K and V from `cond`
    // alone. Setting LLAMA_LTX2_COND_ROWS=<n> runs that counterfactual so
    // the "the prompt is diluted 40:1" hypothesis can be tested rather than
    // argued. Leave it unset for reference behaviour.
    if (const char * s = getenv("LLAMA_LTX2_COND_ROWS")) {
        const int keep = atoi(s);
        if (keep > 0 && keep < R) {
            // Both are freshly-created contiguous 2-D [dim, R] tensors, so the
            // first `keep` rows are a prefix of the buffer and shortening ne[1]
            // leaves every stride valid.
            cond_v->ne[1] = keep;
            cond_a->ne[1] = keep;
            if (uncond_v) { uncond_v->ne[1] = keep; uncond_a->ne[1] = keep; }
            fprintf(stderr, "%s: LLAMA_LTX2_COND_ROWS -- conditioning truncated to the "
                            "first %d of %d connector rows\n", __func__, keep, R);
        } else {
            fprintf(stderr, "%s: ignoring LLAMA_LTX2_COND_ROWS=%s; it must be in [1, %d)\n",
                    __func__, s, R);
        }
    }

    // ---- latents -----------------------------------------------------------
    //
    // `seg_*` are the segment the denoise loop works on; `vlat` / `alat` are the
    // whole clip, assembled from segments. For a clip that fits in one segment
    // they are the same length and the loop below runs exactly once with no
    // conditioning, which is the unchanged single-pass path.
    struct ggml_tensor * seg_v = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, c->in_channels, LW, LH, LF_seg);
    struct ggml_tensor * seg_a = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, c->audio_out_channels, LA_seg);
    struct ggml_tensor * vel_v = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, c->in_channels, LW, LH, LF_seg);
    struct ggml_tensor * vel_a = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, c->audio_out_channels, LA_seg);
    // CFG's second (unconditional) velocity. Allocated only when guidance is
    // on so the single-branch path's arena math is untouched.
    struct ggml_tensor * vel_v_u = use_cfg ? ggml_new_tensor_4d(gctx, GGML_TYPE_F32, c->in_channels, LW, LH, LF_seg) : nullptr;
    struct ggml_tensor * vel_a_u = use_cfg ? ggml_new_tensor_2d(gctx, GGML_TYPE_F32, c->audio_out_channels, LA_seg) : nullptr;
    struct ggml_tensor * vlat  = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, c->in_channels, LW, LH, LF);
    struct ggml_tensor * alat  = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, c->audio_out_channels, LA);

    if (!ctx->rng_seeded || seed >= 0) {
        ctx->rng.seed(seed >= 0 ? (uint64_t) seed : std::random_device{}());
        ctx->rng_seeded = true;
    }

    // ---- the denoise loop --------------------------------------------------
    //
    // Rectified flow: the network predicts a velocity at sigma, and the Euler
    // step is x <- x - (sigma[i] - sigma[i+1]) * v. The sigmas come from
    // ltx2_sigma_schedule, which reads the sampler off the model's own
    // scheduler config -- see load_ltx2_with_sidecars.
    //
    // A LinearQuadratic checkpoint at any step count other than
    // LTX2_DISTILLED_NUM_INFERENCE_STEPS is an EXTRAPOLATION of LTX's
    // linear_quadratic formula, not a reference configuration: the reference
    // uses the eight fixed DISTILLED_SIGMA_VALUES verbatim. That is a caller's
    // choice to make, but it is not made silently.
    if (sc->sampler == LTX2_SIGMA_LINEAR_QUADRATIC &&
        steps != LTX2_DISTILLED_NUM_INFERENCE_STEPS) {
        fprintf(stderr,
                "%s: %d steps on a LinearQuadratic checkpoint extrapolates the schedule beyond "
                "the reference's fixed %d-sigma distilled list; expect an off-reference sigma "
                "walk\n", __func__, steps, LTX2_DISTILLED_NUM_INFERENCE_STEPS);
    }
    std::vector<float> sigma((size_t) steps + 1);
    if (ltx2_sigma_schedule(sc, steps, sigma.data(), steps + 1) != steps + 1) {
        fprintf(stderr, "%s: could not build the sigma schedule for %d steps\n", __func__, steps);
        ggml_free(gctx);
        return nullptr;
    }

    const size_t nv = (size_t) ggml_nelements(seg_v);
    const size_t na = (size_t) ggml_nelements(seg_a);

    // THE INTEGRATOR, and why the default is the deterministic one.
    //
    // Two references disagree. `FlowMatchEulerDiscreteScheduler.step` has BOTH
    // arms:
    //     if self.config.stochastic_sampling:
    //         x0   = sample - sigma * model_output
    //         prev = (1 - sigma_next) * x0 + sigma_next * randn_like(sample)
    //     else:
    //         prev = sample + (sigma_next - sigma) * model_output
    // and the DISTILLED scheduler that `convert_ltx2_to_diffusers.py` builds for
    // this checkpoint (schedule.md SS1) does not pass `stochastic_sampling`, so it
    // takes the default `False` -- plain Euler, which is what the loop below
    // does. The official ComfyUI LTX-2.5 template instead selects
    // `euler_ancestral`, whose flow-matching form is the FIRST arm.
    //
    // Measured, not reasoned (report SS"the integrator"): both were rendered at
    // 25 frames / 768x512 / 8 steps / seed 1234 on the same caption. The
    // stochastic arm re-noises to sigma_next with FRESH noise at every step; the
    // final step has sigma_next = 0, so it lands on x0 exactly and the output is
    // not noisy -- but the seven earlier re-noisings do move it, measurably:
    // video z-latent rms 1.1309 -> 0.9705, luminance sd 54.13 -> 56.97, mean
    // chroma 84.86 -> 56.97, patch_ss 0.8287 -> 0.7736.
    //
    // The difference is real and neither set of scalars adjudicates it (five of
    // them are refuted as gates -- see the report). What decides it is that this
    // repo's whole LTX-2.5 reading has been diffed against diffusers, and the
    // scheduler diffusers' own converter builds for a DISTILLED checkpoint takes
    // the default `stochastic_sampling=False`. So deterministic Euler is the
    // default and the shipped path, and the knob exists so the comparison can be
    // re-run without a rebuild rather than as a supported option.
    const bool stochastic = getenv("LLAMA_LTX2_STOCHASTIC") &&
                            atoi(getenv("LLAMA_LTX2_STOCHASTIC")) != 0;
    if (stochastic) {
        fprintf(stderr, "%s: LLAMA_LTX2_STOCHASTIC=1: stepping the scheduler's "
                        "stochastic_sampling arm (ComfyUI's euler_ancestral), NOT the "
                        "deterministic Euler the distilled diffusers scheduler uses\n", __func__);
    }
    std::vector<float> nz_v(stochastic ? nv : 0), nz_a(stochastic ? na : 0);

    // ---- the segment loop --------------------------------------------------
    //
    // HOW A SEGMENT IS CONDITIONED ON THE ONE BEFORE IT, and what that is not.
    //
    // The reference's continuation path (`LTX2ConditionPipeline`,
    // `pipeline_ltx2_image2video`) marks conditioned tokens with a mask and
    // feeds the DiT a PER-TOKEN timestep, `timestep.unsqueeze(-1) * (1 -
    // conditioning_mask)`, so the conditioned tokens are told they are already
    // clean while the rest are told the current sigma. This build cannot
    // express that: `ltx2_denoise_step_full` takes a SCALAR timestep, and the
    // AdaLN path behind it (ltx2_adaln_emb -> a [dim, 9] modulation broadcast
    // over every token) has no token axis to vary. Giving it one means
    // rebuilding the modulation of all 9 sub-blocks in every transformer block
    // as a per-token tensor -- a different piece of work, and one that would
    // need its own numeric diff against diffusers before it could be believed.
    //
    // What is done instead is a RePaint-style constraint, which IS expressible
    // against a scalar timestep and is not a lie to the model: at every step,
    // before the model sees the latent, the conditioned region is overwritten
    // with the known latent re-noised to the CURRENT sigma,
    //
    //     x[cond] = (1 - sigma) * z_known + sigma * eps
    //
    // with a fixed eps for the segment. The tensor the DiT is handed is
    // therefore uniformly at sigma, exactly as the scalar timestep claims, and
    // the conditioned tokens sit on the flow-matching path between the known
    // latent and their own noise. At sigma 0 the region equals z_known exactly.
    // The model's remaining job is to make the rest of the segment consistent
    // with a beginning it did not choose.
    //
    // WHAT THIS DOES NOT PROMISE. It carries the previous segment's trailing
    // content forward as a constraint; it does not make the model a
    // long-horizon planner, and each segment's temporal RoPE still starts at
    // t=0 (the DiT was trained on clips that start at zero, and roping a
    // segment at its true global time would be off-distribution -- and past the
    // audio branch's 20-second clock entirely). Whether the result reads as one
    // continuous shot is an empirical question about this checkpoint, not
    // something this comment can settle.
    const size_t vf_stride = (size_t) c->in_channels * LW * LH;      // one video latent frame
    const size_t af_stride = (size_t) c->audio_out_channels;         // one audio latent step

    // WHICH CONDITIONING MECHANISM. The default is now the reference's:
    // per-token timesteps, `timestep * (1 - conditioning_mask)`, which
    // ltx2_denoise_step_cond expresses exactly (see ltx2_modulation::
    // n_cond_tokens and test_per_token_timestep_is_two_scalar_regions). The
    // conditioned video latents are held CLEAN and the model is told so, which
    // makes them information it attends to rather than a constraint it is
    // dragged back to.
    //
    // `LLAMA_LTX2_COND_MODE=pin` restores the RePaint constraint the
    // previous round shipped. It is kept because the two are directly
    // comparable on the boundary statistic and a knob is what makes that
    // comparison a re-run rather than a rebuild.
    //
    // THE AUDIO STREAM IS PINNED IN BOTH MODES. The reference passes a GLOBAL
    // `audio_timestep` alongside the per-token video one
    // (pipeline_ltx2_image2video.py:1479-1481), so there is no per-token audio
    // modulation to express; the audio head keeps the RePaint treatment. Its
    // continuity comes from the shared clock -- every segment starts at the same
    // instant in both tracks -- not from the conditioning mode.
    const char * cond_env  = getenv("LLAMA_LTX2_COND_MODE");
    const bool   cond_pin  = cond_env && strcmp(cond_env, "pin") == 0;

    // ---- the img2vid conditioning latent -----------------------------------
    //
    // ONE latent frame, encoded from the caller's image, pinned at the head of
    // SEGMENT 0. Segments 2..N are byte for byte what they were: this reuses
    // apply_pin, ltx2_denoise_step_cond and n_cond_latent_frames unchanged and
    // only supplies a different source for the pinned bytes.
    std::vector<int> kf_tail_px;                      // keyframe tokens: snapped pixel positions
    std::vector<std::vector<float>> kf_tail_data;     // one latent frame each
    std::vector<float> img_lat;                 // [in_channels * LW * LH], NORMALISED
    const bool has_image = (image_rgb != nullptr);
    if (has_image) {
        // REFUSED, NOT SILENTLY DOWNGRADED. RePaint pin plus image conditioning
        // is a second conditioning path that has never been validated against
        // anything, and the failure mode of guessing is an unconditioned
        // segment 0 that renders perfectly and ignores the image.
        char refuse[512];
        if (llama_video_diffusion_ltx2_img2vid_refused(ctx, refuse, sizeof(refuse))) {
            fprintf(stderr, "%s: %s\n", __func__, refuse);
            ggml_free(gctx);
            return nullptr;
        }

        // THE IMAGE FRAME MUST NOT SIT INSIDE THE REGION SEGMENT 1 HANDS FORWARD.
        // Segment 1 pins latent frame [0, 1) and hands [LF_seg - OV, LF_seg) to
        // segment 2; those must be disjoint, i.e. 1 <= LF_seg - OV. At any
        // realistic overlap this is trivially true -- ltx2_long_segment_overlap
        // bounds OV at LF_seg/2 and LF_seg is 16 -- which is exactly why it is
        // asserted rather than argued. If a future change erodes the overlap
        // bound, the image would be silently carried forward as if it were
        // generated content and the seam would land on top of it.
        if (n_segments > 1 && (int64_t) 1 > (int64_t) LF_seg - OV) {
            fprintf(stderr, "%s: the image is pinned at latent frame 0 but segment 1 hands "
                            "[%d, %d) forward, so the conditioning frame is inside the handoff "
                            "region. Refusing: the image would be carried into segment 2 as if it "
                            "were generated content.\n",
                    __func__, LF_seg - OV, LF_seg);
            ggml_free(gctx);
            return nullptr;
        }

        // Bilinear to the render size, matching the reference's
        // VideoProcessor(..., resample="bilinear") for i2v
        // (pipeline_ltx2_image2video.py:298) rather than the t2v default.
        std::vector<float> rgb((size_t) width * height * 3);
        for (int y = 0; y < height; y++) {
            const float sy = image_h == height ? (float) y
                           : ((float) y + 0.5f) * (float) image_h / (float) height - 0.5f;
            const int   y0 = (int) floorf(sy);
            const float fy = sy - (float) y0;
            const int   ya = std::min(std::max(y0,     0), image_h - 1);
            const int   yb = std::min(std::max(y0 + 1, 0), image_h - 1);
            for (int x = 0; x < width; x++) {
                const float sx = image_w == width ? (float) x
                               : ((float) x + 0.5f) * (float) image_w / (float) width - 0.5f;
                const int   x0 = (int) floorf(sx);
                const float fx = sx - (float) x0;
                const int   xa = std::min(std::max(x0,     0), image_w - 1);
                const int   xb = std::min(std::max(x0 + 1, 0), image_w - 1);
                for (int ch = 0; ch < 3; ch++) {
                    const float p00 = image_rgb[((size_t) ya * image_w + xa) * 3 + ch];
                    const float p01 = image_rgb[((size_t) ya * image_w + xb) * 3 + ch];
                    const float p10 = image_rgb[((size_t) yb * image_w + xa) * 3 + ch];
                    const float p11 = image_rgb[((size_t) yb * image_w + xb) * 3 + ch];
                    const float v = (p00 * (1 - fx) + p01 * fx) * (1 - fy)
                                  + (p10 * (1 - fx) + p11 * fx) * fy;
                    // [W, H, T=1, C] with W fastest -- the encoder's layout --
                    // and the decoder's own [-1, 1] range.
                    rgb[(size_t) ((ch * height + y) * width + x)] = v / 127.5f - 1.0f;
                }
            }
        }

        struct ggml_init_params eip = { 64ull * 1024 * 1024, nullptr, /*.no_alloc =*/ false };
        struct ggml_context * ectx = ggml_init(eip);
        struct ggml_tensor * el = nullptr;
        const bool enc_ok = ectx &&
            ltx2_vae_encode_video(vvae, rgb.data(), width, height, 1, ectx, &el);
        if (!enc_ok) {
            fprintf(stderr, "%s: the conditioning image failed to encode\n", __func__);
            if (ectx) { ggml_free(ectx); }
            ggml_free(gctx);
            return nullptr;
        }

        // THE ENCODER EMITS A DECODER-SPACE LATENT AND THE LOOP WORKS IN z.
        // This checkpoint sets normalize_latent_channels=false and
        // scaling_factor=1.0, so ltx2_vae_encode_video returns the raw mean --
        // which is what ltx2_vae_decode_video consumes as
        // LTX2_LATENT_DENORMALIZED. The denoise loop below is in the
        // transformer's NORMALISED space (that is why the decode declares
        // LTX2_LATENT_NORMALIZED at the end), so the image latent has to be
        // normalised to join it. Skipping this is the classic invisible error:
        // a decoder-space latent has rms ~0.2 against z's ~1, so an
        // un-normalised pin would read to the model as a nearly-black frame and
        // the render would complete looking merely dull.
        const float * lm = ltx2_vae_latent_mean(vvae);
        const float * ls = ltx2_vae_latent_std(vvae);
        if (!lm || !ls) {
            fprintf(stderr, "%s: the video VAE has no per_channel_statistics; the image latent "
                            "cannot be normalised into the transformer's space\n", __func__);
            ggml_free(ectx); ggml_free(gctx);
            return nullptr;
        }
        img_lat.resize(vf_stride);
        {
            const float * s = (const float *) el->data;
            for (size_t k = 0; k < img_lat.size(); k++) {
                const int ch = (int) (k % (size_t) c->in_channels);
                img_lat[k] = ls[ch] != 0.0f ? (s[k] - lm[ch]) / ls[ch] : 0.0f;
            }
        }
        double s2 = 0.0;
        for (float f : img_lat) { s2 += (double) f * f; }
        fprintf(stderr, "%s: image condition: %dx%d -> %dx%d -> 1 latent frame "
                        "[%d,%d,%d], z-rms %.4f (a real encoded latent normalises to ~1.08)\n",
                __func__, image_w, image_h, width, height, c->in_channels, LW, LH,
                sqrt(s2 / (double) img_lat.size()));
        ggml_free(ectx);
    }

    if (segmented) {
        fprintf(stderr, "%s: segment conditioning: %s\n", __func__,
                cond_pin ? "RePaint pin (LLAMA_LTX2_COND_MODE=pin)"
                         : "per-token conditioning timestep (the reference's path)");
    }

    ctx->ltx2_last_cond_residual = -1.0f;   // this render's, not the last one's

    std::vector<float> pin_v, pin_a;   // the previous segment's tail
    std::vector<float> eps_v, eps_a;   // the fixed noise the pin is re-noised with
    if (continued) {
        if (ctx->carry_v.size() != (size_t) OV * vf_stride) {
            fprintf(stderr, "%s: the carried video tail holds %zu floats, expected %zu\n", __func__,
                    ctx->carry_v.size(), (size_t) OV * vf_stride);
            ggml_free(gctx); return nullptr;
        }
        pin_v = ctx->carry_v;
        if (OVa > 0 && ctx->carry_ova == OVa && ctx->carry_a.size() == (size_t) OVa * af_stride) {
            pin_a = ctx->carry_a;
        } else {
            pin_a.clear();
            if (OVa > 0) {
                fprintf(stderr, "%s: no matching carried audio tail (%d vs %d latents); the video "
                                "continues, the audio starts fresh at the join\n", __func__,
                        ctx->carry_ova, OVa);
            }
            OVa = 0;
        }
    }
    int64_t filled_v = 0, filled_a = 0;

    // Armed only where amdgpu is loaded and the kernel log is readable; an
    // unarmed window can never trip, so this is inert on CUDA and on any host
    // without the capability. See llama-gpu-reset.h.
    // ── LTX-2.5 keyframes: encode every image ONCE, against the whole clip ──
    //
    // Keyframes used to be single-segment only ("a keyframe inside a carried
    // segment would fight the carry head"), so a long render with an end or
    // middle keyframe was refused after the model had loaded, and the server
    // turned that into a 500 (2026-09-14, 161 frames + one keyframe from the
    // web UI). They are now planned per segment below: the frame-0 image is
    // the verified in-place pin of segment 0, and every other keyframe becomes
    // a keyframe TOKEN in each segment whose window contains it, at the
    // position it has inside that segment's own clip. A token is conditioning
    // the checkpoint was trained with, not an in-place overwrite, so it does
    // not fight the RePaint head: a keyframe that lands in the carried overlap
    // appears in both neighbouring segments, and the previous segment already
    // rendered toward it.
    struct kf_pin { int64_t lf; std::vector<float> data; };
    std::vector<kf_pin> kf_all;    // absolute latent frame -> normalised latent
    if (!ctx->kf_rgb.empty()) {
        const int T_comp = vc->temporal_compression;
        const float * lm = ltx2_vae_latent_mean(vvae);
        const float * ls = ltx2_vae_latent_std(vvae);
        if (!lm || !ls) {
            fprintf(stderr, "%s: video VAE has no per_channel_statistics; keyframes cannot "
                            "be normalised into the transformer's space\n", __func__);
            ggml_free(gctx); return nullptr;
        }
        for (size_t ki = 0; ki < ctx->kf_rgb.size(); ki++) {
            const int pf = ctx->kf_frame[ki];
            const int64_t lf = pf <= 0 ? 0 : 1 + (int64_t) (pf - 1) / T_comp;
            if (lf >= LF) {
                fprintf(stderr, "%s: keyframe at pixel frame %d lands at latent frame %lld, "
                                "outside this %lld-latent-frame clip\n",
                        __func__, pf, (long long) lf, (long long) LF);
                ggml_free(gctx); return nullptr;
            }
            const int64_t back = pf <= 0 ? 0 : 1 + (int64_t)(lf - 1) * T_comp;
            if (back != pf) {
                fprintf(stderr, "%s: keyframe at pixel frame %d snaps to latent frame %lld "
                                "(pixel frame %lld) -- ~%d-frame granularity\n",
                        __func__, pf, (long long) lf, (long long) back, T_comp);
            }
            // Same prep + encode + normalise as the frame-0 image path.
            const unsigned char * src8 = ctx->kf_rgb[ki].data();
            const int iw = ctx->kf_w[ki], ih = ctx->kf_h[ki];
            std::vector<float> rgb((size_t) width * height * 3);
            for (int y = 0; y < height; y++) {
                const float sy = ih == height ? y : (y + 0.5f) * ih / height - 0.5f;
                const int ya = sy < 0 ? 0 : (int) sy;
                const int yb = ya + 1 < ih ? ya + 1 : ih - 1;
                const float fy = sy - ya;
                for (int x = 0; x < width; x++) {
                    const float sx = iw == width ? x : (x + 0.5f) * iw / width - 0.5f;
                    const int xa = sx < 0 ? 0 : (int) sx;
                    const int xb = xa + 1 < iw ? xa + 1 : iw - 1;
                    const float fx = sx - xa;
                    for (int chn = 0; chn < 3; chn++) {
                        const float p00 = src8[((size_t) ya * iw + xa) * 3 + chn];
                        const float p01 = src8[((size_t) ya * iw + xb) * 3 + chn];
                        const float p10 = src8[((size_t) yb * iw + xa) * 3 + chn];
                        const float p11 = src8[((size_t) yb * iw + xb) * 3 + chn];
                        const float v = (p00 * (1 - fx) + p01 * fx) * (1 - fy)
                                      + (p10 * (1 - fx) + p11 * fx) * fy;
                        rgb[(size_t) ((chn * height + y) * width + x)] = v / 127.5f - 1.0f;
                    }
                }
            }
            const size_t emem = (size_t) width * height * 8 * sizeof(float) * 4
                              + (size_t) 512 * 1024 * 1024;
            struct ggml_init_params ep = { emem, nullptr, false };
            struct ggml_context * ectx = ggml_init(ep);
            struct ggml_tensor * el = nullptr;
            if (!ectx || !ltx2_vae_encode_video(vvae, rgb.data(), width, height, 1, ectx, &el)) {
                fprintf(stderr, "%s: keyframe %zu failed to encode\n", __func__, ki);
                if (ectx) ggml_free(ectx);
                ggml_free(gctx); return nullptr;
            }
            kf_pin pin; pin.lf = lf;
            pin.data.resize(vf_stride);
            const float * es = (const float *) el->data;
            for (size_t k = 0; k < pin.data.size(); k++) {
                const int chn = (int) (k % (size_t) c->in_channels);
                pin.data[k] = ls[chn] != 0.0f ? (es[k] - lm[chn]) / ls[chn] : 0.0f;
            }
            ggml_free(ectx);
            kf_all.push_back(std::move(pin));
        }
        std::sort(kf_all.begin(), kf_all.end(),
                  [](const kf_pin & a, const kf_pin & b) { return a.lf < b.lf; });
        for (size_t ki = 1; ki < kf_all.size(); ki++) {
            if (kf_all[ki].lf == kf_all[ki-1].lf) {
                fprintf(stderr, "%s: two keyframes snap to the same latent frame %lld\n",
                        __func__, (long long) kf_all[ki].lf);
                ggml_free(gctx); return nullptr;
            }
        }
        if (has_image) {
            fprintf(stderr, "%s: keyframes are refused in combination with the img2vid image "
                            "(put the start frame in the keyframe list)\n", __func__);
            ggml_free(gctx); return nullptr;
        }
    }

    // ── MSR REFERENCES: encode once, reuse in every segment ─────────────────
    //
    // A reference is a SUBJECT, not a frame: it belongs at no point in the
    // clip, so unlike a keyframe it is not planned per segment. Every segment
    // carries the same references, at the same negative positions.
    //
    // Position is `-(n - i)` for zero-based i, so with four references the
    // offsets are -4, -3, -2, -1 and the LAST reference sits nearest frame 0.
    // That is the plugin's `frame_offset = -(num_slots - slot_index)`; see
    // docs/plans/ltx25-references-and-n-keyframes.md for why every constant in
    // this path was read rather than inferred.
    struct ref_tok { int px; std::vector<float> data; };
    std::vector<ref_tok> ref_all;
    if (!ctx->ref_rgb.empty()) {
        if (!ltx2_msr_available(ctx->ltx2)) {
            fprintf(stderr, "%s: references are staged but this model carries no MSR "
                            "adapter; refusing rather than rendering a clip that ignored "
                            "them\n", __func__);
            ggml_free(gctx); return nullptr;
        }
        const int emb_dim = ltx2_msr_embedding_dim(ctx->ltx2);
        if (emb_dim != (int) c->in_channels) {
            fprintf(stderr, "%s: the MSR slot embedding is %d wide but the DiT takes %d "
                            "latent channels; the embedding is added per channel, so these "
                            "must agree\n", __func__, emb_dim, (int) c->in_channels);
            ggml_free(gctx); return nullptr;
        }
        const float * lm = ltx2_vae_latent_mean(vvae);
        const float * ls = ltx2_vae_latent_std(vvae);
        if (!lm || !ls) {
            fprintf(stderr, "%s: video VAE has no per_channel_statistics; references cannot "
                            "be normalised into the transformer's space\n", __func__);
            ggml_free(gctx); return nullptr;
        }
        const int n_ref = (int) ctx->ref_rgb.size();
        std::vector<float> emb((size_t) emb_dim);
        for (int ri = 0; ri < n_ref; ri++) {
            const unsigned char * src8 = ctx->ref_rgb[(size_t) ri].data();
            const int iw = ctx->ref_w[(size_t) ri], ih = ctx->ref_h[(size_t) ri];
            std::vector<float> rgb((size_t) width * height * 3);
            for (int y = 0; y < height; y++) {
                const float sy = ih == height ? y : (y + 0.5f) * ih / height - 0.5f;
                const int ya = sy < 0 ? 0 : (int) sy;
                const int yb = ya + 1 < ih ? ya + 1 : ih - 1;
                const float fy = sy - ya;
                for (int x = 0; x < width; x++) {
                    const float sx = iw == width ? x : (x + 0.5f) * iw / width - 0.5f;
                    const int xa = sx < 0 ? 0 : (int) sx;
                    const int xb = xa + 1 < iw ? xa + 1 : iw - 1;
                    const float fx = sx - xa;
                    for (int chn = 0; chn < 3; chn++) {
                        const float p00 = src8[((size_t) ya * iw + xa) * 3 + chn];
                        const float p01 = src8[((size_t) ya * iw + xb) * 3 + chn];
                        const float p10 = src8[((size_t) yb * iw + xa) * 3 + chn];
                        const float p11 = src8[((size_t) yb * iw + xb) * 3 + chn];
                        const float v = (p00 * (1 - fx) + p01 * fx) * (1 - fy)
                                      + (p10 * (1 - fx) + p11 * fx) * fy;
                        rgb[(size_t) ((chn * height + y) * width + x)] = v / 127.5f - 1.0f;
                    }
                }
            }
            const size_t emem = (size_t) width * height * 8 * sizeof(float) * 4
                              + (size_t) 512 * 1024 * 1024;
            struct ggml_init_params ep = { emem, nullptr, false };
            struct ggml_context * ectx = ggml_init(ep);
            struct ggml_tensor * el = nullptr;
            if (!ectx || !ltx2_vae_encode_video(vvae, rgb.data(), width, height, 1, ectx, &el)) {
                fprintf(stderr, "%s: reference %d failed to encode\n", __func__, ri);
                if (ectx) ggml_free(ectx);
                ggml_free(gctx); return nullptr;
            }
            if (!ltx2_msr_slot_embedding(ctx->ltx2, ri, emb.data())) {
                fprintf(stderr, "%s: could not build the slot embedding for reference %d\n",
                        __func__, ri);
                ggml_free(ectx); ggml_free(gctx); return nullptr;
            }
            ref_tok tok;
            tok.px = -(n_ref - ri);
            tok.data.resize(vf_stride);
            const float * es = (const float *) el->data;
            for (size_t k = 0; k < tok.data.size(); k++) {
                const int chn = (int) (k % (size_t) c->in_channels);
                const float norm = ls[chn] != 0.0f ? (es[k] - lm[chn]) / ls[chn] : 0.0f;
                // ADDED PER CHANNEL, broadcast over frames and space, which is
                // what `guide_latent + embedding.view(1, -1, 1, 1, 1)` does.
                tok.data[k] = norm + emb[(size_t) chn];
            }
            ggml_free(ectx);
            ref_all.push_back(std::move(tok));
        }
        fprintf(stderr, "%s: %d MSR reference(s) encoded at negative frame(s):", __func__, n_ref);
        for (const auto & r : ref_all) fprintf(stderr, " %d", r.px);
        fprintf(stderr, "\n");
    }

    struct llama_gpu_reset_window seg_reset_w;
    llama_gpu_reset_window_open(&seg_reset_w);

    for (int seg = 0; seg < n_segments; seg++) {
        // THREE PREDICATES WHERE THERE USED TO BE ONE, and they are not
        // interchangeable:
        //
        //   cond_carry : this segment continues the previous one. Draws the
        //                seed-parity noise, pins OV frames, and its head is
        //                DROPPED at the join because those latents are already
        //                in the accumulator.
        //   cond_image : this is segment 0 and the caller supplied an image.
        //                Pins exactly ONE frame, and that frame is KEPT -- it is
        //                frame 0 of the finished clip.
        //   conditioned: either of the above, i.e. "is anything pinned".
        //
        // The join skip below stays keyed on cond_carry, NOT on `conditioned`.
        // Keying it on `conditioned` would drop the image frame, which is the
        // one latent the whole feature exists to deliver.
        const bool cond_carry = (seg > 0) || (seg == 0 && continued);
        const bool cond_image = (seg == 0 && has_image);
        const bool conditioned = cond_carry || cond_image;
        const int64_t n_cond_v = cond_carry ? OV : (cond_image ? 1 : 0);

        generate_video_noise((float *) seg_v->data, nv, ctx->rng);
        generate_video_noise((float *) seg_a->data, na, ctx->rng);

        // ── this segment's share of the keyframes ─────────────────────────
        // Segment `seg` covers absolute latent frames [seg*adv, seg*adv+LF_seg).
        // Inside it, local latent frame l sits at local pixel frame
        // (l == 0 ? 0 : 1 + (l-1)*Tc): the segment IS a clip to the model, and
        // the trained keyframes_abs_pos_embedding is absolute within THAT clip.
        // V2 SPLIT: frame 0 stays the verified i2v-style in-place pin; every
        // OTHER position is an APPENDED single-pixel-frame keyframe token --
        // the mechanism the checkpoint was trained with. In-place pins at
        // non-zero positions degraded multi-anchor renders (external fidelity
        // report, 2026-09-04). The arithmetic is ltx2_segment_keyframe_plan's.
        std::vector<kf_pin> kf_pins;            // in-place: frame 0 of segment 0 only
        kf_tail_px.clear();
        kf_tail_data.clear();
        if (!kf_all.empty()) {
            std::vector<int64_t> kf_lf(kf_all.size());
            for (size_t k = 0; k < kf_all.size(); k++) { kf_lf[k] = kf_all[k].lf; }
            std::vector<int> t_idx(kf_all.size()), t_px(kf_all.size());
            int pin_idx = -1;
            const int n_tail = ltx2_segment_keyframe_plan(kf_lf.data(), (int) kf_all.size(),
                                                          seg, adv, (int) LF_seg, vc->temporal_compression,
                                                          &pin_idx, t_idx.data(), t_px.data(), (int) kf_all.size());
            if (pin_idx >= 0) { kf_pins.push_back(kf_all[(size_t) pin_idx]); }
            for (int k = 0; k < n_tail; k++) {
                kf_tail_px.push_back(t_px[k]);
                kf_tail_data.push_back(kf_all[(size_t) t_idx[k]].data);
            }
        }
        // The references ride in the same tail as the keyframe tokens, after
        // them, with negative positions. Same mechanism, different question.
        for (const auto & r : ref_all) {
            kf_tail_px.push_back(r.px);
            kf_tail_data.push_back(r.data);
        }
        const bool kf_active = !kf_pins.empty() || !kf_tail_px.empty();
        if (kf_active) {
            fprintf(stderr, "%s: segment %d/%d keyframes: %zu pinned at frame 0, %zu appended as keyframe "
                            "tokens at segment-local pixel frame(s):", __func__, seg + 1, n_segments,
                    kf_pins.size(), kf_tail_px.size());
            for (int px : kf_tail_px) fprintf(stderr, " %d", px);
            fprintf(stderr, "\n");
        }
        // Extended model-call tensors for the keyframe-token tail: seg_v never
        // holds the tail and the decoder never sees it.
        const int64_t KF_T = (int64_t) kf_tail_px.size();
        struct ggml_tensor * ext_v  = KF_T > 0 ? ggml_new_tensor_4d(gctx, GGML_TYPE_F32, c->in_channels, LW, LH, LF_seg + KF_T) : nullptr;
        struct ggml_tensor * ext_vu = (KF_T > 0 && use_cfg) ? ggml_new_tensor_4d(gctx, GGML_TYPE_F32, c->in_channels, LW, LH, LF_seg + KF_T) : nullptr;

        if (cond_image) {
            // pin_v is the image latent. NO eps_v IS DRAWN, and that is the
            // seed-parity requirement: the reference's i2v draws exactly one
            // noise tensor, the same one t2v draws
            // (pipeline_ltx2_image2video.py:842-856 -- `noise = randn_tensor(...)`
            // then `init*mask + noise*(1-mask)`). An extra draw here would shift
            // the RNG stream and give the same seed a different meaning with an
            // image than without, which would make the "does the image steer
            // it?" control below untrustworthy.
            pin_v.assign(img_lat.begin(), img_lat.end());
            pin_a.clear();
        }

        if (cond_carry) {
            // eps_v/eps_a ARE DRAWN IN BOTH MODES ON PURPOSE, even though
            // per-token mode multiplies them by sv = 0 and never uses them.
            // Drawing them keeps the RNG stream identical between the two
            // modes, which is the only reason the pin-vs-per-token A/B in
            // shot-continuity.md §4.2 is a genuine same-seed comparison: the
            // segment's own noise, drawn immediately after, would otherwise
            // land at a different point in the stream. Do not "optimise away"
            // the unused draw -- it would silently break seed parity between
            // the two modes and every future A/B with it.
            eps_v.resize((size_t) OV  * vf_stride);
            eps_a.resize((size_t) OVa * af_stride);
            generate_video_noise(eps_v.data(), eps_v.size(), ctx->rng);
            if (!eps_a.empty()) { generate_video_noise(eps_a.data(), eps_a.size(), ctx->rng); }
        }

        // The constraint, applied to the head of the segment. The latent layout
        // is [C, W, H, T] with T slowest, so the first OV latent frames are
        // literally the first OV*C*W*H floats; likewise [C, T] for audio.
        auto apply_pin = [&](float s) {
            // In per-token mode the video head is held at the KNOWN latent at
            // every step -- sigma plays no part, because the model is being told
            // those tokens are at timestep 0 and re-noising them would make that
            // a lie. This is diffusers' own discipline: the conditioned region
            // is excluded from the initial noising
            // (pipeline_ltx2_condition.py:1229-1231, `scaled_mask` is 0 there)
            // and re-blended to the clean latent after every step (:2017-2018).
            const float sv = cond_pin ? s : 0.0f;
            float * xv = (float *) seg_v->data;
            if (sv == 0.0f) {
                // eps_v IS NOT READ HERE, and the branch exists for that reason
                // rather than for speed: on the img2vid segment 0 no eps_v is
                // drawn at all (see the seed-parity note above), so the blended
                // form would index an empty vector.
                memcpy(xv, pin_v.data(), pin_v.size() * sizeof(float));
            } else {
                for (size_t k = 0; k < pin_v.size(); k++) {
                    xv[k] = (1.0f - sv) * pin_v[k] + sv * eps_v[k];
                }
            }
            float * xa = (float *) seg_a->data;
            for (size_t k = 0; k < pin_a.size(); k++) {
                xa[k] = (1.0f - s) * pin_a[k] + s * eps_a[k];
            }
        };

        // Request-scoped TaylorSeer state for this segment's denoising loop.
        const enum ltx2_taylor_profile active_taylor_prof =
            (ctx->taylor_profile >= (int) LTX2_TAYLOR_OFF && ctx->taylor_profile <= (int) LTX2_TAYLOR_TURBO)
            ? (enum ltx2_taylor_profile) ctx->taylor_profile
            : ltx2_taylor_profile_from_env();
        const struct ltx2_taylor_config taylor_cfg = ltx2_taylor_config_for_profile(active_taylor_prof);
        struct ltx2_taylor_state * taylor_st = (taylor_cfg.order > 0)
            ? ltx2_taylor_state_create(taylor_cfg, steps, nv, na)
            : nullptr;

        for (int i = 0; i < steps; i++) {
            if (ctx->cancel_requested->load(std::memory_order_relaxed)) {
                fprintf(stderr, "%s: cancelled at segment %d/%d step %d/%d\n",
                        __func__, seg + 1, n_segments, i, steps);
                ltx2_taylor_state_free(taylor_st);
                ggml_free(gctx);
                return nullptr;
            }
            if (conditioned) { apply_pin(sigma[(size_t) i]); }
            if (kf_active) {
                // Per-token discipline: pinned slots are the CLEAN latent at
                // every step (their tokens run at timestep 0 via the ranges).
                float * xv0 = (float *) seg_v->data;
                for (const auto & kp : kf_pins) {
                    memcpy(xv0 + (size_t) kp.lf * vf_stride, kp.data.data(),
                           kp.data.size() * sizeof(float));
                }
            }
            memcpy(vel_v->data, seg_v->data, nv * sizeof(float));
            memcpy(vel_a->data, seg_a->data, na * sizeof(float));
            prof.lap("denoise: host latent math");

            // TaylorSeer step forecasting: skip full DiT forward (both cond + CFG uncond)
            // on non-anchor intermediate steps while preserving strict anchors (0, 1, [2], N-1).
            bool taylor_extrapolated = false;
            if (taylor_st && !ltx2_taylor_state_should_compute(taylor_st, i)) {
                taylor_extrapolated = ltx2_taylor_state_forecast(
                    taylor_st, i, sigma[(size_t) i],
                    (float *) vel_v->data, nv,
                    (float *) vel_a->data, na);
            }

            if (!taylor_extrapolated) {
                int64_t kf_f0[4], kf_f1[4];
                int kf_nr = 0;
                if (kf_active) {
                    std::vector<int64_t> pin_lf;
                    for (const auto & kp : kf_pins) { pin_lf.push_back(kp.lf); }
                    kf_nr = ltx2_segment_cond_ranges((conditioned && !cond_pin) ? n_cond_v : 0,
                                                     pin_lf.data(), (int) pin_lf.size(), kf_f0, kf_f1, 4);
                }
                const size_t head_bytes = nv * sizeof(float);
                auto stage_ext = [&](struct ggml_tensor * dst, const void * head) {
                    memcpy(dst->data, head, head_bytes);
                    float * tail = (float *) dst->data + nv;
                    for (size_t k = 0; k < kf_tail_data.size(); k++) {
                        memcpy(tail + k * vf_stride, kf_tail_data[k].data(),
                               kf_tail_data[k].size() * sizeof(float));
                    }
                };
                bool step_ok;
                if (kf_active && KF_T > 0) {
                    stage_ext(ext_v, seg_v->data);
                    step_ok = ltx2_denoise_step_cond_ranges(m, ext_v, vel_a, cond_v, cond_a,
                                                            sigma[(size_t) i], kf_f0, kf_f1, kf_nr,
                                                            kf_tail_px.data(), (int) KF_T);
                    if (step_ok) { memcpy(vel_v->data, ext_v->data, head_bytes); }
                } else if (kf_active) {
                    step_ok = ltx2_denoise_step_cond_ranges(m, vel_v, vel_a, cond_v, cond_a,
                                                            sigma[(size_t) i], kf_f0, kf_f1, kf_nr,
                                                            nullptr, 0);
                } else {
                    step_ok = ltx2_denoise_step_cond(m, vel_v, vel_a, cond_v, cond_a, sigma[(size_t) i],
                                            (conditioned && !cond_pin) ? (int) n_cond_v : 0);
                }
                if (!step_ok) {
                    fprintf(stderr, "%s: denoise step %d/%d of segment %d/%d failed at sigma %.5f\n",
                            __func__, i + 1, steps, seg + 1, n_segments, (double) sigma[(size_t) i]);
                    ltx2_taylor_state_free(taylor_st);
                    ggml_free(gctx);
                    return nullptr;
                }
                if (use_cfg) {
                    memcpy(vel_v_u->data, seg_v->data, nv * sizeof(float));
                    memcpy(vel_a_u->data, seg_a->data, na * sizeof(float));
                    bool u_ok;
                    if (kf_active && KF_T > 0) {
                        stage_ext(ext_vu, seg_v->data);
                        u_ok = ltx2_denoise_step_cond_ranges(m, ext_vu, vel_a_u, uncond_v, uncond_a,
                                                             sigma[(size_t) i], kf_f0, kf_f1, kf_nr,
                                                             kf_tail_px.data(), (int) KF_T);
                        if (u_ok) { memcpy(vel_v_u->data, ext_vu->data, head_bytes); }
                    } else if (kf_active) {
                        u_ok = ltx2_denoise_step_cond_ranges(m, vel_v_u, vel_a_u, uncond_v, uncond_a,
                                                             sigma[(size_t) i], kf_f0, kf_f1, kf_nr,
                                                             nullptr, 0);
                    } else {
                        u_ok = ltx2_denoise_step_cond(m, vel_v_u, vel_a_u, uncond_v, uncond_a,
                                                sigma[(size_t) i],
                                                (conditioned && !cond_pin) ? (int) n_cond_v : 0);
                    }
                    if (!u_ok) {
                        fprintf(stderr, "%s: CFG unconditional step %d/%d failed at sigma %.5f\n",
                                __func__, i + 1, steps, (double) sigma[(size_t) i]);
                        ltx2_taylor_state_free(taylor_st);
                        ggml_free(gctx);
                        return nullptr;
                    }
                    float * vc = (float *) vel_v->data; const float * vu = (const float *) vel_v_u->data;
                    for (size_t k = 0; k < nv; k++) { vc[k] = vu[k] + cfg_scale * (vc[k] - vu[k]); }
                    float * ac2 = (float *) vel_a->data; const float * au = (const float *) vel_a_u->data;
                    for (size_t k = 0; k < na; k++) { ac2[k] = au[k] + cfg_scale * (ac2[k] - au[k]); }
                }
                if (taylor_st) {
                    ltx2_taylor_state_record(taylor_st, i, sigma[(size_t) i],
                                             (const float *) vel_v->data, nv,
                                             (const float *) vel_a->data, na);
                }
            }
            prof.lap("DiT step");
            const float dt = sigma[(size_t) i] - sigma[(size_t) i + 1];
            float * xv = (float *) seg_v->data; const float * dv = (const float *) vel_v->data;
            float * xa = (float *) seg_a->data; const float * da = (const float *) vel_a->data;

            // THE CONDITIONED FRAME IS EXCLUDED FROM THE SCHEDULER STEP, and
            // this is NOT implied by the per-token timestep above.
            //
            // The reference slices it out of both operands and stitches it back
            // untouched (pipeline_ltx2_image2video.py:1651-1681):
            //
            //     noise_pred_video = noise_pred_video[:, :, 1:]
            //     noise_latents    = latents[:, :, 1:]
            //     pred_latents     = self.scheduler.step(noise_pred_video, t, noise_latents)[0]
            //     latents = torch.cat([latents[:, :, :1], pred_latents], dim=2)
            //
            // Timestep 0 tells the model "believe this token". The slice is what
            // actually KEEPS it. Without it the render still completes and the
            // first frame still RESEMBLES the image, because apply_pin restores
            // the head at the top of every step -- but there is no apply_pin
            // after the LAST step, so the final latent's frame 0 is the image
            // minus dt*velocity, and it is the only copy: unlike a carry-forward
            // head, the image frame is KEPT at the join.
            //
            // WHY THIS IS SCOPED TO cond_image RATHER THAN TO EVERY PINNED HEAD.
            // For a carry-forward segment the head is dropped at the join, so
            // excluding it changes nothing observable in the output -- but it
            // would zero the "conditioning residual" diagnostic printed after
            // this loop, which is measured on exactly the drift this exclusion
            // removes and is the one number distinguishing "the model accepted
            // the constraint" from "the constraint was overwritten at the end".
            // Segments 2..N therefore keep the arithmetic they were verified on,
            // byte for byte.
            const size_t keep = cond_image ? (size_t) n_cond_v * vf_stride : 0;

            if (stochastic) {
                const float s  = sigma[(size_t) i];
                const float sn = sigma[(size_t) i + 1];
                generate_video_noise(nz_v.data(), nv, ctx->rng);
                generate_video_noise(nz_a.data(), na, ctx->rng);
                for (size_t k = keep; k < nv; k++) {
                    const float x0 = xv[k] - s * dv[k];
                    xv[k] = (1.0f - sn) * x0 + sn * nz_v[k];
                }
                for (size_t k = 0; k < na; k++) {
                    const float x0 = xa[k] - s * da[k];
                    xa[k] = (1.0f - sn) * x0 + sn * nz_a[k];
                }
            } else {
                for (size_t k = keep; k < nv; k++) { xv[k] -= dt * dv[k]; }
                for (size_t k = 0; k < na; k++) { xa[k] -= dt * da[k]; }
            }
            if (kf_active) {
                // The exclusion, generalised: the reference slices conditioned
                // tokens out of the scheduler step and stitches them back; for
                // arbitrary positions restoring the clean latent after the
                // update is the same arithmetic, and after the LAST step it is
                // what keeps the keyframes in the decoded clip.
                for (const auto & kp : kf_pins) {
                    memcpy(xv + (size_t) kp.lf * vf_stride, kp.data.data(),
                           kp.data.size() * sizeof(float));
                }
            }

            // LTX-2.5 denoises every frame of a segment at once, so there is no
            // per-frame progress; the frame counters carry the SEGMENT's span of
            // the clip, and the step counter runs over the whole render so a
            // caller's progress bar does not restart at every segment.
            if (ctx->progress_callback) {
                ctx->progress_callback(
                    // Frames COMPLETE once this segment lands, not the span it
                    // covers: `filled_v` latent frames are already joined and
                    // this segment adds `LF_seg - skip` more. Using
                    // `filled_v + LF_seg` counted the conditioned head twice and
                    // overshot by OV*Tc = 32 frames per segment.
                    (int) std::min<int64_t>(
                        num_frames,
                        ((filled_v + (seg == 0 ? LF_seg : adv)) - 1) * Tc + 1),
                    num_frames, seg * steps + i + 1, steps * n_segments,
                    ctx->progress_callback_user_data);
            }
        }
        // Record request-scoped TaylorSeer telemetry for this segment and free state.
        if (seg == 0) {
            ctx->last_taylor_telemetry = { 0, 0, 0, 1.0f };
        }
        if (taylor_st) {
            const struct ltx2_taylor_telemetry seg_tel = ltx2_taylor_state_telemetry(taylor_st);
            ctx->last_taylor_telemetry.n_steps            += seg_tel.n_steps;
            ctx->last_taylor_telemetry.steps_computed     += seg_tel.steps_computed;
            ctx->last_taylor_telemetry.steps_extrapolated += seg_tel.steps_extrapolated;
            ltx2_taylor_state_free(taylor_st);
            taylor_st = nullptr;
        } else {
            ctx->last_taylor_telemetry.n_steps        += steps;
            ctx->last_taylor_telemetry.steps_computed += steps;
        }
        {
            const int tot = ctx->last_taylor_telemetry.steps_computed + ctx->last_taylor_telemetry.steps_extrapolated;
            ctx->last_taylor_telemetry.effective_speedup_est =
                (ctx->last_taylor_telemetry.steps_computed > 0 && tot > 0)
                    ? ((float) tot / (float) ctx->last_taylor_telemetry.steps_computed)
                    : 1.0f;
            ltx2_set_taylor_telemetry(m, ctx->last_taylor_telemetry);
        }
        // HOW HARD THE CONSTRAINT HAD TO PULL, measured just before it is
        // applied exactly. `seg_v`'s head is what the model produced for the
        // conditioned region on its own; `pin_v` is what that region is
        // required to be. The relative RMS between them says whether the model
        // ACCEPTED the constraint (small -- it was already heading there, so
        // the segment it built around it is coherent) or FOUGHT it (large --
        // the final pin then imposes a discontinuity the rest of the segment
        // was not built to match).
        //
        // This is the one number that distinguishes "the conditioning works" from
        // "the conditioning is overwritten at the end and the model ignored it",
        // and it costs one pass over 4 latent frames.
        // On the img2vid segment this is EXACTLY ZERO by construction -- the
        // exclusion above guarantees it -- and printing it is how that
        // guarantee becomes observable in a render log rather than only in a
        // test. A non-zero number here on segment 1 of an image render means the
        // scheduler-step exclusion has been lost.
        if (conditioned && !pin_v.empty()) {
            double num = 0.0, den = 0.0;
            const float * xv = (const float *) seg_v->data;
            for (size_t k = 0; k < pin_v.size(); k++) {
                const double d = (double) xv[k] - (double) pin_v[k];
                num += d * d;
                den += (double) pin_v[k] * pin_v[k];
            }
            fprintf(stderr, "%s: segment %d/%d conditioning residual: the model's own output over "
                            "the pinned head differs from the required latent by %.4f relative RMS "
                            "(0 = the model landed on it unaided; ~1.4 = uncorrelated)\n",
                    __func__, seg + 1, n_segments, den > 0 ? sqrt(num / den) : 0.0);
            if (ctx->ltx2_last_cond_residual < 0.0f) {
                ctx->ltx2_last_cond_residual = (float) (den > 0 ? sqrt(num / den) : 0.0);
            }
        }
        // NOT APPLIED, AND WHY THE CALL IS GONE RATHER THAN KEPT "for exactness".
        //
        // `apply_pin(0.0f)` would set the head back to `pin_v` exactly. It is a
        // no-op on anything observable: the head is `[0, OV)` and the join below
        // copies from `skip_v = OV` onward, so those frames are dropped, and the
        // tail handed to the next segment is `[LF_seg - OV, LF_seg)`, which the
        // pin never touches. Head and tail are disjoint for EVERY accepted
        // overlap, not just the default: ltx2_long_segment_overlap bounds OV at
        // LF_seg/2, which is exactly OV <= adv. Do not re-derive that here.
        // Writing it would only have made the residual measured just above
        // unreadable on a re-run. The constraint that does the work is the
        // re-noised pin applied before EVERY model call, not a final overwrite.

        // ---- join ----------------------------------------------------------
        //
        // The conditioned head is a copy of latents already in the accumulator,
        // so it is dropped rather than written twice.
        // cond_carry, NOT `conditioned`: segment 0's pinned image frame is
        // frame 0 of the clip and must be kept, where a carry-forward head is a
        // duplicate of latents already in the accumulator and must not be
        // written twice.
        // The carried head of a CONTINUED render's first segment is kept in the
        // joined latent (the VAE decodes it as context and its pixels are
        // trimmed below); only an intra-render join drops it.
        const int64_t skip_v = (seg > 0) ? OV  : 0;
        const int64_t skip_a = (seg > 0) ? OVa : 0;
        const int64_t take_v = std::min<int64_t>(LF_seg - skip_v, LF - filled_v);
        const int64_t take_a = std::min<int64_t>(LA_seg - skip_a, LA - filled_a);
        if (take_v > 0) {
            memcpy((float *) vlat->data + filled_v * vf_stride,
                   (const float *) seg_v->data + skip_v * vf_stride,
                   (size_t) take_v * vf_stride * sizeof(float));
            filled_v += take_v;
        }
        if (take_a > 0) {
            memcpy((float *) alat->data + filled_a * af_stride,
                   (const float *) seg_a->data + skip_a * af_stride,
                   (size_t) take_a * af_stride * sizeof(float));
            filled_a += take_a;
        }

        if (n_segments > 1) {
            fprintf(stderr, "%s: segment %d/%d done: %lld/%d video latent frames, "
                            "%lld/%d audio latents\n",
                    __func__, seg + 1, n_segments, (long long) filled_v, LF,
                    (long long) filled_a, LA);
        }

        // A GPU ring reset force-signals the killed dispatch's fence, so the
        // segment above completed "successfully" with a latent that is partly
        // whatever was in the buffer beforehand. Nothing downstream can tell.
        // Check per segment, not just per render: a 15-segment clip is four
        // hours, and there is no reason to spend the last three producing a
        // result that is already known to be wrong.
        {
            uint64_t n_rst = 0;
            char why[1024];
            if (llama_gpu_reset_window_tripped(&seg_reset_w, &n_rst, why, sizeof(why))) {
                fprintf(stderr, "%s: segment %d/%d -- %s\n", __func__, seg + 1, n_segments, why);
                ggml_free(gctx);
                return nullptr;
            }
        }
        llama_gpu_reset_window_open(&seg_reset_w);

        // The tail this segment hands to the next one.
        if (seg + 1 < n_segments) {
            pin_v.assign((const float *) seg_v->data + (int64_t) (LF_seg - OV) * vf_stride,
                         (const float *) seg_v->data + (int64_t) LF_seg * vf_stride);
            pin_a.assign((const float *) seg_a->data + (int64_t) (LA_seg - OVa) * af_stride,
                         (const float *) seg_a->data + (int64_t) LA_seg * af_stride);
        }
    }

    // THE JOIN MUST HAVE FILLED THE CLIP. A short fill is a segment-plan
    // arithmetic error, and it would otherwise reach the decoder as a latent
    // whose tail is the zeros ggml handed out -- which decodes to plausible
    // frames, not to an error.
    // Keep this render's tail for a `continue` request (see carry_* on the ctx).
    {
        const int OVa_keep = segmented ? OVa : (continued ? OVa : [&]() {
            if (a_den <= 0 || a_num % a_den != 0) { return 0; }
            const double seg_sec_c = (double) (Tc * (LF_seg_want - 1) + 1) / (double) fps;
            const int o = (int) ltx2_audio_latent_frames_for(avae, seg_sec_c) - (int) (a_num / a_den);
            return (o < 0 || o > LA) ? 0 : o;
        }());
        if (LF >= OV && OV > 0) {
            ctx->carry_v.assign((const float *) vlat->data + (int64_t) (LF - OV) * vf_stride,
                                (const float *) vlat->data + (int64_t) LF * vf_stride);
            if (OVa_keep > 0 && LA >= OVa_keep) {
                ctx->carry_a.assign((const float *) alat->data + (int64_t) (LA - OVa_keep) * af_stride,
                                    (const float *) alat->data + (int64_t) LA * af_stride);
            } else {
                ctx->carry_a.clear();
            }
            ctx->carry_ov = OV; ctx->carry_ova = ctx->carry_a.empty() ? 0 : OVa_keep;
            ctx->carry_lw = LW; ctx->carry_lh = LH; ctx->carry_c = c->in_channels;
            ctx->carry_af = (int) af_stride;
            ctx->carry_w = width; ctx->carry_h = height; ctx->carry_fps = fps;
        } else {
            ctx->carry_v.clear(); ctx->carry_a.clear(); ctx->carry_ov = 0; ctx->carry_ova = 0;
        }
    }
    if (filled_v != LF || filled_a != LA) {
        fprintf(stderr, "%s: the segment plan filled %lld/%d video latent frames and %lld/%d audio "
                        "latents. An unfilled tail decodes to plausible-looking frames from zeros, "
                        "so this is refused rather than shipped.\n",
                __func__, (long long) filled_v, LF, (long long) filled_a, LA);
        ggml_free(gctx);
        return nullptr;
    }

    // THE SCALE OF WHAT CAME OUT. The loop ends in the transformer's NORMALISED
    // (z) space, so this rms is directly comparable to the rms of a real
    // encoded latent normalised the same way -- 1.0810 for the 7c reference
    // clip. It is one line and it is the only place the number is observable
    // without re-running a three-hour render, which is exactly why it is here
    // rather than behind a probe.
    {
        double sv = 0.0, sa = 0.0;
        const size_t tv = (size_t) ggml_nelements(vlat), ta = (size_t) ggml_nelements(alat);
        const float * xv = (const float *) vlat->data;
        const float * xa = (const float *) alat->data;
        for (size_t k = 0; k < tv; k++) { sv += (double) xv[k] * xv[k]; }
        for (size_t k = 0; k < ta; k++) { sa += (double) xa[k] * xa[k]; }
        fprintf(stderr, "%s: final z-latent rms: video %.4f (real-latent reference 1.0810), "
                        "audio %.4f\n",
                __func__, tv ? sqrt(sv / (double) tv) : 0.0, ta ? sqrt(sa / (double) ta) : 0.0);
    }

    // ---- decode ------------------------------------------------------------
    //
    // Both decoders REQUIRE the latent space to be declared and refuse to guess
    // (see ltx2_vae_set_latent_space): the denoise loop ends in the normalised
    // space the transformer works in, so that is what is declared, and the
    // decoders apply z*std + mean themselves.
    if (!ltx2_vae_set_latent_space(vvae, LTX2_LATENT_NORMALIZED) ||
        !ltx2_vae_set_fps(vvae, fps) ||
        !ltx2_audio_set_latent_space(avae, LTX2_LATENT_NORMALIZED) ||
        !ltx2_audio_set_bandwidth_extension(avae, 1)) {
        fprintf(stderr, "%s: a decoder precondition was refused\n", __func__);
        ggml_free(gctx);
        return nullptr;
    }

    prof.lap("denoise: host latent math");

    // ---- latent capture / injection, for controlled decoder A/Bs -----------
    //
    // A decoder numerics change can only be judged on a pair that differs ONLY
    // by the decoder. Rendering twice does not give that: the denoise upstream
    // is its own variable. So the joined latent can be written out here and fed
    // back in on a later run, and the two decodes then share a bit-identical
    // input on real photographic content. Both env-gated; unset, this is inert.
    if (const char * lp = getenv("LLAMA_LTX2_LOAD_LATENT")) {
        FILE * fp = fopen(lp, "rb");
        if (fp) {
            int64_t ne[4] = {0,0,0,0};
            if (fread(ne, sizeof(int64_t), 4, fp) == 4 &&
                ne[0] == vlat->ne[0] && ne[1] == vlat->ne[1] &&
                ne[2] == vlat->ne[2] && ne[3] == vlat->ne[3]) {
                const size_t nb = ggml_nbytes(vlat);
                if (fread(vlat->data, 1, nb, fp) == nb) {
                    fprintf(stderr, "%s: LOADED video latent [%lld,%lld,%lld,%lld] from %s -- the "
                                    "denoise above is discarded; this run is a decode of that "
                                    "latent\n", __func__,
                            (long long) ne[0], (long long) ne[1], (long long) ne[2],
                            (long long) ne[3], lp);
                } else {
                    fprintf(stderr, "%s: short read on %s; keeping the denoised latent\n", __func__, lp);
                }
            } else {
                fprintf(stderr, "%s: %s does not match this render's latent shape "
                                "[%lld,%lld,%lld,%lld]; keeping the denoised latent\n", __func__, lp,
                        (long long) vlat->ne[0], (long long) vlat->ne[1],
                        (long long) vlat->ne[2], (long long) vlat->ne[3]);
            }
            fclose(fp);
        }
    }
    if (const char * dp = getenv("LLAMA_LTX2_DUMP_LATENT")) {
        FILE * fp = fopen(dp, "wb");
        if (fp) {
            const int64_t ne[4] = { vlat->ne[0], vlat->ne[1], vlat->ne[2], vlat->ne[3] };
            fwrite(ne, sizeof(int64_t), 4, fp);
            fwrite(vlat->data, 1, ggml_nbytes(vlat), fp);
            fclose(fp);
            fprintf(stderr, "%s: dumped video latent [%lld,%lld,%lld,%lld] (%zu bytes) to %s\n",
                    __func__, (long long) ne[0], (long long) ne[1], (long long) ne[2],
                    (long long) ne[3], ggml_nbytes(vlat), dp);
        }
    }

    // MAKE ROOM FOR THE DECODE. After the first render the streamed text
    // encoder (24.3 GiB on the CUDA host) stays device-resident and the decode
    // slab (12.5 GiB at 768x512) no longer fits beside the DiT, so every later
    // decode fell back to the host (296 s for 120 frames against ~4 s on the
    // device, measured 2026-09-15). The encoder is finished for this render;
    // release it when the slab would not fit, and let the next encode stream it
    // back. Asked of the decoder itself (the same slab size admission used).
    {
        struct ltx2_vae * dv = ltx2_video_vae_of(m);
        if (dv && ltx2_vae_decode_would_run_on_device(dv)) {
            size_t slab = 0;
            const int64_t Ts = ltx2_vae_decode_slab_latent_frames(dv, LF);
            ggml_backend_dev_t dev = ltx2_pick_device();
            size_t dfree = 0, dtotal = 0;
            if (dev) { ggml_backend_dev_memory(dev, &dfree, &dtotal); }
            if (dtotal > 0 && ltx2_vae_decode_slab_bytes(dv, LW, LH, Ts, &slab) &&
                slab + (size_t) 1024 * 1024 * 1024 > dfree) {
                fprintf(stderr, "%s: the decode slab needs %.1f GiB and the device has %.1f GiB free; "
                                "releasing the text encoder before decoding\n", __func__,
                        (double) slab / (1024.0 * 1024.0 * 1024.0), (double) dfree / (1024.0 * 1024.0 * 1024.0));
                ltx2_encoder_release_device(m);
            }
        }
    }
    struct llama_video * lvid = nullptr;
    if (!ltx2_decode_video(m, vlat, &lvid) || !lvid) {
        fprintf(stderr, "%s: ltx2_decode_video failed\n", __func__);
        ggml_free(gctx);
        return nullptr;
    }

    prof.lap("video VAE decode");

    // Raw decoded frames, for the same controlled A/B as the latent capture
    // above. PPM, because the point is to compare the DECODER's bytes and x264
    // would put its own quantisation between the two legs.
    if (const char * fpfx = getenv("LLAMA_LTX2_DUMP_FRAMES")) {
        const char * wl = getenv("LLAMA_LTX2_DUMP_FRAME_LIST");
        std::string list = wl && wl[0] ? wl : "12";
        size_t pos = 0;
        while (pos <= list.size()) {
            const size_t c = list.find(',', pos);
            const std::string tok = list.substr(pos, c == std::string::npos ? std::string::npos : c - pos);
            const int fi = atoi(tok.c_str());
            if (fi >= 0 && fi < lvid->num_frames && lvid->frames[fi].data) {
                const struct llama_image * im = &lvid->frames[fi];
                char path[1024];
                snprintf(path, sizeof(path), "%s_f%d.ppm", fpfx, fi);
                FILE * fp = fopen(path, "wb");
                if (fp) {
                    fprintf(fp, "P6\n%d %d\n255\n", im->width, im->height);
                    for (int y = 0; y < im->height; y++) {
                        for (int x = 0; x < im->width; x++) {
                            const unsigned char * px =
                                im->data + ((size_t) y * im->width + x) * im->channels;
                            const unsigned char rgb[3] = {
                                px[0],
                                im->channels > 1 ? px[1] : px[0],
                                im->channels > 2 ? px[2] : px[0] };
                            fwrite(rgb, 1, 3, fp);
                        }
                    }
                    fclose(fp);
                    fprintf(stderr, "%s: dumped frame %d (%dx%d) to %s\n",
                            __func__, fi, im->width, im->height, path);
                }
            }
            if (c == std::string::npos) { break; }
            pos = c + 1;
        }
        // Whole-decode checksum, so the A/B has a number over ALL frames and not
        // only the two that were written out.
        {
            unsigned long long sum = 0; size_t nb = 0;
            for (int f = 0; f < lvid->num_frames; f++) {
                const struct llama_image * im = &lvid->frames[f];
                if (!im->data) { continue; }
                const size_t n = (size_t) im->width * im->height * im->channels;
                for (size_t i = 0; i < n; i++) { sum = sum * 1099511628211ull ^ im->data[i]; }
                nb += n;
            }
            fprintf(stderr, "%s: decode fingerprint over %d frames, %zu bytes: %016llx\n",
                    __func__, lvid->num_frames, nb, sum);
        }
    }

    struct llama_audio * aud = nullptr;
    if (!ltx2_audio_decode(avae, alat, &aud) || !aud) {
        fprintf(stderr, "%s: ltx2_audio_decode failed\n", __func__);
        ltx2_free_video(lvid);
        ggml_free(gctx);
        return nullptr;
    }
    prof.lap("audio decode chain");
    ggml_free(gctx);

    // THE DURATIONS MUST AGREE. LA was derived from the frame count, the fps and
    // the audio config; this is the check that the derivation survived the whole
    // chain. Tolerance is one video frame: the audio grid is hop/rate seconds
    // and cannot in general land exactly on a frame boundary. A factor error --
    // the failure mode that matters -- is orders of magnitude outside it.
    const double vsec = (double) lvid->num_frames / (double) (lvid->fps > 0 ? lvid->fps : fps);
    const double asec = ltx2_audio_duration(aud);
    fprintf(stderr, "%s: decoded %d frames of %dx%d (%.4f s) and %d audio frames @ %d Hz (%.4f s)\n",
            __func__, lvid->num_frames, lvid->width, lvid->height, vsec,
            aud->n_frames, aud->sample_rate, asec);
    if (fabs(vsec - asec) > 1.0 / (double) fps + 1e-6) {
        fprintf(stderr,
                "%s: the decoded video is %.4f s but the decoded audio is %.4f s (%.4f s apart, "
                "tolerance %.4f s). Refusing rather than muxing a track that drifts.\n",
                __func__, vsec, asec, fabs(vsec - asec), 1.0 / (double) fps);

        // NAME THE LIKELY CAUSE INSTEAD OF GUESSING AT A COMPRESSION RATIO.
        //
        // The audio-grid case this used to describe -- one third of the valid
        // 1+8k counts landing here, 0.0450 s apart -- is FIXED, in
        // `ltx2_audio_latent_frames_for`, which is now the inverse of the mel
        // emission it feeds rather than the reference's
        // round(seconds * rate/hop/Ac). With that derivation the residual over
        // every 1+8k count to 2881 is at most 0.0183 s, well inside one frame,
        // so anything reaching this branch is NOT that case and the old
        // "try a neighbouring frame count" advice would be actively wrong.
        //
        // What is left for this check to catch is what it was written for: a
        // factor error, or a change to one of the two grids that was not
        // carried through to the other. Both are orders of magnitude outside
        // the tolerance, so report the arithmetic and let it be read.
        {
            const int Ac = ltx2_audio_temporal_compression(avae);
            fprintf(stderr,
                    "%s: the audio length derivation is latents = round((seconds*%d/%d + %d)/%d) "
                    "-> mel = %d*latents - %d -> samples = mel*%d at %d Hz. Video is %d frames at "
                    "%d fps with VAE temporal compression %d. A gap this large is a factor error "
                    "or a grid change that reached one track and not the other, not rounding: the "
                    "derivation's own worst rounding residual is 0.0183 s.\n",
                    __func__, ac->sample_rate, ac->hop_length, Ac - 1, Ac, Ac, Ac - 1,
                    ac->hop_length, ac->sample_rate, lvid->num_frames, fps,
                    vc->temporal_compression);
        }
        ltx2_free_video(lvid);
        ltx2_free_audio(aud);
        return nullptr;
    }

    if (lvid->num_frames != px_total) {
        fprintf(stderr, "%s: asked for %d frames and the VAE produced %d\n",
                __func__, px_total, lvid->num_frames);
        ltx2_free_video(lvid);
        ltx2_free_audio(aud);
        return nullptr;
    }
    if (trim_px > 0) {
        // Drop the carried span: those pixel frames are the previous clip's
        // last frames, decoded again here as context. Video first...
        for (int i = 0; i < trim_px; i++) {
            free(lvid->frames[i].data);
            lvid->frames[i].data = nullptr;
        }
        for (int i = trim_px; i < lvid->num_frames; i++) {
            lvid->frames[i - trim_px] = lvid->frames[i];
            lvid->frames[i].data = nullptr;
        }
        lvid->num_frames -= trim_px;
        // ...then the same span of audio.
        if (aud && aud->samples && aud->n_channels > 0) {
            const int64_t drop = (int64_t) llround((double) trim_px / (double) fps * (double) aud->sample_rate);
            if (drop > 0 && drop < aud->n_frames) {
                const size_t keep = (size_t) (aud->n_frames - drop) * (size_t) aud->n_channels;
                memmove(aud->samples, aud->samples + (size_t) drop * aud->n_channels, keep * sizeof(float));
                aud->n_frames -= (int) drop;
            }
        }
        if (lvid->num_frames != num_frames) {
            fprintf(stderr, "%s: after trimming the %d carried frames the clip holds %d, asked %d\n",
                    __func__, trim_px, lvid->num_frames, num_frames);
            ltx2_free_video(lvid); ltx2_free_audio(aud); return nullptr;
        }
        fprintf(stderr, "%s: continued clip: trimmed %d carried frames, delivering %d\n",
                __func__, trim_px, lvid->num_frames);
    }
    // ---- repack into the pipeline's allocator ------------------------------
    //
    // llama-ltx2 allocates its llama_video with calloc and its frame
    // ARRAY with malloc; llama_video_diffusion_free_video -- which is what
    // the server calls -- uses delete and delete[]. Handing the caller the
    // ltx2-allocated object would be a free()/delete[] mismatch: undefined
    // behaviour that happens to work on glibc most of the time, which is the
    // worst kind. The per-frame PIXEL buffers are compatible (both malloc, and
    // llama_image_free is stbi_image_free == free), so those pointers are
    // MOVED rather than copied, and nulled on the source so the shell free
    // below does not take them with it.
    struct llama_video * out = new (std::nothrow) llama_video();
    if (!out) { ltx2_free_video(lvid); ltx2_free_audio(aud); return nullptr; }
    out->num_frames = lvid->num_frames;
    out->width = lvid->width;
    out->height = lvid->height;
    out->fps = lvid->fps;
    out->frames = new (std::nothrow) llama_image[lvid->num_frames];
    if (!out->frames) {
        delete out;
        ltx2_free_video(lvid);
        ltx2_free_audio(aud);
        return nullptr;
    }
    for (int i = 0; i < lvid->num_frames; i++) {
        out->frames[i] = lvid->frames[i];
        lvid->frames[i].data = nullptr;
    }
    ltx2_free_video(lvid);

    // The audio rides on the context: txt2vid's signature returns only a video,
    // and the server picks the track up with
    // llama_video_diffusion_take_audio_wav_base64.
    if (ctx->ltx2_audio) { ltx2_free_audio(ctx->ltx2_audio); }
    ctx->ltx2_audio = aud;
    prof.lap("frame handover");
    prof.report(__func__);
    return out;
}

bool llama_video_diffusion_peek_audio(
    struct llama_video_ctx * ctx,
    const float ** samples,
    int * n_frames,
    int * n_channels,
    int * sample_rate
) {
    if (!ctx || !ctx->ltx2_audio) { return false; }
    const struct llama_audio * a = ctx->ltx2_audio;
    if (!a->samples) { return false; }
    if (samples)     { *samples     = a->samples; }
    if (n_frames)    { *n_frames    = a->n_frames; }
    if (n_channels)  { *n_channels  = a->n_channels; }
    if (sample_rate) { *sample_rate = a->sample_rate; }
    return true;
}

char * llama_video_diffusion_take_audio_wav_base64(
    struct llama_video_ctx * ctx,
    int * sample_rate
) {
    if (sample_rate) { *sample_rate = 0; }
    if (!ctx || !ctx->ltx2_audio) { return nullptr; }
    struct llama_audio * a = ctx->ltx2_audio;
    ctx->ltx2_audio = nullptr;                 // taken -- see the header
    char * b64 = ltx2_audio_to_wav_base64(a);
    if (sample_rate) { *sample_rate = a->sample_rate; }
    ltx2_free_audio(a);
    return b64;
}

// LTX-2.5 image-to-video.
//
// DELIBERATELY NOT ROUTED THROUGH llama_video_diffusion_img2vid, which is
// the SVD/Wan path. That function is gated to SVD and Wan and carries
// motion_bucket_id, an SVD-only knob with no LTX meaning; grafting LTX onto it
// would mean punching a hole in a model allowlist that exists to keep two
// subsystems apart, and leaving a field that is accepted and ignored. See the
// img2vid design spec §3.1.
int llama_video_diffusion_set_continue(struct llama_video_ctx * ctx, int on) {
    if (!ctx) { return -1; }
    if (on && (!ctx->ltx2 || ctx->carry_v.empty())) {
        return -2;   // nothing to continue from
    }
    ctx->continue_staged = on != 0;
    return 0;
}

int llama_video_diffusion_text_conditioning_rows(const struct llama_video_ctx * ctx) {
    if (!ctx || ctx->params.type != LLAMA_VIDEO_LTX2 || !ctx->ltx2) { return 0; }
    const struct ltx2_config * c = ltx2_config_of(ctx->ltx2);
    return c ? c->connector_max_sequence_length : 0;
}

int llama_video_diffusion_carry_frames(const struct llama_video_ctx * ctx) {
    if (!ctx || !ctx->ltx2 || ctx->carry_v.empty() || ctx->carry_ov <= 0) { return 0; }
    const struct ltx2_vae * vvae = ltx2_video_vae_of(ctx->ltx2);
    const struct ltx2_vae_config * vc = vvae ? ltx2_vae_config_of(vvae) : nullptr;
    const int Tc = vc ? vc->temporal_compression : 8;
    return 1 + (ctx->carry_ov - 1) * Tc;
}

int llama_video_diffusion_references_supported(const struct llama_video_ctx * ctx) {
    if (!ctx || ctx->params.type != LLAMA_VIDEO_LTX2 || !ctx->ltx2) { return 0; }
    return ltx2_msr_available(ctx->ltx2) ? 1 : 0;
}

int llama_video_diffusion_set_references(
        struct llama_video_ctx * ctx,
        const struct llama_image * images,
        int n_images) {
    if (!ctx) return -1;
    ctx->ref_rgb.clear(); ctx->ref_w.clear(); ctx->ref_h.clear();
    if (n_images <= 0) return 0;

    if (ctx->params.type != LLAMA_VIDEO_LTX2) {
        fprintf(stderr, "%s: references are LTX-2.5 only (this context is type %d); refusing "
                        "rather than silently ignoring them\n", __func__, (int) ctx->params.type);
        return -1;
    }
    // THE ADAPTER IS THE FEATURE. Without the MSR slot embedding there is
    // nothing to build reference tokens with, and a render that quietly ignored
    // five pictures looks exactly like a render that used them badly.
    if (!ltx2_msr_available(ctx->ltx2)) {
        fprintf(stderr, "%s: this LTX-2.5 model carries no MSR adapter, so it has no way to "
                        "read reference images. Load the model with the reference adapter "
                        "merged.\n", __func__);
        return -2;
    }
    if (n_images > LLAMA_LTX2_MAX_REFERENCES) {
        fprintf(stderr, "%s: at most %d references (got %d). The adapter was trained for "
                        "that many; more is not a larger budget, it is off-distribution.\n",
                __func__, LLAMA_LTX2_MAX_REFERENCES, n_images);
        return -1;
    }

    for (int i = 0; i < n_images; i++) {
        const struct llama_image * im = &images[i];
        if (!im->data || im->width < 8 || im->height < 8 || im->channels < 3) {
            fprintf(stderr, "%s: reference %d is empty or not RGB\n", __func__, i);
            ctx->ref_rgb.clear(); ctx->ref_w.clear(); ctx->ref_h.clear();
            return -1;
        }
        // Tight RGB8 regardless of source channel count, as keyframes are.
        std::vector<unsigned char> rgb((size_t) im->width * im->height * 3);
        for (size_t px = 0; px < (size_t) im->width * im->height; px++)
            for (int chn = 0; chn < 3; chn++)
                rgb[px * 3 + chn] = im->data[px * im->channels + chn];
        ctx->ref_rgb.push_back(std::move(rgb));
        ctx->ref_w.push_back(im->width);
        ctx->ref_h.push_back(im->height);
    }
    fprintf(stderr, "%s: %d reference image(s) staged for the next LTX-2.5 generation\n",
            __func__, n_images);
    return 0;
}

int llama_video_diffusion_set_keyframes(
        struct llama_video_ctx * ctx,
        const struct llama_image * images,
        const int * pixel_frames,
        int n_images) {
    if (!ctx) return -1;
    ctx->kf_rgb.clear(); ctx->kf_w.clear(); ctx->kf_h.clear(); ctx->kf_frame.clear();
    if (n_images <= 0) return 0;
    if (ctx->params.type != LLAMA_VIDEO_LTX2) {
        fprintf(stderr, "%s: keyframes are LTX-2.5 only (this context is type %d); refusing "
                        "rather than silently ignoring them\n", __func__, (int) ctx->params.type);
        return -1;
    }
    // THE CEILING IS THE LATENT TIMELINE, NOT A CONSTANT.
    //
    // Each keyframe becomes one latent frame of conditioning tokens appended to
    // two latents, so the cost is linear and the arena sizing is derived from
    // this count. What actually bounds it is the clip: two keyframes cannot
    // share a latent slot (checked per frame below and at render time), so a
    // render can carry at most one per latent frame. LLAMA_LTX2_MAX_KEYFRAMES
    // is the safety rail above that, not the rule.
    if (n_images > LLAMA_LTX2_MAX_KEYFRAMES) {
        fprintf(stderr,
                "%s: at most %d keyframes (got %d). Each one appends a latent frame of "
                "conditioning tokens to two latents; beyond this the working arena is "
                "larger than the render it serves.\n",
                __func__, LLAMA_LTX2_MAX_KEYFRAMES, n_images);
        return -1;
    }
    for (int i = 0; i < n_images; i++) {
        const struct llama_image * im = &images[i];
        if (!im->data || im->width < 8 || im->height < 8 || im->channels < 3) {
            fprintf(stderr, "%s: keyframe %d is empty or not RGB\n", __func__, i);
            ctx->kf_rgb.clear(); ctx->kf_w.clear(); ctx->kf_h.clear(); ctx->kf_frame.clear();
            return -1;
        }
        if (pixel_frames[i] < 0) {
            fprintf(stderr, "%s: keyframe %d has negative frame %d\n", __func__, i, pixel_frames[i]);
            ctx->kf_rgb.clear(); ctx->kf_w.clear(); ctx->kf_h.clear(); ctx->kf_frame.clear();
            return -1;
        }
        // Copy as tight RGB8 regardless of source channel count.
        std::vector<unsigned char> rgb((size_t) im->width * im->height * 3);
        for (size_t px = 0; px < (size_t) im->width * im->height; px++)
            for (int chn = 0; chn < 3; chn++)
                rgb[px * 3 + chn] = im->data[px * im->channels + chn];
        ctx->kf_rgb.push_back(std::move(rgb));
        ctx->kf_w.push_back(im->width);
        ctx->kf_h.push_back(im->height);
        ctx->kf_frame.push_back(pixel_frames[i]);
    }
    fprintf(stderr, "%s: %d keyframe(s) staged for the next LTX-2.5 generation\n",
            __func__, n_images);
    return 0;
}

struct llama_video * llama_video_diffusion_ltx2_img2vid(
    struct llama_video_ctx * ctx,
    const char * prompt,
    const unsigned char * image_rgb,
    int image_width,
    int image_height,
    int num_frames,
    int steps,
    float cfg_scale,
    const char * negative_prompt,
    int64_t seed
) {
    // CFG IS HONORED WHEN ASKED FOR. cfg_scale <= 1 (the distilled default)
    // keeps the single-branch path untouched; > 1 runs the real unconditional
    // branch inside ltx2_txt2vid -- needed for the dev/pre-trained checkpoints,
    // where cfg=1 renders ghost subjects. The cost is stated because it is
    // real: every denoise step runs the DiT twice.
    if (cfg_scale > 1.0f) {
        fprintf(stderr,
                "%s: cfg_scale=%.2f: classifier-free guidance is ON; each denoise step runs "
                "the DiT twice. The distilled checkpoint does not need this -- it matters for "
                "the dev/pre-trained checkpoints.\n",
                __func__, (double) cfg_scale);
    } else if (negative_prompt && negative_prompt[0]) {
        fprintf(stderr,
                "%s: negative prompt provided but cfg_scale=%.2f <= 1: guidance is off, so the "
                "negative prompt has no effect. Set cfg_scale > 1 to use it.\n",
                __func__, (double) cfg_scale);
    }
    if (!ctx || !prompt || !image_rgb) {
        fprintf(stderr, "%s: ctx, prompt and image_rgb are all required\n", __func__);
        return nullptr;
    }
    if (image_width < 1 || image_height < 1) {
        fprintf(stderr, "%s: degenerate image %dx%d\n", __func__, image_width, image_height);
        return nullptr;
    }
    if (ctx->params.type != LLAMA_VIDEO_LTX2 || !ctx->ltx2) {
        fprintf(stderr, "%s: this entry point is LTX-2.5 only; the SVD and Wan image path is "
                        "llama_video_diffusion_img2vid\n", __func__);
        return nullptr;
    }
    if (ctx->ltx2_audio) { ltx2_free_audio(ctx->ltx2_audio); ctx->ltx2_audio = nullptr; }
    return ltx2_txt2vid(ctx, prompt, negative_prompt, cfg_scale,
                        num_frames > 0 ? num_frames : ctx->params.num_frames,
                        steps > 0 ? steps : ctx->params.default_steps,
                        seed, image_rgb, image_width, image_height);
}

struct llama_video * llama_video_diffusion_txt2vid(
    struct llama_video_ctx * ctx,
    const char * prompt,
    const char * negative_prompt,
    int num_frames,
    int steps,
    float cfg_scale,
    int64_t seed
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

    // LTX-2.5 runs its own pipeline end to end (transformer + connectors +
    // both VAEs) and shares none of the machinery below, which is built around
    // the vae / text_encoder / unet slots this architecture does not use.
    if (ctx->params.type == LLAMA_VIDEO_LTX2) {
        if (!ctx->ltx2) {
            fprintf(stderr, "%s: this LTX-2.5 context has no model loaded\n", __func__);
            return nullptr;
        }
        // CFG IS HONORED WHEN ASKED FOR (see the image entry point for the
        // full note): <= 1 keeps the distilled single-branch path byte for
        // byte; > 1 runs the real unconditional branch for dev/pre-trained.
        if (cfg_scale > 1.0f) {
            fprintf(stderr,
                    "%s: cfg_scale=%.2f: classifier-free guidance is ON; each denoise step "
                    "runs the DiT twice.\n", __func__, (double) cfg_scale);
        } else if (negative_prompt && negative_prompt[0]) {
            fprintf(stderr,
                    "%s: negative prompt provided but cfg_scale=%.2f <= 1: guidance is off, "
                    "so the negative prompt has no effect.\n", __func__, (double) cfg_scale);
        }
        // A stale track from a previous generation must not be able to survive
        // a failure here and be served alongside the next video.
        if (ctx->ltx2_audio) { ltx2_free_audio(ctx->ltx2_audio); ctx->ltx2_audio = nullptr; }
        return ltx2_txt2vid(ctx, prompt, negative_prompt, cfg_scale,
                            num_frames > 0 ? num_frames : ctx->params.num_frames,
                            steps > 0 ? steps : ctx->params.default_steps,
                            seed, nullptr, 0, 0);
    }

    // Check model type compatibility (LTX-2.5 returned above)
    bool wan_model = is_wan_video_model(ctx->params.type);
    bool hunyuan_model = is_hunyuan_video_model(ctx->params.type);
    bool mochi_model = is_mochi_video_model(ctx->params.type);
    bool ltx_video_model = is_ltx_video_model(ctx->params.type);
    if (!wan_model && !hunyuan_model && !mochi_model && !ltx_video_model &&
        ctx->params.type != LLAMA_VIDEO_ANIMATEDIFF_SD15 &&
        ctx->params.type != LLAMA_VIDEO_ANIMATEDIFF_SDXL) {
        fprintf(stderr, "%s: txt2vid only supported for AnimateDiff, Wan, HunyuanVideo, Mochi, and LTX Video models\n", __func__);
        return nullptr;
    }

    // Apply defaults
    if (num_frames <= 0) num_frames = ctx->params.num_frames;
    if (steps <= 0) steps = ctx->params.default_steps;
    if (cfg_scale <= 0) cfg_scale = ctx->params.default_cfg_scale;

    int width = ctx->params.width;
    int height = ctx->params.height;

    // Validate dimensions against the count the CALLER asked for, in pixel
    // frames, before any latent-frame conversion below.
    if (!validate_video_dimensions(width, height, num_frames)) {
        fprintf(stderr, "%s: invalid dimensions %dx%d x %d frames\n",
                __func__, width, height, num_frames);
        return nullptr;
    }

    // ── PIXEL FRAMES IN, LATENT FRAMES DENOISED ─────────────────────────────
    //
    // `num_frames` arrives as the number of PIXEL frames the caller wants. For
    // a wan VAE with temporal upsampling the DiT works in LATENT frames, and
    // there are four times fewer of them: F latent frames decode to 1 + 4*(F-1)
    // pixel frames. Everything below -- create_noise, the arena sizing, the
    // DiT's 3D RoPE extent, the denoise loop -- is in latent frames from here,
    // and the decode converts back.
    //
    // This is what the pipeline got wrong: it allocated one latent frame per
    // requested pixel frame, i.e. it pretended the temporal compression was 1,
    // and then decoded each latent frame as an independent T=1 clip.
    //
    // A count off the 1 + 4*(F-1) grid is REFUSED, never rounded, for the same
    // reason LTX-2.5 refuses one: a clip of a different length than was asked
    // for comes back with nothing to signal it.
    const int requested_frames = num_frames;
    const bool wan_temporal    = wan_model && ctx->vae &&
                                 llama_vae_has_temporal_upsampling(ctx->vae);
    if (wan_temporal) {
        const int latent_frames = llama_vae_latents_for_video_frames(ctx->vae, num_frames);
        if (latent_frames < 1) {
            char err[512];
            llama_video_diffusion_check_frames(ctx->params.type, WAN_TEMPORAL_COMPRESSION,
                                                    num_frames, err, sizeof(err));
            fprintf(stderr, "%s: %s\n", __func__, err);
            return nullptr;
        }
        num_frames = latent_frames;
        fprintf(stderr, "%s: wan temporal VAE: %d pixel frames -> %d latent frames "
                        "(1 + 4*(F-1))\n", __func__, requested_frames, latent_frames);
    }

    // Check if ready
    if (!ctx->scheduler) {
        fprintf(stderr, "%s: scheduler not initialized\n", __func__);
        return nullptr;
    }

    // Create GGML context for generation
    // SIZED FROM THE REQUEST, not from a constant. See
    // video_generation_ctx_init / llama_video_diffusion_pool_bytes.
    struct ggml_context * gctx = video_generation_ctx_init(
        __func__, ctx->params.type, width, height, num_frames, steps, cfg_scale > 1.0f);
    if (!gctx) {
        return nullptr;
    }

    struct llama_video * result = nullptr;

    // Set up scheduler timesteps
    if (wan_model) {
        // Wan: flow matching with shift
        llama_scheduler_set_shift(ctx->scheduler, wan_flow_shift(width, height));
    } else if (hunyuan_model) {
        // HunyuanVideo: flow matching with shift=7.0
        llama_scheduler_set_shift(ctx->scheduler, HUNYUAN_VIDEO_FLOW_SHIFT);
    } else if (mochi_model) {
        // Mochi: flow matching with no explicit shift (shift=1.0 default)
        // FlowMatchEulerDiscreteScheduler with default shift
    } else if (ltx_video_model) {
        // LTX Video: flow matching with no explicit shift (shift=1.0 default)
    }
    llama_scheduler_set_timesteps(ctx->scheduler, steps);

    // Encode prompts
    struct ggml_tensor * text_embed = nullptr;
    struct ggml_tensor * uncond_embed = nullptr;

    if (wan_model && ctx->text_encoder) {
        // Wan: T5-XXL text encoder with fixed-length padding (512 tokens)
        struct llama_text_encoder_output te_output =
            llama_text_encoder_encode_text(ctx->text_encoder, gctx, prompt);
        text_embed = te_output.last_hidden_state;

        if (!text_embed) {
            fprintf(stderr, "%s: Wan T5 prompt encoding failed\n", __func__);
            ggml_free(gctx);
            return nullptr;
        }

        int64_t n_embd = text_embed->ne[0];

        // Pad cond to fixed 512 tokens
        if (text_embed->ne[1] < WAN_TEXT_PAD_LEN) {
            struct ggml_tensor * padded = vd_new_tensor_2d(gctx, __func__, GGML_TYPE_F32, n_embd, WAN_TEXT_PAD_LEN);
            if (!padded) { ggml_free(gctx); return nullptr; }
            memset(padded->data, 0, ggml_nbytes(padded));
            memcpy(padded->data, text_embed->data, ggml_nbytes(text_embed));
            text_embed = padded;
        }

        // Encode unconditional prompt for CFG
        if (cfg_scale > 1.0f) {
            const char * neg = (negative_prompt && negative_prompt[0]) ? negative_prompt : "";
            struct llama_text_encoder_output neg_output =
                llama_text_encoder_encode_text(ctx->text_encoder, gctx, neg);
            uncond_embed = vd_new_tensor_2d(gctx, __func__, GGML_TYPE_F32, n_embd, WAN_TEXT_PAD_LEN);
            if (!uncond_embed) { ggml_free(gctx); return nullptr; }
            memset(uncond_embed->data, 0, ggml_nbytes(uncond_embed));
            if (neg_output.last_hidden_state) {
                size_t uncond_bytes = ggml_nbytes(neg_output.last_hidden_state);
                size_t max_bytes = ggml_nbytes(uncond_embed);
                memcpy(uncond_embed->data, neg_output.last_hidden_state->data,
                       uncond_bytes < max_bytes ? uncond_bytes : max_bytes);
            }
        }

        // Set num_frames on DiT context for 3D RoPE
        if (ctx->wan_dit) {
            llama_dit_set_num_frames(ctx->wan_dit, num_frames);
        }

        fprintf(stderr, "%s: Wan txt2vid: %dx%d x %d frames, %d steps, cfg=%.1f, shift=%.1f\n",
                __func__, width, height, num_frames, steps, cfg_scale, wan_flow_shift(width, height));
    } else if (hunyuan_model && ctx->text_encoder) {
        // HunyuanVideo: T5/LLaVA text encoder with fixed-length padding
        struct llama_text_encoder_output te_output =
            llama_text_encoder_encode_text(ctx->text_encoder, gctx, prompt);
        text_embed = te_output.last_hidden_state;

        if (!text_embed) {
            fprintf(stderr, "%s: HunyuanVideo text encoding failed\n", __func__);
            ggml_free(gctx);
            return nullptr;
        }

        int64_t n_embd = text_embed->ne[0];

        // Pad to fixed 512 tokens (same padding scheme as Wan)
        if (text_embed->ne[1] < WAN_TEXT_PAD_LEN) {
            struct ggml_tensor * padded = vd_new_tensor_2d(gctx, __func__, GGML_TYPE_F32, n_embd, WAN_TEXT_PAD_LEN);
            if (!padded) { ggml_free(gctx); return nullptr; }
            memset(padded->data, 0, ggml_nbytes(padded));
            memcpy(padded->data, text_embed->data, ggml_nbytes(text_embed));
            text_embed = padded;
        }

        // HunyuanVideo uses embedded guidance (cfg_scale=1.0), no uncond needed
        uncond_embed = nullptr;

        // Set num_frames on DiT context for 3D RoPE
        if (ctx->wan_dit) {
            llama_dit_set_num_frames(ctx->wan_dit, num_frames);
        }

        fprintf(stderr, "%s: HunyuanVideo txt2vid: %dx%d x %d frames, %d steps, guidance=%.1f, shift=%.1f\n",
                __func__, width, height, num_frames, steps, cfg_scale, HUNYUAN_VIDEO_FLOW_SHIFT);
    } else if (mochi_model && ctx->text_encoder) {
        // Mochi: T5-XXL text encoder with 256-token padding
        struct llama_text_encoder_output te_output =
            llama_text_encoder_encode_text(ctx->text_encoder, gctx, prompt);
        text_embed = te_output.last_hidden_state;

        if (!text_embed) {
            fprintf(stderr, "%s: Mochi T5 prompt encoding failed\n", __func__);
            ggml_free(gctx);
            return nullptr;
        }

        int64_t n_embd = text_embed->ne[0];

        // Pad cond to fixed 256 tokens (Mochi's context length)
        if (text_embed->ne[1] < MOCHI_TEXT_PAD_LEN) {
            struct ggml_tensor * padded = vd_new_tensor_2d(gctx, __func__, GGML_TYPE_F32, n_embd, MOCHI_TEXT_PAD_LEN);
            if (!padded) { ggml_free(gctx); return nullptr; }
            memset(padded->data, 0, ggml_nbytes(padded));
            memcpy(padded->data, text_embed->data, ggml_nbytes(text_embed));
            text_embed = padded;
        }

        // Mochi uses CFG — encode negative prompt for unconditional
        if (cfg_scale > 1.0f) {
            const char * neg = (negative_prompt && negative_prompt[0]) ? negative_prompt : "";
            struct llama_text_encoder_output neg_output =
                llama_text_encoder_encode_text(ctx->text_encoder, gctx, neg);
            uncond_embed = vd_new_tensor_2d(gctx, __func__, GGML_TYPE_F32, n_embd, MOCHI_TEXT_PAD_LEN);
            if (!uncond_embed) { ggml_free(gctx); return nullptr; }
            memset(uncond_embed->data, 0, ggml_nbytes(uncond_embed));
            if (neg_output.last_hidden_state) {
                size_t uncond_bytes = ggml_nbytes(neg_output.last_hidden_state);
                size_t max_bytes = ggml_nbytes(uncond_embed);
                memcpy(uncond_embed->data, neg_output.last_hidden_state->data,
                       uncond_bytes < max_bytes ? uncond_bytes : max_bytes);
            }
        }

        // Set num_frames on DiT context for 3D RoPE
        if (ctx->wan_dit) {
            llama_dit_set_num_frames(ctx->wan_dit, num_frames);
        }

        fprintf(stderr, "%s: Mochi txt2vid: %dx%d x %d frames, %d steps, cfg=%.1f\n",
                __func__, width, height, num_frames, steps, cfg_scale);
    } else if (ltx_video_model && ctx->text_encoder) {
        // LTX Video: T5-XXL text encoding with variable-length padding
        struct llama_text_encoder_output te_output =
            llama_text_encoder_encode_text(ctx->text_encoder, gctx, prompt);
        text_embed = te_output.last_hidden_state;

        if (!text_embed) {
            fprintf(stderr, "%s: LTX Video T5 prompt encoding failed\n", __func__);
            ggml_free(gctx);
            return nullptr;
        }

        if (cfg_scale > 1.0f) {
            const char * neg = (negative_prompt && negative_prompt[0]) ? negative_prompt : "";
            struct llama_text_encoder_output neg_output =
                llama_text_encoder_encode_text(ctx->text_encoder, gctx, neg);
            uncond_embed = neg_output.last_hidden_state;

            // Pad cond and uncond to same length (variable-length padding like PixArt)
            int64_t n_embd = text_embed->ne[0];
            int64_t cond_len = text_embed->ne[1];
            int64_t uncond_len = uncond_embed ? uncond_embed->ne[1] : 0;
            int64_t max_len = std::max(cond_len, uncond_len);

            if (cond_len < max_len) {
                struct ggml_tensor * padded = vd_new_tensor_2d(gctx, __func__, GGML_TYPE_F32, n_embd, max_len);
                if (!padded) { ggml_free(gctx); return nullptr; }
                memset(padded->data, 0, ggml_nbytes(padded));
                memcpy(padded->data, text_embed->data, ggml_nbytes(text_embed));
                text_embed = padded;
            }
            if (uncond_embed && uncond_len < max_len) {
                struct ggml_tensor * padded = vd_new_tensor_2d(gctx, __func__, GGML_TYPE_F32, n_embd, max_len);
                if (!padded) { ggml_free(gctx); return nullptr; }
                memset(padded->data, 0, ggml_nbytes(padded));
                memcpy(padded->data, uncond_embed->data, ggml_nbytes(uncond_embed));
                uncond_embed = padded;
            }
        }

        // Set num_frames for 3D RoPE
        if (ctx->wan_dit) {
            llama_dit_set_num_frames(ctx->wan_dit, num_frames);
        }

        fprintf(stderr, "%s: LTX Video txt2vid: %dx%d x %d frames, %d steps, cfg=%.1f\n",
                __func__, width, height, num_frames, steps, cfg_scale);
    } else if (ctx->text_encoder) {
        // AnimateDiff: use CLIP text embedding for all frames
        int hidden_size = llama_text_encoder_get_hidden_size(ctx->text_encoder);
        int max_seq = llama_text_encoder_get_max_position(ctx->text_encoder);
        text_embed = vd_new_tensor_2d(gctx, __func__, GGML_TYPE_F32, hidden_size, max_seq);
        if (!text_embed) { ggml_free(gctx); return nullptr; }
        memset(text_embed->data, 0, ggml_nbytes(text_embed));

        uncond_embed = vd_new_tensor_2d(gctx, __func__, GGML_TYPE_F32, hidden_size, max_seq);
        if (!uncond_embed) { ggml_free(gctx); return nullptr; }
        memset(uncond_embed->data, 0, ggml_nbytes(uncond_embed));

        fprintf(stderr, "%s: WARNING: this model's prompt is NOT encoded -- both CLIP "
                        "contexts are zeroed, so the render ignores the prompt entirely "
                        "(filed defect; CFG collapses since cond == uncond)\n", __func__);

        // ── DEFECT, FILED NOT FIXED: THE PROMPT IS NEVER ENCODED HERE ────────
        //
        // The two CLIP context tensors above are allocated and memset to ZERO,
        // and that is the whole of the AnimateDiff text path: `prompt` is
        // accepted, logged, and discarded. SD1.5's U-Net therefore runs with an
        // all-zero cross-attention context -- far outside anything it was
        // trained on -- and, because cond and uncond are both zero and hence
        // identical, CFG collapses to `uncond + s*(cond - uncond) = uncond`, so
        // the guidance scale does nothing either.
        //
        // MEASURED, AnimateDiff/SD1.5 512x512, 25 steps, 2 frames:
        //   with the F1 input scaling fixed and confirmed live by the per-step
        //   trace (t=999 c_in=0.068265), frame 0 is STILL saturated colour noise
        //   at mean 123.35, stddev 99.47, range [0,255] -- identical to the
        //   pre-F1 measurement -- while the SAME three GGUFs through the image
        //   pipeline render a real scene. So this, not the input scaling, is
        //   what stands between this architecture and a usable clip.
        //
        // NOT FIXED HERE because it is not a missing call. CLIP takes
        // PRE-TOKENIZED input (`llama_text_encoder_encode_text` refuses it:
        // "only T5 encoders support text input"), and a CLIP tokenizer needs
        // vocab and merges files that `llama_video_params` has no fields
        // for and this context never loads -- the image pipeline carries a
        // `llama_clip_tokenizer` for exactly this. Wiring that through is a
        // feature, not a follow-up line, and shipping it unverified would be
        // worse than shipping it named. An attempt to call the encoder directly
        // was made and reverted: it turned a silently-wrong render into a hard
        // failure for every existing AnimateDiff caller, which is a behaviour
        // change this branch has no evidence to justify.
    }

    // Create initial noise
    struct ggml_tensor * latents = llama_video_diffusion_create_noise(
        ctx, gctx, width, height, num_frames, seed);
    if (!latents) {
        fprintf(stderr, "%s: failed to create initial noise\n", __func__);
        ggml_free(gctx);
        return nullptr;
    }

    // Scale initial noise by scheduler's init sigma
    float init_sigma = llama_scheduler_init_noise_sigma(ctx->scheduler);
    float * lat_data = (float *)latents->data;
    size_t lat_n = ggml_nelements(latents);
    for (size_t i = 0; i < lat_n; i++) {
        lat_data[i] *= init_sigma;
    }

    // ── ONE ARENA PER STEP (Phase 3) ─────────────────────────────────────────
    //
    // `gctx` used to carry every step's scratch to the end of the render, which
    // is the whole reason the pool bound had a `steps *` term and the reason a
    // 40-step Wan clip was refused. Nothing a step produces survives it: the
    // result is memcpy'd into `latents`, which lives in `gctx`. So the scratch
    // is scoped to the iteration and released by ~video_scope at the brace.
    const size_t step_arena = video_step_arena_for(ctx, latents, cfg_scale > 1.0f);

    // Denoising loop
    for (int i = 0; i < steps; i++) {
        report_video_progress(ctx, 0, num_frames, i, steps);

        int timestep = llama_scheduler_get_timestep(ctx->scheduler, i);

        video_scope step(__func__, step_arena);
        if (!step) { ggml_free(gctx); return nullptr; }

        // Get model prediction (with CFG applied)
        struct ggml_tensor * next_latents = llama_video_diffusion_denoise_step(
            ctx, step.ctx, latents, text_embed, uncond_embed, timestep, cfg_scale);

        // A FAILED STEP IS A FAILED RENDER, NOT A SKIPPED ONE. This used to be
        // `if (model_output) { ... }` with no else, so a step that could not
        // allocate left the latents un-advanced and the render returned a clip
        // silently missing part of its denoising. An honest nullptr becomes a
        // 500 with a body; a quietly wrong video does not.
        if (!next_latents) {
            fprintf(stderr, "%s: denoise step %d/%d failed; failing the render\n",
                    __func__, i + 1, steps);
            ggml_free(gctx);
            return nullptr;
        }

        // ── THE SCHEDULER WAS BEING APPLIED TWICE ────────────────────────────
        //
        // llama_video_diffusion_denoise_step is documented as returning
        // "the denoised latents", and it does: its tail runs
        // llama_scheduler_step per frame on the model's velocity and
        // returns x_{t-1}. Every one of its five call sites bound that to a
        // variable named `model_output` and ran the scheduler on it AGAIN,
        // treating x_{t-1} as if it were the velocity.
        //
        // Composing two flow-match Euler steps gives
        //     x' = x - D*(x - D*v) = (1 - D)*x + D^2*v ,  D = sigma_t - sigma_{t-1}
        // a multiplicative shrink of the noise that admits the model's
        // prediction only at D^2. The latent decays toward zero carrying almost
        // none of the denoiser's output -- the sceneless brown/olive speckle.
        //
        // Measured on wan2.1-1.3b 832x480 20 steps, step 1
        // (LLAMA_DEBUG_VIDEO_LATENT=1):
        //     |vc| 1.0554  |vu| 1.0502  |vc-vu| 0.1140  =>  CFG |v| = 1.1905
        //   what the loop then consumed as its "model output":  0.9829
        //   which is |x - D*v| at D = 0.0182 -- x_{t-1}, not v.
        // Reference loop over the same anchors holds |v| ~ 1.18 all schedule;
        // ours decayed 0.98 -> 0.37 in lock-step with |x|.
        memcpy(latents->data, next_latents->data, ggml_nbytes(latents));

        // Per-step velocity/latent trace. Off unless LLAMA_DEBUG_VIDEO_LATENT
        // is set. Wan's denoise-space latent is (raw - mean)/std, and a real clip
        // measures rms ~0.56 there (probes/wan/refvae.py on a real 9-frame clip),
        // so a trace that never leaves the initial 1.0 is a denoiser that is not
        // denoising -- the cheapest way to separate a broken schedule from a
        // broken forward without a full reference render.
        if (getenv("LLAMA_DEBUG_VIDEO_LATENT")) {
            const float * lp = (const float *) latents->data;
            size_t nel = ggml_nelements(latents);
            double ls = 0.0;
            for (size_t k = 0; k < nel; k++) { ls += (double)lp[k]*lp[k]; }
            fprintf(stderr, "%s: step %2d/%d t=%4d  |x|rms=%.4f\n",
                    __func__, i + 1, steps, timestep, sqrt(ls/nel));
        }
    }

    report_video_progress(ctx, num_frames, num_frames, steps, steps);

    // Decode latents to video frames
    // `wan_temporal` says the latents above are in LATENT frames, so the decode
    // must stream the causal cache and expand 1 -> 1 + 4*(F-1). Every other
    // architecture, and wan on a VAE without time_conv tensors, passes false and
    // takes the unchanged per-frame loop.
    result = decode_latents_impl(ctx, gctx, latents, ctx->params.fps, wan_temporal);
    if (result && result->num_frames != requested_frames) {
        // The whole point of refusing off-grid counts up front is that this
        // cannot happen. If it does, the contract has broken somewhere between
        // the conversion and the decoder, and a clip of the wrong length is
        // exactly the failure this item exists to remove.
        fprintf(stderr, "%s: decoded %d frames but %d were requested; failing the render\n",
                __func__, result->num_frames, requested_frames);
        llama_video_diffusion_free_video(result);
        result = nullptr;
    }


    ggml_free(gctx);
    return result;
}

//
// Image-to-Video generation (SVD)
//

// ── EVERY PATH THAT ENCODES PIXELS NEEDS A CAUSAL 3D ENCODER, AND THERE IS NONE
//
// `llama_vae_encode` is the 2D image encoder. On a wan checkpoint with a
// temporal VAE the DECODER is 3D and causal (llama_vae_decode_video_3d)
// and its latent space is not the 2D encoder's: a still encoded through the 2D
// path is not a valid latent frame 0 for the 3D decoder.
//
// MEASURED, not assumed. Round 3 first converted img2vid to the latent-frame
// grid on the reasoning that one still is one spatial latent and so needs no
// temporal encoder. THAT REASONING WAS WRONG, and the render that falsified it
// is the cheap one: at strength 0.20 -- five denoise steps from sigma 0.376,
// where the conditioning latent dominates and the input picture should come
// back nearly unchanged -- the output is uniform high-frequency colour noise,
// mean |diff| 80.3 against the input on 0..255, per-frame std 45-58 against the
// input's 80.6. A sound pipeline returns the picture at that strength.
//
// Two real defects were found and fixed on the way here, and both stand: the
// prompt never reached the model, and start_sigma = sigmas[0] erased the
// conditioning frame. Fixing them moved the output from unconditional blobs to
// a recognisable car and coastline, so the text path is genuinely connected --
// but colour and texture stayed corrupted, and this is why.
//
// Refused rather than served, on the same ground as vid2vid. The grid
// conversion is KEPT because it is correct and is what an encoder would need,
// not because it is sufficient.
// The same predicate as a public 400, so the server refuses at ADMISSION with
// the reason instead of letting the render fail into an opaque 500.
bool llama_video_diffusion_image_path_refused(const struct llama_video_ctx * ctx,
                                                  char * err, size_t err_size) {
    if (err && err_size > 0) { err[0] = '\0'; }
    if (!ctx || !is_wan_video_model(ctx->params.type) || !ctx->vae) { return false; }
    if (!llama_vae_has_temporal_upsampling(ctx->vae)) { return false; }
    if (err && err_size > 0) {
        snprintf(err, err_size,
                 "this model's VAE has temporal compression 4, and the image-conditioned paths "
                 "need a causal 3D VAE encoder that does not exist yet: a frame encoded through "
                 "the 2D encoder is not a valid latent for the 3D decoder. Verified by render -- "
                 "at low strength, where the input picture should come back nearly unchanged, the "
                 "output is uniform colour noise. Refused rather than returning a clip that is "
                 "wrong in a way you cannot see. Text-to-video on this model is unaffected: omit "
                 "'image'.");
    }
    return true;
}

static bool wan_temporal_encode_unsupported(const struct llama_video_ctx * ctx,
                                            const char * who) {
    if (!ctx || !is_wan_video_model(ctx->params.type) || !ctx->vae) { return false; }
    if (!llama_vae_has_temporal_upsampling(ctx->vae)) { return false; }
    fprintf(stderr,
            "%s: this wan VAE has temporal compression 4 and there is no causal 3D VAE "
            "ENCODER, so a frame encoded through the 2D encoder is not a valid latent for "
            "the 3D decoder. Verified by render: at strength 0.20, where the conditioning "
            "latent should dominate and the input picture should come back nearly unchanged, "
            "the output is uniform colour noise. Refusing rather than returning a clip that "
            "is wrong in a way you cannot see. txt2vid is unaffected and works -- it encodes "
            "no pixels.\n", who);
    return true;
}

// ── THE THIN WRAPPER THAT KEEPS THE OLD BEHAVIOUR EXACTLY ───────────────────
//
// prompt = nullptr reproduces the empty-string encode this function has always
// done, and strength = 1.0 reproduces starting at sigmas[0] with every step, so
// the SVD caller on /v1/videos/from-image is byte-identical across this change.
struct llama_video * llama_video_diffusion_img2vid(
    struct llama_video_ctx * ctx,
    const struct llama_image * init_frame,
    int num_frames,
    int steps,
    float cfg_scale,
    int64_t seed
) {
    return llama_video_diffusion_img2vid_prompted(
        ctx, init_frame, nullptr, nullptr, num_frames, steps, cfg_scale, 1.0f, seed);
}

// ── WAN IMG2VID WAS UNCONDITIONED ON BOTH AXES ──────────────────────────────
//
// Found by rendering it and LOOKING at the frames: the output was abstract
// purple/blue blobs, not a scene, while txt2vid on the same checkpoint, prompt
// and seed renders a coastal highway. Consecutive-frame statistics looked
// healthy throughout (0 identical pairs, mean abs consecutive difference 6.1 to
// 99.5) -- this fleet's rule that summary statistics find no real bug and
// human-viewed frames find them all, holding once more.
//
// TWO defects, and each alone is sufficient to produce noise:
//
//  1. NO PROMPT REACHED THE MODEL. This entry point had no prompt parameter at
//     all and encoded the EMPTY STRING ("For img2vid without explicit prompt,
//     use empty string"). The server accepted a prompt, enhanced it, and
//     returned it in `revised_prompt` -- and nothing ever handed it to the DiT.
//
//  2. THE IMAGE WAS ERASED BEFORE THE FIRST STEP. `start_sigma = sigmas[0]` is
//     the MAXIMUM sigma, so `add_noise_at_sigma` replaced the replicated init
//     latent with essentially pure noise. The comment said "full denoise from
//     step 0" and that is exactly what it did -- the conditioning frame
//     contributed nothing to the result.
//
// So it was neither text-conditioned nor image-conditioned: an unconditional
// sample from a text-to-video model, which is what blobs are.
//
// `strength` is the SDEdit fraction the vid2vid path already uses: 1.0 starts
// from full noise (the old behaviour, kept for SVD), and lower values start
// partway down the schedule so the conditioning frame survives into the result.
struct llama_video * llama_video_diffusion_img2vid_prompted(
    struct llama_video_ctx * ctx,
    const struct llama_image * init_frame,
    const char * prompt,
    const char * negative_prompt,
    int num_frames,
    int steps,
    float cfg_scale,
    float strength,
    int64_t seed
) {
    (void) negative_prompt;  // the wan branch builds a zero uncond, as txt2vid does

    if (wan_temporal_encode_unsupported(ctx, __func__)) { return nullptr; }
    // Validate inputs
    if (!ctx) {
        fprintf(stderr, "%s: context is NULL\n", __func__);
        return nullptr;
    }
    if (!init_frame || !init_frame->data) {
        fprintf(stderr, "%s: init_frame is NULL or has no data\n", __func__);
        return nullptr;
    }

    // Check model type compatibility
    bool wan_model = is_wan_video_model(ctx->params.type);
    if (!wan_model &&
        ctx->params.type != LLAMA_VIDEO_SVD &&
        ctx->params.type != LLAMA_VIDEO_SVD_XT) {
        fprintf(stderr, "%s: img2vid only supported for SVD and Wan models\n", __func__);
        return nullptr;
    }

    // Apply defaults
    if (num_frames <= 0) num_frames = ctx->params.num_frames;
    if (steps <= 0) steps = ctx->params.default_steps;
    if (cfg_scale <= 0) cfg_scale = ctx->params.default_cfg_scale;

    int width = init_frame->width;
    int height = init_frame->height;

    // Validate dimensions
    if (!validate_video_dimensions(width, height, num_frames)) {
        fprintf(stderr, "%s: invalid dimensions %dx%d x %d frames\n",
                __func__, width, height, num_frames);
        return nullptr;
    }

    // ── THE SAME LATENT-FRAME CONVERSION txt2vid DOES (review finding F3) ────
    //
    // img2vid was left on the per-frame axis in round 2, which made it
    // INCONSISTENT WITH txt2vid on the same model: identical `frames` on the
    // same checkpoint produced a clip 4x shorter in time, and the
    // architecture-wide grid check restricted it to counts it did not need.
    //
    // The conversion is the same one and for the same reason: on a wan VAE with
    // temporal upsampling the DiT works in LATENT frames, and F of them decode
    // to 1 + 4*(F-1) pixel frames.
    //
    // WHY THE REPLICATED INIT LATENT STAYS CORRECT ACROSS THE CHANGE: the
    // encode is of ONE still, producing one spatial latent with no temporal
    // extent, and the causal VAE puts latent frame 0 at pixel frame 0. So
    // replicating it across F latent frames seeds the same picture at the same
    // place in time that replicating across N pixel frames did -- the axis
    // changes, the semantics do not. This needs no temporal ENCODER, which is
    // exactly why img2vid can be converted here and vid2vid cannot (see the
    // note at llama_video_diffusion_vid2vid).
    const int requested_frames = num_frames;
    const bool wan_temporal    = wan_model && ctx->vae &&
                                 llama_vae_has_temporal_upsampling(ctx->vae);
    if (wan_temporal) {
        const int latent_frames = llama_vae_latents_for_video_frames(ctx->vae, num_frames);
        if (latent_frames < 1) {
            char err[512];
            llama_video_diffusion_check_frames(ctx->params.type, WAN_TEMPORAL_COMPRESSION,
                                                    num_frames, err, sizeof(err));
            fprintf(stderr, "%s: %s\n", __func__, err);
            return nullptr;
        }
        num_frames = latent_frames;
        fprintf(stderr, "%s: wan temporal VAE: %d pixel frames -> %d latent frames "
                        "(1 + 4*(F-1))\n", __func__, requested_frames, latent_frames);
    }

    // Check if ready
    if (!ctx->scheduler) {
        fprintf(stderr, "%s: scheduler not initialized\n", __func__);
        return nullptr;
    }

    // Create GGML context for generation
    // SIZED FROM THE REQUEST, not from a constant. See
    // video_generation_ctx_init / llama_video_diffusion_pool_bytes.
    struct ggml_context * gctx = video_generation_ctx_init(
        __func__, ctx->params.type, width, height, num_frames, steps, cfg_scale > 1.0f);
    if (!gctx) {
        return nullptr;
    }

    struct llama_video * result = nullptr;

    // Set up scheduler timesteps
    if (wan_model) {
        llama_scheduler_set_shift(ctx->scheduler, wan_flow_shift(width, height));
    }
    llama_scheduler_set_timesteps(ctx->scheduler, steps);

    if (wan_model) {
        //
        // Wan img2vid: encode init frame → 3D VAE → replicate temporal → add noise → denoise
        //
        int latent_channels = get_video_latent_channels(ctx->params.type);

        // Encode initial frame with 3D VAE
        struct ggml_tensor * img_tensor = llama_media_to_tensor(gctx, init_frame);
        if (!img_tensor) {
            fprintf(stderr, "%s: failed to convert init_frame to tensor\n", __func__);
            ggml_free(gctx);
            return nullptr;
        }

        // Normalize to [-1, 1]
        float * img_data = (float *)img_tensor->data;
        size_t img_n = ggml_nelements(img_tensor);
        for (size_t i = 0; i < img_n; i++) {
            img_data[i] = img_data[i] * 2.0f - 1.0f;
        }

        struct ggml_tensor * init_latent = llama_vae_encode(ctx->vae, gctx, img_tensor);
        if (!init_latent) {
            fprintf(stderr, "%s: VAE encode of init frame failed\n", __func__);
            ggml_free(gctx);
            return nullptr;
        }

        // Apply per-channel normalization
        int latent_width = init_latent->ne[0];
        int latent_height = init_latent->ne[1];
        int spatial = latent_width * latent_height;
        float * lat_d = (float *)init_latent->data;
        for (int c = 0; c < latent_channels && c < (int)init_latent->ne[2]; c++) {
            for (int i = 0; i < spatial; i++) {
                lat_d[c * spatial + i] = (lat_d[c * spatial + i] - WAN_LATENTS_MEAN[c]) / WAN_LATENTS_STD[c];
            }
        }

        // Create video latents [W, H, C, num_frames] by replicating init frame
        struct ggml_tensor * latents_vid = vd_new_tensor_4d(gctx, __func__, GGML_TYPE_F32,
            latent_width, latent_height, latent_channels, num_frames);
        if (!latents_vid) { ggml_free(gctx); return nullptr; }
        size_t frame_size = (size_t)latent_width * latent_height * latent_channels;

        for (int f = 0; f < num_frames; f++) {
            float * dst = (float *)latents_vid->data + f * frame_size;
            memcpy(dst, init_latent->data, frame_size * sizeof(float));
        }

        // Create noise for all frames
        struct ggml_tensor * noise = llama_video_diffusion_create_noise(
            ctx, gctx, width, height, num_frames, seed);
        if (!noise) {
            fprintf(stderr, "%s: failed to create noise\n", __func__);
            ggml_free(gctx);
            return nullptr;
        }

        // START PARTWAY DOWN THE SCHEDULE, so the conditioning frame survives.
        // strength 1.0 -> start_step 0 -> sigmas[0], which is exactly what this
        // did before and what the SVD wrapper still asks for.
        if (strength <= 0.0f || strength > 1.0f) { strength = 1.0f; }
        int n_sigmas;
        const float * sigmas = llama_scheduler_get_sigmas(ctx->scheduler, &n_sigmas);
        const int denoise_steps = std::max(1, (int) (steps * strength));
        const int start_step    = steps - denoise_steps;
        float start_sigma = (n_sigmas > start_step) ? sigmas[start_step] : 1.0f;
        llama_scheduler_add_noise_at_sigma(ctx->scheduler, latents_vid, noise, start_sigma);

        // Encode text. THE PROMPT IS ENCODED WHEN THERE IS ONE -- see the block
        // comment above; encoding "" unconditionally is what made this render
        // unconditional samples.
        struct ggml_tensor * text_embed = nullptr;
        struct ggml_tensor * uncond_embed = nullptr;

        if (ctx->text_encoder) {
            struct llama_text_encoder_output te_output =
                llama_text_encoder_encode_text(ctx->text_encoder, gctx,
                                                    (prompt && *prompt) ? prompt : "");
            text_embed = te_output.last_hidden_state;

            if (text_embed) {
                int64_t n_embd = text_embed->ne[0];
                if (text_embed->ne[1] < WAN_TEXT_PAD_LEN) {
                    struct ggml_tensor * padded = vd_new_tensor_2d(gctx, __func__, GGML_TYPE_F32, n_embd, WAN_TEXT_PAD_LEN);
                    if (!padded) { ggml_free(gctx); return nullptr; }
                    memset(padded->data, 0, ggml_nbytes(padded));
                    memcpy(padded->data, text_embed->data, ggml_nbytes(text_embed));
                    text_embed = padded;
                }

                // For img2vid, uncond = same empty embedding (no CFG on text)
                uncond_embed = vd_new_tensor_2d(gctx, __func__, GGML_TYPE_F32, n_embd, WAN_TEXT_PAD_LEN);
                if (!uncond_embed) { ggml_free(gctx); return nullptr; }
                memset(uncond_embed->data, 0, ggml_nbytes(uncond_embed));
            }
        }

        // Set num_frames on DiT context for 3D RoPE
        if (ctx->wan_dit) {
            llama_dit_set_num_frames(ctx->wan_dit, num_frames);
        }

        fprintf(stderr, "%s: Wan img2vid: %dx%d x %d frames, %d of %d steps (strength %.2f), "
                        "cfg=%.1f, sigma_start=%.4f, prompt=%s\n",
                __func__, width, height, num_frames, denoise_steps, steps, strength,
                cfg_scale, start_sigma, (prompt && *prompt) ? "yes" : "EMPTY");

        // ONE ARENA PER STEP -- see the note in txt2vid.
        const size_t step_arena = video_step_arena_for(ctx, latents_vid, cfg_scale > 1.0f);

        // Denoising loop, from start_step so `strength` means something.
        for (int i = start_step; i < steps; i++) {
            report_video_progress(ctx, 0, num_frames, i - start_step, denoise_steps);

            int timestep = llama_scheduler_get_timestep(ctx->scheduler, i);

            video_scope step(__func__, step_arena);
            if (!step) { ggml_free(gctx); return nullptr; }

            struct ggml_tensor * next_latents = llama_video_diffusion_denoise_step(
                ctx, step.ctx, latents_vid, text_embed, uncond_embed, timestep, cfg_scale);

            if (!next_latents) {
                fprintf(stderr, "%s: denoise step %d/%d failed; failing the render\n",
                        __func__, i + 1, steps);
                ggml_free(gctx);
                return nullptr;
            }

            // denoise_step already applied the scheduler; see the note at the first
            // call site. Running it again treated x_{t-1} as if it were the velocity.
            memcpy(latents_vid->data, next_latents->data, ggml_nbytes(latents_vid));
        }

        report_video_progress(ctx, num_frames, num_frames, steps, steps);

        // Decode latents to video frames
        // `wan_temporal` says the latents above are in LATENT frames, so the
        // decode streams the causal cache across them and returns
        // 1 + 4*(F-1) pixel frames -- the count the caller actually asked for.
        result = decode_latents_impl(ctx, gctx, latents_vid, ctx->params.fps, wan_temporal);
    } else {
        //
        // SVD img2vid path (original)
        //

        // Encode initial frame for SVD conditioning
        struct ggml_tensor * image_embed = llama_svd_encode_image(ctx, gctx, init_frame);

        // Create SVD conditioning
        llama_svd_create_conditioning(
            ctx, gctx,
            ctx->params.motion_bucket_id,
            ctx->params.fps,
            ctx->params.noise_aug_strength
        );

        // Create initial noise
        struct ggml_tensor * latents = llama_video_diffusion_create_noise(
            ctx, gctx, width, height, num_frames, seed);
        if (!latents) {
            fprintf(stderr, "%s: failed to create initial noise\n", __func__);
            ggml_free(gctx);
            return nullptr;
        }

        // For SVD, first frame latent is based on the encoded initial frame
        if (image_embed) {
            size_t frame_size = latents->ne[0] * latents->ne[1] * latents->ne[2];
            float * lat_data = (float *)latents->data;
            float * img_data = (float *)image_embed->data;

            float noise_aug = ctx->params.noise_aug_strength;
            for (size_t i = 0; i < frame_size && i < (size_t)ggml_nelements(image_embed); i++) {
                lat_data[i] = img_data[i] * (1.0f - noise_aug) + lat_data[i] * noise_aug;
            }
        }

        // Scale initial noise
        float init_sigma = llama_scheduler_init_noise_sigma(ctx->scheduler);
        float * lat_data = (float *)latents->data;
        size_t lat_n = ggml_nelements(latents);
        for (size_t i = 0; i < lat_n; i++) {
            lat_data[i] *= init_sigma;
        }

        // ONE ARENA PER STEP -- see the note in txt2vid. SVD's guidance scale
        // moves per step, so the arena is sized for the WIDEST case (CFG on)
        // rather than for step i's value; a per-step resize would make the peak
        // depend on the schedule for no gain.
        const size_t step_arena = video_step_arena_for(ctx, latents, true);

        // Denoising loop with dynamic CFG
        for (int i = 0; i < steps; i++) {
            report_video_progress(ctx, 0, num_frames, i, steps);

            int timestep = llama_scheduler_get_timestep(ctx->scheduler, i);

            float progress = (float)i / steps;
            float dynamic_cfg = ctx->params.max_guidance_scale -
                (ctx->params.max_guidance_scale - ctx->params.min_guidance_scale) * progress;

            video_scope step(__func__, step_arena);
            if (!step) { ggml_free(gctx); return nullptr; }

            struct ggml_tensor * next_latents = llama_video_diffusion_denoise_step(
                ctx, step.ctx, latents, image_embed, nullptr, timestep, dynamic_cfg);

            if (!next_latents) {
                fprintf(stderr, "%s: denoise step %d/%d failed; failing the render\n",
                        __func__, i + 1, steps);
                ggml_free(gctx);
                return nullptr;
            }

            // denoise_step already applied the scheduler; see the note at the first
            // call site. Running it again treated x_{t-1} as if it were the velocity.
            memcpy(latents->data, next_latents->data, ggml_nbytes(latents));
        }

        report_video_progress(ctx, num_frames, num_frames, steps, steps);

        // Decode latents to video frames
        result = llama_video_diffusion_decode_latents(ctx, gctx, latents, ctx->params.fps);
    }

    ggml_free(gctx);
    return result;
}

//
// Video-to-Video generation
//

struct llama_video * llama_video_diffusion_vid2vid(
    struct llama_video_ctx * ctx,
    const struct llama_video * init_video,
    const char * prompt,
    const char * negative_prompt,
    float strength,
    int steps,
    float cfg_scale,
    int64_t seed
) {
    (void)negative_prompt; // TODO: use for CFG uncond encoding

    // Validate inputs
    if (!ctx) {
        fprintf(stderr, "%s: context is NULL\n", __func__);
        return nullptr;
    }
    if (!init_video || !init_video->frames) {
        fprintf(stderr, "%s: init_video is NULL or has no frames\n", __func__);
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

    int width = init_video->width;
    int height = init_video->height;
    int num_frames = init_video->num_frames;

    // Validate dimensions
    if (!validate_video_dimensions(width, height, num_frames)) {
        fprintf(stderr, "%s: invalid dimensions %dx%d x %d frames\n",
                __func__, width, height, num_frames);
        return nullptr;
    }

    // ── REFUSED ON A TEMPORAL VAE, BECAUSE THE ENCODER HALF DOES NOT EXIST ──
    //
    // Review finding F3. txt2vid and img2vid were converted to latent frames
    // because neither needs to encode a CLIP: txt2vid encodes nothing, and
    // img2vid encodes one still into one spatial latent that the causal VAE
    // places at pixel frame 0.
    //
    // vid2vid does. `llama_video_diffusion_encode_frames` runs
    // `llama_vae_encode` once per frame, so N pixel frames become N latent
    // frames -- it pretends the temporal compression is 1, which is precisely
    // the defect the decode side just had. The DiT is then handed a sequence
    // four times longer than the one this checkpoint was trained on for that
    // clip duration, and the output length happens to match the input length,
    // so NOTHING SIGNALS IT.
    //
    // Fixing it needs a causal 3D VAE *encoder* with its own streaming cache --
    // the mirror of llama_vae_decode_video_3d, and comparable work. Until
    // that exists this refuses, rather than returning a clip whose temporal
    // axis is wrong by 4x in a way the caller cannot see. A wan conversion
    // WITHOUT temporal upsampling is unaffected and still runs.
    if (is_wan_video_model(ctx->params.type) && ctx->vae &&
        llama_vae_has_temporal_upsampling(ctx->vae)) {
        fprintf(stderr,
                "%s: this wan VAE has temporal compression 4, and vid2vid has no temporal "
                "encoder: encode_frames would produce one latent frame per pixel frame and "
                "hand the DiT a sequence 4x longer than the clip it represents. Refusing "
                "rather than returning a clip whose time axis is silently wrong. txt2vid and "
                "img2vid are converted and work; vid2vid needs a causal 3D VAE encoder first.\n",
                __func__);
        return nullptr;
    }

    // Create GGML context
    // SIZED FROM THE REQUEST, not from a constant. See
    // video_generation_ctx_init / llama_video_diffusion_pool_bytes.
    struct ggml_context * gctx = video_generation_ctx_init(
        __func__, ctx->params.type, width, height, num_frames, steps, cfg_scale > 1.0f);
    if (!gctx) {
        return nullptr;
    }

    struct llama_video * result = nullptr;

    // Calculate number of denoising steps based on strength
    int denoise_steps = (int)(steps * strength);
    if (denoise_steps < 1) denoise_steps = 1;

    // Set up scheduler timesteps
    llama_scheduler_set_timesteps(ctx->scheduler, steps);

    // Encode input video to latent space
    struct ggml_tensor * init_latents = llama_video_diffusion_encode_frames(
        ctx, gctx, init_video);
    if (!init_latents) {
        fprintf(stderr, "%s: failed to encode init video\n", __func__);
        ggml_free(gctx);
        return nullptr;
    }

    // Create text embeddings
    struct ggml_tensor * text_embed = nullptr;
    struct ggml_tensor * uncond_embed = nullptr;

    if (ctx->text_encoder) {
        int hidden_size = llama_text_encoder_get_hidden_size(ctx->text_encoder);
        int max_seq = llama_text_encoder_get_max_position(ctx->text_encoder);
        text_embed = vd_new_tensor_2d(gctx, __func__, GGML_TYPE_F32, hidden_size, max_seq);
        if (!text_embed) { ggml_free(gctx); return nullptr; }
        memset(text_embed->data, 0, ggml_nbytes(text_embed));

        uncond_embed = vd_new_tensor_2d(gctx, __func__, GGML_TYPE_F32, hidden_size, max_seq);
        if (!uncond_embed) { ggml_free(gctx); return nullptr; }
        memset(uncond_embed->data, 0, ggml_nbytes(uncond_embed));

        // ── SAME DEFECT AS THE TXT2VID SITE ABOVE, FILED NOT FIXED: both CLIP
        // contexts are zeroed and any caller-supplied prompt is ignored (review
        // D3: this site had the identical defect and no comment at all).
        fprintf(stderr, "%s: WARNING: this model's prompt is NOT encoded -- both CLIP "
                        "contexts are zeroed, so the render ignores the prompt entirely "
                        "(filed defect; CFG collapses since cond == uncond)\n", __func__);
    }

    // Add noise based on start timestep
    int start_step = steps - denoise_steps;
    int start_timestep = llama_scheduler_get_timestep(ctx->scheduler, start_step);

    // Create noise for vid2vid
    struct ggml_tensor * noise = vd_new_tensor_4d(gctx, __func__, GGML_TYPE_F32,
        init_latents->ne[0], init_latents->ne[1], init_latents->ne[2], init_latents->ne[3]);
    if (!noise) { ggml_free(gctx); return nullptr; }

    if (seed < 0) {
        std::random_device rd;
        seed = rd();
    }
    ctx->rng.seed((uint64_t)seed);
    generate_video_noise((float *)noise->data, ggml_nelements(noise), ctx->rng);

    // Create working latents copy
    struct ggml_tensor * latents = vd_new_tensor_4d(gctx, __func__, GGML_TYPE_F32,
        init_latents->ne[0], init_latents->ne[1], init_latents->ne[2], init_latents->ne[3]);
    if (!latents) { ggml_free(gctx); return nullptr; }
    memcpy(latents->data, init_latents->data, ggml_nbytes(init_latents));

    // Add noise at the start timestep (per frame)
    size_t frame_size = latents->ne[0] * latents->ne[1] * latents->ne[2];
    for (int f = 0; f < num_frames; f++) {
        struct ggml_tensor * frame_latent = vd_new_tensor_3d(gctx, __func__, GGML_TYPE_F32,
            latents->ne[0], latents->ne[1], latents->ne[2]);
        if (!frame_latent) { ggml_free(gctx); return nullptr; }
        struct ggml_tensor * frame_noise = vd_new_tensor_3d(gctx, __func__, GGML_TYPE_F32,
            latents->ne[0], latents->ne[1], latents->ne[2]);
        if (!frame_noise) { ggml_free(gctx); return nullptr; }

        float * lat_src = (float *)latents->data + f * frame_size;
        float * noise_src = (float *)noise->data + f * frame_size;
        memcpy(frame_latent->data, lat_src, frame_size * sizeof(float));
        memcpy(frame_noise->data, noise_src, frame_size * sizeof(float));

        llama_scheduler_add_noise(ctx->scheduler, frame_latent, frame_noise, start_timestep);

        memcpy(lat_src, frame_latent->data, frame_size * sizeof(float));
    }

    // ONE ARENA PER STEP -- see the note in txt2vid.
    const size_t step_arena = video_step_arena_for(ctx, latents, cfg_scale > 1.0f);

    // Denoising loop (starting from start_step)
    for (int i = start_step; i < steps; i++) {
        report_video_progress(ctx, 0, num_frames, i - start_step, denoise_steps);

        int timestep = llama_scheduler_get_timestep(ctx->scheduler, i);

        video_scope step(__func__, step_arena);
        if (!step) { ggml_free(gctx); return nullptr; }

        // Get model prediction (with CFG applied)
        struct ggml_tensor * next_latents = llama_video_diffusion_denoise_step(
            ctx, step.ctx, latents, text_embed, uncond_embed, timestep, cfg_scale);

        if (!next_latents) {
            fprintf(stderr, "%s: denoise step %d/%d failed; failing the render\n",
                    __func__, i + 1, steps);
            ggml_free(gctx);
            return nullptr;
        }

        // denoise_step already applied the scheduler; see the note at the first
        // call site. Running it again treated x_{t-1} as if it were the velocity.
        memcpy(latents->data, next_latents->data, ggml_nbytes(latents));
    }

    report_video_progress(ctx, num_frames, num_frames, denoise_steps, denoise_steps);

    // Decode latents to video frames
    result = llama_video_diffusion_decode_latents(ctx, gctx, latents, init_video->fps);

    ggml_free(gctx);
    return result;
}

//
// Video frame interpolation
//

struct llama_video * llama_video_diffusion_interpolate(
    struct llama_video_ctx * ctx,
    const struct llama_image * start_frame,
    const struct llama_image * end_frame,
    int num_frames,
    int steps,
    int64_t seed
) {
    // Validate inputs
    if (!ctx) {
        fprintf(stderr, "%s: context is NULL\n", __func__);
        return nullptr;
    }
    if (!start_frame || !start_frame->data) {
        fprintf(stderr, "%s: start_frame is NULL or has no data\n", __func__);
        return nullptr;
    }

    if (wan_temporal_encode_unsupported(ctx, __func__)) { return nullptr; }

    // Apply defaults
    if (num_frames <= 0) num_frames = ctx->params.num_frames;
    if (steps <= 0) steps = ctx->params.default_steps;

    int width = start_frame->width;
    int height = start_frame->height;

    // Validate dimensions
    if (!validate_video_dimensions(width, height, num_frames)) {
        fprintf(stderr, "%s: invalid dimensions %dx%d x %d frames\n",
                __func__, width, height, num_frames);
        return nullptr;
    }

    // ── THE SAME LATENT-FRAME CONVERSION (review finding F3) ────────────────
    //
    // Convertible for the same reason img2vid is: interpolate encodes two
    // STILLS, not a clip, so it needs no temporal encoder. The two spatial
    // latents are interpolated across whatever frame axis the DiT works in,
    // and under a temporal VAE that axis is latent frames. The endpoints keep
    // their meaning -- the causal VAE puts latent frame 0 at pixel frame 0 and
    // the last latent frame at the end of the clip.
    const int requested_frames = num_frames;
    const bool wan_temporal    = is_wan_video_model(ctx->params.type) && ctx->vae &&
                                 llama_vae_has_temporal_upsampling(ctx->vae);
    if (wan_temporal) {
        const int latent_frames = llama_vae_latents_for_video_frames(ctx->vae, num_frames);
        if (latent_frames < 1) {
            char err[512];
            llama_video_diffusion_check_frames(ctx->params.type, WAN_TEMPORAL_COMPRESSION,
                                                    num_frames, err, sizeof(err));
            fprintf(stderr, "%s: %s\n", __func__, err);
            return nullptr;
        }
        num_frames = latent_frames;
        fprintf(stderr, "%s: wan temporal VAE: %d pixel frames -> %d latent frames "
                        "(1 + 4*(F-1))\n", __func__, requested_frames, latent_frames);
    }

    // Create GGML context
    // SIZED FROM THE REQUEST, not from a constant. See
    // video_generation_ctx_init / llama_video_diffusion_pool_bytes.
    struct ggml_context * gctx = video_generation_ctx_init(
        __func__, ctx->params.type, width, height, num_frames, steps, true);
    if (!gctx) {
        return nullptr;
    }

    struct llama_video * result = nullptr;

    // Set up scheduler timesteps
    llama_scheduler_set_timesteps(ctx->scheduler, steps);

    // Encode start and end frames
    struct ggml_tensor * start_img = llama_media_to_tensor(gctx, start_frame);
    if (!start_img) {
        ggml_free(gctx);
        return nullptr;
    }

    // Normalize start frame
    float * start_data = (float *)start_img->data;
    size_t img_n = ggml_nelements(start_img);
    for (size_t i = 0; i < img_n; i++) {
        start_data[i] = start_data[i] * 2.0f - 1.0f;
    }

    struct ggml_tensor * start_latent = nullptr;
    struct ggml_tensor * end_latent = nullptr;

    if (ctx->vae) {
        start_latent = llama_vae_encode(ctx->vae, gctx, start_img);
    }

    if (end_frame && end_frame->data && ctx->vae) {
        struct ggml_tensor * end_img = llama_media_to_tensor(gctx, end_frame);
        if (end_img) {
            float * end_data = (float *)end_img->data;
            for (int64_t i = 0; i < ggml_nelements(end_img); i++) {
                end_data[i] = end_data[i] * 2.0f - 1.0f;
            }
            end_latent = llama_vae_encode(ctx->vae, gctx, end_img);
        }
    }

    // Create latent tensor for all frames
    int latent_width = width / VAE_DOWNSCALE_FACTOR;
    int latent_height = height / VAE_DOWNSCALE_FACTOR;
    int latent_channels = get_video_latent_channels(ctx->params.type);

    struct ggml_tensor * latents = vd_new_tensor_4d(gctx, __func__, GGML_TYPE_F32,
        latent_width, latent_height, latent_channels, num_frames);
    if (!latents) { ggml_free(gctx); return nullptr; }

    // Initialize with interpolated latents (start to end) plus noise
    if (seed < 0) {
        std::random_device rd;
        seed = rd();
    }
    ctx->rng.seed((uint64_t)seed);

    float scaling = get_video_latent_scaling_factor(ctx->params.type);
    size_t frame_size = latent_width * latent_height * latent_channels;

    for (int f = 0; f < num_frames; f++) {
        float t = (num_frames > 1) ? (float)f / (num_frames - 1) : 0.0f;  // Interpolation factor [0, 1]
        float * frame_data = (float *)latents->data + f * frame_size;

        // Noise for frame
        std::normal_distribution<float> dist(0.0f, 1.0f);

        for (size_t i = 0; i < frame_size; i++) {
            float start_val = start_latent ? ((float *)start_latent->data)[i] * scaling : 0.0f;
            float end_val = end_latent ? ((float *)end_latent->data)[i] * scaling : start_val;

            // Linear interpolation with added noise
            float interp = start_val * (1.0f - t) + end_val * t;
            float noise = dist(ctx->rng) * 0.5f;  // Reduced noise for smoother interpolation

            frame_data[i] = interp + noise;
        }
    }

    // ONE ARENA PER STEP -- see the note in txt2vid. `interpolate` passes
    // cfg_scale = 1.0f, so the 4*L branch is the honest one here; the arena
    // sizing and the render now agree on that rather than the pool being sized
    // for CFG the loop never runs.
    const size_t step_arena = video_step_arena_for(ctx, latents, false);

    // Denoising loop to refine interpolation
    for (int i = 0; i < steps; i++) {
        report_video_progress(ctx, 0, num_frames, i, steps);

        int timestep = llama_scheduler_get_timestep(ctx->scheduler, i);

        video_scope step(__func__, step_arena);
        if (!step) { ggml_free(gctx); return nullptr; }

        // For interpolation, we use the frame embeddings as conditioning
        struct ggml_tensor * next_latents = llama_video_diffusion_denoise_step(
            ctx, step.ctx, latents, start_latent, nullptr, timestep, 1.0f);

        if (!next_latents) {
            fprintf(stderr, "%s: denoise step %d/%d failed; failing the render\n",
                    __func__, i + 1, steps);
            ggml_free(gctx);
            return nullptr;
        }

        // denoise_step already applied the scheduler; see the note at the first
        // call site. Running it again treated x_{t-1} as if it were the velocity.
        memcpy(latents->data, next_latents->data, ggml_nbytes(latents));
    }

    report_video_progress(ctx, num_frames, num_frames, steps, steps);

    // Decode latents to video frames
    // `wan_temporal` says these latents are in LATENT frames, so the decode
    // streams the causal cache across them and returns 1 + 4*(F-1) pixel frames.
    result = decode_latents_impl(ctx, gctx, latents, ctx->params.fps, wan_temporal);

    ggml_free(gctx);
    return result;
}

//
// Memory-optimized operations for video
//

// Helper: Linear blend weight for tile overlap
static float video_tile_blend_weight(int pos, int overlap) {
    if (pos < overlap) {
        return (float)(pos + 1) / (overlap + 1);
    }
    return 1.0f;
}

struct llama_video * llama_video_diffusion_decode_latents_tiled(
    struct llama_video_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * latents,
    int fps,
    int tile_size,
    int overlap
) {
    if (!ctx || !gctx || !latents) return nullptr;
    if (!ctx->vae) {
        fprintf(stderr, "%s: VAE not loaded\n", __func__);
        return nullptr;
    }

    // ── NOT TEMPORAL-AWARE, AND IT SAYS SO (review finding F3) ──────────────
    //
    // This decodes each latent frame as an independent T=1 clip, tile by tile.
    // On a temporal VAE that is the pre-round-2 defect: every frame decodes as
    // if it were frame 0, and the clip comes back 4x short with nothing to
    // signal it.
    //
    // Converting it is not the same job as converting the clip decode. The
    // causal cache holds whole-frame activations, so streaming the temporal
    // axis under a SPATIAL tiling needs one cache per tile, and the tiling
    // exists to bound exactly the memory those caches would reintroduce.
    //
    // It refuses rather than being converted speculatively because it has NO
    // CALLER: repo-wide, `decode_latents_tiled` appears only at its definition
    // and its declaration. Building an unverifiable temporal tiling for zero
    // callers would be worse than an honest refusal that names the gap.
    if (llama_vae_has_temporal_upsampling(ctx->vae)) {
        fprintf(stderr,
                "%s: this VAE has temporal compression, and the tiled decode is per-frame: it "
                "would return a clip 4x shorter in time than the latents represent, with "
                "nothing to signal it. Use llama_video_diffusion_decode_latents, which "
                "streams the causal cache across the clip.\n", __func__);
        return nullptr;
    }

    // Validate tile parameters
    if (tile_size <= 0) {
        fprintf(stderr, "%s: invalid tile_size %d\n", __func__, tile_size);
        return nullptr;
    }
    if (overlap < 0) overlap = 0;
    if (overlap >= tile_size / 2) overlap = tile_size / 4;

    // Get dimensions from latent tensor
    int latent_width = latents->ne[0];
    int latent_height = latents->ne[1];
    int num_frames = latents->ne[3];

    int width = latent_width * VAE_DOWNSCALE_FACTOR;
    int height = latent_height * VAE_DOWNSCALE_FACTOR;

    // Allocate video structure
    struct llama_video * video = new (std::nothrow) llama_video();
    if (!video) return nullptr;

    video->num_frames = num_frames;
    video->width = width;
    video->height = height;
    video->fps = fps;
    video->frames = new (std::nothrow) llama_image[num_frames];
    if (!video->frames) {
        delete video;
        return nullptr;
    }

    // Convert to latent space coordinates
    int tile_lat = tile_size / VAE_DOWNSCALE_FACTOR;
    int overlap_lat = overlap / VAE_DOWNSCALE_FACTOR;

    if (tile_lat <= overlap_lat) {
        fprintf(stderr, "%s: tile_size too small for overlap\n", __func__);
        delete[] video->frames;
        delete video;
        return nullptr;
    }

    float scaling = get_video_latent_scaling_factor(ctx->params.type);
    size_t frame_size = latent_width * latent_height * LATENT_CHANNELS;

    // Decode each frame using tiled decoding
    for (int f = 0; f < num_frames; f++) {
        // Temporary float buffer for this frame
        std::vector<float> output_buffer(width * height * 3, 0.0f);

        // Get frame latent data
        const float * frame_latent_data = (const float *)latents->data + f * frame_size;

        // Process tiles for this frame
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

                // Create tile latent tensor
                struct ggml_tensor * tile_latent = vd_new_tensor_3d(gctx, __func__, GGML_TYPE_F32,
                    tile_w, tile_h, LATENT_CHANNELS);
                if (!tile_latent) { ggml_free(gctx); return nullptr; }

                // Copy and unscale tile data
                for (int c = 0; c < LATENT_CHANNELS; c++) {
                    for (int y = 0; y < tile_h; y++) {
                        for (int x = 0; x < tile_w; x++) {
                            int src_x = tile_x + x;
                            int src_y = tile_y + y;
                            int src_idx = c * latent_height * latent_width + src_y * latent_width + src_x;
                            int dst_idx = c * tile_h * tile_w + y * tile_w + x;
                            ((float *)tile_latent->data)[dst_idx] = frame_latent_data[src_idx] / scaling;
                        }
                    }
                }

                // Decode tile
                struct ggml_tensor * tile_img = llama_vae_decode(ctx->vae, gctx, tile_latent);
                if (!tile_img) continue;

                // Output dimensions in pixel space
                int tile_out_w = tile_w * VAE_DOWNSCALE_FACTOR;
                int tile_out_h = tile_h * VAE_DOWNSCALE_FACTOR;
                int overlap_px = overlap_lat * VAE_DOWNSCALE_FACTOR;

                int out_x = tile_x * VAE_DOWNSCALE_FACTOR;
                int out_y = tile_y * VAE_DOWNSCALE_FACTOR;

                // Copy tile to output with blending
                float * tile_data = (float *)tile_img->data;

                for (int c = 0; c < 3; c++) {
                    for (int y = 0; y < tile_out_h; y++) {
                        for (int x = 0; x < tile_out_w; x++) {
                            int out_px = out_x + x;
                            int out_py = out_y + y;

                            if (out_px >= width || out_py >= height) continue;

                            // Calculate blend weights
                            float weight_x = 1.0f;
                            float weight_y = 1.0f;

                            if (tile_x > 0 && x < overlap_px) {
                                weight_x = video_tile_blend_weight(x, overlap_px);
                            }
                            if (tile_y > 0 && y < overlap_px) {
                                weight_y = video_tile_blend_weight(y, overlap_px);
                            }

                            float weight = weight_x * weight_y;

                            // Normalize from [-1,1] to [0,1]
                            int tile_idx = c * tile_out_h * tile_out_w + y * tile_out_w + x;
                            float val = (tile_data[tile_idx] + 1.0f) / 2.0f;
                            val = std::max(0.0f, std::min(1.0f, val));

                            int out_idx = c * height * width + out_py * width + out_px;

                            if (weight < 1.0f) {
                                output_buffer[out_idx] = output_buffer[out_idx] * (1.0f - weight) + val * weight;
                            } else {
                                output_buffer[out_idx] = val;
                            }
                        }
                    }
                }
            }
        }

        // Convert float buffer to image
        video->frames[f].width = width;
        video->frames[f].height = height;
        video->frames[f].channels = 3;
        video->frames[f].data = new (std::nothrow) uint8_t[width * height * 3];
        if (video->frames[f].data) {
            for (int i = 0; i < width * height * 3; i++) {
                video->frames[f].data[i] = (uint8_t)(output_buffer[i] * 255.0f);
            }
        }
    }

    return video;
}

struct ggml_tensor * llama_video_diffusion_encode_frames_tiled(
    struct llama_video_ctx * ctx,
    struct ggml_context * gctx,
    const struct llama_video * video,
    int tile_size,
    int overlap
) {
    if (!ctx || !gctx || !video || !video->frames) return nullptr;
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

    int width = video->width;
    int height = video->height;
    int num_frames = video->num_frames;
    int latent_width = width / VAE_DOWNSCALE_FACTOR;
    int latent_height = height / VAE_DOWNSCALE_FACTOR;

    // Create output tensor for all latents
    struct ggml_tensor * latents = vd_new_tensor_4d(gctx, __func__, GGML_TYPE_F32,
        latent_width, latent_height, LATENT_CHANNELS, num_frames);
    if (!latents) return nullptr;

    // Initialize to zero
    memset(latents->data, 0, ggml_nbytes(latents));

    float scaling = get_video_latent_scaling_factor(ctx->params.type);
    size_t frame_size = latent_width * latent_height * LATENT_CHANNELS;

    // Track blend weights for averaging
    std::vector<float> weights(frame_size, 0.0f);

    int step = tile_size - overlap;
    int num_tiles_x = (width + step - 1) / step;
    int num_tiles_y = (height + step - 1) / step;

    // Encode each frame using tiled encoding
    for (int f = 0; f < num_frames; f++) {
        const struct llama_image * frame = &video->frames[f];
        if (!frame->data) continue;

        // Reset weights for this frame
        std::fill(weights.begin(), weights.end(), 0.0f);
        float * frame_latent_data = (float *)latents->data + f * frame_size;
        memset(frame_latent_data, 0, frame_size * sizeof(float));

        for (int ty = 0; ty < num_tiles_y; ty++) {
            for (int tx = 0; tx < num_tiles_x; tx++) {
                int tile_x = tx * step;
                int tile_y = ty * step;

                // Clamp tile to image boundaries
                int tile_w = std::min(tile_size, width - tile_x);
                int tile_h = std::min(tile_size, height - tile_y);

                // Must be multiple of 8
                tile_w = (tile_w / VAE_DOWNSCALE_FACTOR) * VAE_DOWNSCALE_FACTOR;
                tile_h = (tile_h / VAE_DOWNSCALE_FACTOR) * VAE_DOWNSCALE_FACTOR;
                if (tile_w <= 0 || tile_h <= 0) continue;

                // Create tile image tensor
                struct ggml_tensor * tile_img = vd_new_tensor_3d(gctx, __func__, GGML_TYPE_F32,
                    tile_w, tile_h, 3);
                if (!tile_img) { ggml_free(gctx); return nullptr; }

                // Copy and normalize tile data
                for (int c = 0; c < 3; c++) {
                    for (int y = 0; y < tile_h; y++) {
                        for (int x = 0; x < tile_w; x++) {
                            int src_x = tile_x + x;
                            int src_y = tile_y + y;
                            int src_idx = (src_y * frame->width + src_x) * frame->channels + c;
                            int dst_idx = c * tile_h * tile_w + y * tile_w + x;

                            float val = (frame->data[src_idx] / 255.0f) * 2.0f - 1.0f;
                            ((float *)tile_img->data)[dst_idx] = val;
                        }
                    }
                }

                // Encode tile
                struct ggml_tensor * tile_latent = llama_vae_encode(ctx->vae, gctx, tile_img);
                if (!tile_latent) continue;

                // Output coordinates in latent space
                int lat_x = tile_x / VAE_DOWNSCALE_FACTOR;
                int lat_y = tile_y / VAE_DOWNSCALE_FACTOR;
                int lat_w = tile_w / VAE_DOWNSCALE_FACTOR;
                int lat_h = tile_h / VAE_DOWNSCALE_FACTOR;
                int overlap_lat = overlap / VAE_DOWNSCALE_FACTOR;

                // Copy tile latent to output with blending
                float * tile_data = (float *)tile_latent->data;

                for (int c = 0; c < LATENT_CHANNELS; c++) {
                    for (int y = 0; y < lat_h; y++) {
                        for (int x = 0; x < lat_w; x++) {
                            int out_x = lat_x + x;
                            int out_y = lat_y + y;

                            if (out_x >= latent_width || out_y >= latent_height) continue;

                            // Calculate blend weight
                            float weight = 1.0f;
                            if (tx > 0 && x < overlap_lat) {
                                weight *= video_tile_blend_weight(x, overlap_lat);
                            }
                            if (ty > 0 && y < overlap_lat) {
                                weight *= video_tile_blend_weight(y, overlap_lat);
                            }

                            int src_idx = c * lat_h * lat_w + y * lat_w + x;
                            int dst_idx = c * latent_height * latent_width + out_y * latent_width + out_x;

                            frame_latent_data[dst_idx] += tile_data[src_idx] * scaling * weight;
                            weights[dst_idx] += weight;
                        }
                    }
                }
            }
        }

        // Normalize by accumulated weights
        for (size_t i = 0; i < frame_size; i++) {
            if (weights[i] > 0.0f) {
                frame_latent_data[i] /= weights[i];
            }
        }
    }

    return latents;
}

struct ggml_tensor * llama_video_diffusion_denoise_step_sliced(
    struct llama_video_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * latents,
    struct ggml_tensor * text_embed,
    struct ggml_tensor * uncond_embed,
    int timestep,
    float cfg_scale,
    int num_slices
) {
    if (!ctx || !gctx || !latents) return nullptr;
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
        return llama_video_diffusion_denoise_step(ctx, gctx, latents, text_embed, uncond_embed,
                                                        timestep, cfg_scale);
    }

    int num_frames = latents->ne[3];
    size_t frame_elements = latents->ne[0] * latents->ne[1] * latents->ne[2];
    size_t total_elements = ggml_nelements(latents);

    // Create timestep tensor
    //
    // NULL IS NOW REACHABLE AND MUST BE HANDLED. vd_new_tensor_* refuses rather
    // than aborting when the arena is full (see vd_arena_fits), so from here on
    // an allocation failure is a failed generation the caller reports, not a
    // dead process. Dereferencing it would give back the crash by another route.
    struct ggml_tensor * ts_tensor = vd_new_tensor_1d(gctx, __func__, GGML_TYPE_F32, 1);
    if (!ts_tensor) return nullptr;
    // No `use_wan_dit` branch here: this entry point requires `ctx->unet` (it
    // returns above if it is null), so the raw integer timestep is the right
    // convention for every model that can reach it.
    ((float *)ts_tensor->data)[0] = (float)timestep;

    // c_in, EXACTLY AS IN THE UNSLICED TWIN (finding F1). This function has its
    // own copy of the forward and of the scheduler tail, so it needs its own copy
    // of the input scaling or the two public entry points would disagree about
    // what the U-Net is fed -- which is the class of caller/callee mismatch that
    // produced the double-apply in the first place. See the long comment in
    // llama_video_diffusion_denoise_step for the measurement.
    struct ggml_tensor * model_in = latents;
    const float c_in = llama_scheduler_get_input_scale(ctx->scheduler, timestep);
    if (c_in != 1.0f) {
        struct ggml_tensor * scaled = vd_new_tensor_4d(gctx, __func__, GGML_TYPE_F32,
            latents->ne[0], latents->ne[1], latents->ne[2], latents->ne[3]);
        if (!scaled) return nullptr;
        const float * src = (const float *)latents->data;
        float * dst = (float *)scaled->data;
        for (size_t i = 0; i < total_elements; i++) {
            dst[i] = src[i] * c_in;
        }
        model_in = scaled;
    }

    // Create output tensor
    struct ggml_tensor * output = vd_new_tensor_4d(gctx, __func__, GGML_TYPE_F32,
        latents->ne[0], latents->ne[1], latents->ne[2], latents->ne[3]);
    if (!output) return nullptr;
    // ZEROED, AS DEFENCE IN DEPTH BEHIND THE `else` BRANCHES BELOW.
    //
    // Phase 3 review, findings 0 and 2. `ggml_new_tensor` does not zero
    // (ggml_aligned_malloc), and the per-step arena is freed and re-allocated at
    // the same size every iteration -- which glibc satisfies from the SAME
    // ADDRESS with the previous step's bytes intact at the geometries this phase
    // was built around (reviewer measured it: 31.5 MiB step arena, same pointer,
    // previous step's payload). So an `output` returned unwritten stopped being a
    // zero prediction and became a silent re-application of the PREVIOUS step's
    // prediction.
    //
    // Every path that could leave it unwritten now returns nullptr instead. This
    // memset is the second line: a path added later that forgets to fail leaves a
    // zero velocity, which is a visible no-op, rather than something plausible.
    memset(output->data, 0, ggml_nbytes(output));

    // For attention slicing in video, we can:
    // 1. Process frames in batches
    // 2. Split spatial attention within each frame
    //
    // Here we process frames in smaller batches to reduce memory

    int frames_per_batch = std::max(1, num_frames / num_slices);

    if (cfg_scale > 1.0f && text_embed && uncond_embed) {
        // CFG with slicing
        struct ggml_tensor * cond_preds = vd_new_tensor_4d(gctx, __func__, GGML_TYPE_F32,
            latents->ne[0], latents->ne[1], latents->ne[2], latents->ne[3]);
        if (!cond_preds) return nullptr;
        struct ggml_tensor * uncond_preds = vd_new_tensor_4d(gctx, __func__, GGML_TYPE_F32,
            latents->ne[0], latents->ne[1], latents->ne[2], latents->ne[3]);
        if (!uncond_preds) return nullptr;

        // Process frames in batches
        for (int batch_start = 0; batch_start < num_frames; batch_start += frames_per_batch) {
            int batch_end = std::min(batch_start + frames_per_batch, num_frames);

            for (int f = batch_start; f < batch_end; f++) {
                // Extract single frame latent
                struct ggml_tensor * frame_latent = vd_new_tensor_3d(gctx, __func__, GGML_TYPE_F32,
                    latents->ne[0], latents->ne[1], latents->ne[2]);
                if (!frame_latent) return nullptr;

                // FROM `model_in`: the U-Net sees c_in * x (finding F1); the scheduler
                // tail below reads the UNSCALED `latents`, which is x_t.
                float * src = (float *)model_in->data + f * frame_elements;
                memcpy(frame_latent->data, src, frame_elements * sizeof(float));

                // Conditional prediction
                struct ggml_tensor * cond_pred = llama_unet_forward(
                    ctx->unet, gctx, frame_latent, ts_tensor, text_embed, nullptr, nullptr);

                // Unconditional prediction
                struct ggml_tensor * uncond_pred = llama_unet_forward(
                    ctx->unet, gctx, frame_latent, ts_tensor, uncond_embed, nullptr, nullptr);

                // Copy to batch outputs
                // Same rule as the unsliced path: an unwritten slice is a stale
                // slice under a recycled arena, not a zero one.
                if (!cond_pred || !uncond_pred) {
                    fprintf(stderr,
                            "%s: U-Net forward failed on frame %d (conditional=%s, "
                            "unconditional=%s); failing the step\n", __func__, f,
                            cond_pred ? "ok" : "FAILED", uncond_pred ? "ok" : "FAILED");
                    return nullptr;
                }
                {
                    float * dst = (float *)cond_preds->data + f * frame_elements;
                    memcpy(dst, cond_pred->data, frame_elements * sizeof(float));
                }
                {
                    float * dst = (float *)uncond_preds->data + f * frame_elements;
                    memcpy(dst, uncond_pred->data, frame_elements * sizeof(float));
                }
            }
        }

        // Apply CFG
        apply_video_cfg((float *)output->data,
                       (const float *)cond_preds->data,
                       (const float *)uncond_preds->data,
                       total_elements, cfg_scale);

        // Apply temporal attention
        if (ctx->motion_module || num_frames > 1) {
            output = llama_video_temporal_attention(ctx, gctx, output);
        }

    } else {
        // No CFG, process frames in batches
        for (int batch_start = 0; batch_start < num_frames; batch_start += frames_per_batch) {
            int batch_end = std::min(batch_start + frames_per_batch, num_frames);

            for (int f = batch_start; f < batch_end; f++) {
                struct ggml_tensor * frame_latent = vd_new_tensor_3d(gctx, __func__, GGML_TYPE_F32,
                    latents->ne[0], latents->ne[1], latents->ne[2]);
                if (!frame_latent) return nullptr;

                // FROM `model_in`: the U-Net sees c_in * x (finding F1); the scheduler
                // tail below reads the UNSCALED `latents`, which is x_t.
                float * src = (float *)model_in->data + f * frame_elements;
                memcpy(frame_latent->data, src, frame_elements * sizeof(float));

                struct ggml_tensor * pred = llama_unet_forward(
                    ctx->unet, gctx, frame_latent, ts_tensor, text_embed, nullptr, nullptr);

                if (!pred) {
                    fprintf(stderr, "%s: U-Net forward failed on frame %d; failing the step\n",
                            __func__, f);
                    return nullptr;
                }
                {
                    float * dst = (float *)output->data + f * frame_elements;
                    memcpy(dst, pred->data, frame_elements * sizeof(float));
                }
            }
        }

        // Apply temporal attention
        if (ctx->motion_module || num_frames > 1) {
            output = llama_video_temporal_attention(ctx, gctx, output);
        }
    }

    // Apply scheduler step for each frame
    struct ggml_tensor * prev_latents = vd_new_tensor_4d(gctx, __func__, GGML_TYPE_F32,
        latents->ne[0], latents->ne[1], latents->ne[2], latents->ne[3]);
    if (!prev_latents) return nullptr;

    for (int f = 0; f < num_frames; f++) {
        struct ggml_tensor * frame_output = vd_new_tensor_3d(gctx, __func__, GGML_TYPE_F32,
            latents->ne[0], latents->ne[1], latents->ne[2]);
        if (!frame_output) return nullptr;
        struct ggml_tensor * frame_latent = vd_new_tensor_3d(gctx, __func__, GGML_TYPE_F32,
            latents->ne[0], latents->ne[1], latents->ne[2]);
        if (!frame_latent) return nullptr;
        struct ggml_tensor * frame_prev = vd_new_tensor_3d(gctx, __func__, GGML_TYPE_F32,
            latents->ne[0], latents->ne[1], latents->ne[2]);
        if (!frame_prev) return nullptr;

        float * out_src = (float *)output->data + f * frame_elements;
        float * lat_src = (float *)latents->data + f * frame_elements;

        memcpy(frame_output->data, out_src, frame_elements * sizeof(float));
        memcpy(frame_latent->data, lat_src, frame_elements * sizeof(float));

        llama_scheduler_step(ctx->scheduler, frame_output, timestep,
                                  frame_latent, frame_prev, 0.0f, 0);

        float * dst = (float *)prev_latents->data + f * frame_elements;
        memcpy(dst, frame_prev->data, frame_elements * sizeof(float));
    }

    return prev_latents;
}

int llama_video_diffusion_set_taylor_profile(
    struct llama_video_ctx * ctx,
    int profile) {
    if (!ctx) { return -1; }
    if (profile < -1 || profile > (int) LTX2_TAYLOR_TURBO) { return -1; }
    ctx->taylor_profile = profile;
    return 0;
}

int llama_video_diffusion_get_taylor_profile(
    const struct llama_video_ctx * ctx) {
    if (!ctx) { return -1; }
    return ctx->taylor_profile;
}

bool llama_video_diffusion_get_last_taylor_telemetry(
    const struct llama_video_ctx * ctx,
    int   * n_steps,
    int   * steps_computed,
    int   * steps_extrapolated,
    float * effective_speedup_est) {
    if (!ctx) { return false; }
    if (n_steps)               { *n_steps               = ctx->last_taylor_telemetry.n_steps; }
    if (steps_computed)        { *steps_computed        = ctx->last_taylor_telemetry.steps_computed; }
    if (steps_extrapolated)    { *steps_extrapolated    = ctx->last_taylor_telemetry.steps_extrapolated; }
    if (effective_speedup_est) { *effective_speedup_est = ctx->last_taylor_telemetry.effective_speedup_est; }
    return true;
}
