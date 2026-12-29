#ifndef LLAMA_VIDEO_DIFFUSION_H
#define LLAMA_VIDEO_DIFFUSION_H

#include "llama.h"
#include "llama-diffusion.h"  // Includes llama_memory_params
#include "llama-media.h"

#include <stddef.h>
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

//
// Llama Video Diffusion Pipeline
//
// Implements video generation by extending the image diffusion pipeline with:
// - Temporal attention layers for frame-to-frame coherence
// - Motion modules (AnimateDiff-style) for smooth animations
// - Chunk-based and sliding window generation for memory efficiency
//
// Supported models:
// - AnimateDiff (SD1.5/SDXL): Motion modules on top of image models
// - Stable Video Diffusion (SVD): Image-to-video generation
// - CogVideoX: Transformer-based video generation (optional)
//
// Generation modes:
// - Full video: Generate all frames at once (memory intensive)
// - Sliding window: Generate frames in overlapping chunks
// - Autoregressive: Generate frame-by-frame conditioned on previous
//
// Video tensor layouts:
// - Spatial: [B, C, H, W] for single frames
// - Temporal: [B, T, C, H, W] or [B, C, T, H, W] for video sequences
//

//
// Video model types
//

enum llama_video_type {
    LLAMA_VIDEO_ANIMATEDIFF_SD15 = 0,  // AnimateDiff with SD1.5 backbone
    LLAMA_VIDEO_ANIMATEDIFF_SDXL = 1,  // AnimateDiff with SDXL backbone
    LLAMA_VIDEO_SVD              = 2,  // Stable Video Diffusion
    LLAMA_VIDEO_SVD_XT           = 3,  // SVD Extended (more frames)
    LLAMA_VIDEO_COGVIDEO         = 4,  // CogVideoX (transformer-based)
    LLAMA_VIDEO_WAN21            = 5,  // Wan 2.1 text-to-video (Alibaba Cloud)
    LLAMA_VIDEO_WAN22            = 6,  // Wan 2.2 text-to-video (improved quality)
    LLAMA_VIDEO_UNKNOWN          = 7,
    LLAMA_VIDEO_HUNYUAN_VIDEO    = 8,  // HunyuanVideo 1.0 text-to-video (Tencent)
    LLAMA_VIDEO_LTX_VIDEO        = 9,  // LTX Video v1 text-to-video (Lightricks)
    LLAMA_VIDEO_MOCHI            = 10, // Mochi text-to-video (Genmo)
    LLAMA_VIDEO_COGVIDEO15       = 11, // CogVideoX-1.5 (higher res, temporal patching)
    LLAMA_VIDEO_LTX2             = 12, // LTX-2.5 (22B AVTransformer3DModel, joint video+audio)

    // A COUNT SENTINEL, and it must stay last.
    //
    // Phase-5 review finding 8: the cost-family test anchored its length
    // assertion to `LLAMA_VIDEO_LTX2 + 1`, so INSERTING a value failed the
    // test but APPENDING one -- this enum's own established convention, values
    // 8-12 were all appended after UNKNOWN = 7 -- passed green, because both
    // sides of the assertion moved together. The only other signal was a
    // -Wswitch warning in a build with no -Werror.
    //
    // Anchored here, appending is caught: the sentinel moves and the test's
    // hand-written table does not.
    LLAMA_VIDEO_TYPE_COUNT,
};

//
// Video generation mode
//

enum llama_video_gen_mode {
    LLAMA_VIDEO_GEN_FULL           = 0,  // Generate all frames at once
    LLAMA_VIDEO_GEN_SLIDING_WINDOW = 1,  // Sliding window with overlap
    LLAMA_VIDEO_GEN_AUTOREGRESSIVE = 2,  // Frame-by-frame autoregressive
};

//
// Video generation progress callback
//

typedef void (*llama_video_progress_callback)(
    int frame,          // Current frame being generated
    int total_frames,   // Total number of frames
    int step,           // Current denoising step for this frame/chunk
    int total_steps,    // Total denoising steps
    void * user_data    // User-provided context
);

//
// Video diffusion parameters
//

struct llama_video_params {
    enum llama_video_type type;          // Video model type

    // Component model paths (all GGUF format)
    const char * vae_path;                    // Path to VAE model
    const char * text_encoder_path;           // Path to primary text encoder
    const char * text_encoder_2_path;         // Path to secondary text encoder (SDXL)
    const char * unet_path;                   // Path to U-Net model
    const char * motion_module_path;          // Path to motion module (AnimateDiff)
    const char * temporal_encoder_path;       // Path to temporal encoder (SVD)

    // Video generation settings
    int num_frames;                           // Number of frames to generate (default: 16)
    int fps;                                  // Frames per second (default: 8)
    int width;                                // Frame width (0 = use model default)
    int height;                               // Frame height (0 = use model default)

    // Generation mode
    enum llama_video_gen_mode gen_mode;  // Generation strategy
    int chunk_size;                           // Frames per chunk for sliding window (default: 4)
    int chunk_overlap;                        // Overlapping frames between chunks (default: 1)

    // SVD-specific parameters
    int motion_bucket_id;                     // SVD motion intensity (1-255, default: 127)
    float noise_aug_strength;                 // SVD noise augmentation (default: 0.02)
    float min_guidance_scale;                 // Min CFG for dynamic guidance (default: 1.0)
    float max_guidance_scale;                 // Max CFG for dynamic guidance (default: 3.0)

    // Scheduler configuration
    enum llama_scheduler_type scheduler_type;     // Scheduler algorithm
    enum llama_prediction_type prediction_type;   // What the model predicts

    // Generation defaults
    int default_steps;                        // Default number of inference steps
    float default_cfg_scale;                  // Default classifier-free guidance scale

    // Progress callback
    llama_video_progress_callback progress_callback;
    void * progress_callback_user_data;

    // Computation settings
    int n_threads;                            // Number of CPU threads

    // Memory optimization settings
    struct llama_memory_params memory;   // Memory optimization parameters
};

//
// Video structure (result of generation)
//

struct llama_video {
    int num_frames;                           // Number of frames
    int width;                                // Frame width
    int height;                               // Frame height
    int fps;                                  // Frames per second
    struct llama_image * frames;         // Array of frames (caller must free)
};

//
// Video diffusion context (opaque)
//

struct llama_video_ctx;

//
// Default parameters
//

// Get default video parameters for a specific model type
LLAMA_API struct llama_video_params llama_video_diffusion_default_params(
    enum llama_video_type type);

//
// Video diffusion pipeline lifecycle
//

// Create a video diffusion pipeline from parameters
// All component models must be loaded successfully
// Returns NULL on failure
LLAMA_API struct llama_video_ctx * llama_video_diffusion_create(
    struct llama_video_params params);

// Load a video diffusion pipeline from a single GGUF file containing all components
// Returns NULL on failure
LLAMA_API struct llama_video_ctx * llama_video_diffusion_load(
    const char * path);

// Load a video diffusion pipeline and MERGE a LoRA adapter into it.
//
// Currently LTX-2.5 only; every other architecture refuses a non-empty
// lora_path rather than accepting it and rendering the base model, which is
// what an ignored adapter looks like from the outside. Pass a null or empty
// lora_path and this is exactly llama_video_diffusion_load.
//
// The merge is IN PLACE and IRREVERSIBLE -- W' = W + (alpha/rank) * scale * B@A
// folded into the weights as they are read, before they reach the compute
// backend. Changing or removing an adapter means reloading the model. A partial
// merge (any adapter tensor that matches no model tensor) fails the whole load
// and returns null; a half-adapted model is not a weaker adapter, it is weights
// nobody trained.
//
// The adapter must be converted for THIS architecture:
//     scripts/convert-lora.py --arch ltx25 -i adapter.safetensors -o adapter.gguf
LLAMA_API struct llama_video_ctx * llama_video_diffusion_load_with_lora(
    const char * path,
    const char * lora_path,
    float lora_scale);

// Which adapter the loaded context has merged, and at what scale. Returns an
// empty string when none is merged, and for architectures that cannot merge.
// Merged weights are indistinguishable from base weights by inspection, so this
// is the only way a caller can tell what it is holding.
LLAMA_API const char * llama_video_diffusion_lora_path(
    const struct llama_video_ctx * ctx);
LLAMA_API float llama_video_diffusion_lora_scale(
    const struct llama_video_ctx * ctx);



// Free the video diffusion pipeline context and all component models
LLAMA_API void llama_video_diffusion_free(struct llama_video_ctx * ctx);

//
// Text-to-Video generation (AnimateDiff)
//

// Generate a video from a text prompt
// prompt:          The text prompt describing the desired video
// negative_prompt: Text describing what to avoid (can be NULL)
// num_frames:      Number of frames to generate (0 = use default)
// steps:           Number of denoising steps (0 = use default)
// cfg_scale:       Classifier-free guidance scale (0 = use default)
// seed:            Random seed (-1 = random)
// Returns: Newly allocated video that must be freed with llama_video_diffusion_free_video()
//          Returns video with frames=NULL on failure
LLAMA_API struct llama_video * llama_video_diffusion_txt2vid(
    struct llama_video_ctx * ctx,
    const char * prompt,
    const char * negative_prompt,
    int num_frames,
    int steps,
    float cfg_scale,
    int64_t seed);

// Take the audio track the last generation produced, as a base64-encoded
// 16-bit PCM WAV, and write its sample rate to *sample_rate.
//
// Returns NULL for every architecture that produces no audio -- which is all of
// them but LTX-2.5 -- and for an LTX-2.5 generation that failed. That is what
// lets the server leave the `audio` response field ABSENT rather than emitting
// an empty one, so existing clients are unaffected.
//
// TAKE, not get: the track is handed over and the context no longer holds it, so
// a second call returns NULL and a stale track from an earlier request can never
// be served alongside a later video. The returned string is malloc'd; free() it.
//
// The rate written is the rate of the samples the WAV wraps, read from the
// decoder rather than assumed -- see the assertion in ltx2_audio_decode.
LLAMA_API char * llama_video_diffusion_take_audio_wav_base64(
    struct llama_video_ctx * ctx,
    int * sample_rate);

// Look at the audio track WITHOUT taking it.
//
// The mp4 muxer needs the samples and the JSON `audio` field needs the same
// track base64'd, and one of the two would have to run second on a nulled
// context if `take` were the only accessor. So: peek to mux, take to serve.
//
// *samples is BORROWED. It stays valid until the next generation, the next
// take, or the context being freed -- whichever comes first. Do not free it.
//
// Returns false, writing nothing, when the context holds no audio.
LLAMA_API bool llama_video_diffusion_peek_audio(
    struct llama_video_ctx * ctx,
    const float ** samples,
    int * n_frames,
    int * n_channels,
    int * sample_rate);

//
// Image-to-Video generation (SVD)
//

// Generate a video from an initial frame
// init_frame:      Starting frame (will be encoded to latent space)
// num_frames:      Number of frames to generate (0 = use default)
// steps:           Number of denoising steps (0 = use default)
// cfg_scale:       Classifier-free guidance scale (0 = use default)
// seed:            Random seed (-1 = random)
// Returns: Newly allocated video that must be freed with llama_video_diffusion_free_video()
//          Returns video with frames=NULL on failure
LLAMA_API struct llama_video * llama_video_diffusion_img2vid(
    struct llama_video_ctx * ctx,
    const struct llama_image * init_frame,
    int num_frames,
    int steps,
    float cfg_scale,
    int64_t seed);

// LTX-2.5 image-to-video: text AND image -> video, with audio.
//
// A SEPARATE ENTRY POINT FROM THE ONE ABOVE, ON PURPOSE. That one is the
// SVD/Wan path: it takes no prompt, is gated to those two model types, and
// carries motion_bucket_id, which has no LTX meaning. LTX-2.5 keeps a prompt,
// generates an audio track, and conditions through an entirely different
// mechanism (a clean latent frame pinned at timestep 0). Merging the two would
// mean accepting fields that are silently ignored -- see the img2vid design
// spec §3.1 and risk 11.
//
// `image_rgb` is `image_width x image_height` RGB8, resized bilinearly to the
// context's render size (the reference's own resample choice for i2v). The
// image becomes latent frame 0, held clean for the whole schedule and excluded
// from the scheduler step; there is no strength knob, because the reference has
// none for this path -- conditioning is hard.
//
// Returns null on failure, having printed why.
// ── LTX-2.5 keyframe conditioning ──────────────────────────────────────────
//
// How many images one render may be conditioned on. Each appends a latent
// frame of conditioning tokens to two latents, so the cost is linear in this
// number and the working arena is sized from the count actually staged. The
// real bound is the clip's own latent timeline: two keyframes cannot share a
// latent slot, so a render carries at most one per latent frame. This is the
// safety rail above that, not the rule.
#define LLAMA_LTX2_MAX_KEYFRAMES 16

// Condition on up to LLAMA_LTX2_MAX_KEYFRAMES images at PIXEL frame
// positions for the next generation.
// Frame zero is held clean in place; later images are encoded into appended
// conditioning tokens, not hard-pinned output frames. Positions snap to causal
// VAE granularity: 0 is exact, f>0 maps to latent slot 1+(f-1)/T and effective
// pixel position 1+(slot-1)*T. Colliding latent slots are refused.
// Images must match the render size exactly. Keyframes persist until cleared
// (n_images = 0) or the context is freed; they are refused for non-LTX2
// contexts, for multi-segment (long) renders, and in combination with the
// img2vid image argument (put the start frame in the keyframe list instead).
// Returns 0 on success.
// CONTINUE THE PREVIOUS LTX-2.5 RENDER (a film of shots, one request each).
// Every LTX-2.5 render leaves its last overlap latent frames (video and audio)
// in the context. set_continue(ctx, 1) stages the NEXT render to start from
// them exactly the way segment k+1 starts from segment k inside one render:
// the carried head is pinned and re-noised, decoded with the new content for
// VAE context, and its pixel span is trimmed, so the delivered clip is
// `frames` NEW frames that continue the previous clip's last frame. Rules:
// same size and fps as the previous render; `frames` a positive multiple of
// the VAE temporal compression (8); no image and no keyframes (frame 0 is the
// carried tail). Returns 0 on success, -2 when there is nothing to continue
// from (no LTX-2.5 render yet, or the model was reloaded). The flag is
// consumed by the next render. carry_frames() reports how many pixel frames
// the context is holding to continue from, 0 when none.
LLAMA_API int llama_video_diffusion_set_continue(struct llama_video_ctx * ctx, int on);
LLAMA_API int llama_video_diffusion_carry_frames(const struct llama_video_ctx * ctx);

// How many rows of text conditioning the loaded model carries: LTX-2.5
// resamples the caption into `connector_max_sequence_length` rows, and a
// caption longer than those rows hold is encoded and then dropped. 0 when no
// model is loaded or the architecture has no such limit. Used to cap the
// prompt enhancer's word band against the model rather than a constant.
LLAMA_API int llama_video_diffusion_text_conditioning_rows(
    const struct llama_video_ctx * ctx);

// ── LTX-2.5 MULTIPLE SUBJECT REFERENCE (MSR) ───────────────────────────────
//
// How many reference images one render may carry. The adapter was trained for
// five; more is not a larger budget, it is off-distribution.
#define LLAMA_LTX2_MAX_REFERENCES 5

// The same ceiling, re-declared for the contract documents: the HTTP route's
// 400 and docs/openapi.yaml name this number, so a change here has to be read
// against them rather than leaving three copies of "5" that can drift.

// Condition the next generation on SUBJECT reference images.
//
// NOT KEYFRAMES, AND NOT A LARGER VERSION OF THEM. A keyframe is a temporal
// pin: an image that belongs at pixel frame f, encoded into the clip's own
// timeline, and the render is expected to pass through it. A reference is a
// subject: a picture of a character, a garment, an object or a background that
// must appear consistently and belongs at NO frame of the output. The tokens
// are prepended at negative temporal positions counted from the first
// reference, so the clip's own frame numbering is untouched.
//
// Requires an LTX-2.5 context loaded with an MSR adapter merged. Without one
// this returns -2 rather than rendering a clip that ignored its references,
// which from the outside is indistinguishable from a render that used them
// badly.
//
// Images must match the render size exactly, as keyframes must. References
// persist until cleared (n_images = 0) or the context is freed, and combine
// freely with keyframes: they answer different questions.
//
// Returns 0 on success, -1 on a bad argument, -2 when the loaded model carries
// no MSR adapter.
LLAMA_API int llama_video_diffusion_set_references(
    struct llama_video_ctx * ctx,
    const struct llama_image * images,
    int n_images);

// Whether this context can take references at all: an LTX-2.5 model with an
// MSR adapter merged. Lets a caller offer the field only when it would work.
LLAMA_API int llama_video_diffusion_references_supported(
    const struct llama_video_ctx * ctx);

LLAMA_API int llama_video_diffusion_set_keyframes(
    struct llama_video_ctx * ctx,
    const struct llama_image * images,
    const int * pixel_frames,
    int n_images);

LLAMA_API struct llama_video * llama_video_diffusion_ltx2_img2vid(
    struct llama_video_ctx * ctx,
    const char * prompt,
    const unsigned char * image_rgb,
    int image_width,
    int image_height,
    int num_frames,
    int steps,
    float cfg_scale,          // accepted and WARNED about; this checkpoint is distilled
    const char * negative_prompt,  // ditto -- never silently dropped
    int64_t seed);

//
// Video-to-Video generation (style transfer, enhancement)
//

// Transform an existing video guided by a text prompt
// init_video:      Starting video
// prompt:          The text prompt describing the desired transformation
// negative_prompt: Text describing what to avoid (can be NULL)
// strength:        How much to transform (0.0 = no change, 1.0 = full generation)
// steps:           Number of denoising steps (0 = use default)
// cfg_scale:       Classifier-free guidance scale (0 = use default)
// seed:            Random seed (-1 = random)
// Returns: Newly allocated video that must be freed with llama_video_diffusion_free_video()
LLAMA_API struct llama_video * llama_video_diffusion_vid2vid(
    struct llama_video_ctx * ctx,
    const struct llama_video * init_video,
    const char * prompt,
    const char * negative_prompt,
    float strength,
    int steps,
    float cfg_scale,
    int64_t seed);

//
// Video frame interpolation
//

// Interpolate between two videos (or extend a video)
// start_frame:     Starting frame
// end_frame:       Ending frame (can be NULL for video extension)
// num_frames:      Number of interpolated frames to generate
// steps:           Number of denoising steps (0 = use default)
// seed:            Random seed (-1 = random)
// Returns: Newly allocated video containing interpolated frames
LLAMA_API struct llama_video * llama_video_diffusion_interpolate(
    struct llama_video_ctx * ctx,
    const struct llama_image * start_frame,
    const struct llama_image * end_frame,
    int num_frames,
    int steps,
    int64_t seed);

//
// Video resource management
//

// Free video structure and all frames
LLAMA_API void llama_video_diffusion_free_video(struct llama_video * video);

// Export video to file using FFmpeg (requires LLAMA_FFMPEG)
// Returns true on success
LLAMA_API bool llama_video_diffusion_export(
    const struct llama_video * video,
    const char * path,
    const char * codec,     // e.g., "libx264", NULL for default
    int bitrate);           // bitrate in bps, 0 for default

// Export video WITH a soundtrack muxed into the same container.
//
// Additive; llama_video_diffusion_export is this call with pcm = NULL, and
// its behaviour is unchanged for every architecture that produces no audio.
//
// pcm is n_frames * n_channels interleaved floats in [-1, 1] at sample_rate --
// exactly what llama_video_diffusion_peek_audio hands back. The export
// headroom rule (ltx2_audio_export_gain) is applied here, so the muxed track
// and the base64 WAV carry the SAME gain.
//
// *audio_muxed, when non-NULL, is set to whether the container actually ended
// up with an audio stream. It is read from the writer, not from whether audio
// was requested: a build whose FFmpeg has no AAC encoder writes video and
// reports false. This is the value the server's `audio_in_container` field
// carries, which is why it is an out-parameter and not something the caller
// is expected to infer.
LLAMA_API bool llama_video_diffusion_export_av(
    const struct llama_video * video,
    const char * path,
    const char * codec,
    int bitrate,
    const float * pcm,
    int n_frames,
    int n_channels,
    int sample_rate,
    bool * audio_muxed);

//
// Utility functions
//

// Get the video model type name as a string
LLAMA_API const char * llama_video_type_name(enum llama_video_type type);

// Get the video generation mode name as a string
LLAMA_API const char * llama_video_gen_mode_name(enum llama_video_gen_mode mode);

// Get the video diffusion pipeline parameters
LLAMA_API struct llama_video_params llama_video_diffusion_get_params(
    const struct llama_video_ctx * ctx);

// Get the recommended frame dimensions for a model type
// The resolution the LOADED context actually renders at, which for LTX-2.5 is a
// load-time constant. Distinct from get_recommended_size below, which answers
// for a model TYPE: this one is what a 400 may quote back to a caller, and
// naming a size the loaded model does not render would be worse than silence.
// Writes 0,0 for a null context.
// Would an image-conditioned LTX-2.5 render be refused right now, and why?
//
// A QUERY BECAUSE THE REFUSAL IS OTHERWISE ONLY OBSERVABLE BY RUNNING A RENDER.
// The generation path calls this exact function rather than re-testing the
// environment itself, so a test asserting this refuses is asserting the thing
// the render consults, not a copy of it -- the same shape
// llama_video_diffusion_check_frames_for_ctx has.
//
// Today the only refusal is LLAMA_LTX2_COND_MODE=pin, which selects the
// older RePaint conditioning that has never been validated with an image.
// Writes the reason into `err` when it returns true.
LLAMA_API bool llama_video_diffusion_ltx2_img2vid_refused(
    const struct llama_video_ctx * ctx, char * err, size_t err_size);

// The relative RMS between what the model produced over the pinned head of the
// first conditioned segment and what that head was required to be. -1 when no
// conditioned segment has run in this context.
//
// FOR AN IMAGE RENDER THIS IS EXACTLY 0, and that is the img2vid invariant in
// its strongest form: the conditioned latent frame is unchanged from before
// step 0 to after the final step. It is byte equality on the latent, not a
// similarity threshold. A non-zero value means the scheduler-step exclusion has
// been lost -- a render that still completes and whose first frame still
// RESEMBLES the image.
LLAMA_API float llama_video_diffusion_ltx2_last_cond_residual(
    const struct llama_video_ctx * ctx);

LLAMA_API void llama_video_diffusion_frame_size(
    const struct llama_video_ctx * ctx, int * width, int * height);

// Per-request render-geometry override (LTX-2.5 text-to-video).
//
// LTX-2.5's render resolution is otherwise fixed at load time
// (ctx->params.width/height, read by ltx2_txt2vid), which made the API's
// parsed-and-validated `size` field dead weight on a text-only request. This
// override lets a caller set the geometry for exactly one render, in the same
// spirit as set_keyframes/set_references/set_continue: it STAGES on the
// context, the render consumes it, and the caller clears it when that render
// is done -- a staged value that outlives its request would silently reframe
// every later request that did not name a size.
//
// Returns 0 on success; -1 for a null ctx; -2 when the context is not LTX-2.5
// (the other render paths take their geometry from the model or the image and
// cannot honor an override); -3 for a value the LTX-2.5 render would refuse
// anyway (not divisible by the VAE's spatial compression, not positive, or
// over the 4096 load-time geometry ceiling).
LLAMA_API int llama_video_diffusion_set_frame_size_override(
    struct llama_video_ctx * ctx, int width, int height);

// The render geometry the pending continuation tail was produced at (see
// carry_w/carry_h on the context). 0,0 and -1 when there is nothing to
// continue from; the caller uses this to refuse a `size` that would strand the
// carried latents -- ltx2_txt2vid refuses a continuation at a different
// geometry, so the honest answer at admission is a 400 naming both sizes.
LLAMA_API int llama_video_diffusion_carry_size(
    const struct llama_video_ctx * ctx, int * width, int * height);

LLAMA_API void llama_video_diffusion_get_recommended_size(
    enum llama_video_type type,
    int * width,
    int * height);

// Get the recommended number of frames for a model type.
//
// THIS IS THE ONLY SOURCE OF A FRAME-COUNT DEFAULT. A caller that omits a frame
// count must ask here rather than pick a constant: the value that is right for
// AnimateDiff (16) is REFUSED by LTX-2.5, whose frame count must be 1 plus a
// multiple of its VAE's temporal compression. Every value returned here is
// guaranteed by test-video-diffusion to satisfy its own type's rule, so
// `check_frames(type, 0, get_recommended_frames(type))` is always true.
LLAMA_API int llama_video_diffusion_get_recommended_frames(
    enum llama_video_type type);

// The largest frame count `type` will attempt in ONE request.
//
// This is not one number, and that is the point. Architectures that denoise the
// whole clip in a single attention window are bounded by that window; LTX-2.5
// generates long clips as segments and joins them, so its ceiling is a POLICY
// about how long a caller may occupy a host rather than a capability limit.
// A caller that hardcoded either number would be wrong for the other family,
// which is the same mistake `get_recommended_frames` exists to prevent.
//
// `check_frames` enforces this, so a count above it is a refusal with a reason,
// not an accepted request that fails hours later.
LLAMA_API int llama_video_diffusion_max_frames(
    enum llama_video_type type);

// The Wan flow-match shift this pipeline will use for a requested frame size.
//
// EXPORTED SO THE HARNESS CANNOT DRIFT FROM THE PIPELINE (review F3). Wan's
// shift is resolution-dependent -- 3.0 for the 480p checkpoints, 5.0 only for
// 720p -- and `tests/test-wan-e2e.cpp` hardcoded 5.0, so after the shift fix
// (8f519bc..) it validated a schedule the pipeline no longer runs at its own
// default geometry. The rule lives in one place and both callers ask for it.
//
// The only signal available at this layer is the requested frame size; the
// per-checkpoint value lives in `scheduler_config.json` on the HF side and our
// GGUF converter does not carry it across (verified: neither shipped Wan GGUF
// has a `flow_shift` key or a scheduler block).
LLAMA_API float llama_video_diffusion_wan_flow_shift(int width, int height);

// Is `num_frames` generatable by `type`, and if not, WHY?
//
// This exists because the answer used to be discoverable only by attempting the
// generation: the frame-count rule was enforced deep inside the LTX-2.5 txt2vid
// path, which printed the explanation to stderr and returned null, so an HTTP
// caller got a 500 and a generic "generation failed" while the one genuinely
// useful sentence went to the server log. That is a CLIENT error -- the request
// is unsatisfiable as written and the caller is the only one who can fix it --
// so it must be answerable BEFORE any work starts, with the reason in the
// caller's hands.
//
// `temporal_compression` is the VAE's, for types that have one; pass 0 to use
// the type's documented default (8 for LTX-2.5). `err` receives a complete,
// caller-facing sentence including the nearest valid count; it is set to the
// empty string when the function returns true. Passing a null/zero `err` is
// allowed and only the boolean is produced.
//
// It is deliberately NOT rounding. Rounding 16 up to 17 would return a clip of
// a different length than was asked for with nothing in the response to signal
// it, which is the failure mode the original refusal existed to prevent.
LLAMA_API bool llama_video_diffusion_check_frames(
    enum llama_video_type type,
    int  temporal_compression,
    int  num_frames,
    char * err,
    size_t err_size);

// THE GRID RULE ONLY, against the LOADED model, which knows its real VAE
// temporal compression rather than the documented default. Returns true (and
// clears `err`) when no model is loaded -- readiness is a separate check with
// its own status code.
//
// This asks ONLY "can this model decode a clip of this length": the ceiling and
// the 1+k*tc rule. It deliberately does NOT ask whether the render fits in
// memory, because that answer depends on the request's `steps`, `size` and
// `cfg_scale`, and this function does not carry them. A caller that costs the
// render at the model's DEFAULT step count refuses requests that would have
// fitted at the step count actually asked for, and then names a step count the
// caller never sent -- both of which is what the request path used to do
// (Phase 1 review F1). A request path must call this and then
// `check_capacity_for_ctx` with the request's own numbers.
LLAMA_API bool llama_video_diffusion_check_frame_grid_for_ctx(
    const struct llama_video_ctx * ctx,
    int  num_frames,
    char * err,
    size_t err_size);

// The grid rule AND the capacity rule at the MODEL'S OWN DEFAULTS.
//
// For enumeration only -- the caller that is building the list of counts a
// client may offer before any request exists, and so has no steps or cfg_scale
// to cost against. `valid` produced from this means "valid at the model's
// default step count", which is what a UI needs to populate a stepper.
//
// NOT for a request path. See check_frame_grid_for_ctx.
LLAMA_API bool llama_video_diffusion_check_frames_for_ctx(
    const struct llama_video_ctx * ctx,
    int  num_frames,
    char * err,
    size_t err_size);

// The working-memory pool ONE legacy (non-LTX-2.5) video render needs, in bytes.
//
// AN UPPER BOUND, and it has to be: the legacy entry points build every
// per-step and per-frame intermediate in a single `no_alloc = false` ggml
// context, and ggml answers an exhausted context with GGML_ASSERT -> abort(),
// which does not unwind. A pool that is too small is therefore not a failed
// request, it is a dead process that takes every other model, chat and user on
// the host with it. This function existing -- and the four entry points sizing
// their context from it instead of from a flat constant -- is what makes the
// pool a function of the request rather than a wager on it.
//
// PEAK, NOT SUM, SINCE PHASE 3. Demand used to be O(steps x frames x W x H)
// because one context was held open across the whole denoise loop. The loops
// now take a scratch arena per step and per decoded frame and release it at the
// end of the iteration, so the peak is
//
//     persistent + max(one step, one decoded frame)
//
// and is INDEPENDENT OF `steps`. The parameter is retained -- callers pass it,
// the refusal text reports the geometry it was asked about, and this is public
// ABI -- but it does not move the answer. Assert that with
// llama_video_diffusion_pool_bytes(..., steps=1, ...) ==
// llama_video_diffusion_pool_bytes(..., steps=1000, ...) rather than
// inferring it.
//
// Returns the documented floor for a nonsensical geometry rather than 0, so a
// caller cannot accidentally ask ggml for an empty arena.
LLAMA_API size_t llama_video_diffusion_pool_bytes(
    enum llama_video_type type,
    int  width,
    int  height,
    int  num_frames,
    int  steps,
    bool cfg);

// The three components the peak above is composed of, exposed so a test can
// pin the decomposition rather than only the total.
//
//  * persistent -- lives for the whole render: latents, text embeddings,
//    conditioning. O(frames x W x H).
//  * step       -- one denoise iteration's scratch, freed at the end of it.
//    O(frames x W x H), and the same for step 1 and step 400.
//  * decode     -- ONE frame's latent and ONE frame's pixels, freed per frame.
//    O(W x H), independent of the frame count.
LLAMA_API size_t llama_video_diffusion_persistent_bytes(
    enum llama_video_type type, int width, int height, int num_frames);

LLAMA_API size_t llama_video_diffusion_step_bytes(
    enum llama_video_type type, int width, int height, int num_frames, bool cfg);

LLAMA_API size_t llama_video_diffusion_decode_bytes(
    enum llama_video_type type, int width, int height);

// ── THE TEMPORAL CLIP DECODE'S TWO COSTS (review finding F1) ────────────────
//
// `decode_bytes` above models ONE frame and remains correct for the per-frame
// loop every non-temporal path takes. A wan-style temporal decode is a
// different allocation in a different allocator, and these are the two halves
// of it. Both return 0 when `temporal_compression <= 1`, so an admission path
// may call them before it knows whether the loaded VAE is temporal.
//
//  * clip  -- the ARENA: the whole clip's latent plus the whole clip's pixels,
//    taken in one piece because the causal cache makes frame f depend on
//    f-1. This one DOES scale with the frame count.
//
//  * graph -- the VAE's own per-chunk `ggml_gallocr` buffer, which is NOT in
//    that arena and is the dominant term by an order of magnitude: 18.6 GiB
//    measured at 832x480 against a ~2.8 GiB arena estimate. PROPORTIONAL TO
//    W*H AND INDEPENDENT OF CLIP LENGTH -- one chunk is live at a time, so 125
//    frames costs what 5 frames costs. Calibrated on wan 2.1's decoder
//    topology from measured `ggml_gallocr_get_buffer_size` values; the table
//    and the reproduction command are in the .cpp, and the constants are
//    rounded up so the model never under-predicts.
LLAMA_API size_t llama_video_diffusion_decode_clip_bytes(
    enum llama_video_type type, int width, int height,
    int num_frames, int temporal_compression);

LLAMA_API size_t llama_video_diffusion_decode_graph_bytes(
    int width, int height, int num_frames, int temporal_compression);

// How much host RAM this machine will let one clip decode take.
//
// NOT a flat default, unlike the pool budget: this guards a physical question
// about the host rather than a fairness policy between requests, and the
// honest answer differs by 2x across this fleet. Defaults to 60% of
// /proc/meminfo MemAvailable, READ FRESH on every call so an admission cannot
// be made against a number from process start; 8 GiB if MemAvailable cannot be
// read. LLAMA_VIDEO_DECODE_BUDGET_MB overrides it.
LLAMA_API size_t llama_video_diffusion_decode_budget_bytes(void);

// What the LOADED VAE's temporal compression actually is.
//
// 0 = nothing loaded to ask, 1 = a real answer and it is 1 (a conversion with
// no time_conv, so one latent frame is one pixel frame), >1 = a temporal VAE.
// `1` is a real answer and not "unspecified"; only 0 means "use the documented
// default". Exposed because the server needs it on the status path to cost the
// DiT on the axis the DiT actually sees -- LATENT frames, which under temporal
// compression is a quarter of the pixel frames the client asked about.
LLAMA_API int llama_video_diffusion_temporal_compression_for_ctx(
    const struct llama_video_ctx * ctx);

// Image-to-video WITH the two conditioning signals actually connected.
//
// `llama_video_diffusion_img2vid` had no prompt parameter and encoded the
// empty string, and it noised the conditioning frame to sigmas[0] -- the
// maximum -- before the first step. It was therefore conditioned on neither the
// text nor the image, and on a wan checkpoint it rendered abstract blobs. This
// variant takes the prompt and an SDEdit `strength`:
//
//   strength 1.0 -- start from full noise. The old behaviour, and what the
//                   plain img2vid wrapper passes, so SVD callers do not move.
//   strength < 1 -- start partway down the schedule, so the conditioning frame
//                   survives into the result. Lower keeps more of the image.
//
// `negative_prompt` is accepted for signature parity with the other entry
// points; the wan branch builds a zero unconditional embedding, as txt2vid does.
// Is the image-conditioned path refused on this context, and why?
//
// True on a wan checkpoint whose VAE has temporal compression: those paths need
// a causal 3D VAE encoder that does not exist, and the 2D encoder's latent is
// not in the 3D decoder's space. Asked at admission so the caller gets a 400
// naming the reason rather than a 500 from inside the render.
LLAMA_API bool llama_video_diffusion_image_path_refused(
    const struct llama_video_ctx * ctx, char * err, size_t err_size);

LLAMA_API struct llama_video * llama_video_diffusion_img2vid_prompted(
    struct llama_video_ctx * ctx,
    const struct llama_image * init_frame,
    const char * prompt,
    const char * negative_prompt,
    int num_frames,
    int steps,
    float cfg_scale,
    float strength,
    int64_t seed);

// Would allocating `bytes` in this arena SUCCEED?
//
// The predicate behind the phase-3 guarantee that an exhausted working arena is
// a refused generation rather than a dead process. `ggml_new_tensor_*` answers
// an overrun with GGML_ASSERT -> ggml_abort -> abort(), which does not unwind,
// so every render-path allocation in the video pipeline asks this first and
// returns nullptr on false. Conservative by an object header on each side: it
// may say no to an allocation that would just have fitted, never yes to one
// that would not.
//
// Public so a test can bite it directly. It does NOT cover allocations made
// inside the DiT, U-Net or VAE modules, which own their own contexts, nor
// backend (CUDA/Vulkan/ROCm) buffer allocation.
// The loaded Wan/DiT denoiser, or null for any other architecture.
//
// Exposed so the server can ask the DEVICE-side capacity question at the moment
// a client reads the frame enumeration, rather than only when the model loaded:
// free GPU memory is shared and moves, and a published ceiling the next request
// refuses is two of our own fields disagreeing.
struct llama_dit_ctx;
LLAMA_API struct llama_dit_ctx * llama_video_diffusion_get_dit(
    struct llama_video_ctx * ctx);

LLAMA_API bool llama_video_diffusion_arena_fits(
    struct ggml_context * ctx, size_t bytes);

// The largest working pool this host will hand one video request, in bytes.
// A policy about how much of the machine one caller may occupy, not a
// capability limit. Defaults to 8 GiB; LLAMA_VIDEO_POOL_BUDGET_MB raises
// or lowers it. Read once per process.
LLAMA_API size_t llama_video_diffusion_pool_budget_bytes(void);

// Does this render FIT, and if not, what would have?
//
// The capacity half of frame validation, and the one that was missing: before
// this, `check_frames` returned true unconditionally for every non-LTX-2.5
// architecture, so the server had no basis on which to refuse and the first
// thing that noticed a request was too large was `ggml_new_object`, from inside
// the render, with abort(). Every architecture has a real constraint here --
// it is just not a grid rule, it is the arena its own latent geometry needs.
//
// `cfg` is whether classifier-free guidance will run; it costs a second
// forward pass and its output tensor per step. Always true for LTX-2.5, which
// sizes its own pool per segment and is not charged against this budget.
//
// `err` receives a complete caller-facing sentence naming the frame count, the
// resolution, the step count, and the largest frame count that WOULD have been
// accepted at that geometry; it is set empty when the function returns true.
LLAMA_API bool llama_video_diffusion_check_capacity(
    enum llama_video_type type,
    int  width,
    int  height,
    int  num_frames,
    int  steps,
    bool cfg,
    char * err,
    size_t err_size);

// The same question against the LOADED model, which knows the resolution it
// renders at and its own default step count and guidance scale. Pass 0 for
// width/height/steps and a cfg_scale of 0 or less to take the model's values;
// pass the request's own when you have them. Returns true for a null context.
//
// `cfg_scale <= 0` is the SAME substitution rule the four legacy entry points
// apply at render time. It used to be `< 0` here, so a caller passing 0.0f for
// "unspecified" -- which is what the server's handler does for an omitted field
// -- had the render costed without guidance and then performed with it, a
// steps*L under-count that turned an honest 400 into an opaque 500.
LLAMA_API bool llama_video_diffusion_check_capacity_for_ctx(
    const struct llama_video_ctx * ctx,
    int  num_frames,
    int  width,
    int  height,
    int  steps,
    float cfg_scale,
    char * err,
    size_t err_size);

// ── WHICH DEVICE COST DOES THIS ARCHITECTURE PAY? ──────────────────────────
//
// Phase 5, Phase-4 review finding 1. Phase 4 gave every video architecture a
// device admission check, but the only test of that work asserted the two
// permissive branches of the shared policy and therefore "passes with
// `return true;` as the entire function body". It could not reject a new
// architecture that forgets to cost itself -- the exact question the review
// asked -- and neither `video_unet_bytes_per_cell` nor the CogVideoX
// derivation had any coverage at all.
//
// This is the declaration table that makes the omission detectable. Every
// `llama_video_type` names the family it is admitted under, the render
// path consults it, and a new enum value falls into UNCLASSIFIED, which
// `llama_video_diffusion_check_capacity_for_ctx` REFUSES loudly instead of
// waving through to a forward pass nothing asked the device about.
enum llama_video_cost_family {
    // A type nobody costed. Not a legal state for a loaded model: admission
    // refuses it, and `test_every_video_type_declares_a_device_cost` fails the
    // build's test suite before it can ship.
    LLAMA_VIDEO_COST_UNCLASSIFIED = 0,
    // Transformer over 3D tokens, Wan's measured residency and its own width.
    LLAMA_VIDEO_COST_DIT_TOKENS = 1,
    // Transformer over 3D tokens with CogVideoX's own patch grid (including a
    // temporal patch size) and its own hidden width.
    LLAMA_VIDEO_COST_COGVIDEO_TOKENS = 2,
    // Convolutional: no tokens, costed per latent cell over the model's own
    // channel_mult ladder.
    LLAMA_VIDEO_COST_UNET_CELLS = 3,
    // Bounded by construction rather than by admission: LTX-2.5 segments the
    // clip instead of building one graph over it, so a whole-clip cost would be
    // a fiction that refuses renders that work.
    LLAMA_VIDEO_COST_SEGMENTED = 4,
    // The detection sentinel. Never a loaded model; load fails before a render.
    LLAMA_VIDEO_COST_NOT_RENDERABLE = 5,
};

LLAMA_API enum llama_video_cost_family llama_video_device_cost_family(
    enum llama_video_type type);

// Activation residency of a U-Net, in bytes per latent cell. `channel_mult` may
// be NULL, in which case the standard [1,2,4,4] Stable-Diffusion ladder
// truncated to `n_levels` is assumed -- SVD's loader keeps a layer count but
// not the multipliers, and that ladder is what it builds. When `channel_mult`
// is non-NULL, `n_levels` is clamped to the four entries
// `llama_unet_params::channel_mult` actually has.
LLAMA_API size_t llama_video_unet_bytes_per_cell(
    int base_channels, const int * channel_mult, int n_levels);

// Latent cells in a convolutional video graph: width x height x frames, no
// patchification, the temporal axis a real axis.
LLAMA_API int64_t llama_video_unet_graph_cells(
    int latent_w, int latent_h, int num_frames);

// Tokens a CogVideoX 3D transformer graph carries for this geometry. Ceiling on
// the temporal axis: a partial temporal patch is still a patch, so flooring
// would under-cost the last chunk of a clip.
LLAMA_API int64_t llama_video_cogvideo_graph_tokens(
    int patch_size, int patch_size_t,
    int latent_w, int latent_h, int num_frames);

// Peak device bytes CogVideoX's JOINT ATTENTION needs, on its own axis.
//
// This term exists because the residency model below cannot see it. CogVideoX
// attends over ONE sequence -- [text; video] -- so the cost is quadratic in
// `joint_tokens`, and a per-token linear model is off by the sequence length.
// Measured at the default 720x480x49 geometry: 17550 video tokens + 226 text
// = 17776, 30 heads, and the score tensor ALONE is 35.3 GiB against a linear
// estimate of 1.51 GiB -- 23x under.
//
//   flash_attn = false: `ggml_mul_mat` + `ggml_soft_max_ext` materialise
//                       [S, S, heads] f32, and the softmax result is a second
//                       tensor of the same size when the allocator cannot run
//                       it in place. Two copies.
//   flash_attn = true:  `ggml_flash_attn_ext` never materialises the scores.
//                       ZERO -- the q/k/v/out tensors are linear in S and the
//                       residency term already carries them.
//
// Returns 0 for a degenerate geometry, and for the flash path.
LLAMA_API size_t llama_video_cogvideo_attn_bytes(
    int num_heads, int64_t joint_tokens, bool flash_attn);

// Total device bytes a CogVideoX 3D transformer graph needs for this geometry:
// the per-token residency PLUS the quadratic attention term above.
//
// `text_len` is the prompt length the model pads to (`max_text_seq_length`,
// 226 on every released CogVideoX) and it is part of the sequence, not a
// separate stream -- passing 0 costs a text-free model, which no CogVideoX is.
LLAMA_API size_t llama_video_cogvideo_graph_bytes(
    int hidden_dim, int patch_size, int patch_size_t,
    int latent_w, int latent_h, int num_frames,
    int text_len, int num_heads, bool flash_attn);

// ── IS THE "FORWARD PASS FAILED" FAULT ARMED? ──────────────────────────────
//
// Phase 4. The Phase-3 review's closing recommendation was to replace the
// argument that forward-fail -> 500 is unreachable with a TEST, because the
// path is reachable (TOCTOU on live device memory, and a per-token cost that is
// calibrated rather than proven) and "an untested reachable failure path is how
// this review's original blocker got written in the first place".
//
// True only when `LLAMA_VIDEO_FAULT_FORWARD` is exactly `fail`. Reading it
// is side-effect free; arming it makes every denoise step report failure, which
// is the state the fifteen forward guards produce. Exposed so a test can assert
// the DISARMED default as well as the armed behaviour -- a fault hook that
// could be left on is worse than no hook.
LLAMA_API bool llama_video_diffusion_forward_fault_armed(void);

// Check if the pipeline is ready for generation
LLAMA_API bool llama_video_diffusion_is_ready(const struct llama_video_ctx * ctx);

// Set progress callback
LLAMA_API void llama_video_diffusion_set_progress_callback(
    struct llama_video_ctx * ctx,
    llama_video_progress_callback callback,
    void * user_data);

// Ask the running render to stop. The flag is read once per denoising step, so
// the render ends within a step rather than at the next segment boundary, and
// the render function returns nullptr.
//
// This exists because /v1/videos/cancel used to cancel the IMAGE diffusion
// context and answer {"status":"cancelled"} regardless: the acknowledgement was
// real, the cancellation was not, and a 60 second clip kept rendering after the
// user pressed Stop.
//
// Cleared at the start of every render, so a cancel that arrives between renders
// does not kill the next one.
LLAMA_API void llama_video_diffusion_cancel(struct llama_video_ctx * ctx);

//
// Memory optimization configuration
//

// Set memory optimization parameters for an existing context
LLAMA_API void llama_video_diffusion_set_memory_params(
    struct llama_video_ctx * ctx,
    struct llama_memory_params params);

// Get current memory optimization parameters
LLAMA_API struct llama_memory_params llama_video_diffusion_get_memory_params(
    const struct llama_video_ctx * ctx);

// Get estimated VRAM usage for video generation with current settings
// Returns estimated peak VRAM in bytes, or 0 if cannot be estimated
LLAMA_API size_t llama_video_diffusion_estimate_vram(
    const struct llama_video_ctx * ctx,
    int width,
    int height,
    int num_frames);

// Auto-configure memory settings based on available VRAM
// available_vram_mb: Available VRAM in MB (0 = auto-detect)
// Returns configured memory parameters
LLAMA_API struct llama_memory_params llama_video_diffusion_auto_memory_config(
    const struct llama_video_ctx * ctx,
    int width,
    int height,
    int num_frames,
    size_t available_vram_mb);

//
// Low-level API (for advanced users)
//

// Create initial noise latents for video (batch of frames)
// Returns: Noise tensor with shape [num_frames, 4, H/8, W/8]
LLAMA_API struct ggml_tensor * llama_video_diffusion_create_noise(
    struct llama_video_ctx * ctx,
    struct ggml_context * gctx,
    int width,
    int height,
    int num_frames,
    int64_t seed);

// Encode video frames to latent space
// Returns: Latent tensor with shape [num_frames, 4, H/8, W/8]
LLAMA_API struct ggml_tensor * llama_video_diffusion_encode_frames(
    struct llama_video_ctx * ctx,
    struct ggml_context * gctx,
    const struct llama_video * video);

// Decode latents to video frames
// Returns: Newly allocated video
LLAMA_API struct llama_video * llama_video_diffusion_decode_latents(
    struct llama_video_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * latents,
    int fps);

// Perform temporal attention across frames
// x: Input tensor [num_frames, channels, height, width]
// Returns: Output tensor with temporal coherence
LLAMA_API struct ggml_tensor * llama_video_temporal_attention(
    struct llama_video_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * x);

// Perform a single denoising step for video with CFG
// Returns the denoised latents
LLAMA_API struct ggml_tensor * llama_video_diffusion_denoise_step(
    struct llama_video_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * latents,
    struct ggml_tensor * text_embed,
    struct ggml_tensor * uncond_embed,
    int timestep,
    float cfg_scale);

//
// Motion module API (AnimateDiff)
//

struct llama_motion_module_ctx;

// Load motion module from GGUF file
LLAMA_API struct llama_motion_module_ctx * llama_motion_module_load(
    const char * path);

// Free motion module
LLAMA_API void llama_motion_module_free(struct llama_motion_module_ctx * ctx);

// Apply motion module to U-Net features
// This adds temporal attention after spatial attention
LLAMA_API struct ggml_tensor * llama_motion_module_forward(
    struct llama_motion_module_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * spatial_features,
    int num_frames);

//
// SVD (Stable Video Diffusion) specific API
//

// SVD 3D U-Net context (forward declaration in header, full definition in cpp)
struct llama_svd_unet_ctx;

// Load SVD 3D U-Net from GGUF
LLAMA_API struct llama_svd_unet_ctx * llama_svd_unet_load(
    const char * path);

// Free SVD U-Net
LLAMA_API void llama_svd_unet_free(struct llama_svd_unet_ctx * ctx);

// SVD U-Net forward pass
LLAMA_API struct ggml_tensor * llama_svd_unet_forward(
    struct llama_svd_unet_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * latents,       // [B, C, T, H, W]
    struct ggml_tensor * timestep,      // Timestep embedding
    struct ggml_tensor * image_embed,   // Image conditioning
    struct ggml_tensor * svd_cond);     // Motion/FPS/noise_aug conditioning

//
// CogVideoX's own noise schedule (CogVideoXDDIMScheduler)
//
// This is a SEPARATE object from llama_scheduler on purpose, and the
// reason is a hard numerical fact rather than a preference.
//
// `llama-scheduler.cpp` documents one rule for the whole file: every
// non-flow-match scheme in this codebase is SIGMA-space, so it is seeded at
// sigmas[0] ~= 14.61 and fed c_in = 1/sqrt(sigma^2 + 1). CogVideoX cannot
// join that family:
//
//   * Its config sets `rescale_betas_zero_snr: true`, which drives
//     alphas_cumprod[999] to EXACTLY 0.0 (measured against diffusers 0.40:
//     [998] = 6.2307884674e-08, [999] = 0.0). sigma = sqrt((1-a)/a) is
//     therefore infinite at the first step. There is no sigma to scale by --
//     not a large one, an undefined one.
//   * `CogVideoXDDIMScheduler.scale_model_input` is the identity and
//     `init_noise_sigma` is 1.0, so c_in is 1 and the latent is seeded at
//     unit variance. Applying 1/sqrt(sigma^2+1) here would be the mirror of
//     the bug that rule was written to prevent.
//   * It applies an SNR shift, `alphas_cumprod /= (s + (1-s)*alphas_cumprod)`
//     with s = 3.0, BEFORE the zero-terminal-SNR rescale. Neither operation
//     has an expression in sigma space.
//
// So the schedule below is kept in ALPHA space -- the quantity the reference
// actually integrates -- and the shared scheduler's invariant is left intact
// rather than widened with a special case that would weaken it for the twelve
// schemes it is correct for.
//
struct llama_cogvideo_schedule;

// Build the schedule. Every argument comes from the checkpoint's
// scheduler_config.json (written into the GGUF by
// convert_cogvideox_to_gguf.py as cogvideo.scheduler.*), so a 2b/5B/1.5
// difference is data, not a code path.
LLAMA_API struct llama_cogvideo_schedule * llama_cogvideo_schedule_create(
    int   num_train_timesteps,   // 1000
    float beta_start,            // 0.00085
    float beta_end,              // 0.012
    float snr_shift_scale,       // 3.0
    int   rescale_betas_zero_snr,// 1
    int   set_alpha_to_one);     // 1

LLAMA_API void llama_cogvideo_schedule_free(struct llama_cogvideo_schedule * s);

// Select the inference timesteps ("trailing" spacing). Returns the count, or
// -1 on refusal (n <= 0, or n > num_train_timesteps).
LLAMA_API int llama_cogvideo_schedule_set_steps(
    struct llama_cogvideo_schedule * s, int num_inference_steps);

// i-th inference timestep, or -1 if out of range.
LLAMA_API int llama_cogvideo_schedule_timestep(
    const struct llama_cogvideo_schedule * s, int i);

// alphas_cumprod[t], or -1.0f if t is out of range.
LLAMA_API float llama_cogvideo_schedule_alpha_cumprod(
    const struct llama_cogvideo_schedule * s, int t);

// The input scale this schedule requires. It is 1 at every timestep -- the
// reference's scale_model_input is the identity. Present as a function so a
// caller that asks the question gets the answer from the schedule rather than
// from the sigma-space default it would otherwise inherit.
LLAMA_API float llama_cogvideo_schedule_input_scale(
    const struct llama_cogvideo_schedule * s, int timestep);

// One DDIM step with v-prediction. `prev` may alias `sample`.
// Returns false and leaves `prev` untouched on bad arguments.
LLAMA_API bool llama_cogvideo_schedule_step(
    struct llama_cogvideo_schedule * s,
    const float * model_output,
    int           timestep,
    const float * sample,
    float *       prev,
    size_t        n_elements);

//
// CogVideoX 3D DiT (Diffusion Transformer) specific API
//

// CogVideoX 3D DiT context (forward declaration in header, full definition in cpp)
struct llama_cogvideo_dit_ctx;

// Load CogVideoX 3D DiT from GGUF
LLAMA_API struct llama_cogvideo_dit_ctx * llama_cogvideo_dit_load(
    const char * path);

// Free CogVideoX DiT
LLAMA_API void llama_cogvideo_dit_free(struct llama_cogvideo_dit_ctx * ctx);

// Config the conditioning has to match. `max_text_seq_length` is 226 on both
// CogVideoX-2b and -5b; the forward REFUSES any other width, because the joint
// position table places the video block at exactly that offset.
LLAMA_API int llama_cogvideo_dit_max_text_seq_length(
    const struct llama_cogvideo_dit_ctx * ctx);
LLAMA_API int llama_cogvideo_dit_text_embed_dim(
    const struct llama_cogvideo_dit_ctx * ctx);

// CogVideoX T5 conditioning: [text_embed_dim, max_text_seq_length] in `gctx`.
//
// PADS THE TOKENS, NOT THE EMBEDDING. The reference tokenizes with
// padding="max_length", max_length=226, truncation=True,
// add_special_tokens=True, and then calls the encoder with NO attention mask
// -- so T5 runs over all 226 positions and the pad rows come back carrying
// real activations (measured row norm 8.65 at the first pad position, not 0).
// Zero-filling the output the way the wan/mochi branches do is DIFFERENT
// conditioning, not an approximation of this one.
//
// Pass `max_text_seq_length` from the DiT context. `prompt` may be NULL or ""
// -- the empty string is the CFG unconditional branch and encodes to a single
// EOS plus 225 pads, which is not a zero tensor either.
struct llama_text_encoder_ctx;
LLAMA_API struct ggml_tensor * llama_cogvideo_encode_prompt(
    struct llama_text_encoder_ctx * te,
    struct ggml_context * gctx,
    const char * prompt,
    int max_text_seq_length);

// CogVideoX DiT forward pass
LLAMA_API struct ggml_tensor * llama_cogvideo_dit_forward(
    struct llama_cogvideo_dit_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * latents,       // [B, C, T, H, W]
    struct ggml_tensor * timestep,      // Timestep embedding
    struct ggml_tensor * text_embed);   // T5 text embeddings

// ── COGVIDEOX CAUSAL 3-D VAE DECODER ───────────────────────────────────────
//
// Implementation and the full architecture notes: src/llama-cogvideox-vae.cpp.
struct llama_cogvideo_vae_ctx;

LLAMA_API struct llama_cogvideo_vae_ctx * llama_cogvideo_vae_load(
    const char * path);
LLAMA_API void llama_cogvideo_vae_free(struct llama_cogvideo_vae_ctx * ctx);

LLAMA_API float llama_cogvideo_vae_scaling_factor(
    const struct llama_cogvideo_vae_ctx * ctx);
LLAMA_API int llama_cogvideo_vae_frame_batch(
    const struct llama_cogvideo_vae_ctx * ctx);
LLAMA_API int llama_cogvideo_vae_latent_channels(
    const struct llama_cogvideo_vae_ctx * ctx);

// ── the im2col budget ──────────────────────────────────────────────────────
//
// Bytes ONE convolution's im2col materialisation may occupy. `ggml_conv_3d` is
// im2col + mul_mat and it MATERIALISES the matrix, so the widest site in this
// decoder wants 115.7 GiB in a single tensor at CogVideoX's own 720x480x49
// default. The decoder splits that convolution along its OUTPUT HEIGHT axis --
// the exactness argument is `vae_causal_conv3d`'s in src/llama-vae.cpp,
// and it is exact rather than approximate, so results must be BIT-IDENTICAL
// across budgets.
//
// UNLIKE wan's and LTX-2.5's, this bound is a MEMORY bound, not a dispatch-time
// bound, so it applies on the CPU too. Theirs return 0 (no ceiling) off a GPU
// backend because they exist to keep one Vulkan dispatch under the amdgpu
// ring timeout; reusing them here would remove the cap on the path that most
// needs it.
//
// 0 means NO MEMORY BOUND. It does not mean no bound at all: every conv is
// still held under `llama_vae_conv3d_max_im2col_elements` (2^30 elements,
// 4 GiB of F32), which is an INDEX-SPACE ceiling -- ggml_conv_3d's mul_mat
// addresses the im2col in 32 bits inside the GEMM -- and therefore applies
// whatever the memory budget says. The default is 1 GiB; see the derivation on
// `llama_cogvideo_vae_default_im2col_budget` in the .cpp -- 256 MiB is
// BELOW one output row of the widest site and degenerates to 480 one-row
// pieces. `LLAMA_COGVIDEO_VAE_CONV_CHUNK_MB` overrides it.
LLAMA_API size_t llama_cogvideo_vae_default_im2col_budget(void);

// Output rows one conv piece may cover, given the bytes one output row of
// im2col costs and the RAW budget. This is the single derivation the graph
// builder, `llama_cogvideo_vae_decode_bytes` and the graph-node arena
// sizer all share: it applies the memory budget AND the index-space ceiling,
// in that order. `rows < oh` is the honest "does this convolution split?"
// predicate -- the budget's own value is not, because 0 and SIZE_MAX both
// still clamp to the index cap.
LLAMA_API int64_t llama_cogvideo_vae_conv_rows(int64_t oh, size_t per_row_bytes,
                                                          size_t raw_budget);
LLAMA_API void   llama_cogvideo_vae_set_im2col_budget(
    struct llama_cogvideo_vae_ctx * ctx, size_t bytes);
LLAMA_API size_t llama_cogvideo_vae_get_im2col_budget(
    const struct llama_cogvideo_vae_ctx * ctx);

// Widest height-piece count the LAST decode emitted, for the 3-D convolutions
// (`three_d` non-zero) or the upsampler's 2-D ones. 1 means nothing split.
//
// Not instrumentation -- it is the only way a bit-identity test across budgets
// can prove it compared anything. Deriving `KD` with wan's weight layout
// silently disables the 3-D split and leaves every golden check green, which
// is a measured negative result. The two counters are SEPARATE for the same
// reason: a single maximum reads 64 from the still-working 2-D split and hides
// exactly that regression.
LLAMA_API int64_t llama_cogvideo_vae_last_conv_pieces(int three_d);

// Pixel frames a latent frame count decodes to.
//
// NOT `r * LF`, and not always `r * (LF - 1) + 1`. The temporal upsamplers'
// odd-frame rule fires only on an odd frame count, so an EVEN latent frame
// count gives `r * LF` and an odd one `r * (LF - 1) + 1`. Real CogVideoX uses
// odd counts (13 latent -> 49 frames); the even branch exists because a chunk
// boundary can produce one.
LLAMA_API int64_t llama_cogvideo_vae_decoded_frames(
    int64_t latent_frames, int temporal_compression_ratio);

// THE CHUNK WALK, AS ARITHMETIC A TEST CAN REACH.
//
// The reference `AutoencoderKLCogVideoX._decode` walks the temporal axis in
// `num_latent_frames_batch_size` steps with the remainder folded into the FIRST
// batch, so 13 latent frames at fb=2 is 3,2,2,2,2,2 and not 2,2,2,2,2,3. That
// was transcribed correctly and then ended in a raw `memcpy`, where the
// reference ends in a torch slice -- and `z[:, :, start:end]` CLAMPS while a
// memcpy does not. At `latent_frames < frame_batch` (LF=1 with this
// checkpoint's fb=2, i.e. `--frames 1..4`) the walk produced a span of 3 frames
// out of a 1-frame latent and read 2*W*H*C floats past the end of the input.
//
// It is exposed rather than fixed in place because the failure is pure integer
// arithmetic: a test can enumerate every (latent_frames, frame_batch) pair and
// assert the spans tile [0, latent_frames) exactly, with no model file and no
// allocation. `llama_cogvideo_vae_chunk_count` returns the number of
// chunks; `_chunk_span` fills `start` and `n_frames` for one of them and
// returns false for an out-of-range index.
LLAMA_API int64_t llama_cogvideo_vae_chunk_count(
    int64_t latent_frames, int frame_batch, bool chunked);

LLAMA_API bool llama_cogvideo_vae_chunk_span(
    int64_t latent_frames, int frame_batch, bool chunked, int64_t index,
    int64_t * start, int64_t * n_frames);

// Decode. `latents` is [W, H, latent_frames, latent_channels]; the result is
// [W*8, H*8, decoded_frames, out_channels] in the caller's context.
//
// `chunked` selects the reference `_decode`'s frame batching. It is NOT an
// optimisation flag -- chunked and single-shot decodes genuinely DIFFER
// (measured max|diff| 5.6e-02 at LF=6, because the temporal upsampler's
// first-frame rule fires per chunk). The pipeline must pass true; a parity
// test against the reference's own single-shot `decoder_full` passes false.
LLAMA_API struct ggml_tensor * llama_cogvideo_vae_decode(
    struct llama_cogvideo_vae_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * latents,
    bool chunked);

// Peak device bytes a CogVideoX VAE decode graph needs.
//
// Calibrated with COGVIDEOX'S OWN constants, not wan's: the widest activation
// in this decoder is `up_block_2`'s output at the FULL spatial resolution and
// the full decoded frame count, and the temporal axis is a real axis here, so
// the cost is temporal-aware in the sense that finding 6fd16193f established.
//
// `im2col_budget` must be the SAME value the decode will run at (see above).
// The dominant term is one im2col PIECE, not the whole convolution, and a
// model that costs the unsplit tensor refuses every real geometry for an
// allocation the builder no longer makes. 0 costs it unsplit.
LLAMA_API size_t llama_cogvideo_vae_decode_bytes(
    int latent_w, int latent_h, int latent_frames,
    const int * block_out_channels, int n_blocks,
    int temporal_compression_ratio, int spatial_compression_ratio,
    int frame_batch, size_t im2col_budget);

// The decode cost for a LOADED VAE, so a caller does not have to restate the
// checkpoint's own `block_out_channels` / compression ratios / frame_batch /
// im2col budget to ask the question. The render tool hardcoded all four.
LLAMA_API size_t llama_cogvideo_vae_decode_bytes_for(
    const struct llama_cogvideo_vae_ctx * ctx,
    int latent_w, int latent_h, int latent_frames);

// Bytes the loaded weights occupy, on whichever backend they were placed.
LLAMA_API size_t llama_cogvideo_vae_weight_bytes(
    const struct llama_cogvideo_vae_ctx * ctx);
LLAMA_API size_t llama_cogvideo_dit_weight_bytes(
    const struct llama_cogvideo_dit_ctx * ctx);

// ── THE COMPOSED ADMISSION ─────────────────────────────────────────────────
//
// ONE refusal with ALL the terms, which is what the three separate checks
// before it could not give. Review finding 5/6: the render tool's "admission"
// block was a bare `fprintf` with no comparison -- the entire height-split
// budget produced an honest number no control flow read -- and
// `check_capacity_for_ctx` made three sequential refusals against three
// DIFFERENT budgets, so a request under all three was admitted and could still
// exhaust the host.
//
// THE COST MODEL, stated because a peak model that is not stated is not
// auditable:
//
//     peak = weights(DiT) + weights(VAE) + max(graph(DiT), graph(VAE))
//
// The two graphs are NOT summed: the denoise loop finishes before the decode
// graph is built, so only one is live at a time. The two WEIGHT sets ARE
// summed, because a server holds both for the life of the request. That makes
// the number exact for a server and conservative for `cogvideox-render`, which
// frees the DiT before decoding -- and conservative in the direction that
// refuses rather than the direction that OOMs.
//
// `budget` of 0 asks `llama_video_diffusion_decode_budget_bytes()`.
// Either context may be NULL, in which case its two terms are zero.
// On refusal `err` gets a message naming EVERY term, so the arithmetic can be
// checked against the log rather than trusted.
LLAMA_API bool llama_cogvideo_admit(
    const struct llama_cogvideo_dit_ctx * dit,
    const struct llama_cogvideo_vae_ctx * vae,
    int latent_w, int latent_h, int latent_frames,
    size_t budget, char * err, size_t err_size);

// Encode image for SVD conditioning
// Returns: SVD image embedding tensor
LLAMA_API struct ggml_tensor * llama_svd_encode_image(
    struct llama_video_ctx * ctx,
    struct ggml_context * gctx,
    const struct llama_image * image);

// Create SVD additional conditioning (motion bucket, fps, etc.)
LLAMA_API struct ggml_tensor * llama_svd_create_conditioning(
    struct llama_video_ctx * ctx,
    struct ggml_context * gctx,
    int motion_bucket_id,
    int fps,
    float noise_aug_strength);

//
// Memory-optimized operations for video
//

// Decode video latents using tiled decoding per frame
// Reduces peak memory usage for high-resolution videos
// tile_size: Size of each tile (e.g., 512)
// overlap:   Overlap between tiles in pixels (e.g., 64)
// Returns: Newly allocated video that must be freed with llama_video_diffusion_free_video()
LLAMA_API struct llama_video * llama_video_diffusion_decode_latents_tiled(
    struct llama_video_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * latents,
    int fps,
    int tile_size,
    int overlap);

// Encode video frames using tiled encoding
// Reduces peak memory usage for high-resolution videos
LLAMA_API struct ggml_tensor * llama_video_diffusion_encode_frames_tiled(
    struct llama_video_ctx * ctx,
    struct ggml_context * gctx,
    const struct llama_video * video,
    int tile_size,
    int overlap);

// Perform a single video denoising step with attention slicing
// Reduces peak VRAM by processing attention in chunks
// num_slices: Number of slices (0 = auto based on memory_params)
LLAMA_API struct ggml_tensor * llama_video_diffusion_denoise_step_sliced(
    struct llama_video_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * latents,
    struct ggml_tensor * text_embed,
    struct ggml_tensor * uncond_embed,
    int timestep,
    float cfg_scale,
    int num_slices);

// Request-scoped LTX-2.5 TaylorSeer profile & telemetry (zero global mutable state).
// `profile` matches enum ltx2_taylor_profile (0=off, 1=quality, 2=balanced, 3=turbo).
LLAMA_API int llama_video_diffusion_set_taylor_profile(
    struct llama_video_ctx * ctx,
    int profile);
LLAMA_API int llama_video_diffusion_get_taylor_profile(
    const struct llama_video_ctx * ctx);
LLAMA_API bool llama_video_diffusion_get_last_taylor_telemetry(
    const struct llama_video_ctx * ctx,
    int   * n_steps,
    int   * steps_computed,
    int   * steps_extrapolated,
    float * effective_speedup_est);

#ifdef __cplusplus
}
#endif

#endif // LLAMA_VIDEO_DIFFUSION_H
