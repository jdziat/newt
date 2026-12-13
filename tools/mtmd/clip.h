#pragma once

#include "ggml.h"
#include "mtmd.h"

#include <stddef.h>
#include <stdint.h>

// !!! Internal header, to be used by mtmd only !!!

#define MTMD_INTERNAL_HEADER

struct clip_ctx;

struct clip_image_size {
    int width;
    int height;
};

struct clip_image_f32;
struct clip_image_u8_batch;
struct clip_image_f32_batch;

enum clip_modality {
    CLIP_MODALITY_VISION,
    CLIP_MODALITY_AUDIO,
};

enum clip_flash_attn_type {
    CLIP_FLASH_ATTN_TYPE_AUTO     = -1,
    CLIP_FLASH_ATTN_TYPE_DISABLED = 0,
    CLIP_FLASH_ATTN_TYPE_ENABLED  = 1,
};

struct clip_context_params {
    bool use_gpu;
    enum clip_flash_attn_type flash_attn_type;
    int image_min_tokens;
    int image_max_tokens;
    bool warmup;
    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;
};

struct clip_init_result {
    struct clip_ctx * ctx_v; // vision context
    struct clip_ctx * ctx_a; // audio context
};

struct clip_init_result clip_init(const char * fname, struct clip_context_params ctx_params);

void clip_free(struct clip_ctx * ctx);

size_t clip_embd_nbytes(const struct clip_ctx * ctx);
size_t clip_embd_nbytes_by_img(const struct clip_ctx * ctx, int img_w, int img_h);

int32_t clip_get_image_size (const struct clip_ctx * ctx);
int32_t clip_get_patch_size (const struct clip_ctx * ctx);
int32_t clip_get_hidden_size(const struct clip_ctx * ctx);

// TODO: should be enum, not string
const char * clip_patch_merge_type(const struct clip_ctx * ctx);

int clip_n_output_tokens(const struct clip_ctx * ctx, struct clip_image_f32 * img);

// for M-RoPE, this will be the number of token positions in X and Y directions
// for other models, X will be the total number of tokens and Y will be 1
int clip_n_output_tokens_x(const struct clip_ctx * ctx, struct clip_image_f32 * img);
int clip_n_output_tokens_y(const struct clip_ctx * ctx, struct clip_image_f32 * img);

// this should be equal to the embedding dimension of the text model
int clip_n_mmproj_embd(const struct clip_ctx * ctx);

struct clip_image_size      * clip_image_size_init(void);
struct clip_image_u8        * clip_image_u8_init (void);
struct clip_image_f32       * clip_image_f32_init(void);
struct clip_image_f32_batch * clip_image_f32_batch_init(void); // only used by libllava

// nx, ny are the output image dimensions
unsigned char * clip_image_u8_get_data(struct clip_image_u8 * img, uint32_t * nx, uint32_t * ny);

void clip_image_size_free (struct clip_image_size * img_size);
void clip_image_u8_free (struct clip_image_u8  * img);
void clip_image_f32_free(struct clip_image_f32 * img);
void clip_image_u8_batch_free (struct clip_image_u8_batch  * batch);
void clip_image_f32_batch_free(struct clip_image_f32_batch * batch);

// use for accessing underlay data of clip_image_f32_batch
size_t clip_image_f32_batch_n_images(const struct clip_image_f32_batch * batch); // equivalent to batch->size()
size_t clip_image_f32_batch_nx(const struct clip_image_f32_batch * batch, int idx); // equivalent to batch[idx]->nx
size_t clip_image_f32_batch_ny(const struct clip_image_f32_batch * batch, int idx); // equivalent to batch[idx]->ny
struct clip_image_f32 * clip_image_f32_get_img(const struct clip_image_f32_batch * batch, int idx); // equivalent to batch[idx]->data

/**
 * Build image from pixels decoded by other libraries instead of stb_image.h for better performance.
 * The memory layout is RGBRGBRGB..., input buffer length must be 3*nx*ny bytes
 */
void clip_build_img_from_pixels(const unsigned char * rgb_pixels, int nx, int ny, struct clip_image_u8 * img);

/** preprocess img and store the result in res_imgs, pad_to_square may be overridden to false depending on model configuration */
bool clip_image_preprocess(struct clip_ctx * ctx, const struct clip_image_u8 * img, struct clip_image_f32_batch * res_imgs );

// Video (Qwen4, W8d). A clip is n_frames (>= 2) RGB frames of one size; the processor pairs frame 2g with 2g+1 (the last frame is repeated when n_frames
// is odd) into one temporal patch, and every pair is encoded like an image whose patch embedding sees two different frames. `groups` receives
// ceil(n_frames / 2) entries of the batch (clip_image_f32 with buf = frame 2g, buf2 = frame 2g+1, all of the same resized size).
// The resized size is the Qwen3VLVideoProcessor smart_resize of the whole clip (t_bar * h * w within video_min_pixels .. video_max_pixels), further
// reduced so that one group keeps at most hparams.video_max_group_tokens merged tokens.
bool clip_has_video(const struct clip_ctx * ctx);
bool clip_video_preprocess(struct clip_ctx * ctx, const struct clip_image_u8 * const * frames, size_t n_frames, struct clip_image_f32_batch * groups);
// the resized frame size clip_video_preprocess uses (0 x 0 when the clip is not acceptable: fewer than 2 frames, aspect ratio over 200)
struct clip_image_size clip_video_target_size(const struct clip_ctx * ctx, size_t n_frames, int width, int height);

struct ggml_tensor * clip_get_newline_tensor(const struct clip_ctx * ctx);

bool clip_image_encode      (struct clip_ctx * ctx, int n_threads, struct clip_image_f32 * img, float * vec);
bool clip_image_batch_encode(struct clip_ctx * ctx, int n_threads, const struct clip_image_f32_batch * imgs, float * vec);

int clip_is_minicpmv(const struct clip_ctx * ctx);
bool clip_is_glm(const struct clip_ctx * ctx);
bool clip_is_llava(const struct clip_ctx * ctx);
// note for contributor: this clip_is_(model) pattern is deprecated
//                       do NOT add new functions like this

bool clip_encode_float_image (struct clip_ctx * ctx, int n_threads, float * img, int h, int w, float * vec);

// use by audio input
void clip_image_f32_batch_add_mel(struct clip_image_f32_batch * batch, int n_mel, int n_frames, float * mel);

bool clip_has_vision_encoder(const struct clip_ctx * ctx);
bool clip_has_audio_encoder(const struct clip_ctx * ctx);
bool clip_has_whisper_encoder(const struct clip_ctx * ctx);

// Set/get a LoRA adapter on the vision encoder (for training).
// Non-owning: caller must ensure the adapter outlives the clip_ctx.
// Not thread-safe: must not be called concurrently with clip_image_encode.
struct llama_adapter_lora;
void clip_set_lora(struct clip_ctx * ctx, struct llama_adapter_lora * lora, float scale);
struct llama_adapter_lora * clip_get_lora(const struct clip_ctx * ctx);

// Create a new LoRA adapter for the vision encoder with random initialization.
// Iterates clip_model layers, creates A/B pairs for tensors matching target_modules.
// target_modules: array of partial name patterns (e.g., "attn_q", "ffn_up").
// If target_modules is NULL, targets all 2D weight tensors.
// Returns nullptr on failure. Caller owns the returned adapter.
struct llama_adapter_lora * clip_adapter_lora_create(
    struct clip_ctx * ctx,
    int rank,
    float alpha,
    const char ** target_modules,
    int n_target_modules,
    ggml_backend_buffer_type_t buft);

// Run one backward step through the vision encoder to update LoRA parameters.
//
// Given the gradient of the LLM loss w.r.t. vision embeddings (embd_grad),
// this function:
//   1. Re-runs the clip forward pass with LoRA (re-encoding the image)
//   2. Constructs a proxy loss: L = sum(clip_output * embd_grad)
//      so that dL/d(clip_output) = embd_grad (chain rule from LLM loss)
//   3. Builds a backward graph to compute dL/d(LoRA_A) and dL/d(LoRA_B)
//   4. Applies SGD: param -= learning_rate * grad
//
// The image must already be preprocessed (clip_image_f32).
// embd_grad must have exactly n_output_tokens * clip_n_mmproj_embd(ctx) floats.
// Returns true on success, false if no LoRA is set or computation fails.
bool clip_backward_lora_step(
    struct clip_ctx * ctx,
    int n_threads,
    struct clip_image_f32 * img,
    const float * embd_grad,
    int n_output_tokens,
    float learning_rate);

// Full finetune backward step: update ALL ViT weights using gradient bridge.
// Same proxy-loss approach as clip_backward_lora_step, but marks all model
// weights as trainable parameters and uses AdamW with momentum state.
// Returns true on success.
bool clip_backward_full_step(
    struct clip_ctx * ctx,
    int n_threads,
    struct clip_image_f32 * img,
    const float * embd_grad,
    int n_output_tokens,
    float learning_rate);

// Save vision LoRA adapter weights to a GGUF file
// Returns true on success, false on failure
bool clip_adapter_lora_save(const struct clip_ctx * ctx, const char * path);

// Load a vision LoRA adapter from a GGUF file and attach to clip context
// Returns the loaded adapter, or nullptr on failure
// Caller owns the returned adapter
struct llama_adapter_lora * clip_adapter_lora_load(struct clip_ctx * ctx, const char * path, float scale);
