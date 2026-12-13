// Internal declarations for the image diffusion pipeline (src/llama-diffusion.cpp).
// Not part of the public API -- exposed only so the unit tests can exercise pure
// helpers that would otherwise need a loaded model.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

// Metadata-only defaults used by convenience loaders. Direct load_unified
// callers supply their own params and do not pass through this helper.
struct llama_diffusion_params;
struct llama_diffusion_params diffusion_load_default_params(const char * path);

// Reference-style truncation of a Qwen chat-template token stream.
//
// The stream is `[prefix | prompt | suffix]`: `prefix_len` template/system tokens,
// the user's prompt, then `suffix_len` assistant-turn tokens. The reference pipeline
// truncates the PROMPT (`truncation=True` on `prefix + prompt`) and then concatenates
// the suffix, so the suffix always survives and the total length is exactly the cap.
//
// No-op when `max <= 0` or the stream already fits. When the stream is longer than
// `max`, prompt tokens are dropped from the END of the prompt (the head of the prompt
// survives) and `toks.size() == max` on return. If the fixed prefix and suffix alone
// do not fit in `max`, the last `max` tokens are kept so the suffix still survives.
void qwen_template_truncate(std::vector<int32_t> & toks, int prefix_len, int suffix_len, int max);

// Test hook for the Krea-2-Turbo text conditioning path.
//
// Runs exactly what llama_diffusion_generate runs for krea2 -- the Qwen chat
// template, the Qwen3-VL-4B 12-tap encode and the DiT-side text-fusion refiner --
// and returns the fused text stream [refiner_dim, txt_seq] in `gctx`.
//
// `out_tokens` (optional) receives the FULL token id stream that was fed to the
// encoder, and `out_mask` (optional) the matching key-padding mask AFTER the
// 34-token system-prefix drop (1.0 = valid, 0.0 = PAD), so a parity harness can
// diff the tokenization against the reference before comparing numbers.
//
// Declared here rather than in the public header because it exists only so
// tests/test-diffusion.cpp can reach a static pipeline-internal function.
struct llama_diffusion_ctx;
struct ggml_context;
struct ggml_tensor;

// The PRE-FUSION half of that path, split out so a caller that wants the raw
// encoder capture does not have to re-encode: the Qwen chat template plus the
// Qwen3-VL-4B 12-tap encode, with the 34-token system-prefix drop applied, and
// NOTHING DiT-side. The result is [taps * tap_dim, rows] (30720 = 12 x 2560 on
// the shipped bundle) with the stacked tap dimension fastest.
//
// This is the checkpoint-INDEPENDENT part of Krea-2 conditioning: the taps come
// from the text encoder, which every krea2 checkpoint shares, while fusion runs
// through per-checkpoint `txtfusion` weights. `out_tokens` / `out_mask` carry
// the same contract as krea2_encode_and_fuse_text below.
//
// The DiT's text mask is NOT installed here (nothing is fused), so calling this
// leaves the resident DiT exactly as it was found.
struct ggml_tensor * krea2_encode_text_taps(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    const char * prompt,
    std::vector<int32_t> * out_tokens,
    std::vector<float> * out_mask);

struct ggml_tensor * krea2_encode_and_fuse_text(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    const char * prompt,
    std::vector<int32_t> * out_tokens,
    std::vector<float> * out_mask);

// Area (box) downscale of a packed RGB buffer for the Krea-2 grounding step,
// matching the reference node's `common_upscale(..., "area", "disabled")`:
// aspect preserved, no crop, and DOWNSCALE ONLY.
//
// When `grounding_px <= 0` or the longest side already fits, `dst` is left
// UNTOUCHED and `dst_w`/`dst_h` come back as the source dimensions -- an empty
// `dst` is how the caller learns to keep using the source pixels. Otherwise
// `dst` is resized to `dst_w * dst_h * 3` and filled.
void krea2_area_downscale_rgb(
    const unsigned char * src, int src_w, int src_h,
    std::vector<unsigned char> & dst, int & dst_w, int & dst_h,
    int grounding_px);

// Merged visual-token count one reference image will produce, given the
// grounding cap -- pure arithmetic, no model needed.
//
// Reproduces the two resizes the image goes through: the grounding area
// downscale (aspect-preserving, downscale-only, longest side capped at
// `grounding_px`; <= 0 means no cap), then mtmd/transformers `smart_resize`
// (align both sides to 32, then pull inside mtmd's QWEN3VL 8192..4194304 pixel
// bounds). The answer is `(h_bar / 32) * (w_bar / 32)`: 576 for a 768x768
// reference at grounding_px 768, 312 for a 16:9 one.
int krea2_grounded_visual_tokens(int img_w, int img_h, int grounding_px);

// Encoder rows a grounded prompt will occupy: `n_text_tokens` (the whole
// template, prefix + prompt + assistant suffix) plus, per reference,
// `krea2_grounded_visual_tokens(...) + 2` for the <|vision_start|> and
// <|vision_end|> markers mtmd emits around each image.
//
// Used as a PRE-FLIGHT check against the text encoder's context size, before any
// image is preprocessed or any token decoded.
// ── What, besides the prompts, decides what a cached text embedding MEANS ──
//
// llama_diffusion_generate() caches the encoded conditioning keyed on the
// prompt and negative-prompt hashes, so a second render of the same prompt on a
// resident context skips the encoder. Two inputs invalidate that embedding
// WITHOUT changing either prompt, and both are silent when missed:
//
//   * Krea-2 REFERENCE IMAGES and `grounding_px`. The grounded encode SEES the
//     references (Task 25), so the same prompt with different references is a
//     different conditioning. Missing it renders request 2's pixels with request
//     1's conditioning -- including a plain text-to-image request reusing an
//     embedding that saw a previous caller's reference images.
//   * Whether an UNCONDITIONAL stream is wanted (cfg_scale > 1). A cached entry
//     stored under cfg <= 1 has no uncond, so reusing it for a cfg > 1 render
//     runs silently UNGUIDED.
//
// This folds all of them into one hash the cache key carries beside the prompt
// hashes. Pure and weight-free so the cache logic is unit-testable: equal inputs
// must give equal keys (a legitimate repeat still HITS -- clearing the cache
// instead would make every repeat pay for the encoder) and any change of count,
// dimensions, pixel content, grounding_px or guidance must change it.
//
// FLUX.2 Klein references are deliberately NOT included: they ride the DiT
// sequence and its prompt encoder never sees them, so a Klein text embedding
// stays valid across a reference change.
//
// `ref_rgb[i]` may be NULL only when `ref_bytes[i]` is 0. `grounding_px` should
// be the NORMALIZED value (0 and the default must not key differently).
size_t diffusion_conditioning_key(
    const unsigned char * const * ref_rgb,
    const size_t * ref_bytes,
    const int * ref_w,
    const int * ref_h,
    int n_refs,
    int grounding_px,
    bool wants_uncond);

// Test hook: the conditioning key for what a LOADED context would encode right
// now (its Krea-2 references, its grounding_px, and `wants_uncond`). Exists so a
// test can assert that changing the references or the grounding resolution
// changes the cache key -- and that setting the SAME references back restores
// it, i.e. a legitimate repeat still hits the cache. Returns 0 for a NULL ctx.
size_t diffusion_ctx_conditioning_key_for_test(
    const struct llama_diffusion_ctx * ctx, bool wants_uncond);

int krea2_grounded_row_estimate(int n_text_tokens, const int * img_w, const int * img_h,
                                int n_images, int grounding_px);

// Test hook for the Krea-2 GROUNDED (reference-image) text conditioning path.
//
// Same contract as krea2_encode_and_fuse_text, but the Qwen3-VL-4B encoder also
// SEES `n_images` reference images through the mmproj vision tower. Returns the
// fused text stream [refiner_dim, txt_seq] in `gctx`, or NULL when the vision
// tower is not loaded. `grounding_px` <= 0 selects the 768 default.
//
// `out_tokens` receives one entry per OUTPUT ROW: the token id for text rows and
// -1 for each visual row, so a harness can locate the image spans.
struct llama_image;
struct ggml_tensor * krea2_encode_and_fuse_text_grounded(
    struct llama_diffusion_ctx * ctx,
    struct ggml_context * gctx,
    const char * prompt,
    const struct llama_image * images,
    int n_images,
    int grounding_px,
    std::vector<int32_t> * out_tokens,
    std::vector<float> * out_mask);

// ── Krea-2 in-context reference fit geometry (test hooks) ──────────────────
//
// The pure geometry DECISION behind `krea2_fit_reference_rgb`: given a source
// image and the target's PIXEL size (target latent dims * 8), which of the two
// `fit_mode = "fit"` branches applies, what size the reference is resized to,
// and what center crop is taken first. Split out because a wrong `nw/nh` yields
// a correctly-SHAPED reference token grid holding the WRONG pixels -- every
// downstream shape check passes and only the rendered image is wrong.
//
// Reference: `_fit_encode_image` in the ComfyUI krea2edit node, recorded in
// Krea-2 fit geometry contract (see docs/krea2.md)
// 2026-09-05-krea2-incontext-resolved-facts.md.
//
//   sc = min(px_h/ih, px_w/iw)                                  fit-inside scale
//   (A) both axes within CROP_TOL = 0.08 of filling the target:
//         s      = max(px_h/ih, px_w/iw)                        fill scale
//         crop   = min(ih, round(px_h/s)) x min(iw, round(px_w/s)), centered
//         (nw, nh) = (px_w, px_h)         -> ref grid == target grid, offsets 0
//   (B) genuine aspect mismatch:
//         nh = min(max(16, floor(ih*sc / 16)*16), max(16, floor(px_h/16)*16))
//         nw = min(max(16, floor(iw*sc / 16)*16), max(16, floor(px_w/16)*16))
//         crop = min(ih, max(1, round(nh/sc))) x min(iw, max(1, round(nw/sc))),
//                centered                    -> ref grid SMALLER than the target
//
// Returns false (and leaves `*out` untouched) for a degenerate request:
// non-positive source dims, or a target under 16 px on either axis.
struct krea2_fit_geometry {
    bool branch_a;          // true = the near-matched-AR branch (A)
    int  nw, nh;            // pixel size the cropped reference is resized to
    int  crop_x, crop_y;    // centered crop taken from the SOURCE first
    int  crop_w, crop_h;
};

bool krea2_fit_reference_geometry(
    int iw, int ih, int px_w, int px_h, struct krea2_fit_geometry * out);

// Separable ANTIALIASED BILINEAR resample of a packed RGB buffer -- torch's
// `F.interpolate(mode="bilinear", antialias=True)`, the kernel the identity-edit
// adapter's TRAINER used. (The ComfyUI node uses bicubic + antialias; train and
// inference already disagree on the kernel upstream.) `dst` is resized to
// `dw * dh * 3`. Exposed so a test can assert the flat-colour invariant without
// a model.
void krea2_resample_rgb_aa(
    const unsigned char * src, int sw, int sh,
    std::vector<unsigned char> & dst, int dw, int dh);

// Krea-2 Base dynamic time shift.
//
// `calculate_shift` from the reference Krea2Pipeline: mu interpolated linearly
// between (base_image_seq_len=256, base_shift=0.5) and
// (max_image_seq_len=6400, max_shift=1.15), clamped to nothing (the reference
// extrapolates outside the pair, and so does this).
//
//   image_seq_len = (width / 16) * (height / 16)   -- DiT tokens, patch 2 on a
//                                                     /8 VAE
//   mu(1024 tokens, i.e. 512x512)  = 0.58125
//   mu(4096 tokens, i.e. 1024x1024) = 0.90625
//
// The result is handed to llama_scheduler_set_flow_shift_mu BEFORE
// set_timesteps. Krea-2-Turbo does not use this: base_shift == max_shift ==
// 1.15 there, so its mu is constant and is baked in at scheduler creation.
float krea2_calculate_shift(int image_seq_len);

// Classifier-free guidance combination for Krea-2 Base, in place on `cond`:
//
//   cond[i] = uncond[i] + guidance_scale * (cond[i] - uncond[i])
//
// This is the STANDARD formulation, the one llama uses for every
// architecture, in which guidance_scale = 1 is the identity.
//
// The reference pipeline writes the same combination differently:
//
//   noise_pred = cond + g_ref * (cond - uncond)     (pipeline_krea2.py:666)
//
// and its docstring (:489-492) records that this equals standard CFG at scale
// 1 + g_ref. So the two scales are related by
//
//   guidance_scale = 1 + g_ref
//
// and the reference's documented default g_ref = 4.5 is guidance_scale = 5.5,
// which is what LLAMA_DIFFUSION_KREA2_BASE defaults to. A reader who
// "restores" 4.5 here is silently asking for g_ref = 3.5.
//
// The reference applies no CFG rescale, so neither does this.
void krea2_apply_cfg(float * cond, const float * uncond, int64_t n, float guidance_scale);

// THE Krea-2 prompt-token budget -- one definition, org-wide.
//
// `max_sequence_length` in the reference pipeline. The hard cap on the TEXT
// part of a template is this plus the 34-token system prefix = 546; visual
// tokens sit on top of it and are bounded separately, by the grounded path's
// pre-flight row estimate.
//
// It lives HERE rather than file-static in llama-diffusion.cpp because a
// second reader exists outside that TU: the server's caption-length warning
// (tools/server/server-diffusion-train.cpp) computes what is left for a caption
// after the template, and it carried a hand-copied `512` until this was
// exported. Two copies of a budget will sooner or later disagree; there is now
// exactly one.
inline constexpr int KREA2_PROMPT_MAX_TOKENS = 512;

// Krea-2 key-padding masks and the text-embedding cache.
//
// llama_diffusion_txt2img caches the encoded text streams across calls with
// the same prompt (the n>1 batch optimisation). The Krea-2 masks belong to those
// streams: the DiT holds only the LAST mask installed, so a cache hit that
// restored the embeddings but not the masks ran with whatever mask happened to be
// installed -- and Krea-2 Base's CFG step, which installs a mask around each of
// its two forwards, then installed the EMPTY one and turned every PAD token back
// into a live key under LLAMA_KREA2_PAD=1.
//
// These are the two functions the generate path uses to keep them together;
// `restore` also re-installs the conditional mask on the DiT (when one is
// attached), which is what the encode path would have done. An empty vector
// means "no mask", the same convention the rest of the krea2 path uses.
struct llama_diffusion_ctx;
void krea2_embed_cache_store_masks(
    struct llama_diffusion_ctx * ctx,
    const std::vector<float> & cond_mask,
    const std::vector<float> & uncond_mask);
void krea2_embed_cache_restore_masks(
    struct llama_diffusion_ctx * ctx,
    std::vector<float> & cond_mask,
    std::vector<float> & uncond_mask);

// Test hook: the DiT the pipeline loaded, or nullptr.
//
// Exists so tests/test-diffusion.cpp can checksum the merged weights after a
// LoRA merge-on-load and prove params.lora_path actually reached them. The
// Krea-2 branch of llama_diffusion_load_unified() used to return before
// the generic merge hook, so "the load succeeded" said nothing about whether
// the adapter was applied -- only the weights do.
struct llama_dit_ctx;
struct llama_dit_ctx * llama_diffusion_internal_get_dit(
    struct llama_diffusion_ctx * ctx);

// ── Krea-2 LoRA TRAINING preprocessing ────────────────────────────────────────
//
// The training fit is a DIFFERENT decision from krea2_fit_reference_geometry
// above: a training item has no target aspect ratio to match and no /16 token
// snapping to do. The short side becomes the training resolution and the long
// side is centre-cropped away, so every cached latent is square and the graph
// geometry is fixed for the whole run.
//
// The DECISION is pure integer arithmetic, split out so it can be tested with
// no model, VAE or GPU: a wrong crop rect yields a correctly-SHAPED latent
// holding the wrong pixels, which every downstream shape check passes. See
// tests/test-diffusion.cpp `test_krea2_train_fit_square`.
struct krea2_train_fit_geometry {
    int crop_x, crop_y;     // centred crop taken from the SOURCE first
    int crop_w, crop_h;     // square fits: == min(iw, ih) on both axes
    int res;                // SQUARE alias: == res_w == res_h, or 0 when the
                            // target is a non-square bucket. Never read it
                            // without knowing the fit was square.
    int res_w, res_h;       // the crop is resampled to res_w x res_h
};

bool krea2_train_fit_square(int iw, int ih, int res, struct krea2_train_fit_geometry * out);

// ── Aspect-ratio buckets ──────────────────────────────────────────────────────
//
// A forced square centre-crop decapitates a 768x1376 character plate (it keeps
// 56% of the long side). Bucketing gives the trainer a small fixed set of
// aspect ratios instead, and each image goes to the one closest to its own
// ratio, so the crop shrinks rather than disappearing.
//
// The set is derived from `res` so that `res == 512` reproduces the confirmed
// set exactly: 512x512, 448x576, 576x448, 384x640, 640x384, 384x688,
// 688x384, in that order. The original five indices stay stable. The appended
// 24:43 buckets preserve full 768x1376 / 1376x768 training plates at 512.
// Their area is slightly larger than the square: callers must size memory
// against the largest actual bucket rather than assuming res^2 is the maximum.
// Every side is a multiple of 16 (VAE stride 8 x patch_size 2,
// src/llama-dit.cpp:811) so the patch grid is exact, and each bucket's
// area sits near res^2 so per-step cost varies only slightly across buckets.
//
// Pure arithmetic, no model / VAE / GPU. See tests/test-diffusion.cpp
// `test_krea2_train_buckets`.
struct krea2_train_bucket { int w, h; };

// The number of buckets `krea2_train_buckets` fills. `out` must hold this many.
int krea2_train_bucket_count(void);

// Fill `out` with the bucket set for `res` and write the count to `n`.
// `res` must be a positive multiple of128: the legacy28*(res/32) side
// must remain on the /16 patch grid. Other resolutions use square fitting.
bool krea2_train_buckets(int res, struct krea2_train_bucket * out, int * n);

// Index of the bucket whose aspect ratio is closest to iw/ih in ABSOLUTE
// LOG-RATIO distance, so a 2:1 and a 1:2 image are equally far from square.
// Ties break toward the earlier bucket (the square). Never fails on an extreme
// ratio -- it clamps to the nearest bucket. Returns -1 only on bad input.
int krea2_train_pick_bucket(int iw, int ih, const struct krea2_train_bucket * b, int n);

// Crop + resample a packed RGB buffer per the decision above. `out` is resized
// to `res * res * 3`. Uses krea2_resample_rgb_aa, so a flat colour survives
// exactly. Returns false only when the geometry is refused.
bool krea2_train_fit_square_rgb(
    const unsigned char * src, int iw, int ih, int res, std::vector<unsigned char> & out);

// The bucketed fit: pick the closest bucket for iw/ih (see krea2_train_pick_bucket),
// then resize-to-COVER it and centre-crop the overhang. `res` is the training
// resolution the bucket set is derived from, NOT the output size -- the output
// is out->res_w x out->res_h. `bucket` receives the chosen index if non-null.
//
// Whichever source axis is proportionally longer than the bucket is the one
// that loses pixels, and it loses far less than a square crop would: a 768x1376
// plate keeps 1280 of its 1376 rows (93%) instead of 768 (56%).
bool krea2_train_fit_bucket(int iw, int ih, int res,
                            struct krea2_train_fit_geometry * out, int * bucket);

// Crop + resample a packed RGB buffer per the decision above. `out` is resized
// to `res_w * res_h * 3`. Uses krea2_resample_rgb_aa, and skips the resample
// entirely when the crop already landed on the bucket, so a flat colour
// survives exactly. Returns false only when the geometry is refused.
bool krea2_train_fit_bucket_rgb(
    const unsigned char * src, int iw, int ih, int res,
    std::vector<unsigned char> & out, int * bucket);

// Fit (above) -> Krea-2 VAE encode -> per-channel QWEN_LATENTS_MEAN/STD
// normalisation, i.e. exactly what llama_diffusion_encode_image does for a
// krea2 pipeline; this wrapper only supplies the square fit and copies the
// result out of the scratch ggml context.
//
// `out` receives res/8 * res/8 * 16 floats laid out [W, H, C] with W fastest --
// the element order llama_dit_train_step consumes. Returns false with
// `err` set on any failure (no VAE, refused geometry, unexpected latent shape).
struct llama_diffusion_ctx;
bool krea2_train_encode_image(
    struct llama_diffusion_ctx * ctx,
    const unsigned char * rgb, int w, int h, int res,
    std::vector<float> & out, std::string & err);

// The BUCKETED encode: identical to the above except that the fit is
// krea2_train_fit_bucket_rgb, so `res` is the training resolution the bucket
// set is derived from and NOT the output size. The output is res_w x res_h and
// the latent is [16, res_h/8, res_w/8], laid out [W, H, C] with W fastest.
// `bucket`, `res_w` and `res_h` receive the chosen bucket and its sides; they
// come from the bucket SET, never from krea2_train_fit_geometry::res, which is
// 0 for the four non-square buckets.
bool krea2_train_encode_image_bucket(
    struct llama_diffusion_ctx * ctx,
    const unsigned char * rgb, int w, int h, int res,
    std::vector<float> & out, int & bucket, int & res_w, int & res_h,
    std::string & err);

// Caption -> the FUSED Krea-2 text stream the DiT consumes, i.e. the output of
// krea2_encode_and_fuse_text: the 12-tap Qwen3-VL capture with the 34-token
// system-prefix drop applied, run through the DiT's text-fusion refiner.
//
// `out` receives `text_dim * rows` floats with text_dim fastest, and `rows` the
// row count. text_dim is the refiner width (2560 on the shipped checkpoints --
// NOT the 12-tap stack width of 30720, and not the 6144 model width; the
// 2560 -> 6144 txtmlp projection lives inside the training graph). Callers must
// size the cache from `out.size() / rows` rather than hard-coding any of them.
bool krea2_train_encode_caption(
    struct llama_diffusion_ctx * ctx,
    const char * caption,
    std::vector<float> & out, int & rows, std::string & err);

// Caption -> the PRE-FUSION 12-tap capture, i.e. the output of
// krea2_encode_text_taps: the same rows krea2_train_encode_caption caches, but
// BEFORE the DiT's text-fusion refiner has touched them.
//
// `out` receives `taps * tap_dim * rows` floats with the stacked tap dimension
// fastest (30720 floats per row on the shipped bundle), `rows` the row count and
// `taps` the number of captured layers (12). The per-tap width is
// `out.size() / rows / taps`; callers must derive it rather than hard-coding it.
//
// `mask` receives the post-drop key-padding mask (one float per row, 1.0 =
// valid). It is all-ones today because the interior-PAD layout is REFUSED here
// exactly as it is for the fused cache -- the trainer's text mask is a strict
// suffix mask and cannot express an interior PAD run.
//
// Why a caller would want this: taps are produced by the TEXT ENCODER, which
// every krea2 checkpoint shares, so a taps cache is checkpoint-independent and
// can train a checkpoint other than the resident one. The fused cache cannot:
// fusion runs through per-checkpoint `txtfusion` weights.
bool krea2_train_encode_caption_taps(
    struct llama_diffusion_ctx * ctx,
    const char * caption,
    std::vector<float> & out, int & rows, int & taps,
    std::vector<float> & mask, std::string & err);

// Path of the GGUF the resident Krea-2 pipeline's text encoder was loaded from,
// as recorded at load time. Returns false (leaving `out` empty) when no krea2
// text encoder is resident. This is the identity a taps cache must record: the
// taps are the encoder's output, and the DiT checkpoint had no part in them.
bool krea2_train_encoder_path(struct llama_diffusion_ctx * ctx, std::string & out);
