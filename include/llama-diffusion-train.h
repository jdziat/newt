#ifndef LLAMA_DIFFUSION_TRAIN_H
#define LLAMA_DIFFUSION_TRAIN_H

#include "llama.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ─────────────────────────────────────────────────────────────────────────────
// Krea-2 LoRA training core
//
// Trains F32 low-rank A/B pairs attached to the Krea-2 DiT's LoRA target
// weights (llama_dit_krea2_lora_create) with ggml_opt AdamW on a
// rectified-flow MSE objective, and writes the result as a LoRA GGUF the
// existing inference `lora` path loads unchanged.
//
// WHAT THIS TRAINS, AND WHAT IT DOES NOT
//
// The training graph is THE PRODUCTION FORWARD -- llama_dit_build_graph,
// the same function llama_dit_forward calls -- built into a context the
// trainer owns so ggml_opt can expand a backward over it. There is no second
// copy of the krea2 graph.
//
// WHERE THE TEXT-FUSION REFINER SITS -- `text_taps` decides, and `scope`
// follows from it.
//
//   text_taps == 0  FUSED text (the default, and what v1 shipped). The caller
//                   ran llama_dit_krea2_fuse_text once per caption and
//                   hands the trainer the result, so `txtfusion.*` is outside
//                   the graph and gets no gradient. Cheap: the fused stream is
//                   constant across steps for a caption, so it is cached once.
//                   `scope` may be "official" or "attention" here -- "full" would attach
//                   pairs to weights no gradient reaches and ship an adapter of
//                   permanently-zero B matrices.
//
//   text_taps == N  TAP STACK. The caller hands over the raw N-tap Qwen3-VL
//                   capture ([N*refiner_dim, rows] per caption) and the refiner
//                   runs INSIDE the training graph, with the txtfusion LoRA
//                   pairs on live edges. This is what `scope` "full" requires.
//                   It costs a refiner forward+backward every step, and the
//                   caches are N times larger.
//
// `scope` "full" is a CUDA-ONLY capability, and the reason is the BACKEND, not
// the request: one node of the refiner's backward is an ADD into a permuted
// gradient view, which the CPU kernels refuse outright (ggml-cpu.c) and CUDA
// computes bit-identically to a `ggml_cont` reference. (GELU_BACK has no CUDA
// kernel, but the trainer's [GPU, CPU] scheduler offloads it and the graph
// completes.)
// llama_dit_train_init therefore refuses "full" on a CPU backend, naming
// the backend it actually got.
//
// The trainer never touches the VAE or the text encoder, and NEVER writes the
// base model file.
// ─────────────────────────────────────────────────────────────────────────────

struct llama_dit_train_ctx;

// `grad_type` selects the dtype of the backward's intermediate gradients.
// ggml_opt takes this from the LLAMA_GRAD_TYPE environment variable --
// the sole reader is a getenv() inside ggml_opt_build, which `struct
// ggml_opt_params` has no field for, so this is the only remaining scoped
// environment write the trainer makes. It is scoped to just the first
// ggml_opt_alloc (where ggml_opt_build runs) and restored on every exit path.
// `force_cpu` no longer goes through the environment at all: it is passed
// in-process as `llama_dit_params.backend_pref`, so it never leaks into
// a later DiT load in the same process. AUTO leaves LLAMA_GRAD_TYPE
// alone, which resolves to F32 on a CPU backend and BF16 on a GPU one.
enum llama_dit_train_grad_type {
    LLAMA_DIT_TRAIN_GRAD_AUTO = 0,
    LLAMA_DIT_TRAIN_GRAD_F32  = 1,
    LLAMA_DIT_TRAIN_GRAD_BF16 = 2,
};

// One training geometry, in IMAGE pixels. Both sides must be positive
// multiples of 16 (VAE stride 8 x patch_size 2, src/llama-dit.cpp:811) so
// the patch grid is exact. The set for a given resolution is
// krea2_train_buckets() in src/llama-diffusion-internal.h; this struct is
// the public mirror of krea2_train_bucket.
struct llama_dit_train_bucket { int w; int h; };

struct llama_dit_train_params {
    int          rank;             // LoRA rank (32)
    float        alpha;            // LoRA alpha; merge scale is alpha/rank (32)
    // "official" (226 pairs) or "full" (264: + txtfusion.*, tmlp.*, txtmlp.*,
    // tproj.1). "full" needs text_taps > 0 AND a CUDA backend; see above.
    // "attention" is experimental: only block attention (140 pairs), either cache mode.
    const char * scope;

    float        lr;               // peak learning rate (1e-4)
    int          warmup_steps;     // linear warmup length, computed by the caller
    int          total_steps;      // for the record + the saved KV; not enforced
    int          accum;            // gradient accumulation = items per step (ggml_opt opt_period)

    int          resolution;       // square IMAGE pixels, a multiple of 16 (512)

    // ASPECT BUCKETS. NULL / 0 means ONE bucket of `resolution` x `resolution`,
    // which is exactly the pre-bucketing behaviour -- so an existing caller,
    // and a pre-bucketing plan.json, keep the geometry they had.
    //
    // Otherwise the trainer holds ONE TRAINING GRAPH PER BUCKET, each with its
    // own latent shape, its own token count and its own `mu`, and
    // llama_dit_train_step_bucket() selects between them. `buckets` is
    // COPIED during init, so it need not outlive the call. Bucket 0 is the one
    // the bucket-less entry points mean.
    //
    // ONE OPTIMIZER, not one per bucket. The LoRA A/B tensors are shared by
    // every bucket, and so are the AdamW moment estimates, the iteration
    // counter and the accumulation counter: the trainer holds a single
    // ggml_opt_context and registers each bucket's graph with it, so a
    // multi-bucket run is ONE Adam optimizer seeing every item regardless of
    // which bucket the item came from. (ggml_opt keys its momenta by parameter
    // tensor, not by node index, precisely so that this holds across graphs of
    // different shapes.)
    const struct llama_dit_train_bucket * buckets;
    int          n_buckets;

    int          text_rows;        // FIXED padded row count of the text stream
    // 0 = `texts` are already-fused [refiner_dim, rows] streams (the default).
    // N = `texts` are raw [N*refiner_dim, rows] tap stacks and the refiner runs
    // inside the training graph. N must equal the checkpoint's refiner_taps (12).
    int          text_taps;

    float        caption_dropout;  // probability an item trains on `empty_text` (0.1)
    uint32_t     seed;             // seeds LoRA init, the t stream and the noise stream

    float        max_grad_norm;    // global grad-norm clip (1.0; 0 disables)
    float        beta1;            // AdamW (0.9)
    float        beta2;            // AdamW (0.999)
    float        eps;              // AdamW (1e-8)
    float        weight_decay;     // AdamW (0.0)

    int          grad_type;        // enum llama_dit_train_grad_type
    bool         force_cpu;        // load the DiT on CPU (in-process; sets params.backend_pref, no environment write)
};

LLAMA_API struct llama_dit_train_params llama_dit_train_default_params(void);

// Load the base Krea-2 GGUF, attach the LoRA pairs, build the fixed-geometry
// training graph and initialise the optimizer. Returns NULL on any failure
// (not a krea2 GGUF, an unknown or unsupported `scope`, bad geometry,
// allocation failure); the reason is printed to stderr.
LLAMA_API struct llama_dit_train_ctx * llama_dit_train_init(
    const char * base_gguf,
    const struct llama_dit_train_params * p);

// Run ONE optimizer step over `n_items` items (n_items must equal params.accum).
//
//   latents[i]   normalised VAE latent x0, [in_channels, H/8, W/8] F32 in the
//                same ggml [W, H, C] order (W fastest) llama_dit_forward
//                takes; llama_dit_train_latent_elems() floats.
//   texts[i]     the text stream for item i, [llama_dit_train_text_dim(),
//                text_rows[i]] F32 -- the FUSED stream
//                llama_dit_krea2_fuse_text returns when params.text_taps
//                is 0, and the raw tap stack (tap-major inside each row: the
//                memory order of a [refiner_dim, n_taps, rows] tensor) when it
//                is not.
//                Rows shorter than params.text_rows are zero-padded and the
//                padded keys are masked; longer is REFUSED.
//   empty_text   the same for the empty caption "", used for caption dropout.
//                May be NULL only when params.caption_dropout == 0.
//
// Per item the trainer draws t ~ shift(sigmoid(N(0,1)), mu) with
// mu = krea2_calculate_shift(image_seq_len), forms x_t = (1-t)*x0 + t*eps and
// the flow target eps - x0, then draws ONE uniform value to decide caption
// dropout and accumulates the gradient; after the last item ggml_opt applies
// the AdamW update. `out_loss` (optional) receives the mean MSE over the
// accumulated items.
//
// The caption-dropout draw is unconditional: it happens every item even when
// params.caption_dropout == 0, in which case the draw is made and discarded.
// This keeps the RNG stream that follows it (the next item's t and noise
// draws) identical regardless of the dropout rate, so two runs seeded alike
// but differing only in caption_dropout stay comparable step-for-step.
//
// Returns false on a shape refusal, a backend/allocation failure, or a
// non-finite loss. An argument refusal (checked before any work) leaves the
// context fully usable. A failure INSIDE the accumulation window does not: the
// window is abandoned half-accumulated and a NaN that reached the AdamW update
// cannot be undone. Treat any such false as TERMINAL and
// llama_dit_train_free the context rather than stepping it again.
//
// THERE IS NO "LAST GOOD CHECKPOINT" TO SAVE AFTER A FAILURE. ANY failure
// inside the accumulation window -- backend compute, allocation, a missing
// labels tensor, a non-finite loss, a non-finite gradient norm -- marks the
// context terminal, and after that BOTH this function and
// llama_dit_train_save refuse. The window may be left partially
// accumulated, partially updated, or both, this code cannot tell which, and
// there is no rollback, so every case is treated the same. Only checkpoints
// written by an EARLIER successful save are known good. Free the context and
// resume from one of those.
LLAMA_API bool llama_dit_train_step(
    struct llama_dit_train_ctx * c,
    const float * const * latents,
    const float * const * texts,
    const int           * text_rows,
    int                   n_items,
    const float         * empty_text,
    int                   empty_rows,
    float               * out_loss);

// The BUCKETED step. Identical to the above except that `bucket` selects which
// of the context's per-bucket training graphs runs, and therefore the latent
// shape `latents` must have: llama_dit_train_latent_elems_bucket(c, bucket)
// floats, not the bucket-0 count. The item's timestep is drawn against THAT
// bucket's own mu.
//
// A whole accumulation window is ONE bucket. Not for optimizer-state reasons --
// the moments and the accumulation counter are shared across buckets -- but
// because a window is `accum` items and this call takes one bucket for all of
// them. The caller therefore batches by bucket: the server worker groups a
// shuffled epoch so each bucket's items run consecutively.
//
// `bucket` outside [0, llama_dit_train_bucket_count(c)) is REFUSED rather
// than clamped: bucket 0 is the square one, so clamping would silently train a
// portrait latent on square geometry.
//
// llama_dit_train_step(...) is exactly this with bucket = 0.
LLAMA_API bool llama_dit_train_step_bucket(
    struct llama_dit_train_ctx * c,
    int                   bucket,
    const float * const * latents,
    const float * const * texts,
    const int           * text_rows,
    int                   n_items,
    const float         * empty_text,
    int                   empty_rows,
    float               * out_loss);

// Write the current A/B pairs as a LoRA GGUF (the layout scripts/convert-lora.py
// --arch krea2 produces and src/llama-lora.cpp reads). `extra_kv` is an
// optional NULL-terminated array of key/value string pairs; the trainer appends
// `lora.training_steps` to it.
LLAMA_API bool llama_dit_train_save(
    struct llama_dit_train_ctx * c,
    const char  * path,
    const char  * lora_name,
    const char ** extra_kv);

LLAMA_API int  llama_dit_train_step_count(const struct llama_dit_train_ctx * c);
LLAMA_API int  llama_dit_train_pair_count(const struct llama_dit_train_ctx * c);

// How many trainable pairs target a weight whose name starts with `prefix`
// (NULL or "" = all of them), and the largest absolute value across their B
// matrices.
//
// B is initialised to EXACTLY zero and AdamW leaves a zero-gradient parameter
// at zero, so `*out_b_absmax > 0` after a completed step is direct proof those
// pairs received a gradient -- the one thing a pair count cannot tell you.
//
// USE A PREFIX NARROW ENOUGH TO BE THE ANSWER. "the text side" is four
// unrelated groups: `tmlp.`, `txtmlp.` and `tproj.` are inside the transformer
// graph in EVERY mode and get gradients whether or not the refiner is wired up,
// so a query spanning all four reads healthy even when `txtfusion.*` -- the only
// group the refiner-in-graph work actually enables -- is receiving nothing. Ask
// for "txtfusion." when that is the question.
//
// Returns the matching pair count, or -1 on a null context.
LLAMA_API int  llama_dit_train_pair_b_absmax(
    const struct llama_dit_train_ctx * c, const char * prefix, float * out_b_absmax);

// Width of one row of the text INPUT -- what `texts[i]` must supply per row.
// With text_taps == 0 that is the fused width (the ne[0]
// llama_dit_krea2_fuse_text returns: 2560 on the shipped checkpoint, NOT
// the 6144 DiT hidden size, because the 2560->6144 txtmlp projection is inside
// the training graph). With text_taps == N it is N * 2560 = 30720.
LLAMA_API int  llama_dit_train_text_dim(const struct llama_dit_train_ctx * c);
// Floats per latent item in BUCKET 0 = in_channels * (h/8) * (w/8) of bucket 0,
// which for a bucket-less context is in_channels * (resolution/8)^2.
LLAMA_API int  llama_dit_train_latent_elems(const struct llama_dit_train_ctx * c);

// How many per-bucket training graphs the context holds. 1 for a bucket-less
// context, i.e. the pre-bucketing single-graph trainer.
LLAMA_API int  llama_dit_train_bucket_count(const struct llama_dit_train_ctx * c);

// Floats per latent item in `bucket` = in_channels * (h/8) * (w/8). 0 when
// `bucket` is out of range. This is the length llama_dit_train_step_bucket
// reads each `latents[i]` at, so a caller reading a cached latent file MUST
// size the read from the item's OWN bucket -- charging every item the bucket-0
// count is a short read on every non-square item.
LLAMA_API int  llama_dit_train_latent_elems_bucket(
    const struct llama_dit_train_ctx * c, int bucket);

// `bucket`'s image size in pixels. false when `bucket` is out of range.
LLAMA_API bool llama_dit_train_bucket_size(
    const struct llama_dit_train_ctx * c, int bucket, int * out_w, int * out_h);

// `bucket`'s dynamic time shift mu = krea2_calculate_shift(grid_w * grid_h).
// It is a function of the bucket's TOKEN COUNT, so it differs between buckets
// of different area and must not be computed once per run. 0 when out of range.
LLAMA_API float llama_dit_train_bucket_mu(
    const struct llama_dit_train_ctx * c, int bucket);
// Which attention path the built training graph took: true = ggml_flash_attn_ext,
// false = the manual soft-max path. Training installs a text key-padding mask,
// and ggml_flash_attn_ext cannot express that query-broadcast bias, so this is
// false whenever text padding is active.
LLAMA_API bool llama_dit_train_flash_attn(const struct llama_dit_train_ctx * c);
// LR the last completed step used (warmup schedule applied). -1 before step 1.
LLAMA_API float llama_dit_train_last_lr(const struct llama_dit_train_ctx * c);

// TELEMETRY FROM THE LAST COMPLETED STEP. All three describe a SUCCESSFUL step
// only: a step that returns false leaves them at the previous step's values, so
// never publish them for a failed step.
//
// `last_grad_norm` is the PRE-CLIP global gradient norm ggml_opt already builds
// into the graph. -1 before step 1.
//
// `last_clip_coef` is the factor that step's gradients were multiplied by:
// clamp(max_grad_norm / clamp(norm, 1e-6, 1e10), 0, 1), and exactly 1 when
// `max_grad_norm` is 0 (clipping disabled) or nothing needed clipping. -1
// before step 1. It is NOT a rate; `clipped_steps` is the cumulative count.
//
// `clipped_steps` is how many completed steps had a coefficient below 1. Divide
// by llama_dit_train_step_count() for a fraction whose denominator is
// successful optimizer updates rather than attempts.
//
// None of these is a stop condition. They are recorded because the Krea-2
// dither (issue #34) is invisible to the loss, and no signal has yet been shown
// to detect it in time.
LLAMA_API float llama_dit_train_last_grad_norm(const struct llama_dit_train_ctx * c);
LLAMA_API float llama_dit_train_last_clip_coef(const struct llama_dit_train_ctx * c);
LLAMA_API int   llama_dit_train_clipped_steps (const struct llama_dit_train_ctx * c);
// ggml backend name the loaded DiT is running on ("CPU", "CUDA0", "Vulkan0",
// ...). NULL if `c` is null or the DiT has no backend. Exposed so a test can
// prove `params.force_cpu` really produced a CPU context without reading the
// LLAMA_DIT_FORCE_CPU environment variable back.
LLAMA_API const char * llama_dit_train_backend_name(const struct llama_dit_train_ctx * c);

LLAMA_API void llama_dit_train_free(struct llama_dit_train_ctx * c);

// ── pure helpers (no weights; unit-tested on their own) ─────────────────────

// Krea-2 Base's dynamic time shift: shift(t, mu) = e^mu / (e^mu + 1/t - 1).
// mu = 0 is the identity.
LLAMA_API float llama_dit_train_shift(float t, float mu);

// One timestep draw: t = shift(sigmoid(N(0,1)), mu), strictly inside (0, 1).
// `rng_state` is advanced (splitmix64); the same seed gives the same stream.
LLAMA_API float llama_dit_train_sample_t(uint64_t * rng_state, float mu);

// Training working-set estimate in bytes at a square `resolution` (image px),
// LoRA `rank` and `text_rows` fused-text rows.
//
// EXCLUDES the base weights (the caller knows the GGUF's size): this is the
// part that scales with the training geometry -- retained activations and F32
// gradients, the attention score matrices, the LoRA parameters and their AdamW
// moments. Grounded in the two CPU measurements in the Task 1 spike note
// (1002.91 MiB at seq 56, 3993.07 MiB at seq 296, 28 blocks, F32 grads, manual
// soft-max attention) and extrapolated; treat it as an order-of-magnitude
// refusal gate, not a budget.
//
// ALSO EXCLUDES two more terms, both charged separately at the one server call
// site (tools/server/server-diffusion-train.cpp, the training-job memory
// gate), NOT by this function:
//   - the refiner stage, which sits outside the graph this estimate was fit
//     against and is only in the graph when cache_mode is "taps";
//   - scope "full"'s 38 extra text-side LoRA pairs (their AdamW state plus
//     the modulation-retention activations that only exist once tmlp.*/
//     tproj.1 are trainable), which apply only when scope is "full".
// A caller that reads this docstring alone and treats its return value as the
// whole working-set estimate for a taps/full job will under-count by exactly
// those two terms -- the bug the memory gate was fixed to avoid. Use the
// server's gate composition (or replicate both terms) rather than this
// function alone for anything beyond an "official"-scope, non-taps estimate.
LLAMA_API size_t llama_dit_train_estimate_bytes(int resolution, int rank, int text_rows);

// The same estimate for a NON-SQUARE bucket: `res_w` x `res_h` image pixels,
// both multiples of 16. The square entry point above is exactly
// `_wh(resolution, resolution, rank, text_rows)`, so no existing caller
// changes meaning; every caveat in the block above applies here unchanged.
//
// Aspect bucketing gave one training job several graph shapes, and the working
// set is decided by the LARGEST of them (image tokens = (w/16) * (h/16), so
// the square bucket is the largest of the Krea-2 set: 1024 tokens at 512
// against 1008 and 960). A gate that charges any other bucket admits a job
// that fits its first shape and aborts on a later one, so the server's gate
// takes the max over the bucket set and reports which bucket it charged.
LLAMA_API size_t llama_dit_train_estimate_bytes_wh(int res_w, int res_h, int rank, int text_rows);

#ifdef __cplusplus
}
#endif

#endif // LLAMA_DIFFUSION_TRAIN_H
