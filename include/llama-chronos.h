#ifndef LLAMA_CHRONOS_H
#define LLAMA_CHRONOS_H

#include "llama.h"

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

//
// Llama Chronos-2 Inference Engine
//
// Implements the Amazon Chronos-2 probabilistic time-series forecasting
// transformer.  The model takes a univariate (or multivariate) input
// sequence and produces quantile forecasts over a configurable horizon.
//
// Architecture overview:
//   - Encoder-decoder T5-style transformer
//   - Input patching: aggregate input_patch_size values per token
//   - Hierarchical attention: time_attn (per-series) + group_attn (cross-series)
//   - Output: num_quantiles quantile levels x output_patch_size values
//
// Typical usage:
//   ctx = llama_chronos_load("chronos-2.gguf");
//   // fill in chronos_request ...
//   llama_chronos_forecast(ctx, &req, &result);
//   // use result.quantiles ...
//   llama_chronos_result_free(&result);
//   llama_chronos_free(ctx);
//

#define CHRONOS_MAX_QUANTILES 21
#define CHRONOS_MAX_LAYERS     12

struct chronos_hparams {
    int32_t d_model;             /* 768  (chronos.d_model)            */
    int32_t n_layers;            /* 12   (chronos.block_count)        */
    int32_t n_heads;             /* 12   (chronos.head_count)         */
    int32_t d_kv;                /* 64   (chronos.d_kv)               */
    int32_t d_ff;                /* 3072 (chronos.d_ff)               */
    int32_t input_patch_size;    /* 16                                */
    int32_t input_patch_stride;  /* 16                                */
    int32_t output_patch_size;   /* 16                                */
    int32_t max_output_patches;  /* 64                                */
    int32_t context_length;      /* 8192                              */
    int32_t time_encoding_scale; /* 8192 (u32 in gguf; float divisor) */
    int32_t num_quantiles;       /* 21                                */
    float   quantiles[CHRONOS_MAX_QUANTILES];
    float   layer_norm_epsilon;  /* 1e-6 (RMSNorm)                    */
    float   instance_norm_eps;   /* 1e-5 (instance-norm zero guard)   */
    float   rope_theta;          /* 10000.0                           */
    bool    use_arcsinh;         /* true                              */
    bool    use_reg_token;       /* true                              */
    int32_t reg_token_id;        /* 1                                 */
};
/* derived: output_head_dim = output_patch_size * num_quantiles = 336 */

typedef struct chronos_ctx chronos_ctx; /* opaque */

enum chronos_role {
    CHRONOS_ROLE_TARGET         = 0,
    CHRONOS_ROLE_PAST_COVARIATE = 1,
    CHRONOS_ROLE_FUTURE_COVARIATE = 2,
};

struct chronos_series {
    const char *  id;
    int           role;             /* enum chronos_role */
    const float * values;
    size_t        n_values;
    const float * future_values;    /* known future values for FUTURE_COVARIATE (optional — a
                                       missing/short future is NaN/zero-padded as unobserved, not
                                       rejected). NULL (n_future=0) for TARGET / PAST_COVARIATE */
    size_t        n_future;
};

struct chronos_request {
    const struct chronos_series * series;   /* one or more series; >=1 must be TARGET */
    size_t        n_series;
    int           horizon;                  /* prediction_length, valid range 1..1024     */
    int           context_length;           /* <= 8192; 0 => C-library default 8192.
                                               NOTE: the HTTP /v1/forecast default is 2048 */
    const float * quantile_levels;          /* each in [0,1]; NULL => native 21           */
    size_t        n_quantile_levels;
    const int32_t * group_ids;              /* per-series group id; NULL => arange (each
                                               series its own group, i.e. no cross-series) */
    const char *  dump_dir;                 /* non-NULL => write .bin + manifest.json */
};

/* Result→target-id contract:
 * out->n_series == number of TARGET-role series in the request (n_targets).
 * Result row s corresponds to the s-th TARGET series in chronos_request.series[]
 * (i.e. the s-th entry whose role == CHRONOS_ROLE_TARGET, in request order).
 * Covariate rows are NOT included in the result.
 * Callers reconstruct ids by filtering request.series for role==TARGET in order:
 *   target_rows[s] = index of s-th TARGET in request.series[];
 *   id[s] = request.series[target_rows[s]].id
 */
struct chronos_result {
    int     horizon;
    int     n_series;         /* == number of TARGET-role series (see contract above) */
    int     n_quantiles;
    float * quantiles;        /* [n_series * n_quantiles * horizon], row-major (s,q,h) */
    float * quantile_levels;  /* [n_quantiles] */
    /* Point forecast: native q=0.5 column (index 10 in the native 21-quantile set).
     * Per chronos2/pipeline.py: "NOTE: the median is returned as the mean here".
     * Always populated from the native q=0.5 column, independent of quantile_levels.
     * [n_series * horizon], row-major (s, h).  Free with llama_chronos_result_free. */
    float * mean;             /* [n_series * horizon], row-major (s,h) */
};

/* Load a Chronos-2 GGUF model on the CPU backend (convenience wrapper for
 * llama_chronos_load_dev(gguf_path, "cpu")). Returns NULL on failure. */
LLAMA_API chronos_ctx * llama_chronos_load(const char * gguf_path);

/* Load a Chronos-2 GGUF model on a named compute backend. `backend` accepts:
 *   "cpu"                          – CPU backend (default elsewhere in the stack)
 *   "auto" / NULL                  – best available device (GPU > iGPU > CPU)
 *   "vulkan" / "cuda" / "rocm"     – that specific GPU backend, matched case-insensitively
 *                                    against the available device backend names
 *                                    (e.g. "Vulkan", "CUDA", "ROCm")
 * A named GPU backend HARD-FAILS (returns NULL) if no matching device is present —
 * it never silently downgrades to CPU. Returns NULL on any load failure. */
LLAMA_API chronos_ctx * llama_chronos_load_dev(const char * gguf_path, const char * backend);

/* Run a forecast. `out` is populated on success (caller frees it with
 * llama_chronos_result_free). Returns 0 on success, non-zero on failure. */
LLAMA_API int           llama_chronos_forecast(chronos_ctx * ctx,
                                                         const struct chronos_request * req,
                                                         struct chronos_result * out);

/* Free the heap buffers owned by a chronos_result (quantiles, quantile_levels, mean).
 * Safe to call on a zero-initialised result. Does not free `res` itself. */
LLAMA_API void          llama_chronos_result_free(struct chronos_result * res);

/* Free a chronos_ctx and all model weights/buffers it owns. */
LLAMA_API void          llama_chronos_free(chronos_ctx * ctx);

/* Borrow the model hyper-parameters (d_model, num_layers, patch sizes, etc.).
 * The returned pointer is owned by `ctx` and valid until llama_chronos_free. */
LLAMA_API const struct chronos_hparams * llama_chronos_hparams(const chronos_ctx * ctx);

/* Number of model tensors successfully bound from the GGUF at load time
 * (diagnostic / sanity check; a fully-loaded Chronos-2 binds 170 tensors). */
LLAMA_API int           llama_chronos_tensors_bound(const chronos_ctx * ctx);

/* Write the current (possibly fine-tuned) weights to a GGUF file at out_path.
 * Reuses the retained load-time metadata context (chronos.quantiles and all
 * chronos.* hparams round-trip without any C setter).  Each tensor is read
 * via ggml_backend_tensor_get so GPU-resident weights are handled correctly.
 * Returns true on success, false on any error (logged to stderr). */
LLAMA_API bool          llama_chronos_save_to_file(chronos_ctx * ctx,
                                                              const char  * out_path);

/* Validate that `cand_path` is a servable Chronos-2 fine-tune of `base_path`:
 * loads cand on "cpu", asserts tensors_bound==170, every bound weight F32 with
 * byte-size matching the corresponding base tensor, and every chronos.* hparam
 * (incl. the quantiles array) equal to base.  On failure writes a human-readable
 * message into err (truncated to errlen bytes) and returns false.
 * Both model contexts are freed before returning (no leak on any path). */
LLAMA_API bool          llama_chronos_validate_file(
        const char * cand_path, const char * base_path, char * err, size_t errlen);

/* Mark all loaded Chronos-2 weight tensors as trainable (GGML_TENSOR_FLAG_PARAM).
 * Only F32 tensors are marked; any non-F32 tensor is logged to stderr and skipped.
 * Returns the number of tensors marked.  A fully-loaded Chronos-2 model marks 170. */
LLAMA_API int           chronos_mark_params(chronos_ctx * ctx);

/* =========================================================================
 * Public Training API (T10)
 * =========================================================================
 *
 * These types and functions expose Chronos-2 fine-tuning to external callers
 * without requiring access to the internal src/ header.  The implementation
 * is a thin public wrapper around the internal chronos_train driver.
 *
 * Typical fine-tuning flow:
 *   struct chronos_train_params p = llama_chronos_train_default_params();
 *   p.epochs = 50;  p.lr = 5e-4f;
 *   // build series[] from your dataset ...
 *   int rc = llama_chronos_train(ctx, series, n_series, &p);
 *   if (rc == 0) { llama_chronos_save_to_file(ctx, "fine-tuned.gguf"); }
 */

/* One series entry for the training call. */
struct chronos_train_series {
    const char  * id;          /* unique series identifier (required)        */
    int           role;        /* enum chronos_role: TARGET=0, PAST_COV=1,
                                  FUTURE_COV=2                               */
    int           dtype;       /* reserved for future quantization; pass 0   */
    const float * values;      /* past values array (length = n_values)      */
    size_t        n_values;    /* number of past values                      */
    const float * future;      /* future-covariate values (FUTURE_COV only);
                                  NULL for TARGET / PAST_COV                 */
    size_t        n_future;    /* length of future array (0 if NULL)         */
    int32_t       group_id;    /* series sharing a group_id get cross-series
                                  GroupSelfAttention; distinct ids = no cross */
};

/* Hyperparameters for a fine-tuning run. */
struct chronos_train_params {
    int      context_length; /* context window per training sample            */
    int      horizon;        /* label (future) length per training sample     */
    int      epochs;         /* passes over all sliding windows               */
    int      batch;          /* reserved (current impl: one window/step)      */
    float    lr;             /* AdamW learning rate                           */
    /* CRITICAL: eps=1e-2 (fine-tuning-safe default, proven by T7).
     * The standard AdamW default (1e-8) DIVERGES on a pretrained model because
     * near-zero-gradient tensors get full-size steps that kick the model off
     * its loss minimum.  1e-2 floors the denominator so those params barely
     * move (SGD-like) while the forecast head still adapts → clean descent.
     * T11 RESULT: a post-T8 eps sweep (with the rms_norm_back aliasing bug fixed,
     * so deep gradients are correct) confirmed 1e-2 is the ONLY value that
     * GENERALIZES on held-out data — tighter eps (1e-4 … 1e-8) overfit or diverge
     * even with correct gradients, because the mechanism is AdamW's denominator
     * near a pretrained minimum, not gradient error.  Keep 1e-2. */
    float    eps;
    float    weight_decay;
    float    max_grad_norm;  /* L2 gradient clip; 0.0 disables clipping       */
    uint32_t seed;           /* RNG seed for window shuffling                 */
    /* Temporal holdout: the LAST ceil(holdout_fraction * n_windows) window
     * offsets (latest in time) are excluded from training and evaluated
     * forward-only at the end of each epoch (weights and optimizer state are
     * NOT touched by the eval pass).  Valid range [0.0, 0.5]; values are
     * clamped.  0.0 disables holdout (default) and preserves the exact
     * pre-holdout training behavior (same seed => same weights). */
    float    holdout_fraction;
};

/* Return a chronos_train_params initialised with fine-tuning-safe defaults.
 * eps=1e-2 (NOT the AdamW default 1e-8), lr=5e-4, max_grad_norm=1.0.
 * See the eps field comment above for the rationale. */
LLAMA_API struct chronos_train_params llama_chronos_train_default_params(void);

/* Fine-tune a loaded Chronos-2 model in place.
 * ctx            - a loaded chronos_ctx (weights will be modified in place).
 * series         - array of n_series chronos_train_series descriptors.
 * n_series       - length of the series array; >= 1 must be TARGET role.
 * params         - training hyperparameters (use train_default_params() as base).
 *
 * Internally: marks weights trainable, enumerates sliding windows of
 * (context_length, horizon) over each series, builds the static
 * forward+pinball+row-mask graph once, and runs AdamW for `epochs` passes.
 * NaN values in target future windows are automatically masked out of the
 * loss so missing ground-truth labels do not produce NaN gradients.
 *
 * Returns 0 on success; non-zero if the dataset is invalid, a window does
 * not fit, or an internal allocator error occurs.  On non-zero return the
 * model weights may be partially updated (training was interrupted). */
LLAMA_API int           llama_chronos_train(
        chronos_ctx                         * ctx,
        const struct chronos_train_series   * series,
        size_t                                n_series,
        const struct chronos_train_params   * params);

/* Progress snapshot passed to the training callback on every window eval and
 * once more at the end of each epoch (with mean_loss set and window==n_windows).
 * The three *_per_label / eval_loss fields normalize the SUM pinball loss by
 * the trainable-label count (rows with row_mask=1 times n_quantiles) so values
 * are comparable across window sizes and datasets; -1.0 marks "not valid on
 * this call".  Normalization is REPORTING ONLY — the optimizer still minimizes
 * the SUM loss. */
struct chronos_train_progress {
    int    epoch;            /* 0-based current epoch                           */
    int    n_epochs;         /* total epochs requested                          */
    int    window;           /* 0-based window index within the epoch           */
    int    n_windows;        /* total TRAINING windows per epoch (holdout windows excluded) */
    double mean_loss;        /* epoch mean loss (valid on end-of-epoch call; <0 otherwise) */
    double last_window_loss; /* most recent window's individual loss            */
    /* --- appended (ABI-safe): per-label reporting + holdout eval ----------- */
    double eval_loss;        /* per-label mean pinball loss on the holdout windows;
                                valid (>=0) only on end-of-epoch calls when
                                holdout_fraction > 0; -1.0 otherwise            */
    double mean_loss_per_label;        /* epoch mean_loss / mean trainable-label
                                count per training window; valid (>=0) only on
                                end-of-epoch calls; -1.0 on window events       */
    double last_window_loss_per_label; /* window loss / that window's trainable-
                                label count; -1.0 on epoch events or when the
                                window has 0 trainable labels                   */
};

/* Training progress callback.  Called once per window (with mean_loss<0) and
 * once per epoch (with window==n_windows and mean_loss>=0).
 * Return true to continue training; return false to request cooperative
 * cancellation — the current window is completed and then training stops. */
typedef bool (*chronos_train_cb)(void * user_data, const struct chronos_train_progress * p);

/* Like llama_chronos_train but accepts an optional progress/cancel callback.
 * cb       - callback invoked per window and per epoch; NULL disables callbacks.
 * user_data- opaque pointer forwarded to every cb invocation.
 *
 * Returns 0 on success, 1 on failure, 2 if cancelled by the callback. */
LLAMA_API int llama_chronos_train_cb(
        chronos_ctx                         * ctx,
        const struct chronos_train_series   * series,
        size_t                                n_series,
        const struct chronos_train_params   * params,
        chronos_train_cb                      cb,
        void                                * user_data);

/* Create a backend scheduler suitable for ggml_opt training over the model's
 * compute backend.  graph_size should exceed CHRONOS_GRAPH_NODES (1024) to
 * accommodate the forward + loss + backward graph; the T7 driver will size it
 * from the actual node count; for smoke tests 2048 is sufficient.
 *
 * Backend policy:
 *   - CPU model  → single-backend sched over ctx->backend; *out_cpu_fallback = NULL.
 *   - GPU model  → two-backend sched {ctx->backend, cpu_fallback};
 *                  *out_cpu_fallback set to the new CPU backend.
 *
 * Lifecycle (caller's responsibility):
 *   1. sched = chronos_create_train_sched(ctx, graph_size, &cpu_be)
 *   2. [optional] ggml_backend_sched_reserve(sched, measure_graph)
 *   3. ggml_backend_sched_graph_compute(sched, graph)   [repeatable]
 *   4. ggml_backend_sched_free(sched)
 *   5. if (cpu_be) { ggml_backend_free(cpu_be); }   // AFTER step 4
 *
 * Returns NULL on failure (ctx or backend is NULL, or allocation error).
 */
LLAMA_API ggml_backend_sched_t chronos_create_train_sched(
        chronos_ctx    * ctx,
        size_t           graph_size,
        ggml_backend_t * out_cpu_fallback);  /* [out] may be NULL */

/* Compose the elementwise pinball (quantile) loss on the forecast output
 * out_pred = "prediction_scaled" [horizon_full, num_quantiles, B] (normalized
 * space).  Standard pinball loss for quantile level q_i:
 *
 *   L[h,i,b] = q_i * relu(y[h,b] - y_hat[h,i,b])           (under-prediction)
 *            + (1 - q_i) * relu(y_hat[h,i,b] - y[h,b])     (over-prediction)
 *
 * Built from existing differentiable ops only (sub/neg/relu/mul/add) — no
 * custom op — so the backward pass uses ggml's verified op gradients.
 *
 * Creates three host-filled input leaves in gctx (all ggml_set_input):
 *   target [horizon_full, 1, B]   — shared target, broadcasts over the quantiles
 *   q      [1, num_quantiles, 1]  — the quantile levels q_i
 *   q1     [1, num_quantiles, 1]  — 1 - q_i (separate constant leaf, NOT 1-q in-graph)
 *
 * Returns the [horizon_full, num_quantiles, B] loss-elements tensor (named
 * "pinball_elems") to hand to ggml_opt (LOSS_TYPE_SUM reduces it to the scalar
 * loss).  Does NOT call ggml_set_output / ggml_set_loss — ggml_opt's SUM owns that.
 * out_target / out_q / out_q1 may each be NULL if the caller does not need the leaf. */
LLAMA_API struct ggml_tensor * chronos_pinball_loss(
        struct ggml_context * gctx,
        struct ggml_tensor  * out_pred,
        struct ggml_tensor ** out_target,   /* [out] target leaf [H,1,B], may be NULL */
        struct ggml_tensor ** out_q,        /* [out] quantile-level leaf [1,21,1], may be NULL */
        struct ggml_tensor ** out_q1);      /* [out] (1-q) leaf [1,21,1], may be NULL */

#ifdef __cplusplus
}
#endif

#endif // LLAMA_CHRONOS_H
