#pragma once
// llama-chronos-internal.h — Internal header for Chronos-2 engine.
//
// DO NOT include from public headers.  Exposes chronos_ctx (and helpers) to
// both the inference TU (llama-chronos.cpp) and the training TU
// (llama-chronos-train.cpp), so that training code can access
// ctx->backend / ctx->tensors / ctx->hparams / ctx->ctx_gguf directly.
//
// Moved here from llama-chronos.cpp as part of Phase 2 Task 4 enabling
// refactor.  PURE MOVE — no field additions or removals.

#include "llama-chronos.h"    // chronos_hparams, CHRONOS_MAX_LAYERS
#include "ggml.h"                  // ggml_tensor, ggml_context, ggml_cgraph
#include "ggml-backend.h"          // ggml_backend_t, ggml_backend_buffer_t
#include "ggml-opt.h"              // ggml_opt_context_t (training, T6)
#include "gguf.h"                  // gguf_context

#include <map>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Internal context
// ---------------------------------------------------------------------------

struct chronos_block {
    // time attention
    struct ggml_tensor * time_attn_norm;
    struct ggml_tensor * time_attn_q;
    struct ggml_tensor * time_attn_k;
    struct ggml_tensor * time_attn_v;
    struct ggml_tensor * time_attn_o;
    // group attention
    struct ggml_tensor * group_attn_norm;
    struct ggml_tensor * group_attn_q;
    struct ggml_tensor * group_attn_k;
    struct ggml_tensor * group_attn_v;
    struct ggml_tensor * group_attn_o;
    // feed-forward
    struct ggml_tensor * ffn_norm;
    struct ggml_tensor * ffn_wi;
    struct ggml_tensor * ffn_wo;
};

struct chronos_ctx {
    chronos_hparams hparams;

    // Weight storage
    struct ggml_context  * ctx_weights = nullptr;
    ggml_backend_buffer_t  buffer      = nullptr;
    ggml_backend_t         backend     = nullptr;

    // Retained load-time GGUF context (needed by the weight saver to preserve
    // GGUF array metadata such as chronos.quantiles which has no C setter).
    struct gguf_context * ctx_gguf = nullptr;

    // Path used to load this context (populated by llama_chronos_load_dev
    // so that chronos_gradparity can reload a second context on a different backend).
    std::string gguf_path;

    // Named tensor map (populated during load, used by binding)
    std::map<std::string, struct ggml_tensor *> tensors;

    // -----------------------------------------------------------------------
    // Model tensors (strict binding — all 170 must be present)
    // -----------------------------------------------------------------------

    // reg token embedding: [d_model]
    struct ggml_tensor * reg_embd_weight = nullptr;

    // input embed MLP (3-branch: hidden / output / residual, each with weight+bias)
    struct ggml_tensor * input_embed_hidden_weight   = nullptr;
    struct ggml_tensor * input_embed_hidden_bias     = nullptr;
    struct ggml_tensor * input_embed_output_weight   = nullptr;
    struct ggml_tensor * input_embed_output_bias     = nullptr;
    struct ggml_tensor * input_embed_residual_weight = nullptr;
    struct ggml_tensor * input_embed_residual_bias   = nullptr;

    // output embed MLP
    struct ggml_tensor * output_embed_hidden_weight   = nullptr;
    struct ggml_tensor * output_embed_hidden_bias     = nullptr;
    struct ggml_tensor * output_embed_output_weight   = nullptr;
    struct ggml_tensor * output_embed_output_bias     = nullptr;
    struct ggml_tensor * output_embed_residual_weight = nullptr;
    struct ggml_tensor * output_embed_residual_bias   = nullptr;

    // transformer blocks [0..n_layers-1]
    chronos_block blocks[CHRONOS_MAX_LAYERS];

    // final norm
    struct ggml_tensor * output_norm_weight = nullptr;

    // stats
    int tensors_bound = 0;

};

// ---------------------------------------------------------------------------
// Host preprocessing helpers
// ---------------------------------------------------------------------------

struct preproc_dims {
    int N_eff;  // min(N, context_length)
    int ncp;    // ceil(N_eff / input_patch_size)
    int nop;    // min(max_output_patches, ceil(horizon / output_patch_size))
    int L;      // ncp + 1 + nop  (ctx patches | REG | future patches)
};

// ---------------------------------------------------------------------------
// Shared forward graph builder (T2) — exported for the training TU (T6).
// ---------------------------------------------------------------------------
//
// chronos_build_forward result.  Holds the input leaf tensors, the forecast
// output tensor, the derived preprocessing dims, the per-series instance-norm
// state, and the HOST backing buffers that the caller uploads after the graph
// is allocated.  Definition lives here (was local to llama-chronos.cpp)
// so llama-chronos-train.cpp can build the same forward graph for training.
struct chronos_graph_inputs {
    // Input leaf tensors (set_input, backed by host buffers below).
    ggml_tensor * l_feat_ctx   = nullptr;
    ggml_tensor * l_feat_fut   = nullptr;
    ggml_tensor * l_time_mask  = nullptr;
    ggml_tensor * l_group_mask = nullptr;
    ggml_tensor * l_pos        = nullptr;
    // Output tensor: "prediction_scaled" [horizon_full,21,B], ggml_set_output.
    ggml_tensor * out_pred     = nullptr;
    // Preprocessing dimensions (ncp/nop/L/N_eff).
    preproc_dims pd{};
    // Per-series instance-norm state (host fp64): caller uses for inverse-norm.
    std::vector<double> loc;
    std::vector<double> scale;
    // Host backing buffers — MUST outlive the post-alloc tensor_set upload.
    std::vector<float>   pfc;             // patch_feature_context [feat_dim,ncp,B]
    std::vector<float>   pff;             // patch_feature_future  [feat_dim,nop,B]
    std::vector<float>   host_time_mask;  // [L,L,1,B] F32
    std::vector<float>   host_group_mask; // [B,B,1,L] F32
    std::vector<int32_t> host_pos;        // [L] I32
    // Dump-only intermediate tensors (non-null when req->dump_dir != nullptr).
    ggml_tensor * t_emb_ctx      = nullptr;
    ggml_tensor * t_emb_fut      = nullptr;
    ggml_tensor * t_assembled_h  = nullptr;
    ggml_tensor * t_final_norm   = nullptr;
    ggml_tensor * t_output_embed = nullptr;
    std::vector<ggml_tensor *> t_block_time;
    std::vector<ggml_tensor *> t_block_group;
    std::vector<ggml_tensor *> t_block_ffn;
};

// Build host buffers (instance-norm, features, masks, positions) and the forward
// graph leaves+ops onto an already-created gctx/gf.  Does NOT alloc/compute/free.
// fixed_ctx_len/fixed_horizon: if > 0, use directly (STATIC shape for training);
// if 0, derive per-call from req (inference behaviour).
struct chronos_graph_inputs chronos_build_forward(
        struct ggml_context   * gctx,
        struct ggml_cgraph    * gf,
        chronos_ctx           * ctx,
        const struct chronos_request * req,
        int                     fixed_ctx_len,
        int                     fixed_horizon);

// ---------------------------------------------------------------------------
// T6 — ggml_opt initialization over a chronos forward+pinball graph.
// ---------------------------------------------------------------------------

// AdamW + gradient-clip hyperparameters for chronos fine-tuning.
struct chronos_train_cfg {
    float lr            = 1e-4f;
    float beta1         = 0.9f;
    float beta2         = 0.999f;
    float wd            = 0.0f;
    // Fine-tuning-safe default: the AdamW default (1e-8) DIVERGES on a pretrained
    // model (T7/T11) — a near-zero-gradient tensor gets v≈eps and a full-size step
    // that kicks the model off its minimum.  1e-2 is the only value that generalizes
    // (T11 eps sweep).  Defaulted here so an internal caller that forgets to set it
    // cannot silently inherit the divergent value; the public CLI/API set it too.
    float eps           = 1e-2f;
    float max_grad_norm = 1.0f;
};

// Initialize a ggml_opt context (AdamW, SUM loss) for a chronos forward+pinball
// graph.  Non-static graphs: the caller wires ctx_compute / inputs / outputs via
// ggml_opt_prepare_alloc(opt, ctx_compute, gf, inputs, pinball_elems) before the
// first ggml_opt_alloc (mirrors the proven LLM training path).  `gf` is used to
// size the optimizer's graphs; `inputs` (the feature leaves) and `pinball_elems`
// (the SUM-reduced loss elements) are validated non-null.  The `cfg` object MUST
// outlive the returned opt context (its address is captured for get_opt_pars).
// Returns NULL on invalid arguments.
ggml_opt_context_t chronos_opt_init(
        ggml_backend_sched_t  sched,
        struct ggml_context * ctx_compute,
        struct ggml_cgraph  * gf,
        struct ggml_tensor  * inputs,
        struct ggml_tensor  * pinball_elems,
        const struct chronos_train_cfg & cfg);

// ---------------------------------------------------------------------------
// T7 — training driver + float windowing/batching
// ---------------------------------------------------------------------------
//
// chronos_train_loss — pinball loss masked so ONLY target-role rows (and only the
// first `horizon` positions) contribute to the loss/gradient.  Wraps
// chronos_pinball_loss and multiplies its [horizon_full,21,B] elements by a host-
// filled row-mask leaf [horizon_full,1,B] (1.0 for trainable (h,b), 0.0 otherwise).
// Multiplying by a constant 0/1 leaf keeps gradients correct: masked rows get 0
// gradient.  The returned masked-elements tensor is handed to ggml_opt (SUM).
// out_target / out_q / out_q1 / out_row_mask receive the host-filled leaves.
struct ggml_tensor * chronos_train_loss(
        struct ggml_context * gctx,
        struct ggml_tensor  * out_pred,
        struct ggml_tensor ** out_target,    // [out] [H,1,B]  normalized target
        struct ggml_tensor ** out_q,         // [out] [1,21,1] quantile levels
        struct ggml_tensor ** out_q1,        // [out] [1,21,1] 1 - q
        struct ggml_tensor ** out_row_mask); // [out] [H,1,B]  target-row mask

// A single training series (host-owned, C++ internal type).
// Renamed from chronos_train_series → chronos_train_series_impl to avoid a
// collision with the public C-ABI struct chronos_train_series added to
// include/llama-chronos.h in T10.  `values` spans the full time axis used
// for windowing (context + future); future covariates carry their future values
// in the same vector.  All series in a dataset must share one length.
struct chronos_train_series_impl {
    std::string        id;
    int                role     = 0;   // enum chronos_role (TARGET / PAST_ / FUTURE_COVARIATE)
    int32_t            group_id = 0;   // shared group id => cross-series attention
    std::vector<float> values;
};

// Training dataset: a set of series on a single shared time axis.
struct chronos_train_dataset {
    std::vector<chronos_train_series_impl> series;  // >= 1 must be role==TARGET
};

// Windowing + optimization run configuration.
struct chronos_train_run_cfg {
    int      train_ctx_len = 64;     // context window length per training sample
    int      horizon       = 16;     // label (future) length per training sample
    int      stride        = 0;      // window stride; <=0 => horizon (non-overlapping)
    int      n_epochs      = 100;    // passes over all windows
    bool     shuffle       = true;   // shuffle window order each epoch
    uint32_t seed          = 1234u;  // RNG seed for shuffling
    bool     verbose       = false;  // print per-epoch loss
    // Temporal holdout: fraction of enumerated windows (the LAST ones in time
    // order) excluded from training and evaluated forward-only per epoch.
    // Clamped to [0, 0.5]; 0 disables (default, byte-identical behavior).
    float    holdout_fraction = 0.0f;
    chronos_train_cfg opt;           // AdamW + grad-clip hyperparameters
    // Optional progress/cancel callback (null = disabled).
    // Invoked per window (mean_loss<0) and per epoch (window==n_windows, mean_loss>=0).
    // Return false from the callback to request cooperative cancellation.
    chronos_train_cb  cb      = nullptr;
    void            * cb_user = nullptr;
};

// Result of a training run.
struct chronos_train_result {
    bool                ok        = false;  // false on ingest/validation/alloc error
    bool                cancelled = false;  // true if a callback requested cancel
    int                 n_windows = 0;      // number of windows enumerated
    int                 b_series  = 0;      // series per window (== dataset.series.size())
    std::vector<double> epoch_loss;         // mean window loss per epoch
};

// Validate the dataset, enumerate sliding windows, build the static forward+loss
// graph once, and run AdamW training (graph-reuse: same static graph, fresh window
// data each step).  Returns ok=false (with a stderr message) on any ingest error
// (duplicate ids, mismatched/zero series length, too-short series for one window).
struct chronos_train_result chronos_train(
        chronos_ctx                       * ctx,
        const struct chronos_train_dataset & dataset,
        const struct chronos_train_run_cfg & cfg);

// Self-contained overfit-convergence proof: build a small synthetic dataset with a
// learnable trend+seasonality pattern, train one batch for many steps, and assert
// the loss DECREASES substantially (final < 0.5 * initial).  Prints
// "train overfit: loss <init> -> <final> (ratio X)".  Returns 0 on success.
int chronos_train_overfit(chronos_ctx * ctx);

// ---------------------------------------------------------------------------
// T8 — numerical gradient check (the Phase-2 backward-pass correctness gate)
// ---------------------------------------------------------------------------
//
// Element-wise central finite-difference vs the analytic ggml gradient over a
// representative subset of every weight class (prioritising the group-attention
// path) on a small static B=2 fixture.  Analytic grads come from the proven T7
// ggml_opt OPT-build path (snapshot weights → one eval → read raw grad-acc →
// restore weights, so neither path updates the weights); the FD loss is a separate
// forward-only graph re-evaluated at W[k]±eps with the masked pinball sum taken in
// double on the host.  Prints a per-element table and a "gradcheck: N/N passed"
// summary; returns 0 only when every sampled element is within the 2% relative-
// error tolerance (and at least one non-trivial gradient was exercised).  Requires
// a CPU-loaded model (F32-accurate backward).
int chronos_gradcheck(chronos_ctx * ctx);

// ---------------------------------------------------------------------------
// P3-T3 — GPU-vs-CPU gradient parity smoke (the GPU-default training gate)
// ---------------------------------------------------------------------------
//
// Compares the analytic ggml gradient vectors (from the snapshot→one-ggml_opt-
// eval→read-raw-grad-acc→restore method) computed on a CPU reference context vs.
// a second context loaded on `backend`.  Uses the same B=2 smooth-linear-loss
// fixture as gradcheck (same weight classes, same sampled element indices).
//
// Purpose: verify that the GPU backward pass agrees with the CPU backward pass
// to within a defensible tolerance.  The CPU-vs-CPU case (backend="cpu") must
// yield max rel ≈ 0, proving the harness is sound regardless of GPU availability.
//
// Tolerances (GPU-vs-CPU):
//   ATOL = 1e-2, RTOL = 1e-1  (wider than gradcheck's CPU-vs-FD bounds because
//   GPU backends may use different fp accumulation order / intermediate precision).
//   These are starting values; the observed max rel/abs are always printed so the
//   reviewer can judge whether to tighten.
//
// Requires ctx->gguf_path to be set (set automatically by llama_chronos_load_dev).
// Prints:
//   "gradparity[<backend>]: N/N within tol (max rel=… max abs=…)"  on pass, or
//   "gradparity[<backend>]: backend unavailable"                     when no device.
// Returns: 0 on full pass, 1 on tolerance failure, 2 on backend unavailable,
//          3 on any other setup/compute error.
int chronos_gradparity(chronos_ctx * ctx, const char * backend);
