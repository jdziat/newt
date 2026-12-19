// This file contains functionality for training models using GGML.
// It is not strictly needed vs. just vanilla GGML but it provides a more high-level interface for common needs such as datasets.
// At the bottom of this file especially there are relatively high-level functions that are suitable use or adaptation in user code.
//
// Module maintainer: Johannes Gäßler (@JohannesGaessler, johannesg@5d6.de)

#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <stdint.h>

#ifdef  __cplusplus
extern "C" {
#endif

    struct ggml_opt_dataset;
    struct ggml_opt_context;
    struct ggml_opt_result;

    typedef struct ggml_opt_dataset * ggml_opt_dataset_t;
    typedef struct ggml_opt_context * ggml_opt_context_t;
    typedef struct ggml_opt_result  * ggml_opt_result_t;

    // ====== Loss ======

    // built-in loss types, i.e. the built-in quantities minimized by the optimizer
    // custom loss types can be defined via mean or sum which simply reduce the outputs for all datapoints to a single value
    enum ggml_opt_loss_type {
        GGML_OPT_LOSS_TYPE_MEAN,
        GGML_OPT_LOSS_TYPE_SUM,
        GGML_OPT_LOSS_TYPE_CROSS_ENTROPY,
        GGML_OPT_LOSS_TYPE_MEAN_SQUARED_ERROR,
    };

    // ====== Dataset ======

    GGML_API ggml_opt_dataset_t ggml_opt_dataset_init(
            enum ggml_type type_data,    // the type for the internal data tensor
            enum ggml_type type_label,   // the type for the internal labels tensor
            int64_t        ne_datapoint, // number of elements per datapoint
            int64_t        ne_label,     // number of elements per label
            int64_t        ndata,        // total number of datapoints/labels
            int64_t        ndata_shard); // number of datapoints/labels per shard (unit at which the dataset is shuffled/copied)
    GGML_API void ggml_opt_dataset_free(ggml_opt_dataset_t dataset);

    // get underlying tensors that store the data
    GGML_API int64_t              ggml_opt_dataset_ndata (ggml_opt_dataset_t dataset);
    GGML_API struct ggml_tensor * ggml_opt_dataset_data  (ggml_opt_dataset_t dataset); // shape = [ne_datapoint, ndata]
    GGML_API struct ggml_tensor * ggml_opt_dataset_labels(ggml_opt_dataset_t dataset); // shape = [nd_label,     ndata]

    // shuffle idata first datapoints from dataset with RNG from opt_ctx, shuffle all datapoints if idata is negative
    GGML_API void ggml_opt_dataset_shuffle(ggml_opt_context_t opt_ctx, ggml_opt_dataset_t dataset, int64_t idata);

    // get batch at position ibatch from dataset and copy the data to data_batch and labels_batch
    GGML_API void ggml_opt_dataset_get_batch(
            ggml_opt_dataset_t   dataset,
            struct ggml_tensor * data_batch,   // shape = [ne_datapoint, ndata_batch]
            struct ggml_tensor * labels_batch, // shape = [ne_label,     ndata_batch]
            int64_t              ibatch);
    GGML_API void ggml_opt_dataset_get_batch_host(
            ggml_opt_dataset_t   dataset,
            void               * data_batch,
            size_t               nb_data_batch,
            void               * labels_batch,
            int64_t              ibatch);

    // ====== Model / Context ======

    enum ggml_opt_build_type {
        GGML_OPT_BUILD_TYPE_FORWARD = 10,
        GGML_OPT_BUILD_TYPE_GRAD    = 20,
        GGML_OPT_BUILD_TYPE_OPT     = 30,
    };

    enum ggml_opt_optimizer_type {
        GGML_OPT_OPTIMIZER_TYPE_ADAMW,
        GGML_OPT_OPTIMIZER_TYPE_SGD,
        GGML_OPT_OPTIMIZER_TYPE_LION,      // one F32 momentum, sign update                                     4 B/param
        GGML_OPT_OPTIMIZER_TYPE_ADAFACTOR, // factored second moment over the last two dims, per leading index ~0 B/param
        GGML_OPT_OPTIMIZER_TYPE_ADAMW8BIT, // AdamW with block-wise 8-bit moments (stochastic rounding)         ~2 B/param
        GGML_OPT_OPTIMIZER_TYPE_SGDM,      // SGD with momentum                                                 4 B/param
        GGML_OPT_OPTIMIZER_TYPE_MEQMUON,   // MeqMuon (arXiv 2609.35701): NS5-orthogonalised momentum, row/column RMS equilibration, 4 B/param.
                                           // Matrix rule: apply it with ggml_opt_set_param_optimizer to the 2-D / 3-D (per expert) latents.
        GGML_OPT_OPTIMIZER_TYPE_NORMUON,   // NorMuon (arXiv 2510.05491): NS5 + per-row second moment, 4 B/param + 4 B/row
        GGML_OPT_OPTIMIZER_TYPE_RESQADAM,  // ResQAdam (arXiv 2611.08924): BF16 momentum + top-r SVD projected Adam + residual sign with energy-aware fusion, ~2 B/param
        GGML_OPT_OPTIMIZER_TYPE_ADAMW4BIT, // ZIP-SR 4-bit AdamW (arXiv 2610.12444): NF4 first moment + zero-inclusive 4-bit second moment with preconditioner-space SR, ~1.06 B/param
        GGML_OPT_OPTIMIZER_TYPE_LION8BIT,  // 8-bit block-wise Lion (1 quantized momentum, sign update, supports cautious), ~1.03 B/param
        GGML_OPT_OPTIMIZER_TYPE_LION4BIT,  // 4-bit NF4 block-wise Lion (1 quantized momentum, sign update, supports cautious), ~0.53 B/param
        GGML_OPT_OPTIMIZER_TYPE_ADOPT,     // ADOPT (NeurIPS 2024): decorrelated v_{t-1} denominator + clipped normalized grad, converges for any beta2
        GGML_OPT_OPTIMIZER_TYPE_APOLLO,    // APOLLO-Mini (MLSys 2025): rank-r stateless Rademacher projected Adam scaling, SGD-level state memory
        GGML_OPT_OPTIMIZER_TYPE_DION,      // Dion (2025): low-rank amortized power-iteration orthonormalized update with error-feedback momentum
        GGML_OPT_OPTIMIZER_TYPE_DION3,     // Dion3 (2025/2026): Polar Express Gram Newton-Schulz low-rank orthonormalization with error-feedback momentum
        GGML_OPT_OPTIMIZER_TYPE_MARS_M,    // MARS-M (2025): variance-reduced AdamW via scaled stochastic recursive momentum (m, v, g_prev)
        GGML_OPT_OPTIMIZER_TYPE_SCHEDULE_FREE, // Schedule-Free AdamW (Defazio et al. 2024): z, v state + averaged iterate x without LR decay schedule

        GGML_OPT_OPTIMIZER_TYPE_COUNT
    };

    // Master copy of trainable parameters that are stored in BF16 / F16 (see docs/training-optimizers.md)
    enum ggml_opt_master_weights {
        GGML_OPT_MASTER_NONE = 0, // the update is applied to the BF16 / F16 value directly and written back with STOCHASTIC ROUNDING (unbiased)
        GGML_OPT_MASTER_FP32 = 1, // an F32 copy of the parameter holds the exact value; the BF16 / F16 parameter is its round-to-nearest value (+4 B/param)
    };

    // parameters that control which optimizer is used and how said optimizer tries to find the minimal loss
    struct ggml_opt_optimizer_params {
        struct {
            float alpha; // learning rate
            float beta1; // first AdamW momentum
            float beta2; // second AdamW momentum
            float eps;   // epsilon for numerical stability
            float wd;    // weight decay - 0.0f to disable
        } adamw;
        struct {
            float alpha; // learning rate
            float wd;    // weight decay
        } sgd;
        // appended fields: a zero-initialised struct keeps meaning "default" through ggml_opt_get_default_optimizer_params
        struct {
            float alpha; // learning rate
            float beta1; // interpolation of the update direction
            float beta2; // momentum decay
            float wd;    // decoupled weight decay
        } lion;
        struct {
            float alpha;  // learning rate
            float wd;     // decoupled weight decay
            float clip_d; // update clipping threshold d (RMS of the update, per matrix)
            float decay;  // appended: exponent c of beta2_t = 1 - t^-c (0 = the default 0.8; Shazeer & Stern 2018 use 0.8, a smaller c averages over a longer history)
        } adafactor;
        struct {
            float alpha, beta1, beta2, eps, wd;
        } adamw8bit;
        struct {
            float alpha;    // learning rate
            float momentum; // buf = momentum*buf + g
            float wd;
        } sgdm;
        struct {
            float alpha; // learning rate
            float mu;    // momentum decay: B = mu B + G
            float rho;   // update scale (0.2)
            float wd;    // decoupled weight decay
        } meqmuon;
        struct {
            float alpha; // learning rate
            float beta1; // momentum EMA
            float beta2; // per-row second moment EMA
            float eps;
            float rho;   // update scale (0.2)
            float wd;
        } normuon;
        struct {
            float   alpha;    // learning rate
            float   beta1;    // first moment EMA (default 0.9)
            float   beta2;    // projected second moment EMA (default 0.999)
            float   eps;      // numerical stability epsilon (default 1e-8)
            float   wd;       // decoupled weight decay
            int32_t interval; // subspace refresh interval tau in steps (0 = default 400)
        } resqadam;
        struct {
            float alpha, beta1, beta2, eps, wd;
        } adamw4bit;
        struct {
            float alpha, beta1, beta2, wd;
        } lion8bit;
        struct {
            float alpha, beta1, beta2, wd;
        } lion4bit;
        struct {
            float alpha, beta1, beta2, eps, wd;
        } adopt;
        struct {
            float   alpha, beta1, beta2, eps, wd;
            int32_t interval; // projection refresh interval in steps (0 = default 200)
        } apollo;
        struct {
            float alpha; // learning rate
            float mu;    // error-feedback decay (default 0.95)
            float rho;   // update scale (default 0.2)
            float eps;   // numerical stability epsilon (default 1e-8)
            float wd;    // decoupled weight decay
        } dion;
        struct {
            float alpha; // learning rate
            float mu;    // error-feedback decay (default 0.95)
            float rho;   // update scale (default 0.2)
            float eps;   // numerical stability epsilon (default 1e-8)
            float wd;    // decoupled weight decay
        } dion3;
        struct {
            float alpha; // learning rate (default 0.001)
            float beta1; // first moment EMA (default 0.95)
            float beta2; // second moment EMA (default 0.99)
            float eps;   // numerical stability epsilon (default 1e-8)
            float wd;    // decoupled weight decay
            float gamma; // recursive variance-reduction scaling (default 0.025)
        } mars_m;
        struct {
            float alpha; // learning rate (default 0.0025)
            float beta1; // Schedule-Free interpolation weight beta (default 0.9)
            float beta2; // second moment EMA (default 0.999)
            float eps;   // numerical stability epsilon (default 1e-8)
            float wd;    // decoupled weight decay
        } schedule_free;
    };

    // callback to calculate optimizer parameters prior to a backward pass
    // userdata can be used to pass arbitrary data
    typedef struct ggml_opt_optimizer_params (*ggml_opt_get_optimizer_params)(void * userdata);

    // returns the default optimizer params (constant, hard-coded values)
    // userdata is not used
    GGML_API struct ggml_opt_optimizer_params ggml_opt_get_default_optimizer_params(void * userdata);

    // casts userdata to ggml_opt_optimizer_params and returns it
    GGML_API struct ggml_opt_optimizer_params ggml_opt_get_constant_optimizer_params(void * userdata);

    // parameters for initializing a new optimization context
    struct ggml_opt_params {
        ggml_backend_sched_t backend_sched; // defines which backends are used to construct the compute graphs

        // by default the forward graph needs to be reconstructed for each eval
        // if ctx_compute, inputs, and outputs are set the graphs are instead allocated statically
        struct ggml_context * ctx_compute;
        struct ggml_tensor  * inputs;
        struct ggml_tensor  * outputs;

        enum ggml_opt_loss_type  loss_type;
        enum ggml_opt_build_type build_type;

        int32_t opt_period; // after how many gradient accumulation steps an optimizer step should be done

        ggml_opt_get_optimizer_params get_opt_pars;    // callback for calculating optimizer parameters
        void *                        get_opt_pars_ud; // userdata for calculating optimizer parameters

        // only GGML_OPT_OPTIMIZER_TYPE_ADAMW needs m, v momenta per parameter tensor
        enum ggml_opt_optimizer_type optimizer;

        size_t max_graph_size; // max nodes for the forward graph (0 = use GGML_DEFAULT_GRAPH_SIZE)

        bool force_non_chunked_ce; // force non-chunked cross-entropy even for large vocab (for GPU training)

        float max_grad_norm; // global gradient norm clipping threshold (0.0 = disabled)

        // Optional gradient synchronisation across cooperating processes (tensor parallelism). `grad_sync` is called while the optimizer graph is built, once
        // per trainable parameter (in graph order, identical on every process), and returns the gradient the optimizer step and the norm must use (e.g. the
        // all-reduced one; NULL = keep `grad`). It sets *sharded to true when the parameter is a SLICE that only this process holds (its gradient differs from
        // process to process and each slice counts once in the global norm); a replicated parameter (*sharded false, the default) has the same gradient
        // everywhere and counts once. `norm_sync` (required with `grad_sync`) receives the scalar sum of the squares of the sharded gradients and returns its
        // sum over all processes. Both receive F32 gradients only.
        struct ggml_tensor * (*grad_sync)(struct ggml_context * ctx, struct ggml_tensor * param, struct ggml_tensor * grad, bool * sharded, void * ud);
        struct ggml_tensor * (*norm_sync)(struct ggml_context * ctx, struct ggml_tensor * sq_sum_sharded, void * ud);
        void *               sync_ud;

        // appended: zero means the default
        enum ggml_opt_master_weights master_weights; // for BF16 / F16 parameters: GGML_OPT_MASTER_NONE (stochastic rounding) or FP32
        uint32_t                     sr_seed;        // seed of the stochastic rounding RNG: identical on every data parallel rank (see ggml/src/ggml-opt-step.h)
        int32_t                      q8_block;       // 8-bit / 4-bit AdamW quantisation block (power of two, 32..1024; 0 = 256)
        bool                         round_nearest;  // BF16 / F16 without master: round to nearest instead of stochastically (for comparison)
        int32_t                      resqadam_rank;  // ResQAdam principal subspace rank r (1..1024; 0 = 32; clamped to min(R, C) per matrix)
        bool                         cautious;       // Cautious sign-alignment update mask (arXiv 2411.16085): mask = (u*g > 0), rescaled by 1/mean(mask)
        bool                         offload_checkpoints; // Pin GGML_TENSOR_FLAG_CHECKPOINT boundary tensors to CPU host RAM when GPU + CPU backends are scheduled
        bool                         cautious_wd;    // Cautious Weight Decay (ICLR 2026): apply decoupled WD only where upd * w >= 0
        bool                         polar_express;  // Polar Express (2025/2026): use 5-step minimax polynomial schedule instead of heuristic NS5 in MeqMuon/NorMuon
    };

    // get parameters for an optimization context with defaults set where possible
    // parameters for which no sensible defaults exist are supplied as arguments to this function
    GGML_API struct ggml_opt_params ggml_opt_default_params(
            ggml_backend_sched_t    backend_sched,
            enum ggml_opt_loss_type loss_type);

    GGML_API ggml_opt_context_t ggml_opt_init(struct ggml_opt_params params);
    GGML_API void ggml_opt_free(ggml_opt_context_t opt_ctx);

    // set gradients to zero, initialize loss, and optionally reset the optimizer
    GGML_API void ggml_opt_reset(ggml_opt_context_t opt_ctx, bool optimizer);

    GGML_API bool ggml_opt_static_graphs(ggml_opt_context_t opt_ctx); // whether the graphs are allocated_statically
    GGML_API bool ggml_opt_alloc_failed(ggml_opt_context_t opt_ctx); // whether the last ggml_opt_alloc failed (e.g. GPU OOM)
    GGML_API struct ggml_cgraph * ggml_opt_allocated_graph(ggml_opt_context_t opt_ctx); // the full graph passed to backend_sched (includes backward+optimizer nodes)

    // L2 norm of all trainable gradients from the last optimizer step.
    // Always computed (for diagnostics). Returns NaN if no trainable parameters exist.
    GGML_API float ggml_opt_grad_norm(ggml_opt_context_t opt_ctx);

    // ---- optimizer state for checkpoints ----
    // The state is a list of NAMED tensors ("<param>.m", "<param>.v", "<param>.master", ...; sorted by name), the step counter `iter` (AdamW bias correction) and the RNG that shuffles datasets.
    // Export (after the first ggml_opt_alloc, when the tensors exist): ggml_opt_state_named_count / ggml_opt_state_named_get, read the tensor with ggml_backend_tensor_get.
    // Import (any time before the step that must use it): ggml_opt_state_set per tensor + ggml_opt_state_set_iter; the data is written into the live tensors by the
    // next ggml_opt_eval, after the graph resets that zero the moments. A name or size that does not match, or a tensor left over, finishes the context like a failed
    // compute (ggml_opt_last_compute_status) and ggml_opt_state_error names the reason.
    GGML_API int      ggml_opt_state_named_count(ggml_opt_context_t opt_ctx);
    GGML_API bool     ggml_opt_state_named_get(ggml_opt_context_t opt_ctx, int i, char * name, size_t name_size, struct ggml_tensor ** tensor);   // "<param>.<key>"; false until the tensors are allocated
    GGML_API void     ggml_opt_state_allow_missing(ggml_opt_context_t opt_ctx, bool allow);   // default false: state the checkpoint lacks is an error; true: it starts from zero
    GGML_API void     ggml_opt_state_set_iter(ggml_opt_context_t opt_ctx, int64_t iter);
    GGML_API void     ggml_opt_state_set(ggml_opt_context_t opt_ctx, const char * name, const void * data, size_t nbytes);
    GGML_API const char * ggml_opt_state_error(ggml_opt_context_t opt_ctx);   // NULL when none
    GGML_API size_t   ggml_opt_state_serialize_rng(ggml_opt_context_t opt_ctx, char * buf, size_t cap);   // returns the size needed; writes only when cap is enough
    GGML_API bool     ggml_opt_state_restore_rng(ggml_opt_context_t opt_ctx, const char * buf, size_t n);

    // when enabled, graph pointers are preserved after ggml_opt_eval (not nulled)
    // this allows reusing the same backward/optimizer graphs across multiple eval calls
    // with the same forward graph structure (e.g., across training chunks with identical shapes)
    GGML_API void ggml_opt_set_reuse_graphs(ggml_opt_context_t opt_ctx, bool reuse);

    // Forward-only (validation) mode for reused graphs.  With reuse_graphs
    // enabled, ggml_opt_alloc(opt_ctx, /*backward=*/false) still selects the
    // full gb_opt graph (to avoid graph-identity switches); WITHOUT this flag
    // the subsequent ggml_opt_eval would perform a real optimizer step.  While
    // forward_only is true, every ggml_opt_eval pins the optimizer to identity
    // parameters (the non-step-ubatch mechanism: alpha=0, beta1=beta2=1, wd=0)
    // and does NOT advance iter/opt_i — weights, momenta and the accumulation
    // schedule are left untouched, and the backward pass of the superset graph is seeded with a zero loss gradient, so nothing is added to the gradient
    // accumulators either (an eval between two ubatches of one accumulation period cannot leak into the next step): the eval reports loss only.
    // Remember to set it back to false before the next training step.
    GGML_API void ggml_opt_set_forward_only(ggml_opt_context_t opt_ctx, bool forward_only);

    // Set pre-cast BF16 weight cache for backward pass optimization.
    // Cache array is indexed by graph hash set slots. When set, the backward
    // uses cached BF16 copies instead of per-step Q8_0→BF16 CAST nodes.
    GGML_API void ggml_opt_set_bf16_cache(ggml_opt_context_t opt_ctx, struct ggml_tensor ** cache);

    // Data parallelism: several processes ("ranks") train the same model on different data and every optimizer step applies the
    // MEAN of their gradients. Once this is set the gradient of an accumulation period is computed into the F32 gradient
    // accumulators, and on its last ubatch ggml_opt_eval calls
    //   reduce(grads, n, userdata)      with every accumulator (device memory: use ggml_backend_tensor_get / _set), which must
    //                                   leave in each the mean over the ranks, identical on every rank;
    // then runs the optimizer step (norm, clipping, AdamW / SGD) on the reduced gradients as a separate graph, then calls
    //   post_step(params, n, userdata)  (optional) with every trainable parameter, in the same order (e.g. to verify or broadcast).
    // The order of `grads` / `params` is the graph order of the parameters, identical on every rank that builds the same graph.
    // A false return finishes the context like a failed compute (ggml_opt_last_compute_status is GGML_STATUS_FAILED).
    // Non-static graphs only (ggml_opt_prepare_alloc), and before the first ggml_opt_alloc.
    typedef bool (*ggml_opt_dp_fn)(struct ggml_tensor * const * tensors, int n_tensors, void * userdata);
    // The squared global gradient norm of the step graph is given by the caller (the reduce hook calls ggml_opt_dp_set_norm_sq) instead of being summed over this rank's accumulators:
    // needed when the accumulators differ across the ranks by design (expert parallelism), so that the clip coefficient is the same on every rank. Before the first ggml_opt_alloc.
    GGML_API void ggml_opt_set_dp_global_norm(ggml_opt_context_t opt_ctx, bool on);
    GGML_API void ggml_opt_dp_set_norm_sq(ggml_opt_context_t opt_ctx, float norm_sq);
    GGML_API void ggml_opt_set_data_parallel(ggml_opt_context_t opt_ctx, ggml_opt_dp_fn reduce, ggml_opt_dp_fn post_step, void * userdata);

    // ZeRO sharding on top of data parallelism (stages 1, 2 and 3; see docs/multi-gpu-training.md "ZeRO sharding").
    //
    // stage 1 / 2: all trainable parameters (F32, BF16 or F16) are laid end to end in one flat element space (graph order). Rank r OWNS the
    // contiguous range [bounds[r], bounds[r+1]) of it. The cuts are balanced to the element for the element-wise optimizers (AdamW, SGD, SGDM,
    // Lion) and only fall on the units the optimizer state is made of otherwise: a quantization block of a parameter (8-bit AdamW) or a slice
    // of the leading index of a parameter (Adafactor: whole matrices, or whole per-expert matrices of a 3-D stack, because its row / column
    // statistics need every element of a matrix). A rank keeps the state (and the F32 master copy, with ggml_opt_params.master_weights) and the
    // gradient it steps with for the owned range ONLY, steps only the owned range, then the updated parameters are all-gathered. The collectives
    // work on HOST float buffers that cover a window [g0, g0+n) and are called by every rank in the same order:
    //   reduce_scatter(in, g0, n, bounds, out, ud)  in: this rank's n gradient values of the window; out: receives the MEAN over the ranks of the
    //                                                part of the window this rank owns (max(0, min(hi, g0+n) - max(lo, g0)) floats, in order)
    //   all_gather(buf, g0, n, bounds, ud)          buf holds n values of the window, the part this rank owns is valid; on return all n are valid
    //   all_sum(v, n, ud)                           in-place sum over the ranks of n doubles (identical result on every rank)
    // `bounds` has world+1 entries in the coordinates of g0 (stage 3 passes the parameter-local ones).
    // stage 1: gradients are accumulated in full in the graph (as in data parallelism) and reduce-scattered once per optimizer step.
    // stage 2: no full gradient accumulator exists: the gradient of every parameter is reduce-scattered after every micro-batch and only the
    //          owned range is accumulated (on the host). One reduce-scatter per micro-batch instead of one per step.
    // stage 3 (parameter sharding, FSDP): the parameters themselves are sharded. Only parameters that the graph builder routes through
    //          ggml_opt_zero_param are supported (all trainable parameters of the graph must be). See there.
    // post_step (optional) receives every parameter after the all-gather, like ggml_opt_set_data_parallel (stage 1 / 2).
    // Replaces ggml_opt_set_data_parallel (the two are exclusive); same constraints (non-static graphs, before the first ggml_opt_alloc).
    struct ggml_opt_zero_comm {
        int      stage;   // 1, 2 or 3
        int      rank;
        int      world;
        bool   (*reduce_scatter)(const float * in, int64_t g0, int64_t n, const int64_t * bounds, float * out, void * ud);
        bool   (*all_gather)(float * buf, int64_t g0, int64_t n, const int64_t * bounds, void * ud);
        bool   (*all_sum)(double * v, int n, void * ud);
        ggml_opt_dp_fn post_step;
        void * ud;
        int64_t window_floats; // size of one collective window (0 = 4M floats)
    };
    GGML_API void ggml_opt_set_zero(ggml_opt_context_t opt_ctx, const struct ggml_opt_zero_comm * comm);

    // The uniform ownership boundaries: bounds[0..world], bounds[0] = 0, bounds[world] = total, sizes differ by at most one element.
    GGML_API void ggml_opt_zero_bounds(int64_t total, int world, int64_t * bounds);
    // The same for tensors whose ownership can only be cut at multiples of gran[i] elements counted from the start of the tensor i (the last unit of
    // a tensor may be partial): offsets[0..n] are the flat offsets (ggml_opt_zero_layout), gran[i] >= 1. Every cut is the allowed position nearest
    // to the uniform one, so with gran == 1 everywhere this is ggml_opt_zero_bounds.
    GGML_API void ggml_opt_zero_bounds_aligned(const int64_t * offsets, const int64_t * gran, int n, int world, int64_t * bounds);
    // Flat offsets of tensors with the given element counts; alias[i] >= 0 marks tensor i as TIED to the earlier tensor alias[i] (same storage:
    // it adds no elements and starts where its target starts). offsets[n] = total. alias may be null.
    GGML_API void ggml_opt_zero_layout(const int64_t * numel, const int * alias, int n, int64_t * offsets);
    // The element unit the ownership of a parameter of shape ne can be cut at for `opt`: 1 (element-wise state), the quantization block (8-bit
    // AdamW) or ne0*ne1 (Adafactor: one matrix of the leading index).
    GGML_API int64_t ggml_opt_zero_granule(enum ggml_opt_optimizer_type opt, const int64_t ne[4], int q8_block);

    struct ggml_opt_zero_stats {
        int      stage, rank, world;
        int64_t  total_elems;        // all trainable elements
        int64_t  lo, hi;             // the owned range (stage 1 / 2; stage 3: the owned elements of every parameter, lo = 0, hi = their number)
        size_t   state_bytes;        // optimizer state of the owned range, master copies included (device)
        size_t   grad_persistent;    // gradient bytes alive between micro-batches: full accumulators (stage 1) or the owned range (stage 2 host, stage 3 device)
        size_t   grad_step_bytes;    // device tensors holding the owned gradient for the step
        size_t   param_bytes;        // parameter bytes this rank keeps resident: all of them (stage 1 / 2), the owned shards (stage 3)
        size_t   param_bytes_device; // stage 3: of param_bytes, the shard bytes that sit in a non-host (device) buffer
        size_t   gather_peak_bytes;  // stage 3: the most gathered (full-size, transient) parameter bytes alive at once over the training graph (the allocator frees each after its last use)
        size_t   gather_all_bytes;   // stage 3: the bytes of all gathered tensors of the graph if they were alive together (what keeping them from forward to backward would cost)
        int64_t  iter;               // optimizer steps taken (AdamW bias correction)
        float    grad_norm;          // global gradient norm of the last step
    };
    GGML_API bool ggml_opt_zero_get_stats(ggml_opt_context_t opt_ctx, struct ggml_opt_zero_stats * stats);

    // OPTIMIZER-STATE CHECKPOINTS of a ZeRO optimizer, in a layout that does not depend on the world size. A state tensor of parameter `param`
    // with key `key` ("m", "v", "buf", "row", "col", "scratch", "m_q", "m_s", "v_q", "v_s" or "master") has a canonical FULL size (full_numel
    // elements of `type`); this rank holds the slice [off, off+count) of it. A full checkpoint is made of the slices of every rank put back
    // together, so any world size (any partition) can load it; a sharded one is the slices of one rank, loadable where the same slices are owned.
    struct ggml_opt_zero_slice {
        const char *   param;        // parameter name
        const char *   key;
        enum ggml_type type;
        int64_t        full_numel;
        int64_t        off, count;
    };
    GGML_API int  ggml_opt_zero_slice_count(ggml_opt_context_t opt_ctx);   // 0 before the state exists (the first ggml_opt_alloc)
    GGML_API bool ggml_opt_zero_slice_info(ggml_opt_context_t opt_ctx, int index, struct ggml_opt_zero_slice * info);
    GGML_API bool ggml_opt_zero_slice_read(ggml_opt_context_t opt_ctx, int index, void * dst);   // count elements of the slice type
    // Hand a slice of a loaded checkpoint to the optimizer (copied; call as often as needed, also before the first ggml_opt_alloc), then commit.
    // Commit takes from the staged slices what this rank owns (a state that does not cover it finishes the context with a message), sets the step
    // counter, keeps the loaded master copies instead of re-seeding them from the (rounded) parameters, and frees the staging. When the state does
    // not exist yet it happens when it is built. Returns false (and discards the staged slices) when this rank's slices are already known not to be covered.
    GGML_API bool ggml_opt_zero_stage_state(ggml_opt_context_t opt_ctx, const char * param, const char * key, enum ggml_type type,
                                            int64_t full_numel, int64_t off, int64_t count, const void * data);
    GGML_API bool ggml_opt_zero_commit_state(ggml_opt_context_t opt_ctx, int64_t iter);

    // STAGE 3 (parameter sharding). Call INSTEAD of using the leaf tensor `w` in the forward graph: returns the tensor to use in its place (a gather
    // node: all-gather of the shards into a transient full-size tensor), once per use. `w` is a trainable leaf that defines the name, shape and type
    // (it is not read by the graph; with stage 3 it may stay a metadata-only tensor: ggml_opt_zero_param copies the owned part of its data when it
    // has data, which the caller may free afterwards). The optimizer trains the owned shard. The allocator frees every gathered tensor after its last
    // use, and the backward pass re-gathers it just before its first use there (a second node), so a gathered parameter is alive only around the
    // layers that read it, not from the forward to the backward pass; its gradient is reduce-scattered into the owned shard right after it is produced.
    // The gather and reduce-scatter nodes run on the CPU backend (the same way the tensor-parallel and expert-parallel comm ops do): on a GPU run
    // the full parameter transits through host memory. Requirements: the gradient of the used tensor is F32 / BF16 / F16, `w` is contiguous with no
    // view, ggml_opt_set_zero(stage 3) was called, non-static graphs, same graph on every rank. `ctx` is the graph's compute context.
    GGML_API struct ggml_tensor * ggml_opt_zero_param(ggml_opt_context_t opt_ctx, struct ggml_context * ctx, struct ggml_tensor * w);
    // collective, every rank: the full value of `w` (ggml_nbytes(w) bytes in `out`) / replace the owned shard from a full value (no collective)
    GGML_API bool ggml_opt_zero_param_get(ggml_opt_context_t opt_ctx, const struct ggml_tensor * w, void * out);
    GGML_API bool ggml_opt_zero_param_set(ggml_opt_context_t opt_ctx, const struct ggml_tensor * w, const void * full);

    // Stage 3 SHARD PLACEMENT (shard-at-load). By default the shard of a parameter is allocated on the backend that holds the parameter itself. A model loaded for base-weight
    // ZeRO-3 keeps its trainable weights as a lazy host mapping (nothing is uploaded) and names, per weight, the device backend its owned slice belongs on: `fn(w, ud)` returns
    // that backend (it must be one of the backends of the scheduler) or null for the default. Only the owned slice of `w` is read from the mapping and uploaded.
    // Call after ggml_opt_set_zero (stage 3) and before the first graph is built.
    typedef ggml_backend_t (*ggml_opt_zero_place_fn)(const struct ggml_tensor * w, void * ud);
    GGML_API void ggml_opt_zero_set_shard_placement(ggml_opt_context_t opt_ctx, ggml_opt_zero_place_fn fn, void * ud);
    // `fn(w, off, len, ud)` is called right after the owned slice [off, off+len) (bytes) of `w` was copied out of the model's own tensor into the shard: the caller may release the host
    // pages of that range (a read-only file mapping: madvise), so the peak resident set of a rank holds the slices of a few tensors, not 1/W of the model. `ud` is the placement's.
    typedef void (*ggml_opt_zero_loaded_fn)(const struct ggml_tensor * w, size_t off, size_t len, void * ud);
    GGML_API void ggml_opt_zero_set_shard_loaded(ggml_opt_context_t opt_ctx, ggml_opt_zero_loaded_fn fn);

    // Stage 3 PREFETCH. depth > 0: a worker thread runs the graph's collectives (every gather, re-gather and reduce-scatter) in graph order, so the gather of the next layers
    // overlaps the compute of the current one. At most `depth` gathered parameters wait, unconsumed, in staging and at most `max_staged_bytes` of them (0 = no byte limit; one
    // gather is always allowed so a parameter larger than the cap cannot stall). The collective order is the graph's node order on every rank: identical to the unprefetched
    // run, so the numbers are identical. A failure or a cancel (ggml_opt_zero_prefetch_cancel, also at ggml_opt_free) finishes the in-flight collective, drops the staged data and
    // makes the remaining ones fail the step. depth 0 restores the in-place collectives. Call before the first ggml_opt_alloc.
    GGML_API void ggml_opt_zero_set_prefetch(ggml_opt_context_t opt_ctx, int depth, size_t max_staged_bytes);
    GGML_API void ggml_opt_zero_prefetch_cancel(ggml_opt_context_t opt_ctx);
    struct ggml_opt_zero_pf_stats {
        int64_t gathers, prefetched;      // gathers consumed; of those, already staged when the compute asked (a hit hides the whole transfer)
        int64_t wait_ns;                  // compute-thread time spent waiting for a gather or reduce-scatter
        int64_t comm_ns;                  // worker time inside the collectives
        int64_t staged_peak_bytes;        // largest staged-but-unconsumed gather bytes at any time
        int64_t overlap_ns;               // collective time that ran while the compute thread was NOT waiting for it (comm_ns - wait_ns, never negative)
    };
    GGML_API bool ggml_opt_zero_prefetch_stats(ggml_opt_context_t opt_ctx, struct ggml_opt_zero_pf_stats * stats);

    // Sharded parameter checkpoints (no full copy of a parameter is ever held): the owned element range of `w` and its bytes, and the way back in.
    //   shard_range: [lo, hi) in elements of `w` this rank owns (the shard exists once the first graph that reads `w` was built); false before that.
    //   shard_get:   the owned bytes ((hi - lo) elements of w's type) into `dst`, which must hold ggml_opt_zero_param_shard_bytes.
    //   shard_stage: hand in the owned bytes for the parameter called `name` (BEFORE the graph is built: the shard starts from them instead of from the model's data; AFTER: replaces
    //                the shard). The range must be the one this rank owns; a mismatch fails the context (finished, GGML_STATUS_FAILED) and returns false when it can be seen at once.
    GGML_API bool    ggml_opt_zero_param_shard_range(ggml_opt_context_t opt_ctx, const struct ggml_tensor * w, int64_t * lo, int64_t * hi);
    GGML_API bool    ggml_opt_zero_param_shard_get(ggml_opt_context_t opt_ctx, const struct ggml_tensor * w, void * dst);
    GGML_API bool    ggml_opt_zero_param_shard_stage(ggml_opt_context_t opt_ctx, const char * name, enum ggml_type type, int64_t numel, int64_t lo, int64_t hi, const void * data);
    // resident bytes of the parameters' shards on this rank, and the largest transient gather the schedule needs is in ggml_opt_zero_stats
    // TEST HOOK: 0 none; 1 the cuts ignore the quantization block; 2 the cuts ignore the Adafactor matrix (cut anywhere); 3 the stochastic-rounding
    // element index of a shard restarts at 0 instead of the element offset. A correct implementation must be caught by the equivalence tests under each.
    GGML_API void ggml_opt_zero_test_mutate(int what);   // 8: llama_opt_set_zero accepts a device load that was not shard-at-load (the memory assertion must then fail); 5: the base-weight handle leaves the first trainable weight slot unconverted (the build must refuse the graph)
    GGML_API int  ggml_opt_zero_test_mutation(void);

    // get underlying tensors that store data
    // if not using static graphs these pointers become invalid with the next call to ggml_opt_alloc
    GGML_API struct ggml_tensor * ggml_opt_inputs(  ggml_opt_context_t opt_ctx); // forward graph input tensor
    GGML_API struct ggml_tensor * ggml_opt_outputs( ggml_opt_context_t opt_ctx); // forward graph output tensor
    GGML_API struct ggml_tensor * ggml_opt_labels(  ggml_opt_context_t opt_ctx); // labels to compare outputs against
    GGML_API struct ggml_tensor * ggml_opt_loss(    ggml_opt_context_t opt_ctx); // scalar tensor that contains the loss
    GGML_API struct ggml_tensor * ggml_opt_pred(    ggml_opt_context_t opt_ctx); // predictions made by outputs
    GGML_API struct ggml_tensor * ggml_opt_ncorrect(ggml_opt_context_t opt_ctx); // number of matching predictions between outputs and labels

    // get the gradient accumulator for a node from the forward graph
    GGML_API struct ggml_tensor * ggml_opt_grad_acc(ggml_opt_context_t opt_ctx, struct ggml_tensor * node);

    GGML_API enum ggml_opt_optimizer_type ggml_opt_context_optimizer_type(ggml_opt_context_t); //TODO consistent naming scheme

    // Step ONE trainable parameter with a different rule than the context's optimizer (before the first ggml_opt_alloc; refused with ZeRO).
    // LittleBit QAT: ggml_opt_set_param_optimizer(ctx, latent_matrix, GGML_OPT_OPTIMIZER_TYPE_MEQMUON), the scale vectors keep AdamW.
    // The hyper-parameters of each rule come from the same get_opt_pars callback (its meqmuon / normuon / adamw members).
    GGML_API void ggml_opt_set_param_optimizer(ggml_opt_context_t, const struct ggml_tensor * param, enum ggml_opt_optimizer_type);
    GGML_API enum ggml_opt_optimizer_type ggml_opt_param_optimizer_type(ggml_opt_context_t, const struct ggml_tensor * param);

    // Next-gen optimizer stack toggles (call before the first ggml_opt_alloc for cautious_wd so F32 AdamW routes through OPT_STEP_EX).
    GGML_API void ggml_opt_set_cautious_wd(ggml_opt_context_t opt_ctx, bool cautious_wd);
    GGML_API void ggml_opt_set_polar_express(ggml_opt_context_t opt_ctx, bool polar_express);
    // Schedule-Free AdamW mode switch: eval_mode=true converts live params from interpolated y to averaged x; eval_mode=false restores y.
    GGML_API void ggml_opt_schedule_free_set_eval(ggml_opt_context_t opt_ctx, bool eval_mode);

    // WSD-S (Warmup-Stable-Decay with checkpointable decay phase) learning-rate schedule helper.
    enum ggml_opt_wsds_decay_type {
        GGML_OPT_WSDS_DECAY_1_MINUS_SQRT = 0, // 1 - sqrt(p) (default in WSD / MiniCPM)
        GGML_OPT_WSDS_DECAY_COSINE       = 1, // 0.5 * (1 + cos(pi * p))
        GGML_OPT_WSDS_DECAY_LINEAR       = 2, // 1 - p
    };

    struct ggml_opt_wsds_params {
        float   base_lr;      // peak learning rate during stable phase
        float   min_lr;       // final learning rate at end of decay phase
        int64_t warmup_steps; // linear warmup steps (0 = no warmup)
        int64_t stable_steps; // steps in the stable phase before decay begins
        int64_t decay_steps;  // steps in the decay phase (0 = remain at base_lr)
        int64_t decay_start;  // optional explicit >= 0 step to start a branched decay from a stable checkpoint; < 0 uses warmup_steps + stable_steps
        enum ggml_opt_wsds_decay_type decay_type;
    };

    GGML_API float ggml_opt_lr_wsds(int64_t step, const struct ggml_opt_wsds_params * params);

    GGML_API const char * ggml_opt_optimizer_name(enum ggml_opt_optimizer_type);
    // name -> type (case sensitive: adamw sgd lion adafactor adamw8bit sgdm), GGML_OPT_OPTIMIZER_TYPE_COUNT when unknown
    GGML_API enum ggml_opt_optimizer_type ggml_opt_optimizer_from_name(const char * name);

    // OPTIMIZER STATE (per parameter, flat, so a sharding scheme can split it): bytes held by the state tensors (+ master copies), and
    // a walk over them for checkpoints: index 0..n-1 -> the owning parameter, a key ("m", "v", "row", "col", "scratch", "m_q", "m_s",
    // "v_q", "v_s", "buf", "master", "grad_acc") and the tensor. The optimizer step counter is ggml_opt_get_iter / ggml_opt_set_iter.
    GGML_API size_t  ggml_opt_state_bytes(ggml_opt_context_t opt_ctx);        // moments / factors / master copies (not the gradient accumulators)
    GGML_API size_t  ggml_opt_state_bytes_param(ggml_opt_context_t opt_ctx, const struct ggml_tensor * param);
    GGML_API int     ggml_opt_state_count(ggml_opt_context_t opt_ctx);          // state tensors, master copies included, accumulators excluded
    GGML_API bool    ggml_opt_state_get(ggml_opt_context_t opt_ctx, int index, const struct ggml_tensor ** param, const char ** key, struct ggml_tensor ** tensor);
    GGML_API int64_t ggml_opt_get_iter(ggml_opt_context_t opt_ctx);
    GGML_API void    ggml_opt_set_iter(ggml_opt_context_t opt_ctx, int64_t iter);
    // after the parameters were changed from outside (checkpoint load, adapter import): re-seed the F32 master copies from them at the next step
    GGML_API void    ggml_opt_master_resync(ggml_opt_context_t opt_ctx);
    // after the master copies were loaded from a checkpoint (ggml_opt_state_get tensors written): keep them, do not re-seed from the rounded parameters
    GGML_API void    ggml_opt_master_loaded(ggml_opt_context_t opt_ctx);
    // the F32 master copy of a parameter (NULL without one); its value, not the rounded parameter, is the exact trained weight
    GGML_API struct ggml_tensor * ggml_opt_param_master(ggml_opt_context_t opt_ctx, const struct ggml_tensor * param);

    // ====== Optimization Result ======

    GGML_API ggml_opt_result_t ggml_opt_result_init(void);
    GGML_API void ggml_opt_result_free(ggml_opt_result_t result);
    GGML_API void ggml_opt_result_reset(ggml_opt_result_t result);

    // get data from result, uncertainties are optional and can be ignored by passing NULL
    GGML_API void ggml_opt_result_ndata(   ggml_opt_result_t result, int64_t * ndata);                  // writes 1 value, number of datapoints
    GGML_API void ggml_opt_result_loss(    ggml_opt_result_t result, double  * loss,     double * unc); // writes 1 value
    GGML_API void ggml_opt_result_loss_valid(ggml_opt_result_t result, double * loss, double * unc); // like loss() but excludes zero-loss batches
    GGML_API float ggml_opt_result_loss_last(ggml_opt_result_t result);                                // most recent batch's loss (not cumulative avg)
    GGML_API void ggml_opt_result_pred(    ggml_opt_result_t result, int32_t * pred);                   // writes ndata values
    GGML_API void ggml_opt_result_accuracy(ggml_opt_result_t result, double  * accuracy, double * unc); // writes 1 value

    // ====== Computation ======

    // if not using static graphs, this function must be called prior to ggml_opt_alloc
    GGML_API void ggml_opt_prepare_alloc(
        ggml_opt_context_t    opt_ctx,
        struct ggml_context * ctx_compute,
        struct ggml_cgraph  * gf,
        struct ggml_tensor  * inputs,
        struct ggml_tensor  * outputs);

    // allocate the next graph for evaluation, either forward or forward + backward
    // must be called exactly once prior to calling ggml_opt_eval
    GGML_API void ggml_opt_alloc(ggml_opt_context_t opt_ctx, bool backward);

    // do forward pass, increment result if not NULL, do backward pass if allocated
    GGML_API void ggml_opt_eval(ggml_opt_context_t opt_ctx, ggml_opt_result_t result);

    // Status of the most recent graph compute, sticky once it has failed.
    //
    // ggml_opt_eval RETURNS VOID and cannot report a backend failure, so ASK
    // AFTER EVERY EVAL if you care. On a failure the eval appends nothing to
    // `result` and advances no counter, which is the only way a caller can
    // tell: previously it appended the stale loss from the last successful
    // eval, so a failed step looked exactly like a repeated good one.
    //
    // Once this is not GGML_STATUS_SUCCESS the context is FINISHED. The failure
    // can land between optimizer nodes, so the parameter tensors may hold a
    // partial update that nothing here can distinguish from a complete one.
    // Do not continue training, and do not save the parameters as though they
    // were a checkpoint.
    GGML_API enum ggml_status ggml_opt_last_compute_status(ggml_opt_context_t opt_ctx);

    // ############################################################################
    // ## The high-level functions start here. They do not depend on any private ##
    // ## functions or structs and can be copied to and adapted for user code.   ##
    // ############################################################################

    // ====== Intended Usage ======
    //
    // 1. Select the appropriate loss for your problem.
    // 2. Create a dataset and set the data for the "data" tensor. Also set the "labels" tensor if your loss needs them.
    //    Setting the shard size to 1 will be fine, it's the granularity with which data is shuffled/loaded (bigger values are faster).
    // 3. Create a GGML graph for your model with no_alloc == true. Use two separate contexts for the tensors.
    //    The first context should contain the model parameters and inputs and be allocated statically in user code.
    //    The second context should contain all other tensors and will be (re)allocated automatically.
    //    Due to this automated allocation the data of the second context is not defined when accessed in user code.
    //    Note that the second dimension of the inputs/outputs are interpreted as the number of datapoints in those tensors.
    // 4. Call ggml_opt_fit. If you need more control you can use ggml_opt_epoch instead.

    // signature for a callback while evaluating opt_ctx on dataset, called after an evaluation
    typedef void (*ggml_opt_epoch_callback)(
            bool               train,       // true after training evaluation, false after validation evaluation
            ggml_opt_context_t opt_ctx,
            ggml_opt_dataset_t dataset,
            ggml_opt_result_t  result,      // result associated with the dataset subsection
            int64_t            ibatch,      // number of batches that have been evaluated so far
            int64_t            ibatch_max,  // total number of batches in this dataset subsection
            int64_t            t_start_us); // time at which the evaluation on the dataset subsection was started

    // Do training on front of dataset, do evaluation only on back of dataset.
    // Stop on the first allocation/compute failure and return its status.
    // Callbacks are invoked only for successful batches.
    GGML_API enum ggml_status ggml_opt_epoch(
            ggml_opt_context_t      opt_ctx,
            ggml_opt_dataset_t      dataset,
            ggml_opt_result_t       result_train,   // result to increment during training, ignored if NULL
            ggml_opt_result_t       result_eval,    // result to increment during evaluation, ignored if NULL
            int64_t                 idata_split,    // data index at which to split training and evaluation
            ggml_opt_epoch_callback callback_train,
            ggml_opt_epoch_callback callback_eval);

    // callback that prints a progress bar on stderr
    GGML_API void ggml_opt_epoch_callback_progress_bar(
            bool               train,
            ggml_opt_context_t opt_ctx,
            ggml_opt_dataset_t dataset,
            ggml_opt_result_t  result,
            int64_t            ibatch,
            int64_t            ibatch_max,
            int64_t            t_start_us);

    // Fit model defined by inputs and outputs to dataset.
    // Return the first epoch failure (after freeing internal state), or GGML_STATUS_SUCCESS.
    GGML_API enum ggml_status ggml_opt_fit(
            ggml_backend_sched_t            backend_sched,  // backend scheduler for constructing the compute graphs
            struct ggml_context           * ctx_compute,    // context with temporarily allocated tensors to calculate the outputs
            struct ggml_tensor            * inputs,         // input tensor with shape [ne_datapoint, ndata_batch]
            struct ggml_tensor            * outputs,        // output tensor, must have shape [ne_label, ndata_batch] if labels are used
            ggml_opt_dataset_t              dataset,        // dataset with data and optionally also labels
            enum ggml_opt_loss_type         loss_type,      // loss to minimize
            enum ggml_opt_optimizer_type    optimizer,      // sgd or adamw
            ggml_opt_get_optimizer_params   get_opt_pars,   // callback to get optimizer params, userdata is pointer to epoch (of type int64_t)
            int64_t                         nepoch,         // how many times the dataset should be iterated over
            int64_t                         nbatch_logical, // datapoints optimizer step, must be a multiple of ndata_batch in inputs/outputs
            float                           val_split,      // fraction of the dataset to use for validation, must be in [0.0f, 1.0f)
            bool                            silent);        // whether or not info prints to stderr should be suppressed


#ifdef  __cplusplus
}
#endif
