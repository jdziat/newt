#include "ggml-opt.h"
#include "ggml-opt-step.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cinttypes>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <tuple>
#include <thread>
#include <condition_variable>
#include <chrono>
#include <algorithm>
#include <string>
#include <random>
#include <sstream>
#include <cstring>
#include <vector>

struct ggml_opt_dataset {
    struct ggml_context   * ctx    = nullptr;
    ggml_backend_buffer_t   buf    = nullptr;
    struct ggml_tensor    * data   = nullptr;
    struct ggml_tensor    * labels = nullptr;

    int64_t ndata       = -1;
    int64_t ndata_shard = -1;
    size_t  nbs_data    = -1;
    size_t  nbs_labels  = -1;

    std::vector<int64_t> permutation;
};

struct zero3_pf;   // the prefetching collective executor of stage 3 (below)

struct ggml_opt_context {
    ggml_backend_sched_t       backend_sched        = nullptr;
    ggml_cgraph              * allocated_graph      = nullptr;
    ggml_cgraph              * allocated_graph_copy = nullptr;
    // STATIC STATE, ONE CONTEXT / BUFFER PER SCHEDULER BACKEND (index = backend id in backend_sched).
    // A parameter's gradient accumulator and AdamW m / v live on the backend that holds the parameter. The optimizer step of a
    // parameter is a view of it, so the scheduler always runs it on the parameter's backend; state on any other backend is copied
    // in as a split input, the step updates the COPY and the original never moves (AdamW silently loses its momentum: every step
    // is a first step). Backend 0 also holds the loss gradient and, with static graphs, labels / loss / pred / ncorrect.
    std::vector<struct ggml_context *> ctx_static;
    std::vector<ggml_backend_buffer_t> buf_static;
    bool                       static_allocated     = false;
    struct ggml_context      * ctx_cpu              = nullptr;
    struct ggml_context      * ctx_compute          = nullptr;
    struct ggml_context      * ctx_copy             = nullptr;
    ggml_backend_buffer_t      buf_cpu              = nullptr;
    std::mt19937               rng;
    enum ggml_opt_loss_type    loss_type;
    enum ggml_opt_build_type   build_type;
    enum ggml_opt_build_type   build_type_alloc;

    struct ggml_tensor * inputs  = nullptr;
    struct ggml_tensor * outputs = nullptr;
    struct ggml_tensor * labels  = nullptr;

    struct ggml_tensor * loss     = nullptr;
    struct ggml_tensor * pred     = nullptr;
    struct ggml_tensor * ncorrect = nullptr;

    struct ggml_cgraph * gf      = nullptr;
    struct ggml_cgraph * gb_grad = nullptr;
    struct ggml_cgraph * gb_opt  = nullptr;
    bool static_graphs           = false;
    bool eval_ready              = false;
    // STICKY. Set by ggml_opt_eval when ggml_backend_sched_graph_compute does
    // not succeed, and never cleared: once a compute has failed, the parameter
    // tensors may hold a PARTIAL update (the failure can land between optimizer
    // nodes) and nothing in this file can tell a partial update from a complete
    // one. A caller that keeps going is training on state it cannot describe,
    // so the honest contract is that the context is finished.
    ggml_status last_compute_status = GGML_STATUS_SUCCESS;
    std::vector<struct ggml_tensor *> grad_accs;

    // OPTIMIZER STATE IS KEYED BY THE PARAMETER TENSOR, NOT BY NODE INDEX.
    // One optimizer context can hold several pre-built forward graphs over the
    // same parameters (see ggml_opt_graph_set below).  Those graphs may order
    // their nodes differently, so an index into gf->nodes does not identify a
    // parameter across graphs -- the tensor pointer does.  Keying by tensor is
    // what makes every graph share ONE set of AdamW moment estimates instead of
    // silently getting a private set each.
    std::map<struct ggml_tensor *, struct ggml_tensor *> grad_acc_map; // param -> gradient accumulator
    std::map<struct ggml_tensor *, struct ggml_tensor *> grad_m_map;   // param -> AdamW first moment
    std::map<struct ggml_tensor *, struct ggml_tensor *> grad_v_map;   // param -> AdamW second moment
    struct ggml_tensor * loss_grad_acc = nullptr;                      // shared by every graph's loss node

    // GGML_OP_OPT_STEP_EX state of a parameter (Lion / Adafactor / 8-bit AdamW / SGD momentum, and AdamW or SGD on a BF16 / F16 parameter)
    struct ex_state {
        struct ggml_tensor * st[4]  = { nullptr, nullptr, nullptr, nullptr };
        struct ggml_tensor * master = nullptr;
    };
    std::map<struct ggml_tensor *, ex_state> ex_map;
    struct ggml_tensor *    opt_step_pars_ex = nullptr;  // F32[GGML_OPT_STEP_N_PARS], GGML_OPT_STEP_PAR_*
    // PER-PARAMETER OPTIMIZER (ggml_opt_set_param_optimizer): a parameter listed here is stepped by that rule instead of `optimizer`
    // (LittleBit QAT: MeqMuon / NorMuon on the latent matrices, AdamW on the scale vectors). Each override type has its own F32[GGML_OPT_STEP_N_PARS]
    // hyper-parameter vector, because the learning rate of the two groups differs.
    std::map<const struct ggml_tensor *, enum ggml_opt_optimizer_type> param_optimizer;
    std::map<int, struct ggml_tensor *> pars_ex_extra;   // override type -> F32[GGML_OPT_STEP_N_PARS]
    enum ggml_opt_master_weights master_weights = GGML_OPT_MASTER_NONE;
    uint32_t sr_seed       = 0;
    int      q8_block      = 256;
    int      resqadam_rank = 32;
    bool     round_nearest       = false;
    bool     cautious            = false;
    bool     cautious_wd         = false;
    bool     polar_express       = false;
    bool     sf_eval_mode        = false;
    float    sf_last_beta        = 0.0f;
    bool     offload_checkpoints = false;
    bool     master_dirty        = true;                              // the F32 master copies must be re-seeded from the parameters

    int64_t iter               = 1;
    // CHECKPOINT RESTORE (ggml_opt_state_*): state imported before the static buffers exist (or before the first step) waits here and is written into the live
    // tensors by the next ggml_opt_eval, after every graph reset that zeroes the moments
    std::map<std::string, std::vector<uint8_t>> pending_state;
    bool    pending_iter       = false;
    bool    state_allow_missing = false;
    int64_t pending_iter_val   = 1;
    std::string state_error;
    int32_t opt_period         = 1;
    int32_t opt_i              = 0;
    bool    loss_per_datapoint = false;

    ggml_opt_get_optimizer_params get_opt_pars    = nullptr;
    void *                        get_opt_pars_ud = nullptr;
    struct ggml_tensor *          opt_step_params = nullptr; // Stores output of get_opt_pars.

    enum ggml_opt_optimizer_type optimizer = GGML_OPT_OPTIMIZER_TYPE_ADAMW;

    bool alloc_failed = false; // set when ggml_backend_sched_alloc_graph fails (e.g. GPU OOM)
    bool reuse_graphs = false; // when true, graph pointers are preserved after eval (for cross-chunk caching)
    bool forward_only = false; // when true, eval pins identity optimizer params + skips iter/opt_i (validation pass)
    bool force_non_chunked_ce = false; // force non-chunked CE even for large vocab (GPU training)

    float max_grad_norm = 0.0f;                          // gradient clipping threshold (0 = disabled)
    struct ggml_tensor * (*grad_sync)(struct ggml_context *, struct ggml_tensor *, struct ggml_tensor *, bool *, void *) = nullptr;
    struct ggml_tensor * (*norm_sync)(struct ggml_context *, struct ggml_tensor *, void *) = nullptr;
    void * sync_ud = nullptr;
    struct ggml_tensor * grad_clip_max_norm = nullptr;    // scalar tensor holding max_grad_norm value
    struct ggml_tensor * grad_clip_global_norm = nullptr; // computed ||grad||_2 (readable after eval for diagnostics)

    struct ggml_tensor ** bf16_cache = nullptr;           // pre-cast BF16 copies of frozen weights (avoids per-step dequant)

    // ==== MULTIPLE PRE-BUILT GRAPHS IN ONE OPTIMIZER CONTEXT ====
    // Every field below is the part of the context that belongs to ONE forward
    // graph.  With reuse_graphs the caller may hand ggml_opt_prepare_alloc a
    // different pre-built gf (e.g. one per aspect-ratio bucket of a diffusion
    // trainer); the context then parks the outgoing graph's fields here and
    // restores the incoming graph's, so that ggml_opt_build runs exactly once
    // per graph while ctx_static/buf_static, ctx_cpu/opt_step_params, the AdamW
    // momenta, `iter` and `opt_i` stay SHARED.  Shared state is the point: N
    // optimizer contexts would give each graph its own moment estimates for the
    // same weights, which is a different (and wrong) training algorithm.
    struct ggml_opt_graph_set {
        struct ggml_context * ctx_compute = nullptr;
        struct ggml_cgraph  * gf          = nullptr;
        struct ggml_cgraph  * gb_grad     = nullptr;
        struct ggml_cgraph  * gb_opt      = nullptr;
        struct ggml_tensor  * inputs      = nullptr;
        struct ggml_tensor  * outputs     = nullptr;
        struct ggml_tensor  * labels      = nullptr;
        struct ggml_tensor  * loss        = nullptr;
        struct ggml_tensor  * pred        = nullptr;
        struct ggml_tensor  * ncorrect    = nullptr;
        struct ggml_tensor  * grad_clip_global_norm = nullptr;
        std::vector<struct ggml_tensor *> grad_accs;
        std::vector<struct ggml_tensor *> zero_grad_nodes;
        bool loss_per_datapoint = false;
    };
    std::vector<ggml_opt_graph_set> graph_sets;
    int cur_graph_set = -1;

    // ==== DATA PARALLELISM (ggml_opt_set_data_parallel) ====
    // With dp_reduce set the backward graph and the optimizer step are two computes: the gradient graph (gb_opt is gb_grad, no
    // step nodes) accumulates into grad_accs; on a step ubatch dp_reduce replaces the accumulators with the mean over the ranks;
    // then gb_step (norm, clipping, one optimizer node per parameter, reading the accumulators) runs on its own scheduler, so the
    // main graph keeps its allocation. gb_step only reads static tensors and is built once for all graph sets.
    ggml_opt_dp_fn       dp_reduce    = nullptr;
    ggml_opt_dp_fn       dp_post_step = nullptr;
    void               * dp_ud        = nullptr;
    ggml_backend_sched_t sched_step   = nullptr;
    struct ggml_context * ctx_step    = nullptr;
    struct ggml_cgraph  * gb_step     = nullptr;
    struct ggml_tensor  * step_global_norm = nullptr;
    bool                  dp_norm_given = false;       // ggml_opt_set_dp_global_norm: the squared norm comes from the caller
    struct ggml_tensor  * dp_norm_sq_in = nullptr;
    std::vector<struct ggml_tensor *> dp_grads;    // gradient accumulators, in parameter order (identical on every rank)
    std::vector<struct ggml_tensor *> dp_params;   // the parameters, same order

    // ==== ZeRO SHARDING (ggml_opt_set_zero) ====
    // Stages 1 and 2 are built on the data-parallel step seam: a separate step graph, here over the OWNED range of the flat parameter space only.
    struct zero_segment {
        int                  param;     // index into zero_params
        int64_t              lo, hi;    // element range inside the parameter
        int64_t              g0;        // global flat offset of lo
        int64_t              ne[4];     // shape of the segment: [cnt] (element-wise), [C, R, slices] (Adafactor)
        struct ggml_tensor * g = nullptr;                       // F32 owned-range gradient, on the parameter's backend
        struct ggml_tensor * view = nullptr;                    // the step target: a view of the parameter range
        struct ggml_tensor * m = nullptr, * v = nullptr;        // legacy AdamW state
        ex_state             ex;                                // GGML_OP_OPT_STEP_EX state and master copy of the range
    };
    // an owned slice of one state tensor (checkpoints): [off, off+count) of the canonical full state tensor `key` of `param`
    struct zero_slice {
        std::string          param, key;
        enum ggml_type       type;
        int64_t              full_numel, off, count;
        struct ggml_tensor * t;
    };
    struct zero_staged {
        std::string          param, key;
        enum ggml_type       type;
        int64_t              full_numel, off, count;
        std::vector<uint8_t> data;
    };
    // stage 3: one record per parameter the graph reads through ggml_opt_zero_param. Heap allocated: the graph's custom ops keep the pointer.
    struct zero3_param {
        ggml_opt_context *   oc = nullptr;
        std::string          name;
        enum ggml_type       type = GGML_TYPE_F32;
        int64_t              ne[4] = { 1, 1, 1, 1 };            // the full tensor
        int64_t              sne[4] = { 1, 1, 1, 1 };           // the shard tensor
        int64_t              numel = 0, lo = 0, hi = 0;         // owned element range inside the parameter
        std::vector<int64_t> bounds;                            // world+1, parameter-local
        struct ggml_context * ctx = nullptr;
        ggml_backend_buffer_t buf = nullptr;
        struct ggml_tensor * shard = nullptr;                   // the trained leaf (a placeholder element when this rank owns nothing)
        std::vector<uint8_t> stale;                             // test hook 4
    };
    bool                 zero_on = false;                // stage 1 / 2 (stage 3 uses the ordinary optimizer graph over the shards)
    bool                 zero3_on = false;
    bool                 zero3_failed = false;
    ggml_opt_zero_comm   zero{};
    std::vector<int64_t> zero_bounds, zero_off;       // world+1 ownership bounds; per-parameter flat offsets (n+1)
    std::vector<zero_segment> zero_seg;
    std::vector<float>   zero_gacc;                   // stage 2: the owned gradient range, accumulated on the host (flat order of the segments)
    std::vector<struct ggml_tensor *> zero_grad_nodes; // stage 2, per graph: the gradient node of every parameter (null = unused)
    std::vector<struct ggml_tensor *> zero_params;    // the parameters of the first graph
    std::vector<struct ggml_tensor *> zero_gen_accs;  // stage 1: full accumulators in parameter order
    float                zero_grad_norm = NAN;
    std::vector<zero_slice>  zero_slices;
    bool                     zero_slices_ready = false;
    std::vector<zero_staged> zero_stage_list;         // checkpoint slices handed in, waiting for the commit / for the state to exist
    bool                     zero_commit_pending = false;
    int64_t                  zero_commit_iter = 1;
    std::vector<std::unique_ptr<zero3_param>> zero3;
    ggml_opt_zero_place_fn zero3_place = nullptr;        // stage 3: the backend a parameter's shard is allocated on (null = the backend of the parameter's own buffer)
    void *               zero3_place_ud = nullptr;
    ggml_opt_zero_loaded_fn zero3_loaded = nullptr;      // stage 3: told after the owned slice of a parameter was copied from the model's own (host mapped) tensor into the shard
    zero3_pf *           pf = nullptr;                // stage 3 prefetch: null = every collective runs in the compute thread, in place
    int                  pf_depth = 0;                // gathers staged ahead of the compute (0 = off)
    size_t               pf_cap_bytes = 0;            // bytes of staged, not yet consumed gather results (0 = no limit beyond pf_depth)
    struct ggml_opt_zero_pf_stats pf_stats = {};
    struct zero3_staged_param { enum ggml_type type; int64_t numel, lo, hi; std::vector<uint8_t> data; };
    std::map<std::string, zero3_staged_param> zero3_staged;   // sharded checkpoint: owned shard bytes waiting for the parameter's first graph
    std::map<const struct ggml_tensor *, zero3_param *> zero3_by_w, zero3_by_shard;
};

struct ggml_opt_result {
    int64_t              ndata    = 0;
    std::vector<float>   loss;
    std::vector<int32_t> pred;
    int64_t              ncorrect = 0;

    int64_t opt_period         = -1;
    bool    loss_per_datapoint = false;
};

// ====== Dataset ======

ggml_opt_dataset_t ggml_opt_dataset_init(
        enum ggml_type type_data,
        enum ggml_type type_label,
        int64_t        ne_datapoint,
        int64_t        ne_label,
        int64_t        ndata,
        int64_t        ndata_shard) {
    GGML_ASSERT(ne_datapoint >  0);
    GGML_ASSERT(ne_label     >= 0);
    GGML_ASSERT(ndata        >  0);
    GGML_ASSERT(ndata_shard  >  0);

    ggml_opt_dataset_t result = new ggml_opt_dataset;
    result->ndata       = ndata;
    result->ndata_shard = ndata_shard;

    {
        struct ggml_init_params params = {
            /*.mem_size   =*/ 2*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        result->ctx = ggml_init(params);
    }

    result->data = ggml_new_tensor_2d(result->ctx, type_data, ne_datapoint, ndata);
    result->nbs_data = ggml_nbytes(result->data) * ndata_shard/ndata;

    if (ne_label > 0) {
        result->labels = ggml_new_tensor_2d(result->ctx, type_label, ne_label, ndata);
        result->nbs_labels = ggml_nbytes(result->labels) * ndata_shard/ndata;
    } else {
        result->labels = nullptr;
        result->nbs_labels = 0;
    }

    result->buf = ggml_backend_alloc_ctx_tensors_from_buft(result->ctx, ggml_backend_cpu_buffer_type());

    const int64_t nshards = ndata/ndata_shard;
    result->permutation.resize(nshards);
    for (int64_t i = 0; i < nshards; ++i) {
        result->permutation[i] = i;
    }
    return result;
}

void ggml_opt_dataset_free(ggml_opt_dataset_t dataset) {
    ggml_backend_buffer_free(dataset->buf);
    ggml_free(dataset->ctx);
    delete dataset;
}

int64_t ggml_opt_dataset_ndata(ggml_opt_dataset_t dataset) {
    return dataset->ndata;
}

struct ggml_tensor * ggml_opt_dataset_data(ggml_opt_dataset_t dataset) {
    return dataset->data;
}

struct ggml_tensor * ggml_opt_dataset_labels(ggml_opt_dataset_t dataset) {
    return dataset->labels;
}

void ggml_opt_dataset_shuffle(ggml_opt_context_t opt_ctx, ggml_opt_dataset_t dataset, int64_t idata) {
    GGML_ASSERT(idata <= dataset->ndata);

    if (idata < 0) {
        std::shuffle(dataset->permutation.begin(), dataset->permutation.end(), opt_ctx->rng);
        return;
    }

    GGML_ASSERT(idata % dataset->ndata_shard == 0);
    const int64_t ishard_max = idata / dataset->ndata_shard;
    std::shuffle(dataset->permutation.begin(), dataset->permutation.begin() + ishard_max, opt_ctx->rng);
}

void ggml_opt_dataset_get_batch(ggml_opt_dataset_t dataset, struct ggml_tensor * data_batch, struct ggml_tensor * labels_batch, int64_t ibatch) {
    GGML_ASSERT(   data_batch && ggml_is_contiguous(data_batch));
    GGML_ASSERT(!labels_batch || ggml_is_contiguous(labels_batch));
    GGML_ASSERT((labels_batch == nullptr) == (dataset->labels == nullptr));
    GGML_ASSERT(                   data_batch->type == dataset->data->type);
    GGML_ASSERT(!labels_batch || labels_batch->type == dataset->labels->type);

    const size_t nb_data_batch = ggml_nbytes(data_batch);
    GGML_ASSERT(nb_data_batch % dataset->nbs_data == 0);
    const int64_t shards_per_batch = nb_data_batch / dataset->nbs_data;

    if (labels_batch) {
        const size_t nb_labels_batch = ggml_nbytes(labels_batch);
        GGML_ASSERT(nb_labels_batch == shards_per_batch*dataset->nbs_labels);
    }

    GGML_ASSERT((ibatch + 1)*shards_per_batch <= int64_t(dataset->permutation.size()));

    for (int64_t ishard_batch = 0; ishard_batch < shards_per_batch; ++ishard_batch) {
        const int64_t ishard = dataset->permutation[ibatch*shards_per_batch + ishard_batch];

        const char * ptr_data = (const char *) dataset->data->data + ishard*dataset->nbs_data;
        ggml_backend_tensor_set(data_batch, ptr_data, ishard_batch*dataset->nbs_data, dataset->nbs_data);

        if (!labels_batch) {
            continue;
        }

        const char * ptr_labels = (const char *) dataset->labels->data + ishard*dataset->nbs_labels;
        ggml_backend_tensor_set(labels_batch, ptr_labels, ishard_batch*dataset->nbs_labels, dataset->nbs_labels);
    }
}

void ggml_opt_dataset_get_batch_host(ggml_opt_dataset_t dataset, void * data_batch, size_t nb_data_batch, void * labels_batch, int64_t ibatch) {
    GGML_ASSERT((labels_batch == nullptr) == (dataset->labels == nullptr));
    GGML_ASSERT(nb_data_batch % dataset->nbs_data == 0);

    const int64_t shards_per_batch = nb_data_batch / dataset->nbs_data;

    GGML_ASSERT((ibatch + 1)*shards_per_batch <= int64_t(dataset->permutation.size()));

    for (int64_t ishard_batch = 0; ishard_batch < shards_per_batch; ++ishard_batch) {
        const int64_t ishard = dataset->permutation[ibatch*shards_per_batch + ishard_batch];

        const char * ptr_data       = (const char *) dataset->data->data + ishard      *dataset->nbs_data;
        char       * ptr_data_batch = (char       *) data_batch          + ishard_batch*dataset->nbs_data;
        memcpy(ptr_data_batch, ptr_data, dataset->nbs_data);

        if (!labels_batch) {
            continue;
        }

        const char * ptr_labels       = (const char *) dataset->labels->data + ishard      *dataset->nbs_labels;
        char       * ptr_labels_batch = (char       *) labels_batch          + ishard_batch*dataset->nbs_labels;
        memcpy(ptr_labels_batch, ptr_labels, dataset->nbs_labels);
    }
}

// ====== Model / Context ======

struct ggml_opt_optimizer_params ggml_opt_get_default_optimizer_params(void * userdata) {
    GGML_UNUSED(userdata);

    ggml_opt_optimizer_params result;

    result.adamw.alpha = 0.001f;
    result.adamw.beta1 = 0.9f;
    result.adamw.beta2 = 0.999f;
    result.adamw.eps   = 1e-8f;
    result.adamw.wd    = 0.0f;

    result.sgd.alpha   = 1e-3f;
    result.sgd.wd      = 0.0f;

    result.lion.alpha = 1e-4f; result.lion.beta1 = 0.9f; result.lion.beta2 = 0.99f; result.lion.wd = 0.0f;
    result.adafactor.alpha = 1e-3f; result.adafactor.wd = 0.0f; result.adafactor.clip_d = 1.0f; result.adafactor.decay = 0.0f;
    result.adamw8bit.alpha = 0.001f; result.adamw8bit.beta1 = 0.9f; result.adamw8bit.beta2 = 0.999f; result.adamw8bit.eps = 1e-8f; result.adamw8bit.wd = 0.0f;
    result.sgdm.alpha = 1e-3f; result.sgdm.momentum = 0.9f; result.sgdm.wd = 0.0f;
    result.meqmuon.alpha = 7e-5f; result.meqmuon.mu = 0.95f; result.meqmuon.rho = 0.2f; result.meqmuon.wd = 0.0f;
    result.normuon.alpha = 7e-5f; result.normuon.beta1 = 0.95f; result.normuon.beta2 = 0.95f; result.normuon.eps = 1e-8f; result.normuon.rho = 0.2f; result.normuon.wd = 0.0f;
    result.resqadam.alpha = 1e-4f; result.resqadam.beta1 = 0.9f; result.resqadam.beta2 = 0.999f; result.resqadam.eps = 1e-8f; result.resqadam.wd = 0.0f; result.resqadam.interval = 400;
    result.adamw4bit.alpha = 0.001f; result.adamw4bit.beta1 = 0.9f; result.adamw4bit.beta2 = 0.999f; result.adamw4bit.eps = 1e-8f; result.adamw4bit.wd = 0.0f;
    result.lion8bit.alpha = 1e-4f; result.lion8bit.beta1 = 0.9f; result.lion8bit.beta2 = 0.99f; result.lion8bit.wd = 0.0f;
    result.lion4bit.alpha = 1e-4f; result.lion4bit.beta1 = 0.9f; result.lion4bit.beta2 = 0.99f; result.lion4bit.wd = 0.0f;
    result.adopt.alpha = 0.001f; result.adopt.beta1 = 0.9f; result.adopt.beta2 = 0.9999f; result.adopt.eps = 1e-6f; result.adopt.wd = 0.0f;
    result.apollo.alpha = 0.001f; result.apollo.beta1 = 0.9f; result.apollo.beta2 = 0.999f; result.apollo.eps = 1e-8f; result.apollo.wd = 0.0f; result.apollo.interval = 200;
    result.dion.alpha = 1e-3f; result.dion.mu = 0.95f; result.dion.rho = 0.2f; result.dion.eps = 1e-8f; result.dion.wd = 0.0f;
    result.dion3.alpha = 1e-3f; result.dion3.mu = 0.95f; result.dion3.rho = 0.2f; result.dion3.eps = 1e-8f; result.dion3.wd = 0.0f;
    result.mars_m.alpha = 0.001f; result.mars_m.beta1 = 0.95f; result.mars_m.beta2 = 0.99f; result.mars_m.eps = 1e-8f; result.mars_m.wd = 0.0f; result.mars_m.gamma = 0.025f;
    result.schedule_free.alpha = 0.0025f; result.schedule_free.beta1 = 0.9f; result.schedule_free.beta2 = 0.999f; result.schedule_free.eps = 1e-8f; result.schedule_free.wd = 0.0f;

    return result;
}


struct ggml_opt_optimizer_params ggml_opt_get_constant_optimizer_params(void * userdata) {
    return *((struct ggml_opt_optimizer_params *) userdata);
}

struct ggml_opt_params ggml_opt_default_params(
        ggml_backend_sched_t      backend_sched,
        enum ggml_opt_loss_type   loss_type) {
    return {
        /*backend_sched          =*/ backend_sched,
        /*ctx_compute            =*/ nullptr,
        /*inputs                 =*/ nullptr,
        /*logits                 =*/ nullptr,
        /*loss_type              =*/ loss_type,
        /*build_type             =*/ GGML_OPT_BUILD_TYPE_OPT,
        /*opt_period             =*/ 1,
        /*get_opt_pars           =*/ ggml_opt_get_default_optimizer_params,
        /*get_opt_pars_ud        =*/ nullptr,
        /*optimizer              =*/ GGML_OPT_OPTIMIZER_TYPE_ADAMW,
        /*max_graph_size         =*/ 0,
        /*force_non_chunked_ce   =*/ false,
        /*max_grad_norm          =*/ 0.0f,
        /*grad_sync              =*/ nullptr,
        /*norm_sync              =*/ nullptr,
        /*sync_ud                =*/ nullptr,
        /*master_weights         =*/ GGML_OPT_MASTER_NONE,
        /*sr_seed                =*/ 0,
        /*q8_block               =*/ 256,
        /*round_nearest          =*/ false,
        /*resqadam_rank          =*/ 32,
        /*cautious               =*/ false,
        /*offload_checkpoints    =*/ false,
        /*cautious_wd            =*/ false,
        /*polar_express          =*/ false,
    };
}

static ggml_tensor * map_tensor(std::map<ggml_tensor *, ggml_tensor *> & tensor_map, ggml_context * ctx, ggml_tensor * tensor) {
    if (!tensor) {
        return nullptr;
    }

    if (tensor_map.find(tensor) != tensor_map.end()) {
        return tensor_map[tensor];
    }

    ggml_tensor * new_tensor = ggml_dup_tensor(ctx, tensor);
    tensor_map[tensor] = new_tensor;

    new_tensor->op = tensor->op;
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        new_tensor->nb[i] = tensor->nb[i];
    }
    new_tensor->flags = tensor->flags;
    memcpy(new_tensor->op_params, tensor->op_params, sizeof(tensor->op_params));
    strcpy(new_tensor->name, tensor->name);
    new_tensor->data = tensor->data;
    new_tensor->buffer = tensor->buffer;
    new_tensor->extra = tensor->extra;
    new_tensor->view_offs = tensor->view_offs;
    new_tensor->view_src = map_tensor(tensor_map, ctx, tensor->view_src);
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        new_tensor->src[i] = map_tensor(tensor_map, ctx, tensor->src[i]);
    }

    return new_tensor;
}

static ggml_cgraph * dup_graph(ggml_context * ctx, ggml_cgraph * src) {
    std::map<ggml_tensor *, ggml_tensor *> tensor_map;

    ggml_cgraph * dst = ggml_new_graph_custom(ctx, src->size, /*grads =*/ true);

    for (int i = 0; i < src->n_leafs; i++) {
        ggml_build_forward_expand(dst, map_tensor(tensor_map, ctx, src->leafs[i]));
    }
    GGML_ASSERT(dst->n_leafs == src->n_leafs);
    for (int i = 0; i < src->n_nodes; i++) {
        ggml_build_forward_expand(dst, map_tensor(tensor_map, ctx, src->nodes[i]));
    }
    GGML_ASSERT(dst->n_nodes == src->n_nodes);
    for (int i = 0; i < src->n_nodes; ++i) {
        const size_t igrad_src = ggml_hash_find(&src->visited_hash_set, src->nodes[i]);
        const size_t igrad_dst = ggml_hash_find(&dst->visited_hash_set, dst->nodes[i]);

        GGML_ASSERT(igrad_src != GGML_HASHSET_FULL);
        GGML_ASSERT(ggml_bitset_get(src->visited_hash_set.used, igrad_src));
        GGML_ASSERT(igrad_dst != GGML_HASHSET_FULL);
        GGML_ASSERT(ggml_bitset_get(dst->visited_hash_set.used, igrad_dst));

        dst->grads[igrad_dst]     = src->grads[igrad_src];
        dst->grad_accs[igrad_dst] = src->grad_accs[igrad_src];
    }

    return dst;
}


// ---- which op steps a parameter -------------------------------------------------------------------------------------------------
// The legacy GGML_OP_OPT_STEP_ADAMW / _SGD handle F32 parameters; everything else (the new optimizers, any BF16 / F16 parameter)
// goes through GGML_OP_OPT_STEP_EX.
static enum ggml_opt_optimizer_type ggml_opt_type_of(ggml_opt_context_t oc, const struct ggml_tensor * p) {
    auto it = oc->param_optimizer.find(p);
    return it == oc->param_optimizer.end() ? oc->optimizer : it->second;
}
static bool ggml_opt_uses_ex(ggml_opt_context_t oc, const struct ggml_tensor * p) {
    if (oc->cautious || oc->cautious_wd) return true;
    switch (ggml_opt_type_of(oc, p)) {
        case GGML_OPT_OPTIMIZER_TYPE_ADAMW:
        case GGML_OPT_OPTIMIZER_TYPE_SGD:   return p->type != GGML_TYPE_F32;
        default:                            return true;
    }
}
static int ggml_opt_ex_rule(enum ggml_opt_optimizer_type o) {
    switch (o) {
        case GGML_OPT_OPTIMIZER_TYPE_ADAMW:         return GGML_OPT_STEP_RULE_ADAMW;
        case GGML_OPT_OPTIMIZER_TYPE_LION:          return GGML_OPT_STEP_RULE_LION;
        case GGML_OPT_OPTIMIZER_TYPE_ADAFACTOR:     return GGML_OPT_STEP_RULE_ADAFACTOR;
        case GGML_OPT_OPTIMIZER_TYPE_ADAMW8BIT:     return GGML_OPT_STEP_RULE_ADAMW8BIT;
        case GGML_OPT_OPTIMIZER_TYPE_MEQMUON:       return GGML_OPT_STEP_RULE_MEQMUON;
        case GGML_OPT_OPTIMIZER_TYPE_NORMUON:       return GGML_OPT_STEP_RULE_NORMUON;
        case GGML_OPT_OPTIMIZER_TYPE_RESQADAM:      return GGML_OPT_STEP_RULE_RESQADAM;
        case GGML_OPT_OPTIMIZER_TYPE_ADAMW4BIT:     return GGML_OPT_STEP_RULE_ADAMW4BIT;
        case GGML_OPT_OPTIMIZER_TYPE_LION8BIT:      return GGML_OPT_STEP_RULE_LION8BIT;
        case GGML_OPT_OPTIMIZER_TYPE_LION4BIT:      return GGML_OPT_STEP_RULE_LION4BIT;
        case GGML_OPT_OPTIMIZER_TYPE_ADOPT:         return GGML_OPT_STEP_RULE_ADOPT;
        case GGML_OPT_OPTIMIZER_TYPE_APOLLO:        return GGML_OPT_STEP_RULE_APOLLO;
        case GGML_OPT_OPTIMIZER_TYPE_DION:          return GGML_OPT_STEP_RULE_DION;
        case GGML_OPT_OPTIMIZER_TYPE_DION3:         return GGML_OPT_STEP_RULE_DION3;
        case GGML_OPT_OPTIMIZER_TYPE_MARS_M:        return GGML_OPT_STEP_RULE_MARS_M;
        case GGML_OPT_OPTIMIZER_TYPE_SCHEDULE_FREE: return GGML_OPT_STEP_RULE_SCHEDULE_FREE;
        default:                                    return GGML_OPT_STEP_RULE_SGDM;   // SGD on a BF16 parameter = momentum 0
    }
}
static int ggml_opt_ex_rule_of(ggml_opt_context_t oc, const struct ggml_tensor * p) {
    return ggml_opt_ex_rule(ggml_opt_type_of(oc, p));
}
static int ggml_opt_ex_block(ggml_opt_context_t oc, int rule) {
    if (rule == GGML_OPT_STEP_RULE_RESQADAM || rule == GGML_OPT_STEP_RULE_DION || rule == GGML_OPT_STEP_RULE_DION3) return oc->resqadam_rank;
    if (rule == GGML_OPT_STEP_RULE_APOLLO) return 1;
    return oc->q8_block;
}
// the F32[GGML_OPT_STEP_N_PARS] hyper-parameter vector the step of `p` reads
static struct ggml_tensor * ggml_opt_pars_ex_of(ggml_opt_context_t oc, const struct ggml_tensor * p, struct ggml_tensor * dflt) {
    auto it = oc->pars_ex_extra.find((int) ggml_opt_type_of(oc, p));
    return it == oc->pars_ex_extra.end() ? dflt : it->second;
}
static bool ggml_opt_has_master(ggml_opt_context_t oc, const struct ggml_tensor * p) {
    return oc->master_weights == GGML_OPT_MASTER_FP32 && p->type != GGML_TYPE_F32;
}
static const char * ggml_opt_ex_key(int rule, int i) {
    static const char * k_adamw[]  = { "m", "v", "", "" };
    static const char * k_buf[]    = { "buf", "", "", "" };
    static const char * k_lion[]   = { "m", "", "", "" };
    static const char * k_af[]     = { "row", "col", "scratch", "" };
    static const char * k_q8[]     = { "m_q", "m_s", "v_q", "v_s" };
    static const char * k_q4[]     = { "m_q4", "m_s", "v_q4", "v_s" };
    static const char * k_mq[]     = { "momentum", "", "", "" };
    static const char * k_nm[]     = { "momentum", "v", "", "" };
    static const char * k_rq[]     = { "m_bf16", "u_sub", "v_sub", "mv_sub" };
    static const char * k_apollo[] = { "m_sub", "v_sub", "", "" };
    static const char * k_dion[]   = { "momentum", "q_basis", "", "" };
    static const char * k_mars[]   = { "m", "v", "g_prev", "" };
    static const char * k_sf[]     = { "z", "v", "", "" };
    switch (rule) {
        case GGML_OPT_STEP_RULE_MEQMUON:       return k_mq[i];
        case GGML_OPT_STEP_RULE_NORMUON:       return k_nm[i];
        case GGML_OPT_STEP_RULE_RESQADAM:      return k_rq[i];
        case GGML_OPT_STEP_RULE_ADAMW4BIT:     return k_q4[i];
        case GGML_OPT_STEP_RULE_LION8BIT:      return k_q8[i];
        case GGML_OPT_STEP_RULE_LION4BIT:      return k_q4[i];
        case GGML_OPT_STEP_RULE_ADOPT:         return k_adamw[i];
        case GGML_OPT_STEP_RULE_APOLLO:        return k_apollo[i];
        case GGML_OPT_STEP_RULE_DION:
        case GGML_OPT_STEP_RULE_DION3:         return k_dion[i];
        case GGML_OPT_STEP_RULE_MARS_M:        return k_mars[i];
        case GGML_OPT_STEP_RULE_SCHEDULE_FREE: return k_sf[i];
        case GGML_OPT_STEP_RULE_ADAMW:         return k_adamw[i];
        case GGML_OPT_STEP_RULE_SGDM:          return k_buf[i];
        case GGML_OPT_STEP_RULE_LION:          return k_lion[i];
        case GGML_OPT_STEP_RULE_ADAFACTOR:     return k_af[i];
        default:                               return k_q8[i];
    }
}

// the state of the step of `node` in `ctx` (the real state from the maps, or fresh tensors when `dummy`)
struct ggml_opt_step_state {
    struct ggml_tensor * m = nullptr, * v = nullptr;                              // legacy AdamW
    struct ggml_opt_context::ex_state ex;
};
static ggml_opt_step_state ggml_opt_step_state_for(ggml_opt_context_t oc, struct ggml_context * ctx, struct ggml_tensor * node, bool dummy) {
    ggml_opt_step_state st;
    if (ggml_opt_uses_ex(oc, node)) {
        const int rule = ggml_opt_ex_rule_of(oc, node);
        if (dummy) {
            enum ggml_type types[4]; int64_t n[4];
            const int ns = ggml_opt_step_ex_state_layout(rule, node->ne, ggml_opt_ex_block(oc, rule), types, n);
            for (int i = 0; i < ns; ++i) st.ex.st[i] = ggml_new_tensor_1d(ctx, types[i], n[i]);
            if (ggml_opt_has_master(oc, node)) st.ex.master = ggml_new_tensor(ctx, GGML_TYPE_F32, GGML_MAX_DIMS, node->ne);
        } else {
            auto it = oc->ex_map.find(node);
            GGML_ASSERT(it != oc->ex_map.end());
            st.ex = it->second;
        }
    } else if (ggml_opt_type_of(oc, node) == GGML_OPT_OPTIMIZER_TYPE_ADAMW) {
        if (dummy) {
            st.m = ggml_new_tensor(ctx, GGML_TYPE_F32, GGML_MAX_DIMS, node->ne);
            st.v = ggml_new_tensor(ctx, GGML_TYPE_F32, GGML_MAX_DIMS, node->ne);
        } else {
            st.m = oc->grad_m_map[node];
            st.v = oc->grad_v_map[node];
            GGML_ASSERT(st.m && st.v);
            ggml_format_name(st.m, "AdamW m for %s", node->name);
            ggml_format_name(st.v, "AdamW v for %s", node->name);
        }
    }
    return st;
}

// salt_name / elem_offset: a SHARD of a parameter (ZeRO) names the parameter it belongs to and starts at its element offset inside it, so the
// stochastic-rounding draws are those of the whole tensor (see ggml-opt-step.h)
static int g_zero_mutate = 0;   // test hook, see ggml_opt_zero_test_mutate
static struct ggml_tensor * ggml_opt_build_step(ggml_opt_context_t oc, struct ggml_context * ctx, struct ggml_tensor * node, struct ggml_tensor * grad,
        const ggml_opt_step_state & st, struct ggml_tensor * legacy_pars, struct ggml_tensor * ex_pars, const char * salt_name = nullptr, int64_t elem_offset = 0) {
    if (ggml_opt_uses_ex(oc, node)) {
        if (grad->type != GGML_TYPE_F32) {
            grad = ggml_cast(ctx, grad, GGML_TYPE_F32);
        }
        const int round = (oc->round_nearest || ggml_opt_has_master(oc, node)) ? GGML_OPT_STEP_ROUND_NEAREST : GGML_OPT_STEP_ROUND_STOCHASTIC;
        // the salt names the PARAMETER (not its position): the same on every rank and process; an unnamed one falls back to its shape
        const char * sname = salt_name ? salt_name : node->name;
        uint32_t salt = ggml_opt_name_salt(sname);
        if (!sname[0]) {
            salt = (uint32_t) (node->ne[0]*2654435761u + node->ne[1]*40503u + node->ne[2]);
        }
        const int rule = ggml_opt_ex_rule_of(oc, node);
        return ggml_opt_step_ex(ctx, node, grad, ggml_opt_pars_ex_of(oc, node, ex_pars), st.ex.master, st.ex.st[0], st.ex.st[1], st.ex.st[2], st.ex.st[3],
                rule, round, oc->sr_seed, salt, g_zero_mutate == 3 ? 0 : elem_offset, ggml_opt_ex_block(oc, rule));
    }
    if (ggml_opt_type_of(oc, node) == GGML_OPT_OPTIMIZER_TYPE_ADAMW) {
        return ggml_opt_step_adamw(ctx, node, grad, st.m, st.v, legacy_pars);
    }
    return ggml_opt_step_sgd(ctx, node, grad, legacy_pars);
}

// the bytes of the state of one parameter (what ggml_opt_state_bytes sums)
static size_t ggml_opt_param_state_bytes(ggml_opt_context_t oc, const struct ggml_tensor * node) {
    size_t b = 0;
    auto m = oc->grad_m_map.find((struct ggml_tensor *) node);
    if (m != oc->grad_m_map.end() && m->second) b += ggml_nbytes(m->second);
    auto v = oc->grad_v_map.find((struct ggml_tensor *) node);
    if (v != oc->grad_v_map.end() && v->second) b += ggml_nbytes(v->second);
    auto e = oc->ex_map.find((struct ggml_tensor *) node);
    if (e != oc->ex_map.end()) {
        for (auto * t : e->second.st) if (t) b += ggml_nbytes(t);
        if (e->second.master) b += ggml_nbytes(e->second.master);
    }
    return b;
}

// number of state tensors the static context must hold for `node` (besides the gradient accumulator)
static size_t ggml_opt_param_n_state(ggml_opt_context_t oc, const struct ggml_tensor * node) {
    if (ggml_opt_uses_ex(oc, node)) {
        enum ggml_type types[4]; int64_t n[4];
        const int rule = ggml_opt_ex_rule_of(oc, node);
        return (size_t) ggml_opt_step_ex_state_layout(rule, node->ne, ggml_opt_ex_block(oc, rule), types, n) + (ggml_opt_has_master(oc, node) ? 1 : 0);
    }
    return ggml_opt_type_of(oc, node) == GGML_OPT_OPTIMIZER_TYPE_ADAMW ? 2 : 0;
}

// The scheduler backend the optimizer step of `param` will run on, i.e. where its optimizer state must live: the first backend
// (highest priority) that supports the parameter's buffer type AND the step op, which is exactly how the scheduler places the
// step node (ggml_backend_sched_backend_from_buffer: the step is a view of the parameter, so it is pinned by the "1.vsrc" rule).
// A parameter without a buffer, or one no backend can step, keeps the old placement (backend 0).
static int ggml_opt_param_backend(ggml_opt_context_t opt_ctx, struct ggml_tensor * param) {
    const struct ggml_tensor * base = param->view_src ? param->view_src : param;
    if (!base->buffer) {
        return 0;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(base->buffer);

    // a throwaway step node of the right shape, so supports_op sees the real op
    struct ggml_init_params params = {
        /*.mem_size   =*/ 8*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    params.mem_size = 64*ggml_tensor_overhead();
    struct ggml_context * ctx = ggml_init(params);
    struct ggml_tensor * grad  = ggml_new_tensor(ctx, GGML_TYPE_F32, GGML_MAX_DIMS, param->ne);
    const ggml_opt_step_state pst = ggml_opt_step_state_for(opt_ctx, ctx, param, /*dummy =*/ true);
    struct ggml_tensor * probe = ggml_opt_build_step(opt_ctx, ctx, param, grad, pst,
        ggml_new_tensor_1d(ctx, GGML_TYPE_F32, opt_ctx->optimizer == GGML_OPT_OPTIMIZER_TYPE_ADAMW ? 7 : 2),
        ggml_new_tensor_1d(ctx, GGML_TYPE_F32, GGML_OPT_STEP_N_PARS));

    int id = 0;
    bool found = false;
    const int n_backends = ggml_backend_sched_get_n_backends(opt_ctx->backend_sched);
    for (int i = 0; i < n_backends; ++i) {
        ggml_backend_t backend = ggml_backend_sched_get_backend(opt_ctx->backend_sched, i);
        if (ggml_backend_supports_buft(backend, buft) && ggml_backend_supports_op(backend, probe)) {
            id = i;
            found = true;
            break;
        }
    }
    if (!found && probe->op == GGML_OP_OPT_STEP_EX) {
        // falling back to backend 0 would run the step on a COPY of the parameter and the original would never move
        fprintf(stderr, "ggml_opt: no backend that can hold parameter '%s' supports the %s optimizer step on %s parameters; "
                        "use adamw / sgd with F32 parameters on this backend\n", param->name, ggml_opt_optimizer_name(opt_ctx->optimizer), ggml_type_name(param->type));
        GGML_ABORT("ggml_opt: unsupported optimizer step");
    }
    ggml_free(ctx);
    return id;
}

// Where the small per-step input tensors (ctx_cpu: the optimizer parameter vectors, the clip max norm, the global-norm input) live.
// With ONE device backend they sit in that device's buffer (backend 0), so the step nodes read them without a copy. With several device
// backends no single device buffer works: a device backend refuses an op whose sources sit in another device's buffer (CUDA: "all the
// sources are allocated on this device"), so the step node of a parameter on device 6 had no backend that supported both its buffer and
// its source on device 0 (W13 M6: "pre-allocated tensor (sgd step for blk.7.ffn_up_exps.weight) in a buffer (CUDA6) that cannot run the
// operation"). Host memory is the one place every device reads through the scheduler's input copy.
static ggml_backend_buffer_type_t ggml_opt_step_input_buft(ggml_opt_context_t opt_ctx) {
    ggml_backend_dev_t first_dev = nullptr;
    for (int i = 0; i < ggml_backend_sched_get_n_backends(opt_ctx->backend_sched); ++i) {
        ggml_backend_dev_t dev = ggml_backend_get_device(ggml_backend_sched_get_backend(opt_ctx->backend_sched, i));
        if (dev && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            if (!first_dev) {
                first_dev = dev;
            } else if (dev != first_dev) {
                return ggml_backend_cpu_buffer_type();
            }
        }
    }
    return ggml_backend_get_default_buffer_type(ggml_backend_sched_get_backend(opt_ctx->backend_sched, 0));
}

// Allocate every per-backend static context in a buffer of its backend (once; see ggml_opt_context::ctx_static).
static void ggml_opt_alloc_static(ggml_opt_context_t opt_ctx) {
    GGML_ASSERT(!opt_ctx->static_allocated);
    for (size_t b = 0; b < opt_ctx->ctx_static.size(); ++b) {
        if (ggml_get_first_tensor(opt_ctx->ctx_static[b]) == nullptr) {
            continue;
        }
        opt_ctx->buf_static[b] = ggml_backend_alloc_ctx_tensors(
            opt_ctx->ctx_static[b], ggml_backend_sched_get_backend(opt_ctx->backend_sched, (int) b));
        GGML_ASSERT(opt_ctx->buf_static[b] && "ggml_opt: cannot allocate the optimizer state (gradient accumulators / momenta) on its backend");
    }
    opt_ctx->static_allocated = true;
}

// The F32 parameter vectors the step nodes read (legacy AdamW / SGD: 7 / 2 floats, GGML_OP_OPT_STEP_EX: 16), in the CPU context. Created once.
static void ggml_opt_ensure_pars(ggml_opt_context_t opt_ctx) {
    if (!opt_ctx->opt_step_params) {
        opt_ctx->opt_step_params = ggml_new_tensor_1d(opt_ctx->ctx_cpu, GGML_TYPE_F32, opt_ctx->optimizer == GGML_OPT_OPTIMIZER_TYPE_ADAMW ? 7 : 2);
        ggml_set_input(opt_ctx->opt_step_params);
        ggml_format_name(opt_ctx->opt_step_params, "%s_params", ggml_opt_optimizer_name(opt_ctx->optimizer));
    }
    if (!opt_ctx->opt_step_pars_ex) {
        opt_ctx->opt_step_pars_ex = ggml_new_tensor_1d(opt_ctx->ctx_cpu, GGML_TYPE_F32, GGML_OPT_STEP_N_PARS);
        ggml_set_input(opt_ctx->opt_step_pars_ex);
        ggml_format_name(opt_ctx->opt_step_pars_ex, "%s_step_ex_params", ggml_opt_optimizer_name(opt_ctx->optimizer));
    }
    for (const auto & kv : opt_ctx->param_optimizer) {
        const int t = (int) kv.second;
        if (t == (int) opt_ctx->optimizer || opt_ctx->pars_ex_extra.count(t)) {
            continue;
        }
        struct ggml_tensor * pt = ggml_new_tensor_1d(opt_ctx->ctx_cpu, GGML_TYPE_F32, GGML_OPT_STEP_N_PARS);
        ggml_set_input(pt);
        ggml_format_name(pt, "%s_step_ex_params", ggml_opt_optimizer_name(kv.second));
        opt_ctx->pars_ex_extra[t] = pt;
    }
}

// Seed the F32 master copies from the (BF16 / F16) parameters: once before the first step and after ggml_opt_reset / ggml_opt_master_resync.
static void ggml_opt_sync_master(ggml_opt_context_t opt_ctx) {
    for (auto & kv : opt_ctx->ex_map) {
        struct ggml_tensor * p = kv.first;
        struct ggml_tensor * master = kv.second.master;
        if (!master || !master->buffer || !p->buffer) {
            continue;
        }
        const size_t n = ggml_nelements(p);
        std::vector<uint8_t> raw(ggml_nbytes(p));
        ggml_backend_tensor_get(p, raw.data(), 0, raw.size());
        std::vector<float> f(n);
        const struct ggml_type_traits * tt = ggml_get_type_traits(p->type);
        GGML_ASSERT(tt->to_float);
        tt->to_float(raw.data(), f.data(), (int64_t) n);
        ggml_backend_tensor_set(master, f.data(), 0, n*sizeof(float));
    }
    opt_ctx->master_dirty = false;
}

// Data parallelism (ggml_opt_set_data_parallel): the per-ubatch graph is the gradient graph (gb_opt == gb_grad, every gradient in
// its accumulator) and the optimizer step is a separate graph, gb_step, built once over the accumulators of the first graph's
// parameters, run by ggml_opt_eval after dp_reduce. It repeats the norm / clipping / step part of ggml_opt_build on the
// accumulators (same math: the accumulators ARE the gradients the non-DP graph clips and steps).
static void ggml_opt_build_dp_step(ggml_opt_context_t opt_ctx) {
    GGML_ASSERT(opt_ctx->build_type_alloc == GGML_OPT_BUILD_TYPE_OPT);
    opt_ctx->gb_opt = opt_ctx->gb_grad;
    if (!opt_ctx->static_allocated) {
        ggml_opt_alloc_static(opt_ctx);
        ggml_graph_reset(opt_ctx->gb_grad);
    }
    if (!opt_ctx->gb_step) {
        ggml_opt_ensure_pars(opt_ctx);
        if (opt_ctx->max_grad_norm > 0.0f && !opt_ctx->grad_clip_max_norm) {
            opt_ctx->grad_clip_max_norm = ggml_new_tensor_1d(opt_ctx->ctx_cpu, GGML_TYPE_F32, 1);
            ggml_set_input(opt_ctx->grad_clip_max_norm);
            ggml_set_name(opt_ctx->grad_clip_max_norm, "grad_clip_max_norm");
        }
        if (opt_ctx->dp_norm_given && !opt_ctx->dp_norm_sq_in) {
            opt_ctx->dp_norm_sq_in = ggml_new_tensor_1d(opt_ctx->ctx_cpu, GGML_TYPE_F32, 1);
            ggml_set_input(opt_ctx->dp_norm_sq_in);
            ggml_set_name(opt_ctx->dp_norm_sq_in, "dp_norm_sq");
        }
        if (!opt_ctx->buf_cpu) {
            opt_ctx->buf_cpu = ggml_backend_alloc_ctx_tensors_from_buft(opt_ctx->ctx_cpu, ggml_opt_step_input_buft(opt_ctx));
        }

        for (int i = 0; i < opt_ctx->gf->n_nodes; ++i) {
            struct ggml_tensor * node = opt_ctx->gf->nodes[i];
            if (node->flags & GGML_TENSOR_FLAG_PARAM) {
                struct ggml_tensor * acc = opt_ctx->grad_acc_map[node];
                GGML_ASSERT(acc && "ggml_opt data parallel: a parameter without a gradient accumulator");
                opt_ctx->dp_params.push_back(node);
                opt_ctx->dp_grads.push_back(acc);
            }
        }
        const size_t n_param    = opt_ctx->dp_params.size();
        const size_t graph_size = 16 + 12*n_param;   // per parameter: sqr, sum, add, mul, step nodes and the param / acc / m / v leaves (9 with clipping: 8 per parameter overflowed the scheduler hash set from about 20 parameters on)
        struct ggml_init_params params = {
            /*.mem_size   =*/ 2*graph_size*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, /*grads =*/ true),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        opt_ctx->ctx_step = ggml_init(params);
        struct ggml_context * ctx = opt_ctx->ctx_step;
        opt_ctx->gb_step = ggml_new_graph_custom(ctx, graph_size, /*grads =*/ true);

        struct ggml_tensor * total_norm_sq = opt_ctx->dp_norm_sq_in;
        for (struct ggml_tensor * acc : opt_ctx->dp_grads) {
            if (opt_ctx->dp_norm_given) { break; }
            struct ggml_tensor * s = ggml_sum(ctx, ggml_sqr(ctx, acc));
            total_norm_sq = total_norm_sq ? ggml_add(ctx, total_norm_sq, s) : s;
        }
        struct ggml_tensor * clip_coeff = nullptr;
        if (total_norm_sq) {
            struct ggml_tensor * global_norm = ggml_sqrt(ctx, total_norm_sq);
            ggml_set_output(global_norm);
            ggml_set_name(global_norm, "grad_global_norm");
            ggml_build_forward_expand(opt_ctx->gb_step, global_norm);
            opt_ctx->step_global_norm = global_norm;
            if (opt_ctx->max_grad_norm > 0.0f) {
                struct ggml_tensor * clamped_norm = ggml_clamp(ctx, global_norm, 1e-6f, 1e10f);
                clip_coeff = ggml_clamp(ctx, ggml_div(ctx, opt_ctx->grad_clip_max_norm, clamped_norm), 0.0f, 1.0f);
                ggml_set_name(clip_coeff, "grad_clip_coeff");
            }
        }

        const char * optimizer_name = ggml_opt_optimizer_name(opt_ctx->optimizer);
        for (size_t k = n_param; k-- > 0;) {   // reverse graph order, like ggml_opt_build
            struct ggml_tensor * node = opt_ctx->dp_params[k];
            struct ggml_tensor * grad = opt_ctx->dp_grads[k];
            if (clip_coeff) {
                grad = ggml_mul(ctx, grad, clip_coeff);
                ggml_format_name(grad, "clipped_grad_%s", node->name);
            }
            const ggml_opt_step_state sst = ggml_opt_step_state_for(opt_ctx, ctx, node, /*dummy =*/ false);
            struct ggml_tensor * opt_step = ggml_opt_build_step(opt_ctx, ctx, node, grad, sst, opt_ctx->opt_step_params, opt_ctx->opt_step_pars_ex);
            ggml_format_name(opt_step, "%s step for %s", optimizer_name, node->name);
            ggml_build_forward_expand(opt_ctx->gb_step, opt_step);
        }

        // its own scheduler over the same backends: the main graph keeps its allocation, and this one is allocated once
        const int n_backends = ggml_backend_sched_get_n_backends(opt_ctx->backend_sched);
        std::vector<ggml_backend_t> backends(n_backends);
        for (int b = 0; b < n_backends; ++b) {
            backends[b] = ggml_backend_sched_get_backend(opt_ctx->backend_sched, b);
        }
        opt_ctx->sched_step = ggml_backend_sched_new(backends.data(), nullptr, n_backends, graph_size, /*parallel =*/ false, /*op_offload =*/ false);
        GGML_ASSERT(ggml_backend_sched_alloc_graph(opt_ctx->sched_step, opt_ctx->gb_step) && "ggml_opt data parallel: cannot allocate the optimizer step graph");
        ggml_graph_reset(opt_ctx->gb_step);   // zero m / v
    }
    opt_ctx->grad_clip_global_norm = opt_ctx->step_global_norm;
}

// ====== ZeRO sharding (ggml_opt_set_zero) ======
//
// Stages 1 and 2: the flat parameter space, ownership and the three step-time pieces: reduce-scatter (+ norm / clip + upload of the owned gradient), the
// optimizer step graph over the owned segments (it reuses gb_step / sched_step, so ggml_opt_eval's data-parallel branch runs it unchanged) and the
// all-gather of the updated parameters. Every optimizer of ggml-opt works here: the ownership cuts fall on the units its state is made of (granule).
// Stage 3: see ggml_opt_zero_param below.

static void ggml_opt_zero3_install(ggml_opt_context_t oc);
static void zero3_gather_cb(struct ggml_tensor * dst, int ith, int nth, void * ud);

void ggml_opt_zero_test_mutate(int what) { g_zero_mutate = what; }
int  ggml_opt_zero_test_mutation(void) { return g_zero_mutate; }

void ggml_opt_zero_bounds(int64_t total, int world, int64_t * bounds) {
    GGML_ASSERT(world >= 1 && total >= 0);
    for (int r = 0; r <= world; ++r) {
        bounds[r] = (total / world) * r + ((total % world) * r) / world;
    }
}

void ggml_opt_zero_layout(const int64_t * numel, const int * alias, int n, int64_t * offsets) {
    int64_t run = 0;
    for (int i = 0; i < n; ++i) {
        if (alias && alias[i] >= 0) {
            GGML_ASSERT(alias[i] < i && "ggml_opt_zero_layout: a tied tensor must follow its target");
            GGML_ASSERT(numel[i] == numel[alias[i]]);
            offsets[i] = offsets[alias[i]];
        } else {
            offsets[i] = run;
            run += numel[i];
        }
    }
    offsets[n] = run;
}

void ggml_opt_zero_bounds_aligned(const int64_t * off, const int64_t * gran, int n, int world, int64_t * bounds) {
    GGML_ASSERT(world >= 1 && n >= 0);
    const int64_t total = off[n];
    bounds[0] = 0;
    for (int r = 1; r < world; ++r) {
        const int64_t ideal = (total / world) * r + ((total % world) * r) / world;
        int64_t cut = ideal;
        if (n > 0) {
            int p = (int) (std::upper_bound(off, off + n + 1, ideal) - off) - 1;   // the last tensor that starts at or before the ideal cut
            p = std::min(std::max(p, 0), n - 1);
            const int64_t g  = std::max<int64_t>(1, gran[p]);
            const int64_t c0 = off[p] + ((ideal - off[p]) / g) * g;
            const int64_t c1 = std::min(off[p + 1], c0 + g);
            cut = (ideal - c0 <= c1 - ideal) ? c0 : c1;
        }
        bounds[r] = std::min(std::max(cut, bounds[r - 1]), total);
    }
    bounds[world] = total;
}

int64_t ggml_opt_zero_granule(enum ggml_opt_optimizer_type opt, const int64_t ne[4], int q8_block) {
    switch (opt) {
        case GGML_OPT_OPTIMIZER_TYPE_ADAMW8BIT:
        case GGML_OPT_OPTIMIZER_TYPE_ADAMW4BIT:
        case GGML_OPT_OPTIMIZER_TYPE_LION8BIT:
        case GGML_OPT_OPTIMIZER_TYPE_LION4BIT:  return std::max(1, q8_block);
        case GGML_OPT_OPTIMIZER_TYPE_ADAFACTOR:
        case GGML_OPT_OPTIMIZER_TYPE_APOLLO:
        case GGML_OPT_OPTIMIZER_TYPE_DION:
        case GGML_OPT_OPTIMIZER_TYPE_DION3:     return std::max<int64_t>(1, ne[0] * ne[1]);
        default:                                return 1;
    }
}

// the granule the cuts really use (the test hook turns the alignment off to prove the tests notice)
static int64_t ggml_opt_zero_gran(ggml_opt_context_t oc, const int64_t ne[4]) {
    if ((g_zero_mutate == 1 && oc->optimizer == GGML_OPT_OPTIMIZER_TYPE_ADAMW8BIT) || (g_zero_mutate == 2 && oc->optimizer == GGML_OPT_OPTIMIZER_TYPE_ADAFACTOR)) {
        return 1;
    }
    return ggml_opt_zero_granule(oc->optimizer, ne, oc->q8_block);
}

// the shape of the segment [lo, hi) of a parameter of shape ne: a 1-D range, or (Adafactor) a stack of whole matrices of the leading index
static void ggml_opt_zero_seg_shape(ggml_opt_context_t oc, const int64_t ne[4], int64_t lo, int64_t hi, int64_t out[4]) {
    out[0] = hi - lo; out[1] = out[2] = out[3] = 1;
    if (oc->optimizer == GGML_OPT_OPTIMIZER_TYPE_ADAFACTOR ||
        oc->optimizer == GGML_OPT_OPTIMIZER_TYPE_APOLLO ||
        oc->optimizer == GGML_OPT_OPTIMIZER_TYPE_DION ||
        oc->optimizer == GGML_OPT_OPTIMIZER_TYPE_DION3) {
        const int64_t S = ne[0] * ne[1];
        if (S > 0 && lo % S == 0 && hi % S == 0) {   // always, but under the test hook that cuts through a matrix
            out[0] = ne[0]; out[1] = ne[1]; out[2] = (hi - lo) / S;
        }
    }
}

// the slice [a, b) of the canonical full state tensor k that belongs to the parameter elements [lo, hi). rule < 0: element-wise state (legacy AdamW, master copy)
static bool ggml_opt_zero_state_range(int rule, const int64_t ne[4], int block, int k, int64_t lo, int64_t hi, int64_t * a, int64_t * b) {
    if (rule == GGML_OPT_STEP_RULE_ADAFACTOR) {
        const int64_t S = ne[0] * ne[1], R = ne[1], C = ne[0];
        if (S <= 0 || lo % S || hi % S) return false;
        const int64_t l0 = lo / S, l1 = hi / S;
        const int64_t per = k == 0 ? R : (k == 1 ? C : R + 2);
        *a = l0 * per; *b = l1 * per;
        return true;
    }
    if (rule == GGML_OPT_STEP_RULE_APOLLO) {
        const int64_t S = ne[0] * ne[1], R = ne[1], C = ne[0];
        if (S <= 0 || lo % S || hi % S) return false;
        const int64_t r = ggml_opt_apollo_eff_rank(R, C, block);
        const int64_t l0 = lo / S, l1 = hi / S;
        *a = l0 * r * C; *b = l1 * r * C;
        return true;
    }
    if (rule == GGML_OPT_STEP_RULE_DION || rule == GGML_OPT_STEP_RULE_DION3) {
        if (k == 0) { *a = lo; *b = hi; return true; }
        const int64_t S = ne[0] * ne[1], R = ne[1], C = ne[0];
        if (S <= 0 || lo % S || hi % S) return false;
        const int64_t r = ggml_opt_dion_eff_rank(R, C, block);
        const int64_t l0 = lo / S, l1 = hi / S;
        *a = l0 * C * r; *b = l1 * C * r;
        return true;
    }
    if (rule == GGML_OPT_STEP_RULE_ADAMW8BIT || rule == GGML_OPT_STEP_RULE_LION8BIT) {
        if (lo % block) return false;
        const int64_t nb = (hi - lo + block - 1) / block;
        if (k == 0 || k == 2) { *a = lo; *b = lo + nb * block; } else { *a = lo / block; *b = lo / block + nb; }
        return true;
    }
    if (rule == GGML_OPT_STEP_RULE_ADAMW4BIT || rule == GGML_OPT_STEP_RULE_LION4BIT) {
        if (lo % block) return false;
        const int64_t nb = (hi - lo + block - 1) / block;
        if (k == 0 || k == 2) { *a = lo / 2; *b = lo / 2 + (nb * block) / 2; } else { *a = lo / block; *b = lo / block + nb; }
        return true;
    }
    *a = lo; *b = hi;
    return true;
}

// calls fn(param index, first element inside the parameter, position inside the window, count) for every parameter piece inside the flat range [a, b)
template <typename F>
static void ggml_opt_zero_pieces(const ggml_opt_context * oc, int64_t a, int64_t b, F fn) {
    if (b <= a) {
        return;
    }
    const std::vector<int64_t> & off = oc->zero_off;
    size_t i = (size_t) (std::upper_bound(off.begin(), off.end(), a) - off.begin());
    i = i > 0 ? i - 1 : 0;
    for (; i + 1 < off.size() && off[i] < b; ++i) {
        const int64_t s = std::max(a, off[i]), e = std::min(b, off[i + 1]);
        if (e > s) {
            fn((int) i, s - off[i], s - a, e - s);
        }
    }
}

static int64_t ggml_opt_zero_lo(const ggml_opt_context * oc) { return oc->zero_bounds[oc->zero.rank]; }
static int64_t ggml_opt_zero_hi(const ggml_opt_context * oc) { return oc->zero_bounds[oc->zero.rank + 1]; }
static int64_t ggml_opt_zero_window(const ggml_opt_context * oc) { return oc->zero.window_floats > 0 ? oc->zero.window_floats : (int64_t) 4 << 20; }

// host float conversion of a run of elements of an F32 / BF16 / F16 tensor (the gradients and parameters the optimizer can hold)
static void ggml_opt_zero_get_f32(const struct ggml_tensor * t, int64_t e0, int64_t cnt, float * dst) {
    if (cnt <= 0) return;
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, dst, (size_t) e0 * sizeof(float), (size_t) cnt * sizeof(float));
        return;
    }
    const size_t ts = ggml_type_size(t->type);
    std::vector<uint8_t> raw((size_t) cnt * ts);
    ggml_backend_tensor_get(t, raw.data(), (size_t) e0 * ts, raw.size());
    ggml_get_type_traits(t->type)->to_float(raw.data(), dst, cnt);
}
static void ggml_opt_zero_set_f32(struct ggml_tensor * t, int64_t e0, int64_t cnt, const float * src) {
    if (cnt <= 0) return;
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, src, (size_t) e0 * sizeof(float), (size_t) cnt * sizeof(float));
        return;
    }
    const size_t ts = ggml_type_size(t->type);
    std::vector<uint8_t> raw((size_t) cnt * ts);
    ggml_get_type_traits(t->type)->from_float_ref(src, raw.data(), cnt);   // exact for values that came from the same type
    ggml_backend_tensor_set(t, raw.data(), (size_t) e0 * ts, raw.size());
}
static bool ggml_opt_zero_type_ok(enum ggml_type t) { return t == GGML_TYPE_F32 || t == GGML_TYPE_BF16 || t == GGML_TYPE_F16; }

// the ONE name a parameter has in a checkpoint and in its rounding salt
static std::string ggml_opt_zero_name(const struct ggml_tensor * p, int idx) {
    return p->name[0] ? std::string(p->name) : "param" + std::to_string(idx);
}

// the parameters of the first graph, their flat layout, this rank's segments and its static tensors (before ggml_opt_alloc_static)
static void ggml_opt_zero_setup(ggml_opt_context_t oc) {
    if (!oc->zero_params.empty() || !oc->zero_seg.empty()) {
        return;
    }
    std::set<std::string> names;
    for (int i = 0; i < oc->gf->n_nodes; ++i) {
        struct ggml_tensor * node = oc->gf->nodes[i];
        if (node->flags & GGML_TENSOR_FLAG_PARAM) {
            GGML_ASSERT(ggml_opt_zero_type_ok(node->type) && "ggml_opt zero: F32, BF16 or F16 trainable parameters only");
            GGML_ASSERT(!node->view_src && "ggml_opt zero: a parameter that is a view (tied storage) is not supported");
            GGML_ASSERT(ggml_is_contiguous(node) && "ggml_opt zero: contiguous parameters only");
            GGML_ASSERT(names.insert(ggml_opt_zero_name(node, (int) oc->zero_params.size())).second && "ggml_opt zero: trainable parameters need distinct names (they key the checkpoints)");
            oc->zero_params.push_back(node);
        }
    }
    const int n = (int) oc->zero_params.size();
    std::vector<int64_t> numel(n), gran(n);
    for (int i = 0; i < n; ++i) {
        numel[i] = ggml_nelements(oc->zero_params[i]);
        gran[i]  = ggml_opt_zero_gran(oc, oc->zero_params[i]->ne);
    }
    oc->zero_off.assign(n + 1, 0);
    ggml_opt_zero_layout(numel.data(), nullptr, n, oc->zero_off.data());
    oc->zero_bounds.assign(oc->zero.world + 1, 0);
    ggml_opt_zero_bounds_aligned(oc->zero_off.data(), gran.data(), n, oc->zero.world, oc->zero_bounds.data());

    const int64_t lo = ggml_opt_zero_lo(oc), hi = ggml_opt_zero_hi(oc);
    const int rule = ggml_opt_ex_rule(oc->optimizer);
    ggml_opt_zero_pieces(oc, lo, hi, [&](int p, int64_t e0, int64_t, int64_t cnt) {
        ggml_opt_context::zero_segment s;
        struct ggml_tensor * param = oc->zero_params[p];
        s.param = p;
        s.lo    = e0;
        s.hi    = e0 + cnt;
        s.g0    = oc->zero_off[p] + e0;
        ggml_opt_zero_seg_shape(oc, param->ne, s.lo, s.hi, s.ne);
        struct ggml_context * ctx_be = oc->ctx_static[ggml_opt_param_backend(oc, param)];
        s.g = ggml_new_tensor(ctx_be, GGML_TYPE_F32, GGML_MAX_DIMS, s.ne);
        ggml_format_name(s.g, "zero grad %s", param->name);
        if (ggml_opt_uses_ex(oc, param)) {
            enum ggml_type types[4]; int64_t nn[4];
            const int ns = ggml_opt_step_ex_state_layout(rule, s.ne, ggml_opt_ex_block(oc, rule), types, nn);
            for (int k = 0; k < ns; ++k) {
                s.ex.st[k] = ggml_new_tensor_1d(ctx_be, types[k], nn[k]);
                ggml_format_name(s.ex.st[k], "zero %s %s", ggml_opt_ex_key(rule, k), param->name);
            }
            if (ggml_opt_has_master(oc, param)) {
                s.ex.master = ggml_new_tensor(ctx_be, GGML_TYPE_F32, GGML_MAX_DIMS, s.ne);
                ggml_format_name(s.ex.master, "zero master %s", param->name);
            }
        } else if (oc->optimizer == GGML_OPT_OPTIMIZER_TYPE_ADAMW) {
            s.m = ggml_new_tensor(ctx_be, GGML_TYPE_F32, GGML_MAX_DIMS, s.ne);
            s.v = ggml_new_tensor(ctx_be, GGML_TYPE_F32, GGML_MAX_DIMS, s.ne);
            ggml_format_name(s.m, "zero m %s", param->name);
            ggml_format_name(s.v, "zero v %s", param->name);
        }
        oc->zero_seg.push_back(s);
    });
    if (oc->zero.stage == 2) {
        oc->zero_gacc.assign((size_t) (hi - lo), 0.0f);
    }
}

// the host copy of the flat window [g0, g0+n) of the parameters (src = parameters) or of the full gradient tensors (src = grads, null entries are zeros)
static void ggml_opt_zero_read(const ggml_opt_context * oc, const std::vector<struct ggml_tensor *> & src, int64_t g0, int64_t n, float * buf) {
    ggml_opt_zero_pieces(oc, g0, g0 + n, [&](int p, int64_t e0, int64_t pos, int64_t cnt) {
        if (src[p]) {
            ggml_opt_zero_get_f32(src[p], e0, cnt, buf + pos);
        } else {
            std::fill(buf + pos, buf + pos + cnt, 0.0f);
        }
    });
}

// reduce-scatter the full gradients (accs: the accumulators; or the gradient nodes of the just finished micro-batch) into `own` (the owned range, += when add)
static bool ggml_opt_zero_scatter(ggml_opt_context_t oc, const std::vector<struct ggml_tensor *> & full, std::vector<float> & own, bool add) {
    const int64_t total = oc->zero_off.back(), lo = ggml_opt_zero_lo(oc), hi = ggml_opt_zero_hi(oc), W = ggml_opt_zero_window(oc);
    std::vector<float> in((size_t) std::min(W, std::max<int64_t>(total, 1))), out(in.size());
    for (int64_t g0 = 0; g0 < total; g0 += W) {
        const int64_t n = std::min(W, total - g0);
        ggml_opt_zero_read(oc, full, g0, n, in.data());
        if (!oc->zero.reduce_scatter(in.data(), g0, n, oc->zero_bounds.data(), out.data(), oc->zero.ud)) {
            return false;
        }
        const int64_t a = std::max(lo, g0), b = std::min(hi, g0 + n);
        for (int64_t k = 0; k < b - a; ++k) {
            if (add) { own[(size_t) (a - lo + k)] += out[(size_t) k]; } else { own[(size_t) (a - lo + k)] = out[(size_t) k]; }
        }
    }
    return true;
}

// stage 2: called after every micro-batch compute
static bool ggml_opt_zero_accumulate(ggml_opt_context_t oc) {
    return ggml_opt_zero_scatter(oc, oc->zero_grad_nodes, oc->zero_gacc, /*add =*/ true);
}

// dp_reduce: the owned gradient is complete after this (stage 1: reduce-scatter of the accumulators), then the global norm, the clip and the upload
static bool ggml_opt_zero_reduce(struct ggml_tensor * const *, int, void * ud) {
    ggml_opt_context_t oc = (ggml_opt_context_t) ud;
    const int64_t lo = ggml_opt_zero_lo(oc), hi = ggml_opt_zero_hi(oc);
    std::vector<float> stage1_own;
    std::vector<float> & own = oc->zero.stage == 2 ? oc->zero_gacc : stage1_own;
    if (oc->zero.stage == 1) {
        stage1_own.assign((size_t) (hi - lo), 0.0f);
        if (!ggml_opt_zero_scatter(oc, oc->zero_gen_accs, own, /*add =*/ false)) {
            return false;
        }
    }
    double sq = 0.0;
    for (float x : own) {
        sq += (double) x * (double) x;
    }
    if (!oc->zero.all_sum(&sq, 1, oc->zero.ud)) {
        return false;
    }
    const float norm = (float) std::sqrt(sq);
    oc->zero_grad_norm = norm;
    if (oc->max_grad_norm > 0.0f) {
        const float clamped = std::min(std::max(norm, 1e-6f), 1e10f);
        const float coeff   = std::min(std::max(oc->max_grad_norm / clamped, 0.0f), 1.0f);
        for (float & x : own) {
            x *= coeff;
        }
    }
    for (auto & s : oc->zero_seg) {
        ggml_backend_tensor_set(s.g, own.data() + (s.g0 - lo), 0, ggml_nbytes(s.g));
    }
    if (oc->zero.stage == 2) {
        std::fill(oc->zero_gacc.begin(), oc->zero_gacc.end(), 0.0f);
    }
    return true;
}

// All-gather owned parameter segments across ZeRO ranks into the replicated zero_params tensors.
static bool ggml_opt_zero_allgather_params(ggml_opt_context_t oc) {
    if (!oc->zero.all_gather || oc->zero_off.empty()) {
        return true;
    }
    const int64_t total = oc->zero_off.back(), lo = ggml_opt_zero_lo(oc), hi = ggml_opt_zero_hi(oc), W = ggml_opt_zero_window(oc);
    std::vector<float> buf((size_t) std::min(W, std::max<int64_t>(total, 1)));
    for (int64_t g0 = 0; g0 < total; g0 += W) {
        const int64_t n = std::min(W, total - g0);
        const int64_t a = std::max(lo, g0), b = std::min(hi, g0 + n);   // the owned part of the window (may be empty)
        ggml_opt_zero_read(oc, oc->zero_params, a, std::max<int64_t>(b - a, 0), buf.data() + (a - g0));
        if (!oc->zero.all_gather(buf.data(), g0, n, oc->zero_bounds.data(), oc->zero.ud)) {
            return false;
        }
        const int64_t left_end = std::min(g0 + n, std::max(lo, g0)), right_beg = std::max(g0, std::min(hi, g0 + n));
        auto put = [&](int64_t x, int64_t y) {
            ggml_opt_zero_pieces(oc, x, y, [&](int p, int64_t e0, int64_t pos, int64_t cnt) {
                ggml_opt_zero_set_f32(oc->zero_params[p], e0, cnt, buf.data() + (x - g0) + pos);
            });
        };
        put(g0, left_end);
        put(right_beg, g0 + n);
    }
    return true;
}

// dp_post_step: all-gather the updated parameters, then the caller's hook
static bool ggml_opt_zero_post(struct ggml_tensor * const *, int, void * ud) {
    ggml_opt_context_t oc = (ggml_opt_context_t) ud;
    if (!ggml_opt_zero_allgather_params(oc)) {
        return false;
    }
    if (oc->zero.post_step) {
        return oc->zero.post_step(oc->zero_params.data(), (int) oc->zero_params.size(), oc->zero.ud);
    }
    return true;
}

// seed the F32 master copies of the owned segments from the (BF16 / F16) parameters
static void ggml_opt_zero_sync_master(ggml_opt_context_t oc) {
    for (auto & s : oc->zero_seg) {
        if (!s.ex.master) continue;
        std::vector<float> f((size_t) (s.hi - s.lo));
        ggml_opt_zero_get_f32(oc->zero_params[s.param], s.lo, s.hi - s.lo, f.data());
        ggml_backend_tensor_set(s.ex.master, f.data(), 0, f.size() * sizeof(float));
    }
    oc->master_dirty = false;
}

// ---- the owned slices of the optimizer state (checkpoints) ------------------------------------------------------------------------------------------
static void ggml_opt_zero_add_slices(ggml_opt_context_t oc, const std::string & name, const struct ggml_tensor * full_param, const int64_t seg_ne[4], int64_t lo, int64_t hi,
                                     const struct ggml_opt_context::ex_state & ex, struct ggml_tensor * m, struct ggml_tensor * v) {
    const int rule = ggml_opt_ex_rule(oc->optimizer);
    auto add = [&](const char * key, int r, int k, enum ggml_type type, int64_t full_numel, struct ggml_tensor * t) {
        int64_t a, b;
        if (!t || !ggml_opt_zero_state_range(r, full_param->ne, r >= 0 ? ggml_opt_ex_block(oc, r) : oc->q8_block, k, lo, hi, &a, &b) || b - a != ggml_nelements(t) || b <= a) {
            return;   // (a range that does not map to state, e.g. under a test hook that cuts through a block)
        }
        oc->zero_slices.push_back({ name, key, type, full_numel, a, b - a, t });
    };
    if (m) add("m", -1, 0, GGML_TYPE_F32, ggml_nelements(full_param), m);
    if (v) add("v", -1, 1, GGML_TYPE_F32, ggml_nelements(full_param), v);
    enum ggml_type types[4]; int64_t nn[4];
    const int ns = ggml_opt_step_ex_state_layout(rule, full_param->ne, ggml_opt_ex_block(oc, rule), types, nn);
    for (int k = 0; k < 4; ++k) {
        if (ex.st[k] && k < ns) add(ggml_opt_ex_key(rule, k), rule, k, types[k], nn[k], ex.st[k]);
    }
    if (ex.master) add("master", -1, 0, GGML_TYPE_F32, ggml_nelements(full_param), ex.master);
    (void) seg_ne;
}

static void ggml_opt_zero_build_slices(ggml_opt_context_t oc) {
    if (oc->zero_slices_ready) return;
    oc->zero_slices.clear();
    if (oc->zero_on) {
        for (auto & s : oc->zero_seg) {
            ggml_opt_zero_add_slices(oc, ggml_opt_zero_name(oc->zero_params[s.param], s.param), oc->zero_params[s.param], s.ne, s.lo, s.hi, s.ex, s.m, s.v);
        }
    } else if (oc->zero3_on) {
        for (auto & e : oc->zero3) {
            if (e->hi <= e->lo) continue;
            ggml_opt_context::ex_state ex; struct ggml_tensor * m = nullptr, * v = nullptr;
            auto it = oc->ex_map.find(e->shard);
            if (it != oc->ex_map.end()) ex = it->second;
            auto im = oc->grad_m_map.find(e->shard); if (im != oc->grad_m_map.end()) m = im->second;
            auto iv = oc->grad_v_map.find(e->shard); if (iv != oc->grad_v_map.end()) v = iv->second;
            // the canonical shape is the full parameter's: a throwaway descriptor carries it
            struct ggml_tensor full = {};
            full.type = e->type; memcpy(full.ne, e->ne, sizeof(full.ne));
            ggml_opt_zero_add_slices(oc, e->name, &full, e->sne, e->lo, e->hi, ex, m, v);
        }
    }
    oc->zero_slices_ready = true;
}

// take from the staged checkpoint slices what this rank owns; false (and nothing applied) when a slice is not covered
static bool ggml_opt_zero_apply_staged(ggml_opt_context_t oc, std::string * why) {
    ggml_opt_zero_build_slices(oc);
    struct hit { const ggml_opt_context::zero_slice * sl; const ggml_opt_context::zero_staged * st; };
    std::vector<hit> hits;
    bool any_master = false;
    for (const auto & sl : oc->zero_slices) {
        const ggml_opt_context::zero_staged * found = nullptr;
        for (const auto & st : oc->zero_stage_list) {
            if (st.param == sl.param && st.key == sl.key && st.type == sl.type && st.full_numel == sl.full_numel && st.off <= sl.off && sl.off + sl.count <= st.off + st.count) { found = &st; break; }
        }
        if (sl.key == "master") any_master = true;
        if (!found) {
            if (why) *why = "the optimizer state has no slice [" + std::to_string(sl.off) + ", " + std::to_string(sl.off + sl.count) + ") of '" + sl.key + "' of parameter " + sl.param +
                            " (a state of another optimizer, parameter set or quantization block, or a sharded state of another partition)";
            return false;
        }
        hits.push_back({ &sl, found });
    }
    for (const auto & h : hits) {
        const size_t ts = ggml_type_size(h.sl->type);
        ggml_backend_tensor_set(h.sl->t, h.st->data.data() + (size_t) (h.sl->off - h.st->off) * ts, 0, (size_t) h.sl->count * ts);
    }
    if (any_master) {
        oc->master_dirty = false;   // the loaded master copies are the exact weights: do not re-seed them from the rounded parameters
    }
    oc->iter = oc->zero_commit_iter;
    oc->zero_stage_list.clear();
    oc->zero_stage_list.shrink_to_fit();
    oc->zero_commit_pending = false;
    return true;
}

// the step graph over the owned segments (the ZeRO counterpart of ggml_opt_build_dp_step)
static void ggml_opt_build_zero_step(ggml_opt_context_t opt_ctx) {
    GGML_ASSERT(opt_ctx->build_type_alloc == GGML_OPT_BUILD_TYPE_OPT);
    opt_ctx->gb_opt = opt_ctx->gb_grad;
    if (!opt_ctx->static_allocated) {
        ggml_opt_alloc_static(opt_ctx);
        ggml_graph_reset(opt_ctx->gb_grad);
    }
    if (opt_ctx->gb_step || opt_ctx->zero_seg.empty()) {
        if (opt_ctx->zero_seg.empty() && opt_ctx->zero_commit_pending) {   // nothing owned: nothing to apply
            opt_ctx->iter = opt_ctx->zero_commit_iter; opt_ctx->zero_stage_list.clear(); opt_ctx->zero_commit_pending = false;
        }
        return;
    }
    ggml_opt_ensure_pars(opt_ctx);
    if (!opt_ctx->buf_cpu) {
        opt_ctx->buf_cpu = ggml_backend_alloc_ctx_tensors_from_buft(opt_ctx->ctx_cpu, ggml_opt_step_input_buft(opt_ctx));
    }
    const size_t n_seg      = opt_ctx->zero_seg.size();
    const size_t graph_size = 16 + 8*n_seg;
    struct ggml_init_params params = {
        /*.mem_size   =*/ 2*graph_size*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, /*grads =*/ true),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    opt_ctx->ctx_step = ggml_init(params);
    struct ggml_context * ctx = opt_ctx->ctx_step;
    opt_ctx->gb_step = ggml_new_graph_custom(ctx, graph_size, /*grads =*/ true);
    for (size_t k = n_seg; k-- > 0;) {
        auto & s = opt_ctx->zero_seg[k];
        struct ggml_tensor * param = opt_ctx->zero_params[s.param];
        const size_t ts = ggml_type_size(param->type);
        s.view = ggml_view_4d(ctx, param, s.ne[0], s.ne[1], s.ne[2], s.ne[3], s.ne[0]*ts, s.ne[0]*s.ne[1]*ts, s.ne[0]*s.ne[1]*s.ne[2]*ts, (size_t) s.lo * ts);
        s.view->flags |= GGML_TENSOR_FLAG_PARAM;   // ggml_set_param refuses views; the step op wants the flag on its target
        ggml_opt_step_state st;
        st.m = s.m; st.v = s.v; st.ex = s.ex;
        struct ggml_tensor * opt_step = ggml_opt_build_step(opt_ctx, ctx, s.view, s.g, st, opt_ctx->opt_step_params, opt_ctx->opt_step_pars_ex, param->name, s.lo);
        ggml_format_name(opt_step, "zero %s step for %s", ggml_opt_optimizer_name(opt_ctx->optimizer), param->name);
        ggml_build_forward_expand(opt_ctx->gb_step, opt_step);
    }
    const int n_backends = ggml_backend_sched_get_n_backends(opt_ctx->backend_sched);
    std::vector<ggml_backend_t> backends(n_backends);
    for (int b = 0; b < n_backends; ++b) {
        backends[b] = ggml_backend_sched_get_backend(opt_ctx->backend_sched, b);
    }
    opt_ctx->sched_step = ggml_backend_sched_new(backends.data(), nullptr, n_backends, graph_size, /*parallel =*/ false, /*op_offload =*/ false);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(opt_ctx->sched_step, opt_ctx->gb_step) && "ggml_opt zero: cannot allocate the optimizer step graph");
    ggml_graph_reset(opt_ctx->gb_step);   // zero the optimizer state
    if (opt_ctx->zero_commit_pending) {
        std::string why;
        if (!ggml_opt_zero_apply_staged(opt_ctx, &why)) {
            fprintf(stderr, "ggml_opt zero: the optimizer state given does not cover this rank (%s): the context is finished\n", why.c_str());
            opt_ctx->last_compute_status = GGML_STATUS_FAILED;
        }
    }
}

void ggml_opt_set_zero(ggml_opt_context_t opt_ctx, const struct ggml_opt_zero_comm * comm) {
    GGML_ASSERT(!opt_ctx->static_graphs && "ggml_opt_set_zero: static graphs are built inside ggml_opt_init; use ggml_opt_prepare_alloc");
    GGML_ASSERT(!opt_ctx->static_allocated && opt_ctx->gb_opt == nullptr && "ggml_opt_set_zero: must be called before the first ggml_opt_alloc");
    GGML_ASSERT(!opt_ctx->dp_reduce && !opt_ctx->grad_sync && "ggml_opt_set_zero: exclusive with data parallelism (ggml_opt_set_data_parallel) and tensor parallelism");
    GGML_ASSERT(comm && comm->stage >= 1 && comm->stage <= 3 && "ggml_opt_set_zero: stage 1, 2 or 3");
    GGML_ASSERT(comm->world >= 1 && comm->rank >= 0 && comm->rank < comm->world);
    GGML_ASSERT(comm->reduce_scatter && comm->all_gather && comm->all_sum);
    // a matrix rule (MeqMuon / NorMuon) orthogonalises WHOLE matrices: a shard cuts them and would step a different algorithm. One owner per
    // matrix is not implemented, so the combination is refused instead of run wrong (docs/littlebit/qat.md, "Native trainer")
    GGML_ASSERT(opt_ctx->param_optimizer.empty() && opt_ctx->optimizer != GGML_OPT_OPTIMIZER_TYPE_MEQMUON && opt_ctx->optimizer != GGML_OPT_OPTIMIZER_TYPE_NORMUON
            && opt_ctx->optimizer != GGML_OPT_OPTIMIZER_TYPE_RESQADAM
            && "ggml_opt_set_zero: the matrix optimizers (meqmuon, normuon, resqadam) are not supported with ZeRO sharding");
    opt_ctx->zero = *comm;
    if (comm->stage == 3) {
        opt_ctx->zero3_on = true;
        ggml_opt_zero3_install(opt_ctx);
        return;
    }
    opt_ctx->zero_on      = true;
    opt_ctx->dp_reduce    = ggml_opt_zero_reduce;
    opt_ctx->dp_post_step = ggml_opt_zero_post;
    opt_ctx->dp_ud        = opt_ctx;
}

bool ggml_opt_zero_get_stats(ggml_opt_context_t oc, struct ggml_opt_zero_stats * st) {
    if (!oc->zero_on && !oc->zero3_on) {
        return false;
    }
    *st = {};
    st->stage = oc->zero.stage; st->rank = oc->zero.rank; st->world = oc->zero.world;
    st->iter = oc->iter;
    if (oc->zero3_on) {
        if (!oc->static_allocated) {   // not built yet: the optimizer state does not exist
            st->total_elems = st->lo = st->hi = -1;
            return true;
        }
        for (const auto & e : oc->zero3) {
            st->total_elems += e->numel;
            if (e->hi > e->lo) {
                st->hi += e->hi - e->lo;
                st->param_bytes += ggml_nbytes(e->shard);
                if (e->shard->buffer && !ggml_backend_buffer_is_host(e->shard->buffer)) st->param_bytes_device += ggml_nbytes(e->shard);
                auto acc = oc->grad_acc_map.find(e->shard);
                if (acc != oc->grad_acc_map.end() && acc->second) st->grad_persistent += ggml_nbytes(acc->second);
                st->state_bytes += ggml_opt_param_state_bytes(oc, e->shard);
            }
        }
        if (oc->gb_grad) {   // liveness of the gathered tensors over the backward graph's order (the allocator frees a tensor after its last reader)
            const struct ggml_cgraph * g = oc->gb_grad;
            std::map<const struct ggml_tensor *, int> last, first;
            std::map<const struct ggml_tensor *, size_t> bytes;
            auto root = [&](const struct ggml_tensor * t) { while (t && t->view_src) t = t->view_src; return t; };
            auto is_gather = [](const struct ggml_tensor * t) {
                if (!t || t->op != GGML_OP_CUSTOM) return false;
                struct ggml_custom_op_params cp; memcpy(&cp, t->op_params, sizeof cp);
                return cp.fun == zero3_gather_cb;
            };
            for (int i = 0; i < g->n_nodes; ++i) {
                const struct ggml_tensor * n = g->nodes[i];
                if (is_gather(n)) { first[n] = i; last[n] = i; bytes[n] = ggml_nbytes(n); }
                for (int k = 0; k < GGML_MAX_SRC; ++k) {
                    const struct ggml_tensor * r = root(n->src[k]);
                    if (r && is_gather(r)) last[r] = std::max(last[r], i);
                }
                if (n->view_src) { const struct ggml_tensor * r = root(n); if (r && is_gather(r)) last[r] = std::max(last[r], i); }
            }
            size_t peak = 0;
            for (int i = 0; i < g->n_nodes; ++i) {
                size_t live = 0;
                for (const auto & f : first) if (f.second <= i && i <= last[f.first]) live += bytes[f.first];
                peak = std::max(peak, live);
            }
            for (const auto & b : bytes) st->gather_all_bytes += b.second;
            st->gather_peak_bytes = peak;
        }
        st->grad_norm = oc->grad_clip_global_norm ? ggml_opt_grad_norm(oc) : NAN;
        return true;
    }
    if (oc->zero_bounds.empty()) {   // not built yet: the sizes are not known
        st->total_elems = st->lo = st->hi = -1;
        return true;
    }
    st->total_elems = oc->zero_off.back();
    st->lo = ggml_opt_zero_lo(oc); st->hi = ggml_opt_zero_hi(oc);
    for (const auto & s : oc->zero_seg) {
        st->grad_step_bytes += ggml_nbytes(s.g);
        for (const struct ggml_tensor * t : { s.m, s.v, s.ex.st[0], s.ex.st[1], s.ex.st[2], s.ex.st[3], s.ex.master }) {
            if (t) st->state_bytes += ggml_nbytes(t);
        }
    }
    for (const struct ggml_tensor * p : oc->zero_params) {
        st->param_bytes += ggml_nbytes(p);
    }
    for (const struct ggml_tensor * a : oc->zero_gen_accs) {
        st->grad_persistent += a ? ggml_nbytes(a) : 0;
    }
    st->grad_persistent += oc->zero_gacc.size() * sizeof(float);
    st->iter      = oc->iter;
    st->grad_norm = oc->zero_grad_norm;
    return true;
}

int ggml_opt_zero_slice_count(ggml_opt_context_t oc) {
    if (!(oc->zero_on || oc->zero3_on) || !oc->static_allocated) return 0;
    ggml_opt_zero_build_slices(oc);
    return (int) oc->zero_slices.size();
}

bool ggml_opt_zero_slice_info(ggml_opt_context_t oc, int index, struct ggml_opt_zero_slice * info) {
    if (index < 0 || index >= ggml_opt_zero_slice_count(oc)) return false;
    const auto & s = oc->zero_slices[(size_t) index];
    info->param = s.param.c_str(); info->key = s.key.c_str(); info->type = s.type;
    info->full_numel = s.full_numel; info->off = s.off; info->count = s.count;
    return true;
}

bool ggml_opt_zero_slice_read(ggml_opt_context_t oc, int index, void * dst) {
    if (index < 0 || index >= ggml_opt_zero_slice_count(oc)) return false;
    const auto & s = oc->zero_slices[(size_t) index];
    ggml_backend_tensor_get(s.t, dst, 0, (size_t) s.count * ggml_type_size(s.type));
    return true;
}

bool ggml_opt_zero_stage_state(ggml_opt_context_t oc, const char * param, const char * key, enum ggml_type type, int64_t full_numel, int64_t off, int64_t count, const void * data) {
    if (!(oc->zero_on || oc->zero3_on) || count < 0 || off < 0 || off + count > full_numel) return false;
    ggml_opt_context::zero_staged st;
    st.param = param; st.key = key; st.type = type; st.full_numel = full_numel; st.off = off; st.count = count;
    const size_t nb = (size_t) count * ggml_type_size(type);
    st.data.assign((const uint8_t *) data, (const uint8_t *) data + nb);
    oc->zero_stage_list.push_back(std::move(st));
    return true;
}

bool ggml_opt_zero_commit_state(ggml_opt_context_t oc, int64_t iter) {
    if (!(oc->zero_on || oc->zero3_on)) return false;
    oc->zero_commit_pending = true;
    oc->zero_commit_iter    = iter;
    if (!oc->static_allocated) {
        return true;   // the state does not exist yet: it is applied when the optimizer is built (a state that does not fit finishes the context there)
    }
    std::string why;
    if (!ggml_opt_zero_apply_staged(oc, &why)) {
        fprintf(stderr, "ggml_opt zero: %s\n", why.c_str());
        oc->zero_stage_list.clear(); oc->zero_commit_pending = false;
        return false;
    }
    return true;
}

// ====== ZeRO stage 3: parameter sharding ======
//
// The graph never reads a trainable parameter directly. For every parameter W the builder calls ggml_opt_zero_param(W), which returns a GATHER node: a
// custom op (CPU backend, the same way the tensor- and expert-parallel comm ops run) whose output is a full-size tensor made by all-gathering the
// shards, and whose only source is this rank's SHARD of W: a leaf trained by the ordinary optimizer machinery (gradient accumulator, state, master copy,
// step, clipping), just smaller. The gather node is an ordinary graph node, so the allocator frees it after its last use; no pointer to it survives.
//
//  * forward: the node produced by ggml_opt_zero_param(W). Its last forward use ends its life.
//  * backward: ggml_opt_build re-gathers (a second node, inserted before the first backward node that reads the parameter) and points the backward
//    nodes at that one, so the full parameter is not alive from the forward to the backward pass; it is alive around each layer that reads it.
//  * the gradient of the gathered tensor is reduce-scattered by the registered backward of the gather op straight into a shard-shaped tensor, which
//    ggml accumulates into the shard's gradient accumulator: the full gradient of a parameter lives only until its reduce-scatter.
//  * the global gradient norm is the all-sum of the shards' (ggml_opt_params.grad_sync / norm_sync hooks, as tensor parallelism uses them).
// A failed collective cannot return a status from a custom op: the node leaves zeros, the context records the failure and ggml_opt_eval finishes the
// context after the compute (a broken group fails the next collective at once everywhere: nothing hangs).

static void ggml_opt_zero3_fail(ggml_opt_context * oc, const char * what) {
    if (!oc->zero3_failed) {
        fprintf(stderr, "ggml_opt zero3: %s failed\n", what);
    }
    oc->zero3_failed = true;
}

// The collectives themselves, shared by the in-place path (the compute thread, inside the custom op) and the prefetch worker.
// gather: the shard (a host copy of this rank's slice) -> the full tensor, in `out` (ggml_nbytes of the parameter)
static bool zero3_gather_run(ggml_opt_context::zero3_param * e, const uint8_t * shard, uint8_t * out) {
    ggml_opt_context * oc = e->oc;
    if (g_zero_mutate == 7) {   // TEST: this rank dies in its Nth gather (N from LLAMA_ZERO3_KILL_AT), mid-prefetch when the executor runs it
        static int count = 0;
        const char * k = getenv("LLAMA_ZERO3_KILL_AT");
        if (k && oc->zero.rank == 1 && ++count == atoi(k)) _Exit(137);
    }
    const size_t ts = ggml_type_size(e->type);
    const int64_t W = oc->zero.window_floats > 0 ? oc->zero.window_floats : (int64_t) 4 << 20;
    std::vector<float> buf((size_t) std::min(W, std::max<int64_t>(e->numel, 1)));
    for (int64_t g0 = 0; g0 < e->numel; g0 += W) {
        const int64_t n = std::min(W, e->numel - g0);
        const int64_t a = std::max(e->lo, g0), b = std::min(e->hi, g0 + n);
        if (b > a) {   // the owned part of this window, from the shard
            if (e->type == GGML_TYPE_F32) memcpy(buf.data() + (a - g0), (const float *) shard + (a - e->lo), (size_t) (b - a) * sizeof(float));
            else ggml_get_type_traits(e->type)->to_float(shard + (size_t) (a - e->lo) * ts, buf.data() + (a - g0), b - a);
        }
        if (!oc->zero.all_gather(buf.data(), g0, n, e->bounds.data(), oc->zero.ud)) return false;
        if (e->type == GGML_TYPE_F32) memcpy((float *) out + g0, buf.data(), (size_t) n * sizeof(float));
        else ggml_get_type_traits(e->type)->from_float_ref(buf.data(), out + (size_t) g0 * ts, n);
    }
    return true;
}

// reduce-scatter: the full gradient (F32) -> the mean over the ranks of this rank's shard, in `dst` (shard shaped, F32)
static bool zero3_rs_run(ggml_opt_context::zero3_param * e, const float * grad, float * dst) {
    ggml_opt_context * oc = e->oc;
    const int64_t W = oc->zero.window_floats > 0 ? oc->zero.window_floats : (int64_t) 4 << 20;
    std::vector<float> out((size_t) std::min(W, std::max<int64_t>(e->numel, 1)));
    for (int64_t g0 = 0; g0 < e->numel; g0 += W) {
        const int64_t n = std::min(W, e->numel - g0);
        if (!oc->zero.reduce_scatter(grad + g0, g0, n, e->bounds.data(), out.data(), oc->zero.ud)) return false;
        const int64_t a = std::max(e->lo, g0), b = std::min(e->hi, g0 + n);
        if (b > a) memcpy(dst + (a - e->lo), out.data(), (size_t) (b - a) * sizeof(float));
    }
    return true;
}

static void zero3_rs_cb(struct ggml_tensor * dst, int ith, int, void * ud);
static bool zero3_pf_gather(struct ggml_tensor * dst, ggml_opt_context::zero3_param * e);
static bool zero3_pf_rs(struct ggml_tensor * dst, ggml_opt_context::zero3_param * e);

static void zero3_gather_cb(struct ggml_tensor * dst, int ith, int, void * ud) {
    if (ith != 0) return;
    auto * e = (ggml_opt_context::zero3_param *) ud;
    ggml_opt_context * oc = e->oc;
    const struct ggml_tensor * src = dst->src[0];
    if (oc->zero3_failed) { memset(dst->data, 0, ggml_nbytes(dst)); return; }
    const bool pf_served = oc->pf && zero3_pf_gather(dst, e);   // the prefetch executor ran (or is running) this collective: consume its result
    if (g_zero_mutate == 4 && !e->stale.empty()) {   // test hook: the gathered tensor of the first use is served again after the update
        memcpy(dst->data, e->stale.data(), e->stale.size());
        return;
    }
    if (!pf_served) {
        if (!zero3_gather_run(e, (const uint8_t *) src->data, (uint8_t *) dst->data)) {
            ggml_opt_zero3_fail(oc, "parameter all-gather");
            memset(dst->data, 0, ggml_nbytes(dst));
            return;
        }
    }
    if (g_zero_mutate == 4) {
        e->stale.assign((const uint8_t *) dst->data, (const uint8_t *) dst->data + ggml_nbytes(dst));
    }
}

// the full gradient (F32, contiguous) -> the mean over the ranks of this rank's shard
static void zero3_rs_cb(struct ggml_tensor * dst, int ith, int, void * ud) {
    if (ith != 0) return;
    auto * e = (ggml_opt_context::zero3_param *) ud;
    ggml_opt_context * oc = e->oc;
    const struct ggml_tensor * src = dst->src[0];
    memset(dst->data, 0, ggml_nbytes(dst));
    if (oc->zero3_failed) return;
    if (oc->pf && zero3_pf_rs(dst, e)) return;
    if (!zero3_rs_run(e, (const float *) src->data, (float *) dst->data)) ggml_opt_zero3_fail(oc, "gradient reduce-scatter");
}

// ---- the prefetching collective executor -------------------------------------------------------------------------------------------------
// ONE worker thread runs every collective of the graph (gather, re-gather, reduce-scatter) in the graph's node order, which is the same on every rank. A gather needs
// nothing from the compute (the shard is fixed while a graph runs), so the worker may run it before the compute asks; the compute thread then finds the result staged.
// A reduce-scatter needs the gradient: the compute thread posts it and waits (the worker is blocked on that entry, so nothing after it runs early: the order of the
// collectives on the wire never depends on timing). At most pf_depth gather results wait unconsumed in staging, within pf_cap_bytes.
struct zero3_pf {
    struct entry {
        struct ggml_tensor * node = nullptr;
        ggml_opt_context::zero3_param * e = nullptr;
        bool rs = false, ready = false, posted = false, done = false, ok = true;
        std::vector<uint8_t> staged;
        const float * in = nullptr;
        float * out = nullptr;
    };
    ggml_opt_context * oc = nullptr;
    std::thread th;
    std::mutex mu;
    std::condition_variable cv;
    std::vector<entry> plan;
    std::map<const struct ggml_tensor *, size_t> idx;
    size_t next = 0;
    int    staged_n = 0;
    size_t staged_bytes = 0;
    bool   armed = false, stop = false, cancel = false, busy = false, failed = false;
    int64_t wait_ns = 0, comm_ns = 0, gathers = 0, hits = 0, staged_peak = 0;

    static int64_t now_ns() { return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

    bool can_run_locked() const {
        if (!armed || cancel || next >= plan.size()) return false;
        const entry & en = plan[next];
        if (en.rs) return true;   // runs when posted (the worker waits on it below)
        const size_t nb = (size_t) ggml_nbytes(en.node);
        if (staged_n >= std::max(1, oc->pf_depth)) return false;
        return oc->pf_cap_bytes == 0 || staged_n == 0 || staged_bytes + nb <= oc->pf_cap_bytes;
    }

    void worker() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv.wait(lk, [&] { return stop || can_run_locked(); });
            if (stop) return;
            const size_t i = next;
            entry & en = plan[i];
            busy = true;
            if (en.rs) {
                cv.wait(lk, [&] { return stop || cancel || en.posted; });
                if (stop || cancel) { busy = false; cv.notify_all(); continue; }
                const bool skip = failed;
                lk.unlock();
                const int64_t t0 = now_ns();
                const bool ok = skip ? false : zero3_rs_run(en.e, en.in, en.out);
                const int64_t dt = now_ns() - t0;
                lk.lock();
                comm_ns += skip ? 0 : dt;
                en.ok = ok; en.done = true; if (!ok) failed = true;
                next = i + 1;
            } else {
                const bool skip = failed;
                const size_t nb = (size_t) ggml_nbytes(en.node);
                lk.unlock();
                const int64_t t0 = now_ns();
                std::vector<uint8_t> shard((size_t) std::max<int64_t>(en.e->hi - en.e->lo, 0) * ggml_type_size(en.e->type));
                std::vector<uint8_t> out;
                bool ok = !skip;
                if (ok) {
                    if (!shard.empty()) ggml_backend_tensor_get(en.e->shard, shard.data(), 0, shard.size());
                    out.resize(nb);
                    ok = zero3_gather_run(en.e, shard.data(), out.data());
                }
                const int64_t dt = now_ns() - t0;
                lk.lock();
                comm_ns += skip ? 0 : dt;
                en.ok = ok; en.ready = true; if (!ok) failed = true;
                if (ok) { en.staged = std::move(out); }
                staged_n++; staged_bytes += nb;
                staged_peak = std::max<int64_t>(staged_peak, (int64_t) staged_bytes);
                next = i + 1;
            }
            busy = false;
            cv.notify_all();
        }
    }
};

static bool zero3_pf_gather(struct ggml_tensor * dst, ggml_opt_context::zero3_param * e) {
    zero3_pf * pf = e->oc->pf;
    std::unique_lock<std::mutex> lk(pf->mu);
    if (!pf->armed) return false;
    auto it = pf->idx.find(dst);
    if (it == pf->idx.end()) return false;
    zero3_pf::entry & en = pf->plan[it->second];
    pf->gathers++;
    if (en.ready) pf->hits++;
    const int64_t t0 = zero3_pf::now_ns();
    pf->cv.wait(lk, [&] { return en.ready || pf->cancel || pf->stop; });
    pf->wait_ns += zero3_pf::now_ns() - t0;
    const size_t nb = (size_t) ggml_nbytes(dst);
    if (en.ready && en.ok) {
        memcpy(dst->data, en.staged.data(), nb);
    } else {
        memset(dst->data, 0, nb);
        if (!e->oc->zero3_failed) ggml_opt_zero3_fail(e->oc, "parameter all-gather");
        e->oc->zero3_failed = true;
    }
    if (en.ready) { pf->staged_n--; pf->staged_bytes -= nb; }
    std::vector<uint8_t>().swap(en.staged);
    pf->cv.notify_all();
    return true;
}

static bool zero3_pf_rs(struct ggml_tensor * dst, ggml_opt_context::zero3_param * e) {
    zero3_pf * pf = e->oc->pf;
    std::unique_lock<std::mutex> lk(pf->mu);
    if (!pf->armed) return false;
    auto it = pf->idx.find(dst);
    if (it == pf->idx.end()) return false;
    zero3_pf::entry & en = pf->plan[it->second];
    en.in = (const float *) dst->src[0]->data; en.out = (float *) dst->data; en.posted = true;
    pf->cv.notify_all();
    const int64_t t0 = zero3_pf::now_ns();
    pf->cv.wait(lk, [&] { return en.done || pf->cancel || pf->stop; });
    pf->wait_ns += zero3_pf::now_ns() - t0;
    if (!en.done || !en.ok) ggml_opt_zero3_fail(e->oc, "gradient reduce-scatter");
    return true;
}

// before a graph is computed: the plan is the collectives of the graph in node order
static void zero3_pf_arm(ggml_opt_context_t oc, struct ggml_cgraph * g) {
    if (!oc->zero3_on || oc->pf_depth <= 0 || !g) return;
    if (!oc->pf) { oc->pf = new zero3_pf(); oc->pf->oc = oc; oc->pf->th = std::thread([pf = oc->pf] { pf->worker(); }); }
    zero3_pf * pf = oc->pf;
    std::unique_lock<std::mutex> lk(pf->mu);
    pf->plan.clear(); pf->idx.clear(); pf->next = 0; pf->staged_n = 0; pf->staged_bytes = 0; pf->cancel = false; pf->failed = false;
    pf->plan.reserve((size_t) g->n_nodes);
    for (int i = 0; i < g->n_nodes; ++i) {
        struct ggml_tensor * node = g->nodes[i];
        if (node->op != GGML_OP_CUSTOM) continue;
        struct ggml_custom_op_params cp;
        memcpy(&cp, node->op_params, sizeof(cp));
        if (cp.fun != zero3_gather_cb && cp.fun != zero3_rs_cb) continue;
        pf->plan.emplace_back();
        zero3_pf::entry & en = pf->plan.back();
        en.node = node; en.e = (ggml_opt_context::zero3_param *) cp.userdata; en.rs = cp.fun == zero3_rs_cb;
        pf->idx[node] = pf->plan.size() - 1;
    }
    pf->armed = !pf->plan.empty();
    pf->cv.notify_all();
}

// after the compute (or on cancel): wait for the in-flight collective, drop what is staged
static void zero3_pf_disarm(ggml_opt_context_t oc, bool cancel) {
    zero3_pf * pf = oc->pf;
    if (!pf) return;
    std::unique_lock<std::mutex> lk(pf->mu);
    if (!pf->armed) return;
    if (cancel || pf->next < pf->plan.size()) pf->cancel = true;   // an unfinished plan after a finished compute means the compute failed
    pf->cv.notify_all();
    pf->cv.wait(lk, [&] { return !pf->busy; });
    pf->armed = false;
    pf->plan.clear(); pf->idx.clear(); pf->staged_n = 0; pf->staged_bytes = 0;
}

void ggml_opt_zero_set_shard_placement(ggml_opt_context_t oc, ggml_opt_zero_place_fn fn, void * ud) {
    GGML_ASSERT(oc->zero3_on && "ggml_opt_zero_set_shard_placement needs ggml_opt_set_zero with stage 3");
    GGML_ASSERT(oc->zero3.empty() && "ggml_opt_zero_set_shard_placement: call it before the first graph is built");
    oc->zero3_place = fn;
    oc->zero3_place_ud = ud;
}

void ggml_opt_zero_set_shard_loaded(ggml_opt_context_t oc, ggml_opt_zero_loaded_fn fn) {
    GGML_ASSERT(oc->zero3_on && "ggml_opt_zero_set_shard_loaded needs ggml_opt_set_zero with stage 3");
    oc->zero3_loaded = fn;
}

void ggml_opt_zero_set_prefetch(ggml_opt_context_t oc, int depth, size_t max_staged_bytes) {
    oc->pf_depth = depth < 0 ? 0 : depth;
    oc->pf_cap_bytes = max_staged_bytes;
}

void ggml_opt_zero_prefetch_cancel(ggml_opt_context_t oc) { zero3_pf_disarm(oc, true); }

bool ggml_opt_zero_prefetch_stats(ggml_opt_context_t oc, struct ggml_opt_zero_pf_stats * st) {
    if (!oc->pf) { *st = {}; return oc->pf_depth > 0; }
    zero3_pf * pf = oc->pf;
    std::lock_guard<std::mutex> lk(pf->mu);
    st->gathers = pf->gathers; st->prefetched = pf->hits; st->wait_ns = pf->wait_ns; st->comm_ns = pf->comm_ns; st->staged_peak_bytes = pf->staged_peak;
    st->overlap_ns = std::max<int64_t>(0, pf->comm_ns - pf->wait_ns);
    return true;
}

static void zero3_pf_free(ggml_opt_context_t oc) {
    if (!oc->pf) return;
    zero3_pf_disarm(oc, true);
    { std::lock_guard<std::mutex> lk(oc->pf->mu); oc->pf->stop = true; oc->pf->cv.notify_all(); }
    oc->pf->th.join();
    delete oc->pf;
    oc->pf = nullptr;
}

static struct ggml_tensor * zero3_gather_bwd(struct ggml_context * ctx, struct ggml_tensor *, struct ggml_tensor * grad, int src_idx, void * ud) {
    if (src_idx != 0) return nullptr;
    auto * e = (ggml_opt_context::zero3_param *) ud;
    if (grad->type != GGML_TYPE_F32) grad = ggml_cast(ctx, grad, GGML_TYPE_F32);
    if (!ggml_is_contiguous(grad))   grad = ggml_cont(ctx, grad);
    struct ggml_tensor * args[1] = { grad };
    struct ggml_tensor * rs = ggml_custom_4d(ctx, GGML_TYPE_F32, e->sne[0], e->sne[1], e->sne[2], e->sne[3], args, 1, zero3_rs_cb, 1, e);
    ggml_format_name(rs, "zero3 reduce-scatter %s", e->name.c_str());
    return rs;
}

static struct ggml_tensor * zero3_make_gather(struct ggml_context * ctx, ggml_opt_context::zero3_param * e, const char * what) {
    struct ggml_tensor * args[1] = { e->shard };
    struct ggml_tensor * g = ggml_custom_4d(ctx, e->type, e->ne[0], e->ne[1], e->ne[2], e->ne[3], args, 1, zero3_gather_cb, 1, e);
    ggml_format_name(g, "zero3 %s %s", what, e->name.c_str());
    return g;
}

// the all-sum of the shards' squared gradient norms (grad_sync / norm_sync hooks)
static void zero3_normsum_cb(struct ggml_tensor * dst, int ith, int, void * ud) {
    if (ith != 0) return;
    ggml_opt_context * oc = (ggml_opt_context *) ud;
    float x = 0.0f;
    memcpy(&x, dst->src[0]->data, sizeof(float));
    double v = x;
    if (oc->zero3_failed || !oc->zero.all_sum(&v, 1, oc->zero.ud)) {
        ggml_opt_zero3_fail(oc, "gradient norm all-sum");
        v = 0.0;
    }
    x = (float) v;
    memcpy(dst->data, &x, sizeof(float));
}
static struct ggml_tensor * zero3_grad_sync(struct ggml_context *, struct ggml_tensor *, struct ggml_tensor * grad, bool * sharded, void *) {
    *sharded = true;   // every parameter is a shard: its squared norm counts once per rank
    return grad;
}
static struct ggml_tensor * zero3_norm_sync(struct ggml_context * ctx, struct ggml_tensor * sq_sum, void * ud) {
    struct ggml_tensor * args[1] = { sq_sum };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, 1, 1, 1, 1, args, 1, zero3_normsum_cb, 1, ud);
}

static void ggml_opt_zero3_install(ggml_opt_context_t oc) {
    oc->grad_sync = zero3_grad_sync;
    oc->norm_sync = zero3_norm_sync;
    oc->sync_ud   = oc;
}

struct ggml_tensor * ggml_opt_zero_param(ggml_opt_context_t oc, struct ggml_context * ctx, struct ggml_tensor * w) {
    GGML_ASSERT(oc->zero3_on && "ggml_opt_zero_param needs ggml_opt_set_zero with stage 3");
    static std::once_flag once;
    std::call_once(once, [] { ggml_custom_op_register_backward(zero3_gather_cb, zero3_gather_bwd); });
    auto it = oc->zero3_by_w.find(w);
    ggml_opt_context::zero3_param * e = it != oc->zero3_by_w.end() ? it->second : nullptr;
    if (!e) {
        GGML_ASSERT(ggml_opt_zero_type_ok(w->type) && "ggml_opt_zero_param: F32, BF16 or F16 parameters only");
        GGML_ASSERT(!w->view_src && ggml_is_contiguous(w) && "ggml_opt_zero_param: a contiguous parameter that is not a view");
        GGML_ASSERT(w->name[0] && "ggml_opt_zero_param: the parameter needs a name (it keys the checkpoints and the rounding salt)");
        for (const auto & o : oc->zero3) { GGML_ASSERT(o->name != w->name && "ggml_opt_zero_param: two parameters with the same name"); }
        oc->zero3.emplace_back(new ggml_opt_context::zero3_param());
        e = oc->zero3.back().get();
        e->oc = oc; e->name = w->name; e->type = w->type; e->numel = ggml_nelements(w);
        memcpy(e->ne, w->ne, sizeof(e->ne));
        const int64_t off[2] = { 0, e->numel }, gran[1] = { ggml_opt_zero_gran(oc, w->ne) };
        e->bounds.assign((size_t) oc->zero.world + 1, 0);
        ggml_opt_zero_bounds_aligned(off, gran, 1, oc->zero.world, e->bounds.data());
        e->lo = e->bounds[(size_t) oc->zero.rank]; e->hi = e->bounds[(size_t) oc->zero.rank + 1];
        if (e->hi > e->lo) ggml_opt_zero_seg_shape(oc, w->ne, e->lo, e->hi, e->sne);
        // the shard: a trained leaf in its own buffer, on the backend of the full parameter (backend 0 when the parameter has no buffer)
        struct ggml_init_params ip = { 2 * ggml_tensor_overhead(), nullptr, true };
        e->ctx = ggml_init(ip);
        e->shard = ggml_new_tensor(e->ctx, e->type, GGML_MAX_DIMS, e->sne);
        ggml_set_name(e->shard, w->name);
        ggml_set_param(e->shard);
        int be = w->buffer ? ggml_opt_param_backend(oc, w) : 0;
        if (oc->zero3_place) {   // shard-at-load: the parameter itself stays host resident (a lazy mapping), only its owned slice goes to the device the placement names
            ggml_backend_t want = oc->zero3_place(w, oc->zero3_place_ud);
            bool found = want == nullptr;   // null = the default placement
            for (int i = 0; want && i < ggml_backend_sched_get_n_backends(oc->backend_sched); ++i) {
                if (ggml_backend_sched_get_backend(oc->backend_sched, i) == want) { be = i; found = true; break; }
            }
            GGML_ASSERT(found && "ggml_opt_zero_param: the shard placement names a backend that is not one of the scheduler's");
        }
        e->buf = ggml_backend_alloc_ctx_tensors(e->ctx, ggml_backend_sched_get_backend(oc->backend_sched, be));
        GGML_ASSERT(e->buf && "ggml_opt_zero_param: cannot allocate the parameter shard");
        ggml_backend_buffer_set_usage(e->buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_clear(e->buf, 0);
        if (w->buffer && e->hi > e->lo) {   // the owned part of the initial value
            const size_t ts = ggml_type_size(e->type);
            std::vector<uint8_t> raw((size_t) (e->hi - e->lo) * ts);
            ggml_backend_tensor_get(w, raw.data(), (size_t) e->lo * ts, raw.size());
            ggml_backend_tensor_set(e->shard, raw.data(), 0, raw.size());
            if (oc->zero3_loaded) oc->zero3_loaded(w, (size_t) e->lo * ts, raw.size(), oc->zero3_place_ud);
        }
        auto st = oc->zero3_staged.find(e->name);
        if (st != oc->zero3_staged.end()) {   // a sharded checkpoint's bytes replace the model's own value
            const auto & sp = st->second;
            if (sp.type != e->type || sp.numel != e->numel || sp.lo != e->lo || sp.hi != e->hi || sp.data.size() != (size_t) (e->hi - e->lo) * ggml_type_size(e->type)) {
                fprintf(stderr, "ggml_opt zero3: the staged shard of '%s' (type %s, elements [%lld, %lld) of %lld) is not the one this rank owns ([%lld, %lld) of %lld)\n", e->name.c_str(),
                        ggml_type_name(sp.type), (long long) sp.lo, (long long) sp.hi, (long long) sp.numel, (long long) e->lo, (long long) e->hi, (long long) e->numel);
                oc->zero3_failed = true;
            } else if (e->hi > e->lo) {
                ggml_backend_tensor_set(e->shard, sp.data.data(), 0, sp.data.size());
            }
            oc->zero3_staged.erase(st);
        }
        oc->zero3_by_w[w] = e;
        oc->zero3_by_shard[e->shard] = e;
        oc->master_dirty = true;
    }
    return zero3_make_gather(ctx, e, "gather");
}

// after ggml_build_backward_expand: point every backward node that reads a gathered parameter at a SECOND gather node placed just before its first use
static void ggml_opt_zero3_regather(ggml_opt_context_t oc, struct ggml_cgraph * gb, int n_fwd) {
    std::map<const struct ggml_tensor *, ggml_opt_context::zero3_param *> fwd;
    for (int i = 0; i < n_fwd; ++i) {
        struct ggml_tensor * node = gb->nodes[i];
        if (node->op != GGML_OP_CUSTOM) continue;
        struct ggml_custom_op_params cp;
        memcpy(&cp, node->op_params, sizeof(cp));
        if (cp.fun == zero3_gather_cb) fwd[node] = (ggml_opt_context::zero3_param *) cp.userdata;
    }
    if (fwd.empty()) return;
    std::map<const struct ggml_tensor *, struct ggml_tensor *> again;
    std::vector<struct ggml_tensor *> order;
    order.reserve((size_t) gb->n_nodes + fwd.size());
    for (int i = 0; i < gb->n_nodes; ++i) {
        struct ggml_tensor * node = gb->nodes[i];
        if (i >= n_fwd) {
            // a view of the gathered tensor (a transpose the backward of a matrix product builds) aliases its memory through view_src, not through src[0]
            auto fv = node->view_src ? fwd.find(node->view_src) : fwd.end();
            if (fv != fwd.end()) {
                struct ggml_tensor *& g2 = again[fv->first];
                if (!g2) {
                    g2 = zero3_make_gather(oc->ctx_compute, fv->second, "regather");
                    order.push_back(g2);
                }
                node->view_src = g2;
            }
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                auto f = node->src[j] ? fwd.find(node->src[j]) : fwd.end();
                if (f == fwd.end()) continue;
                struct ggml_tensor *& g2 = again[f->first];
                if (!g2) {
                    g2 = zero3_make_gather(oc->ctx_compute, f->second, "regather");
                    order.push_back(g2);
                }
                node->src[j] = g2;
            }
        }
        order.push_back(node);
    }
    GGML_ASSERT((int) order.size() <= gb->size && "ggml_opt zero3: the backward graph has no room for the re-gather nodes");
    for (auto & kv : again) {
        kv.second->flags |= GGML_TENSOR_FLAG_COMPUTE;   // a node without it is skipped by the backends (ggml_build_forward_expand sets it)
        const size_t pos = ggml_hash_insert(&gb->visited_hash_set, kv.second);
        GGML_ASSERT(pos != GGML_HASHSET_ALREADY_EXISTS);
        gb->use_counts[pos] = 1;
    }
    for (size_t i = 0; i < order.size(); ++i) gb->nodes[i] = order[i];
    gb->n_nodes = (int) order.size();
}

bool ggml_opt_zero_param_get(ggml_opt_context_t oc, const struct ggml_tensor * w, void * out) {
    auto it = oc->zero3_by_w.find(w);
    if (!oc->zero3_on || it == oc->zero3_by_w.end()) return false;
    auto * e = it->second;
    const size_t ts = ggml_type_size(e->type);
    const int64_t W = oc->zero.window_floats > 0 ? oc->zero.window_floats : (int64_t) 4 << 20;
    std::vector<float> buf((size_t) std::min(W, std::max<int64_t>(e->numel, 1)));
    for (int64_t g0 = 0; g0 < e->numel; g0 += W) {
        const int64_t n = std::min(W, e->numel - g0);
        const int64_t a = std::max(e->lo, g0), b = std::min(e->hi, g0 + n);
        if (b > a) ggml_opt_zero_get_f32(e->shard, a - e->lo, b - a, buf.data() + (a - g0));
        if (!oc->zero.all_gather(buf.data(), g0, n, e->bounds.data(), oc->zero.ud)) return false;
        if (e->type == GGML_TYPE_F32) memcpy((float *) out + g0, buf.data(), (size_t) n * sizeof(float));
        else ggml_get_type_traits(e->type)->from_float_ref(buf.data(), (uint8_t *) out + (size_t) g0 * ts, n);
    }
    return true;
}

bool ggml_opt_zero_param_shard_range(ggml_opt_context_t oc, const struct ggml_tensor * w, int64_t * lo, int64_t * hi) {
    auto it = oc->zero3_by_w.find(w);
    if (!oc->zero3_on || it == oc->zero3_by_w.end()) return false;
    *lo = it->second->lo; *hi = it->second->hi;
    return true;
}

bool ggml_opt_zero_param_shard_get(ggml_opt_context_t oc, const struct ggml_tensor * w, void * dst) {
    auto it = oc->zero3_by_w.find(w);
    if (!oc->zero3_on || it == oc->zero3_by_w.end()) return false;
    auto * e = it->second;
    if (e->hi > e->lo) ggml_backend_tensor_get(e->shard, dst, 0, (size_t) (e->hi - e->lo) * ggml_type_size(e->type));
    return true;
}

bool ggml_opt_zero_param_shard_stage(ggml_opt_context_t oc, const char * name, enum ggml_type type, int64_t numel, int64_t lo, int64_t hi, const void * data) {
    if (!oc->zero3_on || !name || lo < 0 || hi < lo || hi > numel) return false;
    for (auto & e : oc->zero3) {
        if (e->name != name) continue;
        if (e->type != type || e->numel != numel || e->lo != lo || e->hi != hi) return false;
        if (hi > lo) ggml_backend_tensor_set(e->shard, data, 0, (size_t) (hi - lo) * ggml_type_size(type));
        oc->master_dirty = true;
        return true;
    }
    auto & sp = oc->zero3_staged[name];
    sp.type = type; sp.numel = numel; sp.lo = lo; sp.hi = hi;
    sp.data.assign((const uint8_t *) data, (const uint8_t *) data + (size_t) (hi - lo) * ggml_type_size(type));
    return true;
}

bool ggml_opt_zero_param_set(ggml_opt_context_t oc, const struct ggml_tensor * w, const void * full) {
    auto it = oc->zero3_by_w.find(w);
    if (!oc->zero3_on || it == oc->zero3_by_w.end()) return false;
    auto * e = it->second;
    if (e->hi > e->lo) {
        const size_t ts = ggml_type_size(e->type);
        ggml_backend_tensor_set(e->shard, (const uint8_t *) full + (size_t) e->lo * ts, 0, (size_t) (e->hi - e->lo) * ts);
    }
    oc->master_dirty = true;
    return true;
}

static void ggml_opt_build(ggml_opt_context_t opt_ctx) {
    GGML_ASSERT(opt_ctx->ctx_compute && "no compute context set, either use static graphs or set one with ggml_opt_prepare_alloc");
    GGML_ASSERT((!opt_ctx->static_graphs || opt_ctx->inputs->data) && "when using static graphs the inputs must be allocated statically");


    // data parallelism always accumulates: the accumulators are what the ranks reduce and the separate step graph reads
    // ZeRO stage 2 keeps no full accumulator: the gradients are reduce-scattered after every micro-batch
    const bool accumulate = opt_ctx->build_type_alloc >= GGML_OPT_BUILD_TYPE_GRAD && (opt_ctx->zero_on ? opt_ctx->zero.stage == 1 : (opt_ctx->dp_reduce ||
        !(opt_ctx->static_graphs && opt_ctx->build_type_alloc == GGML_OPT_BUILD_TYPE_OPT && opt_ctx->opt_period == 1)));

    const bool need_state = opt_ctx->build_type_alloc == GGML_OPT_BUILD_TYPE_OPT;

    ggml_set_input(opt_ctx->inputs);
    ggml_set_output(opt_ctx->outputs);

    int n_param = 0;
    for (int i = 0; i < opt_ctx->gf->n_nodes; ++i) {
        const struct ggml_tensor * node = opt_ctx->gf->nodes[i];
        if (node->flags & GGML_TENSOR_FLAG_PARAM) {
            n_param++;
        }
        GGML_ASSERT(!(node->flags & GGML_TENSOR_FLAG_LOSS) && "support for extra loss terms not implemented");
    }

    if (opt_ctx->ctx_static.empty()) {
        // The static contexts (one per scheduler backend, see ggml_opt_context) are used for:
        //   - gradients (1 per loss, 1 tensor per param if using gradient accumulation)
        //   - optimizer momenta (2 tensors per param)
        //   - labels (if using static graphs)
        //   - loss (if using static graphs, up to 5 tensors)
        //   - pred (if using static graphs)
        //   - ncorrect (if using static graphs, 2 tensors).
        // The per-param tensors go to the context of the param's backend; the rest to backend 0.
        const int n_backends = ggml_backend_sched_get_n_backends(opt_ctx->backend_sched);
        std::vector<size_t> n_param_be(n_backends, 0);
        for (int i = 0; i < opt_ctx->gf->n_nodes; ++i) {
            struct ggml_tensor * node = opt_ctx->gf->nodes[i];
            if (node->flags & GGML_TENSOR_FLAG_PARAM) {
                // ZeRO adds the owned-range gradient tensor (accumulate: stage 1 only, the full accumulators)
                n_param_be[ggml_opt_param_backend(opt_ctx, node)] += (accumulate ? 1 : 0) + (opt_ctx->zero_on ? 1 : 0) + (need_state ? ggml_opt_param_n_state(opt_ctx, node) : 0);
            }
        }
        constexpr size_t n_loss = 1;
        const size_t tensors_per_param = 1;   // n_param_be already counts tensors
        const size_t tensors_const = opt_ctx->static_graphs ? 9 : 0;
        opt_ctx->ctx_static.assign(n_backends, nullptr);
        opt_ctx->buf_static.assign(n_backends, nullptr);
        for (int b = 0; b < n_backends; ++b) {
            const size_t n_tensors = tensors_per_param*n_param_be[b] + (b == 0 ? n_loss + tensors_const : 0);
            struct ggml_init_params params = {
                /*.mem_size   =*/ std::max<size_t>(n_tensors, 1) * ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            opt_ctx->ctx_static[b] = ggml_init(params);
        }
    }
    GGML_ASSERT(opt_ctx->build_type <= opt_ctx->build_type_alloc);

    if (!opt_ctx->ctx_cpu) {
        // The cpu context is allocated statically if using static graphs, dynamically otherwise.
        // It is used for:
        //   - optimizer parameters (1 shared for all optimizer invocations)
        //   - gradient clipping max_norm (1 scalar, only when clipping enabled)
        //   Note: grad_global_norm (always computed) lives on ctx_compute, not here
        //
        // It is created ONCE and never re-created.  A second ggml_opt_build (a
        // second pre-built graph in this context) must not free it: the first
        // graph's GGML_OP_OPT_STEP_* nodes hold a pointer to opt_step_params
        // living in here, and freeing the context would leave those nodes
        // pointing at released tensor metadata the next time that graph runs.
        // legacy params + the EX params of the context optimizer + one EX vector per overriding rule (ggml_opt_set_param_optimizer) + clipping
        std::set<int> override_types;
        for (const auto & kv : opt_ctx->param_optimizer) { override_types.insert((int) kv.second); }
        const int n_cpu_tensors = 3 + (int) override_types.size() + (opt_ctx->max_grad_norm > 0.0f ? 1 : 0);
        const size_t size_meta = n_cpu_tensors * ggml_tensor_overhead();
        struct ggml_init_params params = {
            /*.mem_size   =*/ size_meta,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        opt_ctx->ctx_cpu = ggml_init(params);

        ggml_backend_buffer_free(opt_ctx->buf_cpu);
        opt_ctx->buf_cpu = nullptr;
    }

    struct ggml_context * ctx_results = opt_ctx->static_graphs ? opt_ctx->ctx_static[0] : opt_ctx->ctx_compute;

    switch (opt_ctx->loss_type) {
        case GGML_OPT_LOSS_TYPE_MEAN: {
            opt_ctx->loss = ggml_sum(ctx_results, opt_ctx->outputs);
            ggml_set_name(opt_ctx->loss, "loss_sum");
            const float scale = 1.0f / (opt_ctx->opt_period * ggml_nelements(opt_ctx->outputs));
            opt_ctx->loss = ggml_scale(ctx_results, opt_ctx->loss, scale);
            ggml_set_name(opt_ctx->loss, "loss_mean");
            opt_ctx->loss_per_datapoint = true;
            break;
        }
        case GGML_OPT_LOSS_TYPE_SUM: {
            opt_ctx->loss = ggml_sum(ctx_results, opt_ctx->outputs);
            ggml_set_name(opt_ctx->loss, "loss_sum");
            opt_ctx->loss_per_datapoint = false;
            break;
        }
        case GGML_OPT_LOSS_TYPE_CROSS_ENTROPY: {
            // Check if outputs come from MUL_MAT (lm_head projection) with large vocab.
            // If so, use chunked cross-entropy to avoid materializing full [vocab, seq] logits/labels.
            // force_non_chunked_ce can disable this if needed (CUDA kernels now available).
            const bool use_chunked = !opt_ctx->force_non_chunked_ce &&
                                     (opt_ctx->outputs->op == GGML_OP_MUL_MAT &&
                                      opt_ctx->outputs->ne[0] > 4096);  // vocab > 4096
            if (use_chunked) {
                // Extract hidden_states and lm_head_weight from the upstream MUL_MAT
                struct ggml_tensor * lm_head_weight = opt_ctx->outputs->src[0]; // [hidden_dim, vocab_size]
                struct ggml_tensor * hidden_states  = opt_ctx->outputs->src[1]; // [hidden_dim, seq_len]
                const int64_t seq_len = hidden_states->ne[1];

                // Chunked CE CPU kernel requires F32 weight; cast if needed (backward propagates through CPY)
                if (lm_head_weight->type != GGML_TYPE_F32) {
                    lm_head_weight = ggml_cast(ctx_results, lm_head_weight, GGML_TYPE_F32);
                    ggml_set_name(lm_head_weight, "lm_head_weight_f32");
                }
                if (hidden_states->type != GGML_TYPE_F32) {
                    hidden_states = ggml_cast(ctx_results, hidden_states, GGML_TYPE_F32);
                    ggml_set_name(hidden_states, "hidden_states_f32");
                }

                // Sparse labels: [seq_len] int32 indices instead of [vocab_size, seq_len] one-hot
                opt_ctx->labels = ggml_new_tensor_1d(ctx_results, GGML_TYPE_I32, seq_len);
                ggml_set_input(opt_ctx->labels);
                ggml_set_name(opt_ctx->labels, "labels_sparse");

                const int32_t chunk_size = 4096;
                opt_ctx->loss = ggml_cross_entropy_loss_chunked(
                    ctx_results, hidden_states, lm_head_weight, opt_ctx->labels, chunk_size);
                ggml_set_name(opt_ctx->loss, "loss_cross_entropy_chunked");

                if (opt_ctx->opt_period > 1) {
                    opt_ctx->loss = ggml_scale(ctx_results, opt_ctx->loss, 1.0f / opt_ctx->opt_period);
                    ggml_set_name(opt_ctx->loss, "loss_cross_entropy_chunked_scaled");
                }
            } else {
                opt_ctx->labels = ggml_dup_tensor(ctx_results, opt_ctx->outputs);
                ggml_set_input(opt_ctx->labels);
                ggml_set_name(opt_ctx->labels, "labels");
                opt_ctx->loss = ggml_cross_entropy_loss(ctx_results, opt_ctx->outputs, opt_ctx->labels);
                ggml_set_name(opt_ctx->loss, "loss_cross_entropy");
                if (opt_ctx->opt_period > 1) {
                    opt_ctx->loss = ggml_scale(ctx_results, opt_ctx->loss, 1.0f / opt_ctx->opt_period);
                    ggml_set_name(opt_ctx->loss, "loss_cross_entropy_scaled");
                }
            }
            opt_ctx->loss_per_datapoint = true;
            break;
        }
        case GGML_OPT_LOSS_TYPE_MEAN_SQUARED_ERROR: {
            opt_ctx->labels = ggml_dup_tensor(ctx_results, opt_ctx->outputs);
            ggml_set_input(opt_ctx->labels);
            ggml_set_name(opt_ctx->labels, "labels");
            opt_ctx->loss = ggml_sub(ctx_results, opt_ctx->outputs, opt_ctx->labels);
            ggml_set_name(opt_ctx->loss, "loss_error");
            opt_ctx->loss = ggml_sqr(ctx_results, opt_ctx->loss);
            ggml_set_name(opt_ctx->loss, "loss_squared_error");
            opt_ctx->loss = ggml_sum(ctx_results, opt_ctx->loss);
            ggml_set_name(opt_ctx->loss, "loss_sum_squared_error");
            const float scale = 1.0f / (opt_ctx->opt_period * ggml_nelements(opt_ctx->outputs));
            opt_ctx->loss = ggml_scale(ctx_results, opt_ctx->loss, scale);
            ggml_set_name(opt_ctx->loss, "loss_mean_squared_error");
            opt_ctx->loss_per_datapoint = true;
            break;
        }
    }
    ggml_set_output(opt_ctx->loss);
    ggml_set_loss(opt_ctx->loss);
    ggml_build_forward_expand(opt_ctx->gf, opt_ctx->loss);

    if (opt_ctx->loss_type == GGML_OPT_LOSS_TYPE_CROSS_ENTROPY) {
        opt_ctx->pred = ggml_argmax(ctx_results, opt_ctx->outputs);
        ggml_set_name(opt_ctx->pred, "pred");
        ggml_set_output(opt_ctx->pred);
        ggml_build_forward_expand(opt_ctx->gf, opt_ctx->pred);

        struct ggml_tensor * label_indices;
        if (opt_ctx->labels->type == GGML_TYPE_I32) {
            // Sparse labels: already int32 indices, use directly
            label_indices = opt_ctx->labels;
        } else {
            // One-hot labels: need argmax to get indices
            label_indices = ggml_argmax(ctx_results, opt_ctx->labels);
        }
        opt_ctx->ncorrect = ggml_count_equal(ctx_results, opt_ctx->pred, label_indices);
        ggml_set_name(opt_ctx->ncorrect, "ncorrect");
        ggml_set_output(opt_ctx->ncorrect);
        ggml_build_forward_expand(opt_ctx->gf, opt_ctx->ncorrect);
    }

    if (opt_ctx->static_allocated) {
        if (opt_ctx->build_type == GGML_OPT_BUILD_TYPE_FORWARD) {
            return;
        }
    } else if (opt_ctx->build_type_alloc == GGML_OPT_BUILD_TYPE_FORWARD) {
        ggml_opt_alloc_static(opt_ctx);
        return;
    }

    {
        GGML_ASSERT(opt_ctx->build_type_alloc >= GGML_OPT_BUILD_TYPE_GRAD);

        // The grad_accs VECTOR is per graph, because ggml_build_backward_expand
        // indexes it by node index in *this* gf.  The TENSORS in it are shared
        // across graphs, looked up by the parameter tensor -- so a second graph
        // over the same parameters accumulates into, and steps, the same state.
        // The loss accumulator is a shared scalar for the same reason (and so
        // that a second graph adds no tensors to the already-allocated
        // ctx_static, whose size was fixed by the first build).
        const int n_nodes = opt_ctx->gf->n_nodes;
        opt_ctx->grad_accs.assign(n_nodes, nullptr);
        for (int i = 0; i < n_nodes; ++i) {
            ggml_tensor * node = opt_ctx->gf->nodes[i];
            if (accumulate && (node->flags & GGML_TENSOR_FLAG_PARAM)) {
                ggml_tensor *& acc = opt_ctx->grad_acc_map[node];
                if (!acc) {
                    acc = ggml_new_tensor(opt_ctx->ctx_static[ggml_opt_param_backend(opt_ctx, node)], GGML_TYPE_F32, GGML_MAX_DIMS, node->ne);
                }
                opt_ctx->grad_accs[i] = acc;
            } else if (node->flags & GGML_TENSOR_FLAG_LOSS) {
                if (!opt_ctx->loss_grad_acc) {
                    opt_ctx->loss_grad_acc = ggml_new_tensor(opt_ctx->ctx_static[0], GGML_TYPE_F32, GGML_MAX_DIMS, node->ne);
                }
                opt_ctx->grad_accs[i] = opt_ctx->loss_grad_acc;
            }
        }

        if (opt_ctx->zero_on) {
            ggml_opt_zero_setup(opt_ctx);
            if (opt_ctx->zero_gen_accs.empty() && opt_ctx->zero.stage == 1) {
                for (struct ggml_tensor * p : opt_ctx->zero_params) {
                    GGML_ASSERT(opt_ctx->grad_acc_map[p]);
                    opt_ctx->zero_gen_accs.push_back(opt_ctx->grad_acc_map[p]);
                }
            }
        }
        if (need_state && !opt_ctx->zero_on && opt_ctx->build_type_alloc >= GGML_OPT_BUILD_TYPE_OPT) {
            for (int i = 0; i < n_nodes; ++i) {
                ggml_tensor * node = opt_ctx->gf->nodes[i];
                if (!(node->flags & GGML_TENSOR_FLAG_PARAM)) {
                    continue;
                }
                struct ggml_context * ctx_be = opt_ctx->ctx_static[ggml_opt_param_backend(opt_ctx, node)];
                if (ggml_opt_uses_ex(opt_ctx, node)) {
                    auto & ex = opt_ctx->ex_map[node];
                    if (!ex.st[0]) {
                        const int rule = ggml_opt_ex_rule_of(opt_ctx, node);
                        enum ggml_type types[4]; int64_t n[4];
                        const int ns = ggml_opt_step_ex_state_layout(rule, node->ne, ggml_opt_ex_block(opt_ctx, rule), types, n);
                        for (int k = 0; k < ns; ++k) {
                            ex.st[k] = ggml_new_tensor_1d(ctx_be, types[k], n[k]);
                            ggml_format_name(ex.st[k], "%s %s", node->name, ggml_opt_ex_key(rule, k));
                        }
                    }
                    if (!ex.master && ggml_opt_has_master(opt_ctx, node)) {
                        ex.master = ggml_new_tensor(ctx_be, GGML_TYPE_F32, GGML_MAX_DIMS, node->ne);
                        ggml_format_name(ex.master, "%s master", node->name);
                    }
                } else if (ggml_opt_type_of(opt_ctx, node) == GGML_OPT_OPTIMIZER_TYPE_ADAMW) {
                    ggml_tensor *& m = opt_ctx->grad_m_map[node];
                    ggml_tensor *& v = opt_ctx->grad_v_map[node];
                    if (!m) {
                        m = ggml_new_tensor(ctx_be, GGML_TYPE_F32, GGML_MAX_DIMS, node->ne);
                    }
                    if (!v) {
                        v = ggml_new_tensor(ctx_be, GGML_TYPE_F32, GGML_MAX_DIMS, node->ne);
                    }
                }
            }
        }
    }

    // gb_grad == graph backward gradients, forward pass, then backward pass to calculate gradients.
    // The backward expansion adds ~2-3x nodes, so pre-size the graph accordingly.
    // With gradient checkpointing, recomputed forward nodes add ~1x more, so use 5x multiplier.
    {
        const size_t fwd_size   = opt_ctx->gf->size;
        const size_t fwd_nodes  = opt_ctx->gf->n_nodes;

        // Check if any forward node has the checkpoint flag set
        bool has_checkpoints = false;
        for (int i = 0; i < opt_ctx->gf->n_nodes; ++i) {
            if (opt_ctx->gf->nodes[i]->flags & GGML_TENSOR_FLAG_CHECKPOINT) {
                has_checkpoints = true;
                break;
            }
        }

        const size_t multiplier = has_checkpoints ? 5 : 3;
        const size_t grad_size  = (fwd_nodes > 0 ? fwd_nodes * multiplier : fwd_size * multiplier);
        const size_t final_size = grad_size > fwd_size ? grad_size : fwd_size;
        opt_ctx->gb_grad = ggml_new_graph_custom(opt_ctx->ctx_compute, final_size, /*grads =*/ true);
        ggml_graph_cpy(opt_ctx->gf, opt_ctx->gb_grad);
    }
    // Use BF16 gradient intermediates on GPU backends (4-5x faster matmul via tensor cores).
    // Override with LLAMA_GRAD_TYPE=f32 if a model triggers numerical issues
    // in the BF16 fast path (e.g. small-head architectures saturating BF16 mantissa
    // during MUL_MAT backward).
    enum ggml_type grad_type = GGML_TYPE_F32;
    {
        ggml_backend_t primary = ggml_backend_sched_get_backend(opt_ctx->backend_sched, 0);
        if (primary) {
            ggml_backend_dev_t dev = ggml_backend_get_device(primary);
            if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                grad_type = GGML_TYPE_BF16;
            }
        }
        const char * env_grad_type = getenv("LLAMA_GRAD_TYPE");
        if (env_grad_type) {
            if (strcmp(env_grad_type, "f32") == 0) {
                grad_type = GGML_TYPE_F32;
            } else if (strcmp(env_grad_type, "bf16") == 0) {
                grad_type = GGML_TYPE_BF16;
            }
        }
    }
    ggml_build_backward_expand(opt_ctx->ctx_compute, opt_ctx->gb_grad, opt_ctx->grad_accs.data(), grad_type, opt_ctx->bf16_cache);
    if (opt_ctx->zero3_on) {
        // stage 3: every trainable leaf of the graph is the shard of a parameter; the backward pass re-gathers what it reads (see ggml_opt_zero_param)
        for (int i = 0; i < opt_ctx->gf->n_nodes; ++i) {
            const struct ggml_tensor * node = opt_ctx->gf->nodes[i];
            if ((node->flags & GGML_TENSOR_FLAG_PARAM) && !opt_ctx->zero3_by_shard.count(node)) fprintf(stderr, "ggml_opt zero stage 3: trainable tensor '%s' is not read through ggml_opt_zero_param\n", node->name);
            GGML_ASSERT(!(node->flags & GGML_TENSOR_FLAG_PARAM) || opt_ctx->zero3_by_shard.count(node) && "ggml_opt zero stage 3: every trainable parameter must be read through ggml_opt_zero_param");
        }
        ggml_opt_zero3_regather(opt_ctx, opt_ctx->gb_grad, opt_ctx->gf->n_nodes);
    }

    if (opt_ctx->zero_on && opt_ctx->zero.stage == 2) {
        // no accumulator: the gradient of each parameter is a node of this graph; keep it alive until the compute is over and read it back
        opt_ctx->zero_grad_nodes.assign(opt_ctx->zero_params.size(), nullptr);
        for (int i = 0; i < opt_ctx->gf->n_nodes; ++i) {
            struct ggml_tensor * node = opt_ctx->gf->nodes[i];
            if (!(node->flags & GGML_TENSOR_FLAG_PARAM)) { continue; }
            auto it = std::find(opt_ctx->zero_params.begin(), opt_ctx->zero_params.end(), node);
            GGML_ASSERT(it != opt_ctx->zero_params.end() && "ggml_opt zero: a graph with parameters the first graph did not have");
            struct ggml_tensor * grad = ggml_graph_get_grad(opt_ctx->gb_grad, node);
            if (grad) {
                GGML_ASSERT(grad->type == GGML_TYPE_F32 && ggml_is_contiguous(grad) && "ggml_opt zero stage 2: F32 contiguous parameter gradients only");
                ggml_set_output(grad);
            }
            opt_ctx->zero_grad_nodes[it - opt_ctx->zero_params.begin()] = grad;
        }
    }

    if (opt_ctx->static_allocated) {
        if (opt_ctx->build_type == GGML_OPT_BUILD_TYPE_GRAD) {
            return;
        }
    } else if (opt_ctx->build_type_alloc == GGML_OPT_BUILD_TYPE_GRAD) {
        ggml_opt_alloc_static(opt_ctx);
        ggml_graph_reset(opt_ctx->gb_grad);
    }

    if (opt_ctx->zero_on) {
        ggml_opt_build_zero_step(opt_ctx);
        opt_ctx->dp_grads  = opt_ctx->zero_gen_accs;
        opt_ctx->dp_params = opt_ctx->zero_params;
        return;
    }
    if (opt_ctx->dp_reduce) {
        ggml_opt_build_dp_step(opt_ctx);
        return;
    }

    GGML_ASSERT(opt_ctx->build_type_alloc == GGML_OPT_BUILD_TYPE_OPT);

    // gb_opt == graph backward optimize, forward pass, then backward pass to calculate gradients, then optimizer step.
    opt_ctx->gb_opt = ggml_graph_dup(opt_ctx->ctx_compute, opt_ctx->gb_grad, /*force_grads =*/ true);

    // Gradient synchronisation (tensor parallelism): the gradient each parameter's step and the norm use. Built once, in graph order.
    std::map<ggml_tensor *, std::pair<ggml_tensor *, bool>> synced; // param -> (gradient to use, sharded)
    if (opt_ctx->grad_sync) {
        for (int i = opt_ctx->gf->n_nodes - 1; i >= 0; --i) {
            struct ggml_tensor * node = opt_ctx->gb_opt->nodes[i];
            struct ggml_tensor * grad = ggml_graph_get_grad(opt_ctx->gb_opt, node);
            if (grad && (node->flags & GGML_TENSOR_FLAG_PARAM)) {
                GGML_ASSERT(grad->type == GGML_TYPE_F32 && "ggml_opt grad_sync: F32 gradients only");
                bool sharded = false;
                struct ggml_tensor * g2 = opt_ctx->grad_sync(opt_ctx->ctx_compute, node, grad, &sharded, opt_ctx->sync_ud);
                synced[node] = { g2 ? g2 : grad, sharded };
            }
        }
    }

    // === Global gradient norm computation (always) + optional clipping ===
    // Always computes ||grad||_2 for diagnostics. When max_grad_norm > 0, also clips.
    std::map<ggml_tensor *, ggml_tensor *> grad_clip_map;
    {
        // Accumulate ||grad||^2 across all trainable parameters (replicated ones once, sharded ones summed over the processes)
        struct ggml_tensor * total_norm_sq = nullptr;
        struct ggml_tensor * shard_norm_sq = nullptr;
        std::vector<std::pair<ggml_tensor *, ggml_tensor *>> param_grads;

        for (int i = opt_ctx->gf->n_nodes - 1; i >= 0; --i) {
            struct ggml_tensor * node = opt_ctx->gb_opt->nodes[i];
            struct ggml_tensor * grad = ggml_graph_get_grad(opt_ctx->gb_opt, node);
            if (grad && (node->flags & GGML_TENSOR_FLAG_PARAM)) {
                bool sharded = false;
                auto sit = synced.find(node);
                if (sit != synced.end()) {
                    grad    = sit->second.first;
                    sharded = sit->second.second;
                }
                param_grads.push_back({node, grad});
                // Cast BF16 grads to F32 for accurate norm computation
                struct ggml_tensor * grad_f32 = grad->type == GGML_TYPE_F32
                    ? grad : ggml_cast(opt_ctx->ctx_compute, grad, GGML_TYPE_F32);
                struct ggml_tensor * sq = ggml_sqr(opt_ctx->ctx_compute, grad_f32);
                struct ggml_tensor * s  = ggml_sum(opt_ctx->ctx_compute, sq);
                struct ggml_tensor *& acc = sharded ? shard_norm_sq : total_norm_sq;
                acc = acc ? ggml_add(opt_ctx->ctx_compute, acc, s) : s;
            }
        }
        if (shard_norm_sq) {
            GGML_ASSERT(opt_ctx->norm_sync);
            shard_norm_sq = opt_ctx->norm_sync(opt_ctx->ctx_compute, shard_norm_sq, opt_ctx->sync_ud);
            total_norm_sq = total_norm_sq ? ggml_add(opt_ctx->ctx_compute, total_norm_sq, shard_norm_sq) : shard_norm_sq;
        }

        if (total_norm_sq) {
            struct ggml_tensor * global_norm  = ggml_sqrt(opt_ctx->ctx_compute, total_norm_sq);
            ggml_set_output(global_norm);
            ggml_set_name(global_norm, "grad_global_norm");
            ggml_build_forward_expand(opt_ctx->gb_opt, global_norm); // ensure allocator visits this tensor
            opt_ctx->grad_clip_global_norm = global_norm;

            // Apply gradient clipping only when max_grad_norm > 0
            if (opt_ctx->max_grad_norm > 0.0f) {
                if (!opt_ctx->grad_clip_max_norm) {
                    opt_ctx->grad_clip_max_norm = ggml_new_tensor_1d(opt_ctx->ctx_cpu, GGML_TYPE_F32, 1);
                    ggml_set_input(opt_ctx->grad_clip_max_norm);
                    ggml_set_name(opt_ctx->grad_clip_max_norm, "grad_clip_max_norm");
                }

                // clip_coeff = clamp(max_norm / (||grad|| + eps), 0, 1)
                struct ggml_tensor * clamped_norm = ggml_clamp(opt_ctx->ctx_compute, global_norm, 1e-6f, 1e10f);
                struct ggml_tensor * ratio       = ggml_div(opt_ctx->ctx_compute, opt_ctx->grad_clip_max_norm, clamped_norm);
                struct ggml_tensor * clip_coeff  = ggml_clamp(opt_ctx->ctx_compute, ratio, 0.0f, 1.0f);
                ggml_set_name(clip_coeff, "grad_clip_coeff");

                // Scale each gradient by clip_coeff (broadcasts scalar to grad shape)
                for (auto & [pnode, pgrad] : param_grads) {
                    struct ggml_tensor * clipped = ggml_mul(opt_ctx->ctx_compute, pgrad, clip_coeff);
                    ggml_format_name(clipped, "clipped_%s", pgrad->name);
                    grad_clip_map[pgrad] = clipped;
                }
            }
        }
    }

    ggml_opt_ensure_pars(opt_ctx);
    ggml_tensor * adamw_params = opt_ctx->opt_step_params;
    const char * optimizer_name = ggml_opt_optimizer_name(opt_ctx->optimizer);
    for (int i = opt_ctx->gf->n_nodes-1; i >= 0; --i) {
        struct ggml_tensor * node = opt_ctx->gb_opt->nodes[i];
        struct ggml_tensor * grad = ggml_graph_get_grad(opt_ctx->gb_opt, node);

        if (grad && (node->flags & GGML_TENSOR_FLAG_PARAM)) {
            {
                auto sit = synced.find(node);
                if (sit != synced.end()) {
                    grad = sit->second.first;
                }
            }
            // Use clipped gradient if gradient clipping is active
            {
                auto it = grad_clip_map.find(grad);
                if (it != grad_clip_map.end()) {
                    grad = it->second;
                }
            }
            const ggml_opt_step_state sst = ggml_opt_step_state_for(opt_ctx, opt_ctx->ctx_compute, node, /*dummy =*/ false);
            const char * shard_name = nullptr; int64_t shard_off = 0;
            if (opt_ctx->zero3_on) {   // a shard of a parameter: it rounds with the numbers of the whole tensor
                auto zs = opt_ctx->zero3_by_shard.find(node);
                GGML_ASSERT(zs != opt_ctx->zero3_by_shard.end());
                shard_name = zs->second->name.c_str(); shard_off = zs->second->lo;
            }
            struct ggml_tensor * opt_step = ggml_opt_build_step(opt_ctx, opt_ctx->ctx_compute, node, grad, sst, adamw_params, opt_ctx->opt_step_pars_ex, shard_name, shard_off);
            ggml_format_name(opt_step, "%s step for %s", optimizer_name, node->name);
            ggml_build_forward_expand(opt_ctx->gb_opt, opt_step);
        }
    }

    if (!opt_ctx->static_allocated) {
        ggml_opt_alloc_static(opt_ctx);
        ggml_graph_reset(opt_ctx->gb_opt);
    }
    if (opt_ctx->zero3_on && opt_ctx->zero_commit_pending) {   // an optimizer state handed in before the build: the state exists (and is zeroed) now
        std::string why;
        if (!ggml_opt_zero_apply_staged(opt_ctx, &why)) {
            fprintf(stderr, "ggml_opt zero: the optimizer state given does not cover this rank (%s): the context is finished\n", why.c_str());
            opt_ctx->last_compute_status = GGML_STATUS_FAILED;
        }
    }

    // Allocate opt_step_params on the same backend as static tensors (e.g. CUDA) so that
    // optimizer step nodes don't have cross-backend source references that cause assertions.
    // We use ggml_backend_tensor_set() to write params from the host side.
    if (!opt_ctx->buf_cpu) {
        opt_ctx->buf_cpu = ggml_backend_alloc_ctx_tensors_from_buft(opt_ctx->ctx_cpu, ggml_opt_step_input_buft(opt_ctx));
    }
}

ggml_opt_context_t ggml_opt_init(struct ggml_opt_params params) {
    ggml_opt_context_t result = new struct ggml_opt_context;
    result->backend_sched    = params.backend_sched;
    result->ctx_compute      = params.ctx_compute;
    result->loss_type        = params.loss_type;
    result->build_type       = params.build_type;
    result->build_type_alloc = params.build_type;
    result->inputs           = params.inputs;
    result->outputs          = params.outputs;
    result->opt_period       = params.opt_period;
    result->get_opt_pars          = params.get_opt_pars;
    result->get_opt_pars_ud       = params.get_opt_pars_ud;
    result->optimizer             = params.optimizer;
    result->force_non_chunked_ce  = params.force_non_chunked_ce;
    result->max_grad_norm         = params.max_grad_norm;
    result->grad_sync             = params.grad_sync;
    result->norm_sync             = params.norm_sync;
    result->sync_ud               = params.sync_ud;
    result->master_weights        = params.master_weights;
    result->sr_seed               = params.sr_seed;
    result->q8_block              = params.q8_block > 0 ? params.q8_block : 256;
    result->resqadam_rank         = params.resqadam_rank > 0 ? params.resqadam_rank : 32;
    result->round_nearest         = params.round_nearest;
    result->cautious              = params.cautious;
    result->cautious_wd           = params.cautious_wd;
    result->polar_express         = params.polar_express;
    result->offload_checkpoints   = params.offload_checkpoints;
    GGML_ASSERT(result->q8_block >= 32 && result->q8_block <= 1024 && !(result->q8_block & (result->q8_block - 1)));
    GGML_ASSERT(result->resqadam_rank >= 1 && result->resqadam_rank <= 1024);
    GGML_ASSERT((!params.grad_sync || params.norm_sync) && "ggml_opt: grad_sync needs norm_sync (the global norm of sharded parameters)");

    GGML_ASSERT(result->opt_period >= 1);

    result->static_graphs = result->ctx_compute;

    if (!result->static_graphs) {
        GGML_ASSERT(!result->inputs);
        GGML_ASSERT(!result->outputs);
        return result;
    }

    GGML_ASSERT(result->inputs);
    GGML_ASSERT(result->outputs);

    const size_t graph_size = params.max_graph_size > 0 ? params.max_graph_size : GGML_DEFAULT_GRAPH_SIZE;
    result->gf = ggml_new_graph_custom(result->ctx_compute, graph_size, /*grads =*/ true); // Forward pass.
    ggml_build_forward_expand(result->gf, result->outputs);

    ggml_opt_build(result);

    return result;
}

void ggml_opt_free(ggml_opt_context_t opt_ctx) {
    if (opt_ctx == nullptr) {
        return;
    }
    if (opt_ctx->backend_sched && opt_ctx->allocated_graph) {
        ggml_backend_sched_reset(opt_ctx->backend_sched);
    }
    zero3_pf_free(opt_ctx);
    if (opt_ctx->sched_step) {
        ggml_backend_sched_free(opt_ctx->sched_step);
    }
    ggml_free(opt_ctx->ctx_step);
    ggml_free(opt_ctx->ctx_copy);
    for (ggml_backend_buffer_t buf : opt_ctx->buf_static) {
        ggml_backend_buffer_free(buf);
    }
    ggml_backend_buffer_free(opt_ctx->buf_cpu);
    for (struct ggml_context * ctx : opt_ctx->ctx_static) {
        ggml_free(ctx);
    }
    ggml_free(opt_ctx->ctx_cpu);
    for (auto & e : opt_ctx->zero3) {
        ggml_backend_buffer_free(e->buf);
        ggml_free(e->ctx);
    }
    delete opt_ctx;
}

void ggml_opt_reset(ggml_opt_context_t opt_ctx, bool optimizer) {
    if (optimizer) {
        ggml_graph_reset(opt_ctx->gb_opt);
        if (opt_ctx->gb_step) {
            ggml_graph_reset(opt_ctx->gb_step);   // data parallel: the momenta are in the step graph
        }
        std::fill(opt_ctx->zero_gacc.begin(), opt_ctx->zero_gacc.end(), 0.0f);
        opt_ctx->iter = 1;
        opt_ctx->master_dirty = true;
    } else {
        ggml_graph_reset(opt_ctx->gb_grad);
    }
}

bool ggml_opt_static_graphs(ggml_opt_context_t opt_ctx) {
    return opt_ctx->static_graphs;
}

bool ggml_opt_alloc_failed(ggml_opt_context_t opt_ctx) {
    return opt_ctx->alloc_failed;
}

float ggml_opt_grad_norm(ggml_opt_context_t opt_ctx) {
    if (opt_ctx->zero_on) {
        return opt_ctx->zero_grad_norm;
    }
    if (!opt_ctx->grad_clip_global_norm) {
        return NAN;
    }
    float norm = 0.0f;
    ggml_backend_tensor_get(opt_ctx->grad_clip_global_norm, &norm, 0, sizeof(float));
    return norm;
}

struct ggml_cgraph * ggml_opt_allocated_graph(ggml_opt_context_t opt_ctx) {
    return opt_ctx->allocated_graph_copy;
}

void ggml_opt_set_reuse_graphs(ggml_opt_context_t opt_ctx, bool reuse) {
    opt_ctx->reuse_graphs = reuse;
}

void ggml_opt_set_forward_only(ggml_opt_context_t opt_ctx, bool forward_only) {
    opt_ctx->forward_only = forward_only;
}

void ggml_opt_set_bf16_cache(ggml_opt_context_t opt_ctx, struct ggml_tensor ** cache) {
    opt_ctx->bf16_cache = cache;
}

void ggml_opt_set_dp_global_norm(ggml_opt_context_t opt_ctx, bool on) {
    GGML_ASSERT(!opt_ctx->static_allocated && opt_ctx->gb_opt == nullptr && "ggml_opt_set_dp_global_norm: must be called before the first ggml_opt_alloc");
    opt_ctx->dp_norm_given = on;
}

void ggml_opt_dp_set_norm_sq(ggml_opt_context_t opt_ctx, float norm_sq) {
    GGML_ASSERT(opt_ctx->dp_norm_sq_in && opt_ctx->dp_norm_sq_in->buffer && "ggml_opt_dp_set_norm_sq: the step graph is not built or ggml_opt_set_dp_global_norm is off");
    ggml_backend_tensor_set(opt_ctx->dp_norm_sq_in, &norm_sq, 0, sizeof(float));
}

void ggml_opt_set_data_parallel(ggml_opt_context_t opt_ctx, ggml_opt_dp_fn reduce, ggml_opt_dp_fn post_step, void * userdata) {
    GGML_ASSERT(!opt_ctx->static_graphs && "ggml_opt_set_data_parallel: static graphs are built inside ggml_opt_init; use ggml_opt_prepare_alloc");
    GGML_ASSERT(!opt_ctx->static_allocated && opt_ctx->gb_opt == nullptr && "ggml_opt_set_data_parallel: must be called before the first ggml_opt_alloc");
    GGML_ASSERT(reduce || !post_step);
    opt_ctx->dp_reduce    = reduce;
    opt_ctx->dp_post_step = post_step;
    opt_ctx->dp_ud        = userdata;
}

struct ggml_tensor * ggml_opt_inputs(ggml_opt_context_t opt_ctx) {
    return opt_ctx->inputs;
}

struct ggml_tensor * ggml_opt_outputs(ggml_opt_context_t opt_ctx) {
    return opt_ctx->outputs;
}

struct ggml_tensor * ggml_opt_labels(ggml_opt_context_t opt_ctx) {
    return opt_ctx->labels;
}

struct ggml_tensor * ggml_opt_loss(ggml_opt_context_t opt_ctx) {
    return opt_ctx->loss;
}

struct ggml_tensor * ggml_opt_pred(ggml_opt_context_t opt_ctx) {
    return opt_ctx->pred;
}

struct ggml_tensor * ggml_opt_ncorrect(ggml_opt_context_t opt_ctx) {
    return opt_ctx->ncorrect;
}

struct ggml_tensor * ggml_opt_grad_acc(ggml_opt_context_t opt_ctx, struct ggml_tensor * node) {
    return ggml_graph_get_grad_acc(opt_ctx->gb_opt, node);
}

// ====== Optimization Result ======

ggml_opt_result_t ggml_opt_result_init() {
    return new ggml_opt_result;
}

void ggml_opt_result_free(ggml_opt_result_t result) {
    delete result;
}

void ggml_opt_result_reset(ggml_opt_result_t result) {
    result->ndata = 0;
    result->loss.clear();
    result->pred.clear();
    result->ncorrect = 0;
}

void ggml_opt_result_ndata(ggml_opt_result_t result, int64_t * ndata) {
    *ndata = result->ndata;
}

void ggml_opt_result_loss(ggml_opt_result_t result, double * loss, double * unc) {
    const int64_t nbatches = result->loss.size(); // Number of physical batches.

    if (nbatches == 0) {
        *loss = 0.0;
        *unc  = NAN;
        return;
    }

    double sum         = 0.0;
    double sum_squared = 0.0;

    for (const float & loss : result->loss) {
        // If the loss is per datapoint it was scaled by 1.0f/opt_period for each physical batch.
        const float loss_scaled = result->loss_per_datapoint ? loss*result->opt_period : loss;
        sum         += loss_scaled;
        sum_squared += loss_scaled*loss_scaled;
    }

    const double mean = sum/nbatches;
    *loss = result->loss_per_datapoint ? mean : sum;

    if (!unc) {
        return;
    }

    if (nbatches < 2) {
        *unc = NAN;
        return;
    }

    const double var_sum = sum_squared/nbatches - mean*mean; // variance without Bessel's correction, i.e. nbatches/(nbatches-1)
    *unc = result->loss_per_datapoint ? sqrt(var_sum / (nbatches - 1)) : sqrt(var_sum * nbatches/(nbatches - 1));
}

void ggml_opt_result_loss_valid(ggml_opt_result_t result, double * loss, double * unc) {
    // Like ggml_opt_result_loss but excludes batches with zero loss (all-masked windows).
    // This gives the true training loss when completion-only masking creates empty windows.
    int64_t nvalid = 0;
    double sum = 0.0;
    double sum_squared = 0.0;

    for (const float & l : result->loss) {
        const float ls = result->loss_per_datapoint ? l * result->opt_period : l;
        if (ls > 0.0f) {
            sum += ls;
            sum_squared += ls * ls;
            nvalid++;
        }
    }

    if (nvalid == 0) {
        *loss = 0.0;
        if (unc) { *unc = NAN; }
        return;
    }

    const double mean = sum / nvalid;
    *loss = result->loss_per_datapoint ? mean : sum;

    if (!unc) {
        return;
    }

    if (nvalid < 2) {
        *unc = NAN;
        return;
    }

    const double var_sum = sum_squared / nvalid - mean * mean;
    *unc = result->loss_per_datapoint ? sqrt(var_sum / (nvalid - 1)) : sqrt(var_sum * nvalid / (nvalid - 1));
}

float ggml_opt_result_loss_last(ggml_opt_result_t result) {
    // Return the most recent batch's loss (not the cumulative average).
    // Searches backward for the last non-zero loss (skips all-masked batches).
    for (int64_t i = (int64_t)result->loss.size() - 1; i >= 0; --i) {
        const float ls = result->loss_per_datapoint ? result->loss[i] * result->opt_period : result->loss[i];
        if (ls > 0.0f) {
            return result->loss_per_datapoint ? result->loss[i] : ls;
        }
    }
    return 0.0f;
}

void ggml_opt_result_pred(ggml_opt_result_t result, int32_t * pred) {
    for (size_t i = 0; i < result->pred.size(); ++i) {
        pred[i] = result->pred[i];
    }
}

void ggml_opt_result_accuracy(ggml_opt_result_t result, double * accuracy, double * unc) {
    *accuracy = result->ncorrect >= 0 ? double(result->ncorrect) / double(result->ndata) : NAN;

    if (!unc) {
        return;
    }

    *unc = result->ncorrect >= 0 && result->ndata >= 2 ?
        sqrt((*accuracy) * (1.0 - (*accuracy)) / double(result->ndata - 1)) : NAN;
}

// ====== Computation ======

// Park the graph-specific half of the context so that another pre-built graph
// can take over, and restore it later.  Everything NOT copied here (ctx_static,
// buf_static, ctx_cpu, opt_step_params, the AdamW momenta, iter, opt_i) is
// deliberately shared by every graph.
static void ggml_opt_graph_set_save(ggml_opt_context_t opt_ctx) {
    GGML_ASSERT(opt_ctx->cur_graph_set >= 0);
    ggml_opt_context::ggml_opt_graph_set & gs = opt_ctx->graph_sets[opt_ctx->cur_graph_set];
    gs.ctx_compute           = opt_ctx->ctx_compute;
    gs.gf                    = opt_ctx->gf;
    gs.gb_grad               = opt_ctx->gb_grad;
    gs.gb_opt                = opt_ctx->gb_opt;
    gs.inputs                = opt_ctx->inputs;
    gs.outputs               = opt_ctx->outputs;
    gs.labels                = opt_ctx->labels;
    gs.loss                  = opt_ctx->loss;
    gs.pred                  = opt_ctx->pred;
    gs.ncorrect              = opt_ctx->ncorrect;
    gs.grad_clip_global_norm = opt_ctx->grad_clip_global_norm;
    gs.grad_accs             = opt_ctx->grad_accs;
    gs.zero_grad_nodes       = opt_ctx->zero_grad_nodes;
    gs.loss_per_datapoint    = opt_ctx->loss_per_datapoint;
}

static void ggml_opt_graph_set_load(ggml_opt_context_t opt_ctx) {
    GGML_ASSERT(opt_ctx->cur_graph_set >= 0);
    const ggml_opt_context::ggml_opt_graph_set & gs = opt_ctx->graph_sets[opt_ctx->cur_graph_set];
    opt_ctx->ctx_compute           = gs.ctx_compute;
    opt_ctx->gf                    = gs.gf;
    opt_ctx->gb_grad               = gs.gb_grad;
    opt_ctx->gb_opt                = gs.gb_opt;
    opt_ctx->inputs                = gs.inputs;
    opt_ctx->outputs               = gs.outputs;
    opt_ctx->labels                = gs.labels;
    opt_ctx->loss                  = gs.loss;
    opt_ctx->pred                  = gs.pred;
    opt_ctx->ncorrect              = gs.ncorrect;
    opt_ctx->grad_clip_global_norm = gs.grad_clip_global_norm;
    opt_ctx->grad_accs             = gs.grad_accs;
    opt_ctx->zero_grad_nodes       = gs.zero_grad_nodes;
    opt_ctx->loss_per_datapoint    = gs.loss_per_datapoint;
}

void ggml_opt_prepare_alloc(
        ggml_opt_context_t    opt_ctx,
        struct ggml_context * ctx_compute,
        struct ggml_cgraph  * gf,
        struct ggml_tensor  * inputs,
        struct ggml_tensor  * outputs) {
    GGML_ASSERT(!opt_ctx->static_graphs);

    if (opt_ctx->reuse_graphs) {
        // With reuse_graphs the backward/optimizer graph is built once and then
        // kept, keyed off opt_ctx->gb_opt being non-null.  A caller that hands
        // in a DIFFERENT pre-built gf (aspect buckets, variable sequence
        // lengths, ...) must therefore get that gf's own gb_grad/gb_opt back,
        // not the first graph's -- otherwise ggml_opt_alloc would re-allocate
        // and compute the wrong graph while the caller uploads into leaves that
        // graph never reads.  Look the graph up by pointer and swap the
        // graph-specific fields; build only on first sight.
        GGML_ASSERT(!opt_ctx->eval_ready && "ggml_opt_prepare_alloc between ggml_opt_alloc and ggml_opt_eval");

        int found = -1;
        for (size_t i = 0; i < opt_ctx->graph_sets.size(); ++i) {
            if (opt_ctx->graph_sets[i].gf == gf) {
                found = (int) i;
                break;
            }
        }

        if (found >= 0 && found == opt_ctx->cur_graph_set) {
            // Same graph as last time: the active fields already describe it.
            // Leaving them alone keeps ggml_opt_alloc's
            // `allocated_graph == graph` fast path, which is safe precisely
            // because the graph pointer is unchanged.
            opt_ctx->ctx_compute = ctx_compute;
            opt_ctx->inputs      = inputs;
            opt_ctx->outputs     = outputs;
            return;
        }

        if (opt_ctx->cur_graph_set >= 0) {
            ggml_opt_graph_set_save(opt_ctx);
        }

        if (found >= 0) {
            opt_ctx->cur_graph_set = found;
            ggml_opt_graph_set_load(opt_ctx);
            opt_ctx->ctx_compute = ctx_compute;
            opt_ctx->inputs      = inputs;
            opt_ctx->outputs     = outputs;
            // opt_ctx->allocated_graph still points at the graph that ran last,
            // which is a DIFFERENT graph, so ggml_opt_alloc will reset the
            // scheduler and re-split -- the incoming graph's tensors get fresh
            // data pointers instead of the ones it had before the other graph
            // resized the compute buffer under it.
            return;
        }

        // First sight of this graph: clear the graph-specific fields so that
        // ggml_opt_alloc's `gb_opt == nullptr` condition triggers a build.
        opt_ctx->graph_sets.emplace_back();
        opt_ctx->cur_graph_set         = (int) opt_ctx->graph_sets.size() - 1;
        opt_ctx->graph_sets.back().gf  = gf;
        opt_ctx->gb_grad               = nullptr;
        opt_ctx->gb_opt                = nullptr;
        opt_ctx->labels                = nullptr;
        opt_ctx->loss                  = nullptr;
        opt_ctx->pred                  = nullptr;
        opt_ctx->ncorrect              = nullptr;
        opt_ctx->grad_clip_global_norm = nullptr;
        opt_ctx->grad_accs.clear();
        opt_ctx->zero_grad_nodes.clear();
    } else {
        // Without reuse_graphs, the caller may have freed and reallocated ctx_compute
        // (possibly at the exact same address!), so never dereference old gb_grad/gb_opt.
        opt_ctx->gb_grad              = nullptr;
        opt_ctx->gb_opt               = nullptr;
        opt_ctx->allocated_graph      = nullptr;
        opt_ctx->allocated_graph_copy = nullptr;
        opt_ctx->grad_accs.clear();
        opt_ctx->zero_grad_nodes.clear();
    }

    opt_ctx->ctx_compute = ctx_compute;
    opt_ctx->gf          = gf;
    opt_ctx->inputs      = inputs;
    opt_ctx->outputs     = outputs;
}

void ggml_opt_alloc(ggml_opt_context_t opt_ctx, bool backward) {
    GGML_ASSERT(!opt_ctx->eval_ready);
    // Reset gradient accumulators at the start of each accumulation period.
    // When opt_period > 1, this zeros grad_accs before each new micro-batch group.
    // When opt_period == 1, this zeros grad_accs before every backward pass,
    // preventing stale gradient accumulation across optimizer steps.
    if (opt_ctx->build_type == GGML_OPT_BUILD_TYPE_OPT && opt_ctx->opt_i == 0) {
        if (opt_ctx->gb_grad) {
            ggml_graph_reset(opt_ctx->gb_grad);
        } else {
            for (auto & kv : opt_ctx->grad_acc_map) {
                if (kv.second && kv.second->buffer) {
                    ggml_backend_tensor_memset(kv.second, 0, 0, ggml_nbytes(kv.second));
                }
            }
            if (opt_ctx->loss_grad_acc && opt_ctx->loss_grad_acc->buffer) {
                ggml_backend_tensor_memset(opt_ctx->loss_grad_acc, 0, 0, ggml_nbytes(opt_ctx->loss_grad_acc));
            }
        }
    }
    if (backward) {
        if (opt_ctx->reuse_graphs) {
            // When reusing graphs, always select gb_opt (the superset of gb_grad) to prevent
            // graph identity changes between gb_grad and gb_opt across ubatches. Graph switching
            // triggers ggml_backend_sched_reset + reallocation, which corrupts shared tensor data
            // pointers (e.g. SET_ROWS index tensors become garbage). The extra optimizer nodes
            // execute harmlessly on non-optimizer ubatches since gradients accumulate correctly.
            opt_ctx->build_type = GGML_OPT_BUILD_TYPE_OPT;
        } else {
            const int32_t opt_i_next = (opt_ctx->opt_i + 1) % opt_ctx->opt_period;
            opt_ctx->build_type = opt_i_next == 0 ? GGML_OPT_BUILD_TYPE_OPT : GGML_OPT_BUILD_TYPE_GRAD;
        }
    } else {
        opt_ctx->build_type = opt_ctx->reuse_graphs ? GGML_OPT_BUILD_TYPE_OPT : GGML_OPT_BUILD_TYPE_FORWARD;
    }

    if (!opt_ctx->static_graphs && (!opt_ctx->reuse_graphs || opt_ctx->gb_opt == nullptr)) {
        ggml_opt_build(opt_ctx);
    }

    struct ggml_cgraph * graph = nullptr;
    switch (opt_ctx->build_type) {
        case GGML_OPT_BUILD_TYPE_FORWARD: {
            graph = opt_ctx->gf;
        } break;
        case GGML_OPT_BUILD_TYPE_GRAD: {
            graph = opt_ctx->gb_grad;
        } break;
        case GGML_OPT_BUILD_TYPE_OPT: {
            graph = opt_ctx->gb_opt;
        } break;
    }
    GGML_ASSERT(graph);

    if (opt_ctx->allocated_graph == graph) {
        opt_ctx->eval_ready = true;
        return;
    }

    // === SWITCHING TO A DIFFERENT PRE-BUILT GRAPH ===
    // ggml_gallocr_init_tensor only assigns an address to a tensor whose `data`
    // is still NULL; a tensor that already has one is left exactly as it is
    // (ggml/src/ggml-alloc.c, ggml_gallocr_init_tensor).  That is correct while
    // a graph allocator serves ONE graph, because every tensor it holds is
    // re-addressed on the same pass that resizes the buffer.  It is wrong the
    // moment two graphs take turns on one scheduler: graph B's allocation grows
    // the chunk, which FREES graph A's backing buffer, yet graph A's tensors
    // keep the `data`/`buffer` they were given before -- so returning to A
    // re-uses freed memory.  It shows up first as a crash inside
    // ggml_backend_sched_split_graph, which dereferences tensor->buffer to pick
    // a backend, before any of A's nodes have run.
    //
    // So drop the addresses of the incoming graph's own tensors and let the
    // allocator assign fresh ones.  Only tensors living in that graph's
    // ctx_compute are touched: for a non-static-graph context those are exactly
    // the ones the scheduler allocates.  Parameters, gradient accumulators and
    // the optimizer-parameter tensor live in ctx_static / ctx_cpu and keep their
    // storage -- that is what lets every graph share one AdamW moment state.
    if (!opt_ctx->static_graphs && opt_ctx->ctx_compute) {
        for (struct ggml_tensor * t = ggml_get_first_tensor(opt_ctx->ctx_compute);
             t != nullptr;
             t = ggml_get_next_tensor(opt_ctx->ctx_compute, t)) {
            if (t->buffer && (t->buffer == opt_ctx->buf_cpu ||
                    std::find(opt_ctx->buf_static.begin(), opt_ctx->buf_static.end(), t->buffer) != opt_ctx->buf_static.end())) {
                continue; // statically allocated on purpose, not the scheduler's to move
            }
            if (t->flags & GGML_TENSOR_FLAG_PARAM) {
                continue;
            }
            t->data   = nullptr;
            t->buffer = nullptr;
        }
    }

    ggml_backend_sched_reset(opt_ctx->backend_sched); // clear allocation of previous graph

    if (opt_ctx->static_graphs) {
        ggml_init_params params = {
            /*.mem_size   =*/ graph->size*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph->size, graph->grads),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_free(opt_ctx->ctx_copy);
        opt_ctx->ctx_copy = ggml_init(params);

        opt_ctx->allocated_graph_copy = dup_graph(opt_ctx->ctx_copy, graph);
    } else {
        opt_ctx->allocated_graph_copy = graph;
    }

    if (opt_ctx->offload_checkpoints && opt_ctx->allocated_graph_copy) {
        const int n_bk = ggml_backend_sched_get_n_backends(opt_ctx->backend_sched);
        ggml_backend_t cpu_bk = nullptr;
        for (int bi = 0; bi < n_bk; ++bi) {
            ggml_backend_t bk = ggml_backend_sched_get_backend(opt_ctx->backend_sched, bi);
            if (bk && ggml_backend_dev_type(ggml_backend_get_device(bk)) == GGML_BACKEND_DEVICE_TYPE_CPU) { cpu_bk = bk; break; }
        }
        if (cpu_bk && n_bk > 1) {
            for (int ni = 0; ni < opt_ctx->allocated_graph_copy->n_nodes; ++ni) {
                struct ggml_tensor * node = opt_ctx->allocated_graph_copy->nodes[ni];
                if (node && (node->flags & GGML_TENSOR_FLAG_CHECKPOINT)) {
                    ggml_backend_sched_set_tensor_backend(opt_ctx->backend_sched, node, cpu_bk);
                }
            }
        }
    }

    bool ok = ggml_backend_sched_alloc_graph(opt_ctx->backend_sched, opt_ctx->allocated_graph_copy);
    if (!ok) {
        fprintf(stderr, "%s: ggml_backend_sched_alloc_graph failed (GPU out of memory?)\n", __func__);
        fflush(stderr);
        opt_ctx->alloc_failed = true;
        opt_ctx->allocated_graph = graph;
        opt_ctx->eval_ready = true; // allow ggml_opt_eval to be called (it will check alloc_failed)
        return;
    }

    opt_ctx->alloc_failed = false;
    opt_ctx->allocated_graph = graph;

    opt_ctx->eval_ready = true;
}

enum ggml_status ggml_opt_last_compute_status(ggml_opt_context_t opt_ctx) {
    return opt_ctx->last_compute_status;
}

// ====== named optimizer state for checkpoints (ggml_opt_state_named_*, ggml_opt_state_set*) ======
// The walk ggml_opt_state_list (every state tensor of every optimizer, master copies included) is flattened to NAMES "<param name>.<key>" (".m", ".v", ".row",
// ".master", ...), so a checkpoint is independent of pointer values and graph order and a new optimizer needs no change here. Import is staged and applied by the next
// ggml_opt_eval, after the graph resets that zero the moments.
static std::vector<std::tuple<const ggml_tensor *, std::string, ggml_tensor *>> ggml_opt_state_list(ggml_opt_context_t oc);
static std::vector<std::pair<std::string, struct ggml_tensor *>> ggml_opt_state_named(ggml_opt_context_t opt_ctx) {
    std::vector<std::pair<std::string, struct ggml_tensor *>> v;
    for (const auto & e : ggml_opt_state_list(opt_ctx)) {
        v.push_back({ std::string(std::get<0>(e)->name) + "." + std::get<1>(e), std::get<2>(e) });
    }
    std::sort(v.begin(), v.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
    return v;
}

int ggml_opt_state_named_count(ggml_opt_context_t opt_ctx) {
    return (int) ggml_opt_state_named(opt_ctx).size();
}

bool ggml_opt_state_named_get(ggml_opt_context_t opt_ctx, int i, char * name, size_t name_size, struct ggml_tensor ** tensor) {
    const auto v = ggml_opt_state_named(opt_ctx);
    if (i < 0 || i >= (int) v.size() || !opt_ctx->static_allocated || !v[i].second->buffer) {
        return false;
    }
    snprintf(name, name_size, "%s", v[i].first.c_str());
    *tensor = v[i].second;
    return true;
}

void ggml_opt_state_allow_missing(ggml_opt_context_t opt_ctx, bool allow) { opt_ctx->state_allow_missing = allow; }

void ggml_opt_state_set_iter(ggml_opt_context_t opt_ctx, int64_t iter) {
    opt_ctx->pending_iter     = true;
    opt_ctx->pending_iter_val = iter;
}

void ggml_opt_state_set(ggml_opt_context_t opt_ctx, const char * name, const void * data, size_t nbytes) {
    opt_ctx->pending_state[name].assign((const uint8_t *) data, (const uint8_t *) data + nbytes);
}

const char * ggml_opt_state_error(ggml_opt_context_t opt_ctx) {
    return opt_ctx->state_error.empty() ? nullptr : opt_ctx->state_error.c_str();
}

size_t ggml_opt_state_serialize_rng(ggml_opt_context_t opt_ctx, char * buf, size_t cap) {
    std::ostringstream os;
    os << opt_ctx->rng;
    const std::string s = os.str();
    if (buf && cap >= s.size()) {
        memcpy(buf, s.data(), s.size());
    }
    return s.size();
}

bool ggml_opt_state_restore_rng(ggml_opt_context_t opt_ctx, const char * buf, size_t n) {
    std::istringstream is(std::string(buf, n));
    std::mt19937 r;
    is >> r;
    if (is.fail()) {
        return false;
    }
    opt_ctx->rng = r;
    return true;
}

// Writes the pending state into the live tensors. false = the state did not fit (state_error says why); the caller finishes the context like a failed compute.
static bool ggml_opt_apply_pending_state(ggml_opt_context_t opt_ctx) {
    if (opt_ctx->pending_state.empty() && !opt_ctx->pending_iter) {
        return true;
    }
    if (!opt_ctx->static_allocated) {
        return true;   // the momenta do not exist yet
    }
    // legacy AdamW (F32 parameters) creates its moments with the first backward graph; BF16 / F16 parameters keep theirs in ex_map instead (grad_m_map stays empty for good)
    if (opt_ctx->optimizer == GGML_OPT_OPTIMIZER_TYPE_ADAMW && !opt_ctx->pending_state.empty() && opt_ctx->grad_m_map.empty() && opt_ctx->ex_map.empty()) {
        return true;
    }
    bool master_written = false;
    for (const auto & kv : ggml_opt_state_named(opt_ctx)) {
        auto it = opt_ctx->pending_state.find(kv.first);
        if (it == opt_ctx->pending_state.end()) {
            if (opt_ctx->state_allow_missing) {
                continue;   // an old checkpoint without moments: the caller asked for them to start from zero
            }
            opt_ctx->state_error = "the checkpoint has no optimizer state '" + kv.first + "'";
            return false;
        }
        if (it->second.size() != ggml_nbytes(kv.second)) {
            opt_ctx->state_error = "optimizer state '" + kv.first + "' is " + std::to_string(it->second.size()) + " bytes in the checkpoint, " + std::to_string(ggml_nbytes(kv.second)) + " here";
            return false;
        }
        ggml_backend_tensor_set(kv.second, it->second.data(), 0, it->second.size());
        if (kv.first.size() > 7 && kv.first.compare(kv.first.size() - 7, 7, ".master") == 0) master_written = true;
        opt_ctx->pending_state.erase(it);
    }
    if (!opt_ctx->pending_state.empty()) {
        opt_ctx->state_error = "the checkpoint has optimizer state '" + opt_ctx->pending_state.begin()->first + "' that this run does not have (another optimizer?)";
        return false;
    }
    if (master_written) {
        opt_ctx->master_dirty = false;   // the F32 master copies came from the checkpoint: do not re-seed them from the rounded parameters
    }
    if (opt_ctx->pending_iter) {
        opt_ctx->iter = opt_ctx->pending_iter_val;
        opt_ctx->pending_iter = false;
    }
    return true;
}

void ggml_opt_eval(ggml_opt_context_t opt_ctx, ggml_opt_result_t result) {
    // POISON GUARD, BEFORE ANY BACKEND WORK. Clearing eval_ready on the failure
    // path is not permanent: ggml_opt_alloc sets it true again, so a caller who
    // did not check the status could allocate and step straight back into a
    // context whose parameters may hold a partial optimizer update. Refuse here
    // instead. The status stays as it was, so the caller's later query still
    // names the ORIGINAL failure rather than this refusal.
    if (opt_ctx->last_compute_status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "%s: refusing to run: an earlier graph_compute failed with status %d; "
                        "the parameters may hold a partial update and this context is finished\n",
                __func__, (int) opt_ctx->last_compute_status);
        fflush(stderr);
        opt_ctx->eval_ready = false;
        return;
    }

    GGML_ASSERT(opt_ctx->eval_ready);

    if (!ggml_opt_apply_pending_state(opt_ctx)) {
        fprintf(stderr, "%s: cannot restore the optimizer state: %s\n", __func__, opt_ctx->state_error.c_str());
        fflush(stderr);
        opt_ctx->last_compute_status = GGML_STATUS_FAILED;
        opt_ctx->eval_ready = false;
        return;
    }

    if (opt_ctx->alloc_failed) {
        fprintf(stderr, "%s: skipping eval - graph allocation failed (GPU out of memory)\n", __func__);
        fflush(stderr);
        opt_ctx->eval_ready = false;
        return;
    }

    if (opt_ctx->allocated_graph == opt_ctx->gb_opt) {
        const ggml_opt_optimizer_params & opt_pars = opt_ctx->get_opt_pars(opt_ctx->get_opt_pars_ud);

        // With reuse_graphs the gb_opt graph (which contains the OPT_STEP nodes) runs
        // on every ubatch, but the optimizer step must only fire on the LAST ubatch of
        // each accumulation period — otherwise weights get updated with partial sums
        // (after ubatch k of period N: weights have absorbed gradients of size 1,2,…,k+1
        // in successive updates, total over-application factor sum_{i=1}^{k+1} i).  On
        // non-step ubatches we pin alpha=0 / beta1=beta2=1 / wd=0 so AdamW & SGD become
        // identity ops while gradient accumulation (a separate ADD into grad_acc) keeps
        // working as intended.
        const bool is_step_ubatch = !opt_ctx->forward_only &&
            (!opt_ctx->reuse_graphs || ((opt_ctx->opt_i + 1) % opt_ctx->opt_period == 0));

        switch (opt_ctx->optimizer) {
            case GGML_OPT_OPTIMIZER_TYPE_ADAMW: {
                GGML_ASSERT(opt_pars.adamw.alpha > 0.0f);
                GGML_ASSERT(opt_pars.adamw.beta1 >= 0.0f);
                GGML_ASSERT(opt_pars.adamw.beta1 <= 1.0f);
                GGML_ASSERT(opt_pars.adamw.beta2 >= 0.0f);
                GGML_ASSERT(opt_pars.adamw.beta2 <= 1.0f);
                GGML_ASSERT(opt_pars.adamw.eps >= 0.0f);
                GGML_ASSERT(opt_pars.adamw.wd >= 0.0f);
                GGML_ASSERT(opt_pars.adamw.wd <= 1.0f);

                const float alpha = is_step_ubatch ? opt_pars.adamw.alpha : 0.0f;
                const float beta1 = is_step_ubatch ? opt_pars.adamw.beta1 : 1.0f;
                const float beta2 = is_step_ubatch ? opt_pars.adamw.beta2 : 1.0f;
                const float wd    = is_step_ubatch ? opt_pars.adamw.wd    : 0.0f;

                // beta1, beta2 after applying warmup — only meaningful on a step
                // ubatch; on intermediate ubatches m/v aren't touched (beta=1) so the
                // values don't matter, but compute against the real iter to keep the
                // step ubatch math equivalent to the non-reuse_graphs path.
                const float beta1h = is_step_ubatch
                    ? 1.0f / (1.0f - powf(opt_pars.adamw.beta1, opt_ctx->iter)) : 1.0f;
                const float beta2h = is_step_ubatch
                    ? 1.0f / (1.0f - powf(opt_pars.adamw.beta2, opt_ctx->iter)) : 1.0f;

                float adamw_par_data[7];
                adamw_par_data[0] = alpha;
                adamw_par_data[1] = beta1;
                adamw_par_data[2] = beta2;
                adamw_par_data[3] = opt_pars.adamw.eps;
                adamw_par_data[4] = wd;
                adamw_par_data[5] = beta1h;
                adamw_par_data[6] = beta2h;
                ggml_backend_tensor_set(opt_ctx->opt_step_params, adamw_par_data, 0, sizeof(adamw_par_data));
            } break;
            case GGML_OPT_OPTIMIZER_TYPE_SGD: {
                GGML_ASSERT(opt_pars.sgd.alpha > 0.0f);
                GGML_ASSERT(opt_pars.sgd.wd >= 0.0f);
                GGML_ASSERT(opt_pars.sgd.wd <= 1.0f);
                float sgd_par_data[2];
                sgd_par_data[0] = is_step_ubatch ? opt_pars.sgd.alpha : 0.0f;
                sgd_par_data[1] = is_step_ubatch ? opt_pars.sgd.wd    : 0.0f;
                ggml_backend_tensor_set(opt_ctx->opt_step_params, sgd_par_data, 0, sizeof(sgd_par_data));
            } break;
            default:
                break;   // the new optimizers only use the GGML_OP_OPT_STEP_EX vector below
        }

        {   // GGML_OP_OPT_STEP_EX vectors (F32[16]); `active` 0 makes the op the identity on a non-step ubatch (state untouched)
            const float t = (float) opt_ctx->iter;
            const uint32_t t32 = (uint32_t) opt_ctx->iter;
            auto fill_pv = [&](enum ggml_opt_optimizer_type type, struct ggml_tensor * dst) {
                float pv[GGML_OPT_STEP_N_PARS] = {};
                switch (type) {
                    case GGML_OPT_OPTIMIZER_TYPE_ADAMW:
                        pv[GGML_OPT_STEP_PAR_LR] = opt_pars.adamw.alpha; pv[GGML_OPT_STEP_PAR_BETA1] = opt_pars.adamw.beta1; pv[GGML_OPT_STEP_PAR_BETA2] = opt_pars.adamw.beta2;
                        pv[GGML_OPT_STEP_PAR_EPS] = opt_pars.adamw.eps; pv[GGML_OPT_STEP_PAR_WD] = opt_pars.adamw.wd;
                        pv[GGML_OPT_STEP_PAR_BETA1H] = 1.0f / (1.0f - powf(opt_pars.adamw.beta1, t));
                        pv[GGML_OPT_STEP_PAR_BETA2H] = 1.0f / (1.0f - powf(opt_pars.adamw.beta2, t));
                        break;
                    case GGML_OPT_OPTIMIZER_TYPE_ADAMW8BIT:
                        pv[GGML_OPT_STEP_PAR_LR] = opt_pars.adamw8bit.alpha; pv[GGML_OPT_STEP_PAR_BETA1] = opt_pars.adamw8bit.beta1; pv[GGML_OPT_STEP_PAR_BETA2] = opt_pars.adamw8bit.beta2;
                        pv[GGML_OPT_STEP_PAR_EPS] = opt_pars.adamw8bit.eps; pv[GGML_OPT_STEP_PAR_WD] = opt_pars.adamw8bit.wd;
                        pv[GGML_OPT_STEP_PAR_BETA1H] = 1.0f / (1.0f - powf(opt_pars.adamw8bit.beta1, t));
                        pv[GGML_OPT_STEP_PAR_BETA2H] = 1.0f / (1.0f - powf(opt_pars.adamw8bit.beta2, t));
                        break;
                    case GGML_OPT_OPTIMIZER_TYPE_ADAMW4BIT: {
                        const float b1 = opt_pars.adamw4bit.beta1 != 0.0f ? opt_pars.adamw4bit.beta1 : 0.9f;
                        const float b2 = opt_pars.adamw4bit.beta2 != 0.0f ? opt_pars.adamw4bit.beta2 : 0.999f;
                        pv[GGML_OPT_STEP_PAR_LR] = opt_pars.adamw4bit.alpha; pv[GGML_OPT_STEP_PAR_BETA1] = b1; pv[GGML_OPT_STEP_PAR_BETA2] = b2;
                        pv[GGML_OPT_STEP_PAR_EPS] = opt_pars.adamw4bit.eps > 0.0f ? opt_pars.adamw4bit.eps : 1e-8f;
                        pv[GGML_OPT_STEP_PAR_WD]  = opt_pars.adamw4bit.wd;
                        pv[GGML_OPT_STEP_PAR_BETA1H] = 1.0f / (1.0f - powf(b1, t));
                        pv[GGML_OPT_STEP_PAR_BETA2H] = 1.0f / (1.0f - powf(b2, t));
                    } break;
                    case GGML_OPT_OPTIMIZER_TYPE_LION:
                        pv[GGML_OPT_STEP_PAR_LR] = opt_pars.lion.alpha; pv[GGML_OPT_STEP_PAR_BETA1] = opt_pars.lion.beta1; pv[GGML_OPT_STEP_PAR_BETA2] = opt_pars.lion.beta2;
                        pv[GGML_OPT_STEP_PAR_WD] = opt_pars.lion.wd;
                        break;
                    case GGML_OPT_OPTIMIZER_TYPE_LION8BIT: {
                        const float b1 = opt_pars.lion8bit.beta1 != 0.0f ? opt_pars.lion8bit.beta1 : 0.9f;
                        const float b2 = opt_pars.lion8bit.beta2 != 0.0f ? opt_pars.lion8bit.beta2 : 0.99f;
                        pv[GGML_OPT_STEP_PAR_LR] = opt_pars.lion8bit.alpha; pv[GGML_OPT_STEP_PAR_BETA1] = b1; pv[GGML_OPT_STEP_PAR_BETA2] = b2;
                        pv[GGML_OPT_STEP_PAR_WD] = opt_pars.lion8bit.wd;
                    } break;
                    case GGML_OPT_OPTIMIZER_TYPE_LION4BIT: {
                        const float b1 = opt_pars.lion4bit.beta1 != 0.0f ? opt_pars.lion4bit.beta1 : 0.9f;
                        const float b2 = opt_pars.lion4bit.beta2 != 0.0f ? opt_pars.lion4bit.beta2 : 0.99f;
                        pv[GGML_OPT_STEP_PAR_LR] = opt_pars.lion4bit.alpha; pv[GGML_OPT_STEP_PAR_BETA1] = b1; pv[GGML_OPT_STEP_PAR_BETA2] = b2;
                        pv[GGML_OPT_STEP_PAR_WD] = opt_pars.lion4bit.wd;
                    } break;
                    case GGML_OPT_OPTIMIZER_TYPE_ADOPT: {
                        const float b1 = opt_pars.adopt.beta1 != 0.0f ? opt_pars.adopt.beta1 : 0.9f;
                        const float b2 = opt_pars.adopt.beta2 != 0.0f ? opt_pars.adopt.beta2 : 0.9999f;
                        pv[GGML_OPT_STEP_PAR_LR]     = opt_pars.adopt.alpha;
                        pv[GGML_OPT_STEP_PAR_BETA1]  = b1;
                        pv[GGML_OPT_STEP_PAR_BETA2]  = b2;
                        pv[GGML_OPT_STEP_PAR_EPS]    = opt_pars.adopt.eps > 0.0f ? opt_pars.adopt.eps : 1e-6f;
                        pv[GGML_OPT_STEP_PAR_WD]     = opt_pars.adopt.wd;
                        pv[GGML_OPT_STEP_PAR_BETA1H] = 1.0f / (1.0f - powf(b1, t));
                    } break;
                    case GGML_OPT_OPTIMIZER_TYPE_APOLLO: {
                        const float b1 = opt_pars.apollo.beta1 != 0.0f ? opt_pars.apollo.beta1 : 0.9f;
                        const float b2 = opt_pars.apollo.beta2 != 0.0f ? opt_pars.apollo.beta2 : 0.999f;
                        pv[GGML_OPT_STEP_PAR_LR]       = opt_pars.apollo.alpha;
                        pv[GGML_OPT_STEP_PAR_BETA1]    = b1;
                        pv[GGML_OPT_STEP_PAR_BETA2]    = b2;
                        pv[GGML_OPT_STEP_PAR_EPS]      = opt_pars.apollo.eps > 0.0f ? opt_pars.apollo.eps : 1e-8f;
                        pv[GGML_OPT_STEP_PAR_WD]       = opt_pars.apollo.wd;
                        pv[GGML_OPT_STEP_PAR_BETA1H]   = 1.0f / (1.0f - powf(b1, t));
                        pv[GGML_OPT_STEP_PAR_BETA2H]   = 1.0f / (1.0f - powf(b2, t));
                        pv[GGML_OPT_STEP_PAR_INTERVAL] = (float) (opt_pars.apollo.interval > 0 ? opt_pars.apollo.interval : 200);
                    } break;
                    case GGML_OPT_OPTIMIZER_TYPE_DION:
                        pv[GGML_OPT_STEP_PAR_LR]    = opt_pars.dion.alpha;
                        pv[GGML_OPT_STEP_PAR_BETA1] = opt_pars.dion.mu != 0.0f ? opt_pars.dion.mu : 0.95f;
                        pv[GGML_OPT_STEP_PAR_RHO]   = opt_pars.dion.rho > 0.0f ? opt_pars.dion.rho : 0.2f;
                        pv[GGML_OPT_STEP_PAR_EPS]   = opt_pars.dion.eps > 0.0f ? opt_pars.dion.eps : 1e-8f;
                        pv[GGML_OPT_STEP_PAR_WD]    = opt_pars.dion.wd;
                        break;
                    case GGML_OPT_OPTIMIZER_TYPE_DION3:
                        pv[GGML_OPT_STEP_PAR_LR]    = opt_pars.dion3.alpha;
                        pv[GGML_OPT_STEP_PAR_BETA1] = opt_pars.dion3.mu != 0.0f ? opt_pars.dion3.mu : 0.95f;
                        pv[GGML_OPT_STEP_PAR_RHO]   = opt_pars.dion3.rho > 0.0f ? opt_pars.dion3.rho : 0.2f;
                        pv[GGML_OPT_STEP_PAR_EPS]   = opt_pars.dion3.eps > 0.0f ? opt_pars.dion3.eps : 1e-8f;
                        pv[GGML_OPT_STEP_PAR_WD]    = opt_pars.dion3.wd;
                        break;
                    case GGML_OPT_OPTIMIZER_TYPE_MARS_M: {
                        const float b1 = opt_pars.mars_m.beta1 != 0.0f ? opt_pars.mars_m.beta1 : 0.95f;
                        const float b2 = opt_pars.mars_m.beta2 != 0.0f ? opt_pars.mars_m.beta2 : 0.99f;
                        pv[GGML_OPT_STEP_PAR_LR]         = opt_pars.mars_m.alpha;
                        pv[GGML_OPT_STEP_PAR_BETA1]      = b1;
                        pv[GGML_OPT_STEP_PAR_BETA2]      = b2;
                        pv[GGML_OPT_STEP_PAR_EPS]        = opt_pars.mars_m.eps > 0.0f ? opt_pars.mars_m.eps : 1e-8f;
                        pv[GGML_OPT_STEP_PAR_WD]         = opt_pars.mars_m.wd;
                        pv[GGML_OPT_STEP_PAR_BETA1H]     = 1.0f / (1.0f - powf(b1, t));
                        pv[GGML_OPT_STEP_PAR_BETA2H]     = 1.0f / (1.0f - powf(b2, t));
                        pv[GGML_OPT_STEP_PAR_MARS_GAMMA] = opt_pars.mars_m.gamma > 0.0f ? opt_pars.mars_m.gamma : 0.025f;
                    } break;
                    case GGML_OPT_OPTIMIZER_TYPE_SCHEDULE_FREE: {
                        const float b1 = opt_pars.schedule_free.beta1 > 0.0f ? opt_pars.schedule_free.beta1 : 0.9f;
                        const float b2 = opt_pars.schedule_free.beta2 > 0.0f ? opt_pars.schedule_free.beta2 : 0.999f;
                        opt_ctx->sf_last_beta = b1;
                        pv[GGML_OPT_STEP_PAR_LR]      = opt_pars.schedule_free.alpha;
                        pv[GGML_OPT_STEP_PAR_BETA1]   = b1;
                        pv[GGML_OPT_STEP_PAR_BETA2]   = b2;
                        pv[GGML_OPT_STEP_PAR_EPS]     = opt_pars.schedule_free.eps > 0.0f ? opt_pars.schedule_free.eps : 1e-8f;
                        pv[GGML_OPT_STEP_PAR_WD]      = opt_pars.schedule_free.wd;
                        pv[GGML_OPT_STEP_PAR_BETA1H]  = 1.0f / (1.0f - powf(b1, t));
                        pv[GGML_OPT_STEP_PAR_BETA2H]  = 1.0f / (1.0f - powf(b2, t));
                        pv[GGML_OPT_STEP_PAR_SF_BETA] = b1;
                        pv[GGML_OPT_STEP_PAR_SF_MODE] = 0.0f;
                    } break;
                    case GGML_OPT_OPTIMIZER_TYPE_ADAFACTOR:
                        pv[GGML_OPT_STEP_PAR_LR] = opt_pars.adafactor.alpha; pv[GGML_OPT_STEP_PAR_WD] = opt_pars.adafactor.wd;
                        pv[GGML_OPT_STEP_PAR_CLIP_D] = opt_pars.adafactor.clip_d > 0.0f ? opt_pars.adafactor.clip_d : 1.0f;
                        pv[GGML_OPT_STEP_PAR_BETA2]  = opt_pars.adafactor.decay;   // 0 = the default exponent 0.8 (decided by the kernels)
                        break;
                    case GGML_OPT_OPTIMIZER_TYPE_SGDM:
                        pv[GGML_OPT_STEP_PAR_LR] = opt_pars.sgdm.alpha; pv[GGML_OPT_STEP_PAR_WD] = opt_pars.sgdm.wd; pv[GGML_OPT_STEP_PAR_MOMENTUM] = opt_pars.sgdm.momentum;
                        break;
                    case GGML_OPT_OPTIMIZER_TYPE_SGD:   // SGD on a BF16 / F16 parameter: momentum 0
                        pv[GGML_OPT_STEP_PAR_LR] = opt_pars.sgd.alpha; pv[GGML_OPT_STEP_PAR_WD] = opt_pars.sgd.wd;
                        break;
                    case GGML_OPT_OPTIMIZER_TYPE_MEQMUON:   // a zero-initialised appended struct means "default" (mu 0.95, rho 0.2)
                        pv[GGML_OPT_STEP_PAR_LR] = opt_pars.meqmuon.alpha; pv[GGML_OPT_STEP_PAR_WD] = opt_pars.meqmuon.wd;
                        pv[GGML_OPT_STEP_PAR_BETA1] = opt_pars.meqmuon.mu != 0.0f ? opt_pars.meqmuon.mu : 0.95f;
                        pv[GGML_OPT_STEP_PAR_RHO]   = opt_pars.meqmuon.rho > 0.0f ? opt_pars.meqmuon.rho : 0.2f;
                        break;
                    case GGML_OPT_OPTIMIZER_TYPE_NORMUON:
                        pv[GGML_OPT_STEP_PAR_LR] = opt_pars.normuon.alpha; pv[GGML_OPT_STEP_PAR_WD] = opt_pars.normuon.wd;
                        pv[GGML_OPT_STEP_PAR_BETA1] = opt_pars.normuon.beta1 != 0.0f ? opt_pars.normuon.beta1 : 0.95f;
                        pv[GGML_OPT_STEP_PAR_BETA2] = opt_pars.normuon.beta2 != 0.0f ? opt_pars.normuon.beta2 : 0.95f;
                        pv[GGML_OPT_STEP_PAR_EPS]   = opt_pars.normuon.eps > 0.0f ? opt_pars.normuon.eps : 1e-8f;
                        pv[GGML_OPT_STEP_PAR_RHO]   = opt_pars.normuon.rho > 0.0f ? opt_pars.normuon.rho : 0.2f;
                        break;
                    case GGML_OPT_OPTIMIZER_TYPE_RESQADAM: {
                        const float b1 = opt_pars.resqadam.beta1 != 0.0f ? opt_pars.resqadam.beta1 : 0.9f;
                        const float b2 = opt_pars.resqadam.beta2 != 0.0f ? opt_pars.resqadam.beta2 : 0.999f;
                        pv[GGML_OPT_STEP_PAR_LR]       = opt_pars.resqadam.alpha;
                        pv[GGML_OPT_STEP_PAR_WD]       = opt_pars.resqadam.wd;
                        pv[GGML_OPT_STEP_PAR_BETA1]    = b1;
                        pv[GGML_OPT_STEP_PAR_BETA2]    = b2;
                        pv[GGML_OPT_STEP_PAR_EPS]      = opt_pars.resqadam.eps > 0.0f ? opt_pars.resqadam.eps : 1e-8f;
                        pv[GGML_OPT_STEP_PAR_BETA1H]   = 1.0f / (1.0f - powf(b1, t));
                        pv[GGML_OPT_STEP_PAR_BETA2H]   = 1.0f / (1.0f - powf(b2, t));
                        pv[GGML_OPT_STEP_PAR_INTERVAL] = (float) (opt_pars.resqadam.interval > 0 ? opt_pars.resqadam.interval : 400);
                    } break;
                    default: break;
                }
                pv[GGML_OPT_STEP_PAR_STEP_F] = t;
                memcpy(&pv[GGML_OPT_STEP_PAR_STEP_U32], &t32, sizeof(t32));
                pv[GGML_OPT_STEP_PAR_ACTIVE]        = is_step_ubatch ? 1.0f : 0.0f;
                pv[GGML_OPT_STEP_PAR_CAUTIOUS]      = opt_ctx->cautious ? 1.0f : 0.0f;
                pv[GGML_OPT_STEP_PAR_CWD]           = opt_ctx->cautious_wd ? 1.0f : 0.0f;
                pv[GGML_OPT_STEP_PAR_POLAR_EXPRESS] = opt_ctx->polar_express ? 1.0f : 0.0f;
                if (dst) {
                    ggml_backend_tensor_set(dst, pv, 0, sizeof(pv));
                }
            };
            if (!opt_ctx->forward_only && opt_ctx->sf_eval_mode) {
                ggml_opt_schedule_free_set_eval(opt_ctx, false);
            }
            fill_pv(opt_ctx->optimizer, opt_ctx->opt_step_pars_ex);
            for (const auto & kv : opt_ctx->pars_ex_extra) {
                fill_pv((enum ggml_opt_optimizer_type) kv.first, kv.second);
            }
        }

        // Set gradient clipping max norm if active
        if (opt_ctx->grad_clip_max_norm) {
            float max_norm = opt_ctx->max_grad_norm;
            ggml_backend_tensor_set(opt_ctx->grad_clip_max_norm, &max_norm, 0, sizeof(float));
        }
    }

    // FORWARD-ONLY on the superset graph: the optimizer half is neutral (is_step_ubatch above), but the BACKWARD half still ran and ADDED this eval's gradient into the
    // gradient accumulators. At the start of a period (opt_i == 0) ggml_opt_alloc zeroes them again, so that was invisible; an eval between two ubatches of one accumulation
    // period leaked its gradient into the next real step. The backward pass is seeded from the loss accumulator (1.0 after ggml_graph_reset); seeding it with 0 for this
    // compute makes every contribution exactly 0 (the backward ops are linear in the incoming gradient) and the seed is restored right after.
    if (opt_ctx->master_dirty && !opt_ctx->forward_only && opt_ctx->allocated_graph == opt_ctx->gb_opt) {
        if (opt_ctx->zero_on) { ggml_opt_zero_sync_master(opt_ctx); } else { ggml_opt_sync_master(opt_ctx); }
    }
    const bool seed_zero = opt_ctx->forward_only && opt_ctx->allocated_graph == opt_ctx->gb_opt && opt_ctx->loss_grad_acc && opt_ctx->loss_grad_acc->buffer;
    if (seed_zero) {
        const float zerof = 0.0f;
        ggml_backend_tensor_set(opt_ctx->loss_grad_acc, &zerof, 0, sizeof(float));
    }
    zero3_pf_arm(opt_ctx, opt_ctx->allocated_graph_copy);
    enum ggml_status compute_status = ggml_backend_sched_graph_compute(opt_ctx->backend_sched, opt_ctx->allocated_graph_copy);
    zero3_pf_disarm(opt_ctx, compute_status != GGML_STATUS_SUCCESS);
    if (seed_zero) {
        const float onef = 1.0f;
        ggml_backend_tensor_set(opt_ctx->loss_grad_acc, &onef, 0, sizeof(float));
    }
    if (compute_status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "%s: graph_compute failed with status %d\n", __func__, (int)compute_status);
        fflush(stderr);
        // RETURN, do not fall through. Everything below this point reads
        // tensors the failed graph was supposed to write: the counters advance
        // as though a step happened, and the loss is read straight out of
        // opt_ctx->loss, which on a failure still holds whatever the last
        // SUCCESSFUL eval left there. That stale value was then appended to
        // `result` as a fresh datapoint -- a failed step and a repeated good
        // one are indistinguishable to the caller, and the loss trace shows
        // nothing wrong. Verified with a CPU abort callback: two evals, the
        // second aborted, produced ndata 2 with both losses 0.250000000 and
        // the weight unchanged at 0.490000010.
        //
        // eval_ready is cleared, but that alone is NOT permanent, because
        // ggml_opt_alloc sets it true again. What makes this terminal is the
        // sticky status plus the poison guard at the top of this function: a
        // later alloc is allowed, and the eval it enables refuses before any
        // backend work. The context must be recreated to train again.
        opt_ctx->last_compute_status = compute_status;
        opt_ctx->eval_ready          = false;
        return;
    }

    if (opt_ctx->zero3_failed) {   // a gather / reduce-scatter inside the graph failed (a custom op cannot return a status): the parameters of this step are not real
        fprintf(stderr, "%s: a stage-3 collective failed during the compute\n", __func__);
        fflush(stderr);
        opt_ctx->last_compute_status = GGML_STATUS_FAILED;
        opt_ctx->eval_ready          = false;
        return;
    }

    // ZeRO stage 2: this micro-batch's gradient goes into the owned range now (every rank, every micro-batch, the same order)
    if (opt_ctx->zero_on && opt_ctx->zero.stage == 2 && !opt_ctx->forward_only && opt_ctx->allocated_graph == opt_ctx->gb_opt) {
        if (!ggml_opt_zero_accumulate(opt_ctx)) {
            fprintf(stderr, "%s: zero gradient reduce-scatter failed\n", __func__);
            fflush(stderr);
            opt_ctx->last_compute_status = GGML_STATUS_FAILED;
            opt_ctx->eval_ready          = false;
            return;
        }
    }

    // Data parallelism: on the last ubatch of an accumulation period the accumulators hold this rank's gradient. dp_reduce turns
    // them into the mean over the ranks, then the step graph applies it. A failure here is as final as a failed compute (the
    // ranks are out of step, or the parameters hold a partial update), so it poisons the context the same way.
    const bool dp_step = opt_ctx->dp_reduce && !opt_ctx->forward_only && opt_ctx->allocated_graph == opt_ctx->gb_opt &&
        (opt_ctx->opt_i + 1) % opt_ctx->opt_period == 0;
    if (dp_step) {
        enum ggml_status dp_status = GGML_STATUS_SUCCESS;
        const int n_dp = (int) opt_ctx->dp_grads.size();
        if (!opt_ctx->dp_reduce(opt_ctx->dp_grads.data(), n_dp, opt_ctx->dp_ud)) {
            fprintf(stderr, "%s: data parallel gradient reduction failed\n", __func__);
            dp_status = GGML_STATUS_FAILED;
        } else {
            dp_status = opt_ctx->gb_step ? ggml_backend_sched_graph_compute(opt_ctx->sched_step, opt_ctx->gb_step) : GGML_STATUS_SUCCESS;
            if (dp_status != GGML_STATUS_SUCCESS) {
                fprintf(stderr, "%s: optimizer step graph failed with status %d\n", __func__, (int) dp_status);
            } else if (opt_ctx->dp_post_step && !opt_ctx->dp_post_step(opt_ctx->dp_params.data(), n_dp, opt_ctx->dp_ud)) {
                fprintf(stderr, "%s: data parallel post-step hook failed\n", __func__);
                dp_status = GGML_STATUS_FAILED;
            }
        }
        if (dp_status != GGML_STATUS_SUCCESS) {
            fflush(stderr);
            opt_ctx->last_compute_status = dp_status;
            opt_ctx->eval_ready          = false;
            return;
        }
    }

    if (!opt_ctx->forward_only) {
        // `iter` counts OPTIMIZER STEPS, not ubatches. With reuse_graphs every
        // ubatch runs gb_opt (the superset graph) and the intermediate ones are
        // neutered to identity ops by is_step_ubatch above, so counting every
        // gb_opt execution here inflated iter by opt_period. That only feeds the
        // AdamW bias correction, but the correction is then computed against a
        // count the moments never saw: with opt_period 4 and beta2 0.999, the
        // step at update 100 comes out about 1.86x too large
        // (sqrt((1-b2^(4t))/(1-b2^t)) * (1-b1^t)/(1-b1^(4t))). Confirmed with a
        // scalar repro: identical mean gradients gave w = .490000/.480006/.470021
        // at accum 1 and .494189/.487529/.479999 at accum 4, which must match.
        // accum 1 is unaffected, which is why this hid for so long.
        const bool ran_opt_graph = opt_ctx->allocated_graph == opt_ctx->gb_opt;
        const bool stepped = opt_ctx->dp_reduce ? dp_step : (ran_opt_graph &&
            (!opt_ctx->reuse_graphs || ((opt_ctx->opt_i + 1) % opt_ctx->opt_period == 0)));
        opt_ctx->iter += stepped;
        opt_ctx->opt_i = (opt_ctx->opt_i + 1) % opt_ctx->opt_period;
    }

    if (!opt_ctx->static_graphs && !opt_ctx->reuse_graphs) {
        opt_ctx->gf                   = nullptr;
        opt_ctx->gb_grad              = nullptr;
        opt_ctx->gb_opt               = nullptr;
        opt_ctx->allocated_graph      = nullptr;
        opt_ctx->allocated_graph_copy = nullptr;
    }

    opt_ctx->eval_ready = false;

    if (!result) {
        return;
    }

    if (result->ndata == 0) {
        result->loss_per_datapoint = opt_ctx->loss_per_datapoint;
        result->opt_period         = opt_ctx->opt_period;
    } else {
        GGML_ASSERT(result->loss_per_datapoint == opt_ctx->loss_per_datapoint);
        GGML_ASSERT(result->opt_period         == opt_ctx->opt_period);
    }

    const int64_t ndata = opt_ctx->outputs->ne[1];
    GGML_ASSERT(result->ndata == ndata*int64_t(result->loss.size()) && "varying batch size not supported");
    result->ndata += ndata;

    GGML_ASSERT(ggml_is_scalar(opt_ctx->loss));
    GGML_ASSERT(opt_ctx->loss->type == GGML_TYPE_F32);
    float loss;
    ggml_backend_tensor_get(opt_ctx->loss, &loss, 0, ggml_nbytes(opt_ctx->loss));
    result->loss.push_back(loss);

    if (opt_ctx->pred) {
        GGML_ASSERT(opt_ctx->pred->type == GGML_TYPE_I32);
        std::vector<int32_t> pred(ndata);
        ggml_backend_tensor_get(opt_ctx->pred, pred.data(), 0, ggml_nbytes(opt_ctx->pred));
        result->pred.insert(result->pred.end(), pred.begin(), pred.end());
    }

    if (!opt_ctx->ncorrect || result->ncorrect < 0) {
        result->ncorrect = -1;
        return;
    }

    GGML_ASSERT(ggml_is_scalar(opt_ctx->ncorrect));
    GGML_ASSERT(opt_ctx->ncorrect->type == GGML_TYPE_I64);
    int64_t ncorrect;
    ggml_backend_tensor_get(opt_ctx->ncorrect, &ncorrect, 0, ggml_nbytes(opt_ctx->ncorrect));
    result->ncorrect += ncorrect;
}

// ====== High-Level Functions ======

enum ggml_status ggml_opt_epoch(
        ggml_opt_context_t      opt_ctx,
        ggml_opt_dataset_t      dataset,
        ggml_opt_result_t       result_train,
        ggml_opt_result_t       result_eval,
        int64_t                 idata_split,
        ggml_opt_epoch_callback callback_train,
        ggml_opt_epoch_callback callback_eval) {
    GGML_ASSERT(ggml_opt_static_graphs(opt_ctx) && "ggml_opt_epoch requires static graphs");
    struct ggml_tensor * inputs = ggml_opt_inputs(opt_ctx);
    struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
    struct ggml_tensor * data   = ggml_opt_dataset_data(dataset);
    GGML_ASSERT(data->ne[0] == inputs->ne[0]);

    const int64_t ndata       =   data->ne[1];
    const int64_t ndata_batch = inputs->ne[1];

    GGML_ASSERT(data->ne[1] % inputs->ne[1] == 0);
    const int64_t nbatches = ndata/ndata_batch;

    idata_split = idata_split < 0 ? ndata : idata_split;
    GGML_ASSERT(idata_split % ndata_batch == 0);
    const int64_t ibatch_split = idata_split / ndata_batch;

    int64_t ibatch = 0;
    int64_t t_loop_start = ggml_time_us();
    for (; ibatch < ibatch_split; ++ibatch) {
        ggml_opt_alloc(opt_ctx, /*backward =*/ true);
        if (ggml_opt_alloc_failed(opt_ctx)) { return GGML_STATUS_ALLOC_FAILED; }
        ggml_opt_dataset_get_batch(dataset, inputs, labels, ibatch);
        ggml_opt_eval(opt_ctx, result_train);
        if (ggml_opt_last_compute_status(opt_ctx) != GGML_STATUS_SUCCESS) {
            return ggml_opt_last_compute_status(opt_ctx);
        }
        if (callback_train) {
            callback_train(true, opt_ctx, dataset, result_train, ibatch+1, ibatch_split, t_loop_start);
        }
    }
    t_loop_start = ggml_time_us();
    for (; ibatch < nbatches; ++ibatch) {
        ggml_opt_alloc(opt_ctx, /*backward =*/ false);
        if (ggml_opt_alloc_failed(opt_ctx)) { return GGML_STATUS_ALLOC_FAILED; }
        ggml_opt_dataset_get_batch(dataset, inputs, labels, ibatch);
        ggml_opt_eval(opt_ctx, result_eval);
        if (ggml_opt_last_compute_status(opt_ctx) != GGML_STATUS_SUCCESS) {
            return ggml_opt_last_compute_status(opt_ctx);
        }
        if (callback_eval) {
            callback_eval(false, opt_ctx, dataset, result_eval, ibatch+1-ibatch_split, nbatches-ibatch_split, t_loop_start);
        }
    }
    return ggml_opt_last_compute_status(opt_ctx);
}

void ggml_opt_epoch_callback_progress_bar(
        bool               train,
        ggml_opt_context_t opt_ctx,
        ggml_opt_dataset_t dataset,
        ggml_opt_result_t  result,
        int64_t            ibatch,
        int64_t            ibatch_max,
        int64_t            t_start_us) {
    fprintf(stderr, "%s[", train ? "train: " : "val:   ");

    // The progress bar consists of partially filled blocks, unicode has 8 separate fill levels.
    constexpr int64_t bar_length = 8;
    const int64_t ibatch8 = 8 * ibatch;
    for (int64_t j = 0; j < bar_length; ++j) {
        if        (ibatch_max * (8*j + 8) / bar_length < ibatch8) {
            fprintf(stderr, "\u2588"); // full block
        } else if (ibatch_max * (8*j + 7) / bar_length < ibatch8) {
            fprintf(stderr, "\u2589"); // 7/8 filled
        } else if (ibatch_max * (8*j + 6) / bar_length < ibatch8) {
            fprintf(stderr, "\u258A"); // 6/8 filled
        } else if (ibatch_max * (8*j + 5) / bar_length < ibatch8) {
            fprintf(stderr, "\u258B"); // 5/8 filled
        } else if (ibatch_max * (8*j + 4) / bar_length < ibatch8) {
            fprintf(stderr, "\u258C"); // 4/8 filled
        } else if (ibatch_max * (8*j + 3) / bar_length < ibatch8) {
            fprintf(stderr, "\u258D"); // 3/8 filled
        } else if (ibatch_max * (8*j + 2) / bar_length < ibatch8) {
            fprintf(stderr, "\u258E"); // 2/8 filled
        } else if (ibatch_max * (8*j + 1) / bar_length < ibatch8) {
            fprintf(stderr, "\u258F"); // 1/8 filled
        } else {
            fprintf(stderr, " ");
        }
    }

    const int64_t batch_size = ggml_opt_inputs(opt_ctx)->ne[1];
    const int64_t idata      = ibatch*batch_size;
    const int64_t idata_max  = ibatch_max*batch_size;

    double loss;
    double loss_unc;
    ggml_opt_result_loss(result, &loss, &loss_unc);

    double accuracy;
    double accuracy_unc;
    ggml_opt_result_accuracy(result, &accuracy, &accuracy_unc);

    const int64_t t_ibatch_us = ggml_time_us() - t_start_us;
    int64_t t_ibatch_s = t_ibatch_us / 1000000;
    const int64_t t_ibatch_h = t_ibatch_s / 3600;
    t_ibatch_s -= t_ibatch_h * 3600;
    const int64_t t_ibatch_m = t_ibatch_s / 60;
    t_ibatch_s -= t_ibatch_m * 60;

    const int64_t t_eta_us = t_ibatch_us * (ibatch_max - ibatch)/ibatch;
    int64_t t_eta_s = t_eta_us / 1000000;
    const int64_t t_eta_h = t_eta_s / 3600;
    t_eta_s -= t_eta_h * 3600;
    const int64_t t_eta_m = t_eta_s / 60;
    t_eta_s -= t_eta_m * 60;

    fprintf(stderr, "] data=%07" PRId64 "/%07" PRId64 " loss=%.5lf±%.5lf acc=%.2lf±%.2lf%% "
            "t=%02" PRId64 ":%02" PRId64 ":%02" PRId64 " ETA=%02" PRId64 ":%02" PRId64 ":%02" PRId64 " \r",
            idata, idata_max, loss, loss_unc, 100.0*accuracy, 100.0*accuracy_unc,
            t_ibatch_h, t_ibatch_m, t_ibatch_s, t_eta_h, t_eta_m, t_eta_s);
    if (ibatch == ibatch_max) {
        fprintf(stderr, "\n");
    }
    fflush(stderr);

    GGML_UNUSED(dataset);
}

enum ggml_status ggml_opt_fit(
        ggml_backend_sched_t            backend_sched,
        ggml_context                  * ctx_compute,
        ggml_tensor                   * inputs,
        ggml_tensor                   * outputs,
        ggml_opt_dataset_t              dataset,
        enum ggml_opt_loss_type         loss_type,
        enum ggml_opt_optimizer_type    optimizer,
        ggml_opt_get_optimizer_params   get_opt_pars,
        int64_t                         nepoch,
        int64_t                         nbatch_logical,
        float                           val_split,
        bool                            silent) {
    ggml_time_init();
    const int64_t t_start_us = ggml_time_us();

    const int64_t ndata           = ggml_opt_dataset_data(dataset)->ne[1];
    const int64_t nbatch_physical = inputs->ne[1];
    GGML_ASSERT(ndata          % nbatch_logical  == 0);
    GGML_ASSERT(nbatch_logical % nbatch_physical == 0);

    const int64_t opt_period       = nbatch_logical / nbatch_physical;
    const int64_t nbatches_logical = ndata / nbatch_logical;

    GGML_ASSERT(val_split >= 0.0f);
    GGML_ASSERT(val_split <  1.0f);
    const int64_t ibatch_split = int64_t(((1.0f - val_split) * nbatches_logical)) * opt_period; // train <-> val split index (physical)
    const int64_t idata_split  = ibatch_split * nbatch_physical;

    int64_t epoch = 1;

    ggml_opt_params params = ggml_opt_default_params(backend_sched, loss_type);
    params.ctx_compute     = ctx_compute;
    params.inputs          = inputs;
    params.outputs         = outputs;
    params.opt_period      = opt_period;
    params.get_opt_pars    = get_opt_pars;
    params.get_opt_pars_ud = &epoch;
    params.optimizer       = optimizer;
    ggml_opt_context_t opt_ctx = ggml_opt_init(params);

    // Shuffling the data is generally useful but there is only a point if not all data is used in a single batch.
    if (nbatch_logical < ndata) {
        ggml_opt_dataset_shuffle(opt_ctx, dataset, -1); // Shuffle all data (train + validation).
    }

    ggml_opt_result_t result_train = ggml_opt_result_init();
    ggml_opt_result_t result_val   = ggml_opt_result_init();

    ggml_opt_epoch_callback epoch_callback = silent ? nullptr : ggml_opt_epoch_callback_progress_bar;

    enum ggml_status status = GGML_STATUS_SUCCESS;
    for (; epoch <= nepoch; ++epoch) {
        if (nbatch_logical < idata_split) {
            ggml_opt_dataset_shuffle(opt_ctx, dataset, idata_split);
        }

        ggml_opt_result_reset(result_train);
        ggml_opt_result_reset(result_val);

        if (!silent) {
            fprintf(stderr, "%s: epoch %04" PRId64 "/%04" PRId64 ":\n", __func__, epoch, nepoch);
        }
        status = ggml_opt_epoch(opt_ctx, dataset, result_train, result_val, idata_split, epoch_callback, epoch_callback);
        if (status != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "%s: epoch failed with status %d; training stopped\n", __func__, (int) status);
            break;
        }
        if (!silent) {
            fprintf(stderr, "\n");
        }
    }

    if (!silent) {
        int64_t t_total_s = (ggml_time_us() - t_start_us) / 1000000;
        const int64_t t_total_h = t_total_s / 3600;
        t_total_s -= t_total_h * 3600;
        const int64_t t_total_m = t_total_s / 60;
        t_total_s -= t_total_m * 60;
        fprintf(stderr, "%s: training took %02" PRId64 ":%02" PRId64 ":%02" PRId64 "\n", __func__, t_total_h, t_total_m, t_total_s);
    }

    ggml_opt_free(opt_ctx);
    ggml_opt_result_free(result_train);
    ggml_opt_result_free(result_val);
    return status;
}

enum ggml_opt_optimizer_type ggml_opt_context_optimizer_type(ggml_opt_context_t c) {
    return c->optimizer;
}

void ggml_opt_set_param_optimizer(ggml_opt_context_t opt_ctx, const struct ggml_tensor * param, enum ggml_opt_optimizer_type type) {
    GGML_ASSERT(param && (param->flags & GGML_TENSOR_FLAG_PARAM) && "ggml_opt_set_param_optimizer: not a trainable parameter");
    GGML_ASSERT(type >= 0 && type < GGML_OPT_OPTIMIZER_TYPE_COUNT);
    GGML_ASSERT(opt_ctx->gb_opt == nullptr && !opt_ctx->static_allocated && "ggml_opt_set_param_optimizer: call before the first ggml_opt_alloc");
    GGML_ASSERT(!opt_ctx->zero_on && !opt_ctx->zero3_on && "ggml_opt_set_param_optimizer: not supported with ZeRO sharding");
    GGML_ASSERT(ggml_n_dims(param) >= 1);
    if (type == opt_ctx->optimizer) {
        opt_ctx->param_optimizer.erase(param);
    } else {
        opt_ctx->param_optimizer[param] = type;
    }
}

enum ggml_opt_optimizer_type ggml_opt_param_optimizer_type(ggml_opt_context_t opt_ctx, const struct ggml_tensor * param) {
    return ggml_opt_type_of(opt_ctx, param);
}

void ggml_opt_set_cautious_wd(ggml_opt_context_t opt_ctx, bool cautious_wd) {
    GGML_ASSERT(opt_ctx);
    GGML_ASSERT(!opt_ctx->static_allocated && "ggml_opt_set_cautious_wd must be called before building optimizer graphs");
    opt_ctx->cautious_wd = cautious_wd;
}

void ggml_opt_set_polar_express(ggml_opt_context_t opt_ctx, bool polar_express) {
    GGML_ASSERT(opt_ctx);
    opt_ctx->polar_express = polar_express;
}

static void ggml_opt_sf_transform_tensor(
        struct ggml_tensor * param,
        struct ggml_tensor * master,
        struct ggml_tensor * z_t,
        float beta,
        bool eval_mode) {
    if (!param || !param->buffer || !z_t || !z_t->buffer) {
        return;
    }
    const int64_t n = ggml_nelements(param);
    std::vector<float> z_buf((size_t) n), w_buf((size_t) n);
    ggml_backend_tensor_get(z_t, z_buf.data(), 0, (size_t) n * sizeof(float));
    if (master && master->buffer) {
        ggml_backend_tensor_get(master, w_buf.data(), 0, (size_t) n * sizeof(float));
    } else if (param->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(param, w_buf.data(), 0, (size_t) n * sizeof(float));
    } else {
        std::vector<uint16_t> raw((size_t) n);
        ggml_backend_tensor_get(param, raw.data(), 0, (size_t) n * sizeof(uint16_t));
        for (int64_t i = 0; i < n; ++i) {
            w_buf[(size_t) i] = param->type == GGML_TYPE_BF16 ? ggml_opt_bf16_to_f32(raw[(size_t) i]) : ggml_opt_f16_to_f32(raw[(size_t) i]);
        }
    }
    if (eval_mode) {
        for (int64_t i = 0; i < n; ++i) {
            w_buf[(size_t) i] = (w_buf[(size_t) i] - (1.0f - beta) * z_buf[(size_t) i]) / beta;
        }
    } else {
        for (int64_t i = 0; i < n; ++i) {
            w_buf[(size_t) i] = (1.0f - beta) * z_buf[(size_t) i] + beta * w_buf[(size_t) i];
        }
    }
    if (master && master->buffer) {
        ggml_backend_tensor_set(master, w_buf.data(), 0, (size_t) n * sizeof(float));
    }
    if (param->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(param, w_buf.data(), 0, (size_t) n * sizeof(float));
    } else {
        std::vector<uint16_t> raw((size_t) n);
        for (int64_t i = 0; i < n; ++i) {
            raw[(size_t) i] = param->type == GGML_TYPE_BF16 ? ggml_opt_f32_to_bf16_rn(w_buf[(size_t) i]) : ggml_opt_f32_to_f16_rn(w_buf[(size_t) i]);
        }
        ggml_backend_tensor_set(param, raw.data(), 0, (size_t) n * sizeof(uint16_t));
    }
}

void ggml_opt_schedule_free_set_eval(ggml_opt_context_t opt_ctx, bool eval_mode) {
    GGML_ASSERT(opt_ctx);
    if (opt_ctx->sf_eval_mode == eval_mode) {
        return;
    }
    if (!opt_ctx->static_allocated) {
        return;
    }
    // Hydrate any checkpoint-restored optimizer state and iteration counter before transforming.
    if (!opt_ctx->pending_state.empty() || opt_ctx->pending_iter) {
        if (!ggml_opt_apply_pending_state(opt_ctx)) {
            return;
        }
    }
    if (opt_ctx->iter <= 1) {
        return;
    }
    float beta = opt_ctx->sf_last_beta;
    if (beta <= 0.0f && opt_ctx->get_opt_pars) {
        const float cb_b1 = opt_ctx->get_opt_pars(opt_ctx->get_opt_pars_ud).schedule_free.beta1;
        if (cb_b1 > 0.0f) {
            beta = cb_b1;
        }
    }
    if (beta <= 0.0f) {
        beta = 0.9f;
    }
    if (opt_ctx->zero_on) {
        bool any_sf = false;
        for (auto & seg : opt_ctx->zero_seg) {
            if (seg.param < 0 || (size_t) seg.param >= opt_ctx->zero_params.size()) {
                continue;
            }
            struct ggml_tensor * param = opt_ctx->zero_params[(size_t) seg.param];
            if (ggml_opt_ex_rule_of(opt_ctx, param) != GGML_OPT_STEP_RULE_SCHEDULE_FREE) {
                continue;
            }
            ggml_opt_sf_transform_tensor(seg.view, seg.ex.master, seg.ex.st[0], beta, eval_mode);
            any_sf = true;
        }
        if (any_sf) {
            GGML_ASSERT(ggml_opt_zero_allgather_params(opt_ctx));
        }
    } else {
        for (auto & kv : opt_ctx->ex_map) {
            struct ggml_tensor * param = kv.first;
            if (ggml_opt_ex_rule_of(opt_ctx, param) != GGML_OPT_STEP_RULE_SCHEDULE_FREE) {
                continue;
            }
            ggml_opt_sf_transform_tensor(param, kv.second.master, kv.second.st[0], beta, eval_mode);
        }
    }
    opt_ctx->sf_eval_mode = eval_mode;
}

float ggml_opt_lr_wsds(int64_t step, const struct ggml_opt_wsds_params * params) {
    if (!params) {
        return 0.0f;
    }
    const double base_lr = (double) params->base_lr;
    const double min_lr  = (double) params->min_lr;
    if (step < 0) {
        return 0.0f;
    }
    if (params->warmup_steps > 0 && step < params->warmup_steps) {
        return (float) (base_lr * (double) (step + 1) / (double) params->warmup_steps);
    }
    const int64_t d_start = params->decay_start >= 0
        ? params->decay_start
        : (std::max<int64_t>(0, params->warmup_steps) + std::max<int64_t>(0, params->stable_steps));
    if (params->decay_steps <= 0 || step < d_start) {
        return (float) base_lr;
    }
    const double p = std::min(1.0, std::max(0.0, (double) (step - d_start) / (double) params->decay_steps));
    double factor = 1.0;
    switch (params->decay_type) {
        case GGML_OPT_WSDS_DECAY_COSINE:
            factor = 0.5 * (1.0 + std::cos(3.14159265358979323846 * p));
            break;
        case GGML_OPT_WSDS_DECAY_LINEAR:
            factor = 1.0 - p;
            break;
        case GGML_OPT_WSDS_DECAY_1_MINUS_SQRT:
        default:
            factor = 1.0 - std::sqrt(p);
            break;
    }
    return (float) (min_lr + (base_lr - min_lr) * factor);
}

GGML_API const char * ggml_opt_optimizer_name(enum ggml_opt_optimizer_type o) {
    switch (o) {
        case GGML_OPT_OPTIMIZER_TYPE_ADAMW:
            return "adamw";
        case GGML_OPT_OPTIMIZER_TYPE_SGD:
            return "sgd";
        case GGML_OPT_OPTIMIZER_TYPE_LION:      return "lion";
        case GGML_OPT_OPTIMIZER_TYPE_ADAFACTOR: return "adafactor";
        case GGML_OPT_OPTIMIZER_TYPE_ADAMW8BIT: return "adamw8bit";
        case GGML_OPT_OPTIMIZER_TYPE_SGDM:      return "sgdm";
        case GGML_OPT_OPTIMIZER_TYPE_MEQMUON:   return "meqmuon";
        case GGML_OPT_OPTIMIZER_TYPE_NORMUON:   return "normuon";
        case GGML_OPT_OPTIMIZER_TYPE_RESQADAM:  return "resqadam";
        case GGML_OPT_OPTIMIZER_TYPE_ADAMW4BIT: return "adamw4bit";
        case GGML_OPT_OPTIMIZER_TYPE_LION8BIT:  return "lion8bit";
        case GGML_OPT_OPTIMIZER_TYPE_LION4BIT:  return "lion4bit";
        case GGML_OPT_OPTIMIZER_TYPE_ADOPT:     return "adopt";
        case GGML_OPT_OPTIMIZER_TYPE_APOLLO:    return "apollo";
        case GGML_OPT_OPTIMIZER_TYPE_DION:      return "dion";
        case GGML_OPT_OPTIMIZER_TYPE_DION3:     return "dion3";
        case GGML_OPT_OPTIMIZER_TYPE_MARS_M:    return "mars_m";
        case GGML_OPT_OPTIMIZER_TYPE_SCHEDULE_FREE: return "schedule_free";
        default:
            return "undefined";
    };
}

enum ggml_opt_optimizer_type ggml_opt_optimizer_from_name(const char * name) {
    for (int i = 0; i < GGML_OPT_OPTIMIZER_TYPE_COUNT; ++i) {
        if (name && strcmp(name, ggml_opt_optimizer_name((enum ggml_opt_optimizer_type) i)) == 0) {
            return (enum ggml_opt_optimizer_type) i;
        }
    }
    return GGML_OPT_OPTIMIZER_TYPE_COUNT;
}

size_t ggml_opt_state_bytes_param(ggml_opt_context_t opt_ctx, const struct ggml_tensor * param) {
    return ggml_opt_param_state_bytes(opt_ctx, param);
}

size_t ggml_opt_state_bytes(ggml_opt_context_t opt_ctx) {
    size_t b = 0;
    for (auto & kv : opt_ctx->grad_m_map) b += ggml_opt_param_state_bytes(opt_ctx, kv.first);
    for (auto & kv : opt_ctx->ex_map)     b += opt_ctx->grad_m_map.count(kv.first) ? 0 : ggml_opt_param_state_bytes(opt_ctx, kv.first);   // never in both for one optimizer; do not count twice if it is
    return b;
}

// the keys are a closed set of string literals: hand out the literal itself
static const char * ggml_opt_state_key_literal(const char * k) {
    static const char * all[] = { "m", "v", "buf", "row", "col", "scratch", "m_q", "m_s", "v_q", "v_s", "m_q4", "v_q4", "master", "momentum", "m_bf16", "u_sub", "v_sub", "mv_sub", "m_sub", "q_basis", "g_prev", "z" };
    for (const char * a : all) { if (strcmp(a, k) == 0) return a; }
    GGML_ABORT("ggml_opt: unknown state key");
}

// every state tensor in a fixed order: legacy m, v per parameter (map order = pointer order, so sort by name for a stable walk), then EX state
static std::vector<std::tuple<const ggml_tensor *, std::string, ggml_tensor *>> ggml_opt_state_list(ggml_opt_context_t oc) {
    std::vector<std::tuple<const ggml_tensor *, std::string, ggml_tensor *>> out;
    for (auto & kv : oc->grad_m_map) { if (kv.second) out.emplace_back(kv.first, "m", kv.second); }
    for (auto & kv : oc->grad_v_map) { if (kv.second) out.emplace_back(kv.first, "v", kv.second); }
    for (auto & kv : oc->ex_map) {
        const int rule = ggml_opt_ex_rule_of(oc, kv.first);
        for (int i = 0; i < 4; ++i) { if (kv.second.st[i]) out.emplace_back(kv.first, ggml_opt_ex_key(rule, i), kv.second.st[i]); }
        if (kv.second.master) out.emplace_back(kv.first, "master", kv.second.master);
    }
    std::sort(out.begin(), out.end(), [](const auto & a, const auto & b) {
        const int c = strcmp(std::get<0>(a)->name, std::get<0>(b)->name);
        return c != 0 ? c < 0 : std::get<1>(a) < std::get<1>(b);
    });
    return out;
}

int ggml_opt_state_count(ggml_opt_context_t opt_ctx) {
    return (int) ggml_opt_state_list(opt_ctx).size();
}

bool ggml_opt_state_get(ggml_opt_context_t opt_ctx, int index, const struct ggml_tensor ** param, const char ** key, struct ggml_tensor ** tensor) {
    auto l = ggml_opt_state_list(opt_ctx);
    if (index < 0 || index >= (int) l.size()) return false;
    *param = std::get<0>(l[index]);
    *key = ggml_opt_state_key_literal(std::get<1>(l[index]).c_str());   // a pointer to a static string: valid for the life of the process
    *tensor = std::get<2>(l[index]);
    return true;
}

int64_t ggml_opt_get_iter(ggml_opt_context_t opt_ctx) { return opt_ctx->iter; }
void    ggml_opt_set_iter(ggml_opt_context_t opt_ctx, int64_t iter) { opt_ctx->iter = iter; }
void    ggml_opt_master_resync(ggml_opt_context_t opt_ctx) { opt_ctx->master_dirty = true; }
void    ggml_opt_master_loaded(ggml_opt_context_t opt_ctx) { opt_ctx->master_dirty = false; }

struct ggml_tensor * ggml_opt_param_master(ggml_opt_context_t opt_ctx, const struct ggml_tensor * param) {
    auto it = opt_ctx->ex_map.find((struct ggml_tensor *) param);
    return it == opt_ctx->ex_map.end() ? nullptr : it->second.master;
}
