// Krea-2 LoRA training core.
//
// See include/llama-diffusion-train.h for the public contract and
// docs/krea2.md for the
// design. The short version:
//
//   * the training graph IS the production forward (llama_dit_build_graph,
//     via dit_krea2_build_train_graph) built into a context this file owns, so
//     ggml_opt can expand a backward over it;
//   * the only ggml_opt parameters are the F32 LoRA A/B pairs created by
//     llama_dit_krea2_lora_create; every base weight stays quantized,
//     unflagged and byte-identical;
//   * the text stream arrives ALREADY FUSED (the caller ran
//     llama_dit_krea2_fuse_text) when params.text_taps == 0, so
//     `txtfusion.*` is outside the graph -- or as the raw N-tap stack when it is
//     not, in which case the refiner runs INSIDE the graph and the txtfusion
//     pairs are trainable (scope "full", CUDA only);
//   * the objective is rectified-flow MSE: t ~ shift(sigmoid(N(0,1)), mu),
//     x_t = (1-t)*x0 + t*eps, target = eps - x0.
//
// The ggml_opt wiring follows src/llama-chronos-train.cpp: NON-static
// graphs, ggml_opt_prepare_alloc once, ggml_opt_set_reuse_graphs(true), and per
// step ggml_opt_alloc -> upload the leaves -> ggml_opt_eval -> read the loss.

#include "llama-diffusion-train.h"
#include "llama-dit.h"
#include "llama-dit-internal.h"
#include "llama-diffusion-internal.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-opt.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// ─────────────────────────────────────────────────────────────────────────────
// Pure helpers
// ─────────────────────────────────────────────────────────────────────────────

float llama_dit_train_shift(float t, float mu) {
    // shift(t, mu) = e^mu / (e^mu + 1/t - 1). mu = 0 is the identity.
    if (!(t > 0.0f)) return t;
    const double e = std::exp((double)mu);
    return (float)(e / (e + 1.0 / (double)t - 1.0));
}

// splitmix64 -- a self-contained, reproducible stream from a single uint64 state.
static inline uint64_t train_splitmix64(uint64_t * s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Uniform in (0, 1]: never 0 (log would blow up), never exactly 1.
static inline double train_uniform(uint64_t * s) {
    return (double)((train_splitmix64(s) >> 11) + 1) * (1.0 / 9007199254740993.0);
}

// One N(0,1) draw (Box-Muller; the cosine half is discarded so the stream stays
// one-draw-per-call and therefore trivially reproducible).
static inline double train_normal(uint64_t * s) {
    const double u1 = train_uniform(s);
    const double u2 = train_uniform(s);
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * 3.14159265358979323846 * u2);
}

float llama_dit_train_sample_t(uint64_t * rng_state, float mu) {
    if (!rng_state) return 0.5f;
    const double z = train_normal(rng_state);
    // logit-normal: sigmoid of a standard normal, strictly inside (0, 1).
    double t = 1.0 / (1.0 + std::exp(-z));
    if (!(t > 0.0)) t = 1e-7;
    if (!(t < 1.0)) t = 1.0 - 1e-7;
    return llama_dit_train_shift((float)t, mu);
}

// Sum of (in + out) over the "official" LoRA target set of the shipped 28-block
// Krea-2 checkpoint: 28 blocks x (wq 6144+6144, wk 6144+1536, wv 6144+1536,
// wo 6144+6144, gate 6144+6144, mlp.gate 6144+16384, mlp.up 6144+16384,
// mlp.down 16384+6144) + first (64+6144) + last.linear (6144+64).
static const int64_t KREA2_LORA_IN_PLUS_OUT = 28LL * 119808LL + 6208LL + 6208LL;

// ── The quadratic (attention) term, derived from the training graph ────────
//
// `dit_build_krea2_block` (src/llama-dit.cpp) is always forced onto the
// manual soft-max path during training, because the trainer installs a
// key-padding bias so one static graph can serve variable-length captions
// (ggml_flash_attn_ext cannot express a query-independent additive bias). Per
// block, per head, the manual path builds:
//
//   raw    = mul_mat(k, q)            [seq, seq]  transient -- dead the
//                                                  instant soft_max reads it
//   biased = raw + bias               [seq, seq]  transient -- same
//   probs  = soft_max(biased)         [seq, seq]  RETAINED (see below)
//   out    = mul_mat(transpose(v), probs)
//
// `probs`, and only `probs`, has to survive from the moment it is computed in
// forward until backward reaches this block, because both of that block's
// backward nodes read it as an input, not as something they recompute:
//
//   * GGML_OP_MUL_MAT's backward for `out = mul_mat(vT, probs)` (ggml.c,
//     GGML_OP_MUL_MAT case, src1_needs_grads branch) computes
//     d(probs) = out_prod(vT, transpose(d(out))) -- needs vT (O(seq), folded
//     into the linear term) but not probs itself.
//   * GGML_OP_SOFT_MAX's backward (ggml.c, GGML_OP_SOFT_MAX case) calls
//     `ggml_soft_max_ext_back(d(probs), probs, ...)` -- this is the one that
//     needs `probs` (the softmax jacobian trick reads the forward output, not
//     the pre-softmax input), producing d(biased).
//   * GGML_OP_ADD's backward (ggml.c, GGML_OP_ADD case) passes d(biased)
//     straight through to d(raw) via `ggml_add_or_set` -- no new tensor, so
//     the bias-add costs nothing extra here (its own O(seq) gradient is
//     separate and folds into the linear term).
//   * mul_mat's backward for `raw = mul_mat(k, q)` turns d(raw) into d(k) and
//     d(q), both O(seq) -- folded into the linear term, not this one.
//
// Forward runs to completion before backward starts (this is a plain
// backward, not activation-checkpointed), so the instant forward ends, every
// block's `probs` is alive simultaneously: 28 buffers. Backward then walks
// the blocks in the REVERSE of build order (the last block built is
// differentiated first), freeing each block's `probs` as soon as that
// block's own two backward nodes above have consumed it. While block k's
// backward is executing, two MORE seq x seq buffers of its own are live and
// transient: d(probs) (the out_prod result) and d(biased) (the soft_max_back
// result, alive at the same time as d(probs) while soft_max_ext_back runs).
// So the peak isn't "28 buffers" -- it's "28 buffers, plus 2 more for
// whichever single block's backward is currently in flight" = 30, reached at
// the very start of backward (the last-built block, before anything has been
// freed). Using 28 (one buffer per block, no room for the in-flight block's
// own transients) undercounts the true peak by 2/28 ~= 7%.
//
// Measured-vs-derived. THE MEASUREMENT is the 2026-09-06 GPU acceptance run of
// the Krea-2 LoRA training work, recorded in
// docs/krea2.md,
// "## LoRA training (2026-09-06)" -> "### VRAM" (512^2, rank 32, 15 text rows,
// seq 1039). ("Task 8" named a plan step in the run that produced it and means
// nothing to a later reader; the note and this file are the two places the
// numbers actually live.) There: the 28-buffer formula predicted 18.21 GiB against a
// measured ~21.97 GiB non-weight working set -- 17% low. This 30-buffer
// derivation predicts ~18.59 GiB against the same measurement -- still ~15%
// low. The two numbers are NOT reconciled: the remaining gap is not visible
// anywhere in the ggml graph this function is modeling (every node between
// `probs` and the next retained value is accounted for above), so it is
// presumed to be backend/allocator overhead -- CUDA memory-pool fragmentation,
// cuBLAS/cuDNN workspace, or buffer-alignment padding -- none of which this
// CPU-only, graph-shape-only estimator can see. The measurement itself is
// also a single 5-second nvidia-smi sample whose raw series was not kept
//, so it
// is one rough point, not a calibration target. Curve-fitting this constant
// to force an exact match would trade a reproducible, re-derivable formula
// for a number that fits one un-repeatable sample and breaks the moment the
// block count, head count, or attention shape changes -- so this stays a
// derivation, not a fit, and the disagreement is stated rather than hidden.
static const int64_t KREA2_ATTN_LIVE_BUFFERS = 28 + 2;  // 28 blocks + 1 in-flight block's 2 transients

size_t llama_dit_train_estimate_bytes(int resolution, int rank, int text_rows) {
    // The square case IS a bucket -- the largest one, at (res/16)^2 image
    // tokens -- so this stays a pure delegation and no existing caller's
    // number moves.
    return llama_dit_train_estimate_bytes_wh(resolution, resolution, rank, text_rows);
}

size_t llama_dit_train_estimate_bytes_wh(int res_w, int res_h, int rank, int text_rows) {
    if (res_w <= 0 || res_h <= 0 || rank <= 0 || text_rows < 0) return 0;

    // The ONLY geometry-dependent input below. Everything downstream of `seq`
    // is unchanged from the square-only version, which is why a square
    // (res, res) reproduces the old result bit for bit.
    const int64_t img_tokens = (int64_t)(res_w / 16) * (int64_t)(res_h / 16);
    const int64_t seq        = img_tokens + text_rows;

    // LoRA parameters + their F32 gradient accumulator + AdamW m and v.
    const size_t lora = (size_t)KREA2_LORA_IN_PLUS_OUT * (size_t)rank * 4u * sizeof(float);

    // Attention score/gradient matrices retained across the backward: see the
    // derivation above. 48 heads, F32, seq x seq, KREA2_ATTN_LIVE_BUFFERS
    // buffers live at the peak instant.
    //
    // Direction this term must err in, for each of the two callers that read
    // this function's result:
    //   * the request-time gate (tools/server/server-diffusion-train.cpp,
    //     the POST /v1/diffusion/training/jobs handler) always calls with
    //     text_rows=0, which is a caption-length-independent LOWER bound by
    //     construction (the function is monotone increasing in text_rows) --
    //     that gate's job is to refuse only what cannot fit under ANY
    //     caption, so under-estimating here is the point, not a defect.
    //   * the worker's exact gate (the same file's run_job_body_, called with
    //     the real pp.max_text_rows once preprocessing has padded every
    //     caption) wants the TRUTH, because it is the only check standing
    //     between this job and an out-of-memory abort mid-training. This
    //     function reports its best first-principles derivation for that
    //     caller, not a padded-for-safety number -- see the note above about
    //     why the remaining ~15% gap against one GPU sample is disclosed
    //     rather than curve-fit away.
    const size_t attn = (size_t)KREA2_ATTN_LIVE_BUFFERS * (size_t)seq * (size_t)seq * 48u * sizeof(float);

    // Everything else scales linearly in the stream length. The constant and
    // the slope are the two-point fit through the Task 1 spike's measured CPU
    // compute buffers (1002.91 MiB at seq 56 and 3993.07 MiB at seq 296) after
    // subtracting the attention term above.
    const size_t linear = (size_t)(389.9 * 1024.0 * 1024.0) +
                          (size_t)((double)seq * 10.66 * 1024.0 * 1024.0);

    return lora + attn + linear;
}

// ─────────────────────────────────────────────────────────────────────────────
// Scoped environment override
// ─────────────────────────────────────────────────────────────────────────────
//
// ONE thing the trainer must influence is reachable only through the
// environment: ggml_opt's backward gradient dtype (LLAMA_GRAD_TYPE, read
// in ggml/src/ggml-opt.cpp inside ggml_opt_build). `struct ggml_opt_params`
// (ggml/include/ggml-opt.h) has no gradient-dtype field, and ggml is upstream
// code this task may not modify, so there is no in-process channel for it and
// the scoped write below stays.
//
// The DiT loader's CPU pin no longer goes through here: `llama_dit_params`
// now carries `backend_pref` (include/llama-dit.h), so
// `llama_dit_train_init` selects a CPU context by passing a value, not by
// writing LLAMA_DIT_FORCE_CPU. That was the write that mattered -- it
// happened on the request thread of a server that also renders.
//
// A bare setenv would be a PROCESS-WIDE, PERMANENT side effect, so the one
// remaining override is scoped to the single call that reads it and the
// previous value (or its absence) is restored on EVERY exit path, including
// exceptions and early returns.
//
// The write is still not thread-safe against a concurrent getenv in another
// thread; it is now confined to ONE short window per trainer (the first
// ggml_opt_alloc, which is where ggml_opt_build runs) instead of lasting
// forever. The plan's one-training-job-at-a-time rule is what makes that
// acceptable; the real fix is a gradient-dtype field on ggml_opt_params, which
// is an upstream ggml change.
namespace {
class train_env_scope {
public:
    // A NULL `name` makes the guard inert, so callers can write
    //   train_env_scope g(want ? "VAR" : nullptr, "value");
    train_env_scope(const char * name, const char * value) {
        if (!name || !value) return;
        name_ = name;
        const char * prev = getenv(name);
        had_ = (prev != nullptr);
        if (had_) prev_ = prev;
#ifdef _WIN32
        _putenv_s(name, value);
#else
        setenv(name, value, 1);
#endif
    }
    ~train_env_scope() {
        if (!name_) return;
#ifdef _WIN32
        _putenv_s(name_, had_ ? prev_.c_str() : "");
#else
        if (had_) setenv(name_, prev_.c_str(), 1);
        else      unsetenv(name_);
#endif
    }
    train_env_scope(const train_env_scope &)             = delete;
    train_env_scope & operator=(const train_env_scope &) = delete;
private:
    const char * name_ = nullptr;
    std::string  prev_;
    bool         had_  = false;
};
}  // namespace

// ─────────────────────────────────────────────────────────────────────────────
// Trainer context
// ─────────────────────────────────────────────────────────────────────────────

// ONE TRAINING GEOMETRY. Everything here is a function of the bucket's pixel
// size, which is why it cannot be shared: the graph's latent tensor, the token
// count the RoPE tables are built for, and `mu` -- which is
// krea2_calculate_shift(grid_w * grid_h) and therefore differs the moment two
// buckets differ in area.
//
// The OPTIMIZER is not here: there is exactly ONE ggml_opt_context for the whole
// trainer and every bucket's graph is registered with it (ggml_opt_prepare_alloc
// looks a pre-built gf up by pointer and swaps the graph-specific fields in;
// ggml/src/ggml-opt.cpp). That is deliberate. The LoRA A/B tensors are shared by
// every bucket, so N optimizer contexts would mean N sets of AdamW moment
// estimates for the SAME weights -- N optimizers taking turns rather than one
// optimizer seeing every item. With one context the moments, the iteration
// counter and the accumulation counter are shared, which is the correct
// semantics and is what the ggml-level test test_multi_graph_shapes pins.
struct train_bucket_state {
    int      w = 0, h = 0;                  // image pixels
    int      latent_w = 0, latent_h = 0;    // w/8, h/8
    int64_t  latent_elems = 0;              // latent_w * latent_h * in_channels
    float    mu = 0.0f;

    ggml_context *        ctx_compute = nullptr;
    ggml_cgraph *         gf          = nullptr;
    dit_krea2_train_graph g{};

    // ggml_opt_build (the only reader of LLAMA_GRAD_TYPE) runs inside the
    // FIRST ggml_opt_alloc for THIS graph, so the env scope has to be in place
    // on each bucket's first visit, not only on the trainer's first step.
    bool                  opt_graph_built = false;
};

struct llama_dit_train_ctx {
    llama_dit_train_params p{};
    std::string scope;

    llama_dit_ctx * dit = nullptr;

    ggml_backend_t       cpu_fallback = nullptr;
    ggml_backend_sched_t sched        = nullptr;
    // ONE optimizer context, N registered graphs. See train_bucket_state.
    ggml_opt_context_t   opt          = nullptr;

    int      n_pairs = 0;
    int      steps   = 0;
    uint64_t rng     = 0;

    // A FAILURE LANDED INSIDE AN ACCUMULATION WINDOW, and the LoRA weights
    // cannot be trusted. Set by EVERY such failure -- backend compute status,
    // allocation, a missing labels tensor, a non-finite loss, a non-finite
    // gradient norm. The window may be left partially accumulated, partially
    // updated, or both, and nothing here can tell which: an allocation failure
    // on the FIRST item precedes any AdamW update, while a compute failure can
    // land between optimizer nodes. This flag is deliberately conservative and
    // treats every one of them as terminal, because there is no rollback.
    //
    // Sticky. llama_dit_train_step refuses to step again and
    // llama_dit_train_save refuses to write, which is what stops a
    // caller's "save what we have, it is still usable" path from producing an
    // adapter nobody can describe. Both the failure path and the cancel path
    // go through save, so that check belongs there rather than at either call
    // site.
    bool     poisoned = false;

    int      latent_c = 0;

    // One entry per aspect bucket, index 0 first. A bucket-less caller gets
    // exactly one entry of `resolution` x `resolution`, so the single-graph
    // behaviour is the n == 1 case of this and not a separate path.
    std::vector<train_bucket_state> bk;
    // Which bucket's graph the optimizer is currently pointed at; -1 before the
    // first step. Only used to keep the log honest -- correctness comes from
    // ggml_opt_prepare_alloc, which is called before every ggml_opt_alloc.
    int last_bucket = -1;
    // The array `c->p.buckets` points at, so the caller's own array is never
    // retained -- the same discipline `scope` uses.
    std::vector<llama_dit_train_bucket> bucket_params;

    float    cur_lr  = 0.0f;
    float    last_lr = -1.0f;

    // TELEMETRY, CACHED ON THE SUCCESSFUL-STEP PATH ONLY. `gn` is the PRE-CLIP
    // global gradient norm, which ggml_opt already builds into the graph, so
    // reading it a second time from the server would be a second backend read
    // for a number this function has already fetched.
    //
    // A FAILED STEP MUST NOT PUBLISH THESE. Both are written after every check
    // that can fail, so a caller reading them after a false return sees the
    // previous SUCCESSFUL step, and the server does not emit a step event at
    // all in that case. That is the same stale-value hole f799712ec closed for
    // the loss, and it would be trivial to reintroduce here.
    float    last_grad_norm = -1.0f;   // pre-clip; -1 before the first step
    float    last_clip_coef = -1.0f;   // 1.0 when nothing was clipped
    int      clipped_steps  = 0;       // completed steps whose coefficient < 1

    // Scratch, reused across steps so a step allocates nothing.
    std::vector<float> h_xt, h_target, h_patch, h_text, h_mask;
};

static ggml_opt_optimizer_params train_get_opt_pars(void * userdata) {
    const llama_dit_train_ctx * c = (const llama_dit_train_ctx *)userdata;
    ggml_opt_optimizer_params op{};
    op.adamw.alpha = c->cur_lr;
    op.adamw.beta1 = c->p.beta1;
    op.adamw.beta2 = c->p.beta2;
    op.adamw.eps   = c->p.eps;
    op.adamw.wd    = c->p.weight_decay;
    op.sgd.alpha   = c->cur_lr;
    op.sgd.wd      = c->p.weight_decay;
    return op;
}

struct llama_dit_train_params llama_dit_train_default_params(void) {
    llama_dit_train_params p{};
    p.rank            = 32;
    p.alpha           = 32.0f;
    p.scope           = "official";
    p.lr              = 1e-4f;
    p.warmup_steps    = 0;
    p.total_steps     = 0;
    p.accum           = 1;
    p.resolution      = 512;
    p.buckets         = nullptr;   // one square bucket at `resolution`
    p.n_buckets       = 0;
    p.text_rows       = 546;
    p.text_taps       = 0;          // fused text, the v1 behaviour
    p.caption_dropout = 0.1f;
    p.seed            = 42;
    p.max_grad_norm   = 1.0f;
    p.beta1           = 0.9f;
    // UNRESOLVED, and the value here is the reference default rather than a
    // measured optimum. musubi-tuner's Krea-2 recipe runs plain `adamw`, i.e.
    // beta2 0.999; this file previously used 0.95 with no recorded rationale.
    //
    // Measured on 196 images, rank 32, scope full, lr 1e-4, identical captions
    // and seed, rendered at scale 0.6:
    //   beta2 0.95,  3136 steps: loss flat near 0.044, render is a dithered
    //                            but recognisable figure.
    //   beta2 0.999, 3136 steps: loss bottoms 0.05733 at step 1200 then climbs
    //                            27% to 0.07267, render is total speckle.
    // So 0.999 is WORSE at that budget. It has not been tested at the 525-step
    // budget that renders clean, and no causal account of either result is
    // established. Do not treat this line as a fix.
    p.beta2           = 0.999f;
    p.eps             = 1e-8f;
    p.weight_decay    = 0.0f;
    p.grad_type       = LLAMA_DIT_TRAIN_GRAD_AUTO;
    p.force_cpu       = false;
    return p;
}

void llama_dit_train_free(struct llama_dit_train_ctx * c) {
    if (!c) return;
    // The optimizer first: it holds allocations inside the shared scheduler, so
    // the scheduler must outlive it.
    if (c->opt)          ggml_opt_free(c->opt);
    if (c->sched)        ggml_backend_sched_free(c->sched);
    if (c->cpu_fallback) ggml_backend_free(c->cpu_fallback);
    for (train_bucket_state & b : c->bk) {
        if (b.ctx_compute) ggml_free(b.ctx_compute);
    }
    if (c->dit)          llama_dit_free(c->dit);
    delete c;
}

struct llama_dit_train_ctx * llama_dit_train_init(
    const char * base_gguf,
    const struct llama_dit_train_params * pp
) {
    if (!base_gguf || !pp) {
        fprintf(stderr, "%s: NULL base_gguf or params\n", __func__);
        return nullptr;
    }
    const llama_dit_train_params p = *pp;

    const std::string scope = p.scope ? p.scope : "official";
    if (scope != "official" && scope != "full" && scope != "attention") {
        fprintf(stderr, "%s: unknown scope \"%s\" -- expected \"official\", \"full\" or \"attention\"\n",
                __func__, scope.c_str());
        return nullptr;
    }
    if (p.text_taps < 0) {
        fprintf(stderr, "%s: text_taps must be >= 0 (got %d)\n", __func__, p.text_taps);
        return nullptr;
    }
    // The FIRST of the two "full" gates, and the one that is about the REQUEST:
    // with pre-fused text the refiner is not in the graph at all, so the extra
    // pairs could only ever be zero. The second gate is about the BACKEND and
    // cannot be checked until the DiT is loaded -- see below.
    if (scope == "full" && p.text_taps <= 0) {
        fprintf(stderr,
            "%s: scope \"full\" needs the text-fusion refiner inside the training graph,\n"
            "  which means text_taps > 0 (the raw Qwen3-VL tap stack). With pre-fused text\n"
            "  (text_taps = 0) the txtfusion targets receive no gradient and the adapter\n"
            "  would ship permanently-zero B matrices.\n", __func__);
        return nullptr;
    }
    if (p.rank <= 0) {
        fprintf(stderr, "%s: rank must be > 0 (got %d)\n", __func__, p.rank);
        return nullptr;
    }
    if (p.accum <= 0) {
        fprintf(stderr, "%s: accum must be > 0 (got %d)\n", __func__, p.accum);
        return nullptr;
    }
    if (p.resolution <= 0 || (p.resolution % 16) != 0) {
        fprintf(stderr, "%s: resolution must be a positive multiple of 16 (got %d)\n",
                __func__, p.resolution);
        return nullptr;
    }
    if (p.text_rows <= 0) {
        fprintf(stderr, "%s: text_rows must be > 0 (got %d)\n", __func__, p.text_rows);
        return nullptr;
    }
    // Checked HERE, before the 15 GB DiT load, so a malformed bucket set costs
    // a message rather than a model load.
    if (p.n_buckets < 0 || (p.n_buckets > 0 && !p.buckets)) {
        fprintf(stderr, "%s: n_buckets=%d but buckets is %s\n",
                __func__, p.n_buckets, p.buckets ? "set" : "NULL");
        return nullptr;
    }
    for (int i = 0; i < p.n_buckets; i++) {
        // A side that is a multiple of 8 but not 16 gives a HALF patch on that
        // axis: latent/patch_size truncates and the graph would silently train
        // on a crop of the latent.
        if (p.buckets[i].w <= 0 || p.buckets[i].h <= 0 ||
            (p.buckets[i].w % 16) != 0 || (p.buckets[i].h % 16) != 0) {
            fprintf(stderr,
                "%s: bucket %d is %dx%d -- both sides must be positive multiples of 16\n",
                __func__, i, p.buckets[i].w, p.buckets[i].h);
            return nullptr;
        }
    }
    if (p.caption_dropout < 0.0f || p.caption_dropout > 1.0f) {
        fprintf(stderr, "%s: caption_dropout must be in [0,1] (got %g)\n",
                __func__, (double)p.caption_dropout);
        return nullptr;
    }

    llama_dit_train_ctx * c = new llama_dit_train_ctx();
    c->p     = p;
    c->p.scope = nullptr;          // do not retain the caller's pointer
    c->scope = scope;
    c->p.scope = c->scope.c_str();
    c->rng   = (uint64_t)p.seed * 6364136223846793005ULL + 1442695040888963407ULL;

    llama_dit_params dp = llama_dit_default_params(LLAMA_DIT_KREA2);
    // In-process backend selection: no environment write, so a concurrent
    // render on another thread is unaffected and nothing has to be restored.
    dp.backend_pref = p.force_cpu ? LLAMA_DIT_BACKEND_CPU : LLAMA_DIT_BACKEND_AUTO;
    c->dit = llama_dit_load_with_params(base_gguf, dp);
    if (!c->dit) {
        fprintf(stderr, "%s: failed to load DiT from %s\n", __func__, base_gguf);
        llama_dit_train_free(c);
        return nullptr;
    }
    const llama_dit_params mp = llama_dit_get_params(c->dit);
    if (mp.type != LLAMA_DIT_KREA2) {
        fprintf(stderr, "%s: %s is not a Krea-2 DiT (type %d)\n",
                __func__, base_gguf, (int)mp.type);
        llama_dit_train_free(c);
        return nullptr;
    }

    // THE SECOND "full" GATE, AND IT IS ABOUT THE BACKEND, NOT THE SCOPE.
    // The refiner's backward contains an ADD into a permuted gradient view.
    // ggml's CPU kernels refuse that node outright; CUDA computes it
    // bit-identically to a ggml_cont reference (rel 0 -- the probe in
    // docs/krea2.md). So "full"
    // is not a policy restriction that a flag could lift: it is a kernel-
    // coverage fact about the device this trainer happens to have loaded onto,
    // and the message says which device that is rather than blaming the request.
    {
        ggml_backend_t be = dit_backend(c->dit);
        const char * be_name = be ? ggml_backend_name(be) : "(none)";
        const bool   is_cuda = be_name && strncmp(be_name, "CUDA", 4) == 0;
        if (scope == "full" && !is_cuda) {
            fprintf(stderr,
                "%s: this DiT loaded on the %s backend, and %s cannot run the text-fusion\n"
                "  backward: it contains an ADD into a permuted gradient view, which the ggml\n"
                "  CPU kernels refuse (only CUDA computes it). scope \"full\" trains txtfusion.*,\n"
                "  so it needs a CUDA backend; scope \"official\" trains everywhere.\n",
                __func__, be_name, be_name);
            llama_dit_train_free(c);
            return nullptr;
        }
    }

    // ── the bucket set ──────────────────────────────────────────────────────
    // NULL / 0 is ONE square bucket at `resolution`: the pre-bucketing
    // geometry, expressed as the n == 1 case rather than as a separate path.
    c->latent_c = mp.in_channels;
    {
        std::vector<llama_dit_train_bucket> want;
        // Validated above, before the DiT load.
        if (p.n_buckets > 0) {
            want.assign(p.buckets, p.buckets + p.n_buckets);
        } else {
            want.push_back(llama_dit_train_bucket{p.resolution, p.resolution});
        }
        c->bucket_params = want;
        c->p.buckets     = c->bucket_params.data();
        c->p.n_buckets   = (int)c->bucket_params.size();

        c->bk.resize(want.size());
        for (size_t i = 0; i < want.size(); i++) {
            train_bucket_state & b = c->bk[i];
            b.w = want[i].w;
            b.h = want[i].h;
            b.latent_w = b.w / 8;
            b.latent_h = b.h / 8;
            b.latent_elems = (int64_t)b.latent_w * b.latent_h * c->latent_c;
            // mu IS PER BUCKET. krea2_calculate_shift is a function of the token
            // count, and two buckets of different area have different token
            // counts, so a mu computed once per run would put every non-square
            // bucket on the wrong timestep distribution.
            const int grid_w = b.latent_w / mp.patch_size;
            const int grid_h = b.latent_h / mp.patch_size;
            b.mu = krea2_calculate_shift(grid_w * grid_h);
        }
    }

    // ── LoRA parameters ─────────────────────────────────────────────────────
    c->n_pairs = llama_dit_krea2_lora_create(c->dit, p.rank, p.alpha, c->scope.c_str(), p.seed);
    if (c->n_pairs <= 0) {
        fprintf(stderr, "%s: llama_dit_krea2_lora_create failed (%d)\n", __func__, c->n_pairs);
        llama_dit_train_free(c);
        return nullptr;
    }
    std::vector<ggml_tensor *> ab((size_t)c->n_pairs * 2, nullptr);
    const int n_ab = llama_dit_krea2_lora_params(c->dit, ab.data(), (int)ab.size());
    if (n_ab != (int)ab.size()) {
        fprintf(stderr, "%s: llama_dit_krea2_lora_params returned %d, expected %d\n",
                __func__, n_ab, (int)ab.size());
        llama_dit_train_free(c);
        return nullptr;
    }
    // MUST happen before the forward graph is built: ggml puts a PARAM-flagged
    // leaf into cgraph->nodes rather than cgraph->leafs (ggml.c:7857), and
    // ggml_opt only creates gradient accumulators for gf->nodes. The pairs are
    // created ONCE and shared by every bucket's graph, so all buckets train the
    // same adapter.
    for (ggml_tensor * t : ab) {
        ggml_set_param(t);
    }

    // ── Text key-padding mask ───────────────────────────────────────────────
    // Installed unconditionally: captions are padded to a fixed `text_rows` so
    // ONE static graph per bucket serves every item in it (and the empty caption
    // used by dropout, which is much shorter). Its PRESENCE is graph topology,
    // its VALUES are a graph INPUT refilled per item -- see
    // llama_dit_krea2_set_text_mask. The bias is why the graph cannot take
    // the flash-attention path.
    c->h_mask.assign((size_t)p.text_rows, 1.0f);
    llama_dit_krea2_set_text_mask(c->dit, c->h_mask.data(), p.text_rows);

    // ── Scheduler ───────────────────────────────────────────────────────────
    // ONE scheduler for every bucket. Its compute buffer is therefore sized to
    // the largest graph that ran through it rather than to the sum, which is
    // why N buckets do not cost N times the activation memory. Measured on the
    // 320x256 / 256x320 pair: 1633.57 MiB then 1697.22 MiB, i.e. the max and
    // not the sum. The gradient accumulators and AdamW momenta do not multiply
    // either -- there is one optimizer context and they are keyed by parameter.
    {
        ggml_backend_t dit_be = dit_backend(c->dit);
        ggml_backend_t backends[2];
        int n_backends = 1;
        backends[0] = dit_be;
        if (!ggml_backend_is_cpu(dit_be)) {
            c->cpu_fallback = ggml_backend_cpu_init();
            if (!c->cpu_fallback) {
                fprintf(stderr, "%s: failed to create the CPU fallback backend\n", __func__);
                llama_dit_train_free(c);
                return nullptr;
            }
            backends[1] = c->cpu_fallback;
            n_backends  = 2;
        }
        c->sched = ggml_backend_sched_new(backends, /*bufts =*/ nullptr, n_backends,
                                          /*graph_size =*/ 65536 * 4,
                                          /*parallel =*/ false, /*op_offload =*/ false);
        if (!c->sched) {
            fprintf(stderr, "%s: ggml_backend_sched_new failed\n", __func__);
            llama_dit_train_free(c);
            return nullptr;
        }
    }

    // ── One graph per bucket ────────────────────────────────────────────────
    for (size_t i = 0; i < c->bk.size(); i++) {
        train_bucket_state & b = c->bk[i];

        struct ggml_init_params gp = {
            /*.mem_size   =*/ (size_t)1024 * 1024 * 1024,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        b.ctx_compute = ggml_init(gp);
        if (!b.ctx_compute) {
            fprintf(stderr, "%s: ggml_init failed for bucket %zu (%dx%d)\n",
                    __func__, i, b.w, b.h);
            llama_dit_train_free(c);
            return nullptr;
        }
        b.gf = ggml_new_graph_custom(b.ctx_compute, 65536, /*grads =*/ true);
        if (!b.gf) {
            fprintf(stderr, "%s: ggml_new_graph_custom failed for bucket %zu\n", __func__, i);
            llama_dit_train_free(c);
            return nullptr;
        }
        if (!dit_krea2_build_train_graph(c->dit, b.ctx_compute, b.gf,
                                         b.latent_w, b.latent_h, p.text_rows,
                                         p.text_taps, &b.g)) {
            llama_dit_train_free(c);
            return nullptr;
        }
        ggml_build_forward_expand(b.gf, b.g.output);

        // The text stream is the same width in every bucket -- it is a function
        // of the checkpoint and text_taps, not of the image geometry. If that
        // ever stopped holding, llama_dit_train_text_dim() (which answers
        // for bucket 0) would be quietly wrong for the others.
        if (b.g.text_dim != c->bk[0].g.text_dim) {
            fprintf(stderr, "%s: bucket %zu has text_dim %lld, bucket 0 has %lld\n",
                    __func__, i, (long long)b.g.text_dim, (long long)c->bk[0].g.text_dim);
            llama_dit_train_free(c);
            return nullptr;
        }

    }

    // ── The one optimizer ───────────────────────────────────────────────────
    // max_graph_size is the LARGEST bucket's graph: it sizes ggml_opt's own
    // forward graph copy, and undersizing it for a later bucket would truncate
    // that bucket's graph rather than fail loudly.
    {
        size_t max_graph = 0;
        for (const train_bucket_state & b : c->bk) {
            max_graph = std::max(max_graph, (size_t) ggml_graph_size(b.gf));
        }
        ggml_opt_params op = ggml_opt_default_params(c->sched, GGML_OPT_LOSS_TYPE_MEAN_SQUARED_ERROR);
        op.optimizer       = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
        op.get_opt_pars    = train_get_opt_pars;
        op.get_opt_pars_ud = c;
        op.max_grad_norm   = p.max_grad_norm;
        op.opt_period      = p.accum;
        op.max_graph_size  = max_graph;
        c->opt = ggml_opt_init(op);
        if (!c->opt) {
            fprintf(stderr, "%s: ggml_opt_init failed\n", __func__);
            llama_dit_train_free(c);
            return nullptr;
        }
        // BEFORE any ggml_opt_prepare_alloc: the multi-graph registry inside
        // ggml_opt is only active with reuse_graphs, and without it a second
        // prepare_alloc would rebuild the backward from scratch every switch.
        ggml_opt_set_reuse_graphs(c->opt, true);
        ggml_opt_prepare_alloc(c->opt, c->bk[0].ctx_compute, c->bk[0].gf,
                               c->bk[0].g.latent, c->bk[0].g.output);
    }

    // Scratch sized to the LARGEST bucket, so one set of buffers serves all.
    int64_t max_elems = 0;
    for (const train_bucket_state & b : c->bk) {
        if (b.latent_elems > max_elems) max_elems = b.latent_elems;
    }
    c->h_xt.resize((size_t)max_elems);
    c->h_target.resize((size_t)max_elems);
    c->h_patch.resize((size_t)max_elems);
    c->h_text.resize((size_t)c->bk[0].g.text_dim * p.text_rows);

    fprintf(stderr,
        "%s: krea2 LoRA training ready -- scope=%s, %d pairs (rank=%d alpha=%.2f), "
        "%zu bucket(s), %d text rows of %lld, text=%s, accum=%d, attention=%s\n",
        __func__, c->scope.c_str(), c->n_pairs, p.rank, (double)p.alpha,
        c->bk.size(), p.text_rows, (long long)c->bk[0].g.text_dim,
        p.text_taps > 0 ? "tap stack, refiner IN the graph" : "pre-fused",
        p.accum,
        c->bk[0].g.flash_attn ? "flash" : "manual soft-max (key-padding bias installed)");
    for (size_t i = 0; i < c->bk.size(); i++) {
        const train_bucket_state & b = c->bk[i];
        fprintf(stderr, "%s:   bucket %zu: %dx%d px, %lld tokens, %lld latent floats, mu=%.5f\n",
                __func__, i, b.w, b.h, (long long)b.g.n_patches,
                (long long)b.latent_elems, (double)b.mu);
    }
    return c;
}

int  llama_dit_train_step_count(const struct llama_dit_train_ctx * c) { return c ? c->steps   : 0; }
int  llama_dit_train_pair_count(const struct llama_dit_train_ctx * c) { return c ? c->n_pairs : 0; }
int  llama_dit_train_text_dim  (const struct llama_dit_train_ctx * c) { return c ? (int)c->bk[0].g.text_dim : 0; }
int  llama_dit_train_latent_elems(const struct llama_dit_train_ctx * c) { return c ? (int)c->bk[0].latent_elems : 0; }
bool llama_dit_train_flash_attn(const struct llama_dit_train_ctx * c) { return c ? c->bk[0].g.flash_attn : false; }

int llama_dit_train_bucket_count(const struct llama_dit_train_ctx * c) {
    return c ? (int)c->bk.size() : 0;
}

// Out of range returns a REFUSAL value rather than bucket 0's: bucket 0 is the
// square one, so answering with it would let a caller size a portrait read as a
// square and get a plausible-looking short read instead of an error.
int llama_dit_train_latent_elems_bucket(const struct llama_dit_train_ctx * c, int bucket) {
    if (!c || bucket < 0 || bucket >= (int)c->bk.size()) return 0;
    return (int)c->bk[(size_t)bucket].latent_elems;
}

bool llama_dit_train_bucket_size(const struct llama_dit_train_ctx * c, int bucket,
                                      int * out_w, int * out_h) {
    if (!c || bucket < 0 || bucket >= (int)c->bk.size()) return false;
    if (out_w) *out_w = c->bk[(size_t)bucket].w;
    if (out_h) *out_h = c->bk[(size_t)bucket].h;
    return true;
}

float llama_dit_train_bucket_mu(const struct llama_dit_train_ctx * c, int bucket) {
    if (!c || bucket < 0 || bucket >= (int)c->bk.size()) return 0.0f;
    return c->bk[(size_t)bucket].mu;
}

int llama_dit_train_pair_b_absmax(const struct llama_dit_train_ctx * c,
                                       const char * prefix,
                                       float * out_b_absmax) {
    if (out_b_absmax) *out_b_absmax = 0.0f;
    if (!c || !c->dit) return -1;

    const size_t plen = prefix ? strlen(prefix) : 0;

    llama_dit_ctx * dit = const_cast<llama_dit_ctx *>(c->dit);
    std::vector<ggml_tensor *> ab((size_t)c->n_pairs * 2, nullptr);
    const int n_ab = llama_dit_krea2_lora_params(dit, ab.data(), (int)ab.size());
    if (n_ab != (int)ab.size()) return -1;

    int   matched = 0;
    float absmax  = 0.0f;
    std::vector<float> host;
    // llama_dit_krea2_lora_params emits the pairs flat as a0,b0,a1,b1,...
    // and names them "<target weight>.lora_a" / ".lora_b", so the prefix test is
    // against the TARGET's own GGUF name.
    for (int i = 0; i < c->n_pairs; i++) {
        ggml_tensor * b = ab[(size_t)i * 2 + 1];
        if (!b) continue;
        const char * name = ggml_get_name(b);
        if (plen && (!name || strncmp(name, prefix, plen) != 0)) continue;
        matched++;
        host.resize((size_t)ggml_nelements(b));
        ggml_backend_tensor_get(b, host.data(), 0, host.size() * sizeof(float));
        for (float v : host) {
            const float a = std::fabs(v);
            if (a > absmax) absmax = a;
        }
    }
    if (out_b_absmax) *out_b_absmax = absmax;
    return matched;
}
float llama_dit_train_last_lr  (const struct llama_dit_train_ctx * c) { return c ? c->last_lr : -1.0f; }
float llama_dit_train_last_grad_norm(const struct llama_dit_train_ctx * c) { return c ? c->last_grad_norm : -1.0f; }
float llama_dit_train_last_clip_coef(const struct llama_dit_train_ctx * c) { return c ? c->last_clip_coef : -1.0f; }
int   llama_dit_train_clipped_steps (const struct llama_dit_train_ctx * c) { return c ? c->clipped_steps  : 0; }

const char * llama_dit_train_backend_name(const struct llama_dit_train_ctx * c) {
    if (!c || !c->dit) return nullptr;
    ggml_backend_t b = dit_backend(const_cast<llama_dit_ctx *>(c->dit));
    return b ? ggml_backend_name(b) : nullptr;
}

bool llama_dit_train_step(
    struct llama_dit_train_ctx * c,
    const float * const * latents,
    const float * const * texts,
    const int           * text_rows,
    int                   n_items,
    const float         * empty_text,
    int                   empty_rows,
    float               * out_loss
) {
    // Bucket 0 IS the square bucket, and is the only bucket a bucket-less
    // context has, so this is the pre-bucketing entry point unchanged.
    return llama_dit_train_step_bucket(c, 0, latents, texts, text_rows, n_items,
                                            empty_text, empty_rows, out_loss);
}

bool llama_dit_train_step_bucket(
    struct llama_dit_train_ctx * c,
    int                   bucket,
    const float * const * latents,
    const float * const * texts,
    const int           * text_rows,
    int                   n_items,
    const float         * empty_text,
    int                   empty_rows,
    float               * out_loss
) {
    if (!c || !latents || !texts || !text_rows) {
        fprintf(stderr, "%s: NULL argument\n", __func__);
        return false;
    }
    if (bucket < 0 || bucket >= (int)c->bk.size()) {
        fprintf(stderr, "%s: bucket %d is outside the %zu-bucket set\n",
                __func__, bucket, c->bk.size());
        return false;
    }
    train_bucket_state & b = c->bk[(size_t)bucket];

    c->last_bucket = bucket;
    if (n_items != c->p.accum) {
        fprintf(stderr, "%s: n_items %d != accum %d -- a step is exactly one "
                "accumulation window\n", __func__, n_items, c->p.accum);
        return false;
    }
    if (c->p.caption_dropout > 0.0f && (!empty_text || empty_rows <= 0)) {
        fprintf(stderr, "%s: caption_dropout=%g but no empty_text was supplied\n",
                __func__, (double)c->p.caption_dropout);
        return false;
    }
    for (int i = 0; i < n_items; i++) {
        if (!latents[i] || !texts[i]) {
            fprintf(stderr, "%s: item %d has a NULL latent or text\n", __func__, i);
            return false;
        }
        if (text_rows[i] <= 0 || text_rows[i] > c->p.text_rows) {
            fprintf(stderr, "%s: item %d has %d text rows, must be in [1, %d]\n",
                    __func__, i, text_rows[i], c->p.text_rows);
            return false;
        }
    }
    if (empty_rows > c->p.text_rows) {
        fprintf(stderr, "%s: empty_text has %d rows, must be <= %d\n",
                __func__, empty_rows, c->p.text_rows);
        return false;
    }

    // POISONED CONTEXTS DO NOT STEP AGAIN. Argument refusals above run before
    // any work and leave the context usable; from here on the accumulation
    // window is entered and every failure is terminal, so a caller that ignored
    // the previous false must not be allowed to keep training on parameters
    // that may hold a partial update.
    if (c->poisoned) {
        fprintf(stderr, "%s: refusing to step: an earlier training failure left this context's "
                        "LoRA weights possibly partially accumulated or partially updated, and "
                        "there is no rollback. Free the context and start from a saved "
                        "checkpoint.\n", __func__);
        return false;
    }

    // Linear warmup then constant. `steps` is the number of COMPLETED steps.
    c->cur_lr = c->p.lr;
    if (c->p.warmup_steps > 0 && c->steps < c->p.warmup_steps) {
        c->cur_lr = c->p.lr * (float)(c->steps + 1) / (float)c->p.warmup_steps;
    }

    const llama_dit_params mp = llama_dit_get_params(c->dit);
    const int    pz  = mp.patch_size;
    const int64_t ne = b.latent_elems;

    ggml_opt_result_t res = ggml_opt_result_init();
    double loss_sum = 0.0;
    bool   ok       = true;

    for (int i = 0; i < n_items && ok; i++) {
        // POINT THE ONE OPTIMIZER AT THIS BUCKET'S GRAPH, every item. It is a
        // no-op when the graph is already the active one, and on a switch it
        // restores that graph's gb_grad/gb_opt and drops the stale tensor
        // addresses the other bucket's allocation left behind.
        ggml_opt_prepare_alloc(c->opt, b.ctx_compute, b.gf, b.g.latent, b.g.output);

        if (!b.opt_graph_built) {
            // ggml_opt_build -- the only reader of LLAMA_GRAD_TYPE -- runs
            // inside the FIRST ggml_opt_alloc for THIS graph, not inside
            // ggml_opt_init, so every bucket needs the env scope on its first
            // visit.
            const char * gt = c->p.grad_type == LLAMA_DIT_TRAIN_GRAD_F32  ? "f32"
                            : c->p.grad_type == LLAMA_DIT_TRAIN_GRAD_BF16 ? "bf16"
                            : nullptr;
            train_env_scope grad_env(gt ? "LLAMA_GRAD_TYPE" : nullptr, gt);
            ggml_opt_alloc(c->opt, /*backward =*/ true);
            b.opt_graph_built = true;
        } else {
            ggml_opt_alloc(c->opt, /*backward =*/ true);
        }
        if (ggml_opt_alloc_failed(c->opt)) {
            fprintf(stderr, "%s: ggml_opt_alloc failed (step %d, item %d)\n",
                    __func__, c->steps, i);
            ok = false;
            break;
        }
        // Re-read every item: the labels tensor belongs to the ACTIVE graph, so
        // caching one would hand the previous bucket's tensor to this bucket.
        ggml_tensor * labels = ggml_opt_labels(c->opt);
        if (!labels) {
            fprintf(stderr, "%s: ggml_opt has no labels tensor\n", __func__);
            ok = false;
            break;
        }

        // ── the item's noise, timestep, noisy latent and flow target ────────
        // THIS BUCKET's mu: the timestep distribution follows the token count.
        const float t = llama_dit_train_sample_t(&c->rng, b.mu);
        const float * x0 = latents[i];
        for (int64_t k = 0; k < ne; k++) {
            const float eps = (float)train_normal(&c->rng);
            c->h_xt[(size_t)k]     = (1.0f - t) * x0[k] + t * eps;
            c->h_target[(size_t)k] = eps - x0[k];
        }

        // ── caption dropout ─────────────────────────────────────────────────
        // Always draw, even when caption_dropout == 0: consuming a fixed
        // number of RNG values per item keeps the downstream stream (noise,
        // timestep, ...) identical across dropout rates, so two runs that
        // differ only in caption_dropout are directly comparable step-for-step.
        // The draw below is simply discarded when the rate is exactly 0.
        const float draw = (float)train_uniform(&c->rng);
        const bool  drop = c->p.caption_dropout > 0.0f && draw < c->p.caption_dropout;
        const float * src_text = drop ? empty_text : texts[i];
        const int     src_rows = drop ? empty_rows : text_rows[i];

        std::fill(c->h_text.begin(), c->h_text.end(), 0.0f);
        memcpy(c->h_text.data(), src_text,
               (size_t)b.g.text_dim * (size_t)src_rows * sizeof(float));
        for (int r = 0; r < c->p.text_rows; r++) {
            c->h_mask[(size_t)r] = (r < src_rows) ? 1.0f : 0.0f;
        }
        llama_dit_krea2_set_text_mask(c->dit, c->h_mask.data(), c->p.text_rows);

        // ── upload ──────────────────────────────────────────────────────────
        dit_krea2_patchify_host(c->h_xt.data(), b.latent_w, b.latent_h, c->latent_c, pz,
                                c->h_patch.data());
        ggml_backend_tensor_set(b.g.latent, c->h_patch.data(), 0, ggml_nbytes(b.g.latent));

        dit_krea2_patchify_host(c->h_target.data(), b.latent_w, b.latent_h, c->latent_c, pz,
                                c->h_patch.data());
        ggml_backend_tensor_set(labels, c->h_patch.data(), 0, ggml_nbytes(labels));

        ggml_backend_tensor_set(b.g.timestep, &t, 0, sizeof(float));
        ggml_backend_tensor_set(b.g.text, c->h_text.data(), 0, ggml_nbytes(b.g.text));

        // STAYS INSIDE THE ITEM LOOP. The RoPE tables and the other graph
        // constants are rebuilt for THIS bucket's token grid on every item, so
        // switching buckets between steps cannot leave the previous geometry's
        // tables in place.
        if (!dit_krea2_upload_train_constants(c->dit, &b.g)) {
            fprintf(stderr, "%s: failed to upload the graph constants\n", __func__);
            ok = false;
            break;
        }

        ggml_opt_eval(c->opt, res);

        // ASK, BECAUSE ggml_opt_eval CANNOT TELL US. A failed backend compute
        // used to fall through in ggml-opt.cpp and append the previous step's
        // loss as this step's result, so the finite-loss check below passed on
        // a step that never ran. It now appends nothing and records a status,
        // and the status is STICKY: the failure can land between optimizer
        // nodes, so the LoRA weights may hold a partial update that nothing can
        // distinguish from a complete one. This context is finished.
        const enum ggml_status cs = ggml_opt_last_compute_status(c->opt);
        if (cs != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "%s: backend compute failed with status %d at step %d item %d; "
                            "the adapter weights may be partially updated and will not be saved\n",
                    __func__, (int)cs, c->steps, i);
            ok = false;
            break;
        }

        const float l = ggml_opt_result_loss_last(res);
        if (!std::isfinite(l)) {
            fprintf(stderr, "%s: non-finite loss %g at step %d item %d\n",
                    __func__, (double)l, c->steps, i);
            ok = false;
            break;
        }
        loss_sum += (double)l;
    }
    ggml_opt_result_free(res);

    // EVERY FAILURE FROM HERE BACK TO THE TOP OF THE WINDOW IS TERMINAL, not
    // only the backend-compute one. The state may be partially accumulated,
    // partially updated, or neither, and this code cannot tell which, so it is
    // conservatively terminal in all cases. Marking only the compute failure
    // left the NaN case free to save an adapter built from poisoned weights,
    // which is the same defect wearing a different hat.
    if (!ok) {
        c->poisoned = true;
        return false;
    }

    const float gn = ggml_opt_grad_norm(c->opt);
    if (!std::isfinite(gn)) {
        fprintf(stderr, "%s: non-finite gradient norm %g at step %d\n",
                __func__, (double)gn, c->steps);
        c->poisoned = true;
        return false;
    }

    // THE CLIP COEFFICIENT ggml_opt ACTUALLY APPLIES, not a re-derivation with
    // different guards: clamp(max_norm / clamp(norm, 1e-6, 1e10), 0, 1), and
    // exactly 1 when clipping is disabled. Kept separate from the cumulative
    // clipped fraction below, because "this step was clipped, and by how much"
    // and "what share of the run has been clipping" answer different questions
    // and collapsing them into one "clip rate" number loses both.
    float clip_coef = 1.0f;
    if (c->p.max_grad_norm > 0.0f) {
        const float denom = std::min(std::max(gn, 1e-6f), 1e10f);
        clip_coef = std::min(std::max(c->p.max_grad_norm / denom, 0.0f), 1.0f);
    }

    c->steps++;
    c->last_lr         = c->cur_lr;
    c->last_grad_norm  = gn;
    c->last_clip_coef  = clip_coef;
    if (clip_coef < 1.0f) { c->clipped_steps++; }
    // MSE is already scaled by 1/opt_period per item (ggml-opt.cpp), so the sum
    // over the accumulation window IS the mean squared error of the batch.
    if (out_loss) *out_loss = (float)loss_sum;
    return true;
}

bool llama_dit_train_save(
    struct llama_dit_train_ctx * c,
    const char  * path,
    const char  * lora_name,
    const char ** extra_kv
) {
    if (!c || !path) {
        fprintf(stderr, "%s: NULL ctx or path\n", __func__);
        return false;
    }
    if (c->poisoned) {
        fprintf(stderr, "%s: refusing to write %s: an earlier training failure left this context's "
                        "accumulation window abandoned, so the LoRA weights may be partially "
                        "accumulated or partially updated and there is no rollback. Checkpoints "
                        "written before the failure are untouched.\n",
                __func__, path);
        return false;
    }
    std::vector<const char *> kv;
    for (const char ** k = extra_kv; k && *k; k++) {
        kv.push_back(*k);
    }
    if (kv.size() % 2 != 0) {
        fprintf(stderr, "%s: extra_kv has an odd number of entries\n", __func__);
        return false;
    }
    const std::string steps = std::to_string(c->steps);
    kv.push_back("lora.training_steps");
    kv.push_back(steps.c_str());
    kv.push_back(nullptr);

    return llama_dit_krea2_lora_save(c->dit, path,
                                          lora_name ? lora_name : "krea2-lora",
                                          kv.data());
}
