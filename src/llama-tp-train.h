#pragma once

// Symmetric tensor-parallel LoRA training driver (DeepSeek V4).
//
// Tensor parallelism needs EVERY rank to run the same training step in lockstep: the forward / backward graphs contain collectives (tp_enter, tp_allreduce,
// tp_logits_all, the gradient and norm sums of the optimizer). tp_train_run is that SPMD program: every rank calls it with its own context, rank 0 with the job and
// the corpus, the other ranks with nothing (they receive everything over the TP communicator). Rank 0 owns all I/O (corpus, log, checkpoints, the exported adapter,
// the progress callbacks); the others only compute.
//
// Wire protocol (the communicator is reused as it is: broadcast, allreduce_sum_f16 (F32 wire), allgather_f16 and abort; nothing in tp_comm changes):
//   1. job blob         rank 0 -> all  (broadcast)        hyper-parameters, geometry, targets
//   2. init blob        rank 0 -> all  (broadcast)        optional FULL adapter (a resume file or --lora-init) + the step to start from; every rank slices it
//   3. setup vote       all -> all     (allreduce)        every rank built its adapter / optimizer, or says it could not (symmetric refusal: no rank is left waiting)
//   4. per step:        rank 0 -> all  (broadcast)        {command RUN / CANCEL / STOP, step, the window's n_ctx + 1 tokens}; then compute, then at a checkpoint step
//                       all -> rank 0  (allgather)        the sliced adapter tensors, rank 0 writes the FULL adapter (a plain LoRA GGUF + the step)
//                       all <-> all    (allreduce)        CRC of the replicated tensors: every rank holds the same bits
//
// Failure model: any rank that fails (compute error, a collective error, an exception) aborts the communicator, so every peer blocked in a collective sees EOF and
// returns within milliseconds; a rank that hangs without dying is caught by the collective timeout (tp_train_job::timeout_ms). The group is then unusable (the TP
// contract): the caller exits. Non-fatal outcomes agree on every rank and leave the group alive: cancel, a refused setup, a non-finite loss.
//
// Determinism: same data order (rank 0 picks the windows), same step schedule, same optimizer / schedule parameters (they travel in the job blob). The replicated
// adapter tensors start bit-identical (a name-seeded draw or the init blob) and receive bit-identical updates (their gradients are all-reduced / whole on every rank).
// Generic checkpoints are SHARDED: every rank writes its own state file (its adapter slices and its optimizer's own named state, any optimizer, any adapter dtype, master
// copies), rank 0's file also holds the gathered full adapter; the directory must be shared by the ranks (src/llama-ckpt-dist.h). The legacy adapter .ckpt (a plain LoRA GGUF + the step) does NOT carry the AdamW moments, so a resume from it restarts them (a short warm-up of the
// optimizer). With job.state_dir set, every checkpoint is ALSO a generic checkpoint of src/llama-ckpt.h (ckpt-<step>/ with a sha256 manifest, written atomically):
// the FULL adapter, the FULL AdamW moments (gathered from the ranks exactly like the adapter), the optimizer's iteration counter, the step; job.state_resume continues
// from it and the loss curve continues as if the run had never stopped (the moments are sliced to the ranks like the adapter). The identity of the checkpoint (model,
// configuration, number of ranks) is verified before anything is loaded.

#include "ggml.h"
#include "ggml-opt.h"

#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

struct llama_context;
class  tp_comm;

struct tp_train_job {
    // ---- identical on every rank (travels in the job blob) ----
    int32_t  n_ctx_train   = 0;       // tokens per window: at most the context's n_ctx and n_ubatch (checked on every rank)
    int32_t  lora_rank     = 8;
    float    lora_alpha    = 0.0f;    // 0 = the rank
    std::vector<std::string> targets; // substrings of the tensor names; empty = every supported DeepSeek V4 target
    int32_t  epochs        = 1;
    int32_t  stride        = 0;       // distance between window starts, 0 = n_ctx / 2 (as llama-finetune)
    int32_t  optimizer     = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    float    lr0           = 1e-4f;
    float    lr_min        = -1.0f;   // < 0: constant learning rate; else halves every scale_epoch towards lr_min over decay_epochs (lr_opt::get_lr)
    float    decay_epochs  = -1.0f;
    float    wd            = 0.0f;
    float    max_grad_norm = 0.0f;    // global gradient-norm clip on the ALL-REDUCED gradient (0 = off); identical on every rank
    int32_t  warmup_steps  = 0;       // linear warmup over the first N optimizer steps (src/llama-lr-sched.h)
    bool     cosine        = false;   // cosine decay from lr0 to lr_min (lr0 / 10 when lr_min <= 0) over all the steps, after the warmup; replaces the per-epoch halving
    float    val_split     = 0.0f;    // the last windows are NOT trained on (as llama-finetune: the first (1 - val_split) of the windows are); there is no evaluation pass under TP
    int32_t  eval_windows  = 0;       // > 0: held-out loss over up to this many of the val_split windows (forward only, no gradients), at the start, every eval_every steps and at the end
    int32_t  eval_every    = 0;       // 0 = only at the start and at the end
    int32_t  ckpt_every    = 0;       // write a checkpoint every N steps (0 = only at the end)
    uint64_t generation    = 0;       // the training generation (P3c-lib): recorded in every generic checkpoint
    int32_t  timeout_ms    = 600000;  // every blocking collective during the run (rank 0 may be slow: the window read, a checkpoint write, a rank behind)
    int32_t  restore_timeout_ms = 30000; // the communicator's timeout after the run
    int32_t  gen_new       = 0;       // > 0: BEFORE any training, greedy generation of up to this many tokens per prompt with the base model (a fresh adapter: B = 0) and then with the
                                      // adapter in init_path, plus the held-out loss and top-1 accuracy of every eval window under each (needs init_path, not resume)
    bool     gen_only      = false;   // true: stop after the generation phase (no optimizer step, no export)
    // low precision parameters (docs/training-optimizers.md); identical on every rank, they travel in the job blob (appended after gen_only)
    int32_t  master_weights = 0;      // ggml_opt_master_weights: 0 = none (stochastic rounding of BF16 / F16 parameters), 1 = F32 master copy
    uint32_t sr_seed        = 0;      // seed of the stochastic rounding RNG: the same on every rank, so the ranks write the same bits
    int32_t  adapter_dtype  = GGML_TYPE_F32; // ggml_type of the LoRA A / B tensors (F32, BF16, F16)
    int32_t  q8_block       = 0;      // adamw8bit / adamw4bit block (0 = 256)
    int32_t  resqadam_rank  = 0;      // ResQAdam principal subspace rank r (1..1024; 0 = 32)
    bool     cautious       = false;  // cautious sign-alignment update mask (arXiv:2411.16085)
    // ---- rank 0 only (never sent) ----
    std::string init_path;            // a FULL adapter GGUF: a checkpoint to resume (resume = true) or an initial adapter (resume = false)
    bool        resume = false;       // true: continue at the step stored in init_path (the epoch / schedule continue too)
    std::string out_path;             // the exported FULL adapter (a plain LoRA GGUF loadable by the single-process server / CLI); empty = not exported
    std::string ckpt_path;            // empty = out_path + ".ckpt"
    std::string state_dir;            // non-empty (rank 0; the ranks are told): also write generic checkpoints (adapter + AdamW moments + step) under this directory
    int32_t     state_keep_last = 0;  // > 0: keep the newest K of them
    std::string state_resume;         // "latest" (in state_dir) or a checkpoint directory: resume from it instead of init_path
    std::string identity_tag;         // opaque (the model file's size, ...): hashed into the identity a resume must match
    std::vector<int32_t> tokens;      // the corpus
    std::vector<std::vector<int32_t>> gen_prompts;   // free prompts for the generation phase (each at most n_ctx_train - gen_new tokens)
    int32_t  gen_cont      = 0;       // that many of the eval windows also serve as prompts: their first gen_prefix tokens, the window's own next tokens are the reference
    int32_t  gen_prefix    = 0;
    uint64_t window_seed   = 0;       // rank 0 only: 0 = the windows in corpus order every epoch; N > 0 = a seeded permutation of the training windows per epoch (tp_window_order)
};

// The order the training windows are visited in epoch `epoch`: the identity when seed == 0, else a permutation fixed by (seed, epoch). Pure: a resume reproduces it.
std::vector<int64_t> tp_window_order(int64_t n_windows, uint64_t seed, int64_t epoch);

// What the generation phase found (rank 0). condition 0 = the base model, 1 = with the adapter.
struct tp_gen_item {
    std::vector<int32_t> prompt;
    std::vector<int32_t> reference;   // corpus prompts only: the true next tokens
    std::vector<int32_t> out[2];
};
struct tp_gen_result {
    std::vector<double> win_loss[2];  // per eval window
    std::vector<double> win_acc[2];   // top-1 next-token accuracy per eval window
    std::vector<tp_gen_item> items;
};

struct tp_train_progress {
    int64_t step        = 0;   // optimizer steps done (global, includes the steps before a resume)
    int64_t total_steps = 0;
    int32_t epoch       = 0;
    double  loss        = 0.0;
    double  lr          = 0.0;
    double  grad_norm   = NAN;   // global gradient norm before clipping (NaN when the optimizer did not report one)
};

// Rank 0 callbacks (all optional). should_cancel is polled before every step; its verdict reaches every rank in the step's control broadcast.
struct tp_train_hooks {
    std::function<void(const tp_train_progress &)> on_step;
    std::function<void(const std::string &)>       on_checkpoint;   // path of a checkpoint just written
    std::function<void(const std::string &)>       on_state_saved;  // directory of a generic checkpoint just written (the backup uploads it)
    std::function<bool(int rank, const char * phase)> ckpt_hook;   // TEST ONLY, every rank: the phases of sckp_dist_save_args::hook (kill a rank in the middle of a checkpoint)
    std::function<bool(const std::string &)>       is_pinned;       // checkpoint names the retention must not delete
    std::function<void(int64_t step, double loss, int n_windows)> on_eval;   // held-out mean loss after `step` optimizer steps (step = the resume step at the start)
    std::function<bool()>                          should_cancel;
    // TEST ONLY, every rank: called at "setup", "step_begin" (after the control broadcast, before the compute: a rank that dies here leaves its peers blocked in the
    // step's first collective) and "step_end" (after the optimizer step)
    std::function<void(int rank, int64_t step, const char * phase)> test_hook;
    // TEST ONLY, every rank: called with the live adapter right before an export gathers it (the replica check must catch a rank whose replicated tensors drifted)
    std::function<void(int rank, struct llama_adapter_lora * adapter)> test_adapter;
};

enum tp_train_status : int32_t {
    TP_TRAIN_OK        = 0,
    TP_TRAIN_CANCELLED = 1,    // every rank stopped at the same step; the group is alive; the last checkpoint / export was written
    TP_TRAIN_REFUSED   = -2,   // setup failed on at least one rank (symmetric: the group is alive); error names it
    TP_TRAIN_NONFINITE = -3,   // a non-finite loss or collective value (symmetric, group alive)
    TP_TRAIN_FAILED    = -4,   // a rank failed or was lost: the communicator is aborted, the group is unusable
};

struct tp_train_result {
    int32_t     status = TP_TRAIN_FAILED;
    std::string error;
    int64_t     steps_done  = 0;
    int64_t     total_steps = 0;
    double      last_loss   = 0.0;
    std::vector<std::pair<int64_t, double>> evals;   // rank 0: (step, held-out mean loss) of every evaluation, in order
    uint32_t    adapter_crc = 0;   // rank 0: CRC32C of the exported FULL adapter tensors (sorted by name, A then B)
    std::string ckpt_path;         // rank 0: the last checkpoint written ("" if none)
    std::string out_path;          // rank 0: the exported adapter ("" if none)
    tp_gen_result gen;             // rank 0: the generation phase (empty when job.gen_new == 0)
};

// The SPMD entry. Every rank calls it with its own context (a deepseek4 model loaded with the same TP configuration, context n_ctx == n_ubatch == the training window).
// Rank 0 passes the job (and the hooks), the others nullptr. Returns the status (also in out->status); `out` may be null.
int32_t tp_train_run(llama_context * ctx, tp_comm & comm, const tp_train_job * job, const tp_train_hooks * hooks, tp_train_result * out);

// ---- adapter files (also used by the tests and the single-process comparison) ----
struct tp_full_tensor {
    int64_t ne0 = 0, ne1 = 0;
    std::vector<float> v;
};
struct tp_full_lora {
    float   alpha = 0.0f;
    int64_t step  = 0;     // the optimizer step the file was written at (checkpoints; 0 in a plain adapter)
    std::vector<std::pair<std::string, std::pair<tp_full_tensor, tp_full_tensor>>> ab;   // base tensor name -> (A, B), sorted by name
};
bool     tp_full_lora_read(const std::string & path, tp_full_lora * out, std::string * err);
bool     tp_full_lora_write(const std::string & path, const std::string & arch_name, const tp_full_lora & a, std::string * err);   // atomic: temp file + rename
uint32_t tp_full_lora_crc(const tp_full_lora & a);

// The default targets: every DeepSeek V4 weight the training graph runs through a LoRA hook.
const std::vector<std::string> & tp_train_default_targets();
