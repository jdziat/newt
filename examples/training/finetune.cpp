#include <fstream>
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include "../../src/llama-tp-cmd.h"
#include "../../src/llama-tp-train.h"
#include "../../src/llama-hash.h"
#include "finetune-ckpt.h"
#include "llama-train-progress.h"
#include "llama-dp.h"
#include "s3-backup.h"
#include <memory>
#include <string>

#include <atomic>
#include <clocale>
#include <sys/stat.h>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <vector>

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267)  // possible loss of data
#endif

// llama-finetune options of this file (stripped from argv before the common parser sees it):
//   --lora-rank R [--lora-alpha A] [--lora-targets a,b,c] --lora-out FILE   train a NEW LoRA adapter (otherwise: full fine-tune, or the adapters given with --lora)
//   --warmup-steps N         linear learning-rate warmup over the first N optimizer steps (step s runs at lr * (s + 1) / N)
//   --lr-cosine              cosine decay from -lr to -lr-min (default lr / 10) over all the steps, after the warmup (replaces the per-epoch exponential decay)
//   --optimizer NAME         adamw (default) | sgd | sgdm | lion | adafactor | adamw8bit | adamw4bit | lion8bit | lion4bit | adopt | apollo | dion | resqadam (docs/training-optimizers.md)
//   --cautious               cautious sign-alignment update mask (arXiv:2411.16085): zero extra state bytes
//   --resqadam-rank R        ResQAdam principal subspace rank (1..1024; default 32)
//   --adapter-dtype T        f32 (default) | bf16 | f16: dtype of the LoRA A / B tensors; BF16 / F16 are stepped with stochastic rounding (no master copy)
//   --train-low-precision    full-weight run on a BF16 / F16 model (qwen4exp): the BF16 / F16 weights themselves are trained in place (stochastic rounding, or an F32 master with --master-weights fp32); default off
//                            (a BF16 trunk is then frozen and only its F32 tensors train). W13 M3: 2 B weight + 4 B F32 gradient + the optimizer state (Adafactor: ~0) per trainable parameter
//   --no-export              full-weight --ep: skip the final export of the trained model (the checkpoint is the artifact). The export gathers every expert stack onto rank 0 and streams
//                            the whole model through it (the 41 GB PLE table is one tensor): rank 0 needs about 41 GB + the largest stack, and every other rank waits on it
//   --master-weights M       none (default) | fp32: with a BF16 / F16 adapter keep an F32 master copy (+4 B/param) instead of stochastic rounding
//   --window-seed N          TP training: visit the training windows in a seeded permutation per epoch (0 = corpus order); the LoRA A init has its own seed,
//                            LLAMA_LORA_INIT_SEED=N, which must be set on EVERY rank (a TP worker is another process)
//   --sr-seed N              seed of the stochastic rounding RNG (default 0; every data parallel rank uses the same one, so they write the same bits)
//   --q8-block N             adamw8bit quantisation block (power of two, 32..1024; default 256)
//   --grad-clip NORM         global gradient-norm clip (default 1.0; 0 = off). Under --dp-world / --tp the norm is taken over the ALL-REDUCED gradient, so every rank clips identically
//   --loss-log FILE          one line per optimizer step: "step N loss L" (and "params crc C" lines), for tests and comparisons
//   --lora-init FILE         start the new adapter from the FULL adapter in FILE (a plain LoRA GGUF) instead of the random initialisation; works single process and tensor parallel
//   tensor parallelism (DeepSeek V4; rank 0 = this process with --tp N --tp-listen-port P, ranks 1..N-1 = llama-tp-worker; see docs/multi-gpu-training.md):
//   --resume                   continue at the step stored in the --lora-init file (a checkpoint written by --ckpt-every or by a cancelled run)
//   --eval-windows N           (tensor parallel) held-out loss over N of the --val-split windows, forward only: at the start (the base model), every --eval-every steps and at the end
//   --max-steps N              train N optimizer steps and stop (with -epochs 1 and -val-split 0; the first N windows of the corpus; the learning-rate schedule spans exactly N steps), so a run ends with its final evaluation
//   --eval-file FILE           (every other loop: full-weight, --ep, --dp-*) the same measurement on a SEPARATE held-out text: N non-overlapping windows (--eval-windows, rounded up to a multiple of --dp-world, the ranks take
//                              every world-th window) evaluated forward only at the start, every --eval-every steps (0 = only the start and the end) and at the end, as the token-weighted mean over the ranks.
//   --eval-file2 FILE          a SECOND held-out text, scored with the same windows count at the same steps (a different-source check on the first); its log line is "eval2 step S loss L windows W".
//                              The log line is "eval step S loss L windows W" (--loss-log). Evaluation moves no weight (the optimizer step of an eval ubatch is the identity).
//   checkpoints (single process and --dp-*; the full training state: parameters of any dtype, optimizer state, step, LR position, RNG, data position; docs/training-checkpointing.md):
//   --ckpt-dir DIR             directory of the ckpt-<step> checkpoints (atomic, sha256 manifest)
//   --ckpt-local               --ckpt-dir is a node-local directory (no shared file system): each node keeps its own file, the manifest is copied to every node (ci/w13_ep_ring.py moves the files)
//   --save-every N             save every N optimizer steps (and at the end); --keep-last K keeps the newest K
//   --resume PATH|latest       continue from a checkpoint directory (or the newest valid one in --ckpt-dir); refuses a different model / config / world size
//   backup to S3-compatible object storage (S3-compatible object storagecloud, MinIO, ...; credentials from the ENVIRONMENT or --backup-credentials FILE, never from the command line):
//   --backup-s3 s3://BUCKET/PREFIX   upload every checkpoint after it is saved (multipart, retries, checksums; the manifest goes last)
//   --backup-ca-file FILE      PEM CA bundle that signed the endpoint's certificate (https endpoints are verified against the system store, or this file)
//   --backup-insecure          do NOT verify the endpoint's TLS certificate (a loud warning is logged; never for a real store)
//   --backup-endpoint URL      e.g. https://s3.example.com      --backup-region R   e.g. gra (default us-east-1)
//   --backup-abort-stale-hours H   at the start abort the unfinished multipart uploads under the prefix older than H hours (billed until aborted; 0 = never, the default)
//   --backup-keep N            keep the newest N checkpoints at the destination      --backup-async   upload from a background thread (training never waits for the network)
//   --backup-addressing path|virtual   path-style (default) or virtual-hosted URLs      --backup-credentials FILE   AWS-style INI or KEY=VALUE file
//   --backup-part-mb N         multipart part size (default 64, minimum 5)      --backup-retries N   attempts per request (default 6)
//   --restore-s3 s3://BUCKET/PREFIX[/ckpt-N]   download + verify a checkpoint (newest under the prefix, or the named one) into --ckpt-dir and resume from it
//   --ckpt-every N             write a resumable checkpoint (<lora-out>.ckpt) every N steps; a cancelled run (Ctrl-C on rank 0) writes one too
//   --tp-train-timeout-s S     longest wait of any rank for a collective during the run (default 600; a rank that hangs without dying is noticed after this long)
//   data parallelism (N processes, one per rank, same command line + its own rank; see docs/multi-gpu-training.md):
//   --dp-rank R --dp-world N   this process is rank R of N (0 <= R < N)
//   --dp-port P                rank 0: TCP port the other ranks connect to
//   --dp-hub HOST:PORT         ranks > 0: address of rank 0
//   --dp-param-sync none|verify|broadcast   after every step: nothing | compare a checksum of the trainable parameters across the ranks (default, fails on a
//                              mismatch) | overwrite every rank with rank 0's parameters (ranks on different backends, e.g. CUDA and CPU)
//   --dp-timeout-s S           per collective (default 600)
//   --generation N             the training generation (default 0 = none): a rank of an older generation cannot join the group, and every checkpoint records it
//   --progress-dir DIR         every rank writes g<generation>-rank<R>.progress there every 500 ms (last completed step, current collective) for a supervisor; with --generation, an
//                              abort marker or a newer published generation in DIR aborts this rank's collectives (src/llama-train-progress.h)
//   --freeze-base              train the LoRA adapter only: no F32 base weight is trainable (implied by --zero 3)
//   --zero 0|1|2|3              ZeRO sharding over the --dp-* group: 1 = optimizer state sharded, 2 = gradient too, 3 = the trainable parameters too (FSDP) (0 = off). Excludes --tp and --ep.
//   --zero-comm tcp|nccl|nccl-or-tcp            ZeRO collectives over the TCP star (default) or the NCCL provider on this rank's GPU (build with LLAMA_NCCL=ON; nccl-or-tcp falls back to the star on every rank when NCCL cannot start)
//   --zero-prefetch N [--zero-prefetch-mib M]   stage 3: stage the gather of the next N parameters (at most M MiB) while the current layer computes (0 = off, the default; same numbers)
//   --zero-state-save FILE / --zero-state-load FILE / --zero-state-format full|sharded   optimizer-state checkpoint (full: one file from rank 0, any world size can load it)
// expert parallelism (DeepSeek V4 LoRA, docs/expert-parallel-training.md): the --dp-* flags connect the group, which is then also the expert-parallel group:
//   --ep N                     every rank holds E/N of the routed experts of every layer and trains on its own windows; needs --dp-world N and -fa off. Excludes --tp.
//   --ep-layout contiguous|interleaved   which experts a rank owns (default contiguous)
//   --ep-mode a2a|gather       all-to-all dispatch (default) or all-gather + all-reduce
//   --ep-capacity-rows R       all-to-all receive capacity in rows per rank (0 = worst case, nothing can overflow; a step that exceeds a smaller R fails)
struct dp_args {
    int         rank = 0;
    int         world = 1;
    int         port = 0;
    std::string hub;
    int         sync = 1;   // verify
    int         timeout_s = 600;
    unsigned long long generation = 0;
    std::string progress_dir;
};

struct ft_args {
    int         lora_rank = 0;
    float       lora_alpha = 0.0f;
    std::string lora_targets;
    std::string lora_out;
    std::string loss_log;
    std::string lora_init;
    bool        resume = false;
    std::string resume_spec;     // --resume PATH|latest (single process / data parallel); empty with --resume = the legacy tensor-parallel resume
    std::string ckpt_dir;
    bool        ckpt_local = false;   // --ckpt-local: --ckpt-dir is node-local (no shared file system)
    std::string backup_ca_file;
    bool        backup_insecure = false;
    std::string backup_s3, backup_endpoint, backup_region = "us-east-1", backup_creds, backup_addressing = "path", restore_s3;
    int         backup_keep = 0, backup_part_mb = 64, backup_retries = 6;
    long long   backup_stale_hours = 0;   // --backup-abort-stale-hours H: at the start abort the unfinished multipart uploads under the prefix older than H hours (0 = never)
    bool        backup_async = false;
    int         save_every = 0;
    int         keep_last  = 0;
    int         ckpt_every = 0;
    int         tp_timeout_s = 600;
    int         eval_windows = 0;
    int         eval_every   = 0;
    int         max_steps    = 0;                // --max-steps N: stop after N optimizer steps (one epoch, no --val-split)
    std::string eval_file2;                   // --eval-file2: a second held-out text, evaluated at the same steps as --eval-file
    std::string eval_file;                    // --eval-file: a held-out text for the non-tensor-parallel loops (full-weight, --ep, --dp-*)
    int         warmup_steps = 0;
    int         gen_new      = 0;
    unsigned long long seed      = 0;
    bool        gen_only     = false;
    int         gen_cont     = 0;
    int         gen_prefix   = 0;
    std::string gen_prompts;
    std::string gen_out;
    bool        lr_cosine    = false;
    float       grad_clip    = 1.0f;
    int         master_weights = 0;   // 0 none, 1 fp32
    unsigned    sr_seed      = 0;
    ggml_type   adapter_dtype = GGML_TYPE_F32;
    int         q8_block     = 0;
    int         resqadam_rank = 0;
    bool        cautious     = false;
    dp_args     dp;
    bool        train_low_precision = false;   // --train-low-precision: train the BF16 / F16 base weights in place
    bool        no_export = false;             // --no-export
    bool        freeze_base = false;      // --freeze-base: train the LoRA adapter only (no trainable base weight even when it is F32)
    int         zero = 0;                 // ZeRO stage over the --dp-* group (0 = off)
    int         zero_prefetch = 0;        // --zero-prefetch N: stage 3 gathers staged ahead of the compute
    long long   zero_prefetch_mib = 0;    // --zero-prefetch-mib M: byte cap of the staged gathers (0 = none)
    int         zero_nccl = 0;            // --zero-comm nccl (1) / nccl-or-tcp (2): ZeRO collectives over NCCL on this rank's GPU
    std::string zero_state_save, zero_state_load;
    bool        zero_state_sharded = false;
    int         ep = 1;
    bool        ep_interleaved = false;
    int         ep_mode = 0;
    long long   ep_cap_rows = 0;
};

static std::vector<std::string> split_csv(const std::string & s) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i <= s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        if (j > i) out.push_back(s.substr(i, j - i));
        i = j + 1;
    }
    return out;
}

// per-step loss log + progress bar: the callback fires once per ubatch of the training epoch
struct step_log {
    FILE *   f = nullptr;
    int64_t  step = 0;
    int      ubatches_per_step = 1;
    int64_t  n_ubatch = 0;
    ggml_opt_result_t result = nullptr;
};
static step_log g_log;

static train_progress * g_progress = nullptr;   // --progress-dir: this rank's report for a supervisor
static ft_ckpt * g_ckpt = nullptr;        // the checkpoint settings of this run (single process / data parallel), null = checkpointing off
static int64_t   g_total_steps = 0;
static bool      g_ckpt_failed = false;
static lr_opt * g_lr = nullptr;           // the schedule whose .step this loop advances
static int64_t  g_lr_ubatch = 0;          // training ubatches done
static int      g_lr_ub_per_step = 1;     // ubatches per optimizer step (one window)

static bool ft_freeze_base(const struct ggml_tensor *, void *) { return false; }   // --zero 3: no base weight is trainable (the adapter is)

// the corpus tokenizer (see the comment at its call): one call per few-KB chunk, BOS on the first chunk only
static std::vector<llama_token> tokenize_corpus(llama_context * ctx, const std::string & text) {
    std::vector<llama_token> tokens;
    {
        const size_t total = text.size();
        if (total <= 64 * 1024) {
            tokens = common_tokenize(ctx, text, true);
        } else {
            tokens.reserve(total / 4);
            const auto t_tok_start = ggml_time_us();
            size_t pos = 0;
            bool   first = true;
            size_t reported = 0;
            while (pos < total) {
                // Walk forward to the next newline so chunks end on a boundary.
                size_t end = text.find('\n', pos);
                if (end == std::string::npos) {
                    end = total;
                } else {
                    end += 1;  // include the newline
                }
                // Coalesce small consecutive lines up to ~16 KB per chunk for fewer calls.
                while (end < total && (end - pos) < 16 * 1024) {
                    size_t next = text.find('\n', end);
                    if (next == std::string::npos) {
                        next = total;
                    } else {
                        next += 1;
                    }
                    if ((next - pos) > 32 * 1024) {
                        break;
                    }
                    end = next;
                }
                std::string chunk = text.substr(pos, end - pos);
                std::vector<llama_token> chunk_tokens = common_tokenize(ctx, chunk, /*add_special=*/first);
                tokens.insert(tokens.end(), chunk_tokens.begin(), chunk_tokens.end());
                pos = end;
                first = false;
                if (pos - reported > 4 * 1024 * 1024) {
                    LOG_INF("tokenize: tokenized %zu / %zu MB → %zu tokens\n",
                            pos / (1024 * 1024), total / (1024 * 1024), tokens.size());
                    reported = pos;
                }
            }
            const auto t_tok_end = ggml_time_us();
            LOG_INF("tokenize: tokenized %zu MB into %zu tokens in %.1fs\n",
                    total / (1024 * 1024), tokens.size(),
                    (t_tok_end - t_tok_start) / 1e6);
        }
    }
    return tokens;
}

static void train_callback(bool train, ggml_opt_context_t opt_ctx, ggml_opt_dataset_t dataset, ggml_opt_result_t result,
                           int64_t ibatch, int64_t ibatch_max, int64_t t_start_us) {
    if (train && g_lr) {   // fires after each evaluated ubatch: the next one belongs to optimizer step ubatches / ubatches_per_step
        g_lr->step = (int) (++g_lr_ubatch / g_lr_ub_per_step);
        if (g_progress) g_progress->set_step(g_lr->step);
        if (g_ckpt && g_ckpt->enabled() && g_ckpt->save_every > 0 && g_lr_ubatch % g_lr_ub_per_step == 0) {   // an optimizer step just finished: a consistent point to save
            const int64_t s = g_lr_ubatch / g_lr_ub_per_step;
            if (s % g_ckpt->save_every == 0 && s < g_total_steps) {
                std::string err;
                if (!ft_ckpt_save(*g_ckpt, s, (int) (s / std::max<int64_t>(1, g_ckpt->windows_per_epoch)), nullptr, &err)) {
                    fprintf(stderr, "\nckpt: %s\n", err.c_str());
                    g_ckpt_failed = true;   // training goes on (a full disk should not kill a long run), the exit code says it
                }
            }
        }
    }
    if (train && g_log.f) {
        g_log.n_ubatch++;
        if (g_log.n_ubatch % g_log.ubatches_per_step == 0) {
            fprintf(g_log.f, "step %lld loss %.9g\n", (long long) ++g_log.step, (double) ggml_opt_result_loss_last(result));
            fflush(g_log.f);
        }
    }
    ggml_opt_epoch_callback_progress_bar(train, opt_ctx, dataset, result, ibatch, ibatch_max, t_start_us);
}

// ---- tensor-parallel training (rank 0 of a --tp group; the workers are llama-tp-worker processes sitting in their command loops) ----
static std::atomic<bool> g_cancel{false};
static void on_sigint(int) { g_cancel.store(true); }

static int run_tp_training(common_params & params, ft_args & ft, llama_context * ctx, llama_model * model, const std::vector<llama_token> & tokens, ckpt_backup * backup) {
    (void) model;
    if (ft.lora_rank <= 0) {
        LOG_ERR("%s: tensor-parallel training trains a LoRA adapter: pass --lora-rank R (and --lora-out FILE)\n", __func__);
        return 1;
    }
    if (ft.lora_out.empty()) {
        LOG_ERR("%s: tensor-parallel training needs --lora-out FILE (the exported adapter; the checkpoints go to FILE.ckpt)\n", __func__);
        return 1;
    }
    if (ft.resume && ft.lora_init.empty() && ft.resume_spec.empty()) {
        LOG_ERR("%s: --resume needs --lora-init FILE (the adapter checkpoint to continue from) or --resume PATH|latest with --ckpt-dir (a full checkpoint)\n", __func__);
        return 1;
    }
    if (ft.dp.world > 1) {
        LOG_ERR("%s: --dp-world and --tp cannot be combined\n", __func__);
        return 1;
    }
    tp_train_job job;
    job.n_ctx_train   = (int32_t) llama_n_ctx(ctx);
    job.lora_rank     = ft.lora_rank;
    job.lora_alpha    = ft.lora_alpha;
    job.targets       = split_csv(ft.lora_targets);
    job.epochs        = (int32_t) params.lr.epochs;
    job.optimizer     = (int32_t) params.optimizer;
    job.cautious      = params.cautious;
    job.lr0           = params.lr.lr0;
    job.lr_min        = params.lr.lr_min;
    job.decay_epochs  = params.lr.decay_epochs;
    job.wd            = params.lr.wd;
    job.max_grad_norm = ft.grad_clip;
    job.master_weights = ft.master_weights;
    job.sr_seed       = ft.sr_seed;
    job.adapter_dtype = (int32_t) ft.adapter_dtype;
    job.q8_block      = ft.q8_block;
    job.resqadam_rank = ft.resqadam_rank;
    job.cautious      = ft.cautious;
    job.warmup_steps  = ft.warmup_steps;
    job.cosine        = ft.lr_cosine;
    job.val_split     = params.val_split;
    job.ckpt_every    = ft.ckpt_every;
    job.eval_windows  = ft.eval_windows;
    job.eval_every    = ft.eval_every;
    job.timeout_ms    = ft.tp_timeout_s * 1000;
    job.restore_timeout_ms = params.tp_collective_timeout_ms;
    job.init_path     = ft.lora_init;
    job.resume        = ft.resume && ft.resume_spec.empty();
    job.state_dir     = ft.ckpt_dir;
    job.state_keep_last = ft.keep_last;
    job.state_resume  = ft.resume_spec;
    job.generation    = ft.dp.generation;
    if (job.ckpt_every == 0) job.ckpt_every = ft.save_every;   // --save-every is the name of the generic checkpoint interval; --ckpt-every is the older spelling
    {
        struct stat st;
        job.identity_tag = "model_bytes=" + (stat(params.model.path.c_str(), &st) == 0 ? std::to_string((long long) st.st_size) : std::string("?"));
    }
    job.out_path      = ft.lora_out;
    job.tokens.assign(tokens.begin(), tokens.end());
    job.gen_new       = ft.gen_new;
    job.window_seed   = ft.seed;
    job.gen_only      = ft.gen_only;
    job.gen_cont      = ft.gen_cont;
    job.gen_prefix    = ft.gen_prefix;
    if (ft.gen_new > 0 && !ft.gen_prompts.empty()) {   // one prompt per line
        std::ifstream in(ft.gen_prompts);
        if (!in) { LOG_ERR("%s: cannot read %s\n", __func__, ft.gen_prompts.c_str()); return 1; }
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            const std::vector<llama_token> t = common_tokenize(ctx, line, /*add_special=*/true);
            job.gen_prompts.emplace_back(t.begin(), t.end());
        }
    }

    FILE * logf = nullptr;
    if (!ft.loss_log.empty()) {
        logf = fopen(ft.loss_log.c_str(), "w");
        if (!logf) {
            LOG_ERR("%s: cannot write %s\n", __func__, ft.loss_log.c_str());
            return 1;
        }
    }
    const int64_t t_train0 = ggml_time_us();
    tp_train_hooks hooks;
    hooks.on_step = [&](const tp_train_progress & p) {
        if (logf) {
            fprintf(logf, "step %lld loss %.9g gnorm %.6g t=%.1fs\n", (long long) p.step, p.loss, p.grad_norm, (double) (ggml_time_us() - t_train0) / 1e6);   // t = seconds since the run started
            fflush(logf);
        }
        fprintf(stderr, "\rtp-train: step %lld / %lld  epoch %d  loss %.5f  lr %.3g   ", (long long) p.step, (long long) p.total_steps, p.epoch, p.loss, p.lr);
        fflush(stderr);
    };
    hooks.on_eval = [&](int64_t step, double loss, int n) {
        if (logf) {
            fprintf(logf, "eval step %lld loss %.9g windows %d\n", (long long) step, loss, n);
            fflush(logf);
        }
        fprintf(stderr, "\ntp-train: held-out loss %.5f (%d windows) after %lld steps\n", loss, n, (long long) step);
    };
    hooks.on_checkpoint = [&](const std::string & path) { fprintf(stderr, "\ntp-train: checkpoint %s\n", path.c_str()); };
    if (backup) {
        hooks.on_state_saved = [&](const std::string & d) { fprintf(stderr, "\ntp-train: full checkpoint %s\n", d.c_str()); backup->enqueue(d); };
        hooks.is_pinned      = [&](const std::string & n) { return backup->pinned(n); };
    }
    hooks.should_cancel = [&]() { return g_cancel.load(); };
    signal(SIGINT, on_sigint);
    signal(SIGTERM, on_sigint);

    LOG_INF("%s: tensor-parallel training on %d ranks: window %d tokens, rank %d, %d epochs, %zu corpus tokens%s\n", __func__, params.tp_n_ranks, job.n_ctx_train, job.lora_rank,
            job.epochs, tokens.size(), ft.resume ? " (resuming)" : "");
    tp_train_result res;
    const int32_t rc = tp_hub_train(ctx, job, &hooks, &res);
    fprintf(stderr, "\n");
    int backup_rc = 0;
    if (backup) {
        LOG_INF("%s: waiting for the checkpoint backup to finish\n", __func__);
        backup->flush(24 * 3600);
        if (backup->failed()) { fprintf(stderr, "llama-finetune: the checkpoint backup FAILED: %s\n", backup->last_error().c_str()); backup_rc = 3; }
    }
    if (ft.gen_new > 0 && !ft.gen_out.empty() && (rc == TP_TRAIN_OK || rc == TP_TRAIN_CANCELLED)) {
        FILE * go = fopen(ft.gen_out.c_str(), "w");
        if (!go) { LOG_ERR("%s: cannot write %s\n", __func__, ft.gen_out.c_str()); }
        else {
            const tp_gen_result & g = res.gen;
            auto text = [&](const std::vector<int32_t> & v) { return common_detokenize(ctx, std::vector<llama_token>(v.begin(), v.end()), false); };
            fprintf(go, "# held-out windows: base vs adapter (mean-over-positions cross-entropy, top-1 next-token accuracy)\n");
            double sb = 0, sa = 0;
            for (size_t k = 0; k < g.win_loss[0].size() && k < g.win_loss[1].size(); ++k) {
                fprintf(go, "window %zu  base loss %.4f acc %.3f   adapter loss %.4f acc %.3f\n", k, g.win_loss[0][k], g.win_acc[0][k], g.win_loss[1][k], g.win_acc[1][k]);
                sb += g.win_loss[0][k]; sa += g.win_loss[1][k];
            }
            if (!g.win_loss[0].empty()) fprintf(go, "mean   base %.4f   adapter %.4f\n", sb / (double) g.win_loss[0].size(), sa / (double) g.win_loss[1].size());
            for (size_t i = 0; i < g.items.size(); ++i) {
                const tp_gen_item & it = g.items[i];
                fprintf(go, "\n=== prompt %zu (%zu tokens) ===\n%s\n", i, it.prompt.size(), text(it.prompt).c_str());
                if (!it.reference.empty()) fprintf(go, "--- reference ---\n%s\n", text(it.reference).c_str());
                fprintf(go, "--- base ---\n%s\n--- adapter ---\n%s\n", text(it.out[0]).c_str(), text(it.out[1]).c_str());
                size_t same = 0; while (same < it.out[0].size() && same < it.out[1].size() && it.out[0][same] == it.out[1][same]) ++same;
                fprintf(go, "base/adapter identical for the first %zu of %zu tokens", same, it.out[0].size());
                if (!it.reference.empty()) {
                    size_t mb = 0, ma = 0;
                    for (size_t t = 0; t < it.reference.size(); ++t) { mb += t < it.out[0].size() && it.out[0][t] == it.reference[t]; ma += t < it.out[1].size() && it.out[1][t] == it.reference[t]; }
                    fprintf(go, "; tokens equal to the reference: base %zu, adapter %zu of %zu", mb, ma, it.reference.size());
                }
                fprintf(go, "\n");
            }
            fclose(go);
        }
    }
    if (logf && (rc == TP_TRAIN_OK || rc == TP_TRAIN_CANCELLED)) {
        fprintf(logf, "adapter crc %08x\n", res.adapter_crc);
    }
    if (logf) {
        fclose(logf);
    }
    if (rc == TP_TRAIN_OK) {
        LOG_INF("%s: done: %lld steps, last loss %.5f, adapter %s (crc %08x)\n", __func__, (long long) res.steps_done, res.last_loss, res.out_path.c_str(), res.adapter_crc);
        return backup_rc;
    }
    if (rc == TP_TRAIN_CANCELLED) {
        LOG_WRN("%s: cancelled at step %lld of %lld; the adapter so far is in %s and the checkpoint in %s (continue with --lora-init %s --resume)\n", __func__,
                (long long) res.steps_done, (long long) res.total_steps, res.out_path.c_str(), res.ckpt_path.c_str(), res.ckpt_path.c_str());
        return 2;
    }
    LOG_ERR("%s: tensor-parallel training did not finish (status %d): %s\n", __func__, rc, res.error.c_str());
    return 1;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;
    params.escape = false;

    common_init();

    ft_args ft;
    std::vector<char *> filtered_argv;
    filtered_argv.push_back(argv[0]);
    for (int i = 1; i < argc; i++) {
        const char * a = argv[i];
        auto is = [&](const char * name) { return strcmp(a, name) == 0 && i + 1 < argc; };
        if      (is("--lora-rank"))     { ft.lora_rank = atoi(argv[++i]); }
        else if (is("--lora-alpha"))    { ft.lora_alpha = (float) atof(argv[++i]); }
        else if (is("--lora-targets"))  { ft.lora_targets = argv[++i]; }
        else if (is("--lora-out"))      { ft.lora_out = argv[++i]; }
        else if (is("--loss-log"))      { ft.loss_log = argv[++i]; }
        else if (is("--lora-init"))     { ft.lora_init = argv[++i]; }
        else if (strcmp(a, "--resume") == 0) {
            ft.resume = true;
            if (i + 1 < argc && strncmp(argv[i + 1], "--", 2) != 0) ft.resume_spec = argv[++i];
        }
        else if (is("--ckpt-dir"))      { ft.ckpt_dir = argv[++i]; }
        else if (strcmp(a, "--ckpt-local") == 0) { ft.ckpt_local = true; }
        else if (is("--backup-s3"))     { ft.backup_s3 = argv[++i]; }
        else if (is("--backup-endpoint")) { ft.backup_endpoint = argv[++i]; }
        else if (is("--backup-region")) { ft.backup_region = argv[++i]; }
        else if (is("--backup-credentials")) { ft.backup_creds = argv[++i]; }
        else if (is("--backup-ca-file"))     { ft.backup_ca_file = argv[++i]; }
        else if (strcmp(a, "--backup-insecure") == 0) { ft.backup_insecure = true; }
        else if (is("--backup-addressing")) { ft.backup_addressing = argv[++i]; }
        else if (is("--backup-keep"))   { ft.backup_keep = atoi(argv[++i]); }
        else if (is("--backup-abort-stale-hours")) { ft.backup_stale_hours = atoll(argv[++i]); }
        else if (is("--backup-part-mb")) { ft.backup_part_mb = atoi(argv[++i]); }
        else if (is("--backup-retries")) { ft.backup_retries = atoi(argv[++i]); }
        else if (strcmp(a, "--backup-async") == 0) { ft.backup_async = true; }
        else if (is("--restore-s3"))    { ft.restore_s3 = argv[++i]; }
        else if (is("--save-every"))    { ft.save_every = atoi(argv[++i]); }
        else if (is("--keep-last"))     { ft.keep_last = atoi(argv[++i]); }
        else if (is("--ckpt-every"))    { ft.ckpt_every = atoi(argv[++i]); }
        else if (is("--tp-train-timeout-s")) { ft.tp_timeout_s = atoi(argv[++i]); }
        else if (is("--eval-windows"))  { ft.eval_windows = atoi(argv[++i]); }
        else if (is("--eval-every"))    { ft.eval_every = atoi(argv[++i]); }
        else if (is("--eval-file"))     { ft.eval_file = argv[++i]; }
        else if (is("--eval-file2"))    { ft.eval_file2 = argv[++i]; }
        else if (is("--max-steps"))     { ft.max_steps = atoi(argv[++i]); }
        else if (is("--warmup-steps"))  { ft.warmup_steps = atoi(argv[++i]); }
        else if (is("--window-seed"))          { ft.seed = strtoull(argv[++i], nullptr, 10); }
        else if (is("--gen-new"))       { ft.gen_new = atoi(argv[++i]); }
        else if (strcmp(a, "--gen-only") == 0) { ft.gen_only = true; }
        else if (is("--gen-cont"))      { ft.gen_cont = atoi(argv[++i]); }
        else if (is("--gen-prefix"))    { ft.gen_prefix = atoi(argv[++i]); }
        else if (is("--gen-prompts"))   { ft.gen_prompts = argv[++i]; }
        else if (is("--gen-out"))       { ft.gen_out = argv[++i]; }
        else if (strcmp(a, "--lr-cosine") == 0) { ft.lr_cosine = true; }
        else if (is("--grad-clip"))     { ft.grad_clip = (float) atof(argv[++i]); }
        else if (is("--sr-seed"))       { ft.sr_seed = (unsigned) strtoul(argv[++i], nullptr, 10); }
        else if (is("--q8-block"))      {
            ft.q8_block = atoi(argv[++i]);
            if (ft.q8_block < 32 || ft.q8_block > 1024 || (ft.q8_block & (ft.q8_block - 1))) { fprintf(stderr, "--q8-block: a power of two between 32 and 1024\n"); return 1; }
        }
        else if (is("--resqadam-rank")) {
            ft.resqadam_rank = atoi(argv[++i]);
            if (ft.resqadam_rank < 1 || ft.resqadam_rank > 1024) { fprintf(stderr, "--resqadam-rank: an integer between 1 and 1024\n"); return 1; }
        }
        else if (strcmp(a, "--cautious") == 0) { ft.cautious = true; }
        else if (is("--master-weights")) {
            const std::string v = argv[++i];
            if (v == "none") ft.master_weights = 0; else if (v == "fp32") ft.master_weights = 1;
            else { fprintf(stderr, "--master-weights: none or fp32\n"); return 1; }
        }
        else if (is("--adapter-dtype")) {
            const std::string v = argv[++i];
            if (v == "f32") ft.adapter_dtype = GGML_TYPE_F32; else if (v == "bf16") ft.adapter_dtype = GGML_TYPE_BF16; else if (v == "f16") ft.adapter_dtype = GGML_TYPE_F16;
            else { fprintf(stderr, "--adapter-dtype: f32, bf16 or f16\n"); return 1; }
        }
        else if (is("--generation"))    { ft.dp.generation = strtoull(argv[++i], nullptr, 10); }
        else if (is("--progress-dir"))  { ft.dp.progress_dir = argv[++i]; }
        else if (is("--dp-rank"))       { ft.dp.rank = atoi(argv[++i]); }
        else if (is("--dp-world"))      { ft.dp.world = atoi(argv[++i]); }
        else if (is("--dp-port"))       { ft.dp.port = atoi(argv[++i]); }
        else if (is("--dp-hub"))        { ft.dp.hub = argv[++i]; }
        else if (is("--dp-timeout-s"))  { ft.dp.timeout_s = atoi(argv[++i]); }
        else if (is("--freeze-base"))   { ft.freeze_base = true; }
        else if (is("--train-low-precision")) { ft.train_low_precision = true; }
        else if (is("--no-export"))    { ft.no_export = true; }
        else if (is("--zero"))          { ft.zero = atoi(argv[++i]); }
        else if (is("--zero-prefetch")) { ft.zero_prefetch = atoi(argv[++i]); }
        else if (is("--zero-prefetch-mib")) { ft.zero_prefetch_mib = atoll(argv[++i]); }
        else if (is("--zero-comm")) {
            const std::string v = argv[++i];
            if (v == "tcp") ft.zero_nccl = 0; else if (v == "nccl") ft.zero_nccl = 1; else if (v == "nccl-or-tcp") ft.zero_nccl = 2;
            else { fprintf(stderr, "--zero-comm: tcp, nccl or nccl-or-tcp\n"); return 1; }
        }
        else if (is("--zero-state-save")) { ft.zero_state_save = argv[++i]; }
        else if (is("--zero-state-load")) { ft.zero_state_load = argv[++i]; }
        else if (is("--zero-state-format")) {
            const std::string v = argv[++i];
            if (v == "full") ft.zero_state_sharded = false; else if (v == "sharded") ft.zero_state_sharded = true;
            else { fprintf(stderr, "--zero-state-format: full or sharded\n"); return 1; }
        }
        else if (is("--ep"))            { ft.ep = atoi(argv[++i]); }
        else if (is("--ep-capacity-rows")) { ft.ep_cap_rows = atoll(argv[++i]); }
        else if (is("--ep-layout")) {
            const std::string v = argv[++i];
            if (v == "contiguous") ft.ep_interleaved = false; else if (v == "interleaved") ft.ep_interleaved = true;
            else { fprintf(stderr, "--ep-layout: contiguous or interleaved\n"); return 1; }
        }
        else if (is("--ep-mode")) {
            const std::string v = argv[++i];
            if (v == "a2a") ft.ep_mode = 0; else if (v == "gather") ft.ep_mode = 1;
            else { fprintf(stderr, "--ep-mode: a2a or gather\n"); return 1; }
        }
        else if (is("--dp-param-sync")) {
            const std::string v = argv[++i];
            if      (v == "none")      ft.dp.sync = 0;
            else if (v == "verify")    ft.dp.sync = 1;
            else if (v == "broadcast") ft.dp.sync = 2;
            else { fprintf(stderr, "--dp-param-sync: none, verify or broadcast\n"); return 1; }
        }
        else { filtered_argv.push_back(argv[i]); }
    }
    if (ft.dp.world < 1 || ft.dp.rank < 0 || ft.dp.rank >= ft.dp.world) {
        fprintf(stderr, "--dp-rank %d / --dp-world %d: rank must be in [0, world)\n", ft.dp.rank, ft.dp.world);
        return 1;
    }
    if (ft.dp.world > 1 && ft.dp.rank == 0 && ft.dp.port <= 0) {
        fprintf(stderr, "--dp-world %d: rank 0 needs --dp-port\n", ft.dp.world);
        return 1;
    }
    if (ft.dp.world > 1 && ft.dp.rank > 0 && ft.dp.hub.empty()) {
        fprintf(stderr, "--dp-world %d: rank %d needs --dp-hub HOST:PORT\n", ft.dp.world, ft.dp.rank);
        return 1;
    }

    if (!common_params_parse((int) filtered_argv.size(), filtered_argv.data(), params, LLAMA_EXAMPLE_FINETUNE)) {
        return 1;
    }
    if (ft.ep < 1) {
        fprintf(stderr, "--ep must be at least 1\n");
        return 1;
    }
    if (ft.max_steps < 0 || (ft.max_steps > 0 && (params.lr.epochs != 1 || params.val_split > 0.0f))) { fprintf(stderr, "--max-steps needs -epochs 1 and -val-split 0\n"); return 1; }
    if (!ft.eval_file2.empty() && ft.eval_file.empty()) { fprintf(stderr, "--eval-file2 needs --eval-file\n"); return 1; }
    if (!ft.eval_file.empty()) {
        if (params.tp_enabled())  { fprintf(stderr, "--eval-file is for the loops without --tp (the tensor-parallel trainer evaluates the --val-split windows: --eval-windows)\n"); return 1; }
        if (ft.eval_windows < 1)  { fprintf(stderr, "--eval-file needs --eval-windows N (at least 1)\n"); return 1; }
        if (ft.eval_every < 0)    { fprintf(stderr, "--eval-every must not be negative\n"); return 1; }
        if (ft.zero > 0)          { fprintf(stderr, "--eval-file is not available with --zero (the sharded parameters are not resident for a forward pass outside the step)\n"); return 1; }
    } else if (ft.eval_every > 0 && !params.tp_enabled()) {
        fprintf(stderr, "--eval-every without --tp needs --eval-file\n"); return 1;
    }
    if (ft.zero < 0 || ft.zero > 3) { fprintf(stderr, "--zero must be 0, 1, 2 or 3\n"); return 1; }
    if (ft.zero_prefetch < 0 || ft.zero_prefetch_mib < 0) { fprintf(stderr, "--zero-prefetch and --zero-prefetch-mib must not be negative\n"); return 1; }
    if (ft.zero_nccl && ft.zero <= 0) { fprintf(stderr, "--zero-comm needs --zero 1, 2 or 3\n"); return 1; }
    if (ft.zero_prefetch > 0 && ft.zero != 3) { fprintf(stderr, "--zero-prefetch needs --zero 3\n"); return 1; }
    const bool zero3_base = ft.zero == 3 && ft.lora_rank <= 0;   // base-weight ZeRO-3: a full fine-tune whose trainable weights are sharded (llama and granite; the context refuses others)
    if (ft.zero > 0) {
        if (ft.dp.world < 2)       { fprintf(stderr, "--zero %d needs a data-parallel group: --dp-rank/--dp-world N>=2/--dp-port/--dp-hub\n", ft.zero); return 1; }
        if (params.tp_enabled())   { fprintf(stderr, "--zero and --tp cannot be combined (tensor-parallel ranks hold different shards, not replicas)\n"); return 1; }
        if (ft.ep > 1)             { fprintf(stderr, "--zero and --ep cannot be combined (the expert shards differ by design)\n"); return 1; }
        if (params.optimizer == GGML_OPT_OPTIMIZER_TYPE_RESQADAM || params.optimizer == GGML_OPT_OPTIMIZER_TYPE_MEQMUON || params.optimizer == GGML_OPT_OPTIMIZER_TYPE_NORMUON) {
            fprintf(stderr, "--zero %d is not supported with --optimizer %s (subspace/matrix optimizers cannot be element-sharded); use adamw, adamw8bit, adamw4bit, lion, adafactor, sgdm or sgd\n",
                    ft.zero, ggml_opt_optimizer_name(params.optimizer));
            return 1;
        }
    } else if (!ft.zero_state_save.empty() || !ft.zero_state_load.empty()) {
        fprintf(stderr, "--zero-state-save / --zero-state-load need --zero 1, 2 or 3\n"); return 1;
    }
    if (ft.ep > 1) {
        // the group of --dp-* IS the expert-parallel group; every other combination is refused with its reason (the library would otherwise load a shard it cannot use)
        if (params.tp_enabled()) { fprintf(stderr, "--ep and --tp cannot be combined (expert parallelism needs whole experts per rank; see docs/expert-parallel-training.md)\n"); return 1; }
        if (ft.dp.world != ft.ep) { fprintf(stderr, "--ep %d needs --dp-world %d: the --dp-* group is the expert-parallel group (a DP x EP grid is not available from the command line, only through the library)\n", ft.ep, ft.ep); return 1; }
        // without --lora-rank this is a FULL-WEIGHT run (the routed experts train in place, expert-local): only qwen4exp supports it, checked once the model is loaded (below)
        if (ft.dp.sync == 2) { fprintf(stderr, "--dp-param-sync broadcast is not available with --ep (the expert shards differ by design)\n"); return 1; }
        params.ep_n_ranks     = ft.ep;
        params.ep_rank        = ft.dp.rank;
        params.ep_interleaved = ft.ep_interleaved;
        params.fit_params     = false;
    }

    if (zero3_base && params.n_gpu_layers != 0 && ft.dp.world >= 2) {
        // base-weight ZeRO-3 on a device: the trainable weights stay a read-only lazy mapping and each rank uploads only its own slice of them
        params.zero3_shard_load = true;
        params.load_mode        = LLAMA_LOAD_MODE_MMAP;
        LOG_INF("%s: base-weight ZeRO-3 on a device: shard-at-load (the trainable weights are not uploaded whole)\n", __func__);
    }
    if (params.load_mode != LLAMA_LOAD_MODE_NONE && !params.zero3_shard_load) {
        LOG_INF("%s: forcing load_mode = none to enable writable pointers to the weights\n", __func__);
        params.load_mode = LLAMA_LOAD_MODE_NONE;
    }
    // Training requires an F32 KV cache regardless of flash attention.
    //
    // Without FA, the standard attention backward uses OUT_PROD for dK/dV, which
    // is F32-only on CUDA. With FA, FLASH_ATTN_BACK itself does handle F16 K/V --
    // but that is no longer the whole story: training now enables
    // cparams.kv_grad_passthrough, so K/V gradients flow back through the KV-cache
    // SET_ROWS node. ggml_set_rows returns a view carrying the CACHE type, and
    // ggml_acc_or_set builds ggml_scale(src, 0) on it, landing in ggml_acc_impl's
    // GGML_ASSERT(a->type == GGML_TYPE_F32). So an F16 cache aborts at graph build.
    //
    // This previously only applied on the FA-disabled branch, which made
    // `finetune --flash-attn` abort with the default F16 cache. The server path
    // (tools/server/server-training.cpp) already forces F32 unconditionally.
    if (params.cache_type_k != GGML_TYPE_F32) {
        LOG_INF("%s: force changing k cache type to f32 (training requires F32 K/V)\n", __func__);
        params.cache_type_k = GGML_TYPE_F32;
    }
    if (params.cache_type_v != GGML_TYPE_F32) {
        LOG_INF("%s: force changing v cache type to f32 (training requires F32 K/V)\n", __func__);
        params.cache_type_v = GGML_TYPE_F32;
    }

    llama_backend_init();
    llama_numa_init(params.numa);
    // load the model and apply lora adapter, if any
    auto llama_init = common_init_from_params(params);

    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();

    if (model == NULL) {
        LOG_ERR("%s: unable to load model\n", __func__);
        return 1;
    }
    char arch_name[64] = {0};
    llama_model_meta_val_str(model, "general.architecture", arch_name, sizeof arch_name);
    if (ft.ep > 1 && ft.lora_rank <= 0 && strcmp(arch_name, "qwen4exp") != 0) {
        fprintf(stderr, "--ep without --lora-rank (a full-weight run) is available for qwen4exp only; this model trains a LoRA adapter under --ep: give --lora-rank\n");
        return 1;
    }

    // print system information
    {
        LOG_INF("\n");
        LOG_INF("%s\n", common_params_get_system_info(params).c_str());
    }

    // Chunk-tokenize the input.  SentencePiece's whole-string tokenize is super-linear
    // (the partition step in tokenizer_st_partition is roughly O(n²) on long blobs), so
    // a single common_tokenize call on a 40 MB corpus stalls for minutes.  Splitting on
    // newlines gives the tokenizer ≤few-KB chunks, which keeps per-call cost bounded.
    // Only the first chunk gets BOS; subsequent chunks are appended verbatim so the
    // overall token sequence is identical to the single-call result modulo the per-line
    // newline tokens being inserted by us instead of the partitioner.
    std::vector<llama_token> tokens = tokenize_corpus(ctx, params.prompt);
    if (ft.save_every < 0 || ft.keep_last < 0) { LOG_ERR("%s: --save-every and --keep-last must not be negative\n", __func__); return 1; }
    std::unique_ptr<ckpt_backup> backup;
    if (!ft.backup_s3.empty() || !ft.restore_s3.empty()) {
        if (ft.backup_endpoint.empty()) { LOG_ERR("%s: --backup-s3 / --restore-s3 need --backup-endpoint (e.g. https://s3.example.com)\n", __func__); return 1; }
        if (ft.ckpt_dir.empty()) { LOG_ERR("%s: --backup-s3 / --restore-s3 need --ckpt-dir (the local checkpoint directory)\n", __func__); return 1; }
        if (ft.backup_addressing != "path" && ft.backup_addressing != "virtual") { LOG_ERR("%s: --backup-addressing: path or virtual\n", __func__); return 1; }
        if (ft.backup_part_mb < 5 || ft.backup_retries < 1 || ft.backup_keep < 0) { LOG_ERR("%s: --backup-part-mb must be at least 5, --backup-retries at least 1\n", __func__); return 1; }
        s3b_config sc;
        sc.endpoint = ft.backup_endpoint; sc.region = ft.backup_region; sc.path_style = ft.backup_addressing == "path";
        sc.part_size = (size_t) ft.backup_part_mb << 20; sc.max_attempts = ft.backup_retries;
        sc.ca_file = ft.backup_ca_file; sc.insecure = ft.backup_insecure;
        std::string cerr_;
        if (!s3_load_credentials(ft.backup_creds, &sc.cred, &cerr_)) { LOG_ERR("%s: %s\n", __func__, cerr_.c_str()); return 1; }
        s3_url url;
        if (!s3_parse_url(!ft.restore_s3.empty() ? ft.restore_s3 : ft.backup_s3, &url, &cerr_)) { LOG_ERR("%s: %s\n", __func__, cerr_.c_str()); return 1; }
        sc.bucket = url.bucket;
        if (!ft.restore_s3.empty()) {
            std::string dir;
            if (!s3_restore_checkpoint(sc, url, ft.ckpt_dir, &dir, &cerr_)) { LOG_ERR("%s: --restore-s3: %s\n", __func__, cerr_.c_str()); return 1; }
            LOG_INF("%s: restored %s from the object store\n", __func__, dir.c_str());
            ft.resume = true; ft.resume_spec = dir;
        }
        if (!ft.backup_s3.empty()) {
            s3_url bu;
            if (!s3_parse_url(ft.backup_s3, &bu, &cerr_)) { LOG_ERR("%s: %s\n", __func__, cerr_.c_str()); return 1; }
            sc.bucket = bu.bucket;
            ckpt_backup_options bo; bo.cfg = sc; bo.prefix = bu.prefix; bo.keep_remote = ft.backup_keep; bo.async = ft.backup_async; bo.stale_upload_age_s = ft.backup_stale_hours * 3600;
            backup.reset(new ckpt_backup(bo));
        }
    }
    if (params.tp_enabled()) {
        const int rc = run_tp_training(params, ft, ctx, model, tokens, backup.get());
        llama_init.reset();   // SHUTDOWN to the workers while rank 0's context and model still exist
        llama_backend_free();
        return rc;
    }
    if (ft.save_every < 0 || ft.keep_last < 0) { LOG_ERR("%s: --save-every and --keep-last must not be negative\n", __func__); return 1; }
    if (ft.save_every > 0 && ft.ckpt_dir.empty()) { LOG_ERR("%s: --save-every needs --ckpt-dir\n", __func__); return 1; }
    if (ft.resume && ft.resume_spec.empty()) {
        if (ft.ckpt_dir.empty()) { LOG_ERR("%s: --resume needs a checkpoint (--resume PATH or --resume latest with --ckpt-dir); a bare --resume with --lora-init is for tensor-parallel runs (--tp N)\n", __func__); return 1; }
        ft.resume_spec = "latest";
    }
    if (ft.ep > 1 && (!ft.ckpt_dir.empty() || ft.resume) && ft.lora_rank > 0) { LOG_ERR("%s: checkpointing --ep is available for full-weight runs only (a LoRA run under --ep holds replicated adapters: use --ckpt-dir without --ep, or run full-weight)\n", __func__); return 1; }
    if (ft.ep > 1 && ft.resume && ft.ckpt_dir.empty()) { LOG_ERR("%s: --resume with --ep needs --ckpt-dir (every rank restores its own expert shard from the shared directory)\n", __func__); return 1; }
    if (ft.lora_rank > 0 && ft.lora_out.empty()) { LOG_ERR("%s: --lora-rank trains a NEW adapter and needs --lora-out FILE; without it the run would finish with exit 0 and no weights\n", __func__); return 1; }
    ggml_opt_dataset_t       dataset = ft.dp.world > 1
        ? common_opt_dataset_init_sharded(ctx, tokens, llama_n_ctx(ctx) / 2, ft.dp.rank, ft.dp.world)
        : common_opt_dataset_init(ctx, tokens, llama_n_ctx(ctx) / 2);

    // a NEW adapter: every A / B pair sits on the device of its base tensor (a model split over several GPUs trains each layer's adapter where the layer is)
    llama_adapter_lora * new_lora = nullptr;
    if (ft.lora_rank > 0) {
        const std::vector<std::string> targets = split_csv(ft.lora_targets);
        std::vector<const char *> tptr;
        for (const auto & t : targets) tptr.push_back(t.c_str());
        llama_adapter_lora_set_train_dtype(ft.adapter_dtype);
        new_lora = llama_adapter_lora_create_on_devices(model, ft.lora_rank, ft.lora_alpha, tptr.empty() ? nullptr : tptr.data(), (int) tptr.size());
        if (!new_lora) {
            LOG_ERR("%s: cannot create the LoRA adapter (rank %d, targets '%s')\n", __func__, ft.lora_rank, ft.lora_targets.c_str());
            return 1;
        }
        if (!ft.lora_init.empty()) {
            char why[512];
            if (!llama_adapter_lora_load_values(new_lora, ft.lora_init.c_str(), why, sizeof why)) {
                LOG_ERR("%s: --lora-init: %s\n", __func__, why);
                return 1;
            }
        }
        {
            llama_adapter_lora * adapters[1] = { new_lora };
            float scales[1] = { 1.0f };
            llama_set_adapters_lora(ctx, adapters, 1, scales);
        }
    }

    {
        // a model the training graph cannot honour (arch deepseek4 outside its LoRA-only configuration) is refused here with the reason, before anything is built
        char why[512];
        if (!llama_opt_supported(ctx, 0, new_lora != nullptr || !llama_init->lora().empty(), why, sizeof why)) {
            LOG_ERR("%s: training is not supported for this model: %s\n", __func__, why);
            return 1;
        }
    }

    struct lr_opt & lr = params.lr;
    lr.warmup_steps = ft.warmup_steps;
    lr.use_cosine   = ft.lr_cosine;
    g_lr = &lr;
    {   // one optimizer step per training window = n_ctx_train / n_ubatch ubatches; total_steps counts them over every epoch (cosine needs it)
        const int n_ctx_t = llama_n_ctx(ctx);
        g_lr_ub_per_step  = std::max(1, n_ctx_t / std::max(1, std::min<int>(llama_n_ubatch(ctx), n_ctx_t)));
    }
    LOG_INF("-optimizer %s -lr0 %.2g -wd %.2g -lr-min %.2g -min-epochs %.2g -epochs %d -period %.2g -val %.2g\n",
            ggml_opt_optimizer_name(params.optimizer), (double) lr.lr0, (double) lr.wd, (double) lr.lr_min, (double) lr.decay_epochs,
            (unsigned) lr.epochs, (double) params.n_batch / params.n_ubatch, (double) params.val_split);

    struct llama_opt_params lopt_params{
        /*n_ctx_train     =*/0,
        /*param_filter    =*/((ft.zero == 3 || ft.freeze_base) && ft.lora_rank > 0) ? ft_freeze_base : llama_opt_param_filter_all,   // ZeRO-3 shards the adapter: the base weights stay frozen
        /*param_filter_ud =*/nullptr,
        /*get_opt_pars    =*/common_opt_lr_pars,
        /*get_opt_pars_ud =*/&params.lr,
        /*optimizer_type  =*/params.optimizer,
        /*gradient_checkpointing =*/params.gradient_checkpointing,
        /*max_grad_norm   =*/ft.grad_clip,
    };
    lopt_params.master_weights     = ft.master_weights ? GGML_OPT_MASTER_FP32 : GGML_OPT_MASTER_NONE;
    lopt_params.sr_seed            = ft.sr_seed;
    lopt_params.q8_block           = ft.q8_block;
    lopt_params.resqadam_rank      = ft.resqadam_rank;
    lopt_params.cautious           = ft.cautious || params.cautious;
    lopt_params.train_low_precision = ft.adapter_dtype != GGML_TYPE_F32 || ft.train_low_precision;
    try {
        llama_opt_init(ctx, model, lopt_params);
        {   // what this rank holds (W13 M3 memory check): trainable parameters by dtype, the weight bytes, the load cost; the gradient accumulator (4 B / parameter) and the optimizer state follow
            std::vector<ggml_tensor *> tr((size_t) llama_opt_trainables(ctx, nullptr, 0));
            llama_opt_trainables(ctx, tr.data(), (int) tr.size());
            double n_param = 0, n_bf16 = 0, b_w = 0;
            for (const ggml_tensor * t : tr) { n_param += (double) ggml_nelements(t); b_w += (double) ggml_nbytes(t); if (t->type != GGML_TYPE_F32) { n_bf16 += (double) ggml_nelements(t); } }
            uint64_t f_read = 0, res = 0, map = 0;
            llama_model_load_cost(model, &f_read, &res, &map);
            LOG_INF("%s: trainable on this rank: %zu tensors, %.0f parameters (%.0f of them BF16/F16), %.0f weight bytes; load: %llu bytes read from the file, %llu resident, %llu mapped\n", __func__, tr.size(),
                    n_param, n_bf16, b_w, (unsigned long long) f_read, (unsigned long long) res, (unsigned long long) map);
        }
    } catch (const std::exception & e) {
        LOG_ERR("%s: cannot start training: %s\n", __func__, e.what());
        return 1;
    }

    int64_t idata_split = ggml_opt_dataset_ndata(dataset) * (1.0f - params.val_split);
    if (ft.max_steps > 0) {
        if (ft.max_steps > idata_split) { LOG_ERR("%s: --max-steps %d: the corpus holds only %lld windows per rank\n", __func__, ft.max_steps, (long long) idata_split); return 1; }
        idata_split = ft.max_steps;
    }
    lr.total_steps = (int) std::min<int64_t>(INT32_MAX, idata_split * (int64_t) lr.epochs);
    if (lr.warmup_steps > 0 || lr.use_cosine) {
        LOG_INF("%s: lr schedule: warmup %d steps%s, %d steps in all, grad clip %.3g\n", __func__, lr.warmup_steps, lr.use_cosine ? ", cosine decay" : "", lr.total_steps, (double) ft.grad_clip);
    }

    // checkpoints: the identity of this run, and the resume (before the data-parallel parameter check: every rank loads the same checkpoint)
    ft_ckpt ckpt;
    ft_resume_point resume_at;
    {
        ckpt.dir = ft.ckpt_dir; ckpt.save_every = ft.save_every; ckpt.keep_last = ft.keep_last; ckpt.resume = ft.resume_spec;
        ckpt.opt = llama_opt_get_context(ctx);
        ckpt.windows_per_epoch = idata_split;
        ckpt.ubatches_per_step = g_lr_ub_per_step;
        ckpt.rank = ft.dp.rank;
        ckpt.zero_stage = ft.zero;
        ckpt.zero3_base = zero3_base;
        const int nt = llama_opt_trainables(ctx, nullptr, 0);
        ckpt.params.resize((size_t) nt);
        llama_opt_trainables(ctx, ckpt.params.data(), nt);
        std::vector<std::pair<std::string, std::string>> cfg = {
            { "lora_rank", std::to_string(ft.lora_rank) }, { "lora_alpha", std::to_string(ft.lora_alpha) }, { "lora_targets", ft.lora_targets },
            { "optimizer", ggml_opt_optimizer_name(params.optimizer) }, { "lr0", std::to_string(lr.lr0) }, { "lr_min", std::to_string(lr.lr_min) },
            { "decay_epochs", std::to_string(lr.decay_epochs) }, { "wd", std::to_string(lr.wd) }, { "epochs", std::to_string(lr.epochs) },
            { "warmup_steps", std::to_string(ft.warmup_steps) }, { "cosine", ft.lr_cosine ? "1" : "0" }, { "grad_clip", std::to_string(ft.grad_clip) },
            { "val_split", std::to_string(params.val_split) }, { "n_ctx", std::to_string(llama_n_ctx(ctx)) }, { "n_batch", std::to_string(params.n_batch) },
            { "n_ubatch", std::to_string(params.n_ubatch) }, { "grad_ckpt", params.gradient_checkpointing ? "1" : "0" },
            { "master_weights", ft.master_weights ? "fp32" : "none" }, { "adapter_dtype", ggml_type_name(ft.adapter_dtype) }, { "sr_seed", std::to_string(ft.sr_seed) }, { "q8_block", std::to_string(ft.q8_block) },
            { "corpus_tokens", std::to_string(tokens.size()) }, { "corpus_sha256", sal_sha256_hex(tokens.data(), tokens.size() * sizeof(llama_token)) },
        };
        if (ft.resqadam_rank != 0) { cfg.emplace_back("resqadam_rank", std::to_string(ft.resqadam_rank)); }
        if (ft.cautious)           { cfg.emplace_back("cautious", "1"); }
        if (ft.ep > 1 && ft.lora_rank <= 0) { char ne[32] = {0}; llama_model_meta_val_str(model, (std::string(arch_name) + ".expert_count").c_str(), ne, sizeof ne); ckpt.ep_experts = atoll(ne); }
        ckpt.ep_interleaved = ft.ep_interleaved;
        ckpt.local_files = ft.ckpt_local;
        ft_ckpt_make_identity(ckpt, params.model.path, cfg, ft.dp.world);
        if (backup && ft.dp.rank == 0) {
            ckpt.on_saved  = [&](const std::string & d) { backup->enqueue(d); };
            ckpt.is_pinned = [&](const std::string & n) { return backup->pinned(n); };
        }
        g_ckpt = &ckpt;
        g_total_steps = lr.total_steps;
        if (ft.resume && ft.zero == 0 && ft.ep <= 1) {   // a ZeRO run loads after the group and the sharded optimizer exist (below): every rank restores its own shard
            std::string err;
            if (!ft_ckpt_load(ckpt, &resume_at, &err)) { LOG_ERR("%s: %s\n", __func__, err.c_str()); return 1; }
            lr.step = (int) resume_at.step;
            g_lr_ubatch = resume_at.step * g_lr_ub_per_step;
            llama_opt_set_epoch_start(ctx, resume_at.window);
        }
    }

    // the stale-generation check comes before the group is joined: a rank of an older generation exits here
    if (ft.dp.generation != 0 && !ft.dp.progress_dir.empty()) {
        std::string why_g;
        if (!train_generation_admit(ft.dp.progress_dir, ft.dp.generation, &why_g)) { LOG_ERR("%s: %s\n", __func__, why_g.c_str()); return 1; }
    }

    // data parallelism: connect the ranks, check they start from identical parameters, then reduce the gradients of every step over the group
    llama_dp * dp = nullptr;
    std::unique_ptr<train_progress> progress;
    if (ft.dp.world > 1) {
        std::string hub = ft.dp.hub;
        llama_dp_params dpp = {};
        dpp.rank        = ft.dp.rank;
        dpp.world       = ft.dp.world;
        dpp.hub         = hub.c_str();
        dpp.listen_port = (uint16_t) ft.dp.port;
        dpp.timeout_ms  = ft.dp.timeout_s * 1000;
        dpp.param_sync  = ft.dp.sync;
        dpp.generation  = ft.dp.generation;
        LOG_INF("%s: data parallel rank %d of %d (%s)\n", __func__, ft.dp.rank, ft.dp.world, ft.dp.rank == 0 ? "hub" : hub.c_str());
        dp = llama_dp_init(&dpp);
        if (!dp) {
            LOG_ERR("%s: cannot connect the data-parallel group\n", __func__);
            return 1;
        }
        if (!ft.dp.progress_dir.empty()) {   // from here on a supervisor can see this rank, and can abort the group
            progress.reset(new train_progress(ft.dp.progress_dir, ft.dp.generation, ft.dp.rank, ft.dp.world, 500, [dp](const std::string & why_a) {
                fprintf(stderr, "llama-finetune: %s\n", why_a.c_str());
                llama_dp_abort(dp, why_a.c_str());
            }));
            dp->progress = progress.get();
            g_progress = progress.get();
            progress->set_step(resume_at.step);
        }
        char why[256];
        if (ft.ep > 1) {   // the expert-parallel group first: the parameter check below leaves the expert-local shards out (they differ by design)
            char why_ep[512];
            if (!llama_ep_attach(model, dp, ft.ep_mode, ft.ep_cap_rows, why_ep, sizeof why_ep)) {
                LOG_ERR("%s: expert parallelism: %s\n", __func__, why_ep);
                return 1;
            }
            llama_opt_set_ep(ctx, /*verify_params=*/ft.dp.sync != 0);   // checksums the REPLICATED parameters only; the expert shards differ by design and are not compared
            LOG_INF("%s: expert parallel rank %d of %d (%s layout, %s)\n", __func__, ft.dp.rank, ft.ep, ft.ep_interleaved ? "interleaved" : "contiguous", ft.ep_mode ? "gather" : "all-to-all");
            if (ft.ckpt_dir.size() || ft.resume) {   // full-weight EP checkpoints: every rank writes / reads its own file (collective)
                ckpt.dp = dp;
            }
        }
        if (zero3_base) {
            LOG_INF("%s: base-weight ZeRO-3: the parameters are not compared across ranks (no rank holds a full copy; every rank loads the same file)\n", __func__);
        } else if (!llama_dp_check_params(ctx, dp, why, sizeof why)) {
            if (ft.dp.sync == 2) {
                LOG_INF("%s: ranks start with different parameters (%s); --dp-param-sync broadcast aligns them after the first step\n", __func__, why);
            } else {
                LOG_ERR("%s: the ranks do not start from identical parameters: %s\n", __func__, why);
                return 1;
            }
        }
        if (ft.ep > 1) {
            if (ft.resume && ckpt.enabled()) {   // the group, the expert-local registration and the optimizer exist: every rank restores its own file
                std::string err;
                if (!ft_ckpt_load(ckpt, &resume_at, &err)) { LOG_ERR("%s: %s\n", __func__, err.c_str()); return 1; }
                lr.step = (int) resume_at.step;
                g_lr_ubatch = resume_at.step * g_lr_ub_per_step;
                llama_opt_set_epoch_start(ctx, resume_at.window);
                if (g_progress) g_progress->set_step(resume_at.step);
            }
        } else if (ft.zero > 0) {
            char why_z[512];
            if (ft.zero_nccl && !llama_dp_set_zero_nccl(dp, -1, ft.zero_nccl == 2, why_z, sizeof why_z)) {
                LOG_ERR("%s: --zero-comm: %s\n", __func__, why_z);
                return 1;
            }
            if (!llama_opt_set_zero(ctx, dp, ft.zero, 0, why_z, sizeof why_z)) {
                LOG_ERR("%s: %s\n", __func__, why_z);
                return 1;
            }
            LOG_INF("%s: ZeRO stage %d over %d ranks\n", __func__, ft.zero, ft.dp.world);
            if (ft.zero_prefetch > 0) {
                if (ft.zero != 3) { fprintf(stderr, "--zero-prefetch needs --zero 3\n"); return 1; }
                llama_opt_zero_set_prefetch(ctx, ft.zero_prefetch, (uint64_t) ft.zero_prefetch_mib << 20);
            }
            if (ft.resume && ckpt.enabled()) {   // the distributed checkpoint: every rank loads its own shard of the optimizer state (and the parameters from rank 0's file)
                ckpt.dp = dp;
                std::string err;
                if (!ft_ckpt_load(ckpt, &resume_at, &err)) { LOG_ERR("%s: %s\n", __func__, err.c_str()); return 1; }
                lr.step = (int) resume_at.step;
                g_lr_ubatch = resume_at.step * g_lr_ub_per_step;
                llama_opt_set_epoch_start(ctx, resume_at.window);
                if (g_progress) g_progress->set_step(resume_at.step);
            }
            ckpt.dp = dp;
            if (!ft.zero_state_load.empty() && !llama_opt_zero_load(ctx, dp, ft.zero_state_load.c_str(), why_z, sizeof why_z)) {
                LOG_ERR("%s: optimizer state: %s\n", __func__, why_z);
                return 1;
            }
        } else {
            llama_opt_set_dp(ctx, dp);
        }
    }

    if (!ft.loss_log.empty()) {
        g_log.f = fopen(ft.loss_log.c_str(), ft.resume ? "a" : "w");   // a resumed run continues its log
        if (!g_log.f) {
            LOG_ERR("%s: cannot write %s\n", __func__, ft.loss_log.c_str());
            return 1;
        }
        // one optimizer step per training window: the window is n_ctx_train tokens in n_ctx_train / n_ubatch ubatches
        const int n_ctx_train = llama_n_ctx(ctx);
        const int n_ub        = std::min<int>(llama_n_ubatch(ctx), n_ctx_train);
        g_log.ubatches_per_step = std::max(1, n_ctx_train / std::max(1, n_ub));
        g_log.step     = resume_at.step;
        g_log.n_ubatch = resume_at.step * g_log.ubatches_per_step;
    }

    ggml_opt_result_t result_train = ggml_opt_result_init();
    ggml_opt_result_t result_eval  = ggml_opt_result_init();

    // held-out evaluation on a separate text (--eval-file): non-overlapping windows, each rank takes every world-th one; forward only, the same graph as a training step
    ggml_opt_dataset_t eval_ds = nullptr, eval_ds2 = nullptr;
    int64_t eval_windows_total = 0;
    auto make_eval_ds = [&](const std::string & path, const char * opt, ggml_opt_dataset_t * out) -> bool {
        std::ifstream in(path, std::ios::binary);
        if (!in) { LOG_ERR("%s: cannot read %s\n", __func__, path.c_str()); return false; }
        const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        std::vector<llama_token> etok = tokenize_corpus(ctx, text);
        const int64_t n_ctx_e = llama_n_ctx(ctx);
        const int64_t world_e = std::max(1, ft.dp.world);
        eval_windows_total = ((std::max(1, ft.eval_windows) + world_e - 1) / world_e) * world_e;
        const int64_t need = eval_windows_total * n_ctx_e + n_ctx_e + 1;   // windows of stride n_ctx: the label of the last token is one past the window
        if ((int64_t) etok.size() < need) { LOG_ERR("%s: %s holds %zu tokens, %lld windows of %lld tokens need %lld\n", __func__, opt, etok.size(), (long long) eval_windows_total, (long long) n_ctx_e, (long long) need); return false; }
        etok.resize((size_t) need);
        *out = common_opt_dataset_init_sharded(ctx, etok, n_ctx_e, ft.dp.rank, ft.dp.world);
        LOG_INF("%s: held-out evaluation (%s): %lld windows of %lld tokens from %s (%lld per rank)\n", __func__, opt, (long long) eval_windows_total, (long long) n_ctx_e, path.c_str(), (long long) (eval_windows_total / world_e));
        return true;
    };
    if (!ft.eval_file.empty() && !make_eval_ds(ft.eval_file, "--eval-file", &eval_ds)) { return 1; }
    if (!ft.eval_file2.empty() && !make_eval_ds(ft.eval_file2, "--eval-file2", &eval_ds2)) { return 1; }
    bool failed = false;
    int64_t last_eval_step = -1;
    auto run_eval_on = [&](ggml_opt_dataset_t ds, const char * label) -> bool {   // collective under --dp-*: every rank evaluates its windows, the loss is the token-weighted mean over the ranks
        ggml_opt_result_t re = ggml_opt_result_init();
        ggml_opt_result_t rt = ggml_opt_result_init();
        llama_opt_epoch(ctx, ds, rt, re, 0, nullptr, nullptr);
        const bool ok = ggml_opt_last_compute_status(llama_opt_get_context(ctx)) == GGML_STATUS_SUCCESS;
        double loss = 0.0, unc = 0.0;
        int64_t nd = 0;
        ggml_opt_result_loss(re, &loss, &unc);
        ggml_opt_result_ndata(re, &nd);
        ggml_opt_result_free(re);
        ggml_opt_result_free(rt);
        if (!ok) { return false; }
        double v[2] = { loss * (double) nd, (double) nd };
        if (dp && !llama_dp_zero_all_sum(v, 2, dp)) { fprintf(stderr, "rank %d: the held-out loss could not be summed over the ranks\n", ft.dp.rank); return false; }
        const double mean = v[1] > 0 ? v[0] / v[1] : 0.0;
        last_eval_step = lr.step;
        LOG_INF("%s: held-out loss (%s) %.5f over %lld windows after %d steps\n", __func__, label, mean, (long long) eval_windows_total, lr.step);
        if (g_log.f) { fprintf(g_log.f, "%s step %d loss %.9g windows %lld\n", label, lr.step, mean, (long long) eval_windows_total); fflush(g_log.f); }
        return true;
    };
    auto run_eval = [&]() -> bool { return run_eval_on(eval_ds, "eval") && (!eval_ds2 || run_eval_on(eval_ds2, "eval2")); };   // the second set (if any) at the same step
    if (eval_ds && !run_eval()) { failed = true; }

    for (lr.epoch = ft.resume ? (unsigned) resume_at.epoch : 0; !failed && lr.epoch < lr.epochs; ++lr.epoch) {
        g_log.result = result_train;
        // an epoch in parts when the held-out loss is taken every --eval-every steps: one window is one optimizer step
        int64_t pos = (ft.resume && lr.epoch == (unsigned) resume_at.epoch) ? resume_at.window : 0;
        bool first_part = true;
        while (pos < idata_split || first_part) {
            int64_t end = idata_split;
            if (eval_ds && ft.eval_every > 0) {
                const int64_t next_eval = ((int64_t) lr.step / ft.eval_every + 1) * ft.eval_every;
                end = std::min<int64_t>(idata_split, pos + (next_eval - lr.step));
            }
            if (!first_part || pos > 0) { llama_opt_set_epoch_start(ctx, pos); }
            if (end < idata_split || ft.max_steps > 0) { llama_opt_set_epoch_end(ctx, end); }   // --max-steps: windows past the cap are the rest of the corpus, not held-out windows
            first_part = false;
            llama_opt_epoch(ctx, dataset, result_train, result_eval, idata_split,
                            train_callback, ggml_opt_epoch_callback_progress_bar);
            if (ggml_opt_last_compute_status(llama_opt_get_context(ctx)) != GGML_STATUS_SUCCESS) {
                fprintf(stderr, "Training backend compute failed; refusing to save partial weights\n");
                failed = true;
                break;
            }
            fprintf(stderr, "\n");
            if (lr.epoch == 0 && pos == 0) {   // the state exists once the first graph is built
                ggml_opt_context_t oc = llama_opt_get_context(ctx);
                LOG_INF("optimizer state: %s, %.2f MiB (%d tensors; master weights %s, adapter dtype %s)\n", ggml_opt_optimizer_name(params.optimizer),
                        (double) ggml_opt_state_bytes(oc) / (1024.0 * 1024.0), ggml_opt_state_count(oc), ft.master_weights ? "fp32" : "none", ggml_type_name(ft.adapter_dtype));
            }
            pos = end;
            if (eval_ds && ft.eval_every > 0 && lr.step % ft.eval_every == 0 && lr.step != last_eval_step && lr.step < (int) lr.total_steps) {
                if (!run_eval()) { failed = true; break; }
            }
        }
        ggml_opt_result_reset(result_train);
        ggml_opt_result_reset(result_eval);
    }
    if (eval_ds && !failed && lr.step != last_eval_step && !run_eval()) { failed = true; }
    if (eval_ds) { ggml_opt_dataset_free(eval_ds); }
    if (eval_ds2) { ggml_opt_dataset_free(eval_ds2); }
    ggml_opt_result_free(result_train);
    ggml_opt_result_free(result_eval);

    if (dp && ft.zero == 3 && !failed && !llama_opt_zero_materialize(ctx, dp)) {   // collective: the trained shards back into the adapter tensors
        fprintf(stderr, "rank %d: cannot gather the trained parameters (ZeRO stage 3)\n", ft.dp.rank);
        failed = true;
    }
    if (!failed && ckpt.enabled() && (ft.save_every > 0 || ft.resume) && lr.step > resume_at.step) {   // the final state, so a finished run can be extended or a backup holds the end
        std::string err;
        if (!ft_ckpt_save(ckpt, lr.step, (int) (lr.step / std::max<int64_t>(1, ckpt.windows_per_epoch)), nullptr, &err)) {
            fprintf(stderr, "ckpt: %s\n", err.c_str());
            g_ckpt_failed = true;
        }
    }

    if (backup) {   // the end of the run waits for the uploads still in flight (the only place the trainer waits for the network)
        LOG_INF("%s: waiting for the checkpoint backup to finish\n", __func__);
        if (!backup->flush(24 * 3600)) { fprintf(stderr, "backup: still uploading after 24 h, giving up\n"); }
        if (backup->failed()) { fprintf(stderr, "llama-finetune: the checkpoint backup FAILED: %s\n", backup->last_error().c_str()); g_ckpt_failed = true; }
    }

    if (dp && !failed) {
        // every rank must end with the same parameters: a final collective check, whatever --dp-param-sync was
        char why[256];
        if (!llama_dp_check_params(ctx, dp, why, sizeof why)) {
            fprintf(stderr, "rank %d: the ranks ended with different parameters: %s\n", ft.dp.rank, why);
            failed = true;
        }
    }
    if (dp && ft.zero > 0 && !failed) {
        llama_zero_stats zs;
        if (llama_opt_zero_stats(ctx, &zs)) {
            LOG_INF("%s: zero stage %d rank %d/%d owns %lld of %lld trainable elements: parameters resident %.2f MiB, optimizer state %.2f MiB, step gradient %.2f MiB, gradient held between micro-batches %.2f MiB\n", __func__,
                    zs.stage, zs.rank, zs.world, (long long) (zs.hi - zs.lo), (long long) zs.total_elems, zs.param_bytes / 1048576.0, zs.state_bytes / 1048576.0, zs.grad_step_bytes / 1048576.0, zs.grad_persistent_bytes / 1048576.0);
        }
        llama_zero_prefetch_stats ps;
        if (ft.zero_prefetch > 0 && llama_opt_zero_prefetch_stats(ctx, &ps)) {
            LOG_INF("%s: zero prefetch: %lld gathers, %lld already staged when asked, compute waited %.3f s, collectives ran %.3f s (%.3f s overlapped), staging peak %.2f MiB\n", __func__,
                    (long long) ps.gathers, (long long) ps.prefetched, ps.wait_ns / 1e9, ps.comm_ns / 1e9, ps.overlap_ns / 1e9, ps.staged_peak_bytes / 1048576.0);
        }
        if (!ft.zero_state_save.empty()) {
            char why_z[512];
            if (!llama_opt_zero_save(ctx, dp, ft.zero_state_save.c_str(), ft.zero_state_sharded, why_z, sizeof why_z)) {
                fprintf(stderr, "rank %d: cannot save the optimizer state: %s\n", ft.dp.rank, why_z);
                failed = true;
            }
        }
    }
    if (!failed && g_log.f && new_lora) {
        // the checksum of the trained adapter, for the cross-run comparisons (tests, the cross-host run)
        fprintf(g_log.f, "adapter crc %08x\n", llama_adapter_lora_crc32c(new_lora));
    }
    if (g_log.f) { fclose(g_log.f); g_log.f = nullptr; }

    // only rank 0 writes the result (the others hold the same parameters)
    if (!failed && ft.dp.rank == 0) {
        if (new_lora) {
            if (ft.lora_out.empty()) {
                fprintf(stderr, "--lora-rank without --lora-out: the adapter is not saved\n");
            } else if (!llama_adapter_lora_save(new_lora, model, ft.lora_out.c_str())) {
                fprintf(stderr, "cannot save the adapter to %s\n", ft.lora_out.c_str());
                failed = true;
            }
        } else if (!zero3_base && ft.ep <= 1) {
            if (params.out_file.empty()) fprintf(stderr, "no output file given: the trained model is not saved\n");   // the M1 comm-bound run passes none; gguf_write_to_file('') only warned
            else llama_model_save_to_file(model, params.out_file.c_str());
        }
    }
    if (ft.ep > 1 && !new_lora && !failed && !ft.no_export) {   // full-weight EP: collective, every rank gathers each expert stack in turn, rank 0 writes the model
        char why_x[512];
        if (!llama_ep_export_model(ctx, dp, params.out_file.c_str(), why_x, sizeof why_x)) { fprintf(stderr, "rank %d: cannot export the trained model: %s\n", ft.dp.rank, why_x); failed = true; }
    }
    if (zero3_base && !failed) {   // collective: every rank gathers each trained weight in turn, rank 0 writes the model
        char why_x[512];
        if (!llama_opt_zero_export_base(ctx, dp, params.out_file.c_str(), why_x, sizeof why_x)) { fprintf(stderr, "rank %d: cannot export the trained model: %s\n", ft.dp.rank, why_x); failed = true; }
    }

    g_progress = nullptr; progress.reset();   // the reporter thread calls into dp: stop it first
    if (dp) { llama_dp_free(dp); }
    llama_backend_free();

    if (!failed && g_ckpt_failed) {
        fprintf(stderr, "llama-finetune: training finished, but at least one checkpoint or backup could not be written (see the ckpt: / backup: lines above)\n");
        return 3;
    }
    return failed ? 1 : 0;
}
