#pragma once

// llama-finetune checkpointing (single process and data parallel): what is saved, when, and how a resume is validated. The format and the atomic write are in
// src/llama-ckpt.*, the tensors / optimizer bridge in src/llama-ckpt-opt.*; this file only decides WHICH state of the trainer goes in.

#include "ggml.h"
#include "ggml-opt.h"
#include "llama-ckpt.h"

#include <functional>
#include <string>
#include <vector>

struct llama_dp;

struct ft_ckpt {
    // ---- command line ----
    std::string dir;             // --ckpt-dir: where the ckpt-<step> directories live
    int         save_every = 0;  // --save-every N optimizer steps (0 = only at the end)
    int         keep_last  = 0;  // --keep-last K local checkpoints (0 = keep all)
    std::string resume;          // --resume PATH|latest ("" = fresh start)
    // ---- set by the trainer once the optimizer exists ----
    ggml_opt_context_t       opt = nullptr;
    std::vector<ggml_tensor *> params;
    sckp_identity            id;
    int64_t                  windows_per_epoch = 0;   // optimizer steps per epoch (the training windows)
    int                      ubatches_per_step = 1;
    int                      rank = 0;                // replicated state: only rank 0 writes (every rank holds the same)
    bool                     zero3_base = false;      // --zero 3 of a full fine-tune: every rank checkpoints its own shard of every parameter
    int                      zero_stage = 0;          // --zero 1|2|3: a DISTRIBUTED checkpoint, every rank writes its own shard file (collective); needs `dp`
    int64_t                  ep_experts = 0;          // --ep N of a full-weight run: > 0 = the global expert count; every rank checkpoints its own expert shard and optimizer state (collective, needs `dp`)
    bool                     local_files = false;     // --ckpt-local: --ckpt-dir is a node-local directory (no shared file system); every node keeps its own file (src/llama-ckpt-dist.h)
    bool                     ep_interleaved = false;  // the expert layout of this run (recorded in the manifest; a resume under another layout or world size reshards)
    struct llama_dp *   dp = nullptr;
    // called with the final directory of every checkpoint written (the uploader hooks in here)
    std::function<void(const std::string &)> on_saved;
    std::function<bool(const std::string &)> is_pinned;   // checkpoint names retention must keep (queued for upload)

    bool enabled() const { return !dir.empty(); }
};

// the manifest identity: model_id from the trainable set + the model file, config_hash from every setting that changes the numerics (+ the corpus)
void ft_ckpt_make_identity(ft_ckpt & c, const std::string & model_file, const std::vector<std::pair<std::string, std::string>> & config, int world);

// write a checkpoint of the state after `step` completed optimizer steps (epoch = the epoch that step belongs to)
bool ft_ckpt_save(ft_ckpt & c, int64_t step, int epoch, std::string * dir_out, std::string * err);

struct ft_resume_point {
    int64_t step = 0;     // completed optimizer steps
    int     epoch = 0;
    int64_t window = 0;   // the training window to continue at inside that epoch
};
// verify the manifest (sha256 of every file), refuse a different model / config / world size, load the parameters and stage the optimizer state
bool ft_ckpt_load(ft_ckpt & c, ft_resume_point * out, std::string * err);
