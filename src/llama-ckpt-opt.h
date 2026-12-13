#pragma once

// The bridge between the checkpoint container (llama-ckpt.h) and ggml: trainable tensors of any dtype, the optimizer's named state, the step counter and
// the RNG, written to and read from a state file by NAME. Nothing here knows which optimizer is in use: whatever ggml_opt_state_* lists is saved, and a state the
// restoring run does not have (or lacks) is refused with the name.

#include "ggml.h"
#include "ggml-opt.h"
#include "llama-ckpt.h"

#include <string>
#include <vector>

// "param.<name>": every tensor, raw bytes (F32, F16, BF16, ... whatever the tensor holds). Names must be unique and non-empty.
bool sckp_write_params(sckp_file_writer & w, const std::vector<ggml_tensor *> & params, std::string * err);
// Reads each tensor back; refuses a missing entry, a dtype or shape mismatch, naming the tensor. Entries not in `params` are ignored (a different consumer's).
bool sckp_read_params(sckp_file_reader & r, const std::vector<ggml_tensor *> & params, std::string * err);

// "opt.<state name>", "opt.iter" (i64), "opt.rng" (blob). Call after the optimizer's tensors exist (after the first ggml_opt_alloc).
bool sckp_write_opt_state(sckp_file_writer & w, ggml_opt_context_t opt, std::string * err);
// Stages every "opt.*" entry into the optimizer (applied by the next ggml_opt_eval). false + err when an entry is malformed.
bool sckp_read_opt_state(sckp_file_reader & r, ggml_opt_context_t opt, std::string * err);

// a SHA-256 over the names, dtypes and shapes of the tensors (not their values): the "same model, same trainable set" identity
// ep_experts > 0: expert-parallel ranks hold different shards of a routed-expert stack, so those tensors enter the id with their GLOBAL expert count (the id is the same on every rank)
std::string sckp_model_id(const std::vector<ggml_tensor *> & params, int64_t ep_experts = 0);
