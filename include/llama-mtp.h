#pragma once

#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

struct llama_mtp;

// Initialize MTP context from a model with nextn_predict_layers > 0
// Returns nullptr if the model has no MTP layers
LLAMA_API llama_mtp * llama_mtp_init(const llama_model * model);

LLAMA_API void llama_mtp_free(llama_mtp * mtp);

// Run one MTP forward step
// h_last: final hidden state from main model [n_embd] (before output_norm)
// t_prev: last sampled token id
// Returns pointer to logits array [n_vocab], valid until next eval call
LLAMA_API float * llama_mtp_eval(llama_mtp * mtp, const float * h_last, llama_token t_prev);

// Get the MTP module's hidden state after the last eval (for chaining)
// Returns pointer to hidden state [n_embd], valid until next eval call
LLAMA_API float * llama_mtp_get_hidden(llama_mtp * mtp);

// Check if a model has MTP layers
LLAMA_API bool llama_model_has_mtp(const llama_model * model);

#ifdef __cplusplus
}
#endif
