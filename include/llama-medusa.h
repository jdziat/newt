#pragma once

#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

struct llama_medusa;

enum llama_medusa_mode {
    LLAMA_MEDUSA_CLASSIC    = 0,  // independent MLP heads
    LLAMA_MEDUSA_HYDRA      = 1,  // chained MLP heads (autoregressive)
    LLAMA_MEDUSA_EAGLE_LITE = 2,  // transformer decoder on final hidden (no FC fusion)
    LLAMA_MEDUSA_SHORTCUT   = 3,  // early-exit: single head predicts token[p+1] from mid-layer hidden
    LLAMA_MEDUSA_MULTISKIP  = 4,  // Magic-style: N heads, one per checkpoint layer; each predicts token[p+1] from its own mid-layer hidden
    LLAMA_MEDUSA_HYDRA_ATTN = 5,  // transformer decoder with real causal attention + KV cache
};

// Number of captured checkpoint layers (valid only for LLAMA_MEDUSA_MULTISKIP
// or LLAMA_MEDUSA_SHORTCUT).  Returns 0 when not applicable.
LLAMA_API int llama_medusa_get_n_layer_indices(const struct llama_medusa * medusa);

// Retrieve the k-th captured checkpoint layer index (0-based).  Returns -1
// on out-of-range or when the medusa was not trained from multi-layer
// features.  Inference callers use this to know which target-model layer's
// hidden state feeds head k.
LLAMA_API int llama_medusa_get_layer_index(const struct llama_medusa * medusa, int k);

// Initialize Medusa from a GGUF file
// model_path: path to Medusa GGUF with head weights
// ctx_tgt: target model context (provides output_norm, lm_head, tok_embd)
// Returns nullptr on failure
LLAMA_API llama_medusa * llama_medusa_init(
    const char * model_path,
    llama_context * ctx_tgt);

LLAMA_API void llama_medusa_free(llama_medusa * medusa);

// Run one Medusa forward step for a specific head
// h_last: hidden state [n_embd] (final hidden from target, or previous head's hidden for hydra/eagle_lite)
// t_prev: last sampled/draft token id
// head_idx: which head to evaluate (0..n_heads-1)
// Returns pointer to logits [n_vocab], valid until next eval call
LLAMA_API float * llama_medusa_eval(
    llama_medusa * medusa,
    const float * h_last,
    llama_token t_prev,
    int head_idx);

// Get hidden state after last eval for a given head (for chaining in hydra/eagle_lite)
LLAMA_API float * llama_medusa_get_hidden(llama_medusa * medusa);

// Get the mode of this medusa model
LLAMA_API enum llama_medusa_mode llama_medusa_get_mode(const llama_medusa * medusa);

// Get number of prediction heads
LLAMA_API int llama_medusa_get_n_heads(const llama_medusa * medusa);

// Reset state for new generation sequence
LLAMA_API void llama_medusa_reset(llama_medusa * medusa);

#ifdef __cplusplus
}
#endif
