#pragma once

#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

struct llama_eagle3;

// Initialize EAGLE3 from a separate GGUF file
// model_path: path to EAGLE3 GGUF with fusion FC + decoder layer weights
// ctx_tgt: target model context (provides embedding weights, vocab, hidden states)
// Returns nullptr on failure
LLAMA_API llama_eagle3 * llama_eagle3_init(
    const char * model_path,
    llama_context * ctx_tgt);

LLAMA_API void llama_eagle3_free(llama_eagle3 * eagle3);

// Run one EAGLE3 forward step
// features: concatenated hidden states from N target layers [n_feature_layers * n_embd]
// t_prev: last sampled/draft token id
// Returns pointer to logits [n_vocab], valid until next eval call
LLAMA_API float * llama_eagle3_eval(
    llama_eagle3 * eagle3,
    const float * features,
    llama_token t_prev);

// Get decoder hidden state after last eval (for chaining)
LLAMA_API float * llama_eagle3_get_hidden(llama_eagle3 * eagle3);

// Get the N layer indices for feature extraction from target model
LLAMA_API const int32_t * llama_eagle3_get_layer_indices(const llama_eagle3 * eagle3);

// Get the number of feature layers (typically 3 or 6)
LLAMA_API int32_t llama_eagle3_get_n_feature_layers(const llama_eagle3 * eagle3);

// Reset state for new generation sequence
LLAMA_API void llama_eagle3_reset(llama_eagle3 * eagle3);

// Get draft-to-target token mapping (NULL if no vocab remapping)
// Returns array of n_draft_vocab int32_t target token ids
LLAMA_API const int32_t * llama_eagle3_get_d2t(const llama_eagle3 * eagle3);

// Get draft vocab size (0 = same as target, uses target lm_head)
LLAMA_API int32_t llama_eagle3_get_draft_vocab_size(const llama_eagle3 * eagle3);

// Set decoder hidden state (for tree branching save/restore)
LLAMA_API void llama_eagle3_set_hidden(llama_eagle3 * eagle3, const float * hidden);

// Get embedding dimension (for hidden state buffer sizing)
LLAMA_API int32_t llama_eagle3_get_n_embd(const llama_eagle3 * eagle3);

// Batch eval: process n_batch tokens simultaneously (independent parallel chains)
// h_prev_batch: [n_embd * n_batch] hidden states per chain (NULL = use fused features for all)
// features: [n_feature_layers * n_embd] shared features (used when h_prev_batch is NULL)
// tokens: [n_batch] token IDs per chain
// n_batch: number of parallel chains
// Returns logits [n_vocab * n_batch] (chain-major: logits[chain * n_vocab + token])
LLAMA_API float * llama_eagle3_eval_batch(
    llama_eagle3 * eagle3,
    const float * h_prev_batch,
    const float * features,
    const llama_token * tokens,
    int n_batch);

// Get batch hidden states [n_embd * n_batch] after last batch eval
LLAMA_API float * llama_eagle3_get_hidden_batch(llama_eagle3 * eagle3);

// Multi-step eval: unroll N decoder steps in a single GPU graph
// Step 0: emb(t_prev) + fused(features) → decoder → logits[0]
// Step 1+: emb(dummy_token) + hidden[step-1] → decoder → logits[step]
// All N steps run in one graph_compute call (minimal kernel launch overhead)
// Returns logits [n_vocab * n_steps], valid until next call
LLAMA_API float * llama_eagle3_eval_multistep(
    llama_eagle3 * eagle3,
    const float * features,
    llama_token t_prev,
    llama_token dummy_token,
    int n_steps);

// Get per-step logits pointer for step i after multistep eval
// Returns [n_vocab] logits for step i
LLAMA_API float * llama_eagle3_get_multistep_logits(
    llama_eagle3 * eagle3, int step);

// ---------- Tree-attention chain APIs ----------
//
// EAGLE3 keeps MAX_CHAINS parallel KV slots so multiple draft chains can
// each accumulate their own K/V history.  The single-chain rollout used
// by llama_eagle3_eval() lives in chain 0; tree-attention drafting
// forks chain 0 to chains 1..N-1 right after step 0 and then alternates
// set_chain + eval to advance each chain independently.
LLAMA_API int32_t llama_eagle3_get_max_chains(const llama_eagle3 * eagle3);

// Select which chain subsequent llama_eagle3_eval() calls operate on.
// Returns 0 on success, -1 if idx is out of range.
LLAMA_API int llama_eagle3_set_chain(
    llama_eagle3 * eagle3, int32_t idx);

// Copy chain `src` KV state to chain `dst` (KV cache contents + kv_len).
// Used after step 0 to seed each chain with the shared prefix.
LLAMA_API int llama_eagle3_fork_chain(
    llama_eagle3 * eagle3, int32_t src, int32_t dst);

// Reset (only) the given chain's KV state.  Useful when reusing a tree
// slot across multiple drafts without resetting the canonical chain 0.
LLAMA_API void llama_eagle3_reset_chain(
    llama_eagle3 * eagle3, int32_t idx);

#ifdef __cplusplus
}
#endif
