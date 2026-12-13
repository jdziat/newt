#pragma once

#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

struct llama_dflash;

// Initialize DFlash v2 from a GGUF file + target model context.
// The DFlash model maintains a persistent draft KV cache that grows
// as tokens are verified. Uses the target model's embedding and LM head.
LLAMA_API llama_dflash * llama_dflash_init(
    const char * model_path,
    llama_context * ctx_tgt);

LLAMA_API void llama_dflash_free(llama_dflash * dflash);

// Reset for new generation (clears KV pool)
LLAMA_API void llama_dflash_reset(llama_dflash * dflash);

// Materialize features into draft KV pool.
// For each token: FC projects concatenated layer features into a fused hidden state,
// then each draft decoder layer's K/V weights project + norm + RoPE into the KV pool.
//
// features: [feat_dim * n_tokens] interleaved per-position features
//           (for token t: features[t*feat_dim .. (t+1)*feat_dim-1] = concat of layer hidden states)
// positions: [n_tokens] int32 global sequence positions for RoPE
// Returns true on success.
LLAMA_API bool llama_dflash_materialize(
    llama_dflash * dflash,
    const float * features,
    const int32_t * positions,
    int n_tokens);

// Run draft decoder with current KV pool.
// Block attention sees: [materialized context KV] ++ [current block KV]
// with causal masking within the block (context always visible).
//
// block_tokens: [block_size] token IDs (position 0 = anchor = last verified token,
//               positions 1+ = mask_token_id)
// base_pos: global position of block_tokens[0]
// Returns logits [n_vocab * block_size], valid until next call.
//   Logit at position i predicts the token at position i+1.
LLAMA_API float * llama_dflash_decode(
    llama_dflash * dflash,
    const llama_token * block_tokens,
    int base_pos);

// --- DFlash2 (selector) — upstream b10f9ca58 architecture, gated at load on
// the presence of dflash.selector_hidden.weight. NOT our internal "DFlash v2"
// (KV materialization); code/docs call this arch "dflash2-selector".

// true iff the loaded checkpoint is a dflash2-selector checkpoint
LLAMA_API bool llama_dflash_is_dflash2(const llama_dflash * dflash);

// selector top-k (0 for plain DFlash checkpoints)
LLAMA_API int32_t llama_dflash_get_selector_top_k(const llama_dflash * dflash);

// Packed selector lattice from the last decode: [n_embd * block_size] floats.
// Row i = [top_k candidate ids as f32 | top_k*top_k scores | zero pad];
// score(prev, next) at offset top_k + prev*top_k + next; row 0 is zeros.
// Returns NULL for plain DFlash or before the first decode.
LLAMA_API const float * llama_dflash_get_lattice(const llama_dflash * dflash);

// CPU-side greedy lattice walk (upstream common/speculative.cpp logic):
// start at predecessor slot 0, per position pick argmax over top_k scores
// conditioned on the previous pick, stop early when softmax-at-argmax < p_min,
// clear the draft when fewer than n_min tokens survive.
// out_tokens must hold at least block_size-1 entries; returns the token count.
LLAMA_API int32_t llama_dflash2_walk_lattice(
    const float * lattice,
    int32_t       n_embd_row,
    int32_t       top_k,
    int32_t       block_size,
    float         p_min,
    int32_t       n_min,
    int32_t     * out_tokens);

// Getters
LLAMA_API int32_t llama_dflash_get_block_size(const llama_dflash * dflash);
LLAMA_API const int32_t * llama_dflash_get_layer_indices(const llama_dflash * dflash);
LLAMA_API int32_t llama_dflash_get_n_feature_layers(const llama_dflash * dflash);
LLAMA_API int32_t llama_dflash_get_n_embd(const llama_dflash * dflash);
LLAMA_API int32_t llama_dflash_get_mask_token_id(const llama_dflash * dflash);
LLAMA_API int32_t llama_dflash_get_kv_len(const llama_dflash * dflash);

#ifdef __cplusplus
}
#endif
