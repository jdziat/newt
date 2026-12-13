#pragma once

#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

struct llama_deagle;

// Initialize DEagle from a GGUF file + target model context.
// Combines EAGLE3's multi-layer feature extraction with block-parallel decoding.
// The GGUF metadata (n_decoder_layers, block_size) determines the variant:
//   Variant A: 5 layers, block=16  (full DFlash-style)
//   Variant B: 2-3 layers, block=4-8 (lightweight)
//   Variant C: 1 layer, block=4-8  (batched EAGLE3)
LLAMA_API llama_deagle * llama_deagle_init(
    const char * model_path,
    llama_context * ctx_tgt);

LLAMA_API void llama_deagle_free(llama_deagle * deagle);

// Reset for new generation sequence
LLAMA_API void llama_deagle_reset(llama_deagle * deagle);

// Run block-parallel decode: features + anchor token -> block of draft logits
// features: concatenated hidden states from N target layers [n_feature_layers * n_embd]
//           Pass NULL to reuse the last fused features (for block chaining)
// anchor: last verified/draft token ID (becomes position 0 in the block)
// Returns logits [n_vocab * block_size], valid until next call.
//   Logits at position i predict the token at position i+1.
LLAMA_API float * llama_deagle_decode(
    llama_deagle * deagle,
    const float * features,
    llama_token anchor);

// Getters
LLAMA_API int32_t llama_deagle_get_block_size(const llama_deagle * deagle);
LLAMA_API const int32_t * llama_deagle_get_layer_indices(const llama_deagle * deagle);
LLAMA_API int32_t llama_deagle_get_n_feature_layers(const llama_deagle * deagle);
LLAMA_API int32_t llama_deagle_get_n_embd(const llama_deagle * deagle);
LLAMA_API int32_t llama_deagle_get_mask_token_id(const llama_deagle * deagle);
LLAMA_API int32_t llama_deagle_get_n_decoder_layers(const llama_deagle * deagle);

#ifdef __cplusplus
}
#endif
