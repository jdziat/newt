#ifndef LLAMA_LORA_H
#define LLAMA_LORA_H

#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

struct llama_lora_ctx;

// Load LoRA from file (safetensors or GGUF)
LLAMA_API struct llama_lora_ctx * llama_lora_load(const char * path);

// Free LoRA context
LLAMA_API void llama_lora_free(struct llama_lora_ctx * ctx);

// Get LoRA info
LLAMA_API const char * llama_lora_get_name(const struct llama_lora_ctx * ctx);
LLAMA_API int llama_lora_get_rank(const struct llama_lora_ctx * ctx);
LLAMA_API float llama_lora_get_alpha(const struct llama_lora_ctx * ctx);

// Get number of weight pairs in the LoRA
LLAMA_API int llama_lora_get_num_pairs(const struct llama_lora_ctx * ctx);

// Number of LoRA half-tensors the FILE holds (every `.lora_a`/`.lora_b` and
// `.lora_down.weight`/`.lora_up.weight` tensor), independent of what the
// loader managed to pair. The loader drops an unpaired half with a warning,
// so a caller that must refuse a damaged adapter compares this to
// 2 * llama_lora_get_num_pairs(). Returns -1 if the file cannot be read.
LLAMA_API int llama_lora_count_halves_in_file(const char * path);

// Get weight pair info by index
// Returns the base tensor name (without lora_up/lora_down suffix)
LLAMA_API const char * llama_lora_get_pair_name(const struct llama_lora_ctx * ctx, int index);

// Get the A (down projection) tensor for a weight pair
// Shape: [rank, in_features]
LLAMA_API struct ggml_tensor * llama_lora_get_tensor_a(const struct llama_lora_ctx * ctx, int index);

// Get the B (up projection) tensor for a weight pair
// Shape: [out_features, rank]
LLAMA_API struct ggml_tensor * llama_lora_get_tensor_b(const struct llama_lora_ctx * ctx, int index);

// Apply LoRA weights to a model's tensor map (merge-on-load)
// Computes W' = W + (alpha/rank) * scale * B @ A for each matching tensor pair
// tensor_names: array of tensor name strings
// tensors: array of tensor pointers (same length as tensor_names)
// n_tensors: number of tensors
// scale: additional scaling factor (1.0 = full strength)
// Returns: number of tensor pairs successfully applied
LLAMA_API int llama_lora_apply(
    struct llama_lora_ctx * ctx,
    const char ** tensor_names,
    struct ggml_tensor ** tensors,
    int n_tensors,
    float scale);

#ifdef __cplusplus
}
#endif

#endif // LLAMA_LORA_H
