#pragma once

#include "vlm-dataset.h"
#include "llama.h"
#include "ggml-opt.h"

#include <vector>

// Forward declaration
struct clip_ctx;

// Parameters for optional vision encoder LoRA training.
// When clip is non-null and a vision LoRA is attached to the clip_ctx,
// the training loop will:
//   1. Mark the embedding input tensor as PARAM to capture LLM loss gradients
//   2. After each LLM training step, extract ∂L/∂embd for image positions
//   3. Load the original image, re-run clip forward with LoRA, build backward
//   4. Apply SGD to vision LoRA A/B parameters using the extracted gradient
struct vlm_vision_training_params {
    struct clip_ctx * clip = nullptr;  // clip context with vision LoRA (nullptr = disabled)
    float vision_lr   = 1e-4f;        // learning rate for vision LoRA SGD
    int   n_threads   = 4;            // threads for clip graph computation
    bool  full_finetune = false;      // true = train all ViT weights, false = LoRA only
};

// Run one epoch of VLM training using embedding-mode batches.
//
// Unlike llama_opt_epoch() which uses token-mode batches (looking up
// embeddings from the model's token embedding table), this function uses
// embedding-mode batches where the embedding vectors are pre-computed.
// This allows injecting vision embeddings at image positions, which is
// essential for VLM training.
//
// For each sample:
//   1. The full embedding sequence (text + image) is loaded into batch.embd
//   2. The forward graph uses the embedding path (path 1 in build_inp_embd)
//   3. Loss is computed only on completion tokens (via sparse labels)
//   4. Backward pass + optimizer step update LoRA weights
//   5. (Optional) If vision_params is set, extract embedding gradients and
//      run clip backward to update vision LoRA parameters
//
// Parameters:
//   ctx            - the llama context (must have opt_init called)
//   encoded_train  - pre-encoded training samples with full embeddings
//   encoded_val    - pre-encoded validation samples with full embeddings
//   result_train   - accumulates training loss/accuracy
//   result_eval    - accumulates validation loss/accuracy
//   callback_train - progress callback for training
//   callback_eval  - progress callback for evaluation
//   vision_params  - optional vision LoRA training parameters (nullptr = disabled)
void vlm_opt_epoch(
    struct llama_context                 * ctx,
    const std::vector<vlm_encoded_sample> & encoded_train,
    const std::vector<vlm_encoded_sample> & encoded_val,
    ggml_opt_result_t                       result_train,
    ggml_opt_result_t                       result_eval,
    ggml_opt_epoch_callback                 callback_train,
    ggml_opt_epoch_callback                 callback_eval,
    const vlm_vision_training_params      * vision_params = nullptr);

// Streaming version: encodes samples on-the-fly instead of pre-loading all
// embeddings into memory. Memory usage is O(1) per sample instead of O(N).
// Each sample is encoded through the vision tower, full embeddings computed,
// used for one training step, then discarded.
void vlm_opt_epoch_streaming(
    struct llama_context              * ctx,
    const std::vector<vlm_training_sample> & train_samples,
    const std::vector<vlm_training_sample> & val_samples,
    const llama_vocab                 * vocab,
    const llama_model                 * model,
    mtmd_context                           * mtmd_ctx,
    const struct ggml_tensor               * tok_embd,
    ggml_opt_result_t                        result_train,
    ggml_opt_result_t                        result_eval,
    ggml_opt_epoch_callback                  callback_train,
    ggml_opt_epoch_callback                  callback_eval,
    const vlm_vision_training_params       * vision_params = nullptr);
