#pragma once

#include "llama.h"
#include "ggml.h"

#include <string>
#include <vector>

// Forward declarations (defined in tools/mtmd/)
struct mtmd_context;
struct llama_model;

// A single raw sample from the JSONL dataset
struct vlm_training_sample {
    std::string image_path;
    std::string prompt;
    std::string completion;
};

// Configuration for loading and splitting the dataset
struct vlm_dataset_config {
    std::string jsonl_path;
    float val_split  = 0.05f;   // fraction of data for validation
    float test_split = 0.05f;   // fraction of data for test
    uint32_t seed    = 42;      // seed for deterministic shuffle
    int max_samples  = -1;      // -1 = load all samples
};

// The loaded dataset, split into train/val/test
struct vlm_training_dataset {
    std::vector<vlm_training_sample> train;
    std::vector<vlm_training_sample> val;
    std::vector<vlm_training_sample> test;
};

// Load JSONL dataset and split into train/val/test
// JSONL format: {"image": "/path/to/img.jpg", "prompt": "OCR:", "completion": "The text..."}
// Returns empty dataset on failure
vlm_training_dataset vlm_dataset_load(const vlm_dataset_config & config);

// An encoded sample ready for training
struct vlm_encoded_sample {
    std::vector<llama_token> tokens;          // full token sequence (prompt + image placeholders + completion + EOS)
    std::vector<float>            embeddings;      // image embeddings (n_visual_tokens * n_embd)
    int                           n_embd;          // embedding dimension per token
    int                           n_visual_tokens; // number of image tokens
    int                           img_start_pos;   // position in tokens[] where image embeddings start
    std::vector<float>            loss_mask;       // 1.0 for completion tokens (compute loss), 0.0 otherwise
    std::string                   image_path;      // source image path (for per-step vision re-encoding)
};

// Encode a single sample into a training-ready sequence:
//   1. Tokenize prompt text via mtmd (with image marker)
//   2. Encode image through vision tower to get embeddings
//   3. Tokenize completion text
//   4. Build: [prompt_tokens] [image_placeholders] [completion_tokens] [EOS]
//   5. Loss mask: 0 for prompt/image, 1 for completion+EOS
//
// Returns empty sample (tokens.empty()) on failure.
// n_embd is derived from the model via llama_model_n_embd_inp().
vlm_encoded_sample vlm_encode_sample(
    const vlm_training_sample  & sample,
    const llama_vocab     * vocab,
    const llama_model     * model,
    mtmd_context               * mtmd_ctx);

// Compute full embedding sequence for all token positions in a sample.
//
// After vlm_encode_sample(), sample.embeddings contains only image embeddings
// (n_visual_tokens * n_embd floats). This function replaces them with FULL
// embedding sequences covering ALL positions (n_tokens * n_embd floats):
//   - Text token positions: looked up from model's token embedding table (tok_embd)
//   - Image token positions: copied from the original pre-computed vision embeddings
//
// The model's embedding table may be quantized (Q4_0, Q8_0, F16, etc.).
// This function handles dequantization to F32 automatically.
//
// After calling, sample.embeddings contains n_tokens * n_embd floats, suitable
// for use in embedding-mode training batches (batch.embd instead of batch.token).
//
// Returns true on success, false on failure.
bool vlm_compute_full_embeddings(
    vlm_encoded_sample       & sample,
    const struct ggml_tensor * tok_embd);
