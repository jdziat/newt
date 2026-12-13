// CLIP Tokenizer for Stable Diffusion
//
// Implements GPT-2 style BPE tokenization used by CLIP text encoders.
// This is a standalone tokenizer designed for diffusion models.
//
// References:
// - https://github.com/openai/CLIP
// - https://github.com/huggingface/transformers/blob/main/src/transformers/models/clip/tokenization_clip.py

#ifndef LLAMA_CLIP_TOKENIZER_H
#define LLAMA_CLIP_TOKENIZER_H

#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// CLIP tokenizer constants
#define CLIP_VOCAB_SIZE     49408
#define CLIP_MAX_LENGTH     77
#define CLIP_BOS_TOKEN_ID   49406
#define CLIP_EOS_TOKEN_ID   49407
#define CLIP_PAD_TOKEN_ID   49407  // CLIP uses EOS as padding

// Opaque tokenizer context
struct llama_clip_tokenizer;

// Tokenizer loading parameters
struct llama_clip_tokenizer_params {
    const char * vocab_path;      // Path to vocab.json (optional if embedded in GGUF)
    const char * merges_path;     // Path to merges.txt (optional if embedded in GGUF)
    const char * gguf_path;       // Path to GGUF with embedded tokenizer (optional)
    int max_length;               // Max sequence length (default: 77)
    bool add_bos;                 // Add BOS token at start (default: true)
    bool add_eos;                 // Add EOS token at end (default: true)
    bool pad_to_max;              // Pad to max_length (default: true)
};

// Get default tokenizer parameters
struct llama_clip_tokenizer_params llama_clip_tokenizer_default_params(void);

// Create tokenizer from vocab and merges files
struct llama_clip_tokenizer * llama_clip_tokenizer_create(
    struct llama_clip_tokenizer_params params);

// Create tokenizer from GGUF file (if it contains tokenizer data)
struct llama_clip_tokenizer * llama_clip_tokenizer_from_gguf(
    const char * gguf_path);

// Free tokenizer
void llama_clip_tokenizer_free(struct llama_clip_tokenizer * tokenizer);

// Tokenize text to token IDs
// Returns number of tokens (including special tokens)
// Output buffer should be at least max_length in size
int llama_clip_tokenize(
    struct llama_clip_tokenizer * tokenizer,
    const char * text,
    int32_t * output_ids,
    int max_output_len);

// Tokenize text with emphasis weights (A1111/webui style)
// Supports:
//   (word:1.5)  - explicit weight
//   (word)      - weight 1.1
//   ((word))    - weight 1.21 (1.1^2)
//   [word]      - weight 1/1.1 = 0.909
//   \( \) \[ \] - escaped, treated as literal text
// output_weights: parallel float array, 1.0 = default weight
// Returns number of tokens (including special tokens)
int llama_clip_tokenize_weighted(
    struct llama_clip_tokenizer * tokenizer,
    const char * text,
    int32_t * output_ids,
    float * output_weights,
    int max_output_len);

// Decode token IDs back to text
// Returns the decoded string (caller must free with llama_clip_decode_free)
char * llama_clip_decode(
    struct llama_clip_tokenizer * tokenizer,
    const int32_t * token_ids,
    int n_tokens);

// Free decoded string
void llama_clip_decode_free(char * text);

// Get vocabulary size
int llama_clip_tokenizer_vocab_size(struct llama_clip_tokenizer * tokenizer);

// Get token text by ID
const char * llama_clip_tokenizer_token_text(
    struct llama_clip_tokenizer * tokenizer,
    int32_t token_id);

// Get token ID by text
int32_t llama_clip_tokenizer_token_id(
    struct llama_clip_tokenizer * tokenizer,
    const char * text);

#ifdef __cplusplus
}
#endif

#endif // LLAMA_CLIP_TOKENIZER_H
