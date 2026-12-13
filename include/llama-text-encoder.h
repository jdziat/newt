#ifndef LLAMA_TEXT_ENCODER_H
#define LLAMA_TEXT_ENCODER_H

#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

//
// Llama Text Encoder
//
// Implements text encoders for Stable Diffusion style models:
// - CLIP text encoder for SD1.5/SD2.x/SDXL (non-causal attention)
// - T5 encoder adapter for FLUX/SD3 (leverages existing T5 support)
// - Dual encoder support for SDXL (CLIP-L + OpenCLIP-G concatenation)
//
// Text encoders convert text prompts into embeddings that condition
// the image generation denoising process.
//
// Architecture (CLIP text encoder):
// - Token embeddings + positional embeddings
// - N transformer blocks (each: LayerNorm -> Self-Attention -> LayerNorm -> MLP)
// - Final LayerNorm
// - Non-causal attention (bidirectional, no causal mask)
//
// Key differences from LLM:
// - Uses non-causal attention (full attention, not masked)
// - Fixed sequence length (77 tokens for CLIP)
// - Outputs both last hidden state and pooled output (from EOS token)
//
// Model specifications:
// - SD 1.5:    Single CLIP ViT-L/14  (77 tokens, 768 dim,  12 layers)
// - SD 2.x:    Single OpenCLIP ViT-H/14 (77 tokens, 1024 dim, 24 layers)
// - SDXL:      Dual encoder - CLIP ViT-L/14 + OpenCLIP ViT-bigG/14 (concatenated)
// - SD3/FLUX:  T5-XXL encoder (4096 dim) + CLIP
//

//
// Text encoder context (opaque)
//

struct llama_text_encoder_ctx;

//
// Text encoder types
//

enum llama_text_encoder_type {
    LLAMA_TEXT_ENCODER_CLIP_L      = 0,  // CLIP ViT-L/14 (SD 1.5)
    LLAMA_TEXT_ENCODER_CLIP_H      = 1,  // OpenCLIP ViT-H/14 (SD 2.x)
    LLAMA_TEXT_ENCODER_CLIP_G      = 2,  // OpenCLIP ViT-bigG/14 (SDXL)
    LLAMA_TEXT_ENCODER_T5_XXL      = 3,  // T5-XXL (SD3, FLUX)
    LLAMA_TEXT_ENCODER_SDXL_DUAL   = 4,  // CLIP-L + CLIP-G combined
    LLAMA_TEXT_ENCODER_SD3_TRIPLE  = 5,  // CLIP-L + CLIP-G + T5-XXL
    LLAMA_TEXT_ENCODER_UNKNOWN     = 6,
};

//
// Text encoder parameters (from GGUF metadata or explicit configuration)
//

struct llama_text_encoder_params {
    enum llama_text_encoder_type type;

    // Model dimensions
    int vocab_size;           // Vocabulary size (49408 for CLIP)
    int max_position;         // Maximum sequence length (77 for CLIP)
    int hidden_size;          // Hidden dimension (768 for CLIP-L, 1024 for CLIP-H, 1280 for CLIP-G)
    int intermediate_size;    // FFN intermediate dimension (3072 for CLIP-L, 4096 for CLIP-H, 5120 for CLIP-G)
    int num_heads;            // Number of attention heads (12 for CLIP-L, 16 for CLIP-H, 20 for CLIP-G)
    int num_layers;           // Number of transformer layers (12 for CLIP-L, 24 for CLIP-H, 32 for CLIP-G)
    int projection_dim;       // Output projection dimension for pooled output (512 for SD, 1280 for SDXL)

    // Normalization
    float layer_norm_eps;     // Layer norm epsilon (1e-5 for CLIP)

    // For dual/triple encoders
    struct llama_text_encoder_params * encoder2;  // Second encoder (CLIP-G for SDXL)
    struct llama_text_encoder_params * encoder3;  // Third encoder (T5 for SD3)
};

//
// Text encoder output
//

struct llama_text_encoder_output {
    struct ggml_tensor * last_hidden_state;  // [seq_len, hidden_size] - full sequence embeddings
    struct ggml_tensor * pooled_output;      // [projection_dim] or [hidden_size] - pooled/projected output
    struct ggml_tensor * hidden_states;      // Optional: all hidden states for penultimate layer extraction
};

//
// Default parameters
//

// Get default text encoder parameters for a specific type
LLAMA_API struct llama_text_encoder_params llama_text_encoder_default_params(
    enum llama_text_encoder_type type);

//
// Text encoder lifecycle
//

// Load text encoder from a GGUF model file
// Returns NULL on failure
LLAMA_API struct llama_text_encoder_ctx * llama_text_encoder_load(
    const char * model_path);

// Load text encoder from a GGUF model file with custom parameters
// Returns NULL on failure
LLAMA_API struct llama_text_encoder_ctx * llama_text_encoder_load_with_params(
    const char * model_path,
    struct llama_text_encoder_params params);

// Create text encoder context without loading weights (for building graphs)
// Returns NULL on failure
LLAMA_API struct llama_text_encoder_ctx * llama_text_encoder_create(
    struct llama_text_encoder_params params);

// Free the text encoder context
LLAMA_API void llama_text_encoder_free(struct llama_text_encoder_ctx * ctx);

//
// Text encoding
//

// Encode text tokens to embeddings
// tokens: input token IDs
// n_tokens: number of tokens (should be <= max_position)
// Returns: output structure containing hidden states and pooled output
// Note: Caller is responsible for freeing the ggml_context containing the results
LLAMA_API struct llama_text_encoder_output llama_text_encoder_encode(
    struct llama_text_encoder_ctx * ctx,
    struct ggml_context * gctx,
    const int32_t * tokens,
    int n_tokens);

// Get pooled output from hidden states (from EOS token position)
// hidden_states: the last hidden state from encoder output
// eos_token_position: position of the EOS token in the sequence
// Returns: [projection_dim] tensor for pooled output
LLAMA_API struct ggml_tensor * llama_text_encoder_get_pooled(
    struct llama_text_encoder_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * hidden_states,
    int eos_token_position);

// Extract hidden state from a specific layer (for penultimate layer extraction)
// layer: layer index (negative indices count from end, -2 = penultimate)
// Returns: [seq_len, hidden_size] tensor for the specified layer
LLAMA_API struct ggml_tensor * llama_text_encoder_get_hidden_state(
    struct llama_text_encoder_ctx * ctx,
    struct ggml_context * gctx,
    int layer);

//
// Graph building (for advanced users)
//

// Build the text encoder computation graph
// Returns the output tensor of the graph
LLAMA_API struct ggml_tensor * llama_text_encoder_build_graph(
    struct llama_text_encoder_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_cgraph * graph,
    struct ggml_tensor * tokens);

//
// Dual encoder support (SDXL)
//

// Concatenate outputs from two CLIP encoders for SDXL
// The SDXL dual encoder concatenates:
// - CLIP-L hidden states (768 dim)
// - CLIP-G hidden states (1280 dim)
// Result: [seq_len, 2048] concatenated embeddings
LLAMA_API struct ggml_tensor * llama_text_encoder_concat_dual(
    struct ggml_context * gctx,
    const struct ggml_tensor * clip_l_hidden,
    const struct ggml_tensor * clip_g_hidden);

// Get combined pooled output for SDXL
// Concatenates pooled outputs from both encoders
// Result: [2048] pooled embedding (768 + 1280)
LLAMA_API struct ggml_tensor * llama_text_encoder_concat_pooled(
    struct ggml_context * gctx,
    const struct ggml_tensor * clip_l_pooled,
    const struct ggml_tensor * clip_g_pooled);

//
// T5 adapter (for FLUX/SD3)
//

// Create T5 encoder adapter from existing T5 model context
// This wraps an existing llama T5 encoder context for use with diffusion models
// The adapter handles the different output format and optional projection
LLAMA_API struct llama_text_encoder_ctx * llama_text_encoder_create_t5_adapter(
    struct llama_model * t5_model,
    struct llama_context * t5_ctx);

// Set decoder mode for T5 adapter (for decoder-only LLMs like Qwen3 used as text encoders)
// When enabled, uses llama_decode instead of llama_encode for forward pass
LLAMA_API void llama_text_encoder_set_decoder_mode(
    struct llama_text_encoder_ctx * ctx,
    bool is_decoder);

// Set penultimate layer capture for decoder-only LLMs (Z-Image needs hidden_states[-2])
// target_layer: 0-indexed layer to capture (e.g., 34 for Qwen3-4B which has 36 layers)
// When enabled, encode_t5 will return the pre-RMSNorm output of the specified layer
// instead of the post-RMSNorm output of the final layer.
LLAMA_API void llama_text_encoder_set_penultimate_layer(
    struct llama_text_encoder_ctx * ctx,
    int target_layer);

// Set multi-layer capture for decoder-only LLMs (FLUX2 Klein: Qwen3-8B layers [9,18,27])
// layers: array of 0-indexed layer indices to capture
// n_layers: number of layers to capture
// When enabled, encode_t5 will return concatenated hidden states from all specified layers.
// Output dimension = n_layers * hidden_size (e.g., 3 * 4096 = 12288 for Qwen3-8B).
LLAMA_API void llama_text_encoder_set_multi_layer_capture(
    struct llama_text_encoder_ctx * ctx,
    const int * layers,
    int n_layers);

// Set pad token ID for decoder-only text encoders (Qwen3: 151643 = <|endoftext|>)
// When set (>= 0) and decoder mode + multi-layer capture are enabled, input tokens are
// pre-padded to max_seq_len before model inference. This matches BFL/iris.c behavior where
// pad positions get meaningful hidden states via causal attention to preceding real tokens.
LLAMA_API void llama_text_encoder_set_decoder_pad_token(
    struct llama_text_encoder_ctx * ctx,
    int pad_token_id);

// Encode text using T5 encoder with optional projection
// For FLUX/SD3, the T5 output may need projection to match the U-Net/DiT context dim
LLAMA_API struct llama_text_encoder_output llama_text_encoder_encode_t5(
    struct llama_text_encoder_ctx * ctx,
    struct ggml_context * gctx,
    const int32_t * tokens,
    int n_tokens,
    int max_seq_len);  // T5 can handle variable lengths

// One segment of a MIXED token / pre-computed-embedding sequence.
//
// Exists for the grounded (multimodal) Krea-2 prompt path: the reference images'
// visual embeddings come out of the mmproj vision tower already projected into
// the decoder's input space, so the prompt is a sequence of alternating token
// runs and embedding runs that must be decoded on the TEXT ENCODER's own context
// -- that is where the multi-layer capture callback is installed.
//
// Exactly one of `tokens` and `embd` is non-NULL.
//
// `n_tokens` is the number of OUTPUT ROWS the segment contributes; `n_pos` is the
// number of POSITIONS it consumes, which under M-RoPE differs for an image
// (`max(grid_nx, grid_ny)` positions for `grid_nx * grid_ny` rows). Conflating
// the two is the classic multimodal off-by-a-lot.
struct llama_text_encoder_segment {
    const int32_t * tokens;   // token run, or NULL
    const float   * embd;     // [n_embd_inp * n_tokens] embedding run, or NULL
    int32_t         n_tokens; // output rows
    int32_t         n_pos;    // positions consumed (== n_tokens for a token run)
    int32_t         grid_nx;  // embedding run: merged-token grid width  (M-RoPE)
    int32_t         grid_ny;  // embedding run: merged-token grid height (M-RoPE)
    int32_t         non_causal; // decode this segment with causal attention off
};

// Multi-layer-capture encode over a mixed token/embedding sequence.
//
// Same contract and same return layout as llama_text_encoder_encode_t5 with
// multi-layer capture enabled -- `last_hidden_state` is
// [n_layers * n_embd, sum(n_tokens)] with the captured layers stacked along the
// embedding axis, in the order given to llama_text_encoder_set_multi_layer_capture.
//
// Each segment is decoded as its own batch (the capture callback fires per
// ubatch, so a segment must fit in one), and the per-segment captures are
// concatenated along the token axis. Requires decoder mode and an enabled
// multi-layer capture; returns an empty output otherwise.
//
// `use_mrope` selects the 4-dimensional M-RoPE position layout for embedding
// segments (Qwen-VL family). Token segments always pass 1-D positions, which the
// graph replicates across the three spatial axes.
LLAMA_API struct llama_text_encoder_output llama_text_encoder_encode_t5_segments(
    struct llama_text_encoder_ctx * ctx,
    struct ggml_context * gctx,
    const struct llama_text_encoder_segment * segments,
    int n_segments,
    bool use_mrope);

//
// Utility functions
//

// Get text encoder type name as string
LLAMA_API const char * llama_text_encoder_type_name(enum llama_text_encoder_type type);

// Get text encoder type
LLAMA_API enum llama_text_encoder_type llama_text_encoder_get_type(
    const struct llama_text_encoder_ctx * ctx);

// Get the hidden size for a text encoder
LLAMA_API int llama_text_encoder_get_hidden_size(const struct llama_text_encoder_ctx * ctx);

// Get the maximum sequence length for a text encoder
LLAMA_API int llama_text_encoder_get_max_position(const struct llama_text_encoder_ctx * ctx);

// Get the projection dimension for pooled output
LLAMA_API int llama_text_encoder_get_projection_dim(const struct llama_text_encoder_ctx * ctx);

// Get text encoder parameters
LLAMA_API struct llama_text_encoder_params llama_text_encoder_get_params(
    const struct llama_text_encoder_ctx * ctx);

// Check if encoder uses causal attention (always false for CLIP, true for some T5 configs)
LLAMA_API bool llama_text_encoder_is_causal(const struct llama_text_encoder_ctx * ctx);

// Check if text encoder is T5-based (uses model's embedded tokenizer, not CLIP tokenizer)
LLAMA_API bool llama_text_encoder_is_t5(const struct llama_text_encoder_ctx * ctx);

// The T5 adapter's underlying model (for its vocabulary), or NULL when `ctx`
// is not a T5 adapter. Needed by callers that build their own fixed-length
// token sequence instead of using `encode_text`'s 512-token path.
LLAMA_API struct llama_model * llama_text_encoder_get_t5_model(
    struct llama_text_encoder_ctx * ctx);

// The T5 adapter's underlying llama_context, or NULL when `ctx` is not a
// T5 adapter. Exposed so a caller can read the context's capacity
// (llama_n_ctx) and refuse an over-long sequence BEFORE decoding it --
// without this, an over-capacity prompt only fails deep inside llama_decode.
LLAMA_API struct llama_context * llama_text_encoder_get_t5_context(
    struct llama_text_encoder_ctx * ctx);

// Encode text directly with T5 (handles tokenization internally via model's embedded vocab)
// Returns encoded hidden states in gctx. For CLIP encoders, returns empty output (use encode() instead).
LLAMA_API struct llama_text_encoder_output llama_text_encoder_encode_text(
    struct llama_text_encoder_ctx * ctx,
    struct ggml_context * gctx,
    const char * text);

// Get the number of transformer layers
LLAMA_API int llama_text_encoder_get_num_layers(const struct llama_text_encoder_ctx * ctx);

// Get number of named tensors in the model (for LoRA application)
LLAMA_API int llama_text_encoder_get_num_tensors(const struct llama_text_encoder_ctx * ctx);

// Get all named tensors (caller provides arrays of size get_num_tensors)
// names[i] points to internal storage, valid for lifetime of ctx
LLAMA_API void llama_text_encoder_get_all_tensors(
    const struct llama_text_encoder_ctx * ctx,
    const char ** names,
    struct ggml_tensor ** tensors);

#ifdef __cplusplus
}
#endif

#endif // LLAMA_TEXT_ENCODER_H
