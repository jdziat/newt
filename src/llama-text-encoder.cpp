// Llama Text Encoder Implementation
//
// Implements text encoders for Stable Diffusion style models:
// - CLIP text encoder for SD1.5/SD2.x/SDXL (causal attention - GPT-2 style)
// - T5 encoder adapter for FLUX/SD3
// - Dual encoder support for SDXL (CLIP-L + OpenCLIP-G concatenation)
//
// Architecture reference:
// - Based on OpenAI CLIP and OpenCLIP implementations
// - https://github.com/openai/CLIP
// - https://github.com/mlfoundations/open_clip
// - https://github.com/huggingface/diffusers

#include "llama-text-encoder.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267) // possible loss of data
#endif

//
// Constants
//

static constexpr float TEXT_ENC_EPS = 1e-5f;
static constexpr int CLIP_MAX_POSITION = 77;
static constexpr int CLIP_VOCAB_SIZE = 49408;

//
// CLIP text encoder weight tensors
//

struct clip_transformer_block {
    // Self-attention
    struct ggml_tensor * ln1_weight;
    struct ggml_tensor * ln1_bias;
    struct ggml_tensor * q_weight;
    struct ggml_tensor * q_bias;
    struct ggml_tensor * k_weight;
    struct ggml_tensor * k_bias;
    struct ggml_tensor * v_weight;
    struct ggml_tensor * v_bias;
    struct ggml_tensor * out_proj_weight;
    struct ggml_tensor * out_proj_bias;

    // MLP
    struct ggml_tensor * ln2_weight;
    struct ggml_tensor * ln2_bias;
    struct ggml_tensor * fc1_weight;
    struct ggml_tensor * fc1_bias;
    struct ggml_tensor * fc2_weight;
    struct ggml_tensor * fc2_bias;
};

struct clip_text_encoder {
    // Embeddings
    struct ggml_tensor * token_embedding;      // [vocab_size, hidden_size]
    struct ggml_tensor * position_embedding;   // [max_position, hidden_size]

    // Transformer layers
    std::vector<clip_transformer_block> layers;

    // Final layer norm
    struct ggml_tensor * final_ln_weight;
    struct ggml_tensor * final_ln_bias;

    // Text projection (for pooled output)
    struct ggml_tensor * text_projection;      // [hidden_size, projection_dim]
};

//
// T5 adapter structure
//

// Capture buffer for extracting penultimate layer hidden states from decoder-only LLMs.
// Used via cb_eval callback during graph compute to intercept intermediate tensor data.
struct penultimate_layer_capture {
    std::vector<float> data;  // Captured tensor data [n_embd * n_tokens]
    int target_layer;         // Layer index to capture (n_layer - 2 for penultimate)
    int n_embd;               // Embedding dimension
    int n_tokens;             // Number of tokens captured
    bool captured;            // Set to true when data has been captured
    bool enabled;             // Set to true to activate capture during next decode
};

// Multi-layer capture buffer for extracting hidden states from multiple layers.
// Used by FLUX2 Klein (Qwen3-8B layers [9, 18, 27] concatenated → 12288-dim).
struct multi_layer_capture {
    bool enabled = false;
    std::vector<int> target_layers;              // e.g., {9, 18, 27}
    std::vector<std::vector<float>> layer_data;  // captured data per layer
    std::vector<bool> captured;                  // per-layer capture status
    int n_embd = 0;
    int n_tokens = 0;
};

// Combined callback for both single-layer and multi-layer capture.
// Called for each tensor during graph compute. When ask=true, returns true to compute.
// When ask=false and tensor name matches "l_out-N", copies the data.
struct layer_capture_ctx {
    penultimate_layer_capture * pen;
    multi_layer_capture * multi;
};

static bool penultimate_layer_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    if (ask) return true;  // Always compute all tensors

    auto * lctx = (layer_capture_ctx *)user_data;
    if (!lctx) return true;

    // Single-layer capture (penultimate)
    auto * cap = lctx->pen;
    if (cap && cap->enabled && !cap->captured) {
        char target_name[64];
        snprintf(target_name, sizeof(target_name), "l_out-%d", cap->target_layer);
        if (strcmp(t->name, target_name) == 0) {
            int64_t n = ggml_nelements(t);
            cap->data.resize(n);
            ggml_backend_tensor_get(t, cap->data.data(), 0, n * sizeof(float));
            cap->n_embd = (int)t->ne[0];
            cap->n_tokens = (int)(n / t->ne[0]);
            cap->captured = true;
        }
    }

    // Multi-layer capture (Klein: layers 9, 18, 27)
    auto * multi = lctx->multi;
    if (multi && multi->enabled) {
        // Parse layer index from tensor name "l_out-N"
        if (strncmp(t->name, "l_out-", 6) == 0) {
            int layer_idx = atoi(t->name + 6);
            for (size_t i = 0; i < multi->target_layers.size(); i++) {
                if (layer_idx == multi->target_layers[i] && !multi->captured[i]) {
                    int64_t n = ggml_nelements(t);
                    // Verify tensor is F32 before treating data as float
                    if (t->type != GGML_TYPE_F32) {
                        fprintf(stderr, "multi_layer_capture: WARNING: l_out-%d is type %d (expected F32=%d), converting\n",
                            layer_idx, (int)t->type, (int)GGML_TYPE_F32);
                        // For non-F32 tensors, we need to handle the type conversion
                        // For now, copy raw bytes of actual size and convert
                        size_t byte_size = ggml_nbytes(t);
                        std::vector<uint8_t> raw(byte_size);
                        ggml_backend_tensor_get(t, raw.data(), 0, byte_size);
                        multi->layer_data[i].resize(n);
                        // Convert F16 to F32 if needed
                        if (t->type == GGML_TYPE_F16) {
                            const ggml_fp16_t * f16 = (const ggml_fp16_t *)raw.data();
                            for (int64_t j = 0; j < n; j++) {
                                multi->layer_data[i][j] = ggml_fp16_to_fp32(f16[j]);
                            }
                        } else {
                            // Unsupported type, zero-fill
                            std::fill(multi->layer_data[i].begin(), multi->layer_data[i].end(), 0.0f);
                        }
                    } else {
                        multi->layer_data[i].resize(n);
                        ggml_backend_tensor_get(t, multi->layer_data[i].data(), 0, n * sizeof(float));
                    }
                    multi->n_embd = (int)t->ne[0];
                    multi->n_tokens = (int)(n / t->ne[0]);
                    multi->captured[i] = true;
                    // Debug: print captured layer stats (the min/max/mean sweep is a full
                    // pass over every captured layer, so it runs only when asked for)
                    if (getenv("LLAMA_DEBUG_DIFFUSION")) {
                        float mn = multi->layer_data[i][0], mx = multi->layer_data[i][0];
                        double sum = 0;
                        for (int64_t j = 0; j < n; j++) {
                            if (multi->layer_data[i][j] < mn) mn = multi->layer_data[i][j];
                            if (multi->layer_data[i][j] > mx) mx = multi->layer_data[i][j];
                            sum += multi->layer_data[i][j];
                        }
                        fprintf(stderr, "multi_layer_capture: l_out-%d: type=%d ne=[%lld,%lld] min=%.4f max=%.4f mean=%.6f\n",
                            layer_idx, (int)t->type, (long long)t->ne[0], (long long)t->ne[1], mn, mx, (float)(sum/n));
                    }
                }
            }
        }
    }

    return true;
}

struct t5_adapter {
    struct llama_model * model;
    struct llama_context * ctx;
    struct ggml_tensor * projection;  // Optional projection to match U-Net context dim
    bool is_decoder;                  // true for decoder-only LLMs (Qwen3), false for T5 encoder

    // Penultimate layer capture for decoder-only LLMs (Z-Image needs hidden_states[-2])
    penultimate_layer_capture pen_capture;

    // Multi-layer capture for FLUX2 Klein (Qwen3-8B layers [9, 18, 27] → concatenated)
    multi_layer_capture multi_cap;

    // Combined capture context passed to eval callback
    layer_capture_ctx cap_ctx;
};

//
// Internal context structure
//

struct llama_text_encoder_ctx {
    llama_text_encoder_params params;

    // GGML context for weights
    struct ggml_context * ctx_weights;

    // Backend for computation
    ggml_backend_t backend;
    ggml_backend_buffer_t buffer;

    // Weight tensors (for CLIP)
    clip_text_encoder clip;

    // T5 adapter (for T5-based encoders)
    t5_adapter * t5;

    // Pad token sequence to max_seq_len before T5 encoding (matches sd.cpp behavior)
    bool pad_to_max_seq;

    // Pad token ID for decoder models (Qwen3: 151643 = <|endoftext|>)
    // When >= 0 and is_decoder + multi_cap enabled, pre-pad input tokens to max_seq_len
    // with this token before model inference (matching BFL/iris.c behavior).
    int decoder_pad_token_id = -1;

    // Sub-encoders for dual/triple encoder setups
    struct llama_text_encoder_ctx * encoder2;
    struct llama_text_encoder_ctx * encoder3;

    // Tensor map for loading
    std::map<std::string, struct ggml_tensor *> tensors;

    // Cached hidden states for layer extraction
    std::vector<struct ggml_tensor *> hidden_states_cache;
};

//
// Default parameters
//

struct llama_text_encoder_params llama_text_encoder_default_params(enum llama_text_encoder_type type) {
    struct llama_text_encoder_params params = {};

    params.type = type;
    params.encoder2 = nullptr;
    params.encoder3 = nullptr;
    params.layer_norm_eps = TEXT_ENC_EPS;

    switch (type) {
        case LLAMA_TEXT_ENCODER_CLIP_L:
            // CLIP ViT-L/14 (SD 1.5)
            params.vocab_size = CLIP_VOCAB_SIZE;
            params.max_position = CLIP_MAX_POSITION;
            params.hidden_size = 768;
            params.intermediate_size = 3072;
            params.num_heads = 12;
            params.num_layers = 12;
            params.projection_dim = 768;  // SD 1.5 uses same dim
            break;

        case LLAMA_TEXT_ENCODER_CLIP_H:
            // OpenCLIP ViT-H/14 (SD 2.x)
            params.vocab_size = CLIP_VOCAB_SIZE;
            params.max_position = CLIP_MAX_POSITION;
            params.hidden_size = 1024;
            params.intermediate_size = 4096;
            params.num_heads = 16;
            params.num_layers = 24;
            params.projection_dim = 1024;
            break;

        case LLAMA_TEXT_ENCODER_CLIP_G:
            // OpenCLIP ViT-bigG/14 (SDXL)
            params.vocab_size = CLIP_VOCAB_SIZE;
            params.max_position = CLIP_MAX_POSITION;
            params.hidden_size = 1280;
            params.intermediate_size = 5120;
            params.num_heads = 20;
            params.num_layers = 32;
            params.projection_dim = 1280;
            break;

        case LLAMA_TEXT_ENCODER_T5_XXL:
            // T5-XXL (FLUX, SD3)
            params.vocab_size = 32128;  // T5 vocab
            params.max_position = 512;  // T5 can handle longer sequences
            params.hidden_size = 4096;
            params.intermediate_size = 10240;
            params.num_heads = 64;
            params.num_layers = 24;
            params.projection_dim = 4096;
            break;

        case LLAMA_TEXT_ENCODER_SDXL_DUAL:
            // SDXL uses CLIP-L + CLIP-G
            params.vocab_size = CLIP_VOCAB_SIZE;
            params.max_position = CLIP_MAX_POSITION;
            params.hidden_size = 2048;  // 768 + 1280 concatenated
            params.intermediate_size = 0;  // Not used directly
            params.num_heads = 0;
            params.num_layers = 0;
            params.projection_dim = 1280;  // Uses CLIP-G pooled
            break;

        case LLAMA_TEXT_ENCODER_SD3_TRIPLE:
            // SD3 uses CLIP-L + CLIP-G + T5-XXL
            params.vocab_size = CLIP_VOCAB_SIZE;
            params.max_position = CLIP_MAX_POSITION;
            params.hidden_size = 4096;  // T5 hidden size
            params.intermediate_size = 0;
            params.num_heads = 0;
            params.num_layers = 0;
            params.projection_dim = 2048;  // CLIP pooled dimensions
            break;

        default:
            params.vocab_size = CLIP_VOCAB_SIZE;
            params.max_position = CLIP_MAX_POSITION;
            params.hidden_size = 768;
            params.intermediate_size = 3072;
            params.num_heads = 12;
            params.num_layers = 12;
            params.projection_dim = 768;
            break;
    }

    return params;
}

//
// Utility functions
//

const char * llama_text_encoder_type_name(enum llama_text_encoder_type type) {
    switch (type) {
        case LLAMA_TEXT_ENCODER_CLIP_L:     return "CLIP-L (ViT-L/14)";
        case LLAMA_TEXT_ENCODER_CLIP_H:     return "CLIP-H (ViT-H/14)";
        case LLAMA_TEXT_ENCODER_CLIP_G:     return "CLIP-G (ViT-bigG/14)";
        case LLAMA_TEXT_ENCODER_T5_XXL:     return "T5-XXL";
        case LLAMA_TEXT_ENCODER_SDXL_DUAL:  return "SDXL Dual (CLIP-L + CLIP-G)";
        case LLAMA_TEXT_ENCODER_SD3_TRIPLE: return "SD3 Triple (CLIP-L + CLIP-G + T5)";
        case LLAMA_TEXT_ENCODER_UNKNOWN:    return "Unknown";
        default:                                  return "Invalid";
    }
}

enum llama_text_encoder_type llama_text_encoder_get_type(const struct llama_text_encoder_ctx * ctx) {
    if (!ctx) {
        return LLAMA_TEXT_ENCODER_UNKNOWN;
    }
    return ctx->params.type;
}

int llama_text_encoder_get_hidden_size(const struct llama_text_encoder_ctx * ctx) {
    if (!ctx) return 768;
    return ctx->params.hidden_size;
}

int llama_text_encoder_get_max_position(const struct llama_text_encoder_ctx * ctx) {
    if (!ctx) return CLIP_MAX_POSITION;
    return ctx->params.max_position;
}

int llama_text_encoder_get_projection_dim(const struct llama_text_encoder_ctx * ctx) {
    if (!ctx) return 768;
    return ctx->params.projection_dim;
}

struct llama_text_encoder_params llama_text_encoder_get_params(const struct llama_text_encoder_ctx * ctx) {
    if (!ctx) {
        return llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_CLIP_L);
    }
    return ctx->params;
}

bool llama_text_encoder_is_causal(const struct llama_text_encoder_ctx * ctx) {
    // CLIP uses causal (autoregressive) attention (GPT-2 style)
    // T5 encoder uses non-causal (bidirectional) attention
    (void)ctx;
    return false;
}

int llama_text_encoder_get_num_layers(const struct llama_text_encoder_ctx * ctx) {
    if (!ctx) return 12;
    return ctx->params.num_layers;
}

//
// Graph building helpers
//

// Cast tensor to F32 if needed (for mixed precision support)
// CPU backend doesn't support F16+F32 binary ops, so we cast F16 weights to F32
static struct ggml_tensor * text_enc_cast_f32(struct ggml_context * ctx, struct ggml_tensor * x) {
    if (!x) return nullptr;
    if (x->type == GGML_TYPE_F32) return x;
    return ggml_cast(ctx, x, GGML_TYPE_F32);
}

// Apply layer norm
static struct ggml_tensor * text_enc_layer_norm(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * weight,
    struct ggml_tensor * bias,
    float eps
) {
    x = ggml_norm(ctx, x, eps);

    if (weight) {
        x = ggml_mul(ctx, x, text_enc_cast_f32(ctx, weight));
    }
    if (bias) {
        x = ggml_add(ctx, x, text_enc_cast_f32(ctx, bias));
    }

    return x;
}

// GELU activation (exact version used by CLIP)
static struct ggml_tensor * text_enc_gelu(
    struct ggml_context * ctx,
    struct ggml_tensor * x
) {
    return ggml_gelu(ctx, x);
}

// Quick GELU activation (used by some CLIP variants)
static struct ggml_tensor * text_enc_quick_gelu(
    struct ggml_context * ctx,
    struct ggml_tensor * x
) {
    // quick_gelu(x) = x * sigmoid(1.702 * x)
    struct ggml_tensor * scaled = ggml_scale(ctx, x, 1.702f);
    struct ggml_tensor * sigmoid_out = ggml_sigmoid(ctx, scaled);
    return ggml_mul(ctx, x, sigmoid_out);
}

// Build self-attention (causal for CLIP, non-causal for T5)
static struct ggml_tensor * text_enc_build_attention(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    const clip_transformer_block * block,
    int hidden_size,
    int num_heads,
    int seq_len,
    bool causal = true
) {
    int head_dim = hidden_size / num_heads;

    // Q, K, V projections (cast weights to F32 for CPU backend compatibility)
    // x shape: [seq_len, hidden_size]
    struct ggml_tensor * q = ggml_mul_mat(ctx, text_enc_cast_f32(ctx, block->q_weight), x);
    struct ggml_tensor * k = ggml_mul_mat(ctx, text_enc_cast_f32(ctx, block->k_weight), x);
    struct ggml_tensor * v = ggml_mul_mat(ctx, text_enc_cast_f32(ctx, block->v_weight), x);

    if (block->q_bias) q = ggml_add(ctx, q, text_enc_cast_f32(ctx, block->q_bias));
    if (block->k_bias) k = ggml_add(ctx, k, text_enc_cast_f32(ctx, block->k_bias));
    if (block->v_bias) v = ggml_add(ctx, v, text_enc_cast_f32(ctx, block->v_bias));

    // Reshape for multi-head attention
    // [seq_len, hidden_size] -> [seq_len, num_heads, head_dim] -> [num_heads, seq_len, head_dim]
    q = ggml_reshape_3d(ctx, q, head_dim, num_heads, seq_len);
    k = ggml_reshape_3d(ctx, k, head_dim, num_heads, seq_len);
    v = ggml_reshape_3d(ctx, v, head_dim, num_heads, seq_len);

    // Permute to [num_heads, seq_len, head_dim]
    q = ggml_permute(ctx, q, 0, 2, 1, 3);
    k = ggml_permute(ctx, k, 0, 2, 1, 3);
    v = ggml_permute(ctx, v, 0, 2, 1, 3);

    // Make contiguous for matmul
    q = ggml_cont(ctx, q);
    k = ggml_cont(ctx, k);
    v = ggml_cont(ctx, v);

    // Compute attention scores: Q @ K^T / sqrt(head_dim)
    float scale = 1.0f / sqrtf((float)head_dim);
    struct ggml_tensor * attn_scores = ggml_mul_mat(ctx, k, q);  // [num_heads, seq_len, seq_len]
    attn_scores = ggml_scale(ctx, attn_scores, scale);

    // Apply causal mask for CLIP (GPT-2 style: each position attends only to previous positions)
    if (causal) {
        struct ggml_tensor * ones = ggml_fill(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, seq_len, seq_len), 1.0f);
        struct ggml_tensor * mask = ggml_log(ctx, ggml_tri(ctx, ones, GGML_TRI_TYPE_LOWER_DIAG));
        attn_scores = ggml_add(ctx, attn_scores, mask);
    }
    attn_scores = ggml_soft_max(ctx, attn_scores);

    // Apply attention to values: attn @ V
    struct ggml_tensor * attn_output = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), attn_scores);

    // Permute back and reshape: [num_heads, seq_len, head_dim] -> [seq_len, hidden_size]
    attn_output = ggml_permute(ctx, attn_output, 0, 2, 1, 3);
    attn_output = ggml_cont(ctx, attn_output);
    attn_output = ggml_reshape_2d(ctx, attn_output, hidden_size, seq_len);

    // Output projection
    attn_output = ggml_mul_mat(ctx, text_enc_cast_f32(ctx, block->out_proj_weight), attn_output);
    if (block->out_proj_bias) {
        attn_output = ggml_add(ctx, attn_output, text_enc_cast_f32(ctx, block->out_proj_bias));
    }

    return attn_output;
}

// Build MLP block
static struct ggml_tensor * text_enc_build_mlp(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    const clip_transformer_block * block,
    bool use_quick_gelu
) {
    // FC1 (cast weights to F32 for CPU backend compatibility)
    x = ggml_mul_mat(ctx, text_enc_cast_f32(ctx, block->fc1_weight), x);
    if (block->fc1_bias) {
        x = ggml_add(ctx, x, text_enc_cast_f32(ctx, block->fc1_bias));
    }

    // Activation
    if (use_quick_gelu) {
        x = text_enc_quick_gelu(ctx, x);
    } else {
        x = text_enc_gelu(ctx, x);
    }

    // FC2
    x = ggml_mul_mat(ctx, text_enc_cast_f32(ctx, block->fc2_weight), x);
    if (block->fc2_bias) {
        x = ggml_add(ctx, x, text_enc_cast_f32(ctx, block->fc2_bias));
    }

    return x;
}

// Build a transformer block
static struct ggml_tensor * text_enc_build_transformer_block(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    const clip_transformer_block * block,
    int hidden_size,
    int num_heads,
    int seq_len,
    float eps,
    bool use_quick_gelu
) {
    struct ggml_tensor * residual;

    // Self-attention with pre-norm
    residual = x;
    x = text_enc_layer_norm(ctx, x, block->ln1_weight, block->ln1_bias, eps);
    x = text_enc_build_attention(ctx, x, block, hidden_size, num_heads, seq_len);
    x = ggml_add(ctx, x, residual);

    // MLP with pre-norm
    residual = x;
    x = text_enc_layer_norm(ctx, x, block->ln2_weight, block->ln2_bias, eps);
    x = text_enc_build_mlp(ctx, x, block, use_quick_gelu);
    x = ggml_add(ctx, x, residual);

    return x;
}

//
// Main graph building
//

struct ggml_tensor * llama_text_encoder_build_graph(
    struct llama_text_encoder_ctx * enc_ctx,
    struct ggml_context * ctx,
    struct ggml_cgraph * graph,
    struct ggml_tensor * tokens
) {
    if (!enc_ctx || !ctx || !graph || !tokens) return nullptr;

    const auto & params = enc_ctx->params;
    const auto & clip = enc_ctx->clip;

    // Check if weights are initialized
    if (!clip.token_embedding) {
        fprintf(stderr, "%s: weights not initialized (token_embedding is null)\n", __func__);
        return nullptr;
    }

    float eps = params.layer_norm_eps;
    bool use_quick_gelu = (params.type == LLAMA_TEXT_ENCODER_CLIP_L);  // OpenAI CLIP uses quick_gelu

    int64_t seq_len = tokens->ne[0];
    int hidden_size = params.hidden_size;
    int num_heads = params.num_heads;
    int num_layers = params.num_layers;

    // Get token embeddings
    struct ggml_tensor * x = ggml_get_rows(ctx, clip.token_embedding, tokens);

    // Add positional embeddings
    // Position IDs are 0, 1, 2, ..., seq_len-1
    if (clip.position_embedding) {
        // Get position embeddings for the sequence
        // Position embedding shape: [max_position, hidden_size]
        // We need [seq_len, hidden_size] for this sequence
        struct ggml_tensor * pos_emb = ggml_view_2d(ctx, clip.position_embedding,
            hidden_size, seq_len,
            clip.position_embedding->nb[1], 0);

        // Cast to F32 for CPU backend compatibility
        x = ggml_add(ctx, x, text_enc_cast_f32(ctx, pos_emb));
    }

    // Clear hidden states cache
    enc_ctx->hidden_states_cache.clear();
    enc_ctx->hidden_states_cache.push_back(x);

    // Apply transformer layers
    for (int i = 0; i < num_layers; i++) {
        x = text_enc_build_transformer_block(
            ctx, x, &clip.layers[i],
            hidden_size, num_heads, seq_len,
            eps, use_quick_gelu
        );

        // Cache hidden state for layer extraction
        enc_ctx->hidden_states_cache.push_back(x);
    }

    // Final layer norm
    x = text_enc_layer_norm(ctx, x, clip.final_ln_weight, clip.final_ln_bias, eps);

    ggml_build_forward_expand(graph, x);
    return x;
}

//
// Text encoder lifecycle
//

struct llama_text_encoder_ctx * llama_text_encoder_create(struct llama_text_encoder_params params) {
    struct llama_text_encoder_ctx * ctx = new llama_text_encoder_ctx();
    ctx->params = params;
    ctx->ctx_weights = nullptr;
    ctx->backend = nullptr;
    ctx->buffer = nullptr;
    ctx->t5 = nullptr;
    ctx->pad_to_max_seq = false;
    ctx->encoder2 = nullptr;
    ctx->encoder3 = nullptr;

    // Initialize transformer layers for CLIP-based encoders
    if (params.type == LLAMA_TEXT_ENCODER_CLIP_L ||
        params.type == LLAMA_TEXT_ENCODER_CLIP_H ||
        params.type == LLAMA_TEXT_ENCODER_CLIP_G) {
        ctx->clip.layers.resize(params.num_layers);
    }

    // Create sub-encoders for dual/triple configurations
    if (params.type == LLAMA_TEXT_ENCODER_SDXL_DUAL) {
        ctx->encoder2 = llama_text_encoder_create(
            llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_CLIP_L));
        // Note: encoder2 would also need CLIP-G params, but this is simplified
        // In practice, you'd create both with appropriate params
    }

    if (params.type == LLAMA_TEXT_ENCODER_SD3_TRIPLE) {
        ctx->encoder2 = llama_text_encoder_create(
            llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_CLIP_L));
        ctx->encoder3 = llama_text_encoder_create(
            llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_T5_XXL));
    }

    return ctx;
}

// Detect encoder type from hidden_size
static enum llama_text_encoder_type detect_encoder_type_from_hidden_size(int hidden_size) {
    switch (hidden_size) {
        case 768:
            return LLAMA_TEXT_ENCODER_CLIP_L;
        case 1024:
            return LLAMA_TEXT_ENCODER_CLIP_H;
        case 1280:
            return LLAMA_TEXT_ENCODER_CLIP_G;  // OpenCLIP-G for SDXL
        case 4096:
            return LLAMA_TEXT_ENCODER_T5_XXL;
        default:
            return LLAMA_TEXT_ENCODER_UNKNOWN;
    }
}

struct llama_text_encoder_ctx * llama_text_encoder_load(const char * model_path) {
    if (!model_path) {
        fprintf(stderr, "%s: model_path is NULL\n", __func__);
        return nullptr;
    }

    // Open GGUF file to read metadata for auto-detection
    struct ggml_context * ctx_meta = nullptr;
    struct gguf_init_params gguf_params = {
        /*.no_alloc = */ true,
        /*.ctx      = */ &ctx_meta,
    };

    struct gguf_context * ctx_gguf = gguf_init_from_file(model_path, gguf_params);
    if (!ctx_gguf) {
        fprintf(stderr, "%s: failed to load GGUF file '%s' for auto-detection\n", __func__, model_path);
        return nullptr;
    }

    // Try to detect encoder type from GGUF metadata
    enum llama_text_encoder_type detected_type = LLAMA_TEXT_ENCODER_CLIP_L;  // Default

    // Check for hidden_size metadata key
    int hidden_size_key = gguf_find_key(ctx_gguf, "text_encoder.hidden_size");
    if (hidden_size_key >= 0) {
        int hidden_size = (int)gguf_get_val_u32(ctx_gguf, hidden_size_key);
        detected_type = detect_encoder_type_from_hidden_size(hidden_size);
        fprintf(stderr, "%s: auto-detected encoder type from hidden_size=%d: %s\n",
                __func__, hidden_size, llama_text_encoder_type_name(detected_type));
    } else {
        // Try alternative metadata key names
        hidden_size_key = gguf_find_key(ctx_gguf, "diffusion.text_encoder.hidden_size");
        if (hidden_size_key >= 0) {
            int hidden_size = (int)gguf_get_val_u32(ctx_gguf, hidden_size_key);
            detected_type = detect_encoder_type_from_hidden_size(hidden_size);
            fprintf(stderr, "%s: auto-detected encoder type from hidden_size=%d: %s\n",
                    __func__, hidden_size, llama_text_encoder_type_name(detected_type));
        } else {
            // Fallback: try to infer from token embedding tensor dimensions
            struct ggml_tensor * token_emb = ggml_get_tensor(ctx_meta, "diffusion.text_encoder.token_embd.weight");
            if (token_emb && token_emb->ne[0] > 0) {
                int hidden_size = (int)token_emb->ne[0];
                detected_type = detect_encoder_type_from_hidden_size(hidden_size);
                fprintf(stderr, "%s: auto-detected encoder type from token_embd tensor shape (hidden_size=%d): %s\n",
                        __func__, hidden_size, llama_text_encoder_type_name(detected_type));
            } else {
                fprintf(stderr, "%s: could not auto-detect encoder type, defaulting to CLIP-L\n", __func__);
            }
        }
    }

    gguf_free(ctx_gguf);
    ggml_free(ctx_meta);

    return llama_text_encoder_load_with_params(model_path,
        llama_text_encoder_default_params(detected_type));
}

struct llama_text_encoder_ctx * llama_text_encoder_load_with_params(
    const char * model_path,
    struct llama_text_encoder_params params
) {
    if (!model_path) {
        fprintf(stderr, "%s: model_path is NULL\n", __func__);
        return nullptr;
    }

    fprintf(stderr, "%s: loading text encoder from '%s'\n", __func__, model_path);

    // T5 uses the llama_model API (supports llama.cpp tensor naming)
    if (params.type == LLAMA_TEXT_ENCODER_T5_XXL) {
        llama_backend_init();

        struct llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = 99;  // Offload all layers to GPU

        struct llama_model * t5_model = llama_model_load_from_file(model_path, mparams);
        if (!t5_model) {
            fprintf(stderr, "%s: failed to load T5 model from '%s'\n", __func__, model_path);
            return nullptr;
        }

        // Check if model has a usable tokenizer (no_vocab means text encoding won't work)
        const struct llama_vocab * vocab = llama_model_get_vocab(t5_model);
        if (vocab && llama_vocab_type(vocab) == LLAMA_VOCAB_TYPE_NONE) {
            fprintf(stderr, "%s: T5 model '%s' has no tokenizer (no_vocab) — cannot encode text\n",
                    __func__, model_path);
            llama_model_free(t5_model);
            return nullptr;
        }

        struct llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = 512;
        cparams.n_batch = 512;
        cparams.embeddings = true;
        cparams.attention_type = LLAMA_ATTENTION_TYPE_NON_CAUSAL;
        cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;

        struct llama_context * t5_ctx = llama_init_from_model(t5_model, cparams);
        if (!t5_ctx) {
            fprintf(stderr, "%s: failed to create T5 context\n", __func__);
            llama_model_free(t5_model);
            return nullptr;
        }

        struct llama_text_encoder_ctx * ctx = llama_text_encoder_create_t5_adapter(t5_model, t5_ctx);
        if (ctx) {
            fprintf(stderr, "%s: T5-XXL loaded: %d layers, %d hidden, %llu params\n",
                __func__, llama_model_n_layer(t5_model),
                llama_model_n_embd(t5_model),
                (unsigned long long)llama_model_n_params(t5_model));
        }
        return ctx;
    }

    // Open GGUF file
    struct ggml_context * ctx_meta = nullptr;
    struct gguf_init_params gguf_params = {
        /*.no_alloc = */ true,
        /*.ctx      = */ &ctx_meta,
    };

    struct gguf_context * ctx_gguf = gguf_init_from_file(model_path, gguf_params);
    if (!ctx_gguf) {
        fprintf(stderr, "%s: failed to load GGUF file '%s'\n", __func__, model_path);
        return nullptr;
    }

    const int n_tensors = gguf_get_n_tensors(ctx_gguf);
    fprintf(stderr, "%s: found %d tensors in GGUF file\n", __func__, n_tensors);

    // Create context
    struct llama_text_encoder_ctx * ctx = llama_text_encoder_create(params);
    if (!ctx) {
        gguf_free(ctx_gguf);
        ggml_free(ctx_meta);
        return nullptr;
    }

    // Create data context for tensors
    size_t ctx_size = (n_tensors + 1) * ggml_tensor_overhead();
    struct ggml_init_params data_params = {
        /*.mem_size   = */ ctx_size,
        /*.mem_buffer = */ nullptr,
        /*.no_alloc   = */ true,
    };
    ctx->ctx_weights = ggml_init(data_params);
    if (!ctx->ctx_weights) {
        fprintf(stderr, "%s: failed to create weights context\n", __func__);
        gguf_free(ctx_gguf);
        ggml_free(ctx_meta);
        delete ctx;
        return nullptr;
    }

    // Build tensor offset map and create tensors
    std::map<std::string, size_t> tensor_offsets;
    std::vector<struct ggml_tensor *> tensors_to_load;
    size_t data_offset = gguf_get_data_offset(ctx_gguf);

    for (int i = 0; i < n_tensors; i++) {
        const char * name = gguf_get_tensor_name(ctx_gguf, i);
        size_t offset = data_offset + gguf_get_tensor_offset(ctx_gguf, i);
        tensor_offsets[name] = offset;

        // Get tensor from metadata context and duplicate to data context
        struct ggml_tensor * meta_tensor = ggml_get_tensor(ctx_meta, name);
        if (meta_tensor) {
            struct ggml_tensor * data_tensor = ggml_dup_tensor(ctx->ctx_weights, meta_tensor);
            ggml_set_name(data_tensor, name);
            ctx->tensors[name] = data_tensor;
            tensors_to_load.push_back(data_tensor);
        }
    }

    // Map tensors to text encoder structure
    auto get_tensor = [&](const std::string & name) -> struct ggml_tensor * {
        auto it = ctx->tensors.find(name);
        if (it != ctx->tensors.end()) {
            return it->second;
        }
        return nullptr;
    };

    // Embeddings
    ctx->clip.token_embedding = get_tensor("diffusion.text_encoder.token_embd.weight");
    ctx->clip.position_embedding = get_tensor("diffusion.text_encoder.pos_embd.weight");

    // Final layer norm
    ctx->clip.final_ln_weight = get_tensor("diffusion.text_encoder.norm_out.weight");
    ctx->clip.final_ln_bias = get_tensor("diffusion.text_encoder.norm_out.bias");

    // Text projection (not always present)
    ctx->clip.text_projection = get_tensor("diffusion.text_encoder.text_projection.weight");

    // Transformer layers
    for (int i = 0; i < params.num_layers; i++) {
        auto & layer = ctx->clip.layers[i];
        std::string prefix = "diffusion.text_encoder.block." + std::to_string(i);

        // Pre-attention layer norm
        layer.ln1_weight = get_tensor(prefix + ".norm1.weight");
        layer.ln1_bias = get_tensor(prefix + ".norm1.bias");

        // Self-attention
        layer.q_weight = get_tensor(prefix + ".self_attn.q.weight");
        layer.q_bias = get_tensor(prefix + ".self_attn.q.bias");
        layer.k_weight = get_tensor(prefix + ".self_attn.k.weight");
        layer.k_bias = get_tensor(prefix + ".self_attn.k.bias");
        layer.v_weight = get_tensor(prefix + ".self_attn.v.weight");
        layer.v_bias = get_tensor(prefix + ".self_attn.v.bias");
        layer.out_proj_weight = get_tensor(prefix + ".self_attn.out.weight");
        layer.out_proj_bias = get_tensor(prefix + ".self_attn.out.bias");

        // Pre-FFN layer norm
        layer.ln2_weight = get_tensor(prefix + ".norm2.weight");
        layer.ln2_bias = get_tensor(prefix + ".norm2.bias");

        // FFN
        layer.fc1_weight = get_tensor(prefix + ".ff.linear1.weight");
        layer.fc1_bias = get_tensor(prefix + ".ff.linear1.bias");
        layer.fc2_weight = get_tensor(prefix + ".ff.linear2.weight");
        layer.fc2_bias = get_tensor(prefix + ".ff.linear2.bias");
    }

    // Initialize backend (CPU for now)
    ctx->backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!ctx->backend) {
        fprintf(stderr, "%s: failed to initialize backend\n", __func__);
        gguf_free(ctx_gguf);
        ggml_free(ctx_meta);
        llama_text_encoder_free(ctx);
        return nullptr;
    }

    // Allocate buffer for tensors
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(ctx->backend);
    ctx->buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx->ctx_weights, buft);
    if (!ctx->buffer) {
        fprintf(stderr, "%s: failed to allocate tensor buffer\n", __func__);
        gguf_free(ctx_gguf);
        ggml_free(ctx_meta);
        llama_text_encoder_free(ctx);
        return nullptr;
    }

    // Load tensor data from file
    std::ifstream fin(model_path, std::ios::binary);
    if (!fin) {
        fprintf(stderr, "%s: failed to open file for reading\n", __func__);
        gguf_free(ctx_gguf);
        ggml_free(ctx_meta);
        llama_text_encoder_free(ctx);
        return nullptr;
    }

    std::vector<uint8_t> read_buf;
    int loaded_count = 0;

    for (auto * tensor : tensors_to_load) {
        auto it = tensor_offsets.find(tensor->name);
        if (it == tensor_offsets.end()) {
            continue;
        }

        size_t offset = it->second;
        size_t nbytes = ggml_nbytes(tensor);

        fin.seekg(offset, std::ios::beg);
        if (!fin) {
            fprintf(stderr, "%s: failed to seek to tensor '%s' at offset %zu\n",
                    __func__, tensor->name, offset);
            continue;
        }

        if (ggml_backend_buft_is_host(buft)) {
            // Direct read into tensor data
            fin.read(reinterpret_cast<char *>(tensor->data), nbytes);
        } else {
            // Read into temp buffer then copy to device
            read_buf.resize(nbytes);
            fin.read(reinterpret_cast<char *>(read_buf.data()), nbytes);
            ggml_backend_tensor_set(tensor, read_buf.data(), 0, nbytes);
        }

        loaded_count++;
    }

    fprintf(stderr, "%s: loaded %d tensors from GGUF file\n", __func__, loaded_count);

    // Cleanup
    gguf_free(ctx_gguf);
    ggml_free(ctx_meta);

    return ctx;
}

void llama_text_encoder_free(struct llama_text_encoder_ctx * ctx) {
    if (!ctx) return;

    // Free sub-encoders
    if (ctx->encoder2) {
        llama_text_encoder_free(ctx->encoder2);
    }
    if (ctx->encoder3) {
        llama_text_encoder_free(ctx->encoder3);
    }

    // Free T5 adapter and its owned resources
    if (ctx->t5) {
        if (ctx->t5->ctx) {
            llama_free(ctx->t5->ctx);
        }
        if (ctx->t5->model) {
            llama_model_free(ctx->t5->model);
        }
        delete ctx->t5;
    }

    if (ctx->buffer) {
        ggml_backend_buffer_free(ctx->buffer);
    }
    if (ctx->backend) {
        ggml_backend_free(ctx->backend);
    }
    if (ctx->ctx_weights) {
        ggml_free(ctx->ctx_weights);
    }

    delete ctx;
}

//
// Encoding functions
//

struct llama_text_encoder_output llama_text_encoder_encode(
    struct llama_text_encoder_ctx * ctx,
    struct ggml_context * gctx,
    const int32_t * tokens,
    int n_tokens
) {
    struct llama_text_encoder_output output = {};
    output.last_hidden_state = nullptr;
    output.pooled_output = nullptr;
    output.hidden_states = nullptr;

    if (!ctx || !gctx || !tokens || n_tokens <= 0) {
        return output;
    }

    // Dispatch to T5 if adapter is present
    if (ctx->t5) {
        return llama_text_encoder_encode_t5(ctx, gctx, tokens, n_tokens, ctx->params.max_position);
    }

    // Validate token count
    if (n_tokens > ctx->params.max_position) {
        fprintf(stderr, "%s: n_tokens (%d) exceeds max_position (%d)\n",
            __func__, n_tokens, ctx->params.max_position);
        return output;
    }

    // Handle dual/triple encoders
    if (ctx->params.type == LLAMA_TEXT_ENCODER_SDXL_DUAL && ctx->encoder2) {
        // Encode with both CLIP-L (primary) and CLIP-G (secondary)
        // First, encode with encoder2 (CLIP-G)
        struct llama_text_encoder_output out_g = llama_text_encoder_encode(
            ctx->encoder2, gctx, tokens, n_tokens);

        // Then encode with primary encoder (CLIP-L) - continue below to get out_l
        // Build the primary encoder graph
        struct ggml_cgraph * graph = ggml_new_graph(gctx);
        struct ggml_tensor * token_tensor = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, n_tokens);
        memcpy(token_tensor->data, tokens, n_tokens * sizeof(int32_t));

        struct ggml_tensor * hidden_l = llama_text_encoder_build_graph(ctx, gctx, graph, token_tensor);
        if (!hidden_l || !out_g.last_hidden_state) {
            return output;
        }

        // Get pooled output for CLIP-L (EOS token position)
        struct ggml_tensor * pooled_l = llama_text_encoder_get_pooled(ctx, gctx, hidden_l, n_tokens - 1);

        // Concatenate hidden states: [seq_len, 768] + [seq_len, 1280] -> [seq_len, 2048]
        output.last_hidden_state = llama_text_encoder_concat_dual(
            gctx, hidden_l, out_g.last_hidden_state);

        // Concatenate pooled outputs: [768] + [1280] -> [2048]
        if (pooled_l && out_g.pooled_output) {
            output.pooled_output = llama_text_encoder_concat_pooled(
                gctx, pooled_l, out_g.pooled_output);
        }

        return output;
    }

    // Create a separate context for graph building with no_alloc = true
    size_t graph_ctx_size = 512 * 1024 * 1024;  // 512 MB for tensor descriptors
    struct ggml_init_params graph_params = {
        /*.mem_size   = */ graph_ctx_size,
        /*.mem_buffer = */ nullptr,
        /*.no_alloc   = */ true,  // Critical: no_alloc for gallocr pattern
    };
    struct ggml_context * graph_ctx = ggml_init(graph_params);
    if (!graph_ctx) {
        fprintf(stderr, "%s: failed to create graph context\n", __func__);
        return output;
    }

    // Build computation graph
    struct ggml_cgraph * graph = ggml_new_graph_custom(graph_ctx, 4096, false);

    // Create token tensor in graph context
    struct ggml_tensor * token_tensor = ggml_new_tensor_1d(graph_ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_name(token_tensor, "tokens_input");
    ggml_set_input(token_tensor);

    // Build graph
    struct ggml_tensor * hidden_states = llama_text_encoder_build_graph(ctx, graph_ctx, graph, token_tensor);
    if (!hidden_states) {
        ggml_free(graph_ctx);
        return output;
    }

    // Mark output tensor
    ggml_set_output(hidden_states);

    // Keep intermediate CLIP states alive for clip-skip consumers after execution.
    for (auto * state : ctx->hidden_states_cache) ggml_set_output(state);
    int eos_position = n_tokens - 1;
    for (int i = 0; i < n_tokens; ++i) {
        if (tokens[i] == 49407) { eos_position = i; break; }
    }
    auto * pooled_graph = llama_text_encoder_get_pooled(ctx, graph_ctx, hidden_states, eos_position);
    if (pooled_graph) {
        ggml_build_forward_expand(graph, pooled_graph);
        ggml_set_output(pooled_graph);
    }

    // Use graph allocator for proper memory management
    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));
    if (!allocr) {
        fprintf(stderr, "%s: failed to create graph allocator\n", __func__);
        ggml_free(graph_ctx);
        return output;
    }

    // Reserve memory for the graph
    if (!ggml_gallocr_reserve(allocr, graph)) {
        fprintf(stderr, "%s: failed to reserve graph memory\n", __func__);
        ggml_gallocr_free(allocr);
        ggml_free(graph_ctx);
        return output;
    }

    // Allocate the graph tensors
    if (!ggml_gallocr_alloc_graph(allocr, graph)) {
        fprintf(stderr, "%s: failed to allocate graph tensors\n", __func__);
        ggml_gallocr_free(allocr);
        ggml_free(graph_ctx);
        return output;
    }

    // Copy input data to allocated tensor
    ggml_backend_tensor_set(token_tensor, tokens, 0, n_tokens * sizeof(int32_t));

    // Compute the graph
    enum ggml_status status = ggml_backend_graph_compute(ctx->backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "%s: graph computation failed with status %d\n", __func__, (int)status);
        ggml_gallocr_free(allocr);
        ggml_free(graph_ctx);
        return output;
    }

    // Create output tensor in caller's context and copy result
    struct ggml_tensor * result = ggml_new_tensor_2d(gctx, GGML_TYPE_F32,
        hidden_states->ne[0], hidden_states->ne[1]);

    // Copy computed output to result tensor
    ggml_backend_tensor_get(hidden_states, result->data, 0, ggml_nbytes(hidden_states));

    output.last_hidden_state = result;

    // Get pooled output (from EOS token, typically last token)
    // For CLIP, EOS is at position n_tokens - 1
    // Note: pooled output is extracted from the result tensor directly
    if (pooled_graph) {
        output.pooled_output = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, ggml_nelements(pooled_graph));
        ggml_backend_tensor_get(pooled_graph, output.pooled_output->data, 0, ggml_nbytes(pooled_graph));
    }
    for (auto * & state : ctx->hidden_states_cache) {
        auto * copy = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, state->ne[0], state->ne[1]);
        ggml_backend_tensor_get(state, copy->data, 0, ggml_nbytes(state));
        state = copy;
    }

    // Cleanup
    ggml_gallocr_free(allocr);
    ggml_free(graph_ctx);

    return output;
}

struct ggml_tensor * llama_text_encoder_get_pooled(
    struct llama_text_encoder_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * hidden_states,
    int eos_token_position
) {
    if (!ctx || !gctx || !hidden_states) return nullptr;

    // hidden_states shape: [seq_len, hidden_size]
    int hidden_size = ctx->params.hidden_size;

    // GGML graph building functions don't modify tensor data, only build references
    // The const-cast is safe here as we're only building computation graph references
    struct ggml_tensor * hs = const_cast<struct ggml_tensor *>(hidden_states);

    // Get the hidden state at EOS position
    struct ggml_tensor * pooled = ggml_view_1d(gctx, hs,
        hidden_size,
        eos_token_position * hidden_size * ggml_type_size(hidden_states->type));
    pooled = ggml_cont(gctx, pooled);

    // Apply text projection if available
    if (ctx->clip.text_projection) {
        pooled = ggml_mul_mat(gctx, ctx->clip.text_projection, pooled);
    }

    return pooled;
}

struct ggml_tensor * llama_text_encoder_get_hidden_state(
    struct llama_text_encoder_ctx * ctx,
    struct ggml_context * gctx,
    int layer
) {
    if (!ctx || !gctx) return nullptr;

    // Handle negative indices
    int actual_layer = layer;
    if (layer < 0) {
        actual_layer = (int)ctx->hidden_states_cache.size() + layer;
    }

    if (actual_layer < 0 || actual_layer >= (int)ctx->hidden_states_cache.size()) {
        fprintf(stderr, "%s: layer %d out of range [0, %zu)\n",
            __func__, layer, ctx->hidden_states_cache.size());
        return nullptr;
    }

    return ctx->hidden_states_cache[actual_layer];
}

//
// Dual encoder support
//

struct ggml_tensor * llama_text_encoder_concat_dual(
    struct ggml_context * gctx,
    const struct ggml_tensor * clip_l_hidden,
    const struct ggml_tensor * clip_g_hidden
) {
    if (!gctx || !clip_l_hidden || !clip_g_hidden) return nullptr;

    // GGML tensor layout (column-major like NumPy):
    // - ne[0] = hidden_size (inner dimension)
    // - ne[1] = seq_len (outer dimension)
    // clip_l_hidden: [768, seq_len] -> GGML shape (ne[0]=768, ne[1]=seq_len)
    // clip_g_hidden: [1280, seq_len] -> GGML shape (ne[0]=1280, ne[1]=seq_len)
    // Result: [2048, seq_len] (concatenated along dim 0)

    // Verify sequence lengths match (compare ne[1] which is seq_len)
    if (clip_l_hidden->ne[1] != clip_g_hidden->ne[1]) {
        fprintf(stderr, "%s: sequence length mismatch: %lld vs %lld\n",
            __func__, (long long)clip_l_hidden->ne[1], (long long)clip_g_hidden->ne[1]);
        return nullptr;
    }

    // GGML graph building functions don't modify tensor data
    struct ggml_tensor * l = const_cast<struct ggml_tensor *>(clip_l_hidden);
    struct ggml_tensor * g = const_cast<struct ggml_tensor *>(clip_g_hidden);

    // Concatenate along hidden dimension (dim 0 in GGML)
    if (l->data && g->data && l->type == GGML_TYPE_F32 && g->type == GGML_TYPE_F32) {
        auto * result = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, l->ne[0] + g->ne[0], l->ne[1]);
        for (int64_t t = 0; t < l->ne[1]; ++t) {
            auto * dst = (float *) result->data + t * result->ne[0];
            memcpy(dst, (const char *) l->data + t * l->nb[1], l->ne[0] * sizeof(float));
            memcpy(dst + l->ne[0], (const char *) g->data + t * g->nb[1], g->ne[0] * sizeof(float));
        }
        return result;
    }
    return ggml_concat(gctx, l, g, 0);
}

struct ggml_tensor * llama_text_encoder_concat_pooled(
    struct ggml_context * gctx,
    const struct ggml_tensor * clip_l_pooled,
    const struct ggml_tensor * clip_g_pooled
) {
    if (!gctx || !clip_l_pooled || !clip_g_pooled) return nullptr;

    // clip_l_pooled: [768]
    // clip_g_pooled: [1280]
    // Result: [2048]

    // GGML graph building functions don't modify tensor data
    struct ggml_tensor * l = const_cast<struct ggml_tensor *>(clip_l_pooled);
    struct ggml_tensor * g = const_cast<struct ggml_tensor *>(clip_g_pooled);

    return ggml_concat(gctx, l, g, 0);
}

//
// T5 adapter
//

struct llama_text_encoder_ctx * llama_text_encoder_create_t5_adapter(
    struct llama_model * t5_model,
    struct llama_context * t5_ctx
) {
    if (!t5_model || !t5_ctx) {
        fprintf(stderr, "%s: t5_model or t5_ctx is NULL\n", __func__);
        return nullptr;
    }

    struct llama_text_encoder_params params = llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_T5_XXL);

    struct llama_text_encoder_ctx * ctx = llama_text_encoder_create(params);
    if (!ctx) return nullptr;

    // Create T5 adapter
    ctx->t5 = new t5_adapter();
    ctx->t5->model = t5_model;
    ctx->t5->ctx = t5_ctx;
    ctx->t5->projection = nullptr;
    ctx->t5->is_decoder = false;

    // Initialize penultimate layer capture (disabled by default)
    ctx->t5->pen_capture.target_layer = -1;
    ctx->t5->pen_capture.n_embd = 0;
    ctx->t5->pen_capture.n_tokens = 0;
    ctx->t5->pen_capture.captured = false;
    ctx->t5->pen_capture.enabled = false;

    return ctx;
}

void llama_text_encoder_set_decoder_mode(
    struct llama_text_encoder_ctx * ctx,
    bool is_decoder
) {
    if (!ctx || !ctx->t5) {
        fprintf(stderr, "%s: not a T5 adapter context\n", __func__);
        return;
    }
    ctx->t5->is_decoder = is_decoder;
}

// Helper: install the combined eval callback if either capture mode is active
static void install_capture_callback(struct t5_adapter * t5) {
    t5->cap_ctx.pen = &t5->pen_capture;
    t5->cap_ctx.multi = &t5->multi_cap;

    bool need_cb = t5->pen_capture.enabled || t5->multi_cap.enabled;
    if (need_cb) {
        llama_set_eval_callback(t5->ctx, penultimate_layer_cb, &t5->cap_ctx);
    } else {
        llama_set_eval_callback(t5->ctx, nullptr, nullptr);
    }
}

void llama_text_encoder_set_penultimate_layer(
    struct llama_text_encoder_ctx * ctx,
    int target_layer
) {
    if (!ctx || !ctx->t5) {
        fprintf(stderr, "%s: not a T5 adapter context\n", __func__);
        return;
    }
    ctx->t5->pen_capture.target_layer = target_layer;
    ctx->t5->pen_capture.enabled = (target_layer >= 0);
    ctx->t5->pen_capture.captured = false;

    install_capture_callback(ctx->t5);

    fprintf(stderr, "%s: will capture layer %d output (penultimate layer extraction)\n",
        __func__, target_layer);
}

void llama_text_encoder_set_multi_layer_capture(
    struct llama_text_encoder_ctx * ctx,
    const int * layers,
    int n_layers
) {
    if (!ctx || !ctx->t5) {
        fprintf(stderr, "%s: not a T5 adapter context\n", __func__);
        return;
    }
    if (n_layers <= 0 || !layers) {
        ctx->t5->multi_cap.enabled = false;
        install_capture_callback(ctx->t5);
        return;
    }

    ctx->t5->multi_cap.enabled = true;
    ctx->t5->multi_cap.target_layers.assign(layers, layers + n_layers);
    ctx->t5->multi_cap.layer_data.resize(n_layers);
    ctx->t5->multi_cap.captured.assign(n_layers, false);
    ctx->t5->multi_cap.n_embd = 0;
    ctx->t5->multi_cap.n_tokens = 0;

    install_capture_callback(ctx->t5);

    fprintf(stderr, "%s: will capture %d layers [", __func__, n_layers);
    for (int i = 0; i < n_layers; i++) {
        fprintf(stderr, "%s%d", i > 0 ? ", " : "", layers[i]);
    }
    fprintf(stderr, "] for multi-layer extraction\n");
}

void llama_text_encoder_set_decoder_pad_token(
    struct llama_text_encoder_ctx * ctx,
    int pad_token_id
) {
    if (!ctx) return;
    ctx->decoder_pad_token_id = pad_token_id;
    if (pad_token_id >= 0) {
        fprintf(stderr, "%s: decoder pad token ID set to %d\n", __func__, pad_token_id);
    }
}

struct llama_text_encoder_output llama_text_encoder_encode_t5(
    struct llama_text_encoder_ctx * ctx,
    struct ggml_context * gctx,
    const int32_t * tokens,
    int n_tokens,
    int max_seq_len
) {
    struct llama_text_encoder_output output = {};
    output.last_hidden_state = nullptr;
    output.pooled_output = nullptr;
    output.hidden_states = nullptr;

    if (!ctx || !gctx || !tokens || n_tokens <= 0) {
        return output;
    }

    if (!ctx->t5) {
        fprintf(stderr, "%s: not a T5 adapter context\n", __func__);
        return output;
    }

    int actual_len = std::min(n_tokens, max_seq_len);
    if (actual_len <= 0) {
        return output;
    }

    // Create batch for encoder
    struct llama_batch batch = llama_batch_init(actual_len, 0, 1);
    batch.n_tokens = actual_len;
    for (int i = 0; i < actual_len; i++) {
        batch.token[i] = tokens[i];
        batch.pos[i] = i;
        batch.seq_id[i][0] = 0;
        batch.n_seq_id[i] = 1;
        batch.logits[i] = 1;  // Get embeddings for ALL tokens
    }

    // Reset capture state before forward pass
    if (ctx->t5->pen_capture.enabled) {
        ctx->t5->pen_capture.captured = false;
    }
    if (ctx->t5->multi_cap.enabled) {
        for (size_t i = 0; i < ctx->t5->multi_cap.captured.size(); i++) {
            ctx->t5->multi_cap.captured[i] = false;
        }
    }

    // Run forward pass: llama_encode for T5 encoder, llama_decode for decoder-only LLMs
    int ret;
    if (ctx->t5->is_decoder) {
        llama_memory_t mem = llama_get_memory(ctx->t5->ctx);
        if (mem) {
            llama_memory_clear(mem, false);
        }
        ret = llama_decode(ctx->t5->ctx, batch);
    } else {
        ret = llama_encode(ctx->t5->ctx, batch);
    }
    llama_batch_free(batch);
    if (ret < 0) {
        fprintf(stderr, "%s: text encoder forward pass failed: %d\n", __func__, ret);
        return output;
    }

    // Extract embeddings into caller's ggml context
    int n_embd = llama_model_n_embd(ctx->t5->model);  // 4096 for T5-XXL / Qwen3-8B

    // Multi-layer capture: concatenate hidden states from multiple layers
    // Klein: layers [9, 18, 27] → [12288, seq_len] where 12288 = 3 * 4096
    if (ctx->t5->multi_cap.enabled) {
        int n_layers = (int)ctx->t5->multi_cap.target_layers.size();
        bool all_captured = true;
        for (int i = 0; i < n_layers; i++) {
            if (!ctx->t5->multi_cap.captured[i]) {
                fprintf(stderr, "%s: WARNING: layer %d not captured\n",
                    __func__, ctx->t5->multi_cap.target_layers[i]);
                all_captured = false;
            }
        }

        if (all_captured && n_layers > 0) {
            int cap_embd = ctx->t5->multi_cap.n_embd;
            int cap_tokens = ctx->t5->multi_cap.n_tokens;
            int concat_embd = cap_embd * n_layers;  // e.g., 4096 * 3 = 12288
            int copy_tokens = std::min(actual_len, cap_tokens);

            struct ggml_tensor * result = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, concat_embd, copy_tokens);
            memset(result->data, 0, ggml_nbytes(result));

            // Concatenate along embedding dimension: for each token, stack layer outputs
            for (int t = 0; t < copy_tokens; t++) {
                for (int l = 0; l < n_layers; l++) {
                    memcpy((float *)result->data + t * concat_embd + l * cap_embd,
                           ctx->t5->multi_cap.layer_data[l].data() + t * cap_embd,
                           cap_embd * sizeof(float));
                }
            }

            fprintf(stderr, "%s: using multi-layer capture: %d layers × %d embd = %d concat_embd, %d tokens\n",
                __func__, n_layers, cap_embd, concat_embd, copy_tokens);

            output.last_hidden_state = result;
            return output;  // Skip normal embedding extraction
        }
        // Fall through to normal extraction if capture failed
        fprintf(stderr, "%s: WARNING: multi-layer capture incomplete, falling back to normal extraction\n", __func__);
    }

    struct ggml_tensor * result = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd, actual_len);

    // Use penultimate layer capture if available (Z-Image needs hidden_states[-2], no RMSNorm)
    if (ctx->t5->pen_capture.enabled && ctx->t5->pen_capture.captured) {
        int cap_embd = ctx->t5->pen_capture.n_embd;
        int cap_tokens = ctx->t5->pen_capture.n_tokens;
        if (cap_embd != n_embd) {
            fprintf(stderr, "%s: WARNING: captured embd dim %d != model embd dim %d\n",
                __func__, cap_embd, n_embd);
        }
        int copy_tokens = std::min(actual_len, cap_tokens);
        int copy_embd = std::min(n_embd, cap_embd);
        memset(result->data, 0, (size_t)n_embd * actual_len * sizeof(float));
        for (int i = 0; i < copy_tokens; i++) {
            memcpy((float *)result->data + i * n_embd,
                   ctx->t5->pen_capture.data.data() + i * cap_embd,
                   copy_embd * sizeof(float));
        }
        fprintf(stderr, "%s: using penultimate layer %d output (%d tokens, %d embd)\n",
            __func__, ctx->t5->pen_capture.target_layer, copy_tokens, copy_embd);
    } else {
        for (int i = 0; i < actual_len; i++) {
            float * emb = llama_get_embeddings_ith(ctx->t5->ctx, i);
            if (!emb) {
                fprintf(stderr, "%s: failed to get embedding for token %d\n", __func__, i);
                return output;
            }
            memcpy((float *)result->data + i * n_embd, emb, n_embd * sizeof(float));
        }
    }

    // Debug: print embedding stats
    if (getenv("LLAMA_DEBUG_DIFFUSION")) {
        float * data = (float *)result->data;
        int64_t total = (int64_t)n_embd * actual_len;
        float mn = data[0], mx = data[0];
        double sum = 0, ssq = 0;
        int n_zero = 0;
        for (int64_t j = 0; j < total; j++) {
            if (data[j] < mn) mn = data[j];
            if (data[j] > mx) mx = data[j];
            sum += data[j];
            ssq += (double)data[j] * (double)data[j];
            if (data[j] == 0.0f) n_zero++;
        }
        float mean = (float)(sum / total);
        float std = (float)sqrt(ssq / total - (double)mean * (double)mean);
        fprintf(stderr, "%s: embedding stats [%d, %d]: min=%.4f max=%.4f mean=%.6f std=%.4f zeros=%d/%lld\n",
            __func__, n_embd, actual_len, mn, mx, mean, std, n_zero, (long long)total);
        // Print first 8 values
        fprintf(stderr, "%s: first vals: [%.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f]\n",
            __func__, data[0], data[1], data[2], data[3], data[4], data[5], data[6], data[7]);
    }

    output.last_hidden_state = result;  // [n_embd, n_tokens]
    return output;
}

// See include/llama-text-encoder.h for the contract.
//
// Why this exists rather than a caller-side decode loop: the 12-layer capture
// callback is installed on the T5 adapter's OWN context (install_capture_callback
// -> t5->ctx), so an image-bearing prompt decoded on any other context would
// silently produce no taps at all. The mixed sequence therefore has to be decoded
// here. Everything mtmd-specific -- bitmaps, the vision tower, chunking -- stays
// in the caller; this function only sees token runs and embedding runs.
struct llama_text_encoder_output llama_text_encoder_encode_t5_segments(
    struct llama_text_encoder_ctx * ctx,
    struct ggml_context * gctx,
    const struct llama_text_encoder_segment * segments,
    int n_segments,
    bool use_mrope
) {
    struct llama_text_encoder_output output = {};

    if (!ctx || !gctx || !segments || n_segments <= 0) {
        return output;
    }
    if (!ctx->t5) {
        fprintf(stderr, "%s: not a T5 adapter context\n", __func__);
        return output;
    }
    if (!ctx->t5->is_decoder) {
        fprintf(stderr, "%s: requires decoder mode\n", __func__);
        return output;
    }
    if (!ctx->t5->multi_cap.enabled) {
        fprintf(stderr, "%s: requires an enabled multi-layer capture\n", __func__);
        return output;
    }

    const int n_layers = (int)ctx->t5->multi_cap.target_layers.size();
    const int n_pos_per_embd = use_mrope ? 4 : 1;

    llama_memory_t mem = llama_get_memory(ctx->t5->ctx);
    if (mem) {
        llama_memory_clear(mem, false);
    }

    // Per-layer accumulator across segments. Each decode overwrites
    // multi_cap.layer_data with only that segment's rows, so the rows are
    // appended here as the segments are consumed.
    std::vector<std::vector<float>> acc((size_t)n_layers);
    int cap_embd = 0;
    int total_rows = 0;
    llama_pos n_past = 0;

    for (int si = 0; si < n_segments; si++) {
        const struct llama_text_encoder_segment & seg = segments[si];
        if (seg.n_tokens <= 0) continue;
        if ((seg.tokens == nullptr) == (seg.embd == nullptr)) {
            fprintf(stderr, "%s: segment %d must carry exactly one of tokens/embd\n", __func__, si);
            return output;
        }

        for (int i = 0; i < n_layers; i++) {
            ctx->t5->multi_cap.captured[(size_t)i] = false;
        }

        int ret = 0;
        if (seg.tokens) {
            // Token run: 1-D positions; the graph replicates them across the three
            // M-RoPE axes (llm_graph_input_pos::set_input).
            struct llama_batch batch = llama_batch_init(seg.n_tokens, 0, 1);
            batch.n_tokens = seg.n_tokens;
            for (int i = 0; i < seg.n_tokens; i++) {
                batch.token[i]     = seg.tokens[i];
                batch.pos[i]       = n_past + (llama_pos)i;
                batch.n_seq_id[i]  = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i]    = 1;
            }
            ret = llama_decode(ctx->t5->ctx, batch);
            llama_batch_free(batch);
        } else {
            // Embedding run: the caller owns the buffer; build the batch by hand
            // because llama_batch_init allocates a token array we must not use.
            std::vector<llama_pos>      pos((size_t)seg.n_tokens * n_pos_per_embd, 0);
            std::vector<int32_t>             n_seq_id((size_t)seg.n_tokens, 1);
            std::vector<llama_seq_id>   seq_id_0(1, 0);
            std::vector<llama_seq_id *> seq_ids((size_t)seg.n_tokens, seq_id_0.data());
            std::vector<int8_t>              logits((size_t)seg.n_tokens, 1);

            if (use_mrope && seg.grid_nx > 0 && seg.grid_ny > 0) {
                // 2-D M-RoPE, identical to mtmd_helper's set_position_mrope_2d:
                // axis 0 stays at the block's start position, axes 1/2 carry the
                // row/column index. The next segment then starts at
                // n_past + max(nx, ny), which is what HF's rope index builder does.
                for (int y = 0; y < seg.grid_ny; y++) {
                    for (int x = 0; x < seg.grid_nx; x++) {
                        const int i = y * seg.grid_nx + x;
                        if (i >= seg.n_tokens) break;
                        pos[(size_t)i]                                 = n_past;
                        pos[(size_t)i + seg.n_tokens]                  = n_past + y;
                        pos[(size_t)i + (size_t)seg.n_tokens * 2]      = n_past + x;
                        pos[(size_t)i + (size_t)seg.n_tokens * 3]      = 0;
                    }
                }
            } else {
                for (int i = 0; i < seg.n_tokens; i++) {
                    for (int d = 0; d < n_pos_per_embd; d++) {
                        pos[(size_t)i + (size_t)seg.n_tokens * d] =
                            (d == 3) ? 0 : n_past + (llama_pos)i;
                    }
                }
            }

            struct llama_batch batch = {
                /*n_tokens =*/ seg.n_tokens,
                /*tokens   =*/ nullptr,
                /*embd     =*/ const_cast<float *>(seg.embd),
                /*pos      =*/ pos.data(),
                /*n_seq_id =*/ n_seq_id.data(),
                /*seq_id   =*/ seq_ids.data(),
                /*logits   =*/ logits.data(),
            };

            if (seg.non_causal) {
                llama_set_causal_attn(ctx->t5->ctx, false);
            }
            ret = llama_decode(ctx->t5->ctx, batch);
            if (seg.non_causal) {
                llama_set_causal_attn(ctx->t5->ctx, true);
            }
        }

        if (ret != 0) {
            fprintf(stderr, "%s: decode of segment %d (%d rows) failed: %d\n",
                __func__, si, seg.n_tokens, ret);
            return output;
        }

        // A segment split across ubatches would fire the capture callback more
        // than once, and the `!captured[i]` guard keeps only the FIRST fire --
        // i.e. the tail rows would be silently missing. Refuse instead.
        for (int i = 0; i < n_layers; i++) {
            if (!ctx->t5->multi_cap.captured[(size_t)i]) {
                fprintf(stderr, "%s: layer %d not captured on segment %d\n",
                    __func__, ctx->t5->multi_cap.target_layers[(size_t)i], si);
                return output;
            }
        }
        if (ctx->t5->multi_cap.n_tokens != seg.n_tokens) {
            fprintf(stderr, "%s: segment %d captured %d rows, expected %d "
                            "(raise n_ubatch: the segment must fit in one ubatch)\n",
                __func__, si, ctx->t5->multi_cap.n_tokens, seg.n_tokens);
            return output;
        }
        if (cap_embd == 0) {
            cap_embd = ctx->t5->multi_cap.n_embd;
        } else if (cap_embd != ctx->t5->multi_cap.n_embd) {
            fprintf(stderr, "%s: segment %d captured width %d, expected %d\n",
                __func__, si, ctx->t5->multi_cap.n_embd, cap_embd);
            return output;
        }

        for (int i = 0; i < n_layers; i++) {
            const std::vector<float> & src = ctx->t5->multi_cap.layer_data[(size_t)i];
            acc[(size_t)i].insert(acc[(size_t)i].end(), src.begin(),
                                  src.begin() + (size_t)seg.n_tokens * cap_embd);
        }
        total_rows += seg.n_tokens;
        n_past += (llama_pos)(seg.n_pos > 0 ? seg.n_pos : seg.n_tokens);
    }

    if (total_rows <= 0 || cap_embd <= 0) {
        fprintf(stderr, "%s: no rows captured\n", __func__);
        return output;
    }

    const int concat_embd = cap_embd * n_layers;
    struct ggml_tensor * result = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, concat_embd, total_rows);
    for (int t = 0; t < total_rows; t++) {
        for (int l = 0; l < n_layers; l++) {
            memcpy((float *)result->data + (size_t)t * concat_embd + (size_t)l * cap_embd,
                   acc[(size_t)l].data() + (size_t)t * cap_embd,
                   (size_t)cap_embd * sizeof(float));
        }
    }

    fprintf(stderr, "%s: %d segments -> %d rows x %d (%d layers x %d), %d positions\n",
        __func__, n_segments, total_rows, concat_embd, n_layers, cap_embd, (int)n_past);

    output.last_hidden_state = result;
    return output;
}

// The underlying llama_model of a T5 adapter, or NULL when this is not
// one. Exposed because a caller that must build its OWN token sequence -- as
// CogVideoX does, padding to exactly 226 with <pad> so T5 runs over the pads --
// needs the vocabulary, and `encode_text`'s 512-token fixed path cannot express
// that.
struct llama_model * llama_text_encoder_get_t5_model(
        struct llama_text_encoder_ctx * ctx) {
    return (ctx && ctx->t5) ? ctx->t5->model : nullptr;
}

// The T5 adapter's underlying llama_context (see the header): callers that
// must size a sequence against the context's capacity need it.
struct llama_context * llama_text_encoder_get_t5_context(
        struct llama_text_encoder_ctx * ctx) {
    return (ctx && ctx->t5) ? ctx->t5->ctx : nullptr;
}

bool llama_text_encoder_is_t5(const struct llama_text_encoder_ctx * ctx) {
    return ctx && ctx->t5 != nullptr;
}

struct llama_text_encoder_output llama_text_encoder_encode_text(
    struct llama_text_encoder_ctx * ctx,
    struct ggml_context * gctx,
    const char * text
) {
    struct llama_text_encoder_output output = {};
    if (!ctx || !gctx || !text) {
        return output;
    }

    if (!ctx->t5 || !ctx->t5->model) {
        fprintf(stderr, "%s: only T5 encoders support text input (CLIP uses pre-tokenized input)\n", __func__);
        return output;
    }

    // Tokenize using T5's embedded SentencePiece vocab
    // For decoder-only models (Qwen3 in Z-Image), parse_special=true to handle chat template tokens
    const struct llama_vocab * vocab = llama_model_get_vocab(ctx->t5->model);
    const int max_seq_len = 512;
    std::vector<int32_t> tokens(max_seq_len);
    bool parse_special = ctx->t5->is_decoder;
    int32_t n_tokens = llama_tokenize(vocab, text, (int32_t)strlen(text),
        tokens.data(), (int32_t)tokens.size(), true, parse_special);

    if (n_tokens < 0) {
        fprintf(stderr, "%s: tokenization failed for text: '%.50s...'\n", __func__, text);
        return output;
    }

    // Pre-pad token sequence before encoding.
    // For decoder models (Qwen3-8B in Klein): pad with decoder_pad_token_id (151643 = <|endoftext|>).
    // BFL/iris.c pad INPUT TOKENS to 512 before model inference. For causal decoders,
    // pad positions get meaningful hidden states (they attend to all preceding real tokens
    // via causal attention), unlike zero-padding OUTPUT embeddings which contributes nothing.
    // For T5 encoder models: pad with 0 (<pad>) when pad_to_max_seq is enabled (sd.cpp compat).
    int32_t encode_len = n_tokens;
    if (ctx->t5 && ctx->t5->is_decoder && ctx->decoder_pad_token_id >= 0 &&
        ctx->t5->multi_cap.enabled && n_tokens < max_seq_len) {
        // Decoder model with multi-layer capture (Klein): pre-pad to max_seq_len
        for (int32_t i = n_tokens; i < max_seq_len; i++) {
            tokens[i] = (int32_t)ctx->decoder_pad_token_id;
        }
        encode_len = max_seq_len;
        fprintf(stderr, "%s: pre-padded %d tokens to %d with pad_id=%d (decoder multi-layer mode)\n",
            __func__, n_tokens, encode_len, ctx->decoder_pad_token_id);
    } else if (ctx->pad_to_max_seq && n_tokens < max_seq_len) {
        // T5 encoder: pad with <pad> token (0)
        const int32_t pad_token_id = 0;
        for (int32_t i = n_tokens; i < max_seq_len; i++) {
            tokens[i] = pad_token_id;
        }
        encode_len = max_seq_len;
    }

    return llama_text_encoder_encode_t5(ctx, gctx, tokens.data(), encode_len, max_seq_len);
}

int llama_text_encoder_get_num_tensors(const struct llama_text_encoder_ctx * ctx) {
    if (!ctx) return 0;
    return (int)ctx->tensors.size();
}

void llama_text_encoder_get_all_tensors(
    const struct llama_text_encoder_ctx * ctx,
    const char ** names,
    struct ggml_tensor ** tensors
) {
    if (!ctx || !names || !tensors) return;
    int i = 0;
    for (const auto & pair : ctx->tensors) {
        names[i] = pair.first.c_str();
        tensors[i] = pair.second;
        i++;
    }
}
