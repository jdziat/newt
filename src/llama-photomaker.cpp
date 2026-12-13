// PhotoMaker identity-preserving generation support for diffusion models
// Supports GGUF format with photomaker.* prefixed tensors
//
// PhotoMaker architecture:
// - ID Encoder: CLIP image encoder variant that extracts identity features
// - ID Embedder: Projects ID features to text embedding space
// - Fuser: Concatenates or blends ID embeddings with text embeddings
//
// Reference: https://github.com/TencentARC/PhotoMaker

#include "llama-photomaker.h"
#include "ggml.h"
#include "gguf.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <map>
#include <memory>

// Vision Transformer layer for ID encoder
struct llama_photomaker_vit_layer {
    std::string name;

    // Layer normalization
    struct ggml_tensor * ln1_weight;
    struct ggml_tensor * ln1_bias;
    struct ggml_tensor * ln2_weight;
    struct ggml_tensor * ln2_bias;

    // Self-attention
    struct ggml_tensor * attn_q_weight;
    struct ggml_tensor * attn_q_bias;
    struct ggml_tensor * attn_k_weight;
    struct ggml_tensor * attn_k_bias;
    struct ggml_tensor * attn_v_weight;
    struct ggml_tensor * attn_v_bias;
    struct ggml_tensor * attn_out_weight;
    struct ggml_tensor * attn_out_bias;

    // MLP
    struct ggml_tensor * mlp_fc1_weight;
    struct ggml_tensor * mlp_fc1_bias;
    struct ggml_tensor * mlp_fc2_weight;
    struct ggml_tensor * mlp_fc2_bias;
};

// Internal PhotoMaker context structure
struct llama_photomaker_ctx {
    std::string name;                                   // PhotoMaker adapter name
    enum llama_photomaker_type type;               // Version (V1 or V2)

    int num_id_tokens;                                  // Number of identity tokens (typically 4)
    int hidden_size;                                    // Text encoder hidden size (768 for SD1.5, 1280 for SDXL)
    int vision_hidden_size;                             // Vision encoder hidden size
    int image_size;                                     // Input image size (typically 224)
    int patch_size;                                     // Patch size (typically 14 or 16)
    int num_heads;                                      // Number of attention heads
    int num_layers;                                     // Number of ViT layers

    // ID Encoder (CLIP-based vision transformer)
    struct ggml_tensor * patch_embed_weight;            // Patch embedding convolution
    struct ggml_tensor * patch_embed_bias;
    struct ggml_tensor * pos_embed;                     // Positional embeddings
    struct ggml_tensor * cls_token;                     // CLS token
    struct ggml_tensor * ln_pre_weight;                 // Pre-transformer layer norm
    struct ggml_tensor * ln_pre_bias;
    std::vector<llama_photomaker_vit_layer> vit_layers;  // ViT layers
    struct ggml_tensor * ln_post_weight;                // Post-transformer layer norm
    struct ggml_tensor * ln_post_bias;
    struct ggml_tensor * id_encoder_proj_weight;        // Final projection to ID space
    struct ggml_tensor * id_encoder_proj_bias;

    // ID Embedder (projects ID features to text embedding space)
    struct ggml_tensor * id_embed_proj_weight;
    struct ggml_tensor * id_embed_proj_bias;

    // Fuser MLP (for blending ID and text embeddings)
    struct ggml_tensor * fuse_mlp1_weight;
    struct ggml_tensor * fuse_mlp1_bias;
    struct ggml_tensor * fuse_mlp2_weight;
    struct ggml_tensor * fuse_mlp2_bias;

    // GGML context for tensor storage
    struct ggml_context * ggml_ctx;

    // Raw buffer for tensor data
    std::vector<uint8_t> buffer;
};

// Static type name lookup table
static const char * photomaker_type_names[] = {
    "v1",
    "v2",
    "unknown",
};

// Helper: detect PhotoMaker type from model name or metadata
static enum llama_photomaker_type detect_photomaker_type(const std::string & name) {
    std::string lower_name = name;
    for (auto & c : lower_name) {
        c = (char)tolower((unsigned char)c);
    }

    if (lower_name.find("v2") != std::string::npos ||
        lower_name.find("_v2") != std::string::npos ||
        lower_name.find("-v2") != std::string::npos) {
        return LLAMA_PHOTOMAKER_V2;
    }
    if (lower_name.find("v1") != std::string::npos ||
        lower_name.find("_v1") != std::string::npos ||
        lower_name.find("-v1") != std::string::npos ||
        lower_name.find("photomaker") != std::string::npos) {
        return LLAMA_PHOTOMAKER_V1;
    }

    return LLAMA_PHOTOMAKER_UNKNOWN;
}

// Helper: check if tensor name is a PhotoMaker tensor
static bool is_photomaker_tensor(const std::string & name) {
    return name.find("photomaker.") == 0 ||
           name.find("id_encoder.") == 0 ||
           name.find("id_embedder.") == 0 ||
           name.find("fuser.") == 0;
}

struct llama_photomaker_ctx * llama_photomaker_load(const char * path) {
    if (path == nullptr) {
        fprintf(stderr, "%s: error: path is null\n", __func__);
        return nullptr;
    }

    // Check if file exists
    FILE * f = fopen(path, "rb");
    if (f == nullptr) {
        fprintf(stderr, "%s: error: failed to open file '%s'\n", __func__, path);
        return nullptr;
    }
    fclose(f);

    // Initialize GGUF context
    struct gguf_init_params gguf_params = {
        /*.no_alloc = */ false,
        /*.ctx      = */ nullptr,
    };

    struct gguf_context * gguf_ctx = gguf_init_from_file(path, gguf_params);
    if (gguf_ctx == nullptr) {
        fprintf(stderr, "%s: error: failed to load GGUF file '%s'\n", __func__, path);
        return nullptr;
    }

    // Create PhotoMaker context
    auto * ctx = new llama_photomaker_ctx();

    // Set default values
    ctx->num_id_tokens = 4;       // Default: 4 identity tokens
    ctx->hidden_size = 768;       // Default: SD1.5 hidden size
    ctx->vision_hidden_size = 768;
    ctx->image_size = 224;
    ctx->patch_size = 14;
    ctx->num_heads = 12;
    ctx->num_layers = 12;

    // Extract PhotoMaker metadata from GGUF
    int64_t key_name = gguf_find_key(gguf_ctx, "photomaker.name");
    if (key_name >= 0) {
        ctx->name = gguf_get_val_str(gguf_ctx, key_name);
    } else {
        // Use filename as fallback name
        std::string filepath(path);
        size_t last_slash = filepath.find_last_of("/\\");
        size_t start = (last_slash == std::string::npos) ? 0 : last_slash + 1;
        size_t last_dot = filepath.find_last_of('.');
        if (last_dot != std::string::npos && last_dot > start) {
            ctx->name = filepath.substr(start, last_dot - start);
        } else {
            ctx->name = filepath.substr(start);
        }
    }

    // Try to get explicit type from metadata
    int64_t key_type = gguf_find_key(gguf_ctx, "photomaker.type");
    if (key_type >= 0) {
        const char * type_str = gguf_get_val_str(gguf_ctx, key_type);
        ctx->type = detect_photomaker_type(std::string(type_str));
    } else {
        // Infer type from name
        ctx->type = detect_photomaker_type(ctx->name);
    }

    // Get num_id_tokens from metadata if available
    int64_t key_num_id_tokens = gguf_find_key(gguf_ctx, "photomaker.num_id_tokens");
    if (key_num_id_tokens >= 0) {
        ctx->num_id_tokens = (int)gguf_get_val_u32(gguf_ctx, key_num_id_tokens);
    }

    // Get hidden_size from metadata if available
    int64_t key_hidden_size = gguf_find_key(gguf_ctx, "photomaker.hidden_size");
    if (key_hidden_size >= 0) {
        ctx->hidden_size = (int)gguf_get_val_u32(gguf_ctx, key_hidden_size);
    }

    // Get vision_hidden_size from metadata if available
    int64_t key_vision_hidden_size = gguf_find_key(gguf_ctx, "photomaker.vision_hidden_size");
    if (key_vision_hidden_size >= 0) {
        ctx->vision_hidden_size = (int)gguf_get_val_u32(gguf_ctx, key_vision_hidden_size);
    }

    // Get image_size from metadata if available
    int64_t key_image_size = gguf_find_key(gguf_ctx, "photomaker.image_size");
    if (key_image_size >= 0) {
        ctx->image_size = (int)gguf_get_val_u32(gguf_ctx, key_image_size);
    }

    // Get num_layers from metadata if available
    int64_t key_num_layers = gguf_find_key(gguf_ctx, "photomaker.num_layers");
    if (key_num_layers >= 0) {
        ctx->num_layers = (int)gguf_get_val_u32(gguf_ctx, key_num_layers);
    }

    // Collect PhotoMaker tensors
    int64_t n_tensors = gguf_get_n_tensors(gguf_ctx);
    int photomaker_tensor_count = 0;

    for (int64_t i = 0; i < n_tensors; i++) {
        const char * name = gguf_get_tensor_name(gguf_ctx, i);
        std::string name_str(name);

        if (is_photomaker_tensor(name_str)) {
            photomaker_tensor_count++;
        }
    }

    // Create GGML context for tensor storage
    size_t ctx_size = ggml_tensor_overhead() * (size_t)n_tensors + 1024;
    struct ggml_init_params params = {
        /*.mem_size   = */ ctx_size,
        /*.mem_buffer = */ nullptr,
        /*.no_alloc   = */ true,
    };
    ctx->ggml_ctx = ggml_init(params);

    if (ctx->ggml_ctx == nullptr) {
        fprintf(stderr, "%s: error: failed to create GGML context\n", __func__);
        gguf_free(gguf_ctx);
        delete ctx;
        return nullptr;
    }

    // Reserve space for ViT layers
    if (ctx->num_layers > 0) {
        ctx->vit_layers.reserve((size_t)ctx->num_layers);
    }

    printf("%s: loaded PhotoMaker '%s' type=%s with %d tensors, %d id_tokens, hidden_size=%d\n",
           __func__, ctx->name.c_str(), llama_photomaker_type_name(ctx->type),
           photomaker_tensor_count, ctx->num_id_tokens, ctx->hidden_size);

    gguf_free(gguf_ctx);
    return ctx;
}

void llama_photomaker_free(struct llama_photomaker_ctx * ctx) {
    if (ctx == nullptr) {
        return;
    }

    if (ctx->ggml_ctx != nullptr) {
        ggml_free(ctx->ggml_ctx);
    }

    delete ctx;
}

enum llama_photomaker_type llama_photomaker_get_type(
        const struct llama_photomaker_ctx * ctx) {
    if (ctx == nullptr) {
        return LLAMA_PHOTOMAKER_UNKNOWN;
    }
    return ctx->type;
}

const char * llama_photomaker_type_name(enum llama_photomaker_type type) {
    if (type < 0 || type > LLAMA_PHOTOMAKER_UNKNOWN) {
        return "unknown";
    }
    return photomaker_type_names[type];
}

int llama_photomaker_get_num_id_tokens(const struct llama_photomaker_ctx * ctx) {
    if (ctx == nullptr) {
        return 0;
    }
    return ctx->num_id_tokens;
}

struct ggml_tensor * llama_photomaker_encode_id(
        struct llama_photomaker_ctx * ctx,
        struct ggml_context * gctx,
        struct ggml_tensor ** reference_images,
        int num_images) {

    // Validate inputs
    if (ctx == nullptr) {
        fprintf(stderr, "%s: error: context is null\n", __func__);
        return nullptr;
    }
    if (gctx == nullptr) {
        fprintf(stderr, "%s: error: ggml context is null\n", __func__);
        return nullptr;
    }
    if (reference_images == nullptr) {
        fprintf(stderr, "%s: error: reference_images is null\n", __func__);
        return nullptr;
    }
    if (num_images <= 0) {
        fprintf(stderr, "%s: error: num_images must be positive, got %d\n", __func__, num_images);
        return nullptr;
    }

    // Validate each reference image
    for (int i = 0; i < num_images; i++) {
        if (reference_images[i] == nullptr) {
            fprintf(stderr, "%s: error: reference_images[%d] is null\n", __func__, i);
            return nullptr;
        }

        // Check dimensions - expected [W, H, 3] or [W, H, C, B]
        int n_dims = ggml_n_dims(reference_images[i]);
        if (n_dims < 3 || n_dims > 4) {
            fprintf(stderr, "%s: error: reference_images[%d] has invalid dimensions (%d), expected 3 or 4\n",
                    __func__, i, n_dims);
            return nullptr;
        }
    }

    // Stub implementation - returns nullptr
    // Full implementation would:
    // 1. Preprocess images (resize, normalize)
    // 2. Extract patches and add positional embeddings
    // 3. Run through vision transformer layers
    // 4. Apply ID encoder projection
    // 5. Average features across multiple images
    // 6. Return [num_id_tokens, hidden_size] tensor

    fprintf(stderr, "%s: stub implementation - encode_id not yet implemented\n", __func__);

    return nullptr;
}

struct ggml_tensor * llama_photomaker_fuse_embeddings(
        struct llama_photomaker_ctx * ctx,
        struct ggml_context * gctx,
        struct ggml_tensor * text_embed,
        struct ggml_tensor * id_embed,
        float id_strength) {

    // Validate inputs
    if (ctx == nullptr) {
        fprintf(stderr, "%s: error: context is null\n", __func__);
        return nullptr;
    }
    if (gctx == nullptr) {
        fprintf(stderr, "%s: error: ggml context is null\n", __func__);
        return nullptr;
    }
    if (text_embed == nullptr) {
        fprintf(stderr, "%s: error: text_embed is null\n", __func__);
        return nullptr;
    }
    if (id_embed == nullptr) {
        fprintf(stderr, "%s: error: id_embed is null\n", __func__);
        return nullptr;
    }

    // Validate id_strength parameter
    if (id_strength < 0.0f || id_strength > 1.0f) {
        fprintf(stderr, "%s: warning: id_strength %.2f clamped to [0, 1]\n",
                __func__, id_strength);
        if (id_strength < 0.0f) id_strength = 0.0f;
        if (id_strength > 1.0f) id_strength = 1.0f;
    }

    // Validate text_embed dimensions
    // Expected: [seq_len, hidden_size] or [batch, seq_len, hidden_size]
    int text_n_dims = ggml_n_dims(text_embed);
    if (text_n_dims < 2 || text_n_dims > 3) {
        fprintf(stderr, "%s: error: text_embed has invalid dimensions (%d), expected 2 or 3\n",
                __func__, text_n_dims);
        return nullptr;
    }

    // Validate id_embed dimensions
    // Expected: [num_id_tokens, hidden_size]
    int id_n_dims = ggml_n_dims(id_embed);
    if (id_n_dims < 2 || id_n_dims > 3) {
        fprintf(stderr, "%s: error: id_embed has invalid dimensions (%d), expected 2 or 3\n",
                __func__, id_n_dims);
        return nullptr;
    }

    // Stub implementation - returns nullptr
    // Full implementation would:
    // 1. Find the placeholder token position in text_embed (e.g., "img" token)
    // 2. Apply fuser MLP to blend ID embeddings with text context
    // 3. Scale ID contribution by id_strength
    // 4. Concatenate or replace tokens to produce fused embedding
    // 5. Return [seq_len + num_id_tokens, hidden_size] or similar

    fprintf(stderr, "%s: stub implementation - fuse_embeddings not yet implemented\n", __func__);

    return nullptr;
}
