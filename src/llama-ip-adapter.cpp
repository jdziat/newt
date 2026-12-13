// Llama IP-Adapter Implementation
//
// IP-Adapter enables image-conditioned generation by injecting CLIP image features
// into cross-attention layers of the denoising model (UNet or DiT).
//
// Architecture (decoupled cross-attention):
//   text_attn = CrossAttention(Q_spatial, K_text, V_text)       // existing
//   ip_attn   = CrossAttention(Q_spatial, K_ip, V_ip)           // new
//   output    = text_attn + ip_scale * ip_attn                   // combined
//   output    = to_out(output)                                   // shared output projection
//
// Components:
//   1. Image projection MLP: CLIP embedding -> cross-attention token space
//      fc1 -> GELU -> fc2 -> reshape -> LayerNorm
//   2. Per-layer to_k_ip/to_v_ip: project image tokens to K,V for each cross-attn layer
//
// References:
//   - https://github.com/tencent-ailab/IP-Adapter
//   - https://arxiv.org/abs/2308.06721

#include "llama-ip-adapter.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

// =============================================================================
// Internal Structures
// =============================================================================

// Per-layer IP-Adapter cross-attention weights
struct ip_adapter_layer {
    struct ggml_tensor * to_k_ip;       // [cross_attn_dim, cross_attn_dim]
    struct ggml_tensor * to_k_ip_bias;  // [cross_attn_dim] (optional)
    struct ggml_tensor * to_v_ip;       // [cross_attn_dim, cross_attn_dim]
    struct ggml_tensor * to_v_ip_bias;  // [cross_attn_dim] (optional)
};

// Image projection: MLP (standard IP-Adapter)
struct ip_adapter_image_proj {
    struct ggml_tensor * fc1;           // [hidden_dim, clip_embed_dim]
    struct ggml_tensor * fc1_bias;      // [hidden_dim]
    struct ggml_tensor * fc2;           // [cross_attn_dim * n_tokens, hidden_dim]
    struct ggml_tensor * fc2_bias;      // [cross_attn_dim * n_tokens]
    struct ggml_tensor * norm;          // [cross_attn_dim] LayerNorm weight
    struct ggml_tensor * norm_bias;     // [cross_attn_dim] LayerNorm bias
};

struct llama_ip_adapter_ctx {
    enum llama_ip_adapter_type type;

    int n_layers;           // Number of cross-attention layers with IP-Adapter
    int n_image_tokens;     // Number of image tokens (4 for standard, 16 for Plus)
    int clip_embed_dim;     // CLIP image embedding dimension (1024 for ViT-H, 1280 for ViT-bigG)
    int cross_attn_dim;     // Cross-attention dimension of target model (768 for SD1.5, 2048 for SDXL)

    ip_adapter_image_proj image_proj;
    std::vector<ip_adapter_layer> layers;

    // Backend and tensor storage
    struct ggml_context * ctx_data;     // Holds tensor metadata + data pointers
    ggml_backend_t backend;             // CPU backend for compute
    ggml_backend_buffer_t buf;          // Backend buffer holding tensor data

    float scale;  // Default scale (0-1, typically 0.6-0.8)
};

// =============================================================================
// Helper Functions
// =============================================================================

static struct ggml_tensor * ip_linear(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * weight,
    struct ggml_tensor * bias
) {
    struct ggml_tensor * out = ggml_mul_mat(ctx, weight, x);
    if (bias) {
        out = ggml_add(ctx, out, bias);
    }
    return out;
}

// =============================================================================
// API Implementation: Info & Getters
// =============================================================================

const char * llama_ip_adapter_type_name(enum llama_ip_adapter_type type) {
    switch (type) {
        case LLAMA_IP_ADAPTER_SD15:      return "IP-Adapter SD1.5";
        case LLAMA_IP_ADAPTER_SD15_PLUS: return "IP-Adapter Plus SD1.5";
        case LLAMA_IP_ADAPTER_SDXL:      return "IP-Adapter SDXL";
        case LLAMA_IP_ADAPTER_SDXL_PLUS: return "IP-Adapter Plus SDXL";
        case LLAMA_IP_ADAPTER_FLUX:      return "IP-Adapter FLUX";
        default:                               return "IP-Adapter Unknown";
    }
}

enum llama_ip_adapter_type llama_ip_adapter_get_type(
    const struct llama_ip_adapter_ctx * ctx
) {
    return ctx ? ctx->type : LLAMA_IP_ADAPTER_UNKNOWN;
}

int llama_ip_adapter_get_n_layers(const struct llama_ip_adapter_ctx * ctx) {
    return ctx ? ctx->n_layers : 0;
}

int llama_ip_adapter_get_n_image_tokens(const struct llama_ip_adapter_ctx * ctx) {
    return ctx ? ctx->n_image_tokens : 0;
}

int llama_ip_adapter_get_cross_attn_dim(const struct llama_ip_adapter_ctx * ctx) {
    return ctx ? ctx->cross_attn_dim : 0;
}

void llama_ip_adapter_set_scale(struct llama_ip_adapter_ctx * ctx, float scale) {
    if (ctx) {
        ctx->scale = scale;
    }
}

float llama_ip_adapter_get_scale(const struct llama_ip_adapter_ctx * ctx) {
    return ctx ? ctx->scale : 0.0f;
}

// =============================================================================
// Loading from GGUF
// =============================================================================

struct llama_ip_adapter_ctx * llama_ip_adapter_load(const char * path) {
    if (!path) {
        return nullptr;
    }

    fprintf(stderr, "%s: loading IP-Adapter from '%s'\n", __func__, path);

    // Step 1: Open GGUF with meta-only context (shapes only, no data allocation)
    struct ggml_context * meta_ctx = nullptr;
    struct gguf_init_params gguf_params = {
        /*.no_alloc = */ true,
        /*.ctx      = */ &meta_ctx,
    };

    struct gguf_context * gguf_ctx = gguf_init_from_file(path, gguf_params);
    if (!gguf_ctx) {
        fprintf(stderr, "%s: failed to open GGUF file '%s'\n", __func__, path);
        return nullptr;
    }

    auto * ctx = new llama_ip_adapter_ctx();
    ctx->scale = 0.6f;
    ctx->type = LLAMA_IP_ADAPTER_UNKNOWN;
    ctx->ctx_data = nullptr;
    ctx->backend = nullptr;
    ctx->buf = nullptr;

    // Read metadata
    int idx;

    idx = gguf_find_key(gguf_ctx, "ip_adapter.type");
    if (idx >= 0) {
        const char * type_str = gguf_get_val_str(gguf_ctx, idx);
        if      (strcmp(type_str, "sd15") == 0)       ctx->type = LLAMA_IP_ADAPTER_SD15;
        else if (strcmp(type_str, "sd15_plus") == 0)   ctx->type = LLAMA_IP_ADAPTER_SD15_PLUS;
        else if (strcmp(type_str, "sdxl") == 0)        ctx->type = LLAMA_IP_ADAPTER_SDXL;
        else if (strcmp(type_str, "sdxl_plus") == 0)   ctx->type = LLAMA_IP_ADAPTER_SDXL_PLUS;
        else if (strcmp(type_str, "flux") == 0)        ctx->type = LLAMA_IP_ADAPTER_FLUX;
    }

    idx = gguf_find_key(gguf_ctx, "ip_adapter.n_layers");
    ctx->n_layers = (idx >= 0) ? (int)gguf_get_val_u32(gguf_ctx, idx) : 0;

    idx = gguf_find_key(gguf_ctx, "ip_adapter.n_image_tokens");
    ctx->n_image_tokens = (idx >= 0) ? (int)gguf_get_val_u32(gguf_ctx, idx) : 4;

    idx = gguf_find_key(gguf_ctx, "ip_adapter.clip_embed_dim");
    ctx->clip_embed_dim = (idx >= 0) ? (int)gguf_get_val_u32(gguf_ctx, idx) : 1024;

    idx = gguf_find_key(gguf_ctx, "ip_adapter.cross_attn_dim");
    ctx->cross_attn_dim = (idx >= 0) ? (int)gguf_get_val_u32(gguf_ctx, idx) : 768;

    idx = gguf_find_key(gguf_ctx, "ip_adapter.scale");
    if (idx >= 0) {
        ctx->scale = gguf_get_val_f32(gguf_ctx, idx);
    }

    // Step 2: Auto-detect n_layers from tensor names if not in metadata
    if (ctx->n_layers == 0) {
        int max_layer = -1;
        int64_t n_tensors_total = gguf_get_n_tensors(gguf_ctx);
        for (int64_t i = 0; i < n_tensors_total; i++) {
            const char * name = gguf_get_tensor_name(gguf_ctx, i);
            int layer_idx = -1;
            if (sscanf(name, "ip_adapter.layers.%d.", &layer_idx) == 1) {
                if (layer_idx > max_layer) {
                    max_layer = layer_idx;
                }
            }
        }
        if (max_layer >= 0) {
            ctx->n_layers = max_layer + 1;
        }
    }

    // Step 3: Create ggml context for tensor data (no_alloc — backend will allocate)
    int64_t n_tensors = gguf_get_n_tensors(gguf_ctx);
    size_t ctx_size = ggml_tensor_overhead() * (size_t)n_tensors + 1024;
    struct ggml_init_params init_params = {
        /*.mem_size   = */ ctx_size,
        /*.mem_buffer = */ nullptr,
        /*.no_alloc   = */ true,
    };
    ctx->ctx_data = ggml_init(init_params);
    if (!ctx->ctx_data) {
        fprintf(stderr, "%s: failed to create ggml context\n", __func__);
        gguf_free(gguf_ctx);
        if (meta_ctx) {
            ggml_free(meta_ctx);
        }
        delete ctx;
        return nullptr;
    }

    // Step 4: Duplicate tensors from meta context into our data context
    for (int64_t i = 0; i < n_tensors; i++) {
        const char * name = gguf_get_tensor_name(gguf_ctx, i);
        struct ggml_tensor * meta_t = ggml_get_tensor(meta_ctx, name);
        if (!meta_t) {
            continue;
        }
        struct ggml_tensor * t = ggml_dup_tensor(ctx->ctx_data, meta_t);
        ggml_set_name(t, name);
    }

    // Step 5: Allocate backend buffer on CPU
    ctx->backend = ggml_backend_cpu_init();
    if (!ctx->backend) {
        fprintf(stderr, "%s: failed to create CPU backend\n", __func__);
        ggml_free(ctx->ctx_data);
        gguf_free(gguf_ctx);
        if (meta_ctx) {
            ggml_free(meta_ctx);
        }
        delete ctx;
        return nullptr;
    }

    ctx->buf = ggml_backend_alloc_ctx_tensors(ctx->ctx_data, ctx->backend);
    if (!ctx->buf) {
        fprintf(stderr, "%s: failed to allocate tensor buffer\n", __func__);
        ggml_backend_free(ctx->backend);
        ggml_free(ctx->ctx_data);
        gguf_free(gguf_ctx);
        if (meta_ctx) {
            ggml_free(meta_ctx);
        }
        delete ctx;
        return nullptr;
    }

    // Step 6: Load tensor data from GGUF file into backend buffer
    FILE * f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "%s: failed to open file for reading tensor data\n", __func__);
        ggml_backend_buffer_free(ctx->buf);
        ggml_backend_free(ctx->backend);
        ggml_free(ctx->ctx_data);
        gguf_free(gguf_ctx);
        if (meta_ctx) {
            ggml_free(meta_ctx);
        }
        delete ctx;
        return nullptr;
    }

    size_t data_offset = gguf_get_data_offset(gguf_ctx);

    for (int64_t i = 0; i < n_tensors; i++) {
        const char * name = gguf_get_tensor_name(gguf_ctx, i);
        struct ggml_tensor * t = ggml_get_tensor(ctx->ctx_data, name);
        if (!t) {
            continue;
        }

        size_t offset = data_offset + gguf_get_tensor_offset(gguf_ctx, i);
        size_t nbytes = ggml_nbytes(t);

        std::vector<uint8_t> read_buf(nbytes);
        fseek(f, (long)offset, SEEK_SET);
        if (fread(read_buf.data(), 1, nbytes, f) != nbytes) {
            fprintf(stderr, "%s: failed to read tensor '%s' (%zu bytes)\n", __func__, name, nbytes);
            continue;
        }
        ggml_backend_tensor_set(t, read_buf.data(), 0, nbytes);
    }

    fclose(f);

    // Step 7: Look up specific tensors by name
    auto get_tensor = [&](const char * name) -> struct ggml_tensor * {
        return ggml_get_tensor(ctx->ctx_data, name);
    };

    // Image projection MLP weights
    ctx->image_proj.fc1       = get_tensor("ip_adapter.image_proj.fc1.weight");
    ctx->image_proj.fc1_bias  = get_tensor("ip_adapter.image_proj.fc1.bias");
    ctx->image_proj.fc2       = get_tensor("ip_adapter.image_proj.fc2.weight");
    ctx->image_proj.fc2_bias  = get_tensor("ip_adapter.image_proj.fc2.bias");
    ctx->image_proj.norm      = get_tensor("ip_adapter.image_proj.norm.weight");
    ctx->image_proj.norm_bias = get_tensor("ip_adapter.image_proj.norm.bias");

    if (!ctx->image_proj.fc1) {
        fprintf(stderr, "%s: warning: image_proj.fc1 not found, projection may not work\n", __func__);
    }

    // Auto-detect dimensions from tensor shapes
    if (ctx->image_proj.fc1) {
        // fc1 weight: [hidden_dim, clip_embed_dim] — ne[1] is input dim
        ctx->clip_embed_dim = (int)ctx->image_proj.fc1->ne[1];
    }
    if (ctx->image_proj.fc2) {
        // fc2 weight: [cross_attn_dim * n_tokens, hidden_dim] — ne[0] is output dim
        int64_t fc2_out = ctx->image_proj.fc2->ne[0];
        if (ctx->n_image_tokens > 0 && fc2_out > 0) {
            ctx->cross_attn_dim = (int)(fc2_out / ctx->n_image_tokens);
        }
    }

    // Per-layer to_k_ip / to_v_ip weights
    ctx->layers.resize(ctx->n_layers);
    for (int i = 0; i < ctx->n_layers; i++) {
        char name[256];

        snprintf(name, sizeof(name), "ip_adapter.layers.%d.to_k_ip.weight", i);
        ctx->layers[i].to_k_ip = get_tensor(name);

        snprintf(name, sizeof(name), "ip_adapter.layers.%d.to_k_ip.bias", i);
        ctx->layers[i].to_k_ip_bias = get_tensor(name);

        snprintf(name, sizeof(name), "ip_adapter.layers.%d.to_v_ip.weight", i);
        ctx->layers[i].to_v_ip = get_tensor(name);

        snprintf(name, sizeof(name), "ip_adapter.layers.%d.to_v_ip.bias", i);
        ctx->layers[i].to_v_ip_bias = get_tensor(name);

        if (!ctx->layers[i].to_k_ip || !ctx->layers[i].to_v_ip) {
            fprintf(stderr, "%s: warning: layer %d missing to_k_ip or to_v_ip weights\n",
                __func__, i);
        }
    }

    // Override cross_attn_dim from first layer K projection (most reliable)
    if (ctx->n_layers > 0 && ctx->layers[0].to_k_ip) {
        ctx->cross_attn_dim = (int)ctx->layers[0].to_k_ip->ne[0];
    }

    // Auto-detect adapter type from dimensions
    if (ctx->type == LLAMA_IP_ADAPTER_UNKNOWN) {
        if (ctx->cross_attn_dim == 768) {
            ctx->type = LLAMA_IP_ADAPTER_SD15;
        } else if (ctx->cross_attn_dim == 2048) {
            ctx->type = LLAMA_IP_ADAPTER_SDXL;
        } else if (ctx->cross_attn_dim >= 3072) {
            ctx->type = LLAMA_IP_ADAPTER_FLUX;
        }
    }

    fprintf(stderr, "%s: loaded %s — %d layers, %d image tokens, "
        "clip_dim=%d, cross_attn_dim=%d, scale=%.2f\n",
        __func__, llama_ip_adapter_type_name(ctx->type),
        ctx->n_layers, ctx->n_image_tokens,
        ctx->clip_embed_dim, ctx->cross_attn_dim, ctx->scale);

    // Cleanup meta context and GGUF (tensor data lives in ctx_data + buf)
    gguf_free(gguf_ctx);
    if (meta_ctx) {
        ggml_free(meta_ctx);
    }

    return ctx;
}

void llama_ip_adapter_free(struct llama_ip_adapter_ctx * ctx) {
    if (!ctx) {
        return;
    }
    if (ctx->buf) {
        ggml_backend_buffer_free(ctx->buf);
    }
    if (ctx->backend) {
        ggml_backend_free(ctx->backend);
    }
    if (ctx->ctx_data) {
        ggml_free(ctx->ctx_data);
    }
    delete ctx;
}

// =============================================================================
// Feature Computation
// =============================================================================

struct llama_ip_adapter_features * llama_ip_adapter_compute(
    struct llama_ip_adapter_ctx * ctx,
    const float * image_embed_data,
    int embed_dim,
    int n_embed_tokens
) {
    if (!ctx || !image_embed_data) {
        return nullptr;
    }
    if (!ctx->image_proj.fc1) {
        fprintf(stderr, "%s: image projection weights not loaded\n", __func__);
        return nullptr;
    }
    if (embed_dim <= 0 || n_embed_tokens <= 0) {
        fprintf(stderr, "%s: invalid embedding dimensions: dim=%d, tokens=%d\n",
            __func__, embed_dim, n_embed_tokens);
        return nullptr;
    }

    // Build computation graph for: image_embed -> MLP -> per-layer K,V
    // Estimate tensor count: input + MLP ops + per-layer K,V outputs + intermediates
    int n_graph_tensors = 64 + ctx->n_layers * 4;
    size_t graph_ctx_size = ggml_tensor_overhead() * (size_t)n_graph_tensors + 2 * 1024 * 1024;
    struct ggml_init_params gparams = {
        /*.mem_size   = */ graph_ctx_size,
        /*.mem_buffer = */ nullptr,
        /*.no_alloc   = */ true,
    };
    struct ggml_context * gctx = ggml_init(gparams);
    if (!gctx) {
        fprintf(stderr, "%s: failed to create graph context\n", __func__);
        return nullptr;
    }

    struct ggml_cgraph * graph = ggml_new_graph_custom(gctx, 4096, false);

    // Input: CLIP image embedding [embed_dim, n_embed_tokens]
    struct ggml_tensor * input = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, embed_dim, n_embed_tokens);
    ggml_set_name(input, "ip_image_embed");
    ggml_set_input(input);

    // === Image projection MLP ===
    // fc1: [embed_dim] -> [hidden_dim], GELU activation
    struct ggml_tensor * x = ip_linear(gctx, input, ctx->image_proj.fc1, ctx->image_proj.fc1_bias);
    x = ggml_gelu(gctx, x);

    // fc2: [hidden_dim] -> [cross_attn_dim * n_image_tokens]
    x = ip_linear(gctx, x, ctx->image_proj.fc2, ctx->image_proj.fc2_bias);

    // Reshape to [cross_attn_dim, n_image_tokens]
    int64_t total_out = x->ne[0] * x->ne[1];
    int cross_dim = ctx->cross_attn_dim;
    int n_img_tokens = ctx->n_image_tokens;
    if (total_out == (int64_t)cross_dim * n_img_tokens) {
        x = ggml_reshape_2d(gctx, x, cross_dim, n_img_tokens);
    }

    // LayerNorm
    if (ctx->image_proj.norm) {
        x = ggml_norm(gctx, x, 1e-5f);
        struct ggml_tensor * nw = ctx->image_proj.norm;
        if (nw->type != GGML_TYPE_F32) {
            nw = ggml_cast(gctx, nw, GGML_TYPE_F32);
        }
        x = ggml_mul(gctx, x, nw);
        if (ctx->image_proj.norm_bias) {
            struct ggml_tensor * nb = ctx->image_proj.norm_bias;
            if (nb->type != GGML_TYPE_F32) {
                nb = ggml_cast(gctx, nb, GGML_TYPE_F32);
            }
            x = ggml_add(gctx, x, nb);
        }
    }

    // x is now the projected image embedding: [cross_attn_dim, n_image_tokens]

    // === Per-layer K,V projections ===
    std::vector<struct ggml_tensor *> k_outputs(ctx->n_layers, nullptr);
    std::vector<struct ggml_tensor *> v_outputs(ctx->n_layers, nullptr);

    for (int i = 0; i < ctx->n_layers; i++) {
        const auto & layer = ctx->layers[i];
        if (!layer.to_k_ip || !layer.to_v_ip) {
            continue;
        }

        k_outputs[i] = ip_linear(gctx, x, layer.to_k_ip, layer.to_k_ip_bias);
        v_outputs[i] = ip_linear(gctx, x, layer.to_v_ip, layer.to_v_ip_bias);

        ggml_set_output(k_outputs[i]);
        ggml_set_output(v_outputs[i]);

        char name[64];
        snprintf(name, sizeof(name), "ip_k_%d", i);
        ggml_set_name(k_outputs[i], name);
        snprintf(name, sizeof(name), "ip_v_%d", i);
        ggml_set_name(v_outputs[i], name);

        ggml_build_forward_expand(graph, k_outputs[i]);
        ggml_build_forward_expand(graph, v_outputs[i]);
    }

    // Allocate graph memory
    ggml_gallocr_t allocr = ggml_gallocr_new(
        ggml_backend_get_default_buffer_type(ctx->backend));
    if (!allocr) {
        fprintf(stderr, "%s: failed to create graph allocator\n", __func__);
        ggml_free(gctx);
        return nullptr;
    }

    if (!ggml_gallocr_reserve(allocr, graph)) {
        fprintf(stderr, "%s: failed to reserve graph memory\n", __func__);
        ggml_gallocr_free(allocr);
        ggml_free(gctx);
        return nullptr;
    }

    if (!ggml_gallocr_alloc_graph(allocr, graph)) {
        fprintf(stderr, "%s: failed to allocate graph\n", __func__);
        ggml_gallocr_free(allocr);
        ggml_free(gctx);
        return nullptr;
    }

    // Set input data
    size_t input_bytes = (size_t)embed_dim * n_embed_tokens * sizeof(float);
    ggml_backend_tensor_set(input, image_embed_data, 0, input_bytes);

    // Compute graph
    if (ggml_backend_graph_compute(ctx->backend, graph) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "%s: graph compute failed\n", __func__);
        ggml_gallocr_free(allocr);
        ggml_free(gctx);
        return nullptr;
    }

    // Extract results into features struct
    auto * features = new llama_ip_adapter_features();
    features->n_layers = ctx->n_layers;
    features->cross_attn_dim = ctx->cross_attn_dim;
    features->n_image_tokens = n_img_tokens;
    features->scale = ctx->scale;
    features->ip_keys_data = (float **)calloc(ctx->n_layers, sizeof(float *));
    features->ip_values_data = (float **)calloc(ctx->n_layers, sizeof(float *));

    for (int i = 0; i < ctx->n_layers; i++) {
        if (!k_outputs[i] || !v_outputs[i]) {
            continue;
        }
        size_t nbytes = ggml_nbytes(k_outputs[i]);
        features->ip_keys_data[i] = (float *)malloc(nbytes);
        features->ip_values_data[i] = (float *)malloc(nbytes);
        ggml_backend_tensor_get(k_outputs[i], features->ip_keys_data[i], 0, nbytes);
        ggml_backend_tensor_get(v_outputs[i], features->ip_values_data[i], 0, nbytes);
    }

    // Cleanup graph resources
    ggml_gallocr_free(allocr);
    ggml_free(gctx);

    fprintf(stderr, "%s: computed IP features for %d layers, %d image tokens, cross_dim=%d\n",
        __func__, ctx->n_layers, n_img_tokens, cross_dim);

    return features;
}

void llama_ip_adapter_features_free(struct llama_ip_adapter_features * features) {
    if (!features) {
        return;
    }
    if (features->ip_keys_data) {
        for (int i = 0; i < features->n_layers; i++) {
            free(features->ip_keys_data[i]);
        }
        free(features->ip_keys_data);
    }
    if (features->ip_values_data) {
        for (int i = 0; i < features->n_layers; i++) {
            free(features->ip_values_data[i]);
        }
        free(features->ip_values_data);
    }
    delete features;
}
