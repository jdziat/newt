// ControlNet implementation for Stable Diffusion 1.5
//
// Mirrors U-Net encoder architecture with zero convolutions.
// Produces 13 residuals (12 skip connections + 1 middle block) that
// are added to U-Net skip connections during the up pass.
//
// GGUF tensor naming: supports CompVis/sd.cpp naming convention
// with optional prefix stripping (controlnet.*, control_model.*)

#include "llama-controlnet.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267)
#endif

// Architecture constants (SD1.5 ControlNet)
static constexpr int CN_NUM_RESIDUALS = 13;  // 12 skip + 1 middle
static constexpr int CN_MAX_PERIOD    = 10000;
static constexpr float CN_EPS        = 1e-5f;
static constexpr int CN_N_GROUPS     = 32;

// SD1.5 ControlNet input block structure:
// Block 0:  conv_in (4→320)
// Block 1:  resnet(320→320) + transformer
// Block 2:  resnet(320→320) + transformer
// Block 3:  downsample(320→320, stride=2)
// Block 4:  resnet(320→640) + transformer
// Block 5:  resnet(640→640) + transformer
// Block 6:  downsample(640→640, stride=2)
// Block 7:  resnet(640→1280) + transformer
// Block 8:  resnet(1280→1280) + transformer
// Block 9:  downsample(1280→1280, stride=2)
// Block 10: resnet(1280→1280), no transformer
// Block 11: resnet(1280→1280), no transformer

// Input/output channels for each block
static const int cn_block_in_ch[]  = {4, 320, 320, 320, 320, 640, 640, 640, 1280, 1280, 1280, 1280};
static const int cn_block_out_ch[] = {320, 320, 320, 320, 640, 640, 640, 1280, 1280, 1280, 1280, 1280};
// Blocks with transformer attention
static const bool cn_has_transformer[] = {false, true, true, false, true, true, false, true, true, false, false, false};
// Blocks that are downsamples (stride-2 conv, no resnet)
static const bool cn_is_downsample[]   = {false, false, false, true, false, false, true, false, false, true, false, false};
// Number of attention heads per block (channels / head_dim=40 for SD1.5)
static const int cn_num_heads[]  = {0, 8, 8, 0, 16, 16, 0, 32, 32, 0, 0, 0};

// Hint block structure: 8 convolutions
// conv 0: 3→16,   k=3, s=1, p=1 + SiLU  (GGUF index 0)
// conv 1: 16→16,  k=3, s=1, p=1 + SiLU  (GGUF index 2)
// conv 2: 16→32,  k=3, s=2, p=1 + SiLU  (GGUF index 4)
// conv 3: 32→32,  k=3, s=1, p=1 + SiLU  (GGUF index 6)
// conv 4: 32→96,  k=3, s=2, p=1 + SiLU  (GGUF index 8)
// conv 5: 96→96,  k=3, s=1, p=1 + SiLU  (GGUF index 10)
// conv 6: 96→256, k=3, s=2, p=1 + SiLU  (GGUF index 12)
// conv 7: 256→320,k=3, s=1, p=1 NO SiLU (GGUF index 14)
static const int cn_hint_stride[] = {1, 1, 2, 1, 2, 1, 2, 1};

// Internal context
struct llama_controlnet_ctx {
    std::string name;
    enum llama_controlnet_type type;

    // All tensors by bare name (prefixes stripped)
    std::map<std::string, struct ggml_tensor *> tensors;

    // Architecture
    int model_channels;
    int head_dim;
    int context_dim;

    // GGML/backend
    struct ggml_context * ggml_ctx;
    ggml_backend_buffer_t buffer;
    ggml_backend_t backend;

    // Computed residuals
    int n_residuals;
    std::vector<std::vector<float>> residual_data;
    std::vector<std::array<int64_t, 4>> residual_shapes;
};

// Type name lookup
static const char * controlnet_type_names[] = {
    "canny", "depth", "pose", "normal", "mlsd",
    "scribble", "softedge", "seg", "tile", "unknown",
};

static enum llama_controlnet_type detect_controlnet_type(const std::string & name) {
    std::string lower = name;
    for (auto & c : lower) c = (char)tolower((unsigned char)c);

    if (lower.find("canny")    != std::string::npos) return LLAMA_CONTROLNET_CANNY;
    if (lower.find("depth")    != std::string::npos) return LLAMA_CONTROLNET_DEPTH;
    if (lower.find("pose")     != std::string::npos) return LLAMA_CONTROLNET_POSE;
    if (lower.find("normal")   != std::string::npos) return LLAMA_CONTROLNET_NORMAL;
    if (lower.find("mlsd")     != std::string::npos) return LLAMA_CONTROLNET_MLSD;
    if (lower.find("scribble") != std::string::npos) return LLAMA_CONTROLNET_SCRIBBLE;
    if (lower.find("softedge") != std::string::npos) return LLAMA_CONTROLNET_SOFTEDGE;
    if (lower.find("hed")      != std::string::npos) return LLAMA_CONTROLNET_SOFTEDGE;
    if (lower.find("seg")      != std::string::npos) return LLAMA_CONTROLNET_SEG;
    if (lower.find("tile")     != std::string::npos) return LLAMA_CONTROLNET_TILE;
    return LLAMA_CONTROLNET_UNKNOWN;
}

// Strip known prefixes from tensor names
static std::string strip_prefix(const std::string & name) {
    static const char * prefixes[] = {
        "controlnet.",
        "control_model.",
        "model.diffusion_model.",
        "diffusion.controlnet.",
    };
    for (const auto * p : prefixes) {
        size_t len = strlen(p);
        if (name.size() > len && name.compare(0, len, p) == 0) {
            return name.substr(len);
        }
    }
    return name;
}

//
// Graph building helpers
//

static struct ggml_tensor * cn_cast_f32(struct ggml_context * ctx, struct ggml_tensor * x) {
    if (!x) return nullptr;
    if (x->type == GGML_TYPE_F32) return x;
    return ggml_cast(ctx, x, GGML_TYPE_F32);
}

static struct ggml_tensor * cn_conv2d(struct ggml_context * ctx, struct ggml_tensor * x,
    struct ggml_tensor * weight, struct ggml_tensor * bias, int stride, int padding) {
    if (!weight) return x;
    x = ggml_conv_2d(ctx, cn_cast_f32(ctx, weight), x, stride, stride, padding, padding, 1, 1);
    if (bias) {
        struct ggml_tensor * b = ggml_reshape_4d(ctx, cn_cast_f32(ctx, bias), 1, 1, bias->ne[0], 1);
        x = ggml_add(ctx, x, b);
    }
    return x;
}

static struct ggml_tensor * cn_linear(struct ggml_context * ctx, struct ggml_tensor * x,
    struct ggml_tensor * weight, struct ggml_tensor * bias) {
    if (!weight) return x;
    x = ggml_mul_mat(ctx, cn_cast_f32(ctx, weight), x);
    if (bias) x = ggml_add(ctx, x, cn_cast_f32(ctx, bias));
    return x;
}

static struct ggml_tensor * cn_group_norm_silu(struct ggml_context * ctx, struct ggml_tensor * x,
    struct ggml_tensor * weight, struct ggml_tensor * bias, int n_groups, float eps) {
    x = ggml_group_norm(ctx, x, n_groups, eps);
    if (weight) {
        struct ggml_tensor * w = ggml_reshape_4d(ctx, cn_cast_f32(ctx, weight), 1, 1, weight->ne[0], 1);
        x = ggml_mul(ctx, x, w);
    }
    if (bias) {
        struct ggml_tensor * b = ggml_reshape_4d(ctx, cn_cast_f32(ctx, bias), 1, 1, bias->ne[0], 1);
        x = ggml_add(ctx, x, b);
    }
    return ggml_silu(ctx, x);
}

static struct ggml_tensor * cn_group_norm(struct ggml_context * ctx, struct ggml_tensor * x,
    struct ggml_tensor * weight, struct ggml_tensor * bias, int n_groups, float eps) {
    x = ggml_group_norm(ctx, x, n_groups, eps);
    if (weight) {
        struct ggml_tensor * w = ggml_reshape_4d(ctx, cn_cast_f32(ctx, weight), 1, 1, weight->ne[0], 1);
        x = ggml_mul(ctx, x, w);
    }
    if (bias) {
        struct ggml_tensor * b = ggml_reshape_4d(ctx, cn_cast_f32(ctx, bias), 1, 1, bias->ne[0], 1);
        x = ggml_add(ctx, x, b);
    }
    return x;
}

// Tensor lookup
static struct ggml_tensor * cn_get(const llama_controlnet_ctx * ctx, const std::string & name) {
    auto it = ctx->tensors.find(name);
    return (it != ctx->tensors.end()) ? it->second : nullptr;
}

// Build resnet block from tensor map
static struct ggml_tensor * cn_build_resnet(
    struct ggml_context * gctx, struct ggml_tensor * x, struct ggml_tensor * t_emb,
    const llama_controlnet_ctx * ctx, const std::string & p,
    int in_ch, int out_ch) {

    struct ggml_tensor * residual = x;
    int64_t batch = x->ne[3];

    // norm1 -> silu -> conv1
    x = cn_group_norm_silu(gctx, x, cn_get(ctx, p + ".in_layers.0.weight"),
        cn_get(ctx, p + ".in_layers.0.bias"), CN_N_GROUPS, CN_EPS);
    x = cn_conv2d(gctx, x, cn_get(ctx, p + ".in_layers.2.weight"),
        cn_get(ctx, p + ".in_layers.2.bias"), 1, 1);

    // Time embedding
    auto * tw = cn_get(ctx, p + ".emb_layers.1.weight");
    if (t_emb && tw) {
        struct ggml_tensor * t = ggml_silu(gctx, t_emb);
        t = cn_linear(gctx, t, tw, cn_get(ctx, p + ".emb_layers.1.bias"));
        t = ggml_reshape_4d(gctx, t, 1, 1, out_ch, batch);
        x = ggml_add(gctx, x, t);
    }

    // norm2 -> silu -> conv2
    x = cn_group_norm_silu(gctx, x, cn_get(ctx, p + ".out_layers.0.weight"),
        cn_get(ctx, p + ".out_layers.0.bias"), CN_N_GROUPS, CN_EPS);
    x = cn_conv2d(gctx, x, cn_get(ctx, p + ".out_layers.3.weight"),
        cn_get(ctx, p + ".out_layers.3.bias"), 1, 1);

    // Shortcut
    auto * skip_w = cn_get(ctx, p + ".skip_connection.weight");
    if (in_ch != out_ch && skip_w) {
        residual = cn_conv2d(gctx, residual, skip_w,
            cn_get(ctx, p + ".skip_connection.bias"), 1, 0);
    }

    return ggml_add(gctx, x, residual);
}

// Build self-attention
static struct ggml_tensor * cn_build_self_attn(
    struct ggml_context * gctx, struct ggml_tensor * x,
    const llama_controlnet_ctx * ctx, const std::string & p,
    int num_heads, int head_dim) {

    int64_t channels = x->ne[0];
    int64_t seq = x->ne[1];
    int64_t batch = x->ne[2];
    float scale = 1.0f / sqrtf((float)head_dim);

    struct ggml_tensor * q = cn_linear(gctx, x, cn_get(ctx, p + ".attn1.to_q.weight"), nullptr);
    struct ggml_tensor * k = cn_linear(gctx, x, cn_get(ctx, p + ".attn1.to_k.weight"), nullptr);
    struct ggml_tensor * v = cn_linear(gctx, x, cn_get(ctx, p + ".attn1.to_v.weight"), nullptr);

    q = ggml_reshape_4d(gctx, q, head_dim, num_heads, seq, batch);
    k = ggml_reshape_4d(gctx, k, head_dim, num_heads, seq, batch);
    v = ggml_reshape_4d(gctx, v, head_dim, num_heads, seq, batch);

    q = ggml_cont(gctx, ggml_permute(gctx, q, 0, 2, 1, 3));
    k = ggml_cont(gctx, ggml_permute(gctx, k, 0, 2, 1, 3));
    v = ggml_cont(gctx, ggml_permute(gctx, v, 0, 2, 1, 3));

    q = ggml_scale(gctx, q, scale);
    struct ggml_tensor * attn = ggml_mul_mat(gctx, k, q);
    attn = ggml_soft_max(gctx, attn);
    x = ggml_mul_mat(gctx, ggml_cont(gctx, ggml_transpose(gctx, v)), attn);

    x = ggml_cont(gctx, ggml_permute(gctx, x, 0, 2, 1, 3));
    x = ggml_reshape_3d(gctx, x, channels, seq, batch);

    x = cn_linear(gctx, x, cn_get(ctx, p + ".attn1.to_out.0.weight"),
        cn_get(ctx, p + ".attn1.to_out.0.bias"));
    return x;
}

// Build cross-attention
static struct ggml_tensor * cn_build_cross_attn(
    struct ggml_context * gctx, struct ggml_tensor * x, struct ggml_tensor * context,
    const llama_controlnet_ctx * ctx, const std::string & p,
    int num_heads, int head_dim) {

    int64_t channels = x->ne[0];
    int64_t seq_q = x->ne[1];
    int64_t batch = x->ne[2];
    int64_t seq_kv = context->ne[1];
    float scale = 1.0f / sqrtf((float)head_dim);

    struct ggml_tensor * q = cn_linear(gctx, x, cn_get(ctx, p + ".attn2.to_q.weight"), nullptr);
    struct ggml_tensor * k = cn_linear(gctx, context, cn_get(ctx, p + ".attn2.to_k.weight"), nullptr);
    struct ggml_tensor * v = cn_linear(gctx, context, cn_get(ctx, p + ".attn2.to_v.weight"), nullptr);

    q = ggml_reshape_4d(gctx, q, head_dim, num_heads, seq_q, batch);
    k = ggml_reshape_4d(gctx, k, head_dim, num_heads, seq_kv, batch);
    v = ggml_reshape_4d(gctx, v, head_dim, num_heads, seq_kv, batch);

    q = ggml_cont(gctx, ggml_permute(gctx, q, 0, 2, 1, 3));
    k = ggml_cont(gctx, ggml_permute(gctx, k, 0, 2, 1, 3));
    v = ggml_cont(gctx, ggml_permute(gctx, v, 0, 2, 1, 3));

    q = ggml_scale(gctx, q, scale);
    struct ggml_tensor * attn = ggml_mul_mat(gctx, k, q);
    attn = ggml_soft_max(gctx, attn);
    x = ggml_mul_mat(gctx, ggml_cont(gctx, ggml_transpose(gctx, v)), attn);

    x = ggml_cont(gctx, ggml_permute(gctx, x, 0, 2, 1, 3));
    x = ggml_reshape_3d(gctx, x, channels, seq_q, batch);

    x = cn_linear(gctx, x, cn_get(ctx, p + ".attn2.to_out.0.weight"),
        cn_get(ctx, p + ".attn2.to_out.0.bias"));
    return x;
}

// Build attention block (self-attn + cross-attn + FFN with LN and residuals)
static struct ggml_tensor * cn_build_attn_block(
    struct ggml_context * gctx, struct ggml_tensor * x, struct ggml_tensor * context,
    const llama_controlnet_ctx * ctx, const std::string & p,
    int num_heads, int head_dim) {

    // Self-attention
    struct ggml_tensor * r = x;
    x = ggml_norm(gctx, x, CN_EPS);
    auto * n1 = cn_get(ctx, p + ".norm1.weight");
    if (n1) x = ggml_mul(gctx, x, cn_cast_f32(gctx, n1));
    auto * n1b = cn_get(ctx, p + ".norm1.bias");
    if (n1b) x = ggml_add(gctx, x, cn_cast_f32(gctx, n1b));
    x = cn_build_self_attn(gctx, x, ctx, p, num_heads, head_dim);
    x = ggml_add(gctx, x, r);

    // Cross-attention
    r = x;
    x = ggml_norm(gctx, x, CN_EPS);
    auto * n2 = cn_get(ctx, p + ".norm2.weight");
    if (n2) x = ggml_mul(gctx, x, cn_cast_f32(gctx, n2));
    auto * n2b = cn_get(ctx, p + ".norm2.bias");
    if (n2b) x = ggml_add(gctx, x, cn_cast_f32(gctx, n2b));
    x = cn_build_cross_attn(gctx, x, context, ctx, p, num_heads, head_dim);
    x = ggml_add(gctx, x, r);

    // FFN
    r = x;
    x = ggml_norm(gctx, x, CN_EPS);
    auto * n3 = cn_get(ctx, p + ".norm3.weight");
    if (n3) x = ggml_mul(gctx, x, cn_cast_f32(gctx, n3));
    auto * n3b = cn_get(ctx, p + ".norm3.bias");
    if (n3b) x = ggml_add(gctx, x, cn_cast_f32(gctx, n3b));

    struct ggml_tensor * h = cn_linear(gctx, x,
        cn_get(ctx, p + ".ff.net.0.proj.weight"),
        cn_get(ctx, p + ".ff.net.0.proj.bias"));
    h = ggml_geglu_swapped(gctx, h);
    x = cn_linear(gctx, h,
        cn_get(ctx, p + ".ff.net.2.weight"),
        cn_get(ctx, p + ".ff.net.2.bias"));
    x = ggml_add(gctx, x, r);

    return x;
}

// Build transformer block (spatial to sequence and back)
static struct ggml_tensor * cn_build_transformer(
    struct ggml_context * gctx, struct ggml_tensor * x, struct ggml_tensor * context,
    const llama_controlnet_ctx * ctx, const std::string & p,
    int num_heads, int head_dim) {

    struct ggml_tensor * residual = x;
    int64_t w = x->ne[0], h = x->ne[1], c = x->ne[2], n = x->ne[3];

    // Group norm
    x = cn_group_norm(gctx, x, cn_get(ctx, p + ".norm.weight"),
        cn_get(ctx, p + ".norm.bias"), CN_N_GROUPS, CN_EPS);

    // Project in (1x1 conv)
    x = cn_conv2d(gctx, x, cn_get(ctx, p + ".proj_in.weight"),
        cn_get(ctx, p + ".proj_in.bias"), 1, 0);
    x = ggml_reshape_3d(gctx, x, w * h, c, n);

    // Permute: [W*H, C, N] -> [C, W*H, N]
    x = ggml_cont(gctx, ggml_permute(gctx, x, 1, 0, 2, 3));

    // Attention blocks (1 for SD1.5)
    std::string tb = p + ".transformer_blocks.0";
    x = cn_build_attn_block(gctx, x, context, ctx, tb, num_heads, head_dim);

    // Permute back: [C, W*H, N] -> [W*H, C, N] -> reshape to [W, H, C, N]
    x = ggml_cont(gctx, ggml_permute(gctx, x, 1, 0, 2, 3));
    x = ggml_reshape_4d(gctx, x, w, h, c, n);

    // Project out (1x1 conv, same as proj_in)
    x = cn_conv2d(gctx, x, cn_get(ctx, p + ".proj_out.weight"),
        cn_get(ctx, p + ".proj_out.bias"), 1, 0);

    return ggml_add(gctx, x, residual);
}

//
// Loading
//

struct llama_controlnet_ctx * llama_controlnet_load(const char * path) {
    if (!path) {
        fprintf(stderr, "%s: error: path is null\n", __func__);
        return nullptr;
    }

    // Open GGUF with meta-only context for shapes
    struct ggml_context * meta_ctx = nullptr;
    struct gguf_init_params gguf_params = {
        /*.no_alloc = */ true,
        /*.ctx      = */ &meta_ctx,
    };

    struct gguf_context * gguf_ctx = gguf_init_from_file(path, gguf_params);
    if (!gguf_ctx) {
        fprintf(stderr, "%s: error: failed to open GGUF file '%s'\n", __func__, path);
        return nullptr;
    }

    auto * ctx = new llama_controlnet_ctx();

    // Extract name and type
    int64_t key_name = gguf_find_key(gguf_ctx, "controlnet.name");
    if (key_name >= 0) {
        ctx->name = gguf_get_val_str(gguf_ctx, key_name);
    } else {
        std::string filepath(path);
        size_t last_slash = filepath.find_last_of("/\\");
        size_t start = (last_slash == std::string::npos) ? 0 : last_slash + 1;
        size_t last_dot = filepath.find_last_of('.');
        ctx->name = (last_dot != std::string::npos && last_dot > start)
            ? filepath.substr(start, last_dot - start) : filepath.substr(start);
    }

    int64_t key_type = gguf_find_key(gguf_ctx, "controlnet.type");
    if (key_type >= 0) {
        ctx->type = detect_controlnet_type(gguf_get_val_str(gguf_ctx, key_type));
    } else {
        ctx->type = detect_controlnet_type(ctx->name);
    }

    // Create ggml context for tensor metadata (no_alloc)
    int64_t n_tensors = gguf_get_n_tensors(gguf_ctx);
    size_t meta_size = ggml_tensor_overhead() * (size_t)n_tensors + 1024;
    struct ggml_init_params init_params = {
        /*.mem_size   = */ meta_size,
        /*.mem_buffer = */ nullptr,
        /*.no_alloc   = */ true,
    };
    ctx->ggml_ctx = ggml_init(init_params);
    if (!ctx->ggml_ctx) {
        fprintf(stderr, "%s: error: failed to create ggml context\n", __func__);
        gguf_free(gguf_ctx);
        if (meta_ctx) ggml_free(meta_ctx);
        delete ctx;
        return nullptr;
    }

    // Create tensors with proper shapes (from meta context)
    for (int64_t i = 0; i < n_tensors; i++) {
        const char * name = gguf_get_tensor_name(gguf_ctx, i);
        struct ggml_tensor * meta_tensor = ggml_get_tensor(meta_ctx, name);
        if (!meta_tensor) continue;

        // Create tensor in our context with same shape/type
        struct ggml_tensor * t = ggml_dup_tensor(ctx->ggml_ctx, meta_tensor);
        ggml_set_name(t, name);

        // Store with stripped prefix
        std::string bare_name = strip_prefix(std::string(name));
        ctx->tensors[bare_name] = t;
    }

    // Detect architecture from tensor shapes
    auto * conv_in_w = cn_get(ctx, "input_blocks.0.0.weight");
    if (conv_in_w) {
        ctx->model_channels = (int)conv_in_w->ne[3]; // OC dimension
    } else {
        ctx->model_channels = 320;
    }
    ctx->head_dim = ctx->model_channels / 8; // 40 for SD1.5

    // Detect context dim from cross-attention key weight
    auto * cross_k = cn_get(ctx, "input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight");
    if (cross_k) {
        ctx->context_dim = (int)cross_k->ne[0]; // input dim of K projection (ne[0] for 2D weight)
    } else {
        ctx->context_dim = 768;
    }

    // Allocate backend buffer and load tensor data
    ctx->backend = ggml_backend_cpu_init();
    if (!ctx->backend) {
        fprintf(stderr, "%s: error: failed to create backend\n", __func__);
        ggml_free(ctx->ggml_ctx);
        gguf_free(gguf_ctx);
        if (meta_ctx) ggml_free(meta_ctx);
        delete ctx;
        return nullptr;
    }

    ctx->buffer = ggml_backend_alloc_ctx_tensors(ctx->ggml_ctx, ctx->backend);
    if (!ctx->buffer) {
        fprintf(stderr, "%s: error: failed to allocate tensor buffer\n", __func__);
        ggml_backend_free(ctx->backend);
        ggml_free(ctx->ggml_ctx);
        gguf_free(gguf_ctx);
        if (meta_ctx) ggml_free(meta_ctx);
        delete ctx;
        return nullptr;
    }

    // Load tensor data from GGUF file
    FILE * f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "%s: error: failed to open file for reading\n", __func__);
        ggml_backend_buffer_free(ctx->buffer);
        ggml_backend_free(ctx->backend);
        ggml_free(ctx->ggml_ctx);
        gguf_free(gguf_ctx);
        if (meta_ctx) ggml_free(meta_ctx);
        delete ctx;
        return nullptr;
    }

    size_t data_offset = gguf_get_data_offset(gguf_ctx);

    for (int64_t i = 0; i < n_tensors; i++) {
        const char * name = gguf_get_tensor_name(gguf_ctx, i);
        std::string bare_name = strip_prefix(std::string(name));

        auto it = ctx->tensors.find(bare_name);
        if (it == ctx->tensors.end()) continue;

        struct ggml_tensor * t = it->second;
        size_t offset = data_offset + gguf_get_tensor_offset(gguf_ctx, i);
        size_t nbytes = ggml_nbytes(t);

        std::vector<uint8_t> buf(nbytes);
        fseek(f, (long)offset, SEEK_SET);
        if (fread(buf.data(), 1, nbytes, f) != nbytes) {
            fprintf(stderr, "%s: error: failed to read tensor '%s'\n", __func__, name);
            continue;
        }
        ggml_backend_tensor_set(t, buf.data(), 0, nbytes);
    }

    fclose(f);

    printf("%s: loaded ControlNet '%s' type=%s with %d tensors (model_channels=%d, context_dim=%d)\n",
           __func__, ctx->name.c_str(), llama_controlnet_type_name(ctx->type),
           (int)ctx->tensors.size(), ctx->model_channels, ctx->context_dim);

    gguf_free(gguf_ctx);
    if (meta_ctx) ggml_free(meta_ctx);
    return ctx;
}

void llama_controlnet_free(struct llama_controlnet_ctx * ctx) {
    if (!ctx) return;
    if (ctx->buffer)   ggml_backend_buffer_free(ctx->buffer);
    if (ctx->backend)  ggml_backend_free(ctx->backend);
    if (ctx->ggml_ctx) ggml_free(ctx->ggml_ctx);
    delete ctx;
}

enum llama_controlnet_type llama_controlnet_get_type(const struct llama_controlnet_ctx * ctx) {
    return ctx ? ctx->type : LLAMA_CONTROLNET_UNKNOWN;
}

const char * llama_controlnet_type_name(enum llama_controlnet_type type) {
    if (type < 0 || type > LLAMA_CONTROLNET_UNKNOWN) return "unknown";
    return controlnet_type_names[type];
}

const char * llama_controlnet_get_name(const struct llama_controlnet_ctx * ctx) {
    return ctx ? ctx->name.c_str() : nullptr;
}

int llama_controlnet_get_num_blocks(const struct llama_controlnet_ctx * ctx) {
    if (!ctx) return 0;
    // Count input blocks that have resnet weights
    int count = 0;
    for (int i = 0; i < 12; i++) {
        std::string p = "input_blocks." + std::to_string(i) + ".0";
        if (cn_get(ctx, p + ".weight") || cn_get(ctx, p + ".in_layers.0.weight")) {
            count++;
        }
    }
    return count;
}

//
// Forward pass
//

int llama_controlnet_compute(
    struct llama_controlnet_ctx * ctx,
    const struct ggml_tensor * latent,
    const struct ggml_tensor * timestep,
    const struct ggml_tensor * text_embed,
    const struct ggml_tensor * control_image,
    float strength
) {
    if (!ctx || !latent || !timestep || !text_embed || !control_image) {
        fprintf(stderr, "%s: error: null input\n", __func__);
        return -1;
    }

    if (strength < 0.0f) strength = 0.0f;
    if (strength > 1.0f) strength = 1.0f;

    // Create graph context
    size_t graph_mem = 1024 * 1024 * 512; // 512 MB for graph descriptors
    struct ggml_init_params gp = {
        /*.mem_size   = */ graph_mem,
        /*.mem_buffer = */ nullptr,
        /*.no_alloc   = */ true,
    };
    struct ggml_context * gctx = ggml_init(gp);
    if (!gctx) return -1;

    struct ggml_cgraph * graph = ggml_new_graph_custom(gctx, 16384, false);

    // Create input tensors
    struct ggml_tensor * lat = ggml_new_tensor_4d(gctx, GGML_TYPE_F32,
        latent->ne[0], latent->ne[1], latent->ne[2], latent->ne[3]);
    ggml_set_name(lat, "cn_latent");
    ggml_set_input(lat);

    struct ggml_tensor * ts = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 1);
    ggml_set_name(ts, "cn_timestep");
    ggml_set_input(ts);

    struct ggml_tensor * te = ggml_new_tensor_2d(gctx, GGML_TYPE_F32,
        text_embed->ne[0], text_embed->ne[1]);
    ggml_set_name(te, "cn_text_embed");
    ggml_set_input(te);

    struct ggml_tensor * ctrl = ggml_new_tensor_4d(gctx, GGML_TYPE_F32,
        control_image->ne[0], control_image->ne[1], control_image->ne[2], control_image->ne[3]);
    ggml_set_name(ctrl, "cn_control_image");
    ggml_set_input(ctrl);

    // Time embedding: sinusoidal -> MLP
    struct ggml_tensor * t_emb = ggml_timestep_embedding(gctx, ts, ctx->model_channels, CN_MAX_PERIOD);
    t_emb = cn_linear(gctx, t_emb,
        cn_get(ctx, "time_embed.0.weight"), cn_get(ctx, "time_embed.0.bias"));
    t_emb = ggml_silu(gctx, t_emb);
    t_emb = cn_linear(gctx, t_emb,
        cn_get(ctx, "time_embed.2.weight"), cn_get(ctx, "time_embed.2.bias"));

    // Hint block: process control image through 8 conv layers
    struct ggml_tensor * hint = ctrl;
    for (int i = 0; i < 8; i++) {
        int gguf_idx = i * 2; // 0, 2, 4, 6, 8, 10, 12, 14
        std::string hp = "input_hint_block." + std::to_string(gguf_idx);
        hint = cn_conv2d(gctx, hint,
            cn_get(ctx, hp + ".weight"), cn_get(ctx, hp + ".bias"),
            cn_hint_stride[i], 1);
        if (i < 7) { // SiLU on all except last
            hint = ggml_silu(gctx, hint);
        }
    }

    // Conv_in: latent -> model_channels
    struct ggml_tensor * x = cn_conv2d(gctx, lat,
        cn_get(ctx, "input_blocks.0.0.weight"),
        cn_get(ctx, "input_blocks.0.0.bias"), 1, 1);

    // Add hint to conv_in output
    x = ggml_add(gctx, x, hint);

    // Collect output tensors for residuals
    std::vector<struct ggml_tensor *> outputs;

    // Zero conv 0: after conv_in + hint
    struct ggml_tensor * res0 = cn_conv2d(gctx, x,
        cn_get(ctx, "zero_convs.0.0.weight"),
        cn_get(ctx, "zero_convs.0.0.bias"), 1, 0);
    if (strength != 1.0f) res0 = ggml_scale(gctx, res0, strength);
    ggml_set_output(res0);
    outputs.push_back(res0);

    // Process input blocks 1-11
    int in_ch = ctx->model_channels;
    for (int blk = 1; blk < 12; blk++) {
        std::string bp = "input_blocks." + std::to_string(blk);

        if (cn_is_downsample[blk]) {
            // Downsample block (stride-2 conv)
            x = cn_conv2d(gctx, x,
                cn_get(ctx, bp + ".0.op.weight"),
                cn_get(ctx, bp + ".0.op.bias"), 2, 1);
        } else {
            // ResNet block
            int out_ch = cn_block_out_ch[blk];
            x = cn_build_resnet(gctx, x, t_emb, ctx, bp + ".0", in_ch, out_ch);
            in_ch = out_ch;

            // Transformer block (if this block has attention)
            if (cn_has_transformer[blk]) {
                x = cn_build_transformer(gctx, x, te, ctx, bp + ".1",
                    cn_num_heads[blk], ctx->head_dim);
            }
        }

        // Zero conv for this block
        std::string zp = "zero_convs." + std::to_string(blk) + ".0";
        struct ggml_tensor * res = cn_conv2d(gctx, x,
            cn_get(ctx, zp + ".weight"), cn_get(ctx, zp + ".bias"), 1, 0);
        if (strength != 1.0f) res = ggml_scale(gctx, res, strength);
        ggml_set_output(res);
        outputs.push_back(res);
    }

    // Middle block: resnet -> transformer -> resnet
    int mid_ch = 1280;
    x = cn_build_resnet(gctx, x, t_emb, ctx, "middle_block.0", mid_ch, mid_ch);
    x = cn_build_transformer(gctx, x, te, ctx, "middle_block.1", mid_ch / ctx->head_dim, ctx->head_dim);
    x = cn_build_resnet(gctx, x, t_emb, ctx, "middle_block.2", mid_ch, mid_ch);

    // Middle block zero conv
    struct ggml_tensor * mid_res = cn_conv2d(gctx, x,
        cn_get(ctx, "middle_block_out.0.weight"),
        cn_get(ctx, "middle_block_out.0.bias"), 1, 0);
    if (strength != 1.0f) mid_res = ggml_scale(gctx, mid_res, strength);
    ggml_set_output(mid_res);
    outputs.push_back(mid_res);

    // Build forward expansion for all outputs
    for (auto * out : outputs) {
        ggml_build_forward_expand(graph, out);
    }

    // Allocate and compute
    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));
    if (!allocr || !ggml_gallocr_reserve(allocr, graph) || !ggml_gallocr_alloc_graph(allocr, graph)) {
        fprintf(stderr, "%s: error: graph allocation failed\n", __func__);
        if (allocr) ggml_gallocr_free(allocr);
        ggml_free(gctx);
        return -1;
    }

    // Set input data
    ggml_backend_tensor_set(lat, latent->data, 0, ggml_nbytes(latent));
    ggml_backend_tensor_set(ts, timestep->data, 0, ggml_nbytes(timestep));
    ggml_backend_tensor_set(te, text_embed->data, 0, ggml_nbytes(text_embed));
    ggml_backend_tensor_set(ctrl, control_image->data, 0, ggml_nbytes(control_image));

    // Compute
    enum ggml_status status = ggml_backend_graph_compute(ctx->backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "%s: error: graph compute failed (%d)\n", __func__, (int)status);
        ggml_gallocr_free(allocr);
        ggml_free(gctx);
        return -1;
    }

    // Extract residuals
    ctx->n_residuals = (int)outputs.size();
    ctx->residual_data.resize(ctx->n_residuals);
    ctx->residual_shapes.resize(ctx->n_residuals);

    for (int i = 0; i < ctx->n_residuals; i++) {
        struct ggml_tensor * out = outputs[i];
        int64_t n_elem = ggml_nelements(out);
        ctx->residual_data[i].resize(n_elem);
        ggml_backend_tensor_get(out, ctx->residual_data[i].data(), 0, n_elem * sizeof(float));
        ctx->residual_shapes[i] = {out->ne[0], out->ne[1], out->ne[2], out->ne[3]};
    }

    ggml_gallocr_free(allocr);
    ggml_free(gctx);
    return 0;
}

int llama_controlnet_get_num_residuals(const struct llama_controlnet_ctx * ctx) {
    return ctx ? ctx->n_residuals : 0;
}

const float * llama_controlnet_get_residual_data(
    const struct llama_controlnet_ctx * ctx, int index) {
    if (!ctx || index < 0 || index >= ctx->n_residuals) return nullptr;
    return ctx->residual_data[index].data();
}

void llama_controlnet_get_residual_shape(
    const struct llama_controlnet_ctx * ctx, int index,
    int64_t * ne0, int64_t * ne1, int64_t * ne2, int64_t * ne3) {
    if (!ctx || index < 0 || index >= ctx->n_residuals) {
        if (ne0) *ne0 = 0;
        if (ne1) *ne1 = 0;
        if (ne2) *ne2 = 0;
        if (ne3) *ne3 = 0;
        return;
    }
    if (ne0) *ne0 = ctx->residual_shapes[index][0];
    if (ne1) *ne1 = ctx->residual_shapes[index][1];
    if (ne2) *ne2 = ctx->residual_shapes[index][2];
    if (ne3) *ne3 = ctx->residual_shapes[index][3];
}
