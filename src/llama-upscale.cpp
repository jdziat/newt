// ESRGAN upscaling infrastructure for diffusion models
// Supports RealESRGAN x4 models in GGUF format
//
// ESRGAN uses RRDB (Residual-in-Residual Dense Blocks):
// - First conv: 3 -> 64 channels
// - 23 RRDB blocks (each with 3 dense blocks of 5 convolutions)
// - Upsampling: 2x pixel shuffle x2 = 4x total
// - Final conv: 64 -> 3 channels

#include "llama-upscale.h"
#include "ggml.h"
#include "gguf.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <map>

// Number of RRDB blocks in standard ESRGAN
static constexpr int ESRGAN_NUM_RRDB_BLOCKS = 23;

// Number of channels in the trunk
static constexpr int ESRGAN_NUM_FEATURES = 64;

// Growth rate per dense block convolution
static constexpr int ESRGAN_GROWTH_CHANNELS = 32;

// Residual scaling factor
static constexpr float ESRGAN_RESIDUAL_SCALE = 0.2f;

// Dense block within RRDB - 5 convolutions with growing channels
struct esrgan_dense_block {
    // conv1: [64, 32] -> out 64+32=96
    struct ggml_tensor * conv1_weight;  // [32, 64, 3, 3]
    struct ggml_tensor * conv1_bias;    // [32]

    // conv2: [96, 32] -> out 96+32=128
    struct ggml_tensor * conv2_weight;  // [32, 96, 3, 3]
    struct ggml_tensor * conv2_bias;    // [32]

    // conv3: [128, 32] -> out 128+32=160
    struct ggml_tensor * conv3_weight;  // [32, 128, 3, 3]
    struct ggml_tensor * conv3_bias;    // [32]

    // conv4: [160, 32] -> out 160+32=192
    struct ggml_tensor * conv4_weight;  // [32, 160, 3, 3]
    struct ggml_tensor * conv4_bias;    // [32]

    // conv5: [192, 64] -> out 64 (back to original channels)
    struct ggml_tensor * conv5_weight;  // [64, 192, 3, 3]
    struct ggml_tensor * conv5_bias;    // [64]
};

// Residual-in-Residual Dense Block
struct esrgan_rrdb {
    esrgan_dense_block rdb1;
    esrgan_dense_block rdb2;
    esrgan_dense_block rdb3;
};

// Internal upscaler context structure
struct llama_upscaler_ctx {
    llama_upscaler_type type;
    int scale;  // 4 for ESRGAN

    // First convolution: 3 -> 64 channels
    struct ggml_tensor * conv_first_weight;  // [64, 3, 3, 3]
    struct ggml_tensor * conv_first_bias;    // [64]

    // RRDB blocks (23 blocks)
    std::vector<esrgan_rrdb> body;

    // Body convolution (after RRDB blocks)
    struct ggml_tensor * conv_body_weight;   // [64, 64, 3, 3]
    struct ggml_tensor * conv_body_bias;     // [64]

    // Upsampling convolutions
    struct ggml_tensor * conv_up1_weight;    // [256, 64, 3, 3]  (64*4 for pixel shuffle)
    struct ggml_tensor * conv_up1_bias;      // [256]

    struct ggml_tensor * conv_up2_weight;    // [256, 64, 3, 3]
    struct ggml_tensor * conv_up2_bias;      // [256]

    // High-resolution convolution
    struct ggml_tensor * conv_hr_weight;     // [64, 64, 3, 3]
    struct ggml_tensor * conv_hr_bias;       // [64]

    // Final output convolution
    struct ggml_tensor * conv_last_weight;   // [3, 64, 3, 3]
    struct ggml_tensor * conv_last_bias;     // [3]

    // GGML context for tensor storage
    struct ggml_context * ggml_ctx;

    // Backend and buffer
    ggml_backend_t backend;
    ggml_backend_buffer_t buffer;
};

// Helper: get tensor from GGUF by name
static struct ggml_tensor * get_tensor(struct gguf_context * gguf_ctx,
                                        struct ggml_context * ggml_ctx,
                                        const char * name) {
    int64_t idx = gguf_find_tensor(gguf_ctx, name);
    if (idx < 0) {
        return nullptr;
    }
    return ggml_get_tensor(ggml_ctx, name);
}

// Helper: load dense block tensors
static bool load_dense_block(struct gguf_context * gguf_ctx,
                             struct ggml_context * ggml_ctx,
                             esrgan_dense_block * block,
                             const std::string & prefix) {
    block->conv1_weight = get_tensor(gguf_ctx, ggml_ctx, (prefix + ".conv1.weight").c_str());
    block->conv1_bias   = get_tensor(gguf_ctx, ggml_ctx, (prefix + ".conv1.bias").c_str());

    block->conv2_weight = get_tensor(gguf_ctx, ggml_ctx, (prefix + ".conv2.weight").c_str());
    block->conv2_bias   = get_tensor(gguf_ctx, ggml_ctx, (prefix + ".conv2.bias").c_str());

    block->conv3_weight = get_tensor(gguf_ctx, ggml_ctx, (prefix + ".conv3.weight").c_str());
    block->conv3_bias   = get_tensor(gguf_ctx, ggml_ctx, (prefix + ".conv3.bias").c_str());

    block->conv4_weight = get_tensor(gguf_ctx, ggml_ctx, (prefix + ".conv4.weight").c_str());
    block->conv4_bias   = get_tensor(gguf_ctx, ggml_ctx, (prefix + ".conv4.bias").c_str());

    block->conv5_weight = get_tensor(gguf_ctx, ggml_ctx, (prefix + ".conv5.weight").c_str());
    block->conv5_bias   = get_tensor(gguf_ctx, ggml_ctx, (prefix + ".conv5.bias").c_str());

    // Check that required tensors are present (at minimum conv5 which outputs)
    return block->conv5_weight != nullptr;
}

// Helper: load RRDB block tensors
static bool load_rrdb(struct gguf_context * gguf_ctx,
                      struct ggml_context * ggml_ctx,
                      esrgan_rrdb * rrdb,
                      const std::string & prefix) {
    bool ok = true;
    ok = ok && load_dense_block(gguf_ctx, ggml_ctx, &rrdb->rdb1, prefix + ".rdb1");
    ok = ok && load_dense_block(gguf_ctx, ggml_ctx, &rrdb->rdb2, prefix + ".rdb2");
    ok = ok && load_dense_block(gguf_ctx, ggml_ctx, &rrdb->rdb3, prefix + ".rdb3");
    return ok;
}

// Helper: apply convolution with padding (same padding)
static struct ggml_tensor * conv2d_same(struct ggml_context * ctx,
                                         struct ggml_tensor * x,
                                         struct ggml_tensor * weight,
                                         struct ggml_tensor * bias) {
    // GGML conv2d: ggml_conv_2d(ctx, a, b, s0, s1, p0, p1, d0, d1)
    // For 3x3 kernel with same padding: p0=1, p1=1
    struct ggml_tensor * y = ggml_conv_2d(ctx, weight, x, 1, 1, 1, 1, 1, 1);

    if (bias != nullptr) {
        // Add bias - need to reshape bias for broadcasting
        // bias: [out_channels] -> [1, out_channels, 1, 1]
        struct ggml_tensor * bias_4d = ggml_reshape_4d(ctx, bias,
            1, 1, bias->ne[0], 1);
        y = ggml_add(ctx, y, bias_4d);
    }

    return y;
}

// Helper: LeakyReLU activation
static struct ggml_tensor * leaky_relu(struct ggml_context * ctx,
                                        struct ggml_tensor * x,
                                        float negative_slope = 0.2f) {
    return ggml_leaky_relu(ctx, x, negative_slope, true);
}

// Helper: pixel shuffle (depth to space)
// [B, C*r*r, H, W] -> [B, C, H*r, W*r]
// In GGML ordering: [W, H, C*r*r, B] -> [W*r, H*r, C, B]
static struct ggml_tensor * pixel_shuffle(struct ggml_context * ctx,
                                           struct ggml_tensor * x,
                                           int upscale_factor) {
    GGML_ASSERT(upscale_factor == 2);
    const int64_t w = x->ne[0], h = x->ne[1], c4 = x->ne[2], b = x->ne[3];
    GGML_ASSERT(c4 % 4 == 0);
    const int64_t c = c4 / 4;

    // Packed channel order is ((c*2 + ih)*2 + iw). Put iw on ne[0], then
    // interleave the width sub-pixel, then do the same for height.
    // Note: ggml_permute(a, p0..p3) moves source axis i to result axis p_i
    // (ne[p_i] = a->ne[i]). Verified against torch.pixel_shuffle on real ggml.
    struct ggml_tensor * y = ggml_reshape_4d(ctx, x, w, h, 2, 2 * c * b);
    y = ggml_cont(ctx, ggml_permute(ctx, y, 1, 2, 0, 3));
    y = ggml_reshape_4d(ctx, y, 2 * w, h, 2, c * b);
    y = ggml_cont(ctx, ggml_permute(ctx, y, 0, 2, 1, 3));
    return ggml_reshape_4d(ctx, y, 2 * w, 2 * h, c, b);
}

// Forward pass for dense block
static struct ggml_tensor * dense_block_forward(struct ggml_context * ctx,
                                                 struct ggml_tensor * x,
                                                 const esrgan_dense_block * block) {
    struct ggml_tensor * x1, * x2, * x3, * x4, * x5;
    struct ggml_tensor * cat;

    // Conv1 + LeakyReLU
    if (block->conv1_weight) {
        x1 = conv2d_same(ctx, x, block->conv1_weight, block->conv1_bias);
        x1 = leaky_relu(ctx, x1);
        cat = ggml_concat(ctx, x, x1, 2);  // Concat along channel dim
    } else {
        cat = x;
    }

    // Conv2 + LeakyReLU
    if (block->conv2_weight) {
        x2 = conv2d_same(ctx, cat, block->conv2_weight, block->conv2_bias);
        x2 = leaky_relu(ctx, x2);
        cat = ggml_concat(ctx, cat, x2, 2);
    }

    // Conv3 + LeakyReLU
    if (block->conv3_weight) {
        x3 = conv2d_same(ctx, cat, block->conv3_weight, block->conv3_bias);
        x3 = leaky_relu(ctx, x3);
        cat = ggml_concat(ctx, cat, x3, 2);
    }

    // Conv4 + LeakyReLU
    if (block->conv4_weight) {
        x4 = conv2d_same(ctx, cat, block->conv4_weight, block->conv4_bias);
        x4 = leaky_relu(ctx, x4);
        cat = ggml_concat(ctx, cat, x4, 2);
    }

    // Conv5 (no activation, outputs back to original channels)
    if (block->conv5_weight) {
        x5 = conv2d_same(ctx, cat, block->conv5_weight, block->conv5_bias);
        // Residual connection with scaling
        x5 = ggml_add(ctx, x, ggml_scale(ctx, x5, ESRGAN_RESIDUAL_SCALE));
        return x5;
    }

    return x;
}

// Forward pass for RRDB
static struct ggml_tensor * rrdb_forward(struct ggml_context * ctx,
                                          struct ggml_tensor * x,
                                          const esrgan_rrdb * rrdb) {
    struct ggml_tensor * out = x;

    // Three dense blocks with residual connections
    out = dense_block_forward(ctx, out, &rrdb->rdb1);
    out = dense_block_forward(ctx, out, &rrdb->rdb2);
    out = dense_block_forward(ctx, out, &rrdb->rdb3);

    // Final residual connection for RRDB
    out = ggml_add(ctx, x, ggml_scale(ctx, out, ESRGAN_RESIDUAL_SCALE));

    return out;
}

struct llama_upscaler_ctx * llama_upscaler_load(const char * path) {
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
    struct ggml_context * meta_ctx = nullptr;
    struct gguf_init_params gguf_params = {
        /*.no_alloc = */ false,
        /*.ctx      = */ &meta_ctx,
    };

    struct gguf_context * gguf_ctx = gguf_init_from_file(path, gguf_params);
    if (gguf_ctx == nullptr) {
        fprintf(stderr, "%s: error: failed to load GGUF file '%s'\n", __func__, path);
        return nullptr;
    }

    // Create upscaler context
    auto * ctx = new llama_upscaler_ctx();
    ctx->scale = 4;  // ESRGAN is always 4x
    ctx->backend = nullptr;
    ctx->buffer = nullptr;

    // Detect upscaler type from metadata
    ctx->type = LLAMA_UPSCALER_ESRGAN;  // Default
    int64_t key_type = gguf_find_key(gguf_ctx, "upscaler.type");
    if (key_type >= 0) {
        const char * type_str = gguf_get_val_str(gguf_ctx, key_type);
        if (type_str && strstr(type_str, "anime") != nullptr) {
            ctx->type = LLAMA_UPSCALER_ESRGAN_ANIME;
        }
    }

    // Check for scale override
    int64_t key_scale = gguf_find_key(gguf_ctx, "upscaler.scale");
    if (key_scale >= 0) {
        int declared_scale = (int)gguf_get_val_i32(gguf_ctx, key_scale);
        if (declared_scale != ctx->scale) {
            fprintf(stderr,
                    "%s: warning: upscaler.scale=%d disagrees with the fixed %dx architecture; "
                    "using the metadata value for reporting only\n",
                    __func__, declared_scale, ctx->scale);
        }
    }

    // Keep the context that owns both the tensors and their loaded weight data.
    ctx->ggml_ctx = meta_ctx;

    // Load main convolution tensors
    ctx->conv_first_weight = get_tensor(gguf_ctx, meta_ctx, "upscaler.conv_first.weight");
    ctx->conv_first_bias   = get_tensor(gguf_ctx, meta_ctx, "upscaler.conv_first.bias");

    ctx->conv_body_weight = get_tensor(gguf_ctx, meta_ctx, "upscaler.conv_body.weight");
    ctx->conv_body_bias   = get_tensor(gguf_ctx, meta_ctx, "upscaler.conv_body.bias");

    ctx->conv_up1_weight = get_tensor(gguf_ctx, meta_ctx, "upscaler.conv_up1.weight");
    ctx->conv_up1_bias   = get_tensor(gguf_ctx, meta_ctx, "upscaler.conv_up1.bias");

    ctx->conv_up2_weight = get_tensor(gguf_ctx, meta_ctx, "upscaler.conv_up2.weight");
    ctx->conv_up2_bias   = get_tensor(gguf_ctx, meta_ctx, "upscaler.conv_up2.bias");

    ctx->conv_hr_weight = get_tensor(gguf_ctx, meta_ctx, "upscaler.conv_hr.weight");
    ctx->conv_hr_bias   = get_tensor(gguf_ctx, meta_ctx, "upscaler.conv_hr.bias");

    ctx->conv_last_weight = get_tensor(gguf_ctx, meta_ctx, "upscaler.conv_last.weight");
    ctx->conv_last_bias   = get_tensor(gguf_ctx, meta_ctx, "upscaler.conv_last.bias");

    // Load RRDB blocks
    ctx->body.resize(ESRGAN_NUM_RRDB_BLOCKS);
    for (int i = 0; i < ESRGAN_NUM_RRDB_BLOCKS; i++) {
        char prefix[64];
        snprintf(prefix, sizeof(prefix), "upscaler.body.%d", i);
        if (!load_rrdb(gguf_ctx, meta_ctx, &ctx->body[i], prefix)) {
            fprintf(stderr, "%s: failed to load RRDB block %d (%s); output will be incomplete\n",
                    __func__, i, prefix);
        }
    }

    printf("%s: loaded %s upscaler with scale=%d\n",
           __func__, llama_upscaler_type_name(ctx->type), ctx->scale);

    gguf_free(gguf_ctx);

    return ctx;
}

void llama_upscaler_free(struct llama_upscaler_ctx * ctx) {
    if (ctx == nullptr) {
        return;
    }

    if (ctx->buffer != nullptr) {
        ggml_backend_buffer_free(ctx->buffer);
    }

    if (ctx->backend != nullptr) {
        ggml_backend_free(ctx->backend);
    }

    if (ctx->ggml_ctx != nullptr) {
        ggml_free(ctx->ggml_ctx);
    }

    delete ctx;
}

enum llama_upscaler_type llama_upscaler_get_type(const struct llama_upscaler_ctx * ctx) {
    if (ctx == nullptr) {
        return LLAMA_UPSCALER_UNKNOWN;
    }
    return ctx->type;
}

const char * llama_upscaler_type_name(enum llama_upscaler_type type) {
    switch (type) {
        case LLAMA_UPSCALER_ESRGAN:       return "ESRGAN";
        case LLAMA_UPSCALER_ESRGAN_ANIME: return "ESRGAN-Anime";
        case LLAMA_UPSCALER_UNKNOWN:      return "Unknown";
        default:                               return "Unknown";
    }
}

int llama_upscaler_get_scale(const struct llama_upscaler_ctx * ctx) {
    if (ctx == nullptr) {
        return 0;
    }
    return ctx->scale;
}

struct ggml_tensor * llama_upscaler_forward(
    struct llama_upscaler_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * image) {

    if (ctx == nullptr || gctx == nullptr || image == nullptr) {
        return nullptr;
    }

    // Input validation: image should be [W, H, 3] or [W, H, 3, 1]
    if (image->ne[2] != 3) {
        fprintf(stderr, "%s: error: input image must have 3 channels, got %lld\n",
                __func__, (long long)image->ne[2]);
        return nullptr;
    }

    int64_t in_w = image->ne[0];
    int64_t in_h = image->ne[1];

    // First convolution: 3 -> 64 channels
    struct ggml_tensor * x = image;
    if (ctx->conv_first_weight) {
        x = conv2d_same(gctx, x, ctx->conv_first_weight, ctx->conv_first_bias);
    }

    // Save trunk input for residual connection
    struct ggml_tensor * trunk = x;

    // RRDB blocks
    for (size_t i = 0; i < ctx->body.size(); i++) {
        x = rrdb_forward(gctx, x, &ctx->body[i]);
    }

    // Body convolution
    if (ctx->conv_body_weight) {
        x = conv2d_same(gctx, x, ctx->conv_body_weight, ctx->conv_body_bias);
    }

    // Add trunk residual
    x = ggml_add(gctx, trunk, x);

    // Upsampling: 2x pixel shuffle twice = 4x total
    // First upsample: conv -> pixel_shuffle(2)
    if (ctx->conv_up1_weight) {
        x = conv2d_same(gctx, x, ctx->conv_up1_weight, ctx->conv_up1_bias);
        x = leaky_relu(gctx, x);
        x = pixel_shuffle(gctx, x, 2);
    }

    // Second upsample: conv -> pixel_shuffle(2)
    if (ctx->conv_up2_weight) {
        x = conv2d_same(gctx, x, ctx->conv_up2_weight, ctx->conv_up2_bias);
        x = leaky_relu(gctx, x);
        x = pixel_shuffle(gctx, x, 2);
    }

    // High-resolution convolution
    if (ctx->conv_hr_weight) {
        x = conv2d_same(gctx, x, ctx->conv_hr_weight, ctx->conv_hr_bias);
        x = leaky_relu(gctx, x);
    }

    // Final output convolution: 64 -> 3 channels
    if (ctx->conv_last_weight) {
        x = conv2d_same(gctx, x, ctx->conv_last_weight, ctx->conv_last_bias);
    }

    // Output should be [W*scale, H*scale, 3]
    // Verify dimensions
    int64_t out_w = x->ne[0];
    int64_t out_h = x->ne[1];

    if (out_w != in_w * ctx->scale || out_h != in_h * ctx->scale) {
        fprintf(stderr, "%s: warning: output size mismatch. Expected [%lld, %lld], got [%lld, %lld]\n",
                __func__,
                (long long)(in_w * ctx->scale), (long long)(in_h * ctx->scale),
                (long long)out_w, (long long)out_h);
    }

    return x;
}
