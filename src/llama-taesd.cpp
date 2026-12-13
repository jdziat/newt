// Llama TAESD (Tiny AutoEncoder for Stable Diffusion) Implementation
//
// Full reimplementation matching the madebyollin/taesd architecture:
// - Each residual block has 3 conv layers (conv.0, conv.2, conv.4) with ReLU
// - Decoder: 4 stages with [3,3,3,1] blocks, nearest-neighbor 2x upsampling
// - Encoder: 4 stages with [1,3,3,3] blocks, strided 2x conv downsampling
//
// GGUF tensor naming (from convert-taesd.py):
//   taesd.decoder.N.weight / .bias          -- plain conv layers
//   taesd.decoder.N.conv.M.weight / .bias   -- block conv layers (M=0,2,4)
//   taesd.encoder.N.weight / .bias          -- plain conv layers
//   taesd.encoder.N.conv.M.weight / .bias   -- block conv layers (M=0,2,4)
//
// References:
// - https://github.com/madebyollin/taesd
// - https://huggingface.co/madebyollin/taesd

#include "llama-taesd.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"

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

// Decoder layer indices (diffusers AutoencoderTiny numbering):
//   0: Conv2d input (latent_ch -> 64)
//   1: ReLU (no params)
//   2,3,4: blocks (stage 0, 3 blocks)
//   5: Upsample (no params)
//   6: Conv2d post-upsample (64 -> 64, bias=False)
//   7,8,9: blocks (stage 1, 3 blocks)
//  10: Upsample (no params)
//  11: Conv2d post-upsample (64 -> 64, bias=False)
//  12,13,14: blocks (stage 2, 3 blocks)
//  15: Upsample (no params)
//  16: Conv2d post-upsample (64 -> 64, bias=False)
//  17: block (stage 3, 1 block)
//  18: Conv2d output (64 -> 3)

// Encoder layer indices:
//   0: Conv2d input (3 -> 64)
//   1: block (stage 0, 1 block)
//   2: Conv2d downsample (64 -> 64, stride=2, bias=False)
//   3,4,5: blocks (stage 1, 3 blocks)
//   6: Conv2d downsample (64 -> 64, stride=2, bias=False)
//   7,8,9: blocks (stage 2, 3 blocks)
//  10: Conv2d downsample (64 -> 64, stride=2, bias=False)
//  11,12,13: blocks (stage 3, 3 blocks)
//  14: Conv2d output (64 -> latent_ch)

//
// Internal context structure
//

struct llama_taesd_ctx {
    llama_taesd_type type;
    int latent_channels;  // 4 for SD/SDXL, 16 for SD3/FLUX

    // GGML context for weights
    struct ggml_context * ctx_weights;

    // Backend for computation
    ggml_backend_t backend;
    ggml_backend_buffer_t buffer;

    // All tensors loaded from GGUF, keyed by name
    std::map<std::string, struct ggml_tensor *> tensors;
};

//
// Utility functions
//

const char * llama_taesd_type_name(enum llama_taesd_type type) {
    switch (type) {
        case LLAMA_TAESD_SD:      return "TAESD (SD)";
        case LLAMA_TAESD_SDXL:    return "TAESD (SDXL)";
        case LLAMA_TAESD_SD3:     return "TAESD (SD3)";
        case LLAMA_TAESD_FLUX:    return "TAESD (FLUX)";
        case LLAMA_TAESD_UNKNOWN: return "Unknown";
        default:                        return "Invalid";
    }
}

enum llama_taesd_type llama_taesd_get_type(const struct llama_taesd_ctx * ctx) {
    if (!ctx) return LLAMA_TAESD_UNKNOWN;
    return ctx->type;
}

int llama_taesd_get_latent_channels(const struct llama_taesd_ctx * ctx) {
    if (!ctx) return 4;
    return ctx->latent_channels;
}

//
// Graph building helpers
//

static struct ggml_tensor * taesd_get(
    struct llama_taesd_ctx * ctx,
    const std::string & name
) {
    auto it = ctx->tensors.find(name);
    if (it != ctx->tensors.end()) {
        return it->second;
    }
    return nullptr;
}

// Cast tensor to F32 if needed (for CPU backend mixed precision)
static struct ggml_tensor * taesd_cast_f32(
    struct ggml_context * gctx,
    struct ggml_tensor * x
) {
    if (!x) return nullptr;
    if (x->type == GGML_TYPE_F32) return x;
    return ggml_cast(gctx, x, GGML_TYPE_F32);
}

// Conv2d with optional bias
static struct ggml_tensor * taesd_conv2d(
    struct ggml_context * gctx,
    struct ggml_tensor * x,
    struct ggml_tensor * weight,
    struct ggml_tensor * bias,
    int stride,
    int padding
) {
    if (!weight) return x;

    struct ggml_tensor * w = taesd_cast_f32(gctx, weight);
    x = ggml_conv_2d(gctx, w, x, stride, stride, padding, padding, 1, 1);

    if (bias) {
        struct ggml_tensor * b = taesd_cast_f32(gctx, bias);
        b = ggml_reshape_4d(gctx, b, 1, 1, b->ne[0], 1);
        x = ggml_add(gctx, x, b);
    }

    return x;
}

// Build a single residual block (3 convs with ReLU + skip)
// Block has: conv.0 + ReLU, conv.2 + ReLU, conv.4, then ReLU(x + skip)
static struct ggml_tensor * taesd_build_block(
    struct ggml_context * gctx,
    struct llama_taesd_ctx * ctx,
    struct ggml_tensor * x,
    const std::string & prefix  // e.g. "taesd.decoder.2"
) {
    struct ggml_tensor * residual = x;

    // conv.0 + ReLU
    struct ggml_tensor * w0 = taesd_get(ctx, prefix + ".conv.0.weight");
    struct ggml_tensor * b0 = taesd_get(ctx, prefix + ".conv.0.bias");
    x = taesd_conv2d(gctx, x, w0, b0, 1, 1);
    x = ggml_relu(gctx, x);

    // conv.2 + ReLU
    struct ggml_tensor * w2 = taesd_get(ctx, prefix + ".conv.2.weight");
    struct ggml_tensor * b2 = taesd_get(ctx, prefix + ".conv.2.bias");
    x = taesd_conv2d(gctx, x, w2, b2, 1, 1);
    x = ggml_relu(gctx, x);

    // conv.4
    struct ggml_tensor * w4 = taesd_get(ctx, prefix + ".conv.4.weight");
    struct ggml_tensor * b4 = taesd_get(ctx, prefix + ".conv.4.bias");
    x = taesd_conv2d(gctx, x, w4, b4, 1, 1);

    // Residual skip (identity when channels match, which is always 64->64)
    x = ggml_add(gctx, x, residual);

    // Final ReLU (the "fuse" activation)
    x = ggml_relu(gctx, x);

    return x;
}

//
// Decoder graph building
//

static struct ggml_tensor * taesd_build_decoder_graph(
    struct llama_taesd_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_cgraph * graph,
    struct ggml_tensor * x
) {
    if (!ctx || !gctx || !graph || !x) return nullptr;

    // Clamp input: tanh(x/3)*3 (from madebyollin Clamp module)
    // This prevents extreme latent values from causing numerical issues
    x = ggml_scale(gctx, x, 1.0f / 3.0f);
    x = ggml_tanh(gctx, x);
    x = ggml_scale(gctx, x, 3.0f);

    // layers.0: Conv2d(latent_channels, 64, 3x3)
    x = taesd_conv2d(gctx, x,
        taesd_get(ctx, "taesd.decoder.0.weight"),
        taesd_get(ctx, "taesd.decoder.0.bias"),
        1, 1);

    // layers.1: ReLU
    x = ggml_relu(gctx, x);

    // Decoder stages with blocks and upsampling
    // Stage 0: blocks at layers 2,3,4
    x = taesd_build_block(gctx, ctx, x, "taesd.decoder.2");
    x = taesd_build_block(gctx, ctx, x, "taesd.decoder.3");
    x = taesd_build_block(gctx, ctx, x, "taesd.decoder.4");

    // layers.5: Upsample 2x (nearest)
    x = ggml_upscale(gctx, x, 2, GGML_SCALE_MODE_NEAREST);

    // layers.6: Conv2d(64, 64, 3x3, bias=False) post-upsample
    x = taesd_conv2d(gctx, x,
        taesd_get(ctx, "taesd.decoder.6.weight"),
        nullptr, 1, 1);

    // Stage 1: blocks at layers 7,8,9
    x = taesd_build_block(gctx, ctx, x, "taesd.decoder.7");
    x = taesd_build_block(gctx, ctx, x, "taesd.decoder.8");
    x = taesd_build_block(gctx, ctx, x, "taesd.decoder.9");

    // layers.10: Upsample 2x
    x = ggml_upscale(gctx, x, 2, GGML_SCALE_MODE_NEAREST);

    // layers.11: Conv2d post-upsample
    x = taesd_conv2d(gctx, x,
        taesd_get(ctx, "taesd.decoder.11.weight"),
        nullptr, 1, 1);

    // Stage 2: blocks at layers 12,13,14
    x = taesd_build_block(gctx, ctx, x, "taesd.decoder.12");
    x = taesd_build_block(gctx, ctx, x, "taesd.decoder.13");
    x = taesd_build_block(gctx, ctx, x, "taesd.decoder.14");

    // layers.15: Upsample 2x
    x = ggml_upscale(gctx, x, 2, GGML_SCALE_MODE_NEAREST);

    // layers.16: Conv2d post-upsample
    x = taesd_conv2d(gctx, x,
        taesd_get(ctx, "taesd.decoder.16.weight"),
        nullptr, 1, 1);

    // Stage 3: block at layer 17
    x = taesd_build_block(gctx, ctx, x, "taesd.decoder.17");

    // layers.18: Conv2d(64, 3, 3x3) output
    x = taesd_conv2d(gctx, x,
        taesd_get(ctx, "taesd.decoder.18.weight"),
        taesd_get(ctx, "taesd.decoder.18.bias"),
        1, 1);

    // Clamp output to [0, 1]
    x = ggml_clamp(gctx, x, 0.0f, 1.0f);

    ggml_build_forward_expand(graph, x);
    return x;
}

//
// Encoder graph building
//

static struct ggml_tensor * taesd_build_encoder_graph(
    struct llama_taesd_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_cgraph * graph,
    struct ggml_tensor * x
) {
    if (!ctx || !gctx || !graph || !x) return nullptr;

    // layers.0: Conv2d(3, 64, 3x3)
    x = taesd_conv2d(gctx, x,
        taesd_get(ctx, "taesd.encoder.0.weight"),
        taesd_get(ctx, "taesd.encoder.0.bias"),
        1, 1);

    // Stage 0: block at layer 1
    x = taesd_build_block(gctx, ctx, x, "taesd.encoder.1");

    // layers.2: Conv2d(64, 64, 3x3, stride=2, bias=False) downsample
    x = taesd_conv2d(gctx, x,
        taesd_get(ctx, "taesd.encoder.2.weight"),
        nullptr, 2, 1);

    // Stage 1: blocks at layers 3,4,5
    x = taesd_build_block(gctx, ctx, x, "taesd.encoder.3");
    x = taesd_build_block(gctx, ctx, x, "taesd.encoder.4");
    x = taesd_build_block(gctx, ctx, x, "taesd.encoder.5");

    // layers.6: Conv2d downsample
    x = taesd_conv2d(gctx, x,
        taesd_get(ctx, "taesd.encoder.6.weight"),
        nullptr, 2, 1);

    // Stage 2: blocks at layers 7,8,9
    x = taesd_build_block(gctx, ctx, x, "taesd.encoder.7");
    x = taesd_build_block(gctx, ctx, x, "taesd.encoder.8");
    x = taesd_build_block(gctx, ctx, x, "taesd.encoder.9");

    // layers.10: Conv2d downsample
    x = taesd_conv2d(gctx, x,
        taesd_get(ctx, "taesd.encoder.10.weight"),
        nullptr, 2, 1);

    // Stage 3: blocks at layers 11,12,13
    x = taesd_build_block(gctx, ctx, x, "taesd.encoder.11");
    x = taesd_build_block(gctx, ctx, x, "taesd.encoder.12");
    x = taesd_build_block(gctx, ctx, x, "taesd.encoder.13");

    // layers.14: Conv2d(64, latent_channels, 3x3) output
    x = taesd_conv2d(gctx, x,
        taesd_get(ctx, "taesd.encoder.14.weight"),
        taesd_get(ctx, "taesd.encoder.14.bias"),
        1, 1);

    ggml_build_forward_expand(graph, x);
    return x;
}

//
// TAESD lifecycle
//

struct llama_taesd_ctx * llama_taesd_load(const char * path) {
    if (!path) {
        fprintf(stderr, "%s: path is NULL\n", __func__);
        return nullptr;
    }

    fprintf(stderr, "%s: loading TAESD from '%s'\n", __func__, path);

    // Open GGUF file
    struct ggml_context * ctx_meta = nullptr;
    struct gguf_init_params gguf_params = {
        /*.no_alloc = */ true,
        /*.ctx      = */ &ctx_meta,
    };

    struct gguf_context * ctx_gguf = gguf_init_from_file(path, gguf_params);
    if (!ctx_gguf) {
        fprintf(stderr, "%s: failed to load GGUF file '%s'\n", __func__, path);
        return nullptr;
    }

    const int n_tensors = gguf_get_n_tensors(ctx_gguf);
    fprintf(stderr, "%s: found %d tensors in GGUF file\n", __func__, n_tensors);

    // Create TAESD context
    struct llama_taesd_ctx * ctx = new llama_taesd_ctx();

    // Determine TAESD type from metadata
    ctx->type = LLAMA_TAESD_SD;
    ctx->latent_channels = 4;

    int type_idx = gguf_find_key(ctx_gguf, "taesd.type");
    if (type_idx >= 0) {
        int type_val = gguf_get_val_u32(ctx_gguf, type_idx);
        if (type_val >= 0 && type_val < LLAMA_TAESD_UNKNOWN) {
            ctx->type = (llama_taesd_type)type_val;
        }
    }

    int lc_idx = gguf_find_key(ctx_gguf, "taesd.latent_channels");
    if (lc_idx >= 0) {
        ctx->latent_channels = gguf_get_val_u32(ctx_gguf, lc_idx);
    } else {
        // Infer from type
        if (ctx->type == LLAMA_TAESD_SD3 || ctx->type == LLAMA_TAESD_FLUX) {
            ctx->latent_channels = 16;
        } else {
            ctx->latent_channels = 4;
        }
    }

    fprintf(stderr, "%s: TAESD type: %s, latent_channels: %d\n",
            __func__, llama_taesd_type_name(ctx->type), ctx->latent_channels);

    // Create weights context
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

        struct ggml_tensor * meta_tensor = ggml_get_tensor(ctx_meta, name);
        if (meta_tensor) {
            struct ggml_tensor * data_tensor = ggml_dup_tensor(ctx->ctx_weights, meta_tensor);
            ggml_set_name(data_tensor, name);
            ctx->tensors[name] = data_tensor;
            tensors_to_load.push_back(data_tensor);
        }
    }

    // Initialize backend (CPU for TAESD since it's tiny)
    ctx->backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!ctx->backend) {
        fprintf(stderr, "%s: failed to initialize backend\n", __func__);
        gguf_free(ctx_gguf);
        ggml_free(ctx_meta);
        llama_taesd_free(ctx);
        return nullptr;
    }

    // Allocate buffer for tensors
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(ctx->backend);
    ctx->buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx->ctx_weights, buft);
    if (!ctx->buffer) {
        fprintf(stderr, "%s: failed to allocate tensor buffer\n", __func__);
        gguf_free(ctx_gguf);
        ggml_free(ctx_meta);
        llama_taesd_free(ctx);
        return nullptr;
    }

    // Load tensor data from file
    std::ifstream fin(path, std::ios::binary);
    if (!fin) {
        fprintf(stderr, "%s: failed to open file for reading\n", __func__);
        gguf_free(ctx_gguf);
        ggml_free(ctx_meta);
        llama_taesd_free(ctx);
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
            fin.read(reinterpret_cast<char *>(tensor->data), nbytes);
        } else {
            read_buf.resize(nbytes);
            fin.read(reinterpret_cast<char *>(read_buf.data()), nbytes);
            ggml_backend_tensor_set(tensor, read_buf.data(), 0, nbytes);
        }

        loaded_count++;
    }

    fprintf(stderr, "%s: loaded %d/%d tensors from GGUF file\n", __func__, loaded_count, n_tensors);

    // Verify we have at least the decoder input conv
    if (!taesd_get(ctx, "taesd.decoder.0.weight")) {
        fprintf(stderr, "%s: ERROR: missing decoder input conv (taesd.decoder.0.weight)\n", __func__);
        fprintf(stderr, "%s: available tensors:\n", __func__);
        for (const auto & kv : ctx->tensors) {
            fprintf(stderr, "  %s\n", kv.first.c_str());
        }
        gguf_free(ctx_gguf);
        ggml_free(ctx_meta);
        llama_taesd_free(ctx);
        return nullptr;
    }

    // Cleanup
    gguf_free(ctx_gguf);
    ggml_free(ctx_meta);

    fprintf(stderr, "%s: TAESD loaded successfully\n", __func__);
    return ctx;
}

void llama_taesd_free(struct llama_taesd_ctx * ctx) {
    if (!ctx) return;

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
// Decode/Encode implementation
//

struct ggml_tensor * llama_taesd_decode(
    struct llama_taesd_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * latent
) {
    if (!ctx || !gctx || !latent) return nullptr;

    int n_dims = ggml_n_dims(latent);
    if (n_dims != 3 && n_dims != 4) {
        fprintf(stderr, "%s: expected 3D or 4D input tensor, got %dD\n", __func__, n_dims);
        return nullptr;
    }

    // Create graph context
    size_t graph_ctx_size = 128 * 1024 * 1024;  // 128 MB for tensor descriptors
    struct ggml_init_params graph_params = {
        /*.mem_size   = */ graph_ctx_size,
        /*.mem_buffer = */ nullptr,
        /*.no_alloc   = */ true,
    };
    struct ggml_context * graph_ctx = ggml_init(graph_params);
    if (!graph_ctx) {
        fprintf(stderr, "%s: failed to create graph context\n", __func__);
        return nullptr;
    }

    // Build computation graph
    struct ggml_cgraph * graph = ggml_new_graph_custom(graph_ctx, 4096, false);

    // Create input tensor
    struct ggml_tensor * input = nullptr;
    if (n_dims == 3) {
        input = ggml_new_tensor_4d(graph_ctx, GGML_TYPE_F32,
            latent->ne[0], latent->ne[1], latent->ne[2], 1);
    } else {
        input = ggml_new_tensor_4d(graph_ctx, GGML_TYPE_F32,
            latent->ne[0], latent->ne[1], latent->ne[2], latent->ne[3]);
    }
    ggml_set_name(input, "taesd_latent_input");
    ggml_set_input(input);

    struct ggml_tensor * output = taesd_build_decoder_graph(ctx, graph_ctx, graph, input);
    if (!output) {
        ggml_free(graph_ctx);
        return nullptr;
    }

    ggml_set_output(output);

    // Use graph allocator
    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));
    if (!allocr) {
        fprintf(stderr, "%s: failed to create graph allocator\n", __func__);
        ggml_free(graph_ctx);
        return nullptr;
    }

    if (!ggml_gallocr_reserve(allocr, graph)) {
        fprintf(stderr, "%s: failed to reserve graph memory\n", __func__);
        ggml_gallocr_free(allocr);
        ggml_free(graph_ctx);
        return nullptr;
    }

    if (!ggml_gallocr_alloc_graph(allocr, graph)) {
        fprintf(stderr, "%s: failed to allocate graph tensors\n", __func__);
        ggml_gallocr_free(allocr);
        ggml_free(graph_ctx);
        return nullptr;
    }

    // Copy input data
    ggml_backend_tensor_set(input, latent->data, 0, ggml_nbytes(latent));

    // Compute
    enum ggml_status status = ggml_backend_graph_compute(ctx->backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "%s: graph computation failed with status %d\n", __func__, (int)status);
        ggml_gallocr_free(allocr);
        ggml_free(graph_ctx);
        return nullptr;
    }

    // Create result in caller's context
    int64_t out_dims[4] = { output->ne[0], output->ne[1], output->ne[2], output->ne[3] };
    struct ggml_tensor * result = ggml_new_tensor_4d(gctx, GGML_TYPE_F32,
        out_dims[0], out_dims[1], out_dims[2], out_dims[3]);

    ggml_backend_tensor_get(output, result->data, 0, ggml_nbytes(output));

    ggml_gallocr_free(allocr);
    ggml_free(graph_ctx);

    return result;
}

struct ggml_tensor * llama_taesd_encode(
    struct llama_taesd_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * image
) {
    if (!ctx || !gctx || !image) return nullptr;

    int n_dims = ggml_n_dims(image);
    if (n_dims != 3 && n_dims != 4) {
        fprintf(stderr, "%s: expected 3D or 4D input tensor, got %dD\n", __func__, n_dims);
        return nullptr;
    }

    // Create graph context
    size_t graph_ctx_size = 128 * 1024 * 1024;
    struct ggml_init_params graph_params = {
        /*.mem_size   = */ graph_ctx_size,
        /*.mem_buffer = */ nullptr,
        /*.no_alloc   = */ true,
    };
    struct ggml_context * graph_ctx = ggml_init(graph_params);
    if (!graph_ctx) {
        fprintf(stderr, "%s: failed to create graph context\n", __func__);
        return nullptr;
    }

    struct ggml_cgraph * graph = ggml_new_graph_custom(graph_ctx, 4096, false);

    struct ggml_tensor * input = nullptr;
    if (n_dims == 3) {
        input = ggml_new_tensor_4d(graph_ctx, GGML_TYPE_F32,
            image->ne[0], image->ne[1], image->ne[2], 1);
    } else {
        input = ggml_new_tensor_4d(graph_ctx, GGML_TYPE_F32,
            image->ne[0], image->ne[1], image->ne[2], image->ne[3]);
    }
    ggml_set_name(input, "taesd_image_input");
    ggml_set_input(input);

    struct ggml_tensor * output = taesd_build_encoder_graph(ctx, graph_ctx, graph, input);
    if (!output) {
        ggml_free(graph_ctx);
        return nullptr;
    }

    ggml_set_output(output);

    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));
    if (!allocr) {
        fprintf(stderr, "%s: failed to create graph allocator\n", __func__);
        ggml_free(graph_ctx);
        return nullptr;
    }

    if (!ggml_gallocr_reserve(allocr, graph)) {
        fprintf(stderr, "%s: failed to reserve graph memory\n", __func__);
        ggml_gallocr_free(allocr);
        ggml_free(graph_ctx);
        return nullptr;
    }

    if (!ggml_gallocr_alloc_graph(allocr, graph)) {
        fprintf(stderr, "%s: failed to allocate graph tensors\n", __func__);
        ggml_gallocr_free(allocr);
        ggml_free(graph_ctx);
        return nullptr;
    }

    ggml_backend_tensor_set(input, image->data, 0, ggml_nbytes(image));

    enum ggml_status status = ggml_backend_graph_compute(ctx->backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "%s: graph computation failed with status %d\n", __func__, (int)status);
        ggml_gallocr_free(allocr);
        ggml_free(graph_ctx);
        return nullptr;
    }

    int64_t out_dims[4] = { output->ne[0], output->ne[1], output->ne[2], output->ne[3] };
    struct ggml_tensor * result = ggml_new_tensor_4d(gctx, GGML_TYPE_F32,
        out_dims[0], out_dims[1], out_dims[2], out_dims[3]);

    ggml_backend_tensor_get(output, result->data, 0, ggml_nbytes(output));

    ggml_gallocr_free(allocr);
    ggml_free(graph_ctx);

    return result;
}
