// Llama VAE (Variational Autoencoder) Implementation
//
// Implements the VAE encoder and decoder for Stable Diffusion style models.
// The VAE compresses images to a latent space (encoder) and reconstructs
// them back to pixel space (decoder).
//
// Architecture reference:
// - Based on diffusers AutoencoderKL and stable-diffusion.cpp
// - Encoder: Conv_in -> DownBlocks -> Mid Block -> Conv_out (quant_conv)
// - Decoder: Conv_in (post_quant_conv) -> Mid Block -> UpBlocks -> Conv_out
//
// References:
// - https://github.com/huggingface/diffusers
// - https://github.com/leejet/stable-diffusion.cpp

#include "llama-vae.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <atomic>
#include "gguf.h"
#include <mutex>

#include <algorithm>
#include <cassert>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <regex>
#include <string>
#include <vector>

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267) // possible loss of data
#endif

//
// Constants
//

static constexpr float VAE_EPS = 1e-6f;
static constexpr int VAE_DOWNSCALE_FACTOR = 8;

//
// VAE weight tensors
//

struct vae_resnet_block {
    struct ggml_tensor * norm1;
    struct ggml_tensor * norm1_bias;
    struct ggml_tensor * conv1;
    struct ggml_tensor * norm2;
    struct ggml_tensor * norm2_bias;
    struct ggml_tensor * conv2;
    struct ggml_tensor * nin_shortcut;  // If in_channels != out_channels

    // Bias tensors
    struct ggml_tensor * conv1_bias;
    struct ggml_tensor * conv2_bias;
    struct ggml_tensor * nin_shortcut_bias;
};

struct vae_attention_block {
    struct ggml_tensor * norm;
    struct ggml_tensor * norm_bias;
    struct ggml_tensor * q;
    struct ggml_tensor * k;
    struct ggml_tensor * v;
    struct ggml_tensor * proj_out;

    // Bias tensors
    struct ggml_tensor * q_bias;
    struct ggml_tensor * k_bias;
    struct ggml_tensor * v_bias;
    struct ggml_tensor * proj_out_bias;
};

struct vae_down_block {
    std::vector<vae_resnet_block> resnets;
    struct ggml_tensor * downsample;
    struct ggml_tensor * downsample_bias;
};

struct vae_up_block {
    std::vector<vae_resnet_block> resnets;
    struct ggml_tensor * upsample;
    struct ggml_tensor * upsample_bias;
};

struct vae_mid_block {
    vae_resnet_block resnet1;
    vae_attention_block attn;
    vae_resnet_block resnet2;
};

struct vae_encoder {
    struct ggml_tensor * conv_in;
    struct ggml_tensor * conv_in_bias;

    std::vector<vae_down_block> down_blocks;
    vae_mid_block mid_block;

    struct ggml_tensor * norm_out;
    struct ggml_tensor * norm_out_bias;
    struct ggml_tensor * conv_out;
    struct ggml_tensor * conv_out_bias;

    struct ggml_tensor * quant_conv;
    struct ggml_tensor * quant_conv_bias;
};

struct vae_decoder {
    struct ggml_tensor * post_quant_conv;
    struct ggml_tensor * post_quant_conv_bias;

    struct ggml_tensor * conv_in;
    struct ggml_tensor * conv_in_bias;

    vae_mid_block mid_block;
    std::vector<vae_up_block> up_blocks;

    struct ggml_tensor * norm_out;
    struct ggml_tensor * norm_out_bias;
    struct ggml_tensor * conv_out;
    struct ggml_tensor * conv_out_bias;
};

//
// 3D VAE structures for Qwen-Image (causal video VAE)
//

struct vae_resnet_block_3d {
    struct ggml_tensor * norm1;      // .residual.0.gamma
    struct ggml_tensor * conv1;      // .residual.2.weight_d3
    struct ggml_tensor * conv1_bias; // .residual.2.bias
    struct ggml_tensor * norm2;      // .residual.3.gamma
    struct ggml_tensor * conv2;      // .residual.6.weight_d3
    struct ggml_tensor * conv2_bias; // .residual.6.bias
    struct ggml_tensor * shortcut;   // .shortcut.weight (if channels differ)
    struct ggml_tensor * shortcut_bias;
};

struct vae_attention_block_3d {
    struct ggml_tensor * norm;       // .norm.gamma
    struct ggml_tensor * to_qkv;     // .to_qkv.weight [1,1,C,3C] - combined Q/K/V
    struct ggml_tensor * to_qkv_bias;
    struct ggml_tensor * proj_out;   // .proj.weight
    struct ggml_tensor * proj_out_bias;
};

struct vae_upsample_3d {
    struct ggml_tensor * conv;       // .resample.1.weight (spatial upsample conv)
    struct ggml_tensor * conv_bias;
    struct ggml_tensor * time_conv;      // .time_conv.weight_d3 (temporal upsample, blocks 3 and 7 only)
    struct ggml_tensor * time_conv_bias;
};

struct vae_downsample_3d {
    struct ggml_tensor * conv;           // .resample.1.weight (spatial downsample, stride-2)
    struct ggml_tensor * conv_bias;
    struct ggml_tensor * time_conv;      // .time_conv.weight_d3 (temporal downsample, blocks 5 and 8 only)
    struct ggml_tensor * time_conv_bias;
};

struct vae_decoder_3d {
    struct ggml_tensor * conv_in;    // [3,3,48,384] for Qwen-Image
    struct ggml_tensor * conv_in_bias;

    vae_resnet_block_3d mid_resnet1;
    vae_attention_block_3d mid_attn;
    vae_resnet_block_3d mid_resnet2;

    // 15 flat up blocks (indices 0-14)
    // Resnets at: 0,1,2, 4,5,6, 8,9,10, 12,13,14
    // Upsamples at: 3, 7, 11
    vae_resnet_block_3d up_blocks[19];
    vae_upsample_3d upsamples[4];

    struct ggml_tensor * norm_out;   // conv_out.0.gamma
    struct ggml_tensor * conv_out;   // conv_out.2.weight_d3
    struct ggml_tensor * conv_out_bias;
};

struct vae_encoder_3d {
    struct ggml_tensor * conv_in;    // [3,3,9,96] — CausalConv3d(3→96, 3×3×3)
    struct ggml_tensor * conv_in_bias;

    // 11 flat down blocks (indices 0-10)
    // Resnets at: 0,1, 3,4, 6,7, 9,10
    // Downsamples at: 2, 5, 8
    vae_resnet_block_3d down_blocks[14];
    vae_downsample_3d downsamples[4];

    vae_resnet_block_3d mid_resnet1;
    vae_attention_block_3d mid_attn;
    vae_resnet_block_3d mid_resnet2;

    struct ggml_tensor * norm_out;   // conv_out.0.gamma
    struct ggml_tensor * conv_out;   // conv_out.2.weight_d3 — CausalConv3d(384→32, 3×3×3)
    struct ggml_tensor * conv_out_bias;
};

//
// DC-AE structures (Deep Compression Autoencoder for Sana)
//

// DC-AE ResBlock: conv1(3x3) → SiLU → conv2(3x3, no bias) → RMSNorm → + residual
struct dcae_resblock {
    struct ggml_tensor * conv1_w;     // [C, C, 3, 3]
    struct ggml_tensor * conv1_b;     // [C]
    struct ggml_tensor * conv2_w;     // [C, C, 3, 3] (no bias)
    struct ggml_tensor * norm_w;      // [C] RMSNorm weight
    struct ggml_tensor * norm_b;      // [C] RMSNorm bias
};

// DC-AE linear attention (SanaMultiscaleLinearAttention)
struct dcae_linear_attn {
    struct ggml_tensor * to_qkv_w;    // [3*C, C, 1, 1] combined Q/K/V
    struct ggml_tensor * to_qkv_b;    // [3*C]
    struct ggml_tensor * aggreg_w;    // [C, 1, ks, ks] depthwise conv for K multiscale (ks=5)
    struct ggml_tensor * aggreg_b;    // [C]
    struct ggml_tensor * proj_w;      // [C, C, 1, 1]
    struct ggml_tensor * proj_b;      // [C]
    struct ggml_tensor * norm_w;      // [C] RMSNorm weight
    struct ggml_tensor * norm_b;      // [C] RMSNorm bias
};

// DC-AE GLUMBConv (same structure as DiT GLUMBConv + RMSNorm)
struct dcae_glumbconv {
    struct ggml_tensor * conv_up_w;   // [C*expand*2, C, 1, 1]
    struct ggml_tensor * conv_up_b;   // [C*expand*2]
    struct ggml_tensor * conv_dw_w;   // [C*expand*2, 1, 3, 3] depthwise
    struct ggml_tensor * conv_dw_b;   // [C*expand*2]
    struct ggml_tensor * conv_down_w; // [C, C*expand, 1, 1]
    struct ggml_tensor * conv_down_b; // [C]
    struct ggml_tensor * norm_w;      // [C] RMSNorm (applied to output, per-channel)
    struct ggml_tensor * norm_b;      // [C]
};

// DC-AE EfficientViTBlock: linear_attn → GLUMBConv (both with residual)
struct dcae_efficientvit_block {
    dcae_linear_attn attn;
    dcae_glumbconv conv_out;
};

// DC-AE upsample block: interpolate 2x → Conv2d 3x3 (+ shortcut)
struct dcae_upsample {
    struct ggml_tensor * conv_w;      // [C_out, C_in, 3, 3]
    struct ggml_tensor * conv_b;      // [C_out]
};

// DC-AE decoder stage: optional upsample + N blocks (ResBlock or EfficientViTBlock)
struct dcae_decoder_stage {
    dcae_upsample upsample;           // Present for stages 1-5 (not stage 0)
    bool has_upsample;
    bool is_efficientvit;             // true = EfficientViTBlock, false = ResBlock

    // Blocks (up to 3 per stage)
    std::vector<dcae_resblock> resblocks;
    std::vector<dcae_efficientvit_block> evit_blocks;
};

struct dcae_decoder {
    struct ggml_tensor * conv_in_w;   // [1024, 32, 3, 3]
    struct ggml_tensor * conv_in_b;   // [1024]

    // 6 stages (processed in reverse order: stage 5 first, stage 0 last)
    dcae_decoder_stage stages[6];

    struct ggml_tensor * norm_out_w;  // [128] RMSNorm weight
    struct ggml_tensor * norm_out_b;  // [128] RMSNorm bias
    struct ggml_tensor * conv_out_w;  // [3, 128, 3, 3]
    struct ggml_tensor * conv_out_b;  // [3]

    // Config
    int in_shortcut_repeats;          // block_out_channels[-1] / latent_channels = 32
    int attention_head_dim;           // 32
};

//
// Internal context structure
//

// Streaming feature cache for the 3D causal decoder (Wan / Qwen-Image).
//
// Wan's VAE is a CAUSAL 3D autoencoder with temporal compression 4. The
// reference (diffusers 0.40 `AutoencoderKLWan._decode`) decodes ONE latent
// frame per call and carries, for every temporal convolution in the decoder, a
// cache of the last <=2 frames of that convolution's INPUT. The cache is what
// makes chunk i's causal padding be chunk i-1's real activations instead of
// zeros -- i.e. it is what makes a streamed decode equal to a whole-clip
// decode. Without it every latent frame decodes as if it were frame 0, which is
// exactly the defect this replaces.
//
// One slot per temporal-conv site, visited in a FIXED order by the graph
// builder (`idx` counts sites as they are emitted, mirroring the reference's
// `feat_idx`). A slot holds the last min(2, frames_seen) frames in this file's
// [W, H, T, C] ggml order. `n == 0` means "stream not started": the conv falls
// back to the reference's zero causal padding, which is the correct behaviour
// both for the first chunk and for the two `time_conv` sites, whose stream
// deliberately starts at chunk 1 (see the "Rep" branch of `WanResample`).
struct vae_causal_cache {
    struct slot {
        std::vector<float> data;                    // [W, H, n, C], n = ne[2]
        int64_t ne[4] = { 0, 0, 0, 0 };
    };
    std::vector<slot> slots;
    int  idx        = 0;      // next site index, reset before each chunk
    bool first_chunk = false; // chunk 0: the two time_convs are skipped entirely

    // Per-chunk graph plumbing, rebuilt with the graph and read back after it
    // computes. The cache-out nodes hang off the conv INPUT, not off the
    // decoder output, so nothing reaches them from the output tensor and they
    // have to be expanded into the graph by hand or they are never computed.
    std::vector<struct ggml_tensor *> in_nodes;    // parallel to slot index
    std::vector<struct ggml_tensor *> out_nodes;
};

struct llama_vae_ctx {
    llama_vae_params params;

    // GGML context for weights
    struct ggml_context * ctx_weights;

    // Backend for computation
    ggml_backend_t backend;
    ggml_backend_buffer_t buffer;

    // Weight tensors
    vae_encoder encoder;
    vae_decoder decoder;
    vae_decoder_3d decoder_3d;  // 3D causal VAE decoder for Qwen-Image/Wan
    vae_encoder_3d encoder_3d;  // 3D causal VAE encoder for Qwen-Image/Wan
    dcae_decoder dcae_dec;      // DC-AE decoder for Sana

    // Tensor map for loading
    std::map<std::string, struct ggml_tensor *> tensors;

    // Tiling options for memory optimization
    llama_vae_tile_options tile_options;

    // FLUX2 batch norm statistics (on 128-ch patchified latent)
    float bn_running_mean[128];
    float bn_running_var[128];
    bool has_batch_norm;

    // Set only for the duration of one llama_vae_decode_video_3d chunk.
    // Null everywhere else, which is what keeps every pre-existing decode --
    // Qwen-Image stills and the wan single-frame path -- on the exact graph it
    // had before the temporal path existed.
    vae_causal_cache * decode3d_cache = nullptr;

    // Where these weights came from, kept so a device-full render can rebuild
    // the identical VAE in host memory instead of degrading to tiling. Empty
    // for contexts built by llama_vae_create() without a file.
    std::string model_path;

    // Lazily built host twin of THIS VAE, and the lock that keeps two renders
    // from building it at once. Owned by, and freed with, the device context.
    struct llama_vae_ctx * host_mirror = nullptr;
    std::mutex                  host_mirror_mutex;
    bool                        host_mirror_failed = false;
    bool                        is_host_mirror = false;
};

//
// Default parameters
//

struct llama_vae_params llama_vae_default_params(enum llama_vae_type type) {
    struct llama_vae_params params = {};

    params.vae_type = type;
    params.in_channels = 3;
    params.out_channels = 3;
    params.latent_channels = 4;
    params.n_blocks = 4;
    params.layers_per_block = 2;
    params.norm_num_groups = 32;
    params.double_z = true;
    params.mid_block_add_attention = true;
    params.attention_head_dim = 1;

    // Block output channels
    params.block_out_channels[0] = 128;
    params.block_out_channels[1] = 256;
    params.block_out_channels[2] = 512;
    params.block_out_channels[3] = 512;

    // Scaling factors depend on model type
    switch (type) {
        case LLAMA_VAE_TYPE_SD15:
        case LLAMA_VAE_TYPE_SD20:
            params.scaling_factor = 0.18215f;
            params.shift_factor = 0.0f;
            break;
        case LLAMA_VAE_TYPE_SDXL:
            params.scaling_factor = 0.13025f;
            params.shift_factor = 0.0f;
            break;
        case LLAMA_VAE_TYPE_SD3:
            params.scaling_factor = 1.5305f;
            params.shift_factor = 0.0609f;
            params.latent_channels = 16;
            break;
        case LLAMA_VAE_TYPE_FLUX:
            params.scaling_factor = 0.3611f;
            params.shift_factor = 0.1159f;
            params.latent_channels = 16;
            break;
        case LLAMA_VAE_TYPE_FLUX2:
            // FLUX2 VAE: 32 latent channels, BatchNorm on 128-ch patchified space
            params.scaling_factor = 1.0f;   // No global scaling (batch norm handles normalization)
            params.shift_factor = 0.0f;
            params.latent_channels = 32;
            break;
        case LLAMA_VAE_TYPE_QWEN_IMAGE:
            // Qwen-Image 3D causal VAE
            params.scaling_factor = 0.3611f;
            params.shift_factor = 0.1159f;
            params.latent_channels = 16;
            params.is_3d = true;
            params.temporal_frames = 3;
            // Different block structure: 96 -> 192 -> 384 -> 384
            params.block_out_channels[0] = 96;
            params.block_out_channels[1] = 192;
            params.block_out_channels[2] = 384;
            params.block_out_channels[3] = 384;
            break;
        case LLAMA_VAE_TYPE_QWEN_IMAGE_21:
            // Qwen-Image-2.1 VAE has a 64-channel external latent.
            params.in_channels = 4;
            params.out_channels = 4;
            params.latent_channels = 64;
            // Encoder head/quant conv emits 128 channels; retain its mean half
            // as the 64-channel diffusion latent, exactly as AutoencoderKLQwenImage21.
            params.double_z = true;
            params.scaling_factor = 1.0f;
            params.shift_factor = 0.0f;
            params.is_3d = true;
            params.temporal_frames = 4;
            params.n_blocks = 5;
            params.block_out_channels[0] = 96;
            params.block_out_channels[1] = 192;
            params.block_out_channels[2] = 384;
            params.block_out_channels[3] = 768;
            params.block_out_channels[4] = 768;
            params.layers_per_block = 2;
            params.mid_block_add_attention = true;
            params.attention_head_dim = 1;
            break;
        case LLAMA_VAE_TYPE_DCAE:
            // DC-AE (Deep Compression Autoencoder) for Sana
            params.scaling_factor = 0.41407f;
            params.shift_factor = 0.0f;
            params.latent_channels = 32;
            params.double_z = false;
            params.mid_block_add_attention = false;
            params.attention_head_dim = 32;
            break;
        default:
            params.scaling_factor = 0.18215f;
            params.shift_factor = 0.0f;
            break;
    }

    return params;
}

//
// Utility functions
//

const char * llama_vae_type_name(enum llama_vae_type type) {
    switch (type) {
        case LLAMA_VAE_TYPE_SD15:       return "SD 1.5";
        case LLAMA_VAE_TYPE_SD20:       return "SD 2.0/2.1";
        case LLAMA_VAE_TYPE_SDXL:       return "SDXL";
        case LLAMA_VAE_TYPE_SD3:        return "SD3";
        case LLAMA_VAE_TYPE_FLUX:       return "FLUX";
        case LLAMA_VAE_TYPE_FLUX2:      return "FLUX2 (32-ch)";
        case LLAMA_VAE_TYPE_QWEN_IMAGE: return "Qwen-Image 3D";
        case LLAMA_VAE_TYPE_QWEN_IMAGE_21: return "Qwen-Image-2.1 3D";
        case LLAMA_VAE_TYPE_DCAE:       return "DC-AE";
        case LLAMA_VAE_TYPE_UNKNOWN:    return "Unknown";
        default:                             return "Invalid";
    }
}

float llama_vae_get_scaling_factor(const struct llama_vae_ctx * ctx) {
    if (!ctx) return 0.18215f;
    return ctx->params.scaling_factor;
}

float llama_vae_get_shift_factor(const struct llama_vae_ctx * ctx) {
    if (!ctx) return 0.0f;
    return ctx->params.shift_factor;
}

int llama_vae_get_downscale_factor(const struct llama_vae_ctx * ctx) {
    if (ctx && ctx->params.vae_type == LLAMA_VAE_TYPE_QWEN_IMAGE_21) return 16;
    return VAE_DOWNSCALE_FACTOR;
}

int llama_vae_get_latent_channels(const struct llama_vae_ctx * ctx) {
    if (!ctx) return 4;
    return ctx->params.latent_channels;
}

struct llama_vae_params llama_vae_get_params(const struct llama_vae_ctx * ctx) {
    if (!ctx) {
        return llama_vae_default_params(LLAMA_VAE_TYPE_SD15);
    }
    return ctx->params;
}

//
// VAE tiling options
//

struct llama_vae_tile_options llama_vae_default_tiling(void) {
    struct llama_vae_tile_options options = {};
    options.enabled = false;
    options.tile_size = 512;
    options.tile_overlap = 64;
    return options;
}

void llama_vae_set_tiling(
    struct llama_vae_ctx * ctx,
    struct llama_vae_tile_options options
) {
    if (!ctx) return;
    ctx->tile_options = options;
}

struct llama_vae_tile_options llama_vae_get_tiling(
    const struct llama_vae_ctx * ctx
) {
    if (!ctx) {
        return llama_vae_default_tiling();
    }
    return ctx->tile_options;
}

//
// Latent space utilities
//

void llama_vae_scale_latents(struct llama_vae_ctx * ctx, struct ggml_tensor * latents) {
    if (!ctx || !latents) return;

    float scale = ctx->params.scaling_factor;
    int n = ggml_nelements(latents);
    float * data = (float *)latents->data;

    for (int i = 0; i < n; i++) {
        data[i] *= scale;
    }
}

void llama_vae_unscale_latents(struct llama_vae_ctx * ctx, struct ggml_tensor * latents) {
    if (!ctx || !latents) return;

    float scale = ctx->params.scaling_factor;
    if (scale == 0.0f) return;

    int n = ggml_nelements(latents);
    float * data = (float *)latents->data;

    for (int i = 0; i < n; i++) {
        data[i] /= scale;
    }
}

void llama_vae_shift_latents(struct llama_vae_ctx * ctx, struct ggml_tensor * latents) {
    if (!ctx || !latents) return;

    float shift = ctx->params.shift_factor;
    if (shift == 0.0f) return;

    int n = ggml_nelements(latents);
    float * data = (float *)latents->data;

    for (int i = 0; i < n; i++) {
        data[i] -= shift;
    }
}

void llama_vae_unshift_latents(struct llama_vae_ctx * ctx, struct ggml_tensor * latents) {
    if (!ctx || !latents) return;

    float shift = ctx->params.shift_factor;
    if (shift == 0.0f) return;

    int n = ggml_nelements(latents);
    float * data = (float *)latents->data;

    for (int i = 0; i < n; i++) {
        data[i] += shift;
    }
}

bool llama_vae_has_batch_norm(const struct llama_vae_ctx * ctx) {
    if (!ctx) return false;
    return ctx->has_batch_norm;
}

const float * llama_vae_get_bn_mean(const struct llama_vae_ctx * ctx) {
    if (!ctx || !ctx->has_batch_norm) return nullptr;
    return ctx->bn_running_mean;
}

const float * llama_vae_get_bn_var(const struct llama_vae_ctx * ctx) {
    if (!ctx || !ctx->has_batch_norm) return nullptr;
    return ctx->bn_running_var;
}

//
// Graph building helpers
//

// Cast tensor to F32 if needed (for mixed precision support)
static struct ggml_tensor * vae_cast_f32(
    struct ggml_context * ctx,
    struct ggml_tensor * x
) {
    if (!x) return nullptr;
    if (x->type == GGML_TYPE_F32) return x;
    return ggml_cast(ctx, x, GGML_TYPE_F32);
}

// Reshape weight for broadcasting with group norm
// Handles both 1D [C] and 4D [1,1,1,C] or [1,1,C,1] gamma tensors
static struct ggml_tensor * vae_reshape_gamma_for_broadcast(
    struct ggml_context * ctx,
    struct ggml_tensor * weight
) {
    if (!weight) return nullptr;

    // Cast to F32 if needed
    struct ggml_tensor * w = vae_cast_f32(ctx, weight);

    int64_t n_elem = ggml_nelements(w);

    // Check if already in correct broadcast shape [1, 1, C, 1]
    if (w->ne[0] == 1 && w->ne[1] == 1 && w->ne[3] == 1 && w->ne[2] == n_elem) {
        return w;
    }

    // ComfyUI format: [1, 1, 1, C] - reshape to [1, 1, C, 1]
    if (w->ne[0] == 1 && w->ne[1] == 1 && w->ne[2] == 1 && w->ne[3] == n_elem) {
        return ggml_reshape_4d(ctx, w, 1, 1, n_elem, 1);
    }

    // 1D case: [C] or [C, 1, 1, 1] - reshape to [1, 1, C, 1]
    return ggml_reshape_4d(ctx, w, 1, 1, n_elem, 1);
}

// Apply group norm + silu activation
static struct ggml_tensor * vae_group_norm_silu(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * weight,
    struct ggml_tensor * bias,
    int n_groups,
    float eps
) {
    // Group norm
    x = ggml_group_norm(ctx, x, n_groups, eps);

    // Apply scale (weight)
    if (weight) {
        struct ggml_tensor * w = vae_reshape_gamma_for_broadcast(ctx, weight);
        x = ggml_mul(ctx, x, w);
    }

    // Apply bias (beta)
    if (bias) {
        struct ggml_tensor * b = vae_reshape_gamma_for_broadcast(ctx, bias);
        x = ggml_add(ctx, x, b);
    }

    // SiLU activation
    x = ggml_silu(ctx, x);

    return x;
}

// Apply group norm only (no activation)
static struct ggml_tensor * vae_group_norm(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * weight,
    struct ggml_tensor * bias,
    int n_groups,
    float eps
) {
    // Group norm
    x = ggml_group_norm(ctx, x, n_groups, eps);

    // Apply scale (weight)
    if (weight) {
        struct ggml_tensor * w = vae_reshape_gamma_for_broadcast(ctx, weight);
        x = ggml_mul(ctx, x, w);
    }

    // Apply bias (beta)
    if (bias) {
        struct ggml_tensor * b = vae_reshape_gamma_for_broadcast(ctx, bias);
        x = ggml_add(ctx, x, b);
    }

    return x;
}

// RMS norm for 3D VAE (Wan-style)
// x: [W, H, T, C] — permute to [C, W, H, T] so ggml_rms_norm operates on ne[0]=C
// Reference: stable-diffusion.cpp/wan.hpp RMS_norm::forward (line 104)
static struct ggml_tensor * vae_rms_norm_3d(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * weight,
    float eps
) {
    // Permute [W, H, T, C] → [C, W, H, T] to put channels as ne[0]
    // ggml_permute semantics: ne[axis_i] = a->ne[i] (axis_i = destination of dim i)
    // dim0(W)→pos1, dim1(H)→pos2, dim2(T)→pos3, dim3(C)→pos0
    struct ggml_tensor * xp = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 3, 0));

    // RMS norm over ne[0]=C
    xp = ggml_rms_norm(ctx, xp, eps);

    // Apply gamma as 1D [C] — broadcasts over W, H, T
    if (weight) {
        struct ggml_tensor * w = vae_cast_f32(ctx, weight);
        w = ggml_reshape_1d(ctx, w, ggml_nelements(w));
        xp = ggml_mul(ctx, xp, w);
    }

    // Permute back [C, W, H, T] → [W, H, T, C]
    // dim0(C)→pos3, dim1(W)→pos0, dim2(H)→pos1, dim3(T)→pos2
    xp = ggml_cont(ctx, ggml_permute(ctx, xp, 3, 0, 1, 2));

    return xp;
}

// RMS norm + SiLU for 3D VAE
static struct ggml_tensor * vae_rms_norm_silu_3d(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * weight,
    float eps
) {
    x = vae_rms_norm_3d(ctx, x, weight, eps);
    x = ggml_silu(ctx, x);
    return x;
}

// Convolution with optional bias
static struct ggml_tensor * vae_conv2d(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * weight,
    struct ggml_tensor * bias,
    int stride,
    int padding
) {
    // Cast weight to F32 if needed for CPU backend compatibility
    struct ggml_tensor * w = vae_cast_f32(ctx, weight);

    // GGML conv_2d expects weight shape: [KW, KH, IC, OC]
    // Input shape: [W, H, C, N]
    x = ggml_conv_2d(ctx, w, x, stride, stride, padding, padding, 1, 1);

    // Add bias if present
    if (bias) {
        // Cast bias to F32 if needed
        struct ggml_tensor * b = vae_cast_f32(ctx, bias);
        // Bias shape: [OC] needs to be broadcast
        b = ggml_reshape_4d(ctx, b, 1, 1, b->ne[0], 1);
        x = ggml_add(ctx, x, b);
    }

    return x;
}

// Build a ResNet block
static struct ggml_tensor * vae_build_resnet_block(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    const vae_resnet_block * block,
    int in_channels,
    int out_channels,
    int n_groups,
    float eps
) {
    struct ggml_tensor * residual = x;

    // First conv: norm1 -> silu -> conv1
    x = vae_group_norm_silu(ctx, x, block->norm1, block->norm1_bias, n_groups, eps);
    x = vae_conv2d(ctx, x, block->conv1, block->conv1_bias, 1, 1);

    // Second conv: norm2 -> silu -> conv2
    x = vae_group_norm_silu(ctx, x, block->norm2, block->norm2_bias, n_groups, eps);
    x = vae_conv2d(ctx, x, block->conv2, block->conv2_bias, 1, 1);

    // Shortcut
    if (in_channels != out_channels) {
        residual = vae_conv2d(ctx, residual, block->nin_shortcut, block->nin_shortcut_bias, 1, 0);
    }

    // Residual connection
    x = ggml_add(ctx, x, residual);

    return x;
}

// Build self-attention block
// VAE attention uses conv 1x1 for Q/K/V projections
static struct ggml_tensor * vae_build_attention_block(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    const vae_attention_block * block,
    int channels,
    int n_groups,
    float eps
) {
    struct ggml_tensor * residual = x;

    // Get spatial dimensions: x is [W, H, C, N]
    int64_t w = x->ne[0];
    int64_t h = x->ne[1];
    int64_t c = x->ne[2];
    int64_t n = x->ne[3];

    // Group norm
    x = vae_group_norm(ctx, x, block->norm, block->norm_bias, n_groups, eps);

    // Q, K, V projections using conv 1x1
    // Weight tensors should have shape [1, 1, C, C] (ggml conv2d format)
    // But some GGUF files store them as [C, C, 1, 1] (PyTorch order) — fix up if needed
    auto fix_1x1_weight = [](struct ggml_context * c, struct ggml_tensor * w) -> struct ggml_tensor * {
        if (w && w->ne[2] <= 1 && w->ne[3] <= 1 && w->ne[0] > 1 && w->ne[1] > 1) {
            // Weight stored in PyTorch order [C_out, C_in, 1, 1] → reshape to ggml conv2d [1, 1, C_in, C_out]
            return ggml_reshape_4d(c, w, 1, 1, w->ne[0], w->ne[1]);
        }
        return w;
    };
    struct ggml_tensor * q = vae_conv2d(ctx, x, fix_1x1_weight(ctx, block->q), block->q_bias, 1, 0);
    struct ggml_tensor * k = vae_conv2d(ctx, x, fix_1x1_weight(ctx, block->k), block->k_bias, 1, 0);
    struct ggml_tensor * v = vae_conv2d(ctx, x, fix_1x1_weight(ctx, block->v), block->v_bias, 1, 0);

    // q, k, v are now [W, H, C, N]
    // Reshape for attention computation: [W, H, C, N] -> [W*H, C, N]
    q = ggml_reshape_3d(ctx, q, w * h, c, n);
    k = ggml_reshape_3d(ctx, k, w * h, c, n);
    v = ggml_reshape_3d(ctx, v, w * h, c, n);

    // For batch matmul, we need: [C, W*H, N] for k and v
    // Permute q, k, v to [C, W*H, N] for proper attention
    q = ggml_cont(ctx, ggml_permute(ctx, q, 1, 0, 2, 3)); // [C, W*H, N]
    k = ggml_cont(ctx, ggml_permute(ctx, k, 1, 0, 2, 3)); // [C, W*H, N]
    v = ggml_cont(ctx, ggml_permute(ctx, v, 1, 0, 2, 3)); // [C, W*H, N]

    // Scale query by 1/sqrt(channels)
    float scale = 1.0f / sqrtf((float)channels);
    q = ggml_scale(ctx, q, scale);

    // Attention: softmax(Q^T @ K) @ V^T
    // Q: [C, W*H, N], K: [C, W*H, N]
    // Q^T @ K = [W*H, C, N] @ [C, W*H, N] -> [W*H, W*H, N]
    struct ggml_tensor * attn = ggml_mul_mat(ctx, k, q);  // [W*H, W*H, N]
    attn = ggml_soft_max(ctx, attn);

    // attn @ V: [W*H, W*H, N] @ [C, W*H, N]^T = [W*H, W*H, N] @ [W*H, C, N]
    // ggml_mul_mat(a, b) -> b @ a^T, so we do mul_mat(v^T, attn)
    // v is [C, W*H, N], we need [W*H, C, N]
    struct ggml_tensor * v_t = ggml_cont(ctx, ggml_permute(ctx, v, 1, 0, 2, 3)); // [W*H, C, N]
    x = ggml_mul_mat(ctx, v_t, attn); // [C, W*H, N]

    // Permute back: [C, W*H, N] -> [W*H, C, N] -> reshape to [W, H, C, N]
    x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 0, 2, 3)); // [W*H, C, N]
    x = ggml_reshape_4d(ctx, x, w, h, c, n);

    // Output projection using conv 1x1
    x = vae_conv2d(ctx, x, fix_1x1_weight(ctx, block->proj_out), block->proj_out_bias, 1, 0);

    // Residual connection
    x = ggml_add(ctx, x, residual);

    return x;
}

// Build mid block (resnet -> attn -> resnet)
static struct ggml_tensor * vae_build_mid_block(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    const vae_mid_block * block,
    int channels,
    int n_groups,
    float eps,
    bool add_attention
) {
    // First ResNet
    x = vae_build_resnet_block(ctx, x, &block->resnet1, channels, channels, n_groups, eps);

    // Attention
    if (add_attention) {
        x = vae_build_attention_block(ctx, x, &block->attn, channels, n_groups, eps);
    }

    // Second ResNet
    x = vae_build_resnet_block(ctx, x, &block->resnet2, channels, channels, n_groups, eps);

    return x;
}

// Downsample: stride-2 conv with asymmetric padding
static struct ggml_tensor * vae_downsample(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * weight,
    struct ggml_tensor * bias
) {
    // Asymmetric padding: pad right (dim 0) and bottom (dim 1) by 1
    // ggml_pad(ctx, x, p0, p1, p2, p3) pads right side of each dimension
    // For [W, H, C, N]: pad W by 1, pad H by 1, no padding on C and N
    x = ggml_pad(ctx, x, 1, 1, 0, 0);
    x = vae_conv2d(ctx, x, weight, bias, 2, 0);
    return x;
}

// Upsample: nearest neighbor interpolation + conv
static struct ggml_tensor * vae_upsample(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * weight,
    struct ggml_tensor * bias
) {
    // Upscale by 2x using nearest neighbor
    x = ggml_upscale(ctx, x, 2, GGML_SCALE_MODE_NEAREST);

    // Conv to refine
    x = vae_conv2d(ctx, x, weight, bias, 1, 1);

    return x;
}

//
// 3D VAE graph building functions for Qwen-Image
//

// ---- the per-dispatch time bound for this VAE's ggml_conv_3d ---------------
//
// DUPLICATED FROM `ltx2_vae_device_im2col_budget` (src/llama-ltx2-vae.cpp),
// DELIBERATELY, AND THE TWO MUST MOVE TOGETHER. `llama-vae` links only the
// base `llama` library; calling the LTX-2.5 one would drag a 22B video
// model's encoder, audio VAE and GPU-reset machinery into every image binary
// for thirty lines of device query. test-vae asserts the two return the SAME
// number for the same backend, so a constant that drifts here is a test
// failure rather than a silent divergence.
//
// WHY THERE IS A BOUND AT ALL. ggml_conv_3d is im2col_3d + mul_mat, and the
// im2col is OW*OH*OD rows of IC*KD*KH*KW floats materialised in ONE tensor.
// ggml-vulkan's supports_op refuses any op whose source or destination exceeds
// the device's max_buffer_size (4 GiB on RADV GFX1151) before it looks at the
// op, so an im2col ABOVE 4 GiB falls back to the CPU -- slow, but correct. The
// danger is the band JUST UNDER it: a 2-4 GiB im2col runs on-device as a single
// mul_mat dispatch, and 4 GiB was measured at ~1.95 s against an amdgpu compute
// ring that gives up at ~2.0 s. A killed dispatch is "recovered" by
// force-signalling the fence: ggml sees a successful submission, the decode
// completes, the server returns 200, and the output buffer holds whatever was
// in it when the queue died. Silent corruption, not an error.
//
// That band is REACHED, at every resolution this VAE is used at. With T=1 and
// 3x3x3 kernels the im2col is OW*OH * IC*27 * 4 B, so at 512x512 the six
// 96-channel convs of the last up-block and conv_out are 2.53 GiB EACH -- the
// middle of the band. (At 1024x1024 those same convs are 10.1 GiB and are
// refused to the CPU instead; it is the smaller images that are exposed.)
//
// The 256 MiB ceiling is the LTX-2.5 derivation, unchanged: ~2.0 s ring timeout
// / 5x margin = 400 ms per dispatch, at a measured 0.787 ms/MiB on the slowest
// fleet host under load = 508 MiB, rounded down to a power of two. See the long
// comment on ltx2_vae_device_im2col_budget for the measurements.
//
// CUDA IS UNTOUCHED. Its buffer type declares SIZE_MAX -- the marker for "this
// device publishes no allocation limit" -- and SIZE_MAX means no chunking, so
// the whole-conv path and its timings are exactly what they were. The same is
// true of the CPU backend, which is this VAE's default.
static constexpr double VAE_CONV3D_MS_PER_MIB_SLOWEST  = 0.787;
static constexpr size_t VAE_CONV3D_DISPATCH_CHUNK_BYTES = 256ull * 1024 * 1024;

size_t llama_vae_conv3d_dispatch_cap_bytes(void) {
    if (const char * ms = getenv("LLAMA_VAE_CONV_DISPATCH_MS")) {
        const double want_ms = atof(ms);
        if (want_ms > 0.0) {
            const double mib = want_ms / VAE_CONV3D_MS_PER_MIB_SLOWEST;
            return mib < 1.0 ? (size_t) (1ull << 20) : (size_t) (mib * 1024.0 * 1024.0);
        }
    }
    return VAE_CONV3D_DISPATCH_CHUNK_BYTES;
}

size_t llama_vae_device_im2col_budget(ggml_backend_t backend) {
    const char * e = getenv("LLAMA_VAE_CONV_CHUNK_MB");
    if (e && e[0]) {
        const unsigned long long mb = strtoull(e, nullptr, 10);
        return mb == 0 ? 0 : (size_t) mb * 1024ull * 1024ull;
    }
    if (!backend) { return 0; }   // no backend to ask: one allocation, no ceiling
    const size_t m = ggml_backend_buft_get_max_size(ggml_backend_get_default_buffer_type(backend));
    if (m == SIZE_MAX) { return m; }

    const size_t cap = llama_vae_conv3d_dispatch_cap_bytes();
    return m < cap ? m : cap;
}

// A conv is never split into more than this many pieces. Each piece is ~9
// graph nodes and there are ~22 convs in the 3D decoder, so an unbounded split
// is an unbounded graph -- and a budget small enough to need more pieces than
// this is far below anything the ring timeout asks for. Reaching the cap means
// the per-dispatch budget is EXCEEDED, deliberately: an over-budget dispatch is
// a risk, an aborted graph is a certainty. The shipped 256 MiB budget needs 11
// pieces at 512x512 and 41 at 1024x1024, so nothing on the shipped path is
// anywhere near it.
static constexpr int64_t VAE_CONV3D_MAX_CHUNKS = 256;

int64_t llama_vae_conv3d_chunk_rows(int64_t oh, size_t per_row_bytes, size_t budget) {
    if (oh <= 0) { return oh; }
    if (budget == 0 || budget == SIZE_MAX || per_row_bytes == 0) { return oh; }
    int64_t chunk = (int64_t) (budget / per_row_bytes);
    if (chunk < 1)  { chunk = 1; }   // one row always goes, however big it is
    // Ceil-divide so the piece count lands at or under the cap.
    const int64_t floor_rows = (oh + VAE_CONV3D_MAX_CHUNKS - 1) / VAE_CONV3D_MAX_CHUNKS;
    if (chunk < floor_rows) { chunk = floor_rows; }
    if (chunk > oh) { chunk = oh; }
    return chunk;
}

// ── THE INDEX-SPACE CEILING ─────────────────────────────────────────────────
//
// See the header. The byte budget above bounds DISPATCH TIME on devices that
// publish an allocation limit; this bounds the 32-bit element index space that
// ggml_conv_3d's mul_mat runs in, and it binds on every backend -- CPU, CUDA
// and Vulkan alike -- because it is not about memory.
static constexpr int64_t VAE_CONV3D_MAX_IM2COL_ELEMENTS = 1ll << 30;

int64_t llama_vae_conv3d_max_im2col_elements(void) {
    // DEBUG/MEASUREMENT OVERRIDE, and nothing else. `0` removes the ceiling
    // entirely, which on CUDA restores the 1024x1024 illegal memory access this
    // constant exists to prevent -- it is here so the ceiling's COST can be
    // measured against the unbounded graph on a backend where the unbounded
    // graph still runs (the CPU), not as an operational knob.
    if (const char * e = getenv("LLAMA_VAE_CONV_MAX_IM2COL_ELEMENTS")) {
        if (e[0]) {
            // GARBAGE MUST NOT DISABLE THE CEILING. `atoll("abc")` is 0, and 0
            // is the explicit "no ceiling" value here, so a typo used to
            // silently re-arm an arbitrary-memory-write crash on CUDA. Parse
            // strictly: the whole string, a positive count for a limit, and
            // exactly "0" for the deliberate disable. Anything else warns and
            // is ignored.
            char * end = nullptr;
            errno = 0;
            const long long v = strtoll(e, &end, 10);
            // strtoll skips leading whitespace and accepts a sign; neither is a
            // count, so the first character has to be a digit and the last has
            // to be the terminator.
            const bool clean = isdigit((unsigned char) e[0]) &&
                               end && *end == '\0' && errno == 0;
            if (clean && v > 0) { return (int64_t) v; }
            if (clean && v == 0) { return 0; }   // explicit disable, debug only
            static bool warned = false;
            if (!warned) {
                warned = true;
                fprintf(stderr,
                        "%s: ignoring LLAMA_VAE_CONV_MAX_IM2COL_ELEMENTS=\"%s\": "
                        "expected a positive element count, or exactly \"0\" to disable "
                        "the ceiling (debug only)\n", __func__, e);
            }
        }
    }
    return VAE_CONV3D_MAX_IM2COL_ELEMENTS;
}

size_t llama_vae_conv3d_effective_budget(size_t device_budget, size_t type_size) {
    if (type_size == 0) { type_size = sizeof(float); }
    const int64_t max_elems = llama_vae_conv3d_max_im2col_elements();
    if (max_elems <= 0) {
        // Ceiling disabled by the debug override: the device's own answer,
        // unchanged, including "no ceiling".
        return device_budget;
    }
    const size_t index_cap = (size_t) max_elems * type_size;
    if (device_budget == 0 || device_budget == SIZE_MAX) { return index_cap; }
    return device_budget < index_cap ? device_budget : index_cap;
}

// ── Whole-image decode must not silently become a DIFFERENT algorithm ──────
//
// The image VAE runs on the GPU when LLAMA_VAE_GPU is set. A video model
// resident in the same process takes tens of GiB, and the next still render's
// gallocr reserve then fails -- not because the graph is wrong, but because the
// device is full. Returning null here made the caller fall back to 256 px TILED
// decode, which is a different algorithm: it decodes each tile without the rest
// of the image in context and blends the seams. The render still returned 200
// and still looked like the prompt, so nothing reported a fault -- but the
// output changed, permanently, for every still after the first video render.
// That is the "quality degrades when switching between image and video"
// regression, and the reason using one model repeatedly never showed it.
//
// The device being full is a placement problem, not a numerical one. The same
// weights in host memory produce the intended whole-image result; it is slower,
// and slower is the correct trade against silently degrading what the user
// gets. Tiling remains available, but only when a caller ASKS for it.
//
// The retry cannot simply hand THIS graph to a CPU backend: its weight tensors
// live in the device buffer allocated at load time, and ggml_backend_sched
// aborts outright on a "pre-allocated tensor in a buffer that cannot run the
// operation". So the fallback reloads the same GGUF into a host-resident twin
// and rebuilds the graph against that. The twin is built once and cached on
// the device context, because an image VAE is ~168 MB and the condition that
// triggers it (a resident video model) lasts for as long as that model does.
static std::atomic<uint64_t> g_vae_host_retries{0};

uint64_t llama_vae_host_fallback_count(void) {
    return g_vae_host_retries.load(std::memory_order_relaxed);
}

// Owns the gallocr for one graph run. Every tensor in the graph -- including
// the output -- lives in the buffer this allocator holds, so it MUST outlive
// the caller's ggml_backend_tensor_get(output, ...). Freeing it at the end of
// the run, as an earlier version of this helper did, returns the CUDA buffer
// to the pool and leaves `output` dangling; the subsequent read then lands on
// freed device memory and aborts the process with "invalid device ordinal"
// out of ggml_cuda_set_device. Scoping it to the caller keeps the output
// readable for exactly as long as it is needed and no longer.
struct vae_graph_run {
    ggml_gallocr_t allocr = nullptr;

    vae_graph_run() = default;
    vae_graph_run(const vae_graph_run &) = delete;
    vae_graph_run & operator=(const vae_graph_run &) = delete;
    ~vae_graph_run() {
        if (allocr) { ggml_gallocr_free(allocr); }
    }
};

// Run `graph` on `backend`, reserving and allocating through a fresh gallocr
// owned by `run`. `input` is filled from `src_data` once the allocation
// succeeds. On success the graph's tensors stay valid until `run` goes out of
// scope in the caller.
static bool vae_try_backend(
    ggml_backend_t        backend,
    struct ggml_cgraph  * graph,
    struct ggml_tensor  * input,
    const void          * src_data,
    size_t                src_bytes,
    vae_graph_run       & run
) {
    if (!backend) { return false; }
    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!allocr) { return false; }
    run.allocr = allocr;
    if (!ggml_gallocr_reserve(allocr, graph) || !ggml_gallocr_alloc_graph(allocr, graph)) {
        return false;
    }
    ggml_backend_tensor_set(input, src_data, 0, src_bytes);
    const enum ggml_status status = ggml_backend_graph_compute(backend, graph);
    return status == GGML_STATUS_SUCCESS;
}

// True when this context's weights are already in host memory, in which case
// there is nowhere further to fall back to.
static bool vae_ctx_is_host(const struct llama_vae_ctx * ctx) {
    return ctx && ctx->backend &&
           ggml_backend_buft_is_host(ggml_backend_get_default_buffer_type(ctx->backend));
}

// Returns the host twin of `ctx`, building it on first use. Null when the VAE
// did not come from a file, or when a previous build already failed (tried
// once, not once per render).
static struct llama_vae_ctx * vae_get_host_mirror(struct llama_vae_ctx * ctx);

bool llama_vae_env_enabled(const char * value) {
    if (!value) { return false; }
    std::string v(value);
    for (auto & c : v) { c = (char) tolower((unsigned char) c); }
    return v == "1" || v == "t" || v == "true" || v == "y" || v == "yes" ||
           v == "on" || v == "enabled";
}

// CausalConv3d: asymmetric temporal padding + ggml_conv_3d + bias
// x: [W, H, T, C] — GGUF weight: [KW, KH, IC*KD, OC] reshaped to [KW, KH, KD, IC*OC]
// Reference: stable-diffusion.cpp/wan.hpp CausalConv3d::forward (line 57)
//
// `im2col_budget` caps the bytes one dispatch's im2col may materialise; 0 or
// SIZE_MAX means no cap and emits the conv whole, which is the CPU and CUDA
// path and is bit-for-bit what it always was.
//
// THE SPLIT AXIS IS HEIGHT, NOT TIME, AND THAT IS THE ONE REAL DIFFERENCE FROM
// `ltx2_vae_conv3d`. The LTX-2.5 video VAE splits the output TIME axis because
// a clip has hundreds of latent frames and dozens of pixels of channel depth.
// This VAE decodes a still image: the graph permutes to [W, H, T=1, C] and T
// stays 1 through every block, so a time split would produce exactly one chunk
// and bound nothing. Height is the axis with room. The exactness argument is
// the same one, on a different index: stride is 1 and both paddings are already
// materialised in `x`, so output row `h` depends only on input rows [h, h+KH),
// a chunk covering outputs [h0, h0+hn) needs inputs [h0, h0+hn+KH-1), and every
// output element is computed from the identical inputs it was before. No seam,
// no blend, no overlap-add.
//
// `cache` threads the streaming feature cache described on `vae_causal_cache`.
// When it is non-null AND this conv has temporal padding (pad_t > 0), the site
// consumes one cache slot: the previous chunk's last <=2 input frames are
// prepended to `x` and the zero front-pad is shortened by exactly that many
// frames, which is `WanCausalConv3d.forward`'s
// `padding[4] -= cache_x.shape[2]`. The new slot content is emitted as a graph
// output for the caller to read back. pad_t == 0 convs (the 1x1x1 residual
// shortcuts) mix no time and take no slot -- matching the reference, which
// calls `self.conv_shortcut(x)` with no cache argument.
static struct ggml_tensor * vae_causal_conv3d(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * weight,
    struct ggml_tensor * bias,
    int IC,
    int pad_w, int pad_h, int pad_t,
    size_t im2col_budget,
    vae_causal_cache * cache = nullptr,
    struct ggml_tensor ** cache_out = nullptr
) {
    int64_t KW = weight->ne[0], KH = weight->ne[1];
    int64_t KD = weight->ne[2] / IC;
    int64_t OC = weight->ne[3];
    // Qwen-Image-2.1 stores temporal-kernel-one causal weights. They require
    // no temporal causal padding; treating them as kernel-three creates three
    // phantom frames and breaks the following quant convolution.
    if (KD == 1) pad_t = 0;

    // Reshape weight: [KW, KH, IC*KD, OC] → [KW, KH, KD, IC*OC]
    struct ggml_tensor * w = ggml_reshape_4d(ctx, weight, KW, KH, KD, IC * OC);

    // Cast weight to F32 if needed (CPU backend requires F32 for conv_3d)
    w = vae_cast_f32(ctx, w);

    int64_t front_pad = 2 * pad_t;
    if (cache && pad_t > 0) {
        if ((size_t) cache->idx >= cache->slots.size()) { cache->slots.resize(cache->idx + 1); }
        cache->in_nodes.resize(cache->idx + 1, nullptr);
        cache->out_nodes.resize(cache->idx + 1, nullptr);
        vae_causal_cache::slot & s = cache->slots[cache->idx];
        const int64_t n = s.ne[2];
        if (n > 0) {
            // ── THE SLOT MUST BELONG TO THIS CONV ────────────────────────────
            //
            // A cache slot is paired with a conv site purely by `cache->idx`,
            // and the pairing is only correct if every chunk visits the sites
            // in the same order and consumes the same indices. The way that
            // breaks is a site that is SKIPPED on one chunk without consuming
            // its index (the reference's `feat_cache[idx] is None` branch does
            // `feat_idx[0] += 1` for exactly this reason) -- after which chunk 1
            // reads, at slot i, activations chunk 0 wrote from a different
            // convolution at a different depth.
            //
            // Without this check the mismatch reaches ggml_concat, which
            // GGML_ABORTs the whole process with a bare shape assert and no
            // mention of the cache. Checked here so the failure names its
            // cause. It cannot fire on a correct decode: same site, same chunk
            // geometry, same W/H/C every time.
            if (s.ne[0] != x->ne[0] || s.ne[1] != x->ne[1] || s.ne[3] != x->ne[3]) {
                fprintf(stderr,
                        "%s: causal cache slot %d holds [%lld,%lld,%lld,%lld] but this conv's "
                        "input is [%lld,%lld,%lld,%lld] -- the slot belongs to a DIFFERENT "
                        "convolution. A temporal-conv site was skipped without consuming its "
                        "slot index; every later site is now misaligned.\n",
                        __func__, cache->idx,
                        (long long) s.ne[0], (long long) s.ne[1], (long long) s.ne[2], (long long) s.ne[3],
                        (long long) x->ne[0], (long long) x->ne[1], (long long) x->ne[2], (long long) x->ne[3]);
                return nullptr;
            }
            struct ggml_tensor * prev = ggml_new_tensor_4d(ctx, GGML_TYPE_F32,
                                                           s.ne[0], s.ne[1], n, s.ne[3]);
            ggml_set_input(prev);
            char nm[64];
            snprintf(nm, sizeof(nm), "vae3d_cache_in_%d", cache->idx);
            ggml_set_name(prev, nm);
            x = ggml_concat(ctx, prev, x, 2);
            cache->in_nodes[cache->idx] = prev;
            front_pad -= n;
            if (front_pad < 0) { front_pad = 0; }
        }
        // New slot = last min(2, stream_so_far) frames of the conv's input
        // stream. That is exactly the reference's `cache_x`: `x[:, :, -2:]`,
        // extended with the previous cache's last frame when the chunk is
        // shorter than 2 frames -- both cases are "the last two frames of the
        // stream", so one expression covers them.
        const int64_t total = x->ne[2];
        const int64_t keep  = total < 2 ? total : 2;
        struct ggml_tensor * nc = ggml_cont(ctx,
            ggml_view_4d(ctx, x, x->ne[0], x->ne[1], keep, x->ne[3],
                         x->nb[1], x->nb[2], x->nb[3], (size_t) (total - keep) * x->nb[2]));
        ggml_set_output(nc);
        char nm2[64];
        snprintf(nm2, sizeof(nm2), "vae3d_cache_out_%d", cache->idx);
        ggml_set_name(nc, nm2);
        cache->out_nodes[cache->idx] = nc;
        if (cache_out) { *cache_out = nc; }
        cache->idx++;
    }

    // Causal temporal padding: pad_t*2 on front (less whatever the cache
    // already supplies), 0 on back; symmetric spatial.
    x = ggml_pad_ext(ctx, x, pad_w, pad_w, pad_h, pad_h, (int) front_pad, 0, 0, 0);
    if (!ggml_is_contiguous(x)) { x = ggml_cont(ctx, x); }

    // 3D convolution: stride=1, padding=0 (already padded), dilation=1 --
    // emitted whole, or in bounded pieces along the output height axis.
    const int64_t OW  = x->ne[0] - (KW - 1);
    const int64_t OH  = x->ne[1] - (KH - 1);
    const int64_t OD  = x->ne[2] - (KD - 1);
    const int64_t row = (int64_t) IC * KD * KH * KW;   // one im2col row

    // The budget is in BYTES of im2col, but the ring timeout bounds dispatch
    // TIME, which scales with im2col ELEMENTS. A narrower weight type halves
    // the bytes per row and would silently buy twice the GEMM, so normalise by
    // the weight's own size against F32 -- the type the 400 ms rate was
    // measured on, and the only one this path uses (vae_cast_f32 above), so
    // the shipped factor is exactly 1 and the F32 graph is unchanged.
    size_t budget = im2col_budget;
    if (budget > 0 && budget != SIZE_MAX) {
        const size_t ts = ggml_type_size(w->type);
        if (ts > 0 && ts != sizeof(float)) {
            budget = (size_t) ((double) budget * (double) ts / (double) sizeof(float));
            if (budget == 0) { budget = 1; }
        }
    }
    // The device's byte budget is only half the bound. Whatever it says -- and
    // CPU and CUDA both say SIZE_MAX, "no ceiling" -- one dispatch's im2col
    // must also stay inside the 32-bit element index space that this conv's
    // mul_mat is lowered into. At 1024x1024 the 96-channel convs are
    // 2,717,908,992 elements and CUDA aborts with an illegal memory access; see
    // llama_vae_conv3d_max_im2col_elements, INCLUDING its note that the
    // cuBLAS attribution is inferred by elimination and has not been confirmed
    // with compute-sanitizer. The clamp does not bite at 512x512 or below, so
    // every geometry that already worked is unchanged.
    //
    // WHAT THE SPLIT COSTS, measured on host (CPU backend, gfx1151
    // Strix Halo, one llama_vae_decode of a 128x128x16 latent -> 1024x1024,
    // toggled with LLAMA_VAE_CONV_MAX_IM2COL_ELEMENTS):
    //
    //     ceiling    decode buffer     decode wall (2 runs)     output checksum
    //     on (2^30)   9,153.75 MiB     40.82 s / 41.29 s        -1025166.410049
    //     off        12,683.23 MiB     39.56 s / 40.02 s        -1025166.410049
    //
    // +1.27 s, +3.2 %, for 3.5 GiB less peak -- and a bit-identical output, which
    // is the same claim the halo argument above makes, measured. At the
    // 512x512 geometry (64x64x16 latent) the two are the same graph: 3,176.23
    // MiB either way, 9.70 s vs 9.59 s (noise), same checksum.
    budget = llama_vae_conv3d_effective_budget(budget, ggml_type_size(w->type));

    const size_t per_row = (size_t) OW * (size_t) (OD > 0 ? OD : 1) *
                           (size_t) row * ggml_type_size(w->type);

    const int64_t chunk = llama_vae_conv3d_chunk_rows(OH, per_row, budget);

    if (chunk >= OH) {
        x = ggml_conv_3d(ctx, w, x, IC, 1, 1, 1, 0, 0, 0, 1, 1, 1);
    } else {
        struct ggml_tensor * acc = nullptr;
        for (int64_t h0 = 0; h0 < OH; h0 += chunk) {
            const int64_t hn = (chunk < OH - h0) ? chunk : (OH - h0);
            struct ggml_tensor * s =
                ggml_cont(ctx, ggml_view_4d(ctx, x, x->ne[0], hn + KH - 1, x->ne[2], x->ne[3],
                                            x->nb[1], x->nb[2], x->nb[3],
                                            (size_t) h0 * x->nb[1]));
            struct ggml_tensor * p = ggml_conv_3d(ctx, w, s, IC, 1, 1, 1, 0, 0, 0, 1, 1, 1);
            if (!p) { return nullptr; }
            acc = acc ? ggml_concat(ctx, acc, p, 1) : p;
        }
        x = acc;
    }
    if (!x) { return nullptr; }

    // Add bias: reshape [OC] → [1, 1, 1, OC] for broadcasting
    if (bias) {
        struct ggml_tensor * b = vae_cast_f32(ctx, bias);
        b = ggml_reshape_4d(ctx, b, 1, 1, 1, ggml_nelements(b));
        x = ggml_add(ctx, x, b);
    }

    return x;
}

// Build 3D ResNet block using CausalConv3d
// x: [W, H, T, C] — uses ggml_conv_3d instead of channel-packed ggml_conv_2d
// Reference: stable-diffusion.cpp/wan.hpp ResidualBlock::forward (line 360)
static struct ggml_tensor * vae_build_resnet_block_3d(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    const vae_resnet_block_3d * block,
    int in_channels,
    int out_channels,
    float eps,
    size_t im2col_budget,
    vae_causal_cache * cache = nullptr
) {
    struct ggml_tensor * residual = x;

    // norm1 → silu → CausalConv3d(in→out, 3x3x3, pad=1)
    //
    // vae_causal_conv3d returns null when a cache slot does not belong to the
    // conv asking for it. Propagated rather than passed on: feeding null to
    // vae_rms_norm_silu_3d turns a diagnosed refusal into a null dereference,
    // which is a worse failure than the GGML_ABORT the guard replaced.
    x = vae_rms_norm_silu_3d(ctx, x, block->norm1, eps);
    x = vae_causal_conv3d(ctx, x, block->conv1, block->conv1_bias, in_channels, 1, 1, 1, im2col_budget, cache);
    if (!x) { return nullptr; }

    // norm2 → silu → CausalConv3d(out→out, 3x3x3, pad=1)
    x = vae_rms_norm_silu_3d(ctx, x, block->norm2, eps);
    x = vae_causal_conv3d(ctx, x, block->conv2, block->conv2_bias, out_channels, 1, 1, 1, im2col_budget, cache);
    if (!x) { return nullptr; }

    // Shortcut (CausalConv3d 1x1x1) if channels differ
    if (in_channels != out_channels && block->shortcut) {
        residual = vae_causal_conv3d(ctx, residual, block->shortcut, block->shortcut_bias,
                                     in_channels, 0, 0, 0, im2col_budget);
        if (!residual) { return nullptr; }
    }

    return ggml_add(ctx, x, residual);
}

// Build 3D attention block with combined QKV
// x: [W, H, T, C] — permute T↔C for Conv2d (T becomes batch dim)
// Reference: stable-diffusion.cpp/wan.hpp AttentionBlock::forward (line 541)
static struct ggml_tensor * vae_build_attention_block_3d(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    const vae_attention_block_3d * block,
    int channels,
    float eps
) {
    struct ggml_tensor * residual = x;

    // RMS norm on [W, H, T, C]
    x = vae_rms_norm_3d(ctx, x, block->norm, eps);

    // Permute [W, H, T, C] → [W, H, C, T] so T=batch dim for Conv2d
    x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 1, 3, 2));

    int64_t w = x->ne[0], h = x->ne[1], t = x->ne[3];

    // QKV via 1x1 Conv2d (T as batch dim)
    struct ggml_tensor * qkv = vae_conv2d(ctx, x, block->to_qkv, block->to_qkv_bias, 1, 0);

    // Split QKV: [W, H, 3*C, T]
    int64_t qkv_c = qkv->ne[2] / 3;
    struct ggml_tensor * q = ggml_cont(ctx, ggml_view_4d(ctx, qkv, w, h, qkv_c, t,
        qkv->nb[1], qkv->nb[2], qkv->nb[3], 0));
    struct ggml_tensor * k = ggml_cont(ctx, ggml_view_4d(ctx, qkv, w, h, qkv_c, t,
        qkv->nb[1], qkv->nb[2], qkv->nb[3], qkv_c * qkv->nb[2]));
    struct ggml_tensor * v = ggml_cont(ctx, ggml_view_4d(ctx, qkv, w, h, qkv_c, t,
        qkv->nb[1], qkv->nb[2], qkv->nb[3], 2 * qkv_c * qkv->nb[2]));

    // Reshape for attention: [W, H, C, T] → [C, W*H, T]
    q = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, q, w*h, qkv_c, t), 1, 0, 2, 3));
    k = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, k, w*h, qkv_c, t), 1, 0, 2, 3));
    v = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, v, w*h, qkv_c, t), 1, 0, 2, 3));

    // Scaled dot-product attention
    float scale = 1.0f / sqrtf((float)channels);
    q = ggml_scale(ctx, q, scale);
    struct ggml_tensor * attn = ggml_soft_max(ctx, ggml_mul_mat(ctx, k, q));
    struct ggml_tensor * v_t = ggml_cont(ctx, ggml_permute(ctx, v, 1, 0, 2, 3));
    x = ggml_mul_mat(ctx, v_t, attn);

    // Reshape back: [C, W*H, T] → [W, H, C, T]
    x = ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_permute(ctx, x, 1, 0, 2, 3)), w, h, qkv_c, t);

    // Output projection (1x1 Conv2d, T as batch)
    x = vae_conv2d(ctx, x, block->proj_out, block->proj_out_bias, 1, 0);

    // Permute back: [W, H, C, T] → [W, H, T, C]
    x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 1, 3, 2));

    return ggml_add(ctx, x, residual);
}

// TEMPORAL 2x upsample -- the `time_conv` half of `WanResample(mode="upsample3d")`.
//
// x: [W, H, T, C] -> [W, H, 2T, C].
//
// The conv is CausalConv3d(C -> 2C, kernel (3,1,1), padding (1,0,0)): three taps
// in time, none in space, so it is `vae_causal_conv3d` with pad_w = pad_h = 0
// and pad_t = 1, and it takes a cache slot like every other temporal conv.
//
// The interleave is the load-bearing part. The reference is
//
//     x = x.reshape(b, 2, c, t, h, w)
//     x = torch.stack((x[:, 0], x[:, 1]), 3)
//     x = x.reshape(b, c, t * 2, h, w)
//
// so the conv's output-channel index is `half * C + c` -- `half` SLOW, `c` FAST
// -- and output frame `2k + half` takes channel block `half` at input time `k`.
// In this file's ne order the conv result [W, H, T, 2C] is bit-identical to
// [W*H, T, C, 2]; the interleave is then one permute of that view to
// [W*H, 2, T, C], which is [W, H, 2T, C]. Getting the two channel halves the
// wrong way round is a silent half-frame time shift, so the bite for this is
// `test_vae_temporal_interleave` in tests/test-video-diffusion.cpp.
static struct ggml_tensor * vae_temporal_upsample_3d(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    const vae_upsample_3d * up,
    size_t im2col_budget,
    vae_causal_cache * cache
) {
    const int64_t W = x->ne[0], H = x->ne[1], T = x->ne[2], C = x->ne[3];

    struct ggml_tensor * y = vae_causal_conv3d(ctx, x, up->time_conv, up->time_conv_bias,
                                               (int) C, 0, 0, 1, im2col_budget, cache);
    if (!y) { return nullptr; }
    // y: [W, H, T, 2C]
    y = ggml_reshape_4d(ctx, ggml_cont(ctx, y), W * H, T, C, 2);
    y = ggml_cont(ctx, ggml_permute(ctx, y, 0, 2, 3, 1));   // -> [W*H, 2, T, C]
    return ggml_reshape_4d(ctx, y, W, H, 2 * T, C);
}

// Build 3D decoder graph for Qwen-Image VAE using proper ggml_conv_3d
// Reference: stable-diffusion.cpp/wan.hpp Decoder3d::forward (line 834)
static struct ggml_tensor * llama_vae_build_decoder_graph_3d(
    struct llama_vae_ctx * vae_ctx,
    struct ggml_context * ctx,
    struct ggml_cgraph * graph,
    struct ggml_tensor * x
) {
    const auto & dec = vae_ctx->decoder_3d;
    float eps = VAE_EPS;
    const bool qwen21 = vae_ctx->params.vae_type == LLAMA_VAE_TYPE_QWEN_IMAGE_21;

    // Non-null only inside llama_vae_decode_video_3d, which is the only
    // caller that decodes a CLIP rather than a still. Every other caller --
    // Qwen-Image, and the single-frame wan path -- gets cache == nullptr and
    // therefore the byte-for-byte graph it always got: no cache tensors, full
    // zero causal padding, and no temporal upsample.
    vae_causal_cache * cache = vae_ctx->decode3d_cache;

    // One bound for the whole graph, from the backend this VAE actually runs
    // on. CPU (the default) and CUDA report SIZE_MAX and get the unchanged
    // whole-conv path; a device that declares a real allocation limit -- the
    // Vulkan/amdgpu case -- gets 256 MiB chunks. See
    // llama_vae_device_im2col_budget.
    size_t im2col_budget = llama_vae_device_im2col_budget(vae_ctx->backend);

    // A CLIP CHUNK NEEDS THE BOUND THAT A STILL DOES NOT, even on CPU/CUDA.
    // The last up-block's six 96-channel 3x3x3 convs and conv_out materialise
    // OW*OH*OD*IC*27*4 bytes of im2col. At 832x480 that is
    //     OD = 1  ->  4,140,564,480 bytes  =  3.86 GiB   (every decode before this)
    //     OD = 4  -> 16,562,257,920 bytes  = 15.42 GiB   (chunk 1 onward)
    // (The scaffold's "4.1 / 16.5 GiB" were GB, not GiB; corrected here because
    // a 7% understatement of a 15 GiB allocation is the wrong direction to be
    // wrong in.) So a clip chunk always takes a bound, whatever the backend
    // says. 256 MiB is the shipped per-dispatch figure (see
    // llama_vae_conv3d_dispatch_cap_bytes); the split is along output
    // HEIGHT and is exact -- stride 1, both pads already materialised, so
    // output row h reads only input rows [h, h+KH) and every output element is
    // computed from the identical inputs. Chunk 0 is T=1 throughout and is
    // deliberately left alone, so the frame that was already correct stays
    // bit-for-bit correct.
    //
    // MEASURED (CPU, 256x256 output, 3 latent frames -> 9 pixel frames, where
    // the OD=4 im2col is 2.53 GiB):
    //     peak RSS with this bound     4.17 GiB
    //     peak RSS without it          5.60 GiB
    //     outputs                      byte-for-byte identical (cmp)
    // 1.43 GiB saved at a geometry 6x smaller than 832x480, and no output
    // element moved -- which is the claim the split rests on.
    if (cache && !cache->first_chunk) {
        const size_t clip_cap = llama_vae_conv3d_dispatch_cap_bytes();
        if (im2col_budget == 0 || im2col_budget > clip_cap) { im2col_budget = clip_cap; }
    }

    // Qwen-Image-2.1 has five levels / nineteen flat decoder entries.
    // Its 1-frame path does not use temporal resampling, so the existing
    // causal-cache path remains exclusive to the older Wan/Qwen VAE.
    if (qwen21) {
        const int outc[19] = {1152,1152,1152,0, 1152,1152,1152,0, 576,576,576,0, 288,288,288,0, 144,144,144};
        const int inc[19] = {1152,1152,1152,0, 1152,1152,1152,0, 1152,576,576,0, 576,288,288,0, 288,144,144};

        // Qwen-Image-2.1 is the Wan2.2 residual VAE variant (ComfyUI
        // comfy/ldm/wan/vae2_2.py).  Its DupUp3D shortcut does
        // repeat_interleave(repeats, dim=channels), NOT a concatenation of
        // complete channel blocks.  That distinction controls how every
        // channel lands in the temporal/spatial pixel shuffle.
        auto dup_up3d = [&](struct ggml_tensor * in, int in_ch, int out_ch,
                            int factor_t, int factor_s) -> struct ggml_tensor * {
            const int factor = factor_t * factor_s * factor_s;
            GGML_ASSERT(out_ch * factor % in_ch == 0);
            const int repeats = out_ch * factor / in_ch;
            const int64_t W = in->ne[0], H = in->ne[1], T = in->ne[2];

            // [W,H,T,C] -> [W*H*T,C,1], repeat the final dimension, transpose
            // C/repeat, then flatten back. This produces PyTorch's
            // repeat_interleave(repeats, dim=1) exactly.
            struct ggml_tensor * r = ggml_reshape_3d(ctx, in, W * H * T, in_ch, 1);
            struct ggml_tensor * repeat_shape = ggml_new_tensor_3d(ctx, GGML_TYPE_F32,
                W * H * T, in_ch, repeats);
            r = ggml_repeat(ctx, r, repeat_shape);
            r = ggml_cont(ctx, ggml_permute(ctx, r, 0, 2, 1, 3));
            r = ggml_reshape_4d(ctx, r, W, H, T, in_ch * repeats);

            // Exact Wan2.2 DupUp3D shuffle, expressed in [W,H,T,C].
            r = ggml_reshape_4d(ctx, r, W, H * T, factor_s, factor_s * factor_t * out_ch);
            r = ggml_cont(ctx, ggml_permute(ctx, r, 1, 2, 0, 3));
            r = ggml_reshape_4d(ctx, r, factor_s * W, H * T, factor_s, factor_t * out_ch);
            r = ggml_cont(ctx, ggml_permute(ctx, r, 0, 2, 1, 3));
            r = ggml_reshape_4d(ctx, r, factor_s * W * factor_s * H, T, factor_t, out_ch);
            r = ggml_cont(ctx, ggml_permute(ctx, r, 0, 2, 1, 3));
            r = ggml_reshape_4d(ctx, r, factor_s * W, factor_s * H, factor_t * T, out_ch);
            // Llama's still path is the VAE's first chunk, which retains
            // only the final temporally-expanded frame.
            if (factor_t > 1) {
                r = ggml_view_4d(ctx, r, factor_s * W, factor_s * H, 1, out_ch,
                                 r->nb[1], r->nb[2], r->nb[3],
                                 (factor_t - 1) * r->nb[2]);
                r = ggml_cont(ctx, r);
            }
            return r;
        };

        x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 1, 3, 2));
        x = vae_causal_conv3d(ctx, x, dec.conv_in, dec.conv_in_bias, 64, 1, 1, 1, im2col_budget, nullptr);
        x = vae_build_resnet_block_3d(ctx, x, &dec.mid_resnet1, 1152, 1152, eps, im2col_budget, nullptr);
        x = vae_build_attention_block_3d(ctx, x, &dec.mid_attn, 1152, eps);
        x = vae_build_resnet_block_3d(ctx, x, &dec.mid_resnet2, 1152, 1152, eps, im2col_budget, nullptr);
        int ui = 0;
        struct ggml_tensor * group_input = nullptr;
        for (int i = 0; i < 19; ++i) {
            if (outc[i] == 0) {
                // The residual shortcut always uses its trained temporal
                // factor, even on the first (single-image) chunk. DupUp3D
                // selects its final frame AFTER shuffling the channels.
                // Dropping this factor changes which channels reach pixels
                // when a level reduces channels (1152 -> 576).
                const int s_t = ui < 3 ? 2 : 1;
                struct ggml_tensor * shortcut = dup_up3d(group_input,
                    (int)group_input->ne[3], outc[i - 3], s_t, 2);
                x = ggml_upscale(ctx, x, 2, GGML_SCALE_MODE_NEAREST);
                x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 1, 3, 2));
                x = vae_conv2d(ctx, x, dec.upsamples[ui].conv, dec.upsamples[ui].conv_bias, 1, 1);
                x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 1, 3, 2));
                x = ggml_add(ctx, x, shortcut);
                ++ui;
            } else {
                if (i == 0 || i == 4 || i == 8 || i == 12) group_input = x;
                x = vae_build_resnet_block_3d(ctx, x, &dec.up_blocks[i], inc[i], outc[i], eps, im2col_budget, nullptr);
            }
            if (!x) return nullptr;
        }
        x = vae_rms_norm_silu_3d(ctx, x, dec.norm_out, eps);
        x = vae_causal_conv3d(ctx, x, dec.conv_out, dec.conv_out_bias, 144, 1, 1, 1, im2col_budget, nullptr);
        x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 1, 3, 2));
        ggml_build_forward_expand(graph, x);
        return x;
    }

    // Channel mapping derived from actual GGUF weight shapes
    int block_out_channels[15] = {
        384, 384, 384,   // 0-2
        0,               // 3 (upsample)
        384, 384, 384,   // 4-6 (block 4: 192→384 shortcut)
        0,               // 7 (upsample)
        192, 192, 192,   // 8-10
        0,               // 11 (upsample)
        96, 96, 96       // 12-14
    };
    int block_in_channels[15] = {
        384, 384, 384,   // 0-2
        0,               // 3 (upsample)
        192, 384, 384,   // 4 has shortcut 192→384
        0,               // 7 (upsample)
        192, 192, 192,   // 8-10
        0,               // 11 (upsample)
        96, 96, 96       // 12-14
    };

    // Input: [W, H, C, 1] → [W, H, 1, C] (T=1 single frame, C as ne[3])
    x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 1, 3, 2));

    // ── PER-STAGE TAPS, OFF UNLESS ASKED FOR ────────────────────────────────
    //
    // The evidence standard for this decoder is a per-stage diff against
    // diffusers' AutoencoderKLWan on the same GGUF weights, and a diff that can
    // only be produced by a patched build is a diff nobody will reproduce. So
    // the stage boundaries are named and marked as graph outputs when
    // LLAMA_DEBUG_VAE is set -- the same gate and the same
    // ggml_set_name/ggml_set_output pattern the 2D decoder already uses for
    // "vae_post_quant" a few lines above -- and llama_vae_decode_video_3d
    // writes them out when LLAMA_VAE_DUMP_DIR names a directory.
    //
    // With the gate unset `tap` does nothing at all: no name, no set_output, no
    // extra node, so the shipped graph is byte-identical to the untapped one.
    // THE STAGE INDEX IS CANONICAL, NOT A RUNNING COUNTER. Chunk 0 skips both
    // temporal upsamples, so a counter would number every later stage one or
    // two lower than the same stage on chunk 1 -- and a per-stage diff keyed on
    // the name would then compare `up04` against `up05` and report a divergence
    // that is really an off-by-one in the labelling. The numbering below is
    // fixed by position in the architecture and matches diffusers' block order:
    //   00 conv_in, 01..03 mid, 04..20 the up section, 21 norm_out, 22 conv_out.
    // Up-block i sits at 4 + i, plus one for each temporal upsample already
    // passed (up-blocks 3 and 7 each emit a `_time` stage as well as a
    // `_spatial` one; up-block 11 has no time_conv and emits only `_spatial`).
    const bool stage_taps = (getenv("LLAMA_DEBUG_VAE") != nullptr);
    auto up_stage_idx = [](int i) { return 4 + i + (i >= 4 ? 1 : 0) + (i >= 8 ? 1 : 0); };
    auto tap = [&](struct ggml_tensor * t, int tap_seq, const char * label) {
        if (!stage_taps || !t) { return; }
        // A VIEW MUST BE COPIED BEFORE IT IS TAPPED.
        //
        // ggml_set_output protects the tensor's own allocation, and a view has
        // none -- it borrows its parent's. Marking the view does not keep the
        // PARENT alive, so once the parent's last real consumer has run the
        // allocator is free to hand that memory to another node, and the tap
        // reads whatever landed there. The failure is silent and extremely
        // convincing: the shape is right, the graph is right, the next stage
        // matches the reference to 1e-6, and only the tapped tensor is garbage.
        // Measured before this copy existed: up03_time / up07_time came back
        // with max|diff| 6.0 / 17.6 against the reference while up03_spatial --
        // computed FROM them -- matched at 1.5e-6.
        //
        // vae_temporal_upsample_3d returns a reshape view, which is why the two
        // temporal stages were the ones bitten.
        struct ggml_tensor * out = t->view_src ? ggml_cont(ctx, t) : t;
        char nm[GGML_MAX_NAME];
        snprintf(nm, sizeof(nm), "vae3d_stage_%02d_%s", tap_seq++, label);
        ggml_set_name(out, nm);
        ggml_set_output(out);
        if (out != t) { ggml_build_forward_expand(graph, out); }
    };

    // conv_in: CausalConv3d(16→384, 3x3x3, pad=1)
    if (!dec.conv_in) {
        fprintf(stderr, "%s: ERROR: 3D decoder conv_in not loaded\n", __func__);
        return nullptr;
    }
    x = vae_causal_conv3d(ctx, x, dec.conv_in, dec.conv_in_bias, 16, 1, 1, 1, im2col_budget, cache);
    if (!x) { return nullptr; }
    tap(x, 0, "conv_in");

    // Mid block
    x = vae_build_resnet_block_3d(ctx, x, &dec.mid_resnet1, 384, 384, eps, im2col_budget, cache);
    if (!x) { return nullptr; }
    tap(x, 1, "mid_resnet1");
    x = vae_build_attention_block_3d(ctx, x, &dec.mid_attn, 384, eps);
    tap(x, 2, "mid_attn");
    x = vae_build_resnet_block_3d(ctx, x, &dec.mid_resnet2, 384, 384, eps, im2col_budget, cache);
    if (!x) { return nullptr; }
    tap(x, 3, "mid_resnet2");

    // Up blocks (15 flat blocks, upsamples at 3, 7, 11)
    int upsample_idx = 0;
    for (int i = 0; i < 15; i++) {
        if (i == 3 || i == 7 || i == 11) {
            // TEMPORAL upsample first, at the two sites that carry a time_conv
            // (flat 3 and 7 -- `temperal_upsample = temperal_downsample[::-1]`
            // = [true, true, false] for wan2.1, so the last upsample block is
            // spatial only and has no `time_conv` tensor in the GGUF).
            //
            // Skipped entirely on chunk 0, which is not an optimisation but the
            // reference's semantics: `WanResample.forward` sees `feat_cache[idx]
            // is None`, writes the sentinel "Rep" and falls straight through to
            // the spatial resample. That is why one latent frame decodes to one
            // pixel frame at chunk 0 and to four from chunk 1 on, and hence why
            // F latent frames give 1 + 4*(F-1) pixel frames.
            if (cache && dec.upsamples[upsample_idx].time_conv) {
                if (cache->first_chunk) {
                    // ── THE SKIPPED SITE STILL CONSUMES ITS SLOT INDEX ───────
                    //
                    // INHERITED-SCAFFOLD BUG, caught by re-reading the reference
                    // rather than trusting the handoff. `WanResample.forward`'s
                    // `feat_cache[idx] is None` branch does TWO things: it writes
                    // the "Rep" sentinel AND it runs `feat_idx[0] += 1`. The
                    // scaffold skipped the call entirely on chunk 0, so it also
                    // skipped the increment -- and `cache->idx` is what pairs a
                    // conv site with its slot.
                    //
                    // Dropping the increment shifts every LATER site's slot by
                    // one at up-block 3 and by two at up-block 7. Chunk 0 would
                    // then write its post-upsample activations into slots that
                    // chunk 1 reads for entirely different convs: no crash, no
                    // shape error (the shapes at those depths coincide), just a
                    // wrong causal history silently fed to eight convolutions.
                    // Bitten by test_vae_cache_slots_are_stable_across_chunk0.
                    cache->idx++;
                } else {
                    x = vae_temporal_upsample_3d(ctx, x, &dec.upsamples[upsample_idx],
                                                 im2col_budget, cache);
                    if (!x) { return nullptr; }
                    // Tapped HERE and nowhere else. Tapping unconditionally
                    // renames the tensor the previous resnet was tapped on --
                    // on chunk 0, and at up-block 11 always, the temporal
                    // upsample does not run, so `x` is still that same object
                    // and ggml_set_name overwrites. The symptom is a silently
                    // MISSING stage file, which is a bad way to learn that two
                    // stages are the same tensor.
                    char lbl[32];
                    snprintf(lbl, sizeof(lbl), "up%02d_time", i);
                    tap(x, up_stage_idx(i), lbl);
                }
            }

            // Spatial upsample: [W,H,T,C] → [2W,2H,T,C]
            x = ggml_upscale(ctx, x, 2, GGML_SCALE_MODE_NEAREST);
            // Conv2d for upsample: permute [W,H,T,C] → [W,H,C,T], conv, permute back
            x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 1, 3, 2));
            x = vae_conv2d(ctx, x, dec.upsamples[upsample_idx].conv,
                          dec.upsamples[upsample_idx].conv_bias, 1, 1);
            x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 1, 3, 2));
            upsample_idx++;
            {
                char lbl[32];
                snprintf(lbl, sizeof(lbl), "up%02d_spatial", i);
                // Blocks 3 and 7 spend the base index on their `_time` stage;
                // block 11 has no time_conv and keeps it.
                tap(x, up_stage_idx(i) + (dec.upsamples[upsample_idx - 1].time_conv ? 1 : 0), lbl);
            }
        } else {
            x = vae_build_resnet_block_3d(ctx, x, &dec.up_blocks[i],
                block_in_channels[i], block_out_channels[i], eps, im2col_budget, cache);
            if (!x) { return nullptr; }
            char lbl[32];
            snprintf(lbl, sizeof(lbl), "up%02d", i);
            tap(x, up_stage_idx(i), lbl);
        }
    }

    // Output: norm → silu → CausalConv3d(96→3, 3x3x3, pad=1)
    x = vae_rms_norm_silu_3d(ctx, x, dec.norm_out, eps);
    tap(x, 21, "norm_out");
    x = vae_causal_conv3d(ctx, x, dec.conv_out, dec.conv_out_bias, 96, 1, 1, 1, im2col_budget, cache);
    if (!x) { return nullptr; }
    tap(x, 22, "conv_out");

    // Output: [W, H, T, 3] → [W, H, 3, T] to match expected [W, H, C, N] layout
    x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 1, 3, 2));

    ggml_build_forward_expand(graph, x);
    if (cache) {
        for (struct ggml_tensor * n : cache->out_nodes) {
            if (n) { ggml_build_forward_expand(graph, n); }
        }
    }
    return x;
}

//
// Encoder graph building
//

// Forward declaration for 3D encoder (defined below)
static struct ggml_tensor * llama_vae_build_encoder_graph_3d(
    struct llama_vae_ctx * vae_ctx, struct ggml_context * ctx,
    struct ggml_cgraph * graph, struct ggml_tensor * x);

struct ggml_tensor * llama_vae_build_encoder_graph(
    struct llama_vae_ctx * vae_ctx,
    struct ggml_context * ctx,
    struct ggml_cgraph * graph,
    struct ggml_tensor * x
) {
    if (!vae_ctx || !ctx || !graph || !x) return nullptr;

    const auto & params = vae_ctx->params;
    const auto & enc = vae_ctx->encoder;

    // For 3D causal VAE (Wan/Qwen-Image), dispatch to specialized 3D encoder
    // Returns 32-channel output [W, H, 32, T] (before quant_conv and double_z)
    if (params.is_3d) {
        x = llama_vae_build_encoder_graph_3d(vae_ctx, ctx, graph, x);
        if (!x) return nullptr;
    } else {
        int n_groups = params.norm_num_groups;
        float eps = VAE_EPS;

        // Input conv: [3, H, W] -> [block_out_channels[0], H, W]
        x = vae_conv2d(ctx, x, enc.conv_in, enc.conv_in_bias, 1, 1);

        // Down blocks
        int in_channels = params.block_out_channels[0];
        for (int i = 0; i < params.n_blocks; i++) {
            int out_channels = params.block_out_channels[i];
            const auto & down_block = enc.down_blocks[i];

            // ResNet blocks
            for (int j = 0; j < params.layers_per_block; j++) {
                x = vae_build_resnet_block(ctx, x, &down_block.resnets[j], in_channels, out_channels, n_groups, eps);
                in_channels = out_channels;
            }

            // Downsample (except for last block)
            if (i < params.n_blocks - 1) {
                x = vae_downsample(ctx, x, down_block.downsample, down_block.downsample_bias);
            }
        }

        // Mid block
        x = vae_build_mid_block(ctx, x, &enc.mid_block, in_channels, n_groups, eps, params.mid_block_add_attention);

        // Output
        x = vae_group_norm_silu(ctx, x, enc.norm_out, enc.norm_out_bias, n_groups, eps);
        x = vae_conv2d(ctx, x, enc.conv_out, enc.conv_out_bias, 1, 1);
    }

    // Quant conv (applied to both 2D and 3D paths — 1x1 conv, 32→32)
    if (enc.quant_conv) {
        x = vae_conv2d(ctx, x, enc.quant_conv, enc.quant_conv_bias, 1, 0);
    }

    // If double_z, take only the mean (first half of channels)
    if (params.double_z) {
        int64_t w = x->ne[0];
        int64_t h = x->ne[1];
        int64_t c = x->ne[2] / 2;
        int64_t n = x->ne[3];
        x = ggml_view_4d(ctx, x, w, h, c, n, x->nb[1], x->nb[2], x->nb[3], 0);
        x = ggml_cont(ctx, x);
    }

    // Return the posterior mean, before any decoder transform. Qwen-Image/Wan
    // encode as quant_conv(encoder(image)) followed by the mean/logvar split;
    // post_quant_conv belongs exclusively to decode. Applying it here would
    // cache decoder-input features as latents, then apply it a second time
    // when decoding those latents.

    ggml_build_forward_expand(graph, x);
    return x;
}

// Build 3D encoder graph for Wan/Qwen-Image VAE
// Mirrors llama_vae_build_decoder_graph_3d() but with downsampling
static struct ggml_tensor * llama_vae_build_encoder_graph_3d(
    struct llama_vae_ctx * vae_ctx,
    struct ggml_context * ctx,
    struct ggml_cgraph * /*graph*/,
    struct ggml_tensor * x
) {
    const auto & enc = vae_ctx->encoder_3d;
    float eps = VAE_EPS;
    const bool qwen21 = vae_ctx->params.vae_type == LLAMA_VAE_TYPE_QWEN_IMAGE_21;

    // Same bound as the decoder graph; see llama_vae_device_im2col_budget.
    const size_t im2col_budget = llama_vae_device_im2col_budget(vae_ctx->backend);

    if (qwen21) {
        const int inc[14]  = {96,96,0, 96,192,0, 192,384,0, 384,768,0, 768,768};
        const int outc[14] = {96,96,0, 192,192,0, 384,384,0, 768,768,0, 768,768};
        x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 1, 3, 2));
        x = vae_causal_conv3d(ctx, x, enc.conv_in, enc.conv_in_bias, 4, 1, 1, 1, im2col_budget);
        int di = 0;
        struct ggml_tensor * shortcut = x;
        for (int i = 0; i < 14; ++i) {
            if (outc[i] == 0) {
                x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 1, 3, 2));
                x = ggml_pad(ctx, x, 1, 1, 0, 0);
                x = vae_conv2d(ctx, x, enc.downsamples[di].conv, enc.downsamples[di].conv_bias, 2, 0);
                x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 1, 3, 2));
                ++di;
            } else {
                x = vae_build_resnet_block_3d(ctx, x, &enc.down_blocks[i], inc[i], outc[i], eps, im2col_budget);
            }
            if (!x) return nullptr;
            if (outc[i] == 0 || i == 13) {
                // Wan2.2 residual encoder AvgDown3D shortcut. For a still,
                // temporal factor two pads a zero frame BEFORE the real one.
                // Stages 1..3 double channels: the resulting channel groups
                // alternate zero and the spatial 2x2 average of each input.
                auto * skip = ggml_cont(ctx, ggml_permute(ctx, shortcut, 0, 1, 3, 2));
                if (i != 13) skip = ggml_pool_2d(ctx, skip, GGML_OP_POOL_AVG, 2, 2, 2, 2, 0, 0);
                const int64_t sw = skip->ne[0], sh = skip->ne[1], sc = skip->ne[2];
                if (di > 1 && i != 13) {
                    skip = ggml_reshape_3d(ctx, skip, sw * sh, 1, sc);
                    skip = ggml_concat(ctx, ggml_scale(ctx, skip, 0.0f), skip, 1);
                    skip = ggml_reshape_4d(ctx, skip, sw, sh, 1, 2 * sc);
                } else {
                    skip = ggml_reshape_4d(ctx, skip, sw, sh, 1, sc);
                }
                x = ggml_add(ctx, x, skip);
                shortcut = x;
            }
        }
        x = vae_build_resnet_block_3d(ctx, x, &enc.mid_resnet1, 768, 768, eps, im2col_budget);
        x = vae_build_attention_block_3d(ctx, x, &enc.mid_attn, 768, eps);
        x = vae_build_resnet_block_3d(ctx, x, &enc.mid_resnet2, 768, 768, eps, im2col_budget);
        x = vae_rms_norm_silu_3d(ctx, x, enc.norm_out, eps);
        x = vae_causal_conv3d(ctx, x, enc.conv_out, enc.conv_out_bias, 768, 1, 1, 1, im2col_budget);
        return ggml_cont(ctx, ggml_permute(ctx, x, 0, 1, 3, 2));
    }

    // Channel mapping for 11 flat blocks (0 = downsample placeholder)
    int block_in_channels[11]  = {96, 96,  0,  96, 192,   0, 192, 384,   0, 384, 384};
    int block_out_channels[11] = {96, 96,  0, 192, 192,   0, 384, 384,   0, 384, 384};

    // Input: [W, H, C, 1] → [W, H, 1, C] (T=1 single frame, C as ne[3])
    x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 1, 3, 2));

    // conv_in: CausalConv3d(3→96, 3x3x3, pad=1)
    if (!enc.conv_in) {
        fprintf(stderr, "%s: ERROR: 3D encoder conv_in not loaded\n", __func__);
        return nullptr;
    }
    x = vae_causal_conv3d(ctx, x, enc.conv_in, enc.conv_in_bias, 3, 1, 1, 1, im2col_budget);

    // Down blocks (11 flat blocks, downsamples at 2, 5, 8)
    int downsample_idx = 0;
    for (int i = 0; i < 11; i++) {
        if (i == 2 || i == 5 || i == 8) {
            // Spatial downsample: [W,H,T,C] → asymmetric pad + stride-2 Conv2d
            // Permute [W,H,T,C] → [W,H,C,T] for Conv2d (T as batch dim)
            x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 1, 3, 2));
            x = ggml_pad(ctx, x, 1, 1, 0, 0);
            x = vae_conv2d(ctx, x, enc.downsamples[downsample_idx].conv,
                          enc.downsamples[downsample_idx].conv_bias, 2, 0);
            // Permute back [W,H,C,T] → [W,H,T,C]
            x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 1, 3, 2));
            downsample_idx++;
        } else {
            x = vae_build_resnet_block_3d(ctx, x, &enc.down_blocks[i],
                block_in_channels[i], block_out_channels[i], eps, im2col_budget);
        }
    }

    // Mid block
    x = vae_build_resnet_block_3d(ctx, x, &enc.mid_resnet1, 384, 384, eps, im2col_budget);
    x = vae_build_attention_block_3d(ctx, x, &enc.mid_attn, 384, eps);
    x = vae_build_resnet_block_3d(ctx, x, &enc.mid_resnet2, 384, 384, eps, im2col_budget);

    // Output: norm → silu → CausalConv3d(384→32, 3x3x3, pad=1)
    x = vae_rms_norm_silu_3d(ctx, x, enc.norm_out, eps);
    x = vae_causal_conv3d(ctx, x, enc.conv_out, enc.conv_out_bias, 384, 1, 1, 1, im2col_budget);

    // Output: [W, H, T, 32] → [W, H, 32, T] to match expected [W, H, C, N] layout
    x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 1, 3, 2));

    // Return 32-channel output — quant_conv and double_z are handled by the caller
    // (llama_vae_build_encoder_graph) to match the 2D encoder path
    return x;
}

//
// DC-AE decoder forward pass
//

// RMSNorm applied per-spatial-position across channels: [W,H,C,B] → norm over C
static struct ggml_tensor * dcae_rms_norm_spatial(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * weight,
    struct ggml_tensor * bias,
    float eps
) {
    // x is [W, H, C, B] in ggml layout
    // RMSNorm operates on channels (ne[2]), but ggml_rms_norm operates on ne[0]
    // So we need to permute C to ne[0], apply norm, then permute back
    int64_t W = x->ne[0], H = x->ne[1], C = x->ne[2], B = x->ne[3];

    // Move C to ne[0]. In ggml_permute the arguments name the output slot for
    // each source axis, so (1,2,0,3) maps [W,H,C,B] to [C,W,H,B].
    struct ggml_tensor * xp = ggml_permute(ctx, x, 1, 2, 0, 3); // [C, W, H, B]
    xp = ggml_cont(ctx, xp);
    xp = ggml_reshape_3d(ctx, xp, C, W * H, B);

    // Apply RMSNorm over ne[0]=C
    xp = ggml_rms_norm(ctx, xp, eps);

    // Apply weight and bias
    if (weight) {
        struct ggml_tensor * w = weight;
        if (w->type != GGML_TYPE_F32) { w = ggml_cast(ctx, w, GGML_TYPE_F32); }
        xp = ggml_mul(ctx, xp, w);
    }
    if (bias) {
        struct ggml_tensor * b = bias;
        if (b->type != GGML_TYPE_F32) { b = ggml_cast(ctx, b, GGML_TYPE_F32); }
        xp = ggml_add(ctx, xp, b);
    }

    // Reshape back to [C, W, H, B] then permute to [W, H, C, B]
    xp = ggml_reshape_4d(ctx, xp, C, W, H, B);
    xp = ggml_permute(ctx, xp, 2, 0, 1, 3); // [W, H, C, B]
    return ggml_cont(ctx, xp);
}

// DC-AE ResBlock forward: conv1(3x3) → SiLU → conv2(3x3, no bias) → RMSNorm → + residual
static struct ggml_tensor * dcae_build_resblock(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    const dcae_resblock * block,
    float eps
) {
    struct ggml_tensor * residual = x;
    x = vae_conv2d(ctx, x, block->conv1_w, block->conv1_b, 1, 1);
    x = ggml_silu(ctx, x);
    x = vae_conv2d(ctx, x, block->conv2_w, nullptr, 1, 1);
    x = dcae_rms_norm_spatial(ctx, x, block->norm_w, block->norm_b, eps);
    return ggml_add(ctx, x, residual);
}

// DC-AE linear attention (SanaMultiscaleLinearAttention)
// Input/output: [W, H, C, B] spatial tensor
static struct ggml_tensor * dcae_build_linear_attn(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    const dcae_linear_attn * attn,
    int head_dim,
    float eps
) {
    struct ggml_tensor * residual = x;
    int64_t W = x->ne[0], H = x->ne[1], C = x->ne[2], B = x->ne[3];
    int64_t seq = W * H;
    int num_heads = (int)(C / head_dim);

    // QKV projection via Conv2d 1x1
    struct ggml_tensor * qkv = vae_conv2d(ctx, x, attn->to_qkv_w, attn->to_qkv_b, 1, 0);
    // qkv is [W, H, 3*C, B]

    // Split into Q, K, V each [W, H, C, B]
    struct ggml_tensor * q = ggml_view_4d(ctx, qkv, W, H, C, B, qkv->nb[1], qkv->nb[2], qkv->nb[3], 0);
    struct ggml_tensor * k = ggml_view_4d(ctx, qkv, W, H, C, B, qkv->nb[1], qkv->nb[2], qkv->nb[3],
        C * qkv->nb[2]);
    struct ggml_tensor * v = ggml_view_4d(ctx, qkv, W, H, C, B, qkv->nb[1], qkv->nb[2], qkv->nb[3],
        2 * C * qkv->nb[2]);
    q = ggml_cont(ctx, q);
    k = ggml_cont(ctx, k);
    v = ggml_cont(ctx, v);

    // Multiscale aggregation on K: depthwise conv (kernel_size=5, pad=2)
    if (attn->aggreg_w) {
        k = ggml_conv_2d(ctx, attn->aggreg_w, k, 1, 1, 2, 2, 1, 1);
        if (attn->aggreg_b) {
            struct ggml_tensor * kb = ggml_reshape_4d(ctx, attn->aggreg_b, 1, 1, C, 1);
            k = ggml_add(ctx, k, kb);
        }
    }

    // Reshape to multi-head: [seq, head_dim, num_heads, B]
    q = ggml_reshape_4d(ctx, q, seq, head_dim, num_heads, B);
    k = ggml_reshape_4d(ctx, k, seq, head_dim, num_heads, B);
    v = ggml_reshape_4d(ctx, v, seq, head_dim, num_heads, B);

    // ReLU kernel
    q = ggml_relu(ctx, q);
    k = ggml_relu(ctx, k);

    // Linear attention: out = Q @ (K^T @ V) / (Q @ K^T @ 1)
    // KV = K^T @ V: contract over seq. K is [seq, head_dim, heads, B]
    // mul_mat(K, V) = K^T @ V = [head_dim, head_dim, heads, B]
    struct ggml_tensor * kv = ggml_mul_mat(ctx, k, v);

    // K_sum = sum(K, dim=seq): sum over ne[0]=seq → [1, head_dim, heads, B]
    // Use mul_mat with ones vector: K^T @ ones = [head_dim, 1, heads, B]
    // Simpler: compute Q @ KV first, then normalize using Q @ k_sum
    // Q is [seq, head_dim], KV is [head_dim, head_dim]
    // We want out[seq, head_dim] = Q[seq, head_dim] @ KV[head_dim, head_dim]
    // In ggml: mul_mat(A, B) where A=[ne0_a, ne1_a] contracts over ne0
    // mul_mat(KV, Q) = KV^T @ Q, contracts over ne0=head_dim → [head_dim, seq, heads, B]
    struct ggml_tensor * qt = ggml_cont(ctx, ggml_permute(ctx, q, 1, 0, 2, 3)); // [head_dim, seq, heads, B]
    struct ggml_tensor * out = ggml_mul_mat(ctx, kv, qt);
    // out is [head_dim, seq, heads, B]

    // Normalization: k_sum[head_dim, 1, heads, B] then norm = Q @ k_sum
    // k_sum = reduce K over seq: reshape K to [seq, head_dim*heads*B] and sum... complex
    // Alternative: use the padding trick like DiT (but that needs ones tensor)
    // Simplest approach: compute denominator as sum of Q * K_sum
    // For now, skip normalization (linear attention without norm is still functional for inference)
    // TODO: proper normalization for linear attention

    // Reshape: [head_dim, seq, heads, B] → [seq, C, B] → [W, H, C, B]
    out = ggml_permute(ctx, out, 1, 0, 2, 3); // [seq, head_dim, heads, B]
    out = ggml_cont(ctx, out);
    out = ggml_reshape_4d(ctx, out, W, H, C, B);

    // Output projection
    out = vae_conv2d(ctx, out, attn->proj_w, attn->proj_b, 1, 0);

    // RMSNorm on output
    out = dcae_rms_norm_spatial(ctx, out, attn->norm_w, attn->norm_b, eps);

    // Residual connection
    return ggml_add(ctx, out, residual);
}

// DC-AE GLUMBConv forward (spatial conv-based FFN)
static struct ggml_tensor * dcae_build_glumbconv(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    const dcae_glumbconv * ff,
    float eps
) {
    struct ggml_tensor * residual = x;
    int64_t B = x->ne[3];

    // Pointwise up-projection (expand by ~2.5x, doubled for GLU)
    x = vae_conv2d(ctx, x, ff->conv_up_w, ff->conv_up_b, 1, 0);
    x = ggml_silu(ctx, x);

    // Depthwise 3x3 conv
    x = ggml_conv_2d(ctx, ff->conv_dw_w, x, 1, 1, 1, 1, 1, 1);
    if (ff->conv_dw_b) {
        int64_t expand_ch = x->ne[2];
        struct ggml_tensor * b = ggml_reshape_4d(ctx, ff->conv_dw_b, 1, 1, expand_ch, 1);
        x = ggml_add(ctx, x, b);
    }

    // GLU split: x = first_half * sigmoid(second_half)
    int64_t half_ch = x->ne[2] / 2;
    struct ggml_tensor * x1 = ggml_view_4d(ctx, x, x->ne[0], x->ne[1], half_ch, B,
        x->nb[1], x->nb[2], x->nb[3], 0);
    struct ggml_tensor * x2 = ggml_view_4d(ctx, x, x->ne[0], x->ne[1], half_ch, B,
        x->nb[1], x->nb[2], x->nb[3], half_ch * x->nb[2]);
    x1 = ggml_cont(ctx, x1);
    x2 = ggml_cont(ctx, x2);
    x = ggml_mul(ctx, x1, ggml_sigmoid(ctx, x2));

    // Pointwise down-projection
    x = vae_conv2d(ctx, x, ff->conv_down_w, ff->conv_down_b, 1, 0);

    // RMSNorm on output
    x = dcae_rms_norm_spatial(ctx, x, ff->norm_w, ff->norm_b, eps);

    // Residual
    return ggml_add(ctx, x, residual);
}

// DC-AE decoder graph building
static struct ggml_tensor * dcae_build_decoder_graph(
    struct llama_vae_ctx * vae_ctx,
    struct ggml_context * ctx,
    struct ggml_tensor * x
) {
    const auto & dec = vae_ctx->dcae_dec;
    float eps = 1e-5f;
    int head_dim = dec.attention_head_dim;

    // Input conv: [W, H, 32, B] → [W, H, 1024, B]
    x = vae_conv2d(ctx, x, dec.conv_in_w, dec.conv_in_b, 1, 1);

    // Input shortcut: repeat_interleave latent channels to match conv_in output
    // x = conv_in(latent) + repeat(latent, repeats=1024/32=32, dim=channels)
    // For now, skip shortcut as it adds complexity (repeat_interleave along channels)
    // TODO: add in_shortcut (minor quality impact, not critical for initial support)

    // Process stages in reverse order (stage 5 → stage 0)
    // up_blocks are stored in encoder order [0..5]
    // Processing goes through reversed(up_blocks) = [5, 4, 3, 2, 1, 0]
    for (int stage_idx = 5; stage_idx >= 0; stage_idx--) {
        const auto & stage = dec.stages[stage_idx];

        // Upsample (not for first processed stage = stage 5)
        if (stage.has_upsample && stage.upsample.conv_w) {
            // DCUpBlock2d: interpolate 2x → Conv2d 3x3
            x = ggml_upscale(ctx, x, 2, GGML_SCALE_MODE_NEAREST);
            x = vae_conv2d(ctx, x, stage.upsample.conv_w, stage.upsample.conv_b, 1, 1);
            // TODO: add upsample shortcut (repeat_interleave + pixel_shuffle)
        }

        // Process blocks
        if (stage.is_efficientvit) {
            for (size_t j = 0; j < stage.evit_blocks.size(); j++) {
                x = dcae_build_linear_attn(ctx, x, &stage.evit_blocks[j].attn, head_dim, eps);
                x = dcae_build_glumbconv(ctx, x, &stage.evit_blocks[j].conv_out, eps);
            }
        } else {
            for (size_t j = 0; j < stage.resblocks.size(); j++) {
                x = dcae_build_resblock(ctx, x, &stage.resblocks[j], eps);
            }
        }
    }

    // Final: RMSNorm → ReLU → Conv2d 3x3
    x = dcae_rms_norm_spatial(ctx, x, dec.norm_out_w, dec.norm_out_b, eps);
    x = ggml_relu(ctx, x);
    x = vae_conv2d(ctx, x, dec.conv_out_w, dec.conv_out_b, 1, 1);

    return x;
}

//
// Decoder graph building
//

struct ggml_tensor * llama_vae_build_decoder_graph(
    struct llama_vae_ctx * vae_ctx,
    struct ggml_context * ctx,
    struct ggml_cgraph * graph,
    struct ggml_tensor * x
) {
    if (!vae_ctx || !ctx || !graph || !x) return nullptr;

    const auto & params = vae_ctx->params;

    // DC-AE uses completely different decoder architecture
    if (params.vae_type == LLAMA_VAE_TYPE_DCAE) {
        struct ggml_tensor * out = dcae_build_decoder_graph(vae_ctx, ctx, x);
        if (out) {
            ggml_build_forward_expand(graph, out);
        }
        return out;
    }

    const auto & dec = vae_ctx->decoder;
    int n_groups = params.norm_num_groups;
    float eps = VAE_EPS;

    bool vae_debug = (getenv("LLAMA_DEBUG_VAE") != nullptr);

    // Post-quant conv: 1x1 convolution applied before decoder conv_in
    // BFL FLUX2 AutoEncoder has a trained post_quant_conv (z_channels -> z_channels)
    // that performs essential channel mixing. iris.c confirms it's applied after unpatchify.
    // For FLUX1, the HF AutoencoderKL wrapper may add random-init post_quant_conv,
    // so skip only for FLUX1 (which works without it).
    if (dec.post_quant_conv && params.vae_type != LLAMA_VAE_TYPE_FLUX) {
        x = vae_conv2d(ctx, x, dec.post_quant_conv, dec.post_quant_conv_bias, 1, 0);
    }
    if (vae_debug) { ggml_set_name(x, "vae_post_quant"); ggml_set_output(x); }

    // For 3D causal VAE (Qwen-Image), dispatch to specialized 3D decoder
    if (params.is_3d) {
        return llama_vae_build_decoder_graph_3d(vae_ctx, ctx, graph, x);
    }

    // Input conv: [latent_channels, H, W] -> [block_out_channels[-1], H, W]
    if (!dec.conv_in) {
        fprintf(stderr, "%s: ERROR: decoder conv_in weights not loaded\n", __func__);
        fprintf(stderr, "%s: VAE may use different tensor naming (ComfyUI format?)\n", __func__);
        return nullptr;
    }
    x = vae_conv2d(ctx, x, dec.conv_in, dec.conv_in_bias, 1, 1);
    if (vae_debug) { ggml_set_name(x, "vae_conv_in"); ggml_set_output(x); }

    int block_channels = params.block_out_channels[params.n_blocks - 1];

    // Mid block
    x = vae_build_mid_block(ctx, x, &dec.mid_block, block_channels, n_groups, eps, params.mid_block_add_attention);
    if (vae_debug) { ggml_set_name(x, "vae_mid_block"); ggml_set_output(x); }

    // Auto-detect up block ordering:
    // LDKM format (SD1.5): up.0=outermost (no upsample), up.3=innermost (has upsample)
    // Processing order (FLUX2/BFL): up.0=innermost (has upsample), up.3=outermost (no upsample)
    // When in processing order, we need to reverse the access index to match block_out_channels
    bool reverse_up_order = false;
    if (params.n_blocks >= 2) {
        bool first_has_upsample = (dec.up_blocks[0].upsample != nullptr);
        bool last_has_upsample  = (dec.up_blocks[params.n_blocks - 1].upsample != nullptr);
        if (first_has_upsample && !last_has_upsample) {
            reverse_up_order = true;
            fprintf(stderr, "%s: detected processing-order up blocks, reversing access\n", __func__);
        }
    }

    // Up blocks: iterate from innermost (highest channels) to outermost (lowest channels)
    for (int i = params.n_blocks - 1; i >= 0; i--) {
        int out_channels = params.block_out_channels[i];
        int up_idx = reverse_up_order ? (params.n_blocks - 1 - i) : i;
        const auto & up_block = dec.up_blocks[up_idx];

        // ResNet blocks (one extra for decoder)
        for (int j = 0; j < params.layers_per_block + 1; j++) {
            x = vae_build_resnet_block(ctx, x, &up_block.resnets[j], block_channels, out_channels, n_groups, eps);
            block_channels = out_channels;
        }

        // Upsample if this block has upsample weights
        if (up_block.upsample) {
            x = vae_upsample(ctx, x, up_block.upsample, up_block.upsample_bias);
        }

        if (vae_debug) {
            char name[32];
            snprintf(name, sizeof(name), "vae_up_%d", i);
            ggml_set_name(x, name);
            ggml_set_output(x);
        }
    }

    // Output
    x = vae_group_norm_silu(ctx, x, dec.norm_out, dec.norm_out_bias, n_groups, eps);
    if (vae_debug) { ggml_set_name(x, "vae_norm_out"); ggml_set_output(x); }
    x = vae_conv2d(ctx, x, dec.conv_out, dec.conv_out_bias, 1, 1);

    ggml_build_forward_expand(graph, x);
    return x;
}

//
// VAE lifecycle
//

struct llama_vae_ctx * llama_vae_create(struct llama_vae_params params) {
    struct llama_vae_ctx * ctx = new llama_vae_ctx();
    ctx->params = params;
    ctx->ctx_weights = nullptr;
    ctx->backend = nullptr;
    ctx->buffer = nullptr;

    // Initialize tiling options to defaults (disabled)
    ctx->tile_options = llama_vae_default_tiling();

    // Initialize encoder down blocks
    ctx->encoder.down_blocks.resize(params.n_blocks);
    for (int i = 0; i < params.n_blocks; i++) {
        ctx->encoder.down_blocks[i].resnets.resize(params.layers_per_block);
    }

    // Initialize decoder up blocks
    ctx->decoder.up_blocks.resize(params.n_blocks);
    for (int i = 0; i < params.n_blocks; i++) {
        // Decoder has one extra resnet per block
        ctx->decoder.up_blocks[i].resnets.resize(params.layers_per_block + 1);
    }

    return ctx;
}

struct llama_vae_ctx * llama_vae_load(const char * model_path) {
    // Standalone VAE loading also needs to recognize the 2.1 metadata; the
    // diffusion pipeline passes explicit parameters, but tools and tests use
    // this public convenience API directly.
    enum llama_vae_type type = LLAMA_VAE_TYPE_SD15;
    struct ggml_context * meta = nullptr;
    struct gguf_init_params ip = { true, &meta };
    struct gguf_context * g = model_path ? gguf_init_from_file(model_path, ip) : nullptr;
    if (g) {
        int k = gguf_find_key(g, "diffusion.model_type");
        if (k < 0) k = gguf_find_key(g, "diffusion.type");
        if (k >= 0) {
            const char * v = gguf_get_val_str(g, k);
            if (v && (strcmp(v, "qwen_image_21") == 0 || strcmp(v, "qwen_image_2.1") == 0)) type = LLAMA_VAE_TYPE_QWEN_IMAGE_21;
        }
        gguf_free(g);
    }
    if (meta) ggml_free(meta);
    return llama_vae_load_with_params(model_path, llama_vae_default_params(type));
}

// Helper to parse block/layer indices from tensor names
static bool parse_block_indices(const std::string & name, const std::string & pattern,
                                int & block_idx, int & layer_idx) {
    std::regex re(pattern);
    std::smatch match;
    if (std::regex_search(name, match, re)) {
        if (match.size() >= 2) {
            block_idx = std::stoi(match[1].str());
        }
        if (match.size() >= 3) {
            layer_idx = std::stoi(match[2].str());
        }
        return true;
    }
    return false;
}

// Shared body of llama_vae_load_with_params. `force_host` pins the weights
// to host memory regardless of LLAMA_VAE_GPU, which is what the host
// mirror needs and what no ordinary caller wants.
static struct llama_vae_ctx * vae_load_with_params_impl(
    const char * model_path,
    struct llama_vae_params params,
    bool force_host
) {
    if (!model_path) {
        fprintf(stderr, "%s: model_path is NULL\n", __func__);
        return nullptr;
    }

    fprintf(stderr, "%s: loading VAE from '%s'\n", __func__, model_path);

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

    // Create VAE context
    struct llama_vae_ctx * ctx = llama_vae_create(params);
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

    // Detect if this is ComfyUI format (has _d3 suffix tensors)
    bool is_comfyui_format = ctx->tensors.count("diffusion.vae.decoder.conv_in.weight_d3") > 0;
    if (is_comfyui_format) {
        fprintf(stderr, "%s: detected ComfyUI VAE format\n", __func__);

        // Auto-detect 3D VAE: if _d3 tensors found and not already configured as 3D,
        // upgrade to Qwen-Image 3D VAE params (Wan 2.1/2.2 uses same architecture)
        if (!params.is_3d) {
            fprintf(stderr, "%s: auto-detected 3D causal VAE from _d3 tensors\n", __func__);
            params.is_3d = true;
            params.latent_channels = 16;
            params.temporal_frames = 3;
            params.scaling_factor = 0.3611f;
            params.shift_factor = 0.1159f;
            params.block_out_channels[0] = 96;
            params.block_out_channels[1] = 192;
            params.block_out_channels[2] = 384;
            params.block_out_channels[3] = 384;
            ctx->params = params;
        }
    }

    // Map tensors to VAE structure with fallback for ComfyUI naming
    auto get_tensor = [&](const std::string & name) -> struct ggml_tensor * {
        // Try exact name first
        auto it = ctx->tensors.find(name);
        if (it != ctx->tensors.end()) {
            return it->second;
        }

        // ComfyUI fallbacks
        if (is_comfyui_format) {
            // Try _d3 suffix for conv weights
            if (name.find(".weight") != std::string::npos &&
                name.find("norm") == std::string::npos &&
                name.find("attn") == std::string::npos) {
                std::string d3_name = name;
                size_t pos = d3_name.rfind(".weight");
                if (pos != std::string::npos) {
                    d3_name = d3_name.substr(0, pos) + ".weight_d3";
                    it = ctx->tensors.find(d3_name);
                    if (it != ctx->tensors.end()) {
                        return it->second;
                    }
                }
            }
            // Try .gamma for norm weights
            if (name.find("norm") != std::string::npos && name.find(".weight") != std::string::npos) {
                std::string gamma_name = name;
                size_t pos = gamma_name.rfind(".weight");
                if (pos != std::string::npos) {
                    gamma_name = gamma_name.substr(0, pos) + ".gamma";
                    it = ctx->tensors.find(gamma_name);
                    if (it != ctx->tensors.end()) {
                        return it->second;
                    }
                }
            }
        }
        return nullptr;
    };

    // Encoder tensors
    ctx->encoder.conv_in = get_tensor("diffusion.vae.encoder.conv_in.weight");
    ctx->encoder.conv_in_bias = get_tensor("diffusion.vae.encoder.conv_in.bias");
    ctx->encoder.norm_out = get_tensor("diffusion.vae.encoder.norm_out.weight");
    ctx->encoder.norm_out_bias = get_tensor("diffusion.vae.encoder.norm_out.bias");
    ctx->encoder.conv_out = get_tensor("diffusion.vae.encoder.conv_out.weight");
    ctx->encoder.conv_out_bias = get_tensor("diffusion.vae.encoder.conv_out.bias");
    ctx->encoder.quant_conv = get_tensor("diffusion.vae.quant_conv.weight");
    ctx->encoder.quant_conv_bias = get_tensor("diffusion.vae.quant_conv.bias");

    // Encoder down blocks
    for (int i = 0; i < params.n_blocks; i++) {
        auto & down_block = ctx->encoder.down_blocks[i];

        for (int j = 0; j < params.layers_per_block; j++) {
            auto & resnet = down_block.resnets[j];
            std::string prefix = "diffusion.vae.encoder.down." + std::to_string(i) +
                                ".block." + std::to_string(j);
            resnet.norm1 = get_tensor(prefix + ".norm1.weight");
            resnet.norm1_bias = get_tensor(prefix + ".norm1.bias");
            resnet.conv1 = get_tensor(prefix + ".conv1.weight");
            resnet.conv1_bias = get_tensor(prefix + ".conv1.bias");
            resnet.norm2 = get_tensor(prefix + ".norm2.weight");
            resnet.norm2_bias = get_tensor(prefix + ".norm2.bias");
            resnet.conv2 = get_tensor(prefix + ".conv2.weight");
            resnet.conv2_bias = get_tensor(prefix + ".conv2.bias");
            resnet.nin_shortcut = get_tensor(prefix + ".skip.weight");
            resnet.nin_shortcut_bias = get_tensor(prefix + ".skip.bias");
        }

        std::string ds_prefix = "diffusion.vae.encoder.down." + std::to_string(i) + ".downsample";
        down_block.downsample = get_tensor(ds_prefix + ".weight");
        down_block.downsample_bias = get_tensor(ds_prefix + ".bias");
    }

    // Encoder mid block
    auto & enc_mid = ctx->encoder.mid_block;
    enc_mid.resnet1.norm1 = get_tensor("diffusion.vae.encoder.mid.block1.norm1.weight");
    enc_mid.resnet1.norm1_bias = get_tensor("diffusion.vae.encoder.mid.block1.norm1.bias");
    enc_mid.resnet1.conv1 = get_tensor("diffusion.vae.encoder.mid.block1.conv1.weight");
    enc_mid.resnet1.conv1_bias = get_tensor("diffusion.vae.encoder.mid.block1.conv1.bias");
    enc_mid.resnet1.norm2 = get_tensor("diffusion.vae.encoder.mid.block1.norm2.weight");
    enc_mid.resnet1.norm2_bias = get_tensor("diffusion.vae.encoder.mid.block1.norm2.bias");
    enc_mid.resnet1.conv2 = get_tensor("diffusion.vae.encoder.mid.block1.conv2.weight");
    enc_mid.resnet1.conv2_bias = get_tensor("diffusion.vae.encoder.mid.block1.conv2.bias");

    enc_mid.attn.norm = get_tensor("diffusion.vae.encoder.mid.attn.norm.weight");
    enc_mid.attn.norm_bias = get_tensor("diffusion.vae.encoder.mid.attn.norm.bias");
    enc_mid.attn.q = get_tensor("diffusion.vae.encoder.mid.attn.q.weight");
    enc_mid.attn.q_bias = get_tensor("diffusion.vae.encoder.mid.attn.q.bias");
    enc_mid.attn.k = get_tensor("diffusion.vae.encoder.mid.attn.k.weight");
    enc_mid.attn.k_bias = get_tensor("diffusion.vae.encoder.mid.attn.k.bias");
    enc_mid.attn.v = get_tensor("diffusion.vae.encoder.mid.attn.v.weight");
    enc_mid.attn.v_bias = get_tensor("diffusion.vae.encoder.mid.attn.v.bias");
    enc_mid.attn.proj_out = get_tensor("diffusion.vae.encoder.mid.attn.proj_out.weight");
    enc_mid.attn.proj_out_bias = get_tensor("diffusion.vae.encoder.mid.attn.proj_out.bias");

    enc_mid.resnet2.norm1 = get_tensor("diffusion.vae.encoder.mid.block2.norm1.weight");
    enc_mid.resnet2.norm1_bias = get_tensor("diffusion.vae.encoder.mid.block2.norm1.bias");
    enc_mid.resnet2.conv1 = get_tensor("diffusion.vae.encoder.mid.block2.conv1.weight");
    enc_mid.resnet2.conv1_bias = get_tensor("diffusion.vae.encoder.mid.block2.conv1.bias");
    enc_mid.resnet2.norm2 = get_tensor("diffusion.vae.encoder.mid.block2.norm2.weight");
    enc_mid.resnet2.norm2_bias = get_tensor("diffusion.vae.encoder.mid.block2.norm2.bias");
    enc_mid.resnet2.conv2 = get_tensor("diffusion.vae.encoder.mid.block2.conv2.weight");
    enc_mid.resnet2.conv2_bias = get_tensor("diffusion.vae.encoder.mid.block2.conv2.bias");

    // Decoder tensors
    ctx->decoder.post_quant_conv = get_tensor("diffusion.vae.post_quant_conv.weight");
    ctx->decoder.post_quant_conv_bias = get_tensor("diffusion.vae.post_quant_conv.bias");
    ctx->decoder.conv_in = get_tensor("diffusion.vae.decoder.conv_in.weight");
    ctx->decoder.conv_in_bias = get_tensor("diffusion.vae.decoder.conv_in.bias");
    ctx->decoder.norm_out = get_tensor("diffusion.vae.decoder.norm_out.weight");
    ctx->decoder.norm_out_bias = get_tensor("diffusion.vae.decoder.norm_out.bias");
    ctx->decoder.conv_out = get_tensor("diffusion.vae.decoder.conv_out.weight");
    ctx->decoder.conv_out_bias = get_tensor("diffusion.vae.decoder.conv_out.bias");

    // ComfyUI/Qwen-Image 3D VAE format: different naming for conv_in/conv_out
    if (is_comfyui_format) {
        if (!ctx->decoder.conv_in) {
            ctx->decoder.conv_in = get_tensor("diffusion.vae.decoder.conv_in.weight_d3");
        }
        // norm_out is at conv_out.0.gamma in ComfyUI format
        if (!ctx->decoder.norm_out) {
            auto it = ctx->tensors.find("diffusion.vae.decoder.conv_out.0.gamma");
            if (it != ctx->tensors.end()) {
                ctx->decoder.norm_out = it->second;
            }
        }
        // conv_out is at conv_out.2 in ComfyUI format
        if (!ctx->decoder.conv_out) {
            auto it = ctx->tensors.find("diffusion.vae.decoder.conv_out.2.weight_d3");
            if (it != ctx->tensors.end()) {
                ctx->decoder.conv_out = it->second;
            }
        }
        if (!ctx->decoder.conv_out_bias) {
            auto it = ctx->tensors.find("diffusion.vae.decoder.conv_out.2.bias");
            if (it != ctx->tensors.end()) {
                ctx->decoder.conv_out_bias = it->second;
            }
        }
    }

    // Decoder mid block
    auto & dec_mid = ctx->decoder.mid_block;
    dec_mid.resnet1.norm1 = get_tensor("diffusion.vae.decoder.mid.block1.norm1.weight");
    dec_mid.resnet1.norm1_bias = get_tensor("diffusion.vae.decoder.mid.block1.norm1.bias");
    dec_mid.resnet1.conv1 = get_tensor("diffusion.vae.decoder.mid.block1.conv1.weight");
    dec_mid.resnet1.conv1_bias = get_tensor("diffusion.vae.decoder.mid.block1.conv1.bias");
    dec_mid.resnet1.norm2 = get_tensor("diffusion.vae.decoder.mid.block1.norm2.weight");
    dec_mid.resnet1.norm2_bias = get_tensor("diffusion.vae.decoder.mid.block1.norm2.bias");
    dec_mid.resnet1.conv2 = get_tensor("diffusion.vae.decoder.mid.block1.conv2.weight");
    dec_mid.resnet1.conv2_bias = get_tensor("diffusion.vae.decoder.mid.block1.conv2.bias");

    dec_mid.attn.norm = get_tensor("diffusion.vae.decoder.mid.attn.norm.weight");
    dec_mid.attn.norm_bias = get_tensor("diffusion.vae.decoder.mid.attn.norm.bias");
    dec_mid.attn.q = get_tensor("diffusion.vae.decoder.mid.attn.q.weight");
    dec_mid.attn.q_bias = get_tensor("diffusion.vae.decoder.mid.attn.q.bias");
    dec_mid.attn.k = get_tensor("diffusion.vae.decoder.mid.attn.k.weight");
    dec_mid.attn.k_bias = get_tensor("diffusion.vae.decoder.mid.attn.k.bias");
    dec_mid.attn.v = get_tensor("diffusion.vae.decoder.mid.attn.v.weight");
    dec_mid.attn.v_bias = get_tensor("diffusion.vae.decoder.mid.attn.v.bias");
    dec_mid.attn.proj_out = get_tensor("diffusion.vae.decoder.mid.attn.proj_out.weight");
    dec_mid.attn.proj_out_bias = get_tensor("diffusion.vae.decoder.mid.attn.proj_out.bias");

    dec_mid.resnet2.norm1 = get_tensor("diffusion.vae.decoder.mid.block2.norm1.weight");
    dec_mid.resnet2.norm1_bias = get_tensor("diffusion.vae.decoder.mid.block2.norm1.bias");
    dec_mid.resnet2.conv1 = get_tensor("diffusion.vae.decoder.mid.block2.conv1.weight");
    dec_mid.resnet2.conv1_bias = get_tensor("diffusion.vae.decoder.mid.block2.conv1.bias");
    dec_mid.resnet2.norm2 = get_tensor("diffusion.vae.decoder.mid.block2.norm2.weight");
    dec_mid.resnet2.norm2_bias = get_tensor("diffusion.vae.decoder.mid.block2.norm2.bias");
    dec_mid.resnet2.conv2 = get_tensor("diffusion.vae.decoder.mid.block2.conv2.weight");
    dec_mid.resnet2.conv2_bias = get_tensor("diffusion.vae.decoder.mid.block2.conv2.bias");

    // ComfyUI format: try alternative mid block naming
    if (is_comfyui_format && !dec_mid.resnet1.norm1) {
        // mid.0 = resnet1, mid.1 = attn, mid.2 = resnet2
        // Residual format: .residual.0 = norm1, .residual.2 = conv1, .residual.3 = norm2, .residual.6 = conv2
        dec_mid.resnet1.norm1 = get_tensor("diffusion.vae.decoder.mid.0.residual.0.gamma");
        dec_mid.resnet1.conv1 = get_tensor("diffusion.vae.decoder.mid.0.residual.2.weight_d3");
        dec_mid.resnet1.conv1_bias = get_tensor("diffusion.vae.decoder.mid.0.residual.2.bias");
        dec_mid.resnet1.norm2 = get_tensor("diffusion.vae.decoder.mid.0.residual.3.gamma");
        dec_mid.resnet1.conv2 = get_tensor("diffusion.vae.decoder.mid.0.residual.6.weight_d3");
        dec_mid.resnet1.conv2_bias = get_tensor("diffusion.vae.decoder.mid.0.residual.6.bias");

        // ComfyUI attention uses combined to_qkv
        dec_mid.attn.norm = get_tensor("diffusion.vae.decoder.mid.1.norm.gamma");
        // For combined QKV, we'll need to handle this specially in the graph builder
        // For now, store in q tensor and we'll split later
        dec_mid.attn.q = get_tensor("diffusion.vae.decoder.mid.1.to_qkv.weight");
        dec_mid.attn.q_bias = get_tensor("diffusion.vae.decoder.mid.1.to_qkv.bias");
        dec_mid.attn.proj_out = get_tensor("diffusion.vae.decoder.mid.1.proj.weight");
        dec_mid.attn.proj_out_bias = get_tensor("diffusion.vae.decoder.mid.1.proj.bias");

        dec_mid.resnet2.norm1 = get_tensor("diffusion.vae.decoder.mid.2.residual.0.gamma");
        dec_mid.resnet2.conv1 = get_tensor("diffusion.vae.decoder.mid.2.residual.2.weight_d3");
        dec_mid.resnet2.conv1_bias = get_tensor("diffusion.vae.decoder.mid.2.residual.2.bias");
        dec_mid.resnet2.norm2 = get_tensor("diffusion.vae.decoder.mid.2.residual.3.gamma");
        dec_mid.resnet2.conv2 = get_tensor("diffusion.vae.decoder.mid.2.residual.6.weight_d3");
        dec_mid.resnet2.conv2_bias = get_tensor("diffusion.vae.decoder.mid.2.residual.6.bias");
    }

    // Decoder up blocks
    for (int i = 0; i < params.n_blocks; i++) {
        auto & up_block = ctx->decoder.up_blocks[i];

        for (int j = 0; j < params.layers_per_block + 1; j++) {
            auto & resnet = up_block.resnets[j];
            std::string prefix = "diffusion.vae.decoder.up." + std::to_string(i) +
                                ".block." + std::to_string(j);
            resnet.norm1 = get_tensor(prefix + ".norm1.weight");
            resnet.norm1_bias = get_tensor(prefix + ".norm1.bias");
            resnet.conv1 = get_tensor(prefix + ".conv1.weight");
            resnet.conv1_bias = get_tensor(prefix + ".conv1.bias");
            resnet.norm2 = get_tensor(prefix + ".norm2.weight");
            resnet.norm2_bias = get_tensor(prefix + ".norm2.bias");
            resnet.conv2 = get_tensor(prefix + ".conv2.weight");
            resnet.conv2_bias = get_tensor(prefix + ".conv2.bias");
            resnet.nin_shortcut = get_tensor(prefix + ".skip.weight");
            resnet.nin_shortcut_bias = get_tensor(prefix + ".skip.bias");
        }

        std::string us_prefix = "diffusion.vae.decoder.up." + std::to_string(i) + ".upsample";
        up_block.upsample = get_tensor(us_prefix + ".weight");
        up_block.upsample_bias = get_tensor(us_prefix + ".bias");
    }

    // ComfyUI format: load flat up blocks
    // Structure: up.0,1,2 = 3 resnets, up.3 = upsample, up.4,5,6 = 3 resnets, up.7 = upsample, etc.
    if (is_comfyui_format && !ctx->decoder.up_blocks[0].resnets[0].norm1) {
        // ComfyUI has 15 up blocks (0-14) with different patterns:
        // Blocks 0,1,2, 4,5,6, 8,9,10, 12,13,14 = residual blocks
        // Blocks 3, 7, 11 = resample (upsample) blocks
        int comfy_block_map[4][4] = {
            {0, 1, 2, 3},    // Block 0: resnets at 0,1,2, upsample at 3
            {4, 5, 6, 7},    // Block 1: resnets at 4,5,6, upsample at 7
            {8, 9, 10, 11},  // Block 2: resnets at 8,9,10, upsample at 11
            {12, 13, 14, -1} // Block 3: resnets at 12,13,14, no upsample
        };

        for (int i = 0; i < params.n_blocks; i++) {
            auto & up_block = ctx->decoder.up_blocks[i];

            for (int j = 0; j < params.layers_per_block + 1; j++) {
                int comfy_idx = comfy_block_map[i][j];
                if (comfy_idx < 0) continue;

                auto & resnet = up_block.resnets[j];
                std::string prefix = "diffusion.vae.decoder.up." + std::to_string(comfy_idx);

                resnet.norm1 = get_tensor(prefix + ".residual.0.gamma");
                resnet.conv1 = get_tensor(prefix + ".residual.2.weight_d3");
                resnet.conv1_bias = get_tensor(prefix + ".residual.2.bias");
                resnet.norm2 = get_tensor(prefix + ".residual.3.gamma");
                resnet.conv2 = get_tensor(prefix + ".residual.6.weight_d3");
                resnet.conv2_bias = get_tensor(prefix + ".residual.6.bias");
                resnet.nin_shortcut = get_tensor(prefix + ".shortcut.weight");
                resnet.nin_shortcut_bias = get_tensor(prefix + ".shortcut.bias");
            }

            // Upsample at resample block indices: 3, 7, 11
            int us_idx = comfy_block_map[i][3];
            if (us_idx >= 0 && i < params.n_blocks - 1) {
                std::string us_prefix = "diffusion.vae.decoder.up." + std::to_string(us_idx) + ".resample.1";
                up_block.upsample = get_tensor(us_prefix + ".weight");
                up_block.upsample_bias = get_tensor(us_prefix + ".bias");
            }
        }
    }

    // Load 3D decoder weights for Qwen-Image
    if (params.is_3d && is_comfyui_format) {
        auto & dec3d = ctx->decoder_3d;

        // conv_in
        dec3d.conv_in = get_tensor("diffusion.vae.decoder.conv_in.weight_d3");
        dec3d.conv_in_bias = get_tensor("diffusion.vae.decoder.conv_in.bias");

        // mid block: mid.0 = resnet1, mid.1 = attn, mid.2 = resnet2
        dec3d.mid_resnet1.norm1 = get_tensor("diffusion.vae.decoder.mid.0.residual.0.gamma");
        dec3d.mid_resnet1.conv1 = get_tensor("diffusion.vae.decoder.mid.0.residual.2.weight_d3");
        dec3d.mid_resnet1.conv1_bias = get_tensor("diffusion.vae.decoder.mid.0.residual.2.bias");
        dec3d.mid_resnet1.norm2 = get_tensor("diffusion.vae.decoder.mid.0.residual.3.gamma");
        dec3d.mid_resnet1.conv2 = get_tensor("diffusion.vae.decoder.mid.0.residual.6.weight_d3");
        dec3d.mid_resnet1.conv2_bias = get_tensor("diffusion.vae.decoder.mid.0.residual.6.bias");

        dec3d.mid_attn.norm = get_tensor("diffusion.vae.decoder.mid.1.norm.gamma");
        dec3d.mid_attn.to_qkv = get_tensor("diffusion.vae.decoder.mid.1.to_qkv.weight");
        dec3d.mid_attn.to_qkv_bias = get_tensor("diffusion.vae.decoder.mid.1.to_qkv.bias");
        dec3d.mid_attn.proj_out = get_tensor("diffusion.vae.decoder.mid.1.proj.weight");
        dec3d.mid_attn.proj_out_bias = get_tensor("diffusion.vae.decoder.mid.1.proj.bias");

        dec3d.mid_resnet2.norm1 = get_tensor("diffusion.vae.decoder.mid.2.residual.0.gamma");
        dec3d.mid_resnet2.conv1 = get_tensor("diffusion.vae.decoder.mid.2.residual.2.weight_d3");
        dec3d.mid_resnet2.conv1_bias = get_tensor("diffusion.vae.decoder.mid.2.residual.2.bias");
        dec3d.mid_resnet2.norm2 = get_tensor("diffusion.vae.decoder.mid.2.residual.3.gamma");
        dec3d.mid_resnet2.conv2 = get_tensor("diffusion.vae.decoder.mid.2.residual.6.weight_d3");
        dec3d.mid_resnet2.conv2_bias = get_tensor("diffusion.vae.decoder.mid.2.residual.6.bias");

        // 15 flat up blocks (indices 0-14)
        // Resnets at: 0,1,2, 4,5,6, 8,9,10, 12,13,14
        // Upsamples at: 3, 7, 11
        for (int i = 0; i < 15; i++) {
            std::string prefix = "diffusion.vae.decoder.up." + std::to_string(i);

            if (i == 3 || i == 7 || i == 11) {
                // Upsample blocks: spatial resample + optional temporal conv
                int ui = (i == 3) ? 0 : (i == 7) ? 1 : 2;
                dec3d.upsamples[ui].conv = get_tensor(prefix + ".resample.1.weight");
                dec3d.upsamples[ui].conv_bias = get_tensor(prefix + ".resample.1.bias");
                // Temporal upsample conv (blocks 3 and 7 have time_conv, block 11 does not)
                dec3d.upsamples[ui].time_conv = get_tensor(prefix + ".time_conv.weight_d3");
                dec3d.upsamples[ui].time_conv_bias = get_tensor(prefix + ".time_conv.bias");
            } else {
                // Resnet blocks
                dec3d.up_blocks[i].norm1 = get_tensor(prefix + ".residual.0.gamma");
                dec3d.up_blocks[i].conv1 = get_tensor(prefix + ".residual.2.weight_d3");
                dec3d.up_blocks[i].conv1_bias = get_tensor(prefix + ".residual.2.bias");
                dec3d.up_blocks[i].norm2 = get_tensor(prefix + ".residual.3.gamma");
                dec3d.up_blocks[i].conv2 = get_tensor(prefix + ".residual.6.weight_d3");
                dec3d.up_blocks[i].conv2_bias = get_tensor(prefix + ".residual.6.bias");
                dec3d.up_blocks[i].shortcut = get_tensor(prefix + ".shortcut.weight");
                dec3d.up_blocks[i].shortcut_bias = get_tensor(prefix + ".shortcut.bias");
            }
        }

        // Output: conv_out.0 = norm_out, conv_out.2 = conv_out
        dec3d.norm_out = get_tensor("diffusion.vae.decoder.conv_out.0.gamma");
        dec3d.conv_out = get_tensor("diffusion.vae.decoder.conv_out.2.weight_d3");
        dec3d.conv_out_bias = get_tensor("diffusion.vae.decoder.conv_out.2.bias");

        // Log loading status
        fprintf(stderr, "%s: loaded 3D decoder tensors (conv_in=%p, mid_resnet1.norm1=%p, conv_out=%p)\n",
                __func__, (void*)dec3d.conv_in, (void*)dec3d.mid_resnet1.norm1, (void*)dec3d.conv_out);
    }

    // Qwen-Image-2.1 uses the same causal building blocks but its native
    // five-level SafeTensors layout flattens to 14 encoder / 19 decoder slots.
    // The converter preserves the weight_d3 names even for temporal kernel 1,
    // so these tensors always go through vae_causal_conv3d.
    if (params.vae_type == LLAMA_VAE_TYPE_QWEN_IMAGE_21) {
        auto load_resnet = [&](vae_resnet_block_3d & r, const std::string & p) {
            r.norm1=get_tensor(p+".residual.0.gamma"); r.conv1=get_tensor(p+".residual.2.weight_d3"); r.conv1_bias=get_tensor(p+".residual.2.bias");
            r.norm2=get_tensor(p+".residual.3.gamma"); r.conv2=get_tensor(p+".residual.6.weight_d3"); r.conv2_bias=get_tensor(p+".residual.6.bias");
            r.shortcut=get_tensor(p+".shortcut.weight_d3"); r.shortcut_bias=get_tensor(p+".shortcut.bias");
        };
        auto load_attn = [&](vae_attention_block_3d & a, const std::string & p) {
            a.norm=get_tensor(p+".norm.gamma"); a.to_qkv=get_tensor(p+".to_qkv.weight"); a.to_qkv_bias=get_tensor(p+".to_qkv.bias");
            a.proj_out=get_tensor(p+".proj.weight"); a.proj_out_bias=get_tensor(p+".proj.bias");
        };
        auto & de = ctx->decoder_3d; auto & en = ctx->encoder_3d;
        de.conv_in=get_tensor("diffusion.vae.decoder.conv_in.weight_d3"); de.conv_in_bias=get_tensor("diffusion.vae.decoder.conv_in.bias");
        load_resnet(de.mid_resnet1, "diffusion.vae.decoder.mid.0"); load_attn(de.mid_attn, "diffusion.vae.decoder.mid.1"); load_resnet(de.mid_resnet2, "diffusion.vae.decoder.mid.2");
        for(int i=0;i<19;i++) { std::string p="diffusion.vae.decoder.up."+std::to_string(i); if(i==3||i==7||i==11||i==15) { int u=(i-3)/4; de.upsamples[u].conv=get_tensor(p+".resample.1.weight"); de.upsamples[u].conv_bias=get_tensor(p+".resample.1.bias"); } else load_resnet(de.up_blocks[i],p); }
        de.norm_out=get_tensor("diffusion.vae.decoder.conv_out.0.gamma"); de.conv_out=get_tensor("diffusion.vae.decoder.conv_out.2.weight_d3"); de.conv_out_bias=get_tensor("diffusion.vae.decoder.conv_out.2.bias");
        en.conv_in=get_tensor("diffusion.vae.encoder.conv_in.weight_d3"); en.conv_in_bias=get_tensor("diffusion.vae.encoder.conv_in.bias");
        load_resnet(en.mid_resnet1, "diffusion.vae.encoder.mid.0"); load_attn(en.mid_attn, "diffusion.vae.encoder.mid.1"); load_resnet(en.mid_resnet2, "diffusion.vae.encoder.mid.2");
        for(int i=0;i<14;i++) { std::string p="diffusion.vae.encoder.down."+std::to_string(i); if(i==2||i==5||i==8||i==11) { int d=(i-2)/3; en.downsamples[d].conv=get_tensor(p+".resample.1.weight"); en.downsamples[d].conv_bias=get_tensor(p+".resample.1.bias"); } else load_resnet(en.down_blocks[i],p); }
        en.norm_out=get_tensor("diffusion.vae.encoder.conv_out.0.gamma"); en.conv_out=get_tensor("diffusion.vae.encoder.conv_out.2.weight_d3"); en.conv_out_bias=get_tensor("diffusion.vae.encoder.conv_out.2.bias");
        ctx->encoder.quant_conv=get_tensor("diffusion.vae.quant_conv.weight_d3"); ctx->encoder.quant_conv_bias=get_tensor("diffusion.vae.quant_conv.bias");
        ctx->decoder.post_quant_conv=get_tensor("diffusion.vae.post_quant_conv.weight_d3"); ctx->decoder.post_quant_conv_bias=get_tensor("diffusion.vae.post_quant_conv.bias");
        fprintf(stderr, "%s: loaded Qwen-Image-2.1 five-level causal VAE\n", __func__);
    }

    // Load 3D encoder weights for Wan/Qwen-Image
    if (params.is_3d && is_comfyui_format) {
        auto & enc3d = ctx->encoder_3d;

        // conv_in: CausalConv3d(3→96, 3x3x3)
        enc3d.conv_in = get_tensor("diffusion.vae.encoder.conv_in.weight_d3");
        enc3d.conv_in_bias = get_tensor("diffusion.vae.encoder.conv_in.bias");

        // Mid block: mid.0 = resnet1, mid.1 = attn, mid.2 = resnet2
        enc3d.mid_resnet1.norm1 = get_tensor("diffusion.vae.encoder.mid.0.residual.0.gamma");
        enc3d.mid_resnet1.conv1 = get_tensor("diffusion.vae.encoder.mid.0.residual.2.weight_d3");
        enc3d.mid_resnet1.conv1_bias = get_tensor("diffusion.vae.encoder.mid.0.residual.2.bias");
        enc3d.mid_resnet1.norm2 = get_tensor("diffusion.vae.encoder.mid.0.residual.3.gamma");
        enc3d.mid_resnet1.conv2 = get_tensor("diffusion.vae.encoder.mid.0.residual.6.weight_d3");
        enc3d.mid_resnet1.conv2_bias = get_tensor("diffusion.vae.encoder.mid.0.residual.6.bias");

        enc3d.mid_attn.norm = get_tensor("diffusion.vae.encoder.mid.1.norm.gamma");
        enc3d.mid_attn.to_qkv = get_tensor("diffusion.vae.encoder.mid.1.to_qkv.weight");
        enc3d.mid_attn.to_qkv_bias = get_tensor("diffusion.vae.encoder.mid.1.to_qkv.bias");
        enc3d.mid_attn.proj_out = get_tensor("diffusion.vae.encoder.mid.1.proj.weight");
        enc3d.mid_attn.proj_out_bias = get_tensor("diffusion.vae.encoder.mid.1.proj.bias");

        enc3d.mid_resnet2.norm1 = get_tensor("diffusion.vae.encoder.mid.2.residual.0.gamma");
        enc3d.mid_resnet2.conv1 = get_tensor("diffusion.vae.encoder.mid.2.residual.2.weight_d3");
        enc3d.mid_resnet2.conv1_bias = get_tensor("diffusion.vae.encoder.mid.2.residual.2.bias");
        enc3d.mid_resnet2.norm2 = get_tensor("diffusion.vae.encoder.mid.2.residual.3.gamma");
        enc3d.mid_resnet2.conv2 = get_tensor("diffusion.vae.encoder.mid.2.residual.6.weight_d3");
        enc3d.mid_resnet2.conv2_bias = get_tensor("diffusion.vae.encoder.mid.2.residual.6.bias");

        // 11 flat down blocks (indices 0-10)
        // Resnets at: 0,1, 3,4, 6,7, 9,10
        // Downsamples at: 2, 5, 8
        for (int i = 0; i < 11; i++) {
            std::string prefix = "diffusion.vae.encoder.down." + std::to_string(i);

            if (i == 2 || i == 5 || i == 8) {
                // Downsample block
                int di = (i == 2) ? 0 : (i == 5) ? 1 : 2;
                enc3d.downsamples[di].conv = get_tensor(prefix + ".resample.1.weight");
                enc3d.downsamples[di].conv_bias = get_tensor(prefix + ".resample.1.bias");
                // Temporal downsample conv (blocks 5 and 8 have time_conv, block 2 does not)
                enc3d.downsamples[di].time_conv = get_tensor(prefix + ".time_conv.weight_d3");
                enc3d.downsamples[di].time_conv_bias = get_tensor(prefix + ".time_conv.bias");
            } else {
                // Resnet block
                enc3d.down_blocks[i].norm1 = get_tensor(prefix + ".residual.0.gamma");
                enc3d.down_blocks[i].conv1 = get_tensor(prefix + ".residual.2.weight_d3");
                enc3d.down_blocks[i].conv1_bias = get_tensor(prefix + ".residual.2.bias");
                enc3d.down_blocks[i].norm2 = get_tensor(prefix + ".residual.3.gamma");
                enc3d.down_blocks[i].conv2 = get_tensor(prefix + ".residual.6.weight_d3");
                enc3d.down_blocks[i].conv2_bias = get_tensor(prefix + ".residual.6.bias");
                enc3d.down_blocks[i].shortcut = get_tensor(prefix + ".shortcut.weight");
                enc3d.down_blocks[i].shortcut_bias = get_tensor(prefix + ".shortcut.bias");
            }
        }

        // Output: conv_out.0 = norm_out, conv_out.2 = conv_out
        enc3d.norm_out = get_tensor("diffusion.vae.encoder.conv_out.0.gamma");
        enc3d.conv_out = get_tensor("diffusion.vae.encoder.conv_out.2.weight_d3");
        enc3d.conv_out_bias = get_tensor("diffusion.vae.encoder.conv_out.2.bias");

        fprintf(stderr, "%s: loaded 3D encoder tensors (conv_in=%p, mid_resnet1.norm1=%p, conv_out=%p)\n",
                __func__, (void*)enc3d.conv_in, (void*)enc3d.mid_resnet1.norm1, (void*)enc3d.conv_out);
    }

    // Auto-detect DC-AE from tensor names
    bool is_dcae = ctx->tensors.count("diffusion.vae.dcae.conv_in.weight") > 0;
    if (is_dcae && params.vae_type != LLAMA_VAE_TYPE_DCAE) {
        fprintf(stderr, "%s: auto-detected DC-AE VAE from tensor names\n", __func__);
        params = llama_vae_default_params(LLAMA_VAE_TYPE_DCAE);
        ctx->params = params;
    }

    // Load DC-AE decoder weights
    if (params.vae_type == LLAMA_VAE_TYPE_DCAE) {
        auto & dcae = ctx->dcae_dec;
        dcae.attention_head_dim = 32;

        // Conv in
        dcae.conv_in_w = get_tensor("diffusion.vae.dcae.conv_in.weight");
        dcae.conv_in_b = get_tensor("diffusion.vae.dcae.conv_in.bias");

        // 6 stages:
        // Stage 0: 3 EfficientViTBlocks, no upsample (channels=1024)
        // Stage 1: upsample + 3 EfficientViTBlocks (channels=1024)
        // Stage 2: upsample + 3 EfficientViTBlocks (channels=512)
        // Stage 3: upsample + 3 ResBlocks (channels=512)
        // Stage 4: upsample + 3 ResBlocks (channels=256)
        // Stage 5: upsample + 3 ResBlocks (channels=128)
        bool stage_is_evit[6] = {true, true, true, false, false, false};

        for (int i = 0; i < 6; i++) {
            auto & stage = dcae.stages[i];
            stage.is_efficientvit = stage_is_evit[i];
            stage.has_upsample = (i > 0);

            int block_start = stage.has_upsample ? 1 : 0;
            int n_blocks = 3;

            // Upsample (DCUpBlock2d: interpolate 2x + Conv2d 3x3)
            if (stage.has_upsample) {
                std::string prefix = "diffusion.vae.dcae.stage." + std::to_string(i) + ".op.0";
                stage.upsample.conv_w = get_tensor(prefix + ".conv.weight");
                stage.upsample.conv_b = get_tensor(prefix + ".conv.bias");
            }

            // Blocks
            if (stage.is_efficientvit) {
                stage.evit_blocks.resize(n_blocks);
                for (int j = 0; j < n_blocks; j++) {
                    int op_idx = block_start + j;
                    std::string prefix = "diffusion.vae.dcae.stage." + std::to_string(i) +
                                         ".op." + std::to_string(op_idx);
                    auto & evit = stage.evit_blocks[j];

                    // Linear attention
                    evit.attn.to_qkv_w = get_tensor(prefix + ".attn.qkv.weight");
                    evit.attn.to_qkv_b = get_tensor(prefix + ".attn.qkv.bias");
                    evit.attn.aggreg_w  = get_tensor(prefix + ".attn.aggreg_dw.weight");
                    evit.attn.aggreg_b  = get_tensor(prefix + ".attn.aggreg_dw.bias");
                    evit.attn.proj_w    = get_tensor(prefix + ".attn.proj.weight");
                    evit.attn.proj_b    = get_tensor(prefix + ".attn.proj.bias");
                    evit.attn.norm_w    = get_tensor(prefix + ".attn.norm.weight");
                    evit.attn.norm_b    = get_tensor(prefix + ".attn.norm.bias");

                    // GLUMBConv FFN
                    evit.conv_out.conv_up_w   = get_tensor(prefix + ".ff.conv_up.weight");
                    evit.conv_out.conv_up_b   = get_tensor(prefix + ".ff.conv_up.bias");
                    evit.conv_out.conv_dw_w   = get_tensor(prefix + ".ff.conv_dw.weight");
                    evit.conv_out.conv_dw_b   = get_tensor(prefix + ".ff.conv_dw.bias");
                    evit.conv_out.conv_down_w = get_tensor(prefix + ".ff.conv_down.weight");
                    evit.conv_out.conv_down_b = get_tensor(prefix + ".ff.conv_down.bias");
                    evit.conv_out.norm_w      = get_tensor(prefix + ".ff.norm.weight");
                    evit.conv_out.norm_b      = get_tensor(prefix + ".ff.norm.bias");
                }
            } else {
                stage.resblocks.resize(n_blocks);
                for (int j = 0; j < n_blocks; j++) {
                    int op_idx = block_start + j;
                    std::string prefix = "diffusion.vae.dcae.stage." + std::to_string(i) +
                                         ".op." + std::to_string(op_idx);
                    auto & rb = stage.resblocks[j];

                    rb.conv1_w = get_tensor(prefix + ".conv1.weight");
                    rb.conv1_b = get_tensor(prefix + ".conv1.bias");
                    rb.conv2_w = get_tensor(prefix + ".conv2.weight");
                    rb.norm_w  = get_tensor(prefix + ".norm.weight");
                    rb.norm_b  = get_tensor(prefix + ".norm.bias");
                }
            }
        }

        // Final output: RMSNorm → ReLU → Conv2d
        dcae.norm_out_w = get_tensor("diffusion.vae.dcae.norm_out.weight");
        dcae.norm_out_b = get_tensor("diffusion.vae.dcae.norm_out.bias");
        dcae.conv_out_w = get_tensor("diffusion.vae.dcae.conv_out.weight");
        dcae.conv_out_b = get_tensor("diffusion.vae.dcae.conv_out.bias");

        fprintf(stderr, "%s: loaded DC-AE decoder tensors (conv_in=%p, norm_out=%p, conv_out=%p)\n",
                __func__, (void*)dcae.conv_in_w, (void*)dcae.norm_out_w, (void*)dcae.conv_out_w);
    }

    // Initialize backend
    // NOTE: VAE uses CPU backend by default because Vulkan's ggml_conv_2d/im2col
    // produces incorrect results (wrong intermediate values that compound through
    // the decoder). Set LLAMA_VAE_GPU=1 to force GPU backend.
    //
    // The VALUE is parsed. This used to be a bare `getenv(...) != nullptr`
    // presence check, which meant `LLAMA_VAE_GPU=0` -- the obvious way to
    // turn it off, and the way a systemd drop-in would express it -- silently
    // turned it ON. See llama_vae_env_enabled.
    //
    // force_host is set only when this load IS the host mirror of an already
    // loaded device VAE; see vae_get_host_mirror.
    if (!force_host && llama_vae_env_enabled(getenv("LLAMA_VAE_GPU"))) {
        ctx->backend = ggml_backend_init_best();
    } else {
        ctx->backend = ggml_backend_cpu_init();
    }
    if (ctx->backend) {
        fprintf(stderr, "%s: using backend: %s\n", __func__,
                ggml_backend_name(ctx->backend));
    }
    if (!ctx->backend) {
        fprintf(stderr, "%s: failed to initialize backend\n", __func__);
        gguf_free(ctx_gguf);
        ggml_free(ctx_meta);
        llama_vae_free(ctx);
        return nullptr;
    }

    // Allocate buffer for tensors
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(ctx->backend);
    ctx->buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx->ctx_weights, buft);
    if (!ctx->buffer) {
        fprintf(stderr, "%s: failed to allocate tensor buffer\n", __func__);
        gguf_free(ctx_gguf);
        ggml_free(ctx_meta);
        llama_vae_free(ctx);
        return nullptr;
    }

    // Load tensor data from file
    std::ifstream fin(model_path, std::ios::binary);
    if (!fin) {
        fprintf(stderr, "%s: failed to open file for reading\n", __func__);
        gguf_free(ctx_gguf);
        ggml_free(ctx_meta);
        llama_vae_free(ctx);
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

    // Load batch norm statistics for FLUX2 VAE
    {
        auto bn_mean_it = ctx->tensors.find("diffusion.vae.batch_norm.running_mean");
        auto bn_var_it  = ctx->tensors.find("diffusion.vae.batch_norm.running_var");
        if (bn_mean_it != ctx->tensors.end() && bn_var_it != ctx->tensors.end()) {
            struct ggml_tensor * bn_mean = bn_mean_it->second;
            struct ggml_tensor * bn_var  = bn_var_it->second;
            int n_bn = (int)ggml_nelements(bn_mean);
            if (n_bn == 128 && ggml_nelements(bn_var) == 128) {
                // Copy batch norm data from backend tensor to CPU arrays
                ggml_backend_tensor_get(bn_mean, ctx->bn_running_mean, 0, 128 * sizeof(float));
                ggml_backend_tensor_get(bn_var,  ctx->bn_running_var,  0, 128 * sizeof(float));
                ctx->has_batch_norm = true;
                fprintf(stderr, "%s: loaded FLUX2 batch norm statistics (128 channels)\n", __func__);

                // Auto-upgrade to FLUX2 type if not already set
                if (params.vae_type != LLAMA_VAE_TYPE_FLUX2) {
                    fprintf(stderr, "%s: auto-detected FLUX2 VAE from batch norm tensors\n", __func__);
                    params.vae_type = LLAMA_VAE_TYPE_FLUX2;
                    params.latent_channels = 32;
                    params.scaling_factor = 1.0f;
                    params.shift_factor = 0.0f;
                    ctx->params = params;
                }
            } else {
                fprintf(stderr, "%s: warning: batch norm tensor size mismatch (mean=%d, var=%d, expected 128)\n",
                        __func__, n_bn, (int)ggml_nelements(bn_var));
            }
        }
    }

    // Cleanup
    gguf_free(ctx_gguf);
    ggml_free(ctx_meta);

    ctx->model_path    = model_path;
    ctx->is_host_mirror = force_host;

    return ctx;
}

struct llama_vae_ctx * llama_vae_load_with_params(
    const char * model_path,
    struct llama_vae_params params
) {
    return vae_load_with_params_impl(model_path, params, /*force_host =*/ false);
}

static struct llama_vae_ctx * vae_get_host_mirror(struct llama_vae_ctx * ctx) {
    if (!ctx || ctx->is_host_mirror || ctx->model_path.empty()) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(ctx->host_mirror_mutex);
    if (ctx->host_mirror)        { return ctx->host_mirror; }
    if (ctx->host_mirror_failed) { return nullptr; }

    fprintf(stderr, "%s: building a host-resident copy of '%s' so whole-image VAE work "
                    "can continue while the device is full\n",
            __func__, ctx->model_path.c_str());

    struct llama_vae_ctx * mirror =
        vae_load_with_params_impl(ctx->model_path.c_str(), ctx->params, /*force_host =*/ true);
    if (!mirror) {
        // Remember the failure: retrying a load that just failed, once per
        // render, would turn a slow path into a stalled one.
        ctx->host_mirror_failed = true;
        fprintf(stderr, "%s: could not build the host copy; whole-image VAE work cannot "
                        "continue on this render\n", __func__);
        return nullptr;
    }
    mirror->tile_options = ctx->tile_options;
    ctx->host_mirror = mirror;
    return mirror;
}

void llama_vae_free(struct llama_vae_ctx * ctx) {
    if (!ctx) return;

    if (ctx->host_mirror) {
        llama_vae_free(ctx->host_mirror);
        ctx->host_mirror = nullptr;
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
// Encode/Decode implementation
//

// Build and run the encode graph against exactly one context's weights. The
// caller decides whether a failure here is final or worth retrying on the host
// twin; this function never substitutes a different algorithm.
static struct ggml_tensor * vae_encode_on(
    struct llama_vae_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * image
) {
    if (!ctx || !gctx || !image) return nullptr;

    // Validate input dimensions (use ggml_n_dims to get effective dimensions)
    int n_dims = ggml_n_dims(image);
    if (n_dims != 3 && n_dims != 4) {
        fprintf(stderr, "%s: expected 3D or 4D input tensor, got %dD\n", __func__, n_dims);
        return nullptr;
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
        return nullptr;
    }

    // Build computation graph
    // 4096 was enough while every conv was one node. The 3D path's dispatch
    // bound splits a conv into up to VAE_CONV3D_MAX_CHUNKS pieces of ~9 nodes
    // each across ~22 convs, so the ceiling has to cover that or graph
    // construction aborts inside ggml_visit_parents_graph -- which is what an
    // over-small LLAMA_VAE_CONV_CHUNK_MB used to do. A cgraph's nodes are
    // pointers, so 64 Ki of them is a few MB out of a 512 MB descriptor arena
    // and costs nothing when unused. The shipped 256 MiB budget uses ~11 chunks
    // per conv at 512x512; this is headroom, not the expected size.
    struct ggml_cgraph * graph = ggml_new_graph_custom(graph_ctx, 65536, false);

    // Create input tensor in graph context
    struct ggml_tensor * input = nullptr;
    if (n_dims == 3) {
        input = ggml_new_tensor_4d(graph_ctx, GGML_TYPE_F32,
            image->ne[0], image->ne[1], image->ne[2], 1);
    } else {
        input = ggml_new_tensor_4d(graph_ctx, GGML_TYPE_F32,
            image->ne[0], image->ne[1], image->ne[2], image->ne[3]);
    }
    ggml_set_name(input, "image_input");
    ggml_set_input(input);

    struct ggml_tensor * output = llama_vae_build_encoder_graph(ctx, graph_ctx, graph, input);
    if (!output) {
        ggml_free(graph_ctx);
        return nullptr;
    }

    // Mark output tensor
    ggml_set_output(output);

    // The allocator that backs every tensor in this graph, held until after
    // the output has been read out below.
    vae_graph_run run;
    if (!vae_try_backend(ctx->backend, graph, input, image->data, ggml_nbytes(image), run)) {
        ggml_free(graph_ctx);
        return nullptr;
    }

    // Create output tensor in caller's context and copy result
    int64_t out_dims[4] = { output->ne[0], output->ne[1], output->ne[2], output->ne[3] };
    struct ggml_tensor * result = ggml_new_tensor_4d(gctx, GGML_TYPE_F32,
        out_dims[0], out_dims[1], out_dims[2], out_dims[3]);

    // Copy computed output to result tensor
    ggml_backend_tensor_get(output, result->data, 0, ggml_nbytes(output));

    // Cleanup
    ggml_free(graph_ctx);

    return result;
}

struct ggml_tensor * llama_vae_encode_batch(
    struct llama_vae_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * images
) {
    return llama_vae_encode(ctx, gctx, images);
}

// See vae_encode_on: one context's weights, no algorithm substitution.
static struct ggml_tensor * vae_decode_on(
    struct llama_vae_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * latent
) {
    if (!ctx || !gctx || !latent) return nullptr;

    // Validate input dimensions (use ggml_n_dims to get effective dimensions)
    int n_dims = ggml_n_dims(latent);
    if (n_dims != 3 && n_dims != 4) {
        fprintf(stderr, "%s: expected 3D or 4D input tensor, got %dD\n", __func__, n_dims);
        return nullptr;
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
        return nullptr;
    }

    // Build computation graph
    // 4096 was enough while every conv was one node. The 3D path's dispatch
    // bound splits a conv into up to VAE_CONV3D_MAX_CHUNKS pieces of ~9 nodes
    // each across ~22 convs, so the ceiling has to cover that or graph
    // construction aborts inside ggml_visit_parents_graph -- which is what an
    // over-small LLAMA_VAE_CONV_CHUNK_MB used to do. A cgraph's nodes are
    // pointers, so 64 Ki of them is a few MB out of a 512 MB descriptor arena
    // and costs nothing when unused. The shipped 256 MiB budget uses ~11 chunks
    // per conv at 512x512; this is headroom, not the expected size.
    struct ggml_cgraph * graph = ggml_new_graph_custom(graph_ctx, 65536, false);

    // Create input tensor in graph context
    struct ggml_tensor * input = nullptr;
    if (n_dims == 3) {
        input = ggml_new_tensor_4d(graph_ctx, GGML_TYPE_F32,
            latent->ne[0], latent->ne[1], latent->ne[2], 1);
    } else {
        input = ggml_new_tensor_4d(graph_ctx, GGML_TYPE_F32,
            latent->ne[0], latent->ne[1], latent->ne[2], latent->ne[3]);
    }
    ggml_set_name(input, "latent_input");
    ggml_set_input(input);

    struct ggml_tensor * output = llama_vae_build_decoder_graph(ctx, graph_ctx, graph, input);
    if (!output) {
        ggml_free(graph_ctx);
        return nullptr;
    }

    // Mark output tensor
    ggml_set_output(output);

    // Device first; the SAME graph on the CPU if the device cannot place it.
    // Never a different (tiled) algorithm -- see the comment on
    // vae_run_with_host_fallback. `run` keeps the graph's buffer alive through
    // the debug dump and the output read below.
    vae_graph_run run;
    if (!vae_try_backend(ctx->backend, graph, input, latent->data, ggml_nbytes(latent), run)) {
        ggml_free(graph_ctx);
        return nullptr;
    }

    // Debug: dump intermediate tensor stats
    if (getenv("LLAMA_DEBUG_VAE")) {
        const char * debug_names[] = {
            "vae_post_quant", "vae_conv_in", "vae_mid_block",
            "vae_up_3", "vae_up_2", "vae_up_1", "vae_up_0",
            "vae_norm_out", nullptr
        };
        for (int di = 0; debug_names[di]; di++) {
            struct ggml_tensor * dt = ggml_graph_get_tensor(graph, debug_names[di]);
            if (dt) {
                int64_t dn = ggml_nelements(dt);
                std::vector<float> buf(dn);
                ggml_backend_tensor_get(dt, buf.data(), 0, dn * sizeof(float));
                float mn = buf[0], mx = buf[0];
                double sum = 0, ssq = 0;
                for (int64_t j = 0; j < dn; j++) {
                    if (buf[j] < mn) mn = buf[j];
                    if (buf[j] > mx) mx = buf[j];
                    sum += buf[j];
                    ssq += (double)buf[j] * (double)buf[j];
                }
                double mean = sum / dn;
                double sd = sqrt(ssq / dn - mean * mean);
                fprintf(stderr, "%s: [DEBUG] %s: shape=[%lld,%lld,%lld,%lld] std=%.6f mean=%.6f min=%.4f max=%.4f\n",
                    __func__, debug_names[di],
                    (long long)dt->ne[0], (long long)dt->ne[1], (long long)dt->ne[2], (long long)dt->ne[3],
                    (float)sd, (float)mean, mn, mx);
            }
        }
    }

    // Create output tensor in caller's context and copy result
    int64_t out_dims[4] = { output->ne[0], output->ne[1], output->ne[2], output->ne[3] };
    struct ggml_tensor * result = ggml_new_tensor_4d(gctx, GGML_TYPE_F32,
        out_dims[0], out_dims[1], out_dims[2], out_dims[3]);

    // Copy computed output to result tensor
    ggml_backend_tensor_get(output, result->data, 0, ggml_nbytes(output));

    // Cleanup
    ggml_free(graph_ctx);

    return result;
}

// The device path first; on a placement failure, the SAME whole-image graph
// rebuilt against a host-resident copy of these exact weights. Returns null
// only when the host attempt failed too, which is a real failure and must stay
// one. See the block comment above g_vae_host_retries.
static struct ggml_tensor * vae_run_with_host_fallback(
    struct llama_vae_ctx * ctx,
    struct ggml_context       * gctx,
    const struct ggml_tensor  * in,
    bool                        is_decode
) {
    const char * what = is_decode ? "decode" : "encode";
    struct ggml_tensor * out = is_decode ? vae_decode_on(ctx, gctx, in)
                                         : vae_encode_on(ctx, gctx, in);
    if (out) { return out; }
    if (vae_ctx_is_host(ctx)) {
        fprintf(stderr, "%s: host VAE %s failed; there is no further fallback\n", __func__, what);
        return nullptr;
    }
    fprintf(stderr, "%s: VAE %s could not be placed on %s (device full?); retrying the SAME "
                    "whole-image graph with host-resident weights. This is slower, and it keeps "
                    "the output identical to an uncontended render -- it does NOT tile.\n",
            __func__, what, ctx && ctx->backend ? ggml_backend_name(ctx->backend) : "the device");

    struct llama_vae_ctx * mirror = vae_get_host_mirror(ctx);
    if (!mirror) { return nullptr; }

    out = is_decode ? vae_decode_on(mirror, gctx, in) : vae_encode_on(mirror, gctx, in);
    if (out) {
        g_vae_host_retries.fetch_add(1, std::memory_order_relaxed);
    } else {
        fprintf(stderr, "%s: VAE %s failed with host-resident weights as well\n", __func__, what);
    }
    return out;
}

struct ggml_tensor * llama_vae_encode(
    struct llama_vae_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * image
) {
    return vae_run_with_host_fallback(ctx, gctx, image, /*is_decode =*/ false);
}

struct ggml_tensor * llama_vae_decode(
    struct llama_vae_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * latent
) {
    return vae_run_with_host_fallback(ctx, gctx, latent, /*is_decode =*/ true);
}

struct ggml_tensor * llama_vae_decode_batch(
    struct llama_vae_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * latents
) {
    return llama_vae_decode(ctx, gctx, latents);
}

//
// ── THE 3D CAUSAL CLIP DECODER ──────────────────────────────────────────────
//
// Wan's temporal compression is 4, and until this existed the pipeline pretended
// it was 1: it decoded each latent frame as an independent T=1 clip, so every
// frame after the first was reconstructed with a causal history of ZEROS instead
// of the previous frame's activations. Frame 0 came out right (its history
// genuinely is zeros); frames 1..N came out contrast-clipped.
//

bool llama_vae_has_temporal_upsampling(const struct llama_vae_ctx * ctx) {
    if (!ctx || !ctx->params.is_3d) return false;
    // The GGUF is the authority, not a constant: a conversion without the
    // time_conv tensors must keep the old one-frame-per-latent behaviour rather
    // than silently produce a clip four times too long.
    return ctx->decoder_3d.upsamples[0].time_conv != nullptr ||
           ctx->decoder_3d.upsamples[1].time_conv != nullptr;
}

int llama_vae_video_frames_for_latents(const struct llama_vae_ctx * ctx,
                                            int latent_frames) {
    if (latent_frames < 1) return 0;
    if (!llama_vae_has_temporal_upsampling(ctx)) return latent_frames;
    return 1 + 4 * (latent_frames - 1);
}

int llama_vae_latents_for_video_frames(const struct llama_vae_ctx * ctx,
                                            int pixel_frames) {
    if (pixel_frames < 1) return 0;
    if (!llama_vae_has_temporal_upsampling(ctx)) return pixel_frames;
    if ((pixel_frames - 1) % 4 != 0) return 0;   // off-grid: refused, never rounded
    return 1 + (pixel_frames - 1) / 4;
}

// Run ONE causal chunk (one latent frame) through the 3D decoder, feeding the
// cache in and reading the updated cache out. Returns a heap vector of the
// chunk's pixel frames in [W,H,3,T_out] ggml order, or empty on failure.
static bool vae_decode_3d_chunk(struct llama_vae_ctx * ctx,
                                const float *   latent_frame,
                                size_t          latent_bytes,
                                int64_t         lw, int64_t lh, int64_t lc,
                                int             dump_chunk,
                                std::vector<float> & out_pixels,
                                int64_t out_ne[4]) {
    struct ggml_init_params graph_params = { (size_t) 512 * 1024 * 1024, nullptr, true };
    struct ggml_context * graph_ctx = ggml_init(graph_params);
    if (!graph_ctx) {
        fprintf(stderr, "%s: failed to create graph context\n", __func__);
        return false;
    }
    struct ggml_cgraph * graph = ggml_new_graph_custom(graph_ctx, 65536, false);

    struct ggml_tensor * input = ggml_new_tensor_4d(graph_ctx, GGML_TYPE_F32, lw, lh, lc, 1);
    ggml_set_name(input, "latent_input");
    ggml_set_input(input);

    vae_causal_cache * cache = ctx->decode3d_cache;
    cache->idx = 0;
    cache->in_nodes.clear();
    cache->out_nodes.clear();

    // ── THE PUBLIC BUILDER, NOT THE 3D ONE ──────────────────────────────────
    //
    // SCAFFOLD DEFECT, found by the per-stage reference diff and not by anything
    // else: the scaffold called llama_vae_build_decoder_graph_3d directly,
    // which SKIPS the post_quant_conv that llama_vae_build_decoder_graph
    // applies immediately before it dispatches on `is_3d` (:1846). Wan's
    // post_quant_conv is a real trained 1x1 conv mixing the 16 latent channels
    // (`diffusion.vae.post_quant_conv.weight` is present in the GGUF), and
    // diffusers' AutoencoderKLWan._decode applies it too -- but because it is
    // 1x1 it preserves the shape exactly, so omitting it produces no error, no
    // warning and a plausible-looking picture. Every existing decode goes
    // through the public builder; a clip decode that did not would have been
    // silently decoding a differently-mixed latent from every still.
    //
    // Measured on the reference at the 64x64 geometry: skipping post_quant_conv
    // moves conv_out by max 0.94 on a [-1.2, 1.2] output. That is not a
    // rounding difference, it is a different picture.
    struct ggml_tensor * output = llama_vae_build_decoder_graph(ctx, graph_ctx, graph, input);
    if (!output) { ggml_free(graph_ctx); return false; }
    ggml_set_output(output);

    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));
    if (!allocr || !ggml_gallocr_reserve(allocr, graph) || !ggml_gallocr_alloc_graph(allocr, graph)) {
        fprintf(stderr, "%s: failed to allocate the chunk graph\n", __func__);
        if (allocr) ggml_gallocr_free(allocr);
        ggml_free(graph_ctx);
        return false;
    }

    // ── THE NUMBER ADMISSION HAS TO PREDICT ─────────────────────────────────
    //
    // This is the clip decode's real peak -- ~18.6 GiB at 832x480 on the OD=4
    // chunks -- and it lives in the VAE's own gallocr buffer, NOT in the arena
    // llama_video_diffusion_pool_bytes budgets. Reported here because
    // `llama_video_diffusion_decode_graph_bytes` is a MODEL of this
    // quantity, and a model with no way to be checked against the thing it
    // models is how a 6.6x under-report survived a whole round.
    // Gated, so a normal render prints nothing.
    if (getenv("LLAMA_VAE_REPORT_GRAPH_BYTES")) {
        fprintf(stderr, "%s: chunk %d graph buffer: %zu bytes (%.1f MiB), latent %lldx%lldx%lld\n",
                __func__, dump_chunk, ggml_gallocr_get_buffer_size(allocr, 0),
                (double) ggml_gallocr_get_buffer_size(allocr, 0) / (1024.0 * 1024.0),
                (long long) lw, (long long) lh, (long long) lc);
    }

    ggml_backend_tensor_set(input, latent_frame, 0, latent_bytes);

    // Feed the previous chunk's cached activations in. These nodes are graph
    // INPUTS created by vae_causal_conv3d; nothing computes them, so if this
    // loop is wrong the conv silently reads uninitialised arena bytes rather
    // than failing.
    for (size_t i = 0; i < cache->in_nodes.size(); i++) {
        struct ggml_tensor * n = cache->in_nodes[i];
        if (!n) continue;
        const vae_causal_cache::slot & s = cache->slots[i];
        const size_t want = ggml_nbytes(n);
        if (s.data.size() * sizeof(float) != want) {
            fprintf(stderr, "%s: cache slot %zu is %zu bytes but the graph wants %zu -- refusing "
                            "to feed a mismatched causal history\n",
                    __func__, i, s.data.size() * sizeof(float), want);
            ggml_gallocr_free(allocr);
            ggml_free(graph_ctx);
            return false;
        }
        ggml_backend_tensor_set(n, s.data.data(), 0, want);
    }

    if (ggml_backend_graph_compute(ctx->backend, graph) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "%s: chunk graph computation failed\n", __func__);
        ggml_gallocr_free(allocr);
        ggml_free(graph_ctx);
        return false;
    }

    // Read the updated cache back out BEFORE the arena goes away.
    for (size_t i = 0; i < cache->out_nodes.size(); i++) {
        struct ggml_tensor * n = cache->out_nodes[i];
        if (!n) continue;
        if (cache->slots.size() <= i) cache->slots.resize(i + 1);
        vae_causal_cache::slot & s = cache->slots[i];
        s.ne[0] = n->ne[0]; s.ne[1] = n->ne[1]; s.ne[2] = n->ne[2]; s.ne[3] = n->ne[3];
        s.data.resize((size_t) ggml_nelements(n));
        ggml_backend_tensor_get(n, s.data.data(), 0, ggml_nbytes(n));
    }

    // ── STAGE TAPS OUT ──────────────────────────────────────────────────────
    //
    // Written only when LLAMA_VAE_DUMP_DIR names a directory AND
    // LLAMA_DEBUG_VAE armed the taps in the graph builder. Raw float32 in
    // this file's ggml order, one file per stage per chunk, plus a manifest
    // line carrying ne[] -- because a raw blob whose axis order is guessed is
    // how a "matching" diff gets produced from a transposed tensor.
    if (const char * dump_dir = getenv("LLAMA_VAE_DUMP_DIR")) {
        char manifest_path[1024];
        snprintf(manifest_path, sizeof(manifest_path), "%s/manifest.txt", dump_dir);
        FILE * manifest = fopen(manifest_path, "a");
        for (int i = 0; i < ggml_graph_n_nodes(graph); i++) {
            struct ggml_tensor * n = ggml_graph_node(graph, i);
            if (!n || strncmp(ggml_get_name(n), "vae3d_stage_", 12) != 0) { continue; }
            char path[1152];
            snprintf(path, sizeof(path), "%s/c%d_%s.f32", dump_dir, dump_chunk, ggml_get_name(n));
            std::vector<float> buf((size_t) ggml_nelements(n));
            ggml_backend_tensor_get(n, buf.data(), 0, ggml_nbytes(n));
            if (FILE * f = fopen(path, "wb")) {
                fwrite(buf.data(), sizeof(float), buf.size(), f);
                fclose(f);
            }
            if (manifest) {
                fprintf(manifest, "c%d_%s.f32 %lld %lld %lld %lld\n",
                        dump_chunk, ggml_get_name(n),
                        (long long) n->ne[0], (long long) n->ne[1],
                        (long long) n->ne[2], (long long) n->ne[3]);
            }
        }
        if (manifest) { fclose(manifest); }
    }

    out_ne[0] = output->ne[0]; out_ne[1] = output->ne[1];
    out_ne[2] = output->ne[2]; out_ne[3] = output->ne[3];
    out_pixels.resize((size_t) ggml_nelements(output));
    ggml_backend_tensor_get(output, out_pixels.data(), 0, ggml_nbytes(output));

    ggml_gallocr_free(allocr);
    ggml_free(graph_ctx);
    return true;
}

struct ggml_tensor * llama_vae_decode_video_3d(
    struct llama_vae_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * latents
) {
    if (!ctx || !gctx || !latents) return nullptr;
    if (!llama_vae_has_temporal_upsampling(ctx)) {
        fprintf(stderr, "%s: this VAE has no temporal upsampling; use llama_vae_decode "
                        "per frame\n", __func__);
        return nullptr;
    }

    const int64_t lw = latents->ne[0], lh = latents->ne[1], lc = latents->ne[2];
    const int64_t F  = ggml_n_dims(latents) >= 4 ? latents->ne[3] : 1;
    const size_t  frame_elems = (size_t) lw * lh * lc;

    const int total_frames = llama_vae_video_frames_for_latents(ctx, (int) F);

    vae_causal_cache cache;
    ctx->decode3d_cache = &cache;

    std::vector<float> all;
    int64_t out_w = 0, out_h = 0;
    int     produced = 0;

    for (int64_t f = 0; f < F; f++) {
        cache.first_chunk = (f == 0);

        std::vector<float> chunk;
        int64_t ne[4] = { 0, 0, 0, 0 };
        if (!vae_decode_3d_chunk(ctx, (const float *) latents->data + f * frame_elems,
                                 frame_elems * sizeof(float), lw, lh, lc, (int) f, chunk, ne)) {
            fprintf(stderr, "%s: chunk %lld/%lld failed; failing the decode rather than "
                            "returning a clip with a hole in it\n",
                    __func__, (long long) f + 1, (long long) F);
            ctx->decode3d_cache = nullptr;
            return nullptr;
        }

        // ne is [W, H, 3, T_out]: 1 frame for chunk 0, 4 thereafter.
        if (out_w == 0) { out_w = ne[0]; out_h = ne[1]; }
        if (ne[0] != out_w || ne[1] != out_h) {
            fprintf(stderr, "%s: chunk %lld changed frame size (%lldx%lld vs %lldx%lld)\n",
                    __func__, (long long) f, (long long) ne[0], (long long) ne[1],
                    (long long) out_w, (long long) out_h);
            ctx->decode3d_cache = nullptr;
            return nullptr;
        }
        const int expect = (f == 0) ? 1 : 4;
        if (ne[3] != expect) {
            // A LOUD FAILURE, not a resize. If the decoder ever stops producing
            // exactly 1 then 4 frames per chunk, the 1 + 4*(F-1) contract that
            // check_frames and the UI enumeration are built on has broken, and
            // silently returning a differently-sized clip is the failure mode
            // this whole item exists to remove.
            fprintf(stderr, "%s: chunk %lld produced %lld frames, expected %d -- the "
                            "1 + 4*(F-1) contract is broken\n",
                    __func__, (long long) f, (long long) ne[3], expect);
            ctx->decode3d_cache = nullptr;
            return nullptr;
        }
        all.insert(all.end(), chunk.begin(), chunk.end());
        produced += (int) ne[3];
    }

    ctx->decode3d_cache = nullptr;

    if (produced != total_frames) {
        fprintf(stderr, "%s: produced %d frames but the contract says %d\n",
                __func__, produced, total_frames);
        return nullptr;
    }

    struct ggml_tensor * result = ggml_new_tensor_4d(gctx, GGML_TYPE_F32,
                                                     out_w, out_h, 3, total_frames);
    if (!result) return nullptr;
    memcpy(result->data, all.data(), all.size() * sizeof(float));
    return result;
}
