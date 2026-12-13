// Llama U-Net Denoiser Implementation
//
// Implements the U-Net denoising model for Stable Diffusion style image generation.
// The U-Net predicts noise at each diffusion step, conditioned on timestep and text.
//
// Architecture reference:
// - Based on diffusers UNet2DConditionModel and stable-diffusion.cpp
// - SD 1.5:  860M params, 320 base channels, context_dim=768
// - SD 2.x:  Same architecture, context_dim=1024, use_linear_projection=true
// - SDXL:    2.6B params, context_dim=2048, additional size/crop conditioning
//
// References:
// - https://github.com/huggingface/diffusers
// - https://github.com/leejet/stable-diffusion.cpp

#include "llama-unet.h"
#include "llama-ip-adapter.h"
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

static constexpr float UNET_EPS = 1e-5f;
static constexpr int UNET_MAX_PERIOD = 10000;
static constexpr int UNET_LATENT_SCALE = 8;  // Spatial compression factor

//
// U-Net weight tensors
//

struct unet_resnet_block {
    // First conv block
    struct ggml_tensor * norm1;
    struct ggml_tensor * norm1_bias;
    struct ggml_tensor * conv1;
    struct ggml_tensor * conv1_bias;

    // Time embedding projection
    struct ggml_tensor * time_emb_proj;
    struct ggml_tensor * time_emb_proj_bias;

    // Second conv block
    struct ggml_tensor * norm2;
    struct ggml_tensor * norm2_bias;
    struct ggml_tensor * conv2;
    struct ggml_tensor * conv2_bias;

    // Optional skip connection projection (when in_channels != out_channels)
    struct ggml_tensor * conv_shortcut;
    struct ggml_tensor * conv_shortcut_bias;
};

struct unet_attention_block {
    // Group norm
    struct ggml_tensor * norm;
    struct ggml_tensor * norm_bias;

    // Self-attention
    struct ggml_tensor * to_q;
    struct ggml_tensor * to_k;
    struct ggml_tensor * to_v;
    struct ggml_tensor * to_out;
    struct ggml_tensor * to_q_bias;
    struct ggml_tensor * to_k_bias;
    struct ggml_tensor * to_v_bias;
    struct ggml_tensor * to_out_bias;
};

struct unet_cross_attention_block {
    // Layer norms
    struct ggml_tensor * norm1;       // Self-attention norm
    struct ggml_tensor * norm1_bias;
    struct ggml_tensor * norm2;       // Cross-attention norm
    struct ggml_tensor * norm2_bias;
    struct ggml_tensor * norm3;       // FFN norm
    struct ggml_tensor * norm3_bias;

    // Self-attention
    struct ggml_tensor * self_attn_to_q;
    struct ggml_tensor * self_attn_to_k;
    struct ggml_tensor * self_attn_to_v;
    struct ggml_tensor * self_attn_to_out;
    struct ggml_tensor * self_attn_to_q_bias;
    struct ggml_tensor * self_attn_to_k_bias;
    struct ggml_tensor * self_attn_to_v_bias;
    struct ggml_tensor * self_attn_to_out_bias;

    // Cross-attention
    struct ggml_tensor * cross_attn_to_q;
    struct ggml_tensor * cross_attn_to_k;
    struct ggml_tensor * cross_attn_to_v;
    struct ggml_tensor * cross_attn_to_out;
    struct ggml_tensor * cross_attn_to_q_bias;
    struct ggml_tensor * cross_attn_to_k_bias;
    struct ggml_tensor * cross_attn_to_v_bias;
    struct ggml_tensor * cross_attn_to_out_bias;

    // FFN (GEGLU)
    struct ggml_tensor * ffn_linear1;
    struct ggml_tensor * ffn_linear2;
    struct ggml_tensor * ffn_linear1_bias;
    struct ggml_tensor * ffn_linear2_bias;
};

struct unet_transformer_block {
    struct ggml_tensor * norm;  // Group norm before transformer
    struct ggml_tensor * norm_bias;
    struct ggml_tensor * proj_in;
    struct ggml_tensor * proj_in_bias;

    std::vector<unet_cross_attention_block> attn_blocks;

    struct ggml_tensor * proj_out;
    struct ggml_tensor * proj_out_bias;
};

// ModelScope temporal conv layer (pseudo-3D: Conv3d with kernel (3,1,1))
// 4 sequential conv stages with residual: identity + conv4(conv3(conv2(conv1(x))))
// conv4 is zero-initialized so the block starts as identity before training.
struct unet_temporal_conv_layer {
    struct {
        struct ggml_tensor * norm;       // GroupNorm weight [C]
        struct ggml_tensor * norm_bias;  // GroupNorm bias [C]
        struct ggml_tensor * conv;       // Conv1d weight [3, C, C] (temporal kernel after squeezing 1x1 spatial)
        struct ggml_tensor * conv_bias;  // Conv1d bias [C]
    } stages[4];
};

// ModelScope temporal attention (TransformerTemporalModel)
// Double self-attention across frames at each spatial position.
// No cross-attention to text - attn2 is a second self-attention.
struct unet_temporal_attention {
    struct ggml_tensor * norm;       // GroupNorm [C]
    struct ggml_tensor * norm_bias;
    struct ggml_tensor * proj_in;    // Linear [inner_dim, C]
    struct ggml_tensor * proj_in_bias;

    // Double self-attention block (attn1=self, attn2=self, ff=GEGLU)
    // Reuses unet_cross_attention_block struct; attn2 is called with x as context
    unet_cross_attention_block attn_block;

    struct ggml_tensor * proj_out;   // Linear [C, inner_dim]
    struct ggml_tensor * proj_out_bias;
};

struct unet_down_block {
    std::vector<unet_resnet_block> resnets;
    std::vector<unet_transformer_block> transformers;  // May be empty if no attention

    // ModelScope temporal layers (1:1 with resnets)
    std::vector<unet_temporal_conv_layer> temp_convs;
    std::vector<unet_temporal_attention> temp_attentions;  // 1:1 with transformers (empty if no attention)

    // Downsample (stride-2 conv)
    struct ggml_tensor * downsample_conv;
    struct ggml_tensor * downsample_conv_bias;
    bool has_downsample;
};

struct unet_mid_block {
    unet_resnet_block resnet1;
    unet_transformer_block transformer;
    unet_resnet_block resnet2;

    // ModelScope temporal layers
    // Mid block has: resnet1 + temp_conv[0] -> attn + temp_attn[0] -> resnet2 + temp_conv[1]
    std::vector<unet_temporal_conv_layer> temp_convs;      // [0]=after resnet1, [1]=after resnet2
    std::vector<unet_temporal_attention> temp_attentions;   // [0]=after spatial attn
};

struct unet_up_block {
    std::vector<unet_resnet_block> resnets;
    std::vector<unet_transformer_block> transformers;  // May be empty if no attention

    // ModelScope temporal layers (1:1 with resnets)
    std::vector<unet_temporal_conv_layer> temp_convs;
    std::vector<unet_temporal_attention> temp_attentions;

    // Upsample (interpolate + conv)
    struct ggml_tensor * upsample_conv;
    struct ggml_tensor * upsample_conv_bias;
    bool has_upsample;
};

struct unet_time_embedding {
    struct ggml_tensor * linear1;
    struct ggml_tensor * linear1_bias;
    struct ggml_tensor * linear2;
    struct ggml_tensor * linear2_bias;
};

struct unet_label_embedding {
    struct ggml_tensor * linear1;
    struct ggml_tensor * linear1_bias;
    struct ggml_tensor * linear2;
    struct ggml_tensor * linear2_bias;
};

struct unet_encoder_hid_proj {
    struct ggml_tensor * weight;  // [context_dim, encoder_hid_dim]
    struct ggml_tensor * bias;    // [context_dim]
};

//
// Kandinsky 3 weight structures
//

// Kandinsky3 ResNet block: GroupNorm→SiLU→Conv3x3→AdaGN(scale,shift)→SiLU→Conv3x3 + residual
struct k3_resnet_block {
    struct ggml_tensor * norm1;       // GroupNorm weight [C]
    struct ggml_tensor * norm1_bias;
    struct ggml_tensor * conv1;       // Conv2d(C, C, 3, padding=1)
    struct ggml_tensor * conv1_bias;

    struct ggml_tensor * norm2;       // GroupNorm weight [C] (receives scale/shift from time)
    struct ggml_tensor * norm2_bias;
    struct ggml_tensor * conv2;       // Conv2d(C, C, 3, padding=1)
    struct ggml_tensor * conv2_bias;

    struct ggml_tensor * time_emb_proj;      // Linear(time_dim, C*2) - predicts scale+shift
    struct ggml_tensor * time_emb_proj_bias;

    // Optional skip projection (when in_channels != out_channels)
    struct ggml_tensor * conv_shortcut;
    struct ggml_tensor * conv_shortcut_bias;
};

// Kandinsky3 attention block: GroupNorm→cross-attention(Q=spatial, KV=text)→residual
struct k3_attention_block {
    struct ggml_tensor * in_norm;        // GroupNorm [C]
    struct ggml_tensor * in_norm_bias;

    struct ggml_tensor * to_q;           // Linear(C, C)
    struct ggml_tensor * to_q_bias;
    struct ggml_tensor * to_k;           // Linear(cross_attn_dim, C)
    struct ggml_tensor * to_k_bias;
    struct ggml_tensor * to_v;           // Linear(cross_attn_dim, C)
    struct ggml_tensor * to_v_bias;
    struct ggml_tensor * to_out;         // Linear(C, C)
    struct ggml_tensor * to_out_bias;
};

// Kandinsky3 block: repeated (resnet_in → attention → resnet_out)
struct k3_block {
    std::vector<k3_resnet_block> resnets_in;
    std::vector<k3_attention_block> attentions;
    std::vector<k3_resnet_block> resnets_out;
};

struct k3_down_block {
    k3_block block;
    // Stride-2 downsample conv
    struct ggml_tensor * downsample_conv;       // Conv2d(in_c, out_c, 3, stride=2, padding=1)
    struct ggml_tensor * downsample_conv_bias;
    bool has_downsample;
};

struct k3_up_block {
    k3_block block;
    // ConvTranspose2d upsample (placed BEFORE the block)
    struct ggml_tensor * upsample_conv;         // ConvTranspose2d(in_c, out_c, 3, stride=2, padding=1, output_padding=1)
    struct ggml_tensor * upsample_conv_bias;
    bool has_upsample;
};

// Kandinsky3 full model
struct k3_model {
    // Time embedding
    struct ggml_tensor * time_emb_linear1;
    struct ggml_tensor * time_emb_linear1_bias;
    struct ggml_tensor * time_emb_linear2;
    struct ggml_tensor * time_emb_linear2_bias;

    // Context conditioning (pools context → adds to time embedding)
    struct ggml_tensor * add_time_cond_linear1;
    struct ggml_tensor * add_time_cond_linear1_bias;
    struct ggml_tensor * add_time_cond_linear2;
    struct ggml_tensor * add_time_cond_linear2_bias;

    // Encoder hidden projection (context_dim → cross_attention_dim)
    struct ggml_tensor * encoder_hid_proj;
    struct ggml_tensor * encoder_hid_proj_bias;

    // Input/output conv
    struct ggml_tensor * conv_in;
    struct ggml_tensor * conv_in_bias;
    struct ggml_tensor * conv_out;
    struct ggml_tensor * conv_out_bias;
    struct ggml_tensor * norm_out;
    struct ggml_tensor * norm_out_bias;

    // Blocks
    std::vector<k3_down_block> down_blocks;
    k3_block mid_block;
    std::vector<k3_up_block> up_blocks;
};

//
// DeepFloyd IF weight structures
//

// IF uses SimpleCrossAttn blocks: GroupNorm→reshape→cross-attention→reshape+residual
// Similar to Kandinsky3 attention but with GELU activation
struct if_simple_cross_attn {
    struct ggml_tensor * norm;           // GroupNorm [C]
    struct ggml_tensor * norm_bias;

    struct ggml_tensor * to_q;           // Linear(C, C)
    struct ggml_tensor * to_q_bias;
    struct ggml_tensor * to_kv;          // Linear(context_dim, C*2) - combined K and V
    struct ggml_tensor * to_kv_bias;
    struct ggml_tensor * to_out;         // Linear(C, C)
    struct ggml_tensor * to_out_bias;
};

// IF ResNet block: same structure as SD but with GELU activation
struct if_resnet_block {
    struct ggml_tensor * norm1;
    struct ggml_tensor * norm1_bias;
    struct ggml_tensor * conv1;
    struct ggml_tensor * conv1_bias;

    struct ggml_tensor * time_emb_proj;
    struct ggml_tensor * time_emb_proj_bias;

    struct ggml_tensor * norm2;
    struct ggml_tensor * norm2_bias;
    struct ggml_tensor * conv2;
    struct ggml_tensor * conv2_bias;

    struct ggml_tensor * conv_shortcut;
    struct ggml_tensor * conv_shortcut_bias;
};

struct if_down_block {
    std::vector<if_resnet_block> resnets;
    std::vector<if_simple_cross_attn> attentions;

    struct ggml_tensor * downsample_conv;
    struct ggml_tensor * downsample_conv_bias;
    bool has_downsample;
};

struct if_up_block {
    std::vector<if_resnet_block> resnets;
    std::vector<if_simple_cross_attn> attentions;

    struct ggml_tensor * upsample_conv;
    struct ggml_tensor * upsample_conv_bias;
    bool has_upsample;
};

// DeepFloyd IF full model
struct if_model {
    // Time embedding
    struct ggml_tensor * time_emb_linear1;
    struct ggml_tensor * time_emb_linear1_bias;
    struct ggml_tensor * time_emb_linear2;
    struct ggml_tensor * time_emb_linear2_bias;

    // Input/output conv
    struct ggml_tensor * conv_in;
    struct ggml_tensor * conv_in_bias;
    struct ggml_tensor * conv_out;
    struct ggml_tensor * conv_out_bias;
    struct ggml_tensor * norm_out;
    struct ggml_tensor * norm_out_bias;

    // Blocks
    std::vector<if_down_block> down_blocks;
    struct {
        std::vector<if_resnet_block> resnets;
        std::vector<if_simple_cross_attn> attentions;
    } mid_block;
    std::vector<if_up_block> up_blocks;
};

//
// Stable Cascade weight structures
//

// Cascade ResBlock: depthwise_conv → LayerNorm2d → channelwise MLP (linear→GELU→GRN→linear) + residual
struct cascade_res_block {
    // Depthwise conv (groups=channels)
    struct ggml_tensor * depthwise_conv;       // Conv2d(C, C, kernel=3, groups=C, padding=1)
    struct ggml_tensor * depthwise_conv_bias;

    // LayerNorm2d (per-channel norm)
    struct ggml_tensor * channelwise_norm;     // [C]
    struct ggml_tensor * channelwise_norm_bias;

    // Channelwise MLP
    struct ggml_tensor * channelwise_linear1;  // Linear(C, C*4)
    struct ggml_tensor * channelwise_linear1_bias;
    struct ggml_tensor * channelwise_linear2;  // Linear(C*4, C)
    struct ggml_tensor * channelwise_linear2_bias;

    // GRN (Global Response Normalization)
    struct ggml_tensor * grn_gamma;            // [1, 1, 1, C*4]
    struct ggml_tensor * grn_beta;             // [1, 1, 1, C*4]
};

// Cascade TimestepBlock: predicts per-channel scale+bias from timestep embedding
struct cascade_timestep_block {
    struct ggml_tensor * mapper_linear;        // Linear(c_timestep, C*2)
    struct ggml_tensor * mapper_linear_bias;
};

// Cascade AttnBlock: self-attention + optional cross-attention to conditioning
struct cascade_attn_block {
    // Attention norm
    struct ggml_tensor * norm;                 // LayerNorm [C]
    struct ggml_tensor * norm_bias;

    // Self-attention
    struct ggml_tensor * to_q;                 // Linear(C, C)
    struct ggml_tensor * to_q_bias;
    struct ggml_tensor * to_k;                 // Linear(C, C)
    struct ggml_tensor * to_k_bias;
    struct ggml_tensor * to_v;                 // Linear(C, C)
    struct ggml_tensor * to_v_bias;
    struct ggml_tensor * to_out;               // Linear(C, C)
    struct ggml_tensor * to_out_bias;

    // KV mapper for conditioning (SiLU → Linear)
    struct ggml_tensor * kv_mapper_linear;     // Linear(c_cond, C*2)  maps condition to K,V
    struct ggml_tensor * kv_mapper_linear_bias;
};

// Cascade FeedForwardBlock: LayerNorm2d → Linear → GELU → GRN → Linear + residual
struct cascade_ff_block {
    struct ggml_tensor * norm;                 // LayerNorm2d [C]
    struct ggml_tensor * norm_bias;
    struct ggml_tensor * linear1;              // Linear(C, C*4)
    struct ggml_tensor * linear1_bias;
    struct ggml_tensor * linear2;              // Linear(C*4, C)
    struct ggml_tensor * linear2_bias;
    struct ggml_tensor * grn_gamma;            // [1, 1, 1, C*4]
    struct ggml_tensor * grn_beta;             // [1, 1, 1, C*4]
};

// A cascade level contains repeated blocks of type C (Res), T (Timestep), A (Attn), F (FF)
struct cascade_level {
    std::vector<cascade_res_block> res_blocks;
    std::vector<cascade_timestep_block> timestep_blocks;
    std::vector<cascade_attn_block> attn_blocks;
    std::vector<cascade_ff_block> ff_blocks;
};

// Cascade Stage C full model
struct cascade_c_model {
    // CLIP text+image mapper
    struct ggml_tensor * clip_txt_mapper;
    struct ggml_tensor * clip_txt_mapper_bias;
    struct ggml_tensor * clip_img_mapper;
    struct ggml_tensor * clip_img_mapper_bias;

    // Embedding (PixelUnshuffle → Conv1x1 → LayerNorm2d)
    struct ggml_tensor * embedding_conv;       // Conv2d(c_in*16, c_hidden, 1)
    struct ggml_tensor * embedding_conv_bias;
    struct ggml_tensor * embedding_norm;       // LayerNorm2d
    struct ggml_tensor * embedding_norm_bias;

    // Timestep embedding (sinusoidal → [MLP for each condition])
    // r_embed: mapping for sinusoidal timestep
    struct ggml_tensor * r_embed_linear1;
    struct ggml_tensor * r_embed_linear1_bias;
    struct ggml_tensor * r_embed_linear2;
    struct ggml_tensor * r_embed_linear2_bias;

    // Down levels (each contains blocks in sequence)
    std::vector<cascade_level> down_levels;
    // Down scalers: Conv2d(c, c_next, kernel=2, stride=2)
    std::vector<struct ggml_tensor *> down_scaler_conv;
    std::vector<struct ggml_tensor *> down_scaler_conv_bias;

    // Up levels
    std::vector<cascade_level> up_levels;
    // Up scalers: ConvTranspose2d(c, c_prev, kernel=2, stride=2)
    std::vector<struct ggml_tensor *> up_scaler_conv;
    std::vector<struct ggml_tensor *> up_scaler_conv_bias;

    // Repeat mappers (channel change between levels)
    std::vector<struct ggml_tensor *> down_repeat_mappers;
    std::vector<struct ggml_tensor *> up_repeat_mappers;

    // Output: LayerNorm2d → Conv1x1 → PixelShuffle
    struct ggml_tensor * clf_norm;
    struct ggml_tensor * clf_norm_bias;
    struct ggml_tensor * clf_conv;             // Conv2d(c_hidden, c_out*4, 1)
    struct ggml_tensor * clf_conv_bias;
};

//
// Internal context structure
//

struct llama_unet_ctx {
    llama_unet_params params;

    // GGML context for weights
    struct ggml_context * ctx_weights;

    // Backend for computation
    ggml_backend_t backend;
    ggml_backend_buffer_t buffer;

    // Weight tensors
    struct ggml_tensor * conv_in;
    struct ggml_tensor * conv_in_bias;

    unet_time_embedding time_embed;
    unet_label_embedding label_embed;  // For SDXL additional conditioning
    unet_encoder_hid_proj encoder_hid_proj;  // For Kolors (projects ChatGLM3 4096 -> 2048)

    // ModelScope: temporal input transformer (applied after conv_in)
    unet_temporal_attention transformer_in;

    // Number of video frames (1 for image models, >1 for ModelScope)
    int num_frames;

    std::vector<unet_down_block> down_blocks;
    unet_mid_block mid_block;
    std::vector<unet_up_block> up_blocks;

    struct ggml_tensor * norm_out;
    struct ggml_tensor * norm_out_bias;
    struct ggml_tensor * conv_out;
    struct ggml_tensor * conv_out_bias;

    // Phase 3 model-specific state
    k3_model k3;              // Kandinsky 3
    if_model deepfloyd;       // DeepFloyd IF
    cascade_c_model cascade;  // Stable Cascade Stage C

    // Tensor map for loading
    std::map<std::string, struct ggml_tensor *> tensors;

    // Computed parameter count
    uint64_t n_params;

    // Memory optimization options
    llama_unet_memory_options memory_options;

    // Step cache state
    struct {
        bool active;
        int interval;
        float start_ratio;
        float end_ratio;
        int total_steps;

        std::vector<float> cached_output;
        int64_t output_ne[4];
        bool has_cached_output;
    } step_cache;

    // IP-Adapter state (set temporarily by forward_ip_adapter, read by build_graph)
    struct {
        struct ggml_tensor ** ip_keys;    // [n_layers] input tensors in graph context
        struct ggml_tensor ** ip_values;  // [n_layers] input tensors in graph context
        int n_layers;
        float scale;
    } ip_adapter;
};

//
// Default parameters
//

struct llama_unet_params llama_unet_default_params(enum llama_unet_type type) {
    struct llama_unet_params params = {};

    params.type = type;
    params.in_channels = 4;
    params.out_channels = 4;
    params.model_channels = 320;
    params.num_res_blocks = 2;
    params.n_down_blocks = 4;
    params.norm_num_groups = 32;
    params.norm_eps = UNET_EPS;

    // Default channel multipliers [1, 2, 4, 4]
    params.channel_mult[0] = 1;
    params.channel_mult[1] = 2;
    params.channel_mult[2] = 4;
    params.channel_mult[3] = 4;

    // Default attention at first 3 resolutions (not 8px in SD1.5)
    params.attention_resolutions[0] = 1;  // 64px
    params.attention_resolutions[1] = 1;  // 32px
    params.attention_resolutions[2] = 1;  // 16px
    params.attention_resolutions[3] = 0;  // 8px - no attention

    switch (type) {
        case LLAMA_UNET_SD15:
            params.context_dim = 768;
            params.num_heads = 8;
            params.head_dim = 0;  // Use num_heads
            params.time_embed_dim = 1280;
            params.use_linear_projection = false;
            params.use_additional_cond = false;
            params.adm_in_channels = 0;

            // Transformer depth: 1 at each level except the last (8px resolution has no attention)
            params.transformer_depth[0] = 1;  // 64px resolution
            params.transformer_depth[1] = 1;  // 32px resolution
            params.transformer_depth[2] = 1;  // 16px resolution
            params.transformer_depth[3] = 0;  // 8px resolution - no attention in SD1.5
            break;

        case LLAMA_UNET_SD20:
            params.context_dim = 1024;
            params.num_heads = 0;
            params.head_dim = 64;  // Use head_dim for SD2.x
            params.time_embed_dim = 1280;
            params.use_linear_projection = true;
            params.use_additional_cond = false;
            params.adm_in_channels = 0;

            params.transformer_depth[0] = 1;
            params.transformer_depth[1] = 1;
            params.transformer_depth[2] = 1;
            params.transformer_depth[3] = 1;
            break;

        case LLAMA_UNET_SDXL:
            // SDXL has three resolution levels; the middle block is separate.
            params.n_down_blocks = 3;
            params.context_dim = 2048;
            params.num_heads = 0;
            params.head_dim = 64;
            params.time_embed_dim = 1280;
            params.use_linear_projection = true;
            params.use_additional_cond = true;
            params.adm_in_channels = 2816;  // pooled_text_embed (1280) + size/crop (256*6)

            // SDXL has variable transformer depth
            // [0, 2, 10] for down blocks, [10, 2, 0] for up blocks approx
            params.transformer_depth[0] = 0;   // No attention at highest resolution
            params.transformer_depth[1] = 2;
            params.transformer_depth[2] = 10;
            params.transformer_depth[3] = 0;   // Unused (mid uses the last resolution depth)
            break;

        case LLAMA_UNET_SDXL_TURBO:
            // SDXL Turbo: same architecture as SDXL, distilled for 1-step generation
            params = llama_unet_default_params(LLAMA_UNET_SDXL);
            params.type = LLAMA_UNET_SDXL_TURBO;
            break;

        case LLAMA_UNET_SDXL_LIGHTNING:
            // SDXL Lightning: same architecture as SDXL, distilled for 4-step generation
            params = llama_unet_default_params(LLAMA_UNET_SDXL);
            params.type = LLAMA_UNET_SDXL_LIGHTNING;
            break;

        case LLAMA_UNET_KOLORS:
            // Kolors: same as SDXL except adm_in_channels (pooled_text 4096 + time_ids 1536)
            params = llama_unet_default_params(LLAMA_UNET_SDXL);
            params.type = LLAMA_UNET_KOLORS;
            params.adm_in_channels = 5632;    // pooled_text[4096] + time_ids[1536]
            params.encoder_hid_dim = 4096;    // ChatGLM3 hidden size
            break;

        case LLAMA_UNET_MODELSCOPE:
            // ModelScope T2V: SD1.5-like 3D UNet with temporal conv/attention
            params = llama_unet_default_params(LLAMA_UNET_SD15);
            params.type = LLAMA_UNET_MODELSCOPE;
            break;

        case LLAMA_UNET_CASCADE_C:
            // Stable Cascade Stage C: latent generator with GRN
            params.model_channels = 2048;
            params.context_dim = 1280;
            params.num_heads = 32;
            params.head_dim = 64;
            params.time_embed_dim = 2048 * 4; // 4x model_channels
            params.use_linear_projection = true;
            params.use_additional_cond = false;
            params.adm_in_channels = 0;
            params.num_res_blocks = 2;

            params.transformer_depth[0] = 1;
            params.transformer_depth[1] = 1;
            params.transformer_depth[2] = 1;
            params.transformer_depth[3] = 1;
            break;

        case LLAMA_UNET_CASCADE_B:
            // Stable Cascade Stage B: latent decoder with GRN
            params.model_channels = 320;
            params.context_dim = 1280;
            params.num_heads = 0;
            params.head_dim = 64;
            params.time_embed_dim = 1280;
            params.use_linear_projection = true;
            params.use_additional_cond = false;
            params.adm_in_channels = 0;

            params.transformer_depth[0] = 1;
            params.transformer_depth[1] = 1;
            params.transformer_depth[2] = 1;
            params.transformer_depth[3] = 1;
            break;

        case LLAMA_UNET_IF_STAGE1:
            // DeepFloyd IF Stage I: 64x64 pixel-space UNet, 3 input channels
            params.in_channels = 3;
            params.out_channels = 6;  // mean + variance (learn_sigma)
            params.model_channels = 512;
            params.context_dim = 4096;    // T5-XXL embeddings
            params.num_heads = 0;
            params.head_dim = 64;
            params.time_embed_dim = 512 * 4;
            params.use_linear_projection = true;
            params.use_additional_cond = false;
            params.adm_in_channels = 0;

            params.transformer_depth[0] = 1;
            params.transformer_depth[1] = 1;
            params.transformer_depth[2] = 1;
            params.transformer_depth[3] = 1;
            break;

        case LLAMA_UNET_IF_STAGE2:
            // DeepFloyd IF Stage II: 64->256 super-resolution, 6 input channels (image + low-res)
            params.in_channels = 6;
            params.out_channels = 6;
            params.model_channels = 512;
            params.context_dim = 4096;
            params.num_heads = 0;
            params.head_dim = 64;
            params.time_embed_dim = 512 * 4;
            params.use_linear_projection = true;
            params.use_additional_cond = false;
            params.adm_in_channels = 0;

            params.transformer_depth[0] = 1;
            params.transformer_depth[1] = 1;
            params.transformer_depth[2] = 1;
            params.transformer_depth[3] = 1;
            break;

        case LLAMA_UNET_IF_STAGE3:
            // DeepFloyd IF Stage III: 256->1024 super-resolution, 6 input channels
            params.in_channels = 6;
            params.out_channels = 6;
            params.model_channels = 256;
            params.context_dim = 4096;
            params.num_heads = 0;
            params.head_dim = 64;
            params.time_embed_dim = 256 * 4;
            params.use_linear_projection = true;
            params.use_additional_cond = false;
            params.adm_in_channels = 0;

            params.transformer_depth[0] = 1;
            params.transformer_depth[1] = 1;
            params.transformer_depth[2] = 1;
            params.transformer_depth[3] = 1;
            break;

        case LLAMA_UNET_KANDINSKY3:
            // Kandinsky 3: ResNet-50 blocks + attention pooling, MoVQ VAE
            params.in_channels = 4;
            params.out_channels = 4;
            params.model_channels = 384;
            params.num_res_blocks = 3;  // Kandinsky3 uses layers_per_block=3
            params.context_dim = 4096;    // T5-XXL or Flan-UL2
            params.num_heads = 0;
            params.head_dim = 64;
            params.time_embed_dim = 384 * 4;
            params.use_linear_projection = true;
            params.use_additional_cond = false;
            params.adm_in_channels = 0;

            params.transformer_depth[0] = 1;
            params.transformer_depth[1] = 1;
            params.transformer_depth[2] = 1;
            params.transformer_depth[3] = 1;
            break;

        default:
            params.context_dim = 768;
            params.num_heads = 8;
            params.head_dim = 0;
            params.time_embed_dim = 1280;
            params.use_linear_projection = false;
            params.use_additional_cond = false;
            params.adm_in_channels = 0;

            params.transformer_depth[0] = 1;
            params.transformer_depth[1] = 1;
            params.transformer_depth[2] = 1;
            params.transformer_depth[3] = 1;
            break;
    }

    return params;
}

//
// Utility functions
//

const char * llama_unet_type_name(enum llama_unet_type type) {
    switch (type) {
        case LLAMA_UNET_SD15:    return "SD 1.5";
        case LLAMA_UNET_SD20:    return "SD 2.0/2.1";
        case LLAMA_UNET_SDXL:    return "SDXL";
        case LLAMA_UNET_KOLORS:         return "Kolors";
        case LLAMA_UNET_UNKNOWN:        return "Unknown";
        case LLAMA_UNET_SDXL_TURBO:     return "SDXL Turbo";
        case LLAMA_UNET_SDXL_LIGHTNING: return "SDXL Lightning";
        case LLAMA_UNET_MODELSCOPE:     return "ModelScope T2V";
        case LLAMA_UNET_CASCADE_C:      return "Stable Cascade Stage C";
        case LLAMA_UNET_CASCADE_B:      return "Stable Cascade Stage B";
        case LLAMA_UNET_IF_STAGE1:      return "DeepFloyd IF Stage I";
        case LLAMA_UNET_IF_STAGE2:      return "DeepFloyd IF Stage II";
        case LLAMA_UNET_IF_STAGE3:      return "DeepFloyd IF Stage III";
        case LLAMA_UNET_KANDINSKY3:     return "Kandinsky 3";
        default:                              return "Invalid";
    }
}

uint64_t llama_unet_n_params(const struct llama_unet_ctx * ctx) {
    if (!ctx) return 0;
    return ctx->n_params;
}

int llama_unet_get_context_dim(const struct llama_unet_ctx * ctx) {
    if (!ctx) return 768;
    return ctx->params.context_dim;
}

int llama_unet_get_model_channels(const struct llama_unet_ctx * ctx) {
    if (!ctx) return 320;
    return ctx->params.model_channels;
}

int llama_unet_get_time_embed_dim(const struct llama_unet_ctx * ctx) {
    if (!ctx) return 1280;
    return ctx->params.time_embed_dim;
}

// Phase 4, review finding 18. Device admission has to ask THIS U-Net's backend
// how much memory it has, and the video paths that hold a U-Net (AnimateDiff,
// and the plain video U-Net) live in another translation unit. Returning the
// handle rather than reimplementing the policy there keeps one headroom rule
// for every architecture -- see llama_graph_backend_fits.
ggml_backend_t llama_unet_get_backend(const struct llama_unet_ctx * ctx) {
    if (!ctx) return nullptr;
    return ctx->backend;
}

struct llama_unet_params llama_unet_get_params(const struct llama_unet_ctx * ctx) {
    if (!ctx) {
        return llama_unet_default_params(LLAMA_UNET_SD15);
    }
    return ctx->params;
}

bool llama_unet_uses_additional_cond(const struct llama_unet_ctx * ctx) {
    if (!ctx) return false;
    return ctx->params.use_additional_cond;
}

int llama_unet_get_latent_size(const struct llama_unet_ctx * ctx, int image_size) {
    (void)ctx;
    return image_size / UNET_LATENT_SCALE;
}

//
// Memory optimization options
//

struct llama_unet_memory_options llama_unet_default_memory_options(void) {
    struct llama_unet_memory_options options = {};
    options.attention_slice_size = 0;  // Disabled by default
    options.cpu_offload = false;
    return options;
}

void llama_unet_set_memory_options(
    struct llama_unet_ctx * ctx,
    struct llama_unet_memory_options options
) {
    if (!ctx) return;
    ctx->memory_options = options;
}

struct llama_unet_memory_options llama_unet_get_memory_options(
    const struct llama_unet_ctx * ctx
) {
    if (!ctx) {
        return llama_unet_default_memory_options();
    }
    return ctx->memory_options;
}

//
// Graph building helpers
//

// Cast tensor to F32 if needed (for mixed precision support)
// CPU backend doesn't support F16+F32 binary ops, so we cast F16 weights to F32
static struct ggml_tensor * unet_cast_f32(struct ggml_context * ctx, struct ggml_tensor * x) {
    if (!x) return nullptr;
    if (x->type == GGML_TYPE_F32) return x;
    return ggml_cast(ctx, x, GGML_TYPE_F32);
}

// Apply group norm + silu activation
static struct ggml_tensor * unet_group_norm_silu(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * weight,
    struct ggml_tensor * bias,
    int n_groups,
    float eps
) {
    // Group norm
    x = ggml_group_norm(ctx, x, n_groups, eps);

    // Apply scale (weight) - cast to F32 for CPU backend compatibility
    // Weight shape: [C] needs to be broadcast to [W, H, C, N]
    if (weight) {
        struct ggml_tensor * w_f32 = unet_cast_f32(ctx, weight);
        struct ggml_tensor * w = ggml_reshape_4d(ctx, w_f32, 1, 1, weight->ne[0], 1);
        x = ggml_mul(ctx, x, w);
    }

    // Apply bias (beta)
    if (bias) {
        struct ggml_tensor * b_f32 = unet_cast_f32(ctx, bias);
        struct ggml_tensor * b = ggml_reshape_4d(ctx, b_f32, 1, 1, bias->ne[0], 1);
        x = ggml_add(ctx, x, b);
    }

    // SiLU activation
    x = ggml_silu(ctx, x);

    return x;
}

// Apply group norm only (no activation)
static struct ggml_tensor * unet_group_norm(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * weight,
    struct ggml_tensor * bias,
    int n_groups,
    float eps
) {
    x = ggml_group_norm(ctx, x, n_groups, eps);

    if (weight) {
        struct ggml_tensor * w_f32 = unet_cast_f32(ctx, weight);
        struct ggml_tensor * w = ggml_reshape_4d(ctx, w_f32, 1, 1, weight->ne[0], 1);
        x = ggml_mul(ctx, x, w);
    }

    if (bias) {
        struct ggml_tensor * b_f32 = unet_cast_f32(ctx, bias);
        struct ggml_tensor * b = ggml_reshape_4d(ctx, b_f32, 1, 1, bias->ne[0], 1);
        x = ggml_add(ctx, x, b);
    }

    return x;
}

// Convolution with optional bias
static struct ggml_tensor * unet_conv2d(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * weight,
    struct ggml_tensor * bias,
    int stride,
    int padding
) {
    if (!weight) {
        fprintf(stderr, "U-Net convolution missing weight (input %s)\n", x ? x->name : "null");
        return nullptr;
    }
    // GGML conv_2d expects weight shape: [KW, KH, IC, OC]
    // Input shape: [W, H, C, N]
    // Cast weight to F32 for CPU backend compatibility
    x = ggml_conv_2d(ctx, unet_cast_f32(ctx, weight), x, stride, stride, padding, padding, 1, 1);

    // Add bias if present
    if (bias) {
        struct ggml_tensor * b_f32 = unet_cast_f32(ctx, bias);
        struct ggml_tensor * b = ggml_reshape_4d(ctx, b_f32, 1, 1, bias->ne[0], 1);
        x = ggml_add(ctx, x, b);
    }

    return x;
}

// Linear layer (using mul_mat)
static struct ggml_tensor * unet_linear(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * weight,
    struct ggml_tensor * bias
) {
    // Cast weight to F32 for CPU backend compatibility
    if (weight->ne[0] != x->ne[0]) {
        fprintf(stderr, "U-Net linear shape mismatch: %s [%lld,%lld,%lld,%lld] x %s [%lld,%lld,%lld,%lld]\n",
            weight->name, (long long)weight->ne[0], (long long)weight->ne[1],
            (long long)weight->ne[2], (long long)weight->ne[3], x->name,
            (long long)x->ne[0], (long long)x->ne[1], (long long)x->ne[2], (long long)x->ne[3]);
    }
    x = ggml_mul_mat(ctx, unet_cast_f32(ctx, weight), x);

    if (bias) {
        x = ggml_add(ctx, x, unet_cast_f32(ctx, bias));
    }

    return x;
}

// Build sinusoidal timestep embedding
struct ggml_tensor * llama_unet_sinusoidal_embedding(
    struct ggml_context * gctx,
    struct ggml_tensor * timesteps,
    int dim,
    int max_period
) {
    // Use GGML's built-in timestep embedding
    return ggml_timestep_embedding(gctx, timesteps, dim, max_period);
}

// Apply time embedding MLP
struct ggml_tensor * llama_unet_time_embedding(
    struct llama_unet_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * embedding
) {
    if (!ctx || !gctx || !embedding) return nullptr;

    // MLP: linear -> silu -> linear
    struct ggml_tensor * x = unet_linear(gctx, embedding,
        ctx->time_embed.linear1, ctx->time_embed.linear1_bias);
    x = ggml_silu(gctx, x);
    x = unet_linear(gctx, x,
        ctx->time_embed.linear2, ctx->time_embed.linear2_bias);

    return x;
}

// Build ResNet block
static struct ggml_tensor * unet_build_resnet_block(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * time_embed,
    const unet_resnet_block * block,
    int in_channels,
    int out_channels,
    int n_groups,
    float eps
) {
    struct ggml_tensor * residual = x;

    // Get dimensions
    int64_t batch = x->ne[3];

    // First block: norm1 -> silu -> conv1
    x = unet_group_norm_silu(ctx, x, block->norm1, block->norm1_bias, n_groups, eps);
    x = unet_conv2d(ctx, x, block->conv1, block->conv1_bias, 1, 1);

    // Add time embedding
    if (time_embed && block->time_emb_proj) {
        // Time embedding: [time_embed_dim, B] -> [out_channels, B]
        struct ggml_tensor * t = ggml_silu(ctx, time_embed);
        t = unet_linear(ctx, t, block->time_emb_proj, block->time_emb_proj_bias);

        // Reshape for broadcasting: [out_channels, B] -> [1, 1, out_channels, B]
        t = ggml_reshape_4d(ctx, t, 1, 1, out_channels, batch);

        x = ggml_add(ctx, x, t);
    }

    // Second block: norm2 -> silu -> conv2
    x = unet_group_norm_silu(ctx, x, block->norm2, block->norm2_bias, n_groups, eps);
    x = unet_conv2d(ctx, x, block->conv2, block->conv2_bias, 1, 1);

    // Shortcut connection
    if (in_channels != out_channels && block->conv_shortcut) {
        residual = unet_conv2d(ctx, residual, block->conv_shortcut, block->conv_shortcut_bias, 1, 0);
    }

    // Residual add
    x = ggml_add(ctx, x, residual);

    return x;
}

// Build self-attention
// Input x is [C, seq_len, batch] after permute in transformer block
static struct ggml_tensor * unet_build_self_attention(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    const unet_cross_attention_block * block,
    int num_heads,
    int head_dim,
    float scale
) {
    // Input shape after permute: [C, seq_len, N] where seq_len = W*H
    int64_t channels = x->ne[0];  // Hidden dimension C
    int64_t seq_len = x->ne[1];   // Sequence length W*H
    int64_t batch = x->ne[2];

    // Q, K, V projections
    struct ggml_tensor * q = unet_linear(ctx, x, block->self_attn_to_q, block->self_attn_to_q_bias);
    struct ggml_tensor * k = unet_linear(ctx, x, block->self_attn_to_k, block->self_attn_to_k_bias);
    struct ggml_tensor * v = unet_linear(ctx, x, block->self_attn_to_v, block->self_attn_to_v_bias);

    // Reshape for multi-head attention
    // [seq_len, channels, batch] -> [seq_len, num_heads, head_dim, batch]
    q = ggml_reshape_4d(ctx, q, head_dim, num_heads, seq_len, batch);
    k = ggml_reshape_4d(ctx, k, head_dim, num_heads, seq_len, batch);
    v = ggml_reshape_4d(ctx, v, head_dim, num_heads, seq_len, batch);

    // Permute to [head_dim, seq_len, num_heads, batch]
    q = ggml_permute(ctx, q, 0, 2, 1, 3);
    k = ggml_permute(ctx, k, 0, 2, 1, 3);
    v = ggml_permute(ctx, v, 0, 2, 1, 3);

    // Make contiguous for scale and matmul
    q = ggml_cont(ctx, q);
    k = ggml_cont(ctx, k);
    v = ggml_cont(ctx, v);

    // Scale query
    q = ggml_scale(ctx, q, scale);

    // Attention: softmax(Q @ K^T) @ V
    struct ggml_tensor * attn = ggml_mul_mat(ctx, k, q);
    attn = ggml_soft_max(ctx, attn);
    x = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), attn);

    // Reshape back
    x = ggml_permute(ctx, x, 0, 2, 1, 3);
    x = ggml_cont(ctx, x);
    x = ggml_reshape_3d(ctx, x, channels, seq_len, batch);

    // Output projection
    x = unet_linear(ctx, x, block->self_attn_to_out, block->self_attn_to_out_bias);

    return x;
}

// Build cross-attention (query from spatial, key/value from text)
// Input x is [C, seq_len_spatial, batch] after permute
// Context is [C_text, seq_len_text, batch]
// Optional IP-Adapter: ip_k/ip_v are pre-computed per-layer K,V [cross_attn_dim, n_ip_tokens]
//   If provided, computes decoupled IP attention and adds it scaled before output projection
static struct ggml_tensor * unet_build_cross_attention(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * context,
    const unet_cross_attention_block * block,
    int num_heads,
    int head_dim,
    float scale,
    struct ggml_tensor * ip_k = nullptr,
    struct ggml_tensor * ip_v = nullptr,
    float ip_scale = 0.0f
) {
    // x: [C, seq_len_spatial, batch] where seq_len_spatial = W*H
    int64_t channels = x->ne[0];       // Hidden dimension C
    int64_t seq_len_q = x->ne[1];      // Spatial sequence length W*H
    int64_t batch = x->ne[2];
    // context: [C_text, seq_len_text, batch]
    int64_t seq_len_kv = context->ne[1];  // Text sequence length

    // Q from spatial features, K/V from text context
    struct ggml_tensor * q = unet_linear(ctx, x, block->cross_attn_to_q, block->cross_attn_to_q_bias);
    struct ggml_tensor * k = unet_linear(ctx, context, block->cross_attn_to_k, block->cross_attn_to_k_bias);
    struct ggml_tensor * v = unet_linear(ctx, context, block->cross_attn_to_v, block->cross_attn_to_v_bias);

    // Reshape for multi-head attention
    q = ggml_reshape_4d(ctx, q, head_dim, num_heads, seq_len_q, batch);
    k = ggml_reshape_4d(ctx, k, head_dim, num_heads, seq_len_kv, batch);
    v = ggml_reshape_4d(ctx, v, head_dim, num_heads, seq_len_kv, batch);

    // Permute: [head_dim, num_heads, seq, batch] -> [head_dim, seq, num_heads, batch]
    q = ggml_permute(ctx, q, 0, 2, 1, 3);
    k = ggml_permute(ctx, k, 0, 2, 1, 3);
    v = ggml_permute(ctx, v, 0, 2, 1, 3);

    // Make contiguous for scale and matmul
    q = ggml_cont(ctx, q);
    k = ggml_cont(ctx, k);
    v = ggml_cont(ctx, v);

    // Scale query (used for both text and IP attention)
    q = ggml_scale(ctx, q, scale);

    // Text attention: QK^T -> softmax -> V
    struct ggml_tensor * attn = ggml_mul_mat(ctx, k, q);
    attn = ggml_soft_max(ctx, attn);
    x = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), attn);

    // Reshape text attention output
    x = ggml_permute(ctx, x, 0, 2, 1, 3);
    x = ggml_cont(ctx, x);
    x = ggml_reshape_3d(ctx, x, channels, seq_len_q, batch);

    // IP-Adapter decoupled cross-attention (if provided)
    if (ip_k && ip_v && ip_scale > 0.0f) {
        // ip_k, ip_v: [cross_attn_dim, n_ip_tokens] (2D, no batch — broadcasts over batch)
        int64_t seq_ip = ip_k->ne[1];

        // Reshape for multi-head: [head_dim, num_heads, seq_ip, 1]
        struct ggml_tensor * ipk = ggml_reshape_4d(ctx, ip_k, head_dim, num_heads, seq_ip, 1);
        struct ggml_tensor * ipv = ggml_reshape_4d(ctx, ip_v, head_dim, num_heads, seq_ip, 1);

        // Permute: [head_dim, seq_ip, num_heads, 1]
        ipk = ggml_permute(ctx, ipk, 0, 2, 1, 3);
        ipv = ggml_permute(ctx, ipv, 0, 2, 1, 3);
        ipk = ggml_cont(ctx, ipk);
        ipv = ggml_cont(ctx, ipv);

        // IP attention using same scaled Q
        struct ggml_tensor * ip_attn = ggml_mul_mat(ctx, ipk, q);
        ip_attn = ggml_soft_max(ctx, ip_attn);
        struct ggml_tensor * ip_out = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, ipv)), ip_attn);

        ip_out = ggml_permute(ctx, ip_out, 0, 2, 1, 3);
        ip_out = ggml_cont(ctx, ip_out);
        ip_out = ggml_reshape_3d(ctx, ip_out, channels, seq_len_q, batch);

        // Add scaled IP contribution: x = text_attn + ip_scale * ip_attn
        ip_out = ggml_scale(ctx, ip_out, ip_scale);
        x = ggml_add(ctx, x, ip_out);
    }

    // Output projection (shared for text + IP combined output)
    x = unet_linear(ctx, x, block->cross_attn_to_out, block->cross_attn_to_out_bias);

    return x;
}

// Build FFN with GEGLU activation
static struct ggml_tensor * unet_build_ffn(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    const unet_cross_attention_block * block
) {
    // GEGLU: x * gelu(gate) where x=first_half, gate=second_half
    // linear1 outputs 2x intermediate_size (split into x and gate)
    struct ggml_tensor * hidden = unet_linear(ctx, x, block->ffn_linear1, block->ffn_linear1_bias);

    // Use GGML's built-in GEGLU with swapped halves
    // ggml_geglu computes gelu(first_half) * second_half
    // but diffusers GEGLU does first_half * gelu(second_half)
    // ggml_geglu_swapped computes gelu(second_half) * first_half = first_half * gelu(second_half)
    hidden = ggml_geglu_swapped(ctx, hidden);

    // Final linear
    x = unet_linear(ctx, hidden, block->ffn_linear2, block->ffn_linear2_bias);

    return x;
}

// Build a single transformer attention block
// Optional IP-Adapter: ip_k/ip_v are pre-computed K,V for this layer's cross-attention
static struct ggml_tensor * unet_build_cross_attention_block(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * context,
    const unet_cross_attention_block * block,
    int num_heads,
    int head_dim,
    float eps,
    struct ggml_tensor * ip_k = nullptr,
    struct ggml_tensor * ip_v = nullptr,
    float ip_scale = 0.0f
) {
    float scale = 1.0f / sqrtf((float)head_dim);

    // Self-attention with residual
    struct ggml_tensor * residual = x;
    x = ggml_norm(ctx, x, eps);  // LayerNorm
    if (block->norm1) {
        x = ggml_mul(ctx, x, unet_cast_f32(ctx, block->norm1));
    }
    if (block->norm1_bias) {
        x = ggml_add(ctx, x, unet_cast_f32(ctx, block->norm1_bias));
    }
    x = unet_build_self_attention(ctx, x, block, num_heads, head_dim, scale);
    x = ggml_add(ctx, x, residual);

    // Cross-attention with residual (+ optional IP-Adapter)
    residual = x;
    x = ggml_norm(ctx, x, eps);
    if (block->norm2) {
        x = ggml_mul(ctx, x, unet_cast_f32(ctx, block->norm2));
    }
    if (block->norm2_bias) {
        x = ggml_add(ctx, x, unet_cast_f32(ctx, block->norm2_bias));
    }
    x = unet_build_cross_attention(ctx, x, context, block, num_heads, head_dim, scale,
        ip_k, ip_v, ip_scale);
    x = ggml_add(ctx, x, residual);

    // FFN with residual
    residual = x;
    x = ggml_norm(ctx, x, eps);
    if (block->norm3) {
        x = ggml_mul(ctx, x, unet_cast_f32(ctx, block->norm3));
    }
    if (block->norm3_bias) {
        x = ggml_add(ctx, x, unet_cast_f32(ctx, block->norm3_bias));
    }
    x = unet_build_ffn(ctx, x, block);
    x = ggml_add(ctx, x, residual);

    return x;
}

// Build transformer block (spatial to sequence and back)
// Optional IP-Adapter: ip_keys/ip_values are arrays of per-layer K,V tensors
//   ip_layer_idx is a running counter incremented for each cross-attention call
static struct ggml_tensor * unet_build_transformer_block(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * context,
    const unet_transformer_block * block,
    int n_groups,
    int num_heads,
    int head_dim,
    float eps,
    bool use_linear_projection,
    struct ggml_tensor ** ip_keys = nullptr,
    struct ggml_tensor ** ip_values = nullptr,
    int * ip_layer_idx = nullptr,
    int n_ip_layers = 0,
    float ip_scale = 0.0f
) {
    struct ggml_tensor * residual = x;

    // Get spatial dimensions
    int64_t w = x->ne[0];
    int64_t h = x->ne[1];
    int64_t c = x->ne[2];
    int64_t n = x->ne[3];

    // Group norm
    x = unet_group_norm(ctx, x, block->norm, block->norm_bias, n_groups, eps);

    // Project in (conv or linear)
    if (use_linear_projection) {
        // Reshape: [W, H, C, N] -> [W*H, C, N]
        x = ggml_reshape_3d(ctx, x, w * h, c, n);
    } else {
        x = unet_conv2d(ctx, x, block->proj_in, block->proj_in_bias, 1, 0);
        // Reshape for attention: [W, H, C, N] -> [W*H, C, N]
        x = ggml_reshape_3d(ctx, x, w * h, c, n);
    }

    // Permute: [W*H, C, N] -> [C, W*H, N] for attention (seq_len = W*H)
    x = ggml_permute(ctx, x, 1, 0, 2, 3);
    x = ggml_cont(ctx, x);

    if (use_linear_projection) {
        x = unet_linear(ctx, x, block->proj_in, block->proj_in_bias);
    }

    // Apply transformer attention blocks
    for (size_t i = 0; i < block->attn_blocks.size(); i++) {
        // Get IP-Adapter K,V for this layer (if available)
        struct ggml_tensor * cur_ip_k = nullptr;
        struct ggml_tensor * cur_ip_v = nullptr;
        if (ip_keys && ip_values && ip_layer_idx && *ip_layer_idx < n_ip_layers) {
            cur_ip_k = ip_keys[*ip_layer_idx];
            cur_ip_v = ip_values[*ip_layer_idx];
            (*ip_layer_idx)++;
        }
        x = unet_build_cross_attention_block(ctx, x, context,
            &block->attn_blocks[i], num_heads, head_dim, eps,
            cur_ip_k, cur_ip_v, ip_scale);
    }

    if (use_linear_projection) {
        x = unet_linear(ctx, x, block->proj_out, block->proj_out_bias);
    }

    // Permute back: [C, W*H, N] -> [W*H, C, N]
    x = ggml_permute(ctx, x, 1, 0, 2, 3);
    x = ggml_cont(ctx, x);

    // Project out
    if (use_linear_projection) {
        // Reshape back: [W*H, C, N] -> [W, H, C, N]
        x = ggml_reshape_4d(ctx, x, w, h, c, n);
    } else {
        // Reshape back: [W*H, C, N] -> [W, H, C, N]
        x = ggml_reshape_4d(ctx, x, w, h, c, n);
        x = unet_conv2d(ctx, x, block->proj_out, block->proj_out_bias, 1, 0);
    }

    // Residual
    x = ggml_add(ctx, x, residual);

    return x;
}

// Downsample: stride-2 conv
static struct ggml_tensor * unet_downsample(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * weight,
    struct ggml_tensor * bias
) {
    // SD downsample uses Conv2d(in_c, out_c, kernel=3, stride=2, padding=1)
    // Use symmetric padding=1 in the conv2d call
    x = unet_conv2d(ctx, x, weight, bias, 2, 1);
    return x;
}

// Upsample: nearest neighbor interpolation + conv
static struct ggml_tensor * unet_upsample(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * weight,
    struct ggml_tensor * bias
) {
    x = ggml_upscale(ctx, x, 2, GGML_SCALE_MODE_NEAREST);
    x = unet_conv2d(ctx, x, weight, bias, 1, 1);
    return x;
}

//
// ModelScope temporal layer forward pass helpers
//

// Build temporal conv layer (pseudo-3D: Conv3d with kernel (3,1,1))
// Input x: [W, H, C, B*F] in ggml format
// Applies 4 sequential Conv1d-along-time stages with GroupNorm+SiLU, then residual.
static struct ggml_tensor * unet_build_temporal_conv(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    const unet_temporal_conv_layer * layer,
    int num_frames,
    int n_groups,
    float eps
) {
    if (!layer->stages[0].conv) return x;  // No temporal conv weights loaded

    int64_t w = x->ne[0];
    int64_t h = x->ne[1];
    int64_t c = x->ne[2];
    int64_t bf = x->ne[3];
    int64_t batch = bf / num_frames;
    int64_t spatial = w * h;

    struct ggml_tensor * residual = x;

    for (int i = 0; i < 4; i++) {
        if (!layer->stages[i].conv) break;

        // GroupNorm + SiLU (operates on [W, H, C, B*F] treating each frame as batch element)
        x = unet_group_norm_silu(ctx, x,
            layer->stages[i].norm, layer->stages[i].norm_bias, n_groups, eps);

        // Reshape for 1D temporal conv: [W, H, C, B*F] → [W*H, C, F, B]
        x = ggml_reshape_4d(ctx, x, spatial, c, num_frames, batch);
        // Permute to [F, C, W*H, B] so temporal dim is ne[0]
        x = ggml_permute(ctx, x, 2, 1, 0, 3);
        x = ggml_cont(ctx, x);
        // Merge batch dims: [F, C, W*H*B]
        x = ggml_reshape_3d(ctx, x, num_frames, c, spatial * batch);

        // Conv1d along temporal dim: kernel [3, C, C], input [F, C, N], output [F, C, N]
        x = ggml_conv_1d(ctx, unet_cast_f32(ctx, layer->stages[i].conv), x, 1, 1, 1);

        // Add bias: [C] → [1, C, 1]
        if (layer->stages[i].conv_bias) {
            struct ggml_tensor * b = unet_cast_f32(ctx, layer->stages[i].conv_bias);
            b = ggml_reshape_3d(ctx, b, 1, c, 1);
            x = ggml_add(ctx, x, b);
        }

        // Reshape back: [F, C, W*H*B] → [F, C, W*H, B]
        x = ggml_reshape_4d(ctx, x, num_frames, c, spatial, batch);
        // Permute back to [W*H, C, F, B]
        x = ggml_permute(ctx, x, 2, 1, 0, 3);
        x = ggml_cont(ctx, x);
        // Reshape to [W, H, C, B*F]
        x = ggml_reshape_4d(ctx, x, w, h, c, bf);
    }

    // Residual connection
    x = ggml_add(ctx, x, residual);
    return x;
}

// Build temporal self-attention block (double self-attention + GEGLU FFN)
// Input: [C, num_frames, batch] (after reshape from spatial)
// This is the inner transformer block - attn2 uses x as both query and context (self-attention).
static struct ggml_tensor * unet_build_temporal_self_attn_block(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    const unet_cross_attention_block * block,
    int num_heads,
    int head_dim,
    float eps
) {
    float scale = 1.0f / sqrtf((float)head_dim);

    // Self-attention 1 with residual
    struct ggml_tensor * residual = x;
    x = ggml_norm(ctx, x, eps);
    if (block->norm1) {
        x = ggml_mul(ctx, x, unet_cast_f32(ctx, block->norm1));
    }
    if (block->norm1_bias) {
        x = ggml_add(ctx, x, unet_cast_f32(ctx, block->norm1_bias));
    }
    x = unet_build_self_attention(ctx, x, block, num_heads, head_dim, scale);
    x = ggml_add(ctx, x, residual);

    // Self-attention 2 (double self-attention: attn2 uses x as context)
    residual = x;
    x = ggml_norm(ctx, x, eps);
    if (block->norm2) {
        x = ggml_mul(ctx, x, unet_cast_f32(ctx, block->norm2));
    }
    if (block->norm2_bias) {
        x = ggml_add(ctx, x, unet_cast_f32(ctx, block->norm2_bias));
    }
    // Pass x as context for cross_attn (making it self-attention)
    x = unet_build_cross_attention(ctx, x, x, block, num_heads, head_dim, scale);
    x = ggml_add(ctx, x, residual);

    // FFN with residual
    residual = x;
    x = ggml_norm(ctx, x, eps);
    if (block->norm3) {
        x = ggml_mul(ctx, x, unet_cast_f32(ctx, block->norm3));
    }
    if (block->norm3_bias) {
        x = ggml_add(ctx, x, unet_cast_f32(ctx, block->norm3_bias));
    }
    x = unet_build_ffn(ctx, x, block);
    x = ggml_add(ctx, x, residual);

    return x;
}

// Build temporal attention transformer (TransformerTemporalModel)
// Input x: [W, H, C, B*F] in ggml format
// Reshapes to [B*H*W, F, C], applies double self-attention across frames, reshapes back.
static struct ggml_tensor * unet_build_temporal_attention(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    const unet_temporal_attention * temp_attn,
    int num_frames,
    int num_heads,
    int head_dim,
    int n_groups,
    float eps
) {
    if (!temp_attn->proj_in) return x;  // No temporal attention weights loaded

    int64_t w = x->ne[0];
    int64_t h = x->ne[1];
    int64_t c = x->ne[2];
    int64_t bf = x->ne[3];
    int64_t batch = bf / num_frames;
    int64_t spatial = w * h;

    struct ggml_tensor * residual = x;

    // Reshape to [W*H, C, F, B] and apply GroupNorm on channels
    // GroupNorm needs [*, *, C, *] format; we have [W, H, C, B*F] which works
    // But we need to reshape to 5D-like: [B, C, F, H, W] for the GroupNorm
    // Since GroupNorm operates per-sample on channels, and [W, H, C, B*F] treats each frame as batch, it works.
    // However, the PyTorch code reshapes to [B, C, F, H, W] then GroupNorms on C.
    // With ggml [W, H, C, B*F], GroupNorm over C with ne[3]=B*F batch elements is equivalent.
    x = unet_group_norm(ctx, x, temp_attn->norm, temp_attn->norm_bias, n_groups, eps);

    // Reshape to [B*H*W, F, C] for temporal attention
    // [W, H, C, B*F] → [W*H, C, F, B]
    x = ggml_reshape_4d(ctx, x, spatial, c, num_frames, batch);
    // Permute to [C, F, W*H, B]: we want inner_dim as ne[0], F as ne[1], spatial*batch as ne[2]
    // Actually we want [C, F, B*W*H] to match proj_in expectation of [C, seq, batch]
    // Target for proj_in: [C, num_frames, B*H*W] (C=hidden, seq=frames, batch=spatial*batch)
    // From [W*H, C, F, B]: permute(1, 2, 0, 3) → [C, F, W*H, B]
    x = ggml_permute(ctx, x, 1, 2, 0, 3);
    x = ggml_cont(ctx, x);
    // Merge spatial and batch: [C, F, W*H*B]
    x = ggml_reshape_3d(ctx, x, c, num_frames, spatial * batch);

    // proj_in: [C, F, N] → [inner_dim, F, N]
    x = unet_linear(ctx, x, temp_attn->proj_in, temp_attn->proj_in_bias);

    // Apply transformer block (double self-attention across F frames)
    x = unet_build_temporal_self_attn_block(ctx, x, &temp_attn->attn_block,
        num_heads, head_dim, eps);

    // proj_out: [inner_dim, F, N] → [C, F, N]
    x = unet_linear(ctx, x, temp_attn->proj_out, temp_attn->proj_out_bias);

    // Reshape back: [C, F, W*H*B] → [C, F, W*H, B]
    x = ggml_reshape_4d(ctx, x, c, num_frames, spatial, batch);
    // Permute back to [W*H, C, F, B]: inverse of permute(1,2,0,3) is permute(2,0,1,3)
    x = ggml_permute(ctx, x, 2, 0, 1, 3);
    x = ggml_cont(ctx, x);
    // Reshape to [W, H, C, B*F]
    x = ggml_reshape_4d(ctx, x, w, h, c, bf);

    // Residual connection
    x = ggml_add(ctx, x, residual);
    return x;
}

//
// Kandinsky 3 forward pass
//

// Kandinsky3 ResNet block with AdaGN (scale+shift from time embedding)
static struct ggml_tensor * k3_build_resnet_block(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * time_embed,
    const k3_resnet_block * block,
    int n_groups,
    float eps
) {
    struct ggml_tensor * residual = x;
    int64_t batch = x->ne[3];

    // First block: GroupNorm → SiLU → Conv3x3
    x = unet_group_norm_silu(ctx, x, block->norm1, block->norm1_bias, n_groups, eps);
    x = unet_conv2d(ctx, x, block->conv1, block->conv1_bias, 1, 1);

    // Second norm (will receive scale/shift from time embedding)
    x = unet_group_norm(ctx, x, block->norm2, block->norm2_bias, n_groups, eps);

    // Time conditioning: predict scale and shift
    if (time_embed && block->time_emb_proj) {
        struct ggml_tensor * t = ggml_silu(ctx, time_embed);
        t = unet_linear(ctx, t, block->time_emb_proj, block->time_emb_proj_bias);
        // t shape: [channels*2, batch] — split into scale and shift
        int64_t channels = t->ne[0] / 2;
        struct ggml_tensor * scale = ggml_view_2d(ctx, t, channels, batch, t->nb[1], 0);
        struct ggml_tensor * shift = ggml_view_2d(ctx, t, channels, batch, t->nb[1], channels * ggml_type_size(t->type));
        scale = ggml_cont(ctx, scale);
        shift = ggml_cont(ctx, shift);

        // Reshape for broadcasting: [channels, batch] → [1, 1, channels, batch]
        scale = ggml_reshape_4d(ctx, scale, 1, 1, channels, batch);
        shift = ggml_reshape_4d(ctx, shift, 1, 1, channels, batch);

        // Apply: x = x * (1 + scale) + shift
        x = ggml_mul(ctx, x, ggml_add(ctx, scale, ggml_new_f32(ctx, 1.0f)));
        x = ggml_add(ctx, x, shift);
    }

    // SiLU → Conv3x3
    x = ggml_silu(ctx, x);
    x = unet_conv2d(ctx, x, block->conv2, block->conv2_bias, 1, 1);

    // Skip connection
    if (block->conv_shortcut) {
        residual = unet_conv2d(ctx, residual, block->conv_shortcut, block->conv_shortcut_bias, 1, 0);
    }

    return ggml_add(ctx, x, residual);
}

// Kandinsky3 attention block: GroupNorm → cross-attention → residual
static struct ggml_tensor * k3_build_attention(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * context,
    const k3_attention_block * block,
    int num_heads,
    int head_dim,
    int n_groups,
    float eps
) {
    struct ggml_tensor * residual = x;
    float scale = 1.0f / sqrtf((float)head_dim);

    int64_t w = x->ne[0];
    int64_t h = x->ne[1];
    int64_t c = x->ne[2];
    int64_t batch = x->ne[3];

    // GroupNorm
    x = unet_group_norm(ctx, x, block->in_norm, block->in_norm_bias, n_groups, eps);

    // Reshape to sequence: [W, H, C, B] → [C, W*H, B]
    x = ggml_reshape_3d(ctx, x, w * h, c, batch);
    x = ggml_permute(ctx, x, 1, 0, 2, 3);
    x = ggml_cont(ctx, x);

    // Q from spatial, K/V from context
    struct ggml_tensor * q = unet_linear(ctx, x, block->to_q, block->to_q_bias);
    struct ggml_tensor * k = unet_linear(ctx, context, block->to_k, block->to_k_bias);
    struct ggml_tensor * v = unet_linear(ctx, context, block->to_v, block->to_v_bias);

    int64_t seq_q = q->ne[1];
    int64_t seq_kv = k->ne[1];

    // Multi-head reshape
    q = ggml_reshape_4d(ctx, q, head_dim, num_heads, seq_q, batch);
    k = ggml_reshape_4d(ctx, k, head_dim, num_heads, seq_kv, batch);
    v = ggml_reshape_4d(ctx, v, head_dim, num_heads, seq_kv, batch);

    q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
    k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
    v = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));

    q = ggml_scale(ctx, q, scale);

    struct ggml_tensor * attn = ggml_mul_mat(ctx, k, q);
    attn = ggml_soft_max(ctx, attn);
    x = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), attn);

    // Reshape back
    x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
    x = ggml_reshape_3d(ctx, x, c, seq_q, batch);

    // Output projection
    x = unet_linear(ctx, x, block->to_out, block->to_out_bias);

    // Reshape back to spatial: [C, W*H, B] → [W, H, C, B]
    x = ggml_permute(ctx, x, 1, 0, 2, 3);
    x = ggml_cont(ctx, x);
    x = ggml_reshape_4d(ctx, x, w, h, c, batch);

    return ggml_add(ctx, x, residual);
}

// Build Kandinsky3 block (repeated resnet_in → attention → resnet_out)
static struct ggml_tensor * k3_build_block(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * time_embed,
    struct ggml_tensor * context,
    const k3_block * block,
    int num_heads,
    int head_dim,
    int n_groups,
    float eps
) {
    int n_layers = (int)block->resnets_in.size();
    for (int i = 0; i < n_layers; i++) {
        x = k3_build_resnet_block(ctx, x, time_embed, &block->resnets_in[i], n_groups, eps);
        if (i < (int)block->attentions.size()) {
            x = k3_build_attention(ctx, x, context, &block->attentions[i],
                num_heads, head_dim, n_groups, eps);
        }
        if (i < (int)block->resnets_out.size()) {
            x = k3_build_resnet_block(ctx, x, time_embed, &block->resnets_out[i], n_groups, eps);
        }
    }
    return x;
}

// Build full Kandinsky3 UNet graph
static struct ggml_tensor * k3_build_graph(
    struct llama_unet_ctx * unet_ctx,
    struct ggml_context * ctx,
    struct ggml_cgraph * graph,
    struct ggml_tensor * latent,
    struct ggml_tensor * timestep,
    struct ggml_tensor * text_embed
) {
    const auto & params = unet_ctx->params;
    const auto & k3 = unet_ctx->k3;
    int n_groups = params.norm_num_groups;
    float eps = params.norm_eps;
    int head_dim = params.head_dim > 0 ? params.head_dim : 64;

    int64_t batch = latent->ne[3];

    // Time embedding: sinusoidal → Linear → SiLU → Linear
    struct ggml_tensor * t_emb = ggml_timestep_embedding(ctx, timestep,
        params.time_embed_dim, UNET_MAX_PERIOD);
    t_emb = unet_linear(ctx, t_emb, k3.time_emb_linear1, k3.time_emb_linear1_bias);
    t_emb = ggml_silu(ctx, t_emb);
    t_emb = unet_linear(ctx, t_emb, k3.time_emb_linear2, k3.time_emb_linear2_bias);

    // Add context pooling to time embedding
    // context_time = add_time_condition(context.mean(dim=1))
    if (k3.add_time_cond_linear1) {
        // Pool context: mean over sequence dimension
        // text_embed: [hidden, seq, batch] → mean over seq → [hidden, batch]
        // Permute to [seq, hidden, batch] so seq is ne[0], then ggml_mean over ne[0]
        struct ggml_tensor * ctx_pooled = ggml_permute(ctx, text_embed, 1, 0, 2, 3);
        ctx_pooled = ggml_cont(ctx, ctx_pooled);
        ctx_pooled = ggml_mean(ctx, ctx_pooled);  // [1, hidden, batch]
        ctx_pooled = ggml_reshape_2d(ctx, ctx_pooled, text_embed->ne[0], batch);

        struct ggml_tensor * ctx_time = unet_linear(ctx, ctx_pooled,
            k3.add_time_cond_linear1, k3.add_time_cond_linear1_bias);
        ctx_time = ggml_silu(ctx, ctx_time);
        ctx_time = unet_linear(ctx, ctx_time,
            k3.add_time_cond_linear2, k3.add_time_cond_linear2_bias);
        t_emb = ggml_add(ctx, t_emb, ctx_time);
    }

    // Project encoder hidden states
    struct ggml_tensor * context = text_embed;
    if (k3.encoder_hid_proj) {
        context = unet_linear(ctx, context, k3.encoder_hid_proj, k3.encoder_hid_proj_bias);
    }

    // Input conv
    struct ggml_tensor * x = unet_conv2d(ctx, latent, k3.conv_in, k3.conv_in_bias, 1, 1);

    // Down path with skip connections
    std::vector<struct ggml_tensor *> skips;
    skips.push_back(x);

    for (int i = 0; i < (int)k3.down_blocks.size(); i++) {
        const auto & down = k3.down_blocks[i];
        int block_channels = x->ne[2];
        int num_heads = block_channels / head_dim;

        x = k3_build_block(ctx, x, t_emb, context, &down.block,
            num_heads, head_dim, n_groups, eps);

        skips.push_back(x);
        if (down.has_downsample && down.downsample_conv) {
            x = unet_conv2d(ctx, x, down.downsample_conv, down.downsample_conv_bias, 2, 1);
        }
    }

    // Mid block
    {
        int block_channels = x->ne[2];
        int num_heads = block_channels / head_dim;
        x = k3_build_block(ctx, x, t_emb, context, &k3.mid_block,
            num_heads, head_dim, n_groups, eps);
    }

    // Up path with skip connections
    for (int i = 0; i < (int)k3.up_blocks.size(); i++) {
        const auto & up = k3.up_blocks[i];

        // Upsample first (ConvTranspose2d)
        if (up.has_upsample && up.upsample_conv) {
            // ConvTranspose2d: stride=2, padding=1, output_padding=1
            // ggml_conv_transpose_2d_p0 has no padding, so with kernel 3 and
            // stride 2 it produces an output one pixel larger than the
            // reference padded/output_padded ConvTranspose2d in each spatial
            // dimension. The reference result is the ggml result shifted by
            // one pixel, so crop the first row/column and keep 2*in pixels.
            struct ggml_tensor * conv_in = x;
            x = ggml_conv_transpose_2d_p0(ctx, unet_cast_f32(ctx, up.upsample_conv), x, 2);

            int64_t out_w = conv_in->ne[0] * 2;
            int64_t out_h = conv_in->ne[1] * 2;
            if (x->ne[0] != out_w || x->ne[1] != out_h) {
                x = ggml_view_4d(ctx, x, out_w, out_h, x->ne[2], x->ne[3],
                                 x->nb[1], x->nb[2], x->nb[3],
                                 x->nb[0] + x->nb[1]);
                x = ggml_cont(ctx, x);
            }

            if (up.upsample_conv_bias) {
                struct ggml_tensor * b = unet_cast_f32(ctx, up.upsample_conv_bias);
                b = ggml_reshape_4d(ctx, b, 1, 1, up.upsample_conv_bias->ne[0], 1);
                x = ggml_add(ctx, x, b);
            }
        }

        // Concatenate skip connection
        if (!skips.empty()) {
            struct ggml_tensor * skip = skips.back();
            skips.pop_back();
            x = ggml_concat(ctx, x, skip, 2);  // Concat along channel dim
        }

        int block_channels = x->ne[2];
        int num_heads = block_channels / head_dim;
        x = k3_build_block(ctx, x, t_emb, context, &up.block,
            num_heads, head_dim, n_groups, eps);
    }

    // Output: GroupNorm → SiLU → Conv3x3
    x = unet_group_norm_silu(ctx, x, k3.norm_out, k3.norm_out_bias, n_groups, eps);
    x = unet_conv2d(ctx, x, k3.conv_out, k3.conv_out_bias, 1, 1);

    ggml_build_forward_expand(graph, x);
    return x;
}

//
// DeepFloyd IF forward pass
//

// IF ResNet block with GELU activation
static struct ggml_tensor * if_build_resnet_block(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * time_embed,
    const if_resnet_block * block,
    int in_channels,
    int out_channels,
    int n_groups,
    float eps
) {
    struct ggml_tensor * residual = x;
    int64_t batch = x->ne[3];

    // First block: GroupNorm → GELU → Conv3x3
    x = unet_group_norm(ctx, x, block->norm1, block->norm1_bias, n_groups, eps);
    x = ggml_gelu(ctx, x);
    x = unet_conv2d(ctx, x, block->conv1, block->conv1_bias, 1, 1);

    // Add time embedding (additive, like SD)
    if (time_embed && block->time_emb_proj) {
        struct ggml_tensor * t = ggml_gelu(ctx, time_embed);
        t = unet_linear(ctx, t, block->time_emb_proj, block->time_emb_proj_bias);
        t = ggml_reshape_4d(ctx, t, 1, 1, out_channels, batch);
        x = ggml_add(ctx, x, t);
    }

    // Second block: GroupNorm → GELU → Conv3x3
    x = unet_group_norm(ctx, x, block->norm2, block->norm2_bias, n_groups, eps);
    x = ggml_gelu(ctx, x);
    x = unet_conv2d(ctx, x, block->conv2, block->conv2_bias, 1, 1);

    // Shortcut
    if (in_channels != out_channels && block->conv_shortcut) {
        residual = unet_conv2d(ctx, residual, block->conv_shortcut, block->conv_shortcut_bias, 1, 0);
    }

    return ggml_add(ctx, x, residual);
}

// IF SimpleCrossAttn: GroupNorm → cross-attention → residual
static struct ggml_tensor * if_build_simple_cross_attn(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * context,
    const if_simple_cross_attn * block,
    int num_heads,
    int head_dim,
    int n_groups,
    float eps
) {
    struct ggml_tensor * residual = x;
    float scale = 1.0f / sqrtf((float)head_dim);

    int64_t w = x->ne[0];
    int64_t h = x->ne[1];
    int64_t c = x->ne[2];
    int64_t batch = x->ne[3];

    // GroupNorm
    x = unet_group_norm(ctx, x, block->norm, block->norm_bias, n_groups, eps);

    // Reshape to sequence: [W, H, C, B] → [C, W*H, B]
    x = ggml_reshape_3d(ctx, x, w * h, c, batch);
    x = ggml_permute(ctx, x, 1, 0, 2, 3);
    x = ggml_cont(ctx, x);

    // Q from spatial
    struct ggml_tensor * q = unet_linear(ctx, x, block->to_q, block->to_q_bias);

    // K/V from context via combined projection
    struct ggml_tensor * kv = unet_linear(ctx, context, block->to_kv, block->to_kv_bias);
    int64_t kv_channels = kv->ne[0] / 2;
    int64_t seq_kv = kv->ne[1];
    struct ggml_tensor * k = ggml_view_3d(ctx, kv, kv_channels, seq_kv, batch,
        kv->nb[1], kv->nb[2], 0);
    struct ggml_tensor * v = ggml_view_3d(ctx, kv, kv_channels, seq_kv, batch,
        kv->nb[1], kv->nb[2], kv_channels * ggml_type_size(kv->type));
    k = ggml_cont(ctx, k);
    v = ggml_cont(ctx, v);

    int64_t seq_q = q->ne[1];

    // Multi-head reshape
    q = ggml_reshape_4d(ctx, q, head_dim, num_heads, seq_q, batch);
    k = ggml_reshape_4d(ctx, k, head_dim, num_heads, seq_kv, batch);
    v = ggml_reshape_4d(ctx, v, head_dim, num_heads, seq_kv, batch);

    q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
    k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
    v = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));

    q = ggml_scale(ctx, q, scale);

    struct ggml_tensor * attn = ggml_mul_mat(ctx, k, q);
    attn = ggml_soft_max(ctx, attn);
    x = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), attn);

    // Reshape back
    x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
    x = ggml_reshape_3d(ctx, x, c, seq_q, batch);

    // Output projection
    x = unet_linear(ctx, x, block->to_out, block->to_out_bias);

    // Reshape back to spatial: [C, W*H, B] → [W, H, C, B]
    x = ggml_permute(ctx, x, 1, 0, 2, 3);
    x = ggml_cont(ctx, x);
    x = ggml_reshape_4d(ctx, x, w, h, c, batch);

    return ggml_add(ctx, x, residual);
}

// Build full DeepFloyd IF UNet graph
static struct ggml_tensor * if_build_graph(
    struct llama_unet_ctx * unet_ctx,
    struct ggml_context * ctx,
    struct ggml_cgraph * graph,
    struct ggml_tensor * latent,
    struct ggml_tensor * timestep,
    struct ggml_tensor * text_embed
) {
    const auto & params = unet_ctx->params;
    const auto & model = unet_ctx->deepfloyd;
    int n_groups = params.norm_num_groups;
    float eps = params.norm_eps;
    int head_dim = params.head_dim > 0 ? params.head_dim : 64;

    // Time embedding: sinusoidal → Linear → GELU → Linear
    struct ggml_tensor * t_emb = ggml_timestep_embedding(ctx, timestep,
        params.model_channels, UNET_MAX_PERIOD);
    t_emb = unet_linear(ctx, t_emb, model.time_emb_linear1, model.time_emb_linear1_bias);
    t_emb = ggml_gelu(ctx, t_emb);
    t_emb = unet_linear(ctx, t_emb, model.time_emb_linear2, model.time_emb_linear2_bias);

    // Context for cross-attention
    struct ggml_tensor * context = text_embed;

    // Input conv
    struct ggml_tensor * x = unet_conv2d(ctx, latent, model.conv_in, model.conv_in_bias, 1, 1);

    // Skip connections
    std::vector<struct ggml_tensor *> skips;
    skips.push_back(x);

    // Down blocks
    int in_channels = params.model_channels;
    for (int i = 0; i < (int)model.down_blocks.size(); i++) {
        const auto & down = model.down_blocks[i];
        int out_channels = params.model_channels * params.channel_mult[i];
        int num_heads = out_channels / head_dim;

        for (int j = 0; j < (int)down.resnets.size(); j++) {
            x = if_build_resnet_block(ctx, x, t_emb, &down.resnets[j],
                in_channels, out_channels, n_groups, eps);
            in_channels = out_channels;

            if (j < (int)down.attentions.size()) {
                x = if_build_simple_cross_attn(ctx, x, context, &down.attentions[j],
                    num_heads, head_dim, n_groups, eps);
            }

            skips.push_back(x);
        }

        if (down.has_downsample) {
            x = unet_downsample(ctx, x, down.downsample_conv, down.downsample_conv_bias);
            skips.push_back(x);
        }
    }

    // Mid block
    {
        int mid_channels = in_channels;
        int num_heads = mid_channels / head_dim;

        for (int j = 0; j < (int)model.mid_block.resnets.size(); j++) {
            x = if_build_resnet_block(ctx, x, t_emb, &model.mid_block.resnets[j],
                mid_channels, mid_channels, n_groups, eps);

            if (j < (int)model.mid_block.attentions.size()) {
                x = if_build_simple_cross_attn(ctx, x, context, &model.mid_block.attentions[j],
                    num_heads, head_dim, n_groups, eps);
            }
        }
    }

    // Up blocks
    for (int i = (int)model.up_blocks.size() - 1; i >= 0; i--) {
        const auto & up = model.up_blocks[i];
        int out_channels = params.model_channels * params.channel_mult[i];
        int num_heads = out_channels / head_dim;

        for (int j = 0; j < (int)up.resnets.size(); j++) {
            // Pop skip connection and concatenate
            if (!skips.empty()) {
                struct ggml_tensor * skip = skips.back();
                skips.pop_back();
                x = ggml_concat(ctx, x, skip, 2);
            }

            int res_in = x->ne[2];
            x = if_build_resnet_block(ctx, x, t_emb, &up.resnets[j],
                res_in, out_channels, n_groups, eps);
            in_channels = out_channels;

            if (j < (int)up.attentions.size()) {
                x = if_build_simple_cross_attn(ctx, x, context, &up.attentions[j],
                    num_heads, head_dim, n_groups, eps);
            }
        }

        if (up.has_upsample) {
            x = unet_upsample(ctx, x, up.upsample_conv, up.upsample_conv_bias);
        }
    }

    // Output: GroupNorm → GELU → Conv (note: GELU, not SiLU)
    x = unet_group_norm(ctx, x, model.norm_out, model.norm_out_bias, n_groups, eps);
    x = ggml_gelu(ctx, x);
    x = unet_conv2d(ctx, x, model.conv_out, model.conv_out_bias, 1, 1);

    ggml_build_forward_expand(graph, x);
    return x;
}

//
// Stable Cascade Stage C forward pass
//

// Global Response Normalization (GRN)
// GRN(x) = gamma * (x * L2norm(x) / mean(L2norm(x))) + beta + x
// x: [W, H, C, B], gamma/beta: [C] broadcast to [1, 1, C, 1]
static struct ggml_tensor * cascade_grn(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * gamma,
    struct ggml_tensor * beta
) {
    int64_t w = x->ne[0], h = x->ne[1], c = x->ne[2], b = x->ne[3];

    // Compute L2 norm across spatial dims (W, H)
    // gx = sqrt(sum(x^2, dim=(W,H))) → [1, 1, C, B]
    // Reshape [W, H, C, B] → [W*H, C, B], sqr, sum_rows (ne[0]=W*H), sqrt
    struct ggml_tensor * x_flat = ggml_reshape_3d(ctx, x, w * h, c, b);
    struct ggml_tensor * x_sq = ggml_sqr(ctx, x_flat);
    struct ggml_tensor * gx = ggml_sum_rows(ctx, x_sq);  // [1, C, B]
    gx = ggml_sqrt(ctx, gx);

    // nx = gx / (mean(gx, dim=C) + 1e-6)
    // gx: [1, C, B] → permute to [C, 1, B], mean over ne[0]=C, gives [1, 1, B]
    struct ggml_tensor * gx_perm = ggml_permute(ctx, gx, 1, 0, 2, 3);
    gx_perm = ggml_cont(ctx, gx_perm);
    struct ggml_tensor * mean_gx = ggml_mean(ctx, gx_perm);  // [1, 1, B]
    mean_gx = ggml_reshape_3d(ctx, mean_gx, 1, 1, b);
    mean_gx = ggml_add(ctx, mean_gx, ggml_new_f32(ctx, 1e-6f));
    struct ggml_tensor * nx = ggml_div(ctx, gx, mean_gx);  // [1, C, B] / [1, 1, B] = [1, C, B]

    // Reshape nx for broadcasting: [1, C, B] → [1, 1, C, B]
    nx = ggml_reshape_4d(ctx, nx, 1, 1, c, b);

    // output = gamma * (x * nx) + beta + x
    struct ggml_tensor * out = ggml_mul(ctx, x, nx);  // [W, H, C, B] * [1, 1, C, B]
    if (gamma) {
        struct ggml_tensor * g = unet_cast_f32(ctx, gamma);
        g = ggml_reshape_4d(ctx, g, 1, 1, gamma->ne[0], 1);
        out = ggml_mul(ctx, out, g);
    }
    if (beta) {
        struct ggml_tensor * bt = unet_cast_f32(ctx, beta);
        bt = ggml_reshape_4d(ctx, bt, 1, 1, beta->ne[0], 1);
        out = ggml_add(ctx, out, bt);
    }
    out = ggml_add(ctx, out, x);

    return out;
}

// LayerNorm2d: per-channel normalization for spatial tensors [W, H, C, B]
static struct ggml_tensor * cascade_layer_norm_2d(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * weight,
    struct ggml_tensor * bias,
    float eps
) {
    // Normalize over C dimension (ne[2]) — use group_norm with groups=1
    // That computes per-sample normalization over all channels
    // Actually, LayerNorm2d normalizes over C for each spatial position independently
    // which is equivalent to ggml_norm on the channel dim
    // We reshape to do this: [W, H, C, B] → treat each (w,h,b) as a sample with C features
    // ggml_norm normalizes over ne[0], so permute C to ne[0]
    // Permute: [W, H, C, B] → [C, W, H, B]
    x = ggml_permute(ctx, x, 2, 0, 1, 3);
    x = ggml_cont(ctx, x);

    // LayerNorm on ne[0]=C
    x = ggml_norm(ctx, x, eps);

    // Apply weight and bias [C] → broadcast over [C, W, H, B]
    if (weight) {
        x = ggml_mul(ctx, x, unet_cast_f32(ctx, weight));
    }
    if (bias) {
        x = ggml_add(ctx, x, unet_cast_f32(ctx, bias));
    }

    // Permute back: [C, W, H, B] → [W, H, C, B]
    x = ggml_permute(ctx, x, 1, 2, 0, 3);
    x = ggml_cont(ctx, x);

    return x;
}

// Cascade ResBlock: depthwise_conv → LayerNorm2d → channelwise_MLP(linear→GELU→GRN→linear) + residual
static struct ggml_tensor * cascade_build_res_block(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    const cascade_res_block * block,
    float eps
) {
    struct ggml_tensor * residual = x;

    // Depthwise conv (groups=channels)
    if (block->depthwise_conv) {
        x = ggml_conv_2d(ctx, unet_cast_f32(ctx, block->depthwise_conv), x, 1, 1, 1, 1, 1, 1);
        if (block->depthwise_conv_bias) {
            struct ggml_tensor * b = unet_cast_f32(ctx, block->depthwise_conv_bias);
            b = ggml_reshape_4d(ctx, b, 1, 1, b->ne[0], 1);
            x = ggml_add(ctx, x, b);
        }
    }

    // LayerNorm2d
    x = cascade_layer_norm_2d(ctx, x, block->channelwise_norm, block->channelwise_norm_bias, eps);

    // Channelwise MLP
    // Reshape for linear: [W, H, C, B] → [C, W*H*B]
    int64_t w = x->ne[0], h = x->ne[1], c = x->ne[2], b = x->ne[3];
    x = ggml_permute(ctx, x, 2, 0, 1, 3);
    x = ggml_cont(ctx, x);
    x = ggml_reshape_2d(ctx, x, c, w * h * b);

    x = unet_linear(ctx, x, block->channelwise_linear1, block->channelwise_linear1_bias);
    x = ggml_gelu(ctx, x);

    // GRN on the expanded dimension
    // Reshape to spatial for GRN: [C*4, W*H*B] → [W, H, C*4, B]
    int64_t c4 = x->ne[0];
    x = ggml_reshape_4d(ctx, x, c4, w, h, b);
    x = ggml_permute(ctx, x, 1, 2, 0, 3);
    x = ggml_cont(ctx, x);
    x = cascade_grn(ctx, x, block->grn_gamma, block->grn_beta);

    // Back to linear: [W, H, C*4, B] → [C*4, W*H*B]
    x = ggml_permute(ctx, x, 2, 0, 1, 3);
    x = ggml_cont(ctx, x);
    x = ggml_reshape_2d(ctx, x, c4, w * h * b);

    x = unet_linear(ctx, x, block->channelwise_linear2, block->channelwise_linear2_bias);

    // Reshape back: [C, W*H*B] → [W, H, C, B]
    x = ggml_reshape_4d(ctx, x, c, w, h, b);
    x = ggml_permute(ctx, x, 1, 2, 0, 3);
    x = ggml_cont(ctx, x);

    return ggml_add(ctx, x, residual);
}

// Cascade TimestepBlock: scale+bias from timestep embedding
static struct ggml_tensor * cascade_build_timestep_block(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * r_embed,
    const cascade_timestep_block * block
) {
    if (!block->mapper_linear) return x;

    int64_t c = x->ne[2];
    int64_t batch = x->ne[3];

    // r_embed → Linear → split scale/shift
    struct ggml_tensor * t = unet_linear(ctx, r_embed, block->mapper_linear, block->mapper_linear_bias);
    struct ggml_tensor * scale = ggml_view_2d(ctx, t, c, batch, t->nb[1], 0);
    struct ggml_tensor * shift = ggml_view_2d(ctx, t, c, batch, t->nb[1], c * ggml_type_size(t->type));
    scale = ggml_cont(ctx, scale);
    shift = ggml_cont(ctx, shift);

    scale = ggml_reshape_4d(ctx, scale, 1, 1, c, batch);
    shift = ggml_reshape_4d(ctx, shift, 1, 1, c, batch);

    // x = x * (1 + scale) + shift
    x = ggml_mul(ctx, x, ggml_add(ctx, scale, ggml_new_f32(ctx, 1.0f)));
    x = ggml_add(ctx, x, shift);

    return x;
}

// Cascade AttnBlock: self-attention + cross-attention to conditioning
static struct ggml_tensor * cascade_build_attn_block(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * cond,
    const cascade_attn_block * block,
    int num_heads,
    int head_dim,
    float eps
) {
    struct ggml_tensor * residual = x;
    float scale = 1.0f / sqrtf((float)head_dim);

    int64_t w = x->ne[0];
    int64_t h = x->ne[1];
    int64_t c = x->ne[2];
    int64_t batch = x->ne[3];

    // LayerNorm
    x = cascade_layer_norm_2d(ctx, x, block->norm, block->norm_bias, eps);

    // Reshape to sequence: [W, H, C, B] → [C, W*H, B]
    x = ggml_reshape_3d(ctx, x, w * h, c, batch);
    x = ggml_permute(ctx, x, 1, 0, 2, 3);
    x = ggml_cont(ctx, x);

    // Q, K, V from spatial (self-attention)
    struct ggml_tensor * q = unet_linear(ctx, x, block->to_q, block->to_q_bias);
    struct ggml_tensor * k = unet_linear(ctx, x, block->to_k, block->to_k_bias);
    struct ggml_tensor * v = unet_linear(ctx, x, block->to_v, block->to_v_bias);

    // If conditioning is available, map it to K/V and concatenate
    if (cond && block->kv_mapper_linear) {
        // cond: [C_cond, seq_cond, B]
        struct ggml_tensor * cond_mapped = ggml_silu(ctx, cond);
        cond_mapped = unet_linear(ctx, cond_mapped, block->kv_mapper_linear, block->kv_mapper_linear_bias);
        // Split into K_cond and V_cond
        int64_t cond_c = cond_mapped->ne[0] / 2;
        int64_t cond_seq = cond_mapped->ne[1];
        struct ggml_tensor * k_cond = ggml_view_3d(ctx, cond_mapped, cond_c, cond_seq, batch,
            cond_mapped->nb[1], cond_mapped->nb[2], 0);
        struct ggml_tensor * v_cond = ggml_view_3d(ctx, cond_mapped, cond_c, cond_seq, batch,
            cond_mapped->nb[1], cond_mapped->nb[2], cond_c * ggml_type_size(cond_mapped->type));
        k_cond = ggml_cont(ctx, k_cond);
        v_cond = ggml_cont(ctx, v_cond);

        // Concatenate conditioning K/V with self-attention K/V along sequence dim
        k = ggml_concat(ctx, k, k_cond, 1);
        v = ggml_concat(ctx, v, v_cond, 1);
    }

    int64_t seq_q = q->ne[1];
    int64_t seq_kv = k->ne[1];

    // Multi-head reshape
    q = ggml_reshape_4d(ctx, q, head_dim, num_heads, seq_q, batch);
    k = ggml_reshape_4d(ctx, k, head_dim, num_heads, seq_kv, batch);
    v = ggml_reshape_4d(ctx, v, head_dim, num_heads, seq_kv, batch);

    q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
    k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
    v = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));

    q = ggml_scale(ctx, q, scale);

    struct ggml_tensor * attn = ggml_mul_mat(ctx, k, q);
    attn = ggml_soft_max(ctx, attn);
    x = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), attn);

    // Reshape back
    x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
    x = ggml_reshape_3d(ctx, x, c, seq_q, batch);

    // Output projection
    x = unet_linear(ctx, x, block->to_out, block->to_out_bias);

    // Reshape back to spatial
    x = ggml_permute(ctx, x, 1, 0, 2, 3);
    x = ggml_cont(ctx, x);
    x = ggml_reshape_4d(ctx, x, w, h, c, batch);

    return ggml_add(ctx, x, residual);
}

// Cascade FeedForwardBlock: LayerNorm2d → Linear → GELU → GRN → Linear + residual
static struct ggml_tensor * cascade_build_ff_block(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    const cascade_ff_block * block,
    float eps
) {
    struct ggml_tensor * residual = x;

    // LayerNorm2d
    x = cascade_layer_norm_2d(ctx, x, block->norm, block->norm_bias, eps);

    int64_t w = x->ne[0], h = x->ne[1], c = x->ne[2], b = x->ne[3];

    // Reshape for linear
    x = ggml_permute(ctx, x, 2, 0, 1, 3);
    x = ggml_cont(ctx, x);
    x = ggml_reshape_2d(ctx, x, c, w * h * b);

    x = unet_linear(ctx, x, block->linear1, block->linear1_bias);
    x = ggml_gelu(ctx, x);

    // GRN
    int64_t c4 = x->ne[0];
    x = ggml_reshape_4d(ctx, x, c4, w, h, b);
    x = ggml_permute(ctx, x, 1, 2, 0, 3);
    x = ggml_cont(ctx, x);
    x = cascade_grn(ctx, x, block->grn_gamma, block->grn_beta);

    // Back to linear
    x = ggml_permute(ctx, x, 2, 0, 1, 3);
    x = ggml_cont(ctx, x);
    x = ggml_reshape_2d(ctx, x, c4, w * h * b);

    x = unet_linear(ctx, x, block->linear2, block->linear2_bias);

    // Reshape back to spatial
    x = ggml_reshape_4d(ctx, x, c, w, h, b);
    x = ggml_permute(ctx, x, 1, 2, 0, 3);
    x = ggml_cont(ctx, x);

    return ggml_add(ctx, x, residual);
}

// Build Cascade level (sequence of CTAF blocks)
static struct ggml_tensor * cascade_build_level(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * r_embed,
    struct ggml_tensor * cond,
    const cascade_level * level,
    int num_heads,
    int head_dim,
    float eps
) {
    // Blocks are interleaved: R, T, A, F, R, T, A, F, ...
    int n_res = (int)level->res_blocks.size();
    int n_ts = (int)level->timestep_blocks.size();
    int n_attn = (int)level->attn_blocks.size();
    int n_ff = (int)level->ff_blocks.size();

    int ri = 0, ti = 0, ai = 0, fi = 0;
    // Process in groups of 4 block types
    while (ri < n_res || ti < n_ts || ai < n_attn || fi < n_ff) {
        if (ri < n_res) {
            x = cascade_build_res_block(ctx, x, &level->res_blocks[ri++], eps);
        }
        if (ti < n_ts) {
            x = cascade_build_timestep_block(ctx, x, r_embed, &level->timestep_blocks[ti++]);
        }
        if (ai < n_attn) {
            x = cascade_build_attn_block(ctx, x, cond, &level->attn_blocks[ai++],
                num_heads, head_dim, eps);
        }
        if (fi < n_ff) {
            x = cascade_build_ff_block(ctx, x, &level->ff_blocks[fi++], eps);
        }
    }

    return x;
}

// PixelShuffle: [W, H, C*r*r, B] → [W*r, H*r, C, B]
// Implements depth_to_space rearrangement using ggml ops.
// For r=2: splits C*4 channels into 4 groups, each placed at a spatial offset.
static struct ggml_tensor * pixel_shuffle_2(
    struct ggml_context * ctx,
    struct ggml_tensor * x
) {
    const int64_t w = x->ne[0], h = x->ne[1], c4 = x->ne[2], b = x->ne[3];
    GGML_ASSERT(c4 % 4 == 0);
    const int64_t c = c4 / 4;

    // Packed channel order is ((c*2 + ih)*2 + iw). Put iw on ne[0], then
    // interleave the width sub-pixel, then do the same for height.
    struct ggml_tensor * y = ggml_reshape_4d(ctx, x, w, h, 2, 2 * c * b);
    y = ggml_cont(ctx, ggml_permute(ctx, y, 1, 2, 0, 3)); // [2, W, H, 2CB]
    y = ggml_reshape_4d(ctx, y, 2 * w, h, 2, c * b);
    y = ggml_cont(ctx, ggml_permute(ctx, y, 0, 2, 1, 3)); // [2W, 2, H, CB]
    return ggml_reshape_4d(ctx, y, 2 * w, 2 * h, c, b);
}

// PixelUnshuffle(2): [W, H, C, B] → [W/2, H/2, C*4, B].
// This is the exact inverse of pixel_shuffle_2 above.
static struct ggml_tensor * pixel_unshuffle_2(
    struct ggml_context * ctx,
    struct ggml_tensor * x
) {
    const int64_t w = x->ne[0], h = x->ne[1], c = x->ne[2], b = x->ne[3];
    GGML_ASSERT(w % 2 == 0 && h % 2 == 0);

    struct ggml_tensor * y = ggml_reshape_4d(ctx, x, w, 2, h / 2, c * b);
    y = ggml_cont(ctx, ggml_permute(ctx, y, 0, 2, 1, 3));
    y = ggml_reshape_4d(ctx, y, 2, w / 2, h / 2, 2 * c * b);
    y = ggml_cont(ctx, ggml_permute(ctx, y, 2, 0, 1, 3));
    return ggml_reshape_4d(ctx, y, w / 2, h / 2, 4 * c, b);
}

// Build full Cascade Stage C graph
static struct ggml_tensor * cascade_c_build_graph(
    struct llama_unet_ctx * unet_ctx,
    struct ggml_context * ctx,
    struct ggml_cgraph * graph,
    struct ggml_tensor * latent,
    struct ggml_tensor * timestep,
    struct ggml_tensor * text_embed
) {
    const auto & params = unet_ctx->params;
    const auto & model = unet_ctx->cascade;
    float eps = params.norm_eps;
    int head_dim = params.head_dim > 0 ? params.head_dim : 64;

    (void)latent;  // used below

    // Timestep embedding: sinusoidal → Linear → SiLU → Linear
    struct ggml_tensor * r_embed = ggml_timestep_embedding(ctx, timestep, 64, UNET_MAX_PERIOD);
    if (model.r_embed_linear1) {
        r_embed = unet_linear(ctx, r_embed, model.r_embed_linear1, model.r_embed_linear1_bias);
        r_embed = ggml_silu(ctx, r_embed);
        r_embed = unet_linear(ctx, r_embed, model.r_embed_linear2, model.r_embed_linear2_bias);
    }

    // Prepare conditioning (CLIP text embeddings)
    struct ggml_tensor * cond = text_embed;
    if (model.clip_txt_mapper) {
        cond = unet_linear(ctx, cond, model.clip_txt_mapper, model.clip_txt_mapper_bias);
    }

    // Input embedding: PixelUnshuffle(2) → Conv1x1 → LayerNorm2d
    // PixelUnshuffle(2): [W, H, C_in, B] → [W/2, H/2, C_in*4, B]
    struct ggml_tensor * x = latent;
    if (model.embedding_conv) {
        x = pixel_unshuffle_2(ctx, x);
        x = unet_conv2d(ctx, x, model.embedding_conv, model.embedding_conv_bias, 1, 0);
    }
    if (model.embedding_norm) {
        x = cascade_layer_norm_2d(ctx, x, model.embedding_norm, model.embedding_norm_bias, eps);
    }

    // Down path
    std::vector<struct ggml_tensor *> skips;

    for (int i = 0; i < (int)model.down_levels.size(); i++) {
        int c = x->ne[2];
        int num_heads = c / head_dim;

        x = cascade_build_level(ctx, x, r_embed, cond, &model.down_levels[i],
            num_heads, head_dim, eps);
        skips.push_back(x);

        // Downscale
        if (i < (int)model.down_scaler_conv.size() && model.down_scaler_conv[i]) {
            x = unet_conv2d(ctx, x, model.down_scaler_conv[i], model.down_scaler_conv_bias[i], 2, 0);
        }
    }

    // Up path (reverse order)
    for (int i = (int)model.up_levels.size() - 1; i >= 0; i--) {
        // Upscale
        if (i < (int)model.up_scaler_conv.size() && model.up_scaler_conv[i]) {
            x = ggml_conv_transpose_2d_p0(ctx, unet_cast_f32(ctx, model.up_scaler_conv[i]), x, 2);
            if (model.up_scaler_conv_bias[i]) {
                struct ggml_tensor * b = unet_cast_f32(ctx, model.up_scaler_conv_bias[i]);
                b = ggml_reshape_4d(ctx, b, 1, 1, b->ne[0], 1);
                x = ggml_add(ctx, x, b);
            }
        }

        // Add skip connection
        if (i < (int)skips.size()) {
            x = ggml_add(ctx, x, skips[i]);
        }

        int c = x->ne[2];
        int num_heads = c / head_dim;
        x = cascade_build_level(ctx, x, r_embed, cond, &model.up_levels[i],
            num_heads, head_dim, eps);
    }

    // Output: LayerNorm2d → Conv1x1 → PixelShuffle(2)
    if (model.clf_norm) {
        x = cascade_layer_norm_2d(ctx, x, model.clf_norm, model.clf_norm_bias, eps);
    }
    if (model.clf_conv) {
        x = unet_conv2d(ctx, x, model.clf_conv, model.clf_conv_bias, 1, 0);
    }
    // PixelShuffle(2): [W, H, C_out*4, B] → [W*2, H*2, C_out, B]
    x = pixel_shuffle_2(ctx, x);

    ggml_build_forward_expand(graph, x);
    return x;
}

//
// Main graph building
//

struct ggml_tensor * llama_unet_build_graph(
    struct llama_unet_ctx * unet_ctx,
    struct ggml_context * ctx,
    struct ggml_cgraph * graph,
    struct ggml_tensor * latent,
    struct ggml_tensor * timestep,
    struct ggml_tensor * text_embed,
    struct ggml_tensor * text_embed_2,
    struct ggml_tensor * added_cond,
    struct ggml_tensor ** cn_residuals,
    int n_cn_residuals
) {
    if (!unet_ctx || !ctx || !graph || !latent || !timestep || !text_embed) {
        return nullptr;
    }

    // Dispatch to model-specific graph builders for Phase 3 architectures
    switch (unet_ctx->params.type) {
        case LLAMA_UNET_KANDINSKY3:
            return k3_build_graph(unet_ctx, ctx, graph, latent, timestep, text_embed);
        case LLAMA_UNET_IF_STAGE1:
        case LLAMA_UNET_IF_STAGE2:
        case LLAMA_UNET_IF_STAGE3:
            return if_build_graph(unet_ctx, ctx, graph, latent, timestep, text_embed);
        case LLAMA_UNET_CASCADE_C:
        case LLAMA_UNET_CASCADE_B:
            return cascade_c_build_graph(unet_ctx, ctx, graph, latent, timestep, text_embed);
        default:
            break;  // Fall through to existing SD/SDXL/Kolors/ModelScope path
    }

    const auto & params = unet_ctx->params;
    int n_groups = params.norm_num_groups;
    float eps = params.norm_eps;
    bool use_linear = params.use_linear_projection;
    // Calculate num_heads and head_dim
    int num_heads = params.num_heads;
    int head_dim = params.head_dim;
    if (num_heads == 0 && head_dim > 0) {
        num_heads = params.model_channels / head_dim;
    } else if (head_dim == 0 && num_heads > 0) {
        head_dim = params.model_channels / num_heads;
    }

    // Get batch size
    int64_t batch = latent->ne[3];
    if (batch == 1 && ggml_n_dims(latent) == 3) {
        latent = ggml_reshape_4d(ctx, (struct ggml_tensor *)latent,
            latent->ne[0], latent->ne[1], latent->ne[2], 1);
        batch = 1;
    }

    // Time embedding: sinusoidal -> MLP
    struct ggml_tensor * t_emb = llama_unet_sinusoidal_embedding(ctx, (struct ggml_tensor *)timestep,
        params.model_channels, UNET_MAX_PERIOD);
    t_emb = llama_unet_time_embedding(unet_ctx, ctx, t_emb);

    // Add label embedding for SDXL
    if (params.use_additional_cond && added_cond && unet_ctx->label_embed.linear1) {
        struct ggml_tensor * l_emb = unet_linear(ctx, (struct ggml_tensor *)added_cond,
            unet_ctx->label_embed.linear1, unet_ctx->label_embed.linear1_bias);
        l_emb = ggml_silu(ctx, l_emb);
        l_emb = unet_linear(ctx, l_emb,
            unet_ctx->label_embed.linear2, unet_ctx->label_embed.linear2_bias);
        t_emb = ggml_add(ctx, t_emb, l_emb);
    }

    // Prepare context (concatenate text embeds for SDXL if needed)
    struct ggml_tensor * context = (struct ggml_tensor *)text_embed;
    if (text_embed_2) {
        // SDXL: concatenate along hidden dimension
        context = ggml_concat(ctx, context, (struct ggml_tensor *)text_embed_2, 0);
    }

    // Project encoder hidden states if needed (Kolors: ChatGLM3 4096 -> 2048)
    if (unet_ctx->encoder_hid_proj.weight) {
        context = ggml_add(ctx,
            ggml_mul_mat(ctx, unet_ctx->encoder_hid_proj.weight, context),
            unet_ctx->encoder_hid_proj.bias);
    }

    // ModelScope: check if this is a video model with temporal layers
    bool is_modelscope = (params.type == LLAMA_UNET_MODELSCOPE);
    int num_frames = unet_ctx->num_frames;

    // Input conv
    struct ggml_tensor * x = unet_conv2d(ctx, (struct ggml_tensor *)latent,
        unet_ctx->conv_in, unet_ctx->conv_in_bias, 1, 1);

    // ModelScope: apply temporal input transformer after conv_in
    if (is_modelscope && num_frames > 1 && unet_ctx->transformer_in.proj_in) {
        // transformer_in has 8 heads, head_dim=64, inner_dim=512
        int temp_in_heads = 8;
        int temp_in_head_dim = head_dim > 0 ? head_dim : 64;
        x = unet_build_temporal_attention(ctx, x, &unet_ctx->transformer_in,
            num_frames, temp_in_heads, temp_in_head_dim, n_groups, eps);
    }

    // Store skip connections for up blocks
    std::vector<struct ggml_tensor *> skip_connections;
    skip_connections.push_back(x);  // First skip is conv_in output

    // ControlNet residual counter
    int cn_idx = 0;

    // Add ControlNet residual to skip connection if available
    auto cn_add_residual = [&](struct ggml_tensor * skip) -> struct ggml_tensor * {
        if (cn_residuals && cn_idx < n_cn_residuals && cn_residuals[cn_idx]) {
            skip = ggml_add(ctx, skip, cn_residuals[cn_idx]);
            cn_idx++;
        }
        return skip;
    };

    // IP-Adapter layer counter (incremented by each cross-attention call)
    int ip_layer_idx = 0;
    struct ggml_tensor ** ip_keys = unet_ctx->ip_adapter.ip_keys;
    struct ggml_tensor ** ip_values = unet_ctx->ip_adapter.ip_values;
    int n_ip_layers = unet_ctx->ip_adapter.n_layers;
    float ip_scale = unet_ctx->ip_adapter.scale;

    // Apply ControlNet residual 0 (after conv_in)
    skip_connections.back() = cn_add_residual(skip_connections.back());

    // Down blocks
    int in_channels = params.model_channels;
    for (int i = 0; i < params.n_down_blocks; i++) {
        int out_channels = params.model_channels * params.channel_mult[i];
        const auto & down_block = unet_ctx->down_blocks[i];

        // Compute per-block head configuration:
        // SD1.5 (head_dim==0): fixed num_heads, head_dim scales with channels
        // SDXL/SD2.0 (head_dim>0): fixed head_dim, num_heads scales with channels
        int block_heads, block_head_dim;
        if (params.head_dim > 0) {
            block_head_dim = params.head_dim;
            block_heads = out_channels / block_head_dim;
        } else {
            block_heads = params.num_heads;
            block_head_dim = out_channels / block_heads;
        }

        // ResNet blocks
        for (int j = 0; j < params.num_res_blocks; j++) {
            x = unet_build_resnet_block(ctx, x, t_emb, &down_block.resnets[j],
                in_channels, out_channels, n_groups, eps);
            in_channels = out_channels;


            // ModelScope: temporal conv after each resnet
            if (is_modelscope && num_frames > 1 && j < (int)down_block.temp_convs.size()) {
                x = unet_build_temporal_conv(ctx, x, &down_block.temp_convs[j],
                    num_frames, n_groups, eps);
            }

            // Transformer blocks (if attention at this resolution)
            if (params.transformer_depth[i] > 0 && j < (int)down_block.transformers.size()) {
                x = unet_build_transformer_block(ctx, x, context, &down_block.transformers[j],
                    n_groups, block_heads, block_head_dim, eps, use_linear,
                    ip_keys, ip_values, &ip_layer_idx, n_ip_layers, ip_scale);

            }

            // ModelScope: temporal attention after each spatial transformer
            if (is_modelscope && num_frames > 1 && j < (int)down_block.temp_attentions.size()) {
                x = unet_build_temporal_attention(ctx, x, &down_block.temp_attentions[j],
                    num_frames, block_heads, block_head_dim, n_groups, eps);
            }

            skip_connections.push_back(cn_add_residual(x));
        }

        // Downsample (except for last block)
        if (down_block.has_downsample) {
            x = unet_downsample(ctx, x, down_block.downsample_conv, down_block.downsample_conv_bias);
            skip_connections.push_back(cn_add_residual(x));
        }
    }

    // Mid block
    int mid_channels = params.model_channels * params.channel_mult[params.n_down_blocks - 1];
    int mid_heads, mid_head_dim;
    if (params.head_dim > 0) {
        mid_head_dim = params.head_dim;
        mid_heads = mid_channels / mid_head_dim;
    } else {
        mid_heads = params.num_heads;
        mid_head_dim = mid_channels / mid_heads;
    }

    x = unet_build_resnet_block(ctx, x, t_emb, &unet_ctx->mid_block.resnet1,
        mid_channels, mid_channels, n_groups, eps);

    // ModelScope: temporal conv after resnet1
    if (is_modelscope && num_frames > 1 && !unet_ctx->mid_block.temp_convs.empty()) {
        x = unet_build_temporal_conv(ctx, x, &unet_ctx->mid_block.temp_convs[0],
            num_frames, n_groups, eps);
    }

    if (!unet_ctx->mid_block.transformer.attn_blocks.empty()) {
        x = unet_build_transformer_block(ctx, x, context, &unet_ctx->mid_block.transformer,
            n_groups, mid_heads, mid_head_dim, eps, use_linear,
            ip_keys, ip_values, &ip_layer_idx, n_ip_layers, ip_scale);
    }

    // ModelScope: temporal attention after spatial attention
    if (is_modelscope && num_frames > 1 && !unet_ctx->mid_block.temp_attentions.empty()) {
        x = unet_build_temporal_attention(ctx, x, &unet_ctx->mid_block.temp_attentions[0],
            num_frames, mid_heads, mid_head_dim, n_groups, eps);
    }

    x = unet_build_resnet_block(ctx, x, t_emb, &unet_ctx->mid_block.resnet2,
        mid_channels, mid_channels, n_groups, eps);

    // ModelScope: temporal conv after resnet2
    if (is_modelscope && num_frames > 1 && unet_ctx->mid_block.temp_convs.size() > 1) {
        x = unet_build_temporal_conv(ctx, x, &unet_ctx->mid_block.temp_convs[1],
            num_frames, n_groups, eps);
    }

    // Apply ControlNet middle block residual (last residual, index 12)
    if (cn_residuals && cn_idx < n_cn_residuals && cn_residuals[cn_idx]) {
        x = ggml_add(ctx, x, cn_residuals[cn_idx]);
        cn_idx++;
    }

    // Up blocks
    for (int i = params.n_down_blocks - 1; i >= 0; i--) {
        int out_channels = params.model_channels * params.channel_mult[i];
        int up_idx = params.n_down_blocks - 1 - i;
        const auto & up_block = unet_ctx->up_blocks[up_idx];

        // Compute per-block head configuration (same logic as down blocks)
        int up_block_heads, up_block_head_dim;
        if (params.head_dim > 0) {
            up_block_head_dim = params.head_dim;
            up_block_heads = out_channels / up_block_head_dim;
        } else {
            up_block_heads = params.num_heads;
            up_block_head_dim = out_channels / up_block_heads;
        }

        // ResNet blocks (one extra compared to down blocks for skip connection)
        for (int j = 0; j < params.num_res_blocks + 1; j++) {
            // Concatenate skip connection
            if (!skip_connections.empty()) {
                struct ggml_tensor * skip = skip_connections.back();
                skip_connections.pop_back();
                x = ggml_concat(ctx, x, skip, 2);  // Concat along channel dim
            }

            int res_in_channels = (int) x->ne[2];  // After concat
            x = unet_build_resnet_block(ctx, x, t_emb, &up_block.resnets[j],
                res_in_channels, out_channels, n_groups, eps);
            in_channels = out_channels;

            // ModelScope: temporal conv after each resnet
            if (is_modelscope && num_frames > 1 && j < (int)up_block.temp_convs.size()) {
                x = unet_build_temporal_conv(ctx, x, &up_block.temp_convs[j],
                    num_frames, n_groups, eps);
            }

            // Transformer blocks
            if (params.transformer_depth[i] > 0 && j < (int)up_block.transformers.size()) {
                x = unet_build_transformer_block(ctx, x, context, &up_block.transformers[j],
                    n_groups, up_block_heads, up_block_head_dim, eps, use_linear,
                    ip_keys, ip_values, &ip_layer_idx, n_ip_layers, ip_scale);
            }

            // ModelScope: temporal attention after each spatial transformer
            if (is_modelscope && num_frames > 1 && j < (int)up_block.temp_attentions.size()) {
                x = unet_build_temporal_attention(ctx, x, &up_block.temp_attentions[j],
                    num_frames, up_block_heads, up_block_head_dim, n_groups, eps);
            }
        }

        // Upsample (except for last block)
        if (up_block.has_upsample) {
            x = unet_upsample(ctx, x, up_block.upsample_conv, up_block.upsample_conv_bias);
        }
    }

    // Output
    x = unet_group_norm_silu(ctx, x, unet_ctx->norm_out, unet_ctx->norm_out_bias, n_groups, eps);
    x = unet_conv2d(ctx, x, unet_ctx->conv_out, unet_ctx->conv_out_bias, 1, 1);

    ggml_build_forward_expand(graph, x);
    return x;
}

//
// Forward pass wrappers
//

struct ggml_tensor * llama_unet_forward(
    struct llama_unet_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * latent,
    const struct ggml_tensor * timestep,
    const struct ggml_tensor * text_embed,
    const struct ggml_tensor * text_embed_2,
    const struct ggml_tensor * added_cond
) {
    if (!ctx || !gctx || !latent || !timestep || !text_embed) return nullptr;

    // Create a separate context for graph building with no_alloc = true
    // U-Net graph is large (~6000+ nodes for SD1.5 512x512), need substantial space
    size_t graph_ctx_size = 1024 * 1024 * 1024;  // 1 GB for tensor descriptors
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

    // Build computation graph - need large graph for U-Net
    struct ggml_cgraph * graph = ggml_new_graph_custom(graph_ctx, 16384, false);

    // Create input tensors in graph context
    struct ggml_tensor * lat = ggml_new_tensor_4d(graph_ctx, GGML_TYPE_F32,
        latent->ne[0], latent->ne[1], latent->ne[2], latent->ne[3]);
    ggml_set_name(lat, "latent_input");
    ggml_set_input(lat);

    struct ggml_tensor * ts = ggml_new_tensor_1d(graph_ctx, GGML_TYPE_F32, 1);
    ggml_set_name(ts, "timestep_input");
    ggml_set_input(ts);

    struct ggml_tensor * te = ggml_new_tensor_2d(graph_ctx, GGML_TYPE_F32,
        text_embed->ne[0], text_embed->ne[1]);
    ggml_set_name(te, "text_embed_input");
    ggml_set_input(te);

    struct ggml_tensor * te2 = nullptr;
    if (text_embed_2) {
        te2 = ggml_new_tensor_2d(graph_ctx, GGML_TYPE_F32,
            text_embed_2->ne[0], text_embed_2->ne[1]);
        ggml_set_name(te2, "text_embed_2_input");
        ggml_set_input(te2);
    }

    struct ggml_tensor * ac = nullptr;
    if (added_cond) {
        ac = ggml_new_tensor_1d(graph_ctx, GGML_TYPE_F32, added_cond->ne[0]);
        ggml_set_name(ac, "added_cond_input");
        ggml_set_input(ac);
    }

    struct ggml_tensor * output = llama_unet_build_graph(ctx, graph_ctx, graph, lat, ts, te, te2, ac,
        nullptr, 0);
    if (!output) {
        ggml_free(graph_ctx);
        return nullptr;
    }

    // Mark output tensor
    ggml_set_output(output);

    // Use graph allocator for proper memory management
    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));
    if (!allocr) {
        fprintf(stderr, "%s: failed to create graph allocator\n", __func__);
        ggml_free(graph_ctx);
        return nullptr;
    }

    // Reserve memory for the graph
    if (!ggml_gallocr_reserve(allocr, graph)) {
        fprintf(stderr, "%s: failed to reserve graph memory\n", __func__);
        ggml_gallocr_free(allocr);
        ggml_free(graph_ctx);
        return nullptr;
    }

    // Allocate the graph tensors
    if (!ggml_gallocr_alloc_graph(allocr, graph)) {
        fprintf(stderr, "%s: failed to allocate graph tensors\n", __func__);
        ggml_gallocr_free(allocr);
        ggml_free(graph_ctx);
        return nullptr;
    }

    // Copy input data to allocated tensors
    ggml_backend_tensor_set(lat, latent->data, 0, ggml_nbytes(latent));
    ggml_backend_tensor_set(ts, timestep->data, 0, ggml_nbytes(timestep));
    ggml_backend_tensor_set(te, text_embed->data, 0, ggml_nbytes(text_embed));
    if (te2 && text_embed_2) {
        ggml_backend_tensor_set(te2, text_embed_2->data, 0, ggml_nbytes(text_embed_2));
    }
    if (ac && added_cond) {
        ggml_backend_tensor_set(ac, added_cond->data, 0, ggml_nbytes(added_cond));
    }

    // Compute the graph
    enum ggml_status status = ggml_backend_graph_compute(ctx->backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "%s: graph computation failed with status %d\n", __func__, (int)status);
        ggml_gallocr_free(allocr);
        ggml_free(graph_ctx);
        return nullptr;
    }

    // Create output tensor in caller's context and copy result
    struct ggml_tensor * result = ggml_new_tensor_4d(gctx, GGML_TYPE_F32,
        output->ne[0], output->ne[1], output->ne[2], output->ne[3]);

    // Copy computed output to result tensor
    ggml_backend_tensor_get(output, result->data, 0, ggml_nbytes(output));

    // Cleanup
    ggml_gallocr_free(allocr);
    ggml_free(graph_ctx);

    return result;
}

struct ggml_tensor * llama_unet_forward_controlnet(
    struct llama_unet_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * latent,
    const struct ggml_tensor * timestep,
    const struct ggml_tensor * text_embed,
    const struct ggml_tensor * text_embed_2,
    const struct ggml_tensor * added_cond,
    const float ** cn_residual_data,
    const int64_t (* cn_residual_shapes)[4],
    int n_cn_residuals
) {
    if (!ctx || !gctx || !latent || !timestep || !text_embed) return nullptr;
    if (n_cn_residuals <= 0 || !cn_residual_data || !cn_residual_shapes) {
        // No ControlNet, fall back to normal forward
        return llama_unet_forward(ctx, gctx, latent, timestep, text_embed, text_embed_2, added_cond);
    }

    size_t graph_ctx_size = 1024 * 1024 * 1024;
    struct ggml_init_params graph_params = {
        /*.mem_size   = */ graph_ctx_size,
        /*.mem_buffer = */ nullptr,
        /*.no_alloc   = */ true,
    };
    struct ggml_context * graph_ctx = ggml_init(graph_params);
    if (!graph_ctx) return nullptr;

    struct ggml_cgraph * graph = ggml_new_graph_custom(graph_ctx, 16384, false);

    // Create standard input tensors
    struct ggml_tensor * lat = ggml_new_tensor_4d(graph_ctx, GGML_TYPE_F32,
        latent->ne[0], latent->ne[1], latent->ne[2], latent->ne[3]);
    ggml_set_name(lat, "latent_input");
    ggml_set_input(lat);

    struct ggml_tensor * ts = ggml_new_tensor_1d(graph_ctx, GGML_TYPE_F32, 1);
    ggml_set_name(ts, "timestep_input");
    ggml_set_input(ts);

    struct ggml_tensor * te = ggml_new_tensor_2d(graph_ctx, GGML_TYPE_F32,
        text_embed->ne[0], text_embed->ne[1]);
    ggml_set_name(te, "text_embed_input");
    ggml_set_input(te);

    struct ggml_tensor * te2 = nullptr;
    if (text_embed_2) {
        te2 = ggml_new_tensor_2d(graph_ctx, GGML_TYPE_F32,
            text_embed_2->ne[0], text_embed_2->ne[1]);
        ggml_set_name(te2, "text_embed_2_input");
        ggml_set_input(te2);
    }

    struct ggml_tensor * ac = nullptr;
    if (added_cond) {
        ac = ggml_new_tensor_1d(graph_ctx, GGML_TYPE_F32, added_cond->ne[0]);
        ggml_set_name(ac, "added_cond_input");
        ggml_set_input(ac);
    }

    // Create ControlNet residual input tensors
    std::vector<struct ggml_tensor *> cn_tensors(n_cn_residuals);
    for (int i = 0; i < n_cn_residuals; i++) {
        const int64_t * s = cn_residual_shapes[i];
        cn_tensors[i] = ggml_new_tensor_4d(graph_ctx, GGML_TYPE_F32, s[0], s[1], s[2], s[3]);
        char name[64];
        snprintf(name, sizeof(name), "cn_residual_%d", i);
        ggml_set_name(cn_tensors[i], name);
        ggml_set_input(cn_tensors[i]);
    }

    struct ggml_tensor * output = llama_unet_build_graph(ctx, graph_ctx, graph,
        lat, ts, te, te2, ac, cn_tensors.data(), n_cn_residuals);
    if (!output) {
        ggml_free(graph_ctx);
        return nullptr;
    }

    ggml_set_output(output);

    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));
    if (!allocr || !ggml_gallocr_reserve(allocr, graph) || !ggml_gallocr_alloc_graph(allocr, graph)) {
        if (allocr) ggml_gallocr_free(allocr);
        ggml_free(graph_ctx);
        return nullptr;
    }

    // Set standard input data
    ggml_backend_tensor_set(lat, latent->data, 0, ggml_nbytes(latent));
    ggml_backend_tensor_set(ts, timestep->data, 0, ggml_nbytes(timestep));
    ggml_backend_tensor_set(te, text_embed->data, 0, ggml_nbytes(text_embed));
    if (te2 && text_embed_2) {
        ggml_backend_tensor_set(te2, text_embed_2->data, 0, ggml_nbytes(text_embed_2));
    }
    if (ac && added_cond) {
        ggml_backend_tensor_set(ac, added_cond->data, 0, ggml_nbytes(added_cond));
    }

    // Set ControlNet residual data
    for (int i = 0; i < n_cn_residuals; i++) {
        if (cn_residual_data[i]) {
            ggml_backend_tensor_set(cn_tensors[i], cn_residual_data[i], 0, ggml_nbytes(cn_tensors[i]));
        }
    }

    enum ggml_status status = ggml_backend_graph_compute(ctx->backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_gallocr_free(allocr);
        ggml_free(graph_ctx);
        return nullptr;
    }

    struct ggml_tensor * result = ggml_new_tensor_4d(gctx, GGML_TYPE_F32,
        output->ne[0], output->ne[1], output->ne[2], output->ne[3]);
    ggml_backend_tensor_get(output, result->data, 0, ggml_nbytes(output));

    ggml_gallocr_free(allocr);
    ggml_free(graph_ctx);
    return result;
}

struct ggml_tensor * llama_unet_forward_ip_adapter(
    struct llama_unet_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * latent,
    const struct ggml_tensor * timestep,
    const struct ggml_tensor * text_embed,
    const struct ggml_tensor * text_embed_2,
    const struct ggml_tensor * added_cond,
    const struct llama_ip_adapter_features * ip_features
) {
    if (!ctx || !gctx || !latent || !timestep || !text_embed) {
        return nullptr;
    }
    if (!ip_features || ip_features->n_layers <= 0 || ip_features->scale <= 0.0f) {
        // No IP features, fall back to normal forward
        return llama_unet_forward(ctx, gctx, latent, timestep, text_embed, text_embed_2, added_cond);
    }

    size_t graph_ctx_size = 1024 * 1024 * 1024;  // 1 GB for tensor descriptors
    struct ggml_init_params graph_params = {
        /*.mem_size   = */ graph_ctx_size,
        /*.mem_buffer = */ nullptr,
        /*.no_alloc   = */ true,
    };
    struct ggml_context * graph_ctx = ggml_init(graph_params);
    if (!graph_ctx) {
        return nullptr;
    }

    struct ggml_cgraph * graph = ggml_new_graph_custom(graph_ctx, 16384, false);

    // Create standard input tensors
    struct ggml_tensor * lat = ggml_new_tensor_4d(graph_ctx, GGML_TYPE_F32,
        latent->ne[0], latent->ne[1], latent->ne[2], latent->ne[3]);
    ggml_set_name(lat, "latent_input");
    ggml_set_input(lat);

    struct ggml_tensor * ts = ggml_new_tensor_1d(graph_ctx, GGML_TYPE_F32, 1);
    ggml_set_name(ts, "timestep_input");
    ggml_set_input(ts);

    struct ggml_tensor * te = ggml_new_tensor_2d(graph_ctx, GGML_TYPE_F32,
        text_embed->ne[0], text_embed->ne[1]);
    ggml_set_name(te, "text_embed_input");
    ggml_set_input(te);

    struct ggml_tensor * te2 = nullptr;
    if (text_embed_2) {
        te2 = ggml_new_tensor_2d(graph_ctx, GGML_TYPE_F32,
            text_embed_2->ne[0], text_embed_2->ne[1]);
        ggml_set_name(te2, "text_embed_2_input");
        ggml_set_input(te2);
    }

    struct ggml_tensor * ac = nullptr;
    if (added_cond) {
        ac = ggml_new_tensor_1d(graph_ctx, GGML_TYPE_F32, added_cond->ne[0]);
        ggml_set_name(ac, "added_cond_input");
        ggml_set_input(ac);
    }

    // Create IP-Adapter K,V input tensors for each layer
    int n_ip = ip_features->n_layers;
    int ip_dim = ip_features->cross_attn_dim;
    int ip_tokens = ip_features->n_image_tokens;

    std::vector<struct ggml_tensor *> ip_k_tensors(n_ip);
    std::vector<struct ggml_tensor *> ip_v_tensors(n_ip);

    for (int i = 0; i < n_ip; i++) {
        if (!ip_features->ip_keys_data[i] || !ip_features->ip_values_data[i]) {
            ip_k_tensors[i] = nullptr;
            ip_v_tensors[i] = nullptr;
            continue;
        }

        char name[64];
        ip_k_tensors[i] = ggml_new_tensor_2d(graph_ctx, GGML_TYPE_F32, ip_dim, ip_tokens);
        snprintf(name, sizeof(name), "ip_k_%d", i);
        ggml_set_name(ip_k_tensors[i], name);
        ggml_set_input(ip_k_tensors[i]);

        ip_v_tensors[i] = ggml_new_tensor_2d(graph_ctx, GGML_TYPE_F32, ip_dim, ip_tokens);
        snprintf(name, sizeof(name), "ip_v_%d", i);
        ggml_set_name(ip_v_tensors[i], name);
        ggml_set_input(ip_v_tensors[i]);
    }

    // Set IP-Adapter state on context (read by build_graph)
    ctx->ip_adapter.ip_keys = ip_k_tensors.data();
    ctx->ip_adapter.ip_values = ip_v_tensors.data();
    ctx->ip_adapter.n_layers = n_ip;
    ctx->ip_adapter.scale = ip_features->scale;

    struct ggml_tensor * output = llama_unet_build_graph(ctx, graph_ctx, graph,
        lat, ts, te, te2, ac, nullptr, 0);

    // Clear IP-Adapter state
    ctx->ip_adapter.ip_keys = nullptr;
    ctx->ip_adapter.ip_values = nullptr;
    ctx->ip_adapter.n_layers = 0;
    ctx->ip_adapter.scale = 0.0f;

    if (!output) {
        ggml_free(graph_ctx);
        return nullptr;
    }

    ggml_set_output(output);

    // Allocate and compute
    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));
    if (!allocr || !ggml_gallocr_reserve(allocr, graph) || !ggml_gallocr_alloc_graph(allocr, graph)) {
        if (allocr) {
            ggml_gallocr_free(allocr);
        }
        ggml_free(graph_ctx);
        return nullptr;
    }

    // Set standard input data
    ggml_backend_tensor_set(lat, latent->data, 0, ggml_nbytes(latent));
    ggml_backend_tensor_set(ts, timestep->data, 0, ggml_nbytes(timestep));
    ggml_backend_tensor_set(te, text_embed->data, 0, ggml_nbytes(text_embed));
    if (te2 && text_embed_2) {
        ggml_backend_tensor_set(te2, text_embed_2->data, 0, ggml_nbytes(text_embed_2));
    }
    if (ac && added_cond) {
        ggml_backend_tensor_set(ac, added_cond->data, 0, ggml_nbytes(added_cond));
    }

    // Set IP-Adapter K,V data
    size_t ip_bytes = (size_t)ip_dim * ip_tokens * sizeof(float);
    for (int i = 0; i < n_ip; i++) {
        if (ip_k_tensors[i] && ip_features->ip_keys_data[i]) {
            ggml_backend_tensor_set(ip_k_tensors[i], ip_features->ip_keys_data[i], 0, ip_bytes);
        }
        if (ip_v_tensors[i] && ip_features->ip_values_data[i]) {
            ggml_backend_tensor_set(ip_v_tensors[i], ip_features->ip_values_data[i], 0, ip_bytes);
        }
    }

    enum ggml_status status = ggml_backend_graph_compute(ctx->backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_gallocr_free(allocr);
        ggml_free(graph_ctx);
        return nullptr;
    }

    // Extract result
    struct ggml_tensor * result = ggml_new_tensor_4d(gctx, GGML_TYPE_F32,
        output->ne[0], output->ne[1], output->ne[2], output->ne[3]);
    ggml_backend_tensor_get(output, result->data, 0, ggml_nbytes(output));

    ggml_gallocr_free(allocr);
    ggml_free(graph_ctx);
    return result;
}

struct ggml_tensor * llama_unet_forward_batch(
    struct llama_unet_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * latents,
    const struct ggml_tensor * timesteps,
    const struct ggml_tensor * text_embeds,
    const struct ggml_tensor * text_embeds_2,
    const struct ggml_tensor * added_conds
) {
    if (!ctx || !gctx || !latents || !timesteps || !text_embeds) return nullptr;

    // llama_unet_forward() is a single-sample path: it sizes its timestep
    // input at one element and its text/added-cond inputs from ne[0..1]. Run the
    // batch one sample at a time and stack the results along ne[3].
    const int64_t B = latents->ne[3];
    if (B <= 1) {
        return llama_unet_forward(ctx, gctx, latents, timesteps, text_embeds, text_embeds_2, added_conds);
    }

    // Per-sample inputs may be given once (shared) or once per sample.
    if (ggml_nelements(timesteps) != 1 && ggml_nelements(timesteps) != B) return nullptr;
    if (text_embeds->ne[2] != 1 && text_embeds->ne[2] != B) return nullptr;
    if (text_embeds_2 && text_embeds_2->ne[2] != 1 && text_embeds_2->ne[2] != B) return nullptr;
    if (added_conds && added_conds->ne[1] != 1 && added_conds->ne[1] != B) return nullptr;
    if (timesteps->type != GGML_TYPE_F32 || latents->type != GGML_TYPE_F32) return nullptr;

    struct ggml_tensor * result = nullptr;
    size_t out_stride = 0;

    for (int64_t i = 0; i < B; ++i) {
        struct ggml_tensor * lat_i = ggml_view_4d(gctx, const_cast<struct ggml_tensor *>(latents),
            latents->ne[0], latents->ne[1], latents->ne[2], 1,
            latents->nb[1], latents->nb[2], latents->nb[3], (size_t) i * latents->nb[3]);

        struct ggml_tensor * ts_i = ggml_view_1d(gctx, const_cast<struct ggml_tensor *>(timesteps), 1,
            ggml_nelements(timesteps) == 1 ? 0 : (size_t) i * timesteps->nb[0]);

        struct ggml_tensor * te_i = ggml_view_2d(gctx, const_cast<struct ggml_tensor *>(text_embeds),
            text_embeds->ne[0], text_embeds->ne[1], text_embeds->nb[1],
            text_embeds->ne[2] == 1 ? 0 : (size_t) i * text_embeds->nb[2]);

        struct ggml_tensor * te2_i = nullptr;
        if (text_embeds_2) {
            te2_i = ggml_view_2d(gctx, const_cast<struct ggml_tensor *>(text_embeds_2),
                text_embeds_2->ne[0], text_embeds_2->ne[1], text_embeds_2->nb[1],
                text_embeds_2->ne[2] == 1 ? 0 : (size_t) i * text_embeds_2->nb[2]);
        }

        struct ggml_tensor * ac_i = nullptr;
        if (added_conds) {
            ac_i = ggml_view_1d(gctx, const_cast<struct ggml_tensor *>(added_conds), added_conds->ne[0],
                added_conds->ne[1] == 1 ? 0 : (size_t) i * added_conds->nb[1]);
        }

        struct ggml_tensor * out_i = llama_unet_forward(ctx, gctx, lat_i, ts_i, te_i, te2_i, ac_i);
        if (!out_i) return nullptr;

        if (!result) {
            result = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, out_i->ne[0], out_i->ne[1], out_i->ne[2], B);
            if (!result) return nullptr;
            out_stride = ggml_nbytes(out_i);
        }
        memcpy((char *) result->data + (size_t) i * out_stride, out_i->data, out_stride);
    }
    return result;
}

//
// SDXL additional conditioning
//

struct ggml_tensor * llama_unet_sdxl_size_cond(
    struct llama_unet_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * original_size,
    const struct ggml_tensor * crop_coords,
    const struct ggml_tensor * target_size,
    const struct ggml_tensor * pooled_text_embed
) {
    if (!ctx || !gctx) return nullptr;
    if (!ctx->params.use_additional_cond) return nullptr;

    // SDXL size conditioning:
    // Embed each pair (height, width) using sinusoidal embedding
    // Then concatenate: [original_size_embed, crop_coords_embed, target_size_embed, pooled_text_embed]
    // Each size pair produces 256 * 2 = 512 dims, total 512 * 3 = 1536 from sizes
    // Plus pooled_text_embed (1280 for SDXL) = 2816 total

    int embed_dim = 256;  // Per-value embedding dimension

    std::vector<struct ggml_tensor *> embeds;

    // Embed original size
    if (original_size) {
        // Split and embed separately
        // original_size: [2, B] -> height [B], width [B]
        struct ggml_tensor * os_emb = ggml_timestep_embedding(gctx, (struct ggml_tensor *)original_size, embed_dim * 2, UNET_MAX_PERIOD);
        embeds.push_back(os_emb);
    }

    if (crop_coords) {
        struct ggml_tensor * cc_emb = ggml_timestep_embedding(gctx, (struct ggml_tensor *)crop_coords, embed_dim * 2, UNET_MAX_PERIOD);
        embeds.push_back(cc_emb);
    }

    if (target_size) {
        struct ggml_tensor * ts_emb = ggml_timestep_embedding(gctx, (struct ggml_tensor *)target_size, embed_dim * 2, UNET_MAX_PERIOD);
        embeds.push_back(ts_emb);
    }

    if (pooled_text_embed) {
        embeds.push_back((struct ggml_tensor *)pooled_text_embed);
    }

    // Concatenate all embeddings
    if (embeds.empty()) return nullptr;

    struct ggml_tensor * result = embeds[0];
    for (size_t i = 1; i < embeds.size(); i++) {
        result = ggml_concat(gctx, result, embeds[i], 0);  // Concat along feature dim
    }

    return result;
}

//
// SDXL conditioning helpers
//

struct ggml_tensor * llama_unet_create_time_ids(
    struct ggml_context * gctx,
    const struct llama_unet_sdxl_cond * cond
) {
    if (!gctx || !cond) return nullptr;

    // Create tensor with 6 values: [orig_h, orig_w, crop_top, crop_left, tgt_h, tgt_w]
    struct ggml_tensor * time_ids = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 6);
    if (!time_ids) return nullptr;

    // Set values
    float * data = (float *)time_ids->data;
    data[0] = cond->original_height;
    data[1] = cond->original_width;
    data[2] = cond->crop_top;
    data[3] = cond->crop_left;
    data[4] = cond->target_height;
    data[5] = cond->target_width;

    return time_ids;
}

struct llama_unet_sdxl_cond llama_unet_sdxl_cond_default(int width, int height) {
    llama_unet_sdxl_cond cond = {};
    cond.original_height = (float)height;
    cond.original_width = (float)width;
    cond.crop_top = 0.0f;
    cond.crop_left = 0.0f;
    cond.target_height = (float)height;
    cond.target_width = (float)width;
    cond.pooled_embeds = nullptr;  // Must be set by caller
    return cond;
}

struct ggml_tensor * llama_unet_forward_sdxl(
    struct llama_unet_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * latent,
    struct ggml_tensor * timestep_emb,
    struct ggml_tensor * text_emb,
    const struct llama_unet_sdxl_cond * cond
) {
    // Validate inputs
    if (!ctx || !gctx || !latent || !timestep_emb || !text_emb) {
        return nullptr;
    }

    // If not SDXL or no SDXL weights, fall back to regular forward
    // Note: For fallback we need a timestep tensor, not embedding
    // So we can't easily fall back - return nullptr if SDXL conditioning not supported
    if (!ctx->params.use_additional_cond) {
        fprintf(stderr, "%s: SDXL conditioning not enabled for this U-Net\n", __func__);
        return nullptr;
    }

    // Check if label embedding weights exist
    if (!ctx->label_embed.linear1 || !ctx->label_embed.linear2) {
        fprintf(stderr, "%s: SDXL label embedding weights not loaded\n", __func__);
        return nullptr;
    }

    // Validate cond struct
    if (!cond) {
        fprintf(stderr, "%s: SDXL conditioning struct is null\n", __func__);
        return nullptr;
    }

    const auto & params = ctx->params;

    if (!cond->pooled_embeds || timestep_emb->type != GGML_TYPE_F32 ||
        ggml_nelements(timestep_emb) != 1) {
        fprintf(stderr, "%s: expected pooled conditioning and a scalar timestep\n", __func__);
        return nullptr;
    }

    // Now we need to run the U-Net forward with the modified timestep embedding
    // Create a separate context for graph building with no_alloc = true
    size_t graph_ctx_size = 1024 * 1024 * 1024;  // 1 GB for tensor descriptors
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
    struct ggml_cgraph * graph = ggml_new_graph_custom(graph_ctx, 16384, false);

    // Create input tensors in graph context
    struct ggml_tensor * lat = ggml_new_tensor_4d(graph_ctx, GGML_TYPE_F32,
        latent->ne[0], latent->ne[1], latent->ne[2], latent->ne[3]);
    ggml_set_name(lat, "latent_input");
    ggml_set_input(lat);

    // Compute conditioning in the same backend graph as the U-Net. Copying
    // data from an unevaluated embedding graph silently supplied uninitialized
    // values to every denoise step.
    struct ggml_tensor * ts = ggml_new_tensor_1d(graph_ctx, GGML_TYPE_F32, 1);
    struct ggml_tensor * ids = ggml_new_tensor_1d(graph_ctx, GGML_TYPE_F32, 6);
    struct ggml_tensor * pooled = ggml_new_tensor_1d(graph_ctx, GGML_TYPE_F32,
        ggml_nelements(cond->pooled_embeds));
    ggml_set_input(ts);
    ggml_set_input(ids);
    ggml_set_input(pooled);
    struct ggml_tensor * size_emb = ggml_reshape_1d(graph_ctx,
        ggml_timestep_embedding(graph_ctx, ids, 256, UNET_MAX_PERIOD), 1536);
    // SDXL orders the pooled CLIP features before the size/crop embeddings.
    struct ggml_tensor * adm = ggml_concat(graph_ctx, pooled, size_emb, 0);
    struct ggml_tensor * label = unet_linear(graph_ctx, adm,
        ctx->label_embed.linear1, ctx->label_embed.linear1_bias);
    label = unet_linear(graph_ctx, ggml_silu(graph_ctx, label),
        ctx->label_embed.linear2, ctx->label_embed.linear2_bias);
    struct ggml_tensor * t_emb = llama_unet_sinusoidal_embedding(
        graph_ctx, ts, params.model_channels, UNET_MAX_PERIOD);
    t_emb = ggml_add(graph_ctx, llama_unet_time_embedding(ctx, graph_ctx, t_emb), label);

    struct ggml_tensor * te = ggml_new_tensor_2d(graph_ctx, GGML_TYPE_F32,
        text_emb->ne[0], text_emb->ne[1]);
    ggml_set_name(te, "text_embed_input");
    ggml_set_input(te);

    // Build the U-Net forward pass directly with the combined embedding
    // This is a simplified version that uses the pre-computed timestep embedding
    int n_groups = params.norm_num_groups;
    float eps = params.norm_eps;
    bool use_linear = params.use_linear_projection;

    // Calculate num_heads and head_dim
    int num_heads = params.num_heads;
    int head_dim = params.head_dim;
    if (num_heads == 0 && head_dim > 0) {
        num_heads = params.model_channels / head_dim;
    } else if (head_dim == 0 && num_heads > 0) {
        head_dim = params.model_channels / num_heads;
    }

    // Get batch size
    int64_t batch = lat->ne[3];
    if (batch == 1 && ggml_n_dims(lat) == 3) {
        lat = ggml_reshape_4d(graph_ctx, lat, lat->ne[0], lat->ne[1], lat->ne[2], 1);
        batch = 1;
    }

    // Use the pre-combined timestep + label embedding
    struct ggml_tensor * t_emb_graph = t_emb;

    // Context is already the concatenated text embedding
    struct ggml_tensor * context = te;

    // Project encoder hidden states if needed (Kolors: ChatGLM3 4096 -> 2048)
    if (ctx->encoder_hid_proj.weight) {
        context = ggml_add(graph_ctx,
            ggml_mul_mat(graph_ctx, ctx->encoder_hid_proj.weight, context),
            ctx->encoder_hid_proj.bias);
    }

    // Input conv
    struct ggml_tensor * x = unet_conv2d(graph_ctx, lat,
        ctx->conv_in, ctx->conv_in_bias, 1, 1);

    // Store skip connections for up blocks
    std::vector<struct ggml_tensor *> skip_connections;
    skip_connections.push_back(x);

    // Down blocks
    int in_channels = params.model_channels;
    for (int i = 0; i < params.n_down_blocks; i++) {
        int out_channels = params.model_channels * params.channel_mult[i];
        const auto & down_block = ctx->down_blocks[i];

        // Compute per-block head configuration
        int block_heads2, block_head_dim2;
        if (params.head_dim > 0) {
            block_head_dim2 = params.head_dim;
            block_heads2 = out_channels / block_head_dim2;
        } else {
            block_heads2 = params.num_heads;
            block_head_dim2 = out_channels / block_heads2;
        }

        // ResNet blocks
        for (int j = 0; j < params.num_res_blocks; j++) {
            x = unet_build_resnet_block(graph_ctx, x, t_emb_graph, &down_block.resnets[j],
                in_channels, out_channels, n_groups, eps);
            in_channels = out_channels;

            // Transformer blocks
            if (params.transformer_depth[i] > 0 && j < (int)down_block.transformers.size()) {
                x = unet_build_transformer_block(graph_ctx, x, context, &down_block.transformers[j],
                    n_groups, block_heads2, block_head_dim2, eps, use_linear);
            }

            skip_connections.push_back(x);
        }

        // Downsample
        if (down_block.has_downsample) {
            x = unet_downsample(graph_ctx, x, down_block.downsample_conv, down_block.downsample_conv_bias);
            skip_connections.push_back(x);
        }
    }

    // Mid block
    int mid_channels = params.model_channels * params.channel_mult[params.n_down_blocks - 1];
    int mid_heads2, mid_head_dim2;
    if (params.head_dim > 0) {
        mid_head_dim2 = params.head_dim;
        mid_heads2 = mid_channels / mid_head_dim2;
    } else {
        mid_heads2 = params.num_heads;
        mid_head_dim2 = mid_channels / mid_heads2;
    }

    x = unet_build_resnet_block(graph_ctx, x, t_emb_graph, &ctx->mid_block.resnet1,
        mid_channels, mid_channels, n_groups, eps);

    if (!ctx->mid_block.transformer.attn_blocks.empty()) {
        x = unet_build_transformer_block(graph_ctx, x, context, &ctx->mid_block.transformer,
            n_groups, mid_heads2, mid_head_dim2, eps, use_linear);
    }

    x = unet_build_resnet_block(graph_ctx, x, t_emb_graph, &ctx->mid_block.resnet2,
        mid_channels, mid_channels, n_groups, eps);

    // Up blocks
    for (int i = params.n_down_blocks - 1; i >= 0; i--) {
        int out_channels = params.model_channels * params.channel_mult[i];
        int up_idx = params.n_down_blocks - 1 - i;
        const auto & up_block = ctx->up_blocks[up_idx];

        // Compute per-block head configuration
        int up_heads2, up_head_dim2;
        if (params.head_dim > 0) {
            up_head_dim2 = params.head_dim;
            up_heads2 = out_channels / up_head_dim2;
        } else {
            up_heads2 = params.num_heads;
            up_head_dim2 = out_channels / up_heads2;
        }

        // ResNet blocks
        for (int j = 0; j < params.num_res_blocks + 1; j++) {
            // Concatenate skip connection
            if (!skip_connections.empty()) {
                struct ggml_tensor * skip = skip_connections.back();
                skip_connections.pop_back();
                x = ggml_concat(graph_ctx, x, skip, 2);
            }

            int res_in_channels = (int) x->ne[2];
            x = unet_build_resnet_block(graph_ctx, x, t_emb_graph, &up_block.resnets[j],
                res_in_channels, out_channels, n_groups, eps);
            in_channels = out_channels;

            // Transformer blocks
            if (params.transformer_depth[i] > 0 && j < (int)up_block.transformers.size()) {
                x = unet_build_transformer_block(graph_ctx, x, context, &up_block.transformers[j],
                    n_groups, up_heads2, up_head_dim2, eps, use_linear);
            }
        }

        // Upsample
        if (up_block.has_upsample) {
            x = unet_upsample(graph_ctx, x, up_block.upsample_conv, up_block.upsample_conv_bias);
        }
    }

    // Output
    x = unet_group_norm_silu(graph_ctx, x, ctx->norm_out, ctx->norm_out_bias, n_groups, eps);
    x = unet_conv2d(graph_ctx, x, ctx->conv_out, ctx->conv_out_bias, 1, 1);

    struct ggml_tensor * output = x;
    ggml_build_forward_expand(graph, output);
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
    ggml_backend_tensor_set(lat, latent->data, 0, ggml_nbytes(latent));
    const float size_ids[] = {cond->original_height, cond->original_width,
        cond->crop_top, cond->crop_left, cond->target_height, cond->target_width};
    ggml_backend_tensor_set(ts, timestep_emb->data, 0, sizeof(float));
    ggml_backend_tensor_set(ids, size_ids, 0, sizeof(size_ids));
    ggml_backend_tensor_set(pooled, cond->pooled_embeds->data, 0, ggml_nbytes(pooled));
    ggml_backend_tensor_set(te, text_emb->data, 0, ggml_nbytes(text_emb));

    // Compute
    enum ggml_status status = ggml_backend_graph_compute(ctx->backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "%s: graph computation failed with status %d\n", __func__, (int)status);
        ggml_gallocr_free(allocr);
        ggml_free(graph_ctx);
        return nullptr;
    }

    // Create output tensor in caller's context
    struct ggml_tensor * result = ggml_new_tensor_4d(gctx, GGML_TYPE_F32,
        output->ne[0], output->ne[1], output->ne[2], output->ne[3]);

    ggml_backend_tensor_get(output, result->data, 0, ggml_nbytes(output));

    // Cleanup
    ggml_gallocr_free(allocr);
    ggml_free(graph_ctx);

    return result;
}

//
// U-Net lifecycle
//

struct llama_unet_ctx * llama_unet_create(struct llama_unet_params params) {
    struct llama_unet_ctx * ctx = new llama_unet_ctx();
    ctx->params = params;
    ctx->ctx_weights = nullptr;
    ctx->backend = nullptr;
    ctx->buffer = nullptr;
    ctx->n_params = 0;

    // Initialize memory options to defaults (no optimizations)
    ctx->memory_options = llama_unet_default_memory_options();

    // Initialize step cache
    ctx->step_cache.active = false;
    ctx->step_cache.has_cached_output = false;

    // Initialize num_frames (1 for image models)
    ctx->num_frames = 1;

    // Initialize transformer_in to null
    memset(&ctx->transformer_in, 0, sizeof(ctx->transformer_in));

    bool is_modelscope = (params.type == LLAMA_UNET_MODELSCOPE);

    // Initialize down blocks
    ctx->down_blocks.resize(params.n_down_blocks);
    for (int i = 0; i < params.n_down_blocks; i++) {
        ctx->down_blocks[i].resnets.resize(params.num_res_blocks);
        if (params.transformer_depth[i] > 0) {
            ctx->down_blocks[i].transformers.resize(params.num_res_blocks);
            for (int j = 0; j < params.num_res_blocks; j++) {
                ctx->down_blocks[i].transformers[j].attn_blocks.resize(params.transformer_depth[i]);
            }
        }
        ctx->down_blocks[i].has_downsample = (i < params.n_down_blocks - 1);

        // ModelScope temporal layers (1:1 with resnets, temp_attentions only where spatial attn exists)
        if (is_modelscope) {
            ctx->down_blocks[i].temp_convs.resize(params.num_res_blocks);
            if (params.transformer_depth[i] > 0) {
                ctx->down_blocks[i].temp_attentions.resize(params.num_res_blocks);
            }
        }
    }

    // Initialize mid block
    int mid_depth = params.transformer_depth[params.n_down_blocks - 1];
    ctx->mid_block.transformer.attn_blocks.resize(mid_depth > 0 ? mid_depth : 1);
    if (is_modelscope) {
        ctx->mid_block.temp_convs.resize(2);   // after resnet1, after resnet2
        ctx->mid_block.temp_attentions.resize(1); // after spatial attn
    }

    // Initialize up blocks
    ctx->up_blocks.resize(params.n_down_blocks);
    for (int i = 0; i < params.n_down_blocks; i++) {
        // Up blocks have one extra resnet for skip connection
        ctx->up_blocks[i].resnets.resize(params.num_res_blocks + 1);
        int orig_idx = params.n_down_blocks - 1 - i;
        if (params.transformer_depth[orig_idx] > 0) {
            ctx->up_blocks[i].transformers.resize(params.num_res_blocks + 1);
            for (int j = 0; j < params.num_res_blocks + 1; j++) {
                ctx->up_blocks[i].transformers[j].attn_blocks.resize(params.transformer_depth[orig_idx]);
            }
        }
        ctx->up_blocks[i].has_upsample = (i < params.n_down_blocks - 1);

        if (is_modelscope) {
            ctx->up_blocks[i].temp_convs.resize(params.num_res_blocks + 1);
            if (params.transformer_depth[orig_idx] > 0) {
                ctx->up_blocks[i].temp_attentions.resize(params.num_res_blocks + 1);
            }
        }
    }

    return ctx;
}

struct llama_unet_ctx * llama_unet_load(const char * model_path) {
    return llama_unet_load_with_params(model_path, llama_unet_default_params(LLAMA_UNET_SD15));
}

struct llama_unet_ctx * llama_unet_load_with_params(
    const char * model_path,
    struct llama_unet_params params
) {
    if (!model_path) {
        fprintf(stderr, "%s: model_path is NULL\n", __func__);
        return nullptr;
    }

    fprintf(stderr, "%s: loading U-Net from '%s'\n", __func__, model_path);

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
    struct llama_unet_ctx * ctx = llama_unet_create(params);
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
    std::vector<std::pair<std::string, struct ggml_tensor *>> tensors_to_load;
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
            // ggml_set_name truncates to GGML_MAX_NAME, so keep the untruncated
            // name for the offset lookup to avoid skipping long-named tensors.
            tensors_to_load.emplace_back(name, data_tensor);
        }
    }

    // Helper to get tensor by name
    auto get_tensor = [&](const std::string & name) -> struct ggml_tensor * {
        auto it = ctx->tensors.find(name);
        if (it != ctx->tensors.end()) {
            return it->second;
        }
        // Older converters retained diffusers suffixes in middle-block attention.
        if (name.find("diffusion.unet.mid.attn.block.") == 0) {
            const std::pair<const char *, const char *> aliases[] = {
                {".self_attn.q.", ".attn1.to_q."}, {".self_attn.k.", ".attn1.to_k."},
                {".self_attn.v.", ".attn1.to_v."}, {".self_attn.out.", ".attn1.to_out.0."},
                {".cross_attn.q.", ".attn2.to_q."}, {".cross_attn.k.", ".attn2.to_k."},
                {".cross_attn.v.", ".attn2.to_v."}, {".cross_attn.out.", ".attn2.to_out.0."},
                {".ff.geglu.", ".ff.net.0.proj."}, {".ff.linear.", ".ff.net.2."},
            };
            for (const auto & alias : aliases) {
                std::string legacy = name;
                const auto pos = legacy.find(alias.first);
                if (pos == std::string::npos) continue;
                legacy.replace(pos, strlen(alias.first), alias.second);
                auto found = ctx->tensors.find(legacy);
                if (found != ctx->tensors.end()) return found->second;
            }
        }
        return nullptr;
    };

    // Map tensors to U-Net structure

    // Input conv
    ctx->conv_in = get_tensor("diffusion.unet.conv_in.weight");
    ctx->conv_in_bias = get_tensor("diffusion.unet.conv_in.bias");

    // Time embedding MLP
    ctx->time_embed.linear1 = get_tensor("diffusion.unet.time_embed.linear1.weight");
    ctx->time_embed.linear1_bias = get_tensor("diffusion.unet.time_embed.linear1.bias");
    ctx->time_embed.linear2 = get_tensor("diffusion.unet.time_embed.linear2.weight");
    ctx->time_embed.linear2_bias = get_tensor("diffusion.unet.time_embed.linear2.bias");

    // Label embedding (SDXL/Kolors)
    if (params.use_additional_cond) {
        ctx->label_embed.linear1 = get_tensor("diffusion.unet.label_embed.linear1.weight");
        ctx->label_embed.linear1_bias = get_tensor("diffusion.unet.label_embed.linear1.bias");
        ctx->label_embed.linear2 = get_tensor("diffusion.unet.label_embed.linear2.weight");
        ctx->label_embed.linear2_bias = get_tensor("diffusion.unet.label_embed.linear2.bias");
    }

    // Encoder hidden projection (Kolors: ChatGLM3 4096 -> 2048)
    ctx->encoder_hid_proj.weight = get_tensor("diffusion.unet.encoder_hid_proj.weight");
    ctx->encoder_hid_proj.bias = get_tensor("diffusion.unet.encoder_hid_proj.bias");

    // Down blocks - GGUF uses raw SD indices 1-11 (not logical 0-3)
    // SD1.5 structure: indices 1-2 (res64), 3=downsample, 4-5 (res32), 6=downsample,
    //                  7-8 (res16), 9=downsample, 10-11 (res8)
    // Attention at: 1, 2, 4, 5, 7, 8 (channels 320, 640, 1280)
    // No attention at: 10, 11 (highest channel blocks, 8px resolution)

    // Map logical blocks to raw indices
    // Block 0: indices 1, 2 (first two at 64px)
    // Block 1: indices 4, 5 (after first downsample)
    // Block 2: indices 7, 8 (after second downsample)
    // Block 3: indices 10, 11 (after third downsample, no attention)
    int down_raw_indices[4][2] = {{1, 2}, {4, 5}, {7, 8}, {10, 11}};
    int downsample_indices[3] = {3, 6, 9};

    for (int i = 0; i < params.n_down_blocks; i++) {
        auto & down_block = ctx->down_blocks[i];

        // Load resnets from raw indices
        for (int j = 0; j < params.num_res_blocks && j < 2; j++) {
            int raw_idx = down_raw_indices[i][j];
            auto & resnet = down_block.resnets[j];
            std::string res_prefix = "diffusion.unet.down." + std::to_string(raw_idx) + ".resblock.0";

            resnet.norm1 = get_tensor(res_prefix + ".norm1.weight");
            resnet.norm1_bias = get_tensor(res_prefix + ".norm1.bias");
            resnet.conv1 = get_tensor(res_prefix + ".conv1.weight");
            resnet.conv1_bias = get_tensor(res_prefix + ".conv1.bias");
            resnet.time_emb_proj = get_tensor(res_prefix + ".time_emb.weight");
            resnet.time_emb_proj_bias = get_tensor(res_prefix + ".time_emb.bias");
            resnet.norm2 = get_tensor(res_prefix + ".norm2.weight");
            resnet.norm2_bias = get_tensor(res_prefix + ".norm2.bias");
            resnet.conv2 = get_tensor(res_prefix + ".conv2.weight");
            resnet.conv2_bias = get_tensor(res_prefix + ".conv2.bias");
            resnet.conv_shortcut = get_tensor(res_prefix + ".skip.weight");
            resnet.conv_shortcut_bias = get_tensor(res_prefix + ".skip.bias");

            // Load transformer for this raw index if attention is present
            // Down blocks use remapped names: self_attn.q, cross_attn.q, ff.geglu, ff.linear
            if (params.transformer_depth[i] > 0 && j < (int)down_block.transformers.size()) {
                auto & transformer = down_block.transformers[j];
                std::string attn_prefix = "diffusion.unet.down." + std::to_string(raw_idx) + ".attn";

                transformer.norm = get_tensor(attn_prefix + ".norm.weight");
                transformer.norm_bias = get_tensor(attn_prefix + ".norm.bias");
                transformer.proj_in = get_tensor(attn_prefix + ".proj_in.weight");
                transformer.proj_in_bias = get_tensor(attn_prefix + ".proj_in.bias");
                transformer.proj_out = get_tensor(attn_prefix + ".proj_out.weight");
                transformer.proj_out_bias = get_tensor(attn_prefix + ".proj_out.bias");

                for (int k = 0; k < params.transformer_depth[i] && k < (int)transformer.attn_blocks.size(); k++) {
                    auto & attn = transformer.attn_blocks[k];
                    std::string tf_prefix = attn_prefix + ".block." + std::to_string(k);

                    // Layer norms
                    attn.norm1 = get_tensor(tf_prefix + ".norm1.weight");
                    attn.norm1_bias = get_tensor(tf_prefix + ".norm1.bias");
                    attn.norm2 = get_tensor(tf_prefix + ".norm2.weight");
                    attn.norm2_bias = get_tensor(tf_prefix + ".norm2.bias");
                    attn.norm3 = get_tensor(tf_prefix + ".norm3.weight");
                    attn.norm3_bias = get_tensor(tf_prefix + ".norm3.bias");

                    // Self-attention (remapped: self_attn.q, not attn1.to_q)
                    attn.self_attn_to_q = get_tensor(tf_prefix + ".self_attn.q.weight");
                    attn.self_attn_to_q_bias = get_tensor(tf_prefix + ".self_attn.q.bias");
                    attn.self_attn_to_k = get_tensor(tf_prefix + ".self_attn.k.weight");
                    attn.self_attn_to_k_bias = get_tensor(tf_prefix + ".self_attn.k.bias");
                    attn.self_attn_to_v = get_tensor(tf_prefix + ".self_attn.v.weight");
                    attn.self_attn_to_v_bias = get_tensor(tf_prefix + ".self_attn.v.bias");
                    attn.self_attn_to_out = get_tensor(tf_prefix + ".self_attn.out.weight");
                    attn.self_attn_to_out_bias = get_tensor(tf_prefix + ".self_attn.out.bias");

                    // Cross-attention (remapped: cross_attn.q, not attn2.to_q)
                    attn.cross_attn_to_q = get_tensor(tf_prefix + ".cross_attn.q.weight");
                    attn.cross_attn_to_q_bias = get_tensor(tf_prefix + ".cross_attn.q.bias");
                    attn.cross_attn_to_k = get_tensor(tf_prefix + ".cross_attn.k.weight");
                    attn.cross_attn_to_k_bias = get_tensor(tf_prefix + ".cross_attn.k.bias");
                    attn.cross_attn_to_v = get_tensor(tf_prefix + ".cross_attn.v.weight");
                    attn.cross_attn_to_v_bias = get_tensor(tf_prefix + ".cross_attn.v.bias");
                    attn.cross_attn_to_out = get_tensor(tf_prefix + ".cross_attn.out.weight");
                    attn.cross_attn_to_out_bias = get_tensor(tf_prefix + ".cross_attn.out.bias");

                    // FFN (remapped: ff.geglu, not ff.net.0.proj)
                    attn.ffn_linear1 = get_tensor(tf_prefix + ".ff.geglu.weight");
                    attn.ffn_linear1_bias = get_tensor(tf_prefix + ".ff.geglu.bias");
                    attn.ffn_linear2 = get_tensor(tf_prefix + ".ff.linear.weight");
                    attn.ffn_linear2_bias = get_tensor(tf_prefix + ".ff.linear.bias");
                }
            }
        }

        // Downsample (at indices 3, 6, 9)
        if (down_block.has_downsample && i < 3) {
            int ds_idx = downsample_indices[i];
            std::string ds_prefix = "diffusion.unet.down." + std::to_string(ds_idx);
            down_block.downsample_conv = get_tensor(ds_prefix + ".downsample.weight");
            down_block.downsample_conv_bias = get_tensor(ds_prefix + ".downsample.bias");
        }
    }

    // Mid block
    // Mid block uses remapped names: self_attn.q, cross_attn.q, ff.geglu, ff.linear
    {
        std::string mid_prefix = "diffusion.unet.mid";

        // ResNet 1
        ctx->mid_block.resnet1.norm1 = get_tensor(mid_prefix + ".resblock1.norm1.weight");
        ctx->mid_block.resnet1.norm1_bias = get_tensor(mid_prefix + ".resblock1.norm1.bias");
        ctx->mid_block.resnet1.conv1 = get_tensor(mid_prefix + ".resblock1.conv1.weight");
        ctx->mid_block.resnet1.conv1_bias = get_tensor(mid_prefix + ".resblock1.conv1.bias");
        ctx->mid_block.resnet1.time_emb_proj = get_tensor(mid_prefix + ".resblock1.time_emb.weight");
        ctx->mid_block.resnet1.time_emb_proj_bias = get_tensor(mid_prefix + ".resblock1.time_emb.bias");
        ctx->mid_block.resnet1.norm2 = get_tensor(mid_prefix + ".resblock1.norm2.weight");
        ctx->mid_block.resnet1.norm2_bias = get_tensor(mid_prefix + ".resblock1.norm2.bias");
        ctx->mid_block.resnet1.conv2 = get_tensor(mid_prefix + ".resblock1.conv2.weight");
        ctx->mid_block.resnet1.conv2_bias = get_tensor(mid_prefix + ".resblock1.conv2.bias");

        // Transformer
        ctx->mid_block.transformer.norm = get_tensor(mid_prefix + ".attn.norm.weight");
        ctx->mid_block.transformer.norm_bias = get_tensor(mid_prefix + ".attn.norm.bias");
        ctx->mid_block.transformer.proj_in = get_tensor(mid_prefix + ".attn.proj_in.weight");
        ctx->mid_block.transformer.proj_in_bias = get_tensor(mid_prefix + ".attn.proj_in.bias");
        ctx->mid_block.transformer.proj_out = get_tensor(mid_prefix + ".attn.proj_out.weight");
        ctx->mid_block.transformer.proj_out_bias = get_tensor(mid_prefix + ".attn.proj_out.bias");

        for (size_t k = 0; k < ctx->mid_block.transformer.attn_blocks.size(); k++) {
            auto & attn = ctx->mid_block.transformer.attn_blocks[k];
            std::string tf_prefix = mid_prefix + ".attn.block." + std::to_string(k);

            attn.norm1 = get_tensor(tf_prefix + ".norm1.weight");
            attn.norm1_bias = get_tensor(tf_prefix + ".norm1.bias");
            attn.norm2 = get_tensor(tf_prefix + ".norm2.weight");
            attn.norm2_bias = get_tensor(tf_prefix + ".norm2.bias");
            attn.norm3 = get_tensor(tf_prefix + ".norm3.weight");
            attn.norm3_bias = get_tensor(tf_prefix + ".norm3.bias");

            // Self-attention (remapped: self_attn.q)
            attn.self_attn_to_q = get_tensor(tf_prefix + ".self_attn.q.weight");
            attn.self_attn_to_q_bias = get_tensor(tf_prefix + ".self_attn.q.bias");
            attn.self_attn_to_k = get_tensor(tf_prefix + ".self_attn.k.weight");
            attn.self_attn_to_k_bias = get_tensor(tf_prefix + ".self_attn.k.bias");
            attn.self_attn_to_v = get_tensor(tf_prefix + ".self_attn.v.weight");
            attn.self_attn_to_v_bias = get_tensor(tf_prefix + ".self_attn.v.bias");
            attn.self_attn_to_out = get_tensor(tf_prefix + ".self_attn.out.weight");
            attn.self_attn_to_out_bias = get_tensor(tf_prefix + ".self_attn.out.bias");

            // Cross-attention (remapped: cross_attn.q)
            attn.cross_attn_to_q = get_tensor(tf_prefix + ".cross_attn.q.weight");
            attn.cross_attn_to_q_bias = get_tensor(tf_prefix + ".cross_attn.q.bias");
            attn.cross_attn_to_k = get_tensor(tf_prefix + ".cross_attn.k.weight");
            attn.cross_attn_to_k_bias = get_tensor(tf_prefix + ".cross_attn.k.bias");
            attn.cross_attn_to_v = get_tensor(tf_prefix + ".cross_attn.v.weight");
            attn.cross_attn_to_v_bias = get_tensor(tf_prefix + ".cross_attn.v.bias");
            attn.cross_attn_to_out = get_tensor(tf_prefix + ".cross_attn.out.weight");
            attn.cross_attn_to_out_bias = get_tensor(tf_prefix + ".cross_attn.out.bias");

            // FFN (remapped: ff.geglu, ff.linear)
            attn.ffn_linear1 = get_tensor(tf_prefix + ".ff.geglu.weight");
            attn.ffn_linear1_bias = get_tensor(tf_prefix + ".ff.geglu.bias");
            attn.ffn_linear2 = get_tensor(tf_prefix + ".ff.linear.weight");
            attn.ffn_linear2_bias = get_tensor(tf_prefix + ".ff.linear.bias");
        }

        // ResNet 2
        ctx->mid_block.resnet2.norm1 = get_tensor(mid_prefix + ".resblock2.norm1.weight");
        ctx->mid_block.resnet2.norm1_bias = get_tensor(mid_prefix + ".resblock2.norm1.bias");
        ctx->mid_block.resnet2.conv1 = get_tensor(mid_prefix + ".resblock2.conv1.weight");
        ctx->mid_block.resnet2.conv1_bias = get_tensor(mid_prefix + ".resblock2.conv1.bias");
        ctx->mid_block.resnet2.time_emb_proj = get_tensor(mid_prefix + ".resblock2.time_emb.weight");
        ctx->mid_block.resnet2.time_emb_proj_bias = get_tensor(mid_prefix + ".resblock2.time_emb.bias");
        ctx->mid_block.resnet2.norm2 = get_tensor(mid_prefix + ".resblock2.norm2.weight");
        ctx->mid_block.resnet2.norm2_bias = get_tensor(mid_prefix + ".resblock2.norm2.bias");
        ctx->mid_block.resnet2.conv2 = get_tensor(mid_prefix + ".resblock2.conv2.weight");
        ctx->mid_block.resnet2.conv2_bias = get_tensor(mid_prefix + ".resblock2.conv2.bias");
    }

    // Up blocks - GGUF uses raw SD indices 0-11
    // SD1.5 structure: indices 0-2 (res8), upsample at 2, 3-5 (res16), upsample at 5,
    //                  6-8 (res32), upsample at 8, 9-11 (res64)
    // Attention at: 3, 4, 5, 6, 7, 8, 9, 10, 11 (most blocks have attention)
    // Up blocks use remapped names: self_attn.q, cross_attn.q, ff.geglu, ff.linear

    // Map logical blocks to raw indices (reversed from down)
    // Block 0 (processes res8): indices 0, 1, 2 (no attention at 0, 1)
    // Block 1 (processes res16): indices 3, 4, 5
    // Block 2 (processes res32): indices 6, 7, 8
    // Block 3 (processes res64): indices 9, 10, 11
    int up_raw_indices[4][3] = {{0, 1, 2}, {3, 4, 5}, {6, 7, 8}, {9, 10, 11}};
    int upsample_indices[3] = {2, 5, 8};  // Logical block 0->2, 1->5, 2->8

    for (int i = 0; i < params.n_down_blocks; i++) {
        auto & up_block = ctx->up_blocks[i];

        // Up blocks have one extra resnet (3 per logical block vs 2 for down)
        for (int j = 0; j < params.num_res_blocks + 1 && j < 3; j++) {
            int raw_idx = up_raw_indices[i][j];
            auto & resnet = up_block.resnets[j];
            std::string res_prefix = "diffusion.unet.up." + std::to_string(raw_idx) + ".resblock.0";

            resnet.norm1 = get_tensor(res_prefix + ".norm1.weight");
            resnet.norm1_bias = get_tensor(res_prefix + ".norm1.bias");
            resnet.conv1 = get_tensor(res_prefix + ".conv1.weight");
            resnet.conv1_bias = get_tensor(res_prefix + ".conv1.bias");
            resnet.time_emb_proj = get_tensor(res_prefix + ".time_emb.weight");
            resnet.time_emb_proj_bias = get_tensor(res_prefix + ".time_emb.bias");
            resnet.norm2 = get_tensor(res_prefix + ".norm2.weight");
            resnet.norm2_bias = get_tensor(res_prefix + ".norm2.bias");
            resnet.conv2 = get_tensor(res_prefix + ".conv2.weight");
            resnet.conv2_bias = get_tensor(res_prefix + ".conv2.bias");
            resnet.conv_shortcut = get_tensor(res_prefix + ".skip.weight");
            resnet.conv_shortcut_bias = get_tensor(res_prefix + ".skip.bias");

            // Load transformer for this raw index if attention is present
            // Up blocks use remapped names: self_attn.q, cross_attn.q, ff.geglu, ff.linear
            int orig_idx = params.n_down_blocks - 1 - i;
            if (params.transformer_depth[orig_idx] > 0 && j < (int)up_block.transformers.size()) {
                auto & transformer = up_block.transformers[j];
                std::string attn_prefix = "diffusion.unet.up." + std::to_string(raw_idx) + ".attn";

                transformer.norm = get_tensor(attn_prefix + ".norm.weight");
                transformer.norm_bias = get_tensor(attn_prefix + ".norm.bias");
                transformer.proj_in = get_tensor(attn_prefix + ".proj_in.weight");
                transformer.proj_in_bias = get_tensor(attn_prefix + ".proj_in.bias");
                transformer.proj_out = get_tensor(attn_prefix + ".proj_out.weight");
                transformer.proj_out_bias = get_tensor(attn_prefix + ".proj_out.bias");

                for (int k = 0; k < params.transformer_depth[orig_idx] && k < (int)transformer.attn_blocks.size(); k++) {
                    auto & attn = transformer.attn_blocks[k];
                    std::string tf_prefix = attn_prefix + ".block." + std::to_string(k);

                    attn.norm1 = get_tensor(tf_prefix + ".norm1.weight");
                    attn.norm1_bias = get_tensor(tf_prefix + ".norm1.bias");
                    attn.norm2 = get_tensor(tf_prefix + ".norm2.weight");
                    attn.norm2_bias = get_tensor(tf_prefix + ".norm2.bias");
                    attn.norm3 = get_tensor(tf_prefix + ".norm3.weight");
                    attn.norm3_bias = get_tensor(tf_prefix + ".norm3.bias");

                    // Self-attention (remapped: self_attn.q)
                    attn.self_attn_to_q = get_tensor(tf_prefix + ".self_attn.q.weight");
                    attn.self_attn_to_q_bias = get_tensor(tf_prefix + ".self_attn.q.bias");
                    attn.self_attn_to_k = get_tensor(tf_prefix + ".self_attn.k.weight");
                    attn.self_attn_to_k_bias = get_tensor(tf_prefix + ".self_attn.k.bias");
                    attn.self_attn_to_v = get_tensor(tf_prefix + ".self_attn.v.weight");
                    attn.self_attn_to_v_bias = get_tensor(tf_prefix + ".self_attn.v.bias");
                    attn.self_attn_to_out = get_tensor(tf_prefix + ".self_attn.out.weight");
                    attn.self_attn_to_out_bias = get_tensor(tf_prefix + ".self_attn.out.bias");

                    // Cross-attention (remapped: cross_attn.q)
                    attn.cross_attn_to_q = get_tensor(tf_prefix + ".cross_attn.q.weight");
                    attn.cross_attn_to_q_bias = get_tensor(tf_prefix + ".cross_attn.q.bias");
                    attn.cross_attn_to_k = get_tensor(tf_prefix + ".cross_attn.k.weight");
                    attn.cross_attn_to_k_bias = get_tensor(tf_prefix + ".cross_attn.k.bias");
                    attn.cross_attn_to_v = get_tensor(tf_prefix + ".cross_attn.v.weight");
                    attn.cross_attn_to_v_bias = get_tensor(tf_prefix + ".cross_attn.v.bias");
                    attn.cross_attn_to_out = get_tensor(tf_prefix + ".cross_attn.out.weight");
                    attn.cross_attn_to_out_bias = get_tensor(tf_prefix + ".cross_attn.out.bias");

                    // FFN (remapped: ff.geglu, ff.linear)
                    attn.ffn_linear1 = get_tensor(tf_prefix + ".ff.geglu.weight");
                    attn.ffn_linear1_bias = get_tensor(tf_prefix + ".ff.geglu.bias");
                    attn.ffn_linear2 = get_tensor(tf_prefix + ".ff.linear.weight");
                    attn.ffn_linear2_bias = get_tensor(tf_prefix + ".ff.linear.bias");
                }
            }
        }

        // Upsample (at indices 2, 5, 8 in raw indexing)
        if (up_block.has_upsample && i < 3) {
            int us_idx = upsample_indices[i];
            std::string us_prefix = "diffusion.unet.up." + std::to_string(us_idx);
            up_block.upsample_conv = get_tensor(us_prefix + ".upsample.weight");
            up_block.upsample_conv_bias = get_tensor(us_prefix + ".upsample.bias");
        }
    }

    // Output
    ctx->norm_out = get_tensor("diffusion.unet.norm_out.weight");
    ctx->norm_out_bias = get_tensor("diffusion.unet.norm_out.bias");
    // Also try diffusers-style naming (for ModelScope)
    if (!ctx->norm_out) {
        ctx->norm_out = get_tensor("diffusion.unet.conv_norm_out.weight");
        ctx->norm_out_bias = get_tensor("diffusion.unet.conv_norm_out.bias");
    }
    ctx->conv_out = get_tensor("diffusion.unet.conv_out.weight");
    ctx->conv_out_bias = get_tensor("diffusion.unet.conv_out.bias");

    // -----------------------------------------------------------------------
    // ModelScope: Load temporal layers (temp_convs, temp_attentions, transformer_in)
    // These use diffusers-style GGUF names from build_unet_modelscope_mapper()
    // -----------------------------------------------------------------------
    if (params.type == LLAMA_UNET_MODELSCOPE) {

        // Helper: load temporal conv layer from GGUF
        auto load_temp_conv = [&](unet_temporal_conv_layer & tc, const std::string & prefix) {
            // conv1: [GN(index 0), SiLU(1), Conv3d(2)]
            tc.stages[0].norm      = get_tensor(prefix + ".conv1.0.weight");
            tc.stages[0].norm_bias = get_tensor(prefix + ".conv1.0.bias");
            tc.stages[0].conv      = get_tensor(prefix + ".conv1.2.weight");
            tc.stages[0].conv_bias = get_tensor(prefix + ".conv1.2.bias");
            // conv2-4: [GN(0), SiLU(1), Dropout(2), Conv3d(3)]
            for (int s = 1; s < 4; s++) {
                std::string sn = "conv" + std::to_string(s + 1);
                tc.stages[s].norm      = get_tensor(prefix + "." + sn + ".0.weight");
                tc.stages[s].norm_bias = get_tensor(prefix + "." + sn + ".0.bias");
                tc.stages[s].conv      = get_tensor(prefix + "." + sn + ".3.weight");
                tc.stages[s].conv_bias = get_tensor(prefix + "." + sn + ".3.bias");
            }
        };

        // Helper: load temporal attention (TransformerTemporalModel) from GGUF
        auto load_temp_attn = [&](unet_temporal_attention & ta, const std::string & prefix) {
            ta.norm       = get_tensor(prefix + ".norm.weight");
            ta.norm_bias  = get_tensor(prefix + ".norm.bias");
            ta.proj_in    = get_tensor(prefix + ".proj_in.weight");
            ta.proj_in_bias = get_tensor(prefix + ".proj_in.bias");
            ta.proj_out   = get_tensor(prefix + ".proj_out.weight");
            ta.proj_out_bias = get_tensor(prefix + ".proj_out.bias");

            // Inner transformer block (always index 0, num_layers=1 for ModelScope)
            std::string tb = prefix + ".transformer_blocks.0";
            auto & ab = ta.attn_block;

            // Layer norms
            ab.norm1      = get_tensor(tb + ".norm1.weight");
            ab.norm1_bias = get_tensor(tb + ".norm1.bias");
            ab.norm2      = get_tensor(tb + ".norm2.weight");
            ab.norm2_bias = get_tensor(tb + ".norm2.bias");
            ab.norm3      = get_tensor(tb + ".norm3.weight");
            ab.norm3_bias = get_tensor(tb + ".norm3.bias");

            // Self-attention 1 (attn1)
            ab.self_attn_to_q      = get_tensor(tb + ".attn1.to_q.weight");
            ab.self_attn_to_q_bias = get_tensor(tb + ".attn1.to_q.bias");
            ab.self_attn_to_k      = get_tensor(tb + ".attn1.to_k.weight");
            ab.self_attn_to_k_bias = get_tensor(tb + ".attn1.to_k.bias");
            ab.self_attn_to_v      = get_tensor(tb + ".attn1.to_v.weight");
            ab.self_attn_to_v_bias = get_tensor(tb + ".attn1.to_v.bias");
            ab.self_attn_to_out      = get_tensor(tb + ".attn1.to_out.0.weight");
            ab.self_attn_to_out_bias = get_tensor(tb + ".attn1.to_out.0.bias");

            // Self-attention 2 (attn2, double self-attn — loaded into cross_attn slots)
            ab.cross_attn_to_q      = get_tensor(tb + ".attn2.to_q.weight");
            ab.cross_attn_to_q_bias = get_tensor(tb + ".attn2.to_q.bias");
            ab.cross_attn_to_k      = get_tensor(tb + ".attn2.to_k.weight");
            ab.cross_attn_to_k_bias = get_tensor(tb + ".attn2.to_k.bias");
            ab.cross_attn_to_v      = get_tensor(tb + ".attn2.to_v.weight");
            ab.cross_attn_to_v_bias = get_tensor(tb + ".attn2.to_v.bias");
            ab.cross_attn_to_out      = get_tensor(tb + ".attn2.to_out.0.weight");
            ab.cross_attn_to_out_bias = get_tensor(tb + ".attn2.to_out.0.bias");

            // FFN (GEGLU)
            ab.ffn_linear1      = get_tensor(tb + ".ff.net.0.proj.weight");
            ab.ffn_linear1_bias = get_tensor(tb + ".ff.net.0.proj.bias");
            ab.ffn_linear2      = get_tensor(tb + ".ff.net.2.weight");
            ab.ffn_linear2_bias = get_tensor(tb + ".ff.net.2.bias");
        };

        // Helper: load spatial attention block (diffusers naming) from GGUF
        auto load_spatial_attn = [&](unet_transformer_block & transformer, const std::string & prefix,
                                     int depth) {
            transformer.norm      = get_tensor(prefix + ".norm.weight");
            transformer.norm_bias = get_tensor(prefix + ".norm.bias");
            transformer.proj_in   = get_tensor(prefix + ".proj_in.weight");
            transformer.proj_in_bias = get_tensor(prefix + ".proj_in.bias");
            transformer.proj_out  = get_tensor(prefix + ".proj_out.weight");
            transformer.proj_out_bias = get_tensor(prefix + ".proj_out.bias");

            for (int k = 0; k < depth && k < (int)transformer.attn_blocks.size(); k++) {
                auto & ab = transformer.attn_blocks[k];
                std::string tb = prefix + ".transformer_blocks." + std::to_string(k);

                ab.norm1      = get_tensor(tb + ".norm1.weight");
                ab.norm1_bias = get_tensor(tb + ".norm1.bias");
                ab.norm2      = get_tensor(tb + ".norm2.weight");
                ab.norm2_bias = get_tensor(tb + ".norm2.bias");
                ab.norm3      = get_tensor(tb + ".norm3.weight");
                ab.norm3_bias = get_tensor(tb + ".norm3.bias");

                ab.self_attn_to_q      = get_tensor(tb + ".attn1.to_q.weight");
                ab.self_attn_to_q_bias = get_tensor(tb + ".attn1.to_q.bias");
                ab.self_attn_to_k      = get_tensor(tb + ".attn1.to_k.weight");
                ab.self_attn_to_k_bias = get_tensor(tb + ".attn1.to_k.bias");
                ab.self_attn_to_v      = get_tensor(tb + ".attn1.to_v.weight");
                ab.self_attn_to_v_bias = get_tensor(tb + ".attn1.to_v.bias");
                ab.self_attn_to_out      = get_tensor(tb + ".attn1.to_out.0.weight");
                ab.self_attn_to_out_bias = get_tensor(tb + ".attn1.to_out.0.bias");

                ab.cross_attn_to_q      = get_tensor(tb + ".attn2.to_q.weight");
                ab.cross_attn_to_q_bias = get_tensor(tb + ".attn2.to_q.bias");
                ab.cross_attn_to_k      = get_tensor(tb + ".attn2.to_k.weight");
                ab.cross_attn_to_k_bias = get_tensor(tb + ".attn2.to_k.bias");
                ab.cross_attn_to_v      = get_tensor(tb + ".attn2.to_v.weight");
                ab.cross_attn_to_v_bias = get_tensor(tb + ".attn2.to_v.bias");
                ab.cross_attn_to_out      = get_tensor(tb + ".attn2.to_out.0.weight");
                ab.cross_attn_to_out_bias = get_tensor(tb + ".attn2.to_out.0.bias");

                ab.ffn_linear1      = get_tensor(tb + ".ff.net.0.proj.weight");
                ab.ffn_linear1_bias = get_tensor(tb + ".ff.net.0.proj.bias");
                ab.ffn_linear2      = get_tensor(tb + ".ff.net.2.weight");
                ab.ffn_linear2_bias = get_tensor(tb + ".ff.net.2.bias");
            }
        };

        // Helper: load resnet from diffusers-style GGUF names
        auto load_resnet_diffusers = [&](unet_resnet_block & r, const std::string & prefix) {
            r.norm1      = get_tensor(prefix + ".norm1.weight");
            r.norm1_bias = get_tensor(prefix + ".norm1.bias");
            r.conv1      = get_tensor(prefix + ".conv1.weight");
            r.conv1_bias = get_tensor(prefix + ".conv1.bias");
            r.time_emb_proj      = get_tensor(prefix + ".time_emb_proj.linear.weight");
            r.time_emb_proj_bias = get_tensor(prefix + ".time_emb_proj.linear.bias");
            // Also try direct naming
            if (!r.time_emb_proj) {
                r.time_emb_proj      = get_tensor(prefix + ".time_emb_proj.weight");
                r.time_emb_proj_bias = get_tensor(prefix + ".time_emb_proj.bias");
            }
            r.norm2      = get_tensor(prefix + ".norm2.weight");
            r.norm2_bias = get_tensor(prefix + ".norm2.bias");
            r.conv2      = get_tensor(prefix + ".conv2.weight");
            r.conv2_bias = get_tensor(prefix + ".conv2.bias");
            r.conv_shortcut      = get_tensor(prefix + ".conv_shortcut.weight");
            r.conv_shortcut_bias = get_tensor(prefix + ".conv_shortcut.bias");
        };

        // Override time embedding with diffusers-style names (if SD1.5 names didn't work)
        if (!ctx->time_embed.linear1) {
            ctx->time_embed.linear1 = get_tensor("diffusion.unet.time_embedding.linear_1.weight");
            ctx->time_embed.linear1_bias = get_tensor("diffusion.unet.time_embedding.linear_1.bias");
            ctx->time_embed.linear2 = get_tensor("diffusion.unet.time_embedding.linear_2.weight");
            ctx->time_embed.linear2_bias = get_tensor("diffusion.unet.time_embedding.linear_2.bias");
        }

        // Load transformer_in (temporal input transformer)
        load_temp_attn(ctx->transformer_in, "diffusion.unet.transformer_in");

        // Load down blocks with ModelScope diffusers-style naming
        for (int i = 0; i < params.n_down_blocks; i++) {
            auto & db = ctx->down_blocks[i];
            std::string bp = "diffusion.unet.down_blocks." + std::to_string(i);

            for (int j = 0; j < params.num_res_blocks; j++) {
                // Resnets (override if SD1.5 names didn't load)
                if (!db.resnets[j].norm1) {
                    load_resnet_diffusers(db.resnets[j], bp + ".resnets." + std::to_string(j));
                }

                // Temporal convs
                if (j < (int)db.temp_convs.size()) {
                    load_temp_conv(db.temp_convs[j], bp + ".temp_convs." + std::to_string(j));
                }

                // Spatial attention (override if SD1.5 names didn't load)
                if (params.transformer_depth[i] > 0 && j < (int)db.transformers.size()) {
                    if (!db.transformers[j].norm) {
                        load_spatial_attn(db.transformers[j],
                            bp + ".attentions." + std::to_string(j), params.transformer_depth[i]);
                    }
                }

                // Temporal attention
                if (j < (int)db.temp_attentions.size()) {
                    load_temp_attn(db.temp_attentions[j], bp + ".temp_attentions." + std::to_string(j));
                }
            }

            // Downsample (override if needed)
            if (db.has_downsample && !db.downsample_conv) {
                db.downsample_conv = get_tensor(bp + ".downsamplers.0.conv.weight");
                db.downsample_conv_bias = get_tensor(bp + ".downsamplers.0.conv.bias");
            }
        }

        // Load mid block temporal layers + override spatial if needed
        {
            std::string mp = "diffusion.unet.mid_block";

            // Resnets
            if (!ctx->mid_block.resnet1.norm1) {
                load_resnet_diffusers(ctx->mid_block.resnet1, mp + ".resnets.0");
            }
            if (!ctx->mid_block.resnet2.norm1) {
                load_resnet_diffusers(ctx->mid_block.resnet2, mp + ".resnets.1");
            }

            // Temporal convs (after resnet1 and resnet2)
            if (!ctx->mid_block.temp_convs.empty()) {
                load_temp_conv(ctx->mid_block.temp_convs[0], mp + ".temp_convs.0");
            }
            if (ctx->mid_block.temp_convs.size() > 1) {
                load_temp_conv(ctx->mid_block.temp_convs[1], mp + ".temp_convs.1");
            }

            // Spatial attention (override if needed)
            if (!ctx->mid_block.transformer.norm) {
                load_spatial_attn(ctx->mid_block.transformer, mp + ".attentions.0",
                    params.transformer_depth[params.n_down_blocks - 1]);
            }

            // Temporal attention
            if (!ctx->mid_block.temp_attentions.empty()) {
                load_temp_attn(ctx->mid_block.temp_attentions[0], mp + ".temp_attentions.0");
            }
        }

        // Load up blocks temporal layers
        for (int i = 0; i < params.n_down_blocks; i++) {
            auto & ub = ctx->up_blocks[i];
            std::string bp = "diffusion.unet.up_blocks." + std::to_string(i);
            int orig_idx = params.n_down_blocks - 1 - i;

            for (int j = 0; j < params.num_res_blocks + 1; j++) {
                // Resnets
                if (!ub.resnets[j].norm1) {
                    load_resnet_diffusers(ub.resnets[j], bp + ".resnets." + std::to_string(j));
                }

                // Temporal convs
                if (j < (int)ub.temp_convs.size()) {
                    load_temp_conv(ub.temp_convs[j], bp + ".temp_convs." + std::to_string(j));
                }

                // Spatial attention
                if (params.transformer_depth[orig_idx] > 0 && j < (int)ub.transformers.size()) {
                    if (!ub.transformers[j].norm) {
                        load_spatial_attn(ub.transformers[j],
                            bp + ".attentions." + std::to_string(j), params.transformer_depth[orig_idx]);
                    }
                }

                // Temporal attention
                if (j < (int)ub.temp_attentions.size()) {
                    load_temp_attn(ub.temp_attentions[j], bp + ".temp_attentions." + std::to_string(j));
                }
            }

            // Upsample
            if (ub.has_upsample && !ub.upsample_conv) {
                ub.upsample_conv = get_tensor(bp + ".upsamplers.0.conv.weight");
                ub.upsample_conv_bias = get_tensor(bp + ".upsamplers.0.conv.bias");
            }
        }

        fprintf(stderr, "%s: loaded ModelScope temporal layers\n", __func__);
    }

    // -----------------------------------------------------------------------
    // Kandinsky 3: Load model weights
    // GGUF names from build_unet_kandinsky3_mapper()
    // -----------------------------------------------------------------------
    if (params.type == LLAMA_UNET_KANDINSKY3) {
        auto & k3 = ctx->k3;

        // Time embedding
        k3.time_emb_linear1      = get_tensor("diffusion.unet.time_embedding.linear_1.weight");
        k3.time_emb_linear1_bias = get_tensor("diffusion.unet.time_embedding.linear_1.bias");
        k3.time_emb_linear2      = get_tensor("diffusion.unet.time_embedding.linear_2.weight");
        k3.time_emb_linear2_bias = get_tensor("diffusion.unet.time_embedding.linear_2.bias");

        // Context conditioning
        k3.add_time_cond_linear1      = get_tensor("diffusion.unet.add_time_condition.linear_1.weight");
        k3.add_time_cond_linear1_bias = get_tensor("diffusion.unet.add_time_condition.linear_1.bias");
        k3.add_time_cond_linear2      = get_tensor("diffusion.unet.add_time_condition.linear_2.weight");
        k3.add_time_cond_linear2_bias = get_tensor("diffusion.unet.add_time_condition.linear_2.bias");

        // Encoder hidden projection
        k3.encoder_hid_proj      = get_tensor("diffusion.unet.encoder_hid_proj.weight");
        k3.encoder_hid_proj_bias = get_tensor("diffusion.unet.encoder_hid_proj.bias");

        // Input/output conv
        k3.conv_in      = get_tensor("diffusion.unet.conv_in.weight");
        k3.conv_in_bias = get_tensor("diffusion.unet.conv_in.bias");
        k3.conv_out      = get_tensor("diffusion.unet.conv_out.weight");
        k3.conv_out_bias = get_tensor("diffusion.unet.conv_out.bias");
        k3.norm_out      = get_tensor("diffusion.unet.conv_norm_out.weight");
        k3.norm_out_bias = get_tensor("diffusion.unet.conv_norm_out.bias");

        // Helper: load k3 resnet block
        auto load_k3_resnet = [&](k3_resnet_block & block, const std::string & prefix) {
            block.norm1      = get_tensor(prefix + ".norm1.weight");
            block.norm1_bias = get_tensor(prefix + ".norm1.bias");
            block.conv1      = get_tensor(prefix + ".conv1.weight");
            block.conv1_bias = get_tensor(prefix + ".conv1.bias");
            block.norm2      = get_tensor(prefix + ".norm2.weight");
            block.norm2_bias = get_tensor(prefix + ".norm2.bias");
            block.conv2      = get_tensor(prefix + ".conv2.weight");
            block.conv2_bias = get_tensor(prefix + ".conv2.bias");
            block.time_emb_proj      = get_tensor(prefix + ".time_emb_proj.weight");
            block.time_emb_proj_bias = get_tensor(prefix + ".time_emb_proj.bias");
            block.conv_shortcut      = get_tensor(prefix + ".conv_shortcut.weight");
            block.conv_shortcut_bias = get_tensor(prefix + ".conv_shortcut.bias");
        };

        // Helper: load k3 attention block
        auto load_k3_attn = [&](k3_attention_block & block, const std::string & prefix) {
            block.in_norm      = get_tensor(prefix + ".group_norm.weight");
            block.in_norm_bias = get_tensor(prefix + ".group_norm.bias");
            block.to_q      = get_tensor(prefix + ".to_q.weight");
            block.to_q_bias = get_tensor(prefix + ".to_q.bias");
            block.to_k      = get_tensor(prefix + ".to_k.weight");
            block.to_k_bias = get_tensor(prefix + ".to_k.bias");
            block.to_v      = get_tensor(prefix + ".to_v.weight");
            block.to_v_bias = get_tensor(prefix + ".to_v.bias");
            block.to_out      = get_tensor(prefix + ".to_out.0.weight");
            block.to_out_bias = get_tensor(prefix + ".to_out.0.bias");
        };

        // Helper: load k3 block (resnets_in + attentions + resnets_out)
        auto load_k3_block = [&](k3_block & block, const std::string & prefix, int n_layers) {
            block.resnets_in.resize(n_layers);
            block.attentions.resize(n_layers);
            block.resnets_out.resize(n_layers);
            for (int j = 0; j < n_layers; j++) {
                std::string js = std::to_string(j);
                load_k3_resnet(block.resnets_in[j], prefix + ".resnets_in." + js);
                load_k3_attn(block.attentions[j], prefix + ".attentions." + js);
                load_k3_resnet(block.resnets_out[j], prefix + ".resnets_out." + js);
            }
        };

        // Kandinsky3: block_out_channels=[384,768,1536,3072], layers_per_block=3
        int n_blocks = 4;
        int layers_per_block = params.num_res_blocks > 0 ? params.num_res_blocks : 3;

        // Down blocks
        k3.down_blocks.resize(n_blocks);
        for (int i = 0; i < n_blocks; i++) {
            std::string prefix = "diffusion.unet.down_blocks." + std::to_string(i);
            load_k3_block(k3.down_blocks[i].block, prefix, layers_per_block);
            // Last block has no downsampler
            k3.down_blocks[i].has_downsample = (i < n_blocks - 1);
            if (k3.down_blocks[i].has_downsample) {
                k3.down_blocks[i].downsample_conv      = get_tensor(prefix + ".downsample.weight");
                k3.down_blocks[i].downsample_conv_bias = get_tensor(prefix + ".downsample.bias");
            }
        }

        // Mid block
        {
            std::string prefix = "diffusion.unet.mid_block";
            load_k3_block(k3.mid_block, prefix, layers_per_block);
        }

        // Up blocks
        k3.up_blocks.resize(n_blocks);
        for (int i = 0; i < n_blocks; i++) {
            std::string prefix = "diffusion.unet.up_blocks." + std::to_string(i);
            load_k3_block(k3.up_blocks[i].block, prefix, layers_per_block);
            // First block has no upsampler
            k3.up_blocks[i].has_upsample = (i > 0);
            if (k3.up_blocks[i].has_upsample) {
                k3.up_blocks[i].upsample_conv      = get_tensor(prefix + ".upsample.weight");
                k3.up_blocks[i].upsample_conv_bias = get_tensor(prefix + ".upsample.bias");
            }
        }

        fprintf(stderr, "%s: loaded Kandinsky 3 model weights\n", __func__);
    }

    // -----------------------------------------------------------------------
    // DeepFloyd IF: Load model weights
    // GGUF names from build_unet_if_mapper()
    // -----------------------------------------------------------------------
    if (params.type == LLAMA_UNET_IF_STAGE1 ||
        params.type == LLAMA_UNET_IF_STAGE2 ||
        params.type == LLAMA_UNET_IF_STAGE3) {
        auto & model = ctx->deepfloyd;

        // Time embedding
        model.time_emb_linear1      = get_tensor("diffusion.unet.time_embedding.linear_1.weight");
        model.time_emb_linear1_bias = get_tensor("diffusion.unet.time_embedding.linear_1.bias");
        model.time_emb_linear2      = get_tensor("diffusion.unet.time_embedding.linear_2.weight");
        model.time_emb_linear2_bias = get_tensor("diffusion.unet.time_embedding.linear_2.bias");

        // Input/output conv
        model.conv_in      = get_tensor("diffusion.unet.conv_in.weight");
        model.conv_in_bias = get_tensor("diffusion.unet.conv_in.bias");
        model.conv_out      = get_tensor("diffusion.unet.conv_out.weight");
        model.conv_out_bias = get_tensor("diffusion.unet.conv_out.bias");
        model.norm_out      = get_tensor("diffusion.unet.conv_norm_out.weight");
        model.norm_out_bias = get_tensor("diffusion.unet.conv_norm_out.bias");

        // Helper: load IF resnet
        auto load_if_resnet = [&](if_resnet_block & block, const std::string & prefix) {
            block.norm1      = get_tensor(prefix + ".norm1.weight");
            block.norm1_bias = get_tensor(prefix + ".norm1.bias");
            block.conv1      = get_tensor(prefix + ".conv1.weight");
            block.conv1_bias = get_tensor(prefix + ".conv1.bias");
            block.norm2      = get_tensor(prefix + ".norm2.weight");
            block.norm2_bias = get_tensor(prefix + ".norm2.bias");
            block.conv2      = get_tensor(prefix + ".conv2.weight");
            block.conv2_bias = get_tensor(prefix + ".conv2.bias");
            block.time_emb_proj      = get_tensor(prefix + ".time_emb_proj.linear.weight");
            block.time_emb_proj_bias = get_tensor(prefix + ".time_emb_proj.linear.bias");
            block.conv_shortcut      = get_tensor(prefix + ".conv_shortcut.weight");
            block.conv_shortcut_bias = get_tensor(prefix + ".conv_shortcut.bias");
        };

        // Helper: load IF SimpleCrossAttn
        auto load_if_attn = [&](if_simple_cross_attn & block, const std::string & prefix) {
            block.norm      = get_tensor(prefix + ".norm.weight");
            block.norm_bias = get_tensor(prefix + ".norm.bias");
            block.to_q      = get_tensor(prefix + ".to_q.weight");
            block.to_q_bias = get_tensor(prefix + ".to_q.bias");
            block.to_kv      = get_tensor(prefix + ".to_kv.weight");
            block.to_kv_bias = get_tensor(prefix + ".to_kv.bias");
            block.to_out      = get_tensor(prefix + ".to_out.weight");
            block.to_out_bias = get_tensor(prefix + ".to_out.bias");
        };

        // Down blocks
        int n_blocks = params.n_down_blocks;
        model.down_blocks.resize(n_blocks);
        for (int i = 0; i < n_blocks; i++) {
            std::string prefix = "diffusion.unet.down_blocks." + std::to_string(i);
            int n_res = params.num_res_blocks;
            model.down_blocks[i].resnets.resize(n_res);
            model.down_blocks[i].attentions.resize(n_res);
            for (int j = 0; j < n_res; j++) {
                load_if_resnet(model.down_blocks[i].resnets[j],
                    prefix + ".resnets." + std::to_string(j));
                load_if_attn(model.down_blocks[i].attentions[j],
                    prefix + ".attentions." + std::to_string(j));
            }
            model.down_blocks[i].has_downsample = (i < n_blocks - 1);
            if (model.down_blocks[i].has_downsample) {
                model.down_blocks[i].downsample_conv      = get_tensor(prefix + ".downsamplers.0.conv.weight");
                model.down_blocks[i].downsample_conv_bias = get_tensor(prefix + ".downsamplers.0.conv.bias");
            }
        }

        // Mid block
        {
            std::string prefix = "diffusion.unet.mid_block";
            int n_res_mid = params.num_res_blocks;
            model.mid_block.resnets.resize(n_res_mid);
            model.mid_block.attentions.resize(n_res_mid);
            for (int j = 0; j < n_res_mid; j++) {
                load_if_resnet(model.mid_block.resnets[j],
                    prefix + ".resnets." + std::to_string(j));
                load_if_attn(model.mid_block.attentions[j],
                    prefix + ".attentions." + std::to_string(j));
            }
        }

        // Up blocks
        model.up_blocks.resize(n_blocks);
        for (int i = 0; i < n_blocks; i++) {
            std::string prefix = "diffusion.unet.up_blocks." + std::to_string(i);
            int n_res = params.num_res_blocks + 1;  // One extra for skip concatenation
            model.up_blocks[i].resnets.resize(n_res);
            model.up_blocks[i].attentions.resize(n_res);
            for (int j = 0; j < n_res; j++) {
                load_if_resnet(model.up_blocks[i].resnets[j],
                    prefix + ".resnets." + std::to_string(j));
                load_if_attn(model.up_blocks[i].attentions[j],
                    prefix + ".attentions." + std::to_string(j));
            }
            // The IF up path walks up_blocks from high index to low index, so
            // the high-index blocks are the low-resolution (upsampling) ones.
            // up_blocks is stored in down-pass order, so the high-index blocks
            // are the low-resolution ones the reverse up pass upsamples first.
            model.up_blocks[i].has_upsample = (i > 0);
            if (model.up_blocks[i].has_upsample) {
                model.up_blocks[i].upsample_conv      = get_tensor(prefix + ".upsamplers.0.conv.weight");
                model.up_blocks[i].upsample_conv_bias = get_tensor(prefix + ".upsamplers.0.conv.bias");
            }
        }

        fprintf(stderr, "%s: loaded DeepFloyd IF (%s) model weights\n",
                __func__, llama_unet_type_name(params.type));
    }

    // -----------------------------------------------------------------------
    // Stable Cascade Stage C: Load model weights
    // GGUF names from build_unet_cascade_c_mapper()
    // -----------------------------------------------------------------------
    if (params.type == LLAMA_UNET_CASCADE_C ||
        params.type == LLAMA_UNET_CASCADE_B) {
        auto & model = ctx->cascade;
        std::string cascade_prefix = (params.type == LLAMA_UNET_CASCADE_C)
            ? "diffusion.unet.cascade_c" : "diffusion.unet.cascade_b";

        // Timestep embedding
        model.r_embed_linear1      = get_tensor(cascade_prefix + ".r_embed.linear1.weight");
        model.r_embed_linear1_bias = get_tensor(cascade_prefix + ".r_embed.linear1.bias");
        model.r_embed_linear2      = get_tensor(cascade_prefix + ".r_embed.linear2.weight");
        model.r_embed_linear2_bias = get_tensor(cascade_prefix + ".r_embed.linear2.bias");

        // CLIP mappers (Stage C)
        if (params.type == LLAMA_UNET_CASCADE_C) {
            model.clip_txt_mapper      = get_tensor(cascade_prefix + ".clip_mapper.weight");
            model.clip_txt_mapper_bias = get_tensor(cascade_prefix + ".clip_mapper.bias");
        }

        // Embedding
        model.embedding_conv      = get_tensor(cascade_prefix + ".embedding.0.weight");
        model.embedding_conv_bias = get_tensor(cascade_prefix + ".embedding.0.bias");
        model.embedding_norm      = get_tensor(cascade_prefix + ".embedding.1.weight");
        model.embedding_norm_bias = get_tensor(cascade_prefix + ".embedding.1.bias");

        // Output clf
        model.clf_norm      = get_tensor(cascade_prefix + ".clf.0.weight");
        model.clf_norm_bias = get_tensor(cascade_prefix + ".clf.0.bias");
        model.clf_conv      = get_tensor(cascade_prefix + ".clf.1.weight");
        model.clf_conv_bias = get_tensor(cascade_prefix + ".clf.1.bias");

        // Helper: load cascade level from a flat list of blocks
        // Cascade blocks are stored as down_blocks.{level}.{block_idx}.{type_specific}
        // The block types are interleaved: C (res), T (timestep), A (attn), F (ff)
        auto load_cascade_level = [&](cascade_level & level, const std::string & prefix, int n_blocks) {
            // Each "block" in the level can be one of: ResBlock, TimestepBlock, AttnBlock, FeedForwardBlock
            // We scan for tensors to determine the types present
            for (int bi = 0; bi < n_blocks; bi++) {
                std::string bp = prefix + "." + std::to_string(bi);
                // Try to detect block type by checking which tensors exist
                if (get_tensor(bp + ".depthwise.weight") != nullptr) {
                    // ResBlock
                    cascade_res_block rb = {};
                    rb.depthwise_conv      = get_tensor(bp + ".depthwise.weight");
                    rb.depthwise_conv_bias = get_tensor(bp + ".depthwise.bias");
                    rb.channelwise_norm      = get_tensor(bp + ".channelwise.0.weight");
                    rb.channelwise_norm_bias = get_tensor(bp + ".channelwise.0.bias");
                    rb.channelwise_linear1      = get_tensor(bp + ".channelwise.2.weight");
                    rb.channelwise_linear1_bias = get_tensor(bp + ".channelwise.2.bias");
                    rb.grn_gamma = get_tensor(bp + ".channelwise.4.gamma");
                    rb.grn_beta  = get_tensor(bp + ".channelwise.4.beta");
                    rb.channelwise_linear2      = get_tensor(bp + ".channelwise.5.weight");
                    rb.channelwise_linear2_bias = get_tensor(bp + ".channelwise.5.bias");
                    level.res_blocks.push_back(rb);
                } else if (get_tensor(bp + ".mapper.1.weight") != nullptr) {
                    // TimestepBlock (has mapper.0=SiLU, mapper.1=Linear)
                    cascade_timestep_block tb = {};
                    tb.mapper_linear      = get_tensor(bp + ".mapper.1.weight");
                    tb.mapper_linear_bias = get_tensor(bp + ".mapper.1.bias");
                    level.timestep_blocks.push_back(tb);
                } else if (get_tensor(bp + ".to_q.weight") != nullptr) {
                    // AttnBlock
                    cascade_attn_block ab = {};
                    ab.norm      = get_tensor(bp + ".norm.weight");
                    ab.norm_bias = get_tensor(bp + ".norm.bias");
                    ab.to_q      = get_tensor(bp + ".to_q.weight");
                    ab.to_q_bias = get_tensor(bp + ".to_q.bias");
                    ab.to_k      = get_tensor(bp + ".to_k.weight");
                    ab.to_k_bias = get_tensor(bp + ".to_k.bias");
                    ab.to_v      = get_tensor(bp + ".to_v.weight");
                    ab.to_v_bias = get_tensor(bp + ".to_v.bias");
                    ab.to_out      = get_tensor(bp + ".to_out.weight");
                    ab.to_out_bias = get_tensor(bp + ".to_out.bias");
                    ab.kv_mapper_linear      = get_tensor(bp + ".kv_mapper.1.weight");
                    ab.kv_mapper_linear_bias = get_tensor(bp + ".kv_mapper.1.bias");
                    level.attn_blocks.push_back(ab);
                } else if (get_tensor(bp + ".0.weight") != nullptr) {
                    // FeedForwardBlock (has 0=LN, 2=Linear, 4=GRN, 5=Linear)
                    cascade_ff_block fb = {};
                    fb.norm      = get_tensor(bp + ".0.weight");
                    fb.norm_bias = get_tensor(bp + ".0.bias");
                    fb.linear1      = get_tensor(bp + ".2.weight");
                    fb.linear1_bias = get_tensor(bp + ".2.bias");
                    fb.grn_gamma = get_tensor(bp + ".4.gamma");
                    fb.grn_beta  = get_tensor(bp + ".4.beta");
                    fb.linear2      = get_tensor(bp + ".5.weight");
                    fb.linear2_bias = get_tensor(bp + ".5.bias");
                    level.ff_blocks.push_back(fb);
                }
            }
        };

        // Stage C has 2 levels with different block counts
        // c_hidden=[2048,2048], nhead=[32,32], blocks=[[8,24],[24,8]]
        // That's: down_level[0]=8+24=32 blocks, down_level[1]=24+8=32 blocks
        // For now, scan up to 64 blocks per level (auto-detect by checking tensors)
        int max_blocks_per_level = 64;

        // Down levels
        int n_down_levels = 2;  // Stage C has 2 resolution levels
        model.down_levels.resize(n_down_levels);
        model.down_scaler_conv.resize(n_down_levels - 1);
        model.down_scaler_conv_bias.resize(n_down_levels - 1);
        for (int i = 0; i < n_down_levels; i++) {
            load_cascade_level(model.down_levels[i],
                cascade_prefix + ".down_blocks." + std::to_string(i), max_blocks_per_level);
            if (i < n_down_levels - 1) {
                model.down_scaler_conv[i]      = get_tensor(cascade_prefix + ".down_downscalers." + std::to_string(i) + ".weight");
                model.down_scaler_conv_bias[i] = get_tensor(cascade_prefix + ".down_downscalers." + std::to_string(i) + ".bias");
            }
        }

        // Up levels
        model.up_levels.resize(n_down_levels);
        model.up_scaler_conv.resize(n_down_levels - 1);
        model.up_scaler_conv_bias.resize(n_down_levels - 1);
        for (int i = 0; i < n_down_levels; i++) {
            load_cascade_level(model.up_levels[i],
                cascade_prefix + ".up_blocks." + std::to_string(i), max_blocks_per_level);
            if (i < n_down_levels - 1) {
                model.up_scaler_conv[i]      = get_tensor(cascade_prefix + ".up_upscalers." + std::to_string(i) + ".weight");
                model.up_scaler_conv_bias[i] = get_tensor(cascade_prefix + ".up_upscalers." + std::to_string(i) + ".bias");
            }
        }

        fprintf(stderr, "%s: loaded Stable Cascade (%s) model weights\n",
                __func__, llama_unet_type_name(params.type));
    }

    // Initialize backend (CPU for now)
    ctx->backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!ctx->backend) {
        fprintf(stderr, "%s: failed to initialize backend\n", __func__);
        gguf_free(ctx_gguf);
        ggml_free(ctx_meta);
        llama_unet_free(ctx);
        return nullptr;
    }

    // Allocate buffer for tensors
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(ctx->backend);
    ctx->buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx->ctx_weights, buft);
    if (!ctx->buffer) {
        fprintf(stderr, "%s: failed to allocate tensor buffer\n", __func__);
        gguf_free(ctx_gguf);
        ggml_free(ctx_meta);
        llama_unet_free(ctx);
        return nullptr;
    }

    // Load tensor data from file
    std::ifstream fin(model_path, std::ios::binary);
    if (!fin) {
        fprintf(stderr, "%s: failed to open file for reading\n", __func__);
        gguf_free(ctx_gguf);
        ggml_free(ctx_meta);
        llama_unet_free(ctx);
        return nullptr;
    }

    std::vector<uint8_t> read_buf;
    int loaded_count = 0;
    uint64_t total_params = 0;

    for (const auto & entry : tensors_to_load) {
        const std::string & tensor_name = entry.first;
        struct ggml_tensor * tensor = entry.second;
        auto it = tensor_offsets.find(tensor_name);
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
        total_params += ggml_nelements(tensor);
    }

    ctx->n_params = total_params;
    fprintf(stderr, "%s: loaded %d tensors (%.2fM params) from GGUF file\n",
            __func__, loaded_count, total_params / 1e6);

    // Cleanup
    gguf_free(ctx_gguf);
    ggml_free(ctx_meta);

    return ctx;
}

void llama_unet_free(struct llama_unet_ctx * ctx) {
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
// Step caching
//

void llama_unet_cache_init(
    struct llama_unet_ctx * ctx,
    int total_steps,
    int cache_interval,
    float start_ratio,
    float end_ratio
) {
    if (!ctx) return;

    ctx->step_cache.active = true;
    ctx->step_cache.interval = cache_interval > 0 ? cache_interval : 2;
    ctx->step_cache.start_ratio = start_ratio;
    ctx->step_cache.end_ratio = end_ratio;
    ctx->step_cache.total_steps = total_steps;
    ctx->step_cache.cached_output.clear();
    ctx->step_cache.has_cached_output = false;
    memset(ctx->step_cache.output_ne, 0, sizeof(ctx->step_cache.output_ne));
}

bool llama_unet_cache_should_skip(const struct llama_unet_ctx * ctx, int step) {
    if (!ctx || !ctx->step_cache.active) return false;

    int total = ctx->step_cache.total_steps;
    if (total <= 0) return false;

    float ratio = (float)step / (float)total;

    if (ratio < ctx->step_cache.start_ratio || ratio >= ctx->step_cache.end_ratio) {
        return false;
    }

    if (!ctx->step_cache.has_cached_output) {
        return false;
    }

    return (step % ctx->step_cache.interval) != 0;
}

void llama_unet_cache_reset(struct llama_unet_ctx * ctx) {
    if (!ctx) return;

    ctx->step_cache.active = false;
    ctx->step_cache.cached_output.clear();
    ctx->step_cache.has_cached_output = false;
}

struct ggml_tensor * llama_unet_forward_cached(
    struct llama_unet_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * latent,
    const struct ggml_tensor * timestep,
    const struct ggml_tensor * text_embed,
    const struct ggml_tensor * pooled_embed,
    const struct ggml_tensor * additional_cond,
    int step
) {
    if (!ctx || !gctx || !latent) return nullptr;

    // Check if this step should use cached output
    if (llama_unet_cache_should_skip(ctx, step)) {
        struct ggml_tensor * result = ggml_new_tensor_4d(gctx, GGML_TYPE_F32,
            ctx->step_cache.output_ne[0], ctx->step_cache.output_ne[1],
            ctx->step_cache.output_ne[2], ctx->step_cache.output_ne[3]);
        memcpy(result->data, ctx->step_cache.cached_output.data(),
            ctx->step_cache.cached_output.size() * sizeof(float));
        return result;
    }

    // Full step: compute normally
    struct ggml_tensor * result = llama_unet_forward(
        ctx, gctx, latent, timestep, text_embed, pooled_embed, additional_cond);

    if (result && ctx->step_cache.active) {
        int64_t n = ggml_nelements(result);
        ctx->step_cache.cached_output.resize(n);
        memcpy(ctx->step_cache.cached_output.data(), result->data, n * sizeof(float));
        ctx->step_cache.output_ne[0] = result->ne[0];
        ctx->step_cache.output_ne[1] = result->ne[1];
        ctx->step_cache.output_ne[2] = result->ne[2];
        ctx->step_cache.output_ne[3] = result->ne[3] > 0 ? result->ne[3] : 1;
        ctx->step_cache.has_cached_output = true;
    }

    return result;
}

int llama_unet_get_num_tensors(const struct llama_unet_ctx * ctx) {
    if (!ctx) return 0;
    return (int)ctx->tensors.size();
}

void llama_unet_get_all_tensors(
    const struct llama_unet_ctx * ctx,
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
