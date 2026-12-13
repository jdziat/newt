// Llama DiT/MMDiT Denoiser Implementation
//
// Implements the Diffusion Transformer (DiT) and Multimodal DiT (MMDiT) architectures
// for FLUX and Stable Diffusion 3 models.
//
// Architecture reference:
// - DiT: "Scalable Diffusion Models with Transformers" (Peebles & Xie, 2022)
// - FLUX: Black Forest Labs, 12B parameter flow matching model
// - SD3: Stability AI, MMDiT with joint text-image attention
//
// References:
// - https://arxiv.org/abs/2212.09748 (DiT paper)
// - https://blackforestlabs.ai/flux-1/
// - https://stability.ai/stable-diffusion-3

#include "llama-dit.h"
#include "llama-dit-internal.h"
#include "llama-qwen21-layout.h"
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
#include <random>
#include <regex>
#include <unordered_map>

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267) // possible loss of data
#endif

//
// Constants
//

static constexpr float DIT_EPS = 1e-6f;
static constexpr float DIT_ROPE_THETA = 10000.0f;
static constexpr int DIT_LATENT_SCALE = 8;  // Spatial compression factor (VAE)

// Debug flags (controlled by environment variables)
static const bool dit_debug = (getenv("LLAMA_DEBUG_DIT") != nullptr);
static const bool dit_stats_debug = (getenv("LLAMA_DEBUG_DIT_STATS") != nullptr);

// Qwen-Image RoPE configuration
// axes_dims_rope = (16, 56, 56) splits head_dim=128 across (frame, height, width)
static constexpr int QWEN_ROPE_AXES_DIMS[3] = {16, 56, 56};
static constexpr float QWEN_ROPE_THETA = 10000.0f;
static constexpr bool QWEN_ROPE_SCALE = true;  // Bidirectional/centered positioning

// Wan RoPE configuration
// h_dim = w_dim = 2 * (head_dim // 6) = 42, t_dim = head_dim - h_dim - w_dim = 44
// Total: 44 + 42 + 42 = 128 = head_dim
static constexpr int WAN_ROPE_AXES_DIMS[3] = {44, 42, 42};
static constexpr float WAN_ROPE_THETA = 10000.0f;

// HunyuanVideo RoPE configuration
// axes_dims = (16, 56, 56) splits head_dim=128 across (T, H, W)
// theta=256.0 (much smaller than FLUX's 10000, different frequency distribution)
static constexpr int HUNYUAN_ROPE_AXES_DIMS[3] = {16, 56, 56};
static constexpr float HUNYUAN_ROPE_THETA = 256.0f;

// Hunyuan-DiT RoPE configuration (2D factored, head_dim=88)
// axes_dims = (0, 44, 44) — no temporal axis, half head_dim per spatial axis
// theta=10000 (standard), scale_rope=false
static constexpr int HUNYUAN_DIT_ROPE_AXES_DIMS[3] = {0, 44, 44};
static constexpr float HUNYUAN_DIT_ROPE_THETA = 10000.0f;
// LTX Video: head_dim=64, split: T=16, H=24, W=24 (16+24+24=64)
static constexpr int LTX_ROPE_AXES_DIMS[3] = {16, 24, 24};
static constexpr float LTX_ROPE_THETA = 10000.0f;
// Lumina 2.0: head_dim=96, split: T=32, H=32, W=32 (32+32+32=96)
static constexpr int LUMINA2_ROPE_AXES_DIMS[3] = {32, 32, 32};
static constexpr float LUMINA2_ROPE_THETA = 10000.0f;
// Z-Image (Lumina-Image 2.0 compatible): head_dim=128, split: T=32, H=48, W=48 (32+48+48=128)
static constexpr int Z_IMAGE_ROPE_AXES_DIMS[3] = {32, 48, 48};
static constexpr float Z_IMAGE_ROPE_THETA = 256.0f;
// Krea-2-Turbo: head_dim=128, split: T=32, H=48, W=48 (32+48+48=128), theta=1000.
// Same axis split as Z-Image but a different theta AND a different position scheme:
// text rows sit at (0,0,0) (identity rotation), image rows at (0, h, w) row-major.
static constexpr int KREA2_ROPE_AXES_DIMS[3] = {32, 48, 48};
static constexpr float KREA2_ROPE_THETA = 1000.0f;
// FLUX.1: head_dim=128, split: T=16, H=56, W=56 (16+56+56=128)
static constexpr int FLUX_ROPE_AXES_DIMS[3] = {16, 56, 56};
static constexpr float FLUX_ROPE_THETA = 10000.0f;
// FLUX.2 Klein: head_dim=128, 4 axes: T=32, H=32, W=32, L=32 (32+32+32+32=128)
static constexpr int KLEIN_ROPE_AXES_DIMS[4] = {32, 32, 32, 32};
static constexpr float KLEIN_ROPE_THETA = 2000.0f;

//
// DiT weight tensors
//

// AdaLN modulation block - produces scale, shift, gate for each layer
struct dit_adaln_block {
    struct ggml_tensor * silu_linear;       // Linear after SiLU
    struct ggml_tensor * silu_linear_bias;
};

// Single attention block weights
struct dit_attention_block {
    // QKV projections
    struct ggml_tensor * to_q;
    struct ggml_tensor * to_k;
    struct ggml_tensor * to_v;
    struct ggml_tensor * to_q_bias;
    struct ggml_tensor * to_k_bias;
    struct ggml_tensor * to_v_bias;

    // QK normalization (optional, used in FLUX)
    struct ggml_tensor * q_norm;
    struct ggml_tensor * k_norm;
    struct ggml_tensor * q_norm_bias;  // LayerNorm bias (AuraFlow)
    struct ggml_tensor * k_norm_bias;  // LayerNorm bias (AuraFlow)

    // Output projection
    struct ggml_tensor * to_out;
    struct ggml_tensor * to_out_bias;
};

// MLP block (GELU/GEGLU/SwiGLU activation)
struct dit_mlp_block {
    struct ggml_tensor * fc1;
    struct ggml_tensor * fc1_bias;
    struct ggml_tensor * fc1_gate;       // SwiGLU gate projection (AuraFlow)
    struct ggml_tensor * fc1_gate_bias;  // SwiGLU gate bias (AuraFlow)
    struct ggml_tensor * fc2;
    struct ggml_tensor * fc2_bias;
};

// FLUX double block - joint text-image attention
struct dit_double_block {
    // Image stream
    struct ggml_tensor * img_norm1;           // Pre-attention norm
    dit_attention_block img_attn;              // Self-attention
    struct ggml_tensor * img_norm2;           // Pre-MLP norm
    dit_mlp_block img_mlp;                     // Feedforward

    // Text stream
    struct ggml_tensor * txt_norm1;           // Pre-attention norm
    dit_attention_block txt_attn;              // Self-attention (shared KV with image)
    struct ggml_tensor * txt_norm2;           // Pre-MLP norm
    dit_mlp_block txt_mlp;                     // Feedforward

    // AdaLN modulation (produces scale/shift/gate for both streams)
    dit_adaln_block adaln;         // Image stream modulation (img_mod)
    dit_adaln_block txt_adaln;     // Text stream modulation (txt_mod, HunyuanVideo)
};

// FLUX single block - image-only self-attention
struct dit_single_block {
    struct ggml_tensor * norm;                // Pre-attention norm
    dit_attention_block attn;                  // Self-attention
    dit_mlp_block mlp;                         // Feedforward (GELU gate style for FLUX)

    // AdaLN modulation
    dit_adaln_block adaln;
};

// SD3 MMDiT block - multimodal joint attention
struct dit_mmdit_block {
    // Pre-attention norms
    struct ggml_tensor * norm1_img;
    struct ggml_tensor * norm1_txt;

    // Attention (joint over concatenated img+txt)
    dit_attention_block attn;

    // Pre-MLP norms
    struct ggml_tensor * norm2_img;
    struct ggml_tensor * norm2_txt;

    // Separate MLPs for img and txt
    dit_mlp_block mlp_img;
    dit_mlp_block mlp_txt;

    // AdaLN modulation
    dit_adaln_block adaln;
};

// Chroma distilled guidance layer (replaces per-block modulation)
struct dit_chroma_approx {
    struct ggml_tensor * in_proj;         // [input_dim, 5120]
    struct ggml_tensor * in_proj_bias;
    struct ggml_tensor * out_proj;        // [5120, hidden_size]
    struct ggml_tensor * out_proj_bias;

    // MLP layers (typically 5)
    struct {
        struct ggml_tensor * linear1;
        struct ggml_tensor * linear1_bias;
        struct ggml_tensor * linear2;
        struct ggml_tensor * linear2_bias;
        struct ggml_tensor * norm;        // RMSNorm weight
    } layers[5];

    int n_layers;                         // Number of MLP layers
};

// Z-Image joint transformer block (single-stream with GQA)
struct dit_z_image_block {
    // Normalization
    struct ggml_tensor * norm1;           // Pre-attention RMSNorm
    struct ggml_tensor * norm2;           // Pre-MLP RMSNorm

    // Attention (GQA with separate num_kv_heads)
    struct ggml_tensor * q_proj;
    struct ggml_tensor * q_proj_bias;
    struct ggml_tensor * k_proj;
    struct ggml_tensor * k_proj_bias;
    struct ggml_tensor * v_proj;
    struct ggml_tensor * v_proj_bias;
    struct ggml_tensor * out_proj;
    struct ggml_tensor * out_proj_bias;
    struct ggml_tensor * norm_q;          // QK norm for queries
    struct ggml_tensor * norm_k;          // QK norm for keys

    // MLP
    dit_mlp_block mlp;

    // AdaLN modulation
    dit_adaln_block adaln;
};

// (dit_krea2_block struct lives in llama-dit-internal.h so tests can bite
//  the block builder in isolation — see dit_build_krea2_block below.)

// Z-Image model specific embeddings
struct dit_z_image_embed {
    struct ggml_tensor * cap_norm;        // RMSNorm for captions (cap_embedder.0)
    struct ggml_tensor * cap_proj;        // Linear for captions (cap_embedder.1)
    struct ggml_tensor * cap_proj_bias;
    struct ggml_tensor * cap_pad_token;   // [hidden_size] padding token for text
    struct ggml_tensor * x_pad_token;     // [hidden_size] padding token for image
};

// Cross-attention DiT block (Wan 2.1/2.2, reusable for PixArt, Hunyuan-DiT, LTX)
// Architecture per block:
//   1. Self-attention with 3D RoPE (Q,K,V from image patches)
//   2. Cross-attention to text (Q from image, K/V from text, no RoPE)
//   3. FFN with SiLU gating
//   4. AdaLN-Zero modulation: 9 params (3 x shift/scale/gate)
struct dit_cross_attn_block {
    // Pre-self-attention normalization
    struct ggml_tensor * norm1;
    dit_attention_block self_attn;      // Self-attention (Q,K,V from image)

    // Pre-cross-attention normalization
    struct ggml_tensor * norm2;
    dit_attention_block cross_attn;     // Cross-attention (Q from image, K/V from text)

    // Pre-FFN normalization
    struct ggml_tensor * norm3;
    dit_mlp_block mlp;                  // Feedforward (SiLU gated)

    // AdaLN modulation (produces 9 params: 3 x shift/scale/gate for generic cross-attn DiT)
    dit_adaln_block adaln;

    // Wan-specific: per-block static modulation scale [1, 6, hidden]
    // Used as: t_mod * static_modulation -> 6 modulation params (shift/scale/gate for self-attn + FFN)
    struct ggml_tensor * static_modulation;

    // LayerNorm bias for norm3 (Wan uses LayerNorm with bias, not RMSNorm)
    struct ggml_tensor * norm3_bias;

    // OpenSora STDiT: temporal self-attention (factored spatial-temporal attention)
    dit_attention_block attn_temp;          // Temporal self-attention (fused QKV)
    struct ggml_tensor * norm_temp;         // Pre-temporal-attention LayerNorm weight (may be nullptr)

    // Latte: per-block timestep embedder (optional, alternative to scale_shift_table)
    // Used when blocks have their own AdaLayerNormSingle (norm1.emb.timestep_embedder)
    struct ggml_tensor * per_block_t_mlp1;       // norm1.emb.timestep_embedder.linear_1.weight
    struct ggml_tensor * per_block_t_mlp1_bias;
    struct ggml_tensor * per_block_t_mlp2;       // norm1.emb.timestep_embedder.linear_2.weight
    struct ggml_tensor * per_block_t_mlp2_bias;
    struct ggml_tensor * per_block_adaln;        // norm1.linear.weight (→ 6*hidden)
    struct ggml_tensor * per_block_adaln_bias;

    // Skip connection (Hunyuan-DiT decoder blocks only)
    struct ggml_tensor * skip_norm;         // LayerNorm weight [2*hidden]
    struct ggml_tensor * skip_norm_bias;    // LayerNorm bias [2*hidden]
    struct ggml_tensor * skip_linear;       // Linear weight [hidden, 2*hidden]
    struct ggml_tensor * skip_linear_bias;  // Linear bias [hidden]
};

// Patch embedding weights
struct dit_patch_embed {
    struct ggml_tensor * proj;                // [patch_size*patch_size*in_channels, hidden_size]
    struct ggml_tensor * proj_bias;
};

// Timestep/conditioning embedding
struct dit_time_embed {
    struct ggml_tensor * mlp1;
    struct ggml_tensor * mlp1_bias;
    struct ggml_tensor * mlp2;
    struct ggml_tensor * mlp2_bias;
};

// Text embedding projection (if context_dim != hidden_size)
struct dit_text_embed {
    struct ggml_tensor * proj;
    struct ggml_tensor * proj_bias;
    struct ggml_tensor * proj2;        // Second MLP layer (optional, Wan: text_embedding.2)
    struct ggml_tensor * proj2_bias;
    struct ggml_tensor * norm;      // Text normalization (RMSNorm weight, e.g. txt_norm.weight)
};

// Guidance embedding (FLUX)
struct dit_guidance_embed {
    struct ggml_tensor * mlp1;
    struct ggml_tensor * mlp1_bias;
    struct ggml_tensor * mlp2;
    struct ggml_tensor * mlp2_bias;
};

// Token refiner block (HunyuanVideo: 2 self-attention blocks for text refinement)
struct dit_token_refiner_block {
    struct ggml_tensor * norm1;        // Pre-attn LayerNorm
    dit_attention_block self_attn;     // Bidirectional self-attention
    struct ggml_tensor * norm2;        // Pre-MLP LayerNorm
    dit_mlp_block mlp;                 // Feedforward (GELU tanh)
    dit_adaln_block adaln;             // AdaLN from timestep
};

// Token refiner (HunyuanVideo: converts causal MLLM text to bidirectional)
struct dit_token_refiner {
    struct ggml_tensor * input_proj;
    struct ggml_tensor * input_proj_bias;
    dit_time_embed t_embed;            // Refiner timestep embedding
    std::vector<dit_token_refiner_block> blocks;
    struct ggml_tensor * output_norm;
    struct ggml_tensor * output_proj;
    struct ggml_tensor * output_proj_bias;
};

// Lumina 2.0 block (single-stream joint self-attention with GQA + sandwich norm)
// Used for context_refiner (no modulation), noise_refiner (with modulation), main layers (with modulation)
struct dit_lumina2_block {
    // Sandwich norm: norm before + after attention, before + after FFN
    struct ggml_tensor * norm1;              // Pre-attention RMSNorm (inside LuminaRMSNormZero for modulated blocks)
    struct ggml_tensor * norm2;              // Post-attention RMSNorm (attention_norm2)
    struct ggml_tensor * ffn_norm1;          // Pre-FFN RMSNorm
    struct ggml_tensor * ffn_norm2;          // Post-FFN RMSNorm

    // GQA attention: 24 Q heads, 8 KV heads, head_dim=96
    struct ggml_tensor * to_q;               // [n_heads * head_dim, hidden] (nullptr if fused_qkv used)
    struct ggml_tensor * to_k;               // [n_kv_heads * head_dim, hidden] (nullptr if fused_qkv used)
    struct ggml_tensor * to_v;               // [n_kv_heads * head_dim, hidden] (nullptr if fused_qkv used)
    struct ggml_tensor * fused_qkv;          // [3 * n_heads * head_dim, hidden] fused QKV (nullptr if separate)
    struct ggml_tensor * to_out;             // [hidden, n_heads * head_dim]
    struct ggml_tensor * norm_q;             // QK norm [head_dim] per-head RMSNorm
    struct ggml_tensor * norm_k;             // QK norm [head_dim] per-head RMSNorm

    // SwiGLU FFN: gate(x) = SiLU(w1(x)) * w3(x), out = w2(gate(x))
    struct ggml_tensor * ffn_w1;             // [inner_dim, hidden] (gate projection)
    struct ggml_tensor * ffn_w2;             // [hidden, inner_dim] (down projection)
    struct ggml_tensor * ffn_w3;             // [inner_dim, hidden] (up projection)

    // AdaLN modulation: SiLU → Linear → 4 params (scale_msa, gate_msa, scale_mlp, gate_mlp)
    // Only present in modulated blocks (noise_refiner + main layers), nullptr for context_refiner
    struct ggml_tensor * adaln_linear;       // [4*hidden, min(hidden,1024)]
    struct ggml_tensor * adaln_linear_bias;  // [4*hidden]
};

// Mochi asymmetric joint block (visual=3072, text=1536, shared attention space=3072)
// Per block: mod_x→4 chunks, mod_y→4 chunks (or 1 for last block)
// Joint attention: concatenated Q/K/V from both streams
// Separate SwiGLU MLPs per stream, tanh-gated residuals
struct dit_mochi_block {
    // Modulation: MochiRMSNormZero
    struct ggml_tensor * mod_x;            // [4*3072, 3072] (scale_msa, gate_msa, scale_mlp, gate_mlp)
    struct ggml_tensor * mod_x_bias;
    struct ggml_tensor * mod_y;            // [4*1536, 3072] (blocks 0-46) or [1536, 3072] (block 47)
    struct ggml_tensor * mod_y_bias;

    // RMSNorm weights for pre-attention normalization
    struct ggml_tensor * norm_x;           // [3072] visual RMSNorm
    struct ggml_tensor * norm_y;           // [1536] text RMSNorm

    // Asymmetric attention (fused QKV or separate Q/K/V)
    struct ggml_tensor * qkv_x;            // [9216, 3072] fused visual QKV (square), nullptr if separate
    struct ggml_tensor * qkv_y;            // [9216, 1536] fused text QKV (NON-SQUARE!), nullptr if separate
    // Separate Q/K/V (used when fused qkv_x/qkv_y are nullptr)
    struct ggml_tensor * q_x;              // [3072, 3072] visual Q
    struct ggml_tensor * k_x;              // [3072, 3072] visual K
    struct ggml_tensor * v_x;              // [3072, 3072] visual V
    struct ggml_tensor * q_y;              // [3072, 1536] text Q
    struct ggml_tensor * k_y;              // [3072, 1536] text K
    struct ggml_tensor * v_y;              // [3072, 1536] text V
    struct ggml_tensor * q_norm_x;         // [128] per-head RMSNorm
    struct ggml_tensor * k_norm_x;         // [128]
    struct ggml_tensor * q_norm_y;         // [128]
    struct ggml_tensor * k_norm_y;         // [128]
    struct ggml_tensor * proj_x;           // [3072, 3072] visual output (square)
    struct ggml_tensor * proj_x_bias;
    struct ggml_tensor * proj_y;           // [1536, 3072] text output (NON-SQUARE!) (nullptr for block 47)
    struct ggml_tensor * proj_y_bias;

    // Separate SwiGLU MLPs
    struct ggml_tensor * mlp_x_w1;         // [24576, 3072] (gate+proj combined)
    struct ggml_tensor * mlp_x_w2;         // [3072, 12288] (down projection)
    struct ggml_tensor * mlp_y_w1;         // [12288, 1536] (blocks 0-46 only, nullptr for block 47)
    struct ggml_tensor * mlp_y_w2;         // [1536, 6144]  (blocks 0-46 only, nullptr for block 47)

    bool update_y;                          // false for last block (block 47)
};

// Mochi attention pooler (T5 features → pooled conditioning vector)
struct dit_mochi_attn_pool {
    struct ggml_tensor * to_q;             // [4096, 4096] (query from learnable)
    struct ggml_tensor * to_q_bias;
    struct ggml_tensor * to_kv;            // [8192, 4096] (key+value from T5 features)
    struct ggml_tensor * to_kv_bias;
    struct ggml_tensor * to_out;           // [3072, 4096] (output to conditioning dim)
    struct ggml_tensor * to_out_bias;
};

// Sana GLUMBConv FFN weights (Conv2d-based MLP with depthwise convolution)
struct dit_glumbconv {
    struct ggml_tensor * conv_up_w;     // [expand*2, hidden, 1, 1] pointwise up-projection
    struct ggml_tensor * conv_up_b;
    struct ggml_tensor * conv_dw_w;     // [expand*2, 1, 3, 3] depthwise 3x3 conv (groups=C)
    struct ggml_tensor * conv_dw_b;
    struct ggml_tensor * conv_down_w;   // [hidden, expand, 1, 1] pointwise down (after GLU halved)
};

// Sana transformer block (linear attention + softmax cross-attention + GLUMBConv)
struct dit_sana_block {
    // Self-attention (linear attention with ReLU kernel)
    struct ggml_tensor * attn1_q_w;    // [hidden, hidden]
    struct ggml_tensor * attn1_k_w;    // [hidden, hidden]
    struct ggml_tensor * attn1_v_w;    // [hidden, hidden]
    struct ggml_tensor * attn1_out_w;  // [hidden, hidden]
    struct ggml_tensor * attn1_out_b;
    struct ggml_tensor * attn1_norm_q; // [hidden] (Sana 1.5+ QK norm, nullable)
    struct ggml_tensor * attn1_norm_k; // [hidden] (Sana 1.5+ QK norm, nullable)

    // Cross-attention (standard softmax, different head count/dim)
    struct ggml_tensor * attn2_q_w;    // [cross_dim, hidden]
    struct ggml_tensor * attn2_q_b;
    struct ggml_tensor * attn2_k_w;    // [cross_dim, hidden]
    struct ggml_tensor * attn2_k_b;
    struct ggml_tensor * attn2_v_w;    // [cross_dim, hidden]
    struct ggml_tensor * attn2_v_b;
    struct ggml_tensor * attn2_out_w;  // [hidden, cross_dim]
    struct ggml_tensor * attn2_out_b;
    struct ggml_tensor * attn2_norm_q; // [cross_dim] (Sana 1.5+ QK norm, nullable)
    struct ggml_tensor * attn2_norm_k; // [cross_dim] (Sana 1.5+ QK norm, nullable)

    // GLUMBConv FFN
    dit_glumbconv ff;

    // Per-block adaLN-single modulation [6, hidden]
    struct ggml_tensor * scale_shift_table;
};

// Final output projection
struct dit_output_proj {
    struct ggml_tensor * norm;                // Final LayerNorm
    struct ggml_tensor * proj;                // [hidden_size, patch_size*patch_size*out_channels]
    struct ggml_tensor * proj_bias;

    // AdaLN for final layer
    dit_adaln_block adaln;
};

// Qwen-Image-2.1 is a distinct single-stream transformer.  Its two LayerNorms
// are parameterless; the only per-block tensors are attention and SwiGLU MLP.
struct dit_qwen21_block {
    dit_attention_block attn;
    struct ggml_tensor * mlp_gate_up; // fused [hidden, 2 * intermediate]
    struct ggml_tensor * mlp_gate;    // unfused gate projection
    struct ggml_tensor * mlp_up;      // unfused up projection
    struct ggml_tensor * mlp_out;
};

struct dit_qwen21_embed {
    struct ggml_tensor * text_norm;
    struct ggml_tensor * text_in;
    struct ggml_tensor * text_out;
    struct ggml_tensor * modulation;
    struct ggml_tensor * final_scale;
};

// Qwen-Image-2.1 intermediate dump: same mechanism as the Krea-2 one, keyed by
// LLAMA_QWEN21_DUMP=<dir>, restricted to one block index
// (LLAMA_QWEN21_DUMP_BLK, default 0).  The tag helper returns a tagged
// contiguous COPY (views are not safe from buffer reuse) so the parity
// harness can bisect inside the block.
static const char * dit_qwen21_dump_dir() {
    static const char * d = getenv("LLAMA_QWEN21_DUMP");
    return d;
}

static int dit_qwen21_dump_blk() {
    static int blk = -2;
    if (blk == -2) {
        const char * s = getenv("LLAMA_QWEN21_DUMP_BLK");
        blk = s ? atoi(s) : 0;
    }
    return blk;
}

static struct ggml_tensor * dit_qwen21_tag(struct ggml_context * ctx,
                                           struct ggml_tensor * t, int blk, const char * what) {
    if (!dit_qwen21_dump_dir() || !t || blk < 0) return t;
    struct ggml_tensor * c = ggml_cont(ctx, t);
    char name[GGML_MAX_NAME];
    snprintf(name, sizeof(name), "q21dbg_b%d_%s", blk, what);
    ggml_set_name(c, name);
    ggml_set_output(c);
    return c;
}

//
// Internal context structure
//

struct llama_dit_ctx {
    llama_dit_params params;

    // GGML context for weights
    struct ggml_context * ctx_weights;

    // Backend for computation
    ggml_backend_t backend;         // primary backend (GPU or CPU)
    ggml_backend_t backend_cpu;     // CPU fallback (nullptr if primary is CPU)
    ggml_backend_buffer_t buffer;

    // Transient: original latent dimensions (set by forward() for pre-patchified input)
    int64_t orig_latent_w = 0;
    int64_t orig_latent_h = 0;

    // Embeddings
    dit_patch_embed patch_embed;
    dit_time_embed time_embed;
    dit_time_embed pooled_text_embed;        // Qwen-Image: 2-layer MLP for pooled text
    dit_text_embed text_embed;              // Optional: project text to hidden_size
    dit_guidance_embed guidance_embed;       // FLUX only
    struct ggml_tensor * pooled_embed_proj;  // Project pooled text (single layer for FLUX/SD3)
    struct ggml_tensor * pooled_embed_proj_bias;

    // Position embeddings (if not using RoPE)
    struct ggml_tensor * pos_embed;

    // Register tokens (AuraFlow: 8 learned tokens prepended to text)
    struct ggml_tensor * register_tokens;

    // FLUX blocks
    std::vector<dit_double_block> double_blocks;
    std::vector<dit_single_block> single_blocks;

    // SD3 MMDiT blocks
    std::vector<dit_mmdit_block> mmdit_blocks;

    // Qwen-Image-2.1 single-stream blocks and its shared embeddings.
    dit_qwen21_embed qwen21_embed;
    std::vector<dit_qwen21_block> qwen21_blocks;
    std::vector<float> qwen21_refs;
    std::vector<int32_t> qwen21_slots;
    std::vector<llama_qwen21_grid> qwen21_grids;
    llama_qwen21_layout qwen21_layout;
    // The block-causal bias is fixed for a generation; refilling the same
    // ~50 MB F16 tensor on every step costs more than the FA kernel saves.
    std::vector<ggml_fp16_t> qwen21_fa_mask_cache;
    std::vector<float> qwen21_mask_cache;
    int64_t qwen21_mask_cached_seq = 0;
    bool qwen21_mask_cached_fa = false;

    // Chroma distilled guidance
    dit_chroma_approx chroma_approx;

    // Z-Image blocks
    dit_z_image_embed z_embed;
    std::vector<dit_z_image_block> z_refine_noise;    // noise_refiner blocks
    std::vector<dit_z_image_block> z_refine_context;  // context_refiner blocks
    std::vector<dit_z_image_block> z_layers;           // main joint layers

    // Krea-2-Turbo single-stream DiT blocks (28×)
    std::vector<dit_krea2_block> krea2_layers;

    // Krea-2-Turbo text-fusion refiner (2 layerwise + projector + 2 token blocks)
    dit_krea2_refiner krea2_refiner;

    // Krea-2-Turbo: number of REQUIRED tensors the loader could not resolve.
    // -1 until the krea2 load block has run (and for every other arch, which
    // does not track this). A krea2 load with a non-zero count is refused --
    // a partially-wired krea2 graph still produces finite, plausible-looking
    // velocity, so a warning alone cannot catch a renamed or absent tensor.
    int krea2_missing_tensors = -1;

    // Krea-2 key-padding mask over the TEXT tokens (1.0 = real token, 0.0 = PAD),
    // installed once per generation by llama_dit_krea2_set_text_mask. Empty
    // (the default) means every text token is real and no mask is built at all,
    // which keeps the unpadded layout's graph byte-identical to what it was.
    std::vector<float> krea2_text_mask;

    // Krea-2 in-context REFERENCE tokens (llama_dit_krea2_set_references).
    // `krea2_ref_patches` is the CPU-patchified [D = in_channels*p*p, n_tok]
    // block for all references concatenated in stream order (ref_1 first), in
    // the same channel-first patch ordering llama_dit_forward uses for the
    // target latent. Empty (the default) means no reference tokens exist and
    // every graph is byte-identical to the pre-Phase-F one.
    std::vector<llama_krea2_ref_grid> krea2_ref_grids;
    std::vector<float> krea2_ref_patches;
    int64_t krea2_ref_ntok = 0;

    // Cross-attention blocks (Wan video DiT, PixArt-Sigma)
    std::vector<dit_cross_attn_block> cross_attn_blocks;
    int num_frames = 1;  // Temporal dimension for 3D RoPE (1 for images, >1 for video)
    // Klein reference conditioning (see llama_dit_set_klein_ref_grids):
    // grid decomposition of a flat token sequence; grids[0] is the generated
    // latent (T=0), the rest are clean reference images (T=10,20,...).
    std::vector<llama_klein_ref_grid> klein_ref_grids;

    // Latte: temporal transformer blocks (alternating with spatial cross_attn_blocks)
    std::vector<dit_cross_attn_block> temporal_blocks;
    struct ggml_tensor * temp_pos_embed = nullptr;  // Temporal position embedding [hidden, max_frames]

    // PixArt-Sigma: AdaLN-Single (shared MLP for all blocks) + caption projection
    struct {
        struct ggml_tensor * mlp1;        // adaln_single.emb.timestep_embedder.linear_1
        struct ggml_tensor * mlp1_bias;
        struct ggml_tensor * mlp2;        // adaln_single.emb.timestep_embedder.linear_2
        struct ggml_tensor * mlp2_bias;
        struct ggml_tensor * linear;      // adaln_single.linear (project to 6*hidden)
        struct ggml_tensor * linear_bias;
    } adaln_single;

    // PixArt-Sigma: per-block learned scale_shift_table [6, hidden_size]
    // (stored in cross_attn_blocks[i].static_modulation)

    // PixArt-Sigma: output scale_shift_table [2, hidden_size] (final AdaLN modulation)
    struct ggml_tensor * output_scale_shift_table;

    // PixArt-Sigma: caption projection (T5 4096 → hidden_size)
    struct {
        struct ggml_tensor * proj;        // caption_projection.linear_1
        struct ggml_tensor * proj_bias;
        struct ggml_tensor * proj2;       // caption_projection.linear_2
        struct ggml_tensor * proj2_bias;
    } caption_proj;

    // HunyuanVideo: token refiner (converts causal MLLM text to bidirectional)
    dit_token_refiner token_refiner;

    // Lumina 2.0: context refiner (text-only, no modulation) + noise refiner (image-only, with modulation)
    std::vector<dit_lumina2_block> lumina2_context_refiner;
    std::vector<dit_lumina2_block> lumina2_noise_refiner;
    std::vector<dit_lumina2_block> lumina2_layers;  // 26 main joint blocks

    // Lumina 2.0: caption embedder (RMSNorm + Linear)
    struct {
        struct ggml_tensor * norm;           // RMSNorm [2304]
        struct ggml_tensor * proj;           // Linear [2304, 2304]
        struct ggml_tensor * proj_bias;
    } lumina2_cap_embed;

    // Mochi: asymmetric joint blocks + embeddings
    std::vector<dit_mochi_block> mochi_blocks;
    dit_mochi_attn_pool mochi_attn_pool;
    struct ggml_tensor * mochi_t5_yproj;       // [1536, 4096] T5→text_dim projection
    struct ggml_tensor * mochi_t5_yproj_bias;
    struct ggml_tensor * mochi_pos_frequencies; // [3, 24, 64] learned 3D RoPE frequencies

    // Sana blocks (linear attention + cross-attention + GLUMBConv)
    std::vector<dit_sana_block> sana_blocks;

    // Wan-specific: time projection (SiLU → Linear → 6*hidden modulation params)
    struct {
        struct ggml_tensor * weight;
        struct ggml_tensor * bias;
    } time_projection;

    // Wan-specific: static modulation for output/head [1, 2, hidden]
    struct ggml_tensor * output_static_modulation;

    // OpenSora STDiT: spatial modulation MLP (SiLU → Linear → 6*hidden)
    struct {
        struct ggml_tensor * weight;       // t_block.1.weight
        struct ggml_tensor * bias;         // t_block.1.bias
    } t_block;

    // OpenSora STDiT: temporal modulation MLP (SiLU → Linear → 3*hidden)
    struct {
        struct ggml_tensor * weight;       // t_block_temp.1.weight
        struct ggml_tensor * bias;         // t_block_temp.1.bias
    } t_block_temp;

    // Hunyuan-DiT: T5 text projection MLP (mT5-XL 2048 → 1024)
    struct {
        struct ggml_tensor * mlp1;        // mlp_t5.0.weight [8192, 2048]
        struct ggml_tensor * mlp1_bias;   // mlp_t5.0.bias [8192]
        struct ggml_tensor * mlp2;        // mlp_t5.2.weight [1024, 8192]
        struct ggml_tensor * mlp2_bias;   // mlp_t5.2.bias [1024]
    } t5_mlp;

    // Hunyuan-DiT: learnable padding for text embeddings [333, 1024]
    struct ggml_tensor * text_embedding_padding = nullptr;

    // Hunyuan-DiT: attention pooler for T5 features → 1024-dim vector
    struct {
        struct ggml_tensor * positional_embedding;  // [257, 2048]
        struct ggml_tensor * q_proj;      // [2048, 2048]
        struct ggml_tensor * q_proj_bias;
        struct ggml_tensor * k_proj;      // [2048, 2048]
        struct ggml_tensor * k_proj_bias;
        struct ggml_tensor * v_proj;      // [2048, 2048]
        struct ggml_tensor * v_proj_bias;
        struct ggml_tensor * c_proj;      // [1024, 2048]
        struct ggml_tensor * c_proj_bias;
    } text_pooler;

    // Hunyuan-DiT: extra embedder MLP (pooled text → timestep conditioning)
    struct {
        struct ggml_tensor * mlp1;        // extra_embedder.0 [hidden*4, extra_dim]
        struct ggml_tensor * mlp1_bias;
        struct ggml_tensor * mlp2;        // extra_embedder.2 [hidden, hidden*4]
        struct ggml_tensor * mlp2_bias;
    } extra_embedder;

    // Output
    dit_output_proj output;

    // Tensor map for loading
    std::map<std::string, struct ggml_tensor *> tensors;

    // Computed parameter count
    uint64_t n_params;

    // Step cache state (easycache)
    struct {
        bool active;                      // Whether caching is enabled
        int interval;                     // Full step every N steps
        float start_ratio;                // Start caching after this fraction
        float end_ratio;                  // Stop caching after this fraction
        int total_steps;                  // Total steps in generation

        // Cached forward pass output
        std::vector<float> cached_output; // Previous full-step output
        int64_t output_ne[4];             // Output tensor shape [W, H, C, B]
        bool has_cached_output;           // Whether cache is populated
    } step_cache;

    // Flash attention support (auto-detected from backend)
    bool use_flash_attn;

    // NPU backend for MUL_MAT offload (nullptr if unavailable)
    ggml_backend_t backend_npu;

    // Persistent graph cache: reuses allocator + graph across forward passes
    // The graph structure depends only on tensor shapes (not timestep values),
    // so the same graph can be reused for all denoising steps at the same resolution.
    struct {
        struct ggml_context * graph_ctx;   // Graph context (owns tensor descriptors)
        struct ggml_cgraph * graph;        // Computation graph
        ggml_gallocr_t galloc;             // Graph allocator (single-backend, no splits)
        ggml_backend_sched_t sched;        // Multi-backend scheduler (NPU+CPU path)
        bool use_sched;                    // true = use sched (NPU), false = use galloc
        // Cached tensor pointers (avoids O(n) ggml_graph_get_tensor searches)
        struct ggml_tensor * lat;          // "latent_input"
        struct ggml_tensor * ts;           // "timestep_input"
        struct ggml_tensor * te;           // "text_embed_input"
        struct ggml_tensor * pe;           // "pooled_embed_input" (may be nullptr)
        struct ggml_tensor * gu;           // "guidance_input" (may be nullptr)
        struct ggml_tensor * output;       // "output"
        struct ggml_tensor * rope_img_cos; // RoPE tables (may be nullptr)
        struct ggml_tensor * rope_img_sin;
        struct ggml_tensor * rope_txt_cos;
        struct ggml_tensor * rope_txt_sin;
        // PixArt-Sigma: 2D sinusoidal position embeddings (computed at runtime)
        struct ggml_tensor * pixart_sincos_pe; // "pixart_sincos_pos_embed" (may be nullptr)
        // Edit mode extra inputs
        struct ggml_tensor * ref_lat;      // "ref_latent_input" (may be nullptr)
        struct ggml_tensor * ref_ts;       // "ref_timestep_input" (may be nullptr)
        // Shape key for cache invalidation
        int64_t lat_ne[4];                 // Latent shape [W, H, C, batch]
        int64_t te_ne[3];                  // Text embed shape [dim, seq, batch]
        int64_t ref_ne[3];                 // Ref latent shape (edit mode; all 0 for normal)
        bool valid;
    } graph_cache;

    // ── Trainable LoRA pairs (llama_dit_krea2_lora_create) ────────────
    // Keyed by the BASE weight tensor pointer; dit_mm() consults this on every
    // adaptable matmul. Empty on a normal inference context, which is what
    // keeps the inference graph node-for-node unchanged.
    std::unordered_map<const struct ggml_tensor *, dit_lora_pair> lora_pairs;
    // Target order, ascending by GGUF tensor name -- the stable order
    // llama_dit_krea2_lora_params and _save emit.
    std::vector<std::pair<std::string, const struct ggml_tensor *>> lora_order;
    struct ggml_context   * lora_ctx   = nullptr;
    ggml_backend_buffer_t   lora_buf   = nullptr;
    int                     lora_rank  = 0;
    float                   lora_alpha = 0.0f;
};

// See the contract in src/llama-dit-internal.h.
static bool dit_lora_use_fused() {
    static const bool v = [] {
        const char * e = getenv("LLAMA_KREA2_LORA_FUSED");
        return e && e[0] && e[0] != '0';
    }();
    return v;
}

struct ggml_tensor * dit_mm(
    struct ggml_context * ctx,
    const struct llama_dit_ctx * dit_ctx,
    struct ggml_tensor * W,
    struct ggml_tensor * x
) {
    if (!dit_ctx || !W || dit_ctx->lora_pairs.empty()) {
        return ggml_mul_mat(ctx, W, x);
    }
    auto it = dit_ctx->lora_pairs.find(W);
    if (it == dit_ctx->lora_pairs.end() && W->view_src) {
        it = dit_ctx->lora_pairs.find(W->view_src);
    }
    if (it == dit_ctx->lora_pairs.end()) {
        return ggml_mul_mat(ctx, W, x);
    }
    const dit_lora_pair & lp = it->second;
    if (!lp.a || !lp.b) {
        return ggml_mul_mat(ctx, W, x);
    }
    return dit_mm_lora(ctx, W, x, lp.a, lp.b, lp.scale, dit_lora_use_fused());
}

struct ggml_tensor * dit_mm_lora(
    struct ggml_context * ctx,
    struct ggml_tensor * W,
    struct ggml_tensor * x,
    struct ggml_tensor * a,
    struct ggml_tensor * b,
    float scale,
    bool use_fused
) {
    // The fused op constructs a 2-D result and its kernels assume packed
    // matrices. Refiner layerwise inputs carry a third (text-token) axis;
    // preserve it, and any weight broadcast axes, with ordinary matmuls.
    const auto packed_matrix = [](const struct ggml_tensor * t) {
        return t->ne[2] == 1 && t->ne[3] == 1 && ggml_is_contiguous(t);
    };
    if (use_fused && packed_matrix(W) && packed_matrix(x) &&
        packed_matrix(a) && packed_matrix(b)) {
        return ggml_mul_mat_lora(ctx, W, x, a, b, scale);
    }
    // ggml_mul_mat(W[in,out], x[in,seq]) -> [out,seq], so with a [in,rank] and
    // b [rank,out] the low-rank branch is a@x -> [rank,seq], b@that -> [out,seq].
    struct ggml_tensor * base = ggml_mul_mat(ctx, W, x);
    struct ggml_tensor * h    = ggml_mul_mat(ctx, a, x);
    struct ggml_tensor * d    = ggml_mul_mat(ctx, b, h);
    return ggml_add(ctx, base, ggml_scale(ctx, d, scale));
}

//
// Default parameters
//

struct llama_dit_params llama_dit_default_params(enum llama_dit_type type) {
    struct llama_dit_params params = {};

    params.type = type;
    params.backend_pref = LLAMA_DIT_BACKEND_AUTO;  // explicit; zero-init already gives this
    params.norm_eps = DIT_EPS;
    params.mlp_ratio = 4;
    params.mlp_dropout = 0.0f;
    params.rope_theta = DIT_ROPE_THETA;

    switch (type) {
        case LLAMA_DIT_FLUX_DEV:
        case LLAMA_DIT_FLUX_SCHNELL:
            // FLUX.1 architecture
            params.hidden_size = 3072;
            params.num_heads = 24;
            params.head_dim = params.hidden_size / params.num_heads;  // 128

            params.num_double_blocks = 19;
            params.num_single_blocks = 38;
            params.num_mmdit_blocks = 0;

            params.in_channels = 16;
            params.out_channels = 16;
            params.patch_size = 2;

            params.context_dim = 4096;        // T5-XXL
            params.pooled_dim = 768;          // CLIP

            params.use_rope = true;
            params.max_seq_len = 4096;
            params.qk_norm = true;

            params.guidance_embed = (type == LLAMA_DIT_FLUX_DEV);
            params.guidance_embed_dim = 256;

            params.joint_attention = false;   // FLUX uses double/single block structure
            break;

        case LLAMA_DIT_SD3_MEDIUM:
            // SD3 Medium architecture (2B params)
            params.hidden_size = 1536;
            params.num_heads = 24;
            params.head_dim = params.hidden_size / params.num_heads;  // 64

            params.num_double_blocks = 24;  // MMDiT blocks loaded as double_blocks
            params.num_single_blocks = 0;
            params.num_mmdit_blocks = 0;

            params.in_channels = 16;
            params.out_channels = 16;
            params.patch_size = 2;

            params.context_dim = 4096;        // T5 + CLIP pooled
            params.pooled_dim = 2048;         // Pooled projection

            params.use_rope = true;
            params.max_seq_len = 4096;
            params.qk_norm = true;            // QK-norm for training stability

            params.guidance_embed = false;
            params.guidance_embed_dim = 0;

            params.joint_attention = true;    // MMDiT style joint attention
            break;

        case LLAMA_DIT_SD3_LARGE:
            // SD3 Large architecture (8B params)
            params.hidden_size = 2048;
            params.num_heads = 32;
            params.head_dim = params.hidden_size / params.num_heads;  // 64

            params.num_double_blocks = 38;  // MMDiT blocks loaded as double_blocks
            params.num_single_blocks = 0;
            params.num_mmdit_blocks = 0;

            params.in_channels = 16;
            params.out_channels = 16;
            params.patch_size = 2;

            params.context_dim = 4096;
            params.pooled_dim = 2048;

            params.use_rope = true;
            params.max_seq_len = 4096;
            params.qk_norm = true;            // QK-norm for training stability

            params.guidance_embed = false;
            params.guidance_embed_dim = 0;

            params.joint_attention = true;    // MMDiT style joint attention
            break;

        case LLAMA_DIT_FLUX2_DEV:
            // FLUX.2 Dev architecture (improved FLUX)
            params.hidden_size = 3072;
            params.num_heads = 24;
            params.head_dim = params.hidden_size / params.num_heads;  // 128

            params.num_double_blocks = 19;
            params.num_single_blocks = 38;
            params.num_mmdit_blocks = 0;

            params.in_channels = 16;
            params.out_channels = 16;
            params.patch_size = 2;

            params.context_dim = 4096;        // T5-XXL
            params.pooled_dim = 768;          // CLIP

            params.use_rope = true;
            params.max_seq_len = 4096;
            params.qk_norm = true;

            params.guidance_embed = true;     // FLUX.2 Dev uses guidance embedding
            params.guidance_embed_dim = 256;

            params.joint_attention = false;   // FLUX uses double/single block structure
            break;

        case LLAMA_DIT_FLUX2_KLEIN:
            // FLUX.2 Klein architecture (9B: hidden=4096, 4B: hidden=3072)
            // Uses shared modulation, Qwen3 text encoder, 32-ch VAE with batch norm
            params.hidden_size = 4096;        // 9B variant (4B uses 3072)
            params.num_heads = 32;            // 9B variant (4B uses 24)
            params.head_dim = 128;            // Same across variants

            params.num_double_blocks = 8;     // 9B variant (4B uses 5)
            params.num_single_blocks = 24;    // 9B variant (4B uses 20)
            params.num_mmdit_blocks = 0;

            params.in_channels = 128;         // 32 VAE channels × 2×2 packing
            params.out_channels = 128;
            params.patch_size = 1;            // No additional patchification

            params.context_dim = 12288;       // Qwen3-8B last 3 layers: 4096×3
            params.pooled_dim = 0;            // No pooled text embedding

            params.use_rope = true;
            params.max_seq_len = 4096;
            params.qk_norm = true;

            params.guidance_embed = false;    // Klein has no guidance embedding
            params.guidance_embed_dim = 256;

            params.joint_attention = false;   // FLUX uses double/single block structure
            break;

        case LLAMA_DIT_FLUX_KONTEXT:
            // FLUX Kontext architecture (image editing with conditioning)
            params.hidden_size = 3072;
            params.num_heads = 24;
            params.head_dim = params.hidden_size / params.num_heads;  // 128

            params.num_double_blocks = 19;
            params.num_single_blocks = 38;
            params.num_mmdit_blocks = 0;

            params.in_channels = 16;          // Standard latent channels
            params.out_channels = 16;
            params.patch_size = 2;

            params.context_dim = 4096;        // T5-XXL
            params.pooled_dim = 768;          // CLIP

            params.use_rope = true;
            params.max_seq_len = 4096;
            params.qk_norm = true;

            params.guidance_embed = true;     // Kontext uses guidance for editing control
            params.guidance_embed_dim = 256;

            params.joint_attention = false;   // FLUX uses double/single block structure
            break;

        case LLAMA_DIT_QWEN_IMAGE:
        case LLAMA_DIT_QWEN_IMAGE_EDIT:
            // Qwen-Image architecture (20B params, 60 MMDiT blocks)
            // Similar to FLUX but with all joint attention blocks
            params.hidden_size = 3072;
            params.num_heads = 24;
            params.head_dim = params.hidden_size / params.num_heads;  // 128

            params.num_double_blocks = 0;     // Qwen-Image uses unified MMDiT blocks
            params.num_single_blocks = 0;
            params.num_mmdit_blocks = 60;     // 60 joint attention blocks

            params.in_channels = 16;          // FLUX-style 16 latent channels
            params.out_channels = 16;         // 16 * patch_size^2 = 64
            params.patch_size = 2;            // 2x2 patches

            params.context_dim = 3072;        // Text embedding matches hidden size
            params.pooled_dim = 3072;         // Pooled conditioning

            params.use_rope = true;
            params.max_seq_len = 4096;
            params.qk_norm = true;            // QK normalization enabled

            params.guidance_embed = false;    // Uses CFG rather than guidance embedding
            params.guidance_embed_dim = 0;

            params.joint_attention = true;    // MMDiT style joint attention throughout
            break;

        case LLAMA_DIT_QWEN_IMAGE_21:
            // Qwen-Image-2.1: single-stream 7B DiT.
            // keeping the architectural defaults here lets model metadata and
            // memory planning identify the model correctly in the meantime.
            params.hidden_size = 4096;
            params.num_heads = 32;
            params.head_dim = 128;
            params.num_double_blocks = 0;
            params.num_single_blocks = 0;
            params.num_mmdit_blocks = 32;
            params.in_channels = 64;
            params.out_channels = 64;
            params.patch_size = 1;
            params.context_dim = 4096;
            params.pooled_dim = 0;
            params.use_rope = true;
            params.max_seq_len = 8192;
            params.qk_norm = true;
            params.guidance_embed = false;
            params.guidance_embed_dim = 0;
            params.joint_attention = true;
            break;

        case LLAMA_DIT_CHROMA:
            // Chroma architecture (8.9B, FLUX-like with distilled guidance)
            params.hidden_size = 3072;
            params.num_heads = 24;
            params.head_dim = params.hidden_size / params.num_heads;  // 128

            params.num_double_blocks = 19;
            params.num_single_blocks = 38;
            params.num_mmdit_blocks = 0;

            params.in_channels = 16;
            params.out_channels = 16;
            params.patch_size = 2;

            params.context_dim = 4096;   // T5-XXL
            params.pooled_dim = 0;       // Chroma has no pooled text embedding

            params.use_rope = true;
            params.max_seq_len = 4096;
            params.qk_norm = true;

            params.guidance_embed = false;  // Uses distilled guidance instead
            params.guidance_embed_dim = 0;
            params.joint_attention = false;

            params.chroma_approx_layers = 5;
            params.chroma_use_t5_mask = true;
            params.chroma_use_dit_mask = false;
            break;

        case LLAMA_DIT_Z_IMAGE:
            // Z-Image architecture (6.15B, S3-DiT single-stream)
            params.hidden_size = 3840;
            params.num_heads = 30;
            params.head_dim = 128;

            params.num_double_blocks = 0;
            params.num_single_blocks = 0;
            params.num_mmdit_blocks = 30;  // 30 main joint layers

            params.in_channels = 16;
            params.out_channels = 16;
            params.patch_size = 2;

            params.context_dim = 2560;   // Qwen3-4B embedding dim (n_embd=2560)
            params.pooled_dim = 0;       // No pooled embedding

            params.use_rope = true;
            params.max_seq_len = 4096;
            params.rope_theta = 256.0f;  // Z-Image uses theta=256
            params.qk_norm = true;

            params.guidance_embed = false;
            params.guidance_embed_dim = 0;
            params.joint_attention = true;

            params.num_refine_layers = 2;
            params.num_kv_heads = 0;     // 0 = same as num_heads (MHA not GQA)
            params.rope_axes[0] = 32.0f;
            params.rope_axes[1] = 48.0f;
            params.rope_axes[2] = 48.0f;
            params.ffn_multiplier_num = 8;
            params.ffn_multiplier_den = 3;
            break;

        case LLAMA_DIT_KREA2:
            // Krea-2-Turbo (12.9B single-stream MMDiT, GQA 48:12, text-fusion refiner)
            params.hidden_size = 6144;
            params.num_heads = 48;
            params.num_kv_heads = 12;    // GQA 4:1 (48 query : 12 KV heads)
            params.head_dim = 128;       // 6144 / 48

            params.num_double_blocks = 0;
            params.num_single_blocks = 0;
            params.num_mmdit_blocks = 28;

            params.in_channels = 16;
            params.out_channels = 16;
            params.patch_size = 2;

            params.context_dim = 2560;   // encoder/refiner output dim; txtmlp projects it to 6144
            params.pooled_dim = 0;

            params.use_rope = true;
            params.max_seq_len = 4096;
            params.rope_theta = 1000.0f; // Krea-2 uses theta=1000
            params.qk_norm = true;

            params.guidance_embed = false;
            params.guidance_embed_dim = 0;
            params.joint_attention = true;

            params.num_refine_layers = 0;  // Z-Image concept; unused for Krea-2

            // Two-stage text-fusion refiner (see ## Refiner Fusion in the arch-facts note)
            params.refiner_layerwise_layers = 2;
            params.refiner_token_layers     = 2;
            params.refiner_taps             = 12;
            params.refiner_heads            = 20;
            params.refiner_kv_heads         = 20;   // full MHA
            params.refiner_dim              = 2560;
            params.refiner_ffn_hidden       = 6912;

            params.ffn_multiplier_num = 8;   // SwiGLU hidden = 8/3 * 6144 = 16384
            params.ffn_multiplier_den = 3;
            params.norm_eps = 1e-5f;         // Krea-2 config norm_eps (house default is 1e-6)
            params.rope_axes[0] = 32.0f;     // (frame,H,W) split summing to head_dim 128 —
            params.rope_axes[1] = 48.0f;     // identical to Z-Image. Confirmed in Task 1 note ## 3-Axis RoPE.
            params.rope_axes[2] = 48.0f;
            break;

        case LLAMA_DIT_WAN:
            // Wan 2.1/2.2 architecture (40-layer cross-attention DiT for video)
            // 40 blocks, hidden 5120, 40 heads, head_dim 128, FFN 13824
            // T5-XXL cross-attention per block, AdaLN-Zero, 3D RoPE
            params.hidden_size = 5120;
            params.num_heads = 40;
            params.head_dim = 128;

            params.num_double_blocks = 0;
            params.num_single_blocks = 0;
            params.num_mmdit_blocks = 40;  // Cross-attention blocks

            params.in_channels = 16;      // Wan VAE: 16 latent channels
            params.out_channels = 16;
            params.patch_size = 2;         // 2x2 spatial patches

            params.context_dim = 4096;     // T5-XXL embeddings
            params.pooled_dim = 0;         // No pooled embedding

            params.use_rope = true;
            params.max_seq_len = 4096;
            params.qk_norm = true;

            params.guidance_embed = false;
            params.guidance_embed_dim = 0;
            params.joint_attention = false; // Cross-attention, not joint
            break;

        case LLAMA_DIT_HUNYUAN_VIDEO:
            // HunyuanVideo 1.0 architecture (13B, FLUX-like dual+single stream for video)
            // 20 double + 40 single blocks, hidden 3072, 24 heads, head_dim 128
            // 3D RoPE (T,H,W) with theta=256, QKV bias, token refiner
            params.hidden_size = 3072;
            params.num_heads = 24;
            params.head_dim = 128;

            params.num_double_blocks = 20;
            params.num_single_blocks = 40;
            params.num_mmdit_blocks = 0;

            params.in_channels = 16;
            params.out_channels = 16;
            params.patch_size = 2;        // spatial only (temporal patch=1)

            params.context_dim = 4096;    // LLaVA-Llama-3-8B text dim
            params.pooled_dim = 768;      // CLIP-L pooled

            params.use_rope = true;
            params.max_seq_len = 4096;
            params.rope_theta = 256.0f;   // HunyuanVideo uses theta=256 (not 10000)
            params.qk_norm = true;

            params.guidance_embed = true;
            params.guidance_embed_dim = 256;
            params.joint_attention = false; // Uses FLUX-style double/single, not SD3 MMDiT
            break;

        case LLAMA_DIT_HUNYUAN_DIT:
            // Hunyuan-DiT architecture (1.5B, 40-block encoder-decoder cross-attention DiT)
            // 40 blocks (20 encoder + 20 decoder with skip connections), hidden 1408, 16 heads, head_dim 88
            // Dual text encoder: bilingual CLIP (1024d) + mT5-XL (2048d projected to 1024)
            // Per-block additive shift modulation, 2D RoPE, QK norm, GELU FFN
            // SDXL VAE (4 latent channels), v-prediction
            params.hidden_size = 1408;
            params.num_heads = 16;
            params.head_dim = 88;

            params.num_double_blocks = 0;
            params.num_single_blocks = 0;
            params.num_mmdit_blocks = 40;

            params.in_channels = 4;       // SDXL VAE latent channels
            params.out_channels = 8;      // 4 mean + 4 variance (learn_sigma=True)
            params.patch_size = 2;

            params.context_dim = 1024;    // Text embedding dim (CLIP + projected mT5)
            params.pooled_dim = 0;        // Pooled text is added to timestep internally

            params.use_rope = true;       // 2D RoPE (factored, theta=10000)
            params.max_seq_len = 4096;
            params.rope_theta = 10000.0f;
            params.qk_norm = true;

            params.guidance_embed = false;
            params.guidance_embed_dim = 0;
            params.joint_attention = false;
            break;

        case LLAMA_DIT_LTX_VIDEO:
            // LTX Video v1 architecture (2B, 28-block cross-attention DiT for video)
            // 28 blocks, hidden 2048, 32 heads, head_dim 64
            // T5-XXL cross-attention (4096 → 2048 via caption projection)
            // Per-block scale_shift_table [6, hidden] AdaLN, RMSNorm throughout
            // GELU FFN, 3D RoPE (T=16, H=24, W=24), QK norm on both attns
            // 128-channel latent space (extreme 192x compression in VAE)
            params.hidden_size = 2048;
            params.num_heads = 32;
            params.head_dim = 64;

            params.num_double_blocks = 0;
            params.num_single_blocks = 0;
            params.num_mmdit_blocks = 28;

            params.in_channels = 128;     // LTX VAE latent channels
            params.out_channels = 128;    // Same as in_channels
            params.patch_size = 1;        // No patchification (VAE already compresses 192x)

            params.context_dim = 4096;    // T5-XXL (projected to hidden via caption_projection)
            params.pooled_dim = 0;        // No pooled embedding

            params.use_rope = true;       // 3D RoPE (factored, theta=10000)
            params.max_seq_len = 4096;
            params.rope_theta = 10000.0f;
            params.qk_norm = true;

            params.guidance_embed = false;
            params.guidance_embed_dim = 0;
            params.joint_attention = false;
            break;

        case LLAMA_DIT_LUMINA2:
            // Lumina-Image 2.0 architecture (2.6B, single-stream joint self-attention DiT)
            // 26 main blocks + 2 context refiner + 2 noise refiner
            // GQA: 24 query heads, 8 KV heads, head_dim=96
            // SwiGLU FFN, sandwich norm (RMSNorm before+after attn/FFN)
            // Tanh gates, proportional attention scaling
            // FLUX VAE (16-channel), Gemma-2-2B text encoder (2304 dim)
            // Flow matching with shift=6.0, reversed timestep convention
            params.hidden_size = 2304;
            params.num_heads = 24;
            params.head_dim = 96;

            params.num_double_blocks = 0;
            params.num_single_blocks = 0;
            params.num_mmdit_blocks = 26;   // 26 main joint blocks

            params.in_channels = 16;      // FLUX VAE 16-channel latent
            params.out_channels = 16;     // Same as in_channels
            params.patch_size = 2;

            params.context_dim = 2304;    // Gemma-2-2B hidden dim (matches hidden_size)
            params.pooled_dim = 0;        // No pooled embedding

            params.use_rope = true;       // 3D mRoPE (axes=[32,32,32], theta=10000)
            params.max_seq_len = 4096;
            params.rope_theta = 10000.0f;
            params.qk_norm = true;

            params.guidance_embed = false; // Traditional CFG (no guidance embedding)
            params.guidance_embed_dim = 0;
            params.joint_attention = false;

            params.num_refine_layers = 2; // 2 context refiner + 2 noise refiner blocks
            params.num_kv_heads = 8;      // GQA: 8 KV heads (3:1 ratio)
            break;

        case LLAMA_DIT_MOCHI:
            // Mochi architecture (10B, asymmetric dual-stream DiT for video)
            // 48 blocks, asymmetric: visual=3072, text=1536
            // Non-square QKV projections bridge dimensions
            // Separate SwiGLU MLPs per stream, MochiRMSNormZero modulation
            // 3D learned RoPE, T5-XXL text encoder, own 3D causal VAE
            // Flow matching with linear-quadratic sigma schedule
            params.hidden_size = 3072;
            params.num_heads = 24;
            params.head_dim = 128;

            params.num_double_blocks = 48;  // All blocks are asymmetric joint blocks
            params.num_single_blocks = 0;
            params.num_mmdit_blocks = 0;

            params.in_channels = 12;      // Mochi VAE latent channels
            params.out_channels = 12;
            params.patch_size = 2;

            params.context_dim = 4096;    // T5-XXL
            params.pooled_dim = 0;        // Uses attention pooling instead

            params.use_rope = true;       // 3D learned RoPE (pos_frequencies parameter)
            params.max_seq_len = 4096;
            params.rope_theta = 10000.0f;
            params.qk_norm = true;        // Per-head RMSNorm

            params.guidance_embed = false; // Traditional CFG
            params.guidance_embed_dim = 0;
            params.joint_attention = false;
            break;

        case LLAMA_DIT_PIXART_SIGMA:
            // PixArt-Sigma architecture (600M, 28-block cross-attention DiT)
            // 28 blocks, hidden 1152, 16 heads, head_dim 72
            // T5-XXL cross-attention, AdaLN-Single (shared MLP + per-block learned table)
            // GEGLU FFN, learned position embeddings (not RoPE)
            params.hidden_size = 1152;
            params.num_heads = 16;
            params.head_dim = 72;

            params.num_double_blocks = 0;
            params.num_single_blocks = 0;
            params.num_mmdit_blocks = 28;

            params.in_channels = 4;       // Standard SD VAE latent channels
            params.out_channels = 8;      // 4 mean + 4 variance (only mean used at inference)
            params.patch_size = 2;

            params.context_dim = 4096;    // T5-XXL
            params.pooled_dim = 0;        // No pooled embedding

            params.use_rope = false;      // Uses learned position embeddings
            params.max_seq_len = 4096;
            params.qk_norm = false;

            params.guidance_embed = false;
            params.guidance_embed_dim = 0;
            params.joint_attention = false;
            break;

        case LLAMA_DIT_SANA:
            // Sana architecture (600M-4.8B, linear attention DiT with GLUMBConv)
            // Default to 1.6B: 20 blocks, hidden 2240, 70 heads, head_dim 32
            // Linear attention (ReLU kernel) for self-attention, softmax for cross-attention
            // GLUMBConv FFN (depthwise conv provides implicit positional encoding)
            // DC-AE VAE with 32x compression, 32 latent channels
            // Gemma-2-2B text encoder (hidden 2304)
            params.hidden_size = 2240;
            params.num_heads = 70;
            params.head_dim = 32;

            params.num_double_blocks = 0;
            params.num_single_blocks = 0;
            params.num_mmdit_blocks = 20;

            params.in_channels = 32;      // DC-AE latent channels
            params.out_channels = 32;
            params.patch_size = 1;        // Trivial 1x1 patch embed

            params.context_dim = 2304;    // Gemma-2-2B hidden size
            params.pooled_dim = 0;        // No pooled embedding (adaLN-single)

            params.use_rope = false;      // NoPE (no positional encoding)
            params.max_seq_len = 4096;
            params.qk_norm = false;       // true for Sana 1.5+

            params.guidance_embed = false;
            params.guidance_embed_dim = 0;
            params.joint_attention = false;

            // Sana-specific
            params.cross_attn_heads = 20;
            params.cross_attn_head_dim = 112;
            params.glumbconv_expand_ratio = 2.5f;
            break;

        case LLAMA_DIT_SD35_MEDIUM:
            // SD3.5 Medium architecture (2.5B params, same MMDiT as SD3 Medium)
            params.hidden_size = 1536;
            params.num_heads = 24;
            params.head_dim = params.hidden_size / params.num_heads;  // 64

            params.num_double_blocks = 24;
            params.num_single_blocks = 0;
            params.num_mmdit_blocks = 0;

            params.in_channels = 16;
            params.out_channels = 16;
            params.patch_size = 2;

            params.context_dim = 4096;
            params.pooled_dim = 2048;

            params.use_rope = true;
            params.max_seq_len = 4096;
            params.qk_norm = true;

            params.guidance_embed = false;
            params.guidance_embed_dim = 0;
            params.joint_attention = true;
            break;

        case LLAMA_DIT_SD35_LARGE:
        case LLAMA_DIT_SD35_LARGE_TURBO:
            // SD3.5 Large / Large Turbo (8B params)
            params.hidden_size = 2432;
            params.num_heads = 38;
            params.head_dim = params.hidden_size / params.num_heads;  // 64

            params.num_double_blocks = 38;
            params.num_single_blocks = 0;
            params.num_mmdit_blocks = 0;

            params.in_channels = 16;
            params.out_channels = 16;
            params.patch_size = 2;

            params.context_dim = 4096;
            params.pooled_dim = 2048;

            params.use_rope = true;
            params.max_seq_len = 4096;
            params.qk_norm = true;

            params.guidance_embed = false;
            params.guidance_embed_dim = 0;
            params.joint_attention = true;
            break;

        case LLAMA_DIT_PIXART_ALPHA:
            // PixArt-Alpha (600M, same architecture as PixArt-Sigma)
            params.hidden_size = 1152;
            params.num_heads = 16;
            params.head_dim = params.hidden_size / params.num_heads;  // 72

            params.num_double_blocks = 0;
            params.num_single_blocks = 0;
            params.num_mmdit_blocks = 28;  // Transformer blocks

            params.in_channels = 4;       // SDXL VAE (4 latent channels)
            params.out_channels = 4;
            params.patch_size = 2;

            params.context_dim = 4096;    // T5-v1.1-XXL
            params.pooled_dim = 0;        // No pooled (ada_norm_single from timestep only)

            params.use_rope = false;      // Uses sinusoidal 2D PE
            params.max_seq_len = 300;
            params.qk_norm = false;

            params.guidance_embed = false;
            params.guidance_embed_dim = 0;
            params.joint_attention = false;
            break;

        case LLAMA_DIT_OPENSORA:
            // OpenSora STDiT architecture (1.2B, spatial-temporal factored attention for video)
            // 28 blocks, hidden 1152, 16 heads, head_dim 72
            // T5-XXL cross-attention, AdaLN-Single modulation, spatial-temporal factored attention
            // PixArt-style block structure with additional temporal attention per block
            params.hidden_size = 1152;
            params.num_heads = 16;
            params.head_dim = 72;

            params.num_double_blocks = 0;
            params.num_single_blocks = 0;
            params.num_mmdit_blocks = 28;

            params.in_channels = 4;       // SD VAE latent channels
            params.out_channels = 4;
            params.patch_size = 2;

            params.context_dim = 4096;    // T5-XXL
            params.pooled_dim = 0;        // No pooled embedding

            params.use_rope = false;      // Uses learned position embeddings (not RoPE)
            params.max_seq_len = 4096;
            params.qk_norm = true;        // LlamaRMSNorm per-head QK norm on both spatial and temporal

            params.guidance_embed = false;
            params.guidance_embed_dim = 0;
            params.joint_attention = false;
            break;

        case LLAMA_DIT_LATTE:
            // Latte architecture (700M, alternating spatial/temporal DiT for video)
            // 28 blocks, hidden 1152, 16 heads, head_dim 72
            // T5-XXL cross-attention, AdaLN-Single modulation
            // Alternating spatial and temporal transformer blocks
            params.hidden_size = 1152;
            params.num_heads = 16;
            params.head_dim = 72;

            params.num_double_blocks = 0;
            params.num_single_blocks = 0;
            params.num_mmdit_blocks = 28;

            params.in_channels = 4;       // SD VAE latent channels
            params.out_channels = 4;
            params.patch_size = 2;

            params.context_dim = 4096;    // T5-XXL
            params.pooled_dim = 0;        // No pooled embedding

            params.use_rope = false;      // Uses learned position embeddings
            params.max_seq_len = 4096;
            params.qk_norm = false;

            params.guidance_embed = false;
            params.guidance_embed_dim = 0;
            params.joint_attention = false;
            break;

        case LLAMA_DIT_AURAFLOW:
            // AuraFlow v0.3 (6.8B, hybrid MMDiT+single-stream)
            // 4 joint MMDiT blocks + 32 single-stream blocks
            // pile-t5-xl text encoder (UMT5, 2048 dim)
            // SDXL VAE (4 latent channels), flow matching shift=1.73
            params.hidden_size = 3072;
            params.num_heads = 12;
            params.head_dim = 256;

            params.num_double_blocks = 4;
            params.num_single_blocks = 32;
            params.num_mmdit_blocks = 0;

            params.in_channels = 4;
            params.out_channels = 4;
            params.patch_size = 2;

            params.context_dim = 2048;    // pile-t5-xl
            params.pooled_dim = 0;        // No pooled embedding (T5 only)

            params.use_rope = false;      // Uses learned PE, not RoPE
            params.max_seq_len = 256;     // pile-t5-xl max seq
            params.qk_norm = true;

            params.guidance_embed = false;
            params.guidance_embed_dim = 0;
            params.joint_attention = false;
            break;

        default:
            // Default to FLUX-like
            params.hidden_size = 3072;
            params.num_heads = 24;
            params.head_dim = params.hidden_size / params.num_heads;

            params.num_double_blocks = 19;
            params.num_single_blocks = 38;
            params.num_mmdit_blocks = 0;

            params.in_channels = 16;
            params.out_channels = 16;
            params.patch_size = 2;

            params.context_dim = 4096;
            params.pooled_dim = 768;

            params.use_rope = true;
            params.max_seq_len = 4096;
            params.qk_norm = true;

            params.guidance_embed = false;
            params.guidance_embed_dim = 0;

            params.joint_attention = false;
            break;
    }

    return params;
}

//
// Utility functions
//

const char * llama_dit_type_name(enum llama_dit_type type) {
    switch (type) {
        case LLAMA_DIT_FLUX_DEV:       return "FLUX.1 Dev";
        case LLAMA_DIT_FLUX_SCHNELL:   return "FLUX.1 Schnell";
        case LLAMA_DIT_SD3_MEDIUM:     return "SD3 Medium";
        case LLAMA_DIT_SD3_LARGE:      return "SD3 Large";
        case LLAMA_DIT_UNKNOWN:        return "Unknown";
        case LLAMA_DIT_FLUX2_DEV:      return "FLUX.2 Dev";
        case LLAMA_DIT_FLUX2_KLEIN:    return "FLUX.2 Klein";
        case LLAMA_DIT_FLUX_KONTEXT:   return "FLUX Kontext";
        case LLAMA_DIT_QWEN_IMAGE:     return "Qwen-Image";
        case LLAMA_DIT_QWEN_IMAGE_EDIT: return "Qwen-Image-Edit";
        case LLAMA_DIT_QWEN_IMAGE_21:  return "Qwen-Image-2.1";
        case LLAMA_DIT_CHROMA:          return "Chroma";
        case LLAMA_DIT_Z_IMAGE:         return "Z-Image";
        case LLAMA_DIT_WAN:             return "Wan";
        case LLAMA_DIT_PIXART_SIGMA:    return "PixArt-Sigma";
        case LLAMA_DIT_HUNYUAN_VIDEO:   return "HunyuanVideo";
        case LLAMA_DIT_HUNYUAN_DIT:     return "Hunyuan-DiT";
        case LLAMA_DIT_LTX_VIDEO:       return "LTX-Video";
        case LLAMA_DIT_LUMINA2:         return "Lumina2";
        case LLAMA_DIT_MOCHI:          return "Mochi";
        case LLAMA_DIT_SANA:           return "Sana";
        case LLAMA_DIT_AURAFLOW:    return "AuraFlow";
        case LLAMA_DIT_SD35_MEDIUM:       return "SD3.5 Medium";
        case LLAMA_DIT_SD35_LARGE:        return "SD3.5 Large";
        case LLAMA_DIT_SD35_LARGE_TURBO:  return "SD3.5 Large Turbo";
        case LLAMA_DIT_PIXART_ALPHA:      return "PixArt-Alpha";
        case LLAMA_DIT_OPENSORA:          return "OpenSora STDiT";
        case LLAMA_DIT_LATTE:             return "Latte";
        case LLAMA_DIT_KREA2:             return "krea2";
        default:                             return "Invalid";
    }
}

bool llama_dit_arch_disables_flash_attn(enum llama_dit_type type) {
    // 2026-09-23: FA now defaults to ON for every image DiT architecture.
    // The old Blackwell exclusion list (Qwen-Image 1.x joint attention NaNs)
    // was retired after two validations on CUDA:
    //
    //   * Qwen-Image-2.1 mask-aware FA (the QWEN_IMAGE_21 path in
    //     dit_build_qwen21_block): output parity MAE 0.26/255, p99 2/255,
    //     and a 2.3x speedup for reference edits.
    //   * krea2-turbo Q8 (dit_build_krea2_block): 512x512 PSNR 44.11 dB,
    //     1024x1024 PSNR 43.95 dB, no NaN, ~12% faster.
    //
    // The two remaining Qwen 1.x variants (QWEN_IMAGE, QWEN_IMAGE_EDIT) are no
    // longer resident in production and have not been re-validated. If either
    // is loaded on a backend where FA fails, set LLAMA_NO_FLASH_ATTN=1
    // for that model's environment; the manual attention path is still present.
    (void) type;
    return false;
}

bool llama_dit_resolve_flash_attn(enum llama_dit_type type, bool backend_supports, bool no_env, bool force_env) {
    if (!backend_supports) {
        return false;
    }
    if (no_env) {
        return false;
    }
    if (force_env) {
        // Debug-only bypass of the per-arch FA gate (e.g. re-checking an
        // arch's FA policy on new hardware). LLAMA_NO_FLASH_ATTN above
        // still wins over this.
        return true;
    }
    if (llama_dit_arch_disables_flash_attn(type)) {
        return false;
    }
    return true;
}

uint64_t llama_dit_n_params(const struct llama_dit_ctx * ctx) {
    if (!ctx) return 0;
    return ctx->n_params;
}

int llama_dit_get_hidden_size(const struct llama_dit_ctx * ctx) {
    if (!ctx) return 3072;
    return ctx->params.hidden_size;
}

int llama_dit_get_num_heads(const struct llama_dit_ctx * ctx) {
    if (!ctx) return 24;
    return ctx->params.num_heads;
}

int llama_dit_get_context_dim(const struct llama_dit_ctx * ctx) {
    if (!ctx) return 4096;
    return ctx->params.context_dim;
}

int llama_dit_get_patch_size(const struct llama_dit_ctx * ctx) {
    if (!ctx) return 2;
    return ctx->params.patch_size;
}

// ── THE DEVICE-SIDE HALF OF ADMISSION ──────────────────────────────────────
//
// Phase 3 review, the merge blocker. `llama_video_diffusion_pool_bytes`
// costs the HOST working arena; nothing costed the DEVICE graph buffer. So
// Wan 2.1 at 832x480 x 100 frames was admitted on 1.234 GiB of host arithmetic
// against an 8 GiB budget, and then asked Vulkan for a 10,990,788,612-byte
// buffer -- which failed, forty times over, once per forward pass.
//
// Calibrated on exactly that measurement:
//
//     100 frames, 832x480 -> 156,000 patchified tokens -> 10.99 GB requested
//     => ~70.5 KB of graph buffer per token
//
// corroborated by the 8-frame control from the same review, which needed
// ~0.88 GB at 12,480 tokens and allocated fine.
//
// PHASE 4, REVIEW FINDING 19 -- the constant is now a DERIVATION, and pinned.
//
// It used to read `72 KiB`, flat, for every DiT of every width and dtype. The
// review's third objection to the layering argument was exactly that: "72 KiB
// per token is model- and dtype-independent. It is well-calibrated for Wan 2.1
// 1.3B F16; a wider DiT (Wan 14B) or a different activation dtype could exceed
// it and slip through." True, and cheaply fixed, because the measurement
// factors:
//
//     70,454 bytes/token measured  /  1536 hidden (Wan 2.1 1.3B)
//         = 45.87 bytes per token per unit of width
//         = 11.47 F32 activation copies resident per token
//
// Round the residency up to 12 whole copies and the SAME measurement comes back
// out exactly:
//
//     12 slots x 4 bytes x 1536 hidden = 73,728 = 72 KiB          <- unchanged
//
// So Wan 2.1 1.3B is byte-for-byte what it was, and Wan 14B (hidden 5120) is
// now costed at 240 KiB/token instead of being under-costed 3.3x. The quantity
// that was empirical is now ONE number -- the residency -- and it is what
// `test_dit_graph_bytes_per_token_is_pinned` bites on: change the slot count,
// the element width or the scaling and the measured 70,454 no longer lands
// inside the conservative band.
//
// STILL NOT A PROOF. The graph's real shape depends on which attention kernel
// the backend picked, and that is not knowable from here; what the derivation
// buys is that the error is now proportional rather than absolute. This stays
// the second line of defence: since the Phase-3 review's finding 2, a forward
// pass that fails anyway fails the whole render loudly, so being wrong here
// costs an honest 500 rather than the silent 200 that was the blocker.
static constexpr size_t DIT_GRAPH_SLOTS_PER_TOKEN = 12;
static constexpr size_t DIT_GRAPH_SLOT_BYTES      = 4;   // F32 compute activations

// The width to assume when nothing has been loaded. Wan 2.1 1.3B, i.e. the
// model the residency was measured on -- so an unparameterised call reproduces
// the calibration point rather than inventing a new one.
static constexpr int DIT_GRAPH_DEFAULT_WIDTH = 1536;

size_t llama_dit_graph_bytes_per_token_for_width(int hidden_size) {
    if (hidden_size <= 0) {
        hidden_size = DIT_GRAPH_DEFAULT_WIDTH;
    }
    return (size_t) hidden_size * DIT_GRAPH_SLOTS_PER_TOKEN * DIT_GRAPH_SLOT_BYTES;
}

size_t llama_dit_graph_bytes_per_token(const struct llama_dit_ctx * ctx) {
    return llama_dit_graph_bytes_per_token_for_width(
            ctx ? ctx->params.hidden_size : 0);
}

// Leave the device room for the weights that are already resident and for the
// allocator's own fragmentation; asking for literally all free memory is a
// request that succeeds on paper and fails in practice.
static constexpr size_t DIT_DEVICE_HEADROOM_NUM = 4;
static constexpr size_t DIT_DEVICE_HEADROOM_DEN = 5;   // use at most 80% of free

int64_t llama_dit_video_tokens(const struct llama_dit_ctx * ctx,
                                    int latent_w, int latent_h, int num_frames) {
    if (latent_w <= 0 || latent_h <= 0 || num_frames <= 0) return 0;
    const int64_t p = ctx ? (int64_t) ctx->params.patch_size : 2;
    if (p <= 0) return 0;
    // The video path flattens temporal into width -- [W, H, C, T] becomes
    // [W*T, H, C, 1] -- before patchifying, which is what makes the token count
    // linear in the frame count. Mirrors denoise_step's own reshape.
    const int64_t w = (int64_t) latent_w * (int64_t) num_frames;
    const int64_t h = (int64_t) latent_h;
    return (w / p) * (h / p);
}

// ONE PLACE THAT ASKS THE DEVICE, FOR EVERY ARCHITECTURE.
//
// Phase 4, review finding 18. The device check used to live inside
// `llama_dit_backend_can_fit`, which takes a `llama_dit_ctx` -- so it
// was structurally unavailable to CogVideoX, SVD and the plain U-Net video
// path, and those "fell through permissively". Extending admission to them by
// copying these fifteen lines into llama-video-diffusion.cpp would have
// created four copies of a headroom policy that must not drift, so the policy
// lives here once and every architecture passes it a byte count it derived for
// itself.
//
// `what` names the graph in the refusal ("156000-token transformer graph",
// "129024-cell 3D U-Net graph"), because a user who is told to ask for fewer
// frames deserves to know which thing did not fit.
bool llama_graph_backend_fits(ggml_backend_t backend,
                                   size_t need,
                                   const char * what,
                                   char * err, size_t err_size) {
    if (err && err_size > 0) err[0] = '\0';
    if (!backend || need == 0) return true;

    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    if (!dev) return true;

    size_t dev_free = 0, dev_total = 0;
    ggml_backend_dev_memory(dev, &dev_free, &dev_total);
    // A device that will not answer (some CPU backends report 0) is not one we
    // can refuse against. The arena arithmetic already ran; say yes.
    if (dev_free == 0 && dev_total == 0) return true;

    const size_t usable = (dev_free / DIT_DEVICE_HEADROOM_DEN) * DIT_DEVICE_HEADROOM_NUM;

    // Also respect the single-buffer ceiling, which is what actually produced
    // "Requested buffer size exceeds device buffer size limit" in the review.
    const size_t max_buf = ggml_backend_get_max_size(backend);

    if (need <= usable && (max_buf == 0 || need <= max_buf)) return true;

    if (err && err_size > 0) {
        snprintf(err, err_size,
                 "this geometry builds %s, which needs about %.2f GiB on the compute device; "
                 "%s has %.2f GiB free (usable ceiling %.2f GiB%s). Ask for fewer frames or a "
                 "lower resolution -- the step count does not change this.",
                 what ? what : "a compute graph",
                 (double) need / (1024.0 * 1024.0 * 1024.0),
                 ggml_backend_dev_name(dev) ? ggml_backend_dev_name(dev) : "the device",
                 (double) dev_free / (1024.0 * 1024.0 * 1024.0),
                 (double) usable   / (1024.0 * 1024.0 * 1024.0),
                 (max_buf > 0 && need > max_buf) ? ", and past the single-buffer limit" : "");
    }
    return false;
}

bool llama_dit_backend_can_fit(const struct llama_dit_ctx * ctx,
                                    int64_t tokens,
                                    char * err, size_t err_size) {
    if (err && err_size > 0) err[0] = '\0';
    if (!ctx || !ctx->backend || tokens <= 0) return true;

    char what[96];
    snprintf(what, sizeof(what), "a %lld-token transformer graph", (long long) tokens);

    const size_t need = (size_t) tokens * llama_dit_graph_bytes_per_token(ctx);
    return llama_graph_backend_fits(ctx->backend, need, what, err, err_size);
}

struct llama_dit_params llama_dit_get_params(const struct llama_dit_ctx * ctx) {
    if (!ctx) {
        return llama_dit_default_params(LLAMA_DIT_FLUX_DEV);
    }
    return ctx->params;
}

bool llama_dit_uses_rope(const struct llama_dit_ctx * ctx) {
    if (!ctx) return true;
    return ctx->params.use_rope;
}

bool llama_dit_uses_guidance(const struct llama_dit_ctx * ctx) {
    if (!ctx) return false;
    return ctx->params.guidance_embed;
}

int llama_dit_get_latent_size(const struct llama_dit_ctx * ctx, int image_size) {
    (void)ctx;
    return image_size / DIT_LATENT_SCALE;
}

int llama_dit_get_num_patches(const struct llama_dit_ctx * ctx, int latent_h, int latent_w) {
    int patch_size = ctx ? ctx->params.patch_size : 2;
    return (latent_h / patch_size) * (latent_w / patch_size);
}

void llama_dit_set_num_frames(struct llama_dit_ctx * ctx, int num_frames) {
    if (ctx) {
        ctx->num_frames = num_frames;
    }
}

//
// Step caching API
//

void llama_dit_cache_init(
    struct llama_dit_ctx * ctx,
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

bool llama_dit_cache_should_skip(const struct llama_dit_ctx * ctx, int step) {
    if (!ctx || !ctx->step_cache.active) return false;

    int total = ctx->step_cache.total_steps;
    if (total <= 0) return false;

    float ratio = (float)step / (float)total;

    // Only cache within the configured step window
    if (ratio < ctx->step_cache.start_ratio || ratio >= ctx->step_cache.end_ratio) {
        return false;
    }

    // First step in range is always a full step to populate cache
    if (!ctx->step_cache.has_cached_output) {
        return false;
    }

    // Full step every cache_interval steps
    return (step % ctx->step_cache.interval) != 0;
}

void llama_dit_cache_reset(struct llama_dit_ctx * ctx) {
    if (!ctx) return;

    ctx->step_cache.active = false;
    ctx->step_cache.cached_output.clear();
    ctx->step_cache.has_cached_output = false;
}

//
// Graph building helpers
//

// Cast non-F32 tensor to F32 for CPU binary ops (ggml_add, ggml_mul require matching types on CPU)
static struct ggml_tensor * dit_ensure_f32(struct ggml_context * ctx, struct ggml_tensor * t) {
    return (t && t->type != GGML_TYPE_F32) ? ggml_cast(ctx, t, GGML_TYPE_F32) : t;
}

// Apply LayerNorm
static struct ggml_tensor * dit_layer_norm(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * weight,
    float eps
) {
    x = ggml_norm(ctx, x, eps);
    if (weight) {
        x = ggml_mul(ctx, x, dit_ensure_f32(ctx, weight));
    }
    return x;
}

// Per-head QK normalization
// For multi-head attention: reshape [hidden_size, seq] -> [head_dim, num_heads*seq],
// normalize each head_dim vector independently, then reshape back.
// This ensures each head is normalized separately instead of normalizing all heads together.
static struct ggml_tensor * dit_qk_norm(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * weight,
    int num_heads,
    int head_dim,
    float eps
) {
    // x is [hidden_size, seq_len, batch] where hidden_size = num_heads * head_dim
    int64_t seq_len = x->ne[1];
    int64_t batch = (ggml_n_dims(x) >= 3) ? x->ne[2] : 1;

    // Reshape to [head_dim, num_heads * seq_len * batch] so rms_norm normalizes per-head
    // QK normalization uses RMSNorm (standard for FLUX, Qwen-Image, Lumina)
    struct ggml_tensor * reshaped = ggml_reshape_2d(ctx, x, head_dim, num_heads * seq_len * batch);
    reshaped = ggml_rms_norm(ctx, reshaped, eps);
    if (weight) {
        reshaped = ggml_mul(ctx, reshaped, dit_ensure_f32(ctx, weight));
    }

    // Reshape back to original shape
    if (batch > 1) {
        return ggml_reshape_3d(ctx, reshaped, x->ne[0], seq_len, batch);
    }
    return ggml_reshape_2d(ctx, reshaped, x->ne[0], seq_len);
}

// Per-head QK normalization using LayerNorm (AuraFlow)
// Same as dit_qk_norm but uses ggml_norm (LayerNorm) instead of ggml_rms_norm,
// and supports bias parameter (FP32LayerNorm has both weight and bias).
static struct ggml_tensor * dit_qk_norm_ln(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * weight,
    struct ggml_tensor * bias,
    int num_heads,
    int head_dim,
    float eps
) {
    int64_t seq_len = x->ne[1];
    int64_t batch = (ggml_n_dims(x) >= 3) ? x->ne[2] : 1;

    struct ggml_tensor * reshaped = ggml_reshape_2d(ctx, x, head_dim, num_heads * seq_len * batch);
    reshaped = ggml_norm(ctx, reshaped, eps);
    if (weight) {
        reshaped = ggml_mul(ctx, reshaped, weight);
    }
    if (bias) {
        reshaped = ggml_add(ctx, reshaped, bias);
    }

    if (batch > 1) {
        return ggml_reshape_3d(ctx, reshaped, x->ne[0], seq_len, batch);
    }
    return ggml_reshape_2d(ctx, reshaped, x->ne[0], seq_len);
}

// Linear layer
static struct ggml_tensor * dit_linear(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * weight,
    struct ggml_tensor * bias,
    float scale = 1.0f,
    // Optional owner context: routes the matmul through dit_mm() so a
    // registered trainable LoRA pair is injected. nullptr => plain mul_mat,
    // which is what every non-krea2 call site passes (by omission).
    const struct llama_dit_ctx * lora_owner = nullptr
) {
    // Precision scaling: scale input down before matmul, scale output up after.
    // Reduces quantization error for Q2_K/Q4_K weights by limiting accumulation range.
    // Also forces F32 accumulation precision when scaling is active (helps Vulkan/CUDA).
    // Reference: stable-diffusion.cpp ggml_ext_linear() precision_fix
    if (scale != 1.0f) {
        x = ggml_scale(ctx, x, scale);
    }
    if (!weight) {
        fprintf(stderr, "dit_linear: NULL weight pointer! x_ne=[%d,%d,%d,%d]\n",
            (int)x->ne[0], (int)x->ne[1], (int)x->ne[2], (int)x->ne[3]);
        return x;  // return input unchanged to avoid crash
    }
    if (weight->ne[0] != x->ne[0]) {
        fprintf(stderr, "dit_linear SHAPE MISMATCH: weight=%s [%d,%d] x_ne=[%d,%d,%d,%d]\n",
            weight->name, (int)weight->ne[0], (int)weight->ne[1],
            (int)x->ne[0], (int)x->ne[1], (int)x->ne[2], (int)x->ne[3]);
    }
    x = dit_mm(ctx, lora_owner, weight, x);
    if (scale != 1.0f) {
        // Force F32 accumulation for Vulkan/CUDA backends when precision scaling is active
        ggml_mul_mat_set_prec(x, GGML_PREC_F32);
        x = ggml_scale(ctx, x, 1.0f / scale);
    }
    if (bias) {
        x = ggml_add(ctx, x, dit_ensure_f32(ctx, bias));
    }
    return x;
}

// GELU activation (used in MLP)
static struct ggml_tensor * dit_gelu(
    struct ggml_context * ctx,
    struct ggml_tensor * x
) {
    return ggml_gelu(ctx, x);
}

// SiLU activation (used in timestep embedding and AdaLN)
static struct ggml_tensor * dit_silu(
    struct ggml_context * ctx,
    struct ggml_tensor * x
) {
    return ggml_silu(ctx, x);
}

// Build sinusoidal timestep embedding
struct ggml_tensor * llama_dit_timestep_embedding(
    struct ggml_context * gctx,
    struct ggml_tensor * timesteps,
    int dim,
    float scale
) {
    // Use GGML's built-in timestep embedding
    // Scale controls how timesteps are mapped before sinusoidal embedding:
    // - scale=1000: for SD3 (timesteps are sigma in [0,1], model trained with t*1000)
    // - scale=1: for FLUX/Qwen-Image (timesteps are sigma in [0,1], model trained with sigma directly)
    struct ggml_tensor * t = timesteps;
    if (scale != 1.0f) {
        t = ggml_scale(gctx, timesteps, scale);
    }
    return ggml_timestep_embedding(gctx, t, dim, 10000);
}

// Apply AdaLN modulation: x = norm(x) * (1 + scale) + shift
struct ggml_tensor * llama_dit_adaln_modulation(
    struct llama_dit_ctx * dit_ctx,
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * shift,
    struct ggml_tensor * scale
) {
    (void)dit_ctx;

    // x is [seq_len, hidden_size, batch]
    // shift, scale are [hidden_size, batch] -> need to broadcast

    // Apply: x * (1 + scale) + shift = x + x * scale + shift
    // Avoid ggml_new_f32 which requires no_alloc=false

    // Reshape for broadcasting if needed
    struct ggml_tensor * scale_bc = scale;
    if (ggml_n_dims(scale) == 2) {
        int64_t hidden = scale->ne[0];
        int64_t batch = scale->ne[1];
        scale_bc = ggml_reshape_3d(ctx, scale, hidden, 1, batch);
        shift = ggml_reshape_3d(ctx, shift, hidden, 1, batch);
    }

    x = ggml_add(ctx, x, ggml_mul(ctx, x, scale_bc));
    x = ggml_add(ctx, x, shift);

    return x;
}

// Build patchify operation
// Converts latent [W, H, C, B] to patches [D, N, B] where:
//   N = (W/patch_size) * (H/patch_size) = number of patches
//   D = C * patch_size * patch_size = patch dimension
//
// For FLUX/SD3 with patch_size=2 and C=16 latent channels:
//   Each 2x2 spatial patch becomes a 64-dim vector (16 * 2 * 2 = 64)
//
// The operation extracts patches in raster order (left-to-right, top-to-bottom)
// For a 64x64 latent with patch_size=2, we get 32x32 = 1024 patches
//
// Memory layout transformation:
//   Input:  [W, H, C, B] with W as innermost
//   Output: [D, N, B] where D = C*p*p, N = (W/p)*(H/p)
struct ggml_tensor * llama_dit_patchify(
    struct llama_dit_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * latent
) {
    if (!ctx || !gctx || !latent) return nullptr;

    int p = ctx->params.patch_size;  // Typically 2

    // Input: [W, H, C, B] (GGML uses column-major, so W is innermost dimension)
    int64_t W = latent->ne[0];
    int64_t H = latent->ne[1];
    int64_t C = latent->ne[2];
    int64_t B = ggml_n_dims(latent) >= 4 ? latent->ne[3] : 1;

    // Calculate patch grid dimensions
    int64_t pW = W / p;    // Number of patches along width
    int64_t pH = H / p;    // Number of patches along height
    int64_t N = pW * pH;   // Total number of patches
    int64_t D = C * p * p; // Patch dimension (flattened spatial + channels)

    // Ensure latent is 4D
    struct ggml_tensor * x = latent;
    if (ggml_n_dims(latent) == 3) {
        x = ggml_reshape_4d(gctx, latent, W, H, C, 1);
        B = 1;
    }

    // Special case for patch_size=1 (e.g., FLUX2 Klein):
    // Just transpose channels to innermost dimension. The raw reshape below
    // doesn't work because ggml stores [W,H,C] with W varying fastest,
    // so the first D contiguous elements are NOT D channels at one pixel.
    if (p == 1) {
        // [W, H, C, B] → [C, W, H, B] via permute, then flatten to [C, W*H, B]
        x = ggml_permute(gctx, x, 1, 2, 0, 3);  // ne[1]=W, ne[2]=H, ne[0]=C, ne[3]=B
        x = ggml_cont(gctx, x);
        x = ggml_reshape_3d(gctx, x, D, N, B);
        return x;
    }

    // Step 1: Reshape to expose patch structure
    // [W, H, C, B] -> [p, pW, p, pH, C, B]
    // We can't do 6D in GGML, so we do it in stages
    //
    // First reshape: [W, H, C, B] -> [p, pW, H, C*B]
    // But GGML max is 4D, so we need to be clever
    //
    // Alternative approach using 4D tensors:
    // [W, H, C, B] -> [p*pW, p*pH, C, B] (just a view, W=p*pW, H=p*pH)
    //             -> [p, pW, p*pH, C*B] (reshape)
    //             -> [pW, p, p*pH, C*B] (permute)
    //             -> [pW, p*p*pH, C, B] (reshape)
    //             -> [pW, p*p, pH, C*B] (reshape) - no this gets complex
    //
    // Simpler: use view with strides to extract patches
    // For now, use reshape + permute approach that works in 4D

    // Reshape: [W, H, C, B] -> [pW*p, pH*p, C, B] (identity, just explicit shape)
    x = ggml_cont(gctx, x);

    // We need to rearrange memory to group patches together
    // Using reshape + permute in stages:

    // Reshape to [p, pW, H, C, B] - but max 4D, so:
    // [p*pW, H, C, B] -> treat as [p, pW, H, C*B] by reshape
    // This doesn't work well in 4D...

    // Practical approach: Flatten to 2D and use reshape
    // [W, H, C, B] -> [W*H*C, B] -> [D, N, B] via strided access
    //
    // Actually, the cleanest way is to reshape to [pW, pH, D, B]:
    // This treats each p*p*C block as a single unit

    // For patchify, we use view operations to reinterpret the data
    // The key insight: a [W, H, C, B] tensor can be viewed as [pW, pH, p*p*C, B]
    // when patches are extracted in the right order

    // Simple reshape approach that works for contiguous data:
    x = ggml_reshape_4d(gctx, x, D, pW, pH, B);

    // Permute to [D, pW*pH, B] = [D, N, B]
    // First flatten pW and pH: [D, pW, pH, B] -> need to merge dims 1 and 2
    x = ggml_cont(gctx, x);
    x = ggml_reshape_3d(gctx, x, D, N, B);

    return x;
}

// Build unpatchify operation
// Converts patches [D, N, B] back to latent [W, H, C, B] where:
//   N = (W/patch_size) * (H/patch_size) = number of patches
//   D = C * patch_size * patch_size = patch dimension
//
// This is the inverse of patchify - it reconstructs the spatial layout
// by placing each patch vector back into its grid position
//
// Memory layout transformation:
//   Input:  [D, N, B] where D = C*p*p, N = pW*pH
//   Output: [W, H, C, B] where W = pW*p, H = pH*p
struct ggml_tensor * llama_dit_unpatchify(
    struct llama_dit_ctx * ctx,
    struct ggml_context * gctx,
    struct ggml_tensor * patches,
    int height,
    int width
) {
    if (!ctx || !gctx || !patches) return nullptr;

    int p = ctx->params.patch_size;
    int C = ctx->params.out_channels;

    // Input: [D, N, B] where D = C * p * p, N = (W/p) * (H/p)
    int64_t D = patches->ne[0];
    int64_t N = patches->ne[1];
    int64_t B = ggml_n_dims(patches) >= 3 ? patches->ne[2] : 1;

    int64_t pW = width / p;    // Patches along width
    int64_t pH = height / p;   // Patches along height
    int64_t W = pW * p;        // Output width
    int64_t H = pH * p;        // Output height

    // Ensure 3D input
    struct ggml_tensor * x = patches;
    if (ggml_n_dims(patches) == 2) {
        x = ggml_reshape_3d(gctx, patches, D, N, 1);
        B = 1;
    }

    // Inverse of patchify:
    // [D, N, B] -> [D, pW, pH, B] -> [W, H, C, B]

    if (dit_debug) {
        fprintf(stderr, "  unpatchify: D=%lld, N=%lld, B=%lld, pW=%lld, pH=%lld, W=%lld, H=%lld, C=%d\n",
                (long long)D, (long long)N, (long long)B, (long long)pW, (long long)pH, (long long)W, (long long)H, C);
    }

    // Step 1: Expand N back to spatial grid
    // [D, N, B] -> [D, pW, pH, B]
    x = ggml_reshape_4d(gctx, x, D, pW, pH, B);

    if (dit_debug) {
        fprintf(stderr, "  unpatchify: after reshape to [%lld, %lld, %lld, %lld]\n",
                (long long)x->ne[0], (long long)x->ne[1], (long long)x->ne[2], (long long)x->ne[3]);
    }

    // Step 2: Reshape D to expose patch spatial structure
    // [D, pW, pH, B] where D = p*p*C
    // -> [p*p*C, pW, pH, B]
    // -> [W, H, C, B] by viewing p*p*C*pW = W*C and pH = H/p
    // This requires careful reshaping to interleave patch pixels

    // For the simple case where data is stored in patch-major order,
    // we can reshape directly:
    x = ggml_cont(gctx, x);

    if (dit_debug) {
        fprintf(stderr, "  unpatchify: before final reshape to [%lld, %lld, %lld, %lld], target W=%lld H=%lld C=%d B=%lld\n",
                (long long)x->ne[0], (long long)x->ne[1], (long long)x->ne[2], (long long)x->ne[3],
                (long long)W, (long long)H, C, (long long)B);
    }

    x = ggml_reshape_4d(gctx, x, W, H, C, B);

    if (dit_debug) {
        fprintf(stderr, "  unpatchify: final shape [%lld, %lld, %lld, %lld]\n",
                (long long)x->ne[0], (long long)x->ne[1], (long long)x->ne[2], (long long)x->ne[3]);
    }

    return x;
}

// Build 2D RoPE position indices for patches
//
// For DiT models, we use 2D rotary position embeddings where each patch
// has (x, y) coordinates that determine its position encoding.
// The RoPE frequencies are split between x and y dimensions:
//   - First half of head_dim uses x positions
//   - Second half of head_dim uses y positions
//
// This creates a 1D position tensor that encodes the 2D grid positions
// in a way compatible with GGML's ggml_rope() function.
//
// For a height x width grid, positions are assigned in raster order:
//   pos[i] = (i % width) + (i / width) * max_width
// where max_width is used to separate x and y components.
struct ggml_tensor * llama_dit_rope_2d(
    struct ggml_context * gctx,
    int height,
    int width,
    int dim,
    float theta
) {
    int n_positions = height * width;

    // Create position indices tensor
    // Shape: [n_positions] containing linearized 2D position indices
    // For 2D RoPE, we encode x and y separately in the position index
    // by using: pos = y * 10000 + x (allows decoding back to 2D)
    struct ggml_tensor * positions = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, n_positions);

    // The actual position values will be set during computation
    // GGML's rope implementation can handle 2D positions when properly configured
    // with the GGML_ROPE_TYPE_NEOX mode and appropriate n_dims

    // Store metadata for later use (dim/2 for each of x and y)
    (void)dim;    // Half of dim used for x, half for y
    (void)theta;  // Base frequency for sinusoidal encoding

    return positions;
}

//
// Qwen-Image 3D factored RoPE implementation
//
// Qwen-Image uses factored 3D rotary position embeddings:
//   - axes_dims = (16, 56, 56) for (frame, height, width), total = 128 = head_dim
//   - theta = 10000 (standard)
//   - scale_rope = true (centered/bidirectional positioning for H and W)
//   - Applied to both Q and K via complex multiplication
//   - Text tokens get separate 1D RoPE with positions offset by max(H/2, W/2)
//
// Reference: QwenEmbedRope in diffusers/models/transformers/transformer_qwenimage.py
//

// Pre-computed RoPE cos/sin tables for one forward pass
struct dit_3d_rope_data {
    // cos/sin tables: [head_dim/2, seq_len] (half-dim because complex pairs)
    // For image tokens: seq_len = frame * height * width
    // For text tokens: seq_len = text_seq_len
    std::vector<float> img_cos;  // [img_seq, 64] — half_dim varies fastest (ggml ne[0])
    std::vector<float> img_sin;  // [img_seq, 64]
    std::vector<float> txt_cos;  // [txt_seq, 64]
    std::vector<float> txt_sin;  // [txt_seq, 64]
    int64_t img_seq;
    int64_t txt_seq;
    int64_t half_dim;  // head_dim / 2 = 64
};

// Compute 1D RoPE frequencies for a single axis
// Returns complex exponentials as (cos, sin) pairs
// freqs[pos, j] = pos / theta^(2j/dim) for j = 0..dim/2-1
static void dit_compute_1d_rope_freqs(
    float * cos_out,   // [dim/2, n_pos]
    float * sin_out,   // [dim/2, n_pos]
    const float * positions,  // [n_pos] position values (can be negative)
    int n_pos,
    int dim,           // axis dimension (e.g., 16, 56)
    float theta
) {
    int half_dim = dim / 2;
    for (int j = 0; j < half_dim; j++) {
        float freq = 1.0f / powf(theta, (2.0f * j) / (float)dim);
        for (int p = 0; p < n_pos; p++) {
            float angle = positions[p] * freq;
            // Layout: [n_pos, half_dim] with half_dim varying fastest
            // This matches ggml tensor ne[0]=half_dim, ne[1]=n_pos
            cos_out[p * half_dim + j] = cosf(angle);
            sin_out[p * half_dim + j] = sinf(angle);
        }
    }
}

// Pre-compute 3D factored RoPE tables (generalized for images and video)
// num_frames: temporal dimension (1 for images, >1 for video)
// height, width: patch grid dimensions (latent_size / patch_size)
// txt_seq_len: number of text tokens
// axes_dims: RoPE axis dimensions [frame, height, width] (e.g., {16, 56, 56})
static dit_3d_rope_data dit_compute_3d_rope(
    int num_frames, int height, int width, int txt_seq_len,
    int head_dim, const int axes_dims[3], float theta, bool scale_rope
) {
    dit_3d_rope_data data = {};
    data.img_seq = (int64_t)num_frames * height * width;
    data.txt_seq = txt_seq_len;
    data.half_dim = head_dim / 2;  // 64

    int half_dims[3] = {
        axes_dims[0] / 2,  // frame axis (8 for default {16,56,56})
        axes_dims[1] / 2,  // height axis (28 for default)
        axes_dims[2] / 2,  // width axis (28 for default)
    };

    // Allocate output tables
    data.img_cos.resize(data.half_dim * data.img_seq, 0.0f);
    data.img_sin.resize(data.half_dim * data.img_seq, 0.0f);
    data.txt_cos.resize(data.half_dim * data.txt_seq, 0.0f);
    data.txt_sin.resize(data.half_dim * data.txt_seq, 0.0f);

    // === Image frequencies ===
    // For each patch at (f, h, w), compute factored 3D frequencies:
    //   freq_vector = [frame_freqs(f)[0..7], height_freqs(h)[0..27], width_freqs(w)[0..27]]

    // 1. Frame positions: [0, 1, ..., num_frames-1]
    std::vector<float> frame_pos(num_frames);
    for (int i = 0; i < num_frames; i++) frame_pos[i] = (float)i;

    // 2. Height positions (centered if scale_rope)
    std::vector<float> height_pos(height);
    if (scale_rope) {
        // Centered: -(H - H/2), ..., -1, 0, ..., H/2 - 1
        int h_neg = height - height / 2;
        int h_pos = height / 2;
        for (int i = 0; i < h_neg; i++) {
            // neg_index is [-4096, ..., -1], we take the last h_neg entries
            // neg_index[-(h_neg - i)] = -(h_neg - i)
            height_pos[i] = (float)(-(h_neg - i));
        }
        for (int i = 0; i < h_pos; i++) {
            height_pos[h_neg + i] = (float)i;
        }
    } else {
        for (int i = 0; i < height; i++) height_pos[i] = (float)i;
    }

    // 3. Width positions (centered if scale_rope)
    std::vector<float> width_pos(width);
    if (scale_rope) {
        int w_neg = width - width / 2;
        int w_pos = width / 2;
        for (int i = 0; i < w_neg; i++) {
            width_pos[i] = (float)(-(w_neg - i));
        }
        for (int i = 0; i < w_pos; i++) {
            width_pos[w_neg + i] = (float)i;
        }
    } else {
        for (int i = 0; i < width; i++) width_pos[i] = (float)i;
    }

    // Compute per-axis 1D frequencies
    // Frame: [half_dims[0], num_frames]
    std::vector<float> frame_cos(half_dims[0] * num_frames);
    std::vector<float> frame_sin(half_dims[0] * num_frames);
    dit_compute_1d_rope_freqs(frame_cos.data(), frame_sin.data(),
        frame_pos.data(), num_frames, axes_dims[0], theta);

    // Height: [half_dims[1], height]
    std::vector<float> h_cos((size_t)half_dims[1] * height);
    std::vector<float> h_sin((size_t)half_dims[1] * height);
    dit_compute_1d_rope_freqs(h_cos.data(), h_sin.data(),
        height_pos.data(), height, axes_dims[1], theta);

    // Width: [half_dims[2], width]
    std::vector<float> w_cos((size_t)half_dims[2] * width);
    std::vector<float> w_sin((size_t)half_dims[2] * width);
    dit_compute_1d_rope_freqs(w_cos.data(), w_sin.data(),
        width_pos.data(), width, axes_dims[2], theta);

    // Combine: for each patch at (f, h, w), concatenate per-axis frequencies
    // Output layout: [img_seq=F*H*W, half_dim=64] with half_dim varying fastest
    // This matches ggml tensor ne[0]=half_dim, ne[1]=img_seq
    // Iteration order is (h, f, w) to match patchification ordering when
    // temporal dimension is flattened into width: patch_idx = h * (F*W) + f * W + w
    // For num_frames==1 (images), this reduces to h * W + w which is identical.
    for (int h = 0; h < height; h++) {
        for (int f = 0; f < num_frames; f++) {
            for (int w_idx = 0; w_idx < width; w_idx++) {
                int64_t seq_idx = (int64_t)h * num_frames * width + f * width + w_idx;

                // Frame dims: indices 0..7
                for (int j = 0; j < half_dims[0]; j++) {
                    data.img_cos[seq_idx * data.half_dim + j] = frame_cos[f * half_dims[0] + j];
                    data.img_sin[seq_idx * data.half_dim + j] = frame_sin[f * half_dims[0] + j];
                }
                // Height dims: indices 8..35
                for (int j = 0; j < half_dims[1]; j++) {
                    int out_j = half_dims[0] + j;
                    data.img_cos[seq_idx * data.half_dim + out_j] = h_cos[h * half_dims[1] + j];
                    data.img_sin[seq_idx * data.half_dim + out_j] = h_sin[h * half_dims[1] + j];
                }
                // Width dims: indices 36..63
                for (int j = 0; j < half_dims[2]; j++) {
                    int out_j = half_dims[0] + half_dims[1] + j;
                    data.img_cos[seq_idx * data.half_dim + out_j] = w_cos[w_idx * half_dims[2] + j];
                    data.img_sin[seq_idx * data.half_dim + out_j] = w_sin[w_idx * half_dims[2] + j];
                }
            }
        }
    }

    // === Text frequencies ===
    // Text positions start at max grid dimension (NOT half-grid even when centered)
    // Reference: txt_id_start = max(h_len, w_len) where h_len is the full patch grid size
    // Text uses linspace(start, start + context_len, context_len) for evenly-spaced positions
    int txt_id_start = std::max(height, width);

    // Text uses ALL 64 dims from a single 1D position table
    // Each text token gets the SAME position for all 3 axes (frame, height, width)
    // Reference: linspace(txt_id_start, txt_id_start + context_len, context_len)
    std::vector<float> txt_positions(txt_seq_len);
    if (txt_seq_len > 1) {
        float step = (float)txt_seq_len / (float)(txt_seq_len - 1);
        for (int t = 0; t < txt_seq_len; t++) {
            txt_positions[t] = (float)txt_id_start + t * step;
        }
    } else if (txt_seq_len == 1) {
        txt_positions[0] = (float)txt_id_start;
    }

    // Compute per-axis frequencies for text using the same positions
    // Frame dims [0..half_dims[0]-1]: use frame axis dim
    std::vector<float> txt_frame_cos((size_t)half_dims[0] * txt_seq_len);
    std::vector<float> txt_frame_sin((size_t)half_dims[0] * txt_seq_len);
    dit_compute_1d_rope_freqs(txt_frame_cos.data(), txt_frame_sin.data(),
        txt_positions.data(), txt_seq_len, axes_dims[0], theta);

    // Height dims: use height axis dim
    std::vector<float> txt_h_cos((size_t)half_dims[1] * txt_seq_len);
    std::vector<float> txt_h_sin((size_t)half_dims[1] * txt_seq_len);
    dit_compute_1d_rope_freqs(txt_h_cos.data(), txt_h_sin.data(),
        txt_positions.data(), txt_seq_len, axes_dims[1], theta);

    // Width dims: use width axis dim
    std::vector<float> txt_w_cos((size_t)half_dims[2] * txt_seq_len);
    std::vector<float> txt_w_sin((size_t)half_dims[2] * txt_seq_len);
    dit_compute_1d_rope_freqs(txt_w_cos.data(), txt_w_sin.data(),
        txt_positions.data(), txt_seq_len, axes_dims[2], theta);

    // Combine text frequencies
    // Output layout: [txt_seq, half_dim=64] with half_dim varying fastest
    for (int t = 0; t < txt_seq_len; t++) {
        for (int j = 0; j < half_dims[0]; j++) {
            data.txt_cos[t * data.half_dim + j] = txt_frame_cos[t * half_dims[0] + j];
            data.txt_sin[t * data.half_dim + j] = txt_frame_sin[t * half_dims[0] + j];
        }
        for (int j = 0; j < half_dims[1]; j++) {
            int out_j = half_dims[0] + j;
            data.txt_cos[t * data.half_dim + out_j] = txt_h_cos[t * half_dims[1] + j];
            data.txt_sin[t * data.half_dim + out_j] = txt_h_sin[t * half_dims[1] + j];
        }
        for (int j = 0; j < half_dims[2]; j++) {
            int out_j = half_dims[0] + half_dims[1] + j;
            data.txt_cos[t * data.half_dim + out_j] = txt_w_cos[t * half_dims[2] + j];
            data.txt_sin[t * data.half_dim + out_j] = txt_w_sin[t * half_dims[2] + j];
        }
    }

    return data;
}

// Qwen-Image-2.1 keeps text and image in one positional stream: text token i
// uses (i,i,i), then the target image uses (text_len, centered_h, centered_w).
// This differs materially from Qwen-Image 1.x, whose text positions begin at a
// grid-derived offset.
static dit_3d_rope_data dit_compute_qwen21_rope(
    int height, int width, int text_len, int head_dim, const int axes_dims[3], float theta
) {
    dit_3d_rope_data d = {};
    d.img_seq = (int64_t)height * width; d.txt_seq = text_len; d.half_dim = head_dim / 2;
    d.img_cos.resize((size_t)d.img_seq * d.half_dim); d.img_sin.resize((size_t)d.img_seq * d.half_dim);
    d.txt_cos.resize((size_t)d.txt_seq * d.half_dim); d.txt_sin.resize((size_t)d.txt_seq * d.half_dim);
    const int halves[3] = { axes_dims[0]/2, axes_dims[1]/2, axes_dims[2]/2 };
    auto fill = [&](std::vector<float> & co, std::vector<float> & si, const std::vector<float> & p0, const std::vector<float> & p1, const std::vector<float> & p2) {
        const int n = (int)p0.size(); std::vector<float> c0((size_t)halves[0]*n),s0(c0.size()),c1((size_t)halves[1]*n),s1(c1.size()),c2((size_t)halves[2]*n),s2(c2.size());
        dit_compute_1d_rope_freqs(c0.data(),s0.data(),p0.data(),n,axes_dims[0],theta);
        dit_compute_1d_rope_freqs(c1.data(),s1.data(),p1.data(),n,axes_dims[1],theta);
        dit_compute_1d_rope_freqs(c2.data(),s2.data(),p2.data(),n,axes_dims[2],theta);
        for(int i=0;i<n;i++) {
            memcpy(co.data() + (size_t)i*d.half_dim, c0.data() + (size_t)i*halves[0], (size_t)halves[0]*sizeof(float));
            memcpy(si.data() + (size_t)i*d.half_dim, s0.data() + (size_t)i*halves[0], (size_t)halves[0]*sizeof(float));
            memcpy(co.data() + (size_t)i*d.half_dim + halves[0], c1.data() + (size_t)i*halves[1], (size_t)halves[1]*sizeof(float));
            memcpy(si.data() + (size_t)i*d.half_dim + halves[0], s1.data() + (size_t)i*halves[1], (size_t)halves[1]*sizeof(float));
            memcpy(co.data() + (size_t)i*d.half_dim + halves[0]+halves[1], c2.data() + (size_t)i*halves[2], (size_t)halves[2]*sizeof(float));
            memcpy(si.data() + (size_t)i*d.half_dim + halves[0]+halves[1], s2.data() + (size_t)i*halves[2], (size_t)halves[2]*sizeof(float));
        }
    };
    std::vector<float> t(text_len); for(int i=0;i<text_len;i++) t[i]=(float)i;
    fill(d.txt_cos,d.txt_sin,t,t,t);
    std::vector<float> p0((size_t)d.img_seq,(float)text_len), p1((size_t)d.img_seq), p2((size_t)d.img_seq);
    for(int h=0;h<height;h++) for(int w=0;w<width;w++) { const int i=h*width+w; p1[i]=(float)(h-(height-height/2)); p2[i]=(float)(w-(width-width/2)); }
    fill(d.img_cos,d.img_sin,p0,p1,p2);
    return d;
}

// Compute 3D factored RoPE for Lumina2/Z-Image models.
// Position scheme (differs from Qwen-Image/FLUX/Wan):
//   Text: axis 0 = sequential [0, 1, ..., cap_len-1], axes 1,2 = zeros (no spatial)
//   Image: axis 0 = constant cap_len, axes 1,2 = 2D grid (row, col)
// Reference: Alpha-VLLM/Lumina-Image-2.0 models/model.py RopeEmbedder
static dit_3d_rope_data dit_compute_lumina2_rope(
    int height, int width, int txt_seq_len,
    int head_dim, const int axes_dims[3], float theta
) {
    dit_3d_rope_data data = {};
    data.img_seq = (int64_t)height * width;
    data.txt_seq = txt_seq_len;
    data.half_dim = head_dim / 2;

    int half_dims[3] = {
        axes_dims[0] / 2,
        axes_dims[1] / 2,
        axes_dims[2] / 2,
    };

    // Allocate output tables (zero-initialized)
    data.img_cos.resize(data.half_dim * data.img_seq, 0.0f);
    data.img_sin.resize(data.half_dim * data.img_seq, 0.0f);
    data.txt_cos.resize(data.half_dim * data.txt_seq, 0.0f);
    data.txt_sin.resize(data.half_dim * data.txt_seq, 0.0f);

    // === Text frequencies ===
    // Axis 0: sequential positions [0, 1, ..., txt_seq_len-1]
    // Axes 1,2: position 0 (no spatial) → cos=1, sin=0
    {
        std::vector<float> txt_pos(txt_seq_len);
        for (int t = 0; t < txt_seq_len; t++) txt_pos[t] = (float)t;

        // Axis 0 frequencies
        std::vector<float> ax0_cos((size_t)half_dims[0] * txt_seq_len);
        std::vector<float> ax0_sin((size_t)half_dims[0] * txt_seq_len);
        dit_compute_1d_rope_freqs(ax0_cos.data(), ax0_sin.data(),
            txt_pos.data(), txt_seq_len, axes_dims[0], theta);

        // Axes 1,2: position=0 → angle=0 → cos=1, sin=0
        // Compute once for position 0
        float zero_pos = 0.0f;
        std::vector<float> ax1_cos(half_dims[1]), ax1_sin(half_dims[1]);
        std::vector<float> ax2_cos(half_dims[2]), ax2_sin(half_dims[2]);
        dit_compute_1d_rope_freqs(ax1_cos.data(), ax1_sin.data(), &zero_pos, 1, axes_dims[1], theta);
        dit_compute_1d_rope_freqs(ax2_cos.data(), ax2_sin.data(), &zero_pos, 1, axes_dims[2], theta);

        // Combine: [txt_seq, half_dim] with half_dim varying fastest
        for (int t = 0; t < txt_seq_len; t++) {
            // Axis 0 dims
            for (int j = 0; j < half_dims[0]; j++) {
                data.txt_cos[t * data.half_dim + j] = ax0_cos[t * half_dims[0] + j];
                data.txt_sin[t * data.half_dim + j] = ax0_sin[t * half_dims[0] + j];
            }
            // Axis 1 dims (all same: position=0)
            for (int j = 0; j < half_dims[1]; j++) {
                int out_j = half_dims[0] + j;
                data.txt_cos[t * data.half_dim + out_j] = ax1_cos[j];
                data.txt_sin[t * data.half_dim + out_j] = ax1_sin[j];
            }
            // Axis 2 dims (all same: position=0)
            for (int j = 0; j < half_dims[2]; j++) {
                int out_j = half_dims[0] + half_dims[1] + j;
                data.txt_cos[t * data.half_dim + out_j] = ax2_cos[j];
                data.txt_sin[t * data.half_dim + out_j] = ax2_sin[j];
            }
        }
    }

    // === Image frequencies ===
    // Axis 0: constant position = txt_seq_len (all image tokens share this)
    // Axes 1,2: 2D grid (row, col) positions in row-major raster order
    {
        // Axis 0: constant position = txt_seq_len
        float img_ax0_pos = (float)txt_seq_len;
        std::vector<float> ax0_cos(half_dims[0]), ax0_sin(half_dims[0]);
        dit_compute_1d_rope_freqs(ax0_cos.data(), ax0_sin.data(), &img_ax0_pos, 1, axes_dims[0], theta);

        // Axis 1: height positions [0, 1, ..., height-1]
        std::vector<float> h_pos(height);
        for (int i = 0; i < height; i++) h_pos[i] = (float)i;
        std::vector<float> h_cos((size_t)half_dims[1] * height);
        std::vector<float> h_sin((size_t)half_dims[1] * height);
        dit_compute_1d_rope_freqs(h_cos.data(), h_sin.data(), h_pos.data(), height, axes_dims[1], theta);

        // Axis 2: width positions [0, 1, ..., width-1]
        std::vector<float> w_pos(width);
        for (int i = 0; i < width; i++) w_pos[i] = (float)i;
        std::vector<float> w_cos((size_t)half_dims[2] * width);
        std::vector<float> w_sin((size_t)half_dims[2] * width);
        dit_compute_1d_rope_freqs(w_cos.data(), w_sin.data(), w_pos.data(), width, axes_dims[2], theta);

        // Combine in row-major order: (row, col) = (h, w)
        for (int h = 0; h < height; h++) {
            for (int w = 0; w < width; w++) {
                int64_t seq_idx = (int64_t)h * width + w;

                // Axis 0: constant (same for all image patches)
                for (int j = 0; j < half_dims[0]; j++) {
                    data.img_cos[seq_idx * data.half_dim + j] = ax0_cos[j];
                    data.img_sin[seq_idx * data.half_dim + j] = ax0_sin[j];
                }
                // Axis 1: height
                for (int j = 0; j < half_dims[1]; j++) {
                    int out_j = half_dims[0] + j;
                    data.img_cos[seq_idx * data.half_dim + out_j] = h_cos[h * half_dims[1] + j];
                    data.img_sin[seq_idx * data.half_dim + out_j] = h_sin[h * half_dims[1] + j];
                }
                // Axis 2: width
                for (int j = 0; j < half_dims[2]; j++) {
                    int out_j = half_dims[0] + half_dims[1] + j;
                    data.img_cos[seq_idx * data.half_dim + out_j] = w_cos[w * half_dims[2] + j];
                    data.img_sin[seq_idx * data.half_dim + out_j] = w_sin[w * half_dims[2] + j];
                }
            }
        }
    }

    return data;
}

// FLUX/Klein 2D RoPE computation
// Text: all positions (0,0,0) → identity rotation (no positional encoding from DiT)
// Image: axis 0 (t) = 0, axis 1 (y) = row, axis 2 (x) = col
// Only img_cos/img_sin are populated (text gets no rope in FLUX architecture)
static dit_3d_rope_data dit_compute_flux_rope(
    int height, int width,
    int head_dim, const int axes_dims[3], float theta
) {
    dit_3d_rope_data data = {};
    data.img_seq = (int64_t)height * width;
    data.txt_seq = 0;  // FLUX text tokens don't get RoPE
    data.half_dim = head_dim / 2;

    int half_dims[3] = {
        axes_dims[0] / 2,
        axes_dims[1] / 2,
        axes_dims[2] / 2,
    };

    // Allocate image cos/sin tables
    data.img_cos.resize(data.half_dim * data.img_seq, 0.0f);
    data.img_sin.resize(data.half_dim * data.img_seq, 0.0f);

    // Axis 0 (temporal): position = 0 for all patches (single frame)
    float zero_pos = 0.0f;
    std::vector<float> ax0_cos(half_dims[0]), ax0_sin(half_dims[0]);
    dit_compute_1d_rope_freqs(ax0_cos.data(), ax0_sin.data(), &zero_pos, 1, axes_dims[0], theta);

    // Axis 1 (height): positions [0, 1, ..., height-1]
    std::vector<float> h_pos(height);
    for (int i = 0; i < height; i++) h_pos[i] = (float)i;
    std::vector<float> h_cos((size_t)half_dims[1] * height);
    std::vector<float> h_sin((size_t)half_dims[1] * height);
    dit_compute_1d_rope_freqs(h_cos.data(), h_sin.data(), h_pos.data(), height, axes_dims[1], theta);

    // Axis 2 (width): positions [0, 1, ..., width-1]
    std::vector<float> w_pos(width);
    for (int i = 0; i < width; i++) w_pos[i] = (float)i;
    std::vector<float> w_cos((size_t)half_dims[2] * width);
    std::vector<float> w_sin((size_t)half_dims[2] * width);
    dit_compute_1d_rope_freqs(w_cos.data(), w_sin.data(), w_pos.data(), width, axes_dims[2], theta);

    // Combine in row-major order: (row, col) = (h, w)
    for (int h = 0; h < height; h++) {
        for (int w = 0; w < width; w++) {
            int64_t seq_idx = (int64_t)h * width + w;

            // Axis 0: temporal (same for all patches, position=0)
            for (int j = 0; j < half_dims[0]; j++) {
                data.img_cos[seq_idx * data.half_dim + j] = ax0_cos[j];
                data.img_sin[seq_idx * data.half_dim + j] = ax0_sin[j];
            }
            // Axis 1: height
            for (int j = 0; j < half_dims[1]; j++) {
                int out_j = half_dims[0] + j;
                data.img_cos[seq_idx * data.half_dim + out_j] = h_cos[h * half_dims[1] + j];
                data.img_sin[seq_idx * data.half_dim + out_j] = h_sin[h * half_dims[1] + j];
            }
            // Axis 2: width
            for (int j = 0; j < half_dims[2]; j++) {
                int out_j = half_dims[0] + half_dims[1] + j;
                data.img_cos[seq_idx * data.half_dim + out_j] = w_cos[w * half_dims[2] + j];
                data.img_sin[seq_idx * data.half_dim + out_j] = w_sin[w * half_dims[2] + j];
            }
        }
    }

    return data;
}

// Compute Krea-2-Turbo 3-axis factored RoPE.
// Position scheme (## 3-Axis RoPE in the Task 1 resolved-arch note):
//   Image: (t=0, h=row, w=col), grid = H/(8*patch) x W/(8*patch), flattened row-major.
//   Text:  (0, 0, 0) on every axis -> identity rotation (cos=1, sin=0).
// The image half is exactly dit_compute_3d_rope with num_frames=1 and no centering;
// only the text half differs from every other arch (they place text after the grid).
static dit_3d_rope_data dit_compute_krea2_rope(
    int height, int width, int txt_seq_len,
    int head_dim, const int axes_dims[3], float theta
) {
    dit_3d_rope_data data = dit_compute_3d_rope(1, height, width, txt_seq_len,
        head_dim, axes_dims, theta, /*scale_rope=*/false);

    // Text tokens sit at the origin on all three axes: angle 0 everywhere.
    std::fill(data.txt_cos.begin(), data.txt_cos.end(), 1.0f);
    std::fill(data.txt_sin.begin(), data.txt_sin.end(), 0.0f);

    return data;
}

// ── Krea-2 in-context reference stream: per-token FLOAT positions ───────────
//
// The grid-shaped builder above cannot express the in-context stream: it has
// ONE frame index and ONE (h, w) grid, whereas [ text | ref_1..ref_N | target ]
// has N+1 image blocks with different frame ids, different grids, and
// FRACTIONAL centering offsets on the ref blocks. This builder emits one float
// (frame, h, w) triple per image token instead.
//
// Rule (ComfyUI krea2edit `_imgids` / `_imgids_offset`, and the trainer's
// `fit_refs: true` default the released v1.2 weights were trained with):
//
//   target : frame 0,   (r, c)                       r < th, c < tw
//   ref i  : frame i+1, (r + off_h, c + off_w)       i 0-based -> frames 1..N
//            off_h = max(0, (th - gh) / 2)   off_w = max(0, (tw - gw) / 2)
//
// `(th - gh)` odd gives a half-integer offset (e.g. 1.5). That is deliberate:
// RoPE is continuous, so a half-token position is exact, not an approximation.
// Text tokens are handled separately (they sit at the origin on all axes).
//
// Output order is STREAM order -- all of ref_1's tokens, then ref_2's, ...,
// then the target's -- row-major within each block, matching both the token
// concatenation in llama_dit_build_graph and the reference's
// `torch.cat(src_toks + [tgt_tok], dim=1)`.
void dit_krea2_build_ref_positions(
    int target_h, int target_w,
    const llama_krea2_ref_grid * refs, int n_refs,
    std::vector<dit_krea2_token_pos> & out
) {
    out.clear();
    for (int i = 0; i < n_refs; i++) {
        const int gh = refs[i].gh;
        const int gw = refs[i].gw;
        const float off_h = std::max(0.0f, (float)(target_h - gh) / 2.0f);
        const float off_w = std::max(0.0f, (float)(target_w - gw) / 2.0f);
        for (int r = 0; r < gh; r++) {
            for (int c = 0; c < gw; c++) {
                out.push_back({ (float)(i + 1), (float)r + off_h, (float)c + off_w });
            }
        }
    }
    for (int r = 0; r < target_h; r++) {
        for (int c = 0; c < target_w; c++) {
            out.push_back({ 0.0f, (float)r, (float)c });
        }
    }
}

// Krea-2 3-axis factored RoPE over an explicit per-token position list.
// Numerically identical to dit_compute_krea2_rope when `img_pos` is the plain
// target grid: dit_compute_1d_rope_freqs is evaluated with the same float
// position and the same per-axis frequency, so the cos/sin bytes match. The
// text half is the identity rotation, exactly as in the grid builder.
static dit_3d_rope_data dit_compute_krea2_rope_tokens(
    const std::vector<dit_krea2_token_pos> & img_pos, int txt_seq_len,
    int head_dim, const int axes_dims[3], float theta
) {
    dit_3d_rope_data data = {};
    data.img_seq  = (int64_t)img_pos.size();
    data.txt_seq  = txt_seq_len;
    data.half_dim = head_dim / 2;

    const int half_dims[3] = { axes_dims[0] / 2, axes_dims[1] / 2, axes_dims[2] / 2 };

    data.img_cos.resize((size_t)data.half_dim * data.img_seq, 0.0f);
    data.img_sin.resize((size_t)data.half_dim * data.img_seq, 0.0f);
    data.txt_cos.assign((size_t)data.half_dim * data.txt_seq, 1.0f);
    data.txt_sin.assign((size_t)data.half_dim * data.txt_seq, 0.0f);

    std::vector<float> ax_cos((size_t)std::max(std::max(half_dims[0], half_dims[1]), half_dims[2]));
    std::vector<float> ax_sin(ax_cos.size());

    for (int64_t s = 0; s < data.img_seq; s++) {
        const float pos3[3] = { img_pos[(size_t)s].f, img_pos[(size_t)s].h, img_pos[(size_t)s].w };
        int out_j = 0;
        for (int ax = 0; ax < 3; ax++) {
            dit_compute_1d_rope_freqs(ax_cos.data(), ax_sin.data(), &pos3[ax], 1,
                                      axes_dims[ax], theta);
            for (int j = 0; j < half_dims[ax]; j++) {
                data.img_cos[s * data.half_dim + out_j + j] = ax_cos[j];
                data.img_sin[s * data.half_dim + out_j + j] = ax_sin[j];
            }
            out_j += half_dims[ax];
        }
    }

    return data;
}

// Compute FLUX2/Klein 4-axis factored RoPE
// Klein uses 4 axes [T, H, W, L] with dims [32,32,32,32] and theta=2000
// Position IDs: (t=0, h=row, w=col, l=0) for each image patch
// Text tokens get no RoPE (handled separately)
// Append one more RoPE grid (its own T coordinate, its own HxW) to a Klein
// table. Reference images get T = 10 + 10*i while the generated latent keeps
// T=0 -- diffusers Flux2KleinPipeline._prepare_image_ids(scale=10). H/W/L
// axes restart at 0 within each grid, exactly like the reference's
// cartesian_prod per latent.
static void dit_klein_rope_append_grid(
    dit_3d_rope_data & data,
    int t_pos, int height, int width,
    int head_dim, const int axes_dims[4], float theta
) {
    const int half_dims[4] = { axes_dims[0]/2, axes_dims[1]/2, axes_dims[2]/2, axes_dims[3]/2 };
    float t_val = (float)t_pos;
    std::vector<float> t_cos(half_dims[0]), t_sin(half_dims[0]);
    dit_compute_1d_rope_freqs(t_cos.data(), t_sin.data(), &t_val, 1, axes_dims[0], theta);
    std::vector<float> h_pos(height); for (int i = 0; i < height; i++) h_pos[i] = (float)i;
    std::vector<float> h_cos((size_t)half_dims[1]*height), h_sin((size_t)half_dims[1]*height);
    dit_compute_1d_rope_freqs(h_cos.data(), h_sin.data(), h_pos.data(), height, axes_dims[1], theta);
    std::vector<float> w_pos(width); for (int i = 0; i < width; i++) w_pos[i] = (float)i;
    std::vector<float> w_cos((size_t)half_dims[2]*width), w_sin((size_t)half_dims[2]*width);
    dit_compute_1d_rope_freqs(w_cos.data(), w_sin.data(), w_pos.data(), width, axes_dims[2], theta);
    float zero = 0.0f;
    std::vector<float> l_cos(half_dims[3]), l_sin(half_dims[3]);
    dit_compute_1d_rope_freqs(l_cos.data(), l_sin.data(), &zero, 1, axes_dims[3], theta);

    const int64_t half_dim = data.half_dim;
    const int64_t base = data.img_seq;
    data.img_seq += (int64_t)height * width;
    data.img_cos.resize(half_dim * data.img_seq, 0.0f);
    data.img_sin.resize(half_dim * data.img_seq, 0.0f);
    for (int h = 0; h < height; h++) {
        for (int w = 0; w < width; w++) {
            int64_t seq_idx = base + (int64_t)h * width + w;
            int out_j = 0;
            for (int j = 0; j < half_dims[0]; j++, out_j++) {
                data.img_cos[seq_idx*half_dim + out_j] = t_cos[j];
                data.img_sin[seq_idx*half_dim + out_j] = t_sin[j];
            }
            for (int j = 0; j < half_dims[1]; j++, out_j++) {
                data.img_cos[seq_idx*half_dim + out_j] = h_cos[(size_t)h*half_dims[1] + j];
                data.img_sin[seq_idx*half_dim + out_j] = h_sin[(size_t)h*half_dims[1] + j];
            }
            for (int j = 0; j < half_dims[2]; j++, out_j++) {
                data.img_cos[seq_idx*half_dim + out_j] = w_cos[(size_t)w*half_dims[2] + j];
                data.img_sin[seq_idx*half_dim + out_j] = w_sin[(size_t)w*half_dims[2] + j];
            }
            for (int j = 0; j < half_dims[3]; j++, out_j++) {
                data.img_cos[seq_idx*half_dim + out_j] = l_cos[j];
                data.img_sin[seq_idx*half_dim + out_j] = l_sin[j];
            }
        }
    }
}

static dit_3d_rope_data dit_compute_klein_rope(
    int height, int width,
    int head_dim, const int axes_dims[4], float theta,
    int txt_seq = 0
) {
    dit_3d_rope_data data = {};
    data.img_seq = (int64_t)height * width;
    data.txt_seq = txt_seq;
    data.half_dim = head_dim / 2;

    int half_dims[4] = {
        axes_dims[0] / 2,
        axes_dims[1] / 2,
        axes_dims[2] / 2,
        axes_dims[3] / 2,
    };

    // Allocate image cos/sin tables
    data.img_cos.resize(data.half_dim * data.img_seq, 0.0f);
    data.img_sin.resize(data.half_dim * data.img_seq, 0.0f);

    // Axis 0 (temporal): position = 0 for all patches (single frame)
    float zero_pos = 0.0f;
    std::vector<float> ax0_cos(half_dims[0]), ax0_sin(half_dims[0]);
    dit_compute_1d_rope_freqs(ax0_cos.data(), ax0_sin.data(), &zero_pos, 1, axes_dims[0], theta);

    // Axis 1 (height): positions [0, 1, ..., height-1]
    std::vector<float> h_pos(height);
    for (int i = 0; i < height; i++) h_pos[i] = (float)i;
    std::vector<float> h_cos((size_t)half_dims[1] * height);
    std::vector<float> h_sin((size_t)half_dims[1] * height);
    dit_compute_1d_rope_freqs(h_cos.data(), h_sin.data(), h_pos.data(), height, axes_dims[1], theta);

    // Axis 2 (width): positions [0, 1, ..., width-1]
    std::vector<float> w_pos(width);
    for (int i = 0; i < width; i++) w_pos[i] = (float)i;
    std::vector<float> w_cos((size_t)half_dims[2] * width);
    std::vector<float> w_sin((size_t)half_dims[2] * width);
    dit_compute_1d_rope_freqs(w_cos.data(), w_sin.data(), w_pos.data(), width, axes_dims[2], theta);

    // Axis 3 (level): position = 0 for all patches
    std::vector<float> ax3_cos(half_dims[3]), ax3_sin(half_dims[3]);
    dit_compute_1d_rope_freqs(ax3_cos.data(), ax3_sin.data(), &zero_pos, 1, axes_dims[3], theta);

    // Combine all 4 axes for each spatial position
    for (int h = 0; h < height; h++) {
        for (int w = 0; w < width; w++) {
            int64_t seq_idx = (int64_t)h * width + w;
            int out_j = 0;

            // Axis 0: temporal (position=0)
            for (int j = 0; j < half_dims[0]; j++) {
                data.img_cos[seq_idx * data.half_dim + out_j] = ax0_cos[j];
                data.img_sin[seq_idx * data.half_dim + out_j] = ax0_sin[j];
                out_j++;
            }
            // Axis 1: height
            for (int j = 0; j < half_dims[1]; j++) {
                data.img_cos[seq_idx * data.half_dim + out_j] = h_cos[h * half_dims[1] + j];
                data.img_sin[seq_idx * data.half_dim + out_j] = h_sin[h * half_dims[1] + j];
                out_j++;
            }
            // Axis 2: width
            for (int j = 0; j < half_dims[2]; j++) {
                data.img_cos[seq_idx * data.half_dim + out_j] = w_cos[w * half_dims[2] + j];
                data.img_sin[seq_idx * data.half_dim + out_j] = w_sin[w * half_dims[2] + j];
                out_j++;
            }
            // Axis 3: level (position=0)
            for (int j = 0; j < half_dims[3]; j++) {
                data.img_cos[seq_idx * data.half_dim + out_j] = ax3_cos[j];
                data.img_sin[seq_idx * data.half_dim + out_j] = ax3_sin[j];
                out_j++;
            }
        }
    }

    // Text RoPE: axes 0,1,2 are identity (position=0 → cos=1,sin=0), axis 3 (L) = sequence position
    if (txt_seq > 0) {
        data.txt_cos.resize(data.half_dim * txt_seq, 0.0f);
        data.txt_sin.resize(data.half_dim * txt_seq, 0.0f);

        // Compute axis 3 (L) frequencies for each text position
        std::vector<float> txt_pos(txt_seq);
        for (int i = 0; i < txt_seq; i++) txt_pos[i] = (float)i;
        std::vector<float> txt_ax3_cos((size_t)half_dims[3] * txt_seq);
        std::vector<float> txt_ax3_sin((size_t)half_dims[3] * txt_seq);
        dit_compute_1d_rope_freqs(txt_ax3_cos.data(), txt_ax3_sin.data(),
            txt_pos.data(), txt_seq, axes_dims[3], theta);

        int identity_dims = half_dims[0] + half_dims[1] + half_dims[2]; // dims 0-2: identity
        for (int t = 0; t < txt_seq; t++) {
            int64_t base = t * data.half_dim;
            // Axes 0,1,2: position=0 → cos=1.0, sin=0.0 for all frequencies
            for (int j = 0; j < identity_dims; j++) {
                data.txt_cos[base + j] = 1.0f;
                data.txt_sin[base + j] = 0.0f;
            }
            // Axis 3: L = sequence position
            for (int j = 0; j < half_dims[3]; j++) {
                data.txt_cos[base + identity_dims + j] = txt_ax3_cos[t * half_dims[3] + j];
                data.txt_sin[base + identity_dims + j] = txt_ax3_sin[t * half_dims[3] + j];
            }
        }
    }

    return data;
}

// Apply RoPE to a tensor using native ggml ops (GPU-compatible, replaces ggml_map_custom3)
//
// x: [hidden, seq, batch] or [hidden, seq] - the Q or K tensor
//    where hidden = num_heads * head_dim
// cos_table: [half_dim, seq] where half_dim = head_dim/2
// sin_table: [half_dim, seq]
//
// Applies interleaved-pair complex rotation per head:
//   out[h*hd + 2j,   s] = x[h*hd + 2j, s] * cos[j, s] - x[h*hd + 2j+1, s] * sin[j, s]
//   out[h*hd + 2j+1, s] = x[h*hd + 2j, s] * sin[j, s] + x[h*hd + 2j+1, s] * cos[j, s]
//
// Implementation: separates even/odd elements via reshape+permute, applies rotation
// with element-wise mul/sub/add, then recombines. All ops are native ggml and work
// on all backends (CPU, Vulkan, CUDA/ROCM).
static struct ggml_tensor * dit_apply_rope_native(
    struct ggml_context * ctx,
    struct ggml_tensor * x,          // [hidden, seq, batch] or [hidden, seq]
    struct ggml_tensor * cos_table,  // [half_dim, seq]
    struct ggml_tensor * sin_table,  // [half_dim, seq]
    int num_heads,
    int head_dim
) {
    int64_t hidden   = x->ne[0];    // 3072
    int64_t seq      = x->ne[1];    // sequence length
    int64_t batch    = ggml_n_dims(x) >= 3 ? x->ne[2] : 1;
    int64_t half_dim = head_dim / 2; // 64
    int64_t SB       = seq * batch;

    // Flatten batch into seq for uniform processing
    struct ggml_tensor * x_flat = (batch > 1) ? ggml_reshape_2d(ctx, x, hidden, SB) : x;

    // Handle batch>1: expand cos/sin tables via ggml_repeat
    struct ggml_tensor * cos_src = cos_table;
    struct ggml_tensor * sin_src = sin_table;
    if (batch > 1 && cos_table->ne[1] < SB) {
        struct ggml_tensor * repeat_tgt = ggml_new_tensor_2d(ctx, cos_table->type, half_dim, SB);
        cos_src = ggml_repeat(ctx, cos_table, repeat_tgt);
        sin_src = ggml_repeat(ctx, sin_table, repeat_tgt);
    }

    // Step 1: Separate interleaved pairs within each head
    // [hidden, SB] = [2*half_dim*num_heads, SB] → [2, half_dim, num_heads, SB]
    // Element [pair, j, h, s] = x[h*head_dim + 2*j + pair, s]
    struct ggml_tensor * x4d = ggml_reshape_4d(ctx, x_flat, 2, half_dim, num_heads, SB);

    // Step 2: Move pair dim to end for clean separation
    // [2, half_dim, num_heads, SB] → [half_dim, num_heads, SB, 2]
    // permute(ax0=3,ax1=0,ax2=1,ax3=2): ne[3]=ne_in[0]=2, ne[0]=ne_in[1]=half_dim, etc.
    struct ggml_tensor * xp  = ggml_permute(ctx, x4d, 3, 0, 1, 2);
    struct ggml_tensor * xpc = ggml_cont(ctx, xp);
    // xpc: [half_dim, num_heads, SB, 2] contiguous
    // ne[3]=0 plane = real (even) elements, ne[3]=1 plane = imaginary (odd) elements

    // Step 3: Extract real and imaginary parts as separate 3D views
    int64_t plane_bytes = half_dim * num_heads * SB * (int64_t)sizeof(float);
    struct ggml_tensor * x_re = ggml_view_3d(ctx, xpc,
        half_dim, num_heads, SB, xpc->nb[1], xpc->nb[2], 0);
    struct ggml_tensor * x_im = ggml_view_3d(ctx, xpc,
        half_dim, num_heads, SB, xpc->nb[1], xpc->nb[2], plane_bytes);

    // Step 4: Reshape cos/sin for broadcasting over heads
    // [half_dim, SB] → [half_dim, 1, SB] (broadcasts over num_heads dim)
    struct ggml_tensor * cos_b = ggml_reshape_3d(ctx, cos_src, half_dim, 1, SB);
    struct ggml_tensor * sin_b = ggml_reshape_3d(ctx, sin_src, half_dim, 1, SB);

    // Step 5: Apply complex rotation
    // out_re = x_re * cos - x_im * sin
    // out_im = x_re * sin + x_im * cos
    struct ggml_tensor * out_re = ggml_sub(ctx,
        ggml_mul(ctx, x_re, cos_b),
        ggml_mul(ctx, x_im, sin_b));
    struct ggml_tensor * out_im = ggml_add(ctx,
        ggml_mul(ctx, x_re, sin_b),
        ggml_mul(ctx, x_im, cos_b));

    // Step 6: Recombine real and imaginary parts
    // [half_dim, num_heads, SB] → [half_dim, num_heads, SB, 1] for concat
    struct ggml_tensor * out_re_4d = ggml_reshape_4d(ctx, out_re, half_dim, num_heads, SB, 1);
    struct ggml_tensor * out_im_4d = ggml_reshape_4d(ctx, out_im, half_dim, num_heads, SB, 1);
    struct ggml_tensor * combined  = ggml_concat(ctx, out_re_4d, out_im_4d, 3);
    // combined: [half_dim, num_heads, SB, 2]

    // Step 7: Permute back to [2, half_dim, num_heads, SB]
    // permute(ax0=1,ax1=2,ax2=3,ax3=0): ne[1]=ne_in[0]=half_dim, ne[0]=ne_in[3]=2, etc.
    struct ggml_tensor * rearranged = ggml_permute(ctx, combined, 1, 2, 3, 0);
    struct ggml_tensor * result     = ggml_cont(ctx, rearranged);
    // result: [2, half_dim, num_heads, SB] contiguous

    // Step 8: Reshape back to original shape
    if (batch > 1) {
        result = ggml_reshape_3d(ctx, result, hidden, seq, batch);
    } else {
        result = ggml_reshape_2d(ctx, result, hidden, seq);
    }

    return result;
}

// Per-head RoPE application (for Mochi learned frequencies)
// Unlike dit_apply_rope_native which broadcasts cos/sin over heads,
// this function uses per-head cos/sin tables.
// cos_table/sin_table: [half_dim * num_heads, seq] (laid out as [half_dim, num_heads, seq] in 3D)
static struct ggml_tensor * dit_apply_rope_per_head_native(
    struct ggml_context * ctx,
    struct ggml_tensor * x,          // [hidden, seq] where hidden = 2 * half_dim * num_heads
    struct ggml_tensor * cos_table,  // [half_dim * num_heads, seq]
    struct ggml_tensor * sin_table,  // [half_dim * num_heads, seq]
    int num_heads,
    int head_dim
) {
    int64_t hidden   = x->ne[0];    // 3072
    int64_t seq      = x->ne[1];
    int64_t half_dim = head_dim / 2; // 64

    // Reshape x: [hidden, seq] = [2*half_dim*num_heads, seq] → [2, half_dim, num_heads, seq]
    struct ggml_tensor * x4d = ggml_reshape_4d(ctx, x, 2, half_dim, num_heads, seq);

    // Move pair dim to end: [2, half_dim, num_heads, seq] → [half_dim, num_heads, seq, 2]
    struct ggml_tensor * xp  = ggml_permute(ctx, x4d, 3, 0, 1, 2);
    struct ggml_tensor * xpc = ggml_cont(ctx, xp);

    // Extract real and imaginary parts
    int64_t plane_bytes = half_dim * num_heads * seq * (int64_t)sizeof(float);
    struct ggml_tensor * x_re = ggml_view_3d(ctx, xpc,
        half_dim, num_heads, seq, xpc->nb[1], xpc->nb[2], 0);
    struct ggml_tensor * x_im = ggml_view_3d(ctx, xpc,
        half_dim, num_heads, seq, xpc->nb[1], xpc->nb[2], plane_bytes);

    // Reshape cos/sin for per-head application (no broadcasting)
    // [half_dim * num_heads, seq] → [half_dim, num_heads, seq]
    struct ggml_tensor * cos_3d = ggml_reshape_3d(ctx, cos_table, half_dim, num_heads, seq);
    struct ggml_tensor * sin_3d = ggml_reshape_3d(ctx, sin_table, half_dim, num_heads, seq);

    // Apply complex rotation (per-head, no broadcasting)
    struct ggml_tensor * out_re = ggml_sub(ctx,
        ggml_mul(ctx, x_re, cos_3d),
        ggml_mul(ctx, x_im, sin_3d));
    struct ggml_tensor * out_im = ggml_add(ctx,
        ggml_mul(ctx, x_re, sin_3d),
        ggml_mul(ctx, x_im, cos_3d));

    // Recombine: [half_dim, num_heads, seq] → [half_dim, num_heads, seq, 1] → concat → [half_dim, num_heads, seq, 2]
    struct ggml_tensor * out_re_4d = ggml_reshape_4d(ctx, out_re, half_dim, num_heads, seq, 1);
    struct ggml_tensor * out_im_4d = ggml_reshape_4d(ctx, out_im, half_dim, num_heads, seq, 1);
    struct ggml_tensor * combined  = ggml_concat(ctx, out_re_4d, out_im_4d, 3);

    // Permute back: [half_dim, num_heads, seq, 2] → [2, half_dim, num_heads, seq]
    struct ggml_tensor * rearranged = ggml_permute(ctx, combined, 1, 2, 3, 0);
    struct ggml_tensor * result     = ggml_cont(ctx, rearranged);

    // Reshape back to original: [hidden, seq]
    result = ggml_reshape_2d(ctx, result, hidden, seq);

    return result;
}

// Structure to hold RoPE tensors in the GGML graph
struct dit_rope_tensors {
    struct ggml_tensor * img_cos;  // [half_dim, img_seq] or [half_dim*num_heads, img_seq] for Mochi
    struct ggml_tensor * img_sin;  // [half_dim, img_seq] or [half_dim*num_heads, img_seq] for Mochi
    struct ggml_tensor * txt_cos;  // [half_dim, txt_seq]
    struct ggml_tensor * txt_sin;  // [half_dim, txt_seq]
};

// Structure to hold AdaLN modulation parameters
// DiT uses AdaLN-Zero which produces 6 modulation values per block:
//   - shift1, scale1, gate1 for attention
//   - shift2, scale2, gate2 for MLP
struct dit_adaln_params {
    struct ggml_tensor * shift1;
    struct ggml_tensor * scale1;
    struct ggml_tensor * gate1;
    struct ggml_tensor * shift2;
    struct ggml_tensor * scale2;
    struct ggml_tensor * gate2;
};

// Split AdaLN modulation output into 6 components
// Input: modulation tensor [6 * hidden_size, batch]
// Output: 6 tensors of shape [hidden_size, batch] each
static dit_adaln_params dit_split_adaln_modulation(
    struct ggml_context * ctx,
    struct ggml_tensor * modulation,
    int hidden_size,
    float gate_clamp = 0.0f
) {
    dit_adaln_params params = {};

    if (!modulation) return params;

    int64_t batch = modulation->ne[1];

    // Split into 6 equal parts along dimension 0
    // Each part is [hidden_size, batch]
    size_t offset = 0;
    size_t chunk_bytes = hidden_size * ggml_type_size(modulation->type);

    params.shift1 = ggml_view_2d(ctx, modulation, hidden_size, batch,
                                  modulation->nb[1], offset);
    offset += chunk_bytes;

    params.scale1 = ggml_view_2d(ctx, modulation, hidden_size, batch,
                                  modulation->nb[1], offset);
    offset += chunk_bytes;

    params.gate1 = ggml_view_2d(ctx, modulation, hidden_size, batch,
                                 modulation->nb[1], offset);
    offset += chunk_bytes;

    params.shift2 = ggml_view_2d(ctx, modulation, hidden_size, batch,
                                  modulation->nb[1], offset);
    offset += chunk_bytes;

    params.scale2 = ggml_view_2d(ctx, modulation, hidden_size, batch,
                                  modulation->nb[1], offset);
    offset += chunk_bytes;

    params.gate2 = ggml_view_2d(ctx, modulation, hidden_size, batch,
                                 modulation->nb[1], offset);

    // Gate clamping: prevent extreme gate values from quantization error (Q2_K/Q4_K)
    // Well-trained gates are typically ±1-2; clamping to ±gate_clamp is a safety measure
    if (gate_clamp > 0.0f) {
        params.gate1 = ggml_clamp(ctx, params.gate1, -gate_clamp, gate_clamp);
        params.gate2 = ggml_clamp(ctx, params.gate2, -gate_clamp, gate_clamp);
    }

    return params;
}

// Apply AdaLN modulation to normalized input
// Computes: output = norm(x) * (1 + scale) + shift
static struct ggml_tensor * dit_apply_adaln(
    struct ggml_context * ctx,
    struct ggml_tensor * x,           // [hidden_size, seq_len, batch]
    struct ggml_tensor * shift,       // [hidden_size, batch]
    struct ggml_tensor * scale,       // [hidden_size, batch]
    struct ggml_tensor * norm_weight, // [hidden_size] or nullptr
    float norm_eps
) {
    // Apply layer normalization
    x = ggml_norm(ctx, x, norm_eps);

    if (norm_weight) {
        x = ggml_mul(ctx, x, dit_ensure_f32(ctx, norm_weight));
    }

    // Apply modulation: x = x * (1 + scale) + shift
    // scale and shift are [hidden_size, batch], x is [hidden_size, seq_len, batch]
    // Need to broadcast scale/shift across seq_len dimension

    if (scale) {
        // Reshape scale for broadcasting: [hidden_size, batch] -> [hidden_size, 1, batch]
        // ggml_reshape_3d requires contiguous input; AdaLN split views are non-contiguous for batch>1
        struct ggml_tensor * s = ggml_is_contiguous(scale) ? scale : ggml_cont(ctx, scale);
        struct ggml_tensor * scale_broadcast = ggml_reshape_3d(ctx, s,
            s->ne[0], 1, s->ne[1]);

        // x = x * (1 + scale) = x + x * scale (avoids ggml_new_f32 which needs no_alloc=false)
        x = ggml_add(ctx, x, ggml_mul(ctx, x, scale_broadcast));
    }

    if (shift) {
        // Reshape shift for broadcasting: [hidden_size, batch] -> [hidden_size, 1, batch]
        struct ggml_tensor * sh = ggml_is_contiguous(shift) ? shift : ggml_cont(ctx, shift);
        struct ggml_tensor * shift_broadcast = ggml_reshape_3d(ctx, sh,
            sh->ne[0], 1, sh->ne[1]);

        x = ggml_add(ctx, x, shift_broadcast);
    }

    return x;
}

// Apply gating to residual connection
// Computes: output = residual + gate * x
// Handles both 2D [hidden, seq] and 3D [hidden, seq, batch] inputs
static struct ggml_tensor * dit_apply_gate(
    struct ggml_context * ctx,
    struct ggml_tensor * residual,    // [hidden_size, seq_len] or [hidden_size, seq_len, batch]
    struct ggml_tensor * x,           // [hidden_size, seq_len] or [hidden_size, seq_len, batch]
    struct ggml_tensor * gate         // [hidden_size, batch] or [hidden_size, 1]
) {
    if (gate) {
        // Check if inputs are 2D (batch=1 squeezed) or 3D
        bool is_2d = (residual->ne[2] == 1 && residual->ne[3] == 1 && x->ne[2] == 1 && x->ne[3] == 1);

        if (is_2d) {
            // For 2D inputs [hidden, seq], gate is [hidden, 1]
            // Reshape gate to [hidden, 1] for broadcasting
            struct ggml_tensor * g = ggml_is_contiguous(gate) ? gate : ggml_cont(ctx, gate);
            struct ggml_tensor * gate_broadcast = ggml_reshape_2d(ctx, g,
                g->ne[0], 1);
            x = ggml_mul(ctx, x, gate_broadcast);
        } else {
            // For 3D inputs, reshape gate for broadcasting: [hidden_size, batch] -> [hidden_size, 1, batch]
            struct ggml_tensor * g = ggml_is_contiguous(gate) ? gate : ggml_cont(ctx, gate);
            struct ggml_tensor * gate_broadcast = ggml_reshape_3d(ctx, g,
                g->ne[0], 1, g->ne[1]);
            x = ggml_mul(ctx, x, gate_broadcast);
        }
    }

    return ggml_add(ctx, residual, x);
}

// Build attention with optional RoPE and flash attention support
static struct ggml_tensor * dit_build_attention(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    const dit_attention_block * block,
    struct ggml_tensor * rope_freqs,
    int num_heads,
    int head_dim,
    float scale,
    bool use_qk_norm,
    float norm_eps,
    bool use_flash_attn = false
) {
    // Tensor convention: ne[0]=hidden_size, ne[1]=seq_len, ne[2]=batch
    int64_t hidden = x->ne[0];  // hidden_size (= head_dim * num_heads)
    int64_t seq = x->ne[1];     // sequence length
    int64_t batch = x->ne[2];

    // Q, K, V projections
    struct ggml_tensor * q, * k, * v;
    if (block->to_k == nullptr) {
        // Fused QKV: to_q contains [hidden_size, 3*hidden_size] weight
        struct ggml_tensor * qkv = dit_linear(ctx, x, block->to_q, block->to_q_bias);
        // qkv: [3*hidden_size, seq, batch]
        q = ggml_view_2d(ctx, qkv, hidden, seq * batch, qkv->nb[1], 0);
        k = ggml_view_2d(ctx, qkv, hidden, seq * batch, qkv->nb[1], hidden * ggml_element_size(qkv));
        v = ggml_view_2d(ctx, qkv, hidden, seq * batch, qkv->nb[1], 2 * hidden * ggml_element_size(qkv));
        q = ggml_cont(ctx, q);
        k = ggml_cont(ctx, k);
        v = ggml_cont(ctx, v);
        if (batch > 1) {
            q = ggml_reshape_3d(ctx, q, hidden, seq, batch);
            k = ggml_reshape_3d(ctx, k, hidden, seq, batch);
            v = ggml_reshape_3d(ctx, v, hidden, seq, batch);
        }
    } else {
        q = dit_linear(ctx, x, block->to_q, block->to_q_bias);
        k = dit_linear(ctx, x, block->to_k, block->to_k_bias);
        v = dit_linear(ctx, x, block->to_v, block->to_v_bias);
    }

    // Per-head QK normalization
    if (use_qk_norm && block->q_norm && block->k_norm) {
        q = dit_qk_norm(ctx, q, block->q_norm, num_heads, head_dim, norm_eps);
        k = dit_qk_norm(ctx, k, block->k_norm, num_heads, head_dim, norm_eps);
    }

    // Reshape for multi-head attention: [hidden, seq, batch] -> [head_dim, num_heads, seq, batch]
    q = ggml_reshape_4d(ctx, q, head_dim, num_heads, seq, batch);
    k = ggml_reshape_4d(ctx, k, head_dim, num_heads, seq, batch);
    v = ggml_reshape_4d(ctx, v, head_dim, num_heads, seq, batch);

    // Apply RoPE if provided
    if (rope_freqs) {
        q = ggml_permute(ctx, q, 0, 2, 1, 3);
        k = ggml_permute(ctx, k, 0, 2, 1, 3);

        q = ggml_rope(ctx, q, rope_freqs, head_dim, GGML_ROPE_TYPE_NEOX);
        k = ggml_rope(ctx, k, rope_freqs, head_dim, GGML_ROPE_TYPE_NEOX);

        q = ggml_permute(ctx, q, 0, 2, 1, 3);
        k = ggml_permute(ctx, k, 0, 2, 1, 3);
    }

    // Permute for attention: [head_dim, num_heads, seq, batch] -> [head_dim, seq, num_heads, batch]
    q = ggml_permute(ctx, q, 0, 2, 1, 3);
    k = ggml_permute(ctx, k, 0, 2, 1, 3);
    v = ggml_permute(ctx, v, 0, 2, 1, 3);

    if (use_flash_attn) {
        // Fused flash attention
        // Output: [head_dim, num_heads, seq, batch] (contiguous)
        x = ggml_flash_attn_ext(ctx, q, k, v, nullptr, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(x, GGML_PREC_F32);
        x = ggml_reshape_3d(ctx, x, hidden, seq, batch);
    } else {
        // Manual attention: scale Q, QK^T, softmax, AV
        q = ggml_cont(ctx, q);
        k = ggml_cont(ctx, k);
        q = ggml_scale(ctx, q, scale);
        struct ggml_tensor * attn = ggml_mul_mat(ctx, k, q);
        attn = ggml_soft_max(ctx, attn);
        x = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), attn);
        // [head_dim, seq, num_heads, batch] -> [head_dim, num_heads, seq, batch]
        x = ggml_permute(ctx, x, 0, 2, 1, 3);
        x = ggml_cont(ctx, x);
        x = ggml_reshape_3d(ctx, x, hidden, seq, batch);
    }

    // Output projection: [hidden, seq, batch] -> [hidden, seq, batch]
    x = dit_linear(ctx, x, block->to_out, block->to_out_bias);

    return x;
}

// Build MLP block
// use_swiglu: if true, use SiLU gating (SwiGLU) instead of GELU gating (GEGLU)
//   FLUX/Klein/Chroma/Z-Image/SD3 use SwiGLU: x * silu(gate)
//   UNet/ControlNet/PixArt/Wan use GEGLU: x * gelu(gate)
static struct ggml_tensor * dit_build_mlp(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    const dit_mlp_block * block,
    float fc2_scale = 1.0f,
    float fc1_scale = 1.0f,
    bool use_swiglu = false
) {
    // SwiGLU: silu(fc1(x)) * fc1_gate(x) → fc2 (AuraFlow — uses separate gate weight)
    if (block->fc1_gate) {
        struct ggml_tensor * gate = dit_silu(ctx, dit_linear(ctx, x, block->fc1, block->fc1_bias, fc1_scale));
        x = dit_linear(ctx, x, block->fc1_gate, block->fc1_gate_bias, fc1_scale);
        x = ggml_mul(ctx, gate, x);
        return dit_linear(ctx, x, block->fc2, block->fc2_bias, fc2_scale);
    }

    // Transformer MLP with gated activation auto-detection
    // fc1_scale/fc2_scale: precision scaling to reduce quantization error
    x = dit_linear(ctx, x, block->fc1, block->fc1_bias, fc1_scale);

    // Auto-detect gated MLP: fc1 output dim is 2x fc2 input dim
    // Gated MLP projects to 2*intermediate, splits into hidden+gate
    // SwiGLU (FLUX/SD3): hidden * silu(gate), GEGLU (UNet): hidden * gelu(gate)
    bool is_gated = block->fc2 && block->fc1 &&
                    block->fc1->ne[1] == 2 * block->fc2->ne[0];
    if (is_gated) {
        if (use_swiglu) {
            // SwiGLU: silu(first_half) * second_half — matches BFL FLUX/FLUX2 convention
            // BFL model.py: x1, x2 = x.chunk(2); return F.silu(x1) * x2
            x = ggml_swiglu(ctx, x);
        } else {
            // GEGLU: first_half * gelu(second_half) — matches Diffusers UNet convention
            x = ggml_geglu_swapped(ctx, x);
        }
    } else {
        x = dit_gelu(ctx, x);
    }

    x = dit_linear(ctx, x, block->fc2, block->fc2_bias, fc2_scale);
    return x;
}

// Build cross-attention layer: Q from image patches, K/V from text embeddings
// No RoPE applied (cross-attention doesn't use positional encoding between modalities)
// Supports both flash attention and manual attention paths
// Optional IP-Adapter: ip_k/ip_v are pre-computed K,V [cross_attn_dim, n_ip_tokens]
static struct ggml_tensor * dit_build_cross_attention(
    struct ggml_context * ctx,
    struct ggml_tensor * x,          // Query source: [hidden_size, seq_x, batch]
    struct ggml_tensor * context,    // Key/Value source: [context_dim, seq_ctx, batch]
    const dit_attention_block * block,
    int num_heads,
    int head_dim,
    float scale,
    bool use_qk_norm,
    float norm_eps,
    bool use_flash_attn = false,
    struct ggml_tensor * ip_k = nullptr,
    struct ggml_tensor * ip_v = nullptr,
    float ip_scale = 0.0f
) {
    int64_t seq_x   = x->ne[1];
    int64_t batch   = x->ne[2];
    int64_t seq_ctx = context->ne[1];

    // Q from image patches
    struct ggml_tensor * q = dit_linear(ctx, x, block->to_q, block->to_q_bias);

    // K, V from text context
    struct ggml_tensor * k = dit_linear(ctx, context, block->to_k, block->to_k_bias);
    struct ggml_tensor * v = dit_linear(ctx, context, block->to_v, block->to_v_bias);

    // QK normalization
    if (use_qk_norm && block->q_norm && block->k_norm) {
        // Detect if weights are full-hidden (Wan) vs per-head (FLUX/SD3)
        if (block->q_norm->ne[0] == q->ne[0]) {
            // Full-hidden RMSNorm (Wan): weight shape [hidden_size]
            struct ggml_tensor * qn = block->q_norm;
            struct ggml_tensor * kn = block->k_norm;
            if (qn->type != GGML_TYPE_F32) { qn = ggml_cast(ctx, qn, GGML_TYPE_F32); }
            if (kn->type != GGML_TYPE_F32) { kn = ggml_cast(ctx, kn, GGML_TYPE_F32); }
            q = ggml_mul(ctx, ggml_rms_norm(ctx, q, norm_eps), qn);
            k = ggml_mul(ctx, ggml_rms_norm(ctx, k, norm_eps), kn);
        } else {
            // Per-head RMSNorm (FLUX/SD3): weight shape [head_dim]
            q = dit_qk_norm(ctx, q, block->q_norm, num_heads, head_dim, norm_eps);
            k = dit_qk_norm(ctx, k, block->k_norm, num_heads, head_dim, norm_eps);
        }
    }

    // Reshape for multi-head attention
    int64_t q_hidden = q->ne[0];
    q = ggml_reshape_4d(ctx, q, head_dim, num_heads, seq_x, batch);
    k = ggml_reshape_4d(ctx, k, head_dim, num_heads, seq_ctx, batch);
    v = ggml_reshape_4d(ctx, v, head_dim, num_heads, seq_ctx, batch);

    // Permute for attention: [head_dim, seq, num_heads, batch]
    q = ggml_permute(ctx, q, 0, 2, 1, 3);
    k = ggml_permute(ctx, k, 0, 2, 1, 3);
    v = ggml_permute(ctx, v, 0, 2, 1, 3);

    struct ggml_tensor * attn_out;

    if (use_flash_attn) {
        // Flash attention handles cross-attention (seq_q != seq_k) natively
        attn_out = ggml_flash_attn_ext(ctx, q, k, v, nullptr, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(attn_out, GGML_PREC_F32);
        attn_out = ggml_reshape_3d(ctx, attn_out, q_hidden, seq_x, batch);
    } else {
        // Manual attention: scale Q, QK^T, softmax, AV
        q = ggml_cont(ctx, q);  // permuted tensor must be contiguous for ggml_scale
        k = ggml_cont(ctx, k);
        q = ggml_scale(ctx, q, scale);
        struct ggml_tensor * attn = ggml_mul_mat(ctx, k, q);
        attn = ggml_soft_max(ctx, attn);
        attn_out = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), attn);
        // [head_dim, seq_x, num_heads, batch] -> [head_dim, num_heads, seq_x, batch]
        attn_out = ggml_permute(ctx, attn_out, 0, 2, 1, 3);
        attn_out = ggml_cont(ctx, attn_out);
        attn_out = ggml_reshape_3d(ctx, attn_out, q_hidden, seq_x, batch);
    }

    // IP-Adapter decoupled cross-attention (if provided)
    if (ip_k && ip_v && ip_scale > 0.0f) {
        int64_t seq_ip = ip_k->ne[1];

        // Reshape IP K,V for multi-head: [head_dim, num_heads, seq_ip, 1]
        struct ggml_tensor * ipk = ggml_reshape_4d(ctx, ip_k, head_dim, num_heads, seq_ip, 1);
        struct ggml_tensor * ipv = ggml_reshape_4d(ctx, ip_v, head_dim, num_heads, seq_ip, 1);

        // Permute: [head_dim, seq_ip, num_heads, 1]
        ipk = ggml_permute(ctx, ipk, 0, 2, 1, 3);
        ipv = ggml_permute(ctx, ipv, 0, 2, 1, 3);
        ipk = ggml_cont(ctx, ipk);
        ipv = ggml_cont(ctx, ipv);

        // Need Q in manual attention format for IP
        // For flash attn path, Q is still in permuted-but-not-contiguous form
        // For manual path, Q is already contiguous and scaled
        struct ggml_tensor * q_for_ip;
        if (use_flash_attn) {
            // Q from flash path is [head_dim, seq_x, num_heads, batch] (permuted, not cont)
            // We need cont + scale for manual IP attention
            q_for_ip = ggml_cont(ctx, ggml_permute(ctx,
                ggml_reshape_4d(ctx, dit_linear(ctx, x, block->to_q, block->to_q_bias),
                    head_dim, num_heads, seq_x, batch),
                0, 2, 1, 3));
            q_for_ip = ggml_scale(ctx, q_for_ip, scale);
        } else {
            // Already have scaled, contiguous Q from the manual path
            q_for_ip = q;
        }

        struct ggml_tensor * ip_attn = ggml_mul_mat(ctx, ipk, q_for_ip);
        ip_attn = ggml_soft_max(ctx, ip_attn);
        struct ggml_tensor * ip_out = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, ipv)), ip_attn);

        ip_out = ggml_permute(ctx, ip_out, 0, 2, 1, 3);
        ip_out = ggml_cont(ctx, ip_out);
        ip_out = ggml_reshape_3d(ctx, ip_out, q_hidden, seq_x, batch);

        // Add scaled IP contribution before output projection
        ip_out = ggml_scale(ctx, ip_out, ip_scale);
        attn_out = ggml_add(ctx, attn_out, ip_out);
    }

    // Output projection: attn_out is [hidden, seq_x, batch]
    attn_out = dit_linear(ctx, attn_out, block->to_out, block->to_out_bias);

    return attn_out;
}

// 9-parameter AdaLN modulation for cross-attention DiT blocks (Wan)
// Produces 3 sets of (shift, scale, gate) for self-attn, cross-attn, and FFN
struct dit_adaln_params_9 {
    struct ggml_tensor * shift1, * scale1, * gate1;  // Self-attention
    struct ggml_tensor * shift2, * scale2, * gate2;  // Cross-attention
    struct ggml_tensor * shift3, * scale3, * gate3;  // FFN
};

static dit_adaln_params_9 dit_split_adaln_modulation_9(
    struct ggml_context * ctx,
    struct ggml_tensor * modulation,
    int hidden_size
) {
    dit_adaln_params_9 params = {};
    if (!modulation) return params;

    int64_t batch = modulation->ne[1];
    size_t offset = 0;
    size_t chunk_bytes = hidden_size * ggml_type_size(modulation->type);

    params.shift1 = ggml_view_2d(ctx, modulation, hidden_size, batch, modulation->nb[1], offset);
    offset += chunk_bytes;
    params.scale1 = ggml_view_2d(ctx, modulation, hidden_size, batch, modulation->nb[1], offset);
    offset += chunk_bytes;
    params.gate1 = ggml_view_2d(ctx, modulation, hidden_size, batch, modulation->nb[1], offset);
    offset += chunk_bytes;
    params.shift2 = ggml_view_2d(ctx, modulation, hidden_size, batch, modulation->nb[1], offset);
    offset += chunk_bytes;
    params.scale2 = ggml_view_2d(ctx, modulation, hidden_size, batch, modulation->nb[1], offset);
    offset += chunk_bytes;
    params.gate2 = ggml_view_2d(ctx, modulation, hidden_size, batch, modulation->nb[1], offset);
    offset += chunk_bytes;
    params.shift3 = ggml_view_2d(ctx, modulation, hidden_size, batch, modulation->nb[1], offset);
    offset += chunk_bytes;
    params.scale3 = ggml_view_2d(ctx, modulation, hidden_size, batch, modulation->nb[1], offset);
    offset += chunk_bytes;
    params.gate3 = ggml_view_2d(ctx, modulation, hidden_size, batch, modulation->nb[1], offset);

    return params;
}

// Build cross-attention DiT block (Wan 2.1/2.2)
// Architecture per block:
//   1. AdaLN modulation from timestep → 9 params (3 x shift/scale/gate)
//   2. RMSNorm + AdaLN → self-attention (with 3D RoPE) → gated residual
//   3. RMSNorm + AdaLN → cross-attention (Q from patches, K/V from text) → gated residual
//   4. RMSNorm + AdaLN → FFN (SiLU gated MLP) → gated residual
static struct ggml_tensor * dit_build_cross_attn_block(
    struct ggml_context * ctx,
    struct ggml_tensor * x,            // [hidden_size, seq_len, batch]
    struct ggml_tensor * text_embed,   // [context_dim, txt_seq, batch]
    struct ggml_tensor * t_emb,        // [hidden_size, batch] timestep embedding
    const dit_cross_attn_block * block,
    const dit_rope_tensors * rope,     // 3D RoPE tables (only for self-attention)
    int num_heads,
    int head_dim,
    int hidden_size,
    float norm_eps,
    bool use_flash_attn
) {
    float scale = 1.0f / sqrtf((float)head_dim);

    // Compute 9-parameter AdaLN modulation from timestep
    struct ggml_tensor * adaln_out = dit_silu(ctx, t_emb);
    adaln_out = dit_linear(ctx, adaln_out, block->adaln.silu_linear, block->adaln.silu_linear_bias);
    dit_adaln_params_9 mod = dit_split_adaln_modulation_9(ctx, adaln_out, hidden_size);

    // === Self-Attention Path ===
    struct ggml_tensor * residual = x;

    // Pre-norm + AdaLN modulation
    x = dit_apply_adaln(ctx, x, mod.shift1, mod.scale1, block->norm1, norm_eps);

    {
        // Q, K, V projections from image patches
        struct ggml_tensor * q = dit_linear(ctx, x, block->self_attn.to_q, block->self_attn.to_q_bias);
        struct ggml_tensor * k = dit_linear(ctx, x, block->self_attn.to_k, block->self_attn.to_k_bias);
        struct ggml_tensor * v = dit_linear(ctx, x, block->self_attn.to_v, block->self_attn.to_v_bias);

        // Per-head QK normalization
        if (block->self_attn.q_norm && block->self_attn.k_norm) {
            q = dit_qk_norm(ctx, q, block->self_attn.q_norm, num_heads, head_dim, norm_eps);
            k = dit_qk_norm(ctx, k, block->self_attn.k_norm, num_heads, head_dim, norm_eps);
        }

        // Apply native 3D RoPE to Q and K
        if (rope && rope->img_cos && rope->img_sin) {
            q = dit_apply_rope_native(ctx, q, rope->img_cos, rope->img_sin, num_heads, head_dim);
            k = dit_apply_rope_native(ctx, k, rope->img_cos, rope->img_sin, num_heads, head_dim);
        }

        // Reshape for multi-head attention
        int64_t seq_len = x->ne[1];
        int64_t batch = x->ne[2];
        q = ggml_reshape_4d(ctx, q, head_dim, num_heads, seq_len, batch);
        k = ggml_reshape_4d(ctx, k, head_dim, num_heads, seq_len, batch);
        v = ggml_reshape_4d(ctx, v, head_dim, num_heads, seq_len, batch);

        // Permute for attention: [head_dim, seq_len, num_heads, batch]
        q = ggml_permute(ctx, q, 0, 2, 1, 3);
        k = ggml_permute(ctx, k, 0, 2, 1, 3);
        v = ggml_permute(ctx, v, 0, 2, 1, 3);

        if (use_flash_attn) {
            x = ggml_flash_attn_ext(ctx, q, k, v, nullptr, scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_prec(x, GGML_PREC_F32);
            x = ggml_reshape_3d(ctx, x, hidden_size, seq_len, batch);
        } else {
            q = ggml_cont(ctx, q);  // permuted tensor must be contiguous for ggml_scale
            k = ggml_cont(ctx, k);
            q = ggml_scale(ctx, q, scale);
            struct ggml_tensor * attn = ggml_mul_mat(ctx, k, q);
            attn = ggml_soft_max(ctx, attn);
            x = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), attn);
            x = ggml_permute(ctx, x, 0, 2, 1, 3);
            x = ggml_cont(ctx, x);
            x = ggml_reshape_3d(ctx, x, hidden_size, seq_len, batch);
        }

        // Transpose to [seq_len, hidden, batch] then back
        x = ggml_permute(ctx, x, 1, 0, 2, 3);
        x = ggml_cont(ctx, x);

        // Output projection
        x = dit_linear(ctx, x, block->self_attn.to_out, block->self_attn.to_out_bias);
    }

    // Gated residual
    x = dit_apply_gate(ctx, residual, x, mod.gate1);

    // === Cross-Attention Path ===
    residual = x;

    // Pre-norm + AdaLN modulation
    x = dit_apply_adaln(ctx, x, mod.shift2, mod.scale2, block->norm2, norm_eps);

    // Cross-attention: Q from image patches, K/V from text (NO RoPE)
    x = dit_build_cross_attention(ctx, x, text_embed, &block->cross_attn,
                                  num_heads, head_dim, scale, true, norm_eps, use_flash_attn);

    // Gated residual
    x = dit_apply_gate(ctx, residual, x, mod.gate2);

    // === FFN Path ===
    residual = x;

    // Pre-norm + AdaLN modulation
    x = dit_apply_adaln(ctx, x, mod.shift3, mod.scale3, block->norm3, norm_eps);

    // FFN (SiLU gated MLP)
    x = dit_build_mlp(ctx, x, &block->mlp);

    // Gated residual
    x = dit_apply_gate(ctx, residual, x, mod.gate3);

    return x;
}

// Build Wan video DiT block
// Architecture per block (differs from generic cross-attn DiT):
//   1. t_mod * static_modulation → 6 params (shift/scale/gate for self-attn + FFN)
//   2. Modulated input → self-attention (with 3D RoPE) → gated residual
//   3. Cross-attention (Q from patches, K/V from text, NO modulation) → plain residual
//   4. LayerNorm (norm3) + modulation → FFN (GELU MLP) → gated residual
// Key differences from generic cross-attn block:
//   - Uses shared time_projection output * per-block learnable scale (not per-block MLP)
//   - 6 modulation params, not 9 (cross-attn has no modulation)
//   - QK norm is full-hidden RMSNorm (not per-head)
//   - Self-attn modulates input directly (no explicit norm weights)
static struct ggml_tensor * dit_build_wan_block(
    struct ggml_context * ctx,
    struct ggml_tensor * x,            // [hidden_size, seq_len, batch]
    struct ggml_tensor * text_embed,   // [hidden_size, txt_seq, batch]
    struct ggml_tensor * t_mod,        // [6*hidden_size, batch] from time_projection
    const dit_cross_attn_block * block,
    const dit_rope_tensors * rope,     // 3D RoPE tables (only for self-attention)
    int num_heads,
    int head_dim,
    int hidden_size,
    float norm_eps,
    bool use_flash_attn
) {
    float scale = 1.0f / sqrtf((float)head_dim);

    // Compute per-block modulation: t_mod + static_modulation → 6 params
    // t_mod is [6*hidden, batch], static_modulation is [1, 6, hidden] stored as [6*hidden]
    // The modulation is ADDITIVE (per-block learned bias), NOT multiplicative
    struct ggml_tensor * mod = t_mod;
    if (block->static_modulation) {
        // Reshape static_modulation from [1, 6, hidden] to [6*hidden]
        struct ggml_tensor * sm = ggml_reshape_1d(ctx, block->static_modulation, 6 * hidden_size);
        if (sm->type != GGML_TYPE_F32) {
            sm = ggml_cast(ctx, sm, GGML_TYPE_F32);
        }
        mod = ggml_add(ctx, t_mod, sm);
    }

    // Split into 6 modulation params: shift/scale/gate for self-attn + FFN
    int64_t batch = t_mod->ne[1];
    size_t chunk_bytes = hidden_size * sizeof(float);
    size_t offset = 0;

    struct ggml_tensor * shift_msa = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);
    offset += chunk_bytes;
    struct ggml_tensor * scale_msa = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);
    offset += chunk_bytes;
    struct ggml_tensor * gate_msa = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);
    offset += chunk_bytes;
    struct ggml_tensor * shift_mlp = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);
    offset += chunk_bytes;
    struct ggml_tensor * scale_mlp = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);
    offset += chunk_bytes;
    struct ggml_tensor * gate_mlp = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);

    // Make contiguous for broadcasting
    shift_msa = ggml_cont(ctx, shift_msa);
    scale_msa = ggml_cont(ctx, scale_msa);
    gate_msa  = ggml_cont(ctx, gate_msa);
    shift_mlp = ggml_cont(ctx, shift_mlp);
    scale_mlp = ggml_cont(ctx, scale_mlp);
    gate_mlp  = ggml_cont(ctx, gate_mlp);

    // === Self-Attention Path ===
    struct ggml_tensor * residual = x;

    // Parameterless LayerNorm + modulation
    // x_mod = norm(x) * (1 + scale_msa) + shift_msa
    {
        x = ggml_norm(ctx, x, norm_eps);
        struct ggml_tensor * sc = ggml_reshape_3d(ctx, scale_msa, hidden_size, 1, batch);
        struct ggml_tensor * sh = ggml_reshape_3d(ctx, shift_msa, hidden_size, 1, batch);
        x = ggml_add(ctx, x, ggml_mul(ctx, x, sc));
        x = ggml_add(ctx, x, sh);
    }

    {
        // Q, K, V projections from image patches
        struct ggml_tensor * q = dit_linear(ctx, x, block->self_attn.to_q, block->self_attn.to_q_bias);
        struct ggml_tensor * k = dit_linear(ctx, x, block->self_attn.to_k, block->self_attn.to_k_bias);
        struct ggml_tensor * v = dit_linear(ctx, x, block->self_attn.to_v, block->self_attn.to_v_bias);

        // Full-hidden QK normalization (Wan uses RMSNorm on full vector, not per-head)
        if (block->self_attn.q_norm && block->self_attn.k_norm) {
            struct ggml_tensor * qn = block->self_attn.q_norm;
            struct ggml_tensor * kn = block->self_attn.k_norm;
            if (qn->type != GGML_TYPE_F32) { qn = ggml_cast(ctx, qn, GGML_TYPE_F32); }
            if (kn->type != GGML_TYPE_F32) { kn = ggml_cast(ctx, kn, GGML_TYPE_F32); }
            q = ggml_mul(ctx, ggml_rms_norm(ctx, q, norm_eps), qn);
            k = ggml_mul(ctx, ggml_rms_norm(ctx, k, norm_eps), kn);
        }

        // Apply native 3D RoPE to Q and K
        if (rope && rope->img_cos && rope->img_sin) {
            q = dit_apply_rope_native(ctx, q, rope->img_cos, rope->img_sin, num_heads, head_dim);
            k = dit_apply_rope_native(ctx, k, rope->img_cos, rope->img_sin, num_heads, head_dim);
        }

        // Reshape for multi-head attention
        int64_t seq_len = q->ne[1];
        q = ggml_reshape_4d(ctx, q, head_dim, num_heads, seq_len, batch);
        k = ggml_reshape_4d(ctx, k, head_dim, num_heads, seq_len, batch);
        v = ggml_reshape_4d(ctx, v, head_dim, num_heads, seq_len, batch);

        // Permute: [head_dim, num_heads, seq, batch] → [head_dim, seq, num_heads, batch]
        q = ggml_permute(ctx, q, 0, 2, 1, 3);
        k = ggml_permute(ctx, k, 0, 2, 1, 3);
        v = ggml_permute(ctx, v, 0, 2, 1, 3);

        if (use_flash_attn) {
            x = ggml_flash_attn_ext(ctx, q, k, v, nullptr, scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_prec(x, GGML_PREC_F32);
            x = ggml_reshape_3d(ctx, x, hidden_size, seq_len, batch);
        } else {
            q = ggml_cont(ctx, q);  // permuted tensor must be contiguous for ggml_scale
            k = ggml_cont(ctx, k);
            q = ggml_scale(ctx, q, scale);
            struct ggml_tensor * attn = ggml_mul_mat(ctx, k, q);
            attn = ggml_soft_max(ctx, attn);
            x = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), attn);
            x = ggml_permute(ctx, x, 0, 2, 1, 3);
            x = ggml_cont(ctx, x);
            x = ggml_reshape_3d(ctx, x, hidden_size, seq_len, batch);
        }

        // Output projection
        x = dit_linear(ctx, x, block->self_attn.to_out, block->self_attn.to_out_bias);
    }

    // Gated residual: x = residual + gate_msa * attn_out
    x = dit_apply_gate(ctx, residual, x, gate_msa);

    // === Cross-Attention Path (norm3 + no modulation, plain residual) ===
    {
        // Apply affine LayerNorm (norm3) before cross-attention
        struct ggml_tensor * x_normed = x;
        if (block->norm3) {
            struct ggml_tensor * nw = block->norm3;
            if (nw->type != GGML_TYPE_F32) {
                nw = ggml_cast(ctx, nw, GGML_TYPE_F32);
            }
            x_normed = ggml_norm(ctx, x, norm_eps);
            x_normed = ggml_mul(ctx, x_normed, nw);
            if (block->norm3_bias) {
                struct ggml_tensor * nb = block->norm3_bias;
                if (nb->type != GGML_TYPE_F32) {
                    nb = ggml_cast(ctx, nb, GGML_TYPE_F32);
                }
                x_normed = ggml_add(ctx, x_normed, nb);
            }
        }
        struct ggml_tensor * cross_out = dit_build_cross_attention(
            ctx, x_normed, text_embed, &block->cross_attn,
            num_heads, head_dim, scale,
            true,       // use_qk_norm (full-hidden for Wan)
            norm_eps, use_flash_attn);
        x = ggml_add(ctx, x, cross_out);
    }

    // === FFN Path ===
    residual = x;

    // Parameterless LayerNorm + modulation
    {
        x = ggml_norm(ctx, x, norm_eps);

        // Apply FFN modulation: x = x * (1 + scale_mlp) + shift_mlp
        struct ggml_tensor * sc = ggml_reshape_3d(ctx, scale_mlp, hidden_size, 1, batch);
        struct ggml_tensor * sh = ggml_reshape_3d(ctx, shift_mlp, hidden_size, 1, batch);
        x = ggml_add(ctx, x, ggml_mul(ctx, x, sc));
        x = ggml_add(ctx, x, sh);
    }

    // FFN (GELU MLP)
    x = dit_build_mlp(ctx, x, &block->mlp);

    // Gated residual: x = residual + gate_mlp * ffn_out
    x = dit_apply_gate(ctx, residual, x, gate_mlp);

    return x;
}


// Build PixArt-Sigma cross-attention DiT block
// Architecture per block:
//   1. AdaLN (norm1 + shift/scale) → self-attention → gated residual
//   2. norm2 → cross-attention (Q image, K/V text) → plain residual
//   3. AdaLN (shift/scale) → GEGLU FFN → gated residual
// Modulation: shared t_mod [6*hidden, batch] + per-block scale_shift_table [6, hidden] (additive)
// Modulation order: shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp
static struct ggml_tensor * dit_build_pixart_block(
    struct ggml_context * ctx,
    struct ggml_tensor * x,            // [hidden_size, seq_len, batch]
    struct ggml_tensor * text_embed,   // [hidden_size, txt_seq, batch]
    struct ggml_tensor * t_mod,        // [6*hidden_size, batch] from adaln_single
    const dit_cross_attn_block * block,
    int num_heads,
    int head_dim,
    int hidden_size,
    float norm_eps,
    bool use_flash_attn
) {
    float scale = 1.0f / sqrtf((float)head_dim);

    // Compute per-block modulation: t_mod + scale_shift_table → 6 params
    // t_mod is [6*hidden, batch], scale_shift_table is [6, hidden] → reshape to [6*hidden]
    struct ggml_tensor * mod = t_mod;
    if (block->static_modulation) {
        struct ggml_tensor * sst = ggml_reshape_1d(ctx, block->static_modulation, 6 * hidden_size);
        if (sst->type != GGML_TYPE_F32) {
            sst = ggml_cast(ctx, sst, GGML_TYPE_F32);
        }
        mod = ggml_add(ctx, t_mod, sst);
    }

    // Split into 6 modulation params: shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp
    int64_t batch = t_mod->ne[1];
    size_t chunk_bytes = hidden_size * sizeof(float);
    size_t offset = 0;

    struct ggml_tensor * shift_msa = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);
    offset += chunk_bytes;
    struct ggml_tensor * scale_msa = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);
    offset += chunk_bytes;
    struct ggml_tensor * gate_msa = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);
    offset += chunk_bytes;
    struct ggml_tensor * shift_mlp = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);
    offset += chunk_bytes;
    struct ggml_tensor * scale_mlp = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);
    offset += chunk_bytes;
    struct ggml_tensor * gate_mlp = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);

    // Make contiguous for broadcasting
    shift_msa = ggml_cont(ctx, shift_msa);
    scale_msa = ggml_cont(ctx, scale_msa);
    gate_msa  = ggml_cont(ctx, gate_msa);
    shift_mlp = ggml_cont(ctx, shift_mlp);
    scale_mlp = ggml_cont(ctx, scale_mlp);
    gate_mlp  = ggml_cont(ctx, gate_mlp);

    // === Self-Attention Path ===
    struct ggml_tensor * residual = x;

    // LayerNorm (norm1) + AdaLN modulation
    x = dit_apply_adaln(ctx, x, shift_msa, scale_msa, block->norm1, norm_eps);

    {
        // Q, K, V projections from image patches (self-attention)
        struct ggml_tensor * q = dit_linear(ctx, x, block->self_attn.to_q, block->self_attn.to_q_bias);
        struct ggml_tensor * k = dit_linear(ctx, x, block->self_attn.to_k, block->self_attn.to_k_bias);
        struct ggml_tensor * v = dit_linear(ctx, x, block->self_attn.to_v, block->self_attn.to_v_bias);

        // Reshape for multi-head attention
        int64_t seq_len = q->ne[1];
        q = ggml_reshape_4d(ctx, q, head_dim, num_heads, seq_len, batch);
        k = ggml_reshape_4d(ctx, k, head_dim, num_heads, seq_len, batch);
        v = ggml_reshape_4d(ctx, v, head_dim, num_heads, seq_len, batch);

        // Permute: [head_dim, num_heads, seq, batch] → [head_dim, seq, num_heads, batch]
        q = ggml_permute(ctx, q, 0, 2, 1, 3);
        k = ggml_permute(ctx, k, 0, 2, 1, 3);
        v = ggml_permute(ctx, v, 0, 2, 1, 3);

        if (use_flash_attn) {
            x = ggml_flash_attn_ext(ctx, q, k, v, nullptr, scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_prec(x, GGML_PREC_F32);
            x = ggml_reshape_3d(ctx, x, hidden_size, seq_len, batch);
        } else {
            q = ggml_cont(ctx, q);
            k = ggml_cont(ctx, k);
            q = ggml_scale(ctx, q, scale);
            struct ggml_tensor * attn = ggml_mul_mat(ctx, k, q);
            attn = ggml_soft_max(ctx, attn);
            x = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), attn);
            x = ggml_permute(ctx, x, 0, 2, 1, 3);
            x = ggml_cont(ctx, x);
            x = ggml_reshape_3d(ctx, x, hidden_size, seq_len, batch);
        }

        // Output projection
        x = dit_linear(ctx, x, block->self_attn.to_out, block->self_attn.to_out_bias);
    }

    // Gated residual: x = residual + gate_msa * attn_out
    x = dit_apply_gate(ctx, residual, x, gate_msa);

    // === Cross-Attention Path (ada_norm_single: no pre-norm, plain residual) ===
    // In diffusers with norm_type="ada_norm_single", cross-attention receives
    // raw hidden_states without any normalization (norm2 is used for FFN instead)
    {
        struct ggml_tensor * cross_out = dit_build_cross_attention(
            ctx, x, text_embed, &block->cross_attn,
            num_heads, head_dim, scale,
            false,      // no QK norm for PixArt-Sigma
            norm_eps, use_flash_attn);
        x = ggml_add(ctx, x, cross_out);
    }

    // === FFN Path ===
    residual = x;

    // AdaLN modulation for FFN (no separate norm — use parameterless LayerNorm)
    {
        x = ggml_norm(ctx, x, norm_eps);
        struct ggml_tensor * sc = ggml_reshape_3d(ctx, scale_mlp, hidden_size, 1, batch);
        struct ggml_tensor * sh = ggml_reshape_3d(ctx, shift_mlp, hidden_size, 1, batch);
        x = ggml_add(ctx, x, ggml_mul(ctx, x, sc));
        x = ggml_add(ctx, x, sh);
    }

    // GELU MLP (PixArt-Sigma uses gelu-approximate, NOT GEGLU)
    x = dit_build_mlp(ctx, x, &block->mlp);

    // Gated residual: x = residual + gate_mlp * ffn_out
    x = dit_apply_gate(ctx, residual, x, gate_mlp);

    return x;
}

// Build OpenSora STDiT block (Spatial-Temporal Diffusion Transformer)
// Architecture per block:
//   1. Spatial self-attention: reshape [B, T*S, C] → [B*T, S, C], attend per-frame
//   2. Cross-attention: full sequence [B, T*S, C] with text context
//   3. Temporal self-attention: reshape [B, T*S, C] → [B*S, T, C], attend per-spatial-pos
//   4. GELU MLP
// Modulation:
//   - Spatial: 6-param from t_block + per-block scale_shift_table [6, hidden]
//     (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)
//   - Temporal: 3-param from t_block_temp (shift, scale, gate for temporal attn)
// Cross-attention uses separate q_linear [hidden, hidden] and fused kv_linear [2*hidden, context_dim]
static struct ggml_tensor * dit_build_opensora_block(
    struct ggml_context * ctx,
    struct ggml_tensor * x,            // [hidden_size, T*S, batch]
    struct ggml_tensor * text_embed,   // [context_dim, txt_seq, batch]
    struct ggml_tensor * t_mod,        // [6*hidden_size, batch] from t_block
    struct ggml_tensor * t_mod_temp,   // [3*hidden_size, batch] from t_block_temp
    const dit_cross_attn_block * block,
    int num_heads,
    int head_dim,
    int hidden_size,
    int num_frames,                    // T: number of temporal frames
    float norm_eps,
    bool use_flash_attn
) {
    float scale = 1.0f / sqrtf((float)head_dim);
    int64_t batch = t_mod->ne[1];
    int64_t total_seq = x->ne[1];         // T * S
    int64_t S = total_seq / num_frames;   // spatial sequence length per frame
    int64_t T = num_frames;

    // === Spatial Modulation: t_mod + scale_shift_table → 6 params ===
    struct ggml_tensor * mod = t_mod;
    if (block->static_modulation) {
        struct ggml_tensor * sst = ggml_reshape_1d(ctx, block->static_modulation, 6 * hidden_size);
        if (sst->type != GGML_TYPE_F32) {
            sst = ggml_cast(ctx, sst, GGML_TYPE_F32);
        }
        mod = ggml_add(ctx, t_mod, sst);
    }

    size_t chunk_bytes = hidden_size * sizeof(float);
    size_t offset = 0;

    struct ggml_tensor * shift_msa = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);
    offset += chunk_bytes;
    struct ggml_tensor * scale_msa = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);
    offset += chunk_bytes;
    struct ggml_tensor * gate_msa = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);
    offset += chunk_bytes;
    struct ggml_tensor * shift_mlp = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);
    offset += chunk_bytes;
    struct ggml_tensor * scale_mlp = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);
    offset += chunk_bytes;
    struct ggml_tensor * gate_mlp = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);

    shift_msa = ggml_cont(ctx, shift_msa);
    scale_msa = ggml_cont(ctx, scale_msa);
    gate_msa  = ggml_cont(ctx, gate_msa);
    shift_mlp = ggml_cont(ctx, shift_mlp);
    scale_mlp = ggml_cont(ctx, scale_mlp);
    gate_mlp  = ggml_cont(ctx, gate_mlp);

    // === Temporal Modulation: t_mod_temp → 3 params ===
    struct ggml_tensor * shift_tmp = nullptr;
    struct ggml_tensor * scale_tmp = nullptr;
    struct ggml_tensor * gate_tmp = nullptr;

    if (t_mod_temp) {
        size_t t_offset = 0;
        shift_tmp = ggml_view_2d(ctx, t_mod_temp, hidden_size, batch, t_mod_temp->nb[1], t_offset);
        t_offset += chunk_bytes;
        scale_tmp = ggml_view_2d(ctx, t_mod_temp, hidden_size, batch, t_mod_temp->nb[1], t_offset);
        t_offset += chunk_bytes;
        gate_tmp = ggml_view_2d(ctx, t_mod_temp, hidden_size, batch, t_mod_temp->nb[1], t_offset);

        shift_tmp = ggml_cont(ctx, shift_tmp);
        scale_tmp = ggml_cont(ctx, scale_tmp);
        gate_tmp  = ggml_cont(ctx, gate_tmp);
    }

    // === 1. Spatial Self-Attention ===
    struct ggml_tensor * residual = x;
    {
        // AdaLN: norm1(x) * (1 + scale_msa) + shift_msa
        struct ggml_tensor * x_s = dit_apply_adaln(ctx, x, shift_msa, scale_msa, block->norm1, norm_eps);

        // Reshape [hidden, T*S, batch] → [hidden, S, batch*T] (per-frame spatial attention)
        x_s = ggml_reshape_3d(ctx, x_s, hidden_size, S, batch * T);

        // Self-attention with fused QKV
        int64_t seq_s = x_s->ne[1];  // S
        int64_t batch_s = x_s->ne[2]; // batch * T

        struct ggml_tensor * q, * k, * v;
        if (block->self_attn.to_k == nullptr) {
            // Fused QKV
            struct ggml_tensor * qkv = dit_linear(ctx, x_s, block->self_attn.to_q, block->self_attn.to_q_bias);
            q = ggml_view_2d(ctx, qkv, hidden_size, seq_s * batch_s, qkv->nb[1], 0);
            k = ggml_view_2d(ctx, qkv, hidden_size, seq_s * batch_s, qkv->nb[1], hidden_size * ggml_element_size(qkv));
            v = ggml_view_2d(ctx, qkv, hidden_size, seq_s * batch_s, qkv->nb[1], 2 * hidden_size * ggml_element_size(qkv));
            q = ggml_cont(ctx, q);
            k = ggml_cont(ctx, k);
            v = ggml_cont(ctx, v);
            q = ggml_reshape_3d(ctx, q, hidden_size, seq_s, batch_s);
            k = ggml_reshape_3d(ctx, k, hidden_size, seq_s, batch_s);
            v = ggml_reshape_3d(ctx, v, hidden_size, seq_s, batch_s);
        } else {
            q = dit_linear(ctx, x_s, block->self_attn.to_q, block->self_attn.to_q_bias);
            k = dit_linear(ctx, x_s, block->self_attn.to_k, block->self_attn.to_k_bias);
            v = dit_linear(ctx, x_s, block->self_attn.to_v, block->self_attn.to_v_bias);
        }

        // QK norm (per-head RMSNorm)
        if (block->self_attn.q_norm && block->self_attn.k_norm) {
            q = dit_qk_norm(ctx, q, block->self_attn.q_norm, num_heads, head_dim, norm_eps);
            k = dit_qk_norm(ctx, k, block->self_attn.k_norm, num_heads, head_dim, norm_eps);
        }

        // Reshape for multi-head attention
        q = ggml_reshape_4d(ctx, q, head_dim, num_heads, seq_s, batch_s);
        k = ggml_reshape_4d(ctx, k, head_dim, num_heads, seq_s, batch_s);
        v = ggml_reshape_4d(ctx, v, head_dim, num_heads, seq_s, batch_s);

        // Permute: [head_dim, num_heads, seq, batch] → [head_dim, seq, num_heads, batch]
        q = ggml_permute(ctx, q, 0, 2, 1, 3);
        k = ggml_permute(ctx, k, 0, 2, 1, 3);
        v = ggml_permute(ctx, v, 0, 2, 1, 3);

        struct ggml_tensor * attn_out;
        if (use_flash_attn) {
            attn_out = ggml_flash_attn_ext(ctx, q, k, v, nullptr, scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_prec(attn_out, GGML_PREC_F32);
            attn_out = ggml_reshape_3d(ctx, attn_out, hidden_size, seq_s, batch_s);
        } else {
            q = ggml_cont(ctx, q);
            k = ggml_cont(ctx, k);
            q = ggml_scale(ctx, q, scale);
            struct ggml_tensor * attn = ggml_mul_mat(ctx, k, q);
            attn = ggml_soft_max(ctx, attn);
            attn_out = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), attn);
            attn_out = ggml_permute(ctx, attn_out, 0, 2, 1, 3);
            attn_out = ggml_cont(ctx, attn_out);
            attn_out = ggml_reshape_3d(ctx, attn_out, hidden_size, seq_s, batch_s);
        }

        // Output projection
        attn_out = dit_linear(ctx, attn_out, block->self_attn.to_out, block->self_attn.to_out_bias);

        // Reshape back: [hidden, S, batch*T] → [hidden, T*S, batch]
        attn_out = ggml_reshape_3d(ctx, attn_out, hidden_size, T * S, batch);

        // Gated residual with spatial gate
        // gate_msa is [hidden, batch] — need to broadcast across T*S
        x = dit_apply_gate(ctx, residual, attn_out, gate_msa);
    }

    // === 2. Cross-Attention (full T*S sequence with text context) ===
    {
        // OpenSora uses separate q_linear and fused kv_linear for cross-attention
        // cross_attn.to_q = q_linear weights [hidden, hidden]
        // cross_attn.to_k = kv_linear weights [2*hidden, context_dim] (fused K+V)
        // cross_attn.to_v = nullptr (indicates fused KV in to_k)
        struct ggml_tensor * cq = dit_linear(ctx, x, block->cross_attn.to_q, block->cross_attn.to_q_bias);

        struct ggml_tensor * ck, * cv;
        if (block->cross_attn.to_v == nullptr && block->cross_attn.to_k != nullptr) {
            // Fused KV: to_k contains [2*hidden, context_dim]
            struct ggml_tensor * kv = dit_linear(ctx, text_embed, block->cross_attn.to_k, block->cross_attn.to_k_bias);
            // kv: [2*hidden, txt_seq, batch]
            int64_t txt_seq = kv->ne[1];
            int64_t kv_batch = kv->ne[2] > 1 ? kv->ne[2] : 1;
            ck = ggml_view_3d(ctx, kv, hidden_size, txt_seq, kv_batch,
                              kv->nb[1], kv->nb[2], 0);
            cv = ggml_view_3d(ctx, kv, hidden_size, txt_seq, kv_batch,
                              kv->nb[1], kv->nb[2], hidden_size * ggml_element_size(kv));
            ck = ggml_cont(ctx, ck);
            cv = ggml_cont(ctx, cv);
        } else {
            // Separate K, V projections (fallback)
            ck = dit_linear(ctx, text_embed, block->cross_attn.to_k, block->cross_attn.to_k_bias);
            cv = dit_linear(ctx, text_embed, block->cross_attn.to_v, block->cross_attn.to_v_bias);
        }

        int64_t seq_x = cq->ne[1];
        int64_t seq_ctx = ck->ne[1];

        // Reshape for multi-head attention
        cq = ggml_reshape_4d(ctx, cq, head_dim, num_heads, seq_x, batch);
        ck = ggml_reshape_4d(ctx, ck, head_dim, num_heads, seq_ctx, batch);
        cv = ggml_reshape_4d(ctx, cv, head_dim, num_heads, seq_ctx, batch);

        cq = ggml_permute(ctx, cq, 0, 2, 1, 3);
        ck = ggml_permute(ctx, ck, 0, 2, 1, 3);
        cv = ggml_permute(ctx, cv, 0, 2, 1, 3);

        struct ggml_tensor * cross_out;
        if (use_flash_attn) {
            cross_out = ggml_flash_attn_ext(ctx, cq, ck, cv, nullptr, scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_prec(cross_out, GGML_PREC_F32);
            cross_out = ggml_reshape_3d(ctx, cross_out, hidden_size, seq_x, batch);
        } else {
            cq = ggml_cont(ctx, cq);
            ck = ggml_cont(ctx, ck);
            cq = ggml_scale(ctx, cq, scale);
            struct ggml_tensor * attn = ggml_mul_mat(ctx, ck, cq);
            attn = ggml_soft_max(ctx, attn);
            cross_out = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, cv)), attn);
            cross_out = ggml_permute(ctx, cross_out, 0, 2, 1, 3);
            cross_out = ggml_cont(ctx, cross_out);
            cross_out = ggml_reshape_3d(ctx, cross_out, hidden_size, seq_x, batch);
        }

        cross_out = dit_linear(ctx, cross_out, block->cross_attn.to_out, block->cross_attn.to_out_bias);

        // Plain residual (no gating for cross-attention in OpenSora)
        x = ggml_add(ctx, x, cross_out);
    }

    // === 3. Temporal Self-Attention ===
    if (T > 1 && block->attn_temp.to_q) {
        residual = x;

        // Temporal AdaLN: norm_temp(x) * (1 + scale_tmp) + shift_tmp
        struct ggml_tensor * x_t = dit_apply_adaln(ctx, x, shift_tmp, scale_tmp, block->norm_temp, norm_eps);

        // Reshape [hidden, T*S, batch] → [hidden, T, batch*S] (per-spatial-position temporal attention)
        // First permute to separate T and S: reshape to [hidden, S, T, batch]
        x_t = ggml_reshape_4d(ctx, x_t, hidden_size, S, T, batch);
        // Permute to [hidden, T, S, batch] then flatten last two dims
        x_t = ggml_permute(ctx, x_t, 0, 2, 1, 3);
        x_t = ggml_cont(ctx, x_t);
        x_t = ggml_reshape_3d(ctx, x_t, hidden_size, T, batch * S);

        int64_t seq_t = T;
        int64_t batch_t = batch * S;

        // Temporal self-attention with fused QKV
        struct ggml_tensor * tq, * tk, * tv;
        if (block->attn_temp.to_k == nullptr) {
            // Fused QKV
            struct ggml_tensor * qkv = dit_linear(ctx, x_t, block->attn_temp.to_q, block->attn_temp.to_q_bias);
            tq = ggml_view_2d(ctx, qkv, hidden_size, seq_t * batch_t, qkv->nb[1], 0);
            tk = ggml_view_2d(ctx, qkv, hidden_size, seq_t * batch_t, qkv->nb[1], hidden_size * ggml_element_size(qkv));
            tv = ggml_view_2d(ctx, qkv, hidden_size, seq_t * batch_t, qkv->nb[1], 2 * hidden_size * ggml_element_size(qkv));
            tq = ggml_cont(ctx, tq);
            tk = ggml_cont(ctx, tk);
            tv = ggml_cont(ctx, tv);
            tq = ggml_reshape_3d(ctx, tq, hidden_size, seq_t, batch_t);
            tk = ggml_reshape_3d(ctx, tk, hidden_size, seq_t, batch_t);
            tv = ggml_reshape_3d(ctx, tv, hidden_size, seq_t, batch_t);
        } else {
            tq = dit_linear(ctx, x_t, block->attn_temp.to_q, block->attn_temp.to_q_bias);
            tk = dit_linear(ctx, x_t, block->attn_temp.to_k, block->attn_temp.to_k_bias);
            tv = dit_linear(ctx, x_t, block->attn_temp.to_v, block->attn_temp.to_v_bias);
        }

        // Temporal QK norm
        if (block->attn_temp.q_norm && block->attn_temp.k_norm) {
            tq = dit_qk_norm(ctx, tq, block->attn_temp.q_norm, num_heads, head_dim, norm_eps);
            tk = dit_qk_norm(ctx, tk, block->attn_temp.k_norm, num_heads, head_dim, norm_eps);
        }

        // Reshape for multi-head attention
        tq = ggml_reshape_4d(ctx, tq, head_dim, num_heads, seq_t, batch_t);
        tk = ggml_reshape_4d(ctx, tk, head_dim, num_heads, seq_t, batch_t);
        tv = ggml_reshape_4d(ctx, tv, head_dim, num_heads, seq_t, batch_t);

        tq = ggml_permute(ctx, tq, 0, 2, 1, 3);
        tk = ggml_permute(ctx, tk, 0, 2, 1, 3);
        tv = ggml_permute(ctx, tv, 0, 2, 1, 3);

        struct ggml_tensor * temp_out;
        if (use_flash_attn) {
            temp_out = ggml_flash_attn_ext(ctx, tq, tk, tv, nullptr, scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_prec(temp_out, GGML_PREC_F32);
            temp_out = ggml_reshape_3d(ctx, temp_out, hidden_size, seq_t, batch_t);
        } else {
            tq = ggml_cont(ctx, tq);
            tk = ggml_cont(ctx, tk);
            tq = ggml_scale(ctx, tq, scale);
            struct ggml_tensor * attn = ggml_mul_mat(ctx, tk, tq);
            attn = ggml_soft_max(ctx, attn);
            temp_out = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, tv)), attn);
            temp_out = ggml_permute(ctx, temp_out, 0, 2, 1, 3);
            temp_out = ggml_cont(ctx, temp_out);
            temp_out = ggml_reshape_3d(ctx, temp_out, hidden_size, seq_t, batch_t);
        }

        temp_out = dit_linear(ctx, temp_out, block->attn_temp.to_out, block->attn_temp.to_out_bias);

        // Reshape back: [hidden, T, batch*S] → [hidden, T*S, batch]
        // First reshape to [hidden, T, S, batch]
        temp_out = ggml_reshape_4d(ctx, temp_out, hidden_size, T, S, batch);
        // Permute back to [hidden, S, T, batch]
        temp_out = ggml_permute(ctx, temp_out, 0, 2, 1, 3);
        temp_out = ggml_cont(ctx, temp_out);
        // Flatten S*T → T*S
        temp_out = ggml_reshape_3d(ctx, temp_out, hidden_size, T * S, batch);

        // Gated residual with temporal gate
        x = dit_apply_gate(ctx, residual, temp_out, gate_tmp);
    }

    // === 4. FFN ===
    residual = x;
    {
        // AdaLN for FFN: norm(x) * (1 + scale_mlp) + shift_mlp
        x = ggml_norm(ctx, x, norm_eps);
        if (block->norm2) {
            struct ggml_tensor * nw = block->norm2;
            if (nw->type != GGML_TYPE_F32) nw = ggml_cast(ctx, nw, GGML_TYPE_F32);
            x = ggml_mul(ctx, x, nw);
        }
        struct ggml_tensor * sc = ggml_reshape_3d(ctx, scale_mlp, hidden_size, 1, batch);
        struct ggml_tensor * sh = ggml_reshape_3d(ctx, shift_mlp, hidden_size, 1, batch);
        x = ggml_add(ctx, x, ggml_mul(ctx, x, sc));
        x = ggml_add(ctx, x, sh);
    }

    x = dit_build_mlp(ctx, x, &block->mlp);

    // Gated residual: x = residual + gate_mlp * ffn_out
    x = dit_apply_gate(ctx, residual, x, gate_mlp);

    return x;
}

// Build LTX Video cross-attention DiT block
// Architecture per block:
//   1. RMSNorm + AdaLN (shift/scale) → self-attention with 3D RoPE + QK norm → gated residual
//   2. RMSNorm → cross-attention with QK norm → plain residual
//   3. RMSNorm + AdaLN (shift/scale) → GEGLU FFN → gated residual
// Differences from PixArt-Sigma:
//   - RMSNorm (elementwise_affine=False) instead of LayerNorm with weight
//   - 3D RoPE applied to self-attention Q/K
//   - QK norm (RMSNorm) on both self-attention and cross-attention
// Modulation: shared t_mod [6*hidden, batch] + per-block scale_shift_table [6, hidden] (additive)
static struct ggml_tensor * dit_build_ltx_video_block(
    struct ggml_context * ctx,
    struct ggml_tensor * x,            // [hidden_size, seq_len, batch]
    struct ggml_tensor * text_embed,   // [hidden_size, txt_seq, batch]
    struct ggml_tensor * t_mod,        // [6*hidden_size, batch] from adaln_single
    const dit_cross_attn_block * block,
    const dit_rope_tensors * rope,     // 3D RoPE tables (cos/sin for image patches)
    int num_heads,
    int head_dim,
    int hidden_size,
    float norm_eps,
    bool use_flash_attn
) {
    float scale = 1.0f / sqrtf((float)head_dim);

    // Compute per-block modulation: t_mod + scale_shift_table → 6 params
    struct ggml_tensor * mod = t_mod;
    if (block->static_modulation) {
        struct ggml_tensor * sst = ggml_reshape_1d(ctx, block->static_modulation, 6 * hidden_size);
        if (sst->type != GGML_TYPE_F32) {
            sst = ggml_cast(ctx, sst, GGML_TYPE_F32);
        }
        mod = ggml_add(ctx, t_mod, sst);
    }

    // Split into 6 modulation params: shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp
    int64_t batch = t_mod->ne[1];
    size_t chunk_bytes = hidden_size * sizeof(float);
    size_t offset = 0;

    struct ggml_tensor * shift_msa = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);
    offset += chunk_bytes;
    struct ggml_tensor * scale_msa = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);
    offset += chunk_bytes;
    struct ggml_tensor * gate_msa = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);
    offset += chunk_bytes;
    struct ggml_tensor * shift_mlp = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);
    offset += chunk_bytes;
    struct ggml_tensor * scale_mlp = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);
    offset += chunk_bytes;
    struct ggml_tensor * gate_mlp = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);

    shift_msa = ggml_cont(ctx, shift_msa);
    scale_msa = ggml_cont(ctx, scale_msa);
    gate_msa  = ggml_cont(ctx, gate_msa);
    shift_mlp = ggml_cont(ctx, shift_mlp);
    scale_mlp = ggml_cont(ctx, scale_mlp);
    gate_mlp  = ggml_cont(ctx, gate_mlp);

    // === Self-Attention Path ===
    struct ggml_tensor * residual = x;

    // RMSNorm (parameterless) + AdaLN modulation
    x = ggml_rms_norm(ctx, x, norm_eps);
    {
        struct ggml_tensor * sc = ggml_reshape_3d(ctx, scale_msa, hidden_size, 1, batch);
        struct ggml_tensor * sh = ggml_reshape_3d(ctx, shift_msa, hidden_size, 1, batch);
        x = ggml_add(ctx, x, ggml_mul(ctx, x, sc));
        x = ggml_add(ctx, x, sh);
    }

    {
        struct ggml_tensor * q = dit_linear(ctx, x, block->self_attn.to_q, block->self_attn.to_q_bias);
        struct ggml_tensor * k = dit_linear(ctx, x, block->self_attn.to_k, block->self_attn.to_k_bias);
        struct ggml_tensor * v = dit_linear(ctx, x, block->self_attn.to_v, block->self_attn.to_v_bias);

        // QK norm (RMSNorm, per-head)
        if (block->self_attn.q_norm) {
            q = dit_qk_norm(ctx, q, block->self_attn.q_norm, num_heads, head_dim, norm_eps);
        }
        if (block->self_attn.k_norm) {
            k = dit_qk_norm(ctx, k, block->self_attn.k_norm, num_heads, head_dim, norm_eps);
        }

        // Apply 3D RoPE to Q and K
        if (rope && rope->img_cos) {
            q = dit_apply_rope_native(ctx, q, rope->img_cos, rope->img_sin, num_heads, head_dim);
            k = dit_apply_rope_native(ctx, k, rope->img_cos, rope->img_sin, num_heads, head_dim);
        }

        // Reshape for multi-head attention
        int64_t seq_len = q->ne[1];
        q = ggml_reshape_4d(ctx, q, head_dim, num_heads, seq_len, batch);
        k = ggml_reshape_4d(ctx, k, head_dim, num_heads, seq_len, batch);
        v = ggml_reshape_4d(ctx, v, head_dim, num_heads, seq_len, batch);

        q = ggml_permute(ctx, q, 0, 2, 1, 3);
        k = ggml_permute(ctx, k, 0, 2, 1, 3);
        v = ggml_permute(ctx, v, 0, 2, 1, 3);

        if (use_flash_attn) {
            x = ggml_flash_attn_ext(ctx, q, k, v, nullptr, scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_prec(x, GGML_PREC_F32);
            x = ggml_reshape_3d(ctx, x, hidden_size, seq_len, batch);
        } else {
            q = ggml_cont(ctx, q);
            k = ggml_cont(ctx, k);
            q = ggml_scale(ctx, q, scale);
            struct ggml_tensor * attn = ggml_mul_mat(ctx, k, q);
            attn = ggml_soft_max(ctx, attn);
            x = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), attn);
            x = ggml_permute(ctx, x, 0, 2, 1, 3);
            x = ggml_cont(ctx, x);
            x = ggml_reshape_3d(ctx, x, hidden_size, seq_len, batch);
        }

        x = dit_linear(ctx, x, block->self_attn.to_out, block->self_attn.to_out_bias);
    }

    // Gated residual
    x = dit_apply_gate(ctx, residual, x, gate_msa);

    // === Cross-Attention Path (RMSNorm, no modulation, plain residual) ===
    {
        struct ggml_tensor * x_normed = ggml_rms_norm(ctx, x, norm_eps);
        // norm2 weight if present (parameterless for LTX, but handle gracefully)
        if (block->norm2) {
            struct ggml_tensor * nw = block->norm2;
            if (nw->type != GGML_TYPE_F32) {
                nw = ggml_cast(ctx, nw, GGML_TYPE_F32);
            }
            x_normed = ggml_mul(ctx, x_normed, nw);
        }
        struct ggml_tensor * cross_out = dit_build_cross_attention(
            ctx, x_normed, text_embed, &block->cross_attn,
            num_heads, head_dim, scale,
            true,       // QK norm enabled for LTX Video cross-attention
            norm_eps, use_flash_attn);
        x = ggml_add(ctx, x, cross_out);
    }

    // === FFN Path ===
    residual = x;

    // RMSNorm (parameterless) + AdaLN modulation for FFN
    {
        x = ggml_rms_norm(ctx, x, norm_eps);
        struct ggml_tensor * sc = ggml_reshape_3d(ctx, scale_mlp, hidden_size, 1, batch);
        struct ggml_tensor * sh = ggml_reshape_3d(ctx, shift_mlp, hidden_size, 1, batch);
        x = ggml_add(ctx, x, ggml_mul(ctx, x, sc));
        x = ggml_add(ctx, x, sh);
    }

    // FFN (GEGLU auto-detected from tensor shapes in dit_build_mlp)
    x = dit_build_mlp(ctx, x, &block->mlp);

    // Gated residual
    x = dit_apply_gate(ctx, residual, x, gate_mlp);

    return x;
}

// Build Latte temporal block (self-attention + FFN, no cross-attention)
// Architecture per block:
//   1. AdaLN (norm + shift/scale) → self-attention → gated residual
//   2. AdaLN (shift/scale) → GEGLU FFN → gated residual
// Same 6-param modulation as PixArt spatial blocks, but NO cross-attention path.
// Modulation: shared t_mod [6*hidden, batch] + optional per-block scale_shift_table [6, hidden]
// Or: per-block timestep embedder → 6*hidden (original Latte format)
static struct ggml_tensor * dit_build_latte_temporal_block(
    struct ggml_context * ctx,
    struct ggml_tensor * x,            // [hidden_size, seq_len, batch]
    struct ggml_tensor * t_mod,        // [6*hidden_size, batch] modulation params
    const dit_cross_attn_block * block,
    int num_heads,
    int head_dim,
    int hidden_size,
    float norm_eps,
    bool use_flash_attn
) {
    float scale = 1.0f / sqrtf((float)head_dim);

    // Compute per-block modulation: t_mod + scale_shift_table → 6 params
    struct ggml_tensor * mod = t_mod;
    if (block->static_modulation) {
        struct ggml_tensor * sst = ggml_reshape_1d(ctx, block->static_modulation, 6 * hidden_size);
        if (sst->type != GGML_TYPE_F32) {
            sst = ggml_cast(ctx, sst, GGML_TYPE_F32);
        }
        mod = ggml_add(ctx, t_mod, sst);
    }

    // Split into 6 modulation params
    int64_t batch = t_mod->ne[1];
    size_t chunk_bytes = hidden_size * sizeof(float);
    size_t offset = 0;

    struct ggml_tensor * shift_msa = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);
    offset += chunk_bytes;
    struct ggml_tensor * scale_msa = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);
    offset += chunk_bytes;
    struct ggml_tensor * gate_msa = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);
    offset += chunk_bytes;
    struct ggml_tensor * shift_mlp = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);
    offset += chunk_bytes;
    struct ggml_tensor * scale_mlp = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);
    offset += chunk_bytes;
    struct ggml_tensor * gate_mlp = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);

    // Make contiguous for broadcasting
    shift_msa = ggml_cont(ctx, shift_msa);
    scale_msa = ggml_cont(ctx, scale_msa);
    gate_msa  = ggml_cont(ctx, gate_msa);
    shift_mlp = ggml_cont(ctx, shift_mlp);
    scale_mlp = ggml_cont(ctx, scale_mlp);
    gate_mlp  = ggml_cont(ctx, gate_mlp);

    // === Self-Attention Path ===
    struct ggml_tensor * residual = x;

    // LayerNorm (norm1) + AdaLN modulation
    x = dit_apply_adaln(ctx, x, shift_msa, scale_msa, block->norm1, norm_eps);

    {
        // Q, K, V projections (self-attention)
        struct ggml_tensor * q = dit_linear(ctx, x, block->self_attn.to_q, block->self_attn.to_q_bias);
        struct ggml_tensor * k = dit_linear(ctx, x, block->self_attn.to_k, block->self_attn.to_k_bias);
        struct ggml_tensor * v = dit_linear(ctx, x, block->self_attn.to_v, block->self_attn.to_v_bias);

        // Reshape for multi-head attention
        int64_t seq_len = q->ne[1];
        q = ggml_reshape_4d(ctx, q, head_dim, num_heads, seq_len, batch);
        k = ggml_reshape_4d(ctx, k, head_dim, num_heads, seq_len, batch);
        v = ggml_reshape_4d(ctx, v, head_dim, num_heads, seq_len, batch);

        // Permute: [head_dim, num_heads, seq, batch] → [head_dim, seq, num_heads, batch]
        q = ggml_permute(ctx, q, 0, 2, 1, 3);
        k = ggml_permute(ctx, k, 0, 2, 1, 3);
        v = ggml_permute(ctx, v, 0, 2, 1, 3);

        if (use_flash_attn) {
            x = ggml_flash_attn_ext(ctx, q, k, v, nullptr, scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_prec(x, GGML_PREC_F32);
            x = ggml_reshape_3d(ctx, x, hidden_size, seq_len, batch);
        } else {
            q = ggml_cont(ctx, q);
            k = ggml_cont(ctx, k);
            q = ggml_scale(ctx, q, scale);
            struct ggml_tensor * attn = ggml_mul_mat(ctx, k, q);
            attn = ggml_soft_max(ctx, attn);
            x = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), attn);
            x = ggml_permute(ctx, x, 0, 2, 1, 3);
            x = ggml_cont(ctx, x);
            x = ggml_reshape_3d(ctx, x, hidden_size, seq_len, batch);
        }

        // Output projection
        x = dit_linear(ctx, x, block->self_attn.to_out, block->self_attn.to_out_bias);
    }

    // Gated residual: x = residual + gate_msa * attn_out
    x = dit_apply_gate(ctx, residual, x, gate_msa);

    // === FFN Path (no cross-attention in temporal blocks) ===
    residual = x;

    // AdaLN modulation for FFN (parameterless LayerNorm)
    {
        x = ggml_norm(ctx, x, norm_eps);
        struct ggml_tensor * sc = ggml_reshape_3d(ctx, scale_mlp, hidden_size, 1, batch);
        struct ggml_tensor * sh = ggml_reshape_3d(ctx, shift_mlp, hidden_size, 1, batch);
        x = ggml_add(ctx, x, ggml_mul(ctx, x, sc));
        x = ggml_add(ctx, x, sh);
    }

    // GELU MLP (GEGLU auto-detected from tensor shapes)
    x = dit_build_mlp(ctx, x, &block->mlp);

    // Gated residual: x = residual + gate_mlp * ffn_out
    x = dit_apply_gate(ctx, residual, x, gate_mlp);

    return x;
}

// Build Hunyuan-DiT block
// Architecture per block:
//   1. Skip connection (decoder blocks only): concat(x, skip) → LayerNorm → Linear
//   2. Self-attention with additive shift modulation + 2D RoPE + QK norm
//   3. Cross-attention (Q from image with RoPE, K/V from text, QK norm)
//   4. FFN (GELU MLP, no gating)
// Key differences from other DiT blocks:
//   - Single shift modulation (no scale/gate), per-block SiLU→Linear
//   - RoPE applied to Q/K in self-attn, Q only in cross-attn
//   - Skip connections for decoder half (encoder-decoder U-Net style)
static struct ggml_tensor * dit_build_hunyuan_dit_block(
    struct ggml_context * ctx,
    struct ggml_tensor * x,            // [hidden_size, seq_len, batch]
    struct ggml_tensor * text_embed,   // [context_dim, txt_seq, batch] (1024-dim)
    struct ggml_tensor * t_emb,        // [hidden_size, batch] conditioning vector
    const dit_cross_attn_block * block,
    const dit_rope_tensors * rope,     // 2D RoPE tables (cos/sin for image patches)
    struct ggml_tensor * skip,         // [hidden_size, seq_len, batch] skip from encoder (or nullptr)
    int num_heads,
    int head_dim,
    int hidden_size,
    float norm_eps,
    bool use_flash_attn
) {
    float scale = 1.0f / sqrtf((float)head_dim);
    int64_t seq_len = x->ne[1];
    int64_t batch = x->ne[2];

    // === Skip Connection (decoder blocks only) ===
    if (skip && block->skip_linear) {
        // Concatenate x and skip along channel dimension: [2*hidden, seq, batch]
        struct ggml_tensor * cat = ggml_concat(ctx, x, skip, 0);  // concat along ne[0]
        // LayerNorm over [2*hidden]
        cat = ggml_norm(ctx, cat, norm_eps);
        if (block->skip_norm) {
            struct ggml_tensor * nw = block->skip_norm;
            if (nw->type != GGML_TYPE_F32) {
                nw = ggml_cast(ctx, nw, GGML_TYPE_F32);
            }
            cat = ggml_mul(ctx, cat, nw);
        }
        if (block->skip_norm_bias) {
            struct ggml_tensor * nb = block->skip_norm_bias;
            if (nb->type != GGML_TYPE_F32) {
                nb = ggml_cast(ctx, nb, GGML_TYPE_F32);
            }
            cat = ggml_add(ctx, cat, nb);
        }
        // Project back to hidden_size
        x = dit_linear(ctx, cat, block->skip_linear, block->skip_linear_bias);
    }

    // === Self-Attention Path ===
    // Compute per-block shift modulation: SiLU(t_emb) → Linear → [hidden]
    struct ggml_tensor * shift_msa = nullptr;
    if (block->adaln.silu_linear) {
        shift_msa = dit_silu(ctx, t_emb);
        shift_msa = dit_linear(ctx, shift_msa, block->adaln.silu_linear, block->adaln.silu_linear_bias);
    }

    struct ggml_tensor * residual = x;

    // LayerNorm + additive shift
    if (block->norm1) {
        struct ggml_tensor * nw = block->norm1;
        if (nw->type != GGML_TYPE_F32) {
            nw = ggml_cast(ctx, nw, GGML_TYPE_F32);
        }
        x = ggml_norm(ctx, x, norm_eps);
        x = ggml_mul(ctx, x, nw);
    }
    if (shift_msa) {
        // Additive shift: x = x + shift_msa (broadcast over seq dimension)
        struct ggml_tensor * sh = ggml_reshape_3d(ctx, shift_msa, hidden_size, 1, batch);
        x = ggml_add(ctx, x, sh);
    }

    {
        // Q, K, V projections (fused Wqkv or separate)
        struct ggml_tensor * q, * k, * v;
        if (block->self_attn.to_k == nullptr && block->self_attn.to_v == nullptr) {
            // Fused Wqkv: to_q contains [3*hidden, hidden], split into Q, K, V
            struct ggml_tensor * qkv = dit_linear(ctx, x, block->self_attn.to_q, block->self_attn.to_q_bias);
            q = ggml_view_2d(ctx, qkv, hidden_size, seq_len * batch,
                             qkv->nb[1], 0);
            k = ggml_view_2d(ctx, qkv, hidden_size, seq_len * batch,
                             qkv->nb[1], hidden_size * ggml_type_size(qkv->type));
            v = ggml_view_2d(ctx, qkv, hidden_size, seq_len * batch,
                             qkv->nb[1], 2 * hidden_size * ggml_type_size(qkv->type));
            q = ggml_cont(ctx, q);
            k = ggml_cont(ctx, k);
            v = ggml_cont(ctx, v);
            // Reshape back to 3D
            q = ggml_reshape_3d(ctx, q, hidden_size, seq_len, batch);
            k = ggml_reshape_3d(ctx, k, hidden_size, seq_len, batch);
            v = ggml_reshape_3d(ctx, v, hidden_size, seq_len, batch);
        } else {
            q = dit_linear(ctx, x, block->self_attn.to_q, block->self_attn.to_q_bias);
            k = dit_linear(ctx, x, block->self_attn.to_k, block->self_attn.to_k_bias);
            v = dit_linear(ctx, x, block->self_attn.to_v, block->self_attn.to_v_bias);
        }

        // Per-head QK normalization (LayerNorm, affine=True)
        if (block->self_attn.q_norm && block->self_attn.k_norm) {
            q = dit_qk_norm(ctx, q, block->self_attn.q_norm, num_heads, head_dim, norm_eps);
            k = dit_qk_norm(ctx, k, block->self_attn.k_norm, num_heads, head_dim, norm_eps);
        }

        // Apply 2D RoPE to Q and K
        if (rope && rope->img_cos && rope->img_sin) {
            q = dit_apply_rope_native(ctx, q, rope->img_cos, rope->img_sin, num_heads, head_dim);
            k = dit_apply_rope_native(ctx, k, rope->img_cos, rope->img_sin, num_heads, head_dim);
        }

        // Reshape for multi-head attention
        q = ggml_reshape_4d(ctx, q, head_dim, num_heads, seq_len, batch);
        k = ggml_reshape_4d(ctx, k, head_dim, num_heads, seq_len, batch);
        v = ggml_reshape_4d(ctx, v, head_dim, num_heads, seq_len, batch);

        // Permute: [head_dim, num_heads, seq, batch] → [head_dim, seq, num_heads, batch]
        q = ggml_permute(ctx, q, 0, 2, 1, 3);
        k = ggml_permute(ctx, k, 0, 2, 1, 3);
        v = ggml_permute(ctx, v, 0, 2, 1, 3);

        if (use_flash_attn) {
            x = ggml_flash_attn_ext(ctx, q, k, v, nullptr, scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_prec(x, GGML_PREC_F32);
            x = ggml_reshape_3d(ctx, x, hidden_size, seq_len, batch);
        } else {
            q = ggml_cont(ctx, q);
            k = ggml_cont(ctx, k);
            q = ggml_scale(ctx, q, scale);
            struct ggml_tensor * attn = ggml_mul_mat(ctx, k, q);
            attn = ggml_soft_max(ctx, attn);
            x = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), attn);
            x = ggml_permute(ctx, x, 0, 2, 1, 3);
            x = ggml_cont(ctx, x);
            x = ggml_reshape_3d(ctx, x, hidden_size, seq_len, batch);
        }

        // Output projection
        x = dit_linear(ctx, x, block->self_attn.to_out, block->self_attn.to_out_bias);
    }

    // Plain residual (no gate): x = residual + attn_out
    x = ggml_add(ctx, residual, x);

    // === Cross-Attention Path ===
    residual = x;

    // LayerNorm (norm2 = cross-attention norm in our struct ordering)
    {
        struct ggml_tensor * x_normed = x;
        struct ggml_tensor * nw = block->norm2;
        if (nw) {
            if (nw->type != GGML_TYPE_F32) {
                nw = ggml_cast(ctx, nw, GGML_TYPE_F32);
            }
            x_normed = ggml_norm(ctx, x, norm_eps);
            x_normed = ggml_mul(ctx, x_normed, nw);
        }

        // Cross-attention with RoPE on Q only and QK norm
        int64_t seq_ctx = text_embed->ne[1];

        // Q from image patches
        struct ggml_tensor * cq = dit_linear(ctx, x_normed, block->cross_attn.to_q, block->cross_attn.to_q_bias);
        // K, V from text context
        struct ggml_tensor * ck, * cv;
        if (block->cross_attn.to_k == nullptr && block->cross_attn.to_v == nullptr) {
            // Fused kv_proj: to_q stores Q, but we need a separate path...
            // This shouldn't happen if converter splits properly
            ck = dit_linear(ctx, text_embed, block->cross_attn.to_q, nullptr);
            cv = ck;
        } else {
            ck = dit_linear(ctx, text_embed, block->cross_attn.to_k, block->cross_attn.to_k_bias);
            cv = dit_linear(ctx, text_embed, block->cross_attn.to_v, block->cross_attn.to_v_bias);
        }

        // Per-head QK norm
        if (block->cross_attn.q_norm && block->cross_attn.k_norm) {
            cq = dit_qk_norm(ctx, cq, block->cross_attn.q_norm, num_heads, head_dim, norm_eps);
            ck = dit_qk_norm(ctx, ck, block->cross_attn.k_norm, num_heads, head_dim, norm_eps);
        }

        // Apply RoPE to Q only (not K/V from text)
        if (rope && rope->img_cos && rope->img_sin) {
            cq = dit_apply_rope_native(ctx, cq, rope->img_cos, rope->img_sin, num_heads, head_dim);
        }

        // Reshape for multi-head attention
        cq = ggml_reshape_4d(ctx, cq, head_dim, num_heads, seq_len, batch);
        ck = ggml_reshape_4d(ctx, ck, head_dim, num_heads, seq_ctx, batch);
        cv = ggml_reshape_4d(ctx, cv, head_dim, num_heads, seq_ctx, batch);

        cq = ggml_permute(ctx, cq, 0, 2, 1, 3);
        ck = ggml_permute(ctx, ck, 0, 2, 1, 3);
        cv = ggml_permute(ctx, cv, 0, 2, 1, 3);

        struct ggml_tensor * cross_out;
        if (use_flash_attn) {
            cross_out = ggml_flash_attn_ext(ctx, cq, ck, cv, nullptr, scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_prec(cross_out, GGML_PREC_F32);
            cross_out = ggml_reshape_3d(ctx, cross_out, hidden_size, seq_len, batch);
        } else {
            cq = ggml_cont(ctx, cq);
            ck = ggml_cont(ctx, ck);
            cq = ggml_scale(ctx, cq, scale);
            struct ggml_tensor * attn = ggml_mul_mat(ctx, ck, cq);
            attn = ggml_soft_max(ctx, attn);
            cross_out = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, cv)), attn);
            cross_out = ggml_permute(ctx, cross_out, 0, 2, 1, 3);
            cross_out = ggml_cont(ctx, cross_out);
            cross_out = ggml_reshape_3d(ctx, cross_out, hidden_size, seq_len, batch);
        }

        // Output projection
        cross_out = dit_linear(ctx, cross_out, block->cross_attn.to_out, block->cross_attn.to_out_bias);

        // Plain residual (no gate)
        x = ggml_add(ctx, residual, cross_out);
    }

    // === FFN Path ===
    residual = x;

    // LayerNorm (norm3 = FFN norm in our struct ordering)
    if (block->norm3) {
        struct ggml_tensor * nw = block->norm3;
        if (nw->type != GGML_TYPE_F32) {
            nw = ggml_cast(ctx, nw, GGML_TYPE_F32);
        }
        x = ggml_norm(ctx, x, norm_eps);
        x = ggml_mul(ctx, x, nw);
    }

    // Standard GELU MLP (not GEGLU, not SiLU-gated)
    x = dit_build_mlp(ctx, x, &block->mlp);

    // Plain residual
    x = ggml_add(ctx, residual, x);

    return x;
}

// Build Qwen-Image joint attention (separate Q/K/V for image and text)
// Image queries attend to concatenated image+text keys/values
// Text queries attend to concatenated image+text keys/values
static void dit_build_qwen_joint_attention(
    struct ggml_context * ctx,
    struct ggml_tensor ** img,
    struct ggml_tensor ** txt,
    const dit_mmdit_block * block,
    const std::map<std::string, struct ggml_tensor *> * tensors,
    const std::string & prefix,
    int num_heads,
    int head_dim,
    float norm_eps,
    const dit_rope_tensors * rope = nullptr,
    bool use_flash_attn = false
) {
    float scale = 1.0f / sqrtf((float)head_dim);
    // Tensors are [hidden_size, seq_len, batch] in GGML layout
    int64_t hidden = (*img)->ne[0];   // Hidden dimension (3072)
    int64_t img_seq = (*img)->ne[1];  // Image sequence length (256 patches)
    int64_t txt_seq = (*txt)->ne[1];  // Text sequence length (n tokens)
    int64_t batch = (*img)->ne[2];    // Batch size

    // Debug output controlled by LLAMA_DEBUG_DIT env var (very verbose - 26 prints per block × 60 blocks)

    // Helper to get tensor from map
    auto get_tensor = [&](const std::string & name) -> struct ggml_tensor * {
        auto it = tensors->find(name);
        if (it != tensors->end()) {
            return it->second;
        }
        return nullptr;
    };

    // Image Q/K/V projections
    if (dit_debug) fprintf(stderr, "  qwen_joint_attn: block->attn.to_q %s, to_k %s, to_v %s\n",
            block->attn.to_q ? "found" : "NULL",
            block->attn.to_k ? "found" : "NULL",
            block->attn.to_v ? "found" : "NULL");
    if (block->attn.to_q) {
        if (dit_debug) fprintf(stderr, "  qwen_joint_attn: to_q [%lld, %lld] x img [%lld, %lld]\n",
                (long long)block->attn.to_q->ne[0], (long long)block->attn.to_q->ne[1],
                (long long)(*img)->ne[0], (long long)(*img)->ne[1]);
    }

    struct ggml_tensor * img_q = dit_linear(ctx, *img, block->attn.to_q, block->attn.to_q_bias);
    if (dit_debug) fprintf(stderr, "  qwen_joint_attn: img_q [%lld, %lld]\n", (long long)img_q->ne[0], (long long)img_q->ne[1]);

    struct ggml_tensor * img_k = dit_linear(ctx, *img, block->attn.to_k, block->attn.to_k_bias);
    struct ggml_tensor * img_v = dit_linear(ctx, *img, block->attn.to_v, block->attn.to_v_bias);
    if (dit_debug) fprintf(stderr, "  qwen_joint_attn: img_q/k/v done\n");


    // Text Q/K/V projections (add_* tensors from Qwen-Image naming)
    struct ggml_tensor * txt_q_w = get_tensor(prefix + ".attn.add_q_proj.weight");
    struct ggml_tensor * txt_q_b = get_tensor(prefix + ".attn.add_q_proj.bias");
    struct ggml_tensor * txt_k_w = get_tensor(prefix + ".attn.add_k_proj.weight");
    struct ggml_tensor * txt_k_b = get_tensor(prefix + ".attn.add_k_proj.bias");
    struct ggml_tensor * txt_v_w = get_tensor(prefix + ".attn.add_v_proj.weight");
    struct ggml_tensor * txt_v_b = get_tensor(prefix + ".attn.add_v_proj.bias");

    struct ggml_tensor * txt_q = dit_linear(ctx, *txt, txt_q_w, txt_q_b);
    struct ggml_tensor * txt_k = dit_linear(ctx, *txt, txt_k_w, txt_k_b);
    struct ggml_tensor * txt_v = dit_linear(ctx, *txt, txt_v_w, txt_v_b);

    // Per-head QK normalization for image stream
    // QK norm weight is [head_dim], must normalize each head independently
    if (block->attn.q_norm && block->attn.k_norm) {
        img_q = dit_qk_norm(ctx, img_q, block->attn.q_norm, num_heads, head_dim, norm_eps);
        img_k = dit_qk_norm(ctx, img_k, block->attn.k_norm, num_heads, head_dim, norm_eps);
    }

    // Per-head QK normalization for text stream
    struct ggml_tensor * txt_q_norm = get_tensor(prefix + ".attn.norm_added_q.weight");
    struct ggml_tensor * txt_k_norm = get_tensor(prefix + ".attn.norm_added_k.weight");
    if (txt_q_norm && txt_k_norm) {
        txt_q = dit_qk_norm(ctx, txt_q, txt_q_norm, num_heads, head_dim, norm_eps);
        txt_k = dit_qk_norm(ctx, txt_k, txt_k_norm, num_heads, head_dim, norm_eps);
    }

    // Apply RoPE after QK norm, before attention
    // RoPE is applied to Q and K (not V) using complex multiplication
    // Image tokens use 3D factored frequencies (frame, height, width)
    // Text tokens use 1D frequencies with offset positions
    // Uses native ggml ops (mul/add/sub/permute/concat) — works on all backends
    if (rope && rope->img_cos && rope->img_sin) {
        img_q = dit_apply_rope_native(ctx, img_q, rope->img_cos, rope->img_sin, num_heads, head_dim);
        img_k = dit_apply_rope_native(ctx, img_k, rope->img_cos, rope->img_sin, num_heads, head_dim);
    }
    if (rope && rope->txt_cos && rope->txt_sin) {
        txt_q = dit_apply_rope_native(ctx, txt_q, rope->txt_cos, rope->txt_sin, num_heads, head_dim);
        txt_k = dit_apply_rope_native(ctx, txt_k, rope->txt_cos, rope->txt_sin, num_heads, head_dim);
    }

    // Concatenate keys and values along sequence dimension (dim 1 for [hidden, seq] layout)
    // Order: text FIRST, then image (matches diffusers/ComfyUI: torch.cat([txt_k, img_k]))
    // This is critical because RoPE positions are computed with text positions first
    if (dit_debug) fprintf(stderr, "  qwen_joint_attn: txt_k [%lld, %lld], img_k [%lld, %lld]\n",
            (long long)txt_k->ne[0], (long long)txt_k->ne[1],
            (long long)img_k->ne[0], (long long)img_k->ne[1]);

    struct ggml_tensor * all_k = ggml_concat(ctx, txt_k, img_k, 1);
    struct ggml_tensor * all_v = ggml_concat(ctx, txt_v, img_v, 1);
    if (dit_debug) fprintf(stderr, "  qwen_joint_attn: all_k [%lld, %lld] after concat\n",
            (long long)all_k->ne[0], (long long)all_k->ne[1]);


    int64_t total_seq = img_seq + txt_seq;

    // Reshape for multi-head attention: [hidden, seq, batch] -> [head_dim, seq, num_heads, batch]
    auto reshape_qkv = [&](struct ggml_tensor * t, int64_t seq, const char * name) {
        if (dit_debug) fprintf(stderr, "  qwen_joint_attn: reshape %s: input [%lld, %lld, %lld, %lld]\n",
                name, (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3]);
    
        t = ggml_reshape_4d(ctx, t, head_dim, num_heads, seq, batch);
        if (dit_debug) fprintf(stderr, "  qwen_joint_attn: reshape %s: after reshape_4d [%lld, %lld, %lld, %lld]\n",
                name, (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3]);
    
        t = ggml_permute(ctx, t, 0, 2, 1, 3);  // [head_dim, seq, num_heads, batch]
        if (dit_debug) fprintf(stderr, "  qwen_joint_attn: reshape %s: after permute [%lld, %lld, %lld, %lld]\n",
                name, (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3]);
    
        // ggml_cont only needed for manual attention matmul path;
        // flash_attn_ext handles non-contiguous (permuted) inputs natively
        return use_flash_attn ? t : ggml_cont(ctx, t);
    };

    img_q = reshape_qkv(img_q, img_seq, "img_q");
    txt_q = reshape_qkv(txt_q, txt_seq, "txt_q");
    all_k = reshape_qkv(all_k, total_seq, "all_k");
    all_v = reshape_qkv(all_v, total_seq, "all_v");

    if (dit_debug) fprintf(stderr, "  qwen_joint_attn: after reshape - img_q [%lld, %lld, %lld, %lld]\n",
            (long long)img_q->ne[0], (long long)img_q->ne[1],
            (long long)img_q->ne[2], (long long)img_q->ne[3]);
    if (dit_debug) fprintf(stderr, "  qwen_joint_attn: after reshape - all_k [%lld, %lld, %lld, %lld]\n",
            (long long)all_k->ne[0], (long long)all_k->ne[1],
            (long long)all_k->ne[2], (long long)all_k->ne[3]);


    struct ggml_tensor * img_out;
    struct ggml_tensor * txt_out;

    if (use_flash_attn) {
        // Flash attention: fused QK^T + softmax + AV
        // q/k/v: [head_dim, seq, num_heads, batch], V is NOT transposed
        img_out = ggml_flash_attn_ext(ctx, img_q, all_k, all_v, nullptr, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(img_out, GGML_PREC_F32);
        txt_out = ggml_flash_attn_ext(ctx, txt_q, all_k, all_v, nullptr, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(txt_out, GGML_PREC_F32);

        // Flash attn output: [head_dim, num_heads, seq, batch] (already contiguous)
        auto reshape_fa_output = [&](struct ggml_tensor * t, int64_t seq) {
            if (batch == 1) {
                t = ggml_reshape_2d(ctx, t, hidden, seq);
            } else {
                t = ggml_reshape_3d(ctx, t, hidden, seq, batch);
            }
            return t;
        };
        img_out = reshape_fa_output(img_out, img_seq);
        txt_out = reshape_fa_output(txt_out, txt_seq);
    } else {
        // Manual attention
        img_q = ggml_scale(ctx, img_q, scale);
        txt_q = ggml_scale(ctx, txt_q, scale);

        if (dit_debug) fprintf(stderr, "  qwen_joint_attn: before mul_mat\n");

        // Image attention: img_q @ all_k^T -> softmax -> @ all_v
        struct ggml_tensor * img_attn = ggml_mul_mat(ctx, all_k, img_q);
        if (dit_debug) fprintf(stderr, "  qwen_joint_attn: after mul_mat, img_attn [%lld, %lld, %lld, %lld]\n",
                (long long)img_attn->ne[0], (long long)img_attn->ne[1],
                (long long)img_attn->ne[2], (long long)img_attn->ne[3]);

        img_attn = ggml_soft_max(ctx, img_attn);

        struct ggml_tensor * all_v_t = ggml_transpose(ctx, all_v);
        struct ggml_tensor * all_v_tc = ggml_cont(ctx, all_v_t);

        img_out = ggml_mul_mat(ctx, all_v_tc, img_attn);
        if (dit_debug) fprintf(stderr, "  qwen_joint_attn: img_out [%lld, %lld, %lld, %lld]\n",
                (long long)img_out->ne[0], (long long)img_out->ne[1],
                (long long)img_out->ne[2], (long long)img_out->ne[3]);

        // Text attention: txt_q @ all_k^T -> softmax -> @ all_v
        struct ggml_tensor * txt_attn = ggml_mul_mat(ctx, all_k, txt_q);
        txt_attn = ggml_soft_max(ctx, txt_attn);
        txt_out = ggml_mul_mat(ctx, all_v_tc, txt_attn);

        // Reshape back: [head_dim, seq, num_heads, batch] -> [hidden, seq]
        auto reshape_output = [&](struct ggml_tensor * t, int64_t seq) {
            t = ggml_permute(ctx, t, 0, 2, 1, 3);
            t = ggml_cont(ctx, t);
            if (batch == 1) {
                t = ggml_reshape_2d(ctx, t, hidden, seq);
            } else {
                t = ggml_reshape_3d(ctx, t, hidden, seq, batch);
            }
            return t;
        };
        img_out = reshape_output(img_out, img_seq);
        txt_out = reshape_output(txt_out, txt_seq);
    }

    if (dit_debug) fprintf(stderr, "  qwen_joint_attn: after reshape_output - img_out [%lld, %lld, %lld]\n",
            (long long)img_out->ne[0], (long long)img_out->ne[1], (long long)img_out->ne[2]);
    if (dit_debug) fprintf(stderr, "  qwen_joint_attn: after reshape_output - txt_out [%lld, %lld, %lld]\n",
            (long long)txt_out->ne[0], (long long)txt_out->ne[1], (long long)txt_out->ne[2]);


    // Output projections with precision scaling (1/32) to reduce quantization error
    // Reference: stable-diffusion.cpp QwenImageAttention to_out scale=1/32
    static constexpr float ATTN_OUT_SCALE = 1.0f / 32.0f;
    img_out = dit_linear(ctx, img_out, block->attn.to_out, block->attn.to_out_bias, ATTN_OUT_SCALE);

    struct ggml_tensor * txt_out_w = get_tensor(prefix + ".attn.to_add_out.weight");
    struct ggml_tensor * txt_out_b = get_tensor(prefix + ".attn.to_add_out.bias");
    txt_out = dit_linear(ctx, txt_out, txt_out_w, txt_out_b, ATTN_OUT_SCALE);

    *img = img_out;
    *txt = txt_out;
}

// Build Qwen-Image MMDiT block
// Unlike SD3 MMDiT, Qwen-Image has:
// - Separate modulation for image and text streams
// - Separate Q/K/V projections for joint attention
// - Standard GELU activation in MLPs (NOT GEGLU despite tensor naming)
static void dit_build_qwen_mmdit_block(
    struct ggml_context * ctx,
    struct ggml_tensor ** img,
    struct ggml_tensor ** txt,
    struct ggml_tensor * t_emb,
    const dit_mmdit_block * block,
    const std::map<std::string, struct ggml_tensor *> * tensors,
    int block_idx,
    int num_heads,
    int head_dim,
    int hidden_size,
    float norm_eps,
    const dit_rope_tensors * rope = nullptr,
    bool use_flash_attn = false
) {
    static const bool dit_debug = (getenv("LLAMA_DEBUG_DIT") != nullptr);
    std::string prefix = "transformer_blocks." + std::to_string(block_idx);

    if (dit_debug) fprintf(stderr, "  qwen_mmdit: block %d, img [%lld, %lld], txt [%lld, %lld], t_emb [%lld, %lld]\n",
            block_idx, (long long)(*img)->ne[0], (long long)(*img)->ne[1],
            (long long)(*txt)->ne[0], (long long)(*txt)->ne[1],
            (long long)t_emb->ne[0], (long long)t_emb->ne[1]);

    // Helper to get tensor from map
    auto get_tensor = [&](const std::string & name) -> struct ggml_tensor * {
        auto it = tensors->find(name);
        if (it != tensors->end()) {
            return it->second;
        }
        return nullptr;
    };

    // Debug: mark intermediate tensors for block 0 to find where values explode
    static const bool dit_stats_debug_blk = (getenv("LLAMA_DEBUG_DIT_STATS") != nullptr);
    auto mark_debug = [&](struct ggml_tensor * t, const char * suffix) {
        if (dit_stats_debug_blk && block_idx == 0) {
            char name[64];
            snprintf(name, sizeof(name), "dbg_b0_%s", suffix);
            ggml_set_name(t, name);
            ggml_set_output(t);
        }
    };

    // Get image modulation weights
    struct ggml_tensor * img_mod_w = get_tensor(prefix + ".img_mod.1.weight");
    struct ggml_tensor * img_mod_b = get_tensor(prefix + ".img_mod.1.bias");

    if (img_mod_w) {
        if (dit_debug) fprintf(stderr, "  qwen_mmdit: img_mod.1.weight [%lld, %lld, %lld, %lld]\n",
                (long long)img_mod_w->ne[0], (long long)img_mod_w->ne[1],
                (long long)img_mod_w->ne[2], (long long)img_mod_w->ne[3]);
    }
    if (dit_debug) fprintf(stderr, "  qwen_mmdit: img_mod.1.weight %s, block->adaln.silu_linear %s\n",
            img_mod_w ? "found" : "NULL", block->adaln.silu_linear ? "found" : "NULL");


    // Compute AdaLN modulation for image stream
    struct ggml_tensor * img_adaln = dit_silu(ctx, t_emb);
    if (dit_debug) fprintf(stderr, "  qwen_mmdit: after silu, img_adaln [%lld, %lld]\n",
            (long long)img_adaln->ne[0], (long long)img_adaln->ne[1]);

    // Debug: mark silu(t_emb) before modulation linear
    mark_debug(img_adaln, "silu_t");

    if (img_mod_w) {
        // Use dynamically looked up weight instead of block->adaln
        if (dit_debug) fprintf(stderr, "  qwen_mmdit: doing dit_linear with img_mod_w [%lld, %lld] x img_adaln [%lld, %lld]\n",
                (long long)img_mod_w->ne[0], (long long)img_mod_w->ne[1],
                (long long)img_adaln->ne[0], (long long)img_adaln->ne[1]);
    
        // No precision scaling on modulation — reference doesn't scale it
        img_adaln = dit_linear(ctx, img_adaln, img_mod_w, img_mod_b);
        if (dit_debug) fprintf(stderr, "  qwen_mmdit: after dit_linear, img_adaln [%lld, %lld]\n",
                (long long)img_adaln->ne[0], (long long)img_adaln->ne[1]);
    
        // Debug: mark raw modulation output before split
        mark_debug(img_adaln, "mod_raw");
    } else if (block->adaln.silu_linear) {
        img_adaln = dit_linear(ctx, img_adaln, block->adaln.silu_linear, block->adaln.silu_linear_bias);
    }

    // Compute AdaLN modulation for text stream (separate weights)
    struct ggml_tensor * txt_mod_w = get_tensor(prefix + ".txt_mod.1.weight");
    struct ggml_tensor * txt_mod_b = get_tensor(prefix + ".txt_mod.1.bias");
    if (dit_debug) fprintf(stderr, "  qwen_mmdit: txt_mod.1.weight %s\n", txt_mod_w ? "found" : "NULL");

    struct ggml_tensor * txt_adaln = dit_silu(ctx, t_emb);
    if (txt_mod_w) {
        txt_adaln = dit_linear(ctx, txt_adaln, txt_mod_w, txt_mod_b);
        if (dit_debug) fprintf(stderr, "  qwen_mmdit: after txt_adaln projection [%lld, %lld]\n",
                (long long)txt_adaln->ne[0], (long long)txt_adaln->ne[1]);
    
    }

    // Split modulation parameters (6 per stream: shift1, scale1, gate1, shift2, scale2, gate2)
    dit_adaln_params img_mod = {};
    dit_adaln_params txt_mod = {};
    if (dit_debug) fprintf(stderr, "  qwen_mmdit: splitting modulations (hidden_size=%d, 6*hs=%d)\n", hidden_size, 6*hidden_size);

    if (img_adaln && img_adaln->ne[0] >= 6 * hidden_size) {
        if (dit_debug) fprintf(stderr, "  qwen_mmdit: splitting img_adaln [%lld, %lld]\n",
                (long long)img_adaln->ne[0], (long long)img_adaln->ne[1]);
    
        // No gate clamping — reference doesn't clamp gates
        img_mod = dit_split_adaln_modulation(ctx, img_adaln, hidden_size);
        if (dit_debug) fprintf(stderr, "  qwen_mmdit: img_mod split done, shift1 [%lld, %lld]\n",
                img_mod.shift1 ? (long long)img_mod.shift1->ne[0] : -1,
                img_mod.shift1 ? (long long)img_mod.shift1->ne[1] : -1);
    
    }
    if (txt_adaln && txt_adaln->ne[0] >= 6 * hidden_size) {
        txt_mod = dit_split_adaln_modulation(ctx, txt_adaln, hidden_size);
        if (dit_debug) fprintf(stderr, "  qwen_mmdit: txt_mod split done\n");
    
    }

    // Pre-attention: apply AdaLN to each stream (no explicit norm weights in Qwen-Image)
    if (dit_debug) fprintf(stderr, "  qwen_mmdit: applying AdaLN to img [%lld, %lld]\n",
            (long long)(*img)->ne[0], (long long)(*img)->ne[1]);

    struct ggml_tensor * img_normed = dit_apply_adaln(ctx, *img, img_mod.shift1, img_mod.scale1, nullptr, norm_eps);
    mark_debug(img_normed, "adaln1");
    mark_debug(img_mod.gate1, "gate1");
    mark_debug(img_mod.gate2, "gate2");

    if (dit_debug) fprintf(stderr, "  qwen_mmdit: img_normed [%lld, %lld]\n",
            (long long)img_normed->ne[0], (long long)img_normed->ne[1]);

    struct ggml_tensor * txt_normed = dit_apply_adaln(ctx, *txt, txt_mod.shift1, txt_mod.scale1, nullptr, norm_eps);
    if (dit_debug) fprintf(stderr, "  qwen_mmdit: txt_normed [%lld, %lld]\n",
            (long long)txt_normed->ne[0], (long long)txt_normed->ne[1]);


    // Store originals for residual
    struct ggml_tensor * img_residual = *img;
    struct ggml_tensor * txt_residual = *txt;

    // Joint attention with separate Q/K/V projections
    *img = img_normed;
    *txt = txt_normed;
    dit_build_qwen_joint_attention(ctx, img, txt, block, tensors, prefix, num_heads, head_dim, norm_eps, rope, use_flash_attn);
    mark_debug(*img, "attn_out");

    // Gated residual connections for attention
    *img = dit_apply_gate(ctx, img_residual, *img, img_mod.gate1);
    mark_debug(*img, "after_gate1");
    *txt = dit_apply_gate(ctx, txt_residual, *txt, txt_mod.gate1);

    // Pre-MLP: apply AdaLN to each stream
    img_normed = dit_apply_adaln(ctx, *img, img_mod.shift2, img_mod.scale2, nullptr, norm_eps);
    txt_normed = dit_apply_adaln(ctx, *txt, txt_mod.shift2, txt_mod.scale2, nullptr, norm_eps);

    // Save residuals
    img_residual = *img;
    txt_residual = *txt;

    // MLPs for each stream (standard MLP with GELU, not GEGLU)
    // Reference precision_fix: scale=1/128 for fc2 ONLY (output linear)
    // fc1 uses no scaling (reference doesn't scale the first linear)
    static constexpr float MLP_FC2_SCALE = 1.0f / 128.0f;
    struct ggml_tensor * img_mlp_out = dit_build_mlp(ctx, img_normed, &block->mlp_img, MLP_FC2_SCALE);
    mark_debug(img_mlp_out, "mlp_out");
    struct ggml_tensor * txt_mlp_out = dit_build_mlp(ctx, txt_normed, &block->mlp_txt, MLP_FC2_SCALE);

    // Gated residual connections for MLP
    *img = dit_apply_gate(ctx, img_residual, img_mlp_out, img_mod.gate2);
    mark_debug(*img, "after_gate2");
    *txt = dit_apply_gate(ctx, txt_residual, txt_mlp_out, txt_mod.gate2);
}

// Build Qwen-Image MMDiT block for edit mode (ref_latents + dual timestep)
// The image stream contains concatenated [current_patches; reference_patches].
// Current patches use t_emb_curr (actual timestep) for AdaLN modulation.
// Reference patches use t_emb_ref (zero timestep = fully denoised) for AdaLN modulation.
// Joint attention operates on the full combined sequence (current + ref + text).
static void dit_build_qwen_mmdit_block_edit(
    struct ggml_context * ctx,
    struct ggml_tensor ** img,        // [hidden, N_curr + N_ref]
    struct ggml_tensor ** txt,        // [hidden, txt_seq]
    struct ggml_tensor * t_emb_curr,  // [hidden, 1] current timestep embedding
    struct ggml_tensor * t_emb_ref,   // [hidden, 1] reference (zero) timestep embedding
    int n_curr,                       // number of current patches
    int n_ref,                        // number of reference patches
    const dit_mmdit_block * block,
    const std::map<std::string, struct ggml_tensor *> * tensors,
    int block_idx,
    int num_heads,
    int head_dim,
    int hidden_size,
    float norm_eps,
    const dit_rope_tensors * rope,
    bool use_flash_attn = false
) {
    std::string prefix = "transformer_blocks." + std::to_string(block_idx);

    auto get_tensor = [&](const std::string & name) -> struct ggml_tensor * {
        auto it = tensors->find(name);
        return (it != tensors->end()) ? it->second : nullptr;
    };

    // Get modulation weights
    struct ggml_tensor * img_mod_w = get_tensor(prefix + ".img_mod.1.weight");
    struct ggml_tensor * img_mod_b = get_tensor(prefix + ".img_mod.1.bias");
    struct ggml_tensor * txt_mod_w = get_tensor(prefix + ".txt_mod.1.weight");
    struct ggml_tensor * txt_mod_b = get_tensor(prefix + ".txt_mod.1.bias");

    // Compute AdaLN modulation for current patches (actual timestep)
    struct ggml_tensor * img_adaln_curr = dit_silu(ctx, t_emb_curr);
    if (img_mod_w) {
        img_adaln_curr = dit_linear(ctx, img_adaln_curr, img_mod_w, img_mod_b);
    }

    // Compute AdaLN modulation for reference patches (zero timestep)
    struct ggml_tensor * img_adaln_ref = dit_silu(ctx, t_emb_ref);
    if (img_mod_w) {
        img_adaln_ref = dit_linear(ctx, img_adaln_ref, img_mod_w, img_mod_b);
    }

    // Text modulation uses current timestep (text is for the current generation)
    struct ggml_tensor * txt_adaln = dit_silu(ctx, t_emb_curr);
    if (txt_mod_w) {
        txt_adaln = dit_linear(ctx, txt_adaln, txt_mod_w, txt_mod_b);
    }

    // Split modulation into 6 params each: shift1, scale1, gate1, shift2, scale2, gate2
    dit_adaln_params img_mod_c = {};
    dit_adaln_params img_mod_r = {};
    dit_adaln_params txt_mod = {};

    if (img_adaln_curr && img_adaln_curr->ne[0] >= 6 * hidden_size) {
        img_mod_c = dit_split_adaln_modulation(ctx, img_adaln_curr, hidden_size);
    }
    if (img_adaln_ref && img_adaln_ref->ne[0] >= 6 * hidden_size) {
        img_mod_r = dit_split_adaln_modulation(ctx, img_adaln_ref, hidden_size);
    }
    if (txt_adaln && txt_adaln->ne[0] >= 6 * hidden_size) {
        txt_mod = dit_split_adaln_modulation(ctx, txt_adaln, hidden_size);
    }

    // --- Pre-attention: split img, apply AdaLN per-group, recombine ---
    struct ggml_tensor * img_curr = ggml_view_2d(ctx, *img, hidden_size, n_curr,
        (*img)->nb[1], 0);
    struct ggml_tensor * img_ref = ggml_view_2d(ctx, *img, hidden_size, n_ref,
        (*img)->nb[1], (size_t)n_curr * (*img)->nb[1]);

    struct ggml_tensor * img_curr_n = dit_apply_adaln(ctx, img_curr,
        img_mod_c.shift1, img_mod_c.scale1, nullptr, norm_eps);
    struct ggml_tensor * img_ref_n = dit_apply_adaln(ctx, img_ref,
        img_mod_r.shift1, img_mod_r.scale1, nullptr, norm_eps);

    struct ggml_tensor * img_normed = ggml_concat(ctx, img_curr_n, img_ref_n, 1);
    struct ggml_tensor * txt_normed = dit_apply_adaln(ctx, *txt,
        txt_mod.shift1, txt_mod.scale1, nullptr, norm_eps);

    // Store residuals
    struct ggml_tensor * img_residual = *img;
    struct ggml_tensor * txt_residual = *txt;

    // --- Joint attention on full combined sequence ---
    *img = img_normed;
    *txt = txt_normed;
    dit_build_qwen_joint_attention(ctx, img, txt, block, tensors, prefix,
        num_heads, head_dim, norm_eps, rope, use_flash_attn);

    // --- Post-attention: split, apply gate per-group, recombine ---
    struct ggml_tensor * img_a_c = ggml_view_2d(ctx, *img, hidden_size, n_curr,
        (*img)->nb[1], 0);
    struct ggml_tensor * img_a_r = ggml_view_2d(ctx, *img, hidden_size, n_ref,
        (*img)->nb[1], (size_t)n_curr * (*img)->nb[1]);
    struct ggml_tensor * res_c = ggml_view_2d(ctx, img_residual, hidden_size, n_curr,
        img_residual->nb[1], 0);
    struct ggml_tensor * res_r = ggml_view_2d(ctx, img_residual, hidden_size, n_ref,
        img_residual->nb[1], (size_t)n_curr * img_residual->nb[1]);

    struct ggml_tensor * img_g1_c = dit_apply_gate(ctx, res_c, img_a_c, img_mod_c.gate1);
    struct ggml_tensor * img_g1_r = dit_apply_gate(ctx, res_r, img_a_r, img_mod_r.gate1);

    *img = ggml_concat(ctx, img_g1_c, img_g1_r, 1);
    *txt = dit_apply_gate(ctx, txt_residual, *txt, txt_mod.gate1);

    // --- Pre-MLP: split, AdaLN per-group, recombine ---
    img_curr = ggml_view_2d(ctx, *img, hidden_size, n_curr,
        (*img)->nb[1], 0);
    img_ref = ggml_view_2d(ctx, *img, hidden_size, n_ref,
        (*img)->nb[1], (size_t)n_curr * (*img)->nb[1]);

    img_curr_n = dit_apply_adaln(ctx, img_curr,
        img_mod_c.shift2, img_mod_c.scale2, nullptr, norm_eps);
    img_ref_n = dit_apply_adaln(ctx, img_ref,
        img_mod_r.shift2, img_mod_r.scale2, nullptr, norm_eps);

    img_normed = ggml_concat(ctx, img_curr_n, img_ref_n, 1);
    txt_normed = dit_apply_adaln(ctx, *txt, txt_mod.shift2, txt_mod.scale2, nullptr, norm_eps);

    img_residual = *img;
    txt_residual = *txt;

    // --- MLP (per-token, works on combined sequence) ---
    static constexpr float MLP_FC2_SCALE = 1.0f / 128.0f;
    struct ggml_tensor * img_mlp_out = dit_build_mlp(ctx, img_normed, &block->mlp_img, MLP_FC2_SCALE);
    struct ggml_tensor * txt_mlp_out = dit_build_mlp(ctx, txt_normed, &block->mlp_txt, MLP_FC2_SCALE);

    // --- Post-MLP: split, apply gate per-group, recombine ---
    struct ggml_tensor * img_m_c = ggml_view_2d(ctx, img_mlp_out, hidden_size, n_curr,
        img_mlp_out->nb[1], 0);
    struct ggml_tensor * img_m_r = ggml_view_2d(ctx, img_mlp_out, hidden_size, n_ref,
        img_mlp_out->nb[1], (size_t)n_curr * img_mlp_out->nb[1]);
    res_c = ggml_view_2d(ctx, img_residual, hidden_size, n_curr,
        img_residual->nb[1], 0);
    res_r = ggml_view_2d(ctx, img_residual, hidden_size, n_ref,
        img_residual->nb[1], (size_t)n_curr * img_residual->nb[1]);

    struct ggml_tensor * img_g2_c = dit_apply_gate(ctx, res_c, img_m_c, img_mod_c.gate2);
    struct ggml_tensor * img_g2_r = dit_apply_gate(ctx, res_r, img_m_r, img_mod_r.gate2);

    *img = ggml_concat(ctx, img_g2_c, img_g2_r, 1);
    *txt = dit_apply_gate(ctx, txt_residual, txt_mlp_out, txt_mod.gate2);
}

// Build Chroma distilled guidance (ChromaApproximator)
// Replaces classifier-free guidance with a learned approximation.
// Architecture: in_proj -> 5x (RMSNorm -> Linear1 -> SiLU -> Linear2 + residual) -> out_proj
static struct ggml_tensor * dit_build_chroma_approx(
    struct ggml_context * ctx,
    struct ggml_tensor * t_emb,           // [hidden_size] timestep embedding
    const dit_chroma_approx * approx,
    float norm_eps
) {
    if (!approx->in_proj) { return nullptr; }

    // Project input to approximator hidden dim
    struct ggml_tensor * x = dit_linear(ctx, t_emb, approx->in_proj, approx->in_proj_bias);

    // Residual MLP layers with RMSNorm
    for (int i = 0; i < approx->n_layers; i++) {
        struct ggml_tensor * residual = x;

        // RMSNorm
        if (approx->layers[i].norm) {
            struct ggml_tensor * norm_w = approx->layers[i].norm;
            if (norm_w->type != GGML_TYPE_F32) {
                norm_w = ggml_cast(ctx, norm_w, GGML_TYPE_F32);
            }
            x = ggml_rms_norm(ctx, x, norm_eps);
            x = ggml_mul(ctx, x, norm_w);
        }

        // Linear1 -> SiLU -> Linear2
        x = dit_linear(ctx, x, approx->layers[i].linear1, approx->layers[i].linear1_bias);
        x = dit_silu(ctx, x);
        x = dit_linear(ctx, x, approx->layers[i].linear2, approx->layers[i].linear2_bias);

        // Residual connection
        x = ggml_add(ctx, x, residual);
    }

    // Project back to hidden_size
    x = dit_linear(ctx, x, approx->out_proj, approx->out_proj_bias);
    return x;
}

// Build Z-Image transformer block (S3-DiT single-stream with AdaLN-Zero)
// Each block: AdaLN-modulated RMSNorm -> Attention -> gated residual -> AdaLN-modulated RMSNorm -> MLP -> gated residual
static struct ggml_tensor * dit_build_z_image_block(
    struct ggml_context * ctx,
    struct ggml_tensor * x,               // [hidden_size, seq_len]
    struct ggml_tensor * t_emb,           // [hidden_size] timestep embedding
    const dit_z_image_block * block,
    int num_heads,
    int head_dim,
    int hidden_size,
    float norm_eps,
    bool qk_norm,
    bool use_flash_attn = false
) {
    float scale = 1.0f / sqrtf((float)head_dim);

    // Compute AdaLN modulation from timestep embedding
    struct ggml_tensor * adaln_out = dit_silu(ctx, t_emb);
    if (block->adaln.silu_linear) {
        adaln_out = dit_linear(ctx, adaln_out, block->adaln.silu_linear, block->adaln.silu_linear_bias);
    }

    // Split into 6 components: shift1, scale1, gate1, shift2, scale2, gate2
    dit_adaln_params mod = {};
    if (adaln_out && adaln_out->ne[0] >= 6 * hidden_size) {
        mod = dit_split_adaln_modulation(ctx, adaln_out, hidden_size);
    }

    // Attention with RMSNorm + AdaLN
    struct ggml_tensor * residual = x;

    // RMSNorm then AdaLN modulation
    if (block->norm1) {
        struct ggml_tensor * norm_w = block->norm1;
        if (norm_w->type != GGML_TYPE_F32) {
            norm_w = ggml_cast(ctx, norm_w, GGML_TYPE_F32);
        }
        x = ggml_rms_norm(ctx, x, norm_eps);
        x = ggml_mul(ctx, x, norm_w);
    }

    // Apply AdaLN modulation: x = x * (1 + scale1) + shift1
    if (mod.scale1) {
        struct ggml_tensor * scale_bc = ggml_reshape_2d(ctx, mod.scale1, mod.scale1->ne[0], 1);
        x = ggml_add(ctx, x, ggml_mul(ctx, x, scale_bc));
    }
    if (mod.shift1) {
        struct ggml_tensor * shift_bc = ggml_reshape_2d(ctx, mod.shift1, mod.shift1->ne[0], 1);
        x = ggml_add(ctx, x, shift_bc);
    }

    // Q, K, V projections
    struct ggml_tensor * q = dit_linear(ctx, x, block->q_proj, block->q_proj_bias);
    struct ggml_tensor * k = dit_linear(ctx, x, block->k_proj, block->k_proj_bias);
    struct ggml_tensor * v = dit_linear(ctx, x, block->v_proj, block->v_proj_bias);

    // QK normalization
    if (qk_norm && block->norm_q && block->norm_k) {
        q = dit_qk_norm(ctx, q, block->norm_q, num_heads, head_dim, norm_eps);
        k = dit_qk_norm(ctx, k, block->norm_k, num_heads, head_dim, norm_eps);
    }

    // Reshape for multi-head attention
    int64_t seq_len = x->ne[1];
    int64_t batch = 1;
    q = ggml_reshape_4d(ctx, q, head_dim, num_heads, seq_len, batch);
    k = ggml_reshape_4d(ctx, k, head_dim, num_heads, seq_len, batch);
    v = ggml_reshape_4d(ctx, v, head_dim, num_heads, seq_len, batch);

    // Permute for attention: [head_dim, seq_len, num_heads, batch]
    q = ggml_permute(ctx, q, 0, 2, 1, 3);
    k = ggml_permute(ctx, k, 0, 2, 1, 3);
    v = ggml_permute(ctx, v, 0, 2, 1, 3);

    // Scaled dot-product attention
    if (use_flash_attn) {
        // Fused flash attention: QK^T + softmax + AV in one op
        // flash_attn_ext handles non-contiguous (permuted) inputs natively
        // Output: [head_dim, num_heads, seq_len, batch] (contiguous)
        x = ggml_flash_attn_ext(ctx, q, k, v, nullptr, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(x, GGML_PREC_F32);
        x = ggml_reshape_2d(ctx, x, hidden_size, seq_len);
    } else {
        q = ggml_cont(ctx, q);  // permuted tensor must be contiguous for ggml_scale
        k = ggml_cont(ctx, k);
        q = ggml_scale(ctx, q, scale);
        struct ggml_tensor * attn = ggml_mul_mat(ctx, k, q);
        attn = ggml_soft_max(ctx, attn);
        x = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), attn);

        // Reshape back: [head_dim, seq_len, num_heads, batch] -> [hidden_size, seq_len]
        x = ggml_permute(ctx, x, 0, 2, 1, 3);
        x = ggml_cont(ctx, x);
        x = ggml_reshape_2d(ctx, x, hidden_size, seq_len);
    }

    // Output projection
    x = dit_linear(ctx, x, block->out_proj, block->out_proj_bias);

    // Gated residual: residual + gate1 * x
    x = dit_apply_gate(ctx, residual, x, mod.gate1);

    // MLP with RMSNorm + AdaLN
    residual = x;

    if (block->norm2) {
        struct ggml_tensor * norm_w = block->norm2;
        if (norm_w->type != GGML_TYPE_F32) {
            norm_w = ggml_cast(ctx, norm_w, GGML_TYPE_F32);
        }
        x = ggml_rms_norm(ctx, x, norm_eps);
        x = ggml_mul(ctx, x, norm_w);
    }

    // Apply AdaLN modulation for MLP: x = x * (1 + scale2) + shift2
    if (mod.scale2) {
        struct ggml_tensor * scale_bc = ggml_reshape_2d(ctx, mod.scale2, mod.scale2->ne[0], 1);
        x = ggml_add(ctx, x, ggml_mul(ctx, x, scale_bc));
    }
    if (mod.shift2) {
        struct ggml_tensor * shift_bc = ggml_reshape_2d(ctx, mod.shift2, mod.shift2->ne[0], 1);
        x = ggml_add(ctx, x, shift_bc);
    }

    // MLP: FC1 -> GELU -> FC2
    x = dit_build_mlp(ctx, x, &block->mlp);

    // Gated residual: residual + gate2 * x
    x = dit_apply_gate(ctx, residual, x, mod.gate2);

    return x;
}

// Build Krea-2-Turbo single-stream DiT block. Operates on the combined [text||image]
// stream (concatenation happens in the load path, Task 5); this block updates both
// text and image tokens read-write. Structure (see resolved-arch-facts ## Output Gate):
//   attn_out = attn((1+prescale)*norm1(x) + preshift)   [attention carries a learned
//              sigmoid gate: h = SDPA(...); h = h * sigmoid(to_gate(attn_input))]
//   x        = x + pregate  * attn_out
//   ff_out   = swiglu((1+postscale)*norm2(x) + postshift)
//   x        = x + postgate * ff_out
// AdaLN source: shared time modulation t_mod[6*hidden] + per-block scale_shift_table,
// split (prescale, preshift, pregate, postscale, postshift, postgate). GQA 48Q:12KV,
// per-head QK-norm before 3-axis RoPE, no biases anywhere.
// (Declared in llama-dit-internal.h — default arg lives there.)
// Additive logit for a masked key. Finite on purpose: ggml_soft_max subtracts the
// row max before exponentiating, and a row that was entirely -INFINITY would come
// back NaN. exp(-1e30 - max) underflows to exactly 0 for any plausible max.
static constexpr float KREA2_MASKED_LOGIT = -1e30f;

// Qwen-Image-2.1 uses the same finite mask convention.  Each segment attends
// to keys through its own end; text segments additionally use a triangular
// causal mask.
static constexpr float QWEN21_MASKED_LOGIT = -1e30f;

static struct ggml_tensor * dit_qwen21_modulate(
    struct ggml_context * ctx, struct ggml_tensor * x,
    struct ggml_tensor * row, int64_t prefix_len, bool gate
) {
    if (!row) return x;
    const int64_t hidden = x->ne[0];
    const int64_t seq = x->ne[1];
    auto apply = [&](struct ggml_tensor * part, struct ggml_tensor * value) {
        // modulation rows are strided views into the shared [hidden, 2, ...]
        // tensor; materialize before reshape (GGML requires contiguous input).
        value = ggml_reshape_2d(ctx, ggml_cont(ctx, value), hidden, 1);
        if (gate) return ggml_mul(ctx, part, ggml_tanh(ctx, value));
        return ggml_add(ctx, part, ggml_mul(ctx, part, value));
    };
    // `row` is [hidden, 2]: column 0 modulates the generated image and
    // column 1 modulates the text/reference prefix.  Slice each column before
    // applying it; reshaping the full two-column view doubles its element count.
    struct ggml_tensor * target_row = ggml_view_2d(ctx, row, hidden, 1, row->nb[1], 0);
    if (prefix_len <= 0) return apply(x, target_row);
    struct ggml_tensor * prefix = ggml_view_2d(ctx, x, hidden, prefix_len, x->nb[1], 0);
    struct ggml_tensor * target = ggml_view_2d(ctx, x, hidden, seq - prefix_len, x->nb[1], prefix_len * x->nb[1]);
    // The second time row conditions the text/reference prefix (t=0).
    const size_t es = ggml_element_size(row);
    // Column 1 is the zero-timestep modulation for the text prefix.  The
    // previous offset of zero accidentally reused the target (column 0)
    // modulation for text tokens.
    struct ggml_tensor * prefix_row = ggml_view_1d(ctx, row, hidden, row->nb[1]);
    prefix = apply(prefix, prefix_row);
    target = apply(target, target_row);
    return ggml_concat(ctx, prefix, target, 1);
}

static struct ggml_tensor * dit_build_qwen21_block(
    struct ggml_context * ctx, struct ggml_tensor * x,
    const dit_qwen21_block * block, const struct ggml_tensor * modulation,
    struct ggml_tensor * rope_cos, struct ggml_tensor * rope_sin,
    int num_heads, int head_dim, int64_t prefix_len, float eps, struct ggml_tensor * mask,
    struct ggml_tensor * fa_mask, bool use_flash_attn,
    struct ggml_tensor ** debug_mod1
) {
    const int64_t hidden = x->ne[0], seq = x->ne[1];
    const float scale = 1.0f / sqrtf((float) head_dim);
    const size_t es = ggml_element_size(modulation);
    auto tag = [&](struct ggml_tensor * t, const char * what) {
        return dit_qwen21_tag(ctx, t, dit_qwen21_dump_blk(), what);
    };
    auto modrow = [&](int i) { return ggml_view_2d(ctx, (struct ggml_tensor *) modulation, hidden, 2, modulation->nb[1], (size_t)i * hidden * es); };

    struct ggml_tensor * residual = x;
    x = ggml_norm(ctx, x, eps);
    x = tag(dit_qwen21_modulate(ctx, x, modrow(0), prefix_len, false), "mod1");
    if (debug_mod1 && !*debug_mod1) *debug_mod1 = x;
    struct ggml_tensor * q = dit_linear(ctx, x, block->attn.to_q, block->attn.to_q_bias);
    struct ggml_tensor * k = dit_linear(ctx, x, block->attn.to_k, block->attn.to_k_bias);
    struct ggml_tensor * v = dit_linear(ctx, x, block->attn.to_v, block->attn.to_v_bias);
    v = tag(v, "v_proj");
    q = tag(dit_qk_norm(ctx, q, block->attn.q_norm, num_heads, head_dim, eps), "q_norm");
    k = tag(dit_qk_norm(ctx, k, block->attn.k_norm, num_heads, head_dim, eps), "k_norm");
    q = tag(dit_apply_rope_native(ctx, q, rope_cos, rope_sin, num_heads, head_dim), "q_rope");
    k = tag(dit_apply_rope_native(ctx, k, rope_cos, rope_sin, num_heads, head_dim), "k_rope");
    q = ggml_permute(ctx, ggml_reshape_4d(ctx, q, head_dim, num_heads, seq, 1), 0, 2, 1, 3);
    k = ggml_permute(ctx, ggml_reshape_4d(ctx, k, head_dim, num_heads, seq, 1), 0, 2, 1, 3);
    v = ggml_permute(ctx, ggml_reshape_4d(ctx, v, head_dim, num_heads, seq, 1), 0, 2, 1, 3);
    if (use_flash_attn && fa_mask) {
        // The block-causal mask is a real [KV, Q] bias, which the CUDA FA
        // kernel accepts as an F16 matrix (the manual path materializes the
        // full O(seq^2) score tensor and is the Qwen 2.1 bottleneck).
        x = ggml_flash_attn_ext(ctx, q, k, v, fa_mask, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(x, GGML_PREC_F32);
        x = ggml_reshape_2d(ctx, x, hidden, seq);
    } else {
        q = ggml_cont(ctx, q); k = ggml_cont(ctx, k);
        struct ggml_tensor * scores = ggml_mul_mat(ctx, k, ggml_scale(ctx, q, scale));
        // Text is the prefix and is strictly causal. Target image tokens see all
        // text plus all target tokens. The full O(seq²) bias is intentional: this
        // is Qwen-Image-2.1's block-causal mask, not a padding mask.
        scores = ggml_add(ctx, scores, ggml_reshape_4d(ctx, mask, seq, seq, 1, 1));
        scores = ggml_soft_max(ctx, scores);
        scores = tag(scores, "attn_scores");
        x = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), scores);
        x = tag(x, "attn_raw");
        x = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3)), hidden, seq);
    }
    x = dit_linear(ctx, x, block->attn.to_out, block->attn.to_out_bias);
    x = tag(x, "attn_out");
    x = ggml_add(ctx, residual, dit_qwen21_modulate(ctx, x, modrow(1), prefix_len, true));
    x = tag(x, "after_attn");

    residual = x;
    x = ggml_norm(ctx, x, eps);
    x = dit_qwen21_modulate(ctx, x, modrow(2), prefix_len, false);
    if (block->mlp_gate_up) {
        struct ggml_tensor * gu = dit_linear(ctx, x, block->mlp_gate_up, nullptr);
        struct ggml_tensor * gate = ggml_view_2d(ctx, gu, gu->ne[0] / 2, seq, gu->nb[1], 0);
        struct ggml_tensor * up = ggml_view_2d(ctx, gu, gu->ne[0] / 2, seq, gu->nb[1], gu->ne[0] / 2 * ggml_element_size(gu));
        // CUDA's unary SiLU kernel requires a contiguous source; `gate` is a
        // strided half-view of the fused gate/up projection.
        x = ggml_mul(ctx, up, ggml_silu(ctx, ggml_cont(ctx, gate)));
    } else {
        x = ggml_mul(ctx, dit_linear(ctx, x, block->mlp_up, nullptr), ggml_silu(ctx, dit_linear(ctx, x, block->mlp_gate, nullptr)));
    }
    x = dit_linear(ctx, x, block->mlp_out, nullptr);
    x = tag(x, "mlp_out");
    return ggml_add(ctx, residual, dit_qwen21_modulate(ctx, x, modrow(3), prefix_len, true));
}

// Krea-2 intermediate dump: when LLAMA_KREA2_DUMP names a directory, every
// tensor tagged here is marked as a graph output and written to
// <dir>/sal_<name>.bin after the forward pass (see llama_dit_forward).
// This is what makes the reference parity harness bisectable inside a block.
static const char * dit_krea2_dump_dir() {
    static const char * d = getenv("LLAMA_KREA2_DUMP");
    return d;
}

// Returns a tagged COPY of `t` spliced into the graph. A copy is required: a
// tagged view is not protected from buffer reuse by the graph allocator (only
// the node carrying the OUTPUT flag is), so tagging a view in place yields a
// clobbered dump. Identity when dumping is off.
static struct ggml_tensor * dit_krea2_tag(struct ggml_context * ctx,
                                          struct ggml_tensor * t, int blk, const char * what) {
    if (!dit_krea2_dump_dir() || !t || blk < 0 || blk > 1) return t;
    struct ggml_tensor * c = ggml_cont(ctx, t);
    char name[GGML_MAX_NAME];
    snprintf(name, sizeof(name), "k2dbg_b%d_%s", blk, what);
    ggml_set_name(c, name);
    ggml_set_output(c);
    return c;
}

struct ggml_tensor * dit_build_krea2_block(
    struct ggml_context * ctx,
    struct ggml_tensor * x,               // [hidden_size, seq_len, batch] combined [text||image]
    struct ggml_tensor * t_mod,           // [6*hidden_size] shared time modulation (nullptr = no modulation)
    const dit_krea2_block * block,
    struct ggml_tensor * rope_cos,        // [half_dim, seq_len] RoPE cos table (nullptr = no RoPE)
    struct ggml_tensor * rope_sin,        // [half_dim, seq_len] RoPE sin table
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int hidden_size,
    float norm_eps,
    bool use_flash_attn,
    int block_idx,
    struct ggml_tensor * attn_bias,
    const struct llama_dit_ctx * lora_owner
) {
    float scale = 1.0f / sqrtf((float)head_dim);
    int64_t seq_len = x->ne[1];
    int64_t batch   = (ggml_n_dims(x) >= 3) ? x->ne[2] : 1;
    const int dbg_blk = block_idx;

    // --- 6-way AdaLN modulation: shared t_mod + per-block scale_shift_table ---
    // Order: prescale, preshift, pregate, postscale, postshift, postgate.
    struct ggml_tensor * prescale  = nullptr, * preshift  = nullptr, * pregate  = nullptr;
    struct ggml_tensor * postscale = nullptr, * postshift = nullptr, * postgate = nullptr;
    if (t_mod) {
        struct ggml_tensor * mod_vec = t_mod;
        if (mod_vec->type != GGML_TYPE_F32) {
            mod_vec = ggml_cast(ctx, mod_vec, GGML_TYPE_F32);
        }
        if (block->scale_shift_table) {
            struct ggml_tensor * table = block->scale_shift_table;
            if (table->type != GGML_TYPE_F32) {
                table = ggml_cast(ctx, table, GGML_TYPE_F32);
            }
            mod_vec = ggml_add(ctx, mod_vec, ggml_reshape_1d(ctx, table, 6 * hidden_size));
        }
        int64_t stride = hidden_size * ggml_element_size(mod_vec);
        prescale  = ggml_view_1d(ctx, mod_vec, hidden_size, 0 * stride);
        preshift  = ggml_view_1d(ctx, mod_vec, hidden_size, 1 * stride);
        pregate   = ggml_view_1d(ctx, mod_vec, hidden_size, 2 * stride);
        postscale = ggml_view_1d(ctx, mod_vec, hidden_size, 3 * stride);
        postshift = ggml_view_1d(ctx, mod_vec, hidden_size, 4 * stride);
        postgate  = ggml_view_1d(ctx, mod_vec, hidden_size, 5 * stride);
    }

    // === Self-Attention ===
    struct ggml_tensor * residual = x;

    // Pre-attention RMSNorm
    if (block->norm1) {
        struct ggml_tensor * nw = block->norm1;
        if (nw->type != GGML_TYPE_F32) nw = ggml_cast(ctx, nw, GGML_TYPE_F32);
        x = ggml_rms_norm(ctx, x, norm_eps);
        x = ggml_mul(ctx, x, nw);
    }

    // AdaLN pre-modulation: x = x * (1 + prescale) + preshift
    if (prescale) {
        struct ggml_tensor * sc = ggml_reshape_2d(ctx, prescale, hidden_size, 1);
        x = ggml_add(ctx, x, ggml_mul(ctx, x, sc));
    }
    if (preshift) {
        struct ggml_tensor * sh = ggml_reshape_2d(ctx, preshift, hidden_size, 1);
        x = ggml_add(ctx, x, sh);
    }

    // to_gate reads the modulated, normed attention input (before the projections)
    struct ggml_tensor * attn_input = dit_krea2_tag(ctx, x, dbg_blk, "attn_input");

    // Q, K, V projections (GQA: Q=num_heads*head_dim, K/V=num_kv_heads*head_dim, no bias)
    struct ggml_tensor * q = dit_mm(ctx, lora_owner, block->q_proj, x);
    struct ggml_tensor * k = dit_mm(ctx, lora_owner, block->k_proj, x);
    struct ggml_tensor * v = dit_mm(ctx, lora_owner, block->v_proj, x);
    q = dit_krea2_tag(ctx, q, dbg_blk, "q_raw");
    k = dit_krea2_tag(ctx, k, dbg_blk, "k_raw");

    // Per-head QK normalization (before RoPE)
    if (block->norm_q && block->norm_k) {
        q = dit_qk_norm(ctx, q, block->norm_q, num_heads,    head_dim, norm_eps);
        k = dit_qk_norm(ctx, k, block->norm_k, num_kv_heads, head_dim, norm_eps);
    }

    q = dit_krea2_tag(ctx, q, dbg_blk, "q_prerope");
    k = dit_krea2_tag(ctx, k, dbg_blk, "k_prerope");

    // 3-axis RoPE on Q and K (applied in [hidden, seq] space, before reshape)
    if (rope_cos && rope_sin) {
        q = dit_apply_rope_native(ctx, q, rope_cos, rope_sin, num_heads,    head_dim);
        k = dit_apply_rope_native(ctx, k, rope_cos, rope_sin, num_kv_heads, head_dim);
    }
    q = dit_krea2_tag(ctx, q, dbg_blk, "q");
    k = dit_krea2_tag(ctx, k, dbg_blk, "k");

    // Reshape Q for multi-head: [head_dim, seq_len, num_heads, batch]
    q = ggml_reshape_4d(ctx, q, head_dim, num_heads, seq_len, batch);
    q = ggml_permute(ctx, q, 0, 2, 1, 3);

    // Reshape K, V for GQA: [head_dim, seq_len, num_kv_heads, batch]
    k = ggml_reshape_4d(ctx, k, head_dim, num_kv_heads, seq_len, batch);
    k = ggml_permute(ctx, k, 0, 2, 1, 3);
    v = ggml_reshape_4d(ctx, v, head_dim, num_kv_heads, seq_len, batch);
    v = ggml_permute(ctx, v, 0, 2, 1, 3);

    // GQA: do NOT materialize the KV heads with ggml_repeat -- ggml_repeat TILES
    // (query head h would read kv head h % num_kv_heads), whereas the reference
    // `key.repeat_interleave(num_heads/num_kv_heads, dim=2)` maps h -> h / group.
    // ggml_mul_mat (and ggml_flash_attn_ext) already broadcast src0 over src1's
    // head axis with exactly the interleave mapping i02 = i12 / (ne12/ne02), so
    // the 12-head K/V are passed through unexpanded.

    // Scaled dot-product attention.
    // A key-padding bias forces the manual path: the bias is added to the logits
    // and broadcast over the query axis, which ggml_flash_attn_ext cannot express
    // (it wants a materialised, padded [kv, q] mask instead).
    if (use_flash_attn && !attn_bias) {
        x = ggml_flash_attn_ext(ctx, q, k, v, nullptr, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(x, GGML_PREC_F32);
        x = ggml_reshape_2d(ctx, x, num_heads * head_dim, seq_len * batch);
    } else {
        q = ggml_cont(ctx, q);
        k = ggml_cont(ctx, k);
        q = ggml_scale(ctx, q, scale);
        struct ggml_tensor * attn = ggml_mul_mat(ctx, k, q);   // [kv, q, heads, batch]
        if (attn_bias) {
            // [seq_len] -> [seq_len, 1, 1, 1]; ggml_add broadcasts src1 over the
            // query and head axes, so every query sees the same masked keys. The
            // reference's mask is exactly q-independent (Krea2Transformer2DModel
            // builds it as `cat([text_mask, image_ones])[:, None, None, :]`), so
            // the full [kv, q] matrix is never materialised.
            attn = ggml_add(ctx, attn, ggml_reshape_4d(ctx, attn_bias, seq_len, 1, 1, 1));
        }
        // TODO(krea2 ref_boost): the node's `_ref_attn_bias` adds log(b) to the
        // TARGET-query x REFERENCE-key sub-block only, i.e. a [n_kv, n_q] mask,
        // which this ggml_add would broadcast correctly with nothing more than a
        // reshape_4d(bias, seq_len, seq_len, 1, 1). It is DEFERRED in v1 (Task
        // 26) for cost, not shape: the bias would become an O(seq^2) F32 graph
        // INPUT -- ~300 MB at 1024^2 with one reference -- that the host refills
        // on every forward, where today's key-padding bias is O(seq). The node's
        // API default is ref_boost = 1.0, which is exactly no bias, so the
        // shipped behaviour is complete without it. Wire it here, and extend the
        // `krea2_attn_bias` fill in llama_dit_forward, if it is ever asked
        // for.
        attn = ggml_soft_max(ctx, attn);
        x = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), attn);
        x = ggml_permute(ctx, x, 0, 2, 1, 3);
        x = ggml_cont(ctx, x);
        x = ggml_reshape_2d(ctx, x, num_heads * head_dim, seq_len * batch);
    }

    x = dit_krea2_tag(ctx, x, dbg_blk, "sdpa");

    // Attention-internal learned sigmoid gate: h = h * sigmoid(to_gate(attn_input))
    if (block->attn_gate) {
        struct ggml_tensor * gate = dit_mm(ctx, lora_owner, block->attn_gate, attn_input);
        x = ggml_mul(ctx, x, ggml_sigmoid(ctx, gate));
    }
    x = dit_krea2_tag(ctx, x, dbg_blk, "gated");

    // Output projection (no bias)
    x = dit_mm(ctx, lora_owner, block->out_proj, x);
    x = dit_krea2_tag(ctx, x, dbg_blk, "attn_out");

    // Gated residual: residual + pregate * attn_out
    x = dit_apply_gate(ctx, residual, x, pregate);
    x = dit_krea2_tag(ctx, x, dbg_blk, "after_attn");

    // === SwiGLU FFN ===
    residual = x;

    // Pre-FFN RMSNorm
    if (block->norm2) {
        struct ggml_tensor * nw = block->norm2;
        if (nw->type != GGML_TYPE_F32) nw = ggml_cast(ctx, nw, GGML_TYPE_F32);
        x = ggml_rms_norm(ctx, x, norm_eps);
        x = ggml_mul(ctx, x, nw);
    }

    // AdaLN post-modulation: x = x * (1 + postscale) + postshift
    if (postscale) {
        struct ggml_tensor * sc = ggml_reshape_2d(ctx, postscale, hidden_size, 1);
        x = ggml_add(ctx, x, ggml_mul(ctx, x, sc));
    }
    if (postshift) {
        struct ggml_tensor * sh = ggml_reshape_2d(ctx, postshift, hidden_size, 1);
        x = ggml_add(ctx, x, sh);
    }

    x = dit_krea2_tag(ctx, x, dbg_blk, "ff_input");

    // SwiGLU: gate = SiLU(w1(x)), up = w3(x), out = w2(gate * up)
    {
        struct ggml_tensor * gate = ggml_silu(ctx, dit_mm(ctx, lora_owner, block->ffn_w1, x));
        struct ggml_tensor * up   = dit_mm(ctx, lora_owner, block->ffn_w3, x);
        x = dit_mm(ctx, lora_owner, block->ffn_w2, ggml_mul(ctx, gate, up));
    }
    x = dit_krea2_tag(ctx, x, dbg_blk, "ff_out");

    // Gated residual: residual + postgate * ff_out
    x = dit_apply_gate(ctx, residual, x, postgate);
    x = dit_krea2_tag(ctx, x, dbg_blk, "out");

    return x;
}

// Build one Krea-2-Turbo text-fusion refiner block (Krea2TextFusionBlock).
//
// A plain pre-norm transformer sub-block: pre-norm RMSNorm -> full MHA
// (kv=heads, per-head QK-norm, sigmoid output gate, NO RoPE, NO time
// modulation) -> post-norm RMSNorm -> SwiGLU. No biases anywhere.
//
// Unlike dit_build_krea2_block (which collapses batch into seq*batch and is
// therefore batch=1 only), this keeps every tensor 3D [dim, seq, batch] so the
// layerwise stage can run with batch = txt_seq. Residuals are plain adds (the
// refiner has no AdaLN gate).
//   x : [dim, seq, batch]
// Returns [dim, seq, batch].
static struct ggml_tensor * dit_build_krea2_refiner_block(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    const dit_krea2_refiner_block * block,
    int num_heads,
    int head_dim,
    int dim,
    float norm_eps,
    struct ggml_tensor * attn_bias,  // [seq] additive key-padding bias, or nullptr
    const struct llama_dit_ctx * lora_owner = nullptr
) {
    const float scale = 1.0f / sqrtf((float)head_dim);
    const int64_t seq_len = x->ne[1];
    const int64_t batch   = (ggml_n_dims(x) >= 3) ? x->ne[2] : 1;

    // === Self-Attention (pre-norm) ===
    struct ggml_tensor * residual = x;

    // Pre-attention RMSNorm
    {
        struct ggml_tensor * nw = block->prenorm;
        if (nw->type != GGML_TYPE_F32) nw = ggml_cast(ctx, nw, GGML_TYPE_F32);
        x = ggml_rms_norm(ctx, x, norm_eps);
        x = ggml_mul(ctx, x, nw);
    }

    // to_gate reads the normed attention input (before the projections)
    struct ggml_tensor * attn_input = x;

    // Q, K, V projections (full MHA, no bias)
    struct ggml_tensor * q = dit_mm(ctx, lora_owner, block->q_proj, x);
    struct ggml_tensor * k = dit_mm(ctx, lora_owner, block->k_proj, x);
    struct ggml_tensor * v = dit_mm(ctx, lora_owner, block->v_proj, x);

    // Per-head QK normalization (batch-safe; no RoPE in the refiner)
    if (block->norm_q && block->norm_k) {
        q = dit_qk_norm(ctx, q, block->norm_q, num_heads, head_dim, norm_eps);
        k = dit_qk_norm(ctx, k, block->norm_k, num_heads, head_dim, norm_eps);
    }

    // Reshape to [head_dim, seq, heads, batch]
    q = ggml_reshape_4d(ctx, q, head_dim, num_heads, seq_len, batch);
    q = ggml_permute(ctx, q, 0, 2, 1, 3);
    k = ggml_reshape_4d(ctx, k, head_dim, num_heads, seq_len, batch);
    k = ggml_permute(ctx, k, 0, 2, 1, 3);
    v = ggml_reshape_4d(ctx, v, head_dim, num_heads, seq_len, batch);
    v = ggml_permute(ctx, v, 0, 2, 1, 3);

    // Scaled dot-product attention (manual; batched over heads and batch)
    q = ggml_cont(ctx, q);
    k = ggml_cont(ctx, k);
    q = ggml_scale(ctx, q, scale);
    struct ggml_tensor * attn = ggml_mul_mat(ctx, k, q);          // [kv, q, heads, batch]
    if (attn_bias) {
        attn = ggml_add(ctx, attn, ggml_reshape_4d(ctx, attn_bias, seq_len, 1, 1, 1));
    }
    attn = ggml_soft_max(ctx, attn);
    x = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), attn);  // [head_dim, seq, heads, batch]
    x = ggml_permute(ctx, x, 0, 2, 1, 3);                        // [head_dim, heads, seq, batch]
    x = ggml_cont(ctx, x);
    x = ggml_reshape_3d(ctx, x, num_heads * head_dim, seq_len, batch);  // KEEP 3D [dim, seq, batch]

    // Attention-internal learned sigmoid gate: h = h * sigmoid(to_gate(attn_input))
    if (block->attn_gate) {
        struct ggml_tensor * gate = dit_mm(ctx, lora_owner, block->attn_gate, attn_input);  // [dim, seq, batch]
        x = ggml_mul(ctx, x, ggml_sigmoid(ctx, gate));
    }

    // Output projection (no bias) + plain residual
    x = dit_mm(ctx, lora_owner, block->out_proj, x);
    x = ggml_add(ctx, residual, x);

    // === SwiGLU FFN (pre-norm) ===
    residual = x;
    {
        struct ggml_tensor * nw = block->postnorm;
        if (nw->type != GGML_TYPE_F32) nw = ggml_cast(ctx, nw, GGML_TYPE_F32);
        x = ggml_rms_norm(ctx, x, norm_eps);
        x = ggml_mul(ctx, x, nw);
    }
    {
        struct ggml_tensor * gate = ggml_silu(ctx, dit_mm(ctx, lora_owner, block->ffn_w1, x));
        struct ggml_tensor * up   = dit_mm(ctx, lora_owner, block->ffn_w3, x);
        x = dit_mm(ctx, lora_owner, block->ffn_w2, ggml_mul(ctx, gate, up));
    }
    x = ggml_add(ctx, residual, x);

    return x;
}

// Core of the Krea-2-Turbo text-fusion refiner, over taps that are ALREADY
// stacked as [refiner_dim, n_taps, txt_seq] (seq = n_taps, batch = txt_seq):
//   1. Layerwise stage: attend across the tap axis, per token (batch = txt_seq).
//   2. Projector collapse: learned weighted sum over the n_taps axis -> [refiner_dim, txt_seq].
//   3. Token stage: attend across the token sequence (batch = 1).
// Callers that already hold the taps contiguously in tap-major order (see
// llama_dit_krea2_fuse_text) reach this directly with a single reshape;
// dit_build_krea2_refiner below is the per-tap-pointer wrapper.
static struct ggml_tensor * dit_build_krea2_refiner_stacked(
    struct ggml_context * ctx,
    const dit_krea2_refiner * refiner,
    struct ggml_tensor * stacked,   // [refiner_dim, n_taps, txt_seq]
    int num_heads,
    int head_dim,
    int refiner_dim,
    int ffn_hidden,
    float norm_eps,
    struct ggml_tensor * token_attn_bias,
    const struct llama_dit_ctx * lora_owner = nullptr
) {
    (void)ffn_hidden;  // FFN hidden is carried by the block's ffn_w* tensor shapes
    const int64_t txt_seq = stacked->ne[2];

    // 1. Layerwise stage: mix the taps per token.
    struct ggml_tensor * h = stacked;
    for (size_t i = 0; i < refiner->layerwise.size(); i++) {
        // Krea2TextFusion.forward calls the layerwise blocks with NO attention
        // mask (they attend across the 12-tap axis, which carries no padding).
        h = dit_build_krea2_refiner_block(ctx, h, &refiner->layerwise[i],
                                          num_heads, head_dim, refiner_dim, norm_eps,
                                          /*attn_bias=*/nullptr, lora_owner);
    }

    // 2. Projector collapse: Linear(n_taps -> 1) across the tap axis.
    //    Move the tap axis to ne[0] so mul_mat contracts it, then squeeze.
    struct ggml_tensor * ht = ggml_cont(ctx, ggml_permute(ctx, h, 1, 0, 2, 3));  // [n_taps, refiner_dim, txt_seq]
    struct ggml_tensor * collapsed = dit_mm(ctx, lora_owner, refiner->projector, ht);  // [1, refiner_dim, txt_seq]
    h = ggml_reshape_2d(ctx, collapsed, refiner_dim, txt_seq);                    // [refiner_dim, txt_seq]

    // 3. Token stage: refine across the token sequence (batch = 1).
    for (size_t i = 0; i < refiner->token.size(); i++) {
        // ...and the token blocks WITH it (`refiner_blocks(h, attention_mask)`).
        h = dit_build_krea2_refiner_block(ctx, h, &refiner->token[i],
                                          num_heads, head_dim, refiner_dim, norm_eps,
                                          token_attn_bias, lora_owner);
    }

    return h;  // [refiner_dim, txt_seq]
}

// Build the Krea-2-Turbo text-fusion refiner graph from n_taps separate
// [refiner_dim, txt_seq] tap tensors. See declaration in
// llama-dit-internal.h. Stacks them into [refiner_dim, n_taps, txt_seq]
// (tap axis = seq) and hands off to dit_build_krea2_refiner_stacked.
struct ggml_tensor * dit_build_krea2_refiner(
    struct ggml_context * ctx,
    const dit_krea2_refiner * refiner,
    struct ggml_tensor ** taps,
    int n_taps,
    int num_heads,
    int head_dim,
    int refiner_dim,
    int ffn_hidden,
    float norm_eps,
    struct ggml_tensor * token_attn_bias,
    const struct llama_dit_ctx * lora_owner
) {
    const int64_t txt_seq = taps[0]->ne[1];
    struct ggml_tensor * stacked = ggml_reshape_3d(ctx, taps[0], refiner_dim, 1, txt_seq);
    for (int i = 1; i < n_taps; i++) {
        struct ggml_tensor * t = ggml_reshape_3d(ctx, taps[i], refiner_dim, 1, txt_seq);
        stacked = ggml_concat(ctx, stacked, t, /*dim=*/1);
    }
    return dit_build_krea2_refiner_stacked(ctx, refiner, stacked,
        num_heads, head_dim, refiner_dim, ffn_hidden, norm_eps, token_attn_bias, lora_owner);
}

// Build the whole Krea-2-Turbo single-stream body. See the declaration in
// llama-dit-internal.h. Mirrors Krea2Transformer2DModel.forward:
//
//   temb_mod = time_mod_proj(GELU_tanh(temb))          # shared by all 28 blocks
//   h        = cat([txt, img], dim=seq)                # text tokens go FIRST
//   for block in blocks: h = block(h, temb_mod, rope)  # text is updated too
//   h        = h[txt_seq:]                             # ...then DROPPED
//   scale, shift = temb + last.modulation.lin          # [2, hidden] table
//   out      = last.linear((1+scale)*rmsnorm(h) + shift)
//
// `last.norm.scale` is stored pre-baked as 1+w, so it is a plain ggml_mul after
// ggml_rms_norm (never a second +1). `last.down`/`last.up` are dead weights and
// are not referenced. FA is off for this arch at every attention site.
struct ggml_tensor * dit_build_krea2_stream(
    struct ggml_context * ctx,
    struct ggml_tensor * img,             // [hidden_size, img_seq]
    struct ggml_tensor * txt,             // [hidden_size, txt_seq] (nullptr = image only)
    struct ggml_tensor * t_emb,           // [hidden_size, 1]
    const dit_krea2_head * head,
    const dit_krea2_block * blocks,
    int n_blocks,
    struct ggml_tensor * rope_cos,        // [head_dim/2, txt_seq + img_seq]
    struct ggml_tensor * rope_sin,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int hidden_size,
    float norm_eps,
    bool use_flash_attn,
    struct ggml_tensor * attn_bias,
    int64_t n_ref_tokens,
    const struct llama_dit_ctx * lora_owner
) {
    if (!ctx || !img || !head) { return nullptr; }

    const int64_t img_seq = img->ne[1];
    const int64_t txt_seq = txt ? txt->ne[1] : 0;
    if (n_ref_tokens < 0 || n_ref_tokens >= img_seq) {
        fprintf(stderr, "%s: n_ref_tokens=%lld does not fit in an image stream of %lld tokens\n",
                __func__, (long long)n_ref_tokens, (long long)img_seq);
        return nullptr;
    }

    // --- Shared time modulation: time_mod_proj(GELU_tanh(time_embed(t))) -> [6*hidden] ---
    struct ggml_tensor * t_mod = nullptr;
    if (t_emb && head->t_mod) {
        t_mod = dit_linear(ctx, dit_gelu(ctx, t_emb), head->t_mod, head->t_mod_bias, 1.0f, lora_owner);
        t_mod = ggml_reshape_1d(ctx, t_mod, 6 * (int64_t)hidden_size);
    }

    if (t_mod) t_mod = dit_krea2_tag(ctx, t_mod, 0, "tmod");

    // --- Single stream: text tokens concatenated AHEAD of the image tokens ---
    struct ggml_tensor * h = img;
    if (txt) {
        struct ggml_tensor * txt_4d = ggml_reshape_4d(ctx, txt, hidden_size, txt_seq, 1, 1);
        struct ggml_tensor * img_4d = ggml_reshape_4d(ctx, img, hidden_size, img_seq, 1, 1);
        h = ggml_concat(ctx, txt_4d, img_4d, 1);
        h = ggml_reshape_2d(ctx, h, hidden_size, txt_seq + img_seq);
    }

    // --- 28 single-stream blocks (text and image both updated read-write) ---
    for (int i = 0; i < n_blocks; i++) {
        h = dit_build_krea2_block(ctx, h, t_mod, &blocks[i], rope_cos, rope_sin,
            num_heads, num_kv_heads, head_dim, hidden_size, norm_eps, use_flash_attn,
            /*block_idx=*/i, attn_bias, lora_owner);
    }

    // --- Drop the text AND reference tokens: only the target reaches `last` ---
    //
    // The reference applies its slice AFTER the final layer
    // (`final[:, txtlen+srclen : txtlen+srclen+tgtlen]`); slicing before is
    // equivalent because `last` is token-wise -- an AdaLN from the shared t plus
    // a linear -- and it saves running it over rows nobody reads.
    if (txt || n_ref_tokens > 0) {
        h = ggml_view_2d(ctx, h, hidden_size, img_seq - n_ref_tokens, h->nb[1],
                         (txt_seq + n_ref_tokens) * h->nb[1]);
        h = ggml_cont(ctx, h);
    }

    // --- Final layer: AdaLN from temb + a [2, hidden] table, then the 6144->64 proj ---
    struct ggml_tensor * scale = nullptr;
    struct ggml_tensor * shift = nullptr;
    if (t_emb && head->final_table) {
        struct ggml_tensor * table = dit_ensure_f32(ctx, head->final_table);
        const size_t es = ggml_element_size(table);
        struct ggml_tensor * row0 = ggml_reshape_2d(ctx,
            ggml_view_1d(ctx, table, hidden_size, 0), hidden_size, 1);
        struct ggml_tensor * row1 = ggml_reshape_2d(ctx,
            ggml_view_1d(ctx, table, hidden_size, hidden_size * es), hidden_size, 1);
        struct ggml_tensor * tv = ggml_reshape_2d(ctx, t_emb, hidden_size, 1);
        scale = ggml_add(ctx, tv, row0);
        shift = ggml_add(ctx, tv, row1);
    }

    if (head->final_norm) {
        h = ggml_rms_norm(ctx, h, norm_eps);
        h = ggml_mul(ctx, h, dit_ensure_f32(ctx, head->final_norm));  // scale is pre-baked 1+w
    }
    if (scale) {
        h = ggml_add(ctx, h, ggml_mul(ctx, h, scale));  // (1 + scale) * norm(h)
        h = ggml_add(ctx, h, shift);
    }
    if (head->final_proj) {
        h = dit_linear(ctx, h, head->final_proj, head->final_proj_b, 1.0f, lora_owner);
    }

    return h;  // [out_dim, img_seq]
}

// Lumina-Image 2.0 stage dump: when LLAMA_LUMINA2_DUMP names a directory,
// every tensor tagged here is marked as a graph output and written to
// <dir>/sal_<name>.bin after the forward pass (see llama_dit_forward).
// This is what makes the reference parity harness bisectable per stage
// (embedders / context refiner / noise refiner / joint stack / final layer).
static const char * dit_lumina2_dump_dir() {
    static const char * d = getenv("LLAMA_LUMINA2_DUMP");
    return d;
}

// Returns a tagged COPY of `t` spliced into the graph. A copy is required: a
// tagged view is not protected from buffer reuse by the graph allocator (only
// the node carrying the OUTPUT flag is), so tagging a view in place yields a
// clobbered dump. Identity when dumping is off.
static struct ggml_tensor * dit_lumina2_tag(struct ggml_context * ctx,
                                            struct ggml_tensor * t, const char * what) {
    if (!dit_lumina2_dump_dir() || !t) return t;
    struct ggml_tensor * c = ggml_cont(ctx, t);
    char name[GGML_MAX_NAME];
    snprintf(name, sizeof(name), "l2dbg_%s", what);
    ggml_set_name(c, name);
    ggml_set_output(c);
    return c;
}

// Build Lumina 2.0 block (single-stream joint self-attention with GQA + sandwich norm)
// Works for all 3 block types: context_refiner (no modulation), noise_refiner (with modulation), main layers (with modulation)
// Architecture per block:
//   1. RMSNorm + optional AdaLN scale → GQA self-attention with QK norm + RoPE → post-attn RMSNorm → tanh-gated residual
//   2. RMSNorm + optional AdaLN scale → SwiGLU FFN → post-FFN RMSNorm → tanh-gated residual
static struct ggml_tensor * dit_build_lumina2_block(
    struct ggml_context * ctx,
    struct ggml_tensor * x,               // [hidden_size, seq_len, batch]
    struct ggml_tensor * t_emb,           // [1024] timestep embedding (nullptr for context_refiner)
    const dit_lumina2_block * block,
    struct ggml_tensor * rope_cos,        // [half_dim, seq_len] RoPE cos table (nullptr = no RoPE)
    struct ggml_tensor * rope_sin,        // [half_dim, seq_len] RoPE sin table
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int hidden_size,
    float norm_eps,
    float proportional_attn_scale,        // proportional attention: sqrt(log(seq_len, 256))
    bool use_flash_attn,
    bool adaln_silu = true                // Lumina2: SiLU before adaLN linear; Z-Image: no SiLU
) {
    float base_scale = 1.0f / sqrtf((float)head_dim);
    float scale = base_scale * proportional_attn_scale;
    int64_t seq_len = x->ne[1];
    int64_t batch = (ggml_n_dims(x) >= 3) ? x->ne[2] : 1;

    // --- AdaLN modulation (only for modulated blocks) ---
    // 4 params: scale_msa, gate_msa, scale_mlp, gate_mlp
    struct ggml_tensor * scale_msa = nullptr;
    struct ggml_tensor * gate_msa = nullptr;
    struct ggml_tensor * scale_mlp = nullptr;
    struct ggml_tensor * gate_mlp = nullptr;

    if (block->adaln_linear && t_emb) {
        struct ggml_tensor * adaln_in = adaln_silu ? dit_silu(ctx, t_emb) : t_emb;
        struct ggml_tensor * adaln_out = dit_linear(ctx, adaln_in, block->adaln_linear, block->adaln_linear_bias);
        // Split into 4 chunks of hidden_size
        int64_t stride = hidden_size * ggml_element_size(adaln_out);
        scale_msa = ggml_view_1d(ctx, adaln_out, hidden_size, 0 * stride);
        gate_msa  = ggml_view_1d(ctx, adaln_out, hidden_size, 1 * stride);
        scale_mlp = ggml_view_1d(ctx, adaln_out, hidden_size, 2 * stride);
        gate_mlp  = ggml_view_1d(ctx, adaln_out, hidden_size, 3 * stride);
    }

    // === Self-Attention ===
    struct ggml_tensor * residual = x;

    // Pre-attention RMSNorm
    if (block->norm1) {
        struct ggml_tensor * nw = block->norm1;
        if (nw->type != GGML_TYPE_F32) nw = ggml_cast(ctx, nw, GGML_TYPE_F32);
        x = ggml_rms_norm(ctx, x, norm_eps);

        x = ggml_mul(ctx, x, nw);
    }

    // Apply AdaLN scale: x = x * (1 + scale_msa)
    if (scale_msa) {
        struct ggml_tensor * sc = ggml_reshape_2d(ctx, scale_msa, hidden_size, 1);

        x = ggml_add(ctx, x, ggml_mul(ctx, x, sc));
    }

    // Q, K, V projections (no bias in Lumina 2.0)
    struct ggml_tensor * q, * k, * v;
    if (block->fused_qkv) {
        // Fused QKV: matmul then split output [3*hidden, seq] → q,k,v each [hidden, seq]
        struct ggml_tensor * qkv = ggml_mul_mat(ctx, block->fused_qkv, x);
        int64_t qkv_hidden = num_heads * head_dim;   // Q dim (full attention or GQA Q)
        int64_t kv_hidden = num_kv_heads * head_dim;  // K/V dim (may be smaller for GQA)
        int64_t es = ggml_element_size(qkv);
        q = ggml_cont(ctx, ggml_view_2d(ctx, qkv, qkv_hidden, seq_len * batch, qkv->nb[1], 0));
        k = ggml_cont(ctx, ggml_view_2d(ctx, qkv, kv_hidden, seq_len * batch, qkv->nb[1], qkv_hidden * es));
        v = ggml_cont(ctx, ggml_view_2d(ctx, qkv, kv_hidden, seq_len * batch, qkv->nb[1], (qkv_hidden + kv_hidden) * es));
    } else {
        q = ggml_mul_mat(ctx, block->to_q, x);
        k = ggml_mul_mat(ctx, block->to_k, x);
        v = ggml_mul_mat(ctx, block->to_v, x);
    }

    // QK normalization (per-head RMSNorm, before RoPE)
    if (block->norm_q && block->norm_k) {
        q = dit_qk_norm(ctx, q, block->norm_q, num_heads, head_dim, norm_eps);
        k = dit_qk_norm(ctx, k, block->norm_k, num_kv_heads, head_dim, norm_eps);
    }

    // Apply 3D RoPE to Q and K (applied in [hidden, seq] space, before reshape)
    if (rope_cos && rope_sin) {
        q = dit_apply_rope_native(ctx, q, rope_cos, rope_sin, num_heads, head_dim);
        k = dit_apply_rope_native(ctx, k, rope_cos, rope_sin, num_kv_heads, head_dim);
    }

    // Reshape Q for multi-head: [head_dim, num_heads, seq_len, batch]
    q = ggml_reshape_4d(ctx, q, head_dim, num_heads, seq_len, batch);
    q = ggml_permute(ctx, q, 0, 2, 1, 3);  // [head_dim, seq_len, num_heads, batch]

    // Reshape K, V for GQA: [head_dim, num_kv_heads, seq_len, batch]
    k = ggml_reshape_4d(ctx, k, head_dim, num_kv_heads, seq_len, batch);
    k = ggml_permute(ctx, k, 0, 2, 1, 3);  // [head_dim, seq_len, num_kv_heads, batch]
    v = ggml_reshape_4d(ctx, v, head_dim, num_kv_heads, seq_len, batch);
    v = ggml_permute(ctx, v, 0, 2, 1, 3);  // [head_dim, seq_len, num_kv_heads, batch]

    // GQA: do NOT materialize the KV heads with ggml_repeat -- ggml_repeat TILES
    // (query head h would read kv head h % num_kv_heads), whereas the reference
    // `key.unsqueeze(3).repeat(1,1,1,n_rep,1).flatten(2,3)`
    // (Lumina2AttnProcessor2_0.__call__) is a repeat_interleave: h -> h / group.
    // ggml_mul_mat (and ggml_flash_attn_ext) already broadcast src0 over src1's
    // head axis with exactly the interleave mapping i02 = i12 / (ne12/ne02), so
    // the num_kv_heads K/V are passed through unexpanded.
    // Same defect, same fix, as Krea-2 -- see 290c47808.

    // Scaled dot-product attention
    if (use_flash_attn) {
        x = ggml_flash_attn_ext(ctx, q, k, v, nullptr, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(x, GGML_PREC_F32);
        x = ggml_reshape_2d(ctx, x, num_heads * head_dim, seq_len * batch);
    } else {
        q = ggml_cont(ctx, q);
        k = ggml_cont(ctx, k);
        q = ggml_scale(ctx, q, scale);
        struct ggml_tensor * attn = ggml_mul_mat(ctx, k, q);
        attn = ggml_soft_max(ctx, attn);
        x = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), attn);
        x = ggml_permute(ctx, x, 0, 2, 1, 3);
        x = ggml_cont(ctx, x);
        x = ggml_reshape_2d(ctx, x, num_heads * head_dim, seq_len * batch);
    }

    // Output projection (no bias)
    x = ggml_mul_mat(ctx, block->to_out, x);

    // Post-attention sandwich norm (norm2 / attention_norm2)
    if (block->norm2) {
        struct ggml_tensor * nw = block->norm2;
        if (nw->type != GGML_TYPE_F32) nw = ggml_cast(ctx, nw, GGML_TYPE_F32);
        x = ggml_rms_norm(ctx, x, norm_eps);
        x = ggml_mul(ctx, x, nw);
    }

    // Tanh-gated residual: residual + tanh(gate_msa) * x
    if (gate_msa) {
        struct ggml_tensor * g = ggml_tanh(ctx, ggml_reshape_2d(ctx, gate_msa, hidden_size, 1));
        x = ggml_add(ctx, residual, ggml_mul(ctx, x, g));
    } else {
        x = ggml_add(ctx, residual, x);
    }

    // === SwiGLU FFN ===
    residual = x;

    // Pre-FFN RMSNorm
    if (block->ffn_norm1) {
        struct ggml_tensor * nw = block->ffn_norm1;
        if (nw->type != GGML_TYPE_F32) nw = ggml_cast(ctx, nw, GGML_TYPE_F32);
        x = ggml_rms_norm(ctx, x, norm_eps);
        x = ggml_mul(ctx, x, nw);
    }

    // Apply AdaLN scale for FFN: x = x * (1 + scale_mlp)
    if (scale_mlp) {
        struct ggml_tensor * sc = ggml_reshape_2d(ctx, scale_mlp, hidden_size, 1);
        x = ggml_add(ctx, x, ggml_mul(ctx, x, sc));
    }

    // SwiGLU: gate = SiLU(w1(x)) * w3(x), out = w2(gate)
    {
        struct ggml_tensor * gate = ggml_silu(ctx, ggml_mul_mat(ctx, block->ffn_w1, x));
        struct ggml_tensor * up = ggml_mul_mat(ctx, block->ffn_w3, x);
        x = ggml_mul_mat(ctx, block->ffn_w2, ggml_mul(ctx, gate, up));
    }

    // Post-FFN sandwich norm
    if (block->ffn_norm2) {
        struct ggml_tensor * nw = block->ffn_norm2;
        if (nw->type != GGML_TYPE_F32) nw = ggml_cast(ctx, nw, GGML_TYPE_F32);
        x = ggml_rms_norm(ctx, x, norm_eps);
        x = ggml_mul(ctx, x, nw);
    }

    // Tanh-gated residual: residual + tanh(gate_mlp) * x
    if (gate_mlp) {
        struct ggml_tensor * g = ggml_tanh(ctx, ggml_reshape_2d(ctx, gate_mlp, hidden_size, 1));
        x = ggml_add(ctx, residual, ggml_mul(ctx, x, g));
    } else {
        x = ggml_add(ctx, residual, x);
    }

    return x;
}

// Build Mochi asymmetric joint block
// Asymmetric: visual dim=3072, text dim=1536, shared attention space=3072
//   1. MochiRMSNormZero: RMSNorm + scale-only modulation (no shift)
//   2. Fused QKV projections (non-square for text: 1536→9216)
//   3. Per-head QK RMSNorm (separate norms for visual/text)
//   4. 3D RoPE on visual Q/K only (not text)
//   5. Concatenate K/V for joint attention
//   6. Split attention output → separate output projections
//   7. Tanh-gated residuals + separate SwiGLU MLPs
static void dit_build_mochi_block(
    struct ggml_context * ctx,
    struct ggml_tensor ** img,            // [3072, img_seq, batch] in/out
    struct ggml_tensor ** txt,            // [1536, txt_seq, batch] in/out
    struct ggml_tensor * c,               // [3072] conditioning (timestep + pooled T5)
    const dit_mochi_block * block,
    struct ggml_tensor * rope_cos,        // [half_dim, img_seq] (nullptr = no RoPE)
    struct ggml_tensor * rope_sin,
    int num_heads,
    int head_dim,
    float norm_eps,
    bool use_flash_attn
) {
    struct ggml_tensor * x = *img;
    struct ggml_tensor * y = *txt;
    int64_t hidden_x = x->ne[0];   // 3072
    int64_t hidden_y = y->ne[0];   // 1536
    int64_t seq_x = x->ne[1];      // image sequence
    int64_t seq_y = y->ne[1];      // text sequence
    int64_t batch = (ggml_n_dims(x) >= 3) ? x->ne[2] : 1;
    float scale = 1.0f / sqrtf((float)head_dim);

    // --- Modulation: SiLU(c) → Linear → chunks ---
    struct ggml_tensor * mod = dit_silu(ctx, c);

    // Visual modulation: 4 chunks of 3072 (scale_msa, gate_msa, scale_mlp, gate_mlp)
    struct ggml_tensor * mod_x = dit_linear(ctx, mod, block->mod_x, block->mod_x_bias);
    struct ggml_tensor * scale_msa_x = ggml_view_1d(ctx, mod_x, hidden_x, 0);
    struct ggml_tensor * gate_msa_x  = ggml_view_1d(ctx, mod_x, hidden_x, 1 * hidden_x * sizeof(float));
    struct ggml_tensor * scale_mlp_x = ggml_view_1d(ctx, mod_x, hidden_x, 2 * hidden_x * sizeof(float));
    struct ggml_tensor * gate_mlp_x  = ggml_view_1d(ctx, mod_x, hidden_x, 3 * hidden_x * sizeof(float));

    // Text modulation
    struct ggml_tensor * mod_y = dit_linear(ctx, mod, block->mod_y, block->mod_y_bias);
    struct ggml_tensor * scale_msa_y = nullptr;
    struct ggml_tensor * gate_msa_y = nullptr;
    struct ggml_tensor * scale_mlp_y = nullptr;
    struct ggml_tensor * gate_mlp_y = nullptr;

    if (block->update_y) {
        // Blocks 0-46: 4 chunks of 1536
        scale_msa_y = ggml_view_1d(ctx, mod_y, hidden_y, 0);
        gate_msa_y  = ggml_view_1d(ctx, mod_y, hidden_y, 1 * hidden_y * sizeof(float));
        scale_mlp_y = ggml_view_1d(ctx, mod_y, hidden_y, 2 * hidden_y * sizeof(float));
        gate_mlp_y  = ggml_view_1d(ctx, mod_y, hidden_y, 3 * hidden_y * sizeof(float));
    } else {
        // Block 47: only scale_msa (1536)
        scale_msa_y = mod_y;  // entire output is just scale_msa_y [1536]
    }

    // === Joint Attention ===
    struct ggml_tensor * residual_x = x;
    struct ggml_tensor * residual_y = y;

    // Modulated RMSNorm: RMSNorm(x) * (1 + scale)
    {
        struct ggml_tensor * nw_x = block->norm_x;
        if (nw_x && nw_x->type != GGML_TYPE_F32) { nw_x = ggml_cast(ctx, nw_x, GGML_TYPE_F32); }
        x = ggml_rms_norm(ctx, x, norm_eps);
        if (nw_x) { x = ggml_mul(ctx, x, nw_x); }
        struct ggml_tensor * sc = ggml_reshape_2d(ctx, scale_msa_x, hidden_x, 1);
        x = ggml_add(ctx, x, ggml_mul(ctx, x, sc));
    }
    {
        struct ggml_tensor * nw_y = block->norm_y;
        if (nw_y && nw_y->type != GGML_TYPE_F32) { nw_y = ggml_cast(ctx, nw_y, GGML_TYPE_F32); }
        y = ggml_rms_norm(ctx, y, norm_eps);
        if (nw_y) { y = ggml_mul(ctx, y, nw_y); }
        struct ggml_tensor * sc = ggml_reshape_2d(ctx, scale_msa_y, hidden_y, 1);
        y = ggml_add(ctx, y, ggml_mul(ctx, y, sc));
    }

    // QKV projections: fused or separate
    int64_t attn_dim = (int64_t)num_heads * head_dim;  // 3072
    struct ggml_tensor * q_x, * k_x, * v_x;
    struct ggml_tensor * q_y, * k_y, * v_y;

    if (block->qkv_x) {
        // Fused QKV path (note: text QKV is non-square: 1536→9216)
        struct ggml_tensor * qkv_x = ggml_mul_mat(ctx, block->qkv_x, x);  // [9216, seq_x]
        struct ggml_tensor * qkv_y = ggml_mul_mat(ctx, block->qkv_y, y);  // [9216, seq_y]

        // Split into Q, K, V (each 3072 = 24 heads * 128 head_dim)
        q_x = ggml_view_2d(ctx, qkv_x, attn_dim, seq_x, qkv_x->nb[1], 0);
        k_x = ggml_view_2d(ctx, qkv_x, attn_dim, seq_x, qkv_x->nb[1], attn_dim * sizeof(float));
        v_x = ggml_view_2d(ctx, qkv_x, attn_dim, seq_x, qkv_x->nb[1], 2 * attn_dim * sizeof(float));
        q_x = ggml_cont(ctx, q_x);
        k_x = ggml_cont(ctx, k_x);
        v_x = ggml_cont(ctx, v_x);

        q_y = ggml_view_2d(ctx, qkv_y, attn_dim, seq_y, qkv_y->nb[1], 0);
        k_y = ggml_view_2d(ctx, qkv_y, attn_dim, seq_y, qkv_y->nb[1], attn_dim * sizeof(float));
        v_y = ggml_view_2d(ctx, qkv_y, attn_dim, seq_y, qkv_y->nb[1], 2 * attn_dim * sizeof(float));
        q_y = ggml_cont(ctx, q_y);
        k_y = ggml_cont(ctx, k_y);
        v_y = ggml_cont(ctx, v_y);
    } else {
        // Separate Q/K/V path
        q_x = ggml_mul_mat(ctx, block->q_x, x);
        k_x = ggml_mul_mat(ctx, block->k_x, x);
        v_x = ggml_mul_mat(ctx, block->v_x, x);
        q_y = ggml_mul_mat(ctx, block->q_y, y);
        k_y = ggml_mul_mat(ctx, block->k_y, y);
        v_y = ggml_mul_mat(ctx, block->v_y, y);
    }

    // Per-head QK RMSNorm (separate norms for visual and text)
    q_x = dit_qk_norm(ctx, q_x, block->q_norm_x, num_heads, head_dim, norm_eps);
    k_x = dit_qk_norm(ctx, k_x, block->k_norm_x, num_heads, head_dim, norm_eps);
    q_y = dit_qk_norm(ctx, q_y, block->q_norm_y, num_heads, head_dim, norm_eps);
    k_y = dit_qk_norm(ctx, k_y, block->k_norm_y, num_heads, head_dim, norm_eps);

    // Apply per-head learned 3D RoPE to visual Q/K only (NOT text)
    if (rope_cos && rope_sin) {
        q_x = dit_apply_rope_per_head_native(ctx, q_x, rope_cos, rope_sin, num_heads, head_dim);
        k_x = dit_apply_rope_per_head_native(ctx, k_x, rope_cos, rope_sin, num_heads, head_dim);
    }

    // Concatenate K and V along sequence dimension for joint attention
    // k_concat: [3072, seq_x + seq_y], v_concat: [3072, seq_x + seq_y]
    int64_t total_seq = seq_x + seq_y;
    struct ggml_tensor * k_concat, * v_concat;
    {
        struct ggml_tensor * kx4 = ggml_reshape_4d(ctx, k_x, attn_dim, seq_x, 1, 1);
        struct ggml_tensor * ky4 = ggml_reshape_4d(ctx, k_y, attn_dim, seq_y, 1, 1);
        k_concat = ggml_concat(ctx, kx4, ky4, 1);
        k_concat = ggml_reshape_2d(ctx, k_concat, attn_dim, total_seq);

        struct ggml_tensor * vx4 = ggml_reshape_4d(ctx, v_x, attn_dim, seq_x, 1, 1);
        struct ggml_tensor * vy4 = ggml_reshape_4d(ctx, v_y, attn_dim, seq_y, 1, 1);
        v_concat = ggml_concat(ctx, vx4, vy4, 1);
        v_concat = ggml_reshape_2d(ctx, v_concat, attn_dim, total_seq);
    }

    // Reshape for multi-head attention
    q_x = ggml_reshape_4d(ctx, q_x, head_dim, num_heads, seq_x, batch);
    q_y = ggml_reshape_4d(ctx, q_y, head_dim, num_heads, seq_y, batch);
    k_concat = ggml_reshape_4d(ctx, k_concat, head_dim, num_heads, total_seq, batch);
    v_concat = ggml_reshape_4d(ctx, v_concat, head_dim, num_heads, total_seq, batch);

    // Permute for attention: [head_dim, num_heads, seq, batch] → [head_dim, seq, num_heads, batch]
    q_x = ggml_permute(ctx, q_x, 0, 2, 1, 3);
    q_y = ggml_permute(ctx, q_y, 0, 2, 1, 3);
    k_concat = ggml_permute(ctx, k_concat, 0, 2, 1, 3);
    v_concat = ggml_permute(ctx, v_concat, 0, 2, 1, 3);

    // Joint attention: each stream's Q attends to concatenated K/V
    struct ggml_tensor * attn_x, * attn_y;
    if (use_flash_attn) {
        attn_x = ggml_flash_attn_ext(ctx, q_x, k_concat, v_concat, nullptr, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(attn_x, GGML_PREC_F32);
        attn_x = ggml_reshape_2d(ctx, attn_x, attn_dim, seq_x * batch);

        attn_y = ggml_flash_attn_ext(ctx, q_y, k_concat, v_concat, nullptr, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(attn_y, GGML_PREC_F32);
        attn_y = ggml_reshape_2d(ctx, attn_y, attn_dim, seq_y * batch);
    } else {
        // Manual attention for visual
        struct ggml_tensor * q_sc = ggml_scale(ctx, ggml_cont(ctx, q_x), scale);
        struct ggml_tensor * k_c = ggml_cont(ctx, k_concat);
        struct ggml_tensor * attn_weights = ggml_mul_mat(ctx, k_c, q_sc);
        attn_weights = ggml_soft_max(ctx, attn_weights);
        attn_x = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v_concat)), attn_weights);
        attn_x = ggml_permute(ctx, attn_x, 0, 2, 1, 3);
        attn_x = ggml_cont(ctx, attn_x);
        attn_x = ggml_reshape_2d(ctx, attn_x, attn_dim, seq_x * batch);

        // Manual attention for text
        struct ggml_tensor * q_sc_y = ggml_scale(ctx, ggml_cont(ctx, q_y), scale);
        struct ggml_tensor * attn_weights_y = ggml_mul_mat(ctx, k_c, q_sc_y);
        attn_weights_y = ggml_soft_max(ctx, attn_weights_y);
        attn_y = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v_concat)), attn_weights_y);
        attn_y = ggml_permute(ctx, attn_y, 0, 2, 1, 3);
        attn_y = ggml_cont(ctx, attn_y);
        attn_y = ggml_reshape_2d(ctx, attn_y, attn_dim, seq_y * batch);
    }

    // Output projections (asymmetric: proj_y is 3072→1536)
    attn_x = dit_linear(ctx, attn_x, block->proj_x, block->proj_x_bias);
    // Tanh-gated residual for visual
    {
        struct ggml_tensor * g = ggml_tanh(ctx, ggml_reshape_2d(ctx, gate_msa_x, hidden_x, 1));
        x = ggml_add(ctx, residual_x, ggml_mul(ctx, g, attn_x));
    }

    if (block->update_y && block->proj_y) {
        attn_y = dit_linear(ctx, attn_y, block->proj_y, block->proj_y_bias);
        struct ggml_tensor * g = ggml_tanh(ctx, ggml_reshape_2d(ctx, gate_msa_y, hidden_y, 1));
        y = ggml_add(ctx, residual_y, ggml_mul(ctx, g, attn_y));
    } else {
        y = residual_y;
    }

    // === Separate SwiGLU MLPs ===

    // Visual MLP: SwiGLU with combined w1 [gate, proj]
    {
        struct ggml_tensor * residual_mlp = x;

        // Modulated RMSNorm for visual MLP input
        struct ggml_tensor * nw = block->norm_x;
        if (nw && nw->type != GGML_TYPE_F32) { nw = ggml_cast(ctx, nw, GGML_TYPE_F32); }
        x = ggml_rms_norm(ctx, x, norm_eps);
        if (nw) { x = ggml_mul(ctx, x, nw); }
        struct ggml_tensor * sc = ggml_reshape_2d(ctx, scale_mlp_x, hidden_x, 1);
        x = ggml_add(ctx, x, ggml_mul(ctx, x, sc));

        // SwiGLU: w1(x) → split → SiLU(gate) * proj → w2(result)
        struct ggml_tensor * gp = ggml_mul_mat(ctx, block->mlp_x_w1, x);
        int64_t mlp_hidden = gp->ne[0] / 2;
        struct ggml_tensor * gate_proj = ggml_view_2d(ctx, gp, mlp_hidden, gp->ne[1], gp->nb[1], 0);
        struct ggml_tensor * up_proj = ggml_view_2d(ctx, gp, mlp_hidden, gp->ne[1], gp->nb[1],
            mlp_hidden * sizeof(float));
        gate_proj = ggml_cont(ctx, gate_proj);
        up_proj = ggml_cont(ctx, up_proj);
        struct ggml_tensor * mlp_out = ggml_mul_mat(ctx, block->mlp_x_w2,
            ggml_mul(ctx, ggml_silu(ctx, gate_proj), up_proj));

        // Tanh-gated residual
        struct ggml_tensor * g = ggml_tanh(ctx, ggml_reshape_2d(ctx, gate_mlp_x, hidden_x, 1));
        x = ggml_add(ctx, residual_mlp, ggml_mul(ctx, g, mlp_out));
    }

    // Text MLP (blocks 0-46 only)
    if (block->update_y && block->mlp_y_w1) {
        struct ggml_tensor * residual_mlp = y;

        // Modulated RMSNorm for text MLP input
        struct ggml_tensor * nw = block->norm_y;
        if (nw && nw->type != GGML_TYPE_F32) { nw = ggml_cast(ctx, nw, GGML_TYPE_F32); }
        y = ggml_rms_norm(ctx, y, norm_eps);
        if (nw) { y = ggml_mul(ctx, y, nw); }
        struct ggml_tensor * sc = ggml_reshape_2d(ctx, scale_mlp_y, hidden_y, 1);
        y = ggml_add(ctx, y, ggml_mul(ctx, y, sc));

        // SwiGLU
        struct ggml_tensor * gp = ggml_mul_mat(ctx, block->mlp_y_w1, y);
        int64_t mlp_hidden = gp->ne[0] / 2;
        struct ggml_tensor * gate_proj = ggml_view_2d(ctx, gp, mlp_hidden, gp->ne[1], gp->nb[1], 0);
        struct ggml_tensor * up_proj = ggml_view_2d(ctx, gp, mlp_hidden, gp->ne[1], gp->nb[1],
            mlp_hidden * sizeof(float));
        gate_proj = ggml_cont(ctx, gate_proj);
        up_proj = ggml_cont(ctx, up_proj);
        struct ggml_tensor * mlp_out = ggml_mul_mat(ctx, block->mlp_y_w2,
            ggml_mul(ctx, ggml_silu(ctx, gate_proj), up_proj));

        // Tanh-gated residual
        struct ggml_tensor * g = ggml_tanh(ctx, ggml_reshape_2d(ctx, gate_mlp_y, hidden_y, 1));
        y = ggml_add(ctx, residual_mlp, ggml_mul(ctx, g, mlp_out));
    }

    *img = x;
    *txt = y;
}

// Build Mochi attention pooler (T5 features → pooled conditioning)
// Cross-attention with 8 heads: learnable query attends to T5 key/value
static struct ggml_tensor * dit_build_mochi_attn_pool(
    struct ggml_context * ctx,
    struct ggml_tensor * t5_feat,       // [4096, seq_len]
    const dit_mochi_attn_pool * pool,
    int num_pool_heads,                 // 8
    int pool_head_dim                   // 512 (4096/8)
) {
    float scale = 1.0f / sqrtf((float)pool_head_dim);

    // Query from learnable projection, K/V from T5 features
    struct ggml_tensor * q = dit_linear(ctx, t5_feat, pool->to_q, pool->to_q_bias);
    struct ggml_tensor * kv = dit_linear(ctx, t5_feat, pool->to_kv, pool->to_kv_bias);

    // Split KV into K and V
    int64_t kv_dim = kv->ne[0] / 2;
    int64_t seq = kv->ne[1];
    struct ggml_tensor * k = ggml_view_2d(ctx, kv, kv_dim, seq, kv->nb[1], 0);
    struct ggml_tensor * v = ggml_view_2d(ctx, kv, kv_dim, seq, kv->nb[1], kv_dim * sizeof(float));
    k = ggml_cont(ctx, k);
    v = ggml_cont(ctx, v);

    // Reshape for multi-head attention
    q = ggml_reshape_4d(ctx, q, pool_head_dim, num_pool_heads, seq, 1);
    k = ggml_reshape_4d(ctx, k, pool_head_dim, num_pool_heads, seq, 1);
    v = ggml_reshape_4d(ctx, v, pool_head_dim, num_pool_heads, seq, 1);
    q = ggml_permute(ctx, q, 0, 2, 1, 3);
    k = ggml_permute(ctx, k, 0, 2, 1, 3);
    v = ggml_permute(ctx, v, 0, 2, 1, 3);

    // Scaled dot-product attention
    struct ggml_tensor * q_sc = ggml_scale(ctx, ggml_cont(ctx, q), scale);
    struct ggml_tensor * attn = ggml_mul_mat(ctx, ggml_cont(ctx, k), q_sc);
    attn = ggml_soft_max(ctx, attn);
    struct ggml_tensor * out = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), attn);
    out = ggml_permute(ctx, out, 0, 2, 1, 3);
    out = ggml_cont(ctx, out);
    out = ggml_reshape_2d(ctx, out, num_pool_heads * pool_head_dim, seq);

    // Mean pool across sequence dimension
    // [4096, seq] → [4096, 1] → [4096]
    out = ggml_pool_2d(ctx, ggml_reshape_3d(ctx, out, out->ne[0], out->ne[1], 1),
        GGML_OP_POOL_AVG, 1, out->ne[1], 1, out->ne[1], 0, 0);
    out = ggml_reshape_1d(ctx, out, out->ne[0]);

    // Output projection (4096→3072)
    out = dit_linear(ctx, out, pool->to_out, pool->to_out_bias);

    return out;
}

// Build FLUX double block (joint text-image attention)
// Double blocks process both image and text streams in parallel:
//   1. Compute shared AdaLN modulation from timestep embedding
//   2. Apply modulated self-attention to each stream
//   3. Apply modulated MLP to each stream
// In FLUX, double blocks use separate attention for img/txt but share the modulation
// Build HunyuanVideo token refiner
// Converts causal MLLM text features to bidirectional features:
//   1. Input projection (text_dim → hidden)
//   2. Timestep embedding for refiner
//   3. N blocks of: AdaLN → bidirectional self-attention → MLP → residual
//   4. Output norm → projection
static struct ggml_tensor * dit_build_token_refiner(
    struct ggml_context * ctx,
    struct ggml_tensor * text,
    struct ggml_tensor * t_emb,
    const dit_token_refiner * refiner,
    int num_heads,
    int head_dim,
    int hidden_size,
    float norm_eps,
    bool use_flash_attn
) {
    // Input projection (4096 → 3072)
    if (refiner->input_proj) {
        text = dit_linear(ctx, text, refiner->input_proj, refiner->input_proj_bias);
    }

    // Compute refiner timestep embedding
    struct ggml_tensor * ref_t_emb = t_emb;
    if (refiner->t_embed.mlp1) {
        ref_t_emb = dit_silu(ctx, ref_t_emb);
        ref_t_emb = dit_linear(ctx, ref_t_emb, refiner->t_embed.mlp1, refiner->t_embed.mlp1_bias);
        ref_t_emb = dit_silu(ctx, ref_t_emb);
        ref_t_emb = dit_linear(ctx, ref_t_emb, refiner->t_embed.mlp2, refiner->t_embed.mlp2_bias);
    }

    // Process through refiner blocks
    for (const auto & block : refiner->blocks) {
        // Compute AdaLN modulation from timestep
        dit_adaln_params mod = {};
        if (block.adaln.silu_linear) {
            struct ggml_tensor * adaln_out = dit_silu(ctx, ref_t_emb);
            adaln_out = dit_linear(ctx, adaln_out, block.adaln.silu_linear, block.adaln.silu_linear_bias);
            if (adaln_out && adaln_out->ne[0] >= 6 * hidden_size) {
                mod = dit_split_adaln_modulation(ctx, adaln_out, hidden_size);
            }
        }

        // Self-attention with AdaLN (bidirectional, no RoPE)
        struct ggml_tensor * residual = text;
        text = dit_apply_adaln(ctx, text, mod.shift1, mod.scale1, block.norm1, norm_eps);
        text = dit_build_attention(ctx, text, &block.self_attn, nullptr,
            num_heads, head_dim, 1.0f / sqrtf((float)head_dim), true, norm_eps, use_flash_attn);
        text = dit_apply_gate(ctx, residual, text, mod.gate1);

        // MLP with AdaLN
        residual = text;
        text = dit_apply_adaln(ctx, text, mod.shift2, mod.scale2, block.norm2, norm_eps);
        text = dit_build_mlp(ctx, text, &block.mlp);
        text = dit_apply_gate(ctx, residual, text, mod.gate2);
    }

    // Final norm + projection
    if (refiner->output_norm) {
        text = ggml_norm(ctx, text, norm_eps);
        struct ggml_tensor * nw = refiner->output_norm;
        if (nw->type != GGML_TYPE_F32) {
            nw = ggml_cast(ctx, nw, GGML_TYPE_F32);
        }
        text = ggml_mul(ctx, text, nw);
    }
    if (refiner->output_proj) {
        text = dit_linear(ctx, text, refiner->output_proj, refiner->output_proj_bias);
    }

    return text;
}

static void dit_build_double_block(
    struct ggml_context * ctx,
    struct ggml_tensor ** img,
    struct ggml_tensor ** txt,
    struct ggml_tensor * t_emb,
    const dit_double_block * block,
    struct ggml_tensor * rope_freqs,
    int num_heads,
    int head_dim,
    int hidden_size,
    float norm_eps,
    bool qk_norm,
    bool use_flash_attn = false
) {
    float scale = 1.0f / sqrtf((float)head_dim);

    // Compute AdaLN modulation from timestep embedding
    // FLUX double blocks produce modulation for both img and txt streams
    // Total: 12 values (6 for img + 6 for txt)
    struct ggml_tensor * adaln_out = dit_silu(ctx, t_emb);
    if (block->adaln.silu_linear) {
        adaln_out = dit_linear(ctx, adaln_out, block->adaln.silu_linear, block->adaln.silu_linear_bias);
    }

    // Split modulation for image stream (first 6 components)
    dit_adaln_params img_mod = {};
    if (adaln_out && adaln_out->ne[0] >= 6 * hidden_size) {
        img_mod = dit_split_adaln_modulation(ctx, adaln_out, hidden_size);
    }

    // For text stream, in full implementation we'd have separate modulation
    // For now, reuse the same modulation (simplified)
    dit_adaln_params txt_mod = img_mod;

    // Image stream - self-attention
    struct ggml_tensor * img_residual = *img;
    struct ggml_tensor * img_x = dit_apply_adaln(ctx, *img, img_mod.shift1, img_mod.scale1,
                                                  block->img_norm1, norm_eps);
    img_x = dit_build_attention(ctx, img_x, &block->img_attn, rope_freqs, num_heads, head_dim, scale, qk_norm, norm_eps, use_flash_attn);
    *img = dit_apply_gate(ctx, img_residual, img_x, img_mod.gate1);

    // Image stream - MLP (SwiGLU for FLUX: x * silu(gate))
    img_residual = *img;
    img_x = dit_apply_adaln(ctx, *img, img_mod.shift2, img_mod.scale2, block->img_norm2, norm_eps);
    img_x = dit_build_mlp(ctx, img_x, &block->img_mlp, 1.0f, 1.0f, /*use_swiglu=*/true);
    *img = dit_apply_gate(ctx, img_residual, img_x, img_mod.gate2);

    // Text stream - self-attention (no RoPE for text in FLUX)
    struct ggml_tensor * txt_residual = *txt;
    struct ggml_tensor * txt_x = dit_apply_adaln(ctx, *txt, txt_mod.shift1, txt_mod.scale1,
                                                  block->txt_norm1, norm_eps);
    txt_x = dit_build_attention(ctx, txt_x, &block->txt_attn, nullptr, num_heads, head_dim, scale, qk_norm, norm_eps, use_flash_attn);
    *txt = dit_apply_gate(ctx, txt_residual, txt_x, txt_mod.gate1);

    // Text stream - MLP (SwiGLU for FLUX: x * silu(gate))
    txt_residual = *txt;
    txt_x = dit_apply_adaln(ctx, *txt, txt_mod.shift2, txt_mod.scale2, block->txt_norm2, norm_eps);
    txt_x = dit_build_mlp(ctx, txt_x, &block->txt_mlp, 1.0f, 1.0f, /*use_swiglu=*/true);
    *txt = dit_apply_gate(ctx, txt_residual, txt_x, txt_mod.gate2);
}

// Build joint-attention double block (HunyuanVideo)
// Like FLUX double block but with:
//   1. Joint attention: img+txt K/V concatenated, both streams attend to full sequence
//   2. Separate AdaLN modulation for img and txt streams
//   3. 3D RoPE applied to img Q/K only (not txt)
//   4. Supports both fused QKV (to_k == nullptr) and separate Q/K/V
static void dit_build_double_block_joint(
    struct ggml_context * ctx,
    struct ggml_tensor ** img,
    struct ggml_tensor ** txt,
    struct ggml_tensor * t_emb,
    const dit_double_block * block,
    const dit_rope_tensors * rope,
    int num_heads,
    int head_dim,
    int hidden_size,
    float norm_eps,
    bool qk_norm,
    bool use_flash_attn = false,
    bool use_swiglu = false
) {
    float scale = 1.0f / sqrtf((float)head_dim);
    int64_t hidden = (*img)->ne[0];
    int64_t img_seq = (*img)->ne[1];
    int64_t txt_seq = (*txt)->ne[1];
    int64_t batch = (*img)->ne[2];

    // Debug: mark tensors for block 0 on first invocation only
    bool dbg_is_b0 = false;
    {
        static int dbg_call_count = 0;
        if (dbg_call_count == 0) { dbg_is_b0 = true; }
        dbg_call_count++;
    }

    // Compute separate AdaLN modulation for img and txt streams
    struct ggml_tensor * t_silu = dit_silu(ctx, t_emb);

    dit_adaln_params img_mod = {};
    if (block->adaln.silu_linear) {
        struct ggml_tensor * img_adaln_out = dit_linear(ctx, t_silu,
            block->adaln.silu_linear, block->adaln.silu_linear_bias);
        if (dbg_is_b0 && img_adaln_out) {
            ggml_set_name(img_adaln_out, "dbg_b0j_img_adaln_raw");
            ggml_set_output(img_adaln_out);
        }
        if (img_adaln_out && img_adaln_out->ne[0] >= 6 * hidden_size) {
            img_mod = dit_split_adaln_modulation(ctx, img_adaln_out, hidden_size);
        }
    }

    dit_adaln_params txt_mod = {};
    if (block->txt_adaln.silu_linear) {
        struct ggml_tensor * txt_adaln_out = dit_linear(ctx, t_silu,
            block->txt_adaln.silu_linear, block->txt_adaln.silu_linear_bias);
        if (txt_adaln_out && txt_adaln_out->ne[0] >= 6 * hidden_size) {
            txt_mod = dit_split_adaln_modulation(ctx, txt_adaln_out, hidden_size);
        }
    } else {
        txt_mod = img_mod;  // Fallback: share img modulation (FLUX compat)
    }

    // Apply AdaLN to img and txt inputs
    struct ggml_tensor * img_residual = *img;
    struct ggml_tensor * img_x = dit_apply_adaln(ctx, *img, img_mod.shift1, img_mod.scale1,
                                                  block->img_norm1, norm_eps);
    if (dbg_is_b0) {
        ggml_set_name(img_x, "dbg_b0j_img_after_adaln1");
        ggml_set_output(img_x);
    }
    struct ggml_tensor * txt_residual = *txt;
    struct ggml_tensor * txt_x = dit_apply_adaln(ctx, *txt, txt_mod.shift1, txt_mod.scale1,
                                                  block->txt_norm1, norm_eps);

    // Project Q/K/V for both streams
    // Handle fused QKV (to_k == nullptr means to_q contains fused [3*hidden, hidden] weight)
    struct ggml_tensor * img_q, * img_k, * img_v;
    if (block->img_attn.to_k) {
        // Separate Q/K/V projections
        img_q = dit_linear(ctx, img_x, block->img_attn.to_q, block->img_attn.to_q_bias);
        img_k = dit_linear(ctx, img_x, block->img_attn.to_k, block->img_attn.to_k_bias);
        img_v = dit_linear(ctx, img_x, block->img_attn.to_v, block->img_attn.to_v_bias);
    } else {
        // Fused QKV: project once, split into Q/K/V
        struct ggml_tensor * qkv = dit_linear(ctx, img_x, block->img_attn.to_q, block->img_attn.to_q_bias);
        img_q = ggml_view_2d(ctx, qkv, hidden, img_seq * batch, qkv->nb[1], 0);
        img_k = ggml_view_2d(ctx, qkv, hidden, img_seq * batch, qkv->nb[1], hidden * sizeof(float));
        img_v = ggml_view_2d(ctx, qkv, hidden, img_seq * batch, qkv->nb[1], 2 * hidden * sizeof(float));
        img_q = ggml_cont(ctx, img_q);
        img_k = ggml_cont(ctx, img_k);
        img_v = ggml_cont(ctx, img_v);
        if (batch > 1) {
            img_q = ggml_reshape_3d(ctx, img_q, hidden, img_seq, batch);
            img_k = ggml_reshape_3d(ctx, img_k, hidden, img_seq, batch);
            img_v = ggml_reshape_3d(ctx, img_v, hidden, img_seq, batch);
        }
    }

    struct ggml_tensor * txt_q, * txt_k, * txt_v;
    if (block->txt_attn.to_k) {
        txt_q = dit_linear(ctx, txt_x, block->txt_attn.to_q, block->txt_attn.to_q_bias);
        txt_k = dit_linear(ctx, txt_x, block->txt_attn.to_k, block->txt_attn.to_k_bias);
        txt_v = dit_linear(ctx, txt_x, block->txt_attn.to_v, block->txt_attn.to_v_bias);
    } else {
        struct ggml_tensor * qkv = dit_linear(ctx, txt_x, block->txt_attn.to_q, block->txt_attn.to_q_bias);
        txt_q = ggml_view_2d(ctx, qkv, hidden, txt_seq * batch, qkv->nb[1], 0);
        txt_k = ggml_view_2d(ctx, qkv, hidden, txt_seq * batch, qkv->nb[1], hidden * sizeof(float));
        txt_v = ggml_view_2d(ctx, qkv, hidden, txt_seq * batch, qkv->nb[1], 2 * hidden * sizeof(float));
        txt_q = ggml_cont(ctx, txt_q);
        txt_k = ggml_cont(ctx, txt_k);
        txt_v = ggml_cont(ctx, txt_v);
        if (batch > 1) {
            txt_q = ggml_reshape_3d(ctx, txt_q, hidden, txt_seq, batch);
            txt_k = ggml_reshape_3d(ctx, txt_k, hidden, txt_seq, batch);
            txt_v = ggml_reshape_3d(ctx, txt_v, hidden, txt_seq, batch);
        }
    }

    // QK normalization
    if (dbg_is_b0) {
        ggml_set_name(img_q, "dbg_b0j_img_q_prenorm"); ggml_set_output(img_q);
        ggml_set_name(img_k, "dbg_b0j_img_k_prenorm"); ggml_set_output(img_k);
    }
    if (qk_norm) {
        if (block->img_attn.q_norm && block->img_attn.k_norm) {
            img_q = dit_qk_norm(ctx, img_q, block->img_attn.q_norm, num_heads, head_dim, norm_eps);
            img_k = dit_qk_norm(ctx, img_k, block->img_attn.k_norm, num_heads, head_dim, norm_eps);
        }
        if (block->txt_attn.q_norm && block->txt_attn.k_norm) {
            txt_q = dit_qk_norm(ctx, txt_q, block->txt_attn.q_norm, num_heads, head_dim, norm_eps);
            txt_k = dit_qk_norm(ctx, txt_k, block->txt_attn.k_norm, num_heads, head_dim, norm_eps);
        }
    }
    if (dbg_is_b0) {
        // Insert ggml_cont inline so the debug tensors are part of the computation graph
        // (dead-end ggml_cont copies won't be traversed by ggml_build_forward_expand)
        img_q = ggml_cont(ctx, img_q);
        img_k = ggml_cont(ctx, img_k);
        ggml_set_name(img_q, "dbg_b0j_img_q"); ggml_set_output(img_q);
        ggml_set_name(img_k, "dbg_b0j_img_k"); ggml_set_output(img_k);
    }

    // Apply RoPE to image Q/K
    if (rope && rope->img_cos && rope->img_sin) {
        img_q = dit_apply_rope_native(ctx, img_q, rope->img_cos, rope->img_sin, num_heads, head_dim);
        img_k = dit_apply_rope_native(ctx, img_k, rope->img_cos, rope->img_sin, num_heads, head_dim);
    }
    // Apply RoPE to text Q/K (Klein: axis 3 = sequence position; HunyuanVideo: no text RoPE)
    if (rope && rope->txt_cos && rope->txt_sin) {
        txt_q = dit_apply_rope_native(ctx, txt_q, rope->txt_cos, rope->txt_sin, num_heads, head_dim);
        txt_k = dit_apply_rope_native(ctx, txt_k, rope->txt_cos, rope->txt_sin, num_heads, head_dim);
    }

    // Concatenate K/V along sequence dimension for joint attention
    // img_k: [hidden, img_seq, batch], txt_k: [hidden, txt_seq, batch]
    struct ggml_tensor * all_k = ggml_concat(ctx, txt_k, img_k, 1);
    struct ggml_tensor * all_v = ggml_concat(ctx, txt_v, img_v, 1);

    int64_t total_seq = img_seq + txt_seq;

    // Reshape for multi-head attention: [hidden, seq, batch] -> [head_dim, seq, num_heads, batch]
    auto reshape_qkv = [&](struct ggml_tensor * t, int64_t seq) {
        t = ggml_reshape_4d(ctx, t, head_dim, num_heads, seq, batch);
        t = ggml_permute(ctx, t, 0, 2, 1, 3);  // [head_dim, seq, num_heads, batch]
        return use_flash_attn ? t : ggml_cont(ctx, t);
    };

    img_q = reshape_qkv(img_q, img_seq);
    txt_q = reshape_qkv(txt_q, txt_seq);
    all_k = reshape_qkv(all_k, total_seq);
    all_v = reshape_qkv(all_v, total_seq);

    // Joint attention: each stream's Q attends to concatenated K/V
    struct ggml_tensor * img_attn_out;
    struct ggml_tensor * txt_attn_out;

    if (use_flash_attn) {
        img_attn_out = ggml_flash_attn_ext(ctx, img_q, all_k, all_v, nullptr, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(img_attn_out, GGML_PREC_F32);
        txt_attn_out = ggml_flash_attn_ext(ctx, txt_q, all_k, all_v, nullptr, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(txt_attn_out, GGML_PREC_F32);

        // Flash attn output: [head_dim, num_heads, seq, batch]
        img_attn_out = ggml_reshape_3d(ctx, img_attn_out, hidden, img_seq, batch);
        txt_attn_out = ggml_reshape_3d(ctx, txt_attn_out, hidden, txt_seq, batch);
    } else {
        // Manual attention
        img_q = ggml_scale(ctx, img_q, scale);
        txt_q = ggml_scale(ctx, txt_q, scale);

        struct ggml_tensor * all_v_t = ggml_cont(ctx, ggml_transpose(ctx, all_v));

        struct ggml_tensor * img_scores = ggml_mul_mat(ctx, all_k, img_q);
        img_scores = ggml_soft_max(ctx, img_scores);
        img_attn_out = ggml_mul_mat(ctx, all_v_t, img_scores);
        img_attn_out = ggml_permute(ctx, img_attn_out, 0, 2, 1, 3);
        img_attn_out = ggml_cont(ctx, img_attn_out);
        img_attn_out = ggml_reshape_3d(ctx, img_attn_out, hidden, img_seq, batch);

        struct ggml_tensor * txt_scores = ggml_mul_mat(ctx, all_k, txt_q);
        txt_scores = ggml_soft_max(ctx, txt_scores);
        txt_attn_out = ggml_mul_mat(ctx, all_v_t, txt_scores);
        txt_attn_out = ggml_permute(ctx, txt_attn_out, 0, 2, 1, 3);
        txt_attn_out = ggml_cont(ctx, txt_attn_out);
        txt_attn_out = ggml_reshape_3d(ctx, txt_attn_out, hidden, txt_seq, batch);
    }

    // Output projections
    img_attn_out = dit_linear(ctx, img_attn_out, block->img_attn.to_out, block->img_attn.to_out_bias);
    if (dbg_is_b0) {
        ggml_set_name(img_attn_out, "dbg_b0j_img_attn_out"); ggml_set_output(img_attn_out);
    }

    // Gated residual for attention (image stream)
    *img = dit_apply_gate(ctx, img_residual, img_attn_out, img_mod.gate1);

    // Text stream output projection + gated residual
    // SD3's last block has no text output projection or MLP — text is only used for K/V
    if (block->txt_attn.to_out) {
        txt_attn_out = dit_linear(ctx, txt_attn_out, block->txt_attn.to_out, block->txt_attn.to_out_bias);
        *txt = dit_apply_gate(ctx, txt_residual, txt_attn_out, txt_mod.gate1);
    }

    // Image stream - MLP (SwiGLU for FLUX/Klein, GEGLU for SD3/HunyuanVideo)
    img_residual = *img;
    img_x = dit_apply_adaln(ctx, *img, img_mod.shift2, img_mod.scale2, block->img_norm2, norm_eps);
    img_x = dit_build_mlp(ctx, img_x, &block->img_mlp, 1.0f, 1.0f, use_swiglu);
    *img = dit_apply_gate(ctx, img_residual, img_x, img_mod.gate2);

    // Text stream - MLP (skip if no text MLP, e.g., SD3 last block)
    if (block->txt_mlp.fc1) {
        txt_residual = *txt;
        txt_x = dit_apply_adaln(ctx, *txt, txt_mod.shift2, txt_mod.scale2, block->txt_norm2, norm_eps);
        txt_x = dit_build_mlp(ctx, txt_x, &block->txt_mlp, 1.0f, 1.0f, use_swiglu);
        *txt = dit_apply_gate(ctx, txt_residual, txt_x, txt_mod.gate2);
    }
    if (dbg_is_b0) {
        ggml_set_name(*img, "dbg_b0j_img_out"); ggml_set_output(*img);
    }
}

// ============================================================================
// Sana forward pass functions
// ============================================================================

// Build Sana linear attention with ReLU kernel (LiteLA)
// O(N) complexity via kernel trick: out = relu(Q) @ (relu(K)^T @ V) / normalization
// Uses padding trick for stable normalization: append 1-row to V, divide by sum weights
static struct ggml_tensor * dit_build_linear_attention(
    struct ggml_context * ctx,
    struct ggml_tensor * x,          // [hidden_size, seq_len, batch]
    struct ggml_tensor * q_w,        // [hidden, hidden]
    struct ggml_tensor * k_w,        // [hidden, hidden]
    struct ggml_tensor * v_w,        // [hidden, hidden]
    struct ggml_tensor * out_w,      // [hidden, hidden]
    struct ggml_tensor * out_b,      // [hidden]
    struct ggml_tensor * norm_q_w,   // [hidden] QK norm (nullable, Sana 1.5+)
    struct ggml_tensor * norm_k_w,   // [hidden] QK norm (nullable, Sana 1.5+)
    struct ggml_tensor * ones,       // [1, num_heads, seq, batch] pre-created ones tensor
    int num_heads,
    int head_dim,
    float norm_eps
) {
    int64_t hidden = x->ne[0];
    int64_t seq    = x->ne[1];
    int64_t batch  = x->ne[2];

    // Q, K, V projections
    struct ggml_tensor * q = ggml_mul_mat(ctx, q_w, x);
    struct ggml_tensor * k = ggml_mul_mat(ctx, k_w, x);
    struct ggml_tensor * v = ggml_mul_mat(ctx, v_w, x);

    // Optional QK norm (Sana 1.5+: full-hidden RMSNorm)
    if (norm_q_w && norm_k_w) {
        struct ggml_tensor * qn = norm_q_w;
        struct ggml_tensor * kn = norm_k_w;
        if (qn->type != GGML_TYPE_F32) { qn = ggml_cast(ctx, qn, GGML_TYPE_F32); }
        if (kn->type != GGML_TYPE_F32) { kn = ggml_cast(ctx, kn, GGML_TYPE_F32); }
        q = ggml_mul(ctx, ggml_rms_norm(ctx, q, norm_eps), qn);
        k = ggml_mul(ctx, ggml_rms_norm(ctx, k, norm_eps), kn);
    }

    // Reshape to multi-head: [head_dim, num_heads, seq, batch]
    q = ggml_reshape_4d(ctx, q, head_dim, num_heads, seq, batch);
    k = ggml_reshape_4d(ctx, k, head_dim, num_heads, seq, batch);
    v = ggml_reshape_4d(ctx, v, head_dim, num_heads, seq, batch);

    // ReLU kernel activation
    q = ggml_relu(ctx, q);
    k = ggml_relu(ctx, k);

    // Pad V with ones for normalization trick:
    // V_pad = concat(V, ones(1, num_heads, seq, batch), dim=0) → [head_dim+1, num_heads, seq, batch]
    struct ggml_tensor * v_pad = ggml_concat(ctx, v, ones, 0);  // [head_dim+1, num_heads, seq, batch]

    // Permute for matmul: want K^T @ V_pad
    // K: [head_dim, num_heads, seq, batch] → permute to [head_dim, seq, num_heads, batch] for mul_mat
    // Actually for the kernel trick: KV = sum_i(k_i * v_i^T) = K^T @ V (summing over seq)
    // In ggml, mul_mat(A, B) = A^T @ B along ne[1] (rows vs rows)
    // We need: for each (head, batch), K[head_dim, seq]^T @ V_pad[head_dim+1, seq]^T
    // = [seq, head_dim] @ [head_dim+1, seq]^T = doesn't directly work

    // Better approach: permute so seq is ne[0] for contraction
    // K_perm: [seq, head_dim, num_heads, batch] → mul_mat contracts over ne[0]=seq
    struct ggml_tensor * k_perm = ggml_permute(ctx, k, 2, 0, 1, 3);       // [seq, head_dim, num_heads, batch]
    struct ggml_tensor * v_perm = ggml_permute(ctx, v_pad, 2, 0, 1, 3);   // [seq, head_dim+1, num_heads, batch]
    k_perm = ggml_cont(ctx, k_perm);
    v_perm = ggml_cont(ctx, v_perm);

    // KV = k_perm^T @ v_perm = [head_dim, head_dim+1, num_heads, batch]
    struct ggml_tensor * kv = ggml_mul_mat(ctx, k_perm, v_perm);

    // Q_perm for final multiplication: [seq, head_dim, num_heads, batch]
    struct ggml_tensor * q_perm = ggml_permute(ctx, q, 2, 0, 1, 3);  // [seq, head_dim, num_heads, batch]
    q_perm = ggml_cont(ctx, q_perm);

    // out = q_perm^T @ kv = [seq, head_dim+1, num_heads, batch]
    // Actually mul_mat(kv, q_perm) = kv^T @ q_perm but we want:
    // For each (head, batch): Q[head_dim, seq]^T @ KV[head_dim, head_dim+1]
    // = [seq, head_dim+1]
    // mul_mat(A, B) = A^T @ B where A is [ne0, ne1], B is [ne0, ne1_b]
    // We want: Q^T @ KV. Q has [head_dim, seq] (as ne[0,1] after permute = [seq, head_dim])
    // After permute q_perm is [seq, head_dim, num_heads, batch]
    // kv is [head_dim, head_dim+1, num_heads, batch]
    // mul_mat(kv, q_perm) = kv^T @ q_perm = [head_dim+1, seq, num_heads, batch]
    struct ggml_tensor * out = ggml_mul_mat(ctx, kv, q_perm);
    // out is [head_dim+1, seq, num_heads, batch]

    // Split out into value part and normalization part
    // value: out[:head_dim, ...], norm_factor: out[head_dim:, ...]
    struct ggml_tensor * out_val = ggml_view_4d(ctx, out, head_dim, seq, num_heads, batch,
        out->nb[1], out->nb[2], out->nb[3], 0);
    struct ggml_tensor * out_norm = ggml_view_4d(ctx, out, 1, seq, num_heads, batch,
        out->nb[1], out->nb[2], out->nb[3], head_dim * ggml_element_size(out));

    out_val = ggml_cont(ctx, out_val);
    out_norm = ggml_cont(ctx, out_norm);

    // Normalize: out = out_val / (out_norm + eps)
    // Add small epsilon to prevent division by zero
    out_norm = ggml_add(ctx, out_norm, ggml_new_f32(ctx, 1e-6f));
    out = ggml_div(ctx, out_val, out_norm);
    // out is [head_dim, seq, num_heads, batch]

    // Permute back to [head_dim, num_heads, seq, batch] then reshape to [hidden, seq, batch]
    out = ggml_permute(ctx, out, 0, 2, 1, 3);
    out = ggml_cont(ctx, out);
    out = ggml_reshape_3d(ctx, out, hidden, seq, batch);

    // Output projection
    out = dit_linear(ctx, out, out_w, out_b);

    return out;
}

// Build Sana GLUMBConv FFN (Conv2d-based MLP with depthwise conv providing implicit positional info)
// Operates in 2D spatial: seq [hidden, H*W] → reshape [W, H, hidden] → conv2d → reshape back
static struct ggml_tensor * dit_build_glumbconv(
    struct ggml_context * ctx,
    struct ggml_tensor * x,          // [hidden_size, seq_len, batch]
    const dit_glumbconv * ff,
    int pH,                          // Patchified height (spatial H dimension)
    int pW                           // Patchified width (spatial W dimension)
) {
    int64_t hidden = x->ne[0];
    int64_t seq    = x->ne[1];
    int64_t batch  = x->ne[2];
    (void)seq;  // seq == pH * pW

    // Reshape to 2D spatial: [hidden, H*W, batch] → [pW, pH, hidden, batch]
    // ggml Conv2d operates on [W, H, C, N] tensors
    x = ggml_reshape_4d(ctx, x, pW, pH, hidden, batch);

    // Pointwise up-projection (1x1 conv): [pW, pH, hidden, batch] → [pW, pH, expand*2, batch]
    x = ggml_conv_2d(ctx, ff->conv_up_w, x, 1, 1, 0, 0, 1, 1);
    if (ff->conv_up_b) {
        struct ggml_tensor * b = ggml_reshape_4d(ctx, ff->conv_up_b, 1, 1, ff->conv_up_b->ne[0], 1);
        x = ggml_add(ctx, x, b);
    }

    // SiLU activation
    x = ggml_silu(ctx, x);

    // Depthwise 3x3 conv (groups = channels): preserves spatial dims with padding=1
    int64_t dw_channels = x->ne[2];
    x = ggml_conv_2d(ctx, ff->conv_dw_w, x, 1, 1, 1, 1, dw_channels, dw_channels);
    if (ff->conv_dw_b) {
        struct ggml_tensor * b = ggml_reshape_4d(ctx, ff->conv_dw_b, 1, 1, ff->conv_dw_b->ne[0], 1);
        x = ggml_add(ctx, x, b);
    }

    // GLU gating: split in half along channels, apply sigmoid gate
    // x is [pW, pH, expand*2, batch] → split into [pW, pH, expand, batch] × 2
    int64_t half_c = dw_channels / 2;
    size_t chan_offset = half_c * x->nb[2] / dw_channels;  // byte offset to second half
    // Actually nb[2] is stride for one channel step
    chan_offset = half_c * x->nb[2];

    struct ggml_tensor * x_val = ggml_view_4d(ctx, x, pW, pH, half_c, batch,
        x->nb[1], x->nb[2], x->nb[3], 0);
    struct ggml_tensor * x_gate = ggml_view_4d(ctx, x, pW, pH, half_c, batch,
        x->nb[1], x->nb[2], x->nb[3], chan_offset);

    x_val = ggml_cont(ctx, x_val);
    x_gate = ggml_cont(ctx, x_gate);

    // GLU: x = x_val * sigmoid(x_gate)
    x = ggml_mul(ctx, x_val, ggml_sigmoid(ctx, x_gate));

    // Pointwise down-projection (1x1 conv): [pW, pH, expand, batch] → [pW, pH, hidden, batch]
    x = ggml_conv_2d(ctx, ff->conv_down_w, x, 1, 1, 0, 0, 1, 1);
    // conv_down has no bias in Sana

    // Reshape back to sequence: [pW, pH, hidden, batch] → [hidden, H*W, batch]
    x = ggml_reshape_3d(ctx, x, hidden, pH * pW, batch);

    return x;
}

// Build a single Sana transformer block
// Architecture: adaLN-single modulation → linear self-attention → cross-attention → GLUMBConv FFN
// Similar to PixArt-Sigma block but with:
// - Linear attention (ReLU kernel) instead of softmax self-attention
// - GLUMBConv FFN instead of MLP
// - No positional encoding (NoPE) — GLUMBConv depthwise conv provides implicit position
static struct ggml_tensor * dit_build_sana_block(
    struct ggml_context * ctx,
    struct ggml_tensor * x,            // [hidden_size, seq_len, batch]
    struct ggml_tensor * text_embed,   // [hidden_size, txt_seq, batch]
    struct ggml_tensor * t_mod,        // [6*hidden_size, batch] from adaln_single
    struct ggml_tensor * ones,         // [1, num_heads, seq, batch] shared ones tensor for linear attn
    const dit_sana_block * block,
    int num_heads,
    int head_dim,
    int cross_attn_heads,
    int cross_attn_head_dim,
    int hidden_size,
    float norm_eps,
    bool qk_norm,
    int pH,                            // Patchified height
    int pW,                            // Patchified width
    bool use_flash_attn
) {
    float cross_scale = 1.0f / sqrtf((float)cross_attn_head_dim);

    // Compute per-block modulation: t_mod + scale_shift_table → 6 params
    struct ggml_tensor * mod = t_mod;
    if (block->scale_shift_table) {
        struct ggml_tensor * sst = ggml_reshape_1d(ctx, block->scale_shift_table, 6 * hidden_size);
        if (sst->type != GGML_TYPE_F32) {
            sst = ggml_cast(ctx, sst, GGML_TYPE_F32);
        }
        mod = ggml_add(ctx, t_mod, sst);
    }

    // Split into 6 modulation params
    int64_t batch = t_mod->ne[1];
    size_t chunk_bytes = hidden_size * sizeof(float);
    size_t offset = 0;

    struct ggml_tensor * shift_msa = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);
    offset += chunk_bytes;
    struct ggml_tensor * scale_msa = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);
    offset += chunk_bytes;
    struct ggml_tensor * gate_msa = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);
    offset += chunk_bytes;
    struct ggml_tensor * shift_mlp = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);
    offset += chunk_bytes;
    struct ggml_tensor * scale_mlp = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);
    offset += chunk_bytes;
    struct ggml_tensor * gate_mlp = ggml_view_2d(ctx, mod, hidden_size, batch, mod->nb[1], offset);

    // Make contiguous for broadcasting
    shift_msa = ggml_cont(ctx, shift_msa);
    scale_msa = ggml_cont(ctx, scale_msa);
    gate_msa  = ggml_cont(ctx, gate_msa);
    shift_mlp = ggml_cont(ctx, shift_mlp);
    scale_mlp = ggml_cont(ctx, scale_mlp);
    gate_mlp  = ggml_cont(ctx, gate_mlp);

    // === Self-Attention Path (Linear Attention) ===
    struct ggml_tensor * residual = x;

    // Parameterless LayerNorm + AdaLN modulation
    x = dit_apply_adaln(ctx, x, shift_msa, scale_msa, nullptr, norm_eps);

    // Linear attention (ReLU kernel, O(N) complexity)
    x = dit_build_linear_attention(ctx, x,
        block->attn1_q_w, block->attn1_k_w, block->attn1_v_w,
        block->attn1_out_w, block->attn1_out_b,
        qk_norm ? block->attn1_norm_q : nullptr,
        qk_norm ? block->attn1_norm_k : nullptr,
        ones, num_heads, head_dim, norm_eps);

    // Gated residual: x = residual + gate_msa * attn_out
    x = dit_apply_gate(ctx, residual, x, gate_msa);

    // === Cross-Attention Path (standard softmax, no gate, no pre-norm) ===
    // Similar to PixArt-Sigma ada_norm_single: raw hidden_states, no pre-norm
    {
        // Build cross-attention inline (different head count/dim from self-attention)
        struct ggml_tensor * q = dit_linear(ctx, x, block->attn2_q_w, block->attn2_q_b);
        struct ggml_tensor * k = dit_linear(ctx, text_embed, block->attn2_k_w, block->attn2_k_b);
        struct ggml_tensor * v = dit_linear(ctx, text_embed, block->attn2_v_w, block->attn2_v_b);

        int64_t seq_q = q->ne[1];
        int64_t seq_k = k->ne[1];

        // Optional QK norm for cross-attention (Sana 1.5+)
        if (qk_norm && block->attn2_norm_q && block->attn2_norm_k) {
            struct ggml_tensor * qn = block->attn2_norm_q;
            struct ggml_tensor * kn = block->attn2_norm_k;
            if (qn->type != GGML_TYPE_F32) { qn = ggml_cast(ctx, qn, GGML_TYPE_F32); }
            if (kn->type != GGML_TYPE_F32) { kn = ggml_cast(ctx, kn, GGML_TYPE_F32); }
            q = ggml_mul(ctx, ggml_rms_norm(ctx, q, norm_eps), qn);
            k = ggml_mul(ctx, ggml_rms_norm(ctx, k, norm_eps), kn);
        }

        // Reshape for multi-head attention
        int64_t cross_hidden = q->ne[0];
        q = ggml_reshape_4d(ctx, q, cross_attn_head_dim, cross_attn_heads, seq_q, batch);
        k = ggml_reshape_4d(ctx, k, cross_attn_head_dim, cross_attn_heads, seq_k, batch);
        v = ggml_reshape_4d(ctx, v, cross_attn_head_dim, cross_attn_heads, seq_k, batch);

        // Permute: [head_dim, num_heads, seq, batch] → [head_dim, seq, num_heads, batch]
        q = ggml_permute(ctx, q, 0, 2, 1, 3);
        k = ggml_permute(ctx, k, 0, 2, 1, 3);
        v = ggml_permute(ctx, v, 0, 2, 1, 3);

        struct ggml_tensor * cross_out;
        if (use_flash_attn) {
            cross_out = ggml_flash_attn_ext(ctx, q, k, v, nullptr, cross_scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_prec(cross_out, GGML_PREC_F32);
            cross_out = ggml_reshape_3d(ctx, cross_out, cross_hidden, seq_q, batch);
        } else {
            q = ggml_cont(ctx, q);
            k = ggml_cont(ctx, k);
            q = ggml_scale(ctx, q, cross_scale);
            struct ggml_tensor * attn = ggml_mul_mat(ctx, k, q);
            attn = ggml_soft_max(ctx, attn);
            cross_out = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), attn);
            cross_out = ggml_permute(ctx, cross_out, 0, 2, 1, 3);
            cross_out = ggml_cont(ctx, cross_out);
            cross_out = ggml_reshape_3d(ctx, cross_out, cross_hidden, seq_q, batch);
        }

        // Output projection
        cross_out = dit_linear(ctx, cross_out, block->attn2_out_w, block->attn2_out_b);

        // Plain residual (no gate on cross-attention in Sana)
        x = ggml_add(ctx, x, cross_out);
    }

    // === FFN Path (GLUMBConv) ===
    residual = x;

    // Parameterless LayerNorm + AdaLN modulation for FFN
    {
        x = ggml_norm(ctx, x, norm_eps);
        struct ggml_tensor * sc = ggml_reshape_3d(ctx, scale_mlp, hidden_size, 1, batch);
        struct ggml_tensor * sh = ggml_reshape_3d(ctx, shift_mlp, hidden_size, 1, batch);
        x = ggml_add(ctx, x, ggml_mul(ctx, x, sc));
        x = ggml_add(ctx, x, sh);
    }

    // GLUMBConv FFN (Conv2d-based MLP with depthwise conv)
    x = dit_build_glumbconv(ctx, x, &block->ff, pH, pW);

    // Gated residual: x = residual + gate_mlp * ffn_out
    x = dit_apply_gate(ctx, residual, x, gate_mlp);

    return x;
}

// Build FLUX-style single block with parallel attention + MLP
// Architecture: modulate(x) → parallel(attention, MLP_gate) → concat → output_proj → gated residual
// Supports both fused linear1 (FLUX-original) and separate Q/K/V + proj_mlp (HF diffusers)
// Uses 3 modulation params (shift, scale, gate), NOT 6 like double blocks
static struct ggml_tensor * dit_build_single_block(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * t_emb,
    const dit_single_block * block,
    struct ggml_tensor * rope_freqs,
    const dit_rope_tensors * native_rope,  // 3D native RoPE for image tokens only (HunyuanVideo)
    int64_t txt_seq_in_merged,             // text token count in merged sequence (0 = no split)
    int num_heads,
    int head_dim,
    int hidden_size,
    float norm_eps,
    bool qk_norm,
    bool use_flash_attn = false
) {
    float scale = 1.0f / sqrtf((float)head_dim);
    int64_t hidden = x->ne[0];
    int64_t seq = x->ne[1];
    int64_t batch = x->ne[2];

    // Compute AdaLN modulation: SiLU(t_emb) → Linear → [shift, scale, gate]
    struct ggml_tensor * adaln_out = dit_silu(ctx, t_emb);
    if (block->adaln.silu_linear) {
        adaln_out = dit_linear(ctx, adaln_out, block->adaln.silu_linear, block->adaln.silu_linear_bias);
    }

    // Extract 3 modulation params (shift, scale, gate)
    struct ggml_tensor * shift = nullptr, * scale_mod = nullptr, * gate = nullptr;
    if (adaln_out && adaln_out->ne[0] >= 3 * hidden_size) {
        int64_t mod_batch = adaln_out->ne[1];
        size_t chunk = hidden_size * ggml_element_size(adaln_out);
        shift     = ggml_view_2d(ctx, adaln_out, hidden_size, mod_batch, adaln_out->nb[1], 0);
        scale_mod = ggml_view_2d(ctx, adaln_out, hidden_size, mod_batch, adaln_out->nb[1], chunk);
        gate      = ggml_view_2d(ctx, adaln_out, hidden_size, mod_batch, adaln_out->nb[1], 2 * chunk);
    }

    struct ggml_tensor * residual = x;

    // Apply AdaLN: norm(x) * (1 + scale) + shift
    x = dit_apply_adaln(ctx, x, shift, scale_mod, block->norm, norm_eps);

    // Compute Q/K/V and MLP gate (parallel attention + MLP)
    struct ggml_tensor * q, * k, * v;
    struct ggml_tensor * mlp_out = nullptr;

    if (block->attn.to_k) {
        // Separate Q/K/V (HF diffusers format)
        q = dit_linear(ctx, x, block->attn.to_q, block->attn.to_q_bias);
        k = dit_linear(ctx, x, block->attn.to_k, block->attn.to_k_bias);
        v = dit_linear(ctx, x, block->attn.to_v, block->attn.to_v_bias);
        // MLP gate (parallel with attention)
        if (block->mlp.fc1) {
            mlp_out = dit_linear(ctx, x, block->mlp.fc1, block->mlp.fc1_bias);
            mlp_out = dit_gelu(ctx, mlp_out);
        }
    } else {
        // Fused linear1: [Q, K, V, MLP_gate] all from one projection
        struct ggml_tensor * fused = dit_linear(ctx, x, block->attn.to_q, block->attn.to_q_bias);
        // fused: [3*hidden + mlp_dim, seq, batch]
        int64_t mlp_dim = fused->ne[0] - 3 * hidden;

        q = ggml_view_2d(ctx, fused, hidden, seq * batch, fused->nb[1], 0);
        k = ggml_view_2d(ctx, fused, hidden, seq * batch, fused->nb[1], hidden * ggml_element_size(fused));
        v = ggml_view_2d(ctx, fused, hidden, seq * batch, fused->nb[1], 2 * hidden * ggml_element_size(fused));
        q = ggml_cont(ctx, q);
        k = ggml_cont(ctx, k);
        v = ggml_cont(ctx, v);

        if (mlp_dim > 0) {
            mlp_out = ggml_view_2d(ctx, fused, mlp_dim, seq * batch, fused->nb[1],
                                   3 * hidden * ggml_element_size(fused));
            mlp_out = ggml_cont(ctx, mlp_out);
            if (batch > 1) {
                mlp_out = ggml_reshape_3d(ctx, mlp_out, mlp_dim, seq, batch);
            }
            // Detect gated MLP (GEGLU/SwiGLU): if linear2 expects (hidden + mlp_dim/2)
            // then mlp_dim is doubled for gating and needs GEGLU instead of plain GELU
            int64_t linear2_in = block->attn.to_out ? block->attn.to_out->ne[0] : 0;
            if (linear2_in > 0 && mlp_dim % 2 == 0 && (hidden + mlp_dim / 2) == linear2_in) {
                // SwiGLU gated MLP: silu(first_half) * second_half → [mlp_dim/2]
                // BFL convention: x1, x2 = x.chunk(2); return F.silu(x1) * x2
                mlp_out = ggml_swiglu(ctx, mlp_out);
            } else {
                mlp_out = dit_gelu(ctx, mlp_out);
            }
        }

        if (batch > 1) {
            q = ggml_reshape_3d(ctx, q, hidden, seq, batch);
            k = ggml_reshape_3d(ctx, k, hidden, seq, batch);
            v = ggml_reshape_3d(ctx, v, hidden, seq, batch);
        }
    }

    // QK normalization
    if (qk_norm && block->attn.q_norm && block->attn.k_norm) {
        q = dit_qk_norm(ctx, q, block->attn.q_norm, num_heads, head_dim, norm_eps);
        k = dit_qk_norm(ctx, k, block->attn.k_norm, num_heads, head_dim, norm_eps);
    }

    // Apply native 3D RoPE to image tokens only (HunyuanVideo single blocks)
    // Merged sequence is [txt_tokens, img_tokens] — text gets no positional encoding
    if (native_rope && native_rope->img_cos && txt_seq_in_merged > 0) {
        int64_t img_seq_local = seq - txt_seq_in_merged;
        size_t offset = (size_t)txt_seq_in_merged * q->nb[1];

        // Split Q/K at text/image boundary
        struct ggml_tensor * q_txt, * q_img, * k_txt, * k_img;
        if (batch > 1) {
            q_txt = ggml_view_3d(ctx, q, hidden, txt_seq_in_merged, batch, q->nb[1], q->nb[2], 0);
            q_img = ggml_view_3d(ctx, q, hidden, img_seq_local, batch, q->nb[1], q->nb[2], offset);
            k_txt = ggml_view_3d(ctx, k, hidden, txt_seq_in_merged, batch, k->nb[1], k->nb[2], 0);
            k_img = ggml_view_3d(ctx, k, hidden, img_seq_local, batch, k->nb[1], k->nb[2], offset);
        } else {
            q_txt = ggml_view_2d(ctx, q, hidden, txt_seq_in_merged, q->nb[1], 0);
            q_img = ggml_view_2d(ctx, q, hidden, img_seq_local, q->nb[1], offset);
            k_txt = ggml_view_2d(ctx, k, hidden, txt_seq_in_merged, k->nb[1], 0);
            k_img = ggml_view_2d(ctx, k, hidden, img_seq_local, k->nb[1], offset);
        }
        q_img = ggml_cont(ctx, q_img);
        k_img = ggml_cont(ctx, k_img);

        q_img = dit_apply_rope_native(ctx, q_img, native_rope->img_cos, native_rope->img_sin,
            num_heads, head_dim);
        k_img = dit_apply_rope_native(ctx, k_img, native_rope->img_cos, native_rope->img_sin,
            num_heads, head_dim);

        // Apply text RoPE if available (Klein: axis 3 = seq position, axes 0,1,2 = identity)
        if (native_rope->txt_cos && native_rope->txt_sin) {
            q_txt = ggml_cont(ctx, q_txt);
            k_txt = ggml_cont(ctx, k_txt);
            q_txt = dit_apply_rope_native(ctx, q_txt, native_rope->txt_cos, native_rope->txt_sin,
                num_heads, head_dim);
            k_txt = dit_apply_rope_native(ctx, k_txt, native_rope->txt_cos, native_rope->txt_sin,
                num_heads, head_dim);
        }

        // Re-concatenate: [txt (RoPE'd or not), img (RoPE'd)]
        q = ggml_concat(ctx, q_txt, q_img, 1);
        k = ggml_concat(ctx, k_txt, k_img, 1);
    }

    // Reshape for multi-head attention: [hidden, seq, batch] → [head_dim, num_heads, seq, batch]
    q = ggml_reshape_4d(ctx, q, head_dim, num_heads, seq, batch);
    k = ggml_reshape_4d(ctx, k, head_dim, num_heads, seq, batch);
    v = ggml_reshape_4d(ctx, v, head_dim, num_heads, seq, batch);

    // Apply FLUX-style RoPE (1D position IDs for all tokens)
    if (rope_freqs && !native_rope) {
        q = ggml_permute(ctx, q, 0, 2, 1, 3);
        k = ggml_permute(ctx, k, 0, 2, 1, 3);
        q = ggml_rope(ctx, q, rope_freqs, head_dim, GGML_ROPE_TYPE_NEOX);
        k = ggml_rope(ctx, k, rope_freqs, head_dim, GGML_ROPE_TYPE_NEOX);
        q = ggml_permute(ctx, q, 0, 2, 1, 3);
        k = ggml_permute(ctx, k, 0, 2, 1, 3);
    }

    // Permute for attention: [head_dim, num_heads, seq, batch] → [head_dim, seq, num_heads, batch]
    q = ggml_permute(ctx, q, 0, 2, 1, 3);
    k = ggml_permute(ctx, k, 0, 2, 1, 3);
    v = ggml_permute(ctx, v, 0, 2, 1, 3);

    // Compute attention
    struct ggml_tensor * attn_out;
    if (use_flash_attn) {
        attn_out = ggml_flash_attn_ext(ctx, q, k, v, nullptr, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(attn_out, GGML_PREC_F32);
        attn_out = ggml_reshape_3d(ctx, attn_out, hidden, seq, batch);
    } else {
        q = ggml_cont(ctx, q);
        k = ggml_cont(ctx, k);
        q = ggml_scale(ctx, q, scale);
        struct ggml_tensor * attn = ggml_mul_mat(ctx, k, q);
        attn = ggml_soft_max(ctx, attn);
        attn_out = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), attn);
        attn_out = ggml_permute(ctx, attn_out, 0, 2, 1, 3);
        attn_out = ggml_cont(ctx, attn_out);
        attn_out = ggml_reshape_3d(ctx, attn_out, hidden, seq, batch);
    }

    // Combine attention + MLP outputs and project through linear2/proj_out
    struct ggml_tensor * output;
    if (mlp_out) {
        // Parallel attention+MLP: concat(attn_out, mlp_out) → linear2 → hidden
        output = ggml_concat(ctx, attn_out, mlp_out, 0);
        output = dit_linear(ctx, output, block->attn.to_out, block->attn.to_out_bias);
    } else {
        // No MLP: attention output → output projection
        output = dit_linear(ctx, attn_out, block->attn.to_out, block->attn.to_out_bias);
    }

    // Gated residual: residual + gate * output
    x = dit_apply_gate(ctx, residual, output, gate);

    return x;
}

// ============================================================================
// AuraFlow forward pass functions
// ============================================================================

// Build AuraFlow joint attention block (MMDiT with AuraFlow residual pattern)
// Similar to dit_build_double_block_joint but with:
//   1. AuraFlow residual: out = x + gate2*ff(norm(x + gate1*attn)...) (no direct attn skip)
//   2. LayerNorm QK norm with bias (not RMSNorm)
//   3. No RoPE (uses learned positional embeddings)
//   4. Diffusers bug: encoder K norm uses Q norm weights
static void dit_build_auraflow_joint_block(
    struct ggml_context * ctx,
    struct ggml_tensor ** img,
    struct ggml_tensor ** txt,
    struct ggml_tensor * t_emb,
    const dit_double_block * block,
    int num_heads,
    int head_dim,
    int hidden_size,
    float norm_eps,
    bool use_flash_attn = false
) {
    float scale = 1.0f / sqrtf((float)head_dim);
    int64_t hidden = (*img)->ne[0];
    int64_t img_seq = (*img)->ne[1];
    int64_t txt_seq = (*txt)->ne[1];
    int64_t batch = (*img)->ne[2];

    // Compute separate AdaLN modulation for img and txt streams (6 params each)
    struct ggml_tensor * t_silu = dit_silu(ctx, t_emb);

    dit_adaln_params img_mod = {};
    if (block->adaln.silu_linear) {
        struct ggml_tensor * img_adaln_out = dit_linear(ctx, t_silu,
            block->adaln.silu_linear, block->adaln.silu_linear_bias);
        if (img_adaln_out && img_adaln_out->ne[0] >= 6 * hidden_size) {
            img_mod = dit_split_adaln_modulation(ctx, img_adaln_out, hidden_size);
        }
    }

    dit_adaln_params txt_mod = {};
    if (block->txt_adaln.silu_linear) {
        struct ggml_tensor * txt_adaln_out = dit_linear(ctx, t_silu,
            block->txt_adaln.silu_linear, block->txt_adaln.silu_linear_bias);
        if (txt_adaln_out && txt_adaln_out->ne[0] >= 6 * hidden_size) {
            txt_mod = dit_split_adaln_modulation(ctx, txt_adaln_out, hidden_size);
        }
    } else {
        txt_mod = img_mod;
    }

    // Save original residuals (AuraFlow uses original x, not x+gate*attn, for final residual)
    struct ggml_tensor * img_residual = *img;
    struct ggml_tensor * txt_residual = *txt;

    // Apply AdaLN to img and txt inputs (parameterless LayerNorm: norm_weight=nullptr)
    struct ggml_tensor * img_x = dit_apply_adaln(ctx, *img, img_mod.shift1, img_mod.scale1,
                                                  block->img_norm1, norm_eps);
    struct ggml_tensor * txt_x = dit_apply_adaln(ctx, *txt, txt_mod.shift1, txt_mod.scale1,
                                                  block->txt_norm1, norm_eps);

    // Project Q/K/V for both streams (separate projections, no bias)
    struct ggml_tensor * img_q = dit_linear(ctx, img_x, block->img_attn.to_q, block->img_attn.to_q_bias);
    struct ggml_tensor * img_k = dit_linear(ctx, img_x, block->img_attn.to_k, block->img_attn.to_k_bias);
    struct ggml_tensor * img_v = dit_linear(ctx, img_x, block->img_attn.to_v, block->img_attn.to_v_bias);

    struct ggml_tensor * txt_q = dit_linear(ctx, txt_x, block->txt_attn.to_q, block->txt_attn.to_q_bias);
    struct ggml_tensor * txt_k = dit_linear(ctx, txt_x, block->txt_attn.to_k, block->txt_attn.to_k_bias);
    struct ggml_tensor * txt_v = dit_linear(ctx, txt_x, block->txt_attn.to_v, block->txt_attn.to_v_bias);

    // QK normalization with LayerNorm (FP32, per-head, with weight+bias)
    if (block->img_attn.q_norm) {
        img_q = dit_qk_norm_ln(ctx, img_q, block->img_attn.q_norm, block->img_attn.q_norm_bias,
            num_heads, head_dim, norm_eps);
        img_k = dit_qk_norm_ln(ctx, img_k, block->img_attn.k_norm, block->img_attn.k_norm_bias,
            num_heads, head_dim, norm_eps);
    }
    if (block->txt_attn.q_norm) {
        txt_q = dit_qk_norm_ln(ctx, txt_q, block->txt_attn.q_norm, block->txt_attn.q_norm_bias,
            num_heads, head_dim, norm_eps);
        // Diffusers bug: encoder K norm uses Q norm weights (model trained this way)
        txt_k = dit_qk_norm_ln(ctx, txt_k, block->txt_attn.q_norm, block->txt_attn.q_norm_bias,
            num_heads, head_dim, norm_eps);
    }

    // Concatenate K/V along sequence dimension for joint attention
    struct ggml_tensor * all_k = ggml_concat(ctx, txt_k, img_k, 1);
    struct ggml_tensor * all_v = ggml_concat(ctx, txt_v, img_v, 1);

    int64_t total_seq = img_seq + txt_seq;

    // Reshape for multi-head attention: [hidden, seq, batch] -> [head_dim, seq, num_heads, batch]
    auto reshape_qkv = [&](struct ggml_tensor * t, int64_t seq) {
        t = ggml_reshape_4d(ctx, t, head_dim, num_heads, seq, batch);
        t = ggml_permute(ctx, t, 0, 2, 1, 3);
        return use_flash_attn ? t : ggml_cont(ctx, t);
    };

    img_q = reshape_qkv(img_q, img_seq);
    txt_q = reshape_qkv(txt_q, txt_seq);
    all_k = reshape_qkv(all_k, total_seq);
    all_v = reshape_qkv(all_v, total_seq);

    // Joint attention: each stream's Q attends to concatenated K/V
    struct ggml_tensor * img_attn_out;
    struct ggml_tensor * txt_attn_out;

    if (use_flash_attn) {
        img_attn_out = ggml_flash_attn_ext(ctx, img_q, all_k, all_v, nullptr, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(img_attn_out, GGML_PREC_F32);
        txt_attn_out = ggml_flash_attn_ext(ctx, txt_q, all_k, all_v, nullptr, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(txt_attn_out, GGML_PREC_F32);

        img_attn_out = ggml_reshape_3d(ctx, img_attn_out, hidden, img_seq, batch);
        txt_attn_out = ggml_reshape_3d(ctx, txt_attn_out, hidden, txt_seq, batch);
    } else {
        img_q = ggml_scale(ctx, img_q, scale);
        txt_q = ggml_scale(ctx, txt_q, scale);

        struct ggml_tensor * all_v_t = ggml_cont(ctx, ggml_transpose(ctx, all_v));

        struct ggml_tensor * img_scores = ggml_mul_mat(ctx, all_k, img_q);
        img_scores = ggml_soft_max(ctx, img_scores);
        img_attn_out = ggml_mul_mat(ctx, all_v_t, img_scores);
        img_attn_out = ggml_permute(ctx, img_attn_out, 0, 2, 1, 3);
        img_attn_out = ggml_cont(ctx, img_attn_out);
        img_attn_out = ggml_reshape_3d(ctx, img_attn_out, hidden, img_seq, batch);

        struct ggml_tensor * txt_scores = ggml_mul_mat(ctx, all_k, txt_q);
        txt_scores = ggml_soft_max(ctx, txt_scores);
        txt_attn_out = ggml_mul_mat(ctx, all_v_t, txt_scores);
        txt_attn_out = ggml_permute(ctx, txt_attn_out, 0, 2, 1, 3);
        txt_attn_out = ggml_cont(ctx, txt_attn_out);
        txt_attn_out = ggml_reshape_3d(ctx, txt_attn_out, hidden, txt_seq, batch);
    }

    // Output projections
    img_attn_out = dit_linear(ctx, img_attn_out, block->img_attn.to_out, block->img_attn.to_out_bias);
    txt_attn_out = dit_linear(ctx, txt_attn_out, block->txt_attn.to_out, block->txt_attn.to_out_bias);

    // AuraFlow residual pattern: attention flows through FFN only, no direct skip
    // h = norm2(original_x + gate1 * attn) * (1+scale2) + shift2
    // out = original_x + gate2 * ff(h)

    // Image: norm2(residual + gate1*attn) → AdaLN(shift2, scale2) → FFN → gate2 → add to original residual
    struct ggml_tensor * img_h = dit_apply_gate(ctx, img_residual, img_attn_out, img_mod.gate1);
    img_h = dit_apply_adaln(ctx, img_h, img_mod.shift2, img_mod.scale2, block->img_norm2, norm_eps);
    img_h = dit_build_mlp(ctx, img_h, &block->img_mlp);
    *img = dit_apply_gate(ctx, img_residual, img_h, img_mod.gate2);

    // Text: same pattern
    struct ggml_tensor * txt_h = dit_apply_gate(ctx, txt_residual, txt_attn_out, txt_mod.gate1);
    txt_h = dit_apply_adaln(ctx, txt_h, txt_mod.shift2, txt_mod.scale2, block->txt_norm2, norm_eps);
    txt_h = dit_build_mlp(ctx, txt_h, &block->txt_mlp);
    *txt = dit_apply_gate(ctx, txt_residual, txt_h, txt_mod.gate2);
}

// Build AuraFlow single block (self-attention with 6-param modulation)
// After 4 MMDiT blocks, text+image are concatenated and processed through 32 single blocks.
// Uses same AuraFlow residual pattern: out = x + gate2*ff(norm(x + gate1*attn)...)
static struct ggml_tensor * dit_build_auraflow_single_block(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * t_emb,
    const dit_single_block * block,
    int num_heads,
    int head_dim,
    int hidden_size,
    float norm_eps,
    bool use_flash_attn = false
) {
    float scale = 1.0f / sqrtf((float)head_dim);
    int64_t hidden = x->ne[0];
    int64_t seq = x->ne[1];
    int64_t batch = x->ne[2];

    // Compute 6-param AdaLN modulation: SiLU(t_emb) → Linear → [6*hidden, batch]
    struct ggml_tensor * adaln_out = dit_silu(ctx, t_emb);
    if (block->adaln.silu_linear) {
        adaln_out = dit_linear(ctx, adaln_out, block->adaln.silu_linear, block->adaln.silu_linear_bias);
    }

    dit_adaln_params mod = {};
    if (adaln_out && adaln_out->ne[0] >= 6 * hidden_size) {
        mod = dit_split_adaln_modulation(ctx, adaln_out, hidden_size);
    }

    struct ggml_tensor * residual = x;

    // Apply AdaLN pre-norm for attention: norm(x) * (1+scale1) + shift1
    x = dit_apply_adaln(ctx, x, mod.shift1, mod.scale1, block->norm, norm_eps);

    // Self-attention with separate Q/K/V
    struct ggml_tensor * q = dit_linear(ctx, x, block->attn.to_q, block->attn.to_q_bias);
    struct ggml_tensor * k = dit_linear(ctx, x, block->attn.to_k, block->attn.to_k_bias);
    struct ggml_tensor * v = dit_linear(ctx, x, block->attn.to_v, block->attn.to_v_bias);

    // QK normalization with LayerNorm
    if (block->attn.q_norm) {
        q = dit_qk_norm_ln(ctx, q, block->attn.q_norm, block->attn.q_norm_bias,
            num_heads, head_dim, norm_eps);
        k = dit_qk_norm_ln(ctx, k, block->attn.k_norm, block->attn.k_norm_bias,
            num_heads, head_dim, norm_eps);
    }

    // Reshape for multi-head attention
    q = ggml_reshape_4d(ctx, q, head_dim, num_heads, seq, batch);
    k = ggml_reshape_4d(ctx, k, head_dim, num_heads, seq, batch);
    v = ggml_reshape_4d(ctx, v, head_dim, num_heads, seq, batch);
    q = ggml_permute(ctx, q, 0, 2, 1, 3);
    k = ggml_permute(ctx, k, 0, 2, 1, 3);
    v = ggml_permute(ctx, v, 0, 2, 1, 3);

    // Compute attention
    struct ggml_tensor * attn_out;
    if (use_flash_attn) {
        attn_out = ggml_flash_attn_ext(ctx, q, k, v, nullptr, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(attn_out, GGML_PREC_F32);
        attn_out = ggml_reshape_3d(ctx, attn_out, hidden, seq, batch);
    } else {
        q = ggml_cont(ctx, q);
        k = ggml_cont(ctx, k);
        q = ggml_scale(ctx, q, scale);
        struct ggml_tensor * attn = ggml_mul_mat(ctx, k, q);
        attn = ggml_soft_max(ctx, attn);
        attn_out = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), attn);
        attn_out = ggml_permute(ctx, attn_out, 0, 2, 1, 3);
        attn_out = ggml_cont(ctx, attn_out);
        attn_out = ggml_reshape_3d(ctx, attn_out, hidden, seq, batch);
    }

    // Output projection
    attn_out = dit_linear(ctx, attn_out, block->attn.to_out, block->attn.to_out_bias);

    // AuraFlow residual: norm2(residual + gate1*attn) → AdaLN(shift2,scale2) → FFN → gate2
    struct ggml_tensor * h = dit_apply_gate(ctx, residual, attn_out, mod.gate1);
    h = dit_apply_adaln(ctx, h, mod.shift2, mod.scale2, nullptr, norm_eps);  // parameterless norm2
    h = dit_build_mlp(ctx, h, &block->mlp);
    x = dit_apply_gate(ctx, residual, h, mod.gate2);  // add to original residual

    return x;
}

// Build SD3 MMDiT block (joint text-image attention)
// MMDiT uses joint attention over concatenated image and text sequences:
//   1. Compute AdaLN modulation from timestep
//   2. Apply modulated norms to img and txt
//   3. Concatenate img+txt and run joint attention
//   4. Split result back and apply gated residuals
//   5. Apply separate modulated MLPs to each stream
static void dit_build_mmdit_block(
    struct ggml_context * ctx,
    struct ggml_tensor ** img,
    struct ggml_tensor ** txt,
    struct ggml_tensor * t_emb,
    const dit_mmdit_block * block,
    struct ggml_tensor * rope_freqs,
    int num_heads,
    int head_dim,
    int hidden_size,
    float norm_eps,
    bool use_flash_attn = false
) {
    float scale = 1.0f / sqrtf((float)head_dim);

    // Compute AdaLN modulation
    struct ggml_tensor * adaln_out = dit_silu(ctx, t_emb);
    if (block->adaln.silu_linear) {
        adaln_out = dit_linear(ctx, adaln_out, block->adaln.silu_linear, block->adaln.silu_linear_bias);
    }

    // Split modulation parameters
    dit_adaln_params mod = {};
    if (adaln_out && adaln_out->ne[0] >= 6 * hidden_size) {
        mod = dit_split_adaln_modulation(ctx, adaln_out, hidden_size);
    }

    // Pre-attention: apply AdaLN to both streams
    struct ggml_tensor * img_normed = dit_apply_adaln(ctx, *img, mod.shift1, mod.scale1,
                                                       block->norm1_img, norm_eps);
    struct ggml_tensor * txt_normed = dit_apply_adaln(ctx, *txt, mod.shift1, mod.scale1,
                                                       block->norm1_txt, norm_eps);

    // Concatenate img and txt for joint attention
    // concat along sequence dimension (dim 0 in GGML's layout)
    struct ggml_tensor * combined = ggml_concat(ctx, img_normed, txt_normed, 0);

    // Joint attention over concatenated sequence
    combined = dit_build_attention(ctx, combined, &block->attn, rope_freqs, num_heads, head_dim, scale, false, norm_eps, use_flash_attn);

    // Split back into img and txt
    int64_t img_len = (*img)->ne[0];
    int64_t txt_len = (*txt)->ne[0];
    int64_t hidden = combined->ne[1];
    int64_t batch = combined->ne[2];

    struct ggml_tensor * img_out = ggml_view_3d(ctx, combined, img_len, hidden, batch,
                                                 combined->nb[1], combined->nb[2], 0);
    struct ggml_tensor * txt_out = ggml_view_3d(ctx, combined, txt_len, hidden, batch,
                                                 combined->nb[1], combined->nb[2],
                                                 img_len * combined->nb[0]);

    // Gated residual connections for attention
    *img = dit_apply_gate(ctx, *img, img_out, mod.gate1);
    *txt = dit_apply_gate(ctx, *txt, txt_out, mod.gate1);

    // Pre-MLP: apply AdaLN to both streams
    img_normed = dit_apply_adaln(ctx, *img, mod.shift2, mod.scale2, block->norm2_img, norm_eps);
    txt_normed = dit_apply_adaln(ctx, *txt, mod.shift2, mod.scale2, block->norm2_txt, norm_eps);

    // Separate MLPs for img and txt
    struct ggml_tensor * img_mlp_out = dit_build_mlp(ctx, img_normed, &block->mlp_img);
    struct ggml_tensor * txt_mlp_out = dit_build_mlp(ctx, txt_normed, &block->mlp_txt);

    // Gated residual connections for MLP
    *img = dit_apply_gate(ctx, *img, img_mlp_out, mod.gate2);
    *txt = dit_apply_gate(ctx, *txt, txt_mlp_out, mod.gate2);
}

//
// Main graph building
//

struct ggml_tensor * llama_dit_build_graph(
    struct llama_dit_ctx * dit_ctx,
    struct ggml_context * ctx,
    struct ggml_cgraph * graph,
    struct ggml_tensor * latent,
    struct ggml_tensor * timestep,
    struct ggml_tensor * text_embed,
    struct ggml_tensor * pooled_embed,
    struct ggml_tensor * guidance
) {
    if (!dit_ctx || !ctx || !graph || !latent || !timestep || !text_embed) {
        return nullptr;
    }

    const auto & params = dit_ctx->params;
    int hidden_size = params.hidden_size;
    int num_heads = params.num_heads;
    int head_dim = params.head_dim;
    float norm_eps = params.norm_eps;
    bool qk_norm = params.qk_norm;

    // Debug: dump intermediate tensor stats to diagnose channel bias
    static const bool dit_stats_debug = (getenv("LLAMA_DEBUG_DIT_STATS") != nullptr);

    // Get batch size and input dimensions
    int64_t W, H, C, B;
    // Detect pre-patchified input: orig_latent_w/h are set by forward() when CPU patchification is used.
    // Cannot rely on ne[2]<=1 because batch>1 makes ne[2]=batch for 3D [D, N, batch] inputs.
    bool is_pre_patchified_input = (params.patch_size > 1 &&
                                    dit_ctx->orig_latent_w > 0 && dit_ctx->orig_latent_h > 0);

    if (is_pre_patchified_input) {
        // Input is pre-patchified [D, N] or [D, N, B] - recover original dimensions
        W = dit_ctx->orig_latent_w;
        H = dit_ctx->orig_latent_h;
        C = params.in_channels;
        B = (ggml_n_dims(latent) >= 3) ? latent->ne[2] : 1;
    } else {
        W = latent->ne[0];
        H = latent->ne[1];
        C = latent->ne[2];
        B = latent->ne[3];
        if (B == 1 && ggml_n_dims(latent) == 3) {
            latent = ggml_reshape_4d(ctx, latent, W, H, C, 1);
            B = 1;
        }
    }

    // Determine timestep embedding dimension from weight tensor
    // Some models (like Qwen-Image) use a smaller sinusoidal embedding (256) projected to hidden_size
    // PixArt-Sigma uses adaln_single.emb.timestep_embedder instead of time_embed
    int timestep_embed_dim = hidden_size;
    if (dit_ctx->time_embed.mlp1) {
        // mlp1 weight shape is [in_dim, out_dim] in GGML convention
        // The input dimension tells us what sinusoidal embedding size to use
        timestep_embed_dim = (int)dit_ctx->time_embed.mlp1->ne[0];
    } else if (dit_ctx->adaln_single.mlp1) {
        timestep_embed_dim = (int)dit_ctx->adaln_single.mlp1->ne[0];
    }

    // Timestep embedding
    // Flow matching models: pipeline passes sigma (0-1), need 1000x scaling to get [0,1000] for embedding
    //   FLUX: time_factor=1000, SD3: DiscreteFlowDenoiser sigma*1000, Qwen-Image: similar
    //   All result in the sinusoidal embedding seeing values in [0, 1000] range
    bool is_flow_match_sigma = (params.type == LLAMA_DIT_QWEN_IMAGE ||
                                params.type == LLAMA_DIT_QWEN_IMAGE_EDIT ||
                                params.type == LLAMA_DIT_QWEN_IMAGE_21 ||
                                params.type == LLAMA_DIT_FLUX_DEV ||
                                params.type == LLAMA_DIT_FLUX_SCHNELL ||
                                params.type == LLAMA_DIT_FLUX_KONTEXT ||
                                params.type == LLAMA_DIT_FLUX2_KLEIN ||
                                params.type == LLAMA_DIT_CHROMA ||
                                params.type == LLAMA_DIT_Z_IMAGE ||
                                params.type == LLAMA_DIT_KREA2 ||
                                params.type == LLAMA_DIT_WAN ||
                                params.type == LLAMA_DIT_HUNYUAN_VIDEO ||
                                params.type == LLAMA_DIT_LTX_VIDEO ||
                                params.type == LLAMA_DIT_LUMINA2 ||
                                params.type == LLAMA_DIT_MOCHI ||
                                params.type == LLAMA_DIT_SD3_MEDIUM ||
                                params.type == LLAMA_DIT_SD3_LARGE ||
                                params.type == LLAMA_DIT_SD35_MEDIUM ||
                                params.type == LLAMA_DIT_SD35_LARGE ||
                                params.type == LLAMA_DIT_SD35_LARGE_TURBO);
    float t_scale = is_flow_match_sigma ? 1000.0f : 1.0f;
    struct ggml_tensor * t_emb = llama_dit_timestep_embedding(ctx, timestep, timestep_embed_dim, t_scale);

    // Krea-2: cos-first sinusoid at t*1000 (ggml_timestep_embedding matches), then
    // linear_2(GELU_tanh(linear_1(...))) -- GELU, not the SiLU every other arch uses.
    const bool is_krea2 = (params.type == LLAMA_DIT_KREA2);

    // Apply timestep MLP
    if (dit_ctx->time_embed.mlp1) {
        t_emb = dit_linear(ctx, t_emb, dit_ctx->time_embed.mlp1, dit_ctx->time_embed.mlp1_bias, 1.0f, dit_ctx);
        t_emb = is_krea2 ? dit_gelu(ctx, t_emb) : dit_silu(ctx, t_emb);
        t_emb = dit_linear(ctx, t_emb, dit_ctx->time_embed.mlp2, dit_ctx->time_embed.mlp2_bias, 1.0f, dit_ctx);
    } else if (dit_ctx->adaln_single.mlp1) {
        // PixArt-Sigma: adaln_single.emb.timestep_embedder replaces time_embed
        t_emb = dit_linear(ctx, t_emb, dit_ctx->adaln_single.mlp1, dit_ctx->adaln_single.mlp1_bias);
        t_emb = dit_silu(ctx, t_emb);
        t_emb = dit_linear(ctx, t_emb, dit_ctx->adaln_single.mlp2, dit_ctx->adaln_single.mlp2_bias);
    }

    // Mark timestep embedding for debug
    if (dit_stats_debug) {
        ggml_set_name(t_emb, "dbg_t_emb");
        ggml_set_output(t_emb);
    }

    // Add guidance embedding (FLUX Dev only)
    if (params.guidance_embed && guidance && dit_ctx->guidance_embed.mlp1) {
        struct ggml_tensor * g_emb = llama_dit_timestep_embedding(ctx, guidance, params.guidance_embed_dim, t_scale);
        g_emb = dit_linear(ctx, g_emb, dit_ctx->guidance_embed.mlp1, dit_ctx->guidance_embed.mlp1_bias);
        g_emb = dit_silu(ctx, g_emb);
        g_emb = dit_linear(ctx, g_emb, dit_ctx->guidance_embed.mlp2, dit_ctx->guidance_embed.mlp2_bias);
        t_emb = ggml_add(ctx, t_emb, g_emb);
    }

    // Add pooled text embedding to timestep
    if (pooled_embed && dit_ctx->pooled_text_embed.mlp1) {
        // Qwen-Image: 2-layer MLP for pooled text embedding (SiLU activation between layers)
        struct ggml_tensor * p_emb = dit_linear(ctx, pooled_embed,
            dit_ctx->pooled_text_embed.mlp1, dit_ctx->pooled_text_embed.mlp1_bias);
        p_emb = dit_silu(ctx, p_emb);
        if (dit_ctx->pooled_text_embed.mlp2) {
            p_emb = dit_linear(ctx, p_emb,
                dit_ctx->pooled_text_embed.mlp2, dit_ctx->pooled_text_embed.mlp2_bias);
        }
        t_emb = ggml_add(ctx, t_emb, p_emb);
    } else if (pooled_embed && dit_ctx->pooled_embed_proj) {
        // FLUX/SD3: single linear projection for pooled text
        struct ggml_tensor * p_emb = dit_linear(ctx, pooled_embed,
            dit_ctx->pooled_embed_proj, dit_ctx->pooled_embed_proj_bias);
        t_emb = ggml_add(ctx, t_emb, p_emb);
    }

    // Chroma: add distilled guidance approximation to timestep embedding
    if (params.type == LLAMA_DIT_CHROMA && dit_ctx->chroma_approx.in_proj) {
        struct ggml_tensor * approx_out = dit_build_chroma_approx(
            ctx, t_emb, &dit_ctx->chroma_approx, norm_eps);
        if (approx_out) {
            t_emb = ggml_add(ctx, t_emb, approx_out);
        }
    }

    // Patch embedding: [W, H, C, B] -> [hidden_size, N, B]
    // Use conv2d with stride=patch_size to correctly extract spatial patches
    // and project them to hidden_size in one step.
    // A simple reshape doesn't work for patchification because it doesn't
    // correctly group 2D spatial patches - conv2d handles this natively.
    int p = params.patch_size;
    struct ggml_tensor * x;
    bool is_pre_patchified = is_pre_patchified_input;  // Set by forward() via orig_latent_w/h

    // Wan: patch_embedding weight may be >2D from Conv3d [W, H, T, out*in] or [hidden, in*T*H*W]
    // Reshape to 2D [in_features, hidden_size] for use as linear projection after patchification
    // in_features = in_channels * patch_size^2 (for Wan with temporal_patch=1)
    struct ggml_tensor * patch_proj_w = dit_ctx->patch_embed.proj;
    if (patch_proj_w && ggml_n_dims(patch_proj_w) > 2) {
        int64_t total = ggml_nelements(patch_proj_w);
        int64_t in_features = (int64_t)params.in_channels * p * p;
        int64_t out_features = total / in_features;
        patch_proj_w = ggml_reshape_2d(ctx, patch_proj_w, in_features, out_features);
    }

    if (is_pre_patchified && patch_proj_w) {
        // Input is already patchified on CPU: [D, N] or [D, N, 1]
        // Just apply the linear projection: x = latent * W + bias
        x = dit_linear(ctx, latent, patch_proj_w, dit_ctx->patch_embed.proj_bias, 1.0f, dit_ctx);
        // x is now [hidden_size, N] or [hidden_size, N, 1]
    } else if (patch_proj_w && p > 1) {
        // Conv2d-based patch embedding for non-pre-patchified input
        // Fallback: patchify on CPU then apply linear
        x = llama_dit_patchify(dit_ctx, ctx, latent);
        x = dit_linear(ctx, x, patch_proj_w, dit_ctx->patch_embed.proj_bias, 1.0f, dit_ctx);
    } else {
        // Fallback for patch_size=1 or no projection
        x = llama_dit_patchify(dit_ctx, ctx, latent);
        if (patch_proj_w) {
            x = dit_linear(ctx, x, patch_proj_w, dit_ctx->patch_embed.proj_bias, 1.0f, dit_ctx);
        }
    }

    // Add learned position embedding (SD3: learned 2D PE added after patch embed)
    // PixArt handles pos_embed in its own branch, so skip it here
    if (dit_ctx->pos_embed && params.type != LLAMA_DIT_PIXART_SIGMA &&
        params.type != LLAMA_DIT_PIXART_ALPHA &&
        params.type != LLAMA_DIT_OPENSORA &&
        params.type != LLAMA_DIT_LATTE) {
        struct ggml_tensor * pe = dit_ctx->pos_embed;
        if (pe->type != GGML_TYPE_F32) {
            pe = ggml_cast(ctx, pe, GGML_TYPE_F32);
        }
        int64_t num_patches = x->ne[1];
        int64_t max_patches = pe->ne[1];

        bool pe_is_sd3 = (params.type == LLAMA_DIT_SD3_MEDIUM ||
                          params.type == LLAMA_DIT_SD3_LARGE ||
                          params.type == LLAMA_DIT_SD35_MEDIUM ||
                          params.type == LLAMA_DIT_SD35_LARGE ||
                          params.type == LLAMA_DIT_SD35_LARGE_TURBO);
        if ((params.type == LLAMA_DIT_AURAFLOW || pe_is_sd3) && num_patches < max_patches) {
            // AuraFlow/SD3/SD3.5: 2D center-crop from learned PE grid
            int64_t grid_size = (int64_t)sqrt((double)max_patches);
            int64_t pW = W / p;
            int64_t pH = H / p;
            // Center crop: all implementations (Stability AI, diffusers, sd.cpp) use center crop
            int64_t offset_w = (grid_size - pW) / 2;
            int64_t offset_h = (grid_size - pH) / 2;

            // Reshape PE to [hidden, grid_w, grid_h] for 2D indexing
            struct ggml_tensor * pe_3d = ggml_reshape_3d(ctx, pe, pe->ne[0], grid_size, grid_size);

            // View the 2D crop: [hidden, pW, pH]
            struct ggml_tensor * pe_crop = ggml_view_3d(ctx, pe_3d,
                pe->ne[0], pW, pH,
                pe_3d->nb[1], pe_3d->nb[2],
                (offset_h * grid_size + offset_w) * pe_3d->nb[1]);

            // Make contiguous and reshape to [hidden, num_patches]
            pe_crop = ggml_cont(ctx, pe_crop);
            pe_crop = ggml_reshape_2d(ctx, pe_crop, pe->ne[0], num_patches);
            x = ggml_add(ctx, x, pe_crop);
        } else if (num_patches <= max_patches) {
            struct ggml_tensor * pe_crop = ggml_view_2d(ctx, pe,
                pe->ne[0], num_patches, pe->nb[1], 0);
            pe_crop = ggml_cont(ctx, pe_crop);
            x = ggml_add(ctx, x, pe_crop);
        }
    }

    // Mark patch embedding output for debug
    if (dit_stats_debug) {
        ggml_set_name(x, "dbg_after_patch_embed");
        ggml_set_output(x);
    }

    // ── Krea-2 in-context reference tokens ──────────────────────────────────
    // The references are CLEAN latents patchified on the CPU exactly like the
    // target (llama_dit_krea2_set_references), fed in as one graph INPUT
    // and pushed through the SAME img_in projection -- the node does the same:
    // `src_imgs = [m.first(rearrange(s_, ...)) for s_ in srcs]`. They are then
    // concatenated AHEAD of the target so the stream reads
    // [ text | ref_1..ref_N | target ]; everything downstream (RoPE table size,
    // the joint key-padding bias length, the block stack) picks the longer
    // sequence up from x->ne[1] on its own. dit_build_krea2_stream drops the
    // reference rows again before the final layer.
    int64_t krea2_n_ref_tokens = 0;
    if (is_krea2 && dit_ctx->krea2_ref_ntok > 0) {
        if (!patch_proj_w) {
            fprintf(stderr, "%s: krea2 references are installed but img_in is missing -- refusing\n", __func__);
            return nullptr;
        }
        if (ggml_n_dims(x) >= 3 && x->ne[2] > 1) {
            fprintf(stderr, "%s: krea2 references are not supported with a batched forward "
                "(batch=%lld); run cond and uncond as separate forwards\n", __func__, (long long)x->ne[2]);
            return nullptr;
        }
        krea2_n_ref_tokens = dit_ctx->krea2_ref_ntok;
        struct ggml_tensor * ref_patches = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,
            (int64_t)params.in_channels * p * p, krea2_n_ref_tokens);
        ggml_set_name(ref_patches, "krea2_ref_patches");
        ggml_set_input(ref_patches);

        struct ggml_tensor * ref_x = dit_linear(ctx, ref_patches, patch_proj_w,
                                                dit_ctx->patch_embed.proj_bias, 1.0f, dit_ctx);
        struct ggml_tensor * ref_4d = ggml_reshape_4d(ctx, ref_x, hidden_size, krea2_n_ref_tokens, 1, 1);
        struct ggml_tensor * tgt_4d = ggml_reshape_4d(ctx, x, hidden_size, x->ne[1], 1, 1);
        x = ggml_concat(ctx, ref_4d, tgt_4d, 1);
        x = ggml_reshape_2d(ctx, x, hidden_size, krea2_n_ref_tokens + tgt_4d->ne[1]);
    }

    // Prepare text embeddings
    struct ggml_tensor * txt = (struct ggml_tensor *)text_embed;

    // Apply text normalization before projection if available (RMSNorm on VLM embeddings)
    // txt_norm.weight has shape [text_encoder_dim] (e.g. 3584 for Qwen2.5-VL)
    // This normalizes VLM output before projecting to DiT hidden_size via txt_in
    if (dit_ctx->text_embed.norm) {
        struct ggml_tensor * txt_norm_w = dit_ctx->text_embed.norm;
        if (txt_norm_w->type != GGML_TYPE_F32) {
            txt_norm_w = ggml_cast(ctx, txt_norm_w, GGML_TYPE_F32);
        }
        txt = ggml_rms_norm(ctx, txt, norm_eps);
        txt = ggml_mul(ctx, txt, dit_ensure_f32(ctx, txt_norm_w));
    }

    // Qwen-Image-2.1 has a dedicated text projection below (zero-centred
    // RMSNorm -> in_layer -> GELU -> out_layer).  Do not run the generic
    // text projection first.
    if (dit_ctx->text_embed.proj && params.type != LLAMA_DIT_QWEN_IMAGE_21) {
        struct ggml_tensor * txt_projected = dit_mm(ctx, dit_ctx, dit_ctx->text_embed.proj, txt);
        if (dit_ctx->text_embed.proj_bias) {
            txt = ggml_add(ctx, txt_projected, dit_ensure_f32(ctx, dit_ctx->text_embed.proj_bias));
        } else {
            txt = txt_projected;
        }

        // Second text embedding layer (Wan: text_embedding.0 → GELU(tanh) → text_embedding.2)
        if (dit_ctx->text_embed.proj2) {
            txt = dit_gelu(ctx, txt);
            txt_projected = dit_mm(ctx, dit_ctx, dit_ctx->text_embed.proj2, txt);
            if (dit_ctx->text_embed.proj2_bias) {
                txt = ggml_add(ctx, txt_projected, dit_ensure_f32(ctx, dit_ctx->text_embed.proj2_bias));
            } else {
                txt = txt_projected;
            }
        }
    }

    // Debug: mark context embedder output for dumping
    if (dit_ctx->text_embed.proj && dit_stats_debug) {
        ggml_set_name(txt, "dbg_context_embed_out");
        ggml_set_output(txt);
    }

    // HunyuanVideo: apply token refiner to convert causal MLLM text to bidirectional
    if (params.type == LLAMA_DIT_HUNYUAN_VIDEO && !dit_ctx->token_refiner.blocks.empty()) {
        txt = dit_build_token_refiner(ctx, txt, t_emb, &dit_ctx->token_refiner,
            num_heads, head_dim, hidden_size, norm_eps, dit_ctx->use_flash_attn);
    }

    // Model type flags for architecture-specific dispatch
    dit_rope_tensors qwen_rope = {};
    bool is_qwen21 = params.type == LLAMA_DIT_QWEN_IMAGE_21;
    bool is_qwen = (params.type == LLAMA_DIT_QWEN_IMAGE ||
                    params.type == LLAMA_DIT_QWEN_IMAGE_EDIT);
    bool is_wan = (params.type == LLAMA_DIT_WAN);
    bool is_pixart = (params.type == LLAMA_DIT_PIXART_SIGMA ||
                      params.type == LLAMA_DIT_PIXART_ALPHA);
    bool is_latte = (params.type == LLAMA_DIT_LATTE);
    bool is_opensora = (params.type == LLAMA_DIT_OPENSORA);
    bool is_sd3 = (params.type == LLAMA_DIT_SD3_MEDIUM ||
                   params.type == LLAMA_DIT_SD3_LARGE ||
                   params.type == LLAMA_DIT_SD35_MEDIUM ||
                   params.type == LLAMA_DIT_SD35_LARGE ||
                   params.type == LLAMA_DIT_SD35_LARGE_TURBO);
    bool is_hunyuan = (params.type == LLAMA_DIT_HUNYUAN_VIDEO);
    bool is_hunyuan_dit = (params.type == LLAMA_DIT_HUNYUAN_DIT);
    bool is_ltx_video = (params.type == LLAMA_DIT_LTX_VIDEO);
    bool is_lumina2 = (params.type == LLAMA_DIT_LUMINA2);
    bool is_mochi = (params.type == LLAMA_DIT_MOCHI);
    bool is_sana = (params.type == LLAMA_DIT_SANA);
    bool is_auraflow = (params.type == LLAMA_DIT_AURAFLOW);
    bool is_z_image_rope = (params.type == LLAMA_DIT_Z_IMAGE);
    bool is_klein = (params.type == LLAMA_DIT_FLUX2_KLEIN);
    bool needs_3d_rope = (is_qwen || is_qwen21 || is_wan || is_hunyuan || is_hunyuan_dit || is_ltx_video || is_lumina2 || is_mochi || is_z_image_rope || is_klein || is_krea2) && params.use_rope;

    // Create RoPE frequencies if using 1D position-index RoPE (not for models using native cos/sin tables)
    struct ggml_tensor * rope_freqs = nullptr;
    if (params.use_rope && !needs_3d_rope) {
        // Create position indices for RoPE (used by SD3, not FLUX/Klein/Qwen-Image)
        int64_t seq_len = x->ne[1];  // sequence length is dim 1 for [hidden, seq, batch]
        rope_freqs = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, seq_len);
    }
    if (needs_3d_rope) {
        int64_t img_seq = x->ne[1];   // image sequence length (patches)
        int64_t txt_seq = is_qwen21 ? dit_ctx->qwen21_layout.prefix_len : txt->ne[1];
        int64_t half_dim = head_dim / 2; // 64

        if (is_mochi) {
            // Mochi: per-head learned RoPE — cos/sin shape [half_dim * num_heads, img_seq]
            int64_t rope_dim = half_dim * num_heads;
            qwen_rope.img_cos = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rope_dim, img_seq);
            ggml_set_name(qwen_rope.img_cos, "rope_img_cos");
            ggml_set_input(qwen_rope.img_cos);

            qwen_rope.img_sin = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rope_dim, img_seq);
            ggml_set_name(qwen_rope.img_sin, "rope_img_sin");
            ggml_set_input(qwen_rope.img_sin);
        } else {
            qwen_rope.img_cos = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, half_dim, img_seq);
            ggml_set_name(qwen_rope.img_cos, "rope_img_cos");
            ggml_set_input(qwen_rope.img_cos);

            qwen_rope.img_sin = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, half_dim, img_seq);
            ggml_set_name(qwen_rope.img_sin, "rope_img_sin");
            ggml_set_input(qwen_rope.img_sin);
        }

        // Text RoPE needed for joint attention models (Qwen-Image, Lumina2, Z-Image, Klein)
        // Wan uses cross-attention for text, so text tokens don't need RoPE
        if (is_qwen || is_qwen21 || is_lumina2 || is_z_image_rope || is_klein || is_krea2) {
            qwen_rope.txt_cos = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, half_dim, txt_seq);
            ggml_set_name(qwen_rope.txt_cos, "rope_txt_cos");
            ggml_set_input(qwen_rope.txt_cos);

            qwen_rope.txt_sin = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, half_dim, txt_seq);
            ggml_set_name(qwen_rope.txt_sin, "rope_txt_sin");
            ggml_set_input(qwen_rope.txt_sin);
        }
    }

    // AuraFlow: prepend register tokens to text sequence
    if (is_auraflow && dit_ctx->register_tokens) {
        struct ggml_tensor * reg = dit_ctx->register_tokens;
        if (reg->type != GGML_TYPE_F32) {
            reg = ggml_cast(ctx, reg, GGML_TYPE_F32);
        }
        // register_tokens: [hidden, 8] → broadcast to batch if needed
        int64_t batch_sz = (ggml_n_dims(txt) >= 3) ? txt->ne[2] : 1;
        if (batch_sz > 1) {
            reg = ggml_repeat(ctx, reg,
                ggml_new_tensor_3d(ctx, GGML_TYPE_F32, reg->ne[0], reg->ne[1], batch_sz));
        }
        // Prepend: [hidden, 8+txt_seq, batch]
        txt = ggml_concat(ctx, reg, txt, 1);
    }

    // Process through transformer blocks
    bool is_z_image = (params.type == LLAMA_DIT_Z_IMAGE);

    if (is_qwen21) {
        timestep = dit_qwen21_tag(ctx, timestep, 0, "timestep_in");
        // Text projection: zero-centred RMSNorm (stored weight + 1), linear, GELU-tanh, linear.
        struct ggml_tensor * tw = dit_ctx->qwen21_embed.text_norm;
        if (!tw || !dit_ctx->qwen21_embed.text_in || !dit_ctx->qwen21_embed.text_out ||
            !dit_ctx->qwen21_embed.modulation || dit_ctx->qwen21_blocks.empty()) {
            fprintf(stderr, "%s: incomplete Qwen-Image-2.1 tensor set\n", __func__);
            return nullptr;
        }
        if (tw->type != GGML_TYPE_F32) tw = ggml_cast(ctx, tw, GGML_TYPE_F32);
        txt = ggml_rms_norm(ctx, txt, norm_eps);
        txt = ggml_add(ctx, txt, ggml_mul(ctx, txt, tw));
        txt = dit_linear(ctx, txt, dit_ctx->qwen21_embed.text_in, nullptr);
        txt = dit_gelu(ctx, txt);
        txt = dit_linear(ctx, txt, dit_ctx->qwen21_embed.text_out, nullptr);
        txt = dit_qwen21_tag(ctx, txt, 0, "txt_in");

        const int64_t prefix_len = dit_ctx->qwen21_layout.prefix_len;
        const int64_t target_len = x->ne[1];
        if (!dit_ctx->qwen21_refs.empty()) {
            auto * ref = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, dit_ctx->qwen21_refs.size() / 64);
            ggml_set_name(ref, "qwen21_reference_latents"); ggml_set_input(ref);
            auto * projected = dit_linear(ctx, ref, dit_ctx->patch_embed.proj, dit_ctx->patch_embed.proj_bias);
            auto * rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, prefix_len);
            ggml_set_name(rows, "qwen21_joint_rows"); ggml_set_input(rows);
            txt = ggml_get_rows(ctx, ggml_concat(ctx, txt, projected, 1), rows);
        }
        struct ggml_tensor * joint = ggml_concat(ctx, txt, x, 1);
        joint = dit_qwen21_tag(ctx, joint, 0, "joint_in");
        const int64_t total = joint->ne[1];
        struct ggml_tensor * joint_cos = ggml_concat(ctx, qwen_rope.txt_cos, qwen_rope.img_cos, 1);
        struct ggml_tensor * joint_sin = ggml_concat(ctx, qwen_rope.txt_sin, qwen_rope.img_sin, 1);

        // Qwen-Image-2.1 embeds both t and an independent zero timestep, then
        // applies the timestep MLP and an additional SiLU.  A real t=0
        // sinusoidal embedding is required here: multiplying t's embedding by
        // zero would erase the cosine half (which is one at t=0) and corrupt
        // the fixed text-prefix conditioning in every transformer block.
        struct ggml_tensor * t_raw = llama_dit_timestep_embedding(
            ctx, timestep, timestep_embed_dim, t_scale);
        t_raw = dit_qwen21_tag(ctx, t_raw, 0, "t_raw");
        struct ggml_tensor * zero_timestep = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        // A graph tensor's data is only valid after the backend allocates the
        // compute buffer, so the scalar must be a named graph input filled by
        // the forward pass -- exactly like the block-causal mask.
        ggml_set_name(zero_timestep, "qwen21_zero_timestep");
        ggml_set_input(zero_timestep);
        struct ggml_tensor * zero_raw = llama_dit_timestep_embedding(
            ctx, zero_timestep, timestep_embed_dim, t_scale);
        zero_raw = dit_qwen21_tag(ctx, zero_raw, 0, "zero_raw");
        struct ggml_tensor * time2 = ggml_concat(ctx, t_raw, zero_raw, 1);
        time2 = dit_linear(ctx, time2, dit_ctx->time_embed.mlp1,
                           dit_ctx->time_embed.mlp1_bias);
        time2 = dit_silu(ctx, time2);
        time2 = dit_linear(ctx, time2, dit_ctx->time_embed.mlp2,
                           dit_ctx->time_embed.mlp2_bias);
        // The reference chain is temb = mlp2(silu(mlp1(raw))) with post_act
        // disabled, then mod = Linear_modulation(SiLU(temb)) -- the modulation
        // Linear is preceded by its own SiLU (nn.Sequential(nn.SiLU(),
        // Linear)).  The earlier code had the SiLU after mlp2 instead.
        time2 = dit_qwen21_tag(ctx, time2, 0, "time2");
        struct ggml_tensor * mod = dit_linear(ctx, dit_silu(ctx, time2),
            dit_ctx->qwen21_embed.modulation, nullptr);

        struct ggml_tensor * mask = nullptr;
        struct ggml_tensor * fa_mask = nullptr;
        if (dit_ctx->use_flash_attn) {
            fa_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, total, total, 1, 1);
            ggml_set_name(fa_mask, "qwen21_fa_mask");
            ggml_set_input(fa_mask);
        } else {
            mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, total, total);
            ggml_set_name(mask, "qwen21_block_causal_mask");
            ggml_set_input(mask);
        }
        {
            const int q21_max_blocks = [&] {
                const char * s = getenv("LLAMA_QWEN21_MAX_BLOCKS");
                return s ? atoi(s) : (int)dit_ctx->qwen21_blocks.size();
            }();
            int count = 0;
            for (const auto & b : dit_ctx->qwen21_blocks) {
                if (count++ >= q21_max_blocks) break;
                joint = dit_build_qwen21_block(ctx, joint, &b, mod, joint_cos, joint_sin,
                    num_heads, head_dim, prefix_len, norm_eps, mask, fa_mask,
                    dit_ctx->use_flash_attn, nullptr);
            }
        }
        // Only target latents become the denoiser output.
        x = ggml_cont(ctx, ggml_view_2d(ctx, joint, hidden_size, target_len, joint->nb[1], prefix_len * joint->nb[1]));
        // `time2[:, 0]` is the same t branch used by the reference final AdaLN.
        struct ggml_tensor * time_t = ggml_view_2d(ctx, time2, hidden_size, 1, time2->nb[1], 0);
        struct ggml_tensor * scale = dit_linear(ctx, dit_silu(ctx, time_t), dit_ctx->qwen21_embed.final_scale, nullptr);
        x = ggml_norm(ctx, x, norm_eps);
        x = ggml_add(ctx, x, ggml_mul(ctx, x, ggml_reshape_2d(ctx, scale, hidden_size, 1)));
        x = dit_linear(ctx, x, dit_ctx->output.proj, dit_ctx->output.proj_bias);
    } else if (is_krea2) {
        // Krea-2-Turbo: single-stream MMDiT. `x` is already img_in(patchified latent)
        // and `txt` is already txtmlp(refined text) -- both applied by the shared
        // patch-embed / text-embed path above. Everything Krea-2-specific (shared
        // time modulation, [text || image] concat, 28 blocks, text drop, final AdaLN
        // + projection) lives in dit_build_krea2_stream. FA is off for this arch.
        int num_kv = params.num_kv_heads > 0 ? params.num_kv_heads : num_heads;

        // Joint RoPE over the FULL sequence, TEXT FIRST (text rows are the identity
        // rotation; the tables are filled by dit_compute_krea2_rope in forward()).
        struct ggml_tensor * joint_cos = nullptr;
        struct ggml_tensor * joint_sin = nullptr;
        if (qwen_rope.img_cos && qwen_rope.txt_cos) {
            joint_cos = ggml_concat(ctx, qwen_rope.txt_cos, qwen_rope.img_cos, 1);
            joint_sin = ggml_concat(ctx, qwen_rope.txt_sin, qwen_rope.img_sin, 1);
        }

        dit_krea2_head head = {};
        head.t_mod        = dit_ctx->output.adaln.silu_linear;       // tproj.1.weight
        head.t_mod_bias   = dit_ctx->output.adaln.silu_linear_bias;  // tproj.1.bias
        head.final_norm   = dit_ctx->output.norm;                    // last.norm.scale
        head.final_table  = dit_ctx->output_scale_shift_table;       // last.modulation.lin
        head.final_proj   = dit_ctx->output.proj;                    // last.linear.weight
        head.final_proj_b = dit_ctx->output.proj_bias;               // last.linear.bias

        // Joint key-padding bias over [text || image]: padded TEXT keys are masked
        // for every query, image keys never are. Mirrors
        //   attention_mask = cat([encoder_attention_mask, image_ones])[:, None, None, :]
        // in Krea2Transformer2DModel.forward. Filled in llama_dit_forward.
        //
        // A mask that does not line up with the text stream is REFUSED, not
        // dropped: silently building the graph without it would leave the PAD
        // tokens as live keys everywhere, which renders plausible-looking but
        // wrong output -- the exact failure mode this mask exists to prevent.
        struct ggml_tensor * krea2_bias = nullptr;
        if (!dit_ctx->krea2_text_mask.empty()) {
            const int64_t mask_len = (int64_t)dit_ctx->krea2_text_mask.size();
            if (!txt) {
                fprintf(stderr, "%s: krea2 text key-padding mask of %lld entries installed but "
                    "this forward has no text stream -- refusing\n", __func__, (long long)mask_len);
                return nullptr;
            }
            if (mask_len != txt->ne[1]) {
                fprintf(stderr, "%s: krea2 text key-padding mask has %lld entries but the text "
                    "stream is %lld tokens -- refusing (PAD keys would stay live)\n",
                    __func__, (long long)mask_len, (long long)txt->ne[1]);
                return nullptr;
            }
            krea2_bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, txt->ne[1] + x->ne[1]);
            ggml_set_name(krea2_bias, "krea2_attn_bias");
            ggml_set_input(krea2_bias);
        }

        int krea2_blocks = std::min(params.num_mmdit_blocks, (int)dit_ctx->krea2_layers.size());
        {
            const char * env_max = getenv("LLAMA_MAX_BLOCKS");
            if (env_max) {
                int m = atoi(env_max);
                if (m < 0) m = 0;
                if (m < krea2_blocks) {
                    // Debug-only truncation: this is read in the production graph
                    // builder, so say so ONCE rather than silently rendering with
                    // a partial stack.
                    static bool warned = false;
                    if (!warned) {
                        warned = true;
                        fprintf(stderr,
                            "%s: WARNING: LLAMA_MAX_BLOCKS=%s truncates the Krea-2 "
                            "block stack from %d to %d -- output will NOT match the model\n",
                            __func__, env_max, krea2_blocks, m);
                    }
                    krea2_blocks = m;
                }
            }
        }

        // HONOUR THE RESOLVED FLAG, DO NOT RE-DECIDE HERE.
        //
        // This was a literal `false`, which made LLAMA_FORCE_FLASH_ATTN
        // (and llama_dit_resolve_flash_attn, and the whole per-arch FA
        // policy) inert for krea2: the load-time log said "flash attention
        // FORCED ON for krea2" while the graph was built with FA off, and the
        // forced render came out BIT-IDENTICAL to the unforced one -- which
        // reads like a passing FA test and is actually proof the flag never
        // arrived. The arch gate lives in llama_dit_arch_disables_flash_attn
        // and already resolves krea2 to false unless FORCE is set, so passing
        // the resolved value keeps the shipped default (FA off) unchanged.
        //
        // The key-padding bias is a separate, harder constraint:
        // ggml_flash_attn_ext cannot take a bias broadcast over the query axis,
        // so dit_build_krea2_block falls back to the manual path whenever one is
        // present (see `use_flash_attn && !attn_bias` there). Say so once rather
        // than let a second silent no-op look like a measurement.
        if (dit_ctx->use_flash_attn && krea2_bias) {
            static bool warned_fa_bias = false;
            if (!warned_fa_bias) {
                warned_fa_bias = true;
                fprintf(stderr,
                    "%s: krea2 flash attention is enabled but this forward carries a text "
                    "key-padding mask; ggml_flash_attn_ext cannot express a query-broadcast "
                    "bias, so attention runs on the manual path\n", __func__);
            }
        }

        x = dit_build_krea2_stream(ctx, x, txt, t_emb, &head,
            dit_ctx->krea2_layers.data(), krea2_blocks,
            joint_cos, joint_sin,
            num_heads, num_kv, head_dim, hidden_size, norm_eps,
            dit_ctx->use_flash_attn, krea2_bias, krea2_n_ref_tokens, dit_ctx);
        if (!x) {
            fprintf(stderr, "%s: krea2 stream build failed\n", __func__);
            return nullptr;
        }
    } else if (is_z_image) {
        // Z-Image S3-DiT (Lumina-Image 2.0 compatible): refine -> concatenate -> joint layers -> split -> final
        // Uses Lumina2 block infrastructure with fused QKV support
        int num_kv = params.num_kv_heads > 0 ? params.num_kv_heads : num_heads;  // MHA for Z-Image

        // Z-Image: NO proportional attention scale (diffusers reference doesn't use it)
        // Lumina2 uses sqrt(log(seq_len, 256)) but Z-Image uses standard 1/sqrt(head_dim)
        int64_t total_seq = x->ne[1] + txt->ne[1];
        float prop_scale = 1.0f;  // disabled for Z-Image

        // Build RoPE tables for text, image, and joint sequences
        // (qwen_rope is populated by the needs_3d_rope block above)
        struct ggml_tensor * joint_cos = nullptr;
        struct ggml_tensor * joint_sin = nullptr;
        if (qwen_rope.img_cos && qwen_rope.txt_cos) {
            // Concatenate image + text RoPE for joint blocks
            // Z-Image sequence order: [image_patches, caption_tokens] (NOT [caption, image])
            joint_cos = ggml_concat(ctx, qwen_rope.img_cos, qwen_rope.txt_cos, 1);
            joint_sin = ggml_concat(ctx, qwen_rope.img_sin, qwen_rope.txt_sin, 1);
        }

        // Apply caption embedder to text (RMSNorm + Linear)
        // With penultimate layer capture, Z-Image text encoder output is pre-RMSNorm
        // (hidden_states[-2], no output_norm), so cap_embedder.0 RMSNorm is needed.
        if (dit_ctx->z_embed.cap_norm) {
            struct ggml_tensor * cap_norm_w = dit_ctx->z_embed.cap_norm;
            if (cap_norm_w->type != GGML_TYPE_F32) {
                cap_norm_w = ggml_cast(ctx, cap_norm_w, GGML_TYPE_F32);
            }
            txt = ggml_rms_norm(ctx, txt, norm_eps);
            txt = ggml_mul(ctx, txt, cap_norm_w);
        }
        if (dit_ctx->z_embed.cap_proj) {
            txt = dit_linear(ctx, txt, dit_ctx->z_embed.cap_proj, dit_ctx->z_embed.cap_proj_bias);
        }

        // Debug: mark intermediate tensors for capture
        bool z_debug = dit_debug || dit_stats_debug;
        if (z_debug) {
            ggml_set_name(txt, "zdbg_after_cap_embed");
            ggml_set_output(txt);
            ggml_set_name(x, "zdbg_after_patch_embed");
            ggml_set_output(x);
            ggml_set_name(t_emb, "zdbg_t_emb");
            ggml_set_output(t_emb);
        }

        // Stage 1: Context refiner blocks (text only, no modulation, no RoPE)
        for (int i = 0; i < (int)dit_ctx->lumina2_context_refiner.size(); i++) {
            txt = dit_build_lumina2_block(ctx, txt, nullptr, &dit_ctx->lumina2_context_refiner[i],
                qwen_rope.txt_cos, qwen_rope.txt_sin,
                num_heads, num_kv, head_dim, hidden_size, norm_eps, prop_scale,
                dit_ctx->use_flash_attn, false);  // Z-Image: no SiLU in block adaLN
        }

        if (z_debug) {
            ggml_set_name(txt, "zdbg_after_ctx_refiner");
            ggml_set_output(txt);
        }

        // Stage 2: Noise refiner blocks (image only, with modulation)
        for (int i = 0; i < (int)dit_ctx->lumina2_noise_refiner.size(); i++) {
            x = dit_build_lumina2_block(ctx, x, t_emb, &dit_ctx->lumina2_noise_refiner[i],
                qwen_rope.img_cos, qwen_rope.img_sin,
                num_heads, num_kv, head_dim, hidden_size, norm_eps, prop_scale,
                dit_ctx->use_flash_attn, false);  // Z-Image: no SiLU in block adaLN
        }

        if (z_debug) {
            ggml_set_name(x, "zdbg_after_noise_refiner");
            ggml_set_output(x);
        }

        // Concatenate image + text for joint processing: [hidden, img_seq+txt_seq]
        // Z-Image sequence order: [image_patches, caption_tokens] (matches reference pipeline)
        int64_t txt_seq = txt->ne[1];
        int64_t img_seq = x->ne[1];
        {
            struct ggml_tensor * x_4d = ggml_reshape_4d(ctx, x, hidden_size, img_seq, 1, 1);
            struct ggml_tensor * txt_4d = ggml_reshape_4d(ctx, txt, hidden_size, txt_seq, 1, 1);
            x = ggml_concat(ctx, x_4d, txt_4d, 1);
            x = ggml_reshape_2d(ctx, x, hidden_size, img_seq + txt_seq);
        }

        // Stage 3: Main joint layers (text+image together, with modulation)
        int z_max_blocks = params.num_mmdit_blocks;
        {
            const char * env_max = getenv("LLAMA_MAX_BLOCKS");
            if (env_max) {
                z_max_blocks = atoi(env_max);
                if (z_max_blocks < 0) z_max_blocks = 0;
                if (z_max_blocks > params.num_mmdit_blocks) z_max_blocks = params.num_mmdit_blocks;
            }
        }
        for (int i = 0; i < z_max_blocks; i++) {
            // Skip-Layer Guidance
            bool skip_this = false;
            for (int s = 0; s < params.n_skip_layers; s++) {
                if (params.skip_layers && params.skip_layers[s] == i) {
                    skip_this = true;
                    break;
                }
            }
            if (skip_this) { continue; }

            if (i < (int)dit_ctx->lumina2_layers.size()) {
                x = dit_build_lumina2_block(ctx, x, t_emb, &dit_ctx->lumina2_layers[i],
                    joint_cos, joint_sin,
                    num_heads, num_kv, head_dim, hidden_size, norm_eps, prop_scale,
                    dit_ctx->use_flash_attn, false);  // Z-Image: no SiLU in block adaLN
            }
            if (z_debug && (i == 0 || i == z_max_blocks - 1)) {
                char dbg_name[64];
                snprintf(dbg_name, sizeof(dbg_name), "zdbg_after_block_%d", i);
                ggml_set_name(x, dbg_name);
                ggml_set_output(x);
            }
        }

        // Extract only image tokens (first img_seq tokens in [image, caption] order)
        {
            x = ggml_view_2d(ctx, x, hidden_size, img_seq,
                x->nb[1], 0);
            x = ggml_cont(ctx, x);
        }

        if (z_debug) {
            ggml_set_name(x, "zdbg_after_extract_img");
            ggml_set_output(x);
        }

        // Z-Image final layer: LayerNorm + AdaLN scale + Linear projection
        // adaLN_modulation outputs [hidden_size] (scale only, no shift)
        // Reference: scale = 1.0 + adaLN_modulation(SiLU(c)); x = norm(x) * scale
        if (dit_ctx->output.adaln.silu_linear) {
            struct ggml_tensor * final_scale = dit_silu(ctx, t_emb);
            final_scale = dit_linear(ctx, final_scale,
                dit_ctx->output.adaln.silu_linear, dit_ctx->output.adaln.silu_linear_bias);

            if (z_debug) {
                ggml_set_name(final_scale, "zdbg_final_adaln_scale");
                ggml_set_output(final_scale);
            }

            struct ggml_tensor * sc = ggml_reshape_2d(ctx, final_scale, hidden_size, 1);

            // x = norm(x) * (1 + scale)
            x = ggml_norm(ctx, x, 1e-6f);

            if (z_debug) {
                ggml_set_name(x, "zdbg_after_final_norm");
                ggml_set_output(x);
            }

            x = ggml_add(ctx, x, ggml_mul(ctx, x, sc));
        }

        // Final linear projection
        if (dit_ctx->output.proj) {
            x = dit_linear(ctx, x, dit_ctx->output.proj, dit_ctx->output.proj_bias);
        }

        if (z_debug) {
            ggml_set_name(x, "zdbg_after_final_proj");
            ggml_set_output(x);
        }

        // Negate output: Z-Image uses reversed time convention (t=0=noise, t=1=clean)
        // so model velocity points data→noise in sigma-space. The flow matching scheduler
        // expects velocity = noise-data (standard: sigma 1→0). Both diffusers Lumina2Pipeline
        // and official Z-Image pipeline negate: noise_pred = -noise_pred before scheduler.step()
        x = ggml_neg(ctx, x);
    } else if (params.num_double_blocks > 0) {
        // FLUX/Chroma architecture: double blocks then single blocks
        int max_blocks = params.num_double_blocks;
        {
            const char * env_max = getenv("LLAMA_MAX_BLOCKS");
            if (env_max) {
                max_blocks = atoi(env_max);
                if (max_blocks < 0) max_blocks = 0;
                if (max_blocks > params.num_double_blocks) max_blocks = params.num_double_blocks;
                fprintf(stderr, "%s: limiting to %d/%d double blocks\n", __func__, max_blocks, params.num_double_blocks);
            }
        }
        for (int i = 0; i < max_blocks; i++) {
            // Skip-Layer Guidance: skip block if its index is in the skip list
            bool skip_this = false;
            for (int s = 0; s < params.n_skip_layers; s++) {
                if (params.skip_layers && params.skip_layers[s] == i) {
                    skip_this = true;
                    break;
                }
            }
            if (skip_this) { continue; }

            if (i < (int)dit_ctx->double_blocks.size()) {
                if (is_auraflow) {
                    // AuraFlow joint block: LayerNorm QK norm, SwiGLU FFN, AuraFlow residual, no RoPE
                    dit_build_auraflow_joint_block(ctx, &x, &txt, t_emb, &dit_ctx->double_blocks[i],
                        num_heads, head_dim, hidden_size, norm_eps, dit_ctx->use_flash_attn);
                } else if (is_hunyuan || is_sd3 || is_klein) {
                    // Joint attention: img+txt K/V concatenated, both streams attend to full sequence
                    // SD3 uses 2D RoPE via rope_freqs, HunyuanVideo/Klein uses native RoPE via qwen_rope
                    const dit_rope_tensors * block_rope = (is_hunyuan || is_klein) ? &qwen_rope : nullptr;
                    // Klein uses SwiGLU (SiLU gate) in MLP, SD3/HunyuanVideo use GEGLU
                    bool swiglu = is_klein;
                    dit_build_double_block_joint(ctx, &x, &txt, t_emb, &dit_ctx->double_blocks[i],
                        block_rope, num_heads, head_dim, hidden_size, norm_eps, qk_norm, dit_ctx->use_flash_attn, swiglu);
                } else {
                    dit_build_double_block(ctx, &x, &txt, t_emb, &dit_ctx->double_blocks[i],
                        rope_freqs, num_heads, head_dim, hidden_size, norm_eps, qk_norm, dit_ctx->use_flash_attn);
                }
            }
        }

        // Concatenate text+image before single blocks
        // After double/joint blocks, text and image streams merge for single-stream processing
        if ((is_hunyuan || is_auraflow || is_klein) && txt) {
            x = ggml_concat(ctx, txt, x, 1);
        }

        int double_offset = params.num_double_blocks;
        for (int i = 0; i < params.num_single_blocks; i++) {
            // Skip-Layer Guidance for single blocks (offset by double block count)
            bool skip_this = false;
            for (int s = 0; s < params.n_skip_layers; s++) {
                if (params.skip_layers && params.skip_layers[s] == (i + double_offset)) {
                    skip_this = true;
                    break;
                }
            }
            if (skip_this) { continue; }

            if (i < (int)dit_ctx->single_blocks.size()) {
                if (is_auraflow) {
                    x = dit_build_auraflow_single_block(ctx, x, t_emb, &dit_ctx->single_blocks[i],
                        num_heads, head_dim, hidden_size, norm_eps, dit_ctx->use_flash_attn);
                } else {
                    const dit_rope_tensors * single_rope = (is_hunyuan || is_klein) ? &qwen_rope : nullptr;
                    int64_t single_txt_seq = (is_hunyuan || is_klein) ? txt->ne[1] : 0;
                    x = dit_build_single_block(ctx, x, t_emb, &dit_ctx->single_blocks[i],
                        (is_hunyuan || is_klein) ? nullptr : rope_freqs, single_rope, single_txt_seq,
                        num_heads, head_dim, hidden_size, norm_eps, qk_norm, dit_ctx->use_flash_attn);
                }
            }
        }

        // Extract only image tokens after single blocks (merged sequence → image only)
        if (is_hunyuan || is_auraflow || is_klein) {
            int64_t img_seq = x->ne[1] - txt->ne[1];
            int64_t batch_sz = x->ne[2];
            x = ggml_view_3d(ctx, x, hidden_size, img_seq, batch_sz,
                x->nb[1], x->nb[2], txt->ne[1] * x->nb[1]);
            x = ggml_cont(ctx, x);
        }
    } else if (is_wan) {
        // Wan cross-attention DiT: shared time_projection → per-block static modulation
        // Compute global time modulation: SiLU(time_emb) → Linear → [6*hidden, batch]
        struct ggml_tensor * t_mod = t_emb;
        if (dit_ctx->time_projection.weight) {
            t_mod = dit_silu(ctx, t_emb);
            t_mod = dit_linear(ctx, t_mod, dit_ctx->time_projection.weight,
                               dit_ctx->time_projection.bias);
        }

        // Process blocks with Wan-specific architecture
        for (int i = 0; i < params.num_mmdit_blocks; i++) {
            if (i < (int)dit_ctx->cross_attn_blocks.size()) {
                x = dit_build_wan_block(ctx, x, txt, t_mod,
                    &dit_ctx->cross_attn_blocks[i],
                    &qwen_rope,
                    num_heads, head_dim, hidden_size, norm_eps,
                    dit_ctx->use_flash_attn);
            }
        }

        // Wan final layer: shift, scale = (scale_shift_table[None] + e[:, None]).chunk(2, dim=1)
        // Uses t_emb (time_embedding MLP output), NOT t_mod (time_projection output)
        // Modulation is ADDITIVE (learned bias), parameterless LayerNorm
        {
            int64_t batch_size = t_emb->ne[1];

            // Duplicate t_emb along dim0: [hidden, batch] → [2*hidden, batch]
            struct ggml_tensor * e_dup = ggml_concat(ctx, t_emb, t_emb, 0);

            // output_static_modulation is [hidden, 2] → flatten to [2*hidden]
            // Add: [2*hidden, batch] + [2*hidden, 1] → [2*hidden, batch]
            struct ggml_tensor * head_mod = e_dup;
            if (dit_ctx->output_static_modulation) {
                struct ggml_tensor * sst = ggml_reshape_1d(ctx,
                    dit_ctx->output_static_modulation, 2 * hidden_size);
                if (sst->type != GGML_TYPE_F32) {
                    sst = ggml_cast(ctx, sst, GGML_TYPE_F32);
                }
                head_mod = ggml_add(ctx, e_dup, sst);
            }

            // Split: shift = first hidden, scale = second hidden
            struct ggml_tensor * shift = ggml_view_2d(ctx, head_mod,
                hidden_size, batch_size, head_mod->nb[1], 0);
            struct ggml_tensor * scale_val = ggml_view_2d(ctx, head_mod,
                hidden_size, batch_size, head_mod->nb[1],
                hidden_size * sizeof(float));
            shift = ggml_cont(ctx, shift);
            scale_val = ggml_cont(ctx, scale_val);

            // Parameterless LayerNorm (no learnable weight/bias)
            x = ggml_norm(ctx, x, norm_eps);

            // x = x * (1 + scale) + shift
            struct ggml_tensor * scale_bc = ggml_reshape_3d(ctx, scale_val, hidden_size, 1, batch_size);
            struct ggml_tensor * shift_bc = ggml_reshape_3d(ctx, shift, hidden_size, 1, batch_size);
            x = ggml_add(ctx, x, ggml_mul(ctx, x, scale_bc));
            x = ggml_add(ctx, x, shift_bc);
        }

        // Final linear projection (head.head)
        if (dit_ctx->output.proj) {
            x = dit_linear(ctx, x, dit_ctx->output.proj, dit_ctx->output.proj_bias);
        }
    } else if (is_opensora) {
        // OpenSora STDiT: factored spatial-temporal attention with dual modulation

        // Caption projection: T5 4096 → hidden_size (2-layer MLP with GELU)
        if (dit_ctx->caption_proj.proj) {
            txt = dit_linear(ctx, txt, dit_ctx->caption_proj.proj, dit_ctx->caption_proj.proj_bias);
            txt = dit_gelu(ctx, txt);
            if (dit_ctx->caption_proj.proj2) {
                txt = dit_linear(ctx, txt, dit_ctx->caption_proj.proj2, dit_ctx->caption_proj.proj2_bias);
            }
        } else if (dit_ctx->text_embed.proj) {
            txt = dit_linear(ctx, txt, dit_ctx->text_embed.proj, dit_ctx->text_embed.proj_bias);
            txt = dit_gelu(ctx, txt);
            if (dit_ctx->text_embed.proj2) {
                txt = dit_linear(ctx, txt, dit_ctx->text_embed.proj2, dit_ctx->text_embed.proj2_bias);
            }
        }

        // Position embedding (learned, if present)
        if (dit_ctx->pos_embed) {
            struct ggml_tensor * pe = dit_ctx->pos_embed;
            if (pe->type != GGML_TYPE_F32) {
                pe = ggml_cast(ctx, pe, GGML_TYPE_F32);
            }
            int64_t num_patches = x->ne[1];
            int64_t max_patches = pe->ne[1];
            if (num_patches <= max_patches) {
                pe = ggml_view_2d(ctx, pe, pe->ne[0], num_patches, pe->nb[1], 0);
            }
            x = ggml_add(ctx, x, pe);
        }

        // Spatial modulation: SiLU(t_emb) → t_block → [6*hidden, batch]
        struct ggml_tensor * t_mod = t_emb;
        if (dit_ctx->t_block.weight) {
            t_mod = dit_silu(ctx, t_emb);
            t_mod = dit_linear(ctx, t_mod, dit_ctx->t_block.weight, dit_ctx->t_block.bias);
        } else if (dit_ctx->adaln_single.linear) {
            // Fallback: use adaln_single if t_block not present
            t_mod = dit_silu(ctx, t_emb);
            t_mod = dit_linear(ctx, t_mod, dit_ctx->adaln_single.linear,
                               dit_ctx->adaln_single.linear_bias);
        }

        // Temporal modulation: SiLU(t_emb) → t_block_temp → [3*hidden, batch]
        struct ggml_tensor * t_mod_temp = nullptr;
        if (dit_ctx->t_block_temp.weight) {
            t_mod_temp = dit_silu(ctx, t_emb);
            t_mod_temp = dit_linear(ctx, t_mod_temp, dit_ctx->t_block_temp.weight, dit_ctx->t_block_temp.bias);
        }

        int num_frames = dit_ctx->num_frames;

        // Process blocks
        for (int i = 0; i < params.num_mmdit_blocks; i++) {
            if (i < (int)dit_ctx->cross_attn_blocks.size()) {
                x = dit_build_opensora_block(ctx, x, txt, t_mod, t_mod_temp,
                    &dit_ctx->cross_attn_blocks[i],
                    num_heads, head_dim, hidden_size,
                    num_frames, norm_eps,
                    dit_ctx->use_flash_attn);
            }
        }

        // Final output: LayerNorm + AdaLN from scale_shift_table + t_emb → proj_out
        {
            x = ggml_norm(ctx, x, norm_eps);
            if (dit_ctx->output.norm) {
                struct ggml_tensor * nw = dit_ctx->output.norm;
                if (nw->type != GGML_TYPE_F32) {
                    nw = ggml_cast(ctx, nw, GGML_TYPE_F32);
                }
                x = ggml_mul(ctx, x, nw);
            }

            if (dit_ctx->output_scale_shift_table) {
                struct ggml_tensor * sst = dit_ctx->output_scale_shift_table;
                if (sst->type != GGML_TYPE_F32) {
                    sst = ggml_cast(ctx, sst, GGML_TYPE_F32);
                }
                struct ggml_tensor * shift_out = ggml_view_1d(ctx, sst, hidden_size, 0);
                struct ggml_tensor * scale_out = ggml_view_1d(ctx, sst, hidden_size, hidden_size * ggml_type_size(sst->type));
                shift_out = ggml_cont(ctx, shift_out);
                scale_out = ggml_cont(ctx, scale_out);
                shift_out = ggml_add(ctx, shift_out, t_emb);
                scale_out = ggml_add(ctx, scale_out, t_emb);
                int64_t batch_sz = x->ne[2] > 1 ? x->ne[2] : 1;
                shift_out = ggml_reshape_3d(ctx, shift_out, hidden_size, 1, batch_sz);
                scale_out = ggml_reshape_3d(ctx, scale_out, hidden_size, 1, batch_sz);
                x = ggml_add(ctx, x, ggml_mul(ctx, x, scale_out));
                x = ggml_add(ctx, x, shift_out);
            }
        }
        if (dit_ctx->output.proj) {
            x = dit_linear(ctx, x, dit_ctx->output.proj, dit_ctx->output.proj_bias);
        }

    } else if (is_latte) {
        // Latte: PixArt-style spatial blocks alternating with temporal self-attention blocks
        // Spatial attention operates per-frame, temporal attention operates per-spatial-position

        // Position embedding (learned)
        if (dit_ctx->pos_embed) {
            struct ggml_tensor * pe = dit_ctx->pos_embed;
            if (pe->type != GGML_TYPE_F32) {
                pe = ggml_cast(ctx, pe, GGML_TYPE_F32);
            }
            int64_t num_patches = x->ne[1];
            int64_t max_patches = pe->ne[1];
            if (num_patches <= max_patches) {
                struct ggml_tensor * pe_crop = ggml_view_2d(ctx, pe,
                    hidden_size, num_patches, pe->nb[1], 0);
                pe_crop = ggml_cont(ctx, pe_crop);
                x = ggml_add(ctx, x, pe_crop);
            }
        }

        // Caption projection: T5 4096 → hidden_size (2-layer MLP with GELU)
        if (dit_ctx->caption_proj.proj) {
            txt = dit_linear(ctx, txt, dit_ctx->caption_proj.proj, dit_ctx->caption_proj.proj_bias);
            txt = dit_gelu(ctx, txt);
            if (dit_ctx->caption_proj.proj2) {
                txt = dit_linear(ctx, txt, dit_ctx->caption_proj.proj2, dit_ctx->caption_proj.proj2_bias);
            }
        }

        // Compute shared time modulation: SiLU(t_emb) → adaln_single.linear → [6*hidden, batch]
        // This is the global embedded_timestep used by all blocks (diffusers format)
        struct ggml_tensor * t_mod = t_emb;
        if (dit_ctx->adaln_single.linear) {
            t_mod = dit_silu(ctx, t_emb);
            t_mod = dit_linear(ctx, t_mod, dit_ctx->adaln_single.linear,
                               dit_ctx->adaln_single.linear_bias);
        }

        int num_frames = dit_ctx->num_frames;

        // Process alternating spatial + temporal blocks
        for (int i = 0; i < params.num_mmdit_blocks; i++) {
            // --- Spatial block ---
            // For video (num_frames > 1): reshape [hidden, T*S, batch] → [hidden, S, batch*T]
            // to attend within each frame independently
            int64_t total_seq = x->ne[1];
            int64_t spatial_seq = (num_frames > 1) ? (total_seq / num_frames) : total_seq;
            int64_t cur_batch = x->ne[2] > 1 ? x->ne[2] : 1;

            if (num_frames > 1) {
                // [hidden, T*S, batch] → [hidden, S, T, batch] → [hidden, S, batch*T]
                x = ggml_reshape_4d(ctx, x, hidden_size, spatial_seq, num_frames, cur_batch);
                x = ggml_permute(ctx, x, 0, 1, 3, 2);  // [hidden, S, batch, T]
                x = ggml_cont(ctx, x);
                x = ggml_reshape_3d(ctx, x, hidden_size, spatial_seq, cur_batch * num_frames);
            }

            // Compute per-block modulation if per-block embedder is present
            struct ggml_tensor * block_t_mod = t_mod;
            if (i < (int)dit_ctx->cross_attn_blocks.size()) {
                auto & block = dit_ctx->cross_attn_blocks[i];
                if (block.per_block_t_mlp1) {
                    // Per-block timestep embedder: sincos → MLP → SiLU → linear → 6*hidden
                    struct ggml_tensor * bt = dit_linear(ctx, t_emb, block.per_block_t_mlp1, block.per_block_t_mlp1_bias);
                    bt = dit_silu(ctx, bt);
                    bt = dit_linear(ctx, bt, block.per_block_t_mlp2, block.per_block_t_mlp2_bias);
                    bt = dit_silu(ctx, bt);
                    block_t_mod = dit_linear(ctx, bt, block.per_block_adaln, block.per_block_adaln_bias);
                }
            }

            // Broadcast t_mod to batch*T if needed (spatial blocks see batch*T as batch dim)
            struct ggml_tensor * spatial_t_mod = block_t_mod;
            if (num_frames > 1 && block_t_mod->ne[1] < cur_batch * num_frames) {
                spatial_t_mod = ggml_repeat(ctx, block_t_mod,
                    ggml_new_tensor_2d(ctx, GGML_TYPE_F32, block_t_mod->ne[0], cur_batch * num_frames));
            }

            // Broadcast text to batch*T for cross-attention
            struct ggml_tensor * spatial_txt = txt;
            if (num_frames > 1 && txt->ne[2] < cur_batch * num_frames) {
                spatial_txt = ggml_repeat(ctx, txt,
                    ggml_new_tensor_3d(ctx, GGML_TYPE_F32, txt->ne[0], txt->ne[1], cur_batch * num_frames));
            }

            if (i < (int)dit_ctx->cross_attn_blocks.size()) {
                x = dit_build_pixart_block(ctx, x, spatial_txt, spatial_t_mod,
                    &dit_ctx->cross_attn_blocks[i],
                    num_heads, head_dim, hidden_size, norm_eps,
                    dit_ctx->use_flash_attn);
            }

            if (num_frames > 1) {
                // Reshape back: [hidden, S, batch*T] → [hidden, S, batch, T] → [hidden, S, T, batch] → [hidden, S*T, batch]
                x = ggml_reshape_4d(ctx, x, hidden_size, spatial_seq, cur_batch, num_frames);
                x = ggml_permute(ctx, x, 0, 1, 3, 2);  // [hidden, S, T, batch]
                x = ggml_cont(ctx, x);
                x = ggml_reshape_3d(ctx, x, hidden_size, total_seq, cur_batch);
            }

            // --- Temporal block ---
            if (i < (int)dit_ctx->temporal_blocks.size() && num_frames > 1) {
                // Reshape: [hidden, S*T, batch] → [hidden, S, T, batch] → [hidden, T, batch*S]
                // to attend across frames at each spatial position
                x = ggml_reshape_4d(ctx, x, hidden_size, spatial_seq, num_frames, cur_batch);
                // [hidden, S, T, batch] → [hidden, T, batch, S]
                x = ggml_permute(ctx, x, 0, 3, 1, 2);
                x = ggml_cont(ctx, x);
                x = ggml_reshape_3d(ctx, x, hidden_size, num_frames, cur_batch * spatial_seq);

                // Add temporal position embedding (once, at first block)
                if (i == 0 && dit_ctx->temp_pos_embed) {
                    struct ggml_tensor * tpe = dit_ctx->temp_pos_embed;
                    if (tpe->type != GGML_TYPE_F32) {
                        tpe = ggml_cast(ctx, tpe, GGML_TYPE_F32);
                    }
                    if (num_frames <= tpe->ne[1]) {
                        tpe = ggml_view_2d(ctx, tpe, hidden_size, num_frames, tpe->nb[1], 0);
                    }
                    x = ggml_add(ctx, x, tpe);
                }

                // Compute temporal per-block modulation
                struct ggml_tensor * temp_t_mod = t_mod;
                auto & tblock = dit_ctx->temporal_blocks[i];
                if (tblock.per_block_t_mlp1) {
                    struct ggml_tensor * bt = dit_linear(ctx, t_emb, tblock.per_block_t_mlp1, tblock.per_block_t_mlp1_bias);
                    bt = dit_silu(ctx, bt);
                    bt = dit_linear(ctx, bt, tblock.per_block_t_mlp2, tblock.per_block_t_mlp2_bias);
                    bt = dit_silu(ctx, bt);
                    temp_t_mod = dit_linear(ctx, bt, tblock.per_block_adaln, tblock.per_block_adaln_bias);
                }

                // Broadcast t_mod to batch*S for temporal blocks
                struct ggml_tensor * temporal_t_mod = temp_t_mod;
                if (temp_t_mod->ne[1] < cur_batch * spatial_seq) {
                    temporal_t_mod = ggml_repeat(ctx, temp_t_mod,
                        ggml_new_tensor_2d(ctx, GGML_TYPE_F32, temp_t_mod->ne[0], cur_batch * spatial_seq));
                }

                x = dit_build_latte_temporal_block(ctx, x, temporal_t_mod,
                    &dit_ctx->temporal_blocks[i],
                    num_heads, head_dim, hidden_size, norm_eps,
                    dit_ctx->use_flash_attn);

                // Reshape back: [hidden, T, batch*S] → [hidden, T, batch, S] → [hidden, S, T, batch] → [hidden, S*T, batch]
                x = ggml_reshape_4d(ctx, x, hidden_size, num_frames, cur_batch, spatial_seq);
                // [hidden, T, batch, S] → [hidden, S, T, batch]
                x = ggml_permute(ctx, x, 0, 2, 3, 1);
                x = ggml_cont(ctx, x);
                x = ggml_reshape_3d(ctx, x, hidden_size, total_seq, cur_batch);
            }
        }

        // Final output: parameterless LayerNorm + AdaLN from scale_shift_table + t_emb → proj_out
        {
            x = ggml_norm(ctx, x, norm_eps);
            if (dit_ctx->output.norm) {
                struct ggml_tensor * nw = dit_ctx->output.norm;
                if (nw->type != GGML_TYPE_F32) {
                    nw = ggml_cast(ctx, nw, GGML_TYPE_F32);
                }
                x = ggml_mul(ctx, x, nw);
            }

            if (dit_ctx->output_scale_shift_table) {
                struct ggml_tensor * sst = dit_ctx->output_scale_shift_table;
                if (sst->type != GGML_TYPE_F32) {
                    sst = ggml_cast(ctx, sst, GGML_TYPE_F32);
                }
                struct ggml_tensor * shift_out = ggml_view_1d(ctx, sst, hidden_size, 0);
                struct ggml_tensor * scale_out = ggml_view_1d(ctx, sst, hidden_size, hidden_size * ggml_type_size(sst->type));
                shift_out = ggml_cont(ctx, shift_out);
                scale_out = ggml_cont(ctx, scale_out);
                shift_out = ggml_add(ctx, shift_out, t_emb);
                scale_out = ggml_add(ctx, scale_out, t_emb);
                int64_t batch_sz = x->ne[2] > 1 ? x->ne[2] : 1;
                shift_out = ggml_reshape_3d(ctx, shift_out, hidden_size, 1, batch_sz);
                scale_out = ggml_reshape_3d(ctx, scale_out, hidden_size, 1, batch_sz);
                x = ggml_add(ctx, x, ggml_mul(ctx, x, scale_out));
                x = ggml_add(ctx, x, shift_out);
            }
        }
        if (dit_ctx->output.proj) {
            x = dit_linear(ctx, x, dit_ctx->output.proj, dit_ctx->output.proj_bias);
        }

    } else if (is_pixart) {
        // PixArt-Sigma: AdaLN-Single shared modulation + cross-attention DiT blocks

        // Position embedding: learned (stored in pos_embed) or 2D sinusoidal (computed at runtime)
        if (dit_ctx->pos_embed) {
            // Learned position embedding
            struct ggml_tensor * pe = dit_ctx->pos_embed;
            if (pe->type != GGML_TYPE_F32) {
                pe = ggml_cast(ctx, pe, GGML_TYPE_F32);
            }
            int64_t num_patches = x->ne[1];
            int64_t max_patches = pe->ne[1];
            if (num_patches <= max_patches) {
                struct ggml_tensor * pe_crop = ggml_view_2d(ctx, pe,
                    hidden_size, num_patches, pe->nb[1], 0);
                pe_crop = ggml_cont(ctx, pe_crop);
                x = ggml_add(ctx, x, pe_crop);
            }
        } else {
            // 2D sinusoidal position embedding (computed as input tensor)
            // Create input tensor that will be filled with sincos values before compute
            int64_t num_patches = x->ne[1];
            struct ggml_tensor * pe = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, num_patches);
            ggml_set_name(pe, "pixart_sincos_pos_embed");
            ggml_set_input(pe);
            x = ggml_add(ctx, x, pe);
        }

        // Debug: mark patch embed + pos embed output
        if (dit_stats_debug) {
            ggml_set_name(x, "dbg_px_patch");
            ggml_set_output(x);
        }

        // Caption projection: project T5 text embeddings to hidden_size
        if (dit_ctx->caption_proj.proj) {
            txt = dit_linear(ctx, txt, dit_ctx->caption_proj.proj, dit_ctx->caption_proj.proj_bias);
            txt = dit_gelu(ctx, txt);
            if (dit_ctx->caption_proj.proj2) {
                txt = dit_linear(ctx, txt, dit_ctx->caption_proj.proj2, dit_ctx->caption_proj.proj2_bias);
            }
        }
        if (dit_stats_debug) {
            ggml_set_name(txt, "dbg_px_caption");
            ggml_set_output(txt);
        }

        // Compute shared time modulation: SiLU(t_emb) → adaln_single.linear → [6*hidden, batch]
        // In diffusers: self.linear(self.silu(embedded_timestep))
        struct ggml_tensor * t_mod = t_emb;
        if (dit_ctx->adaln_single.linear) {
            t_mod = dit_silu(ctx, t_emb);
            t_mod = dit_linear(ctx, t_mod, dit_ctx->adaln_single.linear,
                               dit_ctx->adaln_single.linear_bias);
        }
        if (dit_stats_debug) {
            ggml_set_name(t_mod, "dbg_px_adaln");
            ggml_set_output(t_mod);
        }

        // Process blocks
        for (int i = 0; i < params.num_mmdit_blocks; i++) {
            if (i < (int)dit_ctx->cross_attn_blocks.size()) {
                x = dit_build_pixart_block(ctx, x, txt, t_mod,
                    &dit_ctx->cross_attn_blocks[i],
                    num_heads, head_dim, hidden_size, norm_eps,
                    dit_ctx->use_flash_attn);
            }
            if (dit_stats_debug && (i == 0 || i == 4 || i == 8 || i == 12 || i == 13 || i == 16 || i == 20 || i == 24 || i == 27)) {
                char name[32];
                snprintf(name, sizeof(name), "dbg_px_b%d", i);
                ggml_set_name(x, name);
                ggml_set_output(x);
            }
        }

        // Final output: parameterless LayerNorm + AdaLN from scale_shift_table + t_emb → proj_out
        // In diffusers: shift, scale = (scale_shift_table + embedded_timestep).chunk(2, dim=1)
        //               x = norm(x) * (1 + scale) + shift
        //               x = proj_out(x)
        {
            x = ggml_norm(ctx, x, norm_eps);
            if (dit_ctx->output.norm) {
                struct ggml_tensor * nw = dit_ctx->output.norm;
                if (nw->type != GGML_TYPE_F32) {
                    nw = ggml_cast(ctx, nw, GGML_TYPE_F32);
                }
                x = ggml_mul(ctx, x, nw);
            }

            // Apply output AdaLN: scale_shift_table [2, hidden] + t_emb [hidden, batch]
            if (dit_ctx->output_scale_shift_table) {
                struct ggml_tensor * sst = dit_ctx->output_scale_shift_table;
                if (sst->type != GGML_TYPE_F32) {
                    sst = ggml_cast(ctx, sst, GGML_TYPE_F32);
                }
                // sst is [hidden_size, 2] in GGML layout (ne[0]=hidden, ne[1]=2)
                // Split into shift [hidden] and scale [hidden]
                struct ggml_tensor * shift_out = ggml_view_1d(ctx, sst, hidden_size, 0);
                struct ggml_tensor * scale_out = ggml_view_1d(ctx, sst, hidden_size, hidden_size * ggml_type_size(sst->type));
                shift_out = ggml_cont(ctx, shift_out);
                scale_out = ggml_cont(ctx, scale_out);
                // Add t_emb to get per-sample modulation: sst + t_emb → [hidden, batch]
                // t_emb is [hidden_size, batch] — broadcast add with [hidden_size]
                shift_out = ggml_add(ctx, shift_out, t_emb);
                scale_out = ggml_add(ctx, scale_out, t_emb);
                // Reshape for broadcasting with x [hidden, seq, batch]
                int64_t batch = x->ne[2] > 1 ? x->ne[2] : 1;
                shift_out = ggml_reshape_3d(ctx, shift_out, hidden_size, 1, batch);
                scale_out = ggml_reshape_3d(ctx, scale_out, hidden_size, 1, batch);
                // AdaLN: x = x * (1 + scale) + shift
                x = ggml_add(ctx, x, ggml_mul(ctx, x, scale_out));
                x = ggml_add(ctx, x, shift_out);
            }
        }
        if (dit_stats_debug) {
            ggml_set_name(x, "dbg_px_norm");
            ggml_set_output(x);
        }
        if (dit_ctx->output.proj) {
            x = dit_linear(ctx, x, dit_ctx->output.proj, dit_ctx->output.proj_bias);
        }
        if (dit_stats_debug) {
            ggml_set_name(x, "dbg_px_proj");
            ggml_set_output(x);
        }
    } else if (is_ltx_video) {
        // LTX Video: PixArt-Sigma-like cross-attention DiT with 3D RoPE + QK norm
        // proj_in (128→2048) instead of patch embed, proj_out (2048→128) instead of final layer

        // Caption projection: project T5 text embeddings to hidden_size
        if (dit_ctx->caption_proj.proj) {
            txt = dit_linear(ctx, txt, dit_ctx->caption_proj.proj, dit_ctx->caption_proj.proj_bias);
            txt = dit_gelu(ctx, txt);
            if (dit_ctx->caption_proj.proj2) {
                txt = dit_linear(ctx, txt, dit_ctx->caption_proj.proj2, dit_ctx->caption_proj.proj2_bias);
            }
        }

        // Compute shared time modulation: SiLU(t_emb) → adaln_single.linear → [6*hidden, batch]
        // In diffusers: self.linear(self.silu(embedded_timestep))
        struct ggml_tensor * t_mod = t_emb;
        if (dit_ctx->adaln_single.linear) {
            t_mod = dit_silu(ctx, t_emb);
            t_mod = dit_linear(ctx, t_mod, dit_ctx->adaln_single.linear,
                               dit_ctx->adaln_single.linear_bias);
        }

        // Process blocks
        for (int i = 0; i < params.num_mmdit_blocks; i++) {
            if (i < (int)dit_ctx->cross_attn_blocks.size()) {
                x = dit_build_ltx_video_block(ctx, x, txt, t_mod,
                    &dit_ctx->cross_attn_blocks[i],
                    &qwen_rope, num_heads, head_dim, hidden_size, norm_eps,
                    dit_ctx->use_flash_attn);
            }
        }

        // Final RMSNorm (parameterless) + output projection
        x = ggml_rms_norm(ctx, x, norm_eps);
        if (dit_ctx->output.norm) {
            struct ggml_tensor * nw = dit_ctx->output.norm;
            if (nw->type != GGML_TYPE_F32) {
                nw = ggml_cast(ctx, nw, GGML_TYPE_F32);
            }
            x = ggml_mul(ctx, x, nw);
        }
        if (dit_ctx->output.proj) {
            x = dit_linear(ctx, x, dit_ctx->output.proj, dit_ctx->output.proj_bias);
        }
    } else if (is_hunyuan_dit) {
        // Hunyuan-DiT: encoder-decoder cross-attention DiT with skip connections
        // Text pipeline: project mT5-XL (2048d) → 1024d, concatenate with CLIP (1024d)
        // txt input is already [1024, 333, batch] from the pipeline (CLIP 77 + T5 256)

        // Hunyuan-DiT: add extra_embedder to timestep conditioning
        // extra_embedder takes concatenated (pooled_text, image_meta_size, style) → hidden_size
        // For v1.2: no image_meta_size or style, just pooled_text
        if (dit_ctx->extra_embedder.mlp1) {
            // Pooled text was passed as pooled_embed from the pipeline
            // It's already in t_emb if pooled_embed_proj was used above
            // For Hunyuan-DiT, the extra_embedder takes the pooled text directly
            struct ggml_tensor * extra;
            if (pooled_embed) {
                extra = dit_linear(ctx, pooled_embed,
                    dit_ctx->extra_embedder.mlp1, dit_ctx->extra_embedder.mlp1_bias);
                extra = dit_silu(ctx, extra);
                extra = dit_linear(ctx, extra,
                    dit_ctx->extra_embedder.mlp2, dit_ctx->extra_embedder.mlp2_bias);
                t_emb = ggml_add(ctx, t_emb, extra);
            }
        }

        // Encoder-decoder with skip connections (LIFO stack)
        // depth = num_mmdit_blocks (40), depth//2 = 20
        // Encoder: layers 0-20 (skip=None)
        // Decoder: layers 21-39 (consume skips from LIFO)
        // Layers 0-18 save to skip stack (condition: layer < depth//2 - 1)
        int depth = params.num_mmdit_blocks;
        int half_depth = depth / 2;
        std::vector<struct ggml_tensor *> skip_stack;

        for (int i = 0; i < depth; i++) {
            if (i >= (int)dit_ctx->cross_attn_blocks.size()) { break; }

            struct ggml_tensor * skip_input = nullptr;
            if (i > half_depth && !skip_stack.empty()) {
                // Decoder: consume from skip stack (LIFO)
                skip_input = skip_stack.back();
                skip_stack.pop_back();
            }

            // Save encoder activations to skip stack
            if (i < half_depth - 1) {
                skip_stack.push_back(x);
            }

            x = dit_build_hunyuan_dit_block(ctx, x, txt, t_emb,
                &dit_ctx->cross_attn_blocks[i],
                &qwen_rope, skip_input,
                num_heads, head_dim, hidden_size, norm_eps,
                dit_ctx->use_flash_attn);
        }

        // Final layer: AdaLN modulation (shift + scale) + linear projection
        if (dit_ctx->output.adaln.silu_linear) {
            int64_t batch_size = t_emb->ne[1];

            // Compute shift + scale from timestep: SiLU → Linear → [2*hidden]
            struct ggml_tensor * final_mod = dit_silu(ctx, t_emb);
            final_mod = dit_linear(ctx, final_mod,
                dit_ctx->output.adaln.silu_linear, dit_ctx->output.adaln.silu_linear_bias);

            // Split into shift and scale
            struct ggml_tensor * shift = ggml_view_2d(ctx, final_mod,
                hidden_size, batch_size, final_mod->nb[1], 0);
            struct ggml_tensor * scale_val = ggml_view_2d(ctx, final_mod,
                hidden_size, batch_size, final_mod->nb[1],
                hidden_size * ggml_type_size(final_mod->type));
            shift = ggml_cont(ctx, shift);
            scale_val = ggml_cont(ctx, scale_val);

            // Parameterless LayerNorm + modulation: x = norm(x) * (1 + scale) + shift
            x = ggml_norm(ctx, x, norm_eps);
            struct ggml_tensor * scale_bc = ggml_reshape_3d(ctx, scale_val, hidden_size, 1, batch_size);
            struct ggml_tensor * shift_bc = ggml_reshape_3d(ctx, shift, hidden_size, 1, batch_size);
            x = ggml_add(ctx, x, ggml_mul(ctx, x, scale_bc));
            x = ggml_add(ctx, x, shift_bc);
        } else if (dit_ctx->output.norm) {
            struct ggml_tensor * nw = dit_ctx->output.norm;
            if (nw->type != GGML_TYPE_F32) {
                nw = ggml_cast(ctx, nw, GGML_TYPE_F32);
            }
            x = ggml_norm(ctx, x, norm_eps);
            x = ggml_mul(ctx, x, nw);
        }

        // Final projection
        if (dit_ctx->output.proj) {
            x = dit_linear(ctx, x, dit_ctx->output.proj, dit_ctx->output.proj_bias);
        }
    } else if (is_lumina2) {
        // Lumina 2.0: single-stream joint self-attention DiT with GQA
        // Three stages: context refiner (text only) → noise refiner (image only) → main blocks (joint)
        int num_kv = params.num_kv_heads;

        // Caption embedder: RMSNorm + Linear projection for text embeddings
        if (dit_ctx->lumina2_cap_embed.norm) {
            struct ggml_tensor * nw = dit_ctx->lumina2_cap_embed.norm;
            if (nw->type != GGML_TYPE_F32) nw = ggml_cast(ctx, nw, GGML_TYPE_F32);
            txt = ggml_rms_norm(ctx, txt, norm_eps);
            txt = ggml_mul(ctx, txt, nw);
        }
        if (dit_ctx->lumina2_cap_embed.proj) {
            txt = dit_linear(ctx, txt, dit_ctx->lumina2_cap_embed.proj,
                             dit_ctx->lumina2_cap_embed.proj_bias);
        }
        t_emb = dit_lumina2_tag(ctx, t_emb, "t_emb");
        txt   = dit_lumina2_tag(ctx, txt,   "cap_embed");
        x     = dit_lumina2_tag(ctx, x,     "x_embed");

        // Compute proportional attention scale: sqrt(log(seq_len, 256))
        // Base seq len = 256 (corresponds to 1024x1024 / 8 / 2 = 64 -> 64*4 = 256 patches)
        float prop_scale = 1.0f;
        {
            int64_t img_seq = x->ne[1];
            int64_t txt_seq = txt->ne[1];
            int64_t total_seq = img_seq + txt_seq;
            if (total_seq > 256) {
                prop_scale = sqrtf(logf((float)total_seq) / logf(256.0f));
            }
        }

        // Build combined RoPE tables for joint sequence [text; image]
        struct ggml_tensor * joint_cos = nullptr;
        struct ggml_tensor * joint_sin = nullptr;
        if (needs_3d_rope) {
            // Concatenate txt_cos + img_cos along sequence dimension
            struct ggml_tensor * txt_cos_4d = ggml_reshape_4d(ctx, qwen_rope.txt_cos,
                qwen_rope.txt_cos->ne[0], qwen_rope.txt_cos->ne[1], 1, 1);
            struct ggml_tensor * img_cos_4d = ggml_reshape_4d(ctx, qwen_rope.img_cos,
                qwen_rope.img_cos->ne[0], qwen_rope.img_cos->ne[1], 1, 1);
            struct ggml_tensor * txt_sin_4d = ggml_reshape_4d(ctx, qwen_rope.txt_sin,
                qwen_rope.txt_sin->ne[0], qwen_rope.txt_sin->ne[1], 1, 1);
            struct ggml_tensor * img_sin_4d = ggml_reshape_4d(ctx, qwen_rope.img_sin,
                qwen_rope.img_sin->ne[0], qwen_rope.img_sin->ne[1], 1, 1);
            joint_cos = ggml_concat(ctx, txt_cos_4d, img_cos_4d, 1);
            joint_sin = ggml_concat(ctx, txt_sin_4d, img_sin_4d, 1);
            joint_cos = ggml_reshape_2d(ctx, joint_cos, joint_cos->ne[0], joint_cos->ne[1]);
            joint_sin = ggml_reshape_2d(ctx, joint_sin, joint_sin->ne[0], joint_sin->ne[1]);
        }

        // Stage 1: Context refiner (text only, no modulation, no timestep)
        for (int i = 0; i < (int)dit_ctx->lumina2_context_refiner.size(); i++) {
            txt = dit_build_lumina2_block(ctx, txt, nullptr, &dit_ctx->lumina2_context_refiner[i],
                qwen_rope.txt_cos, qwen_rope.txt_sin,
                num_heads, num_kv, head_dim, hidden_size, norm_eps, prop_scale,
                dit_ctx->use_flash_attn);
        }
        txt = dit_lumina2_tag(ctx, txt, "ctx_refined");

        // Stage 2: Noise refiner (image only, with modulation from timestep)
        for (int i = 0; i < (int)dit_ctx->lumina2_noise_refiner.size(); i++) {
            x = dit_build_lumina2_block(ctx, x, t_emb, &dit_ctx->lumina2_noise_refiner[i],
                qwen_rope.img_cos, qwen_rope.img_sin,
                num_heads, num_kv, head_dim, hidden_size, norm_eps, prop_scale,
                dit_ctx->use_flash_attn);
        }
        x = dit_lumina2_tag(ctx, x, "noise_refined");

        // Concatenate [text, image] for joint processing
        // txt: [hidden, txt_seq, batch], x: [hidden, img_seq, batch]
        int64_t txt_seq = txt->ne[1];
        int64_t img_seq = x->ne[1];
        {
            struct ggml_tensor * txt_4d = ggml_reshape_4d(ctx, txt, hidden_size, txt_seq, 1, 1);
            struct ggml_tensor * x_4d = ggml_reshape_4d(ctx, x, hidden_size, img_seq, 1, 1);
            x = ggml_concat(ctx, txt_4d, x_4d, 1);
            x = ggml_reshape_2d(ctx, x, hidden_size, txt_seq + img_seq);
        }

        // Stage 3: Main joint blocks (text+image together, with modulation)
        // LLAMA_MAX_BLOCKS truncates the stack (NBLOCKS= on the reference),
        // which is what makes the parity harness bisectable block by block.
        int l2_max_blocks = (int)dit_ctx->lumina2_layers.size();
        {
            const char * env_max = getenv("LLAMA_MAX_BLOCKS");
            if (env_max) {
                l2_max_blocks = atoi(env_max);
                if (l2_max_blocks < 0) l2_max_blocks = 0;
                if (l2_max_blocks > (int)dit_ctx->lumina2_layers.size()) {
                    l2_max_blocks = (int)dit_ctx->lumina2_layers.size();
                }
            }
        }
        for (int i = 0; i < l2_max_blocks; i++) {
            x = dit_build_lumina2_block(ctx, x, t_emb, &dit_ctx->lumina2_layers[i],
                joint_cos, joint_sin,
                num_heads, num_kv, head_dim, hidden_size, norm_eps, prop_scale,
                dit_ctx->use_flash_attn);
            if (i == 0) x = dit_lumina2_tag(ctx, x, "block0");
        }

        // Extract only image tokens (skip text prefix)
        {
            int64_t img_seq = x->ne[1] - txt_seq;
            x = ggml_view_2d(ctx, x, hidden_size, img_seq,
                x->nb[1], txt_seq * x->nb[1]);
            x = ggml_cont(ctx, x);
            x = dit_lumina2_tag(ctx, x, "joint_out");
        }

        // Final layer: LuminaLayerNormContinuous(elementwise_affine=False, eps=1e-6,
        // out_dim=p*p*out_channels) -- built at transformer_lumina2.py:447 and called at
        // transformer_lumina2.py:527 (diffusers 0.36.0). Its forward is
        // normalization.py:394-399:
        //     emb   = self.linear_1(self.silu(conditioning_embedding))
        //     scale = emb
        //     x     = self.norm(x) * (1 + scale)[:, None, :]
        //     x     = self.linear_2(x)
        // i.e. SiLU BEFORE linear_1 (norm_out.linear_1 is the `silu_linear` slot for a
        // reason) and the modulation is (1 + scale), not scale. Getting either wrong is
        // not a small error: with x*scale the velocity landed at rel 1.08 / cos 0.327
        // against the reference while every block tap was already exact.
        // norm_out.linear_1 = adaln scale from timestep, norm_out.linear_2 = output projection
        x = ggml_norm(ctx, x, 1e-6f);  // non-affine LayerNorm (eps=1e-6)

        if (dit_ctx->output.adaln.silu_linear) {
            // Compute scale from timestep: SiLU → Linear → [hidden]
            struct ggml_tensor * final_scale = dit_linear(ctx, dit_silu(ctx, t_emb),
                dit_ctx->output.adaln.silu_linear, dit_ctx->output.adaln.silu_linear_bias);
            struct ggml_tensor * sc = ggml_reshape_2d(ctx, final_scale, hidden_size, 1);
            x = ggml_add(ctx, x, ggml_mul(ctx, x, sc));  // x * (1 + scale)
        }
        if (dit_ctx->output.proj) {
            x = dit_linear(ctx, x, dit_ctx->output.proj, dit_ctx->output.proj_bias);
        }

        // Negate: Z-Image reversed time convention (see graph-build path comment)
        x = ggml_neg(ctx, x);

    } else if (is_mochi) {
        // Mochi: asymmetric dual-stream DiT (visual=3072, text=1536)
        // T5 projection: 4096 → 1536
        if (dit_ctx->mochi_t5_yproj) {
            txt = dit_linear(ctx, txt, dit_ctx->mochi_t5_yproj, dit_ctx->mochi_t5_yproj_bias);
        }

        // Attention pooler: T5 features → pooled conditioning + timestep embedding
        struct ggml_tensor * c = t_emb;
        if (dit_ctx->mochi_attn_pool.to_q) {
            // Pool T5 features → [3072] vector
            struct ggml_tensor * t5_pooled = dit_build_mochi_attn_pool(ctx, txt, &dit_ctx->mochi_attn_pool,
                8, 512);  // 8 heads, head_dim=512 (4096/8)
            c = ggml_add(ctx, c, t5_pooled);
        }

        // Process through 48 asymmetric joint blocks
        for (int i = 0; i < (int)dit_ctx->mochi_blocks.size(); i++) {
            dit_build_mochi_block(ctx, &x, &txt, c, &dit_ctx->mochi_blocks[i],
                qwen_rope.img_cos, qwen_rope.img_sin,
                num_heads, head_dim, norm_eps, dit_ctx->use_flash_attn);
        }

        // Final layer: LayerNorm + AdaLN shift+scale + Linear projection
        if (dit_ctx->output.norm) {
            x = ggml_norm(ctx, x, 1e-6f);
        }

        if (dit_ctx->output.adaln.silu_linear) {
            struct ggml_tensor * final_mod = dit_silu(ctx, c);
            final_mod = dit_linear(ctx, final_mod, dit_ctx->output.adaln.silu_linear,
                dit_ctx->output.adaln.silu_linear_bias);
            // Split into shift + scale (each 3072)
            struct ggml_tensor * shift = ggml_view_1d(ctx, final_mod, hidden_size, 0);
            struct ggml_tensor * final_scale = ggml_view_1d(ctx, final_mod, hidden_size,
                hidden_size * sizeof(float));
            shift = ggml_cont(ctx, shift);
            final_scale = ggml_cont(ctx, final_scale);
            // Apply: x = x * (1 + scale) + shift
            struct ggml_tensor * sc = ggml_reshape_2d(ctx, final_scale, hidden_size, 1);
            struct ggml_tensor * sh = ggml_reshape_2d(ctx, shift, hidden_size, 1);
            x = ggml_add(ctx, x, ggml_mul(ctx, x, sc));
            x = ggml_add(ctx, x, sh);
        }

        if (dit_ctx->output.proj) {
            x = dit_linear(ctx, x, dit_ctx->output.proj, dit_ctx->output.proj_bias);
        }

    } else if (is_sana) {
        // Sana: linear attention DiT with GLUMBConv FFN, adaLN-single conditioning
        // No positional encoding (NoPE) — GLUMBConv depthwise conv provides implicit position

        // Caption projection: project Gemma-2-2B text embeddings (2304) to hidden_size
        if (dit_ctx->caption_proj.proj) {
            txt = dit_linear(ctx, txt, dit_ctx->caption_proj.proj, dit_ctx->caption_proj.proj_bias);
            txt = dit_gelu(ctx, txt);
            if (dit_ctx->caption_proj.proj2) {
                txt = dit_linear(ctx, txt, dit_ctx->caption_proj.proj2, dit_ctx->caption_proj.proj2_bias);
            }
        }
        // Caption norm (RMSNorm)
        if (dit_ctx->text_embed.norm) {
            struct ggml_tensor * nw = dit_ctx->text_embed.norm;
            if (nw->type != GGML_TYPE_F32) {
                nw = ggml_cast(ctx, nw, GGML_TYPE_F32);
            }
            txt = ggml_mul(ctx, ggml_rms_norm(ctx, txt, norm_eps), nw);
        }

        // Compute shared time modulation: SiLU(t_emb) → t_block.linear → [6*hidden, batch]
        struct ggml_tensor * t_mod = t_emb;
        if (dit_ctx->adaln_single.linear) {
            t_mod = dit_silu(ctx, t_emb);
            t_mod = dit_linear(ctx, t_mod, dit_ctx->adaln_single.linear,
                               dit_ctx->adaln_single.linear_bias);
        }

        // Compute patchified spatial dimensions for GLUMBConv reshape
        // For Sana: patch_size=1, so pH = latent_H, pW = latent_W
        int64_t pH_sana, pW_sana;
        if (dit_ctx->orig_latent_w > 0) {
            // Pre-patchified input
            pW_sana = dit_ctx->orig_latent_w / params.patch_size;
            pH_sana = dit_ctx->orig_latent_h / params.patch_size;
        } else {
            // Assume square if not pre-patchified
            int64_t total_patches = x->ne[1];
            pW_sana = (int64_t)sqrtf((float)total_patches);
            pH_sana = total_patches / pW_sana;
        }

        // Create shared ones tensor for linear attention normalization trick
        // Shape: [1, num_heads, seq, batch] — same for all blocks
        int64_t sana_seq = pH_sana * pW_sana;
        int64_t sana_batch = x->ne[2];
        struct ggml_tensor * linear_attn_ones = ggml_new_tensor_4d(ctx, GGML_TYPE_F32,
            1, num_heads, sana_seq, sana_batch);
        ggml_set_name(linear_attn_ones, "linear_attn_ones");
        ggml_set_input(linear_attn_ones);

        // Process Sana transformer blocks
        for (int i = 0; i < params.num_mmdit_blocks && i < (int)dit_ctx->sana_blocks.size(); i++) {
            x = dit_build_sana_block(ctx, x, txt, t_mod, linear_attn_ones,
                &dit_ctx->sana_blocks[i],
                num_heads, head_dim,
                params.cross_attn_heads, params.cross_attn_head_dim,
                hidden_size, norm_eps, params.qk_norm,
                (int)pH_sana, (int)pW_sana,
                dit_ctx->use_flash_attn);
        }

        // Final output: parameterless LayerNorm + AdaLN from scale_shift_table + t_emb → proj_out
        {
            x = ggml_norm(ctx, x, norm_eps);

            // Apply output AdaLN: scale_shift_table [2, hidden] + t_emb [hidden, batch]
            if (dit_ctx->output_scale_shift_table) {
                struct ggml_tensor * sst = dit_ctx->output_scale_shift_table;
                if (sst->type != GGML_TYPE_F32) {
                    sst = ggml_cast(ctx, sst, GGML_TYPE_F32);
                }
                struct ggml_tensor * shift_out = ggml_view_1d(ctx, sst, hidden_size, 0);
                struct ggml_tensor * scale_out = ggml_view_1d(ctx, sst, hidden_size,
                    hidden_size * ggml_type_size(sst->type));
                shift_out = ggml_cont(ctx, shift_out);
                scale_out = ggml_cont(ctx, scale_out);
                shift_out = ggml_add(ctx, shift_out, t_emb);
                scale_out = ggml_add(ctx, scale_out, t_emb);
                int64_t b = x->ne[2] > 1 ? x->ne[2] : 1;
                shift_out = ggml_reshape_3d(ctx, shift_out, hidden_size, 1, b);
                scale_out = ggml_reshape_3d(ctx, scale_out, hidden_size, 1, b);
                x = ggml_add(ctx, x, ggml_mul(ctx, x, scale_out));
                x = ggml_add(ctx, x, shift_out);
            }
        }
        if (dit_ctx->output.proj) {
            x = dit_linear(ctx, x, dit_ctx->output.proj, dit_ctx->output.proj_bias);
        }

    } else if (params.num_mmdit_blocks > 0) {
        // MMDiT architecture (SD3 or Qwen-Image)
        for (int i = 0; i < params.num_mmdit_blocks; i++) {
            // Skip-Layer Guidance: skip block if its index is in the skip list
            bool skip_this_block = false;
            for (int s = 0; s < params.n_skip_layers; s++) {
                if (params.skip_layers && params.skip_layers[s] == i) {
                    skip_this_block = true;
                    break;
                }
            }
            if (skip_this_block) { continue; }

            if (i < (int)dit_ctx->mmdit_blocks.size()) {
                if (is_qwen) {
                    dit_build_qwen_mmdit_block(ctx, &x, &txt, t_emb, &dit_ctx->mmdit_blocks[i],
                        &dit_ctx->tensors, i, num_heads, head_dim, hidden_size, norm_eps, &qwen_rope, dit_ctx->use_flash_attn);
                } else {
                    // SD3 MMDiT uses shared modulation
                    dit_build_mmdit_block(ctx, &x, &txt, t_emb, &dit_ctx->mmdit_blocks[i],
                        rope_freqs, num_heads, head_dim, hidden_size, norm_eps, dit_ctx->use_flash_attn);
                }
                // Mark first and last block outputs for debug
                if (dit_stats_debug && (i == 0 || i == params.num_mmdit_blocks - 1)) {
                    char name[64];
                    snprintf(name, sizeof(name), "dbg_block_%d_img", i);
                    ggml_set_name(x, name);
                    ggml_set_output(x);
                }
            }
        }
    }

    // Final output projection (non-Z-Image, non-Wan, non-PixArt, non-LTX, non-Hunyuan-DiT models)
    if (!is_qwen21 && !is_z_image && !is_krea2 && !is_wan && !is_pixart && !is_ltx_video && !is_hunyuan_dit && !is_lumina2 && !is_mochi && !is_sana) {
        if (is_qwen) {
            // Qwen-Image uses AdaLN modulation for final norm
            if (dit_ctx->output.adaln.silu_linear) {
                struct ggml_tensor * final_adaln = dit_silu(ctx, t_emb);
                final_adaln = dit_linear(ctx, final_adaln, dit_ctx->output.adaln.silu_linear,
                                         dit_ctx->output.adaln.silu_linear_bias);

                // Split into scale and shift (2 * hidden_size)
                // AdaLayerNormContinuous: scale is first half, shift is second half
                // (matches diffusers AdaLayerNormContinuous: scale, shift = chunk(2))
                int64_t half = hidden_size;
                int64_t adaln_batch = final_adaln->ne[1];
                struct ggml_tensor * scale, * shift;
                if (adaln_batch > 1) {
                    // Batch>1: final_adaln is [2*hidden, batch], split preserving batch dim
                    scale = ggml_view_2d(ctx, final_adaln, half, adaln_batch,
                        final_adaln->nb[1], 0);
                    shift = ggml_view_2d(ctx, final_adaln, half, adaln_batch,
                        final_adaln->nb[1], half * sizeof(float));
                } else {
                    scale = ggml_view_1d(ctx, final_adaln, half, 0);
                    shift = ggml_view_1d(ctx, final_adaln, half, half * sizeof(float));
                }
                scale = ggml_cont(ctx, scale);
                shift = ggml_cont(ctx, shift);

                x = dit_apply_adaln(ctx, x, shift, scale, nullptr, norm_eps);

                if (dit_stats_debug) {
                    ggml_set_name(x, "dbg_after_norm_out");
                    ggml_set_output(x);
                }
            }

            // Final output projection
            if (dit_ctx->output.proj) {
                x = dit_linear(ctx, x, dit_ctx->output.proj, dit_ctx->output.proj_bias);
            }
        } else if (is_auraflow && dit_ctx->output.adaln.silu_linear) {
            // AuraFlow: AdaLN modulation (no LayerNorm) + Linear projection
            // AuraFlowPreFinalBlock: scale, shift = linear(silu(temb)).chunk(2)
            //                        x = x * (1 + scale) + shift
            struct ggml_tensor * final_mod = dit_silu(ctx, t_emb);
            final_mod = dit_linear(ctx, final_mod, dit_ctx->output.adaln.silu_linear,
                                   dit_ctx->output.adaln.silu_linear_bias);

            int64_t half = hidden_size;
            int64_t mod_batch = final_mod->ne[1];
            struct ggml_tensor * scale_out, * shift_out;
            if (mod_batch > 1) {
                scale_out = ggml_view_2d(ctx, final_mod, half, mod_batch,
                    final_mod->nb[1], 0);
                shift_out = ggml_view_2d(ctx, final_mod, half, mod_batch,
                    final_mod->nb[1], half * sizeof(float));
            } else {
                scale_out = ggml_view_1d(ctx, final_mod, half, 0);
                shift_out = ggml_view_1d(ctx, final_mod, half, half * sizeof(float));
            }
            scale_out = ggml_cont(ctx, scale_out);
            shift_out = ggml_cont(ctx, shift_out);

            // Apply modulation without LayerNorm: x = x * (1 + scale) + shift
            struct ggml_tensor * s_bc = ggml_reshape_3d(ctx, scale_out, scale_out->ne[0], 1, mod_batch);
            struct ggml_tensor * sh_bc = ggml_reshape_3d(ctx, shift_out, shift_out->ne[0], 1, mod_batch);
            x = ggml_add(ctx, x, ggml_mul(ctx, x, s_bc));
            x = ggml_add(ctx, x, sh_bc);

            if (dit_ctx->output.proj) {
                x = dit_linear(ctx, x, dit_ctx->output.proj, dit_ctx->output.proj_bias);
            }
        } else if ((is_sd3 || is_klein) && dit_ctx->output.adaln.silu_linear) {
            // SD3/SD3.5/Klein: AdaLN modulation → parameterless LayerNorm → Linear projection
            // final_layer: shift, scale = adaLN_modulation(silu(c)).chunk(2, dim=1)
            //              x = modulate(norm_final(x), shift, scale)
            //              x = linear(x)
            struct ggml_tensor * final_mod = dit_silu(ctx, t_emb);
            final_mod = dit_linear(ctx, final_mod, dit_ctx->output.adaln.silu_linear,
                                   dit_ctx->output.adaln.silu_linear_bias);

            // Split into shift, scale (2 * hidden_size)
            int64_t half = hidden_size;
            int64_t mod_batch = final_mod->ne[1];
            struct ggml_tensor * shift, * scale;
            if (mod_batch > 1) {
                shift = ggml_view_2d(ctx, final_mod, half, mod_batch,
                    final_mod->nb[1], 0);
                scale = ggml_view_2d(ctx, final_mod, half, mod_batch,
                    final_mod->nb[1], half * sizeof(float));
            } else {
                shift = ggml_view_1d(ctx, final_mod, half, 0);
                scale = ggml_view_1d(ctx, final_mod, half, half * sizeof(float));
            }
            shift = ggml_cont(ctx, shift);
            scale = ggml_cont(ctx, scale);

            // Parameterless LayerNorm
            x = ggml_norm(ctx, x, norm_eps);

            // Modulate: x = x * (1 + scale) + shift
            if (mod_batch > 1) {
                struct ggml_tensor * sc = ggml_reshape_3d(ctx, scale, half, 1, mod_batch);
                struct ggml_tensor * sh = ggml_reshape_3d(ctx, shift, half, 1, mod_batch);
                x = ggml_add(ctx, x, ggml_mul(ctx, x, sc));
                x = ggml_add(ctx, x, sh);
            } else {
                struct ggml_tensor * sc = ggml_reshape_2d(ctx, scale, half, 1);
                struct ggml_tensor * sh = ggml_reshape_2d(ctx, shift, half, 1);
                x = ggml_add(ctx, x, ggml_mul(ctx, x, sc));
                x = ggml_add(ctx, x, sh);
            }

            if (dit_ctx->output.proj) {
                x = dit_linear(ctx, x, dit_ctx->output.proj, dit_ctx->output.proj_bias);
            }
        } else {
            // Standard DiT/FLUX/Chroma final projection
            if (dit_ctx->output.norm) {
                x = dit_layer_norm(ctx, x, dit_ctx->output.norm, norm_eps);
            }
            if (dit_ctx->output.proj) {
                x = dit_linear(ctx, x, dit_ctx->output.proj, dit_ctx->output.proj_bias);
            }
        }
    }

    // Skip graph-level unpatchify - it will be done on CPU in the forward function.
    // Output is [D, N, B] where D = C_out * p * p, N = pW * pH.
    // The forward function handles the rearrangement to [W, H, C, B].
    ggml_build_forward_expand(graph, x);
    return x;
}

//
// Forward pass wrappers
//

// Invalidate the persistent graph cache, freeing scheduler and graph context.
static void dit_invalidate_graph_cache(struct llama_dit_ctx * ctx) {
    if (ctx->graph_cache.sched) {
        ggml_backend_sched_free(ctx->graph_cache.sched);
    }
    if (ctx->graph_cache.galloc) {
        ggml_gallocr_free(ctx->graph_cache.galloc);
    }
    if (ctx->graph_cache.graph_ctx) {
        ggml_free(ctx->graph_cache.graph_ctx);
    }
    memset(&ctx->graph_cache, 0, sizeof(ctx->graph_cache));
}

int llama_dit_qwen21_set_references(
    struct llama_dit_ctx * ctx,
    const struct ggml_tensor * const * latents, int n_images,
    const int32_t * slot_ids, int n_slots
) {
    if (!ctx || ctx->params.type != LLAMA_DIT_QWEN_IMAGE_21) return -1;
    dit_invalidate_graph_cache(ctx);
    ctx->qwen21_refs.clear(); ctx->qwen21_slots.clear(); ctx->qwen21_grids.clear();
    ctx->qwen21_layout = {};
    ctx->qwen21_mask_cached_seq = 0;
    if (n_images == 0) return 0;
    if (n_images < 0 || n_images > 10 || !latents || !slot_ids || n_slots <= 0) return -1;
    std::vector<float> data;
    std::vector<llama_qwen21_grid> grids;
    for (int i = 0; i < n_images; ++i) {
        const auto * z = latents[i];
        if (!z || !z->data || z->type != GGML_TYPE_F32 || z->ne[2] != 64 ||
            z->ne[3] != 1 || z->ne[0] <= 0 || z->ne[1] <= 0 || !ggml_is_contiguous(z)) return -1;
        grids.push_back({(int)z->ne[1], (int)z->ne[0]});
        const int64_t count = z->ne[0] * z->ne[1];
        const float * values = (const float *)z->data;
        for (int64_t j = 0; j < count; ++j) for (int c = 0; c < 64; ++c) {
            data.push_back(values[c * count + j]);
        }
    }
    std::vector<int32_t> slots(slot_ids, slot_ids + n_slots);
    llama_qwen21_layout check;
    if (!llama_qwen21_make_layout(slots, grids, {1,1}, check)) return -1;
    ctx->qwen21_refs = std::move(data); ctx->qwen21_slots = std::move(slots);
    ctx->qwen21_grids = std::move(grids);
    return 0;
}

struct ggml_tensor * llama_dit_forward(
    struct llama_dit_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * latent,
    const struct ggml_tensor * timestep,
    const struct ggml_tensor * text_embed,
    const struct ggml_tensor * pooled_embed,
    const struct ggml_tensor * guidance
) {
    if (!ctx || !gctx || !latent || !timestep || !text_embed) return nullptr;

    if (ctx->params.type == LLAMA_DIT_QWEN_IMAGE_21) {
        std::vector<int32_t> slots = ctx->qwen21_slots;
        if (slots.empty()) slots.assign((size_t)text_embed->ne[1], -1);
        // Positive and negative prompts share the reference prefix, but their
        // trailing text can have different lengths. Never truncate an image.
        if (!ctx->qwen21_refs.empty() && (int64_t)slots.size() != text_embed->ne[1]) {
            for (size_t i = (size_t)text_embed->ne[1]; i < slots.size(); ++i) {
                if (slots[i] >= 0) return nullptr;
            }
            slots.resize((size_t)text_embed->ne[1], -1);
        }
        if ((int64_t)slots.size() != text_embed->ne[1] || latent->ne[3] != 1 ||
            !llama_qwen21_make_layout(slots, ctx->qwen21_grids,
                {(int)latent->ne[1], (int)latent->ne[0]}, ctx->qwen21_layout)) {
            fprintf(stderr, "%s: invalid Qwen 2.1 reference layout\n", __func__);
            return nullptr;
        }
    }

    bool is_large_model = (ctx->params.type == LLAMA_DIT_QWEN_IMAGE ||
                           ctx->params.type == LLAMA_DIT_QWEN_IMAGE_EDIT ||
                           ctx->params.type == LLAMA_DIT_QWEN_IMAGE_21 ||
                           ctx->params.type == LLAMA_DIT_Z_IMAGE ||
                           ctx->params.type == LLAMA_DIT_KREA2 ||
                           ctx->params.type == LLAMA_DIT_WAN ||
                           ctx->params.type == LLAMA_DIT_PIXART_SIGMA ||
                           ctx->params.type == LLAMA_DIT_PIXART_ALPHA ||
                           ctx->params.type == LLAMA_DIT_HUNYUAN_VIDEO ||
                           ctx->params.type == LLAMA_DIT_LTX_VIDEO ||
                           ctx->params.type == LLAMA_DIT_LUMINA2 ||
                           ctx->params.type == LLAMA_DIT_MOCHI ||
                           ctx->params.type == LLAMA_DIT_SANA ||
                           ctx->params.type == LLAMA_DIT_FLUX2_KLEIN ||
                           ctx->params.type == LLAMA_DIT_SD3_MEDIUM ||
                           ctx->params.type == LLAMA_DIT_SD3_LARGE ||
                           ctx->params.type == LLAMA_DIT_SD35_MEDIUM ||
                           ctx->params.type == LLAMA_DIT_SD35_LARGE ||
                           ctx->params.type == LLAMA_DIT_SD35_LARGE_TURBO);

    int p_fwd = ctx->params.patch_size;
    bool pre_patchify = (is_large_model && p_fwd > 1);
    if (getenv("LLAMA_DEBUG_DIT")) {
        fprintf(stderr, "%s: type=%d is_large=%d p_fwd=%d pre_patchify=%d latent=[%d,%d,%d,%d]\n",
            __func__, (int)ctx->params.type, is_large_model, p_fwd, pre_patchify,
            (int)latent->ne[0], (int)latent->ne[1], (int)latent->ne[2], (int)latent->ne[3]);
    }

    // Check if we can reuse the cached graph (same input shapes + batch, not edit mode)
    int64_t lat_batch = (ggml_n_dims(latent) >= 4) ? latent->ne[3] : 1;
    int64_t te_batch  = (ggml_n_dims(text_embed) >= 3) ? text_embed->ne[2] : 1;
    bool cache_hit = ctx->graph_cache.valid &&
        ctx->graph_cache.lat_ne[0] == latent->ne[0] &&
        ctx->graph_cache.lat_ne[1] == latent->ne[1] &&
        ctx->graph_cache.lat_ne[2] == latent->ne[2] &&
        ctx->graph_cache.lat_ne[3] == lat_batch &&
        ctx->graph_cache.te_ne[0] == text_embed->ne[0] &&
        ctx->graph_cache.te_ne[1] == text_embed->ne[1] &&
        ctx->graph_cache.te_ne[2] == te_batch &&
        ctx->graph_cache.ref_ne[0] == 0;  // Not an edit-mode cache

    struct ggml_context * graph_ctx;
    struct ggml_cgraph * graph;
    struct ggml_tensor * lat;
    struct ggml_tensor * ts;
    struct ggml_tensor * te;
    struct ggml_tensor * pe;
    struct ggml_tensor * gu;
    struct ggml_tensor * output;

    if (cache_hit) {
        // Reuse cached graph — skip graph build entirely
        graph_ctx = ctx->graph_cache.graph_ctx;
        graph = ctx->graph_cache.graph;

        // Use cached tensor pointers (avoids O(n) graph searches)
        lat = ctx->graph_cache.lat;
        ts = ctx->graph_cache.ts;
        te = ctx->graph_cache.te;
        pe = ctx->graph_cache.pe;
        gu = ctx->graph_cache.gu;
        output = ctx->graph_cache.output;

        // Store original latent dimensions for pre-patchified input
        if (pre_patchify) {
            ctx->orig_latent_w = latent->ne[0];
            ctx->orig_latent_h = latent->ne[1];
        }

        // Re-allocate graph memory for this step
        if (ctx->graph_cache.use_sched) {
            ggml_backend_sched_reset(ctx->graph_cache.sched);
            if (!ggml_backend_sched_alloc_graph(ctx->graph_cache.sched, graph)) {
                fprintf(stderr, "%s: failed to re-allocate cached graph (sched)\n", __func__);
                dit_invalidate_graph_cache(ctx);
                return nullptr;
            }
        } else {
            if (!ggml_gallocr_alloc_graph(ctx->graph_cache.galloc, graph)) {
                fprintf(stderr, "%s: failed to re-allocate cached graph\n", __func__);
                dit_invalidate_graph_cache(ctx);
                return nullptr;
            }
        }
    } else {
        // Cache miss — invalidate old cache and build new graph
        dit_invalidate_graph_cache(ctx);

        size_t graph_ctx_size = is_large_model ? (size_t)256 * 1024 * 1024 : (size_t)64 * 1024 * 1024;
        struct ggml_init_params graph_params = {
            /*.mem_size   = */ graph_ctx_size,
            /*.mem_buffer = */ nullptr,
            /*.no_alloc   = */ true,
        };

        graph_ctx = ggml_init(graph_params);
        if (!graph_ctx) {
            fprintf(stderr, "%s: failed to create graph context\n", __func__);
            return nullptr;
        }

        size_t graph_size = is_large_model ? 65536 : GGML_DEFAULT_GRAPH_SIZE;
        graph = ggml_new_graph_custom(graph_ctx, graph_size, false);

        // Create input tensors (batch-aware for CFG batching)
        int64_t batch_size = (ggml_n_dims(latent) >= 4) ? latent->ne[3] : 1;
        if (pre_patchify) {
            int64_t C_in = latent->ne[2];
            int64_t D_patch = C_in * p_fwd * p_fwd;
            int64_t pW_lat = latent->ne[0] / p_fwd;
            int64_t pH_lat = latent->ne[1] / p_fwd;
            int64_t N_patch = pW_lat * pH_lat;
            if (batch_size > 1) {
                lat = ggml_new_tensor_3d(graph_ctx, GGML_TYPE_F32, D_patch, N_patch, batch_size);
            } else {
                lat = ggml_new_tensor_2d(graph_ctx, GGML_TYPE_F32, D_patch, N_patch);
            }
        } else {
            if (batch_size > 1) {
                lat = ggml_new_tensor_4d(graph_ctx, GGML_TYPE_F32,
                    latent->ne[0], latent->ne[1], latent->ne[2], batch_size);
            } else {
                lat = ggml_new_tensor_3d(graph_ctx, GGML_TYPE_F32,
                    latent->ne[0], latent->ne[1], latent->ne[2]);
            }
        }
        ggml_set_name(lat, "latent_input");
        ggml_set_input(lat);

        ts = ggml_new_tensor_1d(graph_ctx, GGML_TYPE_F32, batch_size);
        ggml_set_name(ts, "timestep_input");
        ggml_set_input(ts);

        int64_t te_batch = (ggml_n_dims(text_embed) >= 3) ? text_embed->ne[2] : 1;
        if (te_batch > 1) {
            te = ggml_new_tensor_3d(graph_ctx, GGML_TYPE_F32,
                text_embed->ne[0], text_embed->ne[1], te_batch);
        } else {
            te = ggml_new_tensor_2d(graph_ctx, GGML_TYPE_F32,
                text_embed->ne[0], text_embed->ne[1]);
        }
        ggml_set_name(te, "text_embed_input");
        ggml_set_input(te);

        pe = nullptr;
        bool has_pooled_proj = (ctx->pooled_text_embed.mlp1 || ctx->pooled_embed_proj);
        if (pooled_embed && has_pooled_proj) {
            pe = ggml_new_tensor_1d(graph_ctx, GGML_TYPE_F32, pooled_embed->ne[0]);
            ggml_set_name(pe, "pooled_embed_input");
            ggml_set_input(pe);
        }

        gu = nullptr;
        bool has_guidance = (ctx->params.guidance_embed && ctx->guidance_embed.mlp1);
        if (guidance && has_guidance) {
            gu = ggml_new_tensor_1d(graph_ctx, GGML_TYPE_F32, 1);
            ggml_set_name(gu, "guidance_input");
            ggml_set_input(gu);
        }

        if (pre_patchify) {
            ctx->orig_latent_w = latent->ne[0];
            ctx->orig_latent_h = latent->ne[1];
        }

        // Build computation graph
        output = llama_dit_build_graph(ctx, graph_ctx, graph, lat, ts, te, pe, gu);
        if (!output) {
            fprintf(stderr, "%s: failed to build graph\n", __func__);
            ggml_free(graph_ctx);
            return nullptr;
        }
        ggml_set_output(output);
        ggml_set_name(output, "output");

        // Create graph allocator — use scheduler for NPU+CPU, gallocr for single-backend
        bool use_npu_sched = (ctx->backend_npu != nullptr && ctx->backend_cpu != nullptr);

        ggml_gallocr_t galloc = nullptr;
        ggml_backend_sched_t sched = nullptr;

        if (use_npu_sched) {
            // NPU + CPU scheduler: NPU handles MUL_MAT, CPU handles everything else
            // Both use UMA/host memory, so graph splits have zero data transfer cost
            ggml_backend_t backends[] = { ctx->backend_npu, ctx->backend_cpu };
            ggml_backend_buffer_type_t buftypes[] = {
                ggml_backend_get_default_buffer_type(ctx->backend_npu),
                ggml_backend_get_default_buffer_type(ctx->backend_cpu)
            };
            sched = ggml_backend_sched_new(backends, buftypes, 2, graph_size, false, true);
            if (!sched) {
                fprintf(stderr, "%s: failed to create backend scheduler (NPU+CPU)\n", __func__);
                ggml_free(graph_ctx);
                return nullptr;
            }
            if (!ggml_backend_sched_alloc_graph(sched, graph)) {
                fprintf(stderr, "%s: failed to allocate graph (sched)\n", __func__);
                ggml_backend_sched_free(sched);
                ggml_free(graph_ctx);
                return nullptr;
            }
            int n_splits = ggml_backend_sched_get_n_splits(sched);
            fprintf(stderr, "%s: NPU+CPU scheduler: %d graph splits\n", __func__, n_splits);
        } else {
            // Single-backend execution (no graph splits)
            galloc = ggml_gallocr_new(
                ggml_backend_get_default_buffer_type(ctx->backend));
            if (!galloc) {
                fprintf(stderr, "%s: failed to create graph allocator\n", __func__);
                ggml_free(graph_ctx);
                return nullptr;
            }
            if (!ggml_gallocr_reserve(galloc, graph) ||
                !ggml_gallocr_alloc_graph(galloc, graph)) {
                fprintf(stderr, "%s: failed to allocate graph\n", __func__);
                ggml_gallocr_free(galloc);
                ggml_free(graph_ctx);
                return nullptr;
            }
        }

        // Cache everything for reuse (including tensor pointers to avoid O(n) searches)
        ctx->graph_cache.graph_ctx = graph_ctx;
        ctx->graph_cache.graph = graph;
        ctx->graph_cache.galloc = galloc;
        ctx->graph_cache.sched = sched;
        ctx->graph_cache.use_sched = use_npu_sched;
        ctx->graph_cache.lat = lat;
        ctx->graph_cache.ts = ts;
        ctx->graph_cache.te = te;
        ctx->graph_cache.pe = pe;
        ctx->graph_cache.gu = gu;
        ctx->graph_cache.output = output;
        ctx->graph_cache.rope_img_cos = nullptr;  // Populated on first RoPE copy
        ctx->graph_cache.rope_img_sin = nullptr;
        ctx->graph_cache.rope_txt_cos = nullptr;
        ctx->graph_cache.rope_txt_sin = nullptr;
        ctx->graph_cache.pixart_sincos_pe = nullptr;  // Populated on first PixArt forward
        ctx->graph_cache.ref_lat = nullptr;
        ctx->graph_cache.ref_ts = nullptr;
        ctx->graph_cache.lat_ne[0] = latent->ne[0];
        ctx->graph_cache.lat_ne[1] = latent->ne[1];
        ctx->graph_cache.lat_ne[2] = latent->ne[2];
        ctx->graph_cache.lat_ne[3] = lat_batch;
        ctx->graph_cache.te_ne[0] = text_embed->ne[0];
        ctx->graph_cache.te_ne[1] = text_embed->ne[1];
        ctx->graph_cache.te_ne[2] = te_batch;
        ctx->graph_cache.ref_ne[0] = 0;
        ctx->graph_cache.ref_ne[1] = 0;
        ctx->graph_cache.ref_ne[2] = 0;
        ctx->graph_cache.valid = true;
    }

    // --- Common path: copy inputs, compute, copy output ---

    // Pre-compute RoPE tables for models using native 3D RoPE (Qwen-Image, Wan)
    bool is_qwen_fwd = (ctx->params.type == LLAMA_DIT_QWEN_IMAGE ||
                        ctx->params.type == LLAMA_DIT_QWEN_IMAGE_EDIT);
    bool is_qwen21_fwd = ctx->params.type == LLAMA_DIT_QWEN_IMAGE_21;
    bool is_wan_fwd = (ctx->params.type == LLAMA_DIT_WAN);
    bool is_hunyuan_fwd = (ctx->params.type == LLAMA_DIT_HUNYUAN_VIDEO);
    bool is_hunyuan_dit_fwd = (ctx->params.type == LLAMA_DIT_HUNYUAN_DIT);
    bool is_ltx_video_fwd = (ctx->params.type == LLAMA_DIT_LTX_VIDEO);
    bool is_lumina2_fwd = (ctx->params.type == LLAMA_DIT_LUMINA2);
    bool is_mochi_fwd = (ctx->params.type == LLAMA_DIT_MOCHI);
    bool is_z_image_fwd = (ctx->params.type == LLAMA_DIT_Z_IMAGE);
    bool is_klein_fwd = (ctx->params.type == LLAMA_DIT_FLUX2_KLEIN);
    bool is_krea2_fwd = (ctx->params.type == LLAMA_DIT_KREA2);
    bool needs_3d_rope_fwd = (is_qwen_fwd || is_qwen21_fwd || is_wan_fwd || is_hunyuan_fwd || is_hunyuan_dit_fwd || is_ltx_video_fwd || is_lumina2_fwd || is_mochi_fwd || is_z_image_fwd || is_klein_fwd || is_krea2_fwd) && ctx->params.use_rope;
    dit_3d_rope_data rope_data;
    // Mochi: per-head learned RoPE (separate path from standard 3D RoPE)
    std::vector<float> mochi_rope_cos, mochi_rope_sin;
    if (is_mochi_fwd && needs_3d_rope_fwd) {
        int p = ctx->params.patch_size;
        int64_t lat_w = pre_patchify ? ctx->orig_latent_w : latent->ne[0];
        int64_t lat_h = pre_patchify ? ctx->orig_latent_h : latent->ne[1];
        int pH = (int)lat_h / p;
        int pW = (int)lat_w / p;
        int num_frames = ctx->num_frames;
        int pT = (num_frames > 1) ? num_frames : 1;
        int pW_per_frame = pW / pT;
        int img_seq = pT * pH * pW_per_frame;
        int num_heads = ctx->params.num_heads;
        int head_dim = ctx->params.head_dim;
        int half_dim = head_dim / 2;  // 64

        // Read pos_frequencies data from model tensor: [ne0=64, ne1=24, ne2=3]
        // pos_freq[f + h * half_dim + d * half_dim * num_heads]
        std::vector<float> pos_freq(3 * num_heads * half_dim, 0.0f);
        if (ctx->mochi_pos_frequencies) {
            ggml_backend_tensor_get(ctx->mochi_pos_frequencies, pos_freq.data(), 0,
                pos_freq.size() * sizeof(float));
        }

        // Compute positions [img_seq, 3] = (T, scaled_H, scaled_W)
        // Mochi scales spatial positions: scale = sqrt(target_area / (pH * pW_per_frame))
        float target_area = 36864.0f;  // 192*192
        float spatial_scale = sqrtf(target_area / (float)(pH * pW_per_frame));

        mochi_rope_cos.resize((size_t)half_dim * num_heads * img_seq);
        mochi_rope_sin.resize((size_t)half_dim * num_heads * img_seq);

        for (int t = 0; t < pT; t++) {
            for (int h = 0; h < pH; h++) {
                for (int w = 0; w < pW_per_frame; w++) {
                    int s = t * pH * pW_per_frame + h * pW_per_frame + w;
                    float pos[3] = {(float)t, (float)h * spatial_scale, (float)w * spatial_scale};

                    for (int head = 0; head < num_heads; head++) {
                        for (int f = 0; f < half_dim; f++) {
                            float freq = 0.0f;
                            for (int d = 0; d < 3; d++) {
                                freq += pos[d] * pos_freq[f + head * half_dim + d * half_dim * num_heads];
                            }
                            // Layout: [half_dim * num_heads, img_seq] = [ne0, ne1]
                            // flat_idx = (f + head * half_dim) + s * (half_dim * num_heads)
                            size_t idx = (size_t)(f + head * half_dim) + (size_t)s * half_dim * num_heads;
                            mochi_rope_cos[idx] = cosf(freq);
                            mochi_rope_sin[idx] = sinf(freq);
                        }
                    }
                }
            }
        }
    }
    if (needs_3d_rope_fwd && !is_mochi_fwd) {
        int p = ctx->params.patch_size;
        int64_t lat_w = pre_patchify ? ctx->orig_latent_w : latent->ne[0];
        int64_t lat_h = pre_patchify ? ctx->orig_latent_h : latent->ne[1];
        int pH = (int)lat_h / p;
        int pW = (int)lat_w / p;
        int txt_seq = (int)text_embed->ne[1];
        int head_dim = ctx->params.head_dim;

        if (is_hunyuan_dit_fwd) {
            // Hunyuan-DiT: 2D RoPE via 3D infra with temporal axis dim=0
            rope_data = dit_compute_3d_rope(1, pH, pW, txt_seq,
                head_dim, HUNYUAN_DIT_ROPE_AXES_DIMS, HUNYUAN_DIT_ROPE_THETA, false);
        } else if (is_hunyuan_fwd) {
            // HunyuanVideo: 3D RoPE with temporal dimension, theta=256
            int num_frames = ctx->num_frames;
            int pW_per_frame = (num_frames > 1) ? pW / num_frames : pW;
            rope_data = dit_compute_3d_rope(num_frames, pH, pW_per_frame, txt_seq,
                head_dim, HUNYUAN_ROPE_AXES_DIMS, HUNYUAN_ROPE_THETA, false);
        } else if (is_ltx_video_fwd) {
            // LTX Video: 3D RoPE with temporal dimension
            int num_frames = ctx->num_frames;
            int pW_per_frame = (num_frames > 1) ? pW / num_frames : pW;
            rope_data = dit_compute_3d_rope(num_frames, pH, pW_per_frame, txt_seq,
                head_dim, LTX_ROPE_AXES_DIMS, LTX_ROPE_THETA, false);
        } else if (is_lumina2_fwd) {
            // Lumina 2.0: Lumina2-specific RoPE (text: axis0=seq, axes1,2=0; image: axis0=cap_len, axes1,2=grid)
            rope_data = dit_compute_lumina2_rope(pH, pW, txt_seq,
                head_dim, LUMINA2_ROPE_AXES_DIMS, LUMINA2_ROPE_THETA);
        } else if (is_z_image_fwd) {
            // Z-Image: Lumina2-compatible RoPE (axes=[32,48,48], theta=256)
            rope_data = dit_compute_lumina2_rope(pH, pW, txt_seq,
                head_dim, Z_IMAGE_ROPE_AXES_DIMS, Z_IMAGE_ROPE_THETA);
        } else if (is_krea2_fwd) {
            // Krea-2-Turbo: 3-axis RoPE (axes=[32,48,48], theta=1000). Image tokens
            // get (0, h, w); text tokens get (0,0,0), i.e. no rotation at all.
            if (ctx->krea2_ref_ntok > 0) {
                // In-context references: the image half is [ref_1..ref_N | target]
                // with per-token FLOAT positions -- frame i+1 and a centered,
                // possibly half-integer (h, w) offset for ref i. A reference grid
                // larger than the target on either axis cannot be centered by the
                // node's rule either, so it is REFUSED rather than clamped.
                int64_t sum_tok = 0;
                for (const auto & g : ctx->krea2_ref_grids) {
                    if (g.gh <= 0 || g.gw <= 0 || g.gh > pH || g.gw > pW) {
                        fprintf(stderr, "%s: krea2 reference grid %dx%d does not fit inside the "
                            "%dx%d target grid -- refusing\n", __func__, g.gh, g.gw, pH, pW);
                        return nullptr;
                    }
                    sum_tok += (int64_t)g.gh * g.gw;
                }
                if (sum_tok != ctx->krea2_ref_ntok) {
                    fprintf(stderr, "%s: krea2 reference grids cover %lld tokens but %lld are "
                        "installed -- refusing\n", __func__, (long long)sum_tok,
                        (long long)ctx->krea2_ref_ntok);
                    return nullptr;
                }
                std::vector<dit_krea2_token_pos> img_pos;
                dit_krea2_build_ref_positions(pH, pW, ctx->krea2_ref_grids.data(),
                                              (int)ctx->krea2_ref_grids.size(), img_pos);
                rope_data = dit_compute_krea2_rope_tokens(img_pos, txt_seq,
                    head_dim, KREA2_ROPE_AXES_DIMS, KREA2_ROPE_THETA);
            } else {
                rope_data = dit_compute_krea2_rope(pH, pW, txt_seq,
                    head_dim, KREA2_ROPE_AXES_DIMS, KREA2_ROPE_THETA);
            }
        } else if (is_klein_fwd) {
            // FLUX2 Klein: 4-axis factored RoPE (axes=[32,32,32,32], theta=2000)
            // Image: T(=0), H(=row), W(=col), L(=0); Text: T,H,W(=0), L(=seq pos)
            if (!ctx->klein_ref_grids.empty()) {
                // Reference conditioning: the latent is a flat token sequence
                // ([N_total, 1, C]) whose true geometry lives in the grids.
                // grids[0] is the generated latent at T=0; each reference gets
                // its own grid at T=10+10i. The graph is geometry-blind beyond
                // this table, which is what makes the flat-sequence trick safe.
                const auto & g0 = ctx->klein_ref_grids[0];
                rope_data = dit_compute_klein_rope(g0.h, g0.w,
                    head_dim, KLEIN_ROPE_AXES_DIMS, KLEIN_ROPE_THETA, txt_seq);
                for (size_t gi = 1; gi < ctx->klein_ref_grids.size(); gi++) {
                    const auto & g = ctx->klein_ref_grids[gi];
                    dit_klein_rope_append_grid(rope_data, g.t_pos, g.h, g.w,
                        head_dim, KLEIN_ROPE_AXES_DIMS, KLEIN_ROPE_THETA);
                }
                if ((int64_t)pH * pW != rope_data.img_seq) {
                    fprintf(stderr, "%s: Klein ref grids cover %lld tokens but the latent has %lld -- refusing\n",
                        __func__, (long long)rope_data.img_seq, (long long)((int64_t)pH * pW));
                    return nullptr;
                }
            } else {
                rope_data = dit_compute_klein_rope(pH, pW,
                    head_dim, KLEIN_ROPE_AXES_DIMS, KLEIN_ROPE_THETA, txt_seq);
            }
        } else if (is_wan_fwd) {
            // Wan: num_frames from context (set by video pipeline), spatial width per frame
            int num_frames = ctx->num_frames;
            int pW_per_frame = (num_frames > 1) ? pW / num_frames : pW;
            rope_data = dit_compute_3d_rope(num_frames, pH, pW_per_frame, txt_seq,
                head_dim, WAN_ROPE_AXES_DIMS, WAN_ROPE_THETA, false);
        } else if (is_qwen21_fwd) {
            // 2.1 uses one joint position table. Text occupies the advancing
            // diagonal prefix; target image positions are a centered H/W grid
            // after that prefix, as specified by QwenImage21Layout.
            rope_data = dit_compute_qwen21_rope(pH, pW, txt_seq, head_dim,
                QWEN_ROPE_AXES_DIMS, QWEN_ROPE_THETA);
            if (!ctx->qwen21_refs.empty()) {
                const auto & layout = ctx->qwen21_layout;
                rope_data.txt_seq = layout.prefix_len;
                const int hd = head_dim / 2;
                rope_data.txt_cos.resize((size_t)layout.prefix_len * hd);
                rope_data.txt_sin.resize((size_t)layout.prefix_len * hd);
                for (size_t i = 0; i < layout.image_ids.size(); ++i) {
                    float * co = i < (size_t)layout.prefix_len ? rope_data.txt_cos.data() + i * hd :
                        rope_data.img_cos.data() + (i - layout.prefix_len) * hd;
                    float * si = i < (size_t)layout.prefix_len ? rope_data.txt_sin.data() + i * hd :
                        rope_data.img_sin.data() + (i - layout.prefix_len) * hd;
                    const float positions[] = {layout.frame[i], layout.height[i], layout.width[i]};
                    int offset = 0;
                    for (int axis = 0; axis < 3; ++axis) {
                        dit_compute_1d_rope_freqs(co + offset, si + offset, &positions[axis], 1,
                            QWEN_ROPE_AXES_DIMS[axis], QWEN_ROPE_THETA);
                        offset += QWEN_ROPE_AXES_DIMS[axis] / 2;
                    }
                }
            }
        } else {
            rope_data = dit_compute_3d_rope(1, pH, pW, txt_seq, head_dim,
                QWEN_ROPE_AXES_DIMS, QWEN_ROPE_THETA, QWEN_ROPE_SCALE);
        }

        if (dit_debug) {
            fprintf(stderr, "%s: computed 3D RoPE tables: img_seq=%lld, txt_seq=%lld, half_dim=%lld\n",
                __func__, (long long)rope_data.img_seq, (long long)rope_data.txt_seq, (long long)rope_data.half_dim);
            fprintf(stderr, "%s: patch grid: %dx%d, text_seq: %d, txt_id_start: %d\n",
                __func__, pW, pH, txt_seq, std::max(pH, pW));
        }
    }

    // Copy input data to allocated tensors (batch-aware)
    if (pre_patchify) {
        int64_t W = latent->ne[0];
        int64_t H = latent->ne[1];
        int64_t C_in = latent->ne[2];
        int64_t pW = W / p_fwd;
        int64_t pH = H / p_fwd;
        int64_t D_patch = C_in * p_fwd * p_fwd;
        int64_t N_patch = pW * pH;
        int64_t sample_elems = W * H * C_in;
        int64_t patch_elems = D_patch * N_patch;

        // Patchify input dimension ordering depends on x_embedder type:
        //   Linear x_embedder (Z-Image/Lumina2): D is (p_h, p_w, C) — channel-last
        //   Conv2d x_embedder (FLUX/SD3/PixArt/Qwen/Wan): D is (C, p_h, p_w) — channel-first
        bool patchify_channel_last = (ctx->params.type == LLAMA_DIT_Z_IMAGE ||
                                      ctx->params.type == LLAMA_DIT_LUMINA2);

        std::vector<float> patchified(patch_elems * lat_batch);
        for (int64_t b = 0; b < lat_batch; b++) {
            const float * src = (const float *)latent->data + b * sample_elems;
            float * dst = patchified.data() + b * patch_elems;
            for (int64_t ph_idx = 0; ph_idx < pH; ph_idx++) {
                for (int64_t pw_idx = 0; pw_idx < pW; pw_idx++) {
                    int64_t n = ph_idx * pW + pw_idx;
                    for (int64_t c = 0; c < C_in; c++) {
                        for (int dh = 0; dh < p_fwd; dh++) {
                            for (int dw = 0; dw < p_fwd; dw++) {
                                // Channel-last: d = dh*p*C + dw*C + c  (Lumina2/Z-Image/Wan/SD3)
                                // Channel-first: d = c*p*p + dh*p + dw  (FLUX/Chroma/Qwen)
                                int64_t d = patchify_channel_last
                                    ? dh * p_fwd * C_in + dw * C_in + c
                                    : c * p_fwd * p_fwd + dh * p_fwd + dw;
                                int64_t w = pw_idx * p_fwd + dw;
                                int64_t h = ph_idx * p_fwd + dh;
                                int64_t src_idx = w + h * W + c * W * H;
                                dst[d + n * D_patch] = src[src_idx];
                            }
                        }
                    }
                }
            }
        }
        ggml_backend_tensor_set(lat, patchified.data(), 0, patchified.size() * sizeof(float));
    } else {
        ggml_backend_tensor_set(lat, latent->data, 0, ggml_nbytes(latent));
    }
    // Z-Image uses reversed time convention: t=0 is noise, t=1 is clean
    // Pipeline passes sigma (1=noise, 0=clean), need (1-sigma) for Z-Image model
    if (is_z_image_fwd) {
        int64_t n_ts = ggml_nelements(timestep);
        std::vector<float> ts_data(n_ts);
        memcpy(ts_data.data(), timestep->data, n_ts * sizeof(float));
        for (int64_t i = 0; i < n_ts; i++) {
            ts_data[i] = 1.0f - ts_data[i];
        }
        ggml_backend_tensor_set(ts, ts_data.data(), 0, n_ts * sizeof(float));
    } else {
        ggml_backend_tensor_set(ts, timestep->data, 0, ggml_nbytes(timestep));
    }
    ggml_backend_tensor_set(te, text_embed->data, 0, ggml_nbytes(text_embed));
    if (pe && pooled_embed) {
        ggml_backend_tensor_set(pe, pooled_embed->data, 0, ggml_nbytes(pooled_embed));
    }
    if (gu && guidance) {
        ggml_backend_tensor_set(gu, guidance->data, 0, ggml_nbytes(guidance));
    }

    // PixArt-Sigma: compute and set 2D sinusoidal position embeddings
    {
        struct ggml_tensor * sincos_pe = cache_hit
            ? ctx->graph_cache.pixart_sincos_pe
            : ggml_graph_get_tensor(graph, "pixart_sincos_pos_embed");
        if (!cache_hit) {
            ctx->graph_cache.pixart_sincos_pe = sincos_pe;
        }
        if (sincos_pe) {
            int64_t embed_dim = sincos_pe->ne[0];
            int64_t num_patches = sincos_pe->ne[1];
            int64_t grid_h = (int64_t)sqrtf((float)num_patches);
            int64_t grid_w = num_patches / grid_h;

            // 2D sincos pos embed: [embed_dim, num_patches] in ggml column-major layout
            // For each patch at (h, w): concat(sincos_1d(h, D/2), sincos_1d(w, D/2))
            // sincos_1d: sin(pos * omega_i) for i=0..D/4-1, then cos(pos * omega_i)
            std::vector<float> pe_data(embed_dim * num_patches, 0.0f);
            int64_t half_dim = embed_dim / 2;  // D/2 for each of h, w
            int64_t quarter_dim = half_dim / 2;  // D/4 for sin, D/4 for cos

            for (int64_t patch = 0; patch < num_patches; patch++) {
                int64_t h = patch / grid_w;
                int64_t w = patch % grid_w;
                float pos_h = (float)h;
                float pos_w = (float)w;

                for (int64_t i = 0; i < quarter_dim; i++) {
                    double omega = 1.0 / pow(10000.0, (double)i / (double)quarter_dim);
                    // Width component first: [0, D/4) = sin, [D/4, D/2) = cos
                    // (matches diffusers' meshgrid(w,h) → grid[0]=W → emb_h=W)
                    pe_data[patch * embed_dim + i] = (float)sin(pos_w * omega);
                    pe_data[patch * embed_dim + quarter_dim + i] = (float)cos(pos_w * omega);
                    // Height component second: [D/2, 3D/4) = sin, [3D/4, D) = cos
                    pe_data[patch * embed_dim + half_dim + i] = (float)sin(pos_h * omega);
                    pe_data[patch * embed_dim + half_dim + quarter_dim + i] = (float)cos(pos_h * omega);
                }
            }
            ggml_backend_tensor_set(sincos_pe, pe_data.data(), 0, pe_data.size() * sizeof(float));
        }
    }

    // Copy RoPE tables to graph tensors (use cached pointers when available)
    if (needs_3d_rope_fwd) {
        struct ggml_tensor * ric, * ris, * rtc, * rts;
        if (cache_hit) {
            ric = ctx->graph_cache.rope_img_cos;
            ris = ctx->graph_cache.rope_img_sin;
            rtc = ctx->graph_cache.rope_txt_cos;
            rts = ctx->graph_cache.rope_txt_sin;
        } else {
            ric = ggml_graph_get_tensor(graph, "rope_img_cos");
            ris = ggml_graph_get_tensor(graph, "rope_img_sin");
            rtc = ggml_graph_get_tensor(graph, "rope_txt_cos");
            rts = ggml_graph_get_tensor(graph, "rope_txt_sin");
            ctx->graph_cache.rope_img_cos = ric;
            ctx->graph_cache.rope_img_sin = ris;
            ctx->graph_cache.rope_txt_cos = rtc;
            ctx->graph_cache.rope_txt_sin = rts;
        }
        if (is_mochi_fwd) {
            // Mochi: per-head learned RoPE (no text RoPE)
            if (ric) ggml_backend_tensor_set(ric, mochi_rope_cos.data(), 0, mochi_rope_cos.size() * sizeof(float));
            if (ris) ggml_backend_tensor_set(ris, mochi_rope_sin.data(), 0, mochi_rope_sin.size() * sizeof(float));
        } else {
            if (ric) ggml_backend_tensor_set(ric, rope_data.img_cos.data(), 0, rope_data.img_cos.size() * sizeof(float));
            if (ris) ggml_backend_tensor_set(ris, rope_data.img_sin.data(), 0, rope_data.img_sin.size() * sizeof(float));
            if (rtc) ggml_backend_tensor_set(rtc, rope_data.txt_cos.data(), 0, rope_data.txt_cos.size() * sizeof(float));
            if (rts) ggml_backend_tensor_set(rts, rope_data.txt_sin.data(), 0, rope_data.txt_sin.size() * sizeof(float));
        }
    }

    if (is_qwen21_fwd) {
        struct ggml_tensor * cm = ggml_graph_get_tensor(graph,
            ctx->use_flash_attn ? "qwen21_fa_mask" : "qwen21_block_causal_mask");
        if (!cm) {
            fprintf(stderr, "%s: Qwen-Image-2.1 graph lacks its segment mask\n", __func__);
            return nullptr;
        }
        const int64_t total = cm->ne[0];
        const int64_t text = text_embed->ne[1];
        if (cm->ne[1] != total || text > total) {
            fprintf(stderr, "%s: invalid Qwen-Image-2.1 mask geometry\n", __func__);
            return nullptr;
        }
        const auto & layout = ctx->qwen21_layout;
        if ((int64_t)layout.image_ids.size() != total) return nullptr;
        if (ctx->qwen21_mask_cached_seq != total ||
            ctx->qwen21_mask_cached_fa != ctx->use_flash_attn) {
            ctx->qwen21_mask_cached_seq = total;
            ctx->qwen21_mask_cached_fa = ctx->use_flash_attn;
            if (ctx->use_flash_attn) {
                ctx->qwen21_fa_mask_cache.assign((size_t)total * total, ggml_fp32_to_fp16(0.0f));
                const ggml_fp16_t masked = ggml_fp32_to_fp16(-INFINITY);
                for (int64_t q = 0; q < layout.prefix_len; ++q) {
                    for (int64_t k = q + 1; k < total; ++k) {
                        if (!layout.allows((size_t)q, (size_t)k))
                            ctx->qwen21_fa_mask_cache[(size_t)k + (size_t)q * total] = masked;
                    }
                }
            } else {
                ctx->qwen21_mask_cache.assign((size_t)total * total, 0.0f);
                for (int64_t q = 0; q < layout.prefix_len; ++q) {
                    for (int64_t k = q + 1; k < total; ++k) {
                        if (!layout.allows((size_t)q, (size_t)k))
                            ctx->qwen21_mask_cache[(size_t)k + (size_t)q * total] = QWEN21_MASKED_LOGIT;
                    }
                }
            }
        }
        const void * mask_data = ctx->use_flash_attn
            ? (const void *)ctx->qwen21_fa_mask_cache.data()
            : (const void *)ctx->qwen21_mask_cache.data();
        const size_t mask_bytes = (size_t)total * total *
            (ctx->use_flash_attn ? sizeof(ggml_fp16_t) : sizeof(float));
        ggml_backend_tensor_set(cm, mask_data, 0, mask_bytes);
        if (!ctx->qwen21_refs.empty()) {
            auto * ref = ggml_graph_get_tensor(graph, "qwen21_reference_latents");
            auto * rows = ggml_graph_get_tensor(graph, "qwen21_joint_rows");
            if (!ref || !rows) return nullptr;
            ggml_backend_tensor_set(ref, ctx->qwen21_refs.data(), 0, ctx->qwen21_refs.size() * sizeof(float));
            ggml_backend_tensor_set(rows, layout.source_rows.data(), 0, layout.source_rows.size() * sizeof(int32_t));
        }
        struct ggml_tensor * zt = ggml_graph_get_tensor(graph, "qwen21_zero_timestep");
        if (!zt) {
            fprintf(stderr, "%s: Qwen-Image-2.1 graph lacks the zero timestep input\n", __func__);
            return nullptr;
        }
        const float zero_value = 0.0f;
        ggml_backend_tensor_set(zt, &zero_value, 0, sizeof(float));
    }

    // Fill the Krea-2 in-context reference tokens (clean, patchified once per
    // generation by llama_dit_krea2_set_references and constant across the
    // sampling steps -- only the graph INPUT is refilled, so the cached graph
    // survives every step and both halves of a Base CFG step).
    if (is_krea2_fwd && ctx->krea2_ref_ntok > 0) {
        struct ggml_tensor * rp = ggml_graph_get_tensor(graph, "krea2_ref_patches");
        if (!rp) {
            fprintf(stderr, "%s: krea2 references are installed but the graph has no "
                "krea2_ref_patches tensor -- refusing (the forward would silently "
                "ignore the references)\n", __func__);
            return nullptr;
        }
        if ((size_t)ggml_nelements(rp) != ctx->krea2_ref_patches.size()) {
            fprintf(stderr, "%s: krea2 reference tensor holds %lld floats but %zu are "
                "installed -- refusing\n", __func__, (long long)ggml_nelements(rp),
                ctx->krea2_ref_patches.size());
            return nullptr;
        }
        ggml_backend_tensor_set(rp, ctx->krea2_ref_patches.data(), 0,
                                ctx->krea2_ref_patches.size() * sizeof(float));
    }

    // Fill the Krea-2 joint key-padding bias (text PAD keys -> -1e30, image keys -> 0)
    if (is_krea2_fwd && !ctx->krea2_text_mask.empty()) {
        struct ggml_tensor * kb = ggml_graph_get_tensor(graph, "krea2_attn_bias");
        if (!kb) {
            fprintf(stderr, "%s: krea2 text key-padding mask is installed but the graph has no "
                "krea2_attn_bias tensor -- refusing (PAD keys would stay live)\n", __func__);
            return nullptr;
        }
        {
            const int64_t n_txt = (int64_t)ctx->krea2_text_mask.size();
            const int64_t n_all = kb->ne[0];
            std::vector<float> bias((size_t)n_all, 0.0f);
            for (int64_t i = 0; i < n_txt && i < n_all; i++) {
                if (ctx->krea2_text_mask[i] < 0.5f) bias[i] = KREA2_MASKED_LOGIT;
            }
            ggml_backend_tensor_set(kb, bias.data(), 0, bias.size() * sizeof(float));
        }
    }

    // Fill linear attention ones tensor for Sana (normalization padding trick)
    if (ctx->params.type == LLAMA_DIT_SANA) {
        struct ggml_tensor * ones = ggml_graph_get_tensor(graph, "linear_attn_ones");
        if (ones) {
            size_t n_bytes = ggml_nbytes(ones);
            std::vector<float> ones_data(n_bytes / sizeof(float), 1.0f);
            ggml_backend_tensor_set(ones, ones_data.data(), 0, n_bytes);
        }
    }

    // Compute graph
    enum ggml_status status;
    if (ctx->graph_cache.use_sched) {
        status = ggml_backend_sched_graph_compute(ctx->graph_cache.sched, graph);
    } else {
        status = ggml_backend_graph_compute(ctx->backend, graph);
    }
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "%s: graph computation failed with status %d\n", __func__, (int)status);
        dit_invalidate_graph_cache(ctx);
        return nullptr;
    }

    // Debug: dump intermediate tensor stats
    {
        static int dit_stats_step = 0;
        if (dit_stats_debug && dit_stats_step < 3) {
            const char * dbg_names[] = {
                "dbg_t_emb", "dbg_after_patch_embed", "dbg_context_embed_out",
                "dbg_b0_silu_t", "dbg_b0_mod_raw",
                "dbg_b0_adaln1", "dbg_b0_gate1", "dbg_b0_gate2",
                "dbg_b0_attn_out", "dbg_b0_after_gate1",
                "dbg_b0_mlp_out", "dbg_b0_after_gate2",
                "dbg_block_0_img", "dbg_block_59_img",
                "dbg_after_norm_out",
                // Joint double block (SD3) debug tensors
                "dbg_b0j_img_adaln_raw", "dbg_b0j_img_after_adaln1",
                "dbg_b0j_img_q_prenorm", "dbg_b0j_img_k_prenorm",
                "dbg_b0j_img_q", "dbg_b0j_img_k",
                "dbg_b0j_img_attn_out", "dbg_b0j_img_out",
                // PixArt-specific debug tensors
                "dbg_px_patch", "dbg_px_caption", "dbg_px_adaln",
                "dbg_px_b0", "dbg_px_b4", "dbg_px_b8", "dbg_px_b12",
                "dbg_px_b13", "dbg_px_b16", "dbg_px_b20", "dbg_px_b24", "dbg_px_b27",
                "dbg_px_norm", "dbg_px_proj",
                nullptr
            };
            for (int i = 0; dbg_names[i]; i++) {
                struct ggml_tensor * t = ggml_graph_get_tensor(graph, dbg_names[i]);
                if (!t) continue;
                int64_t n = ggml_nelements(t);
                std::vector<float> data(n);
                ggml_backend_tensor_get(t, data.data(), 0, n * sizeof(float));
                float mn = data[0], mx = data[0], sum = 0;
                double ssq = 0;
                for (int64_t j = 0; j < n; j++) {
                    if (data[j] < mn) mn = data[j];
                    if (data[j] > mx) mx = data[j];
                    sum += data[j];
                    ssq += (double)data[j] * (double)data[j];
                }
                float mean = sum / (float)n;
                float std = (float)sqrt(ssq / (double)n - (double)mean * (double)mean);
                fprintf(stderr, "  [DIT_STATS step %d] %s [%lld,%lld]: min=%.4f max=%.4f mean=%.6f std=%.4f",
                    dit_stats_step, dbg_names[i],
                    (long long)t->ne[0], (long long)t->ne[1],
                    mn, mx, mean, std);
                // Print first 8 values for direct comparison
                fprintf(stderr, " vals=[");
                for (int64_t vi = 0; vi < 8 && vi < n; vi++) {
                    fprintf(stderr, "%.4f%s", data[vi], vi < 7 ? "," : "");
                }
                fprintf(stderr, "]\n");
            }
            // Also dump per-channel stats for the final output
            {
                int64_t n = ggml_nelements(output);
                std::vector<float> data(n);
                ggml_backend_tensor_get(output, data.data(), 0, n * sizeof(float));
                int64_t D_out = output->ne[0];
                int64_t N_out = output->ne[1];
                int pp = ctx->params.patch_size;
                int C_o = ctx->params.out_channels;
                for (int c = 0; c < C_o && c < 16; c++) {
                    float csum = 0;
                    int count = 0;
                    for (int dh = 0; dh < pp; dh++) {
                        for (int dw = 0; dw < pp; dw++) {
                            int64_t d = c * pp * pp + dh * pp + dw;
                            for (int64_t ni = 0; ni < N_out; ni++) {
                                csum += data[d + ni * D_out];
                                count++;
                            }
                        }
                    }
                    fprintf(stderr, "  [DIT_STATS step %d] output ch%d: mean=%.6f (count=%d)\n",
                        dit_stats_step, c, csum / count, count);
                }
            }
            // Dump binary tensors for Python verification
            {
                const char * dump_names[] = {
                    "dbg_after_patch_embed", "dbg_t_emb",
                    "dbg_b0j_img_adaln_raw", "dbg_b0j_img_after_adaln1",
                    "dbg_b0j_img_q_prenorm", "dbg_b0j_img_k_prenorm",
                    "dbg_b0j_img_q", "dbg_b0j_img_k",
                    "dbg_b0j_img_attn_out", "dbg_b0j_img_out",
                    nullptr
                };
                for (int i = 0; dump_names[i]; i++) {
                    struct ggml_tensor * t = ggml_graph_get_tensor(graph, dump_names[i]);
                    if (!t) continue;
                    int64_t nbytes = ggml_nelements(t) * sizeof(float);
                    std::vector<float> ddata(ggml_nelements(t));
                    ggml_backend_tensor_get(t, ddata.data(), 0, nbytes);
                    char fname[256];
                    snprintf(fname, sizeof(fname), "/tmp/dit_dbg_%s.bin", dump_names[i] + 4);  // skip "dbg_"
                    FILE * ff = fopen(fname, "wb");
                    if (ff) {
                        fwrite(ddata.data(), sizeof(float), ddata.size(), ff);
                        fclose(ff);
                    }
                }
                // Also dump the context embedder output (text stream input to block 0)
                struct ggml_tensor * ctx_out = ggml_graph_get_tensor(graph, "dbg_context_embed_out");
                if (ctx_out) {
                    int64_t nbytes = ggml_nelements(ctx_out) * sizeof(float);
                    std::vector<float> ddata(ggml_nelements(ctx_out));
                    ggml_backend_tensor_get(ctx_out, ddata.data(), 0, nbytes);
                    FILE * ff = fopen("/tmp/dit_dbg_context_embed_out.bin", "wb");
                    if (ff) {
                        fwrite(ddata.data(), sizeof(float), ddata.size(), ff);
                        fclose(ff);
                    }
                }
            }
            dit_stats_step++;
        }
    }

    // Debug: dump raw graph output before unpatchify (first call only)
    if (dit_stats_debug) {
        static int raw_dump_count = 0;
        if (raw_dump_count == 0) {
            int64_t n = ggml_nelements(output);
            std::vector<float> raw(n);
            ggml_backend_tensor_get(output, raw.data(), 0, n * sizeof(float));
            FILE * fr = fopen("/tmp/qwen_raw_output.bin", "wb");
            if (fr) {
                fwrite(raw.data(), sizeof(float), raw.size(), fr);
                fclose(fr);
                fprintf(stderr, "  dumped raw graph output [%lld, %lld] to /tmp/qwen_raw_output.bin\n",
                    (long long)output->ne[0], (long long)output->ne[1]);
            }
        }
        raw_dump_count++;
    }

    // Graph output is [D, N, B] where D = C_out * p * p.
    // Unpatchify on CPU to produce [W, H, C_out, B].
    //
    // Patch dimension ordering differs by model type:
    //   Wan/SD3/SD3.5/PixArt: D is (ph, pw, C) — channel-LAST (PyTorch reshape(h,w,p,p,c))
    //   FLUX/Chroma/Z-Image: D is (C, ph, pw) — channel-FIRST (einops (c ph pw))
    int p = ctx->params.patch_size;
    int C_out = ctx->params.out_channels;
    int64_t D = output->ne[0];
    int64_t N = output->ne[1];
    int64_t B_out = ggml_n_dims(output) >= 3 ? output->ne[2] : 1;
    int64_t orig_w = pre_patchify ? ctx->orig_latent_w : latent->ne[0];
    int64_t orig_h = pre_patchify ? ctx->orig_latent_h : latent->ne[1];
    int64_t pW = orig_w / p;
    int64_t pH = orig_h / p;
    int64_t W_out = pW * p;
    int64_t H_out = pH * p;

    bool channel_last_patches = (ctx->params.type == LLAMA_DIT_WAN ||
                                 ctx->params.type == LLAMA_DIT_PIXART_SIGMA ||
                                 ctx->params.type == LLAMA_DIT_SD3_MEDIUM ||
                                 ctx->params.type == LLAMA_DIT_SD3_LARGE ||
                                 ctx->params.type == LLAMA_DIT_SD35_MEDIUM ||
                                 ctx->params.type == LLAMA_DIT_SD35_LARGE ||
                                 ctx->params.type == LLAMA_DIT_SD35_LARGE_TURBO ||
                                 ctx->params.type == LLAMA_DIT_Z_IMAGE ||
                                 ctx->params.type == LLAMA_DIT_LUMINA2);

    std::vector<float> graph_out(ggml_nelements(output));
    ggml_backend_tensor_get(output, graph_out.data(), 0, graph_out.size() * sizeof(float));

    // DEBUG: print raw model output stats
    if (getenv("LLAMA_DEBUG_DIT")) {
        float vmin = graph_out[0], vmax = graph_out[0], vsum = 0;
        for (size_t i = 0; i < graph_out.size(); i++) {
            vmin = std::min(vmin, graph_out[i]);
            vmax = std::max(vmax, graph_out[i]);
            vsum += graph_out[i];
        }
        fprintf(stderr, "  [DIT OUTPUT] raw velocity: min=%.4f max=%.4f mean=%.4f n=%zu\n",
            vmin, vmax, vsum / graph_out.size(), graph_out.size());
        if (getenv("LLAMA_DUMP_DIT_OUT")) {
            FILE * f = fopen("/tmp/q21_vel_cpp.bin", "wb");
            if (f) {
                fwrite(graph_out.data(), sizeof(float), graph_out.size(), f);
                fclose(f);
                fprintf(stderr, "  [DIT OUTPUT] dumped velocity to /tmp/q21_vel_cpp.bin\n");
            }
        }

        // Print Z-Image intermediate tensor stats
        static int z_dbg_count = 0;
        if (z_dbg_count == 0) {
            const char * zdbg_names[] = {
                "zdbg_t_emb", "zdbg_after_patch_embed", "zdbg_after_cap_embed",
                "zdbg_after_noise_refiner", "zdbg_after_ctx_refiner",
                "zdbg_after_block_0", "zdbg_after_block_29",
                "zdbg_after_extract_img", "zdbg_final_adaln_scale",
                "zdbg_after_final_norm", "zdbg_after_final_proj",
                nullptr
            };
            for (int i = 0; zdbg_names[i]; i++) {
                struct ggml_tensor * t = ggml_graph_get_tensor(graph, zdbg_names[i]);
                if (!t) continue;
                int64_t n = ggml_nelements(t);
                std::vector<float> d(n);
                ggml_backend_tensor_get(t, d.data(), 0, n * sizeof(float));
                float tmin = d[0], tmax = d[0], tsum = 0, tsum2 = 0;
                for (int64_t j = 0; j < n; j++) {
                    tmin = std::min(tmin, d[j]);
                    tmax = std::max(tmax, d[j]);
                    tsum += d[j];
                    tsum2 += d[j] * d[j];
                }
                float tmean = tsum / n;
                float tstd = sqrtf(tsum2 / n - tmean * tmean);
                fprintf(stderr, "  [ZDBG] %s: shape=[%lld,%lld] min=%.4f max=%.4f mean=%.6f std=%.4f\n",
                    zdbg_names[i], (long long)t->ne[0], (long long)t->ne[1],
                    tmin, tmax, tmean, tstd);

                // Dump tensors to /tmp for Python comparison
                if (getenv("LLAMA_DUMP_ZDBG")) {
                    char fname[256];
                    snprintf(fname, sizeof(fname), "/tmp/%s.bin", zdbg_names[i]);
                    FILE * f = fopen(fname, "wb");
                    if (f) {
                        // Write shape: ne[0], ne[1]
                        int64_t ne0 = t->ne[0], ne1 = t->ne[1];
                        fwrite(&ne0, sizeof(int64_t), 1, f);
                        fwrite(&ne1, sizeof(int64_t), 1, f);
                        fwrite(d.data(), sizeof(float), n, f);
                        fclose(f);
                        fprintf(stderr, "  [ZDBG] dumped %s to %s (%lld floats)\n",
                            zdbg_names[i], fname, (long long)n);
                    }
                }
            }
        }
        z_dbg_count++;
    }

    // Krea-2 intermediate dump (LLAMA_KREA2_DUMP=<dir>): every tensor tagged
    // by dit_krea2_tag() is written as raw F32 with a 4x int64 shape header, so
    // the reference parity harness can bisect inside a block.
    // Lumina2 uses the same mechanism with the l2dbg_ prefix (LLAMA_LUMINA2_DUMP).
    const char * k2dir = dit_krea2_dump_dir();
    const char * l2dir = dit_lumina2_dump_dir();
    const char * q21dir = dit_qwen21_dump_dir();
    if (k2dir || l2dir || q21dir) {
        for (int gi = 0; gi < ggml_graph_n_nodes(graph); gi++) {
            struct ggml_tensor * t = ggml_graph_node(graph, gi);
            if (!t) continue;
            const char * tn = ggml_get_name(t);
            const char * dir = nullptr;
            if (k2dir && strncmp(tn, "k2dbg_", 6) == 0) dir = k2dir;
            else if (q21dir && strncmp(tn, "q21dbg_", 7) == 0) dir = q21dir;
            else if (l2dir && strncmp(tn, "l2dbg_", 6) == 0) dir = l2dir;
            if (!dir) continue;
            int64_t n = ggml_nelements(t);
            std::vector<float> d(n);
            ggml_backend_tensor_get(t, d.data(), 0, n * sizeof(float));
            char fname[512];
            snprintf(fname, sizeof(fname), "%s/sal_%s.bin", dir, tn);
            FILE * f = fopen(fname, "wb");
            if (!f) continue;
            fwrite(t->ne, sizeof(int64_t), 4, f);
            fwrite(d.data(), sizeof(float), n, f);
            fclose(f);
        }
    }

    struct ggml_tensor * result = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, W_out, H_out, C_out, B_out);

    float * out_data = (float *)result->data;
    for (int64_t b = 0; b < B_out; b++) {
        for (int64_t ph_idx = 0; ph_idx < pH; ph_idx++) {
            for (int64_t pw_idx = 0; pw_idx < pW; pw_idx++) {
                int64_t n = ph_idx * pW + pw_idx;
                for (int dc = 0; dc < C_out; dc++) {
                    for (int dh = 0; dh < p; dh++) {
                        for (int dw = 0; dw < p; dw++) {
                            // Wan: d = dh*(p*C) + dw*C + dc  (channel-last)
                            // Others: d = dc*(p*p) + dh*p + dw  (channel-first)
                            int64_t d = channel_last_patches
                                ? dh * p * C_out + dw * C_out + dc
                                : dc * p * p + dh * p + dw;
                            int64_t src_idx = d + n * D + b * D * N;
                            int64_t w = pw_idx * p + dw;
                            int64_t h = ph_idx * p + dh;
                            int64_t dst_idx = w + h * W_out + dc * W_out * H_out + b * W_out * H_out * C_out;
                            out_data[dst_idx] = graph_out[src_idx];
                        }
                    }
                }
            }
        }
    }


    // NOTE: graph_ctx, graph, and sched are NOT freed — they persist in ctx->graph_cache
    return result;
}

// Run the Krea-2-Turbo text-fusion refiner once per generation.
// See the declaration in llama-dit.h. Builds a standalone graph over the
// refiner weights (which live in this context), computes it on the DiT backend,
// and hands the fused stream back in the caller's ggml context.
struct ggml_tensor * llama_dit_krea2_fuse_text(
    struct llama_dit_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * taps,
    const float * text_mask
) {
    if (!ctx || !gctx || !taps) return nullptr;
    if (ctx->params.type != LLAMA_DIT_KREA2) {
        fprintf(stderr, "%s: not a Krea-2 DiT context\n", __func__);
        return nullptr;
    }
    if (ctx->krea2_refiner.layerwise.empty() || ctx->krea2_refiner.token.empty() ||
        !ctx->krea2_refiner.projector) {
        fprintf(stderr, "%s: krea2 text-fusion refiner not loaded\n", __func__);
        return nullptr;
    }

    const int   n_taps      = ctx->params.refiner_taps;
    const int   refiner_dim = ctx->params.refiner_dim;
    const int   num_heads   = ctx->params.refiner_heads;
    const int   head_dim    = refiner_dim / (num_heads > 0 ? num_heads : 1);
    const float norm_eps    = ctx->params.norm_eps;
    const int64_t txt_seq   = taps->ne[1];

    if (taps->ne[0] != (int64_t)n_taps * refiner_dim) {
        fprintf(stderr, "%s: taps have ne[0]=%lld, expected %d taps x %d dim = %d\n",
            __func__, (long long)taps->ne[0], n_taps, refiner_dim, n_taps * refiner_dim);
        return nullptr;
    }

    struct ggml_init_params gparams = {
        /*.mem_size   =*/ (size_t)128 * 1024 * 1024,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    struct ggml_context * graph_ctx = ggml_init(gparams);
    if (!graph_ctx) return nullptr;

    struct ggml_cgraph * graph = ggml_new_graph_custom(graph_ctx, 16384, false);

    struct ggml_tensor * taps_in = ggml_new_tensor_2d(graph_ctx, GGML_TYPE_F32,
        (int64_t)n_taps * refiner_dim, txt_seq);
    ggml_set_name(taps_in, "krea2_taps");
    ggml_set_input(taps_in);

    // `taps_in` is [n_taps*refiner_dim, txt_seq] with the taps laid out tap-major
    // INSIDE each token (element (d, tap, token) sits at ne0 = tap*refiner_dim + d;
    // see tests/krea2-parity-gen.py, which writes [txt][taps][rdim]). That is
    // exactly the memory order of a [refiner_dim, n_taps, txt_seq] tensor, and
    // taps_in is contiguous, so the stack the refiner wants is a pure reshape --
    // no per-tap view/cont/concat round trip.
    struct ggml_tensor * stacked = ggml_reshape_3d(graph_ctx, taps_in,
        refiner_dim, n_taps, txt_seq);

    // Key-padding bias for the TOKEN blocks only. `text_mask` is the reference's
    // `prompt_embeds_mask` (1.0 real / 0.0 PAD) over the same txt_seq axis; the
    // layerwise blocks are deliberately left unmasked (see Krea2TextFusion.forward).
    struct ggml_tensor * token_bias = nullptr;
    if (text_mask) {
        token_bias = ggml_new_tensor_1d(graph_ctx, GGML_TYPE_F32, txt_seq);
        ggml_set_name(token_bias, "krea2_token_bias");
        ggml_set_input(token_bias);
    }

    struct ggml_tensor * fused = dit_build_krea2_refiner_stacked(graph_ctx, &ctx->krea2_refiner,
        stacked, num_heads, head_dim, refiner_dim,
        ctx->params.refiner_ffn_hidden, norm_eps, token_bias, ctx);
    if (!fused) {
        ggml_free(graph_ctx);
        return nullptr;
    }
    ggml_set_output(fused);
    ggml_build_forward_expand(graph, fused);

    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));
    if (!galloc || !ggml_gallocr_reserve(galloc, graph) || !ggml_gallocr_alloc_graph(galloc, graph)) {
        fprintf(stderr, "%s: failed to allocate refiner graph\n", __func__);
        if (galloc) ggml_gallocr_free(galloc);
        ggml_free(graph_ctx);
        return nullptr;
    }

    ggml_backend_tensor_set(taps_in, taps->data, 0, ggml_nbytes(taps_in));
    if (token_bias) {
        std::vector<float> bias((size_t)txt_seq, 0.0f);
        for (int64_t i = 0; i < txt_seq; i++) {
            if (text_mask[i] < 0.5f) bias[i] = KREA2_MASKED_LOGIT;
        }
        ggml_backend_tensor_set(token_bias, bias.data(), 0, bias.size() * sizeof(float));
    }

    enum ggml_status status = ggml_backend_graph_compute(ctx->backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "%s: refiner graph computation failed (%d)\n", __func__, (int)status);
        ggml_gallocr_free(galloc);
        ggml_free(graph_ctx);
        return nullptr;
    }

    struct ggml_tensor * result = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, refiner_dim, txt_seq);
    ggml_backend_tensor_get(fused, result->data, 0, ggml_nbytes(result));

    ggml_gallocr_free(galloc);
    ggml_free(graph_ctx);

    return result;
}

void llama_dit_krea2_set_text_mask(
    struct llama_dit_ctx * ctx,
    const float * mask,
    int n_tokens
) {
    if (!ctx) return;
    // Only the PRESENCE and the LENGTH of the mask are graph topology: present
    // adds one bias tensor per block, and the length has to match the text axis.
    // The mask VALUES are not -- `krea2_attn_bias` is a graph INPUT that
    // llama_dit_forward refills from krea2_text_mask on every call, cache hit
    // included. So a content-only change must NOT invalidate: Krea-2 Base swaps
    // cond/uncond mask content three times per step, and invalidating on content
    // rebuilt the whole 28-block graph on all 56 forwards of a render.
    if (!mask || n_tokens <= 0) {
        if (!ctx->krea2_text_mask.empty()) {
            ctx->krea2_text_mask.clear();
            ctx->graph_cache.valid = false;   // present -> absent: topology change
        }
        return;
    }
    const bool topology_change = ctx->krea2_text_mask.empty() ||
                                 (int)ctx->krea2_text_mask.size() != n_tokens;
    ctx->krea2_text_mask.assign(mask, mask + n_tokens);
    if (topology_change) {
        ctx->graph_cache.valid = false;
    }
}

// Test hook; see src/llama-dit-internal.h.
bool llama_dit_graph_cache_is_valid(const struct llama_dit_ctx * ctx) {
    return ctx && ctx->graph_cache.valid;
}

struct ggml_tensor * llama_dit_forward_batch(
    struct llama_dit_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * latents,
    const struct ggml_tensor * timesteps,
    const struct ggml_tensor * text_embeds,
    const struct ggml_tensor * pooled_embeds,
    const struct ggml_tensor * guidances
) {
    return llama_dit_forward(ctx, gctx, latents, timesteps, text_embeds, pooled_embeds, guidances);
}

struct ggml_tensor * llama_dit_forward_cached(
    struct llama_dit_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * latent,
    const struct ggml_tensor * timestep,
    const struct ggml_tensor * text_embed,
    const struct ggml_tensor * pooled_embed,
    const struct ggml_tensor * guidance,
    int step
) {
    if (!ctx || !gctx || !latent) return nullptr;

    // Check if this step should use cached output
    if (llama_dit_cache_should_skip(ctx, step)) {
        // Return cached output from previous full step
        struct ggml_tensor * result = ggml_new_tensor_4d(gctx, GGML_TYPE_F32,
            ctx->step_cache.output_ne[0], ctx->step_cache.output_ne[1],
            ctx->step_cache.output_ne[2], ctx->step_cache.output_ne[3]);
        memcpy(result->data, ctx->step_cache.cached_output.data(),
            ctx->step_cache.cached_output.size() * sizeof(float));
        return result;
    }

    // Full step: compute normally
    struct ggml_tensor * result = llama_dit_forward(
        ctx, gctx, latent, timestep, text_embed, pooled_embed, guidance);

    if (result && ctx->step_cache.active) {
        // Cache the output for future cached steps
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

// Forward pass with reference image conditioning (Qwen-Image Edit mode)
// Uses dual timestep embedding: actual timestep for current patches,
// zero timestep for reference patches (fully denoised).
struct ggml_tensor * llama_dit_forward_edit(
    struct llama_dit_ctx * ctx,
    struct ggml_context * gctx,
    const struct ggml_tensor * latent,
    const struct ggml_tensor * timestep,
    const struct ggml_tensor * text_embed,
    const struct ggml_tensor * pooled_embed,
    const struct ggml_tensor * guidance,
    const struct ggml_tensor * ref_latent,
    const struct ggml_tensor * modulate_index
) {
    if (!ctx || !gctx || !latent || !timestep || !text_embed || !ref_latent) {
        return nullptr;
    }
    (void)modulate_index; // Reserved for future inpainting; currently uses positional split

    const auto & params = ctx->params;
    int hidden_size = params.hidden_size;
    int num_heads = params.num_heads;
    int head_dim = params.head_dim;
    float norm_eps = params.norm_eps;
    int p = params.patch_size;

    int64_t C_in = latent->ne[2];
    int64_t W_lat = latent->ne[0];
    int64_t H_lat = latent->ne[1];
    int64_t D_patch = C_in * p * p;
    int64_t pW = W_lat / p;
    int64_t pH = H_lat / p;
    int64_t N_curr = pW * pH;
    int64_t N_ref = N_curr;
    int64_t N_total = N_curr + N_ref;
    int64_t half_dim = head_dim / 2;

    // Check if we can reuse the cached graph (edit mode: ref_ne[0] > 0)
    bool cache_hit = ctx->graph_cache.valid &&
        ctx->graph_cache.lat_ne[0] == latent->ne[0] &&
        ctx->graph_cache.lat_ne[1] == latent->ne[1] &&
        ctx->graph_cache.lat_ne[2] == latent->ne[2] &&
        ctx->graph_cache.te_ne[0] == text_embed->ne[0] &&
        ctx->graph_cache.te_ne[1] == text_embed->ne[1] &&
        ctx->graph_cache.ref_ne[0] == ref_latent->ne[0] &&
        ctx->graph_cache.ref_ne[1] == ref_latent->ne[1] &&
        ctx->graph_cache.ref_ne[2] == ref_latent->ne[2];

    struct ggml_context * graph_ctx;
    struct ggml_cgraph * graph;
    struct ggml_tensor * lat_curr;
    struct ggml_tensor * lat_ref_t;
    struct ggml_tensor * ts;
    struct ggml_tensor * ts_ref;
    struct ggml_tensor * te;
    struct ggml_tensor * pe;
    struct ggml_tensor * gu;
    struct ggml_tensor * output;

    if (cache_hit) {
        // Reuse cached graph — use cached tensor pointers
        graph_ctx = ctx->graph_cache.graph_ctx;
        graph = ctx->graph_cache.graph;

        lat_curr  = ctx->graph_cache.lat;
        lat_ref_t = ctx->graph_cache.ref_lat;
        ts        = ctx->graph_cache.ts;
        ts_ref    = ctx->graph_cache.ref_ts;
        te        = ctx->graph_cache.te;
        pe        = ctx->graph_cache.pe;
        gu        = ctx->graph_cache.gu;
        output    = ctx->graph_cache.output;

        if (ctx->graph_cache.use_sched) {
            ggml_backend_sched_reset(ctx->graph_cache.sched);
            if (!ggml_backend_sched_alloc_graph(ctx->graph_cache.sched, graph)) {
                fprintf(stderr, "%s: failed to re-allocate cached graph (sched)\n", __func__);
                dit_invalidate_graph_cache(ctx);
                return nullptr;
            }
        } else {
            if (!ggml_gallocr_alloc_graph(ctx->graph_cache.galloc, graph)) {
                fprintf(stderr, "%s: failed to re-allocate cached graph\n", __func__);
                dit_invalidate_graph_cache(ctx);
                return nullptr;
            }
        }
    } else {
        // Cache miss — invalidate old cache and build new graph
        dit_invalidate_graph_cache(ctx);

        size_t graph_ctx_size = (size_t)512 * 1024 * 1024;
        struct ggml_init_params graph_params = {
            /*.mem_size   = */ graph_ctx_size,
            /*.mem_buffer = */ nullptr,
            /*.no_alloc   = */ true,
        };
        graph_ctx = ggml_init(graph_params);
        if (!graph_ctx) {
            fprintf(stderr, "%s: failed to create graph context\n", __func__);
            return nullptr;
        }

        graph = ggml_new_graph_custom(graph_ctx, 131072, false);

        // Create input tensors
        lat_curr = ggml_new_tensor_2d(graph_ctx, GGML_TYPE_F32, D_patch, N_curr);
        ggml_set_name(lat_curr, "lat_curr_input");
        ggml_set_input(lat_curr);

        lat_ref_t = ggml_new_tensor_2d(graph_ctx, GGML_TYPE_F32, D_patch, N_ref);
        ggml_set_name(lat_ref_t, "lat_ref_input");
        ggml_set_input(lat_ref_t);

        ts = ggml_new_tensor_1d(graph_ctx, GGML_TYPE_F32, 1);
        ggml_set_name(ts, "timestep_input");
        ggml_set_input(ts);

        ts_ref = ggml_new_tensor_1d(graph_ctx, GGML_TYPE_F32, 1);
        ggml_set_name(ts_ref, "timestep_ref_input");
        ggml_set_input(ts_ref);

        te = ggml_new_tensor_2d(graph_ctx, GGML_TYPE_F32,
            text_embed->ne[0], text_embed->ne[1]);
        ggml_set_name(te, "text_embed_input");
        ggml_set_input(te);

        pe = nullptr;
        bool has_pooled_proj = (ctx->pooled_text_embed.mlp1 || ctx->pooled_embed_proj);
        if (pooled_embed && has_pooled_proj) {
            pe = ggml_new_tensor_1d(graph_ctx, GGML_TYPE_F32, pooled_embed->ne[0]);
            ggml_set_name(pe, "pooled_embed_input");
            ggml_set_input(pe);
        }

        gu = nullptr;
        bool has_guidance = (params.guidance_embed && ctx->guidance_embed.mlp1);
        if (guidance && has_guidance) {
            gu = ggml_new_tensor_1d(graph_ctx, GGML_TYPE_F32, 1);
            ggml_set_name(gu, "guidance_input");
            ggml_set_input(gu);
        }

        // --- Build graph ---
        int timestep_embed_dim = hidden_size;
        if (ctx->time_embed.mlp1) {
            timestep_embed_dim = (int)ctx->time_embed.mlp1->ne[0];
        }

        float t_scale = 1000.0f;
        struct ggml_tensor * t_emb_curr = llama_dit_timestep_embedding(graph_ctx, ts, timestep_embed_dim, t_scale);
        if (ctx->time_embed.mlp1) {
            t_emb_curr = dit_linear(graph_ctx, t_emb_curr, ctx->time_embed.mlp1, ctx->time_embed.mlp1_bias);
            t_emb_curr = dit_silu(graph_ctx, t_emb_curr);
            t_emb_curr = dit_linear(graph_ctx, t_emb_curr, ctx->time_embed.mlp2, ctx->time_embed.mlp2_bias);
        }

        struct ggml_tensor * t_emb_ref = llama_dit_timestep_embedding(graph_ctx, ts_ref, timestep_embed_dim, t_scale);
        if (ctx->time_embed.mlp1) {
            t_emb_ref = dit_linear(graph_ctx, t_emb_ref, ctx->time_embed.mlp1, ctx->time_embed.mlp1_bias);
            t_emb_ref = dit_silu(graph_ctx, t_emb_ref);
            t_emb_ref = dit_linear(graph_ctx, t_emb_ref, ctx->time_embed.mlp2, ctx->time_embed.mlp2_bias);
        }

        if (params.guidance_embed && gu && ctx->guidance_embed.mlp1) {
            struct ggml_tensor * g_emb = llama_dit_timestep_embedding(graph_ctx, gu, params.guidance_embed_dim, t_scale);
            g_emb = dit_linear(graph_ctx, g_emb, ctx->guidance_embed.mlp1, ctx->guidance_embed.mlp1_bias);
            g_emb = dit_silu(graph_ctx, g_emb);
            g_emb = dit_linear(graph_ctx, g_emb, ctx->guidance_embed.mlp2, ctx->guidance_embed.mlp2_bias);
            t_emb_curr = ggml_add(graph_ctx, t_emb_curr, g_emb);
        }
        if (pe && ctx->pooled_text_embed.mlp1) {
            struct ggml_tensor * p_emb = dit_linear(graph_ctx, pe, ctx->pooled_text_embed.mlp1, ctx->pooled_text_embed.mlp1_bias);
            p_emb = dit_silu(graph_ctx, p_emb);
            if (ctx->pooled_text_embed.mlp2) {
                p_emb = dit_linear(graph_ctx, p_emb, ctx->pooled_text_embed.mlp2, ctx->pooled_text_embed.mlp2_bias);
            }
            t_emb_curr = ggml_add(graph_ctx, t_emb_curr, p_emb);
        }

        struct ggml_tensor * x_curr_proj = dit_linear(graph_ctx, lat_curr,
            ctx->patch_embed.proj, ctx->patch_embed.proj_bias);
        struct ggml_tensor * x_ref_proj = dit_linear(graph_ctx, lat_ref_t,
            ctx->patch_embed.proj, ctx->patch_embed.proj_bias);

        struct ggml_tensor * x = ggml_concat(graph_ctx, x_curr_proj, x_ref_proj, 1);

        struct ggml_tensor * txt = te;
        if (ctx->text_embed.norm) {
            struct ggml_tensor * txt_norm_w = ctx->text_embed.norm;
            if (txt_norm_w->type != GGML_TYPE_F32) {
                txt_norm_w = ggml_cast(graph_ctx, txt_norm_w, GGML_TYPE_F32);
            }
            txt = ggml_rms_norm(graph_ctx, txt, norm_eps);
            txt = ggml_mul(graph_ctx, txt, txt_norm_w);
        }
        if (ctx->text_embed.proj) {
            struct ggml_tensor * txt_proj = ggml_mul_mat(graph_ctx, ctx->text_embed.proj, txt);
            if (ctx->text_embed.proj_bias) {
                txt = ggml_add(graph_ctx, txt_proj, ctx->text_embed.proj_bias);
            } else {
                txt = txt_proj;
            }
        }

        int64_t txt_seq = te->ne[1];
        dit_rope_tensors qwen_rope = {};
        if (params.use_rope) {
            qwen_rope.img_cos = ggml_new_tensor_2d(graph_ctx, GGML_TYPE_F32, half_dim, N_total);
            ggml_set_name(qwen_rope.img_cos, "rope_img_cos");
            ggml_set_input(qwen_rope.img_cos);

            qwen_rope.img_sin = ggml_new_tensor_2d(graph_ctx, GGML_TYPE_F32, half_dim, N_total);
            ggml_set_name(qwen_rope.img_sin, "rope_img_sin");
            ggml_set_input(qwen_rope.img_sin);

            qwen_rope.txt_cos = ggml_new_tensor_2d(graph_ctx, GGML_TYPE_F32, half_dim, txt_seq);
            ggml_set_name(qwen_rope.txt_cos, "rope_txt_cos");
            ggml_set_input(qwen_rope.txt_cos);

            qwen_rope.txt_sin = ggml_new_tensor_2d(graph_ctx, GGML_TYPE_F32, half_dim, txt_seq);
            ggml_set_name(qwen_rope.txt_sin, "rope_txt_sin");
            ggml_set_input(qwen_rope.txt_sin);
        }

        for (int i = 0; i < params.num_mmdit_blocks; i++) {
            if (i < (int)ctx->mmdit_blocks.size()) {
                dit_build_qwen_mmdit_block_edit(graph_ctx, &x, &txt,
                    t_emb_curr, t_emb_ref, (int)N_curr, (int)N_ref,
                    &ctx->mmdit_blocks[i], &ctx->tensors, i,
                    num_heads, head_dim, hidden_size, norm_eps, &qwen_rope, ctx->use_flash_attn);
            }
        }

        struct ggml_tensor * x_out_curr = ggml_view_2d(graph_ctx, x, x->ne[0], N_curr,
            x->nb[1], 0);
        x_out_curr = ggml_cont(graph_ctx, x_out_curr);

        if (ctx->output.adaln.silu_linear) {
            struct ggml_tensor * final_adaln = dit_silu(graph_ctx, t_emb_curr);
            final_adaln = dit_linear(graph_ctx, final_adaln, ctx->output.adaln.silu_linear,
                                     ctx->output.adaln.silu_linear_bias);
            int64_t half = hidden_size;
            struct ggml_tensor * scale = ggml_view_1d(graph_ctx, final_adaln, half, 0);
            struct ggml_tensor * shift = ggml_view_1d(graph_ctx, final_adaln, half, half * sizeof(float));
            scale = ggml_cont(graph_ctx, scale);
            shift = ggml_cont(graph_ctx, shift);
            x_out_curr = dit_apply_adaln(graph_ctx, x_out_curr, shift, scale, nullptr, norm_eps);
        }

        if (ctx->output.proj) {
            x_out_curr = dit_linear(graph_ctx, x_out_curr, ctx->output.proj, ctx->output.proj_bias);
        }

        output = x_out_curr;
        ggml_set_output(output);
        ggml_set_name(output, "output");
        ggml_build_forward_expand(graph, output);

        // Create graph allocator — use scheduler for NPU+CPU, gallocr for single-backend
        bool use_npu_sched = (ctx->backend_npu != nullptr && ctx->backend_cpu != nullptr);
        ggml_gallocr_t galloc = nullptr;
        ggml_backend_sched_t sched = nullptr;

        if (use_npu_sched) {
            ggml_backend_t backends[] = { ctx->backend_npu, ctx->backend_cpu };
            ggml_backend_buffer_type_t buftypes[] = {
                ggml_backend_get_default_buffer_type(ctx->backend_npu),
                ggml_backend_get_default_buffer_type(ctx->backend_cpu)
            };
            size_t edit_graph_size = 131072;
            sched = ggml_backend_sched_new(backends, buftypes, 2, edit_graph_size, false, true);
            if (!sched || !ggml_backend_sched_alloc_graph(sched, graph)) {
                fprintf(stderr, "%s: failed to create/alloc scheduler (NPU+CPU) for edit\n", __func__);
                if (sched) ggml_backend_sched_free(sched);
                ggml_free(graph_ctx);
                return nullptr;
            }
        } else {
            galloc = ggml_gallocr_new(
                ggml_backend_get_default_buffer_type(ctx->backend));
            if (!galloc) {
                fprintf(stderr, "%s: failed to create graph allocator\n", __func__);
                ggml_free(graph_ctx);
                return nullptr;
            }
            if (!ggml_gallocr_reserve(galloc, graph) ||
                !ggml_gallocr_alloc_graph(galloc, graph)) {
                fprintf(stderr, "%s: failed to allocate graph\n", __func__);
                ggml_gallocr_free(galloc);
                ggml_free(graph_ctx);
                return nullptr;
            }
        }

        // Cache everything (including tensor pointers to avoid O(n) searches)
        ctx->graph_cache.graph_ctx = graph_ctx;
        ctx->graph_cache.graph = graph;
        ctx->graph_cache.galloc = galloc;
        ctx->graph_cache.sched = sched;
        ctx->graph_cache.use_sched = use_npu_sched;
        ctx->graph_cache.lat = lat_curr;
        ctx->graph_cache.ts = ts;
        ctx->graph_cache.te = te;
        ctx->graph_cache.pe = pe;
        ctx->graph_cache.gu = gu;
        ctx->graph_cache.output = output;
        ctx->graph_cache.ref_lat = lat_ref_t;
        ctx->graph_cache.ref_ts = ts_ref;
        ctx->graph_cache.rope_img_cos = nullptr;
        ctx->graph_cache.rope_img_sin = nullptr;
        ctx->graph_cache.rope_txt_cos = nullptr;
        ctx->graph_cache.rope_txt_sin = nullptr;
        ctx->graph_cache.lat_ne[0] = latent->ne[0];
        ctx->graph_cache.lat_ne[1] = latent->ne[1];
        ctx->graph_cache.lat_ne[2] = latent->ne[2];
        ctx->graph_cache.te_ne[0] = text_embed->ne[0];
        ctx->graph_cache.te_ne[1] = text_embed->ne[1];
        ctx->graph_cache.ref_ne[0] = ref_latent->ne[0];
        ctx->graph_cache.ref_ne[1] = ref_latent->ne[1];
        ctx->graph_cache.ref_ne[2] = ref_latent->ne[2];
        ctx->graph_cache.valid = true;
    }

    // --- Common path: copy inputs, compute, copy output ---

    // CPU patchify both latents: [W, H, C] → [D, N]
    auto patchify_cpu = [&](const struct ggml_tensor * lat, struct ggml_tensor * dst, int64_t N_patches) {
        int64_t W = lat->ne[0];
        int64_t H = lat->ne[1];
        int64_t C = lat->ne[2];
        int64_t D = C * p * p;
        int64_t pw_count = W / p;

        std::vector<float> data(D * N_patches);
        const float * src = (const float *)lat->data;
        for (int64_t ph_i = 0; ph_i < H / p; ph_i++) {
            for (int64_t pw_i = 0; pw_i < pw_count; pw_i++) {
                int64_t n = ph_i * pw_count + pw_i;
                for (int64_t c = 0; c < C; c++) {
                    for (int dh = 0; dh < p; dh++) {
                        for (int dw = 0; dw < p; dw++) {
                            int64_t d = c * p * p + dh * p + dw;
                            int64_t w = pw_i * p + dw;
                            int64_t h = ph_i * p + dh;
                            data[d + n * D] = src[w + h * W + c * W * H];
                        }
                    }
                }
            }
        }
        ggml_backend_tensor_set(dst, data.data(), 0, data.size() * sizeof(float));
    };

    patchify_cpu(latent, lat_curr, N_curr);
    patchify_cpu(ref_latent, lat_ref_t, N_ref);

    // Set timestep inputs
    ggml_backend_tensor_set(ts, timestep->data, 0, sizeof(float));
    float zero_ts = 0.0f;
    ggml_backend_tensor_set(ts_ref, &zero_ts, 0, sizeof(float));
    ggml_backend_tensor_set(te, text_embed->data, 0, ggml_nbytes(text_embed));
    if (pe && pooled_embed) {
        ggml_backend_tensor_set(pe, pooled_embed->data, 0, ggml_nbytes(pooled_embed));
    }
    if (gu && guidance) {
        ggml_backend_tensor_set(gu, guidance->data, 0, ggml_nbytes(guidance));
    }

    // Compute RoPE tables for combined image sequence
    if (params.use_rope) {
        int64_t txt_seq = text_embed->ne[1];
        dit_3d_rope_data rope_data = dit_compute_3d_rope(
            1, (int)pH, (int)pW, (int)txt_seq, head_dim, QWEN_ROPE_AXES_DIMS, QWEN_ROPE_THETA, QWEN_ROPE_SCALE);

        int64_t img_rope_size = half_dim * N_curr;
        std::vector<float> img_cos_combined(half_dim * N_total);
        std::vector<float> img_sin_combined(half_dim * N_total);

        std::copy(rope_data.img_cos.begin(), rope_data.img_cos.begin() + img_rope_size,
                  img_cos_combined.begin());
        std::copy(rope_data.img_sin.begin(), rope_data.img_sin.begin() + img_rope_size,
                  img_sin_combined.begin());
        std::copy(rope_data.img_cos.begin(), rope_data.img_cos.begin() + img_rope_size,
                  img_cos_combined.begin() + img_rope_size);
        std::copy(rope_data.img_sin.begin(), rope_data.img_sin.begin() + img_rope_size,
                  img_sin_combined.begin() + img_rope_size);

        struct ggml_tensor * ric, * ris, * rtc, * rts;
        if (cache_hit) {
            ric = ctx->graph_cache.rope_img_cos;
            ris = ctx->graph_cache.rope_img_sin;
            rtc = ctx->graph_cache.rope_txt_cos;
            rts = ctx->graph_cache.rope_txt_sin;
        } else {
            ric = ggml_graph_get_tensor(graph, "rope_img_cos");
            ris = ggml_graph_get_tensor(graph, "rope_img_sin");
            rtc = ggml_graph_get_tensor(graph, "rope_txt_cos");
            rts = ggml_graph_get_tensor(graph, "rope_txt_sin");
            ctx->graph_cache.rope_img_cos = ric;
            ctx->graph_cache.rope_img_sin = ris;
            ctx->graph_cache.rope_txt_cos = rtc;
            ctx->graph_cache.rope_txt_sin = rts;
        }
        if (ric) ggml_backend_tensor_set(ric, img_cos_combined.data(), 0, img_cos_combined.size() * sizeof(float));
        if (ris) ggml_backend_tensor_set(ris, img_sin_combined.data(), 0, img_sin_combined.size() * sizeof(float));
        if (rtc) ggml_backend_tensor_set(rtc, rope_data.txt_cos.data(), 0, rope_data.txt_cos.size() * sizeof(float));
        if (rts) ggml_backend_tensor_set(rts, rope_data.txt_sin.data(), 0, rope_data.txt_sin.size() * sizeof(float));
    }

    // Compute graph
    enum ggml_status status;
    if (ctx->graph_cache.use_sched) {
        status = ggml_backend_sched_graph_compute(ctx->graph_cache.sched, graph);
    } else {
        status = ggml_backend_graph_compute(ctx->backend, graph);
    }
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "%s: graph computation failed with status %d\n", __func__, (int)status);
        dit_invalidate_graph_cache(ctx);
        return nullptr;
    }

    // CPU unpatchify: [D, N_curr] → [W, H, C_out]
    int C_out = params.out_channels;
    int64_t D_out = output->ne[0];
    int64_t W_out = pW * p;
    int64_t H_out = pH * p;

    bool channel_last_patches = (params.type == LLAMA_DIT_WAN ||
                                 params.type == LLAMA_DIT_PIXART_SIGMA ||
                                 params.type == LLAMA_DIT_SD3_MEDIUM ||
                                 params.type == LLAMA_DIT_SD3_LARGE ||
                                 params.type == LLAMA_DIT_SD35_MEDIUM ||
                                 params.type == LLAMA_DIT_SD35_LARGE ||
                                 params.type == LLAMA_DIT_SD35_LARGE_TURBO);

    std::vector<float> graph_out(ggml_nelements(output));
    ggml_backend_tensor_get(output, graph_out.data(), 0, graph_out.size() * sizeof(float));

    struct ggml_tensor * result = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, W_out, H_out, C_out);
    float * out_data = (float *)result->data;
    for (int64_t ph_i = 0; ph_i < pH; ph_i++) {
        for (int64_t pw_i = 0; pw_i < pW; pw_i++) {
            int64_t n = ph_i * pW + pw_i;
            for (int dc = 0; dc < C_out; dc++) {
                for (int dh = 0; dh < p; dh++) {
                    for (int dw = 0; dw < p; dw++) {
                        int64_t d = channel_last_patches
                            ? dh * p * C_out + dw * C_out + dc
                            : dc * p * p + dh * p + dw;
                        int64_t w = pw_i * p + dw;
                        int64_t h = ph_i * p + dh;
                        out_data[w + h * W_out + dc * W_out * H_out] =
                            graph_out[d + n * D_out];
                    }
                }
            }
        }
    }

    // NOTE: graph_ctx, graph, and sched persist in ctx->graph_cache
    return result;
}

//
// DiT lifecycle
//

struct llama_dit_ctx * llama_dit_create(struct llama_dit_params params) {
    struct llama_dit_ctx * ctx = new llama_dit_ctx();
    ctx->params = params;
    ctx->ctx_weights = nullptr;
    ctx->backend = nullptr;
    ctx->buffer = nullptr;
    ctx->n_params = 0;
    ctx->step_cache.active = false;
    ctx->step_cache.has_cached_output = false;

    ctx->use_flash_attn = false;

    // Initialize Wan-specific fields
    ctx->time_projection.weight = nullptr;
    ctx->time_projection.bias = nullptr;
    ctx->output_static_modulation = nullptr;
    ctx->text_embed.proj2 = nullptr;
    ctx->text_embed.proj2_bias = nullptr;

    // Initialize PixArt-Sigma fields
    memset(&ctx->adaln_single, 0, sizeof(ctx->adaln_single));
    memset(&ctx->caption_proj, 0, sizeof(ctx->caption_proj));

    // Initialize graph cache
    memset(&ctx->graph_cache, 0, sizeof(ctx->graph_cache));

    // Initialize FLUX blocks
    if (params.num_double_blocks > 0) {
        ctx->double_blocks.resize(params.num_double_blocks);
    }
    if (params.num_single_blocks > 0) {
        ctx->single_blocks.resize(params.num_single_blocks);
    }

    // Initialize SD3 MMDiT blocks
    if (params.num_mmdit_blocks > 0) {
        ctx->mmdit_blocks.resize(params.num_mmdit_blocks);
    }

    // Initialize Z-Image blocks (uses Lumina2 infrastructure for actual GGUF format)
    if (params.type == LLAMA_DIT_Z_IMAGE) {
        ctx->z_layers.resize(params.num_mmdit_blocks);
        ctx->z_refine_noise.resize(params.num_refine_layers);
        ctx->z_refine_context.resize(params.num_refine_layers);
        // Also init Lumina2 arrays (Z-Image-Turbo GGUFs use Lumina2-compatible architecture)
        ctx->lumina2_context_refiner.resize(params.num_refine_layers);
        ctx->lumina2_noise_refiner.resize(params.num_refine_layers);
        ctx->lumina2_layers.resize(params.num_mmdit_blocks);
    }

    // Initialize Krea-2-Turbo blocks + text-fusion refiner
    if (params.type == LLAMA_DIT_KREA2) {
        ctx->krea2_layers.resize(params.num_mmdit_blocks);
        ctx->krea2_refiner.layerwise.resize(params.refiner_layerwise_layers);
        ctx->krea2_refiner.token.resize(params.refiner_token_layers);
    }

    // Initialize Wan cross-attention blocks
    if (params.type == LLAMA_DIT_WAN) {
        ctx->cross_attn_blocks.resize(params.num_mmdit_blocks);
    }

    // Initialize PixArt-Sigma/Alpha cross-attention blocks
    if (params.type == LLAMA_DIT_PIXART_SIGMA || params.type == LLAMA_DIT_PIXART_ALPHA) {
        ctx->cross_attn_blocks.resize(params.num_mmdit_blocks);
    }

    // Initialize Hunyuan-DiT cross-attention blocks
    if (params.type == LLAMA_DIT_HUNYUAN_DIT) {
        ctx->cross_attn_blocks.resize(params.num_mmdit_blocks);
    }

    // Initialize OpenSora STDiT cross-attention blocks
    if (params.type == LLAMA_DIT_OPENSORA) {
        ctx->cross_attn_blocks.resize(params.num_mmdit_blocks);
        // Initialize OpenSora-specific fields
        ctx->t_block.weight = nullptr;
        ctx->t_block.bias = nullptr;
        ctx->t_block_temp.weight = nullptr;
        ctx->t_block_temp.bias = nullptr;
    }

    // Initialize Latte spatial + temporal blocks
    if (params.type == LLAMA_DIT_LATTE) {
        ctx->cross_attn_blocks.resize(params.num_mmdit_blocks);
        ctx->temporal_blocks.resize(params.num_mmdit_blocks);
        ctx->temp_pos_embed = nullptr;
    }

    // Initialize LTX Video cross-attention blocks
    if (params.type == LLAMA_DIT_LTX_VIDEO) {
        ctx->cross_attn_blocks.resize(params.num_mmdit_blocks);
    }

    // Initialize Mochi blocks
    if (params.type == LLAMA_DIT_MOCHI) {
        ctx->mochi_blocks.resize(params.num_double_blocks);
        // Initialize update_y: all true except last block
        for (int i = 0; i < params.num_double_blocks; i++) {
            ctx->mochi_blocks[i].update_y = (i < params.num_double_blocks - 1);
        }
        memset(&ctx->mochi_attn_pool, 0, sizeof(ctx->mochi_attn_pool));
        ctx->mochi_t5_yproj = nullptr;
        ctx->mochi_t5_yproj_bias = nullptr;
        ctx->mochi_pos_frequencies = nullptr;
    }

    // Initialize Lumina 2.0 blocks
    if (params.type == LLAMA_DIT_LUMINA2) {
        ctx->lumina2_context_refiner.resize(params.num_refine_layers);
        ctx->lumina2_noise_refiner.resize(params.num_refine_layers);
        ctx->lumina2_layers.resize(params.num_mmdit_blocks);
    }

    // Initialize Sana blocks
    if (params.type == LLAMA_DIT_SANA) {
        ctx->sana_blocks.resize(params.num_mmdit_blocks);
    }

    return ctx;
}

struct llama_dit_ctx * llama_dit_load(const char * model_path) {
    return llama_dit_load_with_params(model_path, llama_dit_default_params(LLAMA_DIT_FLUX_DEV));
}

// Helper to infer DiT type from tensor shapes
static enum llama_dit_type dit_infer_type_from_tensors(
    struct ggml_context * ctx_meta,
    int * out_num_double_blocks,
    int * out_num_single_blocks,
    int * out_num_mmdit_blocks = nullptr
) {
    // Count double blocks, single blocks, and MMDiT blocks
    int num_double = 0;
    int num_single = 0;
    int num_mmdit = 0;
    bool has_guidance = false;
    bool is_qwen_image = false;
    bool is_qwen_image_21 = false;
    bool is_chroma = false;
    bool is_z_image = false;
    bool is_wan = false;
    bool is_pixart = false;
    bool is_ltx_video = false;
    bool is_hunyuan_dit = false;
    bool is_lumina2 = false;
    bool is_mochi = false;
    bool is_auraflow = false;
    int num_z_layers = 0;
    int num_wan_blocks = 0;
    int num_pixart_blocks = 0;
    int num_hunyuan_dit_blocks = 0;
    int num_lumina2_layers = 0;
    int num_mochi_blocks = 0;

    for (struct ggml_tensor * t = ggml_get_first_tensor(ctx_meta); t; t = ggml_get_next_tensor(ctx_meta, t)) {
        std::string name = t->name;
        // Qwen-Image-2.1 uses a single shared modulation layer and the
        // zero-centred text RMSNorm.  This fingerprint is needed because
        // some community GGUFs (notably Vantage) are tagged as `flux`.
        if (name == "modulation.1.weight" || name == "txt_in.text_norm.weight") {
            is_qwen_image_21 = true;
        }

        // Check for Qwen-Image tensor naming (no "diffusion.dit." prefix)
        // Qwen-Image uses: transformer_blocks.X.attn.to_q.weight
        if (name.find("transformer_blocks.") == 0) {
            is_qwen_image = true;
            size_t idx_start = strlen("transformer_blocks.");
            size_t idx_end = name.find('.', idx_start);
            if (idx_end != std::string::npos) {
                int idx = std::stoi(name.substr(idx_start, idx_end - idx_start));
                if (idx + 1 > num_mmdit) {
                    num_mmdit = idx + 1;
                }
            }
        }

        // Count double blocks (FLUX/standard naming — with and without prefix)
        if (name.find("double_blocks.") != std::string::npos &&
            name.find(".cross_attn.") == std::string::npos) {  // exclude Wan cross_attn blocks
            // Strip optional "diffusion.dit." prefix to find the block index
            size_t db_pos = name.find("double_blocks.");
            size_t idx_start = db_pos + strlen("double_blocks.");
            size_t idx_end = name.find('.', idx_start);
            if (idx_end != std::string::npos) {
                int idx = std::stoi(name.substr(idx_start, idx_end - idx_start));
                if (idx + 1 > num_double) {
                    num_double = idx + 1;
                }
            }
        }

        // Count single blocks (FLUX/standard naming — with and without prefix)
        if (name.find("single_blocks.") != std::string::npos) {
            size_t sb_pos = name.find("single_blocks.");
            size_t idx_start = sb_pos + strlen("single_blocks.");
            size_t idx_end = name.find('.', idx_start);
            if (idx_end != std::string::npos) {
                int idx = std::stoi(name.substr(idx_start, idx_end - idx_start));
                if (idx + 1 > num_single) {
                    num_single = idx + 1;
                }
            }
        }

        // Check for guidance embedding (FLUX Dev only — with and without prefix)
        if (name.find("guidance_embed") != std::string::npos ||
            name.find("guidance_in") != std::string::npos) {
            has_guidance = true;
        }

        // Check for Chroma (distilled guidance layer)
        if (name.find("distilled_guidance_layer.") != std::string::npos) {
            is_chroma = true;
        }

        // Check for Z-Image (x_embedder, noise_refiner, cap_embedder)
        if (name.find("x_embedder") != std::string::npos ||
            name.find("cap_embedder") != std::string::npos ||
            name.find("noise_refiner.") != std::string::npos) {
            is_z_image = true;
        }
        // Count Z-Image main layers
        if (name.find("layers.") == 0 || name.find("diffusion.dit.layers.") != std::string::npos) {
            std::string layers_prefix = (name.find("layers.") == 0) ? "layers." : "diffusion.dit.layers.";
            size_t idx_start = layers_prefix.length();
            size_t idx_end = name.find('.', idx_start);
            if (idx_end != std::string::npos) {
                int idx = std::stoi(name.substr(idx_start, idx_end - idx_start));
                if (idx + 1 > num_z_layers) {
                    num_z_layers = idx + 1;
                }
            }
        }

        // Check for Wan tensor naming (wan.blocks.X.* or [model.]diffusion_model.blocks.X.*)
        if (name.find("wan.blocks.") == 0 || name.find("diffusion_model.blocks.") == 0 ||
            name.find("model.diffusion_model.blocks.") == 0) {
            is_wan = true;
            std::string blocks_prefix = (name.find("wan.blocks.") == 0)
                ? "wan.blocks."
                : (name.find("model.diffusion_model.blocks.") == 0)
                    ? "model.diffusion_model.blocks."
                    : "diffusion_model.blocks.";
            size_t idx_start = blocks_prefix.length();
            size_t idx_end = name.find('.', idx_start);
            if (idx_end != std::string::npos) {
                int idx = std::stoi(name.substr(idx_start, idx_end - idx_start));
                if (idx + 1 > num_wan_blocks) {
                    num_wan_blocks = idx + 1;
                }
            }
        }
        // Also detect by cross_attn presence in blocks (distinguishes from other DiT architectures)
        // Handles unprefixed naming like "blocks.0.cross_attn.*" (city96 14B GGUF)
        if (name.find("blocks.") != std::string::npos && name.find(".cross_attn.") != std::string::npos) {
            is_wan = true;
            // Count blocks from unprefixed "blocks.N." names
            size_t idx_start = name.find("blocks.") + 7;
            size_t idx_end = name.find('.', idx_start);
            if (idx_end != std::string::npos) {
                int idx = std::stoi(name.substr(idx_start, idx_end - idx_start));
                if (idx + 1 > num_wan_blocks) {
                    num_wan_blocks = idx + 1;
                }
            }
        }

        // Check for Hunyuan-DiT (has blocks.X.default_modulation — unique to this architecture)
        if (name.find("blocks.") != std::string::npos &&
            name.find(".default_modulation.") != std::string::npos) {
            is_hunyuan_dit = true;
            size_t idx_start = name.find("blocks.") + 7;
            size_t idx_end = name.find('.', idx_start);
            if (idx_end != std::string::npos) {
                int idx = std::stoi(name.substr(idx_start, idx_end - idx_start));
                if (idx + 1 > num_hunyuan_dit_blocks) {
                    num_hunyuan_dit_blocks = idx + 1;
                }
            }
        }

        // Check for Lumina 2.0 (has time_caption_embed.* — unique to Lumina 2.0)
        if (name.find("time_caption_embed.") != std::string::npos) {
            is_lumina2 = true;
        }
        // Count Lumina 2.0 main layers (layers.N.norm1.linear.* — modulated blocks)
        if (is_lumina2 && name.find("layers.") == 0 && name.find(".norm1.linear.") != std::string::npos) {
            size_t idx_start = strlen("layers.");
            size_t idx_end = name.find('.', idx_start);
            if (idx_end != std::string::npos) {
                int idx = std::stoi(name.substr(idx_start, idx_end - idx_start));
                if (idx + 1 > num_lumina2_layers) {
                    num_lumina2_layers = idx + 1;
                }
            }
        }

        // Check for Mochi (has pos_frequencies — unique learned per-head RoPE tensor)
        if (name == "pos_frequencies" || name.find("pos_frequencies") != std::string::npos) {
            is_mochi = true;
        }
        // Count Mochi blocks via mod_x (unique asymmetric modulation)
        if (name.find("blocks.") != std::string::npos && name.find(".mod_x") != std::string::npos) {
            is_mochi = true;
            size_t idx_start = name.find("blocks.") + 7;
            size_t idx_end = name.find('.', idx_start);
            if (idx_end != std::string::npos) {
                int idx = std::stoi(name.substr(idx_start, idx_end - idx_start));
                if (idx + 1 > num_mochi_blocks) {
                    num_mochi_blocks = idx + 1;
                }
            }
        }

        // Check for AuraFlow (has register_tokens — unique to AuraFlow)
        if (name.find("register_tokens") != std::string::npos) {
            is_auraflow = true;
        }

        // Check for LTX Video (has proj_in.weight — unique to LTX, not PixArt)
        if (name == "proj_in.weight" || name.find("proj_in.weight") != std::string::npos) {
            is_ltx_video = true;
        }

        // Check for PixArt-Sigma (has adaln_single.* tensors)
        if (name.find("adaln_single.") != std::string::npos) {
            is_pixart = true;
        }
        // Count PixArt-Sigma blocks via scale_shift_table in transformer_blocks
        if (name.find("transformer_blocks.") != std::string::npos &&
            name.find(".scale_shift_table") != std::string::npos) {
            is_pixart = true;
            size_t idx_start = name.find("transformer_blocks.") + strlen("transformer_blocks.");
            size_t idx_end = name.find('.', idx_start);
            if (idx_end != std::string::npos) {
                int idx = std::stoi(name.substr(idx_start, idx_end - idx_start));
                if (idx + 1 > num_pixart_blocks) {
                    num_pixart_blocks = idx + 1;
                }
            }
        }
    }

    if (out_num_double_blocks) *out_num_double_blocks = num_double;
    if (out_num_single_blocks) *out_num_single_blocks = num_single;
    if (out_num_mmdit_blocks) *out_num_mmdit_blocks = num_mmdit;

    // Check for Mochi (has pos_frequencies + asymmetric mod_x blocks)
    if (is_mochi && num_mochi_blocks > 0) {
        if (out_num_double_blocks) *out_num_double_blocks = num_mochi_blocks;
        return LLAMA_DIT_MOCHI;
    }

    // Check for Lumina 2.0 (has time_caption_embed — MUST check before Z-Image)
    if (is_lumina2 && num_lumina2_layers > 0) {
        if (out_num_mmdit_blocks) *out_num_mmdit_blocks = num_lumina2_layers;
        return LLAMA_DIT_LUMINA2;
    }

    // Check for Z-Image (has x_embedder, noise_refiner, cap_embedder)
    if (is_z_image && num_z_layers >= 20) {
        if (out_num_mmdit_blocks) *out_num_mmdit_blocks = num_z_layers;
        return LLAMA_DIT_Z_IMAGE;
    }

    // Check for AuraFlow (has register_tokens + double/single blocks)
    if (is_auraflow && (num_double > 0 || num_single > 0)) {
        return LLAMA_DIT_AURAFLOW;
    }

    // Check for Chroma (FLUX-like with distilled guidance)
    if (is_chroma && (num_double > 0 || num_single > 0)) {
        return LLAMA_DIT_CHROMA;
    }

    // Check for Wan (has cross-attention blocks with wan. prefix)
    if (is_wan && num_wan_blocks >= 20) {
        if (out_num_mmdit_blocks) *out_num_mmdit_blocks = num_wan_blocks;
        return LLAMA_DIT_WAN;
    }

    // Check for Hunyuan-DiT (default_modulation in blocks)
    if (is_hunyuan_dit && num_hunyuan_dit_blocks > 0) {
        if (out_num_mmdit_blocks) *out_num_mmdit_blocks = num_hunyuan_dit_blocks;
        return LLAMA_DIT_HUNYUAN_DIT;
    }

    // Check for LTX Video (adaln_single + scale_shift_table + proj_in — PixArt variant with proj_in)
    if (is_ltx_video && is_pixart && num_pixart_blocks > 0) {
        if (out_num_mmdit_blocks) *out_num_mmdit_blocks = num_pixart_blocks;
        return LLAMA_DIT_LTX_VIDEO;
    }

    // Check for PixArt-Sigma (adaln_single + scale_shift_table in transformer_blocks)
    if (is_pixart && num_pixart_blocks > 0) {
        if (out_num_mmdit_blocks) *out_num_mmdit_blocks = num_pixart_blocks;
        return LLAMA_DIT_PIXART_SIGMA;
    }

    // Check for Qwen-Image-2.1 before the older transformer_blocks family.
    if (is_qwen_image_21) {
        if (out_num_mmdit_blocks) *out_num_mmdit_blocks = 32;
        return LLAMA_DIT_QWEN_IMAGE_21;
    }

    // Check for Qwen-Image (60 transformer blocks, no prefix)
    if (is_qwen_image && num_mmdit >= 30) {
        return LLAMA_DIT_QWEN_IMAGE;
    }

    // Determine type based on block counts and features
    if (num_double > 0 || num_single > 0) {
        // FLUX architecture (has double and/or single blocks)
        if (has_guidance) {
            return LLAMA_DIT_FLUX_DEV;
        } else {
            return LLAMA_DIT_FLUX_SCHNELL;
        }
    }

    // Default to FLUX Dev if we can't determine
    return LLAMA_DIT_FLUX_DEV;
}

struct llama_dit_ctx * llama_dit_load_with_params(
    const char * model_path,
    struct llama_dit_params params
) {
    if (!model_path) {
        fprintf(stderr, "%s: model_path is NULL\n", __func__);
        return nullptr;
    }

    fprintf(stderr, "%s: loading DiT from '%s'\n", __func__, model_path);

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

    // Qwen-Image-2.1 community exports have historically carried
    // general.architecture=flux. Its native tensor pair is unambiguous and
    // must override that stale architecture tag before the FLUX branch runs.
    const bool qwen21_fingerprint = ggml_get_tensor(ctx_meta, "modulation.1.weight") != nullptr &&
                                    ggml_get_tensor(ctx_meta, "txt_in.text_norm.weight") != nullptr;

    // Read model type from metadata or infer from tensors
    int key_idx = gguf_find_key(ctx_gguf, "diffusion.dit.type");
    if (key_idx < 0) {
        key_idx = gguf_find_key(ctx_gguf, "diffusion.model_type");
    }
    if (key_idx < 0) {
        key_idx = gguf_find_key(ctx_gguf, "diffusion.type");
    }
    if (qwen21_fingerprint) {
        params.type = LLAMA_DIT_QWEN_IMAGE_21;
        fprintf(stderr, "%s: detected Qwen-Image-2.1 from tensor fingerprint\n", __func__);
    } else if (key_idx >= 0) {
        const char * type_str = gguf_get_val_str(ctx_gguf, key_idx);
        if (strcmp(type_str, "flux_dev") == 0) {
            params.type = LLAMA_DIT_FLUX_DEV;
        } else if (strcmp(type_str, "flux_schnell") == 0) {
            params.type = LLAMA_DIT_FLUX_SCHNELL;
        } else if (strcmp(type_str, "sd3_medium") == 0 || strcmp(type_str, "sd3") == 0) {
            params.type = LLAMA_DIT_SD3_MEDIUM;
        } else if (strcmp(type_str, "sd3_large") == 0) {
            params.type = LLAMA_DIT_SD3_LARGE;
        } else if (strcmp(type_str, "qwen_image") == 0) {
            params.type = LLAMA_DIT_QWEN_IMAGE;
        } else if (strcmp(type_str, "qwen_image_edit") == 0) {
            params.type = LLAMA_DIT_QWEN_IMAGE_EDIT;
        } else if (strcmp(type_str, "qwen_image_21") == 0 || strcmp(type_str, "qwen_image_2.1") == 0 || strcmp(type_str, "qwen-image-2.1") == 0) {
            params.type = LLAMA_DIT_QWEN_IMAGE_21;
        } else if (strcmp(type_str, "chroma") == 0) {
            params.type = LLAMA_DIT_CHROMA;
        } else if (strcmp(type_str, "z_image") == 0) {
            params.type = LLAMA_DIT_Z_IMAGE;
            // Count layers from tensors (caller defaults may be wrong)
            int num_double = 0, num_single = 0, num_mmdit = 0;
            dit_infer_type_from_tensors(ctx_meta, &num_double, &num_single, &num_mmdit);
            if (num_mmdit > 0) { params.num_mmdit_blocks = num_mmdit; }
        } else if (strcmp(type_str, "krea2") == 0) {
            params.type = LLAMA_DIT_KREA2;
        } else if (strcmp(type_str, "wan") == 0 || strcmp(type_str, "wan21") == 0 || strcmp(type_str, "wan22") == 0) {
            params.type = LLAMA_DIT_WAN;
        } else if (strcmp(type_str, "pixart_sigma") == 0 || strcmp(type_str, "pixart-sigma") == 0) {
            params.type = LLAMA_DIT_PIXART_SIGMA;
        } else if (strcmp(type_str, "hunyuan_dit") == 0 || strcmp(type_str, "hunyuan-dit") == 0) {
            params.type = LLAMA_DIT_HUNYUAN_DIT;
        } else if (strcmp(type_str, "ltx_video") == 0 || strcmp(type_str, "ltx-video") == 0) {
            params.type = LLAMA_DIT_LTX_VIDEO;
        } else if (strcmp(type_str, "lumina2") == 0 || strcmp(type_str, "lumina-image-2") == 0) {
            params.type = LLAMA_DIT_LUMINA2;
        } else if (strcmp(type_str, "mochi") == 0 || strcmp(type_str, "mochi1") == 0) {
            params.type = LLAMA_DIT_MOCHI;
        } else if (strcmp(type_str, "sana") == 0) {
            params.type = LLAMA_DIT_SANA;
        } else if (strcmp(type_str, "auraflow") == 0) {
            params.type = LLAMA_DIT_AURAFLOW;
        } else if (strcmp(type_str, "flux2_dev") == 0) {
            params.type = LLAMA_DIT_FLUX2_DEV;
        } else if (strcmp(type_str, "flux2_klein") == 0) {
            params.type = LLAMA_DIT_FLUX2_KLEIN;
        } else if (strcmp(type_str, "flux_kontext") == 0) {
            params.type = LLAMA_DIT_FLUX_KONTEXT;
        } else if (strcmp(type_str, "hunyuan_video") == 0 || strcmp(type_str, "hunyuan-video") == 0) {
            params.type = LLAMA_DIT_HUNYUAN_VIDEO;
        } else if (strcmp(type_str, "sd35_medium") == 0) {
            params.type = LLAMA_DIT_SD35_MEDIUM;
        } else if (strcmp(type_str, "sd35_large") == 0) {
            params.type = LLAMA_DIT_SD35_LARGE;
        } else if (strcmp(type_str, "sd35_large_turbo") == 0) {
            params.type = LLAMA_DIT_SD35_LARGE_TURBO;
        } else if (strcmp(type_str, "pixart_alpha") == 0 || strcmp(type_str, "pixart-alpha") == 0) {
            params.type = LLAMA_DIT_PIXART_ALPHA;
        } else if (strcmp(type_str, "opensora") == 0) {
            params.type = LLAMA_DIT_OPENSORA;
        } else if (strcmp(type_str, "latte") == 0) {
            params.type = LLAMA_DIT_LATTE;
        }
        fprintf(stderr, "%s: model type from metadata: %s\n", __func__, llama_dit_type_name(params.type));
    } else {
        // Check for general.architecture (Qwen-Image uses this)
        key_idx = gguf_find_key(ctx_gguf, "general.architecture");
        if (key_idx >= 0) {
            const char * arch = gguf_get_val_str(ctx_gguf, key_idx);
            if (strcmp(arch, "qwen_image") == 0) {
                params.type = LLAMA_DIT_QWEN_IMAGE;
                fprintf(stderr, "%s: detected Qwen-Image from architecture metadata\n", __func__);
            } else if (strcmp(arch, "chroma") == 0) {
                params.type = LLAMA_DIT_CHROMA;
                fprintf(stderr, "%s: detected Chroma from architecture metadata\n", __func__);
            } else if (strcmp(arch, "z_image") == 0) {
                params.type = LLAMA_DIT_Z_IMAGE;
                fprintf(stderr, "%s: detected Z-Image from architecture metadata\n", __func__);
            } else if (strcmp(arch, "krea2") == 0) {
                params.type = LLAMA_DIT_KREA2;
                fprintf(stderr, "%s: detected Krea-2-Turbo from architecture metadata\n", __func__);
            } else if (strcmp(arch, "wan") == 0 || strcmp(arch, "wan21") == 0 || strcmp(arch, "wan22") == 0) {
                params.type = LLAMA_DIT_WAN;
                // Count blocks from tensor names
                int num_double = 0, num_single = 0, num_mmdit = 0;
                dit_infer_type_from_tensors(ctx_meta, &num_double, &num_single, &num_mmdit);
                if (num_mmdit > 0) { params.num_mmdit_blocks = num_mmdit; }
                fprintf(stderr, "%s: detected Wan from architecture metadata (%d blocks)\n", __func__, num_mmdit);
            } else if (strcmp(arch, "pixart_sigma") == 0 || strcmp(arch, "pixart-sigma") == 0) {
                params.type = LLAMA_DIT_PIXART_SIGMA;
                int num_double = 0, num_single = 0, num_mmdit = 0;
                dit_infer_type_from_tensors(ctx_meta, &num_double, &num_single, &num_mmdit);
                if (num_mmdit > 0) { params.num_mmdit_blocks = num_mmdit; }
                fprintf(stderr, "%s: detected PixArt-Sigma from architecture metadata (%d blocks)\n", __func__, num_mmdit);
            } else if (strcmp(arch, "hunyuan_dit") == 0 || strcmp(arch, "hunyuan-dit") == 0) {
                params.type = LLAMA_DIT_HUNYUAN_DIT;
                int num_double = 0, num_single = 0, num_mmdit = 0;
                dit_infer_type_from_tensors(ctx_meta, &num_double, &num_single, &num_mmdit);
                if (num_mmdit > 0) { params.num_mmdit_blocks = num_mmdit; }
                fprintf(stderr, "%s: detected Hunyuan-DiT from architecture metadata (%d blocks)\n", __func__, num_mmdit);
            } else if (strcmp(arch, "hunyuan_video") == 0 || strcmp(arch, "hunyuan-video") == 0) {
                params.type = LLAMA_DIT_HUNYUAN_VIDEO;
                int num_double = 0, num_single = 0, num_mmdit = 0;
                dit_infer_type_from_tensors(ctx_meta, &num_double, &num_single, &num_mmdit);
                if (num_double > 0) { params.num_double_blocks = num_double; }
                if (num_single > 0) { params.num_single_blocks = num_single; }
                fprintf(stderr, "%s: detected HunyuanVideo from architecture metadata (%d double + %d single blocks)\n",
                        __func__, num_double, num_single);
            } else if (strcmp(arch, "ltx_video") == 0 || strcmp(arch, "ltx-video") == 0) {
                params.type = LLAMA_DIT_LTX_VIDEO;
                int num_double = 0, num_single = 0, num_mmdit = 0;
                dit_infer_type_from_tensors(ctx_meta, &num_double, &num_single, &num_mmdit);
                if (num_mmdit > 0) { params.num_mmdit_blocks = num_mmdit; }
                fprintf(stderr, "%s: detected LTX-Video from architecture metadata (%d blocks)\n", __func__, num_mmdit);
            } else if (strcmp(arch, "lumina2") == 0 || strcmp(arch, "lumina-image-2") == 0) {
                // Some Z-Image GGUFs use "lumina2" as architecture — check tensor names
                int num_double = 0, num_single = 0, num_mmdit = 0;
                enum llama_dit_type inferred = dit_infer_type_from_tensors(ctx_meta, &num_double, &num_single, &num_mmdit);
                if (inferred == LLAMA_DIT_Z_IMAGE) {
                    params.type = LLAMA_DIT_Z_IMAGE;
                    if (num_mmdit > 0) { params.num_mmdit_blocks = num_mmdit; }
                    fprintf(stderr, "%s: detected Z-Image from lumina2 architecture metadata (%d blocks)\n", __func__, num_mmdit);
                } else {
                    params.type = LLAMA_DIT_LUMINA2;
                    if (num_mmdit > 0) { params.num_mmdit_blocks = num_mmdit; }
                    fprintf(stderr, "%s: detected Lumina2 from architecture metadata (%d blocks)\n", __func__, num_mmdit);
                }
            } else if (strcmp(arch, "mochi") == 0 || strcmp(arch, "mochi1") == 0) {
                params.type = LLAMA_DIT_MOCHI;
                int num_double = 0, num_single = 0, num_mmdit = 0;
                dit_infer_type_from_tensors(ctx_meta, &num_double, &num_single, &num_mmdit);
                if (num_double > 0) { params.num_double_blocks = num_double; }
                fprintf(stderr, "%s: detected Mochi from architecture metadata (%d blocks)\n", __func__, num_double);
            } else if (strcmp(arch, "sana") == 0) {
                params.type = LLAMA_DIT_SANA;
                int num_double = 0, num_single = 0, num_mmdit = 0;
                dit_infer_type_from_tensors(ctx_meta, &num_double, &num_single, &num_mmdit);
                if (num_mmdit > 0) { params.num_mmdit_blocks = num_mmdit; }
                fprintf(stderr, "%s: detected Sana from architecture metadata (%d blocks)\n", __func__, num_mmdit);
            } else if (strcmp(arch, "auraflow") == 0) {
                params.type = LLAMA_DIT_AURAFLOW;
                int num_double = 0, num_single = 0, num_mmdit = 0;
                dit_infer_type_from_tensors(ctx_meta, &num_double, &num_single, &num_mmdit);
                if (num_double > 0) { params.num_double_blocks = num_double; }
                if (num_single > 0) { params.num_single_blocks = num_single; }
                fprintf(stderr, "%s: detected AuraFlow from architecture metadata (%d double + %d single blocks)\n",
                        __func__, num_double, num_single);
            } else if (strcmp(arch, "flux") == 0) {
                // FLUX architecture — probe tensor shapes to distinguish Dev/Klein/Schnell
                int num_double = 0, num_single = 0, num_mmdit = 0;
                dit_infer_type_from_tensors(ctx_meta, &num_double, &num_single, &num_mmdit);
                if (num_double > 0) { params.num_double_blocks = num_double; }
                if (num_single > 0) { params.num_single_blocks = num_single; }

                // Probe hidden_size from img_in.weight shape: [patch_size*patch_size*in_channels, hidden_size]
                struct ggml_tensor * probe = ggml_get_tensor(ctx_meta, "img_in.weight");
                if (!probe) { probe = ggml_get_tensor(ctx_meta, "diffusion.dit.img_in.weight"); }
                int inferred_hidden = 0;
                if (probe) {
                    inferred_hidden = (int)probe->ne[1];  // output dim = hidden_size
                }

                // Check for guidance embedding to distinguish Dev from Schnell
                bool has_guid = (ggml_get_tensor(ctx_meta, "guidance_in.mlp.0.weight") != nullptr ||
                                 ggml_get_tensor(ctx_meta, "diffusion.dit.guidance_embed.mlp.0.weight") != nullptr);

                // Check for shared modulation (unique to Klein, not in FLUX.1)
                bool has_shared_mod = (ggml_get_tensor(ctx_meta, "double_stream_modulation_img.lin.weight") != nullptr ||
                                       ggml_get_tensor(ctx_meta, "diffusion.dit.double_stream_modulation_img.lin.weight") != nullptr);

                // Distinguish FLUX variants
                if (has_shared_mod) {
                    params.type = LLAMA_DIT_FLUX2_KLEIN;
                } else if (has_guid) {
                    params.type = LLAMA_DIT_FLUX_DEV;
                } else {
                    params.type = LLAMA_DIT_FLUX_SCHNELL;
                }

                fprintf(stderr, "%s: detected FLUX from architecture metadata: %s "
                        "(hidden=%d, %d double + %d single blocks, guidance=%s)\n",
                        __func__, llama_dit_type_name(params.type),
                        inferred_hidden, num_double, num_single, has_guid ? "yes" : "no");
            } else if (strcmp(arch, "opensora") == 0) {
                params.type = LLAMA_DIT_OPENSORA;
                int num_double = 0, num_single = 0, num_mmdit = 0;
                dit_infer_type_from_tensors(ctx_meta, &num_double, &num_single, &num_mmdit);
                if (num_mmdit > 0) { params.num_mmdit_blocks = num_mmdit; }
                fprintf(stderr, "%s: detected OpenSora from architecture metadata (%d blocks)\n", __func__, num_mmdit);
            } else if (strcmp(arch, "latte") == 0) {
                params.type = LLAMA_DIT_LATTE;
                int num_double = 0, num_single = 0, num_mmdit = 0;
                dit_infer_type_from_tensors(ctx_meta, &num_double, &num_single, &num_mmdit);
                if (num_mmdit > 0) { params.num_mmdit_blocks = num_mmdit; }
                fprintf(stderr, "%s: detected Latte from architecture metadata (%d blocks)\n", __func__, num_mmdit);
            }
        }

        // If still not detected, infer type from tensor shapes
        if (params.type != LLAMA_DIT_QWEN_IMAGE && params.type != LLAMA_DIT_QWEN_IMAGE_EDIT && params.type != LLAMA_DIT_QWEN_IMAGE_21 &&
            params.type != LLAMA_DIT_CHROMA && params.type != LLAMA_DIT_Z_IMAGE &&
            params.type != LLAMA_DIT_KREA2 &&
            params.type != LLAMA_DIT_WAN && params.type != LLAMA_DIT_PIXART_SIGMA &&
            params.type != LLAMA_DIT_PIXART_ALPHA &&
            params.type != LLAMA_DIT_HUNYUAN_DIT && params.type != LLAMA_DIT_HUNYUAN_VIDEO &&
            params.type != LLAMA_DIT_LTX_VIDEO && params.type != LLAMA_DIT_LUMINA2 &&
            params.type != LLAMA_DIT_MOCHI && params.type != LLAMA_DIT_SANA &&
            params.type != LLAMA_DIT_AURAFLOW &&
            params.type != LLAMA_DIT_OPENSORA && params.type != LLAMA_DIT_LATTE &&
            params.type != LLAMA_DIT_SD35_MEDIUM && params.type != LLAMA_DIT_SD35_LARGE &&
            params.type != LLAMA_DIT_SD35_LARGE_TURBO &&
            params.type != LLAMA_DIT_FLUX_DEV && params.type != LLAMA_DIT_FLUX_SCHNELL &&
            params.type != LLAMA_DIT_FLUX2_DEV && params.type != LLAMA_DIT_FLUX2_KLEIN &&
            params.type != LLAMA_DIT_FLUX_KONTEXT) {
            int num_double = 0, num_single = 0, num_mmdit = 0;
            params.type = dit_infer_type_from_tensors(ctx_meta, &num_double, &num_single, &num_mmdit);
            if (num_double > 0) {
                params.num_double_blocks = num_double;
            }
            if (num_single > 0) {
                params.num_single_blocks = num_single;
            }
            if (num_mmdit > 0) {
                params.num_mmdit_blocks = num_mmdit;
            }
            fprintf(stderr, "%s: inferred model type: %s (double=%d, single=%d, mmdit=%d)\n",
                    __func__, llama_dit_type_name(params.type), num_double, num_single, num_mmdit);
        }
    }

    // Apply model-specific default params if detected via tensor inference.
    //
    // Every branch below REPLACES the whole struct with a fresh
    // llama_dit_default_params(...) and then restores only the handful of
    // fields it cares about. The caller's backend preference is not a
    // model-derived field, so it has to survive that reset -- otherwise
    // `backend_pref = CPU` would be silently dropped for every architecture
    // that lands in this block (Krea-2 included).
    const enum llama_dit_backend requested_backend = params.backend_pref;

    if (params.type == LLAMA_DIT_FLUX_DEV || params.type == LLAMA_DIT_FLUX_SCHNELL ||
        params.type == LLAMA_DIT_FLUX2_DEV || params.type == LLAMA_DIT_FLUX2_KLEIN ||
        params.type == LLAMA_DIT_FLUX_KONTEXT) {
        int saved_double = params.num_double_blocks;
        int saved_single = params.num_single_blocks;
        params = llama_dit_default_params(params.type);
        if (saved_double > 0) { params.num_double_blocks = saved_double; }
        if (saved_single > 0) { params.num_single_blocks = saved_single; }
    } else if (params.type == LLAMA_DIT_QWEN_IMAGE || params.type == LLAMA_DIT_QWEN_IMAGE_EDIT || params.type == LLAMA_DIT_QWEN_IMAGE_21) {
        params = llama_dit_default_params(params.type);
    } else if (params.type == LLAMA_DIT_CHROMA) {
        int saved_double = params.num_double_blocks;
        int saved_single = params.num_single_blocks;
        params = llama_dit_default_params(LLAMA_DIT_CHROMA);
        if (saved_double > 0) { params.num_double_blocks = saved_double; }
        if (saved_single > 0) { params.num_single_blocks = saved_single; }
    } else if (params.type == LLAMA_DIT_Z_IMAGE) {
        int saved_mmdit = params.num_mmdit_blocks;
        params = llama_dit_default_params(LLAMA_DIT_Z_IMAGE);
        if (saved_mmdit > 0) { params.num_mmdit_blocks = saved_mmdit; }
    } else if (params.type == LLAMA_DIT_KREA2) {
        params = llama_dit_default_params(LLAMA_DIT_KREA2);
    } else if (params.type == LLAMA_DIT_WAN) {
        int saved_mmdit = params.num_mmdit_blocks;
        params = llama_dit_default_params(LLAMA_DIT_WAN);
        if (saved_mmdit > 0) { params.num_mmdit_blocks = saved_mmdit; }
    } else if (params.type == LLAMA_DIT_PIXART_SIGMA) {
        int saved_mmdit = params.num_mmdit_blocks;
        params = llama_dit_default_params(LLAMA_DIT_PIXART_SIGMA);
        if (saved_mmdit > 0) { params.num_mmdit_blocks = saved_mmdit; }
    } else if (params.type == LLAMA_DIT_PIXART_ALPHA) {
        int saved_mmdit = params.num_mmdit_blocks;
        params = llama_dit_default_params(LLAMA_DIT_PIXART_ALPHA);
        if (saved_mmdit > 0) { params.num_mmdit_blocks = saved_mmdit; }
    } else if (params.type == LLAMA_DIT_SD35_MEDIUM) {
        int saved_double = params.num_double_blocks;
        params = llama_dit_default_params(LLAMA_DIT_SD35_MEDIUM);
        if (saved_double > 0) { params.num_double_blocks = saved_double; }
    } else if (params.type == LLAMA_DIT_SD35_LARGE || params.type == LLAMA_DIT_SD35_LARGE_TURBO) {
        int saved_double = params.num_double_blocks;
        params = llama_dit_default_params(params.type);
        if (saved_double > 0) { params.num_double_blocks = saved_double; }
    } else if (params.type == LLAMA_DIT_HUNYUAN_VIDEO) {
        int saved_double = params.num_double_blocks;
        int saved_single = params.num_single_blocks;
        params = llama_dit_default_params(LLAMA_DIT_HUNYUAN_VIDEO);
        if (saved_double > 0) { params.num_double_blocks = saved_double; }
        if (saved_single > 0) { params.num_single_blocks = saved_single; }
    } else if (params.type == LLAMA_DIT_HUNYUAN_DIT) {
        int saved_mmdit = params.num_mmdit_blocks;
        params = llama_dit_default_params(LLAMA_DIT_HUNYUAN_DIT);
        if (saved_mmdit > 0) { params.num_mmdit_blocks = saved_mmdit; }
    } else if (params.type == LLAMA_DIT_LTX_VIDEO) {
        int saved_mmdit = params.num_mmdit_blocks;
        params = llama_dit_default_params(LLAMA_DIT_LTX_VIDEO);
        if (saved_mmdit > 0) { params.num_mmdit_blocks = saved_mmdit; }
    } else if (params.type == LLAMA_DIT_LUMINA2) {
        int saved_mmdit = params.num_mmdit_blocks;
        params = llama_dit_default_params(LLAMA_DIT_LUMINA2);
        if (saved_mmdit > 0) { params.num_mmdit_blocks = saved_mmdit; }
    } else if (params.type == LLAMA_DIT_MOCHI) {
        int saved_double = params.num_double_blocks;
        params = llama_dit_default_params(LLAMA_DIT_MOCHI);
        if (saved_double > 0) { params.num_double_blocks = saved_double; }
    } else if (params.type == LLAMA_DIT_SANA) {
        int saved_mmdit = params.num_mmdit_blocks;
        params = llama_dit_default_params(LLAMA_DIT_SANA);
        if (saved_mmdit > 0) { params.num_mmdit_blocks = saved_mmdit; }
    } else if (params.type == LLAMA_DIT_AURAFLOW) {
        int saved_double = params.num_double_blocks;
        int saved_single = params.num_single_blocks;
        params = llama_dit_default_params(LLAMA_DIT_AURAFLOW);
        if (saved_double > 0) { params.num_double_blocks = saved_double; }
        if (saved_single > 0) { params.num_single_blocks = saved_single; }
    } else if (params.type == LLAMA_DIT_OPENSORA) {
        int saved_mmdit = params.num_mmdit_blocks;
        params = llama_dit_default_params(LLAMA_DIT_OPENSORA);
        if (saved_mmdit > 0) { params.num_mmdit_blocks = saved_mmdit; }
    } else if (params.type == LLAMA_DIT_LATTE) {
        int saved_mmdit = params.num_mmdit_blocks;
        params = llama_dit_default_params(LLAMA_DIT_LATTE);
        if (saved_mmdit > 0) { params.num_mmdit_blocks = saved_mmdit; }
    }

    params.backend_pref = requested_backend;

    // Read dimensions from metadata if available
    key_idx = gguf_find_key(ctx_gguf, "diffusion.dit.hidden_size");
    if (key_idx >= 0) {
        params.hidden_size = (int)gguf_get_val_u32(ctx_gguf, key_idx);
    }

    key_idx = gguf_find_key(ctx_gguf, "diffusion.dit.num_heads");
    if (key_idx >= 0) {
        params.num_heads = (int)gguf_get_val_u32(ctx_gguf, key_idx);
    }

    key_idx = gguf_find_key(ctx_gguf, "diffusion.dit.num_double_blocks");
    if (key_idx >= 0) {
        params.num_double_blocks = (int)gguf_get_val_u32(ctx_gguf, key_idx);
    }

    key_idx = gguf_find_key(ctx_gguf, "diffusion.dit.num_single_blocks");
    if (key_idx >= 0) {
        params.num_single_blocks = (int)gguf_get_val_u32(ctx_gguf, key_idx);
    }

    key_idx = gguf_find_key(ctx_gguf, "diffusion.dit.context_dim");
    if (key_idx >= 0) {
        params.context_dim = (int)gguf_get_val_u32(ctx_gguf, key_idx);
    }

    key_idx = gguf_find_key(ctx_gguf, "diffusion.dit.pooled_dim");
    if (key_idx >= 0) {
        params.pooled_dim = (int)gguf_get_val_u32(ctx_gguf, key_idx);
    }

    // For Wan: infer hidden_size and block count from tensor shapes if not in metadata
    // This handles city96 GGUFs and sd.cpp GGUFs that have no diffusion.dit.* keys
    if (params.type == LLAMA_DIT_WAN) {
        struct ggml_tensor * probe = ggml_get_tensor(ctx_meta, "blocks.0.self_attn.q.weight");
        if (!probe) { probe = ggml_get_tensor(ctx_meta, "wan.blocks.0.self_attn.q.weight"); }
        if (!probe) { probe = ggml_get_tensor(ctx_meta, "diffusion_model.blocks.0.self_attn.q.weight"); }
        if (!probe) { probe = ggml_get_tensor(ctx_meta, "model.diffusion_model.blocks.0.self_attn.q.weight"); }
        if (probe) {
            int inferred_hidden = (int)probe->ne[0];  // [hidden_size, hidden_size]
            if (inferred_hidden != params.hidden_size) {
                fprintf(stderr, "%s: inferred hidden_size=%d from tensor shapes (default was %d)\n",
                        __func__, inferred_hidden, params.hidden_size);
                params.hidden_size = inferred_hidden;
                // Infer num_heads: Wan always uses head_dim=128
                params.head_dim = 128;
                params.num_heads = params.hidden_size / params.head_dim;
            }
        }

        // Also infer block count from tensor names (defaults may be wrong for 1.3B vs 14B)
        int inferred_blocks = 0;
        int dummy_d = 0, dummy_s = 0;
        dit_infer_type_from_tensors(ctx_meta, &dummy_d, &dummy_s, &inferred_blocks);
        if (inferred_blocks > 0 && inferred_blocks != params.num_mmdit_blocks) {
            fprintf(stderr, "%s: inferred num_mmdit_blocks=%d from tensor names (default was %d)\n",
                    __func__, inferred_blocks, params.num_mmdit_blocks);
            params.num_mmdit_blocks = inferred_blocks;
        }
    }

    // For SD3/SD3.5: infer hidden_size from tensor shapes
    // SD3.5 Large has hidden_size=2432 (38 heads × 64), not 2048 like SD3 Large
    if (params.type == LLAMA_DIT_SD3_MEDIUM || params.type == LLAMA_DIT_SD3_LARGE ||
        params.type == LLAMA_DIT_SD35_MEDIUM || params.type == LLAMA_DIT_SD35_LARGE ||
        params.type == LLAMA_DIT_SD35_LARGE_TURBO) {
        // Probe context_embed weight: [context_dim, hidden_size]
        struct ggml_tensor * probe = ggml_get_tensor(ctx_meta, "context_embedder.weight");
        if (!probe) { probe = ggml_get_tensor(ctx_meta, "diffusion.dit.context_embed.weight"); }
        if (probe) {
            int inferred_hidden = (int)probe->ne[1];  // [context_dim, hidden_size]
            if (inferred_hidden != params.hidden_size) {
                fprintf(stderr, "%s: inferred hidden_size=%d from context_embed tensor (default was %d)\n",
                        __func__, inferred_hidden, params.hidden_size);
                params.hidden_size = inferred_hidden;
                // SD3 uses head_dim=64
                params.head_dim = 64;
                params.num_heads = params.hidden_size / params.head_dim;
            }
        }
    }

    // For FLUX: infer hidden_size, in_channels, context_dim from tensor shapes
    // img_in.weight shape: [in_channels, hidden_size] (patch_size=1 for Klein)
    //                   or [patch_size^2 * in_channels, hidden_size] (patch_size=2 for Dev/Schnell)
    if (params.type == LLAMA_DIT_FLUX_DEV || params.type == LLAMA_DIT_FLUX_SCHNELL ||
        params.type == LLAMA_DIT_FLUX2_DEV || params.type == LLAMA_DIT_FLUX2_KLEIN ||
        params.type == LLAMA_DIT_FLUX_KONTEXT) {
        struct ggml_tensor * probe = ggml_get_tensor(ctx_meta, "img_in.weight");
        if (!probe) { probe = ggml_get_tensor(ctx_meta, "diffusion.dit.img_in.weight"); }
        if (probe) {
            int inferred_hidden = (int)probe->ne[1];  // output dim = hidden_size
            int inferred_in_channels = (int)probe->ne[0];  // input dim
            if (inferred_hidden != params.hidden_size) {
                fprintf(stderr, "%s: inferred hidden_size=%d from img_in tensor (default was %d)\n",
                        __func__, inferred_hidden, params.hidden_size);
                params.hidden_size = inferred_hidden;
                params.head_dim = 128;
                params.num_heads = params.hidden_size / params.head_dim;
            }
            // Probe in_channels from img_in input dimension
            if (inferred_in_channels != params.in_channels) {
                fprintf(stderr, "%s: inferred in_channels=%d from img_in tensor (default was %d)\n",
                        __func__, inferred_in_channels, params.in_channels);
                params.in_channels = inferred_in_channels;
                params.out_channels = inferred_in_channels;
                // Determine patch_size: if in_channels > 16*4=64, it's likely patch_size=1
                if (inferred_in_channels > 64) {
                    params.patch_size = 1;
                }
            }
        }
        // Probe context_dim from txt_in.weight
        struct ggml_tensor * txt_probe = ggml_get_tensor(ctx_meta, "txt_in.weight");
        if (!txt_probe) { txt_probe = ggml_get_tensor(ctx_meta, "diffusion.dit.txt_in.weight"); }
        if (txt_probe) {
            int inferred_context = (int)txt_probe->ne[0];
            if (inferred_context != params.context_dim) {
                fprintf(stderr, "%s: inferred context_dim=%d from txt_in tensor (default was %d)\n",
                        __func__, inferred_context, params.context_dim);
                params.context_dim = inferred_context;
            }
        }
    }

    // For Mochi: infer hidden_size and block count from tensor shapes
    if (params.type == LLAMA_DIT_MOCHI) {
        struct ggml_tensor * probe = ggml_get_tensor(ctx_meta, "blocks.0.attn.qkv_x.weight");
        if (probe) {
            // qkv_x shape: [9216, hidden_size] → hidden_size = ne[1]
            int inferred_hidden = (int)probe->ne[1];
            if (inferred_hidden != params.hidden_size) {
                fprintf(stderr, "%s: inferred hidden_size=%d from Mochi qkv_x tensor (default was %d)\n",
                        __func__, inferred_hidden, params.hidden_size);
                params.hidden_size = inferred_hidden;
                params.head_dim = 128;
                params.num_heads = params.hidden_size / params.head_dim;
            }
        }
    }

    // Derive head_dim from hidden_size and num_heads
    if (params.num_heads > 0) {
        params.head_dim = params.hidden_size / params.num_heads;
    }

    // Create DiT context with updated params
    struct llama_dit_ctx * ctx = llama_dit_create(params);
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

    // Map tensors to DiT structure
    // Try multiple naming conventions for compatibility across converter formats
    auto get_tensor = [&](const std::string & name) -> struct ggml_tensor * {
        auto it = ctx->tensors.find(name);
        if (it != ctx->tensors.end()) {
            return it->second;
        }
        // Try with diffusion.dit. prefix
        it = ctx->tensors.find("diffusion.dit." + name);
        if (it != ctx->tensors.end()) {
            return it->second;
        }
        return nullptr;
    };

    // Time embedding tensors (llama format, BFL "time_in.mlp", or Klein "time_in.in/out_layer")
    ctx->time_embed.mlp1 = get_tensor("diffusion.dit.time_embed.mlp.0.weight");
    if (!ctx->time_embed.mlp1) {
        ctx->time_embed.mlp1 = get_tensor("time_in.mlp.0.weight");
    }
    if (!ctx->time_embed.mlp1) {
        ctx->time_embed.mlp1 = get_tensor("time_in.in_layer.weight");  // FLUX Klein
    }
    ctx->time_embed.mlp1_bias = get_tensor("diffusion.dit.time_embed.mlp.0.bias");
    if (!ctx->time_embed.mlp1_bias) {
        ctx->time_embed.mlp1_bias = get_tensor("time_in.mlp.0.bias");
    }
    if (!ctx->time_embed.mlp1_bias) {
        ctx->time_embed.mlp1_bias = get_tensor("time_in.in_layer.bias");
    }
    ctx->time_embed.mlp2 = get_tensor("diffusion.dit.time_embed.mlp.2.weight");
    if (!ctx->time_embed.mlp2) {
        ctx->time_embed.mlp2 = get_tensor("time_in.mlp.2.weight");
    }
    if (!ctx->time_embed.mlp2) {
        ctx->time_embed.mlp2 = get_tensor("time_in.out_layer.weight");  // FLUX Klein
    }
    ctx->time_embed.mlp2_bias = get_tensor("diffusion.dit.time_embed.mlp.2.bias");
    if (!ctx->time_embed.mlp2_bias) {
        ctx->time_embed.mlp2_bias = get_tensor("time_in.mlp.2.bias");
    }
    if (!ctx->time_embed.mlp2_bias) {
        ctx->time_embed.mlp2_bias = get_tensor("time_in.out_layer.bias");
    }

    // Guidance embedding (FLUX Dev only — llama format, with BFL "guidance_in" fallback)
    if (params.guidance_embed) {
        ctx->guidance_embed.mlp1 = get_tensor("diffusion.dit.guidance_embed.mlp.0.weight");
        if (!ctx->guidance_embed.mlp1) {
            ctx->guidance_embed.mlp1 = get_tensor("guidance_in.mlp.0.weight");
        }
        ctx->guidance_embed.mlp1_bias = get_tensor("diffusion.dit.guidance_embed.mlp.0.bias");
        if (!ctx->guidance_embed.mlp1_bias) {
            ctx->guidance_embed.mlp1_bias = get_tensor("guidance_in.mlp.0.bias");
        }
        ctx->guidance_embed.mlp2 = get_tensor("diffusion.dit.guidance_embed.mlp.2.weight");
        if (!ctx->guidance_embed.mlp2) {
            ctx->guidance_embed.mlp2 = get_tensor("guidance_in.mlp.2.weight");
        }
        ctx->guidance_embed.mlp2_bias = get_tensor("diffusion.dit.guidance_embed.mlp.2.bias");
        if (!ctx->guidance_embed.mlp2_bias) {
            ctx->guidance_embed.mlp2_bias = get_tensor("guidance_in.mlp.2.bias");
        }
    }

    // Text embedding projection
    ctx->text_embed.proj = get_tensor("txt_in.weight");
    ctx->text_embed.proj_bias = get_tensor("txt_in.bias");

    // Patch embedding (image input projection)
    ctx->patch_embed.proj = get_tensor("img_in.weight");
    ctx->patch_embed.proj_bias = get_tensor("img_in.bias");

    // Pooled text embedding projection
    ctx->pooled_embed_proj = get_tensor("vector_in.in_layer.weight");
    ctx->pooled_embed_proj_bias = get_tensor("vector_in.in_layer.bias");

    // Pooled text embed out_layer (BFL FLUX 2-layer MLP: in_layer → SiLU → out_layer)
    // Load into pooled_text_embed.mlp1/mlp2 for the 2-layer forward path
    {
        struct ggml_tensor * out_layer = get_tensor("vector_in.out_layer.weight");
        if (out_layer && ctx->pooled_embed_proj) {
            // Move in_layer to 2-layer MLP structure
            ctx->pooled_text_embed.mlp1 = ctx->pooled_embed_proj;
            ctx->pooled_text_embed.mlp1_bias = ctx->pooled_embed_proj_bias;
            ctx->pooled_text_embed.mlp2 = out_layer;
            ctx->pooled_text_embed.mlp2_bias = get_tensor("vector_in.out_layer.bias");
            // Clear single-layer pointer so forward path uses 2-layer MLP
            ctx->pooled_embed_proj = nullptr;
            ctx->pooled_embed_proj_bias = nullptr;
        }
    }

    // Double blocks (FLUX joint text-image attention)
    // Use bare names — get_tensor tries with "diffusion.dit." prefix fallback
    // Supports both fused QKV (FLUX-original) and separate Q/K/V (HF diffusers)
    for (int i = 0; i < params.num_double_blocks && i < (int)ctx->double_blocks.size(); i++) {
        std::string prefix = "double_blocks." + std::to_string(i);

        auto & block = ctx->double_blocks[i];

        // Image stream attention — try fused QKV first, fall back to separate Q/K/V
        block.img_attn.to_q = get_tensor(prefix + ".img_attn.qkv.weight");
        if (block.img_attn.to_q) {
            // Fused QKV: store in to_q, split during forward (to_k remains null)
            block.img_attn.to_q_bias = get_tensor(prefix + ".img_attn.qkv.bias");
        } else {
            // HF diffusers: separate Q/K/V projections
            block.img_attn.to_q = get_tensor(prefix + ".img_attn.to_q.weight");
            block.img_attn.to_q_bias = get_tensor(prefix + ".img_attn.to_q.bias");
            block.img_attn.to_k = get_tensor(prefix + ".img_attn.to_k.weight");
            block.img_attn.to_k_bias = get_tensor(prefix + ".img_attn.to_k.bias");
            block.img_attn.to_v = get_tensor(prefix + ".img_attn.to_v.weight");
            block.img_attn.to_v_bias = get_tensor(prefix + ".img_attn.to_v.bias");
        }
        block.img_attn.to_out = get_tensor(prefix + ".img_attn.proj.weight");
        block.img_attn.to_out_bias = get_tensor(prefix + ".img_attn.proj.bias");

        // QK normalization (FLUX: RMSNorm scale, AuraFlow: LayerNorm weight+bias)
        block.img_attn.q_norm = get_tensor(prefix + ".img_attn.norm.query_norm.scale");
        block.img_attn.k_norm = get_tensor(prefix + ".img_attn.norm.key_norm.scale");
        if (!block.img_attn.q_norm) {
            // AuraFlow: LayerNorm with weight and bias
            block.img_attn.q_norm = get_tensor(prefix + ".img_attn.norm.query_norm.weight");
            block.img_attn.q_norm_bias = get_tensor(prefix + ".img_attn.norm.query_norm.bias");
            block.img_attn.k_norm = get_tensor(prefix + ".img_attn.norm.key_norm.weight");
            block.img_attn.k_norm_bias = get_tensor(prefix + ".img_attn.norm.key_norm.bias");
        }

        // Image stream MLP
        block.img_mlp.fc1 = get_tensor(prefix + ".img_mlp.0.weight");
        block.img_mlp.fc1_bias = get_tensor(prefix + ".img_mlp.0.bias");
        block.img_mlp.fc1_gate = get_tensor(prefix + ".img_mlp.1.weight");       // SwiGLU gate (AuraFlow)
        block.img_mlp.fc1_gate_bias = get_tensor(prefix + ".img_mlp.1.bias");
        block.img_mlp.fc2 = get_tensor(prefix + ".img_mlp.2.weight");
        block.img_mlp.fc2_bias = get_tensor(prefix + ".img_mlp.2.bias");

        // Image stream modulation (AdaLN)
        // FLUX uses parameterless LayerNorm — no learnable norm weight
        block.img_norm1 = nullptr;
        block.img_norm2 = nullptr;
        block.adaln.silu_linear = get_tensor(prefix + ".img_mod.lin.weight");
        block.adaln.silu_linear_bias = get_tensor(prefix + ".img_mod.lin.bias");

        // Text stream attention — try fused QKV first, fall back to separate Q/K/V
        block.txt_attn.to_q = get_tensor(prefix + ".txt_attn.qkv.weight");
        if (block.txt_attn.to_q) {
            block.txt_attn.to_q_bias = get_tensor(prefix + ".txt_attn.qkv.bias");
        } else {
            block.txt_attn.to_q = get_tensor(prefix + ".txt_attn.to_q.weight");
            block.txt_attn.to_q_bias = get_tensor(prefix + ".txt_attn.to_q.bias");
            block.txt_attn.to_k = get_tensor(prefix + ".txt_attn.to_k.weight");
            block.txt_attn.to_k_bias = get_tensor(prefix + ".txt_attn.to_k.bias");
            block.txt_attn.to_v = get_tensor(prefix + ".txt_attn.to_v.weight");
            block.txt_attn.to_v_bias = get_tensor(prefix + ".txt_attn.to_v.bias");
        }
        block.txt_attn.to_out = get_tensor(prefix + ".txt_attn.proj.weight");
        block.txt_attn.to_out_bias = get_tensor(prefix + ".txt_attn.proj.bias");

        // Text QK normalization
        block.txt_attn.q_norm = get_tensor(prefix + ".txt_attn.norm.query_norm.scale");
        block.txt_attn.k_norm = get_tensor(prefix + ".txt_attn.norm.key_norm.scale");
        if (!block.txt_attn.q_norm) {
            block.txt_attn.q_norm = get_tensor(prefix + ".txt_attn.norm.query_norm.weight");
            block.txt_attn.q_norm_bias = get_tensor(prefix + ".txt_attn.norm.query_norm.bias");
            block.txt_attn.k_norm = get_tensor(prefix + ".txt_attn.norm.key_norm.weight");
            block.txt_attn.k_norm_bias = get_tensor(prefix + ".txt_attn.norm.key_norm.bias");
        }

        // Text stream MLP
        block.txt_mlp.fc1 = get_tensor(prefix + ".txt_mlp.0.weight");
        block.txt_mlp.fc1_bias = get_tensor(prefix + ".txt_mlp.0.bias");
        block.txt_mlp.fc1_gate = get_tensor(prefix + ".txt_mlp.1.weight");       // SwiGLU gate (AuraFlow)
        block.txt_mlp.fc1_gate_bias = get_tensor(prefix + ".txt_mlp.1.bias");
        block.txt_mlp.fc2 = get_tensor(prefix + ".txt_mlp.2.weight");
        block.txt_mlp.fc2_bias = get_tensor(prefix + ".txt_mlp.2.bias");

        // Text stream modulation (separate for HunyuanVideo, shared img_mod for FLUX)
        // FLUX uses parameterless LayerNorm — no learnable norm weight
        block.txt_norm1 = nullptr;
        block.txt_norm2 = nullptr;
        block.txt_adaln.silu_linear = get_tensor(prefix + ".txt_mod.lin.weight");
        block.txt_adaln.silu_linear_bias = get_tensor(prefix + ".txt_mod.lin.bias");
    }

    // FLUX Klein: shared modulation weights across all double blocks
    // Instead of per-block img_mod/txt_mod, Klein has single shared tensors
    if (params.num_double_blocks > 0 && !ctx->double_blocks[0].adaln.silu_linear) {
        struct ggml_tensor * shared_img_mod = get_tensor("double_stream_modulation_img.lin.weight");
        struct ggml_tensor * shared_img_mod_bias = get_tensor("double_stream_modulation_img.lin.bias");
        struct ggml_tensor * shared_txt_mod = get_tensor("double_stream_modulation_txt.lin.weight");
        struct ggml_tensor * shared_txt_mod_bias = get_tensor("double_stream_modulation_txt.lin.bias");
        if (shared_img_mod) {
            fprintf(stderr, "%s: using shared double block modulation weights (Klein-style)\n", __func__);
            for (int i = 0; i < params.num_double_blocks && i < (int)ctx->double_blocks.size(); i++) {
                ctx->double_blocks[i].adaln.silu_linear = shared_img_mod;
                ctx->double_blocks[i].adaln.silu_linear_bias = shared_img_mod_bias;
                ctx->double_blocks[i].txt_adaln.silu_linear = shared_txt_mod;
                ctx->double_blocks[i].txt_adaln.silu_linear_bias = shared_txt_mod_bias;
            }
        }
    }

    // Single blocks (FLUX image-only self-attention)
    // Supports both fused linear1 (FLUX-original) and separate Q/K/V + proj_mlp (HF diffusers)
    for (int i = 0; i < params.num_single_blocks && i < (int)ctx->single_blocks.size(); i++) {
        std::string prefix = "single_blocks." + std::to_string(i);

        auto & block = ctx->single_blocks[i];

        // Try fused linear1 (Q+K+V+MLP_proj) first
        block.attn.to_q = get_tensor(prefix + ".linear1.weight");
        if (block.attn.to_q) {
            // Fused format: linear1 contains [Q, K, V, MLP_proj]
            block.attn.to_q_bias = get_tensor(prefix + ".linear1.bias");
        } else {
            // HF diffusers: separate Q/K/V + proj_mlp
            block.attn.to_q = get_tensor(prefix + ".attn.to_q.weight");
            block.attn.to_q_bias = get_tensor(prefix + ".attn.to_q.bias");
            block.attn.to_k = get_tensor(prefix + ".attn.to_k.weight");
            block.attn.to_k_bias = get_tensor(prefix + ".attn.to_k.bias");
            block.attn.to_v = get_tensor(prefix + ".attn.to_v.weight");
            block.attn.to_v_bias = get_tensor(prefix + ".attn.to_v.bias");
            // MLP gate projection (parallel with attention in FLUX architecture)
            block.mlp.fc1 = get_tensor(prefix + ".proj_mlp.weight");
            block.mlp.fc1_bias = get_tensor(prefix + ".proj_mlp.bias");
        }

        // Output projection (linear2 or proj_out)
        block.attn.to_out = get_tensor(prefix + ".linear2.weight");
        block.attn.to_out_bias = get_tensor(prefix + ".linear2.bias");

        // QK normalization (FLUX: RMSNorm scale, AuraFlow: LayerNorm weight+bias)
        block.attn.q_norm = get_tensor(prefix + ".norm.query_norm.scale");
        block.attn.k_norm = get_tensor(prefix + ".norm.key_norm.scale");
        if (!block.attn.q_norm) {
            block.attn.q_norm = get_tensor(prefix + ".norm.query_norm.weight");
            block.attn.q_norm_bias = get_tensor(prefix + ".norm.query_norm.bias");
            block.attn.k_norm = get_tensor(prefix + ".norm.key_norm.weight");
            block.attn.k_norm_bias = get_tensor(prefix + ".norm.key_norm.bias");
        }

        // AuraFlow single blocks: SwiGLU MLP (3 layers) replaces FLUX proj_mlp
        {
            struct ggml_tensor * swiglu_fc1 = get_tensor(prefix + ".mlp.0.weight");
            if (swiglu_fc1) {
                block.mlp.fc1 = swiglu_fc1;
                block.mlp.fc1_bias = get_tensor(prefix + ".mlp.0.bias");
                block.mlp.fc1_gate = get_tensor(prefix + ".mlp.1.weight");
                block.mlp.fc1_gate_bias = get_tensor(prefix + ".mlp.1.bias");
                block.mlp.fc2 = get_tensor(prefix + ".mlp.2.weight");
                block.mlp.fc2_bias = get_tensor(prefix + ".mlp.2.bias");
            }
        }

        // Norm and modulation
        // FLUX uses parameterless LayerNorm — no learnable norm weight
        block.norm = nullptr;
        block.adaln.silu_linear = get_tensor(prefix + ".modulation.lin.weight");
        block.adaln.silu_linear_bias = get_tensor(prefix + ".modulation.lin.bias");
    }

    // FLUX Klein: shared modulation weight across all single blocks
    if (params.num_single_blocks > 0 && !ctx->single_blocks[0].adaln.silu_linear) {
        struct ggml_tensor * shared_single_mod = get_tensor("single_stream_modulation.lin.weight");
        struct ggml_tensor * shared_single_mod_bias = get_tensor("single_stream_modulation.lin.bias");
        if (shared_single_mod) {
            fprintf(stderr, "%s: using shared single block modulation weight (Klein-style)\n", __func__);
            for (int i = 0; i < params.num_single_blocks && i < (int)ctx->single_blocks.size(); i++) {
                ctx->single_blocks[i].adaln.silu_linear = shared_single_mod;
                ctx->single_blocks[i].adaln.silu_linear_bias = shared_single_mod_bias;
            }
        }
    }

    // Final layer (FLUX/standard naming, with BFL bare name + proj_out fallbacks)
    ctx->output.proj = get_tensor("diffusion.dit.final_layer.linear.weight");
    if (ctx->output.proj) {
        ctx->output.proj_bias = get_tensor("diffusion.dit.final_layer.linear.bias");
    } else {
        // BFL bare naming: final_layer.linear.weight
        ctx->output.proj = get_tensor("final_layer.linear.weight");
        if (ctx->output.proj) {
            ctx->output.proj_bias = get_tensor("final_layer.linear.bias");
        } else {
            // HF diffusers: proj_out is the final output projection (no AdaLN)
            ctx->output.proj = get_tensor("proj_out.weight");
            ctx->output.proj_bias = get_tensor("proj_out.bias");
        }
    }
    ctx->output.adaln.silu_linear = get_tensor("diffusion.dit.final_layer.adaLN_modulation.1.weight");
    if (!ctx->output.adaln.silu_linear) {
        // BFL bare naming
        ctx->output.adaln.silu_linear = get_tensor("final_layer.adaLN_modulation.1.weight");
    }
    ctx->output.adaln.silu_linear_bias = get_tensor("diffusion.dit.final_layer.adaLN_modulation.1.bias");
    if (!ctx->output.adaln.silu_linear_bias) {
        ctx->output.adaln.silu_linear_bias = get_tensor("final_layer.adaLN_modulation.1.bias");
    }

    // AuraFlow-specific tensor loading
    if (params.type == LLAMA_DIT_AURAFLOW) {
        // Register tokens: 8 learned tokens prepended to text
        ctx->register_tokens = get_tensor("register_tokens");

        // Context embedder (text projection): Linear(2048 → 3072)
        if (!ctx->text_embed.proj) {
            ctx->text_embed.proj = get_tensor("context_embedder.weight");
            ctx->text_embed.proj_bias = get_tensor("context_embedder.bias");
        }

        // Learned 2D positional embedding: [3072, 9216] = 96x96 grid
        if (!ctx->pos_embed) {
            ctx->pos_embed = get_tensor("pos_embed");
        }

        // Output AdaLN modulation: norm_out.linear (no LayerNorm, just shift+scale)
        if (!ctx->output.adaln.silu_linear) {
            ctx->output.adaln.silu_linear = get_tensor("norm_out.linear.weight");
            ctx->output.adaln.silu_linear_bias = get_tensor("norm_out.linear.bias");
        }

        // Output projection (no bias)
        if (!ctx->output.proj) {
            ctx->output.proj = get_tensor("proj_out.weight");
            ctx->output.proj_bias = get_tensor("proj_out.bias");
        }

        fprintf(stderr, "%s: loaded AuraFlow tensors (register_tokens=%s, pos_embed=%s)\n",
                __func__,
                ctx->register_tokens ? "yes" : "no",
                ctx->pos_embed ? "yes" : "no");
    }

    // Qwen-Image-2.1 tensor loading.  It deliberately does not use the
    // Qwen-Image 1.x MMDiT container below: its blocks are single-stream and
    // its txt_in is a norm -> linear -> GELU -> linear projection.
    if (params.type == LLAMA_DIT_QWEN_IMAGE_21) {
        auto & e = ctx->qwen21_embed;
        e.text_norm = get_tensor("txt_in.text_norm.weight");
        e.text_in = get_tensor("txt_in.in_layer.weight");
        e.text_out = get_tensor("txt_in.out_layer.weight");
        e.modulation = get_tensor("modulation.1.weight");
        e.final_scale = get_tensor("norm_out.linear.weight");
        ctx->patch_embed.proj = get_tensor("img_in.weight");
        ctx->time_embed.mlp1 = get_tensor("time_text_embed.timestep_embedder.linear_1.weight");
        ctx->time_embed.mlp1_bias = get_tensor("time_text_embed.timestep_embedder.linear_1.bias");
        ctx->time_embed.mlp2 = get_tensor("time_text_embed.timestep_embedder.linear_2.weight");
        ctx->time_embed.mlp2_bias = get_tensor("time_text_embed.timestep_embedder.linear_2.bias");
        ctx->output.proj = get_tensor("proj_out.weight");
        ctx->output.proj_bias = get_tensor("proj_out.bias");
        ctx->qwen21_blocks.resize(params.num_mmdit_blocks);
        for (int i = 0; i < params.num_mmdit_blocks; ++i) {
            const std::string p = "transformer_blocks." + std::to_string(i);
            auto & b = ctx->qwen21_blocks[i];
            b.attn.to_q = get_tensor(p + ".attn.to_q.weight");
            b.attn.to_k = get_tensor(p + ".attn.to_k.weight");
            b.attn.to_v = get_tensor(p + ".attn.to_v.weight");
            b.attn.to_out = get_tensor(p + ".attn.to_out.0.weight");
            b.attn.q_norm = get_tensor(p + ".attn.norm_q.weight");
            b.attn.k_norm = get_tensor(p + ".attn.norm_k.weight");
            b.mlp_gate_up = get_tensor(p + ".img_mlp.gate_up.weight");
            b.mlp_gate = get_tensor(p + ".img_mlp.gate_layer.weight");
            b.mlp_up = get_tensor(p + ".img_mlp.proj.weight");
            b.mlp_out = get_tensor(p + ".img_mlp.out.weight");
        }
        fprintf(stderr, "%s: loaded Qwen-Image-2.1 tensors (%zu blocks)\n", __func__, ctx->qwen21_blocks.size());
    }

    // Qwen-Image tensor loading (uses different naming convention)
    if (params.type == LLAMA_DIT_QWEN_IMAGE || params.type == LLAMA_DIT_QWEN_IMAGE_EDIT) {
        fprintf(stderr, "%s: loading Qwen-Image tensors with native naming convention\n", __func__);

        // Patch embedding (image input projection)
        ctx->patch_embed.proj = get_tensor("img_in.weight");
        ctx->patch_embed.proj_bias = get_tensor("img_in.bias");

        // Text embedding projection
        ctx->text_embed.proj = get_tensor("txt_in.weight");
        ctx->text_embed.proj_bias = get_tensor("txt_in.bias");

        // Time embedding (Qwen-Image uses "time_text_embed.timestep_embedder.*")
        ctx->time_embed.mlp1 = get_tensor("time_text_embed.timestep_embedder.linear_1.weight");
        ctx->time_embed.mlp1_bias = get_tensor("time_text_embed.timestep_embedder.linear_1.bias");
        ctx->time_embed.mlp2 = get_tensor("time_text_embed.timestep_embedder.linear_2.weight");
        ctx->time_embed.mlp2_bias = get_tensor("time_text_embed.timestep_embedder.linear_2.bias");

        // Pooled text embedding (Qwen-Image uses "time_text_embed.text_embedder.*")
        ctx->pooled_text_embed.mlp1 = get_tensor("time_text_embed.text_embedder.linear_1.weight");
        ctx->pooled_text_embed.mlp1_bias = get_tensor("time_text_embed.text_embedder.linear_1.bias");
        ctx->pooled_text_embed.mlp2 = get_tensor("time_text_embed.text_embedder.linear_2.weight");
        ctx->pooled_text_embed.mlp2_bias = get_tensor("time_text_embed.text_embedder.linear_2.bias");

        // Text normalization (RMSNorm applied after txt_in projection, before transformer blocks)
        ctx->text_embed.norm = get_tensor("txt_norm.weight");

        // Output projection
        ctx->output.proj = get_tensor("proj_out.weight");
        ctx->output.proj_bias = get_tensor("proj_out.bias");
        ctx->output.adaln.silu_linear = get_tensor("norm_out.linear.weight");
        ctx->output.adaln.silu_linear_bias = get_tensor("norm_out.linear.bias");

        // MMDiT blocks (Qwen-Image uses "transformer_blocks.X.*" naming)
        for (int i = 0; i < params.num_mmdit_blocks && i < (int)ctx->mmdit_blocks.size(); i++) {
            std::string prefix = "transformer_blocks." + std::to_string(i);

            auto & block = ctx->mmdit_blocks[i];

            // Image attention (to_q/k/v for image stream)
            block.attn.to_q = get_tensor(prefix + ".attn.to_q.weight");
            block.attn.to_q_bias = get_tensor(prefix + ".attn.to_q.bias");
            block.attn.to_k = get_tensor(prefix + ".attn.to_k.weight");
            block.attn.to_k_bias = get_tensor(prefix + ".attn.to_k.bias");
            block.attn.to_v = get_tensor(prefix + ".attn.to_v.weight");
            block.attn.to_v_bias = get_tensor(prefix + ".attn.to_v.bias");
            block.attn.to_out = get_tensor(prefix + ".attn.to_out.0.weight");
            block.attn.to_out_bias = get_tensor(prefix + ".attn.to_out.0.bias");

            // QK normalization for image stream
            block.attn.q_norm = get_tensor(prefix + ".attn.norm_q.weight");
            block.attn.k_norm = get_tensor(prefix + ".attn.norm_k.weight");

            // Text attention (add_q/k/v for text stream in joint attention)
            // Note: Qwen-Image has separate text Q/K/V projections for joint attention
            // We store these in a way compatible with the MMDiT block structure
            // These are accessible via the tensor map: prefix + ".attn.add_q_proj.weight" etc.

            // Image MLP (standard GELU: net.0.proj is fc1, net.2 is fc2)
            block.mlp_img.fc1 = get_tensor(prefix + ".img_mlp.net.0.proj.weight");
            block.mlp_img.fc1_bias = get_tensor(prefix + ".img_mlp.net.0.proj.bias");
            block.mlp_img.fc2 = get_tensor(prefix + ".img_mlp.net.2.weight");
            block.mlp_img.fc2_bias = get_tensor(prefix + ".img_mlp.net.2.bias");

            // Text MLP
            block.mlp_txt.fc1 = get_tensor(prefix + ".txt_mlp.net.0.proj.weight");
            block.mlp_txt.fc1_bias = get_tensor(prefix + ".txt_mlp.net.0.proj.bias");
            block.mlp_txt.fc2 = get_tensor(prefix + ".txt_mlp.net.2.weight");
            block.mlp_txt.fc2_bias = get_tensor(prefix + ".txt_mlp.net.2.bias");

            // AdaLN modulation for image stream (img_mod.1 produces scale/shift/gate)
            block.adaln.silu_linear = get_tensor(prefix + ".img_mod.1.weight");
            block.adaln.silu_linear_bias = get_tensor(prefix + ".img_mod.1.bias");

            // Store text modulation in the tensor map for forward pass access
            // The forward pass will need to access: prefix + ".txt_mod.1.weight/bias"
        }

        fprintf(stderr, "%s: loaded %d Qwen-Image MMDiT blocks\n", __func__, params.num_mmdit_blocks);
    }

    // Chroma tensor loading (distilled guidance layer)
    if (params.type == LLAMA_DIT_CHROMA) {
        fprintf(stderr, "%s: loading Chroma tensors (distilled guidance + FLUX blocks)\n", __func__);

        // Chroma reuses FLUX double/single block tensors (already loaded above)
        // Load the ChromaApproximator (distilled guidance layer)
        auto try_tensor = [&](const std::string & name) -> struct ggml_tensor * {
            auto * t = get_tensor(name);
            if (!t) { t = get_tensor("diffusion.dit." + name); }
            return t;
        };

        ctx->chroma_approx.in_proj = try_tensor("distilled_guidance_layer.in_proj.weight");
        ctx->chroma_approx.in_proj_bias = try_tensor("distilled_guidance_layer.in_proj.bias");
        ctx->chroma_approx.out_proj = try_tensor("distilled_guidance_layer.out_proj.weight");
        ctx->chroma_approx.out_proj_bias = try_tensor("distilled_guidance_layer.out_proj.bias");

        ctx->chroma_approx.n_layers = params.chroma_approx_layers;
        for (int i = 0; i < params.chroma_approx_layers && i < 5; i++) {
            std::string lp = "distilled_guidance_layer.layers." + std::to_string(i);
            ctx->chroma_approx.layers[i].linear1 = try_tensor(lp + ".linear1.weight");
            ctx->chroma_approx.layers[i].linear1_bias = try_tensor(lp + ".linear1.bias");
            ctx->chroma_approx.layers[i].linear2 = try_tensor(lp + ".linear2.weight");
            ctx->chroma_approx.layers[i].linear2_bias = try_tensor(lp + ".linear2.bias");
            ctx->chroma_approx.layers[i].norm = try_tensor(lp + ".norm.weight");
        }

        fprintf(stderr, "%s: loaded Chroma distilled guidance layer (%d MLP layers)\n",
                __func__, params.chroma_approx_layers);
    }

    // Z-Image tensor loading (uses Lumina2 block infrastructure)
    // Z-Image-Turbo GGUFs use Lumina2-compatible architecture with different tensor naming:
    //   attention_norm1/norm2 (sandwich norms), attention.qkv (fused QKV),
    //   feed_forward.w1/w2/w3 (SwiGLU), adaLN_modulation.0 (adaln)
    if (params.type == LLAMA_DIT_Z_IMAGE) {
        fprintf(stderr, "%s: loading Z-Image tensors (Lumina2-compatible)\n", __func__);

        // Try with and without prefix
        auto try_tensor = [&](const std::string & name) -> struct ggml_tensor * {
            auto * t = get_tensor(name);
            if (!t) { t = get_tensor("diffusion.dit." + name); }
            return t;
        };

        // Patch embedding
        ctx->patch_embed.proj = try_tensor("x_embedder.weight");
        ctx->patch_embed.proj_bias = try_tensor("x_embedder.bias");

        // Timestep embedding
        ctx->time_embed.mlp1 = try_tensor("t_embedder.mlp.0.weight");
        ctx->time_embed.mlp1_bias = try_tensor("t_embedder.mlp.0.bias");
        ctx->time_embed.mlp2 = try_tensor("t_embedder.mlp.2.weight");
        ctx->time_embed.mlp2_bias = try_tensor("t_embedder.mlp.2.bias");

        // Caption embedder (RMSNorm + Linear)
        ctx->z_embed.cap_norm = try_tensor("cap_embedder.0.weight");
        ctx->z_embed.cap_proj = try_tensor("cap_embedder.1.weight");
        ctx->z_embed.cap_proj_bias = try_tensor("cap_embedder.1.bias");

        // Padding tokens
        ctx->z_embed.cap_pad_token = try_tensor("cap_pad_token");
        ctx->z_embed.x_pad_token = try_tensor("x_pad_token");

        // Helper lambda to load Z-Image block into Lumina2 block structure
        // Supports two naming conventions:
        //   Turbo GGUF:     fused attention.qkv, attention.out, attention.q_norm/k_norm
        //   Converter GGUF: separate attention.to_q/to_k/to_v, attention.to_out.0, attention.norm_q/norm_k
        // Uses try_tensor to handle both bare and diffusion.dit. prefixed names.
        auto load_z_lumina2_block = [&](dit_lumina2_block & block, const std::string & prefix, bool modulated) {
            // Sandwich norms: attention_norm1 (pre-attn), attention_norm2 (post-attn),
            //                  ffn_norm1 (pre-FFN), ffn_norm2 (post-FFN)
            block.norm1 = try_tensor(prefix + ".attention_norm1.weight");
            block.norm2 = try_tensor(prefix + ".attention_norm2.weight");
            block.ffn_norm1 = try_tensor(prefix + ".ffn_norm1.weight");
            block.ffn_norm2 = try_tensor(prefix + ".ffn_norm2.weight");

            // Attention: try fused QKV first (turbo GGUF), fall back to separate Q/K/V (converter)
            block.fused_qkv = try_tensor(prefix + ".attention.qkv.weight");
            if (block.fused_qkv) {
                // Fused QKV: turbo GGUF naming
                block.to_q = nullptr;
                block.to_k = nullptr;
                block.to_v = nullptr;
                block.to_out = try_tensor(prefix + ".attention.out.weight");
                block.norm_q = try_tensor(prefix + ".attention.q_norm.weight");
                block.norm_k = try_tensor(prefix + ".attention.k_norm.weight");
            } else {
                // Separate Q/K/V: converter GGUF naming
                block.to_q = try_tensor(prefix + ".attention.to_q.weight");
                block.to_k = try_tensor(prefix + ".attention.to_k.weight");
                block.to_v = try_tensor(prefix + ".attention.to_v.weight");
                block.to_out = try_tensor(prefix + ".attention.to_out.0.weight");
                block.norm_q = try_tensor(prefix + ".attention.norm_q.weight");
                block.norm_k = try_tensor(prefix + ".attention.norm_k.weight");
            }

            // SwiGLU FFN: w1 (gate), w2 (down), w3 (up) — no bias
            block.ffn_w1 = try_tensor(prefix + ".feed_forward.w1.weight");
            block.ffn_w2 = try_tensor(prefix + ".feed_forward.w2.weight");
            block.ffn_w3 = try_tensor(prefix + ".feed_forward.w3.weight");

            // AdaLN modulation (only for modulated blocks)
            if (modulated) {
                block.adaln_linear = try_tensor(prefix + ".adaLN_modulation.0.weight");
                block.adaln_linear_bias = try_tensor(prefix + ".adaLN_modulation.0.bias");
            } else {
                block.adaln_linear = nullptr;
                block.adaln_linear_bias = nullptr;
            }
        };

        // Context refiner blocks (no modulation)
        for (int i = 0; i < params.num_refine_layers && i < (int)ctx->lumina2_context_refiner.size(); i++) {
            load_z_lumina2_block(ctx->lumina2_context_refiner[i],
                "context_refiner." + std::to_string(i), false);
        }

        // Noise refiner blocks (with modulation)
        for (int i = 0; i < params.num_refine_layers && i < (int)ctx->lumina2_noise_refiner.size(); i++) {
            load_z_lumina2_block(ctx->lumina2_noise_refiner[i],
                "noise_refiner." + std::to_string(i), true);
        }

        // Main joint layers (with modulation)
        for (int i = 0; i < params.num_mmdit_blocks && i < (int)ctx->lumina2_layers.size(); i++) {
            load_z_lumina2_block(ctx->lumina2_layers[i],
                "layers." + std::to_string(i), true);
        }

        // Final layer
        ctx->output.norm = nullptr;  // Z-Image has no separate final norm weight
        ctx->output.proj = try_tensor("final_layer.linear.weight");
        ctx->output.proj_bias = try_tensor("final_layer.linear.bias");
        ctx->output.adaln.silu_linear = try_tensor("final_layer.adaLN_modulation.1.weight");
        ctx->output.adaln.silu_linear_bias = try_tensor("final_layer.adaLN_modulation.1.bias");

        // Validate loading
        bool has_blocks = (ctx->lumina2_layers.size() > 0 &&
                          (ctx->lumina2_layers[0].fused_qkv || ctx->lumina2_layers[0].to_q));
        const char * attn_fmt = ctx->lumina2_layers.size() > 0 && ctx->lumina2_layers[0].fused_qkv
                              ? "fused QKV" : "separate Q/K/V";
        fprintf(stderr, "%s: loaded Z-Image tensors: %d main layers (%s, %s), %d noise refiners, %d context refiners\n",
                __func__, params.num_mmdit_blocks,
                has_blocks ? "OK" : "MISSING", attn_fmt,
                params.num_refine_layers, params.num_refine_layers);
    }

    // Krea-2-Turbo tensor loading.
    // Names are the verbatim Krea mirror names emitted by scripts/convert-diffusion.py
    // (Task 7 report, "the emitted GGUF tensor-name contract"): no prefix, identity
    // mapping. Two contract points the converter already handled:
    //   * every `.scale` tensor is stored PRE-BAKED as 1+w -> consume with a plain
    //     ggml_mul after ggml_rms_norm; never re-add 1.
    //   * `blocks.N.mod.lin` ships reshaped to ggml ne [hidden, 6], matching
    //     dit_krea2_block::scale_shift_table.
    // `last.down.weight` / `last.up.weight` are DEAD checkpoint weights: present in
    // the GGUF, never read by Krea2FinalLayer.forward. They are deliberately not
    // loaded and their presence must not fail the load.
    if (params.type == LLAMA_DIT_KREA2) {
        fprintf(stderr, "%s: loading Krea-2-Turbo tensors\n", __func__);

        auto try_tensor = [&](const std::string & name) -> struct ggml_tensor * {
            auto * t = get_tensor(name);
            if (!t) { t = get_tensor("diffusion.dit." + name); }
            return t;
        };

        // Patch embedding: img_in / x_embedder == `first` (Linear 64 -> 6144, +bias)
        ctx->patch_embed.proj      = try_tensor("first.weight");
        ctx->patch_embed.proj_bias = try_tensor("first.bias");

        // Timestep embedding: `tmlp` == time_embed (256 -> 6144 -> 6144, GELU-tanh between)
        ctx->time_embed.mlp1      = try_tensor("tmlp.0.weight");
        ctx->time_embed.mlp1_bias = try_tensor("tmlp.0.bias");
        ctx->time_embed.mlp2      = try_tensor("tmlp.2.weight");
        ctx->time_embed.mlp2_bias = try_tensor("tmlp.2.bias");

        // Shared 6-way AdaLN source: `tproj` == time_mod_proj (6144 -> 6*6144, +bias).
        // Parked in output.adaln because it is a single Linear applied to t_emb; the
        // krea2 branch applies GELU-tanh (not SiLU) before it.
        ctx->output.adaln.silu_linear      = try_tensor("tproj.1.weight");
        ctx->output.adaln.silu_linear_bias = try_tensor("tproj.1.bias");

        // Caption projection: `txtmlp` == txt_in
        //   RMSNorm(txtmlp.0.scale) -> Linear txtmlp.1 (+bias) -> GELU-tanh -> Linear txtmlp.3 (+bias)
        // The shared text path in build_graph applies exactly this sequence.
        ctx->text_embed.norm        = try_tensor("txtmlp.0.scale");
        ctx->text_embed.proj        = try_tensor("txtmlp.1.weight");
        ctx->text_embed.proj_bias   = try_tensor("txtmlp.1.bias");
        ctx->text_embed.proj2       = try_tensor("txtmlp.3.weight");
        ctx->text_embed.proj2_bias  = try_tensor("txtmlp.3.bias");

        // Final layer (`last`): AdaLN table + RMSNorm + 6144 -> 64 projection.
        ctx->output.norm                = try_tensor("last.norm.scale");
        ctx->output_scale_shift_table   = try_tensor("last.modulation.lin");
        ctx->output.proj                = try_tensor("last.linear.weight");
        ctx->output.proj_bias           = try_tensor("last.linear.bias");

        // One DiT block (GQA 48:12, sigmoid attn gate, SwiGLU, 6-way AdaLN table).
        auto load_krea2_block = [&](dit_krea2_block & block, const std::string & prefix) {
            block.norm1     = try_tensor(prefix + ".prenorm.scale");
            block.norm2     = try_tensor(prefix + ".postnorm.scale");
            block.q_proj    = try_tensor(prefix + ".attn.wq.weight");
            block.k_proj    = try_tensor(prefix + ".attn.wk.weight");
            block.v_proj    = try_tensor(prefix + ".attn.wv.weight");
            block.out_proj  = try_tensor(prefix + ".attn.wo.weight");
            block.attn_gate = try_tensor(prefix + ".attn.gate.weight");
            block.norm_q    = try_tensor(prefix + ".attn.qknorm.qnorm.scale");
            block.norm_k    = try_tensor(prefix + ".attn.qknorm.knorm.scale");
            block.ffn_w1    = try_tensor(prefix + ".mlp.gate.weight");
            block.ffn_w3    = try_tensor(prefix + ".mlp.up.weight");
            block.ffn_w2    = try_tensor(prefix + ".mlp.down.weight");
            block.scale_shift_table = try_tensor(prefix + ".mod.lin");
        };

        // One text-fusion refiner block (full MHA 20x128, no RoPE, no modulation).
        auto load_krea2_refiner_block = [&](dit_krea2_refiner_block & block, const std::string & prefix) {
            block.prenorm   = try_tensor(prefix + ".prenorm.scale");
            block.postnorm  = try_tensor(prefix + ".postnorm.scale");
            block.q_proj    = try_tensor(prefix + ".attn.wq.weight");
            block.k_proj    = try_tensor(prefix + ".attn.wk.weight");
            block.v_proj    = try_tensor(prefix + ".attn.wv.weight");
            block.out_proj  = try_tensor(prefix + ".attn.wo.weight");
            block.attn_gate = try_tensor(prefix + ".attn.gate.weight");
            block.norm_q    = try_tensor(prefix + ".attn.qknorm.qnorm.scale");
            block.norm_k    = try_tensor(prefix + ".attn.qknorm.knorm.scale");
            block.ffn_w1    = try_tensor(prefix + ".mlp.gate.weight");
            block.ffn_w3    = try_tensor(prefix + ".mlp.up.weight");
            block.ffn_w2    = try_tensor(prefix + ".mlp.down.weight");
        };

        int missing = 0;
        for (int i = 0; i < params.num_mmdit_blocks && i < (int)ctx->krea2_layers.size(); i++) {
            load_krea2_block(ctx->krea2_layers[i], "blocks." + std::to_string(i));
            const dit_krea2_block & b = ctx->krea2_layers[i];
            if (!b.norm1 || !b.norm2 || !b.q_proj || !b.k_proj || !b.v_proj || !b.out_proj ||
                !b.attn_gate || !b.norm_q || !b.norm_k ||
                !b.ffn_w1 || !b.ffn_w2 || !b.ffn_w3 || !b.scale_shift_table) {
                missing++;
            }
        }

        int refiner_missing = 0;
        auto refiner_incomplete = [](const dit_krea2_refiner_block & b) {
            return !b.prenorm || !b.postnorm || !b.q_proj || !b.k_proj || !b.v_proj ||
                   !b.out_proj || !b.attn_gate || !b.norm_q || !b.norm_k ||
                   !b.ffn_w1 || !b.ffn_w2 || !b.ffn_w3;
        };
        for (int i = 0; i < (int)ctx->krea2_refiner.layerwise.size(); i++) {
            load_krea2_refiner_block(ctx->krea2_refiner.layerwise[i],
                "txtfusion.layerwise_blocks." + std::to_string(i));
            if (refiner_incomplete(ctx->krea2_refiner.layerwise[i])) refiner_missing++;
        }
        for (int i = 0; i < (int)ctx->krea2_refiner.token.size(); i++) {
            load_krea2_refiner_block(ctx->krea2_refiner.token[i],
                "txtfusion.refiner_blocks." + std::to_string(i));
            if (refiner_incomplete(ctx->krea2_refiner.token[i])) refiner_missing++;
        }
        ctx->krea2_refiner.projector = try_tensor("txtfusion.projector.weight");
        if (!ctx->krea2_refiner.projector) refiner_missing++;

        const bool head_ok = ctx->patch_embed.proj && ctx->patch_embed.proj_bias &&
                             ctx->time_embed.mlp1 && ctx->time_embed.mlp2 &&
                             ctx->output.adaln.silu_linear && ctx->output.norm &&
                             ctx->output_scale_shift_table && ctx->output.proj &&
                             ctx->output.proj_bias &&
                             ctx->text_embed.norm && ctx->text_embed.proj && ctx->text_embed.proj2;

        ctx->krea2_missing_tensors = missing + refiner_missing + (head_ok ? 0 : 1);

        fprintf(stderr,
            "%s: loaded krea2 tensors: %d layers (%s), refiner %zu layerwise + %zu token (%s), embeds/head (%s)\n",
            __func__, params.num_mmdit_blocks, missing == 0 ? "OK" : "MISSING",
            ctx->krea2_refiner.layerwise.size(), ctx->krea2_refiner.token.size(),
            refiner_missing == 0 ? "OK" : "MISSING",
            head_ok ? "OK" : "MISSING");

        // Refuse a partially-wired Krea-2 context. Every consumer of these
        // tensors is null-guarded (`if (block->norm1)`, `if (head->final_proj)`,
        // ...), so a missing tensor is silently skipped and the graph still
        // returns finite output with plausible variance -- nothing downstream
        // can detect it. Fail loudly here instead.
        if (ctx->krea2_missing_tensors != 0) {
            fprintf(stderr,
                "%s: ERROR: %d required krea2 tensor group(s) missing "
                "(%d of %d blocks, %d refiner group(s), embeds/head %s) -- refusing to load\n",
                __func__, ctx->krea2_missing_tensors, missing, params.num_mmdit_blocks,
                refiner_missing, head_ok ? "OK" : "incomplete");
            gguf_free(ctx_gguf);
            ggml_free(ctx_meta);
            llama_dit_free(ctx);
            return nullptr;
        }
    }

    // Wan tensor loading
    if (params.type == LLAMA_DIT_WAN) {
        fprintf(stderr, "%s: loading Wan tensors\n", __func__);

        // Try with and without prefix (wan.X or diffusion_model.X or model.diffusion_model.X or bare X)
        auto try_tensor = [&](const std::string & name) -> struct ggml_tensor * {
            auto * t = get_tensor(name);
            if (!t) { t = get_tensor("wan." + name); }
            if (!t) { t = get_tensor("diffusion_model." + name); }
            if (!t) { t = get_tensor("model.diffusion_model." + name); }
            return t;
        };

        // Time embedding MLP (2-layer: Linear → SiLU → Linear)
        ctx->time_embed.mlp1 = try_tensor("time_embedding.0.weight");
        ctx->time_embed.mlp1_bias = try_tensor("time_embedding.0.bias");
        ctx->time_embed.mlp2 = try_tensor("time_embedding.2.weight");
        ctx->time_embed.mlp2_bias = try_tensor("time_embedding.2.bias");

        // Time projection (SiLU → Linear → 6*hidden modulation params, shared across blocks)
        ctx->time_projection.weight = try_tensor("time_projection.1.weight");
        ctx->time_projection.bias = try_tensor("time_projection.1.bias");

        // Patch embedding (Conv3d weights: [hidden, in_ch, T=1, H=2, W=2])
        // The weight may be 5D from video 3D conv; loader handles reshape in forward pass
        ctx->patch_embed.proj = try_tensor("patch_embedding.weight");
        ctx->patch_embed.proj_bias = try_tensor("patch_embedding.bias");
        if (!ctx->patch_embed.proj) {
            // Fallback: with .proj. subpath
            ctx->patch_embed.proj = try_tensor("patch_embedding.proj.weight");
            ctx->patch_embed.proj_bias = try_tensor("patch_embedding.proj.bias");
        }

        // Text embedding MLP (2-layer: Linear → GELU → Linear)
        // text_embedding.0: T5 4096 → hidden, text_embedding.2: hidden → hidden
        ctx->text_embed.proj = try_tensor("text_embedding.0.weight");
        ctx->text_embed.proj_bias = try_tensor("text_embedding.0.bias");
        ctx->text_embed.proj2 = try_tensor("text_embedding.2.weight");
        ctx->text_embed.proj2_bias = try_tensor("text_embedding.2.bias");

        // Cross-attention blocks
        for (int i = 0; i < params.num_mmdit_blocks && i < (int)ctx->cross_attn_blocks.size(); i++) {
            std::string prefix = "blocks." + std::to_string(i);

            auto & block = ctx->cross_attn_blocks[i];

            // Only norm3 exists in Wan (pre-FFN LayerNorm with bias)
            block.norm1 = nullptr;  // Wan: no pre-self-attn norm
            block.norm2 = nullptr;  // Wan: no pre-cross-attn norm
            block.norm3 = try_tensor(prefix + ".norm3.weight");
            block.norm3_bias = try_tensor(prefix + ".norm3.bias");

            // Self-attention: .q/.k/.v/.o (NOT _proj)
            block.self_attn.to_q = try_tensor(prefix + ".self_attn.q.weight");
            block.self_attn.to_q_bias = try_tensor(prefix + ".self_attn.q.bias");
            block.self_attn.to_k = try_tensor(prefix + ".self_attn.k.weight");
            block.self_attn.to_k_bias = try_tensor(prefix + ".self_attn.k.bias");
            block.self_attn.to_v = try_tensor(prefix + ".self_attn.v.weight");
            block.self_attn.to_v_bias = try_tensor(prefix + ".self_attn.v.bias");
            block.self_attn.to_out = try_tensor(prefix + ".self_attn.o.weight");
            block.self_attn.to_out_bias = try_tensor(prefix + ".self_attn.o.bias");
            // QK norm: full-hidden RMSNorm (shape [hidden_size], not [head_dim])
            block.self_attn.q_norm = try_tensor(prefix + ".self_attn.norm_q.weight");
            block.self_attn.k_norm = try_tensor(prefix + ".self_attn.norm_k.weight");

            // Cross-attention: .q/.k/.v/.o (NOT _proj)
            block.cross_attn.to_q = try_tensor(prefix + ".cross_attn.q.weight");
            block.cross_attn.to_q_bias = try_tensor(prefix + ".cross_attn.q.bias");
            block.cross_attn.to_k = try_tensor(prefix + ".cross_attn.k.weight");
            block.cross_attn.to_k_bias = try_tensor(prefix + ".cross_attn.k.bias");
            block.cross_attn.to_v = try_tensor(prefix + ".cross_attn.v.weight");
            block.cross_attn.to_v_bias = try_tensor(prefix + ".cross_attn.v.bias");
            block.cross_attn.to_out = try_tensor(prefix + ".cross_attn.o.weight");
            block.cross_attn.to_out_bias = try_tensor(prefix + ".cross_attn.o.bias");
            // Cross-attn QK norm: full-hidden RMSNorm
            block.cross_attn.q_norm = try_tensor(prefix + ".cross_attn.norm_q.weight");
            block.cross_attn.k_norm = try_tensor(prefix + ".cross_attn.norm_k.weight");

            // FFN (GELU MLP: fc1 is up projection, fc2 is down projection)
            block.mlp.fc1 = try_tensor(prefix + ".ffn.0.weight");
            block.mlp.fc1_bias = try_tensor(prefix + ".ffn.0.bias");
            block.mlp.fc2 = try_tensor(prefix + ".ffn.2.weight");
            block.mlp.fc2_bias = try_tensor(prefix + ".ffn.2.bias");

            // Static per-block modulation: learnable [1, 6, hidden] tensor
            // NOT an MLP — just a multiplicative scale for the shared time_projection output
            block.static_modulation = try_tensor(prefix + ".modulation");
        }

        // Final layer (head)
        ctx->output.norm = try_tensor("head.norm.weight");
        if (!ctx->output.norm) {
            ctx->output.norm = try_tensor("final_layer.norm.weight");
        }

        // Output projection (head.head.weight/bias)
        ctx->output.proj = try_tensor("head.head.weight");
        ctx->output.proj_bias = try_tensor("head.head.bias");
        if (!ctx->output.proj) {
            ctx->output.proj = try_tensor("final_layer.linear.weight");
            ctx->output.proj_bias = try_tensor("final_layer.linear.bias");
        }

        // Static head modulation: [1, 2, hidden] (shift + scale)
        // NOT an MLP — multiplied with time_projection output
        ctx->output_static_modulation = try_tensor("head.modulation");

        fprintf(stderr, "%s: loaded Wan tensors: %d cross-attention blocks\n",
                __func__, params.num_mmdit_blocks);

        // Validate critical tensors
        if (!ctx->time_embed.mlp1) {
            fprintf(stderr, "%s: WARNING: missing time_embedding tensors\n", __func__);
        }
        if (!ctx->time_projection.weight) {
            fprintf(stderr, "%s: WARNING: missing time_projection tensors\n", __func__);
        }
        if (!ctx->patch_embed.proj) {
            fprintf(stderr, "%s: WARNING: missing patch_embedding tensors\n", __func__);
        }
        if (!ctx->text_embed.proj) {
            fprintf(stderr, "%s: WARNING: missing text_embedding tensors\n", __func__);
        }
        if (ctx->cross_attn_blocks.size() > 0 && !ctx->cross_attn_blocks[0].self_attn.to_q) {
            fprintf(stderr, "%s: WARNING: missing block 0 self_attn.q tensor\n", __func__);
        }
    }

    // PixArt-Sigma/Alpha tensor loading
    if (params.type == LLAMA_DIT_PIXART_SIGMA || params.type == LLAMA_DIT_PIXART_ALPHA) {
        fprintf(stderr, "%s: loading PixArt tensors\n", __func__);

        // AdaLN-Single: shared timestep projection for all blocks
        // adaln_single.emb.timestep_embedder.linear_1/2 (SiLU-gated timestep embedding)
        ctx->adaln_single.mlp1 = get_tensor("adaln_single.emb.timestep_embedder.linear_1.weight");
        ctx->adaln_single.mlp1_bias = get_tensor("adaln_single.emb.timestep_embedder.linear_1.bias");
        ctx->adaln_single.mlp2 = get_tensor("adaln_single.emb.timestep_embedder.linear_2.weight");
        ctx->adaln_single.mlp2_bias = get_tensor("adaln_single.emb.timestep_embedder.linear_2.bias");
        // adaln_single.linear projects to 6*hidden_size
        ctx->adaln_single.linear = get_tensor("adaln_single.linear.weight");
        ctx->adaln_single.linear_bias = get_tensor("adaln_single.linear.bias");

        // Caption projection: T5 4096 → hidden_size (2-layer MLP with GELU)
        ctx->caption_proj.proj = get_tensor("caption_projection.linear_1.weight");
        ctx->caption_proj.proj_bias = get_tensor("caption_projection.linear_1.bias");
        ctx->caption_proj.proj2 = get_tensor("caption_projection.linear_2.weight");
        ctx->caption_proj.proj2_bias = get_tensor("caption_projection.linear_2.bias");

        // Patch embedding (pos_embed.pos_embed is learned position embedding, may be null for sinusoidal)
        ctx->patch_embed.proj = get_tensor("pos_embed.proj.weight");
        ctx->patch_embed.proj_bias = get_tensor("pos_embed.proj.bias");
        ctx->pos_embed = get_tensor("pos_embed.pos_embed");

        // Transformer blocks (cross-attention DiT with scale_shift_table)
        for (int i = 0; i < params.num_mmdit_blocks && i < (int)ctx->cross_attn_blocks.size(); i++) {
            std::string prefix = "transformer_blocks." + std::to_string(i);
            auto & block = ctx->cross_attn_blocks[i];

            // Self-attention (attn1)
            block.self_attn.to_q = get_tensor(prefix + ".attn1.to_q.weight");
            block.self_attn.to_q_bias = get_tensor(prefix + ".attn1.to_q.bias");
            block.self_attn.to_k = get_tensor(prefix + ".attn1.to_k.weight");
            block.self_attn.to_k_bias = get_tensor(prefix + ".attn1.to_k.bias");
            block.self_attn.to_v = get_tensor(prefix + ".attn1.to_v.weight");
            block.self_attn.to_v_bias = get_tensor(prefix + ".attn1.to_v.bias");
            block.self_attn.to_out = get_tensor(prefix + ".attn1.to_out.0.weight");
            block.self_attn.to_out_bias = get_tensor(prefix + ".attn1.to_out.0.bias");
            block.self_attn.q_norm = nullptr;
            block.self_attn.k_norm = nullptr;

            // Cross-attention (attn2): Q from image, K/V from text
            block.cross_attn.to_q = get_tensor(prefix + ".attn2.to_q.weight");
            block.cross_attn.to_q_bias = get_tensor(prefix + ".attn2.to_q.bias");
            block.cross_attn.to_k = get_tensor(prefix + ".attn2.to_k.weight");
            block.cross_attn.to_k_bias = get_tensor(prefix + ".attn2.to_k.bias");
            block.cross_attn.to_v = get_tensor(prefix + ".attn2.to_v.weight");
            block.cross_attn.to_v_bias = get_tensor(prefix + ".attn2.to_v.bias");
            block.cross_attn.to_out = get_tensor(prefix + ".attn2.to_out.0.weight");
            block.cross_attn.to_out_bias = get_tensor(prefix + ".attn2.to_out.0.bias");
            block.cross_attn.q_norm = nullptr;
            block.cross_attn.k_norm = nullptr;

            // GEGLU FFN: ff.net.0.proj (fused gate+value), ff.net.2 (down)
            block.mlp.fc1 = get_tensor(prefix + ".ff.net.0.proj.weight");
            block.mlp.fc1_bias = get_tensor(prefix + ".ff.net.0.proj.bias");
            block.mlp.fc2 = get_tensor(prefix + ".ff.net.2.weight");
            block.mlp.fc2_bias = get_tensor(prefix + ".ff.net.2.bias");

            // Per-block scale_shift_table: [6, hidden_size] (additive modulation)
            block.static_modulation = get_tensor(prefix + ".scale_shift_table");

            // Layer norms
            block.norm1 = get_tensor(prefix + ".norm1.weight");
            block.norm2 = get_tensor(prefix + ".norm2.weight");
            block.norm3 = nullptr;
            block.norm3_bias = nullptr;

            // No per-block adaln MLP (shared via adaln_single)
            block.adaln.silu_linear = nullptr;
            block.adaln.silu_linear_bias = nullptr;
        }

        // Output projection (no learned norm — parameterless LayerNorm with AdaLN from scale_shift_table)
        ctx->output.norm = get_tensor("norm_out.norm.weight");  // may be null (parameterless)
        ctx->output.proj = get_tensor("proj_out.weight");
        ctx->output.proj_bias = get_tensor("proj_out.bias");
        ctx->output.adaln.silu_linear = nullptr;
        ctx->output.adaln.silu_linear_bias = nullptr;
        ctx->output_scale_shift_table = get_tensor("scale_shift_table");

        fprintf(stderr, "%s: loaded PixArt-Sigma tensors: %d blocks, adaln_single=%s, pos_embed=%s\n",
                __func__, params.num_mmdit_blocks,
                ctx->adaln_single.mlp1 ? "yes" : "no",
                ctx->pos_embed ? "yes" : "no");
    }

    // OpenSora STDiT tensor loading
    // Spatial-temporal factored attention with dual modulation (spatial + temporal)
    if (params.type == LLAMA_DIT_OPENSORA) {
        fprintf(stderr, "%s: loading OpenSora STDiT tensors\n", __func__);

        auto try_tensor = [&](const std::string & name) -> struct ggml_tensor * {
            auto * t = get_tensor(name);
            if (!t) { t = get_tensor("diffusion.dit." + name); }
            return t;
        };

        // Timestep embedding MLP: t_embedder.mlp.{0,2}.weight/bias
        ctx->time_embed.mlp1 = get_tensor("t_embedder.mlp.0.weight");
        ctx->time_embed.mlp1_bias = get_tensor("t_embedder.mlp.0.bias");
        ctx->time_embed.mlp2 = get_tensor("t_embedder.mlp.2.weight");
        ctx->time_embed.mlp2_bias = get_tensor("t_embedder.mlp.2.bias");

        // Spatial modulation MLP: SiLU(t_emb) → Linear → 6*hidden
        ctx->t_block.weight = get_tensor("t_block.1.weight");
        ctx->t_block.bias = get_tensor("t_block.1.bias");

        // Temporal modulation MLP: SiLU(t_emb) → Linear → 3*hidden
        ctx->t_block_temp.weight = get_tensor("t_block_temp.1.weight");
        ctx->t_block_temp.bias = get_tensor("t_block_temp.1.bias");

        // Caption projection: T5 4096 → hidden_size (2-layer MLP with GELU)
        ctx->caption_proj.proj = get_tensor("y_embedder.y_proj.fc1.weight");
        ctx->caption_proj.proj_bias = get_tensor("y_embedder.y_proj.fc1.bias");
        ctx->caption_proj.proj2 = get_tensor("y_embedder.y_proj.fc2.weight");
        ctx->caption_proj.proj2_bias = get_tensor("y_embedder.y_proj.fc2.bias");

        // Patch embedding (Conv3d [1,2,2] weights — may be >2D, handled by patch_proj_w reshape)
        ctx->patch_embed.proj = get_tensor("x_embedder.proj.weight");
        ctx->patch_embed.proj_bias = get_tensor("x_embedder.proj.bias");

        // Learned position embedding (optional — may not exist for all STDiT variants)
        ctx->pos_embed = try_tensor("pos_embed");

        // Transformer blocks
        for (int i = 0; i < params.num_mmdit_blocks && i < (int)ctx->cross_attn_blocks.size(); i++) {
            std::string prefix = "blocks." + std::to_string(i);
            auto & block = ctx->cross_attn_blocks[i];

            // Per-block scale_shift_table [6, hidden] (spatial modulation additive bias)
            block.static_modulation = get_tensor(prefix + ".scale_shift_table");

            // Spatial self-attention (fused QKV: to_k=nullptr signals fused mode)
            block.self_attn.to_q = get_tensor(prefix + ".attn.qkv.weight");
            block.self_attn.to_q_bias = get_tensor(prefix + ".attn.qkv.bias");
            block.self_attn.to_k = nullptr;
            block.self_attn.to_k_bias = nullptr;
            block.self_attn.to_v = nullptr;
            block.self_attn.to_v_bias = nullptr;
            block.self_attn.to_out = get_tensor(prefix + ".attn.proj.weight");
            block.self_attn.to_out_bias = get_tensor(prefix + ".attn.proj.bias");
            block.self_attn.q_norm = try_tensor(prefix + ".attn.q_norm.weight");
            block.self_attn.k_norm = try_tensor(prefix + ".attn.k_norm.weight");

            // Temporal self-attention (fused QKV)
            block.attn_temp.to_q = get_tensor(prefix + ".attn_temp.qkv.weight");
            block.attn_temp.to_q_bias = get_tensor(prefix + ".attn_temp.qkv.bias");
            block.attn_temp.to_k = nullptr;
            block.attn_temp.to_k_bias = nullptr;
            block.attn_temp.to_v = nullptr;
            block.attn_temp.to_v_bias = nullptr;
            block.attn_temp.to_out = get_tensor(prefix + ".attn_temp.proj.weight");
            block.attn_temp.to_out_bias = get_tensor(prefix + ".attn_temp.proj.bias");
            block.attn_temp.q_norm = try_tensor(prefix + ".attn_temp.q_norm.weight");
            block.attn_temp.k_norm = try_tensor(prefix + ".attn_temp.k_norm.weight");

            // Cross-attention: separate q_linear [hidden, hidden] + fused kv_linear [2*hidden, context_dim]
            // Store kv_linear in to_k, to_v=nullptr signals fused KV mode
            block.cross_attn.to_q = get_tensor(prefix + ".cross_attn.q_linear.weight");
            block.cross_attn.to_q_bias = get_tensor(prefix + ".cross_attn.q_linear.bias");
            block.cross_attn.to_k = get_tensor(prefix + ".cross_attn.kv_linear.weight");
            block.cross_attn.to_k_bias = get_tensor(prefix + ".cross_attn.kv_linear.bias");
            block.cross_attn.to_v = nullptr;
            block.cross_attn.to_v_bias = nullptr;
            block.cross_attn.to_out = get_tensor(prefix + ".cross_attn.proj.weight");
            block.cross_attn.to_out_bias = get_tensor(prefix + ".cross_attn.proj.bias");
            block.cross_attn.q_norm = nullptr;
            block.cross_attn.k_norm = nullptr;

            // GELU MLP
            block.mlp.fc1 = get_tensor(prefix + ".mlp.fc1.weight");
            block.mlp.fc1_bias = get_tensor(prefix + ".mlp.fc1.bias");
            block.mlp.fc2 = get_tensor(prefix + ".mlp.fc2.weight");
            block.mlp.fc2_bias = get_tensor(prefix + ".mlp.fc2.bias");

            // LayerNorms (parameterless in STDiT3, but load weights if present)
            block.norm1 = try_tensor(prefix + ".norm1.weight");
            block.norm2 = try_tensor(prefix + ".norm2.weight");
            block.norm3 = nullptr;
            block.norm3_bias = nullptr;
            block.norm_temp = try_tensor(prefix + ".norm_temp.weight");

            // No per-block adaln MLP
            block.adaln.silu_linear = nullptr;
            block.adaln.silu_linear_bias = nullptr;
        }

        // Final output layer
        ctx->output.norm = try_tensor("final_layer.norm.weight");
        ctx->output.proj = get_tensor("final_layer.linear.weight");
        ctx->output.proj_bias = get_tensor("final_layer.linear.bias");
        ctx->output.adaln.silu_linear = nullptr;
        ctx->output.adaln.silu_linear_bias = nullptr;
        ctx->output_scale_shift_table = try_tensor("final_layer.scale_shift_table");

        fprintf(stderr, "%s: loaded OpenSora STDiT tensors: %d blocks, t_block=%s, t_block_temp=%s, pos_embed=%s\n",
                __func__, params.num_mmdit_blocks,
                ctx->t_block.weight ? "yes" : "no",
                ctx->t_block_temp.weight ? "yes" : "no",
                ctx->pos_embed ? "yes" : "no");
    }

    // Latte tensor loading (PixArt-style spatial + temporal blocks for video)
    if (params.type == LLAMA_DIT_LATTE) {
        fprintf(stderr, "%s: loading Latte tensors\n", __func__);

        auto try_tensor = [&](const std::string & name) -> struct ggml_tensor * {
            auto * t = get_tensor(name);
            if (!t) { t = get_tensor("diffusion.dit." + name); }
            return t;
        };

        // Global AdaLN-Single: shared timestep projection (used for final output)
        ctx->adaln_single.mlp1 = get_tensor("adaln_single.emb.timestep_embedder.linear_1.weight");
        ctx->adaln_single.mlp1_bias = get_tensor("adaln_single.emb.timestep_embedder.linear_1.bias");
        ctx->adaln_single.mlp2 = get_tensor("adaln_single.emb.timestep_embedder.linear_2.weight");
        ctx->adaln_single.mlp2_bias = get_tensor("adaln_single.emb.timestep_embedder.linear_2.bias");
        ctx->adaln_single.linear = get_tensor("adaln_single.linear.weight");
        ctx->adaln_single.linear_bias = get_tensor("adaln_single.linear.bias");

        // Caption projection: T5 4096 → hidden_size (2-layer MLP with GELU)
        ctx->caption_proj.proj = get_tensor("caption_projection.linear_1.weight");
        ctx->caption_proj.proj_bias = get_tensor("caption_projection.linear_1.bias");
        ctx->caption_proj.proj2 = get_tensor("caption_projection.linear_2.weight");
        ctx->caption_proj.proj2_bias = get_tensor("caption_projection.linear_2.bias");

        // Patch embedding + learned position embeddings
        ctx->patch_embed.proj = get_tensor("pos_embed.proj.weight");
        ctx->patch_embed.proj_bias = get_tensor("pos_embed.proj.bias");
        ctx->pos_embed = try_tensor("pos_embed");
        if (!ctx->pos_embed) {
            ctx->pos_embed = try_tensor("pos_embed.pos_embed");
        }

        // Temporal position embedding
        ctx->temp_pos_embed = try_tensor("temp_pos_embed");

        // Spatial transformer blocks
        for (int i = 0; i < params.num_mmdit_blocks && i < (int)ctx->cross_attn_blocks.size(); i++) {
            std::string prefix = "blocks." + std::to_string(i);
            auto & block = ctx->cross_attn_blocks[i];

            // Self-attention (attn1)
            block.self_attn.to_q = get_tensor(prefix + ".attn1.to_q.weight");
            block.self_attn.to_q_bias = get_tensor(prefix + ".attn1.to_q.bias");
            block.self_attn.to_k = get_tensor(prefix + ".attn1.to_k.weight");
            block.self_attn.to_k_bias = get_tensor(prefix + ".attn1.to_k.bias");
            block.self_attn.to_v = get_tensor(prefix + ".attn1.to_v.weight");
            block.self_attn.to_v_bias = get_tensor(prefix + ".attn1.to_v.bias");
            block.self_attn.to_out = get_tensor(prefix + ".attn1.to_out.weight");
            block.self_attn.to_out_bias = get_tensor(prefix + ".attn1.to_out.bias");
            block.self_attn.q_norm = nullptr;
            block.self_attn.k_norm = nullptr;

            // Cross-attention (attn2): Q from image, K/V from text
            block.cross_attn.to_q = get_tensor(prefix + ".attn2.to_q.weight");
            block.cross_attn.to_q_bias = get_tensor(prefix + ".attn2.to_q.bias");
            block.cross_attn.to_k = get_tensor(prefix + ".attn2.to_k.weight");
            block.cross_attn.to_k_bias = get_tensor(prefix + ".attn2.to_k.bias");
            block.cross_attn.to_v = get_tensor(prefix + ".attn2.to_v.weight");
            block.cross_attn.to_v_bias = get_tensor(prefix + ".attn2.to_v.bias");
            block.cross_attn.to_out = get_tensor(prefix + ".attn2.to_out.weight");
            block.cross_attn.to_out_bias = get_tensor(prefix + ".attn2.to_out.bias");
            block.cross_attn.q_norm = nullptr;
            block.cross_attn.k_norm = nullptr;

            // GEGLU FFN
            block.mlp.fc1 = get_tensor(prefix + ".ff.net.0.proj.weight");
            block.mlp.fc1_bias = get_tensor(prefix + ".ff.net.0.proj.bias");
            block.mlp.fc2 = get_tensor(prefix + ".ff.net.2.weight");
            block.mlp.fc2_bias = get_tensor(prefix + ".ff.net.2.bias");

            // Try scale_shift_table first (diffusers format), then per-block embedder (original format)
            block.static_modulation = try_tensor(prefix + ".scale_shift_table");

            // Per-block timestep embedder (original Latte format — if scale_shift_table absent)
            block.per_block_t_mlp1 = nullptr;
            block.per_block_t_mlp1_bias = nullptr;
            block.per_block_t_mlp2 = nullptr;
            block.per_block_t_mlp2_bias = nullptr;
            block.per_block_adaln = nullptr;
            block.per_block_adaln_bias = nullptr;
            if (!block.static_modulation) {
                block.per_block_t_mlp1 = try_tensor(prefix + ".norm1.emb.timestep_embedder.linear_1.weight");
                block.per_block_t_mlp1_bias = try_tensor(prefix + ".norm1.emb.timestep_embedder.linear_1.bias");
                block.per_block_t_mlp2 = try_tensor(prefix + ".norm1.emb.timestep_embedder.linear_2.weight");
                block.per_block_t_mlp2_bias = try_tensor(prefix + ".norm1.emb.timestep_embedder.linear_2.bias");
                block.per_block_adaln = try_tensor(prefix + ".norm1.linear.weight");
                block.per_block_adaln_bias = try_tensor(prefix + ".norm1.linear.bias");
            }

            // Layer norms (parameterless LayerNorm for ada_norm_single)
            block.norm1 = try_tensor(prefix + ".norm1.weight");
            block.norm2 = try_tensor(prefix + ".norm2.weight");
            block.norm3 = nullptr;
            block.norm3_bias = nullptr;

            // No per-block adaln MLP (modulation comes from shared adaln_single or per-block embedder)
            block.adaln.silu_linear = nullptr;
            block.adaln.silu_linear_bias = nullptr;
        }

        // Temporal transformer blocks
        for (int i = 0; i < params.num_mmdit_blocks && i < (int)ctx->temporal_blocks.size(); i++) {
            std::string prefix = "temporal_blocks." + std::to_string(i);
            auto & block = ctx->temporal_blocks[i];

            // Self-attention only (no cross-attention in temporal blocks)
            block.self_attn.to_q = get_tensor(prefix + ".attn1.to_q.weight");
            block.self_attn.to_q_bias = get_tensor(prefix + ".attn1.to_q.bias");
            block.self_attn.to_k = get_tensor(prefix + ".attn1.to_k.weight");
            block.self_attn.to_k_bias = get_tensor(prefix + ".attn1.to_k.bias");
            block.self_attn.to_v = get_tensor(prefix + ".attn1.to_v.weight");
            block.self_attn.to_v_bias = get_tensor(prefix + ".attn1.to_v.bias");
            block.self_attn.to_out = get_tensor(prefix + ".attn1.to_out.weight");
            block.self_attn.to_out_bias = get_tensor(prefix + ".attn1.to_out.bias");
            block.self_attn.q_norm = nullptr;
            block.self_attn.k_norm = nullptr;

            // No cross-attention
            memset(&block.cross_attn, 0, sizeof(block.cross_attn));

            // GEGLU FFN
            block.mlp.fc1 = get_tensor(prefix + ".ff.net.0.proj.weight");
            block.mlp.fc1_bias = get_tensor(prefix + ".ff.net.0.proj.bias");
            block.mlp.fc2 = get_tensor(prefix + ".ff.net.2.weight");
            block.mlp.fc2_bias = get_tensor(prefix + ".ff.net.2.bias");

            // Modulation: scale_shift_table or per-block embedder
            block.static_modulation = try_tensor(prefix + ".scale_shift_table");

            block.per_block_t_mlp1 = nullptr;
            block.per_block_t_mlp1_bias = nullptr;
            block.per_block_t_mlp2 = nullptr;
            block.per_block_t_mlp2_bias = nullptr;
            block.per_block_adaln = nullptr;
            block.per_block_adaln_bias = nullptr;
            if (!block.static_modulation) {
                block.per_block_t_mlp1 = try_tensor(prefix + ".norm1.emb.timestep_embedder.linear_1.weight");
                block.per_block_t_mlp1_bias = try_tensor(prefix + ".norm1.emb.timestep_embedder.linear_1.bias");
                block.per_block_t_mlp2 = try_tensor(prefix + ".norm1.emb.timestep_embedder.linear_2.weight");
                block.per_block_t_mlp2_bias = try_tensor(prefix + ".norm1.emb.timestep_embedder.linear_2.bias");
                block.per_block_adaln = try_tensor(prefix + ".norm1.linear.weight");
                block.per_block_adaln_bias = try_tensor(prefix + ".norm1.linear.bias");
            }

            // Layer norms
            block.norm1 = try_tensor(prefix + ".norm1.weight");
            block.norm2 = nullptr;
            block.norm3 = nullptr;
            block.norm3_bias = nullptr;

            block.adaln.silu_linear = nullptr;
            block.adaln.silu_linear_bias = nullptr;
        }

        // Output projection
        ctx->output.norm = try_tensor("norm_out.norm.weight");
        ctx->output.proj = get_tensor("proj_out.weight");
        ctx->output.proj_bias = get_tensor("proj_out.bias");
        ctx->output.adaln.silu_linear = nullptr;
        ctx->output.adaln.silu_linear_bias = nullptr;
        ctx->output_scale_shift_table = get_tensor("scale_shift_table");

        fprintf(stderr, "%s: loaded Latte tensors: %d spatial + %d temporal blocks, adaln_single=%s, pos_embed=%s, temp_pos_embed=%s\n",
                __func__, (int)ctx->cross_attn_blocks.size(), (int)ctx->temporal_blocks.size(),
                ctx->adaln_single.mlp1 ? "yes" : "no",
                ctx->pos_embed ? "yes" : "no",
                ctx->temp_pos_embed ? "yes" : "no");
    }

    // LTX Video tensor loading (PixArt-Sigma-like with proj_in/proj_out + 3D RoPE + QK norm)
    if (params.type == LLAMA_DIT_LTX_VIDEO) {
        fprintf(stderr, "%s: loading LTX-Video tensors\n", __func__);

        // AdaLN-Single: shared timestep projection (same as PixArt-Sigma)
        ctx->adaln_single.mlp1 = get_tensor("adaln_single.emb.timestep_embedder.linear_1.weight");
        ctx->adaln_single.mlp1_bias = get_tensor("adaln_single.emb.timestep_embedder.linear_1.bias");
        ctx->adaln_single.mlp2 = get_tensor("adaln_single.emb.timestep_embedder.linear_2.weight");
        ctx->adaln_single.mlp2_bias = get_tensor("adaln_single.emb.timestep_embedder.linear_2.bias");
        ctx->adaln_single.linear = get_tensor("adaln_single.linear.weight");
        ctx->adaln_single.linear_bias = get_tensor("adaln_single.linear.bias");

        // Caption projection: T5 4096 → hidden_size (2-layer MLP with GELU)
        ctx->caption_proj.proj = get_tensor("caption_projection.linear_1.weight");
        ctx->caption_proj.proj_bias = get_tensor("caption_projection.linear_1.bias");
        ctx->caption_proj.proj2 = get_tensor("caption_projection.linear_2.weight");
        ctx->caption_proj.proj2_bias = get_tensor("caption_projection.linear_2.bias");

        // Input projection (128 → 2048, replaces patch embedding)
        ctx->patch_embed.proj = get_tensor("proj_in.weight");
        ctx->patch_embed.proj_bias = get_tensor("proj_in.bias");

        // Transformer blocks (cross-attention DiT with scale_shift_table + QK norm)
        for (int i = 0; i < params.num_mmdit_blocks && i < (int)ctx->cross_attn_blocks.size(); i++) {
            std::string prefix = "transformer_blocks." + std::to_string(i);
            auto & block = ctx->cross_attn_blocks[i];

            // Self-attention (attn1) with QK norm
            block.self_attn.to_q = get_tensor(prefix + ".attn1.to_q.weight");
            block.self_attn.to_q_bias = get_tensor(prefix + ".attn1.to_q.bias");
            block.self_attn.to_k = get_tensor(prefix + ".attn1.to_k.weight");
            block.self_attn.to_k_bias = get_tensor(prefix + ".attn1.to_k.bias");
            block.self_attn.to_v = get_tensor(prefix + ".attn1.to_v.weight");
            block.self_attn.to_v_bias = get_tensor(prefix + ".attn1.to_v.bias");
            block.self_attn.to_out = get_tensor(prefix + ".attn1.to_out.0.weight");
            block.self_attn.to_out_bias = get_tensor(prefix + ".attn1.to_out.0.bias");
            block.self_attn.q_norm = get_tensor(prefix + ".attn1.norm_q.weight");
            block.self_attn.k_norm = get_tensor(prefix + ".attn1.norm_k.weight");

            // Cross-attention (attn2) with QK norm
            block.cross_attn.to_q = get_tensor(prefix + ".attn2.to_q.weight");
            block.cross_attn.to_q_bias = get_tensor(prefix + ".attn2.to_q.bias");
            block.cross_attn.to_k = get_tensor(prefix + ".attn2.to_k.weight");
            block.cross_attn.to_k_bias = get_tensor(prefix + ".attn2.to_k.bias");
            block.cross_attn.to_v = get_tensor(prefix + ".attn2.to_v.weight");
            block.cross_attn.to_v_bias = get_tensor(prefix + ".attn2.to_v.bias");
            block.cross_attn.to_out = get_tensor(prefix + ".attn2.to_out.0.weight");
            block.cross_attn.to_out_bias = get_tensor(prefix + ".attn2.to_out.0.bias");
            block.cross_attn.q_norm = get_tensor(prefix + ".attn2.norm_q.weight");
            block.cross_attn.k_norm = get_tensor(prefix + ".attn2.norm_k.weight");

            // GEGLU FFN: ff.net.0.proj (fused gate+value), ff.net.2 (down)
            block.mlp.fc1 = get_tensor(prefix + ".ff.net.0.proj.weight");
            block.mlp.fc1_bias = get_tensor(prefix + ".ff.net.0.proj.bias");
            block.mlp.fc2 = get_tensor(prefix + ".ff.net.2.weight");
            block.mlp.fc2_bias = get_tensor(prefix + ".ff.net.2.bias");

            // Per-block scale_shift_table: [6, hidden_size]
            block.static_modulation = get_tensor(prefix + ".scale_shift_table");

            // RMSNorm (elementwise_affine=False — weights may not exist)
            block.norm1 = get_tensor(prefix + ".norm1.weight");
            block.norm2 = get_tensor(prefix + ".norm2.weight");
            block.norm3 = nullptr;
            block.norm3_bias = nullptr;

            // No per-block adaln MLP (shared via adaln_single)
            block.adaln.silu_linear = nullptr;
            block.adaln.silu_linear_bias = nullptr;

            // No skip connections
            block.skip_norm = nullptr;
            block.skip_norm_bias = nullptr;
            block.skip_linear = nullptr;
            block.skip_linear_bias = nullptr;
        }

        // Output: RMSNorm + projection (2048 → 128)
        ctx->output.norm = get_tensor("norm_out.weight");
        ctx->output.proj = get_tensor("proj_out.weight");
        ctx->output.proj_bias = get_tensor("proj_out.bias");
        ctx->output.adaln.silu_linear = nullptr;
        ctx->output.adaln.silu_linear_bias = nullptr;

        fprintf(stderr, "%s: loaded LTX-Video tensors: %d blocks, adaln_single=%s, proj_in=%s\n",
                __func__, params.num_mmdit_blocks,
                ctx->adaln_single.mlp1 ? "yes" : "no",
                ctx->patch_embed.proj ? "yes" : "no");
    }

    // HunyuanVideo tensor loading (FLUX-like structure with separate txt_mod and token refiner)
    if (params.type == LLAMA_DIT_HUNYUAN_VIDEO) {
        fprintf(stderr, "%s: loading HunyuanVideo tensors\n", __func__);

        // Try with multiple prefix fallbacks for GGUF compatibility
        auto try_tensor = [&](const std::string & name) -> struct ggml_tensor * {
            auto * t = get_tensor(name);
            if (!t) { t = get_tensor("diffusion_model." + name); }
            if (!t) { t = get_tensor("model.diffusion_model." + name); }
            if (!t) { t = get_tensor("diffusion.dit." + name); }
            return t;
        };

        // Patch embedding (Conv3d PatchEmbed3D: img_in.proj.weight)
        ctx->patch_embed.proj = try_tensor("img_in.proj.weight");
        ctx->patch_embed.proj_bias = try_tensor("img_in.proj.bias");
        if (!ctx->patch_embed.proj) {
            // Fallback: linear-style naming (img_in.weight)
            ctx->patch_embed.proj = try_tensor("img_in.weight");
            ctx->patch_embed.proj_bias = try_tensor("img_in.bias");
        }

        // Text embedding projection (Linear: context_dim → hidden_size)
        // Note: txt_in is actually the token refiner in HunyuanVideo
        // The input_embedder within txt_in serves as the text projection
        ctx->text_embed.proj = try_tensor("txt_in.input_embedder.weight");
        ctx->text_embed.proj_bias = try_tensor("txt_in.input_embedder.bias");
        if (!ctx->text_embed.proj) {
            ctx->text_embed.proj = try_tensor("txt_in.weight");
            ctx->text_embed.proj_bias = try_tensor("txt_in.bias");
        }

        // Time embedding MLP (2-layer: Linear → SiLU → Linear)
        ctx->time_embed.mlp1 = try_tensor("time_in.mlp.0.weight");
        ctx->time_embed.mlp1_bias = try_tensor("time_in.mlp.0.bias");
        ctx->time_embed.mlp2 = try_tensor("time_in.mlp.2.weight");
        ctx->time_embed.mlp2_bias = try_tensor("time_in.mlp.2.bias");

        // Guidance embedding (optional, present for distilled guidance)
        if (params.guidance_embed) {
            ctx->guidance_embed.mlp1 = try_tensor("guidance_in.mlp.0.weight");
            ctx->guidance_embed.mlp1_bias = try_tensor("guidance_in.mlp.0.bias");
            ctx->guidance_embed.mlp2 = try_tensor("guidance_in.mlp.2.weight");
            ctx->guidance_embed.mlp2_bias = try_tensor("guidance_in.mlp.2.bias");
        }

        // Pooled text embedding (2-layer MLP: 768 → hidden → hidden)
        ctx->pooled_text_embed.mlp1 = try_tensor("vector_in.in_layer.weight");
        ctx->pooled_text_embed.mlp1_bias = try_tensor("vector_in.in_layer.bias");
        ctx->pooled_text_embed.mlp2 = try_tensor("vector_in.out_layer.weight");
        ctx->pooled_text_embed.mlp2_bias = try_tensor("vector_in.out_layer.bias");

        // Double blocks (MMDoubleStreamBlock: joint text-image attention)
        for (int i = 0; i < params.num_double_blocks && i < (int)ctx->double_blocks.size(); i++) {
            std::string prefix = "double_blocks." + std::to_string(i);
            auto & block = ctx->double_blocks[i];

            // Image attention: try fused QKV first, then separate Q/K/V
            block.img_attn.to_q = get_tensor(prefix + ".img_attn.qkv.weight");
            block.img_attn.to_q_bias = get_tensor(prefix + ".img_attn.qkv.bias");
            if (block.img_attn.to_q) {
                block.img_attn.to_k = nullptr;  // fused QKV stored in to_q
                block.img_attn.to_v = nullptr;
            } else {
                // Fallback: separate Q/K/V (diffusers format)
                block.img_attn.to_q = get_tensor(prefix + ".img_attn.to_q.weight");
                block.img_attn.to_q_bias = get_tensor(prefix + ".img_attn.to_q.bias");
                block.img_attn.to_k = get_tensor(prefix + ".img_attn.to_k.weight");
                block.img_attn.to_k_bias = get_tensor(prefix + ".img_attn.to_k.bias");
                block.img_attn.to_v = get_tensor(prefix + ".img_attn.to_v.weight");
                block.img_attn.to_v_bias = get_tensor(prefix + ".img_attn.to_v.bias");
            }
            block.img_attn.to_out = get_tensor(prefix + ".img_attn.proj.weight");
            block.img_attn.to_out_bias = get_tensor(prefix + ".img_attn.proj.bias");

            // Image QK norm (RMSNorm per head, shape [head_dim])
            block.img_attn.q_norm = get_tensor(prefix + ".img_attn.q_norm.scale");
            block.img_attn.k_norm = get_tensor(prefix + ".img_attn.k_norm.scale");
            if (!block.img_attn.q_norm) {
                // Fallback: FLUX-style naming
                block.img_attn.q_norm = get_tensor(prefix + ".img_attn.norm.query_norm.scale");
                block.img_attn.k_norm = get_tensor(prefix + ".img_attn.norm.key_norm.scale");
            }

            // Image MLP (GELU: fc1 → GELU → fc2)
            block.img_mlp.fc1 = get_tensor(prefix + ".img_mlp.0.weight");
            block.img_mlp.fc1_bias = get_tensor(prefix + ".img_mlp.0.bias");
            block.img_mlp.fc2 = get_tensor(prefix + ".img_mlp.2.weight");
            block.img_mlp.fc2_bias = get_tensor(prefix + ".img_mlp.2.bias");

            // Image modulation (SiLU → Linear → 6*hidden: shift/scale/gate × 2)
            block.adaln.silu_linear = get_tensor(prefix + ".img_mod.lin.weight");
            block.adaln.silu_linear_bias = get_tensor(prefix + ".img_mod.lin.bias");

            // Text attention: try fused QKV first, then separate Q/K/V
            block.txt_attn.to_q = get_tensor(prefix + ".txt_attn.qkv.weight");
            block.txt_attn.to_q_bias = get_tensor(prefix + ".txt_attn.qkv.bias");
            if (block.txt_attn.to_q) {
                block.txt_attn.to_k = nullptr;
                block.txt_attn.to_v = nullptr;
            } else {
                // Fallback: separate Q/K/V (diffusers format)
                block.txt_attn.to_q = get_tensor(prefix + ".txt_attn.to_q.weight");
                block.txt_attn.to_q_bias = get_tensor(prefix + ".txt_attn.to_q.bias");
                block.txt_attn.to_k = get_tensor(prefix + ".txt_attn.to_k.weight");
                block.txt_attn.to_k_bias = get_tensor(prefix + ".txt_attn.to_k.bias");
                block.txt_attn.to_v = get_tensor(prefix + ".txt_attn.to_v.weight");
                block.txt_attn.to_v_bias = get_tensor(prefix + ".txt_attn.to_v.bias");
            }
            block.txt_attn.to_out = get_tensor(prefix + ".txt_attn.proj.weight");
            block.txt_attn.to_out_bias = get_tensor(prefix + ".txt_attn.proj.bias");

            // Text QK norm
            block.txt_attn.q_norm = get_tensor(prefix + ".txt_attn.q_norm.scale");
            block.txt_attn.k_norm = get_tensor(prefix + ".txt_attn.k_norm.scale");
            if (!block.txt_attn.q_norm) {
                block.txt_attn.q_norm = get_tensor(prefix + ".txt_attn.norm.query_norm.scale");
                block.txt_attn.k_norm = get_tensor(prefix + ".txt_attn.norm.key_norm.scale");
            }

            // Text MLP
            block.txt_mlp.fc1 = get_tensor(prefix + ".txt_mlp.0.weight");
            block.txt_mlp.fc1_bias = get_tensor(prefix + ".txt_mlp.0.bias");
            block.txt_mlp.fc2 = get_tensor(prefix + ".txt_mlp.2.weight");
            block.txt_mlp.fc2_bias = get_tensor(prefix + ".txt_mlp.2.bias");

            // Text modulation (SEPARATE from image — key difference from FLUX)
            block.txt_adaln.silu_linear = get_tensor(prefix + ".txt_mod.lin.weight");
            block.txt_adaln.silu_linear_bias = get_tensor(prefix + ".txt_mod.lin.bias");

            // Block-level LayerNorms
            block.img_norm1 = get_tensor(prefix + ".img_norm1.weight");
            block.img_norm2 = get_tensor(prefix + ".img_norm2.weight");
            block.txt_norm1 = get_tensor(prefix + ".txt_norm1.weight");
            block.txt_norm2 = get_tensor(prefix + ".txt_norm2.weight");
        }

        // Single blocks (MMSingleStreamBlock: image-only self-attention)
        for (int i = 0; i < params.num_single_blocks && i < (int)ctx->single_blocks.size(); i++) {
            std::string prefix = "single_blocks." + std::to_string(i);
            auto & block = ctx->single_blocks[i];

            // Try fused linear1 (QKV + MLP gate) first, then separate projections
            block.attn.to_q = get_tensor(prefix + ".linear1.weight");
            block.attn.to_q_bias = get_tensor(prefix + ".linear1.bias");

            if (!block.attn.to_q) {
                // Fallback: separate Q/K/V + MLP (diffusers format)
                block.attn.to_q = get_tensor(prefix + ".attn.to_q.weight");
                block.attn.to_q_bias = get_tensor(prefix + ".attn.to_q.bias");
                block.attn.to_k = get_tensor(prefix + ".attn.to_k.weight");
                block.attn.to_k_bias = get_tensor(prefix + ".attn.to_k.bias");
                block.attn.to_v = get_tensor(prefix + ".attn.to_v.weight");
                block.attn.to_v_bias = get_tensor(prefix + ".attn.to_v.bias");

                // Separate MLP (diffusers: ff.net.0.proj = fc1, ff.net.2 = fc2)
                block.mlp.fc1 = get_tensor(prefix + ".mlp.0.weight");
                block.mlp.fc1_bias = get_tensor(prefix + ".mlp.0.bias");
                block.mlp.fc2 = get_tensor(prefix + ".mlp.2.weight");
                block.mlp.fc2_bias = get_tensor(prefix + ".mlp.2.bias");
            }

            // Output projection
            block.attn.to_out = get_tensor(prefix + ".attn.proj.weight");
            block.attn.to_out_bias = get_tensor(prefix + ".attn.proj.bias");
            if (!block.attn.to_out) {
                // Fallback: linear2 (native format)
                block.attn.to_out = get_tensor(prefix + ".linear2.weight");
                block.attn.to_out_bias = get_tensor(prefix + ".linear2.bias");
            }

            // QK norm (RMSNorm per head)
            block.attn.q_norm = get_tensor(prefix + ".q_norm.scale");
            block.attn.k_norm = get_tensor(prefix + ".k_norm.scale");
            if (!block.attn.q_norm) {
                block.attn.q_norm = get_tensor(prefix + ".norm.query_norm.scale");
                block.attn.k_norm = get_tensor(prefix + ".norm.key_norm.scale");
            }

            // Pre-attention norm (separate LayerNorm for HunyuanVideo)
            block.norm = get_tensor(prefix + ".pre_norm.weight");

            // Modulation
            block.adaln.silu_linear = get_tensor(prefix + ".modulation.lin.weight");
            block.adaln.silu_linear_bias = get_tensor(prefix + ".modulation.lin.bias");

            // Fallback: use modulation weight as norm if no separate pre_norm
            if (!block.norm) {
                block.norm = block.adaln.silu_linear;
            }
        }

        // Final layer
        ctx->output.norm = try_tensor("final_layer.norm_final.weight");
        if (!ctx->output.norm) {
            ctx->output.norm = try_tensor("final_layer.norm.weight");
        }
        ctx->output.proj = try_tensor("final_layer.linear.weight");
        ctx->output.proj_bias = try_tensor("final_layer.linear.bias");
        ctx->output.adaln.silu_linear = try_tensor("final_layer.adaLN_modulation.1.weight");
        ctx->output.adaln.silu_linear_bias = try_tensor("final_layer.adaLN_modulation.1.bias");

        // Token refiner (converts causal MLLM text features to bidirectional)
        // Try both nested (txt_in.individual_token_refiner) and flat naming
        std::string refiner_prefix = "txt_in.individual_token_refiner";
        if (!try_tensor(refiner_prefix + ".blocks.0.norm1.weight")) {
            // Fallback: top-level naming
            refiner_prefix = "individual_token_refiner";
        }

        // Refiner input projection (may be shared with text_embed.proj above)
        if (!ctx->token_refiner.input_proj) {
            ctx->token_refiner.input_proj = try_tensor(refiner_prefix + ".input_embedder.weight");
            ctx->token_refiner.input_proj_bias = try_tensor(refiner_prefix + ".input_embedder.bias");
        }

        // Refiner timestep embedding
        ctx->token_refiner.t_embed.mlp1 = try_tensor("txt_in.t_embedder.mlp.0.weight");
        ctx->token_refiner.t_embed.mlp1_bias = try_tensor("txt_in.t_embedder.mlp.0.bias");
        ctx->token_refiner.t_embed.mlp2 = try_tensor("txt_in.t_embedder.mlp.2.weight");
        ctx->token_refiner.t_embed.mlp2_bias = try_tensor("txt_in.t_embedder.mlp.2.bias");
        if (!ctx->token_refiner.t_embed.mlp1) {
            ctx->token_refiner.t_embed.mlp1 = try_tensor(refiner_prefix + ".t_embedder.mlp.0.weight");
            ctx->token_refiner.t_embed.mlp1_bias = try_tensor(refiner_prefix + ".t_embedder.mlp.0.bias");
            ctx->token_refiner.t_embed.mlp2 = try_tensor(refiner_prefix + ".t_embedder.mlp.2.weight");
            ctx->token_refiner.t_embed.mlp2_bias = try_tensor(refiner_prefix + ".t_embedder.mlp.2.bias");
        }

        // Refiner output norm and projection
        ctx->token_refiner.output_norm = try_tensor(refiner_prefix + ".output_norm.weight");
        ctx->token_refiner.output_proj = try_tensor(refiner_prefix + ".output_embedder.weight");
        ctx->token_refiner.output_proj_bias = try_tensor(refiner_prefix + ".output_embedder.bias");

        // Count refiner blocks and load them
        int num_refiner_blocks = 0;
        while (try_tensor(refiner_prefix + ".blocks." + std::to_string(num_refiner_blocks) + ".norm1.weight")) {
            num_refiner_blocks++;
        }
        if (num_refiner_blocks == 0) {
            num_refiner_blocks = 2;  // Default for HunyuanVideo
        }

        ctx->token_refiner.blocks.resize(num_refiner_blocks);
        for (int i = 0; i < num_refiner_blocks; i++) {
            std::string bp = refiner_prefix + ".blocks." + std::to_string(i);
            auto & block = ctx->token_refiner.blocks[i];

            // Pre-attention and pre-MLP LayerNorm
            block.norm1 = try_tensor(bp + ".norm1.weight");
            block.norm2 = try_tensor(bp + ".norm2.weight");

            // Self-attention (fused QKV)
            block.self_attn.to_q = try_tensor(bp + ".self_attn.qkv.weight");
            block.self_attn.to_q_bias = try_tensor(bp + ".self_attn.qkv.bias");
            block.self_attn.to_k = nullptr;  // fused QKV
            block.self_attn.to_v = nullptr;
            block.self_attn.to_out = try_tensor(bp + ".self_attn.proj.weight");
            block.self_attn.to_out_bias = try_tensor(bp + ".self_attn.proj.bias");
            if (!block.self_attn.to_q) {
                // Fallback: separate Q/K/V naming
                block.self_attn.to_q = try_tensor(bp + ".attn.to_q.weight");
                block.self_attn.to_q_bias = try_tensor(bp + ".attn.to_q.bias");
                block.self_attn.to_k = try_tensor(bp + ".attn.to_k.weight");
                block.self_attn.to_k_bias = try_tensor(bp + ".attn.to_k.bias");
                block.self_attn.to_v = try_tensor(bp + ".attn.to_v.weight");
                block.self_attn.to_v_bias = try_tensor(bp + ".attn.to_v.bias");
                block.self_attn.to_out = try_tensor(bp + ".attn.to_out.0.weight");
                block.self_attn.to_out_bias = try_tensor(bp + ".attn.to_out.0.bias");
            }

            // QK norm (optional in refiner, LayerNorm style)
            block.self_attn.q_norm = try_tensor(bp + ".self_attn.q_norm.weight");
            block.self_attn.k_norm = try_tensor(bp + ".self_attn.k_norm.weight");
            if (!block.self_attn.q_norm) {
                block.self_attn.q_norm = try_tensor(bp + ".self_attn.q_norm.scale");
                block.self_attn.k_norm = try_tensor(bp + ".self_attn.k_norm.scale");
            }

            // MLP (2-layer: fc1 → activation → fc2)
            block.mlp.fc1 = try_tensor(bp + ".mlp.0.weight");
            block.mlp.fc1_bias = try_tensor(bp + ".mlp.0.bias");
            block.mlp.fc2 = try_tensor(bp + ".mlp.2.weight");
            block.mlp.fc2_bias = try_tensor(bp + ".mlp.2.bias");
            if (!block.mlp.fc1) {
                // Fallback: ff.net style naming
                block.mlp.fc1 = try_tensor(bp + ".ff.net.0.proj.weight");
                block.mlp.fc1_bias = try_tensor(bp + ".ff.net.0.proj.bias");
                block.mlp.fc2 = try_tensor(bp + ".ff.net.2.weight");
                block.mlp.fc2_bias = try_tensor(bp + ".ff.net.2.bias");
            }

            // AdaLN modulation from refiner timestep
            block.adaln.silu_linear = try_tensor(bp + ".adaLN_modulation.1.weight");
            block.adaln.silu_linear_bias = try_tensor(bp + ".adaLN_modulation.1.bias");
        }

        fprintf(stderr, "%s: loaded HunyuanVideo tensors: %d double blocks, %d single blocks, %d refiner blocks\n",
                __func__, params.num_double_blocks, params.num_single_blocks, num_refiner_blocks);

        // Validate critical tensors
        if (!ctx->patch_embed.proj) {
            fprintf(stderr, "%s: WARNING: missing HunyuanVideo patch embedding (img_in) tensors\n", __func__);
        }
        if (!ctx->time_embed.mlp1) {
            fprintf(stderr, "%s: WARNING: missing HunyuanVideo time embedding (time_in) tensors\n", __func__);
        }
        if (ctx->double_blocks.size() > 0 && !ctx->double_blocks[0].img_attn.to_q) {
            fprintf(stderr, "%s: WARNING: missing HunyuanVideo double block tensors\n", __func__);
        }
    }

    // SD3 tensor loading (MMDiT architecture stored as double_blocks)
    // SD3 uses joint attention with separate img/txt Q/K/V projections
    if (params.type == LLAMA_DIT_SD3_MEDIUM || params.type == LLAMA_DIT_SD3_LARGE ||
        params.type == LLAMA_DIT_SD35_MEDIUM || params.type == LLAMA_DIT_SD35_LARGE ||
        params.type == LLAMA_DIT_SD35_LARGE_TURBO) {
        fprintf(stderr, "%s: loading SD3 tensors\n", __func__);

        auto try_tensor = [&](const std::string & name) -> struct ggml_tensor * {
            auto * t = get_tensor(name);
            if (!t) { t = get_tensor("diffusion.dit." + name); }
            return t;
        };

        // Patch embedding
        ctx->patch_embed.proj = try_tensor("patch_embed.proj.weight");
        ctx->patch_embed.proj_bias = try_tensor("patch_embed.proj.bias");
        if (!ctx->patch_embed.proj) {
            ctx->patch_embed.proj = try_tensor("pos_embed.proj.weight");
            ctx->patch_embed.proj_bias = try_tensor("pos_embed.proj.bias");
        }

        // Learned position embedding (SD3 uses fixed learned PE, not RoPE)
        ctx->pos_embed = try_tensor("pos_embed");
        if (!ctx->pos_embed) {
            ctx->pos_embed = try_tensor("pos_embed.pos_embed");
        }

        // Time embedding MLP
        ctx->time_embed.mlp1 = try_tensor("time_embed.linear1.weight");
        ctx->time_embed.mlp1_bias = try_tensor("time_embed.linear1.bias");
        ctx->time_embed.mlp2 = try_tensor("time_embed.linear2.weight");
        ctx->time_embed.mlp2_bias = try_tensor("time_embed.linear2.bias");
        if (!ctx->time_embed.mlp1) {
            ctx->time_embed.mlp1 = try_tensor("time_text_embed.timestep_embedder.linear_1.weight");
            ctx->time_embed.mlp1_bias = try_tensor("time_text_embed.timestep_embedder.linear_1.bias");
            ctx->time_embed.mlp2 = try_tensor("time_text_embed.timestep_embedder.linear_2.weight");
            ctx->time_embed.mlp2_bias = try_tensor("time_text_embed.timestep_embedder.linear_2.bias");
        }

        // Pooled text embedding MLP
        ctx->pooled_text_embed.mlp1 = try_tensor("pooled_text_embed.linear1.weight");
        ctx->pooled_text_embed.mlp1_bias = try_tensor("pooled_text_embed.linear1.bias");
        ctx->pooled_text_embed.mlp2 = try_tensor("pooled_text_embed.linear2.weight");
        ctx->pooled_text_embed.mlp2_bias = try_tensor("pooled_text_embed.linear2.bias");
        if (!ctx->pooled_text_embed.mlp1) {
            ctx->pooled_text_embed.mlp1 = try_tensor("time_text_embed.text_embedder.linear_1.weight");
            ctx->pooled_text_embed.mlp1_bias = try_tensor("time_text_embed.text_embedder.linear_1.bias");
            ctx->pooled_text_embed.mlp2 = try_tensor("time_text_embed.text_embedder.linear_2.weight");
            ctx->pooled_text_embed.mlp2_bias = try_tensor("time_text_embed.text_embedder.linear_2.bias");
        }

        // Context embedder (T5 → hidden projection)
        ctx->text_embed.proj = try_tensor("context_embed.weight");
        ctx->text_embed.proj_bias = try_tensor("context_embed.bias");
        if (!ctx->text_embed.proj) {
            ctx->text_embed.proj = try_tensor("context_embedder.weight");
            ctx->text_embed.proj_bias = try_tensor("context_embedder.bias");
        }

        // Output layer
        ctx->output.proj = try_tensor("proj_out.weight");
        ctx->output.proj_bias = try_tensor("proj_out.bias");
        if (!ctx->output.proj) {
            ctx->output.proj = try_tensor("final_layer.linear.weight");
            ctx->output.proj_bias = try_tensor("final_layer.linear.bias");
        }
        ctx->output.adaln.silu_linear = try_tensor("norm_out_modulation.weight");
        ctx->output.adaln.silu_linear_bias = try_tensor("norm_out_modulation.bias");
        if (!ctx->output.adaln.silu_linear) {
            ctx->output.adaln.silu_linear = try_tensor("final_layer.adaLN_modulation.1.weight");
            ctx->output.adaln.silu_linear_bias = try_tensor("final_layer.adaLN_modulation.1.bias");
        }

        // SD3 MMDiT blocks loaded into double_blocks for joint attention forward
        for (int i = 0; i < params.num_double_blocks && i < (int)ctx->double_blocks.size(); i++) {
            std::string prefix = "block." + std::to_string(i);
            // Also try diffusers-style naming
            std::string prefix_alt = "transformer_blocks." + std::to_string(i);
            // Also try ComfyUI-style naming
            std::string prefix_comfyui = "joint_blocks." + std::to_string(i);

            auto & block = ctx->double_blocks[i];

            // Helper to try multiple naming conventions
            auto try_block_tensor = [&](const std::string & suffix) -> struct ggml_tensor * {
                auto * t = try_tensor(prefix + suffix);
                if (!t) { t = try_tensor(prefix_alt + suffix); }
                if (!t) { t = try_tensor(prefix_comfyui + suffix); }
                return t;
            };

            // Image attention: try fused QKV first, then separate Q/K/V
            block.img_attn.to_q = try_block_tensor(".attn.qkv.weight");
            block.img_attn.to_q_bias = try_block_tensor(".attn.qkv.bias");
            if (block.img_attn.to_q) {
                // Fused QKV stored in to_q, to_k/to_v are nullptr
                block.img_attn.to_k = nullptr;
                block.img_attn.to_v = nullptr;
            } else {
                // Separate Q/K/V
                block.img_attn.to_q = try_block_tensor(".attn.q.weight");
                block.img_attn.to_q_bias = try_block_tensor(".attn.q.bias");
                block.img_attn.to_k = try_block_tensor(".attn.k.weight");
                block.img_attn.to_k_bias = try_block_tensor(".attn.k.bias");
                block.img_attn.to_v = try_block_tensor(".attn.v.weight");
                block.img_attn.to_v_bias = try_block_tensor(".attn.v.bias");
            }
            if (!block.img_attn.to_q) {
                // Diffusers naming: attn.to_q/to_k/to_v
                block.img_attn.to_q = try_block_tensor(".attn.to_q.weight");
                block.img_attn.to_q_bias = try_block_tensor(".attn.to_q.bias");
                block.img_attn.to_k = try_block_tensor(".attn.to_k.weight");
                block.img_attn.to_k_bias = try_block_tensor(".attn.to_k.bias");
                block.img_attn.to_v = try_block_tensor(".attn.to_v.weight");
                block.img_attn.to_v_bias = try_block_tensor(".attn.to_v.bias");
            }
            if (!block.img_attn.to_q) {
                // ComfyUI naming: x_block.attn.to_q or fused qkv
                block.img_attn.to_q = try_tensor(prefix_comfyui + ".x_block.attn.qkv.weight");
                block.img_attn.to_q_bias = try_tensor(prefix_comfyui + ".x_block.attn.qkv.bias");
                if (block.img_attn.to_q) {
                    block.img_attn.to_k = nullptr;
                    block.img_attn.to_v = nullptr;
                } else {
                    block.img_attn.to_q = try_tensor(prefix_comfyui + ".x_block.attn.to_q.weight");
                    block.img_attn.to_q_bias = try_tensor(prefix_comfyui + ".x_block.attn.to_q.bias");
                    block.img_attn.to_k = try_tensor(prefix_comfyui + ".x_block.attn.to_k.weight");
                    block.img_attn.to_k_bias = try_tensor(prefix_comfyui + ".x_block.attn.to_k.bias");
                    block.img_attn.to_v = try_tensor(prefix_comfyui + ".x_block.attn.to_v.weight");
                    block.img_attn.to_v_bias = try_tensor(prefix_comfyui + ".x_block.attn.to_v.bias");
                }
            }
            block.img_attn.to_out = try_block_tensor(".attn.proj.weight");
            block.img_attn.to_out_bias = try_block_tensor(".attn.proj.bias");
            if (!block.img_attn.to_out) {
                block.img_attn.to_out = try_block_tensor(".attn.to_out.0.weight");
                block.img_attn.to_out_bias = try_block_tensor(".attn.to_out.0.bias");
            }
            if (!block.img_attn.to_out) {
                block.img_attn.to_out = try_tensor(prefix_comfyui + ".x_block.attn.proj.weight");
                block.img_attn.to_out_bias = try_tensor(prefix_comfyui + ".x_block.attn.proj.bias");
            }

            // Image QK norm
            block.img_attn.q_norm = try_block_tensor(".attn.norm_q.weight");
            block.img_attn.k_norm = try_block_tensor(".attn.norm_k.weight");
            if (!block.img_attn.q_norm) {
                block.img_attn.q_norm = try_tensor(prefix_comfyui + ".x_block.attn.ln_q.weight");
                block.img_attn.k_norm = try_tensor(prefix_comfyui + ".x_block.attn.ln_k.weight");
            }

            // Text attention: try fused QKV first, then separate Q/K/V
            block.txt_attn.to_q = try_block_tensor(".attn.context_qkv.weight");
            block.txt_attn.to_q_bias = try_block_tensor(".attn.context_qkv.bias");
            if (block.txt_attn.to_q) {
                // Fused QKV stored in to_q
                block.txt_attn.to_k = nullptr;
                block.txt_attn.to_v = nullptr;
            } else {
                // Separate Q/K/V
                block.txt_attn.to_q = try_block_tensor(".attn.context_q.weight");
                block.txt_attn.to_q_bias = try_block_tensor(".attn.context_q.bias");
                block.txt_attn.to_k = try_block_tensor(".attn.context_k.weight");
                block.txt_attn.to_k_bias = try_block_tensor(".attn.context_k.bias");
                block.txt_attn.to_v = try_block_tensor(".attn.context_v.weight");
                block.txt_attn.to_v_bias = try_block_tensor(".attn.context_v.bias");
            }
            if (!block.txt_attn.to_q) {
                // Diffusers naming: attn.add_q_proj/add_k_proj/add_v_proj
                block.txt_attn.to_q = try_block_tensor(".attn.add_q_proj.weight");
                block.txt_attn.to_q_bias = try_block_tensor(".attn.add_q_proj.bias");
                block.txt_attn.to_k = try_block_tensor(".attn.add_k_proj.weight");
                block.txt_attn.to_k_bias = try_block_tensor(".attn.add_k_proj.bias");
                block.txt_attn.to_v = try_block_tensor(".attn.add_v_proj.weight");
                block.txt_attn.to_v_bias = try_block_tensor(".attn.add_v_proj.bias");
            }
            if (!block.txt_attn.to_q) {
                // ComfyUI naming: context_block.attn.qkv or separate
                block.txt_attn.to_q = try_tensor(prefix_comfyui + ".context_block.attn.qkv.weight");
                block.txt_attn.to_q_bias = try_tensor(prefix_comfyui + ".context_block.attn.qkv.bias");
                if (block.txt_attn.to_q) {
                    block.txt_attn.to_k = nullptr;
                    block.txt_attn.to_v = nullptr;
                } else {
                    block.txt_attn.to_q = try_tensor(prefix_comfyui + ".context_block.attn.to_q.weight");
                    block.txt_attn.to_q_bias = try_tensor(prefix_comfyui + ".context_block.attn.to_q.bias");
                    block.txt_attn.to_k = try_tensor(prefix_comfyui + ".context_block.attn.to_k.weight");
                    block.txt_attn.to_k_bias = try_tensor(prefix_comfyui + ".context_block.attn.to_k.bias");
                    block.txt_attn.to_v = try_tensor(prefix_comfyui + ".context_block.attn.to_v.weight");
                    block.txt_attn.to_v_bias = try_tensor(prefix_comfyui + ".context_block.attn.to_v.bias");
                }
            }
            block.txt_attn.to_out = try_block_tensor(".attn.context_proj.weight");
            block.txt_attn.to_out_bias = try_block_tensor(".attn.context_proj.bias");
            if (!block.txt_attn.to_out) {
                block.txt_attn.to_out = try_block_tensor(".attn.to_add_out.weight");
                block.txt_attn.to_out_bias = try_block_tensor(".attn.to_add_out.bias");
            }
            if (!block.txt_attn.to_out) {
                block.txt_attn.to_out = try_tensor(prefix_comfyui + ".context_block.attn.proj.weight");
                block.txt_attn.to_out_bias = try_tensor(prefix_comfyui + ".context_block.attn.proj.bias");
            }

            // Text QK norm
            block.txt_attn.q_norm = try_block_tensor(".attn.norm_added_q.weight");
            block.txt_attn.k_norm = try_block_tensor(".attn.norm_added_k.weight");
            if (!block.txt_attn.q_norm) {
                block.txt_attn.q_norm = try_tensor(prefix_comfyui + ".context_block.attn.ln_q.weight");
                block.txt_attn.k_norm = try_tensor(prefix_comfyui + ".context_block.attn.ln_k.weight");
            }

            // Image MLP (GELU; GEGLU auto-detected from tensor shapes in dit_build_mlp)
            block.img_mlp.fc1 = try_block_tensor(".ff.geglu.weight");
            block.img_mlp.fc1_bias = try_block_tensor(".ff.geglu.bias");
            block.img_mlp.fc2 = try_block_tensor(".ff.linear.weight");
            block.img_mlp.fc2_bias = try_block_tensor(".ff.linear.bias");
            if (!block.img_mlp.fc1) {
                // Diffusers naming
                block.img_mlp.fc1 = try_block_tensor(".ff.net.0.proj.weight");
                block.img_mlp.fc1_bias = try_block_tensor(".ff.net.0.proj.bias");
                block.img_mlp.fc2 = try_block_tensor(".ff.net.2.weight");
                block.img_mlp.fc2_bias = try_block_tensor(".ff.net.2.bias");
            }
            if (!block.img_mlp.fc1) {
                // ComfyUI naming
                block.img_mlp.fc1 = try_tensor(prefix_comfyui + ".x_block.mlp.fc1.weight");
                block.img_mlp.fc1_bias = try_tensor(prefix_comfyui + ".x_block.mlp.fc1.bias");
                block.img_mlp.fc2 = try_tensor(prefix_comfyui + ".x_block.mlp.fc2.weight");
                block.img_mlp.fc2_bias = try_tensor(prefix_comfyui + ".x_block.mlp.fc2.bias");
            }

            // Text MLP
            block.txt_mlp.fc1 = try_block_tensor(".ff_context.geglu.weight");
            block.txt_mlp.fc1_bias = try_block_tensor(".ff_context.geglu.bias");
            block.txt_mlp.fc2 = try_block_tensor(".ff_context.linear.weight");
            block.txt_mlp.fc2_bias = try_block_tensor(".ff_context.linear.bias");
            if (!block.txt_mlp.fc1) {
                block.txt_mlp.fc1 = try_block_tensor(".ff_context.net.0.proj.weight");
                block.txt_mlp.fc1_bias = try_block_tensor(".ff_context.net.0.proj.bias");
                block.txt_mlp.fc2 = try_block_tensor(".ff_context.net.2.weight");
                block.txt_mlp.fc2_bias = try_block_tensor(".ff_context.net.2.bias");
            }
            if (!block.txt_mlp.fc1) {
                block.txt_mlp.fc1 = try_tensor(prefix_comfyui + ".context_block.mlp.fc1.weight");
                block.txt_mlp.fc1_bias = try_tensor(prefix_comfyui + ".context_block.mlp.fc1.bias");
                block.txt_mlp.fc2 = try_tensor(prefix_comfyui + ".context_block.mlp.fc2.weight");
                block.txt_mlp.fc2_bias = try_tensor(prefix_comfyui + ".context_block.mlp.fc2.bias");
            }

            // Image modulation (AdaLN for image stream)
            block.adaln.silu_linear = try_block_tensor(".norm1_modulation.weight");
            block.adaln.silu_linear_bias = try_block_tensor(".norm1_modulation.bias");
            if (!block.adaln.silu_linear) {
                block.adaln.silu_linear = try_tensor(prefix_comfyui + ".x_block.adaLN_modulation.1.weight");
                block.adaln.silu_linear_bias = try_tensor(prefix_comfyui + ".x_block.adaLN_modulation.1.bias");
            }

            // Text modulation (AdaLN for text stream)
            block.txt_adaln.silu_linear = try_block_tensor(".norm1_context_modulation.weight");
            block.txt_adaln.silu_linear_bias = try_block_tensor(".norm1_context_modulation.bias");
            if (!block.txt_adaln.silu_linear) {
                block.txt_adaln.silu_linear = try_tensor(prefix_comfyui + ".context_block.adaLN_modulation.1.weight");
                block.txt_adaln.silu_linear_bias = try_tensor(prefix_comfyui + ".context_block.adaLN_modulation.1.bias");
            }
        }

        fprintf(stderr, "%s: loaded SD3 tensors: %d double blocks, context_embed=%s, pos_embed=%s\n",
                __func__, params.num_double_blocks,
                ctx->text_embed.proj ? "yes" : "no",
                ctx->pos_embed ? "yes" : "no");

        // Debug: check block 0 tensors
        if (params.num_double_blocks > 0) {
            auto & b0 = ctx->double_blocks[0];
            fprintf(stderr, "%s: block0 img: to_q=%p to_k=%p to_v=%p to_out=%p adaln=%p\n", __func__,
                (void*)b0.img_attn.to_q, (void*)b0.img_attn.to_k, (void*)b0.img_attn.to_v,
                (void*)b0.img_attn.to_out, (void*)b0.adaln.silu_linear);
            fprintf(stderr, "%s: block0 img: fc1=%p fc2=%p q_norm=%p k_norm=%p\n", __func__,
                (void*)b0.img_mlp.fc1, (void*)b0.img_mlp.fc2,
                (void*)b0.img_attn.q_norm, (void*)b0.img_attn.k_norm);
            fprintf(stderr, "%s: block0 txt: to_q=%p to_k=%p to_v=%p to_out=%p adaln=%p\n", __func__,
                (void*)b0.txt_attn.to_q, (void*)b0.txt_attn.to_k, (void*)b0.txt_attn.to_v,
                (void*)b0.txt_attn.to_out, (void*)b0.txt_adaln.silu_linear);
            fprintf(stderr, "%s: block0 txt: fc1=%p fc2=%p q_norm=%p k_norm=%p\n", __func__,
                (void*)b0.txt_mlp.fc1, (void*)b0.txt_mlp.fc2,
                (void*)b0.txt_attn.q_norm, (void*)b0.txt_attn.k_norm);
        }

        if (!ctx->time_embed.mlp1) {
            fprintf(stderr, "%s: WARNING: missing SD3 time embedding tensors\n", __func__);
        }
    }

    // Hunyuan-DiT tensor loading (encoder-decoder cross-attention DiT with skip connections)
    if (params.type == LLAMA_DIT_HUNYUAN_DIT) {
        fprintf(stderr, "%s: loading Hunyuan-DiT tensors\n", __func__);

        // Try with multiple prefix fallbacks for GGUF compatibility
        auto try_tensor = [&](const std::string & name) -> struct ggml_tensor * {
            auto * t = get_tensor(name);
            if (!t) { t = get_tensor("diffusion_model." + name); }
            if (!t) { t = get_tensor("model.diffusion_model." + name); }
            if (!t) { t = get_tensor("diffusion.dit." + name); }
            return t;
        };

        // Time embedding MLP (2-layer: Linear → SiLU → Linear)
        // Hunyuan-DiT: time_extra_emb.timestep_embedder.linear_1/2
        ctx->time_embed.mlp1 = try_tensor("time_extra_emb.timestep_embedder.linear_1.weight");
        ctx->time_embed.mlp1_bias = try_tensor("time_extra_emb.timestep_embedder.linear_1.bias");
        ctx->time_embed.mlp2 = try_tensor("time_extra_emb.timestep_embedder.linear_2.weight");
        ctx->time_embed.mlp2_bias = try_tensor("time_extra_emb.timestep_embedder.linear_2.bias");
        if (!ctx->time_embed.mlp1) {
            // Fallback: bare naming from Tencent original
            ctx->time_embed.mlp1 = try_tensor("t_embedder.mlp.0.weight");
            ctx->time_embed.mlp1_bias = try_tensor("t_embedder.mlp.0.bias");
            ctx->time_embed.mlp2 = try_tensor("t_embedder.mlp.2.weight");
            ctx->time_embed.mlp2_bias = try_tensor("t_embedder.mlp.2.bias");
        }

        // Extra embedder: pooled text → timestep conditioning
        // Hunyuan-DiT: time_extra_emb.extra_embedder.0/2 (SiLU-gated 2-layer MLP)
        ctx->extra_embedder.mlp1 = try_tensor("time_extra_emb.extra_embedder.0.weight");
        ctx->extra_embedder.mlp1_bias = try_tensor("time_extra_emb.extra_embedder.0.bias");
        ctx->extra_embedder.mlp2 = try_tensor("time_extra_emb.extra_embedder.2.weight");
        ctx->extra_embedder.mlp2_bias = try_tensor("time_extra_emb.extra_embedder.2.bias");
        if (!ctx->extra_embedder.mlp1) {
            ctx->extra_embedder.mlp1 = try_tensor("extra_embedder.0.weight");
            ctx->extra_embedder.mlp1_bias = try_tensor("extra_embedder.0.bias");
            ctx->extra_embedder.mlp2 = try_tensor("extra_embedder.2.weight");
            ctx->extra_embedder.mlp2_bias = try_tensor("extra_embedder.2.bias");
        }

        // T5 text projection MLP (mT5-XL 2048 → 8192 → 1024, SiLU activation)
        ctx->t5_mlp.mlp1 = try_tensor("mlp_t5.0.weight");
        ctx->t5_mlp.mlp1_bias = try_tensor("mlp_t5.0.bias");
        ctx->t5_mlp.mlp2 = try_tensor("mlp_t5.2.weight");
        ctx->t5_mlp.mlp2_bias = try_tensor("mlp_t5.2.bias");
        if (!ctx->t5_mlp.mlp1) {
            ctx->t5_mlp.mlp1 = try_tensor("time_extra_emb.text_embedder.mlp.0.weight");
            ctx->t5_mlp.mlp1_bias = try_tensor("time_extra_emb.text_embedder.mlp.0.bias");
            ctx->t5_mlp.mlp2 = try_tensor("time_extra_emb.text_embedder.mlp.2.weight");
            ctx->t5_mlp.mlp2_bias = try_tensor("time_extra_emb.text_embedder.mlp.2.bias");
        }

        // Text embedding padding: learnable [333, 1024] (CLIP 77 + T5 256 = 333 tokens)
        ctx->text_embedding_padding = try_tensor("text_embedding_padding");

        // Attention pooler for T5 features → 1024-dim vector (for extra_embedder)
        ctx->text_pooler.positional_embedding = try_tensor("pooler.positional_embedding");
        ctx->text_pooler.q_proj = try_tensor("pooler.q_proj.weight");
        ctx->text_pooler.q_proj_bias = try_tensor("pooler.q_proj.bias");
        ctx->text_pooler.k_proj = try_tensor("pooler.k_proj.weight");
        ctx->text_pooler.k_proj_bias = try_tensor("pooler.k_proj.bias");
        ctx->text_pooler.v_proj = try_tensor("pooler.v_proj.weight");
        ctx->text_pooler.v_proj_bias = try_tensor("pooler.v_proj.bias");
        ctx->text_pooler.c_proj = try_tensor("pooler.c_proj.weight");
        ctx->text_pooler.c_proj_bias = try_tensor("pooler.c_proj.bias");

        // Patch embedding
        ctx->patch_embed.proj = try_tensor("x_embedder.proj.weight");
        ctx->patch_embed.proj_bias = try_tensor("x_embedder.proj.bias");
        if (!ctx->patch_embed.proj) {
            ctx->patch_embed.proj = try_tensor("pos_embed.proj.weight");
            ctx->patch_embed.proj_bias = try_tensor("pos_embed.proj.bias");
        }

        // Transformer blocks (40 cross-attention DiT blocks, encoder-decoder with skip connections)
        int half_depth = params.num_mmdit_blocks / 2;
        for (int i = 0; i < params.num_mmdit_blocks && i < (int)ctx->cross_attn_blocks.size(); i++) {
            std::string prefix = "blocks." + std::to_string(i);
            auto & block = ctx->cross_attn_blocks[i];

            // Self-attention (attn1): fused Wqkv or separate Q/K/V
            block.self_attn.to_q = get_tensor(prefix + ".attn1.Wqkv.weight");
            block.self_attn.to_q_bias = get_tensor(prefix + ".attn1.Wqkv.bias");
            if (block.self_attn.to_q) {
                // Fused QKV — mark k/v as nullptr (split in block builder)
                block.self_attn.to_k = nullptr;
                block.self_attn.to_v = nullptr;
            } else {
                // Separate Q/K/V (diffusers convention)
                block.self_attn.to_q = get_tensor(prefix + ".attn1.to_q.weight");
                block.self_attn.to_q_bias = get_tensor(prefix + ".attn1.to_q.bias");
                block.self_attn.to_k = get_tensor(prefix + ".attn1.to_k.weight");
                block.self_attn.to_k_bias = get_tensor(prefix + ".attn1.to_k.bias");
                block.self_attn.to_v = get_tensor(prefix + ".attn1.to_v.weight");
                block.self_attn.to_v_bias = get_tensor(prefix + ".attn1.to_v.bias");
            }
            block.self_attn.to_out = get_tensor(prefix + ".attn1.out_proj.weight");
            block.self_attn.to_out_bias = get_tensor(prefix + ".attn1.out_proj.bias");
            if (!block.self_attn.to_out) {
                block.self_attn.to_out = get_tensor(prefix + ".attn1.to_out.0.weight");
                block.self_attn.to_out_bias = get_tensor(prefix + ".attn1.to_out.0.bias");
            }

            // Self-attention QK norm (per-head LayerNorm, affine)
            block.self_attn.q_norm = get_tensor(prefix + ".attn1.q_norm.weight");
            block.self_attn.k_norm = get_tensor(prefix + ".attn1.k_norm.weight");
            if (!block.self_attn.q_norm) {
                block.self_attn.q_norm = get_tensor(prefix + ".attn1.q_norm.scale");
                block.self_attn.k_norm = get_tensor(prefix + ".attn1.k_norm.scale");
            }

            // Cross-attention (attn2): Q from image, K/V from text (1024 dim)
            block.cross_attn.to_q = get_tensor(prefix + ".attn2.to_q.weight");
            block.cross_attn.to_q_bias = get_tensor(prefix + ".attn2.to_q.bias");
            block.cross_attn.to_k = get_tensor(prefix + ".attn2.to_k.weight");
            block.cross_attn.to_k_bias = get_tensor(prefix + ".attn2.to_k.bias");
            block.cross_attn.to_v = get_tensor(prefix + ".attn2.to_v.weight");
            block.cross_attn.to_v_bias = get_tensor(prefix + ".attn2.to_v.bias");
            block.cross_attn.to_out = get_tensor(prefix + ".attn2.out_proj.weight");
            block.cross_attn.to_out_bias = get_tensor(prefix + ".attn2.out_proj.bias");
            if (!block.cross_attn.to_out) {
                block.cross_attn.to_out = get_tensor(prefix + ".attn2.to_out.0.weight");
                block.cross_attn.to_out_bias = get_tensor(prefix + ".attn2.to_out.0.bias");
            }

            // Cross-attention QK norm
            block.cross_attn.q_norm = get_tensor(prefix + ".attn2.q_norm.weight");
            block.cross_attn.k_norm = get_tensor(prefix + ".attn2.k_norm.weight");
            if (!block.cross_attn.q_norm) {
                block.cross_attn.q_norm = get_tensor(prefix + ".attn2.q_norm.scale");
                block.cross_attn.k_norm = get_tensor(prefix + ".attn2.k_norm.scale");
            }

            // GELU MLP (fc1 → GELU → fc2, NOT GEGLU)
            // Tencent: mlp.fc1/fc2, diffusers: ff.net.0.proj/ff.net.2
            block.mlp.fc1 = get_tensor(prefix + ".mlp.fc1.weight");
            block.mlp.fc1_bias = get_tensor(prefix + ".mlp.fc1.bias");
            block.mlp.fc2 = get_tensor(prefix + ".mlp.fc2.weight");
            block.mlp.fc2_bias = get_tensor(prefix + ".mlp.fc2.bias");
            if (!block.mlp.fc1) {
                block.mlp.fc1 = get_tensor(prefix + ".ff.net.0.proj.weight");
                block.mlp.fc1_bias = get_tensor(prefix + ".ff.net.0.proj.bias");
                block.mlp.fc2 = get_tensor(prefix + ".ff.net.2.weight");
                block.mlp.fc2_bias = get_tensor(prefix + ".ff.net.2.bias");
            }

            // Per-block additive shift modulation (SiLU → Linear → hidden)
            // default_modulation: [hidden, c_emb_size]
            block.adaln.silu_linear = get_tensor(prefix + ".default_modulation.weight");
            block.adaln.silu_linear_bias = get_tensor(prefix + ".default_modulation.bias");
            if (!block.adaln.silu_linear) {
                block.adaln.silu_linear = get_tensor(prefix + ".default_modulation.1.weight");
                block.adaln.silu_linear_bias = get_tensor(prefix + ".default_modulation.1.bias");
            }

            // Layer norms: norm1 = pre-self-attn, norm2 = pre-cross-attn, norm3 = pre-FFN
            // NOTE: In Tencent source, norm2 = FFN and norm3 = cross-attn (reversed).
            // We map to diffusers convention: norm2 = cross-attn, norm3 = FFN.
            block.norm1 = get_tensor(prefix + ".norm1.weight");
            // Try diffusers naming first (norm2 = cross-attn)
            block.norm2 = get_tensor(prefix + ".norm2.weight");
            block.norm3 = get_tensor(prefix + ".norm3.weight");
            block.norm3_bias = nullptr;

            // Skip connection (decoder half only: blocks > half_depth)
            if (i > half_depth) {
                block.skip_norm = get_tensor(prefix + ".skip_norm.weight");
                block.skip_norm_bias = get_tensor(prefix + ".skip_norm.bias");
                block.skip_linear = get_tensor(prefix + ".skip_linear.weight");
                block.skip_linear_bias = get_tensor(prefix + ".skip_linear.bias");
            } else {
                block.skip_norm = nullptr;
                block.skip_norm_bias = nullptr;
                block.skip_linear = nullptr;
                block.skip_linear_bias = nullptr;
            }

            // No Wan-style static modulation or PixArt-style scale_shift_table
            block.static_modulation = nullptr;
        }

        // Final layer: parameterless LayerNorm + AdaLN shift+scale + Linear
        ctx->output.norm = try_tensor("final_layer.norm_final.weight");
        if (!ctx->output.norm) {
            ctx->output.norm = try_tensor("final_layer.norm.weight");
        }
        ctx->output.proj = try_tensor("final_layer.linear.weight");
        ctx->output.proj_bias = try_tensor("final_layer.linear.bias");
        ctx->output.adaln.silu_linear = try_tensor("final_layer.adaLN_modulation.1.weight");
        ctx->output.adaln.silu_linear_bias = try_tensor("final_layer.adaLN_modulation.1.bias");

        fprintf(stderr, "%s: loaded Hunyuan-DiT tensors: %d blocks (half_depth=%d)\n",
                __func__, params.num_mmdit_blocks, half_depth);

        // Validate critical tensors
        if (!ctx->time_embed.mlp1) {
            fprintf(stderr, "%s: WARNING: missing Hunyuan-DiT time embedding tensors\n", __func__);
        }
        if (!ctx->patch_embed.proj) {
            fprintf(stderr, "%s: WARNING: missing Hunyuan-DiT patch embedding tensors\n", __func__);
        }
        if (ctx->cross_attn_blocks.size() > 0 && !ctx->cross_attn_blocks[0].self_attn.to_q) {
            fprintf(stderr, "%s: WARNING: missing Hunyuan-DiT block 0 self_attn tensors\n", __func__);
        }
        if (!ctx->extra_embedder.mlp1) {
            fprintf(stderr, "%s: WARNING: missing Hunyuan-DiT extra_embedder tensors\n", __func__);
        }
    }

    // Lumina 2.0 tensor loading (single-stream joint self-attention with GQA + sandwich norm)
    if (params.type == LLAMA_DIT_LUMINA2) {
        fprintf(stderr, "%s: loading Lumina2 tensors\n", __func__);

        // Timestep embedding: time_caption_embed.timestep_embedder.linear_1/2
        ctx->time_embed.mlp1 = get_tensor("time_caption_embed.timestep_embedder.linear_1.weight");
        ctx->time_embed.mlp1_bias = get_tensor("time_caption_embed.timestep_embedder.linear_1.bias");
        ctx->time_embed.mlp2 = get_tensor("time_caption_embed.timestep_embedder.linear_2.weight");
        ctx->time_embed.mlp2_bias = get_tensor("time_caption_embed.timestep_embedder.linear_2.bias");

        // Caption embedder: RMSNorm + Linear
        ctx->lumina2_cap_embed.norm = get_tensor("time_caption_embed.caption_embedder.0.weight");
        ctx->lumina2_cap_embed.proj = get_tensor("time_caption_embed.caption_embedder.1.weight");
        ctx->lumina2_cap_embed.proj_bias = get_tensor("time_caption_embed.caption_embedder.1.bias");

        // Patch embedding (x_embedder)
        ctx->patch_embed.proj = get_tensor("x_embedder.weight");
        ctx->patch_embed.proj_bias = get_tensor("x_embedder.bias");

        // Helper lambda for loading a lumina2 block
        auto load_lumina2_block = [&](dit_lumina2_block & block, const std::string & prefix, bool modulated) {
            // Sandwich norm: 4 norms per block
            if (modulated) {
                // Modulated blocks: norm1 is inside LuminaRMSNormZero (prefix.norm1.norm)
                block.norm1 = get_tensor(prefix + ".norm1.norm.weight");
                // AdaLN modulation
                block.adaln_linear = get_tensor(prefix + ".norm1.linear.weight");
                block.adaln_linear_bias = get_tensor(prefix + ".norm1.linear.bias");
            } else {
                // Non-modulated (context_refiner): plain RMSNorm
                block.norm1 = get_tensor(prefix + ".norm1.weight");
                block.adaln_linear = nullptr;
                block.adaln_linear_bias = nullptr;
            }
            block.norm2 = get_tensor(prefix + ".norm2.weight");           // Post-attention
            block.ffn_norm1 = get_tensor(prefix + ".ffn_norm1.weight");   // Pre-FFN
            block.ffn_norm2 = get_tensor(prefix + ".ffn_norm2.weight");   // Post-FFN

            // GQA attention: separate Q/K/V (no bias in Lumina 2.0)
            block.to_q = get_tensor(prefix + ".attn.to_q.weight");
            block.to_k = get_tensor(prefix + ".attn.to_k.weight");
            block.to_v = get_tensor(prefix + ".attn.to_v.weight");
            block.fused_qkv = nullptr;  // Lumina2 uses separate Q/K/V
            block.to_out = get_tensor(prefix + ".attn.to_out.0.weight");
            block.norm_q = get_tensor(prefix + ".attn.norm_q.weight");
            block.norm_k = get_tensor(prefix + ".attn.norm_k.weight");

            // SwiGLU FFN: w1 (gate), w2 (down), w3 (up) — no bias
            block.ffn_w1 = get_tensor(prefix + ".feed_forward.linear_1.weight");
            block.ffn_w2 = get_tensor(prefix + ".feed_forward.linear_2.weight");
            block.ffn_w3 = get_tensor(prefix + ".feed_forward.linear_3.weight");
        };

        // Context refiner (2 blocks, no modulation)
        for (int i = 0; i < params.num_refine_layers && i < (int)ctx->lumina2_context_refiner.size(); i++) {
            load_lumina2_block(ctx->lumina2_context_refiner[i],
                "context_refiner." + std::to_string(i), false);
        }

        // Noise refiner (2 blocks, with modulation)
        for (int i = 0; i < params.num_refine_layers && i < (int)ctx->lumina2_noise_refiner.size(); i++) {
            load_lumina2_block(ctx->lumina2_noise_refiner[i],
                "noise_refiner." + std::to_string(i), true);
        }

        // Main layers (26 blocks, with modulation)
        for (int i = 0; i < params.num_mmdit_blocks && i < (int)ctx->lumina2_layers.size(); i++) {
            load_lumina2_block(ctx->lumina2_layers[i],
                "layers." + std::to_string(i), true);
        }

        // Final output: norm_out.linear_1 (adaln scale) + norm_out.linear_2 (projection)
        ctx->output.adaln.silu_linear = get_tensor("norm_out.linear_1.weight");
        ctx->output.adaln.silu_linear_bias = get_tensor("norm_out.linear_1.bias");
        ctx->output.proj = get_tensor("norm_out.linear_2.weight");
        ctx->output.proj_bias = get_tensor("norm_out.linear_2.bias");

        fprintf(stderr, "%s: loaded Lumina2 tensors: %d main blocks, %d refiner blocks\n",
                __func__, params.num_mmdit_blocks, params.num_refine_layers);

        // Validate critical tensors
        if (!ctx->time_embed.mlp1) {
            fprintf(stderr, "%s: WARNING: missing Lumina2 time embedding tensors\n", __func__);
        }
        if (!ctx->patch_embed.proj) {
            fprintf(stderr, "%s: WARNING: missing Lumina2 x_embedder tensors\n", __func__);
        }
        if (ctx->lumina2_layers.size() > 0 && !ctx->lumina2_layers[0].to_q) {
            fprintf(stderr, "%s: WARNING: missing Lumina2 layer 0 attention tensors\n", __func__);
        }
    }

    // Mochi tensor loading (asymmetric dual-stream DiT with per-head learned 3D RoPE)
    if (params.type == LLAMA_DIT_MOCHI) {
        fprintf(stderr, "%s: loading Mochi tensors\n", __func__);

        // Try with and without prefix (Genmo naming is clean, also support diffusion_model.*)
        auto try_tensor = [&](const std::string & name) -> struct ggml_tensor * {
            auto * t = get_tensor(name);
            if (!t) { t = get_tensor("diffusion_model." + name); }
            if (!t) { t = get_tensor("model.diffusion_model." + name); }
            return t;
        };

        // Timestep embedding MLP: t_embedder.mlp.{0,2}.weight/bias
        ctx->time_embed.mlp1 = try_tensor("t_embedder.mlp.0.weight");
        ctx->time_embed.mlp1_bias = try_tensor("t_embedder.mlp.0.bias");
        ctx->time_embed.mlp2 = try_tensor("t_embedder.mlp.2.weight");
        ctx->time_embed.mlp2_bias = try_tensor("t_embedder.mlp.2.bias");

        // Patch embedding (visual input projection)
        ctx->patch_embed.proj = try_tensor("x_embedder.weight");
        ctx->patch_embed.proj_bias = try_tensor("x_embedder.bias");

        // T5 → text_dim projection (4096 → 1536)
        ctx->mochi_t5_yproj = try_tensor("t5_y_embedder.weight");
        ctx->mochi_t5_yproj_bias = try_tensor("t5_y_embedder.bias");

        // Attention pooler for T5 features → conditioning vector
        ctx->mochi_attn_pool.to_q = try_tensor("t5_yproj.to_q.weight");
        ctx->mochi_attn_pool.to_q_bias = try_tensor("t5_yproj.to_q.bias");
        ctx->mochi_attn_pool.to_kv = try_tensor("t5_yproj.to_kv.weight");
        ctx->mochi_attn_pool.to_kv_bias = try_tensor("t5_yproj.to_kv.bias");
        ctx->mochi_attn_pool.to_out = try_tensor("t5_yproj.to_out.weight");
        ctx->mochi_attn_pool.to_out_bias = try_tensor("t5_yproj.to_out.bias");

        // Learned per-head 3D RoPE frequencies: [64, 24, 3] = [half_dim, num_heads, 3_axes]
        ctx->mochi_pos_frequencies = try_tensor("pos_frequencies");

        // Asymmetric blocks
        for (int i = 0; i < params.num_double_blocks && i < (int)ctx->mochi_blocks.size(); i++) {
            std::string prefix = "blocks." + std::to_string(i);
            auto & block = ctx->mochi_blocks[i];

            // MochiRMSNormZero modulation
            block.mod_x = try_tensor(prefix + ".mod_x.weight");
            block.mod_x_bias = try_tensor(prefix + ".mod_x.bias");
            block.mod_y = try_tensor(prefix + ".mod_y.weight");
            block.mod_y_bias = try_tensor(prefix + ".mod_y.bias");

            // RMSNorm weights
            block.norm_x = try_tensor(prefix + ".norm_x.weight");
            block.norm_y = try_tensor(prefix + ".norm_y.weight");

            // Asymmetric attention: try fused QKV first, then separate Q/K/V
            block.qkv_x = try_tensor(prefix + ".attn.qkv_x.weight");
            block.qkv_y = try_tensor(prefix + ".attn.qkv_y.weight");
            if (!block.qkv_x) {
                // Fallback: separate Q/K/V (converter format)
                block.q_x = try_tensor(prefix + ".attn.q_x.weight");
                block.k_x = try_tensor(prefix + ".attn.k_x.weight");
                block.v_x = try_tensor(prefix + ".attn.v_x.weight");
                block.q_y = try_tensor(prefix + ".attn.q_y.weight");
                block.k_y = try_tensor(prefix + ".attn.k_y.weight");
                block.v_y = try_tensor(prefix + ".attn.v_y.weight");
            }
            block.q_norm_x = try_tensor(prefix + ".attn.q_norm_x.weight");
            block.k_norm_x = try_tensor(prefix + ".attn.k_norm_x.weight");
            block.q_norm_y = try_tensor(prefix + ".attn.q_norm_y.weight");
            block.k_norm_y = try_tensor(prefix + ".attn.k_norm_y.weight");
            block.proj_x = try_tensor(prefix + ".attn.proj_x.weight");
            block.proj_x_bias = try_tensor(prefix + ".attn.proj_x.bias");

            // proj_y only for blocks 0-46 (nullptr for block 47 / last block)
            if (block.update_y) {
                block.proj_y = try_tensor(prefix + ".attn.proj_y.weight");
                block.proj_y_bias = try_tensor(prefix + ".attn.proj_y.bias");
            } else {
                block.proj_y = nullptr;
                block.proj_y_bias = nullptr;
            }

            // Separate SwiGLU MLPs
            block.mlp_x_w1 = try_tensor(prefix + ".mlp_x.w1.weight");
            block.mlp_x_w2 = try_tensor(prefix + ".mlp_x.w2.weight");

            // Text MLP only for blocks 0-46
            if (block.update_y) {
                block.mlp_y_w1 = try_tensor(prefix + ".mlp_y.w1.weight");
                block.mlp_y_w2 = try_tensor(prefix + ".mlp_y.w2.weight");
            } else {
                block.mlp_y_w1 = nullptr;
                block.mlp_y_w2 = nullptr;
            }
        }

        // Final layer: LayerNorm → AdaLN shift+scale → Linear
        ctx->output.norm = try_tensor("final_layer.norm.weight");
        ctx->output.proj = try_tensor("final_layer.linear.weight");
        ctx->output.proj_bias = try_tensor("final_layer.linear.bias");
        ctx->output.adaln.silu_linear = try_tensor("final_layer.mod.weight");
        ctx->output.adaln.silu_linear_bias = try_tensor("final_layer.mod.bias");

        fprintf(stderr, "%s: loaded Mochi tensors: %d asymmetric blocks, pos_freq=%s, attn_pool=%s\n",
                __func__, params.num_double_blocks,
                ctx->mochi_pos_frequencies ? "yes" : "no",
                ctx->mochi_attn_pool.to_q ? "yes" : "no");

        // Validate critical tensors
        if (!ctx->time_embed.mlp1) {
            fprintf(stderr, "%s: WARNING: missing Mochi t_embedder tensors\n", __func__);
        }
        if (!ctx->patch_embed.proj) {
            fprintf(stderr, "%s: WARNING: missing Mochi x_embedder tensors\n", __func__);
        }
        if (!ctx->mochi_pos_frequencies) {
            fprintf(stderr, "%s: WARNING: missing Mochi pos_frequencies tensor (learned RoPE)\n", __func__);
        }
        if (ctx->mochi_blocks.size() > 0 && !ctx->mochi_blocks[0].qkv_x) {
            fprintf(stderr, "%s: WARNING: missing Mochi block 0 attn.qkv_x tensor\n", __func__);
        }
    }

    // Sana tensor loading (linear attention DiT with GLUMBConv FFN)
    if (params.type == LLAMA_DIT_SANA) {
        fprintf(stderr, "%s: loading Sana tensors\n", __func__);

        auto try_tensor = [&](const std::string & name) -> struct ggml_tensor * {
            auto * t = get_tensor(name);
            if (!t) { t = get_tensor("diffusion_model." + name); }
            if (!t) { t = get_tensor("model.diffusion_model." + name); }
            return t;
        };

        // Patch embed (Conv2d 1x1: [hidden, 32, 1, 1])
        ctx->patch_embed.proj = try_tensor("diffusion.dit.img_in.weight");
        ctx->patch_embed.proj_bias = try_tensor("diffusion.dit.img_in.bias");

        // Caption projection MLP: linear_1 (2304 → hidden*4) + linear_2 (hidden*4 → hidden) + norm
        ctx->caption_proj.proj = try_tensor("diffusion.dit.txt_in.0.weight");
        ctx->caption_proj.proj_bias = try_tensor("diffusion.dit.txt_in.0.bias");
        ctx->caption_proj.proj2 = try_tensor("diffusion.dit.txt_in.2.weight");
        ctx->caption_proj.proj2_bias = try_tensor("diffusion.dit.txt_in.2.bias");

        // Caption norm (RMSNorm after caption projection)
        ctx->text_embed.norm = try_tensor("diffusion.dit.txt_in_norm.weight");

        // Timestep embedding MLP: sinusoidal → linear_1 → SiLU → linear_2
        ctx->time_embed.mlp1 = try_tensor("diffusion.dit.t_embedder.mlp.0.weight");
        ctx->time_embed.mlp1_bias = try_tensor("diffusion.dit.t_embedder.mlp.0.bias");
        ctx->time_embed.mlp2 = try_tensor("diffusion.dit.t_embedder.mlp.2.weight");
        ctx->time_embed.mlp2_bias = try_tensor("diffusion.dit.t_embedder.mlp.2.bias");

        // Timestep block: linear → 6*hidden (for adaLN-single final layer modulation)
        ctx->adaln_single.linear = try_tensor("diffusion.dit.t_block.weight");
        ctx->adaln_single.linear_bias = try_tensor("diffusion.dit.t_block.bias");

        // Final layer: output scale_shift_table [2, hidden] + proj
        ctx->output_scale_shift_table = try_tensor("diffusion.dit.final_layer.scale_shift_table");
        ctx->output.proj = try_tensor("diffusion.dit.final_layer.linear.weight");
        ctx->output.proj_bias = try_tensor("diffusion.dit.final_layer.linear.bias");

        // Load transformer blocks
        for (int i = 0; i < params.num_mmdit_blocks && i < (int)ctx->sana_blocks.size(); i++) {
            std::string prefix = "diffusion.dit.blocks." + std::to_string(i);
            auto & block = ctx->sana_blocks[i];

            // Self-attention (linear attention)
            block.attn1_q_w = try_tensor(prefix + ".attn1.to_q.weight");
            block.attn1_k_w = try_tensor(prefix + ".attn1.to_k.weight");
            block.attn1_v_w = try_tensor(prefix + ".attn1.to_v.weight");
            block.attn1_out_w = try_tensor(prefix + ".attn1.to_out.weight");
            block.attn1_out_b = try_tensor(prefix + ".attn1.to_out.bias");
            block.attn1_norm_q = try_tensor(prefix + ".attn1.norm_q.weight");
            block.attn1_norm_k = try_tensor(prefix + ".attn1.norm_k.weight");

            // Cross-attention (standard softmax)
            block.attn2_q_w = try_tensor(prefix + ".attn2.to_q.weight");
            block.attn2_q_b = try_tensor(prefix + ".attn2.to_q.bias");
            block.attn2_k_w = try_tensor(prefix + ".attn2.to_k.weight");
            block.attn2_k_b = try_tensor(prefix + ".attn2.to_k.bias");
            block.attn2_v_w = try_tensor(prefix + ".attn2.to_v.weight");
            block.attn2_v_b = try_tensor(prefix + ".attn2.to_v.bias");
            block.attn2_out_w = try_tensor(prefix + ".attn2.to_out.weight");
            block.attn2_out_b = try_tensor(prefix + ".attn2.to_out.bias");
            block.attn2_norm_q = try_tensor(prefix + ".attn2.norm_q.weight");
            block.attn2_norm_k = try_tensor(prefix + ".attn2.norm_k.weight");

            // GLUMBConv FFN (Conv2d-based MLP with depthwise convolution)
            block.ff.conv_up_w = try_tensor(prefix + ".ff.conv_up.weight");
            block.ff.conv_up_b = try_tensor(prefix + ".ff.conv_up.bias");
            block.ff.conv_dw_w = try_tensor(prefix + ".ff.conv_dw.weight");
            block.ff.conv_dw_b = try_tensor(prefix + ".ff.conv_dw.bias");
            block.ff.conv_down_w = try_tensor(prefix + ".ff.conv_down.weight");

            // Per-block adaLN-single modulation table [6, hidden]
            block.scale_shift_table = try_tensor(prefix + ".scale_shift_table");
        }

        // Auto-detect QK norm (Sana 1.5+)
        if (ctx->sana_blocks.size() > 0 && ctx->sana_blocks[0].attn1_norm_q != nullptr) {
            ctx->params.qk_norm = true;
            fprintf(stderr, "%s: detected Sana 1.5+ QK normalization\n", __func__);
        }

        // Auto-detect model variant from hidden_size
        if (ctx->patch_embed.proj && ctx->patch_embed.proj->ne[1] > 0) {
            int detected_hidden = (int)ctx->patch_embed.proj->ne[1];
            if (detected_hidden != params.hidden_size) {
                fprintf(stderr, "%s: adjusting hidden_size from %d to %d based on patch_embed\n",
                        __func__, params.hidden_size, detected_hidden);
                ctx->params.hidden_size = detected_hidden;
                // Recompute head_dim (num_heads stays as default, head_dim adjusts)
                if (ctx->params.num_heads > 0) {
                    ctx->params.head_dim = detected_hidden / ctx->params.num_heads;
                }
            }
        }

        fprintf(stderr, "%s: loaded Sana tensors: %d blocks, hidden=%d, heads=%d, qk_norm=%s\n",
                __func__, params.num_mmdit_blocks, ctx->params.hidden_size,
                ctx->params.num_heads, ctx->params.qk_norm ? "yes" : "no");

        // Validate critical tensors
        if (!ctx->time_embed.mlp1) {
            fprintf(stderr, "%s: WARNING: missing Sana timestep embedding tensors\n", __func__);
        }
        if (!ctx->patch_embed.proj) {
            fprintf(stderr, "%s: WARNING: missing Sana patch embedding tensors\n", __func__);
        }
        if (ctx->sana_blocks.size() > 0 && !ctx->sana_blocks[0].attn1_q_w) {
            fprintf(stderr, "%s: WARNING: missing Sana block 0 self-attention tensors\n", __func__);
        }
    }

    // Initialize backend - try GPU/iGPU first, with CPU fallback for unsupported ops
    ctx->backend_cpu = nullptr;
    ctx->backend_npu = nullptr;
    // Backend preference is checked first: it is the in-process channel, so a
    // caller that needs one CPU context (the LoRA trainer) gets it without
    // writing LLAMA_DIT_FORCE_CPU into a process that other threads read.
    // The environment variable remains the operator-facing override on the
    // AUTO path.
    const bool force_cpu_pref = (params.backend_pref == LLAMA_DIT_BACKEND_CPU);
    const bool force_cpu_env  = (getenv("LLAMA_DIT_FORCE_CPU") != nullptr);
    const bool force_cpu_dit  = force_cpu_pref || force_cpu_env;
    if (force_cpu_dit) {
        ctx->backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        fprintf(stderr, "%s: FORCED CPU backend for DiT (%s)\n", __func__,
                force_cpu_pref ? "params.backend_pref = CPU" : "LLAMA_DIT_FORCE_CPU set");
    } else {
        ctx->backend = ggml_backend_init_best();
    }
    if (ctx->backend && strcmp(ggml_backend_name(ctx->backend), "CPU") != 0) {
        // Primary is GPU, add CPU as fallback
        ctx->backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        fprintf(stderr, "%s: using backend: %s (with CPU fallback)\n", __func__,
                ggml_backend_name(ctx->backend));
    } else if (ctx->backend) {
        fprintf(stderr, "%s: using backend: %s\n", __func__,
                ggml_backend_name(ctx->backend));
    }

    // Check if NPU is available for MUL_MAT offload
    // NPU uses UMA/host memory, so NPU+CPU scheduler has zero data transfer overhead
    if (getenv("GGML_NPU_ENABLE") && !force_cpu_dit) {
        ctx->backend_npu = ggml_backend_init_by_name("NPU", nullptr);
        if (ctx->backend_npu) {
            // Ensure we have a CPU backend for ops NPU doesn't support
            if (!ctx->backend_cpu) {
                ctx->backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
            }
            fprintf(stderr, "%s: NPU backend detected for DiT MUL_MAT offload\n", __func__);
        }
    }
    if (!ctx->backend) {
        fprintf(stderr, "%s: failed to initialize backend\n", __func__);
        gguf_free(ctx_gguf);
        ggml_free(ctx_meta);
        llama_dit_free(ctx);
        return nullptr;
    }

    // Allocate buffer for tensors on primary backend
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(ctx->backend);
    ctx->buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx->ctx_weights, buft);
    if (!ctx->buffer) {
        fprintf(stderr, "%s: failed to allocate tensor buffer\n", __func__);
        gguf_free(ctx_gguf);
        ggml_free(ctx_meta);
        llama_dit_free(ctx);
        return nullptr;
    }
    // Mark as weights so backend scheduler assigns ops to the backend holding the weights
    ggml_backend_buffer_set_usage(ctx->buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    // Auto-detect flash attention support on primary backend
    {
        struct ggml_init_params test_params = { 4 * ggml_tensor_overhead(), nullptr, true };
        struct ggml_context * test_ctx = ggml_init(test_params);
        if (test_ctx) {
            int hd = ctx->params.head_dim > 0 ? ctx->params.head_dim : 128;
            struct ggml_tensor * tq = ggml_new_tensor_4d(test_ctx, GGML_TYPE_F32, hd, 1, 1, 1);
            struct ggml_tensor * tk = ggml_new_tensor_4d(test_ctx, GGML_TYPE_F32, hd, 1, 1, 1);
            struct ggml_tensor * tv = ggml_new_tensor_4d(test_ctx, GGML_TYPE_F32, hd, 1, 1, 1);
            struct ggml_tensor * fa = ggml_flash_attn_ext(test_ctx, tq, tk, tv, nullptr, 1.0f, 0.0f, 0.0f);
            bool backend_supports_fa = ggml_backend_supports_op(ctx->backend, fa);
            ggml_free(test_ctx);
            // LLAMA_NO_FLASH_ATTN also protects the Krea-2 Qwen3-VL text
            // encoder (which has its own context and honors the switch in
            // llama-context.cpp).  Krea-2's DiT attention is independently
            // stable on Blackwell and substantially faster for reference edits,
            // so do not let that text-encoder safeguard disable its CUDA FA path.
            // Other DiT architectures retain the normal debugging override.
            bool no_env = getenv("LLAMA_NO_FLASH_ATTN") != nullptr &&
                          ctx->params.type != LLAMA_DIT_KREA2;
            // Some architectures must never use ggml_flash_attn_ext (Qwen-Image
            // joint attention NaNs under the Blackwell CUDA kernel even with
            // GGML_PREC_F32; the manual softmax path is correct and ~as fast for
            // its small image sequence). Force it off for those only, so other
            // models keep flash attention. See llama_dit_arch_disables_flash_attn.
            // LLAMA_FORCE_FLASH_ATTN is a debug-only bypass of that arch
            // gate, meant for re-checking an arch's FA policy on new hardware
            // (e.g. Blackwell); LLAMA_NO_FLASH_ATTN still wins over it.
            bool force_env = getenv("LLAMA_FORCE_FLASH_ATTN") != nullptr;
            bool arch_disabled = llama_dit_arch_disables_flash_attn(ctx->params.type);
            ctx->use_flash_attn = llama_dit_resolve_flash_attn(ctx->params.type, backend_supports_fa, no_env, force_env);
            // The block-causal bias is expressible as the FA mask, and the
            // manual path materializes an O(seq^2) score tensor every step.
            // Opt out with LLAMA_QWEN21_NO_FA.
            if (ctx->params.type == LLAMA_DIT_QWEN_IMAGE_21 && backend_supports_fa && !no_env &&
                !getenv("LLAMA_QWEN21_NO_FA")) {
                ctx->use_flash_attn = true;
                fprintf(stderr, "%s: Qwen-Image-2.1 mask-aware flash attention enabled\n", __func__);
            }

            if (no_env) {
                fprintf(stderr, "%s: flash attention disabled by env var\n", __func__);
            } else if (force_env && arch_disabled && ctx->use_flash_attn) {
                fprintf(stderr, "%s: flash attention FORCED ON for %s by LLAMA_FORCE_FLASH_ATTN (debug) — arch policy says off\n",
                        __func__, llama_dit_type_name(ctx->params.type));
            } else if (arch_disabled && backend_supports_fa && !ctx->use_flash_attn) {
                fprintf(stderr, "%s: flash attention force-disabled for %s (arch FA policy)\n",
                        __func__, llama_dit_type_name(ctx->params.type));
            }
            if (ctx->use_flash_attn) {
                fprintf(stderr, "%s: flash attention enabled\n", __func__);
            }
        }
    }

    // Load tensor data from file
    std::ifstream fin(model_path, std::ios::binary);
    if (!fin) {
        fprintf(stderr, "%s: failed to open file for reading\n", __func__);
        gguf_free(ctx_gguf);
        ggml_free(ctx_meta);
        llama_dit_free(ctx);
        return nullptr;
    }

    std::vector<uint8_t> read_buf;
    int loaded_count = 0;
    uint64_t total_params = 0;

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
        total_params += ggml_nelements(tensor);
    }

    ctx->n_params = total_params;

    fprintf(stderr, "%s: loaded %d tensors, %llu parameters from GGUF file\n",
            __func__, loaded_count, (unsigned long long)total_params);
    fprintf(stderr, "%s: model type: %s, hidden_size=%d, num_heads=%d, double_blocks=%d, single_blocks=%d\n",
            __func__, llama_dit_type_name(params.type),
            params.hidden_size, params.num_heads,
            params.num_double_blocks, params.num_single_blocks);

    // Cleanup
    gguf_free(ctx_gguf);
    ggml_free(ctx_meta);

    return ctx;
}

void llama_dit_free(struct llama_dit_ctx * ctx) {
    if (!ctx) return;

    // Free graph cache (includes scheduler and gallocr)
    dit_invalidate_graph_cache(ctx);

    llama_dit_krea2_lora_free(ctx);

    if (ctx->buffer) {
        ggml_backend_buffer_free(ctx->buffer);
    }
    if (ctx->backend_npu) {
        ggml_backend_free(ctx->backend_npu);
    }
    if (ctx->backend) {
        ggml_backend_free(ctx->backend);
    }
    if (ctx->backend_cpu) {
        ggml_backend_free(ctx->backend_cpu);
    }
    if (ctx->ctx_weights) {
        ggml_free(ctx->ctx_weights);
    }

    delete ctx;
}

int llama_dit_krea2_missing_tensors(const struct llama_dit_ctx * ctx) {
    if (!ctx) return -1;
    return ctx->krea2_missing_tensors;
}

int llama_dit_get_num_tensors(const struct llama_dit_ctx * ctx) {
    if (!ctx) return 0;
    return (int)ctx->tensors.size();
}

void llama_dit_get_all_tensors(
    const struct llama_dit_ctx * ctx,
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

// See the contract in include/llama-dit.h.
//
// The references are patchified HERE, once, in the same channel-first ordering
// llama_dit_forward uses for the target latent (d = c*p*p + dh*p + dw), so
// the forward only has to memcpy them into a graph input. Geometry is graph
// TOPOLOGY (it changes the sequence length and the RoPE table size), so a
// geometry change invalidates the cached graph; re-installing the SAME geometry
// does not, which keeps a per-generation call free.
int llama_dit_krea2_set_references(
    struct llama_dit_ctx * ctx,
    const float * const * latents,
    const struct llama_krea2_ref_grid * grids,
    int n
) {
    if (!ctx) return -1;

    auto clear = [&]() {
        if (!ctx->krea2_ref_grids.empty() || ctx->krea2_ref_ntok != 0) {
            ctx->krea2_ref_grids.clear();
            ctx->krea2_ref_patches.clear();
            ctx->krea2_ref_ntok = 0;
            ctx->graph_cache.valid = false;   // present -> absent: topology change
        }
    };

    if (!latents || !grids || n <= 0) { clear(); return 0; }

    if (ctx->params.type != LLAMA_DIT_KREA2) {
        fprintf(stderr, "%s: in-context references are only supported for the krea2 arch "
            "(this context is '%s'); refusing rather than silently ignoring them\n",
            __func__, llama_dit_type_name(ctx->params.type));
        clear();
        return -1;
    }
    if (n > LLAMA_KREA2_MAX_REFS) {
        fprintf(stderr, "%s: %d reference images exceeds the %d-image cap\n",
                __func__, n, LLAMA_KREA2_MAX_REFS);
        clear();
        return -1;
    }

    const int p = ctx->params.patch_size;
    const int C = ctx->params.in_channels;
    const int64_t D = (int64_t)C * p * p;

    std::vector<llama_krea2_ref_grid> new_grids;
    std::vector<float> patches;
    int64_t ntok = 0;
    for (int i = 0; i < n; i++) {
        const int gh = grids[i].gh, gw = grids[i].gw;
        if (gh <= 0 || gw <= 0 || !latents[i]) {
            fprintf(stderr, "%s: reference %d has an empty grid (%dx%d) or no latent\n",
                    __func__, i, gh, gw);
            clear();
            return -1;
        }
        const int64_t W = (int64_t)gw * p, H = (int64_t)gh * p;
        const int64_t n_tok = (int64_t)gh * gw;
        const size_t base = patches.size();
        patches.resize(base + (size_t)(D * n_tok));
        const float * src = latents[i];
        for (int64_t ph = 0; ph < gh; ph++) {
            for (int64_t pw = 0; pw < gw; pw++) {
                const int64_t tok = ph * gw + pw;
                for (int64_t c = 0; c < C; c++) {
                    for (int dh = 0; dh < p; dh++) {
                        for (int dw = 0; dw < p; dw++) {
                            const int64_t d = c * p * p + dh * p + dw;
                            const int64_t x = pw * p + dw;
                            const int64_t y = ph * p + dh;
                            patches[base + (size_t)(d + tok * D)] = src[x + y * W + c * W * H];
                        }
                    }
                }
            }
        }
        new_grids.push_back(grids[i]);
        ntok += n_tok;
    }

    const bool topology_change =
        new_grids.size() != ctx->krea2_ref_grids.size() ||
        !std::equal(new_grids.begin(), new_grids.end(), ctx->krea2_ref_grids.begin(),
                    [](const llama_krea2_ref_grid & a, const llama_krea2_ref_grid & b) {
                        return a.gh == b.gh && a.gw == b.gw;
                    });

    ctx->krea2_ref_grids.swap(new_grids);
    ctx->krea2_ref_patches.swap(patches);
    ctx->krea2_ref_ntok = ntok;
    if (topology_change) {
        ctx->graph_cache.valid = false;
    }

    fprintf(stderr, "%s: %d krea2 reference image(s), %lld tokens total\n",
            __func__, n, (long long)ntok);
    return 0;
}

void llama_dit_set_klein_ref_grids(
        struct llama_dit_ctx * ctx,
        const struct llama_klein_ref_grid * grids, int n_grids) {
    if (!ctx) return;
    ctx->klein_ref_grids.clear();
    // A grid list must describe the WHOLE sequence, starting with the
    // generated latent; a single grid is the same as no override.
    if (!grids || n_grids <= 1) return;
    ctx->klein_ref_grids.assign(grids, grids + n_grids);
    // The graph is rebuilt when the latent shape changes, but the rope tables
    // are inputs uploaded per forward, so no cache invalidation is needed here.
}

// ───────────────────────────────────────────────────────────────────────────
// Trainable Krea-2 LoRA pairs. See the contract in include/llama-dit.h.
//
// Enumeration is by GGUF TENSOR NAME, matched against the same target set
// scripts/convert-lora.py --arch krea2 maps onto, so an adapter trained here
// and one converted from PEFT hit exactly the same weights. The map ctx->tensors
// is a std::map, so walking it gives the ascending-name order the params/save
// order is defined in.
// ───────────────────────────────────────────────────────────────────────────

// The "official" v1 training scope: the 28 single-stream blocks plus the patch
// projection and the output projection. 226 targets on the shipped checkpoint.
static bool dit_krea2_lora_target_official(const std::string & name) {
    static const std::regex re_block(
        R"(^blocks\.\d+\.(attn\.(wq|wk|wv|wo|gate)|mlp\.(gate|up|down))\.weight$)");
    return name == "first.weight"
        || name == "last.linear.weight"
        || std::regex_match(name, re_block);
}

// Experimental long-training scope: only image-block attention projections.
bool dit_krea2_lora_target_attention(const std::string & name) {
    static const std::regex re(R"(^blocks\.\d+\.attn\.(wq|wk|wv|wo|gate)\.weight$)");
    return std::regex_match(name, re);
}

// The text side, added by scope "full": the text-fusion refiner's two stages,
// its 12->1 projector, the timestep MLP (tmlp), the shared time modulation
// projection (tproj.1) and the caption MLP (txtmlp). Together with the
// official set this is 264 targets -- the pair count of the shipped Krea
// style adapters, which is what pins this enumeration against the converter.
static bool dit_krea2_lora_target_text(const std::string & name) {
    static const std::regex re_txtfusion(
        R"(^txtfusion\.(layerwise_blocks|refiner_blocks)\.\d+\.(attn\.(wq|wk|wv|wo|gate)|mlp\.(gate|up|down))\.weight$)");
    static const std::regex re_mlp(R"(^(tmlp|txtmlp)\.\d+\.weight$)");
    return name == "txtfusion.projector.weight"
        || name == "tproj.1.weight"
        || std::regex_match(name, re_txtfusion)
        || std::regex_match(name, re_mlp);
}

int llama_dit_krea2_lora_create(
    struct llama_dit_ctx * ctx,
    int rank,
    float alpha,
    const char * scope,
    uint32_t seed
) {
    if (!ctx) return -1;
    if (ctx->params.type != LLAMA_DIT_KREA2) {
        fprintf(stderr, "%s: not a krea2 context (type=%d)\n", __func__, (int)ctx->params.type);
        return -1;
    }
    if (rank <= 0) {
        fprintf(stderr, "%s: rank must be positive (got %d)\n", __func__, rank);
        return -1;
    }
    const std::string sc = scope ? scope : "official";
    bool want_text = false;
    if (sc == "official" || sc == "attention") {
        want_text = false;
    } else if (sc == "full" || sc == "all") {
        want_text = true;
    } else {
        fprintf(stderr, "%s: unknown scope '%s' (expected \"official\", \"full\" or \"attention\")\n",
                __func__, sc.c_str());
        return -1;
    }
    if (!ctx->lora_pairs.empty()) {
        fprintf(stderr, "%s: LoRA pairs are already installed; free them first\n", __func__);
        return -1;
    }

    // Collect the targets first: a refusal must leave nothing behind.
    std::vector<std::pair<std::string, struct ggml_tensor *>> targets;
    for (const auto & kv : ctx->tensors) {
        if (!kv.second) continue;
        if (!(sc == "attention" ? dit_krea2_lora_target_attention(kv.first)
                               : dit_krea2_lora_target_official(kv.first)) &&
            !(want_text && dit_krea2_lora_target_text(kv.first))) {
            continue;
        }
        // ggml_n_dims drops trailing 1s, so a legitimately thin matmul weight
        // (txtfusion.projector is [12, 1]) reports 1 dim. What matters is that
        // the weight is a plain [in, out] matrix: ne[2] and ne[3] are 1.
        if (kv.second->ne[2] != 1 || kv.second->ne[3] != 1) {
            fprintf(stderr, "%s: LoRA target '%s' is not a 2-D matmul weight "
                    "(ne=[%lld,%lld,%lld,%lld]) -- refusing\n", __func__, kv.first.c_str(),
                    (long long)kv.second->ne[0], (long long)kv.second->ne[1],
                    (long long)kv.second->ne[2], (long long)kv.second->ne[3]);
            return -1;
        }
        targets.emplace_back(kv.first, kv.second);
    }
    if (targets.empty()) {
        fprintf(stderr, "%s: scope '%s' matched no tensor in this checkpoint\n", __func__, sc.c_str());
        return -1;
    }

    struct ggml_init_params ip = {
        /* .mem_size   = */ ggml_tensor_overhead() * (2 * targets.size() + 16),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ctx->lora_ctx = ggml_init(ip);
    if (!ctx->lora_ctx) {
        fprintf(stderr, "%s: failed to create the LoRA metadata context\n", __func__);
        return -1;
    }

    std::vector<struct ggml_tensor *> as, bs;
    as.reserve(targets.size());
    bs.reserve(targets.size());
    for (const auto & t : targets) {
        const int64_t in  = t.second->ne[0];
        const int64_t out = t.second->ne[1];
        struct ggml_tensor * a = ggml_new_tensor_2d(ctx->lora_ctx, GGML_TYPE_F32, in,   rank);
        struct ggml_tensor * b = ggml_new_tensor_2d(ctx->lora_ctx, GGML_TYPE_F32, rank, out);
        if (!a || !b) {
            fprintf(stderr, "%s: out of metadata space for '%s'\n", __func__, t.first.c_str());
            ggml_free(ctx->lora_ctx);
            ctx->lora_ctx = nullptr;
            return -1;
        }
        ggml_set_name(a, (t.first + ".lora_a").c_str());
        ggml_set_name(b, (t.first + ".lora_b").c_str());
        as.push_back(a);
        bs.push_back(b);
    }

    ctx->lora_buf = ggml_backend_alloc_ctx_tensors(ctx->lora_ctx, ctx->backend);
    if (!ctx->lora_buf) {
        fprintf(stderr, "%s: failed to allocate the LoRA parameter buffer\n", __func__);
        ggml_free(ctx->lora_ctx);
        ctx->lora_ctx = nullptr;
        return -1;
    }

    // Init: A ~ U(-1/sqrt(fan_in), +1/sqrt(fan_in)), B = 0. B == 0 is what makes
    // step zero a no-op; A must NOT be zero or the adapter would be permanently
    // dead (dL/dB is proportional to A@x).
    //
    // FAN-IN SCALED, NOT RANK SCALED. This is `kaiming_uniform_(a=sqrt(5))` on a
    // [rank, fan_in] weight, which is what every reference LoRA implementation
    // (PEFT, sd-scripts, musubi-tuner's networks/lora_krea2.py) uses for the
    // down projection. The previous N(0, 1/rank) ignored fan_in entirely and was
    // sqrt(3 * fan_in / rank) too large: at rank 32 that is 24x on Krea-2's
    // 6144-wide attention projections and 39x on the 16384-wide MLP down.
    //
    // Why that mattered rather than being a cosmetic difference: dit_mm emits
    // base + scale * B * (A @ x) with B starting at zero, so ||A|| multiplies
    // both the adapter's output and dL/dB. Under AdamW, which normalises the
    // step per parameter, an inflated ||A|| becomes an inflated delta per
    // optimizer step -- a per-layer effective learning rate that no single
    // `learning_rate` value can correct, because the excess differs by fan_in
    // across layers.
    std::mt19937 rng(seed);
    std::vector<float> host;
    for (size_t i = 0; i < targets.size(); i++) {
        // as[i] is [fan_in, rank]; ne[0] is the contraction dim the row sees.
        const float bound = 1.0f / sqrtf((float)std::max<int64_t>(1, as[i]->ne[0]));
        std::uniform_real_distribution<float> uni(-bound, bound);
        host.resize((size_t)ggml_nelements(as[i]));
        for (float & v : host) v = uni(rng);
        ggml_backend_tensor_set(as[i], host.data(), 0, host.size() * sizeof(float));

        host.assign((size_t)ggml_nelements(bs[i]), 0.0f);
        ggml_backend_tensor_set(bs[i], host.data(), 0, host.size() * sizeof(float));

        dit_lora_pair lp;
        lp.a     = as[i];
        lp.b     = bs[i];
        lp.scale = alpha / (float)rank;
        ctx->lora_pairs[targets[i].second] = lp;
        ctx->lora_order.emplace_back(targets[i].first, targets[i].second);
    }
    ctx->lora_rank  = rank;
    ctx->lora_alpha = alpha;

    // The pairs are new graph nodes: the cached forward graph no longer matches.
    dit_invalidate_graph_cache(ctx);

    printf("%s: %d trainable LoRA pairs (scope=%s rank=%d alpha=%.2f seed=%u)\n",
           __func__, (int)targets.size(), sc.c_str(), rank, alpha, seed);
    return (int)targets.size();
}

int llama_dit_krea2_lora_params(
    struct llama_dit_ctx * ctx,
    struct ggml_tensor ** out,
    int cap
) {
    if (!ctx || !out) return -1;
    const int need = 2 * (int)ctx->lora_order.size();
    if (cap < need) {
        fprintf(stderr, "%s: capacity %d is too small for %d parameter tensors\n", __func__, cap, need);
        return -1;
    }
    int n = 0;
    for (const auto & t : ctx->lora_order) {
        const dit_lora_pair & lp = ctx->lora_pairs.at(t.second);
        out[n++] = lp.a;
        out[n++] = lp.b;
    }
    return n;
}

bool llama_dit_krea2_lora_save(
    struct llama_dit_ctx * ctx,
    const char * path,
    const char * lora_name,
    const char ** extra_kv
) {
    if (!ctx || !path || ctx->lora_order.empty()) {
        fprintf(stderr, "%s: nothing to save\n", __func__);
        return false;
    }

    // Host mirrors: the pairs live on the DiT's backend, whose tensor->data may
    // be a device pointer gguf_write_to_file cannot read.
    struct ggml_init_params ip = {
        /* .mem_size   = */ ggml_tensor_overhead() * (2 * ctx->lora_order.size() + 16),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    struct ggml_context * mctx = ggml_init(ip);
    if (!mctx) { fprintf(stderr, "%s: out of memory for the mirror context\n", __func__); return false; }

    std::vector<struct ggml_tensor *> mirrors;
    mirrors.reserve(2 * ctx->lora_order.size());
    for (const auto & t : ctx->lora_order) {
        const dit_lora_pair & lp = ctx->lora_pairs.at(t.second);
        for (struct ggml_tensor * src : { lp.a, lp.b }) {
            struct ggml_tensor * m = ggml_new_tensor_2d(mctx, GGML_TYPE_F32, src->ne[0], src->ne[1]);
            if (!m) { ggml_free(mctx); fprintf(stderr, "%s: out of mirror metadata\n", __func__); return false; }
            ggml_set_name(m, ggml_get_name(src));
            mirrors.push_back(m);
        }
    }
    ggml_backend_buffer_t mbuf = ggml_backend_alloc_ctx_tensors(mctx, ctx->backend_cpu ? ctx->backend_cpu : ctx->backend);
    if (!mbuf) {
        // Fall back to a plain heap context when there is no CPU backend handle.
        ggml_free(mctx);
        fprintf(stderr, "%s: failed to allocate the host mirror buffer\n", __func__);
        return false;
    }

    {
        size_t i = 0;
        for (const auto & t : ctx->lora_order) {
            const dit_lora_pair & lp = ctx->lora_pairs.at(t.second);
            for (struct ggml_tensor * src : { lp.a, lp.b }) {
                ggml_backend_tensor_get(src, mirrors[i]->data, 0, ggml_nbytes(src));
                i++;
            }
        }
    }

    struct gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "lora");
    gguf_set_val_str(g, "lora.base_arch", "krea2");
    gguf_set_val_i32(g, "lora.rank", ctx->lora_rank);
    gguf_set_val_f32(g, "lora.alpha", ctx->lora_alpha);
    gguf_set_val_str(g, "lora.name", (lora_name && lora_name[0]) ? lora_name : "krea2-lora");
    if (extra_kv) {
        for (int i = 0; extra_kv[i] && extra_kv[i + 1]; i += 2) {
            gguf_set_val_str(g, extra_kv[i], extra_kv[i + 1]);
        }
    }
    for (struct ggml_tensor * m : mirrors) {
        gguf_add_tensor(g, m);
    }

    const bool ok = gguf_write_to_file(g, path, /*only_meta =*/ false);
    gguf_free(g);
    ggml_backend_buffer_free(mbuf);
    ggml_free(mctx);

    if (!ok) {
        fprintf(stderr, "%s: failed to write '%s'\n", __func__, path);
        return false;
    }
    printf("%s: wrote %d pairs (rank=%d alpha=%.2f) to %s\n",
           __func__, (int)ctx->lora_order.size(), ctx->lora_rank, ctx->lora_alpha, path);
    return true;
}

void llama_dit_krea2_lora_free(struct llama_dit_ctx * ctx) {
    if (!ctx) return;
    const bool had = !ctx->lora_pairs.empty();
    ctx->lora_pairs.clear();
    ctx->lora_order.clear();
    if (ctx->lora_buf) {
        ggml_backend_buffer_free(ctx->lora_buf);
        ctx->lora_buf = nullptr;
    }
    if (ctx->lora_ctx) {
        ggml_free(ctx->lora_ctx);
        ctx->lora_ctx = nullptr;
    }
    ctx->lora_rank  = 0;
    ctx->lora_alpha = 0.0f;
    if (had) {
        // Removing the pairs removes graph nodes: rebuild on the next forward.
        dit_invalidate_graph_cache(ctx);
    }
}

// ── Krea-2 LoRA training hooks ───────────────────────────────────────────────
//
// See src/llama-dit-internal.h for the contract. The point of these is
// that the trainer runs THE PRODUCTION GRAPH: dit_krea2_build_train_graph calls
// llama_dit_build_graph, the same function llama_dit_forward calls,
// so there is no second copy of the krea2 forward to drift.

ggml_backend_t dit_backend(struct llama_dit_ctx * ctx) {
    return ctx ? ctx->backend : nullptr;
}

void dit_krea2_patchify_host(const float * src, int w, int h, int c, int p, float * dst) {
    if (!src || !dst || p <= 0) return;
    const int64_t pW = w / p;
    const int64_t pH = h / p;
    const int64_t D  = (int64_t)c * p * p;
    for (int64_t ph_idx = 0; ph_idx < pH; ph_idx++) {
        for (int64_t pw_idx = 0; pw_idx < pW; pw_idx++) {
            const int64_t n = ph_idx * pW + pw_idx;
            for (int64_t ci = 0; ci < c; ci++) {
                for (int dh = 0; dh < p; dh++) {
                    for (int dw = 0; dw < p; dw++) {
                        // krea2 is channel-FIRST, matching the patchify in
                        // llama_dit_forward and the unpatchify after it.
                        const int64_t d = ci * p * p + dh * p + dw;
                        const int64_t sw = pw_idx * p + dw;
                        const int64_t sh = ph_idx * p + dh;
                        dst[d + n * D] = src[sw + sh * (int64_t)w + ci * (int64_t)w * h];
                    }
                }
            }
        }
    }
}

bool dit_krea2_build_train_graph(
    struct llama_dit_ctx * ctx,
    struct ggml_context       * gctx,
    struct ggml_cgraph        * graph,
    int                         latent_w,
    int                         latent_h,
    int                         text_rows,
    int                         text_taps,
    struct dit_krea2_train_graph * out
) {
    if (!ctx || !gctx || !graph || !out) return false;
    if (ctx->params.type != LLAMA_DIT_KREA2) {
        fprintf(stderr, "%s: not a krea2 DiT context\n", __func__);
        return false;
    }
    const int p = ctx->params.patch_size;
    if (p <= 0 || latent_w <= 0 || latent_h <= 0 || (latent_w % p) || (latent_h % p)) {
        fprintf(stderr, "%s: latent %dx%d is not a multiple of patch_size %d\n",
                __func__, latent_w, latent_h, p);
        return false;
    }
    if (text_rows <= 0) {
        fprintf(stderr, "%s: text_rows must be > 0 (got %d)\n", __func__, text_rows);
        return false;
    }
    if (!ctx->text_embed.proj) {
        fprintf(stderr, "%s: krea2 txtmlp projection is missing\n", __func__);
        return false;
    }
    if (text_taps < 0) {
        fprintf(stderr, "%s: text_taps must be >= 0 (got %d)\n", __func__, text_taps);
        return false;
    }
    if (text_taps > 0) {
        // TAPS MODE. The refiner has to actually be in this checkpoint, and the
        // caller's tap count has to be the one it was built for -- a mismatch
        // would reshape the cached stack along the wrong axis and train on
        // silently scrambled conditioning rather than fail.
        if (ctx->krea2_refiner.layerwise.empty() || ctx->krea2_refiner.token.empty() ||
            !ctx->krea2_refiner.projector) {
            fprintf(stderr, "%s: text_taps=%d asks for the text-fusion refiner inside the "
                    "training graph, but this checkpoint has no refiner loaded\n",
                    __func__, text_taps);
            return false;
        }
        if (text_taps != ctx->params.refiner_taps) {
            fprintf(stderr, "%s: text_taps=%d but this checkpoint's refiner takes %d taps\n",
                    __func__, text_taps, ctx->params.refiner_taps);
            return false;
        }
        if (ctx->params.refiner_dim <= 0 || ctx->params.refiner_heads <= 0) {
            fprintf(stderr, "%s: refiner geometry is missing (dim=%d heads=%d)\n",
                    __func__, ctx->params.refiner_dim, ctx->params.refiner_heads);
            return false;
        }
    }
    if (ctx->krea2_ref_ntok > 0) {
        fprintf(stderr, "%s: in-context references are installed; training with references "
                "is not supported\n", __func__);
        return false;
    }

    *out = dit_krea2_train_graph{};
    out->latent_w  = latent_w;
    out->latent_h  = latent_h;
    out->grid_w    = latent_w / p;
    out->grid_h    = latent_h / p;
    out->n_patches = (int64_t)out->grid_w * out->grid_h;
    out->patch_dim = (int64_t)ctx->params.in_channels * p * p;
    out->text_taps = text_taps;
    // The INPUT width. In taps mode the graph is handed the raw tap stack and
    // fuses it itself, so the row the caller uploads is n_taps times wider.
    out->text_dim  = (text_taps > 0)
        ? (int64_t)text_taps * ctx->params.refiner_dim
        : ctx->text_embed.proj->ne[0];
    out->text_rows = text_rows;

    out->latent = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, out->patch_dim, out->n_patches);
    ggml_set_name(out->latent, "train_latent_patches");
    ggml_set_input(out->latent);

    out->timestep = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 1);
    ggml_set_name(out->timestep, "train_timestep");
    ggml_set_input(out->timestep);

    out->text = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, out->text_dim, text_rows);
    ggml_set_name(out->text, "train_text");
    ggml_set_input(out->text);

    // ── the text-fusion refiner, in taps mode ───────────────────────────────
    //
    // THE SAME BUILDER THE INFERENCE PATH USES. llama_dit_krea2_fuse_text
    // does exactly this -- reshape the contiguous [n_taps*refiner_dim, txt_seq]
    // buffer into the [refiner_dim, n_taps, txt_seq] stack (a pure reshape: the
    // taps are tap-major inside each token) and call
    // dit_build_krea2_refiner_stacked -- the only difference being that here the
    // nodes land in the TRAINING graph rather than a standalone one, so
    // ggml_opt expands a backward over them. Passing `ctx` as the LoRA owner is
    // what puts the txtfusion.* pairs on live edges; without it they would be
    // created, saved, and never touched by a gradient.
    struct ggml_tensor * text_for_stream = out->text;
    if (text_taps > 0) {
        const int   refiner_dim = ctx->params.refiner_dim;
        const int   num_heads   = ctx->params.refiner_heads;
        const int   head_dim    = refiner_dim / num_heads;

        struct ggml_tensor * stacked = ggml_reshape_3d(gctx, out->text,
            refiner_dim, text_taps, text_rows);

        // The token blocks are masked, the layerwise blocks are not -- the same
        // split Krea2TextFusion.forward makes. The values are a graph INPUT
        // refilled per item by dit_krea2_upload_train_constants, exactly like
        // the joint attn_bias, because the padded row count changes per caption.
        if (!ctx->krea2_text_mask.empty()) {
            out->refiner_token_bias = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, text_rows);
            ggml_set_name(out->refiner_token_bias, "krea2_refiner_token_bias");
            ggml_set_input(out->refiner_token_bias);
        }

        text_for_stream = dit_build_krea2_refiner_stacked(gctx, &ctx->krea2_refiner,
            stacked, num_heads, head_dim, refiner_dim,
            ctx->params.refiner_ffn_hidden, ctx->params.norm_eps,
            out->refiner_token_bias, ctx);
        if (!text_for_stream) {
            fprintf(stderr, "%s: dit_build_krea2_refiner_stacked failed\n", __func__);
            return false;
        }
        ggml_set_name(text_for_stream, "train_text_fused");
    }

    // llama_dit_build_graph reads orig_latent_w/h to recognise a
    // pre-patchified latent; llama_dit_forward sets them the same way.
    const int64_t saved_w = ctx->orig_latent_w;
    const int64_t saved_h = ctx->orig_latent_h;
    ctx->orig_latent_w = latent_w;
    ctx->orig_latent_h = latent_h;

    struct ggml_tensor * v = llama_dit_build_graph(
        ctx, gctx, graph, out->latent, out->timestep, text_for_stream, nullptr, nullptr);

    ctx->orig_latent_w = saved_w;
    ctx->orig_latent_h = saved_h;

    if (!v) {
        fprintf(stderr, "%s: llama_dit_build_graph failed\n", __func__);
        return false;
    }
    out->output  = v;
    out->out_dim = v->ne[0];
    if (v->ne[1] != out->n_patches) {
        fprintf(stderr, "%s: forward returned %lld rows, expected %lld patches\n",
                __func__, (long long)v->ne[1], (long long)out->n_patches);
        return false;
    }

    out->rope_img_cos = ggml_graph_get_tensor(graph, "rope_img_cos");
    out->rope_img_sin = ggml_graph_get_tensor(graph, "rope_img_sin");
    out->rope_txt_cos = ggml_graph_get_tensor(graph, "rope_txt_cos");
    out->rope_txt_sin = ggml_graph_get_tensor(graph, "rope_txt_sin");
    out->attn_bias    = ggml_graph_get_tensor(graph, "krea2_attn_bias");
    out->flash_attn   = ctx->use_flash_attn && !out->attn_bias;

    if (!ctx->krea2_text_mask.empty() && !out->attn_bias) {
        fprintf(stderr, "%s: a text key-padding mask is installed but the graph has no "
                "krea2_attn_bias -- refusing (PAD keys would stay live)\n", __func__);
        return false;
    }
    return true;
}

bool dit_krea2_upload_train_constants(
    struct llama_dit_ctx          * ctx,
    const struct dit_krea2_train_graph * g
) {
    if (!ctx || !g) return false;

    dit_3d_rope_data rope = dit_compute_krea2_rope(
        g->grid_h, g->grid_w, (int)g->text_rows,
        ctx->params.head_dim, KREA2_ROPE_AXES_DIMS, KREA2_ROPE_THETA);

    if (g->rope_img_cos) ggml_backend_tensor_set(g->rope_img_cos, rope.img_cos.data(), 0, rope.img_cos.size() * sizeof(float));
    if (g->rope_img_sin) ggml_backend_tensor_set(g->rope_img_sin, rope.img_sin.data(), 0, rope.img_sin.size() * sizeof(float));
    if (g->rope_txt_cos) ggml_backend_tensor_set(g->rope_txt_cos, rope.txt_cos.data(), 0, rope.txt_cos.size() * sizeof(float));
    if (g->rope_txt_sin) ggml_backend_tensor_set(g->rope_txt_sin, rope.txt_sin.data(), 0, rope.txt_sin.size() * sizeof(float));

    if (g->attn_bias) {
        // Same fill as llama_dit_forward: PAD text keys -> KREA2_MASKED_LOGIT,
        // every image key -> 0.
        const int64_t n_txt = (int64_t)ctx->krea2_text_mask.size();
        const int64_t n_all = g->attn_bias->ne[0];
        std::vector<float> bias((size_t)n_all, 0.0f);
        for (int64_t i = 0; i < n_txt && i < n_all; i++) {
            if (ctx->krea2_text_mask[i] < 0.5f) bias[i] = KREA2_MASKED_LOGIT;
        }
        ggml_backend_tensor_set(g->attn_bias, bias.data(), 0, bias.size() * sizeof(float));
    }

    if (g->refiner_token_bias) {
        // TAPS MODE. Same mask, different axis: the refiner's token blocks see
        // only the text sequence, so this bias spans text_rows, not the joint
        // [text || image] key axis `attn_bias` covers.
        const int64_t n_txt = (int64_t)ctx->krea2_text_mask.size();
        const int64_t n_all = g->refiner_token_bias->ne[0];
        std::vector<float> bias((size_t)n_all, 0.0f);
        for (int64_t i = 0; i < n_all; i++) {
            // A row past the installed mask is padding by construction.
            if (i >= n_txt || ctx->krea2_text_mask[i] < 0.5f) bias[i] = KREA2_MASKED_LOGIT;
        }
        ggml_backend_tensor_set(g->refiner_token_bias, bias.data(), 0, bias.size() * sizeof(float));
    }
    return true;
}
