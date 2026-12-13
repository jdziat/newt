#include "llama-sdcpp-compat.h"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

//
// Mini pattern matcher for tensor name mapping
//
// Pattern format:
//   {d} = match/emit one or more digits (passed through)
//   {r} = match/emit rest of string (must be last token)
//   everything else = literal match
//

struct mapping_entry {
    const char * pattern;
    const char * output;
};

static bool try_match_and_map(const char * name, const mapping_entry & rule, std::string & result) {
    const char * p = rule.pattern;
    const char * n = name;

    int captures[4] = {};
    int n_captures  = 0;
    const char * rest = nullptr;

    while (*p && *n) {
        if (p[0] == '{' && p[1] == 'd' && p[2] == '}') {
            // Capture digits
            if (*n < '0' || *n > '9') return false;
            int val = 0;
            while (*n >= '0' && *n <= '9') {
                val = val * 10 + (*n - '0');
                n++;
            }
            if (n_captures >= 4) return false;
            captures[n_captures++] = val;
            p += 3;
        } else if (p[0] == '{' && p[1] == 'r' && p[2] == '}') {
            // Rest of string (must be at end of pattern)
            rest = n;
            p += 3;
            break;
        } else {
            if (*n != *p) return false;
            n++;
            p++;
        }
    }

    // Check we consumed the pattern fully
    if (*p != '\0') return false;

    // If no {r}, input must also be fully consumed (exact match)
    if (!rest && *n != '\0') return false;

    // Build output
    result.clear();
    const char * o = rule.output;
    int cap_idx = 0;
    while (*o) {
        if (o[0] == '{' && o[1] == 'd' && o[2] == '}') {
            result += std::to_string(captures[cap_idx++]);
            o += 3;
        } else if (o[0] == '{' && o[1] == 'r' && o[2] == '}') {
            if (rest) result += rest;
            o += 3;
        } else {
            result += *o++;
        }
    }

    return true;
}

// Try all rules in a table, return mapped name or empty string
static std::string apply_mapping_table(const char * name, const mapping_entry * table) {
    std::string result;
    for (const mapping_entry * e = table; e->pattern != nullptr; e++) {
        if (try_match_and_map(name, *e, result)) {
            return result;
        }
    }
    return "";
}

//
// Mapping tables — ported from scripts/convert-diffusion.py TensorNameMapper
//

// VAE encoder + decoder (after stripping "first_stage_model." prefix)
static const mapping_entry VAE_MAP[] = {
    // Encoder
    { "encoder.conv_in.{r}",                          "diffusion.vae.encoder.conv_in.{r}" },
    { "encoder.down.{d}.block.{d}.norm1.{r}",         "diffusion.vae.encoder.down.{d}.block.{d}.norm1.{r}" },
    { "encoder.down.{d}.block.{d}.conv1.{r}",         "diffusion.vae.encoder.down.{d}.block.{d}.conv1.{r}" },
    { "encoder.down.{d}.block.{d}.norm2.{r}",         "diffusion.vae.encoder.down.{d}.block.{d}.norm2.{r}" },
    { "encoder.down.{d}.block.{d}.conv2.{r}",         "diffusion.vae.encoder.down.{d}.block.{d}.conv2.{r}" },
    { "encoder.down.{d}.block.{d}.nin_shortcut.{r}",  "diffusion.vae.encoder.down.{d}.block.{d}.skip.{r}" },
    { "encoder.down.{d}.downsample.conv.{r}",         "diffusion.vae.encoder.down.{d}.downsample.{r}" },
    { "encoder.mid.block_1.norm1.{r}",                "diffusion.vae.encoder.mid.block1.norm1.{r}" },
    { "encoder.mid.block_1.conv1.{r}",                "diffusion.vae.encoder.mid.block1.conv1.{r}" },
    { "encoder.mid.block_1.norm2.{r}",                "diffusion.vae.encoder.mid.block1.norm2.{r}" },
    { "encoder.mid.block_1.conv2.{r}",                "diffusion.vae.encoder.mid.block1.conv2.{r}" },
    { "encoder.mid.attn_1.norm.{r}",                  "diffusion.vae.encoder.mid.attn.norm.{r}" },
    { "encoder.mid.attn_1.q.{r}",                     "diffusion.vae.encoder.mid.attn.q.{r}" },
    { "encoder.mid.attn_1.k.{r}",                     "diffusion.vae.encoder.mid.attn.k.{r}" },
    { "encoder.mid.attn_1.v.{r}",                     "diffusion.vae.encoder.mid.attn.v.{r}" },
    { "encoder.mid.attn_1.proj_out.{r}",              "diffusion.vae.encoder.mid.attn.proj_out.{r}" },
    { "encoder.mid.block_2.norm1.{r}",                "diffusion.vae.encoder.mid.block2.norm1.{r}" },
    { "encoder.mid.block_2.conv1.{r}",                "diffusion.vae.encoder.mid.block2.conv1.{r}" },
    { "encoder.mid.block_2.norm2.{r}",                "diffusion.vae.encoder.mid.block2.norm2.{r}" },
    { "encoder.mid.block_2.conv2.{r}",                "diffusion.vae.encoder.mid.block2.conv2.{r}" },
    { "encoder.norm_out.{r}",                         "diffusion.vae.encoder.norm_out.{r}" },
    { "encoder.conv_out.{r}",                         "diffusion.vae.encoder.conv_out.{r}" },
    { "quant_conv.{r}",                               "diffusion.vae.quant_conv.{r}" },
    // Decoder
    { "post_quant_conv.{r}",                          "diffusion.vae.post_quant_conv.{r}" },
    { "decoder.conv_in.{r}",                          "diffusion.vae.decoder.conv_in.{r}" },
    { "decoder.mid.block_1.norm1.{r}",                "diffusion.vae.decoder.mid.block1.norm1.{r}" },
    { "decoder.mid.block_1.conv1.{r}",                "diffusion.vae.decoder.mid.block1.conv1.{r}" },
    { "decoder.mid.block_1.norm2.{r}",                "diffusion.vae.decoder.mid.block1.norm2.{r}" },
    { "decoder.mid.block_1.conv2.{r}",                "diffusion.vae.decoder.mid.block1.conv2.{r}" },
    { "decoder.mid.attn_1.norm.{r}",                  "diffusion.vae.decoder.mid.attn.norm.{r}" },
    { "decoder.mid.attn_1.q.{r}",                     "diffusion.vae.decoder.mid.attn.q.{r}" },
    { "decoder.mid.attn_1.k.{r}",                     "diffusion.vae.decoder.mid.attn.k.{r}" },
    { "decoder.mid.attn_1.v.{r}",                     "diffusion.vae.decoder.mid.attn.v.{r}" },
    { "decoder.mid.attn_1.proj_out.{r}",              "diffusion.vae.decoder.mid.attn.proj_out.{r}" },
    { "decoder.mid.block_2.norm1.{r}",                "diffusion.vae.decoder.mid.block2.norm1.{r}" },
    { "decoder.mid.block_2.conv1.{r}",                "diffusion.vae.decoder.mid.block2.conv1.{r}" },
    { "decoder.mid.block_2.norm2.{r}",                "diffusion.vae.decoder.mid.block2.norm2.{r}" },
    { "decoder.mid.block_2.conv2.{r}",                "diffusion.vae.decoder.mid.block2.conv2.{r}" },
    { "decoder.up.{d}.block.{d}.norm1.{r}",           "diffusion.vae.decoder.up.{d}.block.{d}.norm1.{r}" },
    { "decoder.up.{d}.block.{d}.conv1.{r}",           "diffusion.vae.decoder.up.{d}.block.{d}.conv1.{r}" },
    { "decoder.up.{d}.block.{d}.norm2.{r}",           "diffusion.vae.decoder.up.{d}.block.{d}.norm2.{r}" },
    { "decoder.up.{d}.block.{d}.conv2.{r}",           "diffusion.vae.decoder.up.{d}.block.{d}.conv2.{r}" },
    { "decoder.up.{d}.block.{d}.nin_shortcut.{r}",    "diffusion.vae.decoder.up.{d}.block.{d}.skip.{r}" },
    { "decoder.up.{d}.upsample.conv.{r}",             "diffusion.vae.decoder.up.{d}.upsample.{r}" },
    { "decoder.norm_out.{r}",                         "diffusion.vae.decoder.norm_out.{r}" },
    { "decoder.conv_out.{r}",                         "diffusion.vae.decoder.conv_out.{r}" },
    { nullptr, nullptr },
};

// SD1.5/SDXL U-Net (after stripping "model.diffusion_model." prefix)
static const mapping_entry UNET_SD15_MAP[] = {
    // Time embedding
    { "time_embed.0.{r}",  "diffusion.unet.time_embed.linear1.{r}" },
    { "time_embed.2.{r}",  "diffusion.unet.time_embed.linear2.{r}" },
    // SDXL label embedding
    { "label_emb.0.0.{r}", "diffusion.unet.label_embed.linear1.{r}" },
    { "label_emb.0.2.{r}", "diffusion.unet.label_embed.linear2.{r}" },
    // Input conv
    { "input_blocks.0.0.{r}", "diffusion.unet.conv_in.{r}" },
    // Input blocks - ResBlocks
    { "input_blocks.{d}.0.in_layers.0.{r}",     "diffusion.unet.down.{d}.resblock.0.norm1.{r}" },
    { "input_blocks.{d}.0.in_layers.2.{r}",     "diffusion.unet.down.{d}.resblock.0.conv1.{r}" },
    { "input_blocks.{d}.0.emb_layers.1.{r}",    "diffusion.unet.down.{d}.resblock.0.time_emb.{r}" },
    { "input_blocks.{d}.0.out_layers.0.{r}",    "diffusion.unet.down.{d}.resblock.0.norm2.{r}" },
    { "input_blocks.{d}.0.out_layers.3.{r}",    "diffusion.unet.down.{d}.resblock.0.conv2.{r}" },
    { "input_blocks.{d}.0.skip_connection.{r}",  "diffusion.unet.down.{d}.resblock.0.skip.{r}" },
    // Input blocks - Spatial transformer
    { "input_blocks.{d}.1.norm.{r}",            "diffusion.unet.down.{d}.attn.norm.{r}" },
    { "input_blocks.{d}.1.proj_in.{r}",         "diffusion.unet.down.{d}.attn.proj_in.{r}" },
    { "input_blocks.{d}.1.transformer_blocks.{d}.attn1.to_q.{r}",       "diffusion.unet.down.{d}.attn.block.{d}.self_attn.q.{r}" },
    { "input_blocks.{d}.1.transformer_blocks.{d}.attn1.to_k.{r}",       "diffusion.unet.down.{d}.attn.block.{d}.self_attn.k.{r}" },
    { "input_blocks.{d}.1.transformer_blocks.{d}.attn1.to_v.{r}",       "diffusion.unet.down.{d}.attn.block.{d}.self_attn.v.{r}" },
    { "input_blocks.{d}.1.transformer_blocks.{d}.attn1.to_out.0.{r}",   "diffusion.unet.down.{d}.attn.block.{d}.self_attn.out.{r}" },
    { "input_blocks.{d}.1.transformer_blocks.{d}.attn2.to_q.{r}",       "diffusion.unet.down.{d}.attn.block.{d}.cross_attn.q.{r}" },
    { "input_blocks.{d}.1.transformer_blocks.{d}.attn2.to_k.{r}",       "diffusion.unet.down.{d}.attn.block.{d}.cross_attn.k.{r}" },
    { "input_blocks.{d}.1.transformer_blocks.{d}.attn2.to_v.{r}",       "diffusion.unet.down.{d}.attn.block.{d}.cross_attn.v.{r}" },
    { "input_blocks.{d}.1.transformer_blocks.{d}.attn2.to_out.0.{r}",   "diffusion.unet.down.{d}.attn.block.{d}.cross_attn.out.{r}" },
    { "input_blocks.{d}.1.transformer_blocks.{d}.ff.net.0.proj.{r}",    "diffusion.unet.down.{d}.attn.block.{d}.ff.geglu.{r}" },
    { "input_blocks.{d}.1.transformer_blocks.{d}.ff.net.2.{r}",         "diffusion.unet.down.{d}.attn.block.{d}.ff.linear.{r}" },
    { "input_blocks.{d}.1.transformer_blocks.{d}.norm1.{r}",            "diffusion.unet.down.{d}.attn.block.{d}.norm1.{r}" },
    { "input_blocks.{d}.1.transformer_blocks.{d}.norm2.{r}",            "diffusion.unet.down.{d}.attn.block.{d}.norm2.{r}" },
    { "input_blocks.{d}.1.transformer_blocks.{d}.norm3.{r}",            "diffusion.unet.down.{d}.attn.block.{d}.norm3.{r}" },
    { "input_blocks.{d}.1.proj_out.{r}",         "diffusion.unet.down.{d}.attn.proj_out.{r}" },
    // Downsampler (op = strided conv)
    { "input_blocks.{d}.0.op.{r}",              "diffusion.unet.down.{d}.downsample.{r}" },
    // Middle block
    { "middle_block.0.in_layers.0.{r}",          "diffusion.unet.mid.resblock1.norm1.{r}" },
    { "middle_block.0.in_layers.2.{r}",          "diffusion.unet.mid.resblock1.conv1.{r}" },
    { "middle_block.0.emb_layers.1.{r}",         "diffusion.unet.mid.resblock1.time_emb.{r}" },
    { "middle_block.0.out_layers.0.{r}",         "diffusion.unet.mid.resblock1.norm2.{r}" },
    { "middle_block.0.out_layers.3.{r}",         "diffusion.unet.mid.resblock1.conv2.{r}" },
    { "middle_block.1.norm.{r}",                 "diffusion.unet.mid.attn.norm.{r}" },
    { "middle_block.1.proj_in.{r}",              "diffusion.unet.mid.attn.proj_in.{r}" },
    { "middle_block.1.transformer_blocks.{d}.attn1.to_q.{r}",       "diffusion.unet.mid.attn.block.{d}.self_attn.q.{r}" },
    { "middle_block.1.transformer_blocks.{d}.attn1.to_k.{r}",       "diffusion.unet.mid.attn.block.{d}.self_attn.k.{r}" },
    { "middle_block.1.transformer_blocks.{d}.attn1.to_v.{r}",       "diffusion.unet.mid.attn.block.{d}.self_attn.v.{r}" },
    { "middle_block.1.transformer_blocks.{d}.attn1.to_out.0.{r}",   "diffusion.unet.mid.attn.block.{d}.self_attn.out.{r}" },
    { "middle_block.1.transformer_blocks.{d}.attn2.to_q.{r}",       "diffusion.unet.mid.attn.block.{d}.cross_attn.q.{r}" },
    { "middle_block.1.transformer_blocks.{d}.attn2.to_k.{r}",       "diffusion.unet.mid.attn.block.{d}.cross_attn.k.{r}" },
    { "middle_block.1.transformer_blocks.{d}.attn2.to_v.{r}",       "diffusion.unet.mid.attn.block.{d}.cross_attn.v.{r}" },
    { "middle_block.1.transformer_blocks.{d}.attn2.to_out.0.{r}",   "diffusion.unet.mid.attn.block.{d}.cross_attn.out.{r}" },
    { "middle_block.1.transformer_blocks.{d}.ff.net.0.proj.{r}",    "diffusion.unet.mid.attn.block.{d}.ff.geglu.{r}" },
    { "middle_block.1.transformer_blocks.{d}.ff.net.2.{r}",         "diffusion.unet.mid.attn.block.{d}.ff.linear.{r}" },
    { "middle_block.1.transformer_blocks.{d}.norm1.{r}",            "diffusion.unet.mid.attn.block.{d}.norm1.{r}" },
    { "middle_block.1.transformer_blocks.{d}.norm2.{r}",            "diffusion.unet.mid.attn.block.{d}.norm2.{r}" },
    { "middle_block.1.transformer_blocks.{d}.norm3.{r}",            "diffusion.unet.mid.attn.block.{d}.norm3.{r}" },
    { "middle_block.1.proj_out.{r}",             "diffusion.unet.mid.attn.proj_out.{r}" },
    { "middle_block.2.in_layers.0.{r}",          "diffusion.unet.mid.resblock2.norm1.{r}" },
    { "middle_block.2.in_layers.2.{r}",          "diffusion.unet.mid.resblock2.conv1.{r}" },
    { "middle_block.2.emb_layers.1.{r}",         "diffusion.unet.mid.resblock2.time_emb.{r}" },
    { "middle_block.2.out_layers.0.{r}",         "diffusion.unet.mid.resblock2.norm2.{r}" },
    { "middle_block.2.out_layers.3.{r}",         "diffusion.unet.mid.resblock2.conv2.{r}" },
    // Output blocks - ResBlocks
    { "output_blocks.{d}.0.in_layers.0.{r}",    "diffusion.unet.up.{d}.resblock.0.norm1.{r}" },
    { "output_blocks.{d}.0.in_layers.2.{r}",    "diffusion.unet.up.{d}.resblock.0.conv1.{r}" },
    { "output_blocks.{d}.0.emb_layers.1.{r}",   "diffusion.unet.up.{d}.resblock.0.time_emb.{r}" },
    { "output_blocks.{d}.0.out_layers.0.{r}",   "diffusion.unet.up.{d}.resblock.0.norm2.{r}" },
    { "output_blocks.{d}.0.out_layers.3.{r}",   "diffusion.unet.up.{d}.resblock.0.conv2.{r}" },
    { "output_blocks.{d}.0.skip_connection.{r}", "diffusion.unet.up.{d}.resblock.0.skip.{r}" },
    // Output blocks - Spatial transformer
    { "output_blocks.{d}.1.norm.{r}",           "diffusion.unet.up.{d}.attn.norm.{r}" },
    { "output_blocks.{d}.1.proj_in.{r}",        "diffusion.unet.up.{d}.attn.proj_in.{r}" },
    { "output_blocks.{d}.1.transformer_blocks.{d}.attn1.to_q.{r}",       "diffusion.unet.up.{d}.attn.block.{d}.self_attn.q.{r}" },
    { "output_blocks.{d}.1.transformer_blocks.{d}.attn1.to_k.{r}",       "diffusion.unet.up.{d}.attn.block.{d}.self_attn.k.{r}" },
    { "output_blocks.{d}.1.transformer_blocks.{d}.attn1.to_v.{r}",       "diffusion.unet.up.{d}.attn.block.{d}.self_attn.v.{r}" },
    { "output_blocks.{d}.1.transformer_blocks.{d}.attn1.to_out.0.{r}",   "diffusion.unet.up.{d}.attn.block.{d}.self_attn.out.{r}" },
    { "output_blocks.{d}.1.transformer_blocks.{d}.attn2.to_q.{r}",       "diffusion.unet.up.{d}.attn.block.{d}.cross_attn.q.{r}" },
    { "output_blocks.{d}.1.transformer_blocks.{d}.attn2.to_k.{r}",       "diffusion.unet.up.{d}.attn.block.{d}.cross_attn.k.{r}" },
    { "output_blocks.{d}.1.transformer_blocks.{d}.attn2.to_v.{r}",       "diffusion.unet.up.{d}.attn.block.{d}.cross_attn.v.{r}" },
    { "output_blocks.{d}.1.transformer_blocks.{d}.attn2.to_out.0.{r}",   "diffusion.unet.up.{d}.attn.block.{d}.cross_attn.out.{r}" },
    { "output_blocks.{d}.1.transformer_blocks.{d}.ff.net.0.proj.{r}",    "diffusion.unet.up.{d}.attn.block.{d}.ff.geglu.{r}" },
    { "output_blocks.{d}.1.transformer_blocks.{d}.ff.net.2.{r}",         "diffusion.unet.up.{d}.attn.block.{d}.ff.linear.{r}" },
    { "output_blocks.{d}.1.transformer_blocks.{d}.norm1.{r}",            "diffusion.unet.up.{d}.attn.block.{d}.norm1.{r}" },
    { "output_blocks.{d}.1.transformer_blocks.{d}.norm2.{r}",            "diffusion.unet.up.{d}.attn.block.{d}.norm2.{r}" },
    { "output_blocks.{d}.1.transformer_blocks.{d}.norm3.{r}",            "diffusion.unet.up.{d}.attn.block.{d}.norm3.{r}" },
    { "output_blocks.{d}.1.proj_out.{r}",       "diffusion.unet.up.{d}.attn.proj_out.{r}" },
    // Upsample (can be at .2.conv or .1.conv depending on whether attention is present)
    { "output_blocks.{d}.2.conv.{r}",           "diffusion.unet.up.{d}.upsample.{r}" },
    { "output_blocks.{d}.1.conv.{r}",           "diffusion.unet.up.{d}.upsample.{r}" },
    // Output
    { "out.0.{r}", "diffusion.unet.norm_out.{r}" },
    { "out.2.{r}", "diffusion.unet.conv_out.{r}" },
    { nullptr, nullptr },
};

// SD3/SD3.5 MMDiT (ComfyUI/sd.cpp format, after stripping "model.diffusion_model." prefix)
static const mapping_entry DIT_SD3_MAP[] = {
    // Joint blocks - image stream (x_block)
    { "joint_blocks.{d}.x_block.adaLN_modulation.1.{r}", "diffusion.dit.block.{d}.norm1_modulation.{r}" },
    { "joint_blocks.{d}.x_block.attn.to_q.{r}",          "diffusion.dit.block.{d}.attn.q.{r}" },
    { "joint_blocks.{d}.x_block.attn.to_k.{r}",          "diffusion.dit.block.{d}.attn.k.{r}" },
    { "joint_blocks.{d}.x_block.attn.to_v.{r}",          "diffusion.dit.block.{d}.attn.v.{r}" },
    { "joint_blocks.{d}.x_block.attn.proj.{r}",           "diffusion.dit.block.{d}.attn.proj.{r}" },
    { "joint_blocks.{d}.x_block.attn.qkv.{r}",            "diffusion.dit.block.{d}.attn.qkv.{r}" },
    { "joint_blocks.{d}.x_block.attn.ln_q.{r}",           "diffusion.dit.block.{d}.attn.norm_q.{r}" },
    { "joint_blocks.{d}.x_block.attn.ln_k.{r}",           "diffusion.dit.block.{d}.attn.norm_k.{r}" },
    { "joint_blocks.{d}.x_block.mlp.fc1.{r}",             "diffusion.dit.block.{d}.ff.geglu.{r}" },
    { "joint_blocks.{d}.x_block.mlp.fc2.{r}",             "diffusion.dit.block.{d}.ff.linear.{r}" },
    // Joint blocks - text stream (context_block)
    { "joint_blocks.{d}.context_block.adaLN_modulation.1.{r}", "diffusion.dit.block.{d}.norm1_context_modulation.{r}" },
    { "joint_blocks.{d}.context_block.attn.to_q.{r}",     "diffusion.dit.block.{d}.attn.context_q.{r}" },
    { "joint_blocks.{d}.context_block.attn.to_k.{r}",     "diffusion.dit.block.{d}.attn.context_k.{r}" },
    { "joint_blocks.{d}.context_block.attn.to_v.{r}",     "diffusion.dit.block.{d}.attn.context_v.{r}" },
    { "joint_blocks.{d}.context_block.attn.proj.{r}",     "diffusion.dit.block.{d}.attn.context_proj.{r}" },
    { "joint_blocks.{d}.context_block.attn.qkv.{r}",      "diffusion.dit.block.{d}.attn.context_qkv.{r}" },
    { "joint_blocks.{d}.context_block.attn.ln_q.{r}",     "diffusion.dit.block.{d}.attn.norm_added_q.{r}" },
    { "joint_blocks.{d}.context_block.attn.ln_k.{r}",     "diffusion.dit.block.{d}.attn.norm_added_k.{r}" },
    { "joint_blocks.{d}.context_block.mlp.fc1.{r}",       "diffusion.dit.block.{d}.ff_context.geglu.{r}" },
    { "joint_blocks.{d}.context_block.mlp.fc2.{r}",       "diffusion.dit.block.{d}.ff_context.linear.{r}" },
    // Final layer
    { "final_layer.adaLN_modulation.1.{r}",               "diffusion.dit.norm_out_modulation.{r}" },
    { "final_layer.linear.{r}",                            "diffusion.dit.proj_out.{r}" },
    // Time embedding
    { "t_embedder.mlp.0.{r}",                             "diffusion.dit.time_embed.linear1.{r}" },
    { "t_embedder.mlp.2.{r}",                             "diffusion.dit.time_embed.linear2.{r}" },
    // Pooled text embedding
    { "y_embedder.mlp.0.{r}",                             "diffusion.dit.pooled_text_embed.linear1.{r}" },
    { "y_embedder.mlp.2.{r}",                             "diffusion.dit.pooled_text_embed.linear2.{r}" },
    // Patch embedding
    { "x_embedder.proj.{r}",                              "diffusion.dit.patch_embed.proj.{r}" },
    // Position embedding (exact match)
    { "pos_embed",                                         "diffusion.dit.pos_embed" },
    // Context projection
    { "context_embedder.{r}",                              "diffusion.dit.context_embed.{r}" },
    { nullptr, nullptr },
};

// CLIP text encoder (after stripping cond_stage_model.transformer. or conditioner.embedders.N.*)
// The "te_prefix" parameter controls the output prefix (text_encoder vs text_encoder_2)
static const mapping_entry CLIP_MAP_TE1[] = {
    { "text_model.embeddings.token_embedding.{r}",                    "diffusion.text_encoder.token_embd.{r}" },
    { "text_model.embeddings.position_embedding.{r}",                 "diffusion.text_encoder.pos_embd.{r}" },
    { "text_model.encoder.layers.{d}.self_attn.q_proj.{r}",          "diffusion.text_encoder.block.{d}.self_attn.q.{r}" },
    { "text_model.encoder.layers.{d}.self_attn.k_proj.{r}",          "diffusion.text_encoder.block.{d}.self_attn.k.{r}" },
    { "text_model.encoder.layers.{d}.self_attn.v_proj.{r}",          "diffusion.text_encoder.block.{d}.self_attn.v.{r}" },
    { "text_model.encoder.layers.{d}.self_attn.out_proj.{r}",        "diffusion.text_encoder.block.{d}.self_attn.out.{r}" },
    { "text_model.encoder.layers.{d}.layer_norm1.{r}",               "diffusion.text_encoder.block.{d}.norm1.{r}" },
    { "text_model.encoder.layers.{d}.layer_norm2.{r}",               "diffusion.text_encoder.block.{d}.norm2.{r}" },
    { "text_model.encoder.layers.{d}.mlp.fc1.{r}",                   "diffusion.text_encoder.block.{d}.ff.linear1.{r}" },
    { "text_model.encoder.layers.{d}.mlp.fc2.{r}",                   "diffusion.text_encoder.block.{d}.ff.linear2.{r}" },
    { "text_model.final_layer_norm.{r}",                              "diffusion.text_encoder.norm_out.{r}" },
    { "text_projection.{r}",                                          "diffusion.text_encoder.text_projection.{r}" },
    { nullptr, nullptr },
};

// T5-XXL encoder (after stripping "conditioner.embedders.2.model." prefix)
// Maps HuggingFace T5 tensor names → llama.cpp GGUF tensor names
static const mapping_entry T5_MAP[] = {
    // Token embedding
    { "shared.{r}",                                                         "token_embd.{r}" },
    { "encoder.embed_tokens.{r}",                                           "token_embd.{r}" },
    // Encoder blocks — self-attention
    { "encoder.block.{d}.layer.0.layer_norm.{r}",                           "enc.blk.{d}.attn_norm.{r}" },
    { "encoder.block.{d}.layer.0.SelfAttention.q.{r}",                     "enc.blk.{d}.attn_q.{r}" },
    { "encoder.block.{d}.layer.0.SelfAttention.k.{r}",                     "enc.blk.{d}.attn_k.{r}" },
    { "encoder.block.{d}.layer.0.SelfAttention.v.{r}",                     "enc.blk.{d}.attn_v.{r}" },
    { "encoder.block.{d}.layer.0.SelfAttention.o.{r}",                     "enc.blk.{d}.attn_o.{r}" },
    { "encoder.block.{d}.layer.0.SelfAttention.relative_attention_bias.{r}","enc.blk.{d}.attn_rel_b.{r}" },
    // Encoder blocks — feed-forward (gated/flan-t5 style: wi_0=gate, wi_1=up)
    { "encoder.block.{d}.layer.1.layer_norm.{r}",                           "enc.blk.{d}.ffn_norm.{r}" },
    { "encoder.block.{d}.layer.1.DenseReluDense.wi_0.{r}",                 "enc.blk.{d}.ffn_gate.{r}" },
    { "encoder.block.{d}.layer.1.DenseReluDense.wi_1.{r}",                 "enc.blk.{d}.ffn_up.{r}" },
    { "encoder.block.{d}.layer.1.DenseReluDense.wi.{r}",                   "enc.blk.{d}.ffn_up.{r}" },
    { "encoder.block.{d}.layer.1.DenseReluDense.wo.{r}",                   "enc.blk.{d}.ffn_down.{r}" },
    // Final layer norm
    { "encoder.final_layer_norm.{r}",                                       "enc.output_norm.{r}" },
    { nullptr, nullptr },
};

// CLIP-G / second text encoder (same structure, different output prefix)
static const mapping_entry CLIP_MAP_TE2[] = {
    { "text_model.embeddings.token_embedding.{r}",                    "diffusion.text_encoder_2.token_embd.{r}" },
    { "text_model.embeddings.position_embedding.{r}",                 "diffusion.text_encoder_2.pos_embd.{r}" },
    { "text_model.encoder.layers.{d}.self_attn.q_proj.{r}",          "diffusion.text_encoder_2.block.{d}.self_attn.q.{r}" },
    { "text_model.encoder.layers.{d}.self_attn.k_proj.{r}",          "diffusion.text_encoder_2.block.{d}.self_attn.k.{r}" },
    { "text_model.encoder.layers.{d}.self_attn.v_proj.{r}",          "diffusion.text_encoder_2.block.{d}.self_attn.v.{r}" },
    { "text_model.encoder.layers.{d}.self_attn.out_proj.{r}",        "diffusion.text_encoder_2.block.{d}.self_attn.out.{r}" },
    { "text_model.encoder.layers.{d}.layer_norm1.{r}",               "diffusion.text_encoder_2.block.{d}.norm1.{r}" },
    { "text_model.encoder.layers.{d}.layer_norm2.{r}",               "diffusion.text_encoder_2.block.{d}.norm2.{r}" },
    { "text_model.encoder.layers.{d}.mlp.fc1.{r}",                   "diffusion.text_encoder_2.block.{d}.ff.linear1.{r}" },
    { "text_model.encoder.layers.{d}.mlp.fc2.{r}",                   "diffusion.text_encoder_2.block.{d}.ff.linear2.{r}" },
    { "text_model.final_layer_norm.{r}",                              "diffusion.text_encoder_2.norm_out.{r}" },
    { "text_projection.{r}",                                          "diffusion.text_encoder_2.text_projection.{r}" },
    { nullptr, nullptr },
};

//
// Prefix stripping table
// sd.cpp stores tensors with PyTorch-style prefixes that identify the component
//

enum sdcpp_component {
    COMP_VAE,
    COMP_DENOISER,  // UNet or DiT — selected based on architecture
    COMP_CLIP1,     // Primary text encoder
    COMP_CLIP2,     // Secondary text encoder (SDXL/SD3)
    COMP_T5,        // T5-XXL text encoder (SD3/SD3.5/FLUX)
};

struct prefix_entry {
    const char *      prefix;
    sdcpp_component   component;
};

static const prefix_entry SDCPP_PREFIXES[] = {
    // Order matters: longer/more specific prefixes first
    { "conditioner.embedders.2.model.",       COMP_T5 },
    { "conditioner.embedders.1.model.",       COMP_CLIP2 },
    { "conditioner.embedders.0.transformer.", COMP_CLIP1 },
    { "cond_stage_model.transformer.",        COMP_CLIP1 },
    { "model.diffusion_model.",               COMP_DENOISER },
    { "diffusion_model.",                     COMP_DENOISER },
    { "first_stage_model.",                   COMP_VAE },
    { nullptr, {} },
};

//
// Architecture detection
//

enum sdcpp_arch {
    SDCPP_ARCH_UNKNOWN,
    SDCPP_ARCH_SD15,
    SDCPP_ARCH_SDXL,
    SDCPP_ARCH_SD3_MEDIUM,
    SDCPP_ARCH_SD35_MEDIUM,
    SDCPP_ARCH_SD35_LARGE,
    SDCPP_ARCH_SD35_LARGE_TURBO,
};

static const char * sdcpp_arch_to_diffusion_type(sdcpp_arch arch) {
    switch (arch) {
        case SDCPP_ARCH_SD15:              return "sd15";
        case SDCPP_ARCH_SDXL:              return "sdxl";
        case SDCPP_ARCH_SD3_MEDIUM:        return "sd3_medium";
        case SDCPP_ARCH_SD35_MEDIUM:       return "sd35_medium";
        case SDCPP_ARCH_SD35_LARGE:        return "sd35_large";
        case SDCPP_ARCH_SD35_LARGE_TURBO:  return "sd35_large_turbo";
        default:                           return "unknown";
    }
}

// Detect architecture by scanning tensor names
static sdcpp_arch detect_architecture(struct gguf_context * ctx) {
    int64_t n_tensors = gguf_get_n_tensors(ctx);

    bool has_input_blocks  = false;  // SD1.5/SDXL UNet
    bool has_joint_blocks  = false;  // SD3/SD3.5 MMDiT
    bool has_label_emb     = false;  // SDXL marker
    bool has_conditioner_1 = false;  // Dual text encoder (SDXL/SD3)
    int  max_joint_block   = -1;

    for (int64_t i = 0; i < n_tensors; i++) {
        const char * name = gguf_get_tensor_name(ctx, i);
        if (!name) continue;

        std::string tname(name);

        if (tname.find("model.diffusion_model.input_blocks.") == 0 ||
            tname.find("model.diffusion_model.output_blocks.") == 0) {
            has_input_blocks = true;
        }

        if (tname.find("model.diffusion_model.joint_blocks.") == 0) {
            has_joint_blocks = true;
            // Extract block index: model.diffusion_model.joint_blocks.N.
            int idx = -1;
            if (sscanf(name, "model.diffusion_model.joint_blocks.%d.", &idx) == 1) {
                if (idx > max_joint_block) max_joint_block = idx;
            }
        }

        if (tname.find("model.diffusion_model.label_emb.") == 0) {
            has_label_emb = true;
        }

        if (tname.find("conditioner.embedders.1.") == 0) {
            has_conditioner_1 = true;
        }
    }

    if (has_joint_blocks) {
        // SD3/SD3.5 family — distinguish by number of joint blocks
        int n_blocks = max_joint_block + 1;
        if (n_blocks >= 36) {
            // SD3.5 Large has 38 blocks
            return SDCPP_ARCH_SD35_LARGE;
        } else if (n_blocks >= 22 && has_conditioner_1) {
            // SD3/SD3.5 Medium has 24 blocks
            // SD3 Medium and SD3.5 Medium both have 24 blocks;
            // disambiguate by presence of context_block (SD3.5 has it, SD3 Medium may not)
            return SDCPP_ARCH_SD35_MEDIUM;
        } else {
            return SDCPP_ARCH_SD3_MEDIUM;
        }
    }

    if (has_input_blocks) {
        if (has_label_emb || has_conditioner_1) {
            return SDCPP_ARCH_SDXL;
        }
        return SDCPP_ARCH_SD15;
    }

    return SDCPP_ARCH_UNKNOWN;
}

//
// Map a single tensor name from sd.cpp format to llama format
//

static bool is_sd3_arch(sdcpp_arch arch) {
    return arch == SDCPP_ARCH_SD3_MEDIUM ||
           arch == SDCPP_ARCH_SD35_MEDIUM ||
           arch == SDCPP_ARCH_SD35_LARGE ||
           arch == SDCPP_ARCH_SD35_LARGE_TURBO;
}

static std::string map_tensor_name(const char * orig_name, sdcpp_arch arch) {
    std::string name(orig_name);

    // Try each known prefix
    for (const prefix_entry * pe = SDCPP_PREFIXES; pe->prefix != nullptr; pe++) {
        size_t plen = strlen(pe->prefix);
        if (name.compare(0, plen, pe->prefix) != 0) {
            continue;
        }

        const char * stripped = orig_name + plen;

        switch (pe->component) {
            case COMP_VAE:
                return apply_mapping_table(stripped, VAE_MAP);

            case COMP_DENOISER:
                if (arch == SDCPP_ARCH_SD15 || arch == SDCPP_ARCH_SDXL) {
                    return apply_mapping_table(stripped, UNET_SD15_MAP);
                } else {
                    // SD3/SD3.5 MMDiT
                    return apply_mapping_table(stripped, DIT_SD3_MAP);
                }

            case COMP_CLIP1:
                // For SD3/SD3.5: embedders.0 is CLIP-L, loader expects it as text_encoder_2
                // For SD1.5/SDXL: embedders.0 (or cond_stage_model) is CLIP-L, loader expects text_encoder
                if (is_sd3_arch(arch)) {
                    return apply_mapping_table(stripped, CLIP_MAP_TE2);
                }
                return apply_mapping_table(stripped, CLIP_MAP_TE1);

            case COMP_CLIP2:
                // For SD3/SD3.5: embedders.1 is CLIP-G — skip it (SD3 loader doesn't use CLIP-G)
                // For SDXL: embedders.1 is CLIP-G, loader expects it as text_encoder_2
                if (is_sd3_arch(arch)) {
                    return "";  // Skip CLIP-G for SD3 (not used by loader)
                }
                return apply_mapping_table(stripped, CLIP_MAP_TE2);

            case COMP_T5:
                return apply_mapping_table(stripped, T5_MAP);
        }
    }

    return "";
}

//
// T5 GGUF extraction helpers
//

// Copy all tokenizer.* KV pairs from a donor GGUF context to a destination context
static int copy_tokenizer_kv(struct gguf_context * donor, struct gguf_context * dst) {
    int64_t n_kv = gguf_get_n_kv(donor);
    int copied = 0;

    for (int64_t i = 0; i < n_kv; i++) {
        const char * key = gguf_get_key(donor, i);
        if (!key || strncmp(key, "tokenizer.", 10) != 0) {
            continue;
        }

        enum gguf_type kv_type = gguf_get_kv_type(donor, i);
        switch (kv_type) {
            case GGUF_TYPE_STRING:
                gguf_set_val_str(dst, key, gguf_get_val_str(donor, i));
                break;
            case GGUF_TYPE_UINT32:
                gguf_set_val_u32(dst, key, gguf_get_val_u32(donor, i));
                break;
            case GGUF_TYPE_INT32:
                gguf_set_val_i32(dst, key, gguf_get_val_i32(donor, i));
                break;
            case GGUF_TYPE_FLOAT32:
                gguf_set_val_f32(dst, key, gguf_get_val_f32(donor, i));
                break;
            case GGUF_TYPE_BOOL:
                gguf_set_val_bool(dst, key, gguf_get_val_bool(donor, i));
                break;
            case GGUF_TYPE_ARRAY: {
                enum gguf_type arr_type = gguf_get_arr_type(donor, i);
                size_t arr_n = gguf_get_arr_n(donor, i);
                if (arr_type == GGUF_TYPE_STRING) {
                    // String arrays (tokens list)
                    std::vector<const char *> strs(arr_n);
                    for (size_t j = 0; j < arr_n; j++) {
                        strs[j] = gguf_get_arr_str(donor, i, j);
                    }
                    gguf_set_arr_str(dst, key, strs.data(), arr_n);
                } else {
                    // Numeric arrays (scores, token_type)
                    const void * data = gguf_get_arr_data(donor, i);
                    gguf_set_arr_data(dst, key, arr_type, data, arr_n);
                }
                break;
            }
            default:
                // Skip unsupported types
                continue;
        }
        copied++;
    }
    return copied;
}

// Search for a T5 encoder GGUF file that can serve as a tokenizer donor
static std::string find_tokenizer_donor(const std::string & model_dir) {
    // Search patterns for T5 encoder GGUFs with tokenizer data
    const char * candidates[] = {
        "t5-xxl-encoder-Q8_0.gguf",
        "t5xxl.gguf",
        "t5-xxl.gguf",
        "t5-v1_1-xxl-encoder-Q8_0.gguf",
        "umt5-xxl-encoder-Q8_0.gguf",
        "t5-xxl-encoder-F16.gguf",
        "t5-xxl-encoder-Q4_K_M.gguf",
        nullptr,
    };

    for (const char ** c = candidates; *c; c++) {
        std::string p = model_dir + "/" + *c;
        std::error_code ec;
        if (fs::exists(p, ec)) {
            return p;
        }
    }

    // Also try scanning the directory for any file matching *t5*encoder*.gguf
    std::error_code ec;
    if (fs::is_directory(model_dir, ec)) {
        for (const auto & entry : fs::directory_iterator(model_dir, ec)) {
            if (ec) break;
            std::string fname = entry.path().filename().string();
            // Convert to lowercase for matching
            std::string lower = fname;
            std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
            if (lower.find("t5") != std::string::npos &&
                lower.find("encoder") != std::string::npos &&
                lower.size() > 5 && lower.substr(lower.size() - 5) == ".gguf") {
                return entry.path().string();
            }
        }
    }

    return "";
}

// Download a T5 encoder GGUF from HuggingFace to serve as tokenizer donor
// Returns path to the downloaded file, or empty string on failure
static std::string download_t5_encoder(const std::string & model_dir) {
    // Default T5 encoder URL (can be overridden via env var)
    const char * url_env = getenv("LLAMA_T5_URL");
    const char * default_url = "https://huggingface.co/city96/t5-v1_1-xxl-encoder-gguf/resolve/main/t5-v1_1-xxl-encoder-Q8_0.gguf";
    const char * url = url_env ? url_env : default_url;

    // Extract filename from URL
    std::string url_str(url);
    size_t last_slash = url_str.rfind('/');
    std::string filename = (last_slash != std::string::npos) ?
        url_str.substr(last_slash + 1) : "t5-v1_1-xxl-encoder-Q8_0.gguf";

    // Remove query params from filename (e.g., "?download=true")
    size_t qpos = filename.find('?');
    if (qpos != std::string::npos) {
        filename = filename.substr(0, qpos);
    }

    std::string output_path = model_dir + "/" + filename;

    // Check if already downloaded
    std::error_code ec;
    if (fs::exists(output_path, ec) && fs::file_size(output_path, ec) > 1024 * 1024) {
        fprintf(stderr, "%s: T5 encoder already exists: %s\n", __func__, output_path.c_str());
        return output_path;
    }

    // Check if user disabled auto-download
    const char * no_download = getenv("LLAMA_NO_DOWNLOAD");
    if (no_download && (no_download[0] == '1' || no_download[0] == 'y' || no_download[0] == 'Y')) {
        fprintf(stderr, "%s: auto-download disabled (LLAMA_NO_DOWNLOAD=%s)\n", __func__, no_download);
        return "";
    }

    fprintf(stderr, "\n%s: T5 text encoder not found locally.\n", __func__);
    fprintf(stderr, "%s: Downloading from HuggingFace: %s\n", __func__, url);
    fprintf(stderr, "%s: Saving to: %s\n", __func__, output_path.c_str());
    fprintf(stderr, "%s: (set LLAMA_NO_DOWNLOAD=1 to disable auto-download)\n\n", __func__);

    // Download using curl (most portable method)
    std::string tmp_path = output_path + ".tmp";
    std::string cmd = "curl -L --progress-bar -o '" + tmp_path + "' '" + url_str + "'";
    int ret = system(cmd.c_str());
    if (ret != 0) {
        fprintf(stderr, "%s: curl download failed (exit code %d)\n", __func__, ret);
        fs::remove(tmp_path, ec);

        // Try wget as fallback
        cmd = "wget --show-progress -O '" + tmp_path + "' '" + url_str + "'";
        ret = system(cmd.c_str());
        if (ret != 0) {
            fprintf(stderr, "%s: wget download also failed\n", __func__);
            fs::remove(tmp_path, ec);
            return "";
        }
    }

    // Verify download is reasonable size (T5 Q8_0 should be ~5GB)
    auto fsize = fs::file_size(tmp_path, ec);
    if (ec || fsize < 100 * 1024 * 1024) {  // Less than 100MB is suspicious
        fprintf(stderr, "%s: downloaded file too small (%llu bytes), likely failed\n",
                __func__, (unsigned long long)fsize);
        fs::remove(tmp_path, ec);
        return "";
    }

    // Atomic rename
    fs::rename(tmp_path, output_path, ec);
    if (ec) {
        fprintf(stderr, "%s: failed to rename %s -> %s: %s\n",
                __func__, tmp_path.c_str(), output_path.c_str(), ec.message().c_str());
        fs::remove(tmp_path, ec);
        return "";
    }

    fprintf(stderr, "%s: T5 encoder downloaded: %s (%.1f GB)\n",
            __func__, output_path.c_str(), (double)fsize / (1024.0 * 1024.0 * 1024.0));
    return output_path;
}

// Infer T5 block count from T5 tensor names (max block index + 1)
static int infer_t5_block_count(const std::vector<std::pair<std::string, struct ggml_tensor *>> & t5_tensors) {
    int max_block = -1;
    for (const auto & [name, _] : t5_tensors) {
        // Look for "enc.blk.N." pattern
        size_t pos = name.find("enc.blk.");
        if (pos != std::string::npos) {
            int idx = -1;
            if (sscanf(name.c_str() + pos, "enc.blk.%d.", &idx) == 1) {
                if (idx > max_block) max_block = idx;
            }
        }
    }
    return max_block + 1;
}

// Infer T5 embedding length from token_embd.weight tensor shape
static int infer_t5_embedding_length(const std::vector<std::pair<std::string, struct ggml_tensor *>> & t5_tensors) {
    for (const auto & [name, tensor] : t5_tensors) {
        if (name == "token_embd.weight") {
            // token_embd.weight shape: [embedding_length, vocab_size]
            return (int)tensor->ne[0];
        }
    }
    return 4096;  // T5-XXL default
}

// Infer T5 feed-forward length from ffn_gate or ffn_up weight shape
static int infer_t5_ff_length(const std::vector<std::pair<std::string, struct ggml_tensor *>> & t5_tensors) {
    for (const auto & [name, tensor] : t5_tensors) {
        if (name.find("ffn_gate.weight") != std::string::npos ||
            name.find("ffn_up.weight") != std::string::npos) {
            // ffn_gate/ffn_up shape: [d_ff, d_model]
            return (int)tensor->ne[0];
        }
    }
    return 10240;  // T5-XXL default
}

// Write collected T5 tensors to a separate GGUF file with proper t5encoder metadata
static std::string write_t5_gguf(
    const std::string & base_path,
    const std::vector<std::pair<std::string, struct ggml_tensor *>> & t5_tensors,
    const std::string & model_dir)
{
    if (t5_tensors.empty()) return "";

    std::string t5_path = base_path + ".t5.gguf";

    // Check if cached T5 GGUF already exists and is newer than source
    {
        std::error_code ec;
        if (fs::exists(t5_path, ec)) {
            auto src_time = fs::last_write_time(base_path, ec);
            if (!ec) {
                auto dst_time = fs::last_write_time(t5_path, ec);
                if (!ec && dst_time >= src_time) {
                    fprintf(stderr, "%s: using cached T5 GGUF: %s\n", __func__, t5_path.c_str());
                    return t5_path;
                }
            }
        }
    }

    // Infer T5 parameters from tensor shapes
    int block_count = infer_t5_block_count(t5_tensors);
    int embd_length = infer_t5_embedding_length(t5_tensors);
    int ff_length   = infer_t5_ff_length(t5_tensors);

    // T5-XXL: head_count = d_model / d_kv = 4096 / 64 = 64
    // d_kv is always 64 for T5 models
    int d_kv = 64;
    int head_count = embd_length / d_kv;

    fprintf(stderr, "%s: T5 params: blocks=%d embd=%d ff=%d heads=%d d_kv=%d\n",
            __func__, block_count, embd_length, ff_length, head_count, d_kv);

    // Create T5 GGUF
    struct gguf_context * t5_dst = gguf_init_empty();

    // Architecture metadata
    gguf_set_val_str(t5_dst, "general.architecture", "t5encoder");

    // Model parameters (using {arch}.* format where arch = "t5encoder")
    gguf_set_val_u32(t5_dst, "t5encoder.context_length",                    512);
    gguf_set_val_u32(t5_dst, "t5encoder.embedding_length",                  (uint32_t)embd_length);
    gguf_set_val_u32(t5_dst, "t5encoder.feed_forward_length",               (uint32_t)ff_length);
    gguf_set_val_u32(t5_dst, "t5encoder.block_count",                       (uint32_t)block_count);
    gguf_set_val_u32(t5_dst, "t5encoder.attention.head_count",              (uint32_t)head_count);
    gguf_set_val_u32(t5_dst, "t5encoder.attention.key_length",              (uint32_t)d_kv);
    gguf_set_val_u32(t5_dst, "t5encoder.attention.value_length",            (uint32_t)d_kv);
    gguf_set_val_f32(t5_dst, "t5encoder.attention.layer_norm_epsilon",      1e-6f);
    gguf_set_val_u32(t5_dst, "t5encoder.attention.relative_buckets_count",  32);
    gguf_set_val_f32(t5_dst, "t5encoder.attention.layer_norm_rms_epsilon",  1e-6f);

    // Try to copy tokenizer from a donor T5 GGUF
    bool has_tokenizer = false;
    std::string donor_path = find_tokenizer_donor(model_dir);
    if (!donor_path.empty()) {
        struct gguf_init_params donor_params = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
        struct gguf_context * donor = gguf_init_from_file(donor_path.c_str(), donor_params);
        if (donor) {
            int copied = copy_tokenizer_kv(donor, t5_dst);
            if (copied > 0) {
                fprintf(stderr, "%s: copied %d tokenizer keys from donor: %s\n",
                        __func__, copied, donor_path.c_str());
                has_tokenizer = true;
            }
            gguf_free(donor);
        }
    }

    if (!has_tokenizer) {
        // No local donor found — try downloading a T5 encoder GGUF from HuggingFace
        std::string downloaded = download_t5_encoder(model_dir);
        if (!downloaded.empty()) {
            struct gguf_init_params dl_params = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
            struct gguf_context * dl_ctx = gguf_init_from_file(downloaded.c_str(), dl_params);
            if (dl_ctx) {
                int copied = copy_tokenizer_kv(dl_ctx, t5_dst);
                if (copied > 0) {
                    fprintf(stderr, "%s: copied %d tokenizer keys from downloaded T5: %s\n",
                            __func__, copied, downloaded.c_str());
                    has_tokenizer = true;
                }
                gguf_free(dl_ctx);
            }
        }
    }

    if (!has_tokenizer) {
        // All attempts failed — use no_vocab as last resort
        gguf_set_val_str(t5_dst, "tokenizer.ggml.model", "no_vocab");
        fprintf(stderr, "%s: WARNING: No T5 tokenizer available. Text encoding won't work.\n", __func__);
        fprintf(stderr, "%s: To fix: download a T5-XXL encoder GGUF and place it in: %s\n",
                __func__, model_dir.c_str());
    }

    // Add all T5 tensors
    for (const auto & [name, tensor] : t5_tensors) {
        struct ggml_tensor tmp = *tensor;
        snprintf(tmp.name, sizeof(tmp.name), "%s", name.c_str());
        gguf_add_tensor(t5_dst, &tmp);
        gguf_set_tensor_data(t5_dst, name.c_str(), tensor->data);
    }

    // Write to temp file, then rename
    std::string tmp_path = t5_path + ".tmp";
    bool ok = gguf_write_to_file(t5_dst, tmp_path.c_str(), false);
    gguf_free(t5_dst);

    if (!ok) {
        fprintf(stderr, "%s: failed to write T5 GGUF to %s\n", __func__, tmp_path.c_str());
        std::error_code ec;
        fs::remove(tmp_path, ec);
        return "";
    }

    std::error_code ec;
    fs::rename(tmp_path, t5_path, ec);
    if (ec) {
        fprintf(stderr, "%s: failed to rename %s -> %s: %s\n",
                __func__, tmp_path.c_str(), t5_path.c_str(), ec.message().c_str());
        fs::remove(tmp_path, ec);
        return "";
    }

    fprintf(stderr, "%s: T5 GGUF written: %s (%d tensors, tokenizer=%s)\n",
            __func__, t5_path.c_str(), (int)t5_tensors.size(),
            has_tokenizer ? "yes" : "no (no_vocab)");
    return t5_path;
}

//
// Public API
//

bool llama_is_sdcpp_gguf(const char * path) {
    if (!path) return false;

    struct gguf_init_params params = {
        /*.no_alloc =*/ true,
        /*.ctx      =*/ nullptr,
    };

    struct gguf_context * ctx = gguf_init_from_file(path, params);
    if (!ctx) return false;

    // sd.cpp format has 0 KV pairs (no metadata) and tensors with known prefixes
    // Also check that it's NOT already a llama unified file
    int64_t type_key = gguf_find_key(ctx, "diffusion.type");
    if (type_key >= 0) {
        gguf_free(ctx);
        return false;  // Already llama format
    }

    int64_t n_tensors = gguf_get_n_tensors(ctx);
    bool found = false;

    for (int64_t i = 0; i < std::min(n_tensors, (int64_t)20); i++) {
        const char * name = gguf_get_tensor_name(ctx, i);
        if (!name) continue;

        std::string tname(name);
        if (tname.find("model.diffusion_model.") == 0 ||
            tname.find("first_stage_model.") == 0 ||
            tname.find("cond_stage_model.") == 0 ||
            tname.find("conditioner.") == 0 ||
            tname.find("diffusion_model.") == 0 ||
            // FLUX/SD3 sd.cpp format: tensors use bare names without model.diffusion_model prefix
            tname.find("double_blocks.") == 0 ||
            tname.find("single_blocks.") == 0 ||
            tname.find("joint_blocks.") == 0) {
            found = true;
            break;
        }
    }

    gguf_free(ctx);
    return found;
}

// Get a fallback cache path under ~/.cache/llama/ for when the source directory is not writable.
static std::string get_sdcpp_fallback_cache_path(const std::string & path) {
    const char * home = getenv("HOME");
    if (!home) {
        home = getenv("USERPROFILE");  // Windows fallback
    }
    if (!home) {
        return "";
    }

    std::string cache_dir = std::string(home) + "/.cache/llama";
    std::error_code ec;
    fs::create_directories(cache_dir, ec);
    if (ec) {
        return "";
    }

    std::string filename = fs::path(path).filename().string();
    return cache_dir + "/" + filename + ".llama.gguf";
}

std::string llama_convert_sdcpp_gguf(const std::string & path) {
    // Check for cached converted file in both possible locations
    std::string beside_source = path + ".llama.gguf";
    std::string fallback_cache = get_sdcpp_fallback_cache_path(path);

    for (const auto & candidate : {beside_source, fallback_cache}) {
        if (candidate.empty()) continue;
        std::error_code ec;
        if (fs::exists(candidate, ec)) {
            auto src_time = fs::last_write_time(path, ec);
            if (!ec) {
                auto dst_time = fs::last_write_time(candidate, ec);
                if (!ec && dst_time >= src_time) {
                    fprintf(stderr, "%s: using cached converted file: %s\n", __func__, candidate.c_str());
                    return candidate;
                }
            }
        }
    }

    // Determine where to write: try beside source first, then fallback cache
    std::string cache_path = beside_source;

    fprintf(stderr,"%s: converting sd.cpp format GGUF to llama format...\n", __func__);
    fprintf(stderr,"%s: source: %s\n", __func__, path.c_str());

    // Load source GGUF with all tensor data
    struct ggml_context * ggml_ctx = nullptr;
    struct gguf_init_params load_params = {
        /*.no_alloc =*/ false,
        /*.ctx      =*/ &ggml_ctx,
    };

    struct gguf_context * src = gguf_init_from_file(path.c_str(), load_params);
    if (!src) {
        fprintf(stderr,"%s: failed to open source GGUF: %s\n", __func__, path.c_str());
        return "";
    }

    if (!ggml_ctx) {
        fprintf(stderr,"%s: failed to create ggml context for tensor data\n", __func__);
        gguf_free(src);
        return "";
    }

    // Detect architecture
    sdcpp_arch arch = detect_architecture(src);
    if (arch == SDCPP_ARCH_UNKNOWN) {
        fprintf(stderr,"%s: could not detect architecture from tensor names\n", __func__);
        gguf_free(src);
        ggml_free(ggml_ctx);
        return "";
    }

    const char * type_str = sdcpp_arch_to_diffusion_type(arch);
    fprintf(stderr,"%s: detected architecture: %s\n", __func__, type_str);

    // Create output GGUF context
    struct gguf_context * dst = gguf_init_empty();

    // Set required metadata
    gguf_set_val_str(dst, "diffusion.type", type_str);
    gguf_set_val_str(dst, "general.architecture", "diffusion");

    // Copy file_type metadata if present in source
    int64_t ftype_key = gguf_find_key(src, "general.file_type");
    if (ftype_key >= 0) {
        uint32_t ftype = gguf_get_val_u32(src, ftype_key);
        gguf_set_val_u32(dst, "general.file_type", ftype);
    }

    // Map and add tensors
    // T5 tensors go to a separate GGUF (different architecture: t5encoder)
    int64_t n_tensors = gguf_get_n_tensors(src);
    int mapped_count = 0;
    int t5_count = 0;
    int skipped_count = 0;
    bool has_vae = false;
    bool has_unet = false;
    bool has_dit = false;
    bool has_text_encoder = false;
    bool has_text_encoder_2 = false;

    // T5 tensors collected separately for writing to a separate GGUF
    std::vector<std::pair<std::string, struct ggml_tensor *>> t5_tensors;

    // T5 prefix for detecting T5 component
    static const char * T5_PREFIX = "conditioner.embedders.2.model.";
    size_t t5_prefix_len = strlen(T5_PREFIX);

    for (int64_t i = 0; i < n_tensors; i++) {
        const char * orig_name = gguf_get_tensor_name(src, i);
        if (!orig_name) {
            continue;
        }

        struct ggml_tensor * tensor = ggml_get_tensor(ggml_ctx, orig_name);
        if (!tensor) {
            fprintf(stderr, "%s: tensor '%s' not found in ggml context, skipping\n", __func__, orig_name);
            skipped_count++;
            continue;
        }

        std::string new_name = map_tensor_name(orig_name, arch);
        if (new_name.empty()) {
            fprintf(stderr, "%s: no mapping for tensor '%s', skipping\n", __func__, orig_name);
            skipped_count++;
            continue;
        }

        // T5 tensors go to a separate GGUF (they use llama.cpp naming, not diffusion.*)
        std::string orig_str(orig_name);
        if (orig_str.compare(0, t5_prefix_len, T5_PREFIX) == 0) {
            t5_tensors.emplace_back(new_name, tensor);
            t5_count++;
            continue;
        }

        // Track which components are present in the main diffusion GGUF
        if (new_name.rfind("diffusion.vae.", 0) == 0) {
            has_vae = true;
        } else if (new_name.rfind("diffusion.unet.", 0) == 0) {
            has_unet = true;
        } else if (new_name.rfind("diffusion.dit.", 0) == 0) {
            has_dit = true;
        } else if (new_name.rfind("diffusion.text_encoder_2.", 0) == 0) {
            has_text_encoder_2 = true;
        } else if (new_name.rfind("diffusion.text_encoder.", 0) == 0) {
            has_text_encoder = true;
        }

        // Create a shallow copy with the new name
        struct ggml_tensor tmp = *tensor;
        snprintf(tmp.name, sizeof(tmp.name), "%s", new_name.c_str());

        gguf_add_tensor(dst, &tmp);
        gguf_set_tensor_data(dst, new_name.c_str(), tensor->data);
        mapped_count++;
    }

    fprintf(stderr, "%s: mapped %d diffusion tensors + %d T5 tensors, skipped %d\n",
            __func__, mapped_count, t5_count, skipped_count);

    // Write component metadata so loaders can quickly detect what's in the file
    // T5 is written to a separate GGUF (tracked via has_t5, NOT has_text_encoder)
    bool has_t5 = !t5_tensors.empty();
    gguf_set_val_bool(dst, "diffusion.has_vae", has_vae);
    gguf_set_val_bool(dst, "diffusion.has_unet", has_unet);
    gguf_set_val_bool(dst, "diffusion.has_dit", has_dit);
    gguf_set_val_bool(dst, "diffusion.has_text_encoder", has_text_encoder);
    gguf_set_val_bool(dst, "diffusion.has_text_encoder_2", has_text_encoder_2);
    gguf_set_val_bool(dst, "diffusion.has_t5", has_t5);
    fprintf(stderr, "%s: components: vae=%d unet=%d dit=%d te=%d te2=%d t5=%d\n",
            __func__, has_vae, has_unet, has_dit, has_text_encoder, has_text_encoder_2, has_t5);

    // Copy CLIP tokenizer data from source GGUF (vocab, merges, scores, etc.)
    // sd.cpp unified GGUFs often embed the CLIP tokenizer as tokenizer.ggml.* keys
    if (has_text_encoder || has_text_encoder_2) {
        int tok_copied = copy_tokenizer_kv(src, dst);
        if (tok_copied > 0) {
            fprintf(stderr, "%s: copied %d tokenizer KV pairs from source GGUF\n", __func__, tok_copied);
        } else {
            fprintf(stderr, "%s: WARNING: no tokenizer data found in source GGUF — CLIP tokenizer will need external vocab.json + merges.txt\n", __func__);
        }
    }

    if (mapped_count == 0) {
        fprintf(stderr,"%s: no tensors were mapped — conversion failed\n", __func__);
        gguf_free(dst);
        gguf_free(src);
        ggml_free(ggml_ctx);
        return "";
    }

    // Write main diffusion GGUF to a temp file, then rename for atomicity
    // Try beside source first, fall back to ~/.cache/llama/ if not writable
    std::string tmp_path = cache_path + ".tmp";
    bool ok = gguf_write_to_file(dst, tmp_path.c_str(), false);

    if (!ok && !fallback_cache.empty() && cache_path != fallback_cache) {
        // Source directory not writable, try fallback cache
        fprintf(stderr, "%s: source dir not writable, trying cache dir: %s\n", __func__, fallback_cache.c_str());
        cache_path = fallback_cache;
        tmp_path = cache_path + ".tmp";
        ok = gguf_write_to_file(dst, tmp_path.c_str(), false);
    }

    gguf_free(dst);

    if (!ok) {
        fprintf(stderr, "%s: failed to write converted GGUF to %s\n", __func__, tmp_path.c_str());
        std::error_code ec;
        fs::remove(tmp_path, ec);
        gguf_free(src);
        ggml_free(ggml_ctx);
        return "";
    }

    // Atomic rename of main GGUF
    {
        std::error_code ec;
        fs::rename(tmp_path, cache_path, ec);
        if (ec) {
            fprintf(stderr, "%s: failed to rename %s -> %s: %s\n", __func__,
                    tmp_path.c_str(), cache_path.c_str(), ec.message().c_str());
            fs::remove(tmp_path, ec);
            gguf_free(src);
            ggml_free(ggml_ctx);
            return "";
        }
    }

    fprintf(stderr, "%s: diffusion GGUF complete: %s\n", __func__, cache_path.c_str());

    // Write T5 tensors to a separate GGUF (must happen before freeing ggml_ctx)
    if (!t5_tensors.empty()) {
        std::string model_dir = fs::path(cache_path).parent_path().string();
        std::string t5_path = write_t5_gguf(path, t5_tensors, model_dir);
        if (!t5_path.empty()) {
            fprintf(stderr, "%s: T5 encoder extracted to: %s\n", __func__, t5_path.c_str());
        } else {
            fprintf(stderr, "%s: WARNING: Failed to write T5 GGUF\n", __func__);
        }
    }

    gguf_free(src);
    ggml_free(ggml_ctx);

    return cache_path;
}
