#include "arch-detect.h"

#include <algorithm>
#include <cstdio>
#include <string>

// ---- helpers ----

static bool has_tensor_containing(const std::vector<std::string> & names, const std::string & substr) {
    for (const auto & n : names) {
        if (n.find(substr) != std::string::npos) return true;
    }
    return false;
}

static bool has_tensor_exact(const std::vector<std::string> & names, const std::string & exact) {
    for (const auto & n : names) {
        if (n == exact) return true;
    }
    return false;
}

static int count_tensors_containing(const std::vector<std::string> & names,
                                     const std::string & a, const std::string & b) {
    int count = 0;
    for (const auto & n : names) {
        if (n.find(a) != std::string::npos && n.find(b) != std::string::npos) count++;
    }
    return count;
}

static int count_tensors_containing(const std::vector<std::string> & names,
                                     const std::string & a, const std::string & b,
                                     const std::string & exclude) {
    int count = 0;
    for (const auto & n : names) {
        if (n.find(a) != std::string::npos && n.find(b) != std::string::npos &&
            n.find(exclude) == std::string::npos) count++;
    }
    return count;
}

// ---- detect_architecture ----

ArchConfig detect_architecture(const std::vector<std::string> & tensor_names) {
    ArchConfig config;

    // Strip known prefixes for detection (model.diffusion_model., first_stage_model., etc.)
    std::vector<std::string> names;
    names.reserve(tensor_names.size());
    for (const auto & tn : tensor_names) {
        names.push_back(TensorMapper::strip_prefix(tn));
    }

    // ---- VAE detection ----
    bool has_vae = has_tensor_containing(names, "encoder") && has_tensor_containing(names, "conv_in");

    // DC-AE (Sana VAE)
    if (has_tensor_containing(names, "decoder.project_in")) {
        config.arch = ModelArch::SANA;
        config.vae_type = "dcae";
        config.latent_channels = 32;
        config.scaling_factor = 0.41407f;
    }

    // ---- U-Net detection ----
    bool has_unet = has_tensor_containing(names, "input_blocks");

    // ---- DiT detection (most-unique fingerprints first) ----

    // HunyuanVideo: unique token refiner
    bool has_token_refiner = (has_tensor_containing(names, "individual_token_refiner") ||
                              has_tensor_containing(names, "context_embedder.token_refiner"));
    if (has_token_refiner) {
        config.arch = ModelArch::HUNYUAN_VIDEO;
        config.prediction_type = "flow";
        config.dit_type = "hunyuan_video";

        int dc = count_tensors_containing(names, "double_blocks.", ".img_attn.qkv.weight");
        if (dc == 0) dc = count_tensors_containing(names, "transformer_blocks.", ".attn.to_q.weight",
                                                     "single_transformer_blocks");
        int sc = count_tensors_containing(names, "single_blocks.", ".linear1.weight");
        if (sc == 0) sc = count_tensors_containing(names, "single_transformer_blocks.", ".attn.to_q.weight");
        if (dc > 0) config.depth = dc;
        if (sc > 0) config.depth_single = sc;
    }

    // Lumina2: unique time_caption_embed
    if (has_tensor_containing(names, "time_caption_embed.")) {
        config.arch = ModelArch::LUMINA2;
        config.prediction_type = "flow";
        config.dit_type = "lumina2";
        int lc = count_tensors_containing(names, "layers.", ".norm1.linear.weight");
        if (lc > 0) config.depth = lc;
    }

    // Mochi: unique pos_frequencies
    if (has_tensor_containing(names, "pos_frequencies")) {
        config.arch = ModelArch::MOCHI;
        config.prediction_type = "flow";
        config.dit_type = "mochi";
        int bc = count_tensors_containing(names, "transformer_blocks.", ".attn1.to_q.weight");
        if (bc == 0) {
            bc = 0;
            for (const auto & n : names) {
                if (n.find(".mod_x.weight") != std::string::npos && n.substr(0, 7) == "blocks.") bc++;
            }
        }
        if (bc > 0) config.depth = bc;
    }

    // Qwen-Image: transformer_blocks with img_mod and txt_norm
    if (has_tensor_containing(names, "transformer_blocks.0.img_mod.1.weight") &&
        has_tensor_containing(names, "txt_norm.weight")) {
        config.arch = ModelArch::QWEN_IMAGE;
        config.prediction_type = "flow";
        config.dit_type = "qwen_image";
        int bc = count_tensors_containing(names, "transformer_blocks.", ".attn.to_q.weight");
        if (bc > 0) config.depth = bc;
    }

    // Chroma: FLUX-like with distilled_guidance_layer
    if (has_tensor_containing(names, "distilled_guidance_layer.in_proj.weight")) {
        config.arch = ModelArch::CHROMA;
        config.prediction_type = "flow";
        config.dit_type = "chroma";
        int dc = count_tensors_containing(names, "double_blocks.", ".img_attn.qkv.weight");
        int sc = count_tensors_containing(names, "single_blocks.", ".linear1.weight");
        if (dc == 0) dc = count_tensors_containing(names, "transformer_blocks.", ".attn.to_q.weight",
                                                     "single_transformer_blocks");
        if (sc == 0) sc = count_tensors_containing(names, "single_transformer_blocks.", ".attn.to_q.weight");
        if (dc > 0) config.depth = dc;
        if (sc > 0) config.depth_single = sc;
    }

    // Z-Image: x_embedder + t_embedder.mlp + adaLN_modulation
    bool has_z_adaln = (has_tensor_containing(names, "layers.0.adaLN_modulation") ||
                        has_tensor_containing(names, "layers.0.adaln_modulation"));
    if (has_tensor_containing(names, "x_embedder") &&
        has_tensor_containing(names, "t_embedder.mlp.0.weight") &&
        has_z_adaln) {
        config.arch = ModelArch::Z_IMAGE;
        config.prediction_type = "flow";
        config.dit_type = "z_image";
        int lc = 0;
        for (const auto & n : names) {
            if ((n.find(".adaLN_modulation.") != std::string::npos ||
                 n.find(".adaln_modulation.") != std::string::npos) &&
                n.find("layers.") != std::string::npos &&
                n.find(".0.weight") != std::string::npos) lc++;
        }
        if (lc > 0) config.depth = lc;
    }

    // Sana: GLUMBConv FFN is unique
    if (has_tensor_containing(names, "transformer_blocks.0.ff.conv_inverted.weight")) {
        config.arch = ModelArch::SANA;
        config.prediction_type = "flow";
        config.dit_type = "sana";
        int bc = count_tensors_containing(names, "transformer_blocks.", ".scale_shift_table");
        if (bc > 0) config.depth = bc;
    }

    // AuraFlow: unique joint_transformer_blocks
    if (has_tensor_containing(names, "joint_transformer_blocks.")) {
        config.arch = ModelArch::AURAFLOW;
        config.prediction_type = "flow";
        config.dit_type = "auraflow";
    }

    // LTX-Video: adaln_single + caption_projection + proj_in. Must be checked
    // before the broader PixArt test below, which also matches on adaln_single.
    if (config.arch == ModelArch::UNKNOWN &&
        has_tensor_containing(names, "adaln_single") &&
        has_tensor_containing(names, "proj_in")) {
        config.arch = ModelArch::LTX_VIDEO;
        config.prediction_type = "flow";
        config.dit_type = "ltx_video";
    }

    // PixArt-Sigma: adaln_single + scale_shift_table (but NOT Sana which also has scale_shift_table)
    if (config.arch == ModelArch::UNKNOWN &&
        has_tensor_containing(names, "adaln_single")) {
        config.arch = ModelArch::PIXART;
        config.prediction_type = "epsilon";
        config.dit_type = "pixart_sigma";
        int bc = count_tensors_containing(names, "transformer_blocks.", ".scale_shift_table");
        if (bc > 0) config.depth = bc;
    }

    // HunyuanDiT: blocks with time_extra_emb
    if (config.arch == ModelArch::UNKNOWN &&
        has_tensor_containing(names, "time_extra_emb")) {
        config.arch = ModelArch::HUNYUAN_DIT;
        config.prediction_type = "v";
        config.dit_type = "hunyuan_dit";
    }


    // Wan DiT: blocks with cross_attn
    if (config.arch == ModelArch::UNKNOWN &&
        has_tensor_containing(names, "blocks") && has_tensor_containing(names, "cross_attn")) {
        // Determine if MoE variant
        if (has_tensor_containing(names, "experts")) {
            config.arch = ModelArch::WAN_MOE;
        } else {
            config.arch = ModelArch::WAN;
        }
        config.prediction_type = "flow";
        int bc = count_tensors_containing(names, "blocks.", ".self_attn.q.weight");
        if (bc == 0) bc = count_tensors_containing(names, "blocks.", ".self_attn.q_proj.weight");
        if (bc > 0) config.depth = bc;
    }

    // FLUX: double_blocks + single_blocks (but not HunyuanVideo or Chroma which were caught above)
    bool has_double_blocks = has_tensor_containing(names, "double_blocks");
    bool has_single_transformer = has_tensor_containing(names, "single_transformer_blocks");
    if (config.arch == ModelArch::UNKNOWN && (has_double_blocks || has_single_transformer)) {
        config.arch = ModelArch::FLUX;
        config.prediction_type = "flow";
        if (has_double_blocks) {
            config.depth = count_tensors_containing(names, "double_blocks.", ".img_attn.qkv.weight");
        } else {
            config.depth = count_tensors_containing(names, "transformer_blocks.", ".attn.to_q.weight",
                                                     "single_transformer_blocks");
        }
    }

    // CogVideoX: transformer_blocks + patch_embed + norm_final (unique combo)
    if (config.arch == ModelArch::UNKNOWN &&
        has_tensor_containing(names, "transformer_blocks.") &&
        has_tensor_containing(names, "patch_embed.proj") &&
        has_tensor_containing(names, "norm_final")) {
        config.arch = ModelArch::COGVIDEO;
        config.prediction_type = "flow";
        config.dit_type = "cogvideo";
        int bc = count_tensors_containing(names, "transformer_blocks.", ".norm1.");
        if (bc > 0) config.depth = bc;
    }

    // SD3: transformer_blocks or joint_blocks (without single_blocks/double_blocks)
    if (config.arch == ModelArch::UNKNOWN &&
        (has_tensor_containing(names, "transformer_blocks") ||
         has_tensor_containing(names, "joint_blocks"))) {
        config.arch = ModelArch::SD3;
        config.prediction_type = "flow";
        int bc = count_tensors_containing(names, "transformer_blocks.", ".attn.to_q.weight");
        if (bc == 0) bc = count_tensors_containing(names, "joint_blocks.", ".x_block.attn.proj.weight");
        if (bc > 0) config.depth = bc;
    }

    // SVD: spatial_res_block + temporal_res_block (unique to UNetSpatioTemporalConditionModel)
    if (config.arch == ModelArch::UNKNOWN &&
        has_tensor_containing(names, "spatial_res_block") &&
        has_tensor_containing(names, "temporal_res_block")) {
        config.arch = ModelArch::SVD;
        config.prediction_type = "v";
    }

    // OpenSora STDiT: blocks with attn_temp and t_block_temp (unique temporal attention tensors)
    if (config.arch == ModelArch::UNKNOWN &&
        has_tensor_containing(names, "attn_temp") &&
        has_tensor_containing(names, "t_block_temp")) {
        config.arch = ModelArch::OPENSORA;
        config.prediction_type = "flow";
        config.dit_type = "opensora";
        int bc = count_tensors_containing(names, "blocks.", ".attn_temp.");
        if (bc > 0) config.depth = bc;
    }

    // Latte: temporal_transformer_blocks (unique temporal DiT blocks)
    if (config.arch == ModelArch::UNKNOWN &&
        has_tensor_containing(names, "temporal_transformer_blocks")) {
        config.arch = ModelArch::LATTE;
        config.prediction_type = "epsilon";
        config.dit_type = "latte";
        int bc = count_tensors_containing(names, "transformer_blocks.", ".norm1.");
        if (bc > 0) config.depth = bc;
    }

    // ModelScope T2V: UNet with temp_convs or temp_attentions (unique temporal layers)
    if (config.arch == ModelArch::UNKNOWN && has_unet &&
        (has_tensor_containing(names, "temp_convs") ||
         has_tensor_containing(names, "temp_attentions"))) {
        config.arch = ModelArch::MODELSCOPE;
        config.prediction_type = "epsilon";
    }

    // Stable Cascade: clf + down_downscalers (unique to WuerstchenDiffNeXt)
    if (config.arch == ModelArch::UNKNOWN &&
        has_tensor_containing(names, "clf") &&
        has_tensor_containing(names, "down_downscalers")) {
        config.arch = ModelArch::CASCADE;
        config.prediction_type = "epsilon";
    }

    // Kandinsky 3: resnets_in + add_time_condition (unique Kandinsky UNet structure)
    if (config.arch == ModelArch::UNKNOWN &&
        has_tensor_containing(names, "resnets_in") &&
        has_tensor_containing(names, "add_time_condition")) {
        config.arch = ModelArch::KANDINSKY3;
        config.prediction_type = "epsilon";
    }

    // DeepFloyd IF: pixel-space UNet with input_blocks (in_channels=3 or 6 in conv_in)
    // Detected after other UNet types since it shares input_blocks pattern but lacks VAE
    if (config.arch == ModelArch::UNKNOWN && has_unet && !has_vae &&
        has_tensor_containing(names, "input_blocks.0.0.weight")) {
        // DeepFloyd IF is pixel-space (no VAE), differentiated by absence of VAE tensors
        config.arch = ModelArch::DEEPFLOYD_IF;
        config.prediction_type = "epsilon";
    }

    // U-Net architectures (SD1.5, SD2.0, SDXL, Kolors)
    if (config.arch == ModelArch::UNKNOWN && has_unet) {
        // Kolors has encoder_hid_proj or encoder_hid_dim
        if (has_tensor_containing(names, "encoder_hid_proj")) {
            config.arch = ModelArch::KOLORS;
        } else {
            // Distinguish SD1.5 vs SDXL by checking for label_emb (SDXL has it)
            if (has_tensor_containing(names, "label_emb")) {
                config.arch = ModelArch::SDXL;
            } else {
                config.arch = ModelArch::SD15;
            }
        }
    }

    // VAE-only detection for common VAE variants
    if (config.arch == ModelArch::UNKNOWN && has_vae) {
        // Default to SD1.5 VAE (most common)
        config.arch = ModelArch::SD15;
    }

    // Text encoder only
    if (config.arch == ModelArch::UNKNOWN &&
        has_tensor_containing(names, "text_model.encoder.layers")) {
        config.arch = ModelArch::SD15;  // CLIP text encoder
    }

    // Determine component type
    bool has_svd = (config.arch == ModelArch::SVD);
    bool has_dit = (config.dit_type.size() > 0) ||
                   has_tensor_containing(names, "double_blocks") ||
                   has_tensor_containing(names, "single_blocks") ||
                   (has_tensor_containing(names, "blocks") && has_tensor_containing(names, "cross_attn")) ||
                   has_tensor_containing(names, "transformer_blocks");
    bool has_te = has_tensor_containing(names, "text_model.encoder.layers");

    // Cascade and Kandinsky3 use non-standard UNet tensor layouts
    bool has_unet_any = has_unet ||
                        config.arch == ModelArch::CASCADE ||
                        config.arch == ModelArch::KANDINSKY3;

    if (has_vae && (has_unet_any || has_dit || has_svd) && has_te) {
        config.component = ModelComponent::FULL;
    } else if (has_vae && !has_unet_any && !has_dit && !has_svd && !has_te) {
        config.component = ModelComponent::VAE;
    } else if ((has_unet_any || has_svd) && !has_vae && !has_te) {
        config.component = ModelComponent::UNET;
    } else if (has_dit && !has_vae && !has_te) {
        config.component = ModelComponent::DIT;
    } else if (has_te && !has_vae && !has_unet_any && !has_dit) {
        config.component = ModelComponent::TEXT_ENCODER;
    }

    return config;
}

// ---- apply_default_config ----

void apply_default_config(ArchConfig & config) {
    // Model display names
    switch (config.arch) {
        case ModelArch::SD15:          config.model_name = "Stable Diffusion 1.5"; break;
        case ModelArch::SDXL:          config.model_name = "Stable Diffusion XL"; break;
        case ModelArch::FLUX:          config.model_name = "FLUX.1"; break;
        case ModelArch::SD3:           config.model_name = "Stable Diffusion 3"; break;
        case ModelArch::WAN:           config.model_name = "Wan 2.1/2.2"; break;
        case ModelArch::WAN_MOE:       config.model_name = "Wan 2.2 MoE"; break;
        case ModelArch::PIXART:        config.model_name = "PixArt-Sigma"; break;
        case ModelArch::HUNYUAN_VIDEO: config.model_name = "HunyuanVideo 1.0"; break;
        case ModelArch::HUNYUAN_DIT:   config.model_name = "Hunyuan-DiT"; break;
        case ModelArch::LTX_VIDEO:     config.model_name = "LTX-Video"; break;
        case ModelArch::LUMINA2:       config.model_name = "Lumina-Image 2.0"; break;
        case ModelArch::MOCHI:         config.model_name = "Mochi"; break;
        case ModelArch::QWEN_IMAGE:    config.model_name = "Qwen-Image"; break;
        case ModelArch::CHROMA:        config.model_name = "Chroma"; break;
        case ModelArch::Z_IMAGE:       config.model_name = "Z-Image"; break;
        case ModelArch::SANA:          config.model_name = "Sana"; break;
        case ModelArch::AURAFLOW:      config.model_name = "AuraFlow"; break;
        case ModelArch::KOLORS:        config.model_name = "Kolors"; break;
        case ModelArch::SD20:          config.model_name = "Stable Diffusion 2.0/2.1"; break;
        case ModelArch::SVD:           config.model_name = "Stable Video Diffusion"; break;
        case ModelArch::COGVIDEO:        config.model_name = "CogVideoX"; break;
        case ModelArch::SD35_MEDIUM:     config.model_name = "Stable Diffusion 3.5 Medium"; break;
        case ModelArch::SD35_LARGE:      config.model_name = "Stable Diffusion 3.5 Large"; break;
        case ModelArch::SD35_LARGE_TURBO:config.model_name = "Stable Diffusion 3.5 Large Turbo"; break;
        case ModelArch::SDXL_TURBO:      config.model_name = "SDXL Turbo"; break;
        case ModelArch::SDXL_LIGHTNING:   config.model_name = "SDXL Lightning"; break;
        case ModelArch::PIXART_ALPHA:    config.model_name = "PixArt-Alpha"; break;
        case ModelArch::PLAYGROUND_V25:  config.model_name = "Playground v2.5"; break;
        case ModelArch::OPENSORA:        config.model_name = "OpenSora"; break;
        case ModelArch::LATTE:           config.model_name = "Latte"; break;
        case ModelArch::MODELSCOPE:      config.model_name = "ModelScope T2V"; break;
        case ModelArch::CASCADE:         config.model_name = "Stable Cascade"; break;
        case ModelArch::DEEPFLOYD_IF:    config.model_name = "DeepFloyd IF"; break;
        case ModelArch::KANDINSKY3:      config.model_name = "Kandinsky 3"; break;
        case ModelArch::UNKNOWN:         config.model_name = "Unknown"; break;
    }

    // VAE defaults
    switch (config.arch) {
        case ModelArch::SD15:
        case ModelArch::SD20:
            if (config.latent_channels == 0) config.latent_channels = 4;
            if (config.scaling_factor == 0.0f) config.scaling_factor = 0.18215f;
            break;
        case ModelArch::SVD:
            if (config.latent_channels == 0) config.latent_channels = 4;
            if (config.scaling_factor == 0.0f) config.scaling_factor = 0.18215f;
            break;
        case ModelArch::SDXL:
        case ModelArch::SDXL_TURBO:
        case ModelArch::SDXL_LIGHTNING:
        case ModelArch::PLAYGROUND_V25:
        case ModelArch::PIXART:
        case ModelArch::PIXART_ALPHA:
        case ModelArch::HUNYUAN_DIT:
        case ModelArch::KOLORS:
            if (config.latent_channels == 0) config.latent_channels = 4;
            if (config.scaling_factor == 0.0f) config.scaling_factor = 0.13025f;
            break;
        case ModelArch::FLUX:
        case ModelArch::LUMINA2:
        case ModelArch::CHROMA:
            if (config.latent_channels == 0) config.latent_channels = 16;
            if (config.scaling_factor == 0.0f) config.scaling_factor = 0.3611f;
            if (config.shift_factor == 0.0f) config.shift_factor = 0.1159f;
            break;
        case ModelArch::SD3:
        case ModelArch::SD35_MEDIUM:
        case ModelArch::SD35_LARGE:
        case ModelArch::SD35_LARGE_TURBO:
            if (config.latent_channels == 0) config.latent_channels = 16;
            if (config.scaling_factor == 0.0f) config.scaling_factor = 1.5305f;
            if (config.shift_factor == 0.0f) config.shift_factor = 0.0609f;
            break;
        case ModelArch::SANA:
            if (config.latent_channels == 0) config.latent_channels = 32;
            if (config.scaling_factor == 0.0f) config.scaling_factor = 0.41407f;
            break;
        case ModelArch::LTX_VIDEO:
            if (config.latent_channels == 0) config.latent_channels = 128;
            if (config.scaling_factor == 0.0f) config.scaling_factor = 1.0f;
            break;
        case ModelArch::OPENSORA:
        case ModelArch::LATTE:
        case ModelArch::MODELSCOPE:
            if (config.latent_channels == 0) config.latent_channels = 4;
            if (config.scaling_factor == 0.0f) config.scaling_factor = 0.18215f;
            break;
        case ModelArch::CASCADE:
            if (config.latent_channels == 0) config.latent_channels = 16;
            if (config.scaling_factor == 0.0f) config.scaling_factor = 1.0f;
            break;
        case ModelArch::DEEPFLOYD_IF:
            // Pixel-space model (no VAE)
            break;
        case ModelArch::KANDINSKY3:
            if (config.latent_channels == 0) config.latent_channels = 4;
            if (config.scaling_factor == 0.0f) config.scaling_factor = 0.18215f;
            break;
        default:
            break;
    }

    // U-Net defaults
    switch (config.arch) {
        case ModelArch::SD15:
            if (config.in_channels == 0) config.in_channels = 4;
            if (config.out_channels == 0) config.out_channels = 4;
            if (config.model_channels == 0) config.model_channels = 320;
            if (config.context_dim == 0) config.context_dim = 768;
            break;
        case ModelArch::SDXL:
        case ModelArch::SDXL_TURBO:
        case ModelArch::SDXL_LIGHTNING:
        case ModelArch::PLAYGROUND_V25:
            if (config.in_channels == 0) config.in_channels = 4;
            if (config.out_channels == 0) config.out_channels = 4;
            if (config.model_channels == 0) config.model_channels = 320;
            if (config.context_dim == 0) config.context_dim = 2048;
            break;
        case ModelArch::SD20:
            if (config.in_channels == 0) config.in_channels = 4;
            if (config.out_channels == 0) config.out_channels = 4;
            if (config.model_channels == 0) config.model_channels = 320;
            if (config.context_dim == 0) config.context_dim = 1024;
            if (config.head_dim == 0) config.head_dim = 64;
            if (config.prediction_type.empty()) config.prediction_type = "v";
            break;
        case ModelArch::SVD:
            if (config.in_channels == 0) config.in_channels = 8;
            if (config.out_channels == 0) config.out_channels = 4;
            if (config.model_channels == 0) config.model_channels = 320;
            if (config.context_dim == 0) config.context_dim = 1024;
            if (config.num_heads == 0) config.num_heads = 20;
            break;
        case ModelArch::KOLORS:
            if (config.in_channels == 0) config.in_channels = 4;
            if (config.out_channels == 0) config.out_channels = 4;
            if (config.model_channels == 0) config.model_channels = 320;
            if (config.context_dim == 0) config.context_dim = 2048;
            if (config.adm_in_channels == 0) config.adm_in_channels = 5632;
            if (config.encoder_hid_dim == 0) config.encoder_hid_dim = 4096;
            break;
        case ModelArch::MODELSCOPE:
            if (config.in_channels == 0) config.in_channels = 4;
            if (config.out_channels == 0) config.out_channels = 4;
            if (config.model_channels == 0) config.model_channels = 320;
            if (config.context_dim == 0) config.context_dim = 1024;
            break;
        case ModelArch::CASCADE:
            if (config.in_channels == 0) config.in_channels = 16;
            if (config.out_channels == 0) config.out_channels = 16;
            if (config.model_channels == 0) config.model_channels = 2048;
            break;
        case ModelArch::DEEPFLOYD_IF:
            if (config.in_channels == 0) config.in_channels = 3;
            if (config.out_channels == 0) config.out_channels = 3;
            if (config.model_channels == 0) config.model_channels = 512;
            if (config.context_dim == 0) config.context_dim = 4096;
            break;
        case ModelArch::KANDINSKY3:
            if (config.in_channels == 0) config.in_channels = 4;
            if (config.out_channels == 0) config.out_channels = 4;
            if (config.model_channels == 0) config.model_channels = 384;
            if (config.context_dim == 0) config.context_dim = 4096;
            break;
        default:
            break;
    }

    // DiT defaults
    switch (config.arch) {
        case ModelArch::FLUX:
            if (config.hidden_size == 0) config.hidden_size = 3072;
            if (config.depth == 0) config.depth = 19;
            if (config.num_heads == 0) config.num_heads = 24;
            if (config.patch_size == 0) config.patch_size = 2;
            break;
        case ModelArch::SD3:
            if (config.hidden_size == 0) config.hidden_size = 1536;
            if (config.depth == 0) config.depth = 24;
            if (config.num_heads == 0) config.num_heads = 24;
            if (config.patch_size == 0) config.patch_size = 2;
            break;
        case ModelArch::SD35_MEDIUM:
            if (config.hidden_size == 0) config.hidden_size = 1536;
            if (config.depth == 0) config.depth = 24;
            if (config.num_heads == 0) config.num_heads = 24;
            if (config.patch_size == 0) config.patch_size = 2;
            if (config.dit_type.empty()) config.dit_type = "sd35_medium";
            if (config.prediction_type.empty()) config.prediction_type = "flow";
            break;
        case ModelArch::SD35_LARGE:
            if (config.hidden_size == 0) config.hidden_size = 2048;
            if (config.depth == 0) config.depth = 38;
            if (config.num_heads == 0) config.num_heads = 24;
            if (config.patch_size == 0) config.patch_size = 2;
            if (config.dit_type.empty()) config.dit_type = "sd35_large";
            if (config.prediction_type.empty()) config.prediction_type = "flow";
            break;
        case ModelArch::SD35_LARGE_TURBO:
            if (config.hidden_size == 0) config.hidden_size = 2048;
            if (config.depth == 0) config.depth = 38;
            if (config.num_heads == 0) config.num_heads = 24;
            if (config.patch_size == 0) config.patch_size = 2;
            if (config.dit_type.empty()) config.dit_type = "sd35_large_turbo";
            if (config.prediction_type.empty()) config.prediction_type = "flow";
            break;
        case ModelArch::WAN:
        case ModelArch::WAN_MOE:
            if (config.hidden_size == 0) config.hidden_size = 5120;
            if (config.depth == 0) config.depth = 40;
            if (config.num_heads == 0) config.num_heads = 40;
            if (config.patch_size == 0) config.patch_size = 2;
            if (config.context_dim == 0) config.context_dim = 4096;
            break;
        case ModelArch::PIXART:
            if (config.hidden_size == 0) config.hidden_size = 1152;
            if (config.depth == 0) config.depth = 28;
            if (config.num_heads == 0) config.num_heads = 16;
            if (config.patch_size == 0) config.patch_size = 2;
            if (config.context_dim == 0) config.context_dim = 4096;
            break;
        case ModelArch::PIXART_ALPHA:
            if (config.hidden_size == 0) config.hidden_size = 1152;
            if (config.depth == 0) config.depth = 28;
            if (config.num_heads == 0) config.num_heads = 16;
            if (config.patch_size == 0) config.patch_size = 2;
            if (config.context_dim == 0) config.context_dim = 4096;
            if (config.dit_type.empty()) config.dit_type = "pixart_alpha";
            if (config.prediction_type.empty()) config.prediction_type = "epsilon";
            break;
        case ModelArch::HUNYUAN_VIDEO:
            if (config.hidden_size == 0) config.hidden_size = 3072;
            if (config.depth == 0) config.depth = 20;
            if (config.depth_single == 0) config.depth_single = 40;
            if (config.num_heads == 0) config.num_heads = 24;
            if (config.patch_size == 0) config.patch_size = 2;
            if (config.context_dim == 0) config.context_dim = 4096;
            break;
        case ModelArch::HUNYUAN_DIT:
            if (config.hidden_size == 0) config.hidden_size = 1408;
            if (config.depth == 0) config.depth = 40;
            if (config.num_heads == 0) config.num_heads = 16;
            if (config.head_dim == 0) config.head_dim = 88;
            if (config.patch_size == 0) config.patch_size = 2;
            if (config.context_dim == 0) config.context_dim = 1024;
            if (config.out_channels == 0) config.out_channels = 8;
            break;
        case ModelArch::LTX_VIDEO:
            if (config.hidden_size == 0) config.hidden_size = 2048;
            if (config.depth == 0) config.depth = 28;
            if (config.num_heads == 0) config.num_heads = 32;
            if (config.head_dim == 0) config.head_dim = 64;
            if (config.patch_size == 0) config.patch_size = 1;
            if (config.context_dim == 0) config.context_dim = 4096;
            if (config.in_channels == 0) config.in_channels = 128;
            if (config.out_channels == 0) config.out_channels = 128;
            break;
        case ModelArch::LUMINA2:
            if (config.hidden_size == 0) config.hidden_size = 2304;
            if (config.depth == 0) config.depth = 26;
            if (config.num_heads == 0) config.num_heads = 24;
            if (config.head_dim == 0) config.head_dim = 96;
            if (config.patch_size == 0) config.patch_size = 2;
            if (config.context_dim == 0) config.context_dim = 2304;
            if (config.num_kv_heads == 0) config.num_kv_heads = 8;
            break;
        case ModelArch::MOCHI:
            if (config.hidden_size == 0) config.hidden_size = 3072;
            if (config.depth == 0) config.depth = 48;
            if (config.num_heads == 0) config.num_heads = 24;
            if (config.head_dim == 0) config.head_dim = 128;
            if (config.patch_size == 0) config.patch_size = 2;
            if (config.context_dim == 0) config.context_dim = 4096;
            if (config.in_channels == 0) config.in_channels = 12;
            if (config.out_channels == 0) config.out_channels = 12;
            break;
        case ModelArch::QWEN_IMAGE:
            if (config.hidden_size == 0) config.hidden_size = 3072;
            if (config.depth == 0) config.depth = 60;
            if (config.num_heads == 0) config.num_heads = 24;
            if (config.head_dim == 0) config.head_dim = 128;
            if (config.patch_size == 0) config.patch_size = 2;
            if (config.in_channels == 0) config.in_channels = 16;
            break;
        case ModelArch::CHROMA:
            if (config.hidden_size == 0) config.hidden_size = 3072;
            if (config.depth == 0) config.depth = 19;
            if (config.depth_single == 0) config.depth_single = 38;
            if (config.num_heads == 0) config.num_heads = 24;
            if (config.head_dim == 0) config.head_dim = 128;
            if (config.patch_size == 0) config.patch_size = 2;
            if (config.in_channels == 0) config.in_channels = 16;
            break;
        case ModelArch::Z_IMAGE:
            if (config.hidden_size == 0) config.hidden_size = 3840;
            if (config.depth == 0) config.depth = 30;
            if (config.num_heads == 0) config.num_heads = 30;
            if (config.head_dim == 0) config.head_dim = 128;
            if (config.patch_size == 0) config.patch_size = 2;
            if (config.in_channels == 0) config.in_channels = 16;
            break;
        case ModelArch::SANA:
            if (config.hidden_size == 0) config.hidden_size = 2240;
            if (config.depth == 0) config.depth = 20;
            if (config.num_heads == 0) config.num_heads = 20;
            if (config.head_dim == 0) config.head_dim = 112;
            if (config.patch_size == 0) config.patch_size = 1;
            if (config.context_dim == 0) config.context_dim = 2048;
            if (config.in_channels == 0) config.in_channels = 32;
            break;
        case ModelArch::AURAFLOW:
            if (config.hidden_size == 0) config.hidden_size = 3072;
            if (config.depth == 0) config.depth = 4;
            if (config.depth_single == 0) config.depth_single = 32;
            if (config.num_heads == 0) config.num_heads = 24;
            if (config.head_dim == 0) config.head_dim = 128;
            if (config.patch_size == 0) config.patch_size = 2;
            if (config.in_channels == 0) config.in_channels = 4;
            break;
        case ModelArch::COGVIDEO:
            if (config.hidden_size == 0) config.hidden_size = 3072;
            if (config.depth == 0) config.depth = 42;
            if (config.num_heads == 0) config.num_heads = 48;
            if (config.head_dim == 0) config.head_dim = 64;
            if (config.patch_size == 0) config.patch_size = 2;
            if (config.in_channels == 0) config.in_channels = 16;
            if (config.out_channels == 0) config.out_channels = 16;
            if (config.context_dim == 0) config.context_dim = 4096;
            break;
        case ModelArch::OPENSORA:
            if (config.hidden_size == 0) config.hidden_size = 1152;
            if (config.depth == 0) config.depth = 28;
            if (config.num_heads == 0) config.num_heads = 16;
            if (config.patch_size == 0) config.patch_size = 2;
            if (config.in_channels == 0) config.in_channels = 4;
            if (config.context_dim == 0) config.context_dim = 4096;
            break;
        case ModelArch::LATTE:
            if (config.hidden_size == 0) config.hidden_size = 1152;
            if (config.depth == 0) config.depth = 28;
            if (config.num_heads == 0) config.num_heads = 16;
            if (config.patch_size == 0) config.patch_size = 2;
            if (config.in_channels == 0) config.in_channels = 4;
            if (config.context_dim == 0) config.context_dim = 4096;
            break;
        default:
            break;
    }

    // Text encoder defaults
    switch (config.arch) {
        case ModelArch::SD15:
            if (config.num_layers == 0) config.num_layers = 12;
            break;
        case ModelArch::SDXL:
        case ModelArch::SDXL_TURBO:
        case ModelArch::SDXL_LIGHTNING:
        case ModelArch::PLAYGROUND_V25:
            if (config.num_layers == 0) config.num_layers = 32;
            break;
        case ModelArch::MODELSCOPE:
            // CLIP text encoder (OpenCLIP ViT-H/14)
            if (config.num_layers == 0) config.num_layers = 24;
            break;
        case ModelArch::CASCADE:
            // CLIP text encoder
            if (config.num_layers == 0) config.num_layers = 32;
            break;
        case ModelArch::KANDINSKY3:
            // Flan-UL2 text encoder (loaded separately via T5 path)
            break;
        case ModelArch::OPENSORA:
        case ModelArch::LATTE:
        case ModelArch::DEEPFLOYD_IF:
            // T5 text encoder (loaded separately)
            break;
        default:
            break;
    }
}

// ---- filter_tensors ----

static bool tensor_matches_component(const std::string & name, ModelComponent comp, ModelArch arch) {
    switch (comp) {
        case ModelComponent::VAE:
            return (name.find("encoder") != std::string::npos ||
                    name.find("decoder") != std::string::npos ||
                    name.find("quant_conv") != std::string::npos ||
                    name.find("post_quant_conv") != std::string::npos);

        case ModelComponent::UNET:
            if (arch == ModelArch::SVD)
                return (name.find("down_blocks") != std::string::npos ||
                        name.find("mid_block") != std::string::npos ||
                        name.find("up_blocks") != std::string::npos ||
                        name.find("conv_in") != std::string::npos ||
                        name.find("conv_out") != std::string::npos ||
                        name.find("conv_norm_out") != std::string::npos ||
                        name.find("time_embedding") != std::string::npos ||
                        name.find("add_embedding") != std::string::npos);
            if (arch == ModelArch::MODELSCOPE)
                return (name.find("input_blocks") != std::string::npos ||
                        name.find("middle_block") != std::string::npos ||
                        name.find("output_blocks") != std::string::npos ||
                        name.find("time_embed") != std::string::npos ||
                        name.find("out.") != std::string::npos ||
                        name.find("temp_convs") != std::string::npos ||
                        name.find("temp_attentions") != std::string::npos);
            if (arch == ModelArch::CASCADE)
                return (name.find("down_blocks") != std::string::npos ||
                        name.find("up_blocks") != std::string::npos ||
                        name.find("down_downscalers") != std::string::npos ||
                        name.find("up_upscalers") != std::string::npos ||
                        name.find("clf") != std::string::npos ||
                        name.find("embedding") != std::string::npos ||
                        name.find("effnet_mapper") != std::string::npos ||
                        name.find("seq_norm") != std::string::npos);
            if (arch == ModelArch::DEEPFLOYD_IF)
                return (name.find("input_blocks") != std::string::npos ||
                        name.find("middle_block") != std::string::npos ||
                        name.find("output_blocks") != std::string::npos ||
                        name.find("time_embed") != std::string::npos ||
                        name.find("out.") != std::string::npos ||
                        name.find("label_emb") != std::string::npos);
            if (arch == ModelArch::KANDINSKY3)
                return (name.find("resnets_in") != std::string::npos ||
                        name.find("resnets_out") != std::string::npos ||
                        name.find("attentions") != std::string::npos ||
                        name.find("add_time_condition") != std::string::npos ||
                        name.find("down_samples") != std::string::npos ||
                        name.find("up_samples") != std::string::npos ||
                        name.find("out_layer") != std::string::npos);
            return (name.find("input_blocks") != std::string::npos ||
                    name.find("middle_block") != std::string::npos ||
                    name.find("output_blocks") != std::string::npos ||
                    name.find("time_embed") != std::string::npos ||
                    name.find("out.") != std::string::npos);

        case ModelComponent::DIT: {
            // Architecture-specific DiT tensor filtering
            switch (arch) {
                case ModelArch::FLUX:
                    return (name.find("double_blocks") != std::string::npos ||
                            name.find("single_blocks") != std::string::npos ||
                            name.find("x_embedder") != std::string::npos ||
                            name.find("time_in") != std::string::npos ||
                            name.find("vector_in") != std::string::npos ||
                            name.find("guidance_in") != std::string::npos ||
                            name.find("txt_in") != std::string::npos ||
                            name.find("final_layer") != std::string::npos ||
                            name.find("transformer_blocks") != std::string::npos ||
                            name.find("single_transformer_blocks") != std::string::npos ||
                            name.find("context_embedder") != std::string::npos ||
                            name.find("proj_out") != std::string::npos);
                case ModelArch::SD3:
                case ModelArch::SD35_MEDIUM:
                case ModelArch::SD35_LARGE:
                case ModelArch::SD35_LARGE_TURBO:
                    return (name.find("transformer_blocks") != std::string::npos ||
                            name.find("pos_embed") != std::string::npos ||
                            name.find("time_text_embed") != std::string::npos ||
                            name.find("context_embedder") != std::string::npos ||
                            name.find("norm_out") != std::string::npos ||
                            name.find("proj_out") != std::string::npos ||
                            name.find("joint_blocks") != std::string::npos ||
                            name.find("final_layer") != std::string::npos ||
                            name.find("t_embedder") != std::string::npos ||
                            name.find("y_embedder") != std::string::npos ||
                            name.find("x_embedder") != std::string::npos);
                case ModelArch::WAN:
                case ModelArch::WAN_MOE:
                    return (name.find("blocks.") != std::string::npos ||
                            name.find("time_embedding") != std::string::npos ||
                            name.find("time_projection") != std::string::npos ||
                            name.find("patch_embedding") != std::string::npos ||
                            name.find("text_embedding") != std::string::npos ||
                            name.find("head.") != std::string::npos ||
                            name.find("final_layer") != std::string::npos);
                case ModelArch::PIXART:
                case ModelArch::PIXART_ALPHA:
                    return (name.find("adaln_single") != std::string::npos ||
                            name.find("caption_projection") != std::string::npos ||
                            name.find("pos_embed") != std::string::npos ||
                            name.find("transformer_blocks") != std::string::npos ||
                            name.find("norm_out") != std::string::npos ||
                            name.find("proj_out") != std::string::npos ||
                            name.find("scale_shift_table") != std::string::npos);
                case ModelArch::HUNYUAN_VIDEO:
                    return (name.find("double_blocks") != std::string::npos ||
                            name.find("single_blocks") != std::string::npos ||
                            name.find("img_in") != std::string::npos ||
                            name.find("txt_in") != std::string::npos ||
                            name.find("time_in") != std::string::npos ||
                            name.find("vector_in") != std::string::npos ||
                            name.find("guidance_in") != std::string::npos ||
                            name.find("final_layer") != std::string::npos ||
                            name.find("individual_token_refiner") != std::string::npos ||
                            name.find("transformer_blocks") != std::string::npos ||
                            name.find("single_transformer_blocks") != std::string::npos ||
                            name.find("x_embedder") != std::string::npos ||
                            name.find("context_embedder") != std::string::npos ||
                            name.find("time_text_embed") != std::string::npos ||
                            name.find("norm_out") != std::string::npos ||
                            name.find("proj_out") != std::string::npos);
                case ModelArch::HUNYUAN_DIT:
                    return (name.find("blocks.") != std::string::npos ||
                            name.find("time_extra_emb") != std::string::npos ||
                            name.find("mlp_t5") != std::string::npos ||
                            name.find("text_embedding_padding") != std::string::npos ||
                            name.find("pooler.") != std::string::npos ||
                            name.find("extra_embedder") != std::string::npos ||
                            name.find("x_embedder") != std::string::npos ||
                            name.find("final_layer") != std::string::npos);
                case ModelArch::LTX_VIDEO:
                    return (name.find("adaln_single") != std::string::npos ||
                            name.find("caption_projection") != std::string::npos ||
                            name.find("proj_in") != std::string::npos ||
                            name.find("proj_out") != std::string::npos ||
                            name.find("transformer_blocks") != std::string::npos ||
                            name.find("norm_out") != std::string::npos);
                case ModelArch::LUMINA2:
                    return (name.find("time_caption_embed") != std::string::npos ||
                            name.find("x_embedder") != std::string::npos ||
                            name.find("context_refiner") != std::string::npos ||
                            name.find("noise_refiner") != std::string::npos ||
                            name.find("layers.") != std::string::npos ||
                            name.find("norm_out") != std::string::npos);
                case ModelArch::MOCHI:
                    return (name.find("blocks.") != std::string::npos ||
                            name.find("t_embedder") != std::string::npos ||
                            name.find("x_embedder") != std::string::npos ||
                            name.find("t5_y_embedder") != std::string::npos ||
                            name.find("t5_yproj") != std::string::npos ||
                            name.find("pos_frequencies") != std::string::npos ||
                            name.find("final_layer") != std::string::npos ||
                            name.find("transformer_blocks") != std::string::npos ||
                            name.find("time_embed.") != std::string::npos ||
                            name.find("patch_embed.") != std::string::npos ||
                            name.find("norm_out") != std::string::npos ||
                            name.find("proj_out") != std::string::npos);
                case ModelArch::QWEN_IMAGE:
                    return (name.find("transformer_blocks") != std::string::npos ||
                            name.find("img_in") != std::string::npos ||
                            name.find("txt_in") != std::string::npos ||
                            name.find("time_text_embed") != std::string::npos ||
                            name.find("txt_norm") != std::string::npos ||
                            name.find("proj_out") != std::string::npos ||
                            name.find("norm_out") != std::string::npos);
                case ModelArch::CHROMA:
                    return (name.find("double_blocks") != std::string::npos ||
                            name.find("single_blocks") != std::string::npos ||
                            name.find("x_embedder") != std::string::npos ||
                            name.find("time_in") != std::string::npos ||
                            name.find("vector_in") != std::string::npos ||
                            name.find("guidance_in") != std::string::npos ||
                            name.find("txt_in") != std::string::npos ||
                            name.find("final_layer") != std::string::npos ||
                            name.find("distilled_guidance_layer") != std::string::npos ||
                            name.find("transformer_blocks") != std::string::npos ||
                            name.find("single_transformer_blocks") != std::string::npos ||
                            name.find("context_embedder") != std::string::npos ||
                            name.find("proj_out") != std::string::npos);
                case ModelArch::Z_IMAGE:
                    return (name.find("layers.") != std::string::npos ||
                            name.find("noise_refiner") != std::string::npos ||
                            name.find("context_refiner") != std::string::npos ||
                            name.find("x_embedder") != std::string::npos ||
                            name.find("all_x_embedder") != std::string::npos ||
                            name.find("t_embedder") != std::string::npos ||
                            name.find("cap_embedder") != std::string::npos ||
                            name.find("cap_pad_token") != std::string::npos ||
                            name.find("x_pad_token") != std::string::npos ||
                            name.find("final_layer") != std::string::npos ||
                            name.find("all_final_layer") != std::string::npos);
                case ModelArch::SANA:
                    return (name.find("patch_embed") != std::string::npos ||
                            name.find("caption_projection") != std::string::npos ||
                            name.find("caption_norm") != std::string::npos ||
                            name.find("time_embed") != std::string::npos ||
                            name.find("scale_shift_table") != std::string::npos ||
                            name.find("proj_out") != std::string::npos ||
                            name.find("transformer_blocks") != std::string::npos);
                case ModelArch::AURAFLOW:
                    return (name.find("joint_transformer_blocks") != std::string::npos ||
                            name.find("single_transformer_blocks") != std::string::npos ||
                            name.find("pos_embed") != std::string::npos ||
                            name.find("proj.") != std::string::npos ||
                            name.find("register_tokens") != std::string::npos ||
                            name.find("context_embedder") != std::string::npos ||
                            name.find("time_step_proj") != std::string::npos ||
                            name.find("time_step_embed") != std::string::npos ||
                            name.find("norm_out") != std::string::npos ||
                            name.find("proj_out") != std::string::npos);
                case ModelArch::COGVIDEO:
                    return (name.find("transformer_blocks") != std::string::npos ||
                            name.find("patch_embed") != std::string::npos ||
                            name.find("time_embedding") != std::string::npos ||
                            name.find("norm_final") != std::string::npos ||
                            name.find("norm_out") != std::string::npos ||
                            name.find("proj_out") != std::string::npos ||
                            name.find("ofs_embedding") != std::string::npos ||
                            name.find("ofs_proj") != std::string::npos);
                case ModelArch::OPENSORA:
                    return (name.find("blocks.") != std::string::npos ||
                            name.find("x_embedder") != std::string::npos ||
                            name.find("t_embedder") != std::string::npos ||
                            name.find("t_block") != std::string::npos ||
                            name.find("t_block_temp") != std::string::npos ||
                            name.find("y_embedder") != std::string::npos ||
                            name.find("final_layer") != std::string::npos ||
                            name.find("attn_temp") != std::string::npos ||
                            name.find("pos_embed") != std::string::npos);
                case ModelArch::LATTE:
                    return (name.find("transformer_blocks") != std::string::npos ||
                            name.find("temporal_transformer_blocks") != std::string::npos ||
                            name.find("proj_out") != std::string::npos ||
                            name.find("norm_out") != std::string::npos ||
                            name.find("adaln_single") != std::string::npos ||
                            name.find("caption_projection") != std::string::npos ||
                            name.find("pos_embed") != std::string::npos);
                default:
                    return false;
            }
        }

        case ModelComponent::TEXT_ENCODER:
            return (name.find("text_model") != std::string::npos ||
                    name.find("text_projection") != std::string::npos);

        case ModelComponent::FULL:
            return true;

        default:
            return false;
    }
}

std::vector<std::string> filter_tensors(
    const std::vector<std::string> & tensor_names,
    ModelComponent component,
    ModelArch arch)
{
    std::vector<std::string> filtered;
    for (const auto & name : tensor_names) {
        std::string stripped = TensorMapper::strip_prefix(name);
        if (tensor_matches_component(stripped, component, arch)) {
            filtered.push_back(name);
        }
    }
    return filtered;
}
