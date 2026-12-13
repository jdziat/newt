#pragma once

#include "tensor-map.h"

#include <string>
#include <vector>

// Architecture detection configuration.
struct ArchConfig {
    ModelArch arch        = ModelArch::UNKNOWN;
    ModelComponent component = ModelComponent::FULL;

    // Model parameters (auto-detected or from defaults)
    int hidden_size   = 0;
    int depth         = 0;
    int depth_single  = 0;
    int num_heads     = 0;
    int head_dim      = 0;
    int patch_size    = 0;
    int in_channels   = 0;
    int out_channels  = 0;
    int context_dim   = 0;
    int num_kv_heads  = 0;
    int latent_channels = 0;
    int model_channels  = 0;
    int num_layers      = 0;  // text encoder layers
    int adm_in_channels = 0;
    int encoder_hid_dim = 0;

    float scaling_factor = 0.0f;
    float shift_factor   = 0.0f;

    std::string prediction_type = "epsilon";
    std::string dit_type;
    std::string vae_type;
    std::string model_name;
};

// Detect the architecture from tensor names in a safetensors file.
// Uses unique tensor name fingerprints to identify the model type.
ArchConfig detect_architecture(const std::vector<std::string> & tensor_names);

// Fill in default configuration values for a given architecture and component.
void apply_default_config(ArchConfig & config);

// Filter tensor names to only include those for the specified component.
std::vector<std::string> filter_tensors(
    const std::vector<std::string> & tensor_names,
    ModelComponent component,
    ModelArch arch);
