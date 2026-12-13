#pragma once

// Internal (not public API) declaration of Wan companion-component discovery.
//
// Wan models are multi-file: the DiT GGUF is only one third of what generation
// needs — a Wan 3D causal VAE and a UMT5-XXL text encoder sit beside it in the
// same directory. The image pipeline (llama-diffusion.cpp) has always
// discovered them by convention filename; the video pipeline
// (llama-video-diffusion.cpp) needs the identical search, against the
// identical filename lists, because provisioning installs against those same
// conventions.
//
// This header exists so both pipelines call ONE implementation. A second copy
// of the pattern lists would drift from provisioning the first time a new
// quantization or filename is added, and the failure mode is silent: the
// sidecar is on disk, discovery misses it, and generation dies at VAE decode.
//
// Defined in llama-diffusion.cpp.

#include <string>

// Wan model components discovered from a DiT model path
struct wan_components {
    std::string dit_path;
    std::string dit_2_path;  // Second DiT expert for Wan 2.2 MoE
    std::string vae_path;
    std::string t5_path;
    bool has_dit;
    bool has_dit_2;
    bool has_vae;
    bool has_t5;
};

// Discover Wan companion components (VAE + UMT5-XXL, and the second MoE expert
// if present) in the directory holding `dit_path`. Pure filesystem probing —
// no GGUF is opened and no weights are loaded.
wan_components discover_wan_components(const std::string & dit_path);
