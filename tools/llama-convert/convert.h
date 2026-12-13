#pragma once

#include "arch-detect.h"
#include "safetensors.h"
#include "tensor-map.h"

#include <string>
#include <vector>

// Output quantization types.
enum class OutputType {
    F32,
    F16,
    BF16,
    Q8_0,
    Q4_K,
    Q5_K,
    Q6_K,
};

OutputType parse_output_type(const std::string & s);
const char * output_type_name(OutputType t);

// Convert a diffusion model component from safetensors to GGUF.
// Returns 0 on success, non-zero on error.
int convert_diffusion(
    const std::string & input_path,
    const std::string & output_path,
    ModelComponent component,
    ModelArch arch,         // UNKNOWN = auto-detect
    OutputType out_type,
    bool verbose);

// Convert a LoRA safetensors file to GGUF.
int convert_lora(
    const std::string & input_path,
    const std::string & output_path,
    OutputType out_type,
    bool verbose);

// Convert a ControlNet safetensors file to GGUF.
int convert_controlnet(
    const std::string & input_path,
    const std::string & output_path,
    OutputType out_type,
    bool verbose);

// Convert an AnimateDiff motion module safetensors file to GGUF.
int convert_animatediff(
    const std::string & input_path,
    const std::string & output_path,
    OutputType out_type,
    bool verbose);
