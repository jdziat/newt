#pragma once

#include <string>
#include <vector>

// Segment-based tensor name pattern matching.
//
// Patterns are sequences of segments separated by ".":
//   "encoder"   -> literal match
//   "{D}"       -> match a numeric segment (captured)
//   "{S}"       -> match everything remaining (captured, must be last)
//   "{*}"       -> match any single segment (captured)
//
// Replacement templates use {0}, {1}, ... for captured values.
//
// Example:
//   pattern:     ["encoder", "down", "{D}", "block", "{D}", "norm1", "{S}"]
//   replacement: "diffusion.vae.encoder.down.{0}.block.{1}.norm1.{2}"
//   input:       "encoder.down.2.block.0.norm1.weight"
//   output:      "diffusion.vae.encoder.down.2.block.0.norm1.weight"

enum class ModelArch {
    SD15,
    SDXL,
    FLUX,
    SD3,
    WAN,
    WAN_MOE,
    PIXART,
    HUNYUAN_VIDEO,
    HUNYUAN_DIT,
    LTX_VIDEO,
    LUMINA2,
    MOCHI,
    QWEN_IMAGE,
    CHROMA,
    Z_IMAGE,
    SANA,
    AURAFLOW,
    KOLORS,
    SD20,
    SVD,
    COGVIDEO,
    SD35_MEDIUM,
    SD35_LARGE,
    SD35_LARGE_TURBO,
    SDXL_TURBO,
    SDXL_LIGHTNING,
    PIXART_ALPHA,
    PLAYGROUND_V25,
    OPENSORA,
    LATTE,
    MODELSCOPE,
    CASCADE,
    DEEPFLOYD_IF,
    KANDINSKY3,
    UNKNOWN,
};

enum class ModelComponent {
    VAE,
    UNET,
    DIT,
    TEXT_ENCODER,
    LORA,
    CONTROLNET,
    ANIMATEDIFF,
    FULL,
};

const char * model_arch_name(ModelArch arch);
const char * model_component_name(ModelComponent comp);
ModelArch    parse_model_arch(const std::string & s);
ModelComponent parse_model_component(const std::string & s);

// A single tensor name mapping rule.
struct TensorMapRule {
    std::vector<std::string> pattern;     // segments to match
    std::string              replacement; // template with {0}, {1}, ...

    // Try to match input name. On success, writes mapped name to `output` and returns true.
    bool match(const std::string & input, std::string & output) const;
};

// Convenience: build a rule from pattern string and replacement string.
// Pattern uses "." as separator, "{D}", "{S}", "{*}" as captures.
TensorMapRule make_rule(const std::string & pattern, const std::string & replacement);

// A collection of rules for a specific component/architecture pair.
class TensorMapper {
public:
    TensorMapper() = default;

    void add_rule(const std::string & pattern, const std::string & replacement);
    void add_rule(TensorMapRule && rule);

    // Try all rules in order. Returns mapped name, or empty string if no match.
    std::string map(const std::string & name) const;

    size_t n_rules() const { return rules_.size(); }

    // Known prefixes to strip before matching (e.g., "model.diffusion_model.").
    static std::string strip_prefix(const std::string & name);

private:
    std::vector<TensorMapRule> rules_;
};

// Build mappers for each component type.
TensorMapper build_vae_encoder_mapper();
TensorMapper build_vae_decoder_mapper();
TensorMapper build_vae_dcae_mapper();  // Deep Compression AE (Sana)
TensorMapper build_unet_sd15_mapper();
TensorMapper build_unet_kolors_mapper();
TensorMapper build_dit_flux_mapper();
TensorMapper build_dit_sd3_mapper();
TensorMapper build_dit_wan_mapper();
TensorMapper build_dit_pixart_mapper();
TensorMapper build_dit_hunyuan_video_mapper();
TensorMapper build_dit_hunyuan_dit_mapper();
TensorMapper build_dit_ltx_video_mapper();
TensorMapper build_dit_lumina2_mapper();
TensorMapper build_dit_mochi_mapper();
TensorMapper build_dit_qwen_image_mapper();
TensorMapper build_dit_chroma_mapper();
TensorMapper build_dit_z_image_mapper();
TensorMapper build_dit_sana_mapper();
TensorMapper build_dit_auraflow_mapper();
TensorMapper build_dit_cogvideo_mapper();
TensorMapper build_dit_opensora_mapper();
TensorMapper build_dit_latte_mapper();
TensorMapper build_svd_unet_mapper();
TensorMapper build_unet_modelscope_mapper();
TensorMapper build_unet_cascade_c_mapper();
TensorMapper build_unet_cascade_b_mapper();
TensorMapper build_unet_if_mapper();
TensorMapper build_unet_kandinsky3_mapper();
TensorMapper build_vae_cascade_a_mapper();
TensorMapper build_vae_movq_mapper();
TensorMapper build_text_encoder_clip_mapper();
TensorMapper build_lora_mapper(ModelArch arch);
TensorMapper build_controlnet_mapper();
TensorMapper build_animatediff_mapper();

// Get the appropriate mapper(s) for a component + architecture.
// Returns a vector because some components need multiple mappers
// (e.g., VAE = encoder + decoder + quant_conv).
std::vector<TensorMapper> get_mappers(ModelComponent component, ModelArch arch);
