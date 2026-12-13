#include "tensor-map.h"

#include <algorithm>
#include <cctype>
#include <sstream>

// ---- enum helpers ----

const char * model_arch_name(ModelArch arch) {
    switch (arch) {
        case ModelArch::SD15:          return "sd15";
        case ModelArch::SDXL:          return "sdxl";
        case ModelArch::FLUX:          return "flux";
        case ModelArch::SD3:           return "sd3";
        case ModelArch::WAN:           return "wan";
        case ModelArch::WAN_MOE:       return "wan_moe";
        case ModelArch::PIXART:        return "pixart_sigma";
        case ModelArch::HUNYUAN_VIDEO: return "hunyuan_video";
        case ModelArch::HUNYUAN_DIT:   return "hunyuan_dit";
        case ModelArch::LTX_VIDEO:     return "ltx_video";
        case ModelArch::LUMINA2:       return "lumina2";
        case ModelArch::MOCHI:         return "mochi";
        case ModelArch::QWEN_IMAGE:    return "qwen_image";
        case ModelArch::CHROMA:        return "chroma";
        case ModelArch::Z_IMAGE:       return "z_image";
        case ModelArch::SANA:          return "sana";
        case ModelArch::AURAFLOW:      return "auraflow";
        case ModelArch::KOLORS:        return "kolors";
        case ModelArch::SD20:          return "sd20";
        case ModelArch::SVD:           return "svd";
        case ModelArch::COGVIDEO:        return "cogvideo";
        case ModelArch::SD35_MEDIUM:     return "sd35_medium";
        case ModelArch::SD35_LARGE:      return "sd35_large";
        case ModelArch::SD35_LARGE_TURBO:return "sd35_large_turbo";
        case ModelArch::SDXL_TURBO:      return "sdxl_turbo";
        case ModelArch::SDXL_LIGHTNING:   return "sdxl_lightning";
        case ModelArch::PIXART_ALPHA:    return "pixart_alpha";
        case ModelArch::PLAYGROUND_V25:  return "playground_v25";
        case ModelArch::OPENSORA:        return "opensora";
        case ModelArch::LATTE:           return "latte";
        case ModelArch::MODELSCOPE:      return "modelscope";
        case ModelArch::CASCADE:         return "cascade";
        case ModelArch::DEEPFLOYD_IF:    return "deepfloyd_if";
        case ModelArch::KANDINSKY3:      return "kandinsky3";
        case ModelArch::UNKNOWN:         return "unknown";
    }
    return "unknown";
}

const char * model_component_name(ModelComponent comp) {
    switch (comp) {
        case ModelComponent::VAE:           return "vae";
        case ModelComponent::UNET:          return "unet";
        case ModelComponent::DIT:           return "dit";
        case ModelComponent::TEXT_ENCODER:   return "text_encoder";
        case ModelComponent::LORA:          return "lora";
        case ModelComponent::CONTROLNET:    return "controlnet";
        case ModelComponent::ANIMATEDIFF:   return "animatediff";
        case ModelComponent::FULL:          return "full";
    }
    return "unknown";
}

ModelArch parse_model_arch(const std::string & s) {
    if (s == "sd15" || s == "sd1.5")    return ModelArch::SD15;
    if (s == "sdxl")                     return ModelArch::SDXL;
    if (s == "flux")                     return ModelArch::FLUX;
    if (s == "sd3")                      return ModelArch::SD3;
    if (s == "wan")                      return ModelArch::WAN;
    if (s == "wan_moe")                  return ModelArch::WAN_MOE;
    if (s == "pixart" || s == "pixart_sigma") return ModelArch::PIXART;
    if (s == "hunyuan_video")            return ModelArch::HUNYUAN_VIDEO;
    if (s == "hunyuan_dit")              return ModelArch::HUNYUAN_DIT;
    if (s == "ltx_video")                return ModelArch::LTX_VIDEO;
    if (s == "lumina2")                  return ModelArch::LUMINA2;
    if (s == "mochi")                    return ModelArch::MOCHI;
    if (s == "qwen_image")               return ModelArch::QWEN_IMAGE;
    if (s == "chroma")                   return ModelArch::CHROMA;
    if (s == "z_image")                  return ModelArch::Z_IMAGE;
    if (s == "sana")                     return ModelArch::SANA;
    if (s == "auraflow")                 return ModelArch::AURAFLOW;
    if (s == "kolors")                   return ModelArch::KOLORS;
    if (s == "sd20" || s == "sd2.0" || s == "sd2.1") return ModelArch::SD20;
    if (s == "svd")                      return ModelArch::SVD;
    if (s == "cogvideo" || s == "cogvideox") return ModelArch::COGVIDEO;
    if (s == "sd35_medium" || s == "sd3.5_medium") return ModelArch::SD35_MEDIUM;
    if (s == "sd35_large" || s == "sd3.5_large") return ModelArch::SD35_LARGE;
    if (s == "sd35_large_turbo" || s == "sd3.5_large_turbo") return ModelArch::SD35_LARGE_TURBO;
    if (s == "sdxl_turbo") return ModelArch::SDXL_TURBO;
    if (s == "sdxl_lightning") return ModelArch::SDXL_LIGHTNING;
    if (s == "pixart_alpha" || s == "pixart-alpha") return ModelArch::PIXART_ALPHA;
    if (s == "playground_v25" || s == "playground_v2.5") return ModelArch::PLAYGROUND_V25;
    if (s == "opensora" || s == "open_sora") return ModelArch::OPENSORA;
    if (s == "latte") return ModelArch::LATTE;
    if (s == "modelscope" || s == "modelscope_t2v") return ModelArch::MODELSCOPE;
    if (s == "cascade" || s == "stable_cascade" || s == "wuerstchen") return ModelArch::CASCADE;
    if (s == "deepfloyd_if" || s == "deepfloyd" || s == "if") return ModelArch::DEEPFLOYD_IF;
    if (s == "kandinsky3" || s == "kandinsky_3" || s == "kandinsky") return ModelArch::KANDINSKY3;
    return ModelArch::UNKNOWN;
}

ModelComponent parse_model_component(const std::string & s) {
    if (s == "vae")           return ModelComponent::VAE;
    if (s == "unet")          return ModelComponent::UNET;
    if (s == "dit")           return ModelComponent::DIT;
    if (s == "text_encoder")  return ModelComponent::TEXT_ENCODER;
    if (s == "lora")          return ModelComponent::LORA;
    if (s == "controlnet")    return ModelComponent::CONTROLNET;
    if (s == "animatediff")   return ModelComponent::ANIMATEDIFF;
    if (s == "full")          return ModelComponent::FULL;
    return ModelComponent::FULL;
}

// ---- segment splitting ----

static void split_by_dot(const std::string & s, std::vector<std::string> & out) {
    out.clear();
    size_t start = 0;
    for (size_t i = 0; i <= s.size(); i++) {
        if (i == s.size() || s[i] == '.') {
            if (i > start) {
                out.push_back(s.substr(start, i - start));
            }
            start = i + 1;
        }
    }
}

static bool is_all_digits(const std::string & s) {
    if (s.empty()) return false;
    for (char c : s) {
        if (!std::isdigit(static_cast<unsigned char>(c))) return false;
    }
    return true;
}

// ---- TensorMapRule ----

bool TensorMapRule::match(const std::string & input, std::string & output) const {
    std::vector<std::string> segments;
    split_by_dot(input, segments);

    std::vector<std::string> captures;
    size_t seg_idx = 0;

    for (size_t pat_idx = 0; pat_idx < pattern.size(); pat_idx++) {
        const auto & pat = pattern[pat_idx];

        if (pat == "{D}") {
            if (seg_idx >= segments.size()) return false;
            if (!is_all_digits(segments[seg_idx])) return false;
            captures.push_back(segments[seg_idx]);
            seg_idx++;
        } else if (pat == "{S}") {
            // Capture everything remaining
            std::string suffix;
            for (size_t i = seg_idx; i < segments.size(); i++) {
                if (i > seg_idx) suffix += '.';
                suffix += segments[i];
            }
            captures.push_back(suffix);
            seg_idx = segments.size();
        } else if (pat == "{*}") {
            if (seg_idx >= segments.size()) return false;
            captures.push_back(segments[seg_idx]);
            seg_idx++;
        } else {
            // Literal match
            if (seg_idx >= segments.size()) return false;
            if (segments[seg_idx] != pat) return false;
            seg_idx++;
        }
    }

    // Must consume all segments (unless last pattern was {S})
    if (seg_idx != segments.size()) return false;

    // Build output from replacement template
    output = replacement;
    for (size_t i = 0; i < captures.size(); i++) {
        std::string placeholder = "{" + std::to_string(i) + "}";
        size_t pos;
        while ((pos = output.find(placeholder)) != std::string::npos) {
            output.replace(pos, placeholder.length(), captures[i]);
        }
    }
    return true;
}

// ---- make_rule ----

TensorMapRule make_rule(const std::string & pattern_str, const std::string & replacement) {
    TensorMapRule rule;
    rule.replacement = replacement;
    split_by_dot(pattern_str, rule.pattern);
    return rule;
}

// ---- TensorMapper ----

void TensorMapper::add_rule(const std::string & pattern_str, const std::string & replacement) {
    rules_.push_back(make_rule(pattern_str, replacement));
}

void TensorMapper::add_rule(TensorMapRule && rule) {
    rules_.push_back(std::move(rule));
}

std::string TensorMapper::map(const std::string & name) const {
    std::string stripped = strip_prefix(name);
    std::string result;
    for (const auto & rule : rules_) {
        if (rule.match(stripped, result)) {
            return result;
        }
    }
    return "";
}

// Known prefixes to strip (e.g., ComfyUI checkpoint prefixes).
static const std::vector<std::string> KNOWN_PREFIXES = {
    "model.diffusion_model.",
    "first_stage_model.",
    "cond_stage_model.",
    "conditioner.embedders.0.model.",
    "conditioner.embedders.1.model.",
    "conditioner.embedders.0.transformer.",
    "conditioner.embedders.1.transformer.",
};

std::string TensorMapper::strip_prefix(const std::string & name) {
    for (const auto & prefix : KNOWN_PREFIXES) {
        if (name.size() > prefix.size() &&
            name.compare(0, prefix.size(), prefix) == 0) {
            return name.substr(prefix.size());
        }
    }
    return name;
}

// ---- get_mappers ----

std::vector<TensorMapper> get_mappers(ModelComponent component, ModelArch arch) {
    std::vector<TensorMapper> mappers;

    switch (component) {
        case ModelComponent::VAE:
            if (arch == ModelArch::CASCADE) {
                mappers.push_back(build_vae_cascade_a_mapper());
            } else if (arch == ModelArch::KANDINSKY3) {
                mappers.push_back(build_vae_movq_mapper());
            } else {
                mappers.push_back(build_vae_encoder_mapper());
                mappers.push_back(build_vae_decoder_mapper());
                if (arch == ModelArch::SANA) {
                    mappers.push_back(build_vae_dcae_mapper());
                }
            }
            break;

        case ModelComponent::UNET:
            if (arch == ModelArch::KOLORS) {
                mappers.push_back(build_unet_kolors_mapper());
            } else if (arch == ModelArch::SVD) {
                mappers.push_back(build_svd_unet_mapper());
            } else if (arch == ModelArch::MODELSCOPE) {
                mappers.push_back(build_unet_modelscope_mapper());
            } else if (arch == ModelArch::CASCADE) {
                mappers.push_back(build_unet_cascade_c_mapper());
                mappers.push_back(build_unet_cascade_b_mapper());
            } else if (arch == ModelArch::DEEPFLOYD_IF) {
                mappers.push_back(build_unet_if_mapper());
            } else if (arch == ModelArch::KANDINSKY3) {
                mappers.push_back(build_unet_kandinsky3_mapper());
            } else {
                // SD15, SD20, SDXL, SDXL_TURBO, SDXL_LIGHTNING, PLAYGROUND_V25 all use SD15 mapper
                mappers.push_back(build_unet_sd15_mapper());
            }
            break;

        case ModelComponent::DIT:
            switch (arch) {
                case ModelArch::FLUX:          mappers.push_back(build_dit_flux_mapper()); break;
                case ModelArch::SD3:
                case ModelArch::SD35_MEDIUM:
                case ModelArch::SD35_LARGE:
                case ModelArch::SD35_LARGE_TURBO:
                                               mappers.push_back(build_dit_sd3_mapper()); break;
                case ModelArch::WAN:
                case ModelArch::WAN_MOE:       mappers.push_back(build_dit_wan_mapper()); break;
                case ModelArch::PIXART:
                case ModelArch::PIXART_ALPHA:  mappers.push_back(build_dit_pixart_mapper()); break;
                case ModelArch::HUNYUAN_VIDEO: mappers.push_back(build_dit_hunyuan_video_mapper()); break;
                case ModelArch::HUNYUAN_DIT:   mappers.push_back(build_dit_hunyuan_dit_mapper()); break;
                case ModelArch::LTX_VIDEO:     mappers.push_back(build_dit_ltx_video_mapper()); break;
                case ModelArch::LUMINA2:       mappers.push_back(build_dit_lumina2_mapper()); break;
                case ModelArch::MOCHI:         mappers.push_back(build_dit_mochi_mapper()); break;
                case ModelArch::QWEN_IMAGE:    mappers.push_back(build_dit_qwen_image_mapper()); break;
                case ModelArch::CHROMA:        mappers.push_back(build_dit_chroma_mapper()); break;
                case ModelArch::Z_IMAGE:       mappers.push_back(build_dit_z_image_mapper()); break;
                case ModelArch::SANA:          mappers.push_back(build_dit_sana_mapper()); break;
                case ModelArch::AURAFLOW:      mappers.push_back(build_dit_auraflow_mapper()); break;
                case ModelArch::COGVIDEO:      mappers.push_back(build_dit_cogvideo_mapper()); break;
                case ModelArch::OPENSORA:      mappers.push_back(build_dit_opensora_mapper()); break;
                case ModelArch::LATTE:         mappers.push_back(build_dit_latte_mapper()); break;
                default: break;
            }
            break;

        case ModelComponent::TEXT_ENCODER:
            mappers.push_back(build_text_encoder_clip_mapper());
            break;

        case ModelComponent::LORA:
            mappers.push_back(build_lora_mapper(arch));
            break;

        case ModelComponent::CONTROLNET:
            mappers.push_back(build_controlnet_mapper());
            break;

        case ModelComponent::ANIMATEDIFF:
            mappers.push_back(build_animatediff_mapper());
            break;

        case ModelComponent::FULL:
            // For FULL, we combine all relevant mappers
            {
                auto vae = get_mappers(ModelComponent::VAE, arch);
                mappers.insert(mappers.end(), vae.begin(), vae.end());

                if (arch == ModelArch::SD15 || arch == ModelArch::SD20 ||
                    arch == ModelArch::SDXL || arch == ModelArch::SDXL_TURBO ||
                    arch == ModelArch::SDXL_LIGHTNING || arch == ModelArch::PLAYGROUND_V25 ||
                    arch == ModelArch::KOLORS || arch == ModelArch::SVD ||
                    arch == ModelArch::MODELSCOPE || arch == ModelArch::CASCADE ||
                    arch == ModelArch::DEEPFLOYD_IF || arch == ModelArch::KANDINSKY3) {
                    auto unet = get_mappers(ModelComponent::UNET, arch);
                    mappers.insert(mappers.end(), unet.begin(), unet.end());
                } else {
                    auto dit = get_mappers(ModelComponent::DIT, arch);
                    mappers.insert(mappers.end(), dit.begin(), dit.end());
                }

                auto te = get_mappers(ModelComponent::TEXT_ENCODER, arch);
                mappers.insert(mappers.end(), te.begin(), te.end());
            }
            break;
    }

    return mappers;
}
