#include "arg.h"
#include "preset.h"
#include "peg-parser.h"
#include "log.h"
#include "download.h"
#include "gguf.h"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <filesystem>

static std::string rm_leading_dashes(const std::string & str) {
    size_t pos = 0;
    while (pos < str.size() && str[pos] == '-') {
        ++pos;
    }
    return str.substr(pos);
}

// only allow a subset of args for remote presets for security reasons
// do not add more args unless absolutely necessary
// args that output to files are strictly prohibited
static std::set<std::string> get_remote_preset_whitelist(const std::map<std::string, common_arg> & key_to_opt) {
    static const std::set<std::string> allowed_options = {
        "model-url",
        "hf-repo",
        "hf-repo-draft",
        "hf-repo-v", // vocoder
        "hf-file-v", // vocoder
        "mmproj-url",
        "pooling",
        "jinja",
        "batch-size",
        "ubatch-size",
        "cache-reuse",
        "chat-template-kwargs",
        "mmap",
        // note: sampling params are automatically allowed by default
        // negated args will be added automatically if the positive arg is specified above
    };

    std::set<std::string> allowed_keys;

    for (const auto & it : key_to_opt) {
        const std::string & key = it.first;
        const common_arg & opt = it.second;
        if (allowed_options.find(key) != allowed_options.end() || opt.is_sparam) {
            allowed_keys.insert(key);
            // also add variant keys (args without leading dashes and env vars)
            for (const auto & arg : opt.get_args()) {
                allowed_keys.insert(rm_leading_dashes(arg));
            }
            for (const auto & env : opt.get_env()) {
                allowed_keys.insert(env);
            }
        }
    }

    return allowed_keys;
}

std::vector<std::string> common_preset::to_args(const std::string & bin_path) const {
    std::vector<std::string> args;

    if (!bin_path.empty()) {
        args.push_back(bin_path);
    }

    for (const auto & [opt, value] : options) {
        if (opt.is_preset_only) {
            continue; // skip preset-only options (they are not CLI args)
        }

        // use the last arg as the main arg (i.e. --long-form)
        args.push_back(opt.args.back());

        // handle value(s)
        if (opt.value_hint == nullptr && opt.value_hint_2 == nullptr) {
            // flag option, no value
            if (common_arg_utils::is_falsey(value)) {
                // use negative arg if available
                if (!opt.args_neg.empty()) {
                    args.back() = opt.args_neg.back();
                } else {
                    // otherwise, skip the flag
                    // TODO: maybe throw an error instead?
                    args.pop_back();
                }
            }
        }
        if (opt.value_hint != nullptr) {
            // single value
            args.push_back(value);
        }
        if (opt.value_hint != nullptr && opt.value_hint_2 != nullptr) {
            throw std::runtime_error(string_format(
                "common_preset::to_args(): option '%s' has two values, which is not supported yet",
                opt.args.back()
            ));
        }
    }

    return args;
}

std::string common_preset::to_ini() const {
    std::ostringstream ss;

    ss << "[" << name << "]\n";
    for (const auto & [opt, value] : options) {
        auto espaced_value = value;
        string_replace_all(espaced_value, "\n", "\\\n");
        ss << rm_leading_dashes(opt.args.back()) << " = ";
        ss << espaced_value << "\n";
    }
    ss << "\n";

    return ss.str();
}

void common_preset::set_option(const common_preset_context & ctx, const std::string & env, const std::string & value) {
    // try if option exists, update it
    for (auto & [opt, val] : options) {
        if (opt.env && env == opt.env) {
            val = value;
            return;
        }
    }
    // if option does not exist, we need to add it
    if (ctx.key_to_opt.find(env) == ctx.key_to_opt.end()) {
        throw std::runtime_error(string_format(
            "%s: option with env '%s' not found in ctx_params",
            __func__, env.c_str()
        ));
    }
    options[ctx.key_to_opt.at(env)] = value;
}

void common_preset::unset_option(const std::string & env) {
    for (auto it = options.begin(); it != options.end(); ) {
        const common_arg & opt = it->first;
        if (opt.env && env == opt.env) {
            it = options.erase(it);
            return;
        } else {
            ++it;
        }
    }
}

bool common_preset::get_option(const std::string & env, std::string & value) const {
    for (const auto & [opt, val] : options) {
        if (opt.env && env == opt.env) {
            value = val;
            return true;
        }
    }
    return false;
}

void common_preset::merge(const common_preset & other) {
    for (const auto & [opt, val] : other.options) {
        options[opt] = val; // overwrite existing options
    }
}

void common_preset::apply_to_params(common_params & params) const {
    for (const auto & [opt, val] : options) {
        // apply each option to params
        if (opt.handler_string) {
            opt.handler_string(params, val);
        } else if (opt.handler_int) {
            opt.handler_int(params, std::stoi(val));
        } else if (opt.handler_bool) {
            opt.handler_bool(params, common_arg_utils::is_truthy(val));
        } else if (opt.handler_str_str) {
            // not supported yet
            throw std::runtime_error(string_format(
                "%s: option with two values is not supported yet",
                __func__
            ));
        } else if (opt.handler_void) {
            opt.handler_void(params);
        } else {
            GGML_ABORT("unknown handler type");
        }
    }
}

static std::map<std::string, std::map<std::string, std::string>> parse_ini_from_file(const std::string & path) {
    std::map<std::string, std::map<std::string, std::string>> parsed;

    if (!std::filesystem::exists(path)) {
        throw std::runtime_error("preset file does not exist: " + path);
    }

    std::ifstream file(path);
    if (!file.good()) {
        throw std::runtime_error("failed to open server preset file: " + path);
    }

    std::string contents((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());

    static const auto parser = build_peg_parser([](auto & p) {
        // newline ::= "\r\n" / "\n" / "\r"
        auto newline = p.rule("newline", p.literal("\r\n") | p.literal("\n") | p.literal("\r"));

        // ws ::= [ \t]*
        auto ws = p.rule("ws", p.chars("[ \t]", 0, -1));

        // comment ::= [;#] (!newline .)*
        auto comment = p.rule("comment", p.chars("[;#]", 1, 1) + p.zero_or_more(p.negate(newline) + p.any()));

        // eol ::= ws comment? (newline / EOF)
        auto eol = p.rule("eol", ws + p.optional(comment) + (newline | p.end()));

        // ident ::= [a-zA-Z_] [a-zA-Z0-9_.-]*
        auto ident = p.rule("ident", p.chars("[a-zA-Z_]", 1, 1) + p.chars("[a-zA-Z0-9_.-]", 0, -1));

        // value ::= (!eol-start .)*
        auto eol_start = p.rule("eol-start", ws + (p.chars("[;#]", 1, 1) | newline | p.end()));
        auto value = p.rule("value", p.zero_or_more(p.negate(eol_start) + p.any()));

        // header-line ::= "[" ws ident ws "]" eol
        auto header_line = p.rule("header-line", "[" + ws + p.tag("section-name", p.chars("[^]]")) + ws + "]" + eol);

        // kv-line ::= ident ws "=" ws value eol
        auto kv_line = p.rule("kv-line", p.tag("key", ident) + ws + "=" + ws + p.tag("value", value) + eol);

        // comment-line ::= ws comment (newline / EOF)
        auto comment_line = p.rule("comment-line", ws + comment + (newline | p.end()));

        // blank-line ::= ws (newline / EOF)
        auto blank_line = p.rule("blank-line", ws + (newline | p.end()));

        // line ::= header-line / kv-line / comment-line / blank-line
        auto line = p.rule("line", header_line | kv_line | comment_line | blank_line);

        // ini ::= line* EOF
        auto ini = p.rule("ini", p.zero_or_more(line) + p.end());

        return ini;
    });

    common_peg_parse_context ctx(contents);
    const auto result = parser.parse(ctx);
    if (!result.success()) {
        throw std::runtime_error("failed to parse server config file: " + path);
    }

    std::string current_section = COMMON_PRESET_DEFAULT_NAME;
    std::string current_key;

    ctx.ast.visit(result, [&](const auto & node) {
        if (node.tag == "section-name") {
            const std::string section = std::string(node.text);
            current_section = section;
            parsed[current_section] = {};
        } else if (node.tag == "key") {
            const std::string key = std::string(node.text);
            current_key = key;
        } else if (node.tag == "value" && !current_key.empty() && !current_section.empty()) {
            parsed[current_section][current_key] = std::string(node.text);
            current_key.clear();
        }
    });

    return parsed;
}

static std::map<std::string, common_arg> get_map_key_opt(common_params_context & ctx_params) {
    std::map<std::string, common_arg> mapping;
    for (const auto & opt : ctx_params.options) {
        for (const auto & env : opt.get_env()) {
            mapping[env] = opt;
        }
        for (const auto & arg : opt.get_args()) {
            mapping[rm_leading_dashes(arg)] = opt;
        }
    }
    return mapping;
}

static bool is_bool_arg(const common_arg & arg) {
    return !arg.args_neg.empty();
}

static std::string parse_bool_arg(const common_arg & arg, const std::string & key, const std::string & value) {
    // if this is a negated arg, we need to reverse the value
    for (const auto & neg_arg : arg.args_neg) {
        if (rm_leading_dashes(neg_arg) == key) {
            return common_arg_utils::is_truthy(value) ? "false" : "true";
        }
    }
    // otherwise, not negated
    return value;
}

common_preset_context::common_preset_context(llama_example ex, bool only_remote_allowed)
        : ctx_params(common_params_parser_init(default_params, ex)) {
    common_params_add_preset_options(ctx_params.options);
    key_to_opt = get_map_key_opt(ctx_params);

    // setup allowed keys if only_remote_allowed is true
    if (only_remote_allowed) {
        filter_allowed_keys = true;
        allowed_keys = get_remote_preset_whitelist(key_to_opt);
    }
}

common_presets common_preset_context::load_from_ini(const std::string & path, common_preset & global) const {
    common_presets out;
    auto ini_data = parse_ini_from_file(path);

    for (auto section : ini_data) {
        common_preset preset;
        if (section.first.empty()) {
            preset.name = COMMON_PRESET_DEFAULT_NAME;
        } else {
            preset.name = section.first;
        }
        LOG_DBG("loading preset: %s\n", preset.name.c_str());
        for (const auto & [key, value] : section.second) {
            if (key == "version") {
                // skip version key (reserved for future use)
                continue;
            }

            LOG_DBG("option: %s = %s\n", key.c_str(), value.c_str());
            if (filter_allowed_keys && allowed_keys.find(key) == allowed_keys.end()) {
                throw std::runtime_error(string_format(
                    "option '%s' is not allowed in remote presets",
                    key.c_str()
                ));
            }
            if (key_to_opt.find(key) != key_to_opt.end()) {
                const auto & opt = key_to_opt.at(key);
                if (is_bool_arg(opt)) {
                    preset.options[opt] = parse_bool_arg(opt, key, value);
                } else {
                    preset.options[opt] = value;
                }
                LOG_DBG("accepted option: %s = %s\n", key.c_str(), preset.options[opt].c_str());
            } else {
                throw std::runtime_error(string_format(
                    "option '%s' not recognized in preset '%s'",
                    key.c_str(), preset.name.c_str()
                ));
            }
        }

        if (preset.name == "*") {
            // handle global preset
            global = preset;
        } else {
            out[preset.name] = preset;
        }
    }

    return out;
}

common_presets common_preset_context::load_from_cache() const {
    common_presets out;

    auto cached_models = common_list_cached_models();
    for (const auto & model : cached_models) {
        common_preset preset;
        preset.name = model.to_string();
        preset.set_option(*this, "LLAMA_ARG_HF_REPO", model.to_string());
        out[preset.name] = preset;
    }

    return out;
}

// Model type detection from GGUF metadata
enum class gguf_model_type {
    LLM,           // Language model (default)
    DIFFUSION,     // Image diffusion model
    VIDEO,         // Video diffusion model
    LORA_ADAPTER,  // LoRA adapter (skip as standalone model)
    COMPONENT,     // Diffusion component (text encoder, VAE, ControlNet, etc.) — not standalone
};

static gguf_model_type detect_gguf_model_type(const std::string & path) {
    struct gguf_init_params params = {
        /*.no_alloc =*/ true,
        /*.ctx      =*/ nullptr,
    };

    struct gguf_context * ctx = gguf_init_from_file(path.c_str(), params);
    if (!ctx) {
        return gguf_model_type::LLM; // Default to LLM if can't read
    }

    gguf_model_type type = gguf_model_type::LLM;

    // Check for LoRA adapter format
    int adapter_type_key = gguf_find_key(ctx, "adapter.type");
    if (adapter_type_key >= 0) {
        gguf_free(ctx);
        return gguf_model_type::LORA_ADAPTER;
    }

    // Check for Llama unified diffusion format
    int diffusion_type_key = gguf_find_key(ctx, "diffusion.type");
    if (diffusion_type_key >= 0) {
        type = gguf_model_type::DIFFUSION;
        gguf_free(ctx);
        return type;
    }

    // Check general.architecture for known diffusion architectures
    int arch_key = gguf_find_key(ctx, "general.architecture");
    if (arch_key >= 0) {
        const char * arch = gguf_get_val_str(ctx, arch_key);
        if (arch) {
            std::string arch_str(arch);
            std::transform(arch_str.begin(), arch_str.end(), arch_str.begin(), ::tolower);
            // Known diffusion architectures
            if (arch_str == "qwen_image" ||
                arch_str == "stable-diffusion" || arch_str == "stable_diffusion" ||
                arch_str == "sd" || arch_str == "sd1" || arch_str == "sd15" || arch_str == "sdv1" ||
                arch_str == "sdxl" || arch_str == "sd_xl" || arch_str == "sdxl_base" ||
                arch_str == "flux" || arch_str == "flux1" || arch_str == "flux_dev" || arch_str == "flux_schnell" ||
                arch_str == "sd3" || arch_str == "sd35" || arch_str == "sd3.5" ||
                arch_str == "pixart" || arch_str == "pixart_sigma" || arch_str == "pixart_alpha" ||
                arch_str == "chroma" || arch_str == "z_image" ||
                arch_str == "auraflow" || arch_str == "kolors" || arch_str == "lumina2" ||
                arch_str == "sana" || arch_str == "hunyuan_dit" || arch_str == "hunyuan-dit" ||
                arch_str == "diffusion" || arch_str == "diffusion-dit" || arch_str == "diffusion-unet") {
                type = gguf_model_type::DIFFUSION;
            }
            // Known video architectures
            else if (arch_str == "svd" ||
                     arch_str == "cogvideo" || arch_str == "cogvideox" ||
                     arch_str == "wan" || arch_str == "wan_moe" || arch_str == "wan2" ||
                     arch_str == "animatediff" ||
                     arch_str == "hunyuan_video" || arch_str == "hunyuan-video" || arch_str == "hunyuanvideo" ||
                     arch_str == "ltx_video" || arch_str == "ltxvideo" ||
                     arch_str == "mochi" || arch_str == "mochi1") {
                type = gguf_model_type::VIDEO;
            }
            // Known component architectures (not standalone models)
            else if (arch_str == "clip" || arch_str == "clip_l" || arch_str == "clip_g" || arch_str == "clip_h" ||
                     arch_str == "t5" || arch_str == "t5xxl" || arch_str == "t5-xxl" ||
                     arch_str == "t5encoder" || arch_str == "umt5encoder" ||
                     arch_str == "umt5" || arch_str == "umt5-xxl" ||
                     arch_str == "vae" || arch_str == "diffusion-vae" || arch_str == "sdxl_vae" || arch_str == "sd_vae" ||
                     arch_str == "controlnet" ||
                     arch_str == "ip_adapter" || arch_str == "ipadapter" ||
                     arch_str == "taesd" ||
                     arch_str == "esrgan") {
                type = gguf_model_type::COMPONENT;
            }
        }
    }

    // Fallback: detect sd.cpp format GGUFs by tensor names (0 KV metadata pairs)
    // sd.cpp stores all components in a single GGUF with no metadata but with
    // distinctive tensor name prefixes like "model.diffusion_model.*"
    if (type == gguf_model_type::LLM) {
        int64_t n_tensors = gguf_get_n_tensors(ctx);
        if (n_tensors > 0) {
            bool has_diffusion_tensors = false;
            // Check first few tensor names for sd.cpp patterns
            int64_t check_count = std::min(n_tensors, (int64_t)10);
            for (int64_t i = 0; i < check_count; i++) {
                const char * name = gguf_get_tensor_name(ctx, i);
                if (!name) continue;
                std::string tname(name);
                if (tname.find("model.diffusion_model.") == 0 ||
                    tname.find("first_stage_model.") == 0 ||
                    tname.find("cond_stage_model.") == 0 ||
                    tname.find("conditioner.") == 0) {
                    has_diffusion_tensors = true;
                    break;
                }
            }
            if (has_diffusion_tensors) {
                type = gguf_model_type::DIFFUSION;
            }
        }
    }

    gguf_free(ctx);
    return type;
}

struct local_model {
    std::string name;
    std::string path;
    std::string path_mmproj;
    gguf_model_type type = gguf_model_type::LLM;
};

common_presets common_preset_context::load_from_models_dir(const std::string & models_dir) const {
    if (!std::filesystem::exists(models_dir) || !std::filesystem::is_directory(models_dir)) {
        throw std::runtime_error(string_format("error: '%s' does not exist or is not a directory\n", models_dir.c_str()));
    }

    std::vector<local_model> models;
    auto scan_subdir = [&models](const std::string & subdir_path, const std::string & name) {
        auto files = fs_list(subdir_path, false);
        common_file_info model_file;
        common_file_info first_shard_file;
        common_file_info mmproj_file;
        for (const auto & file : files) {
            if (string_ends_with(file.name, ".gguf")) {
                if (file.name.find("mmproj") != std::string::npos) {
                    mmproj_file = file;
                } else if (file.name.find("-00001-of-") != std::string::npos) {
                    first_shard_file = file;
                } else {
                    model_file = file;
                }
            }
        }
        // single file model
        std::string model_path = first_shard_file.path.empty() ? model_file.path : first_shard_file.path;
        local_model model{
            /* name        */ name,
            /* path        */ model_path,
            /* path_mmproj */ mmproj_file.path, // can be empty
            /* type        */ model_path.empty() ? gguf_model_type::LLM : detect_gguf_model_type(model_path)
        };
        if (!model.path.empty()) {
            models.push_back(model);
        }
    };

    auto files = fs_list(models_dir, true);
    for (const auto & file : files) {
        if (file.is_dir) {
            scan_subdir(file.path, file.name);
        } else if (string_ends_with(file.name, ".gguf")) {
            // single file model
            std::string name = file.name;
            string_replace_all(name, ".gguf", "");
            local_model model{
                /* name        */ name,
                /* path        */ file.path,
                /* path_mmproj */ "",
                /* type        */ detect_gguf_model_type(file.path)
            };
            models.push_back(model);
        }
    }

    // convert local models to presets
    common_presets out;
    for (const auto & model : models) {
        // Skip LoRA adapters — they are managed via presets (base model + --lora), not standalone
        if (model.type == gguf_model_type::LORA_ADAPTER) {
            LOG_INF("skipping LoRA adapter in models dir: %s\n", model.name.c_str());
            continue;
        }

        // Skip diffusion components (text encoders, VAEs, ControlNet, etc.)
        // These are loaded as part of diffusion model pipelines, not as standalone server instances
        if (model.type == gguf_model_type::COMPONENT) {
            LOG_INF("skipping diffusion component in models dir: %s\n", model.name.c_str());
            continue;
        }

        // Skip auto-conversion cache files (.llama.gguf, .t5.gguf)
        // These are generated from sd.cpp format GGUFs and should not appear as separate models
        if (model.name.find(".llama") != std::string::npos ||
            model.name.find(".t5") != std::string::npos) {
            LOG_INF("skipping cache file in models dir: %s\n", model.name.c_str());
            continue;
        }

        common_preset preset;
        preset.name = model.name;

        // Set appropriate model argument based on detected type
        switch (model.type) {
            case gguf_model_type::DIFFUSION:
                preset.set_option(*this, "LLAMA_ARG_DIFFUSION_MODEL", model.path);
                LOG_INF("detected diffusion model: %s\n", model.name.c_str());
                break;
            case gguf_model_type::VIDEO:
                preset.set_option(*this, "LLAMA_ARG_VIDEO_MODEL", model.path);
                LOG_INF("detected video model: %s\n", model.name.c_str());
                break;
            case gguf_model_type::LLM:
            default:
                preset.set_option(*this, "LLAMA_ARG_MODEL", model.path);
                break;
        }

        if (!model.path_mmproj.empty()) {
            preset.set_option(*this, "LLAMA_ARG_MMPROJ", model.path_mmproj);
        }
        out[preset.name] = preset;
    }

    return out;
}

common_preset common_preset_context::load_from_args(int argc, char ** argv) const {
    common_preset preset;
    preset.name = COMMON_PRESET_DEFAULT_NAME;

    bool ok = common_params_to_map(argc, argv, ctx_params.ex, preset.options);
    if (!ok) {
        throw std::runtime_error("failed to parse CLI arguments into preset");
    }

    return preset;
}

common_presets common_preset_context::cascade(const common_presets & base, const common_presets & added) const {
    common_presets out = base; // copy
    for (const auto & [name, preset_added] : added) {
        if (out.find(name) != out.end()) {
            // if exists, merge
            common_preset & target = out[name];
            target.merge(preset_added);
        } else {
            // otherwise, add directly
            out[name] = preset_added;
        }
    }
    return out;
}

common_presets common_preset_context::cascade(const common_preset & base, const common_presets & presets) const {
    common_presets out;
    for (const auto & [name, preset] : presets) {
        common_preset tmp = base; // copy
        tmp.name = name;
        tmp.merge(preset);
        out[name] = std::move(tmp);
    }
    return out;
}
