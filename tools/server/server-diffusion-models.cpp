#include "server-diffusion-models.h"
#include "log.h"
#include "gguf.h"
#include "llama-diffusion.h"

#include <filesystem>
#include <cstring>
#include <algorithm>

namespace fs = std::filesystem;

//
// Helpers
//

// Map a `general.file_type` value to a human-readable quantization string.
//
// P1-11: THE FLAGSHIP MODEL'S BADGE READ `IQ2_XXS` FOR A FILE NAMED `q4_k_m`.
//
// This table used to be the `ggml_ftype` enum. `general.file_type` is not a
// ggml_ftype -- it is the llama/llama file-type enum (see
// `enum llama_ftype` in include/llama.h), which is what every
// quantizer that writes this key writes. The two agree up to 10 and then
// diverge, because the llama enum splits the K-quants into _S/_M/_L
// variants that ggml_ftype does not have. At 15 the llama enum says
// Q4_K_M and ggml_ftype says IQ2_XXS -- so the single most common quantization
// on the fleet was displayed as the most exotic one, on the most visible asset,
// and every K-quant above 10 was wrong by the same shift.
//
// The values below are transcribed from `enum llama_ftype`. Gaps (4, 5, 6)
// are the removed types; they are left unnamed rather than guessed at.
static std::string ftype_to_string(int ftype) {
    switch (ftype) {
        case  0: return "F32";
        case  1: return "F16";
        case  2: return "Q4_0";
        case  3: return "Q4_1";
        case  7: return "Q8_0";
        case  8: return "Q5_0";
        case  9: return "Q5_1";
        case 10: return "Q2_K";
        case 11: return "Q3_K_S";
        case 12: return "Q3_K_M";
        case 13: return "Q3_K_L";
        case 14: return "Q4_K_S";
        case 15: return "Q4_K_M";
        case 16: return "Q5_K_S";
        case 17: return "Q5_K_M";
        case 18: return "Q6_K";
        case 19: return "IQ2_XXS";
        case 20: return "IQ2_XS";
        case 21: return "Q2_K_S";
        case 22: return "IQ3_XS";
        case 23: return "IQ3_XXS";
        case 24: return "IQ1_S";
        case 25: return "IQ4_NL";
        case 26: return "IQ3_S";
        case 27: return "IQ3_M";
        case 28: return "IQ2_S";
        case 29: return "IQ2_M";
        case 30: return "IQ4_XS";
        case 31: return "IQ1_M";
        case 32: return "BF16";
        case 36: return "TQ1_0";
        case 37: return "TQ2_0";
        case 38: return "MXFP4_MOE";
        case 39: return "NF4";
        case 40: return "MXFP4";
        case 41: return "TQ3_0";
        case 42: return "TQ4_0";
        case 43: return "PQ5_0";
        case 44: return "PQ3_0";
        case 45: return "PQ4_0";
        case 46: return "PQ4_1";
        default: return "";  // Unknown: fall through to the filename heuristic.
    }
}

// Determine model category from an architecture string
//
// SISTER TABLE: diffusion_type_from_architecture() in server-diffusion.cpp maps
// the SAME strings to llama_diffusion_type. The two are independent lists
// and drift silently -- a string only this one knows makes a model list with
// all-false capabilities; a string only the other knows makes a model that is
// dropped from the catalogue entirely (which is what hid every flux2_klein /
// flux2_dev / flux_kontext / qwen_image_edit model until 2026-09-05). They are
// held in agreement by test_arch_tables_agree_on_image_models in
// tools/server/tests/unit/test_router_diffusion.py -- add a string to BOTH.
static diffusion_model_category category_from_architecture(const std::string & arch_raw) {
    // Normalize to lowercase for case-insensitive matching
    std::string arch = arch_raw;
    std::transform(arch.begin(), arch.end(), arch.begin(), ::tolower);

    // Video model architectures
    if (arch == "wan" || arch == "wan_moe" || arch == "wan2" ||
        arch == "cogvideox" || arch == "cogvideo" || arch == "svd" ||
        arch == "animatediff" ||
        arch == "hunyuan_video" || arch == "hunyuan-video" || arch == "hunyuanvideo" ||
        arch == "ltx_video" || arch == "ltxvideo" || arch == "ltxv" ||
        arch == "mochi" || arch == "mochi1") {
        return DIFFUSION_MODEL_VIDEO;
    }

    // Image model architectures (unified or DiT)
    // Includes variants from sd.cpp, community converters, and our own converter
    if (arch == "stable-diffusion" || arch == "stable_diffusion" || arch == "sd.cpp" ||
        arch == "sd15" || arch == "sd1" || arch == "sd" || arch == "sdv1" ||
        arch == "sd20" || arch == "sd2" || arch == "sd2.0" || arch == "sd2.1" ||
        arch == "sdxl" || arch == "sd_xl" || arch == "sdxl_base" ||
        arch == "sdxl_turbo" || arch == "sdxl_lightning" ||
        arch == "playground" || arch == "playground_v25" ||
        arch == "cascade" || arch == "kandinsky3" ||
        arch == "deepfloyd_if" || arch == "deepfloyd-if" ||
        arch == "flux" || arch == "flux1" || arch == "flux_dev" || arch == "flux_schnell" ||
        arch == "flux2_dev" || arch == "flux2-dev" ||
        arch == "flux2_klein" || arch == "flux2-klein" ||
        arch == "flux_kontext" || arch == "flux-kontext" ||
        arch == "sd3" || arch == "sd3_medium" || arch == "sd3_large" ||
        arch == "sd35" || arch == "sd3.5" || arch == "sd35_medium" ||
        arch == "sd35_large" || arch == "sd35_large_turbo" ||
        arch == "pixart" || arch == "pixart_sigma" || arch == "pixart-sigma" ||
        arch == "pixart_alpha" || arch == "pixart-alpha" ||
        arch == "qwen_image" || arch == "qwen_image_edit" ||
        arch == "qwen_image_21" || arch == "qwen_image_2.1" || arch == "qwen-image-2.1" ||
        arch == "chroma" || arch == "z_image" ||
        arch == "krea2" ||
        arch == "auraflow" || arch == "kolors" || arch == "lumina2" ||
        arch == "sana" || arch == "hunyuan_dit" || arch == "hunyuan-dit" ||
        // Deliberately unidentified: a generic converter label that names no
        // architecture. It categorises as an image model so the file is
        // catalogued at all, and the type table answers UNKNOWN for it, so its
        // published capabilities are all false.
        arch == "diffusion" || arch == "diffusion-dit" || arch == "diffusion-unet") {
        return DIFFUSION_MODEL_IMAGE;
    }

    // Component architectures
    if (arch == "vae" || arch == "diffusion-vae" || arch == "sdxl_vae" || arch == "sd_vae") {
        return DIFFUSION_MODEL_VAE;
    }
    if (arch == "lora") {
        return DIFFUSION_MODEL_LORA;
    }
    if (arch == "controlnet") {
        return DIFFUSION_MODEL_CONTROLNET;
    }
    if (arch == "ip_adapter" || arch == "ipadapter") {
        return DIFFUSION_MODEL_IPADAPTER;
    }
    if (arch == "taesd") {
        return DIFFUSION_MODEL_TAESD;
    }
    if (arch == "clip" || arch == "clip_l" || arch == "clip_g" || arch == "clip_h" ||
        arch == "t5" || arch == "t5xxl" || arch == "t5-xxl" || arch == "t5encoder" ||
        arch == "umt5" || arch == "umt5-xxl" || arch == "umt5encoder") {
        return DIFFUSION_MODEL_TEXT_ENCODER;
    }

    return DIFFUSION_MODEL_UNKNOWN;
}

//
// inspect_gguf - read GGUF metadata to determine category/architecture/quantization
//

diffusion_model_info server_diffusion_model_registry::inspect_gguf(const std::string & path) {
    diffusion_model_info info;
    info.path = path;

    // Extract filename as id
    try {
        info.id = fs::path(path).filename().string();
    } catch (...) {
        // Fallback: use the raw path
        info.id = path;
    }

    // Get file size
    try {
        info.size_bytes = static_cast<int64_t>(fs::file_size(path));
    } catch (...) {
        info.size_bytes = 0;
    }

    // Open GGUF file with no_alloc=true to just read metadata (no weights loaded)
    struct gguf_init_params params = {
        /*.no_alloc =*/ true,
        /*.ctx      =*/ nullptr,
    };

    struct gguf_context * gguf_ctx = gguf_init_from_file(path.c_str(), params);
    if (!gguf_ctx) {
        LOG_WRN("%s: failed to open GGUF file: %s\n", __func__, path.c_str());
        return info;
    }

    // 1. Try diffusion-specific type keys first
    std::string arch_str;

    int64_t key_idx = gguf_find_key(gguf_ctx, "diffusion.type");
    if (key_idx < 0) {
        key_idx = gguf_find_key(gguf_ctx, "diffusion.model_type");
    }
    if (key_idx >= 0) {
        const char * val = gguf_get_val_str(gguf_ctx, key_idx);
        if (val) {
            arch_str = val;
        }
    }

    // 2. Fall back to general.architecture
    if (arch_str.empty()) {
        key_idx = gguf_find_key(gguf_ctx, "general.architecture");
        if (key_idx >= 0) {
            const char * val = gguf_get_val_str(gguf_ctx, key_idx);
            if (val) {
                arch_str = val;
            }
        }
    }

    info.architecture = arch_str;
    info.category = category_from_architecture(arch_str);

    // Ask the loader what this file actually is. See diffusion_model_info::
    // diffusion_type -- the architecture string cannot express the FLUX.1 vs
    // FLUX.2 Klein distinction, which is decided from a tensor name.
    //
    // On THIS gguf_ctx, not on the path: the path overload re-opens and
    // re-parses the file, and this function runs for every GGUF in --models-dir
    // at startup, LLM weights included. Restricted to image models because the
    // stored type is only ever read to publish image capabilities -- video
    // entries carry their own block, and everything else publishes all-false
    // from the architecture-string fallback either way.
    if (info.category == DIFFUSION_MODEL_IMAGE) {
        const enum llama_diffusion_type t =
            llama_diffusion_detect_type_gguf(gguf_ctx);
        if (t != LLAMA_DIFFUSION_UNKNOWN) {
            info.diffusion_type = (int) t;
            // Community converters label Qwen 2.1 as FLUX; the loader's tensor
            // fingerprint is authoritative for both capabilities and display.
            if (t == LLAMA_DIFFUSION_QWEN_IMAGE_21) {
                info.architecture = "qwen_image_21";
            }
        }
        // A fused Krea-2 identity-edit checkpoint carries the reference-token
        // block in the DiT itself. The loader reads this same key when it
        // decides whether /v1/images/edits can run without a separate adapter;
        // publish it here so the pipeline can make that decision BEFORE paying
        // for a redundant adapter merge.
        key_idx = gguf_find_key(gguf_ctx, "diffusion.krea2.in_context");
        if (key_idx >= 0 && gguf_get_kv_type(gguf_ctx, key_idx) == GGUF_TYPE_BOOL) {
            info.premerged_in_context = gguf_get_val_bool(gguf_ctx, key_idx);
        }
    }

    // LoRA provenance. `lora.base_arch` is written by the converter (Task 21)
    // and names the architecture the adapter's weight pairs are named after.
    // Read here, at scan time, so the compatibility check on a generation
    // request is a string compare and not a second file open per request.
    if (info.category == DIFFUSION_MODEL_LORA) {
        key_idx = gguf_find_key(gguf_ctx, "lora.base_arch");
        if (key_idx >= 0 && gguf_get_kv_type(gguf_ctx, key_idx) == GGUF_TYPE_STRING) {
            const char * val = gguf_get_val_str(gguf_ctx, key_idx);
            if (val) {
                info.lora_base_arch = val;
            }
        }
        key_idx = gguf_find_key(gguf_ctx, "lora.rank");
        if (key_idx >= 0) {
            const enum gguf_type kt = gguf_get_kv_type(gguf_ctx, key_idx);
            if (kt == GGUF_TYPE_UINT32) {
                info.lora_rank = static_cast<int>(gguf_get_val_u32(gguf_ctx, key_idx));
            } else if (kt == GGUF_TYPE_INT32) {
                info.lora_rank = gguf_get_val_i32(gguf_ctx, key_idx);
            }
        }
        // `lora.in_context` (converter flag --in-context) marks the
        // identity-edit / style-reference family, the adapters that give Krea-2
        // its reference-image path. Read at scan so a client can SEE which
        // adapters take references before it merges one -- the capability of
        // the loaded model only flips once an adapter is actually resident.
        // Absent or wrongly typed reads false: an adapter that does not say it
        // is in-context is not treated as one.
        key_idx = gguf_find_key(gguf_ctx, "lora.in_context");
        if (key_idx >= 0 && gguf_get_kv_type(gguf_ctx, key_idx) == GGUF_TYPE_BOOL) {
            info.lora_in_context = gguf_get_val_bool(gguf_ctx, key_idx);
        }
    }

    // 3. Fallback: detect model format by tensor names (0 KV metadata pairs)
    // Some GGUF converters store weights with no metadata but with distinctive
    // tensor name prefixes that identify the architecture.
    if (info.category == DIFFUSION_MODEL_UNKNOWN && arch_str.empty()) {
        int64_t n_tensors = gguf_get_n_tensors(gguf_ctx);
        if (n_tensors > 0) {
            int64_t check_count = std::min(n_tensors, (int64_t)10);
            for (int64_t i = 0; i < check_count; i++) {
                const char * name = gguf_get_tensor_name(gguf_ctx, i);
                if (!name) continue;
                std::string tname(name);
                // sd.cpp format: UNet/VAE/CLIP all-in-one
                if (tname.find("model.diffusion_model.") == 0 ||
                    tname.find("first_stage_model.") == 0 ||
                    tname.find("cond_stage_model.") == 0 ||
                    tname.find("conditioner.") == 0) {
                    info.architecture = "sd.cpp";
                    info.category = DIFFUSION_MODEL_IMAGE;
                    break;
                }
                // FLUX format (leejet/sd.cpp): double_blocks + single_blocks DiT
                if (tname.find("double_blocks.") == 0 ||
                    tname.find("single_blocks.") == 0) {
                    info.architecture = "flux";
                    info.category = DIFFUSION_MODEL_IMAGE;
                    break;
                }
            }
        }
    }

    // 4. Read quantization from general.file_type
    //
    // THE KV TYPE IS CHECKED, NOT ASSUMED. gguf_get_val_u32 on a key that was
    // written as INT32/UINT16/... reads through a union and yields a number
    // that is not the file type, which then gets printed on a badge as though
    // it were. Writers in the wild use both signed and unsigned 32-bit here.
    key_idx = gguf_find_key(gguf_ctx, "general.file_type");
    if (key_idx >= 0) {
        const enum gguf_type kt = gguf_get_kv_type(gguf_ctx, key_idx);
        int ftype = -1;
        if (kt == GGUF_TYPE_UINT32) {
            ftype = static_cast<int>(gguf_get_val_u32(gguf_ctx, key_idx));
        } else if (kt == GGUF_TYPE_INT32) {
            ftype = gguf_get_val_i32(gguf_ctx, key_idx);
        }
        if (ftype >= 0) {
            info.quantization = ftype_to_string(ftype);
        }
    }

    // If quantization is still empty, try to infer from filename
    if (info.quantization.empty()) {
        std::string lower_id = info.id;
        std::transform(lower_id.begin(), lower_id.end(), lower_id.begin(), ::tolower);
        if (lower_id.find("f32") != std::string::npos) {
            info.quantization = "F32";
        } else if (lower_id.find("f16") != std::string::npos) {
            info.quantization = "F16";
        } else if (lower_id.find("bf16") != std::string::npos) {
            info.quantization = "BF16";
        } else if (lower_id.find("q8_0") != std::string::npos) {
            info.quantization = "Q8_0";
        } else if (lower_id.find("q4_0") != std::string::npos) {
            info.quantization = "Q4_0";
        } else if (lower_id.find("q4_k_m") != std::string::npos) {
            info.quantization = "Q4_K_M";
        } else if (lower_id.find("q4_k_s") != std::string::npos) {
            info.quantization = "Q4_K_S";
        } else if (lower_id.find("q4_k") != std::string::npos) {
            info.quantization = "Q4_K";
        } else if (lower_id.find("q5_k_m") != std::string::npos) {
            info.quantization = "Q5_K_M";
        } else if (lower_id.find("q5_k_s") != std::string::npos) {
            info.quantization = "Q5_K_S";
        } else if (lower_id.find("q5_k") != std::string::npos) {
            info.quantization = "Q5_K";
        } else if (lower_id.find("q6_k") != std::string::npos) {
            info.quantization = "Q6_K";
        } else {
            info.quantization = "unknown";
        }
    }

    gguf_free(gguf_ctx);
    return info;
}

//
// scan - recursively scan a directory for .gguf files
//

void server_diffusion_model_registry::scan(const std::string & dir) {
    std::error_code ec;
    if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) {
        LOG_WRN("%s: directory does not exist or is not a directory: %s\n", __func__, dir.c_str());
        return;
    }

    LOG_INF("%s: scanning directory for GGUF models: %s\n", __func__, dir.c_str());

    // Build new model map, then swap under lock to avoid stale entries
    std::unordered_map<std::string, diffusion_model_info> new_models;

    int count = 0;
    int skipped = 0;

    // NOTE: each entry gets its own error_code. Sharing one across iterations is
    // a silent-truncation bug: a single unreadable entry (most commonly a
    // dangling symlink, whose is_regular_file() sets ec to ENOENT) leaves ec set,
    // and because nothing on the `continue` path clears it, the loop's own guard
    // then skips EVERY remaining entry. The scan finishes, reports success, and
    // has indexed only what happened to precede the bad entry in readdir order.
    // Observed in production: one dead symlink at readdir position 40 of 77 hid
    // every model after it, including a whole directory of generative bundles.
    std::error_code it_ec;
    fs::recursive_directory_iterator it(dir, fs::directory_options::skip_permission_denied, it_ec);
    if (it_ec) {
        LOG_WRN("%s: cannot iterate %s: %s\n", __func__, dir.c_str(), it_ec.message().c_str());
        return;
    }

    for (const auto & entry : it) {
        std::error_code entry_ec;
        if (!entry.is_regular_file(entry_ec) || entry_ec) {
            if (entry_ec) {
                // Name it: an unreadable entry used to be invisible, which made
                // the resulting missing models very hard to explain.
                LOG_WRN("%s: skipping unreadable entry %s: %s\n",
                        __func__, entry.path().c_str(), entry_ec.message().c_str());
                skipped++;
            }
            continue;
        }

        const auto & p = entry.path();
        if (p.extension() != ".gguf") {
            continue;
        }

        // Skip auto-conversion cache files (*.llama.gguf, *.t5.gguf)
        // These are generated from sd.cpp format GGUFs and should not appear as separate models
        std::string filename = p.filename().string();
        if (filename.find(".llama.gguf") != std::string::npos ||
            filename.find(".t5.gguf") != std::string::npos) {
            continue;
        }

        std::string abs_path = fs::absolute(p).string();
        auto info = inspect_gguf(abs_path);

        // Skip non-diffusion models (LLMs, embedding models, etc.)
        if (info.category == DIFFUSION_MODEL_UNKNOWN) {
            continue;
        }

        new_models[info.id] = std::move(info);
        count++;
    }

    // Swap in atomically under lock (preserves any manually-added models not in the directory)
    {
        std::lock_guard<std::mutex> lock(mtx);
        // Merge: scanned models replace existing, but keep manually-added models
        // that are not in the scanned directory
        for (auto & [id, info] : new_models) {
            models[id] = std::move(info);
        }
        // Remove stale entries (models in the directory that no longer exist on disk)
        for (auto it = models.begin(); it != models.end(); ) {
            // Only remove if the model was from this directory and not in new scan
            if (it->second.path.find(dir) == 0 && new_models.find(it->first) == new_models.end()) {
                it = models.erase(it);
            } else {
                ++it;
            }
        }
    }

    LOG_INF("%s: found %d GGUF model(s) in %s (%d entr%s skipped as unreadable)\n",
            __func__, count, dir.c_str(), skipped, skipped == 1 ? "y" : "ies");
}

//
// add_model - add a single model to the registry
//

bool server_diffusion_model_registry::remove_model(const std::string & path) {
    const std::string id = fs::path(path).filename().string();

    std::lock_guard<std::mutex> lock(mtx);
    auto it = models.find(id);
    if (it == models.end() || it->second.path != path) {
        return false;
    }
    models.erase(it);
    LOG_INF("%s: removed model '%s'\n", __func__, id.c_str());
    return true;
}

void server_diffusion_model_registry::add_model(const std::string & path) {
    diffusion_model_info info = inspect_gguf(path);

    // Skip non-diffusion models (LLMs, embedding models, etc.)
    if (info.category == DIFFUSION_MODEL_UNKNOWN) {
        LOG_INF("%s: skipping non-diffusion model '%s' (arch='%s')\n", __func__,
                info.id.c_str(), info.architecture.c_str());
        return;
    }

    // Skip auto-conversion cache files
    std::string filename = info.id;
    if (filename.find(".llama.gguf") != std::string::npos ||
        filename.find(".t5.gguf") != std::string::npos) {
        return;
    }

    std::lock_guard<std::mutex> lock(mtx);

    // Use the filename as key; if duplicate filenames exist, later one wins
    if (models.count(info.id)) {
        LOG_WRN("%s: replacing existing model with id '%s'\n", __func__, info.id.c_str());
    }

    LOG_INF("%s: added model '%s' [%s, %s, %s, %.1f MB]\n", __func__,
            info.id.c_str(),
            info.architecture.c_str(),
            info.quantization.c_str(),
            diffusion_model_category_to_string(info.category),
            info.size_bytes / (1024.0 * 1024.0));

    models[info.id] = std::move(info);
}

//
// get_models - get all models, optionally filtered by category
//

std::vector<diffusion_model_info> server_diffusion_model_registry::get_models(diffusion_model_category filter) const {
    std::lock_guard<std::mutex> lock(mtx);

    std::vector<diffusion_model_info> result;
    result.reserve(models.size());

    for (const auto & [id, info] : models) {
        if (filter == DIFFUSION_MODEL_UNKNOWN || info.category == filter) {
            result.push_back(info);
        }
    }

    // Sort by id for deterministic output
    std::sort(result.begin(), result.end(), [](const diffusion_model_info & a, const diffusion_model_info & b) {
        return a.id < b.id;
    });

    return result;
}

//
// get_model - get a model by id (filename) or full path
//

bool server_diffusion_model_registry::get_model(const std::string & id_or_path, diffusion_model_info & out) const {
    std::lock_guard<std::mutex> lock(mtx);

    // Try direct id lookup first
    auto it = models.find(id_or_path);
    if (it != models.end()) {
        out = it->second;
        return true;
    }

    // Try matching by path
    for (const auto & [id, info] : models) {
        if (info.path == id_or_path) {
            out = info;
            return true;
        }
    }

    return false;
}
