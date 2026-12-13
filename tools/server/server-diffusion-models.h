#pragma once

#include <nlohmann/json.hpp>

#include <string>
#include <vector>
#include <mutex>
#include <unordered_map>

using json = nlohmann::ordered_json;

//
// Diffusion model category
//
// Determines how a GGUF model file is used in the diffusion pipeline
//
enum diffusion_model_category {
    DIFFUSION_MODEL_IMAGE,
    DIFFUSION_MODEL_VIDEO,
    DIFFUSION_MODEL_VAE,
    DIFFUSION_MODEL_LORA,
    DIFFUSION_MODEL_CONTROLNET,
    DIFFUSION_MODEL_IPADAPTER,
    DIFFUSION_MODEL_TAESD,
    DIFFUSION_MODEL_TEXT_ENCODER,
    DIFFUSION_MODEL_UNKNOWN,
};

inline const char * diffusion_model_category_to_string(diffusion_model_category cat) {
    switch (cat) {
        case DIFFUSION_MODEL_IMAGE:        return "image";
        case DIFFUSION_MODEL_VIDEO:        return "video";
        case DIFFUSION_MODEL_VAE:          return "vae";
        case DIFFUSION_MODEL_LORA:         return "lora";
        case DIFFUSION_MODEL_CONTROLNET:   return "controlnet";
        case DIFFUSION_MODEL_IPADAPTER:    return "ipadapter";
        case DIFFUSION_MODEL_TAESD:        return "taesd";
        case DIFFUSION_MODEL_TEXT_ENCODER: return "text_encoder";
        default:                           return "unknown";
    }
}

inline diffusion_model_category diffusion_model_category_from_string(const std::string & s) {
    if (s == "image")        { return DIFFUSION_MODEL_IMAGE; }
    if (s == "video")        { return DIFFUSION_MODEL_VIDEO; }
    if (s == "vae")          { return DIFFUSION_MODEL_VAE; }
    if (s == "lora")         { return DIFFUSION_MODEL_LORA; }
    if (s == "controlnet")   { return DIFFUSION_MODEL_CONTROLNET; }
    if (s == "ipadapter")    { return DIFFUSION_MODEL_IPADAPTER; }
    if (s == "taesd")        { return DIFFUSION_MODEL_TAESD; }
    if (s == "text_encoder") { return DIFFUSION_MODEL_TEXT_ENCODER; }
    return DIFFUSION_MODEL_UNKNOWN;
}

//
// Diffusion model info
//
// Metadata about a single GGUF model file, extracted without loading weights
//
struct diffusion_model_info {
    std::string id;            // filename (e.g. "sd15-f16.gguf")
    std::string path;          // absolute path to the file
    std::string architecture;  // architecture string from GGUF metadata
    std::string quantization;  // quantization type string (e.g. "F16", "Q8_0")
    int64_t     size_bytes = 0;
    diffusion_model_category category = DIFFUSION_MODEL_UNKNOWN;

    // The LOADER's answer for this file, from llama_diffusion_detect_type
    // (a llama_diffusion_type, kept as int so this header does not have to
    // pull in llama-diffusion.h). -1 means "not resolved" -- use the
    // architecture string instead.
    //
    // `architecture` alone is not enough to publish capabilities from. A FLUX.2
    // Klein GGUF says `diffusion.type = "flux"` and the loader refines that to
    // FLUX2_KLEIN from a tensor name, so a listing built on the string
    // advertised max_reference_images:1 for a model whose edits endpoint took
    // four -- and the web UI, which renders reference slots from that number,
    // showed one slot. Resolved once here at scan time, not per request.
    int diffusion_type = -1;

    // LoRA rows only (category == DIFFUSION_MODEL_LORA): the base architecture
    // the adapter was trained against, read from the `lora.base_arch` KV at
    // scan time. A LoRA is not portable across architectures -- its weight
    // pairs are named after the base model's tensors -- so merging one into the
    // wrong model matches nothing and produces the base model under a LoRA's
    // name. This string is what /v1/images/generations compares against the
    // target model's architecture before it will merge, and what
    // `lora_compatible` on the listing is computed from. Empty for a LoRA GGUF
    // written without the KV: unknown provenance, refused rather than guessed.
    std::string lora_base_arch;
    int         lora_rank = 0;

    // LoRA rows only: `lora.in_context` from the GGUF. True for the in-context
    // (identity-edit / style-reference) adapters, whose merge is what gives
    // Krea-2 reference images at all -- an ordinary style LoRA merges fine and
    // leaves the model text-to-image only. Published on the row as
    // `lora_in_context` so a client can offer reference slots for a SELECTED
    // adapter before the first request merges it; the loaded model's own
    // `capabilities` are what the server enforces on.
    bool        lora_in_context = false;

    // Image checkpoints only: a fused Krea-2 identity-edit checkpoint carries
    // `diffusion.krea2.in_context=true`. Such a file already owns the reference
    // token block, so merging a separate identity adapter on top is both a
    // redundant 15 GB reload and a second identity merge that fights the first.
    bool        premerged_in_context = false;

    // ── The in-context low-scale floor ─────────────────────────────────────
    //
    // Below this merge scale an in-context adapter stops EDITING the reference
    // and starts COPYING it: the render comes back with the reference's own
    // pixels pasted into the output grid -- its background, its palette, its
    // pose -- and the caption's own elements appear only in the margins.
    //
    // MEASURED, not guessed (krea2-turbo-q4_0,
    // krea2-identity-edit-r128, one 512x896 reference, seed 42, 10 steps,
    // 1024x1024, caption "wearing a bright red scarf, standing outdoors in
    // heavy falling snow" against a reference whose scarf is TEAL and whose
    // background is FLAT GREY):
    //   scale 1.0 -> red scarf and falling snow both rendered, identity kept
    //   scale 0.7 -> red scarf and falling snow both rendered, identity kept
    //   scale 0.4 -> reference pasted verbatim, scarf still TEAL, grey band
    //   scale 0.2 -> same, more literal still
    // So 0.7 is good and 0.4 is degenerate; the floor sits between them, at
    // the round number nearer the failure. It is a WARNING threshold, not a
    // refusal: the transition is gradual and reference-dependent, and a caller
    // whose own reference survives 0.5 is not wrong to ask for it.
    //
    // DOUBLE, not float, because this number is PUBLISHED: 0.6f widens to
    // 0.6000000238418579 and that is what a client reads off the row and puts
    // in a slider's `min`. The comparison is unaffected in the direction that
    // matters -- a request at exactly 0.6f widens to just above 0.6 and so
    // does not warn, which is what "below about 0.6" means.
    static constexpr double LORA_IN_CONTEXT_MIN_SCALE = 0.6;

    // How this adapter is meant to be driven, in one sentence, for a UI to put
    // next to the control that picks it.
    //
    // IT LIVES HERE, on the catalogue row, rather than in a Svelte component,
    // so the API and the UI cannot drift into telling a user two different
    // things about the same adapter.
    //
    // ONLY THE IN-CONTEXT CASE CARRIES NUMBERS, because only it has been
    // measured (see LORA_IN_CONTEXT_MIN_SCALE). Ordinary style adapters have
    // no strength sweep behind them on this tree, so their string says what
    // the adapter DOES and stops -- an invented "0.6 to 0.8 works well" would
    // read exactly like the measured line above it and is not something this
    // server knows.
    std::string lora_guidance() const {
        if (category != DIFFUSION_MODEL_LORA) return std::string();
        if (lora_in_context) {
            return "In-context adapter: it EDITS a reference image you supply, so send it to "
                   "/v1/images/edits with 'images'. Use scale 0.7 to 1.0 (1.0 is the default); "
                   "below about 0.6 the reference is copied verbatim instead of edited.";
        }
        return "Style adapter: merged into the model's weights, it changes every render and "
               "takes no reference image. No strength sweep has been measured for it on this "
               "server, so no range is recommended; 1.0 is the default.";
    }

    // What THIS SERVER can actually do with the model, per architecture --
    // deliberately conservative: a capability is listed true only if the
    // corresponding server path is wired and un-gated on this tree. Sources:
    // LTX-2.5 t2v/i2v/audio all shipped; wan i2v is gated on the missing
    // causal 3-D encoder (t2v only); CogVideoX's server pipeline entry point
    // refuses by design (the supported path is the cogvideox-render tool);
    // SVD is i2v-only by architecture; AnimateDiff t2v renders but discards
    // the prompt (filed) -- still listed t2v because frames are produced.
    json video_capabilities() const {
        const std::string & a = architecture;
        const bool is_ltx = a.rfind("ltx", 0) == 0;
        const bool is_wan = a.rfind("wan", 0) == 0;
        const bool is_cog = a.rfind("cogvideo", 0) == 0;
        const bool is_svd = a == "svd";
        return json{
            {"text_to_video",  is_ltx || is_wan || (!is_svd && !is_cog)},
            {"image_to_video", is_ltx || is_svd},
            {"audio",          is_ltx},
            {"references",     false},
            {"server_loadable", !is_cog},
            {"notes",          is_cog
                ? json("served by the cogvideox-render tool, not this HTTP pipeline; loading here is refused by a named gate")
                : (is_wan ? json("image-to-video gated: causal 3-D encoder not yet ported") : json(nullptr))},
        };
    }

    json to_json() const {
        json j{
            {"id",           id},
            {"path",         path},
            {"architecture", architecture},
            {"quantization", quantization},
            {"size_bytes",   size_bytes},
            {"category",     diffusion_model_category_to_string(category)},
        };
        if (category == DIFFUSION_MODEL_VIDEO) {
            j["capabilities"] = video_capabilities();
        }
        if (category == DIFFUSION_MODEL_LORA) {
            j["lora_base_arch"]  = lora_base_arch;
            j["lora_rank"]       = lora_rank;
            j["lora_in_context"] = lora_in_context;
            j["lora_guidance"]   = lora_guidance();
            if (lora_in_context) {
                // The number the guidance sentence names, as a number, so a
                // slider can clamp to it without parsing English.
                j["lora_min_scale"] = LORA_IN_CONTEXT_MIN_SCALE;
            }
        }
        if (category == DIFFUSION_MODEL_IMAGE) {
            j["premerged_in_context"] = premerged_in_context;
        }
        return j;
    }
};

// ── The half of an in-context adapter a text-to-image request cannot use ─────
//
// An in-context (identity-edit / style-reference) adapter is two things at
// once: a weight merge, and a reference-token block the DiT attends to.
// /v1/images/edits drives both. /v1/images/generations carries no reference
// image -- it has no `images` field, and krea2_install_references() installs
// ZERO reference tokens when none were attached (src/llama-diffusion.cpp)
// -- so on that endpoint only the merge is doing anything, and a merge trained
// to reproduce one subject pulls every render toward that subject. That is what
// a caller who points the chat's image tool at an identity adapter runs into,
// and the endpoint used to answer it with a 200 and nothing else.
//
// NOT A REFUSAL. The render is legitimate and sometimes wanted: an identity
// adapter merged without references is how you get "more of that subject" from
// a plain caption. What was wrong was the silence.
//
// IT NAMES NO SCALE, DELIBERATELY. LORA_IN_CONTEXT_MIN_SCALE (0.6) was measured
// against a reference being COPIED VERBATIM instead of edited; a request with no
// reference cannot have that failure, so repeating the floor sentence here would
// describe something this path cannot do. No strength sweep has been run for a
// referenceless in-context merge on this tree, so this warning recommends no
// range -- an invented one would read exactly like the measured line next to it.
//
// SCALE 0 IS SILENT. It is the documented identity merge ("applies, changes
// nothing"), so the sentence below -- which says the merge is pulling the
// render somewhere -- would be false for it.
//
// Returns the empty string when there is nothing to say.
inline std::string lora_in_context_unused_warning(const std::string & lora_id,
                                                  bool lora_in_context,
                                                  bool request_has_references,
                                                  float scale) {
    if (!lora_in_context || request_has_references) return std::string();
    if (!(scale > 0.0f)) return std::string();
    return "In-context adapter '" + lora_id + "' is merged on a request that carries no "
           "reference image, so the half of it that reads references is installed empty and "
           "only its weight merge is in effect: every render is pulled toward the subject the "
           "adapter was trained on, whatever the prompt says. Send the prompt to "
           "/v1/images/edits with 'images' to use the adapter as intended, or select no adapter "
           "to render the clean model. The image was rendered as asked.";
}

// SHOULD THE VIDEO PIPELINE AUTO-MERGE THE IDENTITY ADAPTER?
//
// A pipeline with references needs a Krea-2 DiT that can attend to them. The
// base Krea-2 DiT is text-to-image only, so the adapter IS the reference path
// and the pipeline supplies it when the caller named none. But a FUSED
// checkpoint ("...-identity-...", GGUF key diffusion.krea2.in_context=true)
// already owns that block. Merging the adapter on top does not add a second
// reference path -- it applies the identity transform TWICE, which is what
// turned every still of a 10-checkpoint run into noise on 2026-09-24, and it
// cost a ~15 GB reload per checkpoint because the loader then had to drop the
// merged adapter again.
//
// The model FILENAME is the wrong test: it is whatever the file was saved as,
// and it is exactly the signal that got this wrong. The registry's GGUF
// metadata is the file's own statement about itself, so that is what decides.
//
// Returns the adapter filename to auto-merge, or empty for "merge nothing".
inline std::string krea2_auto_identity_lora(const std::string & requested_image_model,
                                            bool have_model_info,
                                            bool model_is_premerged_in_context,
                                            bool request_has_references) {
    if (!request_has_references) return std::string();
    if (requested_image_model.empty())  return std::string();
    // Already fused: the reference block is in the weights. Stack an adapter on
    // it and the identity transform runs twice.
    if (have_model_info && model_is_premerged_in_context) return std::string();
    const bool names_krea = requested_image_model.find("krea2") != std::string::npos ||
                            requested_image_model.find("krea")  != std::string::npos;
    if (!names_krea) return std::string();
    return "krea2-identity-edit-r128.gguf";
}

// IS THIS (checkpoint, adapter) PAIR TWO IDENTITY TRANSFORMS?
//
// A fused in-context checkpoint already owns the reference-token block, and an
// in-context adapter exists to add exactly that block. Merged, the transform
// runs twice: 2026-09-24 rendered pure noise, and the loader paid two ~15 GB
// reloads per request for the privilege. An ORDINARY style adapter carries no
// reference half and does not collide, so it stays allowed.
inline bool fused_checkpoint_rejects_in_context_adapter(bool model_is_premerged_in_context,
                                                       bool adapter_is_in_context) {
    return model_is_premerged_in_context && adapter_is_in_context;
}

//
// Diffusion model registry
//
// Thread-safe registry for scanning, indexing, and querying diffusion GGUF models
//
struct server_diffusion_model_registry {
    // Recursively scan a directory for .gguf files and add them to the registry
    void scan(const std::string & dir);

    // Add a single model file to the registry
    void add_model(const std::string & path);

    // Forget a model file. Keyed by the same id add_model() used (the
    // filename), and a no-op unless the stored entry's path is `path` -- so a
    // deleted file cannot evict a same-named model that lives elsewhere.
    // Returns true if an entry was removed.
    //
    // Exists because a registered file can be DELETED while the server runs:
    // training prunes superseded epoch checkpoints, and without this the
    // registry keeps advertising adapters that are no longer on disk, which a
    // caller only discovers when a render fails to load one.
    bool remove_model(const std::string & path);

    // Get all models, optionally filtered by category
    // Pass DIFFUSION_MODEL_UNKNOWN to get all models (no filter)
    std::vector<diffusion_model_info> get_models(diffusion_model_category filter = DIFFUSION_MODEL_UNKNOWN) const;

    // Get a model by id (filename) or full path
    // Returns nullptr-like empty optional if not found
    bool get_model(const std::string & id_or_path, diffusion_model_info & out) const;

    // Inspect a GGUF file to determine its category, architecture, and quantization
    // without loading any tensor weights. Returns a populated diffusion_model_info.
    static diffusion_model_info inspect_gguf(const std::string & path);

private:
    mutable std::mutex mtx;
    // keyed by id (filename)
    std::unordered_map<std::string, diffusion_model_info> models;
};
