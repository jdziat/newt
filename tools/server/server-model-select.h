#pragma once

// Two decisions that used to be made inline inside the generation handlers,
// pulled out here because both were WRONG in a way no HTTP test could see and
// both are worth locking down with a unit test that fails if they regress.
//
//  1. server_response_model_id() -- what a generation response's "model" field
//     must say. It used to echo the REQUEST's `model` string, which defaults to
//     "animatediff" on /v1/videos/generations. A real LTX-2.5 render on
//     Node B therefore came back labelled `"model": "animatediff"`:
//     the audio track, the frame count and the server log all said LTX-2.5 and
//     the response said otherwise. That is worse than no field at all, because
//     an operator reading it concludes the deployment failed. The field is now
//     derived from the loaded model's PATH, which is set by the loader itself
//     and cannot disagree with what ran.
//
//  2. server_video_autoselect() -- which video model to load for a request that
//     named none. `/v1/videos/generations` treats an empty or legacy-alias
//     `model` as "serve whatever is already loaded". On a router-mode host
//     started without --video-model, nothing is ever loaded, so that meant a
//     permanent 503 -- unless some earlier request happened to name the DiT by
//     filename, which left the host warm. That is exactly why Node B
//     served video and Node A did not, with identical bundles, units
//     and binaries: one was warm and one was cold. Resolving the registry's
//     sole video model makes the behaviour a property of what is installed
//     rather than of what someone happened to request first.

#include "server-diffusion-models.h"

#include <string>
#include <vector>

// The id to report in a generation response's "model" field.
//
// `loaded_path` is the path the model loader actually opened. When it is set,
// its filename IS the answer -- the registry keys on filenames, so the value is
// round-trippable: feed it back as `model` and you get the same model. Only a
// context with no path at all (which cannot generate) falls back to echoing
// what the caller asked for.
inline std::string server_response_model_id(const std::string & loaded_path,
                                            const std::string & requested) {
    if (loaded_path.empty()) {
        return requested;
    }
    const size_t slash = loaded_path.find_last_of('/');
    if (slash == std::string::npos) {
        return loaded_path;
    }
    const std::string name = loaded_path.substr(slash + 1);
    return name.empty() ? loaded_path : name;
}

// The three historical image-model family aliases documented on
// /v1/images/generations ("optional, for routing"). Like the video aliases they
// name a FAMILY rather than a file and keep their pre-registry meaning: metadata
// only, served by whatever is loaded. Everything outside this set is a registry
// id and must resolve or be refused.
inline bool is_legacy_image_model_alias(const std::string & model) {
    return model.empty() || model == "sd15" || model == "sdxl" || model == "flux";
}

enum server_video_autoselect_status {
    SERVER_VIDEO_AUTOSELECT_OK,        // exactly one video model is installed
    SERVER_VIDEO_AUTOSELECT_NONE,      // none installed -- the 503 still applies
    SERVER_VIDEO_AUTOSELECT_AMBIGUOUS, // several -- refuse and name them
};

// Pick the video model for a request that named none, given everything the
// registry has indexed. Ambiguity is REFUSED rather than resolved by sort order:
// silently picking one of several would recreate the bug above in a new shape --
// a caller who asked for nothing in particular getting a model nobody chose.
inline server_video_autoselect_status server_video_autoselect(
        const std::vector<diffusion_model_info> & models,
        diffusion_model_info & out,
        std::vector<std::string> & candidates) {
    candidates.clear();
    const diffusion_model_info * only = nullptr;
    for (const auto & m : models) {
        if (m.category != DIFFUSION_MODEL_VIDEO) {
            continue;
        }
        candidates.push_back(m.id);
        only = &m;
    }
    if (candidates.empty()) {
        return SERVER_VIDEO_AUTOSELECT_NONE;
    }
    if (candidates.size() > 1) {
        return SERVER_VIDEO_AUTOSELECT_AMBIGUOUS;
    }
    out = *only;
    return SERVER_VIDEO_AUTOSELECT_OK;
}
