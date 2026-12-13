#include "server-model-kind.h"

#include "gguf.h"

#include <filesystem>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <system_error>

// ───────────────────────────────────────────────────────────────────────────
// WHAT KIND OF ARTIFACT IS THIS PRESET POINTING AT?
//
// Phase 5, P2-7. The chat model picker showed 27 raw GGUF filenames including
// an embedder and a diffusion model that cannot chat, because router mode
// emitted `{id, status}` and nothing else -- the TODO at the bottom of
// get_router_models said as much: "may require reading GGUF metadata".
//
// THE RULE FOR THIS REPOSITORY: classify from the server's own metadata, never
// from the filename. This project's history punishes filename heuristics --
// `classify-models.sh` still detects mmproj and vision by name convention, and
// `the model registry configuration` records the registry identity
// problems that follow. Two sources are used here and both are the server's
// own:
//
//   1. THE GGUF's OWN KV SECTION, opened with `no_alloc` so no weights are
//      touched. `general.architecture`, `diffusion.type`, `clip.*` and
//      `{arch}.pooling_type` are written by the converter and are what the
//      artifact says about itself.
//   2. THE PRESET the operator wrote. `--embeddings`, `--pooling` and
//      `--mmproj` are the operator declaring the role of the file. That is
//      configuration, not a guess about a name.
//
// CONSERVATIVE IN ONE DIRECTION ONLY. A model is excluded from chat ONLY on
// POSITIVE evidence that it is something else. An unreadable GGUF, an
// unrecognised architecture, or a file that has moved all resolve to
// "chat" -- because hiding a working chat model is a worse failure than
// showing one extra row, and an operator can always still select it by id
// through the API.
// ───────────────────────────────────────────────────────────────────────────

const char * const MODEL_KIND_CHAT      = "chat";
const char * const MODEL_KIND_EMBEDDING = "embedding";
const char * const MODEL_KIND_PROJECTOR = "projector";
const char * const MODEL_KIND_DIFFUSION = "diffusion";

// Architectures that are text-embedding models by construction: they have no
// generative head, so a chat request against them cannot succeed.
static bool arch_is_embedding_only(const std::string & arch) {
    static const std::set<std::string> embedding_archs = {
        "bert", "nomic-bert", "nomic-bert-moe", "jina-bert-v2", "jina-bert-v3",
        "xlm-roberta", "roberta-bert", "gte", "gte-qwen2", "stablelm-embedding",
        "t5encoder", "gritlm", "modern-bert",
    };
    return embedding_archs.count(arch) > 0;
}

// Architectures the diffusion registry also owns. Kept deliberately short: the
// generic signal is the `diffusion.*` KV namespace, checked before this.
static bool arch_is_diffusion(const std::string & arch) {
    static const std::set<std::string> diffusion_archs = {
        "sd1", "sd2", "sdxl", "sd3", "flux", "ltx", "ltx2", "ltxv", "wan", "wan2",
        "cogvideo", "hunyuan-video", "mochi", "svd", "animatediff", "qwen-image",
        "z-image", "lumina2", "vae", "taesd", "clip-vision", "t5", "umt5",
    };
    return diffusion_archs.count(arch) > 0;
}

static bool gguf_has_key(gguf_context * ctx, const std::string & key) {
    return gguf_find_key(ctx, key.c_str()) >= 0;
}

static std::string gguf_str_or_empty(gguf_context * ctx, const char * key) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0 || gguf_get_kv_type(ctx, idx) != GGUF_TYPE_STRING) {
        return "";
    }
    const char * v = gguf_get_val_str(ctx, idx);
    return v ? std::string(v) : std::string();
}

// Read the GGUF's KV section and say what the file is. `path` may be empty or
// missing, in which case the answer is "chat" with no architecture -- see the
// conservatism note above.
router_model_kind classify_gguf_artifact(const std::string & path) {
    router_model_kind out;
    out.kind = MODEL_KIND_CHAT;
    if (path.empty()) {
        out.reason = "the preset names no model file";
        return out;
    }

    struct gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    gguf_context * ctx = gguf_init_from_file(path.c_str(), gp);
    if (!ctx) {
        out.reason = "the GGUF header could not be read; treated as a chat model rather than hidden";
        return out;
    }

    const std::string arch = gguf_str_or_empty(ctx, "general.architecture");
    out.architecture = arch;

    // 1. A projector: `mmproj` files carry the CLIP vision/audio tower and no
    //    language model at all. The converter writes clip.* keys.
    if (arch == "clip" || arch == "mmproj" ||
        gguf_has_key(ctx, "clip.has_vision_encoder") ||
        gguf_has_key(ctx, "clip.has_audio_encoder") ||
        gguf_str_or_empty(ctx, "general.type") == "projector") {
        out.kind   = MODEL_KIND_PROJECTOR;
        out.reason = "carries a CLIP encoder and no language model; it is the vision/audio "
                     "half of a multimodal pair, loaded via --mmproj alongside one";
        gguf_free(ctx);
        return out;
    }

    // 2. A diffusion artifact. The `diffusion.*` namespace is the generic
    //    signal; the architecture list is the fallback for converters that
    //    write only `general.architecture`.
    if (gguf_has_key(ctx, "diffusion.type") || gguf_has_key(ctx, "diffusion.model_type") ||
        arch_is_diffusion(arch)) {
        out.kind   = MODEL_KIND_DIFFUSION;
        out.reason = "an image/video generation artifact; it is reachable through "
                     "/v1/diffusion/models, not through chat completions";
        gguf_free(ctx);
        return out;
    }

    // 3. An embedding model: either the architecture has no generative head, or
    //    the converter wrote a pooling type, which only embedding models have.
    if (arch_is_embedding_only(arch) ||
        (!arch.empty() && gguf_has_key(ctx, arch + ".pooling_type"))) {
        out.kind   = MODEL_KIND_EMBEDDING;
        out.reason = "an embedding model: it pools to a vector and has no generative head, "
                     "so it answers /v1/embeddings and not /v1/chat/completions";
        gguf_free(ctx);
        return out;
    }

    // 4. No tokenizer, no chat. A text model without a vocabulary cannot
    //    consume a prompt; this catches converted artifacts we have no
    //    architecture name for.
    if (!gguf_has_key(ctx, "tokenizer.ggml.tokens")) {
        out.kind   = MODEL_KIND_PROJECTOR;
        out.reason = "carries no tokenizer, so it cannot consume a prompt; it is a component "
                     "of some other model rather than one that answers on its own";
        gguf_free(ctx);
        return out;
    }

    out.reason = "a text-generation model with a tokenizer and a generative head";
    gguf_free(ctx);
    return out;
}

// Cached by path + mtime + size, because /v1/models is polled by the UI and
// opening 27 GGUF headers per poll is real work. An artifact that is replaced
// in place is re-inspected because its mtime moves.
router_model_kind classify_preset_model(const common_preset & preset) {
    std::string model_path;

    // ── EVERY WAY A PRESET CAN NAME A MODEL, NOT JUST `-m` ─────────────────
    //
    // Phase-5 review finding 1 (MEDIUM), reproduced live: a Flux checkpoint and
    // a Wan video model in a `--models-dir` both came back
    // `kind:"chat", capabilities:["completion"]`, because this read only
    // `LLAMA_ARG_MODEL` and auto-discovery does not always write that key.
    // `common_preset_context::load_from_models_dir` (common/preset.cpp:578-592)
    // writes `LLAMA_ARG_DIFFUSION_MODEL` for a detected diffusion GGUF and
    // `LLAMA_ARG_VIDEO_MODEL` for a video one -- and a models dir full of
    // GGUFs is PRECISELY how a picker acquires 27 rows. So the exact P2-7
    // defect survived on the most likely production path, and a server that
    // classified nothing was replaced by one that asserted `completion` for a
    // model that cannot honour it, which is worse.
    //
    // The two generation keys are not merely looked up for their path: their
    // PRESENCE is itself the answer. The operator (or the discovery scan) has
    // said this preset is served by the diffusion or video pipeline, and no
    // reading of the file can override a statement about which pipeline serves
    // it. The GGUF is still opened so `architecture` is reported.
    const bool declared_diffusion =
        preset.get_option("LLAMA_ARG_DIFFUSION_MODEL", model_path) ||
        preset.get_option("LLAMA_ARG_VIDEO_MODEL", model_path);
    if (!declared_diffusion) {
        preset.get_option("LLAMA_ARG_MODEL", model_path);
    }

    // The operator's own declaration wins over the file's, because a model that
    // CAN generate may still be deployed purely as an embedder. `--embeddings`
    // on a preset is a statement about how this instance is served.
    std::string tmp;
    const bool declared_embedding =
        preset.get_option("LLAMA_ARG_EMBEDDINGS", tmp) ||
        preset.get_option("LLAMA_ARG_POOLING", tmp);

    struct cache_entry {
        int64_t mtime = 0;
        int64_t size  = 0;
        router_model_kind kind;
    };
    static std::mutex cache_mtx;
    static std::map<std::string, cache_entry> cache;

    int64_t mtime = 0, size = 0;
    if (!model_path.empty()) {
        std::error_code ec;
        const auto st = std::filesystem::last_write_time(model_path, ec);
        if (!ec) { mtime = (int64_t) st.time_since_epoch().count(); }
        const auto sz = std::filesystem::file_size(model_path, ec);
        if (!ec) { size = (int64_t) sz; }
    }

    router_model_kind kind;
    kind.kind = MODEL_KIND_CHAT;
    {
        std::lock_guard<std::mutex> lock(cache_mtx);
        auto it = cache.find(model_path);
        if (it != cache.end() && it->second.mtime == mtime && it->second.size == size) {
            kind = it->second.kind;
        } else {
            kind = classify_gguf_artifact(model_path);
            cache[model_path] = cache_entry{ mtime, size, kind };
        }
    }

    // The preset SAID it is served by the diffusion or video pipeline. That is
    // not a hint to be weighed against the file's KV section, it is the answer:
    // even a GGUF whose header cannot be read is not a chat model if the only
    // thing that will ever load it is the diffusion loader.
    if (declared_diffusion) {
        kind.kind   = MODEL_KIND_DIFFUSION;
        kind.reason = "this preset is served by the diffusion/video pipeline "
                      "(--diffusion-model / --video-model), so it is reachable through "
                      "/v1/diffusion/models or /v1/videos, never through chat completions";
        return kind;
    }

    if (declared_embedding && kind.kind == MODEL_KIND_CHAT) {
        kind.kind   = MODEL_KIND_EMBEDDING;
        kind.reason = "this preset serves it with --embeddings/--pooling, so this instance "
                      "answers /v1/embeddings regardless of what the weights could do";
    }
    return kind;
}

