#include "server-diffusion-cancel.h"
#include "server-diffusion.h"
#include "server-diffusion-train.h"   // diffusion_train_active_job()
#include "server-model-select.h"
#include "server-db.h"
#include "server-common.h"
#include "server-downloads.h"
#include "common.h"
#include "log.h"
#include "base64.hpp"

#include "llama-diffusion.h"
#include "llama-media.h"
#include "llama-taesd.h"
#include "llama-vae.h"   // llama_vae_host_fallback_count()

#include <climits>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <sstream>
#include <cstring>
#include <cstdlib>
#include <thread>
#include <random>
#include <cmath>
#include <limits>

static struct llama_image resize_rgb_image(const struct llama_image & src, int width, int height);

// Shared with the streaming worker so disconnecting the browser does not end retention.
struct image_artifact_run {
    std::shared_ptr<server_image_artifacts> store;
    json record;
    bool finished = false;
    image_artifact_run(std::shared_ptr<server_image_artifacts> store, json record)
        : store(std::move(store)), record(std::move(record)) {}
    ~image_artifact_run() {
        if (!finished) store->finish(record, "Generation did not complete");
    }
    void fail(const std::string & error) {
        store->finish(record, error);
        finished = true;
    }
    void complete(json & response) {
        store->finish(record);
        finished = true;
        response["id"] = record["id"];
        response["artifacts"] = record["artifacts"];
        response["retention"] = record["retention"];
    }
};

// Constants
static constexpr int MAX_IMAGES_PER_REQUEST = 10;
static constexpr int DIFFUSION_BLOCK_SIZE = 8;
static constexpr int MIN_DIMENSION = 64;
static constexpr int MAX_DIMENSION = 4096;

//
// ── DECLARED BOUNDS ON THE NUMERIC PARAMETERS (P2-5) ────────────────────────
//
// The audit typed `steps = 9999` into the form, watched the field accept it,
// watched Generate stay enabled, and watched the request go out. The `min` and
// `max` attributes on the input were decoration -- an HTML number input does not
// clamp typed text -- and, more to the point, THE SERVER HAD NO BOUND EITHER.
// `steps`, `cfg_scale` and `seed` were read straight out of the body with no
// range check on either the image or the video path.
//
// So the fix is not a client-side clamp against a number invented in the webui.
// The bound lives here, where the render happens, is enforced with a 400 that
// names the accepted range, and is PUBLISHED on /v1/images/status so the form
// clamps against the server's own numbers rather than against a guess that can
// drift out of step with a future build.
//
// The values themselves: 150 steps is past the point of measurable improvement
// for every scheduler this ships, and a caller who wants more can raise it in
// one place. CFG above 30 is numerically unstable in every sampler here.
//
static constexpr int   MIN_STEPS     = 1;
static constexpr int   MAX_STEPS     = 150;
static constexpr float MIN_CFG_SCALE = 0.0f;
static constexpr float MAX_CFG_SCALE = 30.0f;
static constexpr int   MAX_DENOISE_TILE = 2048;
// LoRA merge scale. 0 is the identity (the adapter applies but changes nothing,
// which the Task 21 merge test pins bit-exactly) and 1 is the strength the
// adapter was trained at; 2 is a deliberate over-application ceiling. Past that
// the merged weights leave the range the base model was quantized for and the
// render degrades into noise, so it is refused rather than served.
static constexpr float MIN_LORA_SCALE = 0.0f;
static constexpr float MAX_LORA_SCALE = 2.0f;

// ── `warnings`: the render happened, and something about it is not what the
//    request asked for ────────────────────────────────────────────────────────
//
// A refusal tells a caller its request was not run. These say the OPPOSITE: the
// request ran, an image came back, and a setting in it did not mean what the
// caller probably thought. Both cases below are ones where refusing would be
// worse than answering:
//
//   * `lora_scale_below_in_context_floor` -- the scale is a legitimate
//     continuous control and the degeneration is gradual and reference-
//     dependent (0.7 measured good, 0.4 measured degenerate), so a hard refusal
//     would block a caller whose own reference survives 0.5.
//   * `cfg_scale_ignored` -- the web UI sends cfg_scale on EVERY request from a
//     field whose default is 7.0, so refusing it would break every UI render
//     against a Turbo checkpoint. What was wrong was the SILENCE, not the
//     request.
//
// They ride the 200 response (and the final SSE event) as `warnings`, an array
// of {code, message}; the key is absent when there is nothing to say, so a
// client that never looks at it sees the response shape it always saw.
static json make_warning(const char * code, const std::string & message) {
    return json{{"code", code}, {"message", message}};
}

// Did this request hand a Krea-2 TURBO checkpoint a cfg_scale it will discard?
//
// src/llama-diffusion.cpp gates classifier-free guidance on
// `is_krea2_base && cfg_scale > 1.0f`: Turbo is distilled, takes one DiT
// forward per step and has no unconditional branch to guide against, so a
// Turbo render at cfg_scale 7 and the same render at cfg_scale 1 are the same
// image. Only an EXPLICIT value is reported -- 0 means "use the model default"
// and is not something the caller asked for.
// Krea-2 IN-CONTEXT reference preprocessing: blur the scene away and keep the
// subject sharp.
//
// The 2026-09-25 diagnosis proved the reference's own SCENE -- not its palette
// -- is what leaks into the render as a half-copied plate: a strong-composition
// reference (e.g. a neon-city anime still) makes the in-context adapter
// composite the prompt AROUND it, splitting the output at the reference's seam,
// while a subject-only reference renders coherently. Desaturation, colour
// changes and a grey vignette do NOT fix it (measured: the seam survives all
// three), because the leak is carried by SCENE STRUCTURE -- readable signage,
// building edges, the crowd line. Destroying that structure does fix it.
//
// Two rounds of measurement on 48.92 with the exact failing pipeline request
// (krea2-turbo-q4_0 + krea2-identity-edit-r128, the 512px neon-city
// Yoruichi reference, seed 12345) narrowed it to a GAUSSIAN BLUR OF THE WHOLE
// REFERENCE: radius ~24px at 512 destroys the scene structure while leaving the
// face, hair, outfit and pose detailed enough that identity survives. A tight
// subject matte is WORSE, not better: the subject straddles the plate and a
// hard subject/background edge re-introduces a compositing seam of its own.
// So the reference is blurred globally, and the subject region -- a generous
// ellipse, blurred only half as much -- gets its detail back.
//
// Chosen radii are relative to the reference's own short side so the treatment
// is scale-invariant (the same 512 reference fitted to a 1024 target blurs the
// same amount in subject terms). Opt out per request with "isolate_subject":
// false for genuine scene/style transfer edits, where the reference's scene is
// the point.
static void krea2_box_blur_rgb(unsigned char * data, int w, int h, int channels,
                               int radius, int passes) {
    if (!data || w <= 0 || h <= 0 || channels < 3 || radius <= 0) return;
    std::vector<unsigned char> tmp((size_t)w * h * channels);
    const int win = 2 * radius + 1;
    for (int pass = 0; pass < passes; pass++) {
        // Horizontal
        for (int y = 0; y < h; y++) {
            unsigned char * src = data + (size_t)y * w * channels;
            unsigned char * dst = tmp.data() + (size_t)y * w * channels;
            long acc[4] = {0, 0, 0, 0};
            for (int k = -radius; k <= radius; k++) {
                const int xi = k < 0 ? 0 : (k >= w ? w - 1 : k);
                for (int c = 0; c < channels; c++) acc[c] += src[xi * channels + c];
            }
            for (int x = 0; x < w; x++) {
                for (int c = 0; c < channels; c++) dst[x * channels + c] = (unsigned char)(acc[c] / win);
                const int xo = x - radius < 0 ? 0 : x - radius;
                const int xn = x + radius + 1 >= w ? w - 1 : x + radius + 1;
                for (int c = 0; c < channels; c++) {
                    acc[c] += src[xn * channels + c] - src[xo * channels + c];
                }
            }
        }
        // Vertical
        for (int x = 0; x < w; x++) {
            long acc[4] = {0, 0, 0, 0};
            for (int k = -radius; k <= radius; k++) {
                const int yi = k < 0 ? 0 : (k >= h ? h - 1 : k);
                for (int c = 0; c < channels; c++) acc[c] += tmp[((size_t)yi * w + x) * channels + c];
            }
            for (int y = 0; y < h; y++) {
                unsigned char * dst = data + ((size_t)y * w + x) * channels;
                for (int c = 0; c < channels; c++) dst[c] = (unsigned char)(acc[c] / win);
                const int yo = y - radius < 0 ? 0 : y - radius;
                const int yn = y + radius + 1 >= h ? h - 1 : y + radius + 1;
                for (int c = 0; c < channels; c++) {
                    acc[c] += tmp[((size_t)yn * w + x) * channels + c] -
                              tmp[((size_t)yo * w + x) * channels + c];
                }
            }
        }
    }
}

static void krea2_isolate_reference_subject(struct llama_image & im) {
    if (!im.data || im.width < 32 || im.height < 32 || im.channels < 3) return;
    const int w = im.width, h = im.height, ch = im.channels;
    // ~4.7% of the short side, in box-blur units; 3 passes approximate a
    // Gaussian of roughly the same radius.
    int radius = (int)((float)std::min(w, h) * 0.047f + 0.5f);
    if (radius < 4) radius = 4;
    if (radius > 48) radius = 48;
    const int core_radius = std::max(2, radius * 5 / 12);   // ~2% of the short side
    std::vector<unsigned char> core(im.data, im.data + (size_t)w * h * ch);
    krea2_box_blur_rgb(core.data(), w, h, ch, core_radius, 3);
    krea2_box_blur_rgb(im.data, w, h, ch, radius, 3);
    // The subject core is blended from the LIGHTLY blurred plate: keeping it
    // fully sharp re-imports the scene that is directly behind the hair and
    // shoulders (measured -- the seam survives), so even the core is softened,
    // just half as much as the scene.
    const float cx = w * 0.50f, cy = h * 0.40f;
    const float rx = w * 0.22f, ry = h * 0.40f;
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            const float nx = (x + 0.5f - cx) / rx;
            const float ny = (y + 0.5f - cy) / ry;
            const float r = sqrtf(nx * nx + ny * ny);
            float t = (r - 0.85f) / 0.45f;              // 0 at r<=0.85, 1 at r>=1.30
            if (t >= 1.0f) continue;                    // fully scene-blurred
            if (t < 0.0f) t = 0.0f;                     // fully core-blurred
            t = t * t * (3.0f - 2.0f * t);
            unsigned char * px = im.data + ((size_t)y * w + x) * ch;
            const unsigned char * cp = core.data() + ((size_t)y * w + x) * ch;
            for (int c = 0; c < 3; c++) {
                px[c] = (unsigned char)((1.0f - t) * cp[c] + t * px[c] + 0.5f);
            }
        }
    }
}

static void warn_if_cfg_scale_ignored(
    json & warnings,
    const nlohmann::ordered_json & body,
    enum llama_diffusion_type type,
    float cfg_scale
) {
    if (type != LLAMA_DIFFUSION_KREA2_TURBO) return;
    if (!body.contains("cfg_scale") || body["cfg_scale"].is_null()) return;
    if (!(cfg_scale > 1.0f)) return;
    char buf[320];
    snprintf(buf, sizeof(buf),
        "'cfg_scale' %.2f was ignored: %s is a distilled checkpoint that runs one forward per "
        "step with no unconditional branch, so classifier-free guidance does not apply and this "
        "image is identical to one rendered at 1.0. Only Krea-2 Base honours cfg_scale.",
        (double) cfg_scale, llama_diffusion_type_name(type));
    warnings.push_back(make_warning("cfg_scale_ignored", buf));
}

// A training job owns the GPU while it runs, so the image endpoints refuse
// rather than queue behind it: a render that waits ten minutes behind a
// training step is indistinguishable from a hung server. The refusal names the
// job so the caller can watch or cancel it.
static server_http_res_ptr diffusion_training_busy(const std::string & job_id) {
    auto res = std::make_unique<server_http_res>();
    res->status = 503;
    res->data = safe_json_to_str(json{{"error", {
        {"message", "training job " + job_id + " holds the GPU"},
        {"type",    "server_error"},
        {"code",    "training_in_progress"},
    }}});
    return res;
}

//
// server_diffusion_ctx implementation
//

server_diffusion_ctx::~server_diffusion_ctx() {
    if (load_thread.joinable()) {
        load_thread.join();
    }
    unload();
}

bool server_diffusion_ctx::load(const std::string & path) {
    std::lock_guard<std::mutex> lock(mtx);

    if (ctx != nullptr) {
        llama_diffusion_free(ctx);
        ctx = nullptr;
    }

    ctx = llama_diffusion_load(path.c_str());
    if (ctx == nullptr) {
        LOG_ERR("%s: failed to load diffusion model from '%s'\n", __func__, path.c_str());
        return false;
    }

    model_path = path;
    LOG_INF("%s: loaded diffusion model from '%s'\n", __func__, path.c_str());
    return true;
}

bool server_diffusion_ctx::load_from_dir(const std::string & model_dir,
                                          const std::string & vocab_path,
                                          const std::string & merges_path) {
    std::lock_guard<std::mutex> lock(mtx);

    if (ctx != nullptr) {
        llama_diffusion_free(ctx);
        ctx = nullptr;
    }

    // Set up diffusion parameters for SD1.5
    struct llama_diffusion_params diff_params = llama_diffusion_default_params(LLAMA_DIFFUSION_SD15);

    // Construct model paths
    std::string vae_path  = model_dir + "/sd15-vae-f16.gguf";
    std::string clip_path = model_dir + "/sd15-clip-f16.gguf";
    std::string unet_path = model_dir + "/sd15-unet-f16.gguf";

    diff_params.vae_path          = vae_path.c_str();
    diff_params.text_encoder_path = clip_path.c_str();
    diff_params.unet_path         = unet_path.c_str();

    // Set tokenizer paths if provided
    diff_params.vocab_path  = vocab_path.empty() ? nullptr : vocab_path.c_str();
    diff_params.merges_path = merges_path.empty() ? nullptr : merges_path.c_str();

    LOG_INF("%s: loading diffusion models from directory '%s'\n", __func__, model_dir.c_str());
    LOG_INF("%s:   VAE:  %s\n", __func__, vae_path.c_str());
    LOG_INF("%s:   CLIP: %s\n", __func__, clip_path.c_str());
    LOG_INF("%s:   UNet: %s\n", __func__, unet_path.c_str());
    if (!vocab_path.empty()) {
        LOG_INF("%s:   Vocab: %s\n", __func__, vocab_path.c_str());
        LOG_INF("%s:   Merges: %s\n", __func__, merges_path.c_str());
    } else {
        LOG_INF("%s:   Tokenizer: (not provided - using random embeddings)\n", __func__);
    }

    ctx = llama_diffusion_create(diff_params);
    if (ctx == nullptr) {
        LOG_ERR("%s: failed to create diffusion context from '%s'\n", __func__, model_dir.c_str());
        return false;
    }

    model_path = model_dir;
    LOG_INF("%s: loaded diffusion models from '%s'\n", __func__, model_dir.c_str());
    return true;
}

// Load one diffusion pipeline, with or without a merged LoRA.
//
// The whole body of the swap, factored out so a FAILED swap can put back what
// was there. llama_diffusion_load_with_lora() returns NULL rather than an
// unmerged model when the type's load path does not merge or the adapter does
// not fit, so a null here is a real failure and never a base model standing in
// for a LoRA render.
static struct llama_diffusion_ctx * diffusion_load_one(
    const std::string & path, const std::string & lora, float lora_scale_in
) {
    if (lora.empty()) {
        return llama_diffusion_load(path.c_str());
    }
    LOG_INF("%s: loading '%s' with LoRA '%s' at scale %.2f\n",
            __func__, path.c_str(), lora.c_str(), lora_scale_in);
    return llama_diffusion_load_with_lora(path.c_str(), lora.c_str(), lora_scale_in);
}

// Put a (model, lora, scale) back after a swap that did not work out.
//
// Frees whatever is resident (a partially-loaded model, or nothing) and loads
// the given triple again. A no-op when `model` is empty -- there was nothing to
// go back to. CALLER MUST HOLD `mtx`.
//
// Restore-on-failure rather than load-then-swap: these are 2-15 GB models, and
// holding two of them resident to make the happy path marginally cleaner would
// turn a swap into an out-of-memory kill on any host that fits exactly one.
bool server_diffusion_ctx::restore_locked(const std::string & model,
                                          const std::string & lora,
                                          float scale) {
    if (model.empty()) {
        return false;
    }
    LOG_WRN("%s: restoring the previously loaded model '%s'%s\n", __func__,
            model.c_str(), lora.empty() ? "" : " and its merged LoRA");

    if (taesd != nullptr) {
        llama_taesd_free(taesd);
        taesd = nullptr;
    }
    if (ctx != nullptr) {
        llama_diffusion_free(ctx);
        ctx = nullptr;
    }
    model_path.clear();
    lora_path.clear();
    lora_scale = 1.0f;

    ctx = diffusion_load_one(model, lora, scale);
    if (ctx == nullptr) {
        // Say so loudly: this is the one case where the server really is left
        // with nothing, and it should not be discovered from a later 503.
        LOG_ERR("%s: could not restore '%s' -- no diffusion model is resident\n",
                __func__, model.c_str());
        return false;
    }
    model_path = model;
    lora_path  = lora;
    lora_scale = scale;
    if (taesd == nullptr) {
        auto_load_taesd(model);
    }
    LOG_INF("%s: restored '%s'\n", __func__, model.c_str());
    return true;
}

bool server_diffusion_ctx::swap_model(const std::string & path,
                                      const std::string & lora,
                                      float lora_scale_in) {
    std::lock_guard<std::mutex> lock(mtx);
    return swap_model_locked(path, lora, lora_scale_in);
}

// CALLER MUST HOLD `mtx`.
void server_diffusion_ctx::set_peer_evictor(std::function<peer_eviction_result()> fn) {
    peer_evictor = std::move(fn);
}

std::string server_diffusion_ctx::evict_peers_for_device() {
    if (!peer_evictor) {
        return "";
    }
    peer_eviction_result out;
    try {
        out = peer_evictor();
    } catch (const std::exception & e) {
        // AN EVICTOR THAT THROWS MUST NOT TAKE THE LOAD DOWN WITH IT. The load
        // still works without the room; it may just fail for lack of it, which
        // is the state this exists to improve rather than to require. Same rule
        // as evict_image_model_for_device on the video side.
        LOG_WRN("%s: could not free peer models: %s\n", __func__, e.what());
        return std::string("could not free idle models (") + e.what() + ")";
    }
    if (out.evicted <= 0) {
        return out.reason;
    }
    LOG_INF("%s: freed %d idle peer model(s) for the image load%s%s\n", __func__, out.evicted,
            out.reason.empty() ? "" : ": ", out.reason.c_str());
    return out.reason.empty()
               ? ("freed " + std::to_string(out.evicted) + " idle model(s) to make room")
               : out.reason;
}

bool server_diffusion_ctx::swap_model_locked(const std::string & path,
                                             const std::string & lora,
                                             float lora_scale_in) {
    // Check is_generating under lock to avoid TOCTOU race
    if (is_generating.load()) {
        LOG_ERR("%s: cannot swap model while generation is in progress\n", __func__);
        return false;
    }

    // ROOM FIRST, THEN LOAD. Before this the image path evicted nothing while
    // the video path evicted both the image model and every chat model, so an
    // image load went into whatever happened to be left and failed with an
    // out-of-memory the loader reported as a rejected file. Only idle peers go;
    // see set_peer_evictor.
    evict_peers_for_device();

    // Note: is_loading is NOT checked here because swap_model() is called
    // FROM the async load thread (which already set is_loading = true).
    // Concurrent load prevention is handled by the HTTP handler.

    // WHAT WAS RESIDENT, KEPT SO A FAILED SWAP CAN PUT IT BACK. This used to
    // free the model first and load second, which meant one refused LoRA --
    // an adapter that passed every up-front check and then failed to merge --
    // left a production server holding NOTHING, with every later request
    // answering 503 until an operator reloaded by hand.
    //
    // Restore-on-failure rather than load-then-swap: these are 15 GB models,
    // and holding two of them resident to make the happy path marginally
    // cleaner would turn a swap into an out-of-memory kill on any host that
    // fits exactly one.
    const std::string prev_model = model_path;
    const std::string prev_lora  = lora_path;
    const float       prev_scale = lora_scale;

    // Unload current model
    if (taesd != nullptr) {
        llama_taesd_free(taesd);
        taesd = nullptr;
    }
    if (ctx != nullptr) {
        llama_diffusion_free(ctx);
        ctx = nullptr;
        model_path.clear();
        lora_path.clear();
        lora_scale = 1.0f;
        LOG_INF("%s: unloaded previous diffusion model\n", __func__);
    }

    ctx = diffusion_load_one(path, lora, lora_scale_in);
    if (ctx == nullptr) {
        LOG_ERR("%s: failed to load diffusion model from '%s'%s\n", __func__, path.c_str(),
                lora.empty() ? "" : " with the requested LoRA");
        restore_locked(prev_model, prev_lora, prev_scale);
        return false;
    }

    // Store model path even if not fully ready — needed for on_component_downloaded
    // to find the model and retry when missing components (T5, VAE) arrive
    model_path = path;
    lora_path  = lora;
    lora_scale = lora.empty() ? 1.0f : lora_scale_in;

    // Check if all required components loaded successfully
    if (!llama_diffusion_is_ready(ctx)) {
        LOG_WRN("%s: model loaded but missing required components from '%s'\n", __func__, path.c_str());
        LOG_WRN("%s: keeping partial load — will retry when components download\n", __func__);
        // Don't free ctx — keep partial load so on_component_downloaded can reload
        return false;
    }

    LOG_INF("%s: swapped to diffusion model '%s'\n", __func__, path.c_str());

    // Auto-discover and load TAESD for streaming previews
    if (taesd == nullptr) {
        auto_load_taesd(path);
    }

    return true;
}

server_diffusion_ctx::ensure_result server_diffusion_ctx::ensure_model(
    const std::string & path,
    const std::string & lora,
    float lora_scale_in
) {
    std::lock_guard<std::mutex> lock(mtx);

    if (path.empty()) {
        return ensure_result::unchanged;   // nothing named and nothing resident
    }

    // THE TRIPLE IS THE IDENTITY OF WHAT IS RESIDENT, and the compare happens
    // under the same lock as the swap. Merge-on-load cannot be undone, so "the
    // same model with a different LoRA" and "the same model with no LoRA" are
    // both a reload -- and a request that names NO LoRA while one is merged
    // must reload the clean file, or one styled render silently styles every
    // render after it. Matching triples cost nothing: no reload happens.
    const bool same_model = (path == model_path);
    const bool same_lora  = (lora == lora_path) &&
                            (lora.empty() || lora_scale_in == lora_scale);
    if (same_model && same_lora) {
        return ensure_result::unchanged;
    }

    if (!lora.empty()) {
        LOG_INF("%s: '%s' + LoRA '%s' (scale %.2f)\n",
                __func__, path.c_str(), lora.c_str(), lora_scale_in);
    } else if (!lora_path.empty()) {
        LOG_INF("%s: reloading '%s' WITHOUT a LoRA (dropping the merged one)\n",
                __func__, path.c_str());
    } else {
        LOG_INF("%s: auto-loading requested model '%s'\n", __func__, path.c_str());
    }

    // Whether a WORKING model was resident before this request touched it.
    const bool had_ready_model = (ctx != nullptr && llama_diffusion_is_ready(ctx));
    const std::string prev_model = model_path;
    const std::string prev_lora  = lora_path;
    const float       prev_scale = lora_scale;

    if (swap_model_locked(path, lora, lora_scale_in)) {
        return ensure_result::swapped;
    }

    // ONE BAD REQUEST MUST NOT TAKE THE SERVER DOWN FOR EVERYONE ELSE.
    // swap_model_locked() already restores when the new load returns NULL, but
    // it also has a PARTIAL-load path that keeps an unusable model resident on
    // purpose -- that is right for an explicit POST /v1/diffusion/models/load
    // (the component-download retry needs the partial model's path), and wrong
    // here, where the swap was implied by one image request and the model it
    // evicted was serving everyone. So this path, and only this path, puts the
    // working model back.
    if (had_ready_model && !(ctx != nullptr && llama_diffusion_is_ready(ctx))) {
        restore_locked(prev_model, prev_lora, prev_scale);
    }
    return ensure_result::failed;
}

server_diffusion_ctx::resident_state server_diffusion_ctx::get_resident() const {
    std::lock_guard<std::mutex> lock(mtx);
    resident_state result{ model_path, lora_path, lora_scale };
    result.ready = ctx != nullptr && llama_diffusion_is_ready(ctx);
    if (result.ready) {
        const auto params = llama_diffusion_get_params(ctx);
        result.default_steps = params.default_steps;
        result.default_cfg_scale = params.default_cfg_scale;
        llama_diffusion_get_recommended_size(params.type, &result.default_width, &result.default_height);
    }
    return result;
}

std::string server_diffusion_ctx::get_model_path() const {
    std::lock_guard<std::mutex> lock(mtx);
    return model_path;
}

std::string server_diffusion_ctx::get_lora_path() const {
    std::lock_guard<std::mutex> lock(mtx);
    return lora_path;
}

float server_diffusion_ctx::get_lora_scale() const {
    std::lock_guard<std::mutex> lock(mtx);
    return lora_scale;
}

void server_diffusion_ctx::auto_load_taesd(const std::string & mpath) {
    if (!ctx) return;

    // Determine which TAESD variant to use based on loaded model type
    struct llama_diffusion_params dparams = llama_diffusion_get_params(ctx);
    enum llama_diffusion_type dtype = dparams.type;

    // Map model type to TAESD filenames (preferred order)
    std::vector<std::string> taesd_candidates;

    switch (dtype) {
        case LLAMA_DIFFUSION_SD15:
        case LLAMA_DIFFUSION_SD20:
            taesd_candidates = {"taesd-sd.gguf", "taesd.gguf"};
            break;

        case LLAMA_DIFFUSION_SDXL:
        case LLAMA_DIFFUSION_SDXL_TURBO:
        case LLAMA_DIFFUSION_SDXL_LIGHTNING:
        case LLAMA_DIFFUSION_KOLORS:
            taesd_candidates = {"taesd-sdxl.gguf", "taesdxl.gguf"};
            break;

        case LLAMA_DIFFUSION_SD3_MEDIUM:
        case LLAMA_DIFFUSION_SD3_LARGE:
        case LLAMA_DIFFUSION_SD35_MEDIUM:
        case LLAMA_DIFFUSION_SD35_LARGE:
        case LLAMA_DIFFUSION_SD35_LARGE_TURBO:
        case LLAMA_DIFFUSION_PIXART_SIGMA:
        case LLAMA_DIFFUSION_SANA:
            taesd_candidates = {"taesd-sd3.gguf", "taesd3.gguf"};
            break;

        case LLAMA_DIFFUSION_FLUX:
        case LLAMA_DIFFUSION_FLUX2_DEV:
        case LLAMA_DIFFUSION_FLUX2_KLEIN:
        case LLAMA_DIFFUSION_FLUX_KONTEXT:
        case LLAMA_DIFFUSION_Z_IMAGE:
        case LLAMA_DIFFUSION_LUMINA2:
        case LLAMA_DIFFUSION_CHROMA:
        case LLAMA_DIFFUSION_AURAFLOW:
            taesd_candidates = {"taesd-flux.gguf", "taef1.gguf"};
            break;

        default:
            // For models with unknown latent channels, try all variants
            taesd_candidates = {"taesd-flux.gguf", "taesd-sd3.gguf", "taesd-sd.gguf", "taesd-sdxl.gguf"};
            break;
    }

    // Search in model directory
    std::string model_dir = std::filesystem::path(mpath).parent_path().string();
    namespace fs = std::filesystem;
    std::error_code ec;

    for (const auto & candidate : taesd_candidates) {
        std::string taesd_path = model_dir + "/" + candidate;
        if (fs::exists(taesd_path, ec)) {
            LOG_INF("%s: found TAESD at '%s', loading...\n", __func__, taesd_path.c_str());
            taesd = llama_taesd_load(taesd_path.c_str());
            if (taesd) {
                LOG_INF("%s: TAESD loaded — streaming previews enabled\n", __func__);
                return;
            }
            LOG_WRN("%s: failed to load TAESD from '%s'\n", __func__, taesd_path.c_str());
        }
    }

    // Also check HF cache directory
    std::string cache_dir = fs_get_cache_directory();
    if (!cache_dir.empty()) {
        for (const auto & candidate : taesd_candidates) {
            std::string cache_path = cache_dir + candidate;
            if (fs::exists(cache_path, ec)) {
                LOG_INF("%s: found TAESD in cache at '%s', loading...\n", __func__, cache_path.c_str());
                taesd = llama_taesd_load(cache_path.c_str());
                if (taesd) {
                    LOG_INF("%s: TAESD loaded from cache — streaming previews enabled\n", __func__);
                    return;
                }
            }
        }
    }

    LOG_INF("%s: no TAESD model found for streaming previews (looked in '%s')\n",
            __func__, model_dir.c_str());
}

void server_diffusion_ctx::unload() {
    std::lock_guard<std::mutex> lock(mtx);

    if (taesd != nullptr) {
        llama_taesd_free(taesd);
        taesd = nullptr;
    }
    if (ctx != nullptr) {
        llama_diffusion_free(ctx);
        ctx = nullptr;
        model_path.clear();
        lora_path.clear();
        lora_scale = 1.0f;
        LOG_INF("%s: unloaded diffusion model\n", __func__);
    }
}

//
// ── Registry architecture string -> diffusion type ──────────────────────────
//
// The registry never loads weights, so it holds the architecture STRING read
// out of `diffusion.type` / `general.architecture`, not the enum the pipeline
// works in. /v1/diffusion/models has to answer capability questions about
// models that are not loaded, so the string is mapped back here. Both
// vocabularies are accepted: the converter's `diffusion.type` values and the
// looser `general.architecture` spellings other converters write.
//
// Anything unrecognised is LLAMA_DIFFUSION_UNKNOWN, whose capabilities
// are all false -- an unidentified file must not be advertised as editable.
//
// SISTER TABLE: category_from_architecture() in server-diffusion-models.cpp
// maps the SAME strings to diffusion_model_category, and a string missing
// there drops the model out of the catalogue entirely. The two are held in
// agreement by test_arch_tables_agree_on_image_models in
// tools/server/tests/unit/test_router_diffusion.py -- add a string to BOTH.
static enum llama_diffusion_type diffusion_type_from_architecture(const std::string & arch_raw) {
    std::string a = arch_raw;
    std::transform(a.begin(), a.end(), a.begin(), ::tolower);

    // Stable Diffusion U-Nets
    if (a == "sd15" || a == "sd1" || a == "sd" || a == "sdv1" ||
        a == "stable-diffusion" || a == "stable_diffusion" || a == "sd.cpp") { return LLAMA_DIFFUSION_SD15; }
    if (a == "sd20" || a == "sd2" || a == "sd2.0" || a == "sd2.1")           { return LLAMA_DIFFUSION_SD20; }
    if (a == "sdxl" || a == "sd_xl" || a == "sdxl_base")                     { return LLAMA_DIFFUSION_SDXL; }
    if (a == "sdxl_turbo")                                                   { return LLAMA_DIFFUSION_SDXL_TURBO; }
    if (a == "sdxl_lightning")                                               { return LLAMA_DIFFUSION_SDXL_LIGHTNING; }
    if (a == "playground_v25" || a == "playground")                          { return LLAMA_DIFFUSION_PLAYGROUND_V25; }
    if (a == "kolors")                                                       { return LLAMA_DIFFUSION_KOLORS; }
    if (a == "kandinsky3")                                                   { return LLAMA_DIFFUSION_KANDINSKY3; }
    if (a == "cascade")                                                      { return LLAMA_DIFFUSION_CASCADE; }
    if (a == "deepfloyd_if" || a == "deepfloyd-if")                          { return LLAMA_DIFFUSION_DEEPFLOYD_IF; }

    // FLUX family
    if (a == "flux" || a == "flux1" || a == "flux_dev" || a == "flux_schnell") { return LLAMA_DIFFUSION_FLUX; }
    if (a == "flux2_dev" || a == "flux2-dev")                                { return LLAMA_DIFFUSION_FLUX2_DEV; }
    if (a == "flux2_klein" || a == "flux2-klein")                            { return LLAMA_DIFFUSION_FLUX2_KLEIN; }
    if (a == "flux_kontext" || a == "flux-kontext")                          { return LLAMA_DIFFUSION_FLUX_KONTEXT; }
    if (a == "chroma")                                                       { return LLAMA_DIFFUSION_CHROMA; }

    // MMDiT / SD3 family
    if (a == "sd3" || a == "sd3_medium")                                     { return LLAMA_DIFFUSION_SD3_MEDIUM; }
    if (a == "sd3_large")                                                    { return LLAMA_DIFFUSION_SD3_LARGE; }
    if (a == "sd35" || a == "sd3.5" || a == "sd35_medium")                   { return LLAMA_DIFFUSION_SD35_MEDIUM; }
    if (a == "sd35_large")                                                   { return LLAMA_DIFFUSION_SD35_LARGE; }
    if (a == "sd35_large_turbo")                                             { return LLAMA_DIFFUSION_SD35_LARGE_TURBO; }
    if (a == "qwen_image")                                                   { return LLAMA_DIFFUSION_QWEN_IMAGE; }
    if (a == "qwen_image_edit")                                              { return LLAMA_DIFFUSION_QWEN_IMAGE_EDIT; }
    if (a == "qwen_image_21" || a == "qwen_image_2.1" || a == "qwen-image-2.1") { return LLAMA_DIFFUSION_QWEN_IMAGE_21; }
    if (a == "auraflow")                                                     { return LLAMA_DIFFUSION_AURAFLOW; }

    // Single-stream / cross-attention DiTs
    if (a == "z_image")                                                      { return LLAMA_DIFFUSION_Z_IMAGE; }
    if (a == "krea2")                                                        { return LLAMA_DIFFUSION_KREA2_TURBO; }
    if (a == "lumina2")                                                      { return LLAMA_DIFFUSION_LUMINA2; }
    if (a == "sana")                                                         { return LLAMA_DIFFUSION_SANA; }
    if (a == "pixart" || a == "pixart_sigma" || a == "pixart-sigma")         { return LLAMA_DIFFUSION_PIXART_SIGMA; }
    if (a == "pixart_alpha" || a == "pixart-alpha")                          { return LLAMA_DIFFUSION_PIXART_ALPHA; }
    if (a == "hunyuan_dit" || a == "hunyuan-dit")                            { return LLAMA_DIFFUSION_HUNYUAN_DIT; }

    // Video
    if (a == "wan" || a == "wan2")                                           { return LLAMA_DIFFUSION_WAN; }
    if (a == "wan_moe" || a == "wan-moe")                                    { return LLAMA_DIFFUSION_WAN_MOE; }
    if (a == "hunyuan_video" || a == "hunyuan-video" || a == "hunyuanvideo") { return LLAMA_DIFFUSION_HUNYUAN_VIDEO; }
    if (a == "ltx_video" || a == "ltx-video" || a == "ltxvideo" || a == "ltxv") { return LLAMA_DIFFUSION_LTX_VIDEO; }
    if (a == "mochi" || a == "mochi1")                                       { return LLAMA_DIFFUSION_MOCHI; }
    if (a == "opensora")                                                     { return LLAMA_DIFFUSION_OPENSORA; }
    if (a == "latte")                                                        { return LLAMA_DIFFUSION_LATTE; }
    if (a == "modelscope")                                                   { return LLAMA_DIFFUSION_MODELSCOPE; }

    return LLAMA_DIFFUSION_UNKNOWN;
}

// ONE serializer, two sources. The shape a client parses must not depend on
// which of them answered.
static json diffusion_capabilities_to_json(const struct llama_diffusion_capabilities & caps) {
    return json{
        {"txt2img",              caps.txt2img},
        {"edit",                 caps.edit},
        {"max_reference_images", caps.max_reference_images},
        // Whether this type's LOAD PATH merges a LoRA. False means a `lora` on
        // the request is refused with a 400 instead of being accepted and
        // ignored -- see llama_diffusion_capabilities::lora.
        {"lora",                 caps.lora},
    };
}

// What a model FILE promises, from its type alone.
static json diffusion_capabilities_json(enum llama_diffusion_type type) {
    return diffusion_capabilities_to_json(llama_diffusion_type_capabilities(type));
}

// What the LOADED context promises: identical to the per-type answer except for
// Krea-2 with an in-context adapter merged (and a vision tower present), which
// gains `edit` and `max_reference_images`. See
// llama_diffusion_context_capabilities.
static json diffusion_context_capabilities_json(const struct llama_diffusion_ctx * ctx) {
    return diffusion_capabilities_to_json(llama_diffusion_context_capabilities(ctx));
}

// WHICH ADAPTER PRODUCED THIS IMAGE, in the terms the API accepts back.
//
// `path` is what is RESIDENT at record time -- the adapter actually merged into
// the weights that rendered, not the one the request named -- so an adapter left
// merged by an earlier /lora/load is recorded too.
//
// The NAME is the registry id (the adapter's installed filename), because that
// is the only spelling `lora: {"name": ...}` takes on a later request: a row
// that records the filesystem path alone cannot be sent back, which is what
// made "render this again with the same adapter" silently render the base model.
//
// No adapter records as `null`, not as `{"path": "", "scale": 1.0}`. An empty
// path inside an object reads as a malformed record; null is the fact.
static json lora_params_record(const server_diffusion_model_registry & registry,
                               const std::string & path, float scale) {
    if (path.empty()) {
        return nullptr;
    }
    diffusion_model_info info;
    const std::string name = registry.get_model(path, info)
        ? info.id
        : std::filesystem::path(path).filename().string();
    return json{{"name", name}, {"path", path}, {"scale", scale}};
}

// The adapter a history row was recorded with, hoisted to the top level of that
// row as `lora` (its name) and `lora_scale` -- the shape
// GET /v1/videos/models/status already reports.
//
// Reading it from `params.lora` rather than re-deriving it means ROWS WRITTEN
// BEFORE lora_params_record() existed also answer: those carry a path and no
// name, and the installed filename is its basename. Both keys are ALWAYS
// present: absent would read as "this server does not know", while null is the
// positive statement that no adapter was merged.
static void annotate_history_lora(json & row) {
    json name  = nullptr;
    json scale = nullptr;
    const auto params = row.find("params");
    if (params != row.end() && params->is_object()) {
        const auto lora = params->find("lora");
        if (lora != params->end() && lora->is_object()) {
            std::string id = lora->value("name", std::string());
            if (id.empty()) {
                const std::string path = lora->value("path", std::string());
                if (!path.empty()) {
                    id = std::filesystem::path(path).filename().string();
                }
            }
            if (!id.empty()) {
                name = id;
                // The recorded number VERBATIM, not re-read through a float:
                // round-tripping 0.8 through float prints 0.800000011920929.
                const auto s = lora->find("scale");
                scale = (s != lora->end() && s->is_number()) ? *s : json(1.0);
            }
        }
    }
    row["lora"]       = name;
    row["lora_scale"] = scale;
}

//
// server_diffusion_routes implementation
//

server_diffusion_routes::server_diffusion_routes(const common_params & params,
                                                   server_download_manager * download_mgr)
    : params(params), download_mgr(download_mgr) {
    image_artifacts = std::make_shared<server_image_artifacts>(params.image_artifacts_dir.empty()
        ? (std::filesystem::path(fs_get_cache_directory()) / "images" / std::to_string(params.port)).string()
        : params.image_artifacts_dir);


    // Load diffusion model if specified in params
    if (!params.diffusion_model.empty()) {
        bool loaded = false;

        // Detect if path is a single GGUF file or a directory
        bool is_gguf = params.diffusion_model.size() > 5 &&
            params.diffusion_model.substr(params.diffusion_model.size() - 5) == ".gguf";

        if (is_gguf) {
            // Single GGUF file (unified format) — uses auto-discovery for tokenizer, text encoders
            loaded = diffusion_ctx.load(params.diffusion_model);
            // Apply explicit tokenizer paths if provided (auto-discovery may not find them)
            if (loaded && diffusion_ctx.ctx &&
                !params.diffusion_vocab.empty() && !params.diffusion_merges.empty()) {
                llama_diffusion_load_tokenizer(
                    diffusion_ctx.ctx,
                    params.diffusion_vocab.c_str(),
                    params.diffusion_merges.c_str());
            }
        } else if (!params.diffusion_vocab.empty() || !params.diffusion_merges.empty()) {
            // Directory with explicit tokenizer paths
            loaded = diffusion_ctx.load_from_dir(
                params.diffusion_model,
                params.diffusion_vocab,
                params.diffusion_merges
            );
        } else {
            // Directory without tokenizer paths
            loaded = diffusion_ctx.load_from_dir(params.diffusion_model, "", "");
        }

        if (!loaded) {
            LOG_WRN("%s: failed to load diffusion model, image endpoints will return errors\n", __func__);
        } else if (diffusion_ctx.ctx) {
            // Apply memory optimization parameters from CLI
            if (params.diffusion_vae_tile_size > 0 || params.diffusion_denoise_tile_size > 0 || params.diffusion_cpu_offload) {
                struct llama_memory_params mem_params = llama_diffusion_get_memory_params(diffusion_ctx.ctx);
                if (params.diffusion_vae_tile_size > 0) {
                    mem_params.vae_tile_size = params.diffusion_vae_tile_size;
                }
                if (params.diffusion_denoise_tile_size > 0) {
                    mem_params.denoise_tile_size = params.diffusion_denoise_tile_size;
                    mem_params.denoise_tile_overlap = 128;
                }
                if (params.diffusion_cpu_offload) {
                    mem_params.cpu_offload = true;
                }
                llama_diffusion_set_memory_params(diffusion_ctx.ctx, mem_params);
            }
        }
    }

    // Load TAESD model for preview decode
    if (!params.taesd_model.empty()) {
        // Explicit path from --taesd-model flag
        diffusion_ctx.taesd = llama_taesd_load(params.taesd_model.c_str());
        if (diffusion_ctx.taesd) {
            LOG_INF("%s: loaded TAESD model from '%s' for streaming previews\n", __func__, params.taesd_model.c_str());
        } else {
            LOG_WRN("%s: failed to load TAESD model from '%s', streaming previews will be disabled\n", __func__, params.taesd_model.c_str());
        }
    } else if (diffusion_ctx.ctx && diffusion_ctx.taesd == nullptr) {
        // Auto-discover TAESD in model directory
        diffusion_ctx.auto_load_taesd(params.diffusion_model);
    }

    //
    // POST /v1/images/generations
    //
    // OpenAI-compatible image generation endpoint
    //
    // Request body:
    // {
    //   "prompt": "a photo of a cat",
    //   "model": "sd15|sdxl|flux",       // optional, for routing
    //   "n": 1,                           // number of images to generate
    //   "size": "512x512",                // WxH format
    //   "response_format": "url|b64_json" // how to return the image
    //   "negative_prompt": "...",         // optional, llama extension
    //   "steps": 20,                      // optional, llama extension
    //   "cfg_scale": 7.5,                 // optional, llama extension
    //   "seed": -1                        // optional, llama extension
    // }
    //
    // Response:
    // {
    //   "created": 1234567890,
    //   "data": [
    //     { "url": "..." } or { "b64_json": "..." }
    //   ]
    // }
    //
    this->post_images_generations = [this](const server_http_req & req) -> server_http_res_ptr {
        // BEFORE anything else, including whether a model is loaded: a training
        // job may have been given the model file this server would otherwise
        // render with, and "no model loaded" would be the wrong story.
        if (const std::string tjob = diffusion_train_active_job(); !tjob.empty()) {
            return diffusion_training_busy(tjob);
        }

        // Claim preparation before resetting cancellation or loading a model.
        // A second generation cannot erase Stop while the first is loading.
        diffusion_generation_admission admission(diffusion_ctx.generation_admission_mtx,
                                                  diffusion_ctx.is_generating,
                                                  diffusion_ctx.cancel_requested,
                                                  diffusion_ctx.is_preparing_generation);
        if (!admission) {
            return make_error("Generation already in progress", 503);
        }
        if (const std::string tjob = diffusion_train_active_job(); !tjob.empty()) {
            return diffusion_training_busy(tjob);
        }

        // Parse request body
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception & e) {
            return make_error(std::string("Invalid JSON: ") + e.what(), 400);
        }

        // AN UNKNOWN KEY IS A 400, NOT A SHRUG. Found the hard way during the
        // FLUX.2 Klein rollout: {"width": 768, "height": 768} rendered at the
        // DEFAULT 512x512 with nothing in the response to say so, because this
        // handler only read "size" and silently dropped everything else --
        // width/height being the natural guess, since the RESPONSES report
        // dimensions as exactly those integer fields. The same shrug also
        // swallowed every typo ("step", "cfg", "sizes"). Refusing with the key
        // named is the only answer that cannot mislead; the accepted list is
        // in the error so the caller is unblocked by the refusal itself.
        {
            static const char * accepted[] = {
                "prompt", "model", "n", "size", "width", "height",
                "response_format", "negative_prompt", "steps", "cfg_scale",
                "seed", "stream", "preview_interval", "denoise_tile_size", "sampler", "eta",
                "denoise_tile_overlap", "lora", "loras", "references",
            };
            for (const auto & item : body.items()) {
                bool known = false;
                for (const char * k : accepted) {
                    if (item.key() == k) { known = true; break; }
                }
                if (!known) {
                    std::string list;
                    for (const char * k : accepted) {
                        if (!list.empty()) list += ", ";
                        list += k;
                    }
                    return make_error(
                        "Unknown parameter '" + item.key() + "'. This endpoint reads: " +
                        list + ". Unknown keys are refused rather than silently "
                        "ignored, so a typo cannot render with defaults.", 400);
                }
            }
        }

        // Validate experimental sampling before any expensive model selection.
        if (body.contains("sampler") && !body["sampler"].is_string()) {
            return make_error("'sampler' must be a string", 400);
        }
        const std::string sampler = json_value(body, "sampler", std::string("euler"));
        if (sampler != "euler" && sampler != "euler_ancestral") {
            return make_error("'sampler' must be 'euler' or 'euler_ancestral'", 400);
        }
        const bool ancestral = sampler == "euler_ancestral";
        if (body.contains("eta") && (!ancestral || !body["eta"].is_number())) {
            return make_error("'eta' requires sampler 'euler_ancestral' and must be a number in [0,1]", 400);
        }
        const float eta = json_value(body, "eta", ancestral ? 1.0f : 0.0f);
        if (!std::isfinite(eta) || eta < 0 || eta > 1) {
            return make_error("'eta' must be finite and in [0,1]", 400);
        }
        if (body.contains("seed") && (!body["seed"].is_number_integer() ||
            (body["seed"].is_number_unsigned() && body["seed"].get<uint64_t>() > (uint64_t)INT64_MAX))) {
            return make_error("'seed' must be an int64 integer", 400);
        }
        int64_t seed = json_value(body, "seed", (int64_t)-1);
        if (body.contains("n") && (!body["n"].is_number_integer() || body["n"] < 1 ||
                                   body["n"] > MAX_IMAGES_PER_REQUEST)) {
            return make_error("'n' must be an integer between 1 and " + std::to_string(MAX_IMAGES_PER_REQUEST), 400);
        }
        int n = json_value(body, "n", 1);
        if (n < 1 || n > MAX_IMAGES_PER_REQUEST) {
            return make_error("'n' must be between 1 and " + std::to_string(MAX_IMAGES_PER_REQUEST), 400);
        }
        if (seed < -1 || (seed >= 0 && seed > INT64_MAX - (n - 1))) {
            return make_error("'seed' must be -1 or non-negative, and seed + n - 1 must fit int64", 400);
        }
        const llama_krea2_sampling_options sampling = {eta};

        // Extract parameters
        std::string prompt = json_value(body, "prompt", std::string());
        if (prompt.empty()) {
            return make_error("'prompt' is required", 400);
        }

        // Geometry: "size" ("WxH", OpenAI style) or the width/height integer
        // pair the responses use. Half a pair is a refusal, and two geometries
        // that disagree are a contradiction to be named, not a precedence rule
        // to be guessed at.
        const bool has_width  = body.contains("width");
        const bool has_height = body.contains("height");
        if (has_width != has_height) {
            return make_error("'width' and 'height' must be given together "
                              "(or use 'size' as 'WxH')", 400);
        }
        int width = 512, height = 512;
        std::string size_str = json_value(body, "size", std::string("512x512"));
        if (!parse_size(size_str, width, height)) {
            return make_error("Invalid 'size' format, expected 'WxH' (e.g., '512x512')", 400);
        }
        if (has_width) {
            if (!body["width"].is_number_integer() || !body["height"].is_number_integer()) {
                return make_error("'width' and 'height' must be integers", 400);
            }
            const int pw = body["width"].get<int>();
            const int ph = body["height"].get<int>();
            if (body.contains("size") && (pw != width || ph != height)) {
                return make_error(
                    "Conflicting geometry: size is '" + size_str + "' but width/height are " +
                    std::to_string(pw) + "x" + std::to_string(ph) +
                    ". Send one of them.", 400);
            }
            width  = pw;
            height = ph;
            if (width < MIN_DIMENSION || width > MAX_DIMENSION ||
                height < MIN_DIMENSION || height > MAX_DIMENSION) {
                return make_error("'width' and 'height' must be between " +
                                  std::to_string(MIN_DIMENSION) + " and " +
                                  std::to_string(MAX_DIMENSION), 400);
            }
        }


        // Auto-load model if a different one is requested.
        //
        // AN UNRESOLVABLE `model` IS A 400, NOT A SHRUG. This used to fall
        // through silently: a request naming a model the registry does not know
        // generated with whatever happened to be resident and returned 200, so
        // the caller got a different model than it asked for with nothing in the
        // response to say so. It bit in production -- the registry keys on the
        // installed FILENAME, so the natural short name "sd15-llama" does
        // not resolve, and on a warm host that silently produced sd15 output
        // labelled as a successful request for something else. Refusing is the
        // only answer that cannot mislead.
        //
        // MODEL AND LoRA ARE RESOLVED TOGETHER, then applied as one triple.
        // Merge-on-load means the LoRA is part of the identity of the resident
        // model, so the swap decision cannot be made from the model name alone
        // -- and the LoRA's compatibility has to be judged against the model
        // this request will RUN ON, which may be one it is asking to load.
        std::string requested_model = json_value(body, "model", std::string());
        // ONE snapshot of the resident triple for this whole decision. Calling
        // the getters repeatedly would read a value a concurrent swap can move
        // between the reads.
        const auto resident = diffusion_ctx.get_resident();
        diffusion_model_info target_info;
        bool have_target = false;
        if (!requested_model.empty() && !is_legacy_image_model_alias(requested_model)) {
            if (!registry.get_model(requested_model, target_info)) {
                return make_error(
                    "Unknown model '" + requested_model + "'. Request an image model by its "
                    "installed filename (for example 'sd15-llama-q8_0.gguf'); "
                    "GET /v1/diffusion/models lists everything the server has indexed.", 400);
            }
            have_target = true;
        } else if (!resident.model_path.empty()) {
            // The resident model, when the registry knows it. A model loaded
            // from a component DIRECTORY has no registry row; the LoRA checks
            // are then skipped and the merge itself refuses, which is the same
            // answer one step later.
            have_target = registry.get_model(resident.model_path, target_info);
        }

        if (body.contains("sampler") && have_target) {
            const auto type = target_info.diffusion_type >= 0
                ? (llama_diffusion_type) target_info.diffusion_type
                : diffusion_type_from_architecture(target_info.architecture);
            if (type != LLAMA_DIFFUSION_KREA2_TURBO && type != LLAMA_DIFFUSION_KREA2_BASE) {
                return make_error("'sampler' selection is supported only for Krea2 text-to-image", 400);
            }
        }

        lora_selection lora;
        if (auto err = resolve_lora_selection(body, have_target ? &target_info : nullptr, lora)) {
            return err;
        }
        // A prior explicit /lora/load is sticky for subsequent generations
        // unless the caller explicitly unloads it or names another adapter.
        if (lora.id.empty() && !resident.lora_path.empty()) {
            lora.id = resident.lora_path;
            lora.path = resident.lora_path;
            lora.scale = resident.lora_scale;
            // `in_context` comes off the registry row, and this path skipped
            // resolve_lora_selection entirely -- so without this lookup a
            // sticky adapter is indistinguishable from an ordinary style LoRA
            // and the referenceless warning below never fires for it.
            diffusion_model_info sticky_info;
            if (registry.get_model(lora.path, sticky_info)) {
                lora.in_context = sticky_info.lora_in_context;
                // And the id the CALLER would recognise. `resident.lora_path`
                // is an absolute path, and it reaches the user verbatim in the
                // warning below.
                if (!sticky_info.id.empty()) lora.id = sticky_info.id;
            }
        }

        {
            const std::string want_path =
                have_target ? target_info.path : resident.model_path;
            const std::string label =
                !requested_model.empty() ? requested_model
                                         : (have_target ? target_info.id : want_path);
            if (auto err = apply_model_selection(want_path, label, lora)) {
                return err;
            }
        }

        // Loading cannot be interrupted, but Stop during loading must prevent sampling.
        if (diffusion_ctx.cancel_requested.load()) {
            return make_error("Image generation cancelled before sampling", 409);
        }

        // Check if diffusion model is loaded
        if (!diffusion_ctx.is_ready()) {
            return make_error("No diffusion model loaded. Start server with --diffusion-model or specify 'model' in request", 503);
        }

        const auto sampling_type = llama_diffusion_get_params(diffusion_ctx.ctx).type;
        const bool sampling_krea2 = sampling_type == LLAMA_DIFFUSION_KREA2_BASE ||
                                    sampling_type == LLAMA_DIFFUSION_KREA2_TURBO;
        if (body.contains("sampler") && !sampling_krea2) {
            return make_error("'sampler' selection is supported only for Krea2 text-to-image", 400);
        }

        std::string negative_prompt = json_value(body, "negative_prompt", std::string());


        // Validate dimensions (must be multiple of DIFFUSION_BLOCK_SIZE)
        if (width % DIFFUSION_BLOCK_SIZE != 0 || height % DIFFUSION_BLOCK_SIZE != 0) {
            return make_error("Width and height must be multiples of " + std::to_string(DIFFUSION_BLOCK_SIZE), 400);
        }

        std::string response_format = json_value(body, "response_format", std::string("b64_json"));
        if (response_format != "url" && response_format != "b64_json") {
            return make_error("'response_format' must be 'url' or 'b64_json'", 400);
        }

        // Llama extensions
        int steps = json_value(body, "steps", 0);      // 0 = use model default
        float cfg_scale = json_value(body, "cfg_scale", 0.0f);  // 0 = use model default
        bool stream = json_value(body, "stream", false);
        int preview_interval = json_value(body, "preview_interval", 2);
        int denoise_tile_size = json_value(body, "denoise_tile_size", 0);

        // P2-5. 0 keeps meaning "use the model's default" on all three, which is
        // the documented contract; any other out-of-range value is refused, in a
        // sentence that names the range so the caller can act on it.
        if (steps != 0 && (steps < MIN_STEPS || steps > MAX_STEPS)) {
            return make_error("'steps' must be between " + std::to_string(MIN_STEPS) + " and " +
                              std::to_string(MAX_STEPS) + " (or 0 to use the model's default)", 400);
        }
        if (cfg_scale != 0.0f && (cfg_scale < MIN_CFG_SCALE || cfg_scale > MAX_CFG_SCALE)) {
            return make_error("'cfg_scale' must be between " + std::to_string((int) MIN_CFG_SCALE) +
                              " and " + std::to_string((int) MAX_CFG_SCALE) +
                              " (or 0 to use the model's default)", 400);
        }
        // Reported only after the range check above, so an out-of-range value
        // is still a refusal rather than a warning about a value never used.
        json warnings = json::array();
        warn_if_cfg_scale_ignored(warnings, body, sampling_type, cfg_scale);

        // THIS ENDPOINT TAKES NO REFERENCE IMAGE, so an in-context adapter
        // merged for it has half of itself doing nothing -- see
        // lora_in_context_unused_warning in server-diffusion-models.h for what
        // that means and why the measured copy-verbatim floor is deliberately
        // NOT repeated here. `false` is the literal truth of the route, not a
        // default: /v1/images/generations has no `images` field to read.
        if (const std::string w = lora_in_context_unused_warning(
                lora.id, lora.in_context, /*request_has_references=*/false, lora.scale);
            !w.empty()) {
            warnings.push_back(make_warning("lora_in_context_without_reference", w));
            fprintf(stderr, "%s\n", w.c_str());
        }

        // -1 is the documented "pick one for me". Anything else must be a value
        // the RNG can actually be seeded with.
        if (seed < -1) {
            return make_error("'seed' must be -1 (random) or a non-negative integer", 400);
        }
        if (denoise_tile_size < 0 || denoise_tile_size > MAX_DENOISE_TILE) {
            return make_error("'denoise_tile_size' must be between 0 (off) and " +
                              std::to_string(MAX_DENOISE_TILE), 400);
        }

        // Apply per-request denoise tiling if specified
        if (denoise_tile_size > 0) {
            struct llama_memory_params mem_params = llama_diffusion_get_memory_params(diffusion_ctx.ctx);
            mem_params.denoise_tile_size = denoise_tile_size;
            mem_params.denoise_tile_overlap = json_value(body, "denoise_tile_overlap", 128);
            llama_diffusion_set_memory_params(diffusion_ctx.ctx, mem_params);
        }

        // Set up progress tracking - initialize values before callback registration
        diffusion_ctx.current_step.store(0);
        diffusion_ctx.total_steps.store(steps > 0 ? steps : 20);

        // Set progress callback before marking as generating
        llama_diffusion_set_progress_callback(diffusion_ctx.ctx, progress_callback, &diffusion_ctx);

        // Admission reset cancellation before loading; preserve any Stop received since.
        diffusion_ctx.is_generating.store(true);
        admission.preparation_complete();

        // Generate images
        // Record the actual ancestral seed; zero is valid and is never a sentinel.
        if (ancestral && seed < 0) seed = (int64_t)std::random_device{}();

        int64_t created = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();

        // Persist generation to database
        std::string gen_id = "img-" + random_string();
        std::shared_ptr<image_artifact_run> artifact_run;
        {
            json gen_params = {
                {"width", width}, {"height", height}, {"steps", steps},
                {"cfg_scale", cfg_scale}, {"seed", seed}, {"n", n},
                {"stream", stream}
            };
            if (sampling_krea2) {
                gen_params["sampler"] = sampler;
                gen_params["eta"] = eta;
            }
            gen_params["lora"] = lora_params_record(registry, diffusion_ctx.get_lora_path(),
                                                    diffusion_ctx.get_lora_scale());
            gen_params["image_conditioned"] = false;
            artifact_run = std::make_shared<image_artifact_run>(image_artifacts,
                image_artifacts->begin(gen_id, diffusion_ctx.get_model_path(), created,
                                       prompt, negative_prompt, gen_params));
            db_generation_create(this->db, gen_id, "image",
                                 diffusion_ctx.get_model_path(), created,
                                 prompt, negative_prompt, gen_params);
        }

        if (stream) {
            // SSE streaming mode: send preview images during denoising

            // Set up SSE queue
            auto sse_queue = std::make_shared<diffusion_sse_queue>();
            diffusion_ctx.sse_queue = sse_queue;
            sse_queue->push(format_oai_sse(json{{"id", gen_id}, {"status", "pending"}}));

            // Set up preview callback if TAESD is available AND the caller wants
            // previews.
            //
            // P2-9: `preview_interval <= 0` now means "progress only, no
            // previews", and is honoured. It has to be a separate switch from
            // `stream`, because `stream` is what carries the PROGRESS events --
            // a client that turns previews off to save bandwidth (or because
            // this host has no TAESD) must not thereby lose its progress bar and
            // its ETA, which is precisely what makes a slow render look like a
            // hung one.
            if (diffusion_ctx.taesd && preview_interval > 0) {
                llama_diffusion_set_preview_callback(
                    diffusion_ctx.ctx,
                    preview_callback,
                    &diffusion_ctx,
                    diffusion_ctx.taesd,
                    preview_interval);
            }

            // Capture parameters for the generation thread
            auto * diff_ctx_ptr = &diffusion_ctx;
            auto * db_ptr = this->db;
            std::string prompt_copy = prompt;
            std::string neg_copy = negative_prompt;
            std::string gen_id_copy = gen_id;
            // By value: the handler returns as soon as the stream is wired, so
            // the thread cannot reference `warnings` on its stack.
            json warnings_copy = warnings;

            // Start generation in background thread
            std::thread gen_thread([diff_ctx_ptr, db_ptr, sse_queue, artifact_run, prompt_copy, neg_copy,
                                    gen_id_copy, width, height, steps, cfg_scale, seed, n, created, ancestral, sampling, sampling_krea2, sampler, warnings_copy]() {
                std::lock_guard<std::mutex> lock(diff_ctx_ptr->mtx);

                json final_data = json::array();
                bool failed = false;

                for (int i = 0; i < n && !failed; i++) {
                    if (diff_ctx_ptr->cancel_requested.load()) {
                        failed = true;
                        break;
                    }
                    int64_t img_seed = (seed >= 0) ? (seed + i) : -1;

                    struct llama_image * image = llama_diffusion_txt2img_with_sampling(
                        diff_ctx_ptr->ctx,
                        prompt_copy.c_str(),
                        neg_copy.empty() ? nullptr : neg_copy.c_str(),
                        width, height, steps, cfg_scale, img_seed, ancestral ? &sampling : nullptr);

                    if (image && image->data) {
                        std::vector<uint8_t> png_data(0);
                        int len = 0;
                        unsigned char * raw = llama_image_encode_png(image, &len);
                        if (raw && len > 0) {
                            png_data.assign(raw, raw + len);
                            free(raw);
                        }
                        llama_image_free(image);

                        if (!png_data.empty()) {
                            artifact_run->store->save_png(artifact_run->record, i, png_data);
                            std::string b64 = base64::encode(
                                reinterpret_cast<const char *>(png_data.data()), png_data.size());
                            json img_obj = {
                                {"b64_json", b64},
                                {"revised_prompt", prompt_copy}
                            };
                            final_data.push_back(img_obj);
                        } else {
                            failed = true;
                        }
                    } else {
                        if (image) llama_image_free(image);
                        failed = true;
                    }
                }

                // Disable preview callback
                llama_diffusion_set_preview_callback(diff_ctx_ptr->ctx, nullptr, nullptr, nullptr, 0);
                diff_ctx_ptr->sse_queue.reset();

                // Push final result, cancel notification, or error
                if (failed && diff_ctx_ptr->cancel_requested.load()) {
                    db_generation_fail(db_ptr, gen_id_copy, "Cancelled by user");
                    artifact_run->fail("Cancelled by user");
                    json cancel = {{"id", gen_id_copy}, {"cancelled", true}};
                    sse_queue->push(format_oai_sse(cancel));
                } else if (failed) {
                    db_generation_fail(db_ptr, gen_id_copy, "Image generation failed");
                    artifact_run->fail("Image generation failed");
                    json err = {{"id", gen_id_copy}, {"error", "Image generation failed"}};
                    sse_queue->push(format_oai_sse(err));
                } else {
                    int64_t completed_at = std::chrono::duration_cast<std::chrono::seconds>(
                        std::chrono::system_clock::now().time_since_epoch()).count();
                    db_generation_complete(db_ptr, gen_id_copy, completed_at,
                                           "", "", 0, "png", 0, 0);
                    json result = {
                        {"created", created},
                        {"data", final_data}
                    };
                    if (sampling_krea2) {
                        result["sampler"] = sampler;
                        result["eta"] = sampling.ancestral_eta;
                        if (seed >= 0) result["seed"] = seed;
                    }
                    if (!warnings_copy.empty()) result["warnings"] = warnings_copy;
                    artifact_run->complete(result);
                    sse_queue->push(format_oai_sse(result));
                }
                diff_ctx_ptr->is_generating.store(false);
                sse_queue->finish();
            });
            gen_thread.detach();

            // Return streaming response
            auto res = std::make_unique<server_http_res>();
            res->status = 200;
            res->content_type = "text/event-stream";
            res->headers["X-Generation-Id"] = gen_id;
            res->headers["Cache-Control"] = "no-cache";
            res->headers["Connection"] = "keep-alive";

            res->next = [sse_queue](std::string & output) -> bool {
                if (sse_queue->done && sse_queue->events.empty()) {
                    output = "data: [DONE]\n\n";
                    return false;
                }

                std::string event;
                if (sse_queue->pop(event, 200)) {
                    output = event;
                    // If queue is done after this event, signal end on next call
                    return true;
                }

                // Timeout — send empty keep-alive
                if (sse_queue->done) {
                    output = "data: [DONE]\n\n";
                    return false;
                }
                output = ": keep-alive\n\n";
                return true;
            };

            return res;
        }

        // Non-streaming mode: generate synchronously and return full result
        json data = json::array();
        {
            std::lock_guard<std::mutex> lock(diffusion_ctx.mtx);

            for (int i = 0; i < n; i++) {
                if (diffusion_ctx.cancel_requested.load()) {
                    artifact_run->fail("Cancelled by user");
                    diffusion_ctx.is_generating.store(false);
                    db_generation_fail(this->db, gen_id, "Cancelled by user");
                    return make_error("Image generation cancelled before sampling", 409);
                }
                // Use different seed for each image if seed is specified
                int64_t img_seed = (seed >= 0) ? (seed + i) : -1;

                struct llama_image * image = llama_diffusion_txt2img_with_sampling(
                    diffusion_ctx.ctx,
                    prompt.c_str(),
                    negative_prompt.empty() ? nullptr : negative_prompt.c_str(),
                    width,
                    height,
                    steps,
                    cfg_scale,
                    img_seed, ancestral ? &sampling : nullptr
                );

                if (image == nullptr || image->data == nullptr) {
                    artifact_run->fail("Image generation failed");
                    diffusion_ctx.is_generating.store(false);
                    db_generation_fail(this->db, gen_id, "Image generation failed");
                    return make_error("Image generation failed", 500);
                }

                // Encode image
                std::vector<uint8_t> png_data = encode_png(image);
                llama_image_free(image);

                if (png_data.empty()) {
                    artifact_run->fail("Failed to encode image to PNG");
                    diffusion_ctx.is_generating.store(false);
                    db_generation_fail(this->db, gen_id, "Failed to encode image to PNG");
                    return make_error("Failed to encode image to PNG", 500);
                }

                const bool retained = artifact_run->store->save_png(artifact_run->record, i, png_data);
                json img_obj;
                if (response_format == "b64_json") {
                    img_obj["b64_json"] = encode_base64(png_data);
                } else {
                    img_obj["url"] = retained
                        ? server_image_artifacts::url(artifact_run->record["id"].get<std::string>(), i)
                        : "data:image/png;base64," + encode_base64(png_data);
                }

                img_obj["revised_prompt"] = prompt;
                data.push_back(img_obj);
            }
        }

        // Persist completion
        {
            int64_t completed_at = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
            db_generation_complete(this->db, gen_id, completed_at,
                                   "", "", 0, "png", 0, 0);
        }

        // Build response
        json response = {
            {"created", created},
            {"data", data}
        };
        artifact_run->complete(response);
        diffusion_ctx.is_generating.store(false);

        if (sampling_krea2) {
            response["sampler"] = sampler;
            response["eta"] = eta;
            if (seed >= 0) response["seed"] = seed;
        }
        if (!warnings.empty()) response["warnings"] = warnings;

        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->headers["X-Generation-Id"] = gen_id;
        res->data = safe_json_to_str(response);
        return res;
    };

    //
    // POST /v1/images/edits
    //
    // OpenAI-compatible image editing endpoint (img2img + inpainting +
    // reference conditioning)
    //
    // WHAT THE LOADED MODEL CAN DO DECIDES WHAT THIS ACCEPTS. The type's
    // capability contract (llama_diffusion_type_capabilities) is checked
    // before anything is decoded:
    //   * edit == false (Krea-2-Turbo, FLUX.2 Dev, FLUX Kontext, Sana,
    //     AuraFlow, PixArt-Alpha -- the DiT-only types no img2img branch
    //     names) -> HTTP 400 with code "unsupported_operation". The old
    //     behaviour was to fall through to the generic img2img path, find no
    //     U-Net for a single-stream DiT, and answer HTTP 500 "Image editing
    //     failed" (what the web UI hit on 2026-09-05).
    //   * more images than max_reference_images -> HTTP 400 naming both counts.
    //
    // Request body (JSON):
    // {
    //   "images": ["<base64>", ...],  // 1..max_reference_images reference images
    //   "image": "<base64>",      // alias for a one-element "images"; the two
    //                             // are mutually exclusive
    //   "mask": "<base64>",       // optional, for inpainting (white = repaint, black = keep)
    //   "prompt": "...",
    //   "n": 1,
    //   "size": "512x512",
    //   "response_format": "url|b64_json",
    //   "strength": 0.75,         // for img2img, how much to change (0=none, 1=full)
    //   "negative_prompt": "...",
    //   "steps": 20,
    //   "cfg_scale": 7.5,
    //   "seed": -1
    // }
    //
    this->post_images_edits = [this](const server_http_req & req) -> server_http_res_ptr {
        // See post_images_generations: the training job is named first.
        if (const std::string tjob = diffusion_train_active_job(); !tjob.empty()) {
            return diffusion_training_busy(tjob);
        }

        // Edits and text-to-image share cancellation ownership, including LoRA reloads.
        diffusion_generation_admission admission(diffusion_ctx.generation_admission_mtx,
                                                  diffusion_ctx.is_generating,
                                                  diffusion_ctx.cancel_requested,
                                                  diffusion_ctx.is_preparing_generation);
        if (!admission) {
            return make_error("Generation already in progress", 503);
        }
        if (const std::string tjob = diffusion_train_active_job(); !tjob.empty()) {
            return diffusion_training_busy(tjob);
        }

        // The request may name an edit model. Do not reject an empty resident
        // context before parsing it: the named model is loaded below, then the
        // capability check is performed against the model that will render.

        // Parse request body
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception & e) {
            return make_error(std::string("Invalid JSON: ") + e.what(), 400);
        }

        if (body.contains("sampler") || body.contains("eta")) {
            return make_error("'sampler' and 'eta' are supported only on /v1/images/generations", 400);
        }

        // ── NAMING THE EDIT MODEL ────────────────────────────────────────────
        //
        // This route used to take no `model`, so a caller that needed an
        // edit-capable checkpoint (a video pipeline whose checkpoint model is a
        // pre-merged in-context DiT) had no way to ask for one: the request
        // edited through whatever happened to be resident. The pipeline then
        // fell back to /v1/images/generations, which ACCEPTS `references` and
        // has no reference path at all -- every checkpoint still was drawn
        // without the subject it was told to preserve (2026-09-24, the
        // Yoruichi pipeline whose 9 stills did not resemble the reference).
        //
        // The named model is resolved and loaded HERE, before the capability
        // check below, because the capability being asked about is a property
        // of the model that will actually render. `model` accepts the same
        // installed filename form as /v1/images/generations.
        //
        // THE LOAD CARRIES THE REQUEST'S ADAPTER. This block used to apply an
        // EMPTY lora selection -- "load the named checkpoint clean" -- and the
        // krea2 block below then merged the adapter the request actually asked
        // for. That is two full DiT reloads per request: a bare load, then the
        // same file again with the merge. On the 48.92 video pipeline it ran
        // once per CHECKPOINT, so a 10-still pass paid 20 ~15 GB loads and the
        // GPU sat idle through most of it (2026-09-24: 22:34:49 without, then
        // 22:34:54 with, then again at 22:37:19 and 22:37:24). Resolving the
        // pair once here makes the later apply a no-op, because
        // ensure_model() compares the (model, lora, scale) triple under its own
        // lock and returns `unchanged` for a triple already resident.
        {
            const std::string requested_edit_model = json_value(body, "model", std::string());
            if (!requested_edit_model.empty() && !is_legacy_image_model_alias(requested_edit_model)) {
                diffusion_model_info edit_info;
                if (!registry.get_model(requested_edit_model, edit_info)) {
                    return make_error(
                        "Unknown model '" + requested_edit_model + "'. Request an image model by its "
                        "installed filename; GET /v1/diffusion/models lists everything the server "
                        "has indexed.", 400);
                }
                // Validate the adapter against the model this request will RUN
                // ON, not against whatever happened to be resident. An adapter
                // that does not belong on the named checkpoint is refused
                // before either file is read.
                lora_selection named_lora;
                if (auto err = resolve_lora_selection(body, &edit_info, named_lora)) {
                    return err;
                }
                if (auto err = apply_model_selection(edit_info.path, edit_info.id, named_lora)) {
                    return err;
                }
            }
        }

        // What the LOADED model can actually do. A text-to-image-only model is
        // refused here, by name, instead of being handed an init image it has
        // no path for.
        //
        // CONTEXT capabilities, not type capabilities: Krea-2 gains reference
        // images from a merged in-context adapter, so what this server can do
        // with the resident model is a property of the weights, not of the
        // architecture.
        if (!diffusion_ctx.is_ready()) {
            return make_error("No diffusion model loaded. Start server with --diffusion-model or specify 'model' in request", 503);
        }
        const enum llama_diffusion_type model_type =
            llama_diffusion_get_params(diffusion_ctx.ctx).type;
        const bool is_krea2 = (model_type == LLAMA_DIFFUSION_KREA2_TURBO ||
                               model_type == LLAMA_DIFFUSION_KREA2_BASE);
        struct llama_diffusion_capabilities caps =
            llama_diffusion_context_capabilities(diffusion_ctx.ctx);

        // ONE CASE DEFERS THIS REFUSAL: a krea2 model with no adapter merged
        // YET. The `lora` this request carries is what flips the capability, and
        // it is not merged until the selection is applied below -- so refusing
        // here would refuse the very request that makes the edit possible. The
        // krea2 block below refuses instead, naming the adapter, and the
        // capability is re-read from the MERGED state before anything renders.
        if (!caps.edit && !is_krea2) {
            const std::string msg = std::string(llama_diffusion_type_name(model_type)) +
                " does not support image editing or reference images (text-to-image only)";
            auto res = std::make_unique<server_http_res>();
            res->status = 400;
            res->data = safe_json_to_str(json{{"error", {
                {"message", msg},
                {"type",    "invalid_request_error"},
                {"code",    "unsupported_operation"},
            }}});
            return res;
        }


        // Extract parameters
        std::string prompt = json_value(body, "prompt", std::string());
        if (prompt.empty()) {
            return make_error("'prompt' is required", 400);
        }

        // ── Krea-2 reference controls ───────────────────────────────────────
        //
        // `grounding_px` is the longest side the Qwen3-VL vision tower sees a
        // reference at. The LIBRARY clamps an out-of-range value with a warning;
        // the API refuses it, because a client that asked for 4096 and silently
        // got 1024 has no way to learn that its request was not honoured.
        //
        // `ref_boost` is REFUSED for everyone: the DiT seam for it exists but
        // the bias is not implemented (Task 26 deferred it on cost -- an
        // O(seq^2) F32 graph input refilled every forward). Accepting and
        // ignoring it would silently render at the default 1.0 while the caller
        // believed the references had been boosted, which is exactly the class
        // of silence these refusals exist to prevent.
        int grounding_px = 0;
        if (body.contains("ref_boost") && !body["ref_boost"].is_null()) {
            auto res = std::make_unique<server_http_res>();
            res->status = 400;
            res->data = safe_json_to_str(json{{"error", {
                {"message", "'ref_boost' is not implemented on this server. The reference "
                            "workflow's 4.0 cannot be reproduced yet; references are "
                            "conditioned at the API default 1.0. Send the request without "
                            "'ref_boost' rather than being told it was honoured."},
                {"type",    "invalid_request_error"},
                {"code",    "unsupported_operation"},
            }}});
            return res;
        }
        if (body.contains("grounding_px") && !body["grounding_px"].is_null()) {
            if (!is_krea2) {
                auto res = std::make_unique<server_http_res>();
                res->status = 400;
                res->data = safe_json_to_str(json{{"error", {
                    {"message", "'grounding_px' applies only to Krea-2 reference images "
                                "(the resident model is " +
                                std::string(llama_diffusion_type_name(model_type)) + ")"},
                    {"type",    "invalid_request_error"},
                    {"code",    "unsupported_operation"},
                }}});
                return res;
            }
            if (!body["grounding_px"].is_number_integer()) {
                return make_error("'grounding_px' must be an integer", 400);
            }
            grounding_px = body["grounding_px"].get<int>();
            if (grounding_px < LLAMA_KREA2_GROUNDING_PX_MIN ||
                grounding_px > LLAMA_KREA2_GROUNDING_PX_MAX) {
                return make_error(
                    "'grounding_px' " + std::to_string(grounding_px) + " is outside [" +
                    std::to_string(LLAMA_KREA2_GROUNDING_PX_MIN) + ", " +
                    std::to_string(LLAMA_KREA2_GROUNDING_PX_MAX) + "]. The adapter was "
                    "trained at 384..768; bigger costs quadratically in encoder rows.", 400);
            }
        }

        // Reference images: "images" is the n-ary form, "image" the
        // one-element alias. Sending both is a contradiction, not a
        // precedence rule.
        std::vector<std::string> images_b64;
        // Optional labeled references (video-pipeline path): {label, image_b64}
        // objects. They are folded into images_b64, order preserved, so every
        // downstream check and decode sees them exactly like "images".
        if (body.contains("references")) {
            if (!body["references"].is_array())
                return make_error("'references' must be an array of {label, image_b64}", 400);
            for (const auto & el : body["references"]) {
                if (!el.is_object() || !el.contains("image_b64") || !el["image_b64"].is_string() || el["image_b64"].get<std::string>().empty())
                    return make_error("each reference must carry a non-empty 'image_b64'", 400);
                images_b64.push_back(el["image_b64"].get<std::string>());
            }
        }
        const bool has_images = body.contains("images") && !body["images"].is_null();
        const bool has_image  = body.contains("image")  && !body["image"].is_null();
        if (has_images && has_image) {
            return make_error("'image' and 'images' are mutually exclusive; send one of them", 400);
        }
        if (has_images) {
            if (!body["images"].is_array()) {
                return make_error("'images' must be an array of base64 strings", 400);
            }
            for (const auto & el : body["images"]) {
                if (!el.is_string()) {
                    return make_error("'images' must be an array of base64 strings", 400);
                }
                images_b64.push_back(el.get<std::string>());
            }
        } else if (has_image) {
            if (!body["image"].is_string()) {
                return make_error("'image' must be a base64 string", 400);
            }
            images_b64.push_back(body["image"].get<std::string>());
        }
        if (images_b64.empty() && !body.contains("references")) {
            return make_error("'images' (or 'image') is required (base64 encoded)", 400);
        }
        for (const auto & b64 : images_b64) {
            if (b64.empty()) {
                return make_error("'images' contains an empty entry", 400);
            }
        }
        // Per-request LoRA, same contract as /v1/images/generations. The target
        // is the `model` this request named (loaded above) or whatever is
        // resident -- and a request with no `lora` while one is merged reloads
        // the clean model rather than editing through someone else's style.
        //
        // THE ORDER MATTERS FOR KREA-2. Every krea2 refusal below is decided
        // from REGISTRY METADATA, before the adapter is merged: merging is a
        // 15 GB reload, and a request that was going to be refused anyway must
        // not cost the resident model. Only after they pass is the selection
        // applied, and only then is the capability re-read from the merged
        // state -- so `caps` from here on describes the weights that will
        // actually render.
        json warnings = json::array();
        {
            const auto resident = diffusion_ctx.get_resident();
            diffusion_model_info target_info;
            const bool have_target =
                registry.get_model(resident.model_path, target_info);
            lora_selection lora;
            if (auto err = resolve_lora_selection(body, have_target ? &target_info : nullptr, lora)) {
                return err;
            }

            // A PRE-MERGED in-context DiT (e.g. the fused krea2-turbo +
            // identity-edit checkpoint) already carries the reference-token
            // weights and reports edit capability itself; it needs no 'lora'
            // field. The empty-prompt check below only fires for models that
            // still require a runtime merge.
            const bool krea2_premerged_edit = llama_diffusion_context_capabilities(
                                                  diffusion_ctx.ctx).edit && !lora.present;
            if (is_krea2 && !krea2_premerged_edit) {
                // Krea-2's reference path IS the in-context adapter. Without one
                // the DiT has no reference-token block to attend with, so the
                // images would be attached to a model that cannot use them --
                // which renders a plausible image answering a different request.
                if (!lora.present) {
                    auto res = std::make_unique<server_http_res>();
                    res->status = 400;
                    res->data = safe_json_to_str(json{{"error", {
                        {"message", std::string(llama_diffusion_type_name(model_type)) +
                                    " takes reference images only through an IN-CONTEXT adapter, "
                                    "and this request names no 'lora'. Send "
                                    "\"lora\": {\"name\": \"<adapter>.gguf\"}; GET "
                                    "/v1/diffusion/models?category=lora lists them and the ones "
                                    "with \"lora_in_context\": true are the ones that take "
                                    "reference images."},
                        {"type",    "invalid_request_error"},
                        {"code",    "unsupported_operation"},
                    }}});
                    return res;
                }
                if (!lora.in_context) {
                    auto res = std::make_unique<server_http_res>();
                    res->status = 400;
                    res->data = safe_json_to_str(json{{"error", {
                        {"message", "LoRA '" + lora.id + "' is not an in-context adapter (its "
                                    "GGUF carries no lora.in_context=true), so it adds no "
                                    "reference-image path: it would merge, and the reference "
                                    "images would have nowhere to go. Use an identity-edit / "
                                    "style-reference adapter, or send this prompt to "
                                    "/v1/images/generations with no images."},
                        {"type",    "invalid_request_error"},
                        {"code",    "unsupported_operation"},
                    }}});
                    return res;
                }
                // The adapter is what raises the cap, so it is checked here
                // rather than against the not-yet-merged model's zero.
                caps.edit                 = true;
                caps.max_reference_images = LLAMA_KREA2_MAX_REFERENCE_IMAGES;
            }

            if ((int) images_b64.size() > caps.max_reference_images) {
                return make_error("too many reference images: " + std::to_string(images_b64.size()) +
                                  " > max_reference_images " +
                                  std::to_string(caps.max_reference_images), 400);
            }

            if (auto err = apply_model_selection(resident.model_path,
                                                 have_target ? target_info.id
                                                             : resident.model_path,
                                                 lora)) {
                return err;
            }
            if (diffusion_ctx.cancel_requested.load()) {
                return make_error("Image editing cancelled before sampling", 409);
            }
            if (!diffusion_ctx.is_ready()) {
                return make_error("No diffusion model loaded after applying the requested LoRA", 503);
            }

            // What is RESIDENT NOW, after the merge. The registry row said the
            // FILE claims to be in-context; this says the MERGED MODEL actually
            // is -- and it is also what catches the bundle that holds the
            // adapter but no vision tower, where the grounded encode has no way
            // to look at a reference. The cap does not move (both sides are
            // LLAMA_KREA2_MAX_REFERENCE_IMAGES), so only `edit` is re-read
            // as a refusal; the count was already bounded above.
            caps = llama_diffusion_context_capabilities(diffusion_ctx.ctx);
            if (!caps.edit) {
                // NAME THE TERM THAT IS ACTUALLY MISSING. Several independent
                // conditions land here -- the merged file disagreeing with the
                // registry row about `lora.in_context`, an absent vision tower,
                // a DiT that failed to load -- and asserting one of them from
                // the outside produces a confidently wrong diagnosis (telling
                // an operator to install an mmproj that is already there). The
                // library reports which one it was.
                const char * why =
                    llama_diffusion_reference_unavailable_reason(diffusion_ctx.ctx);
                auto res = std::make_unique<server_http_res>();
                res->status = 400;
                res->data = safe_json_to_str(json{{"error", {
                    {"message", std::string(llama_diffusion_type_name(model_type)) +
                                " reports no reference-image support" +
                                (lora.present ? " after merging '" + lora.id + "'" : "") +
                                ": " + (why ? why : "reason unavailable") + "."},
                    {"type",    "invalid_request_error"},
                    {"code",    "unsupported_operation"},
                }}});
                return res;
            }

            // ── THE LOW-SCALE FLOOR ────────────────────────────────────────
            //
            // Decided HERE, against the merged state, for the same reason the
            // refusal above is: `lora.in_context` up to this point is only what
            // the GGUF's KV claimed, and `caps.edit` is the merged model's own
            // answer. Both are now true, references are attached, and the only
            // remaining question is whether the merge was strong enough to EDIT
            // them rather than copy them.
            //
            // A warning, not a refusal -- see make_warning above for why.
            if (lora.in_context &&
                lora.scale < diffusion_model_info::LORA_IN_CONTEXT_MIN_SCALE) {
                char buf[512];
                snprintf(buf, sizeof(buf),
                    "'lora.scale' %.2f is below about %.2f for in-context adapter '%s': below "
                    "that the reference is copied verbatim instead of edited -- the render comes "
                    "back with the reference's own background, colours and pose, and the prompt's "
                    "own elements appear only around it. Raise the scale toward 1.0 (0.7 to 1.0 "
                    "is the measured good range). The image was rendered as asked.",
                    (double) lora.scale,
                    diffusion_model_info::LORA_IN_CONTEXT_MIN_SCALE,
                    lora.id.c_str());
                warnings.push_back(make_warning("lora_scale_below_in_context_floor", buf));
                fprintf(stderr, "%s\n", buf);
            }
        }

        std::string mask_b64 = json_value(body, "mask", std::string());
        bool is_inpainting = !mask_b64.empty();
        const bool is_qwen21_edit = model_type == LLAMA_DIFFUSION_QWEN_IMAGE_21;
        if (is_qwen21_edit && (is_inpainting || images_b64.empty())) {
            return make_error("Qwen-Image-2.1 editing requires reference images and does not support masks", 400);
        }
        int qwen21_out_w = 0, qwen21_out_h = 0;
        const std::string qwen21_size = is_qwen21_edit ? json_value(body, "size", std::string()) : "";
        if (!qwen21_size.empty() &&
            (!parse_size(qwen21_size, qwen21_out_w, qwen21_out_h) ||
             qwen21_out_w < 32 || qwen21_out_h < 32 ||
             qwen21_out_w > 2048 || qwen21_out_h > 2048 ||
             qwen21_out_w % 32 || qwen21_out_h % 32)) {
            return make_error("Qwen-Image-2.1 'size' must be WxH, with dimensions divisible by 32 between 32 and 2048", 400);
        }

        std::string negative_prompt = json_value(body, "negative_prompt", std::string());
        int n = json_value(body, "n", 1);
        if (n < 1 || n > MAX_IMAGES_PER_REQUEST) {
            return make_error("'n' must be between 1 and " + std::to_string(MAX_IMAGES_PER_REQUEST), 400);
        }

        std::string response_format = json_value(body, "response_format", std::string("b64_json"));
        float strength = json_value(body, "strength", 0.75f);
        int steps = json_value(body, "steps", 0);
        float cfg_scale = json_value(body, "cfg_scale", 0.0f);
        int64_t seed = json_value(body, "seed", (int64_t)-1);
        // Krea-2 only (below): matte the references' backgrounds to neutral so
        // the in-context adapter cannot paste the reference's own scene into
        // the render as a half-copied plate. Default ON; see
        // krea2_isolate_reference_subject for why the scene, not the palette,
        // is what must be removed.
        const bool isolate_subject = json_value(body, "isolate_subject", true);
        // Pipelines may send a previous-shot continuity plate after their
        // identity plates. That plate must remain intact so outfit, palette,
        // lighting and art style carry across shots; isolate only the indices
        // explicitly listed. With no list, preserve the historical behaviour:
        // isolate every Krea-2 reference when isolate_subject is true.
        std::set<int> isolate_indices;
        if (body.contains("isolate_subject_indices") && body["isolate_subject_indices"].is_array()) {
            for (const auto & v : body["isolate_subject_indices"]) {
                if (v.is_number_integer()) {
                    const int index = v.get<int>();
                    if (index >= 0) isolate_indices.insert(index);
                }
            }
        }

        // Read from the RESIDENT type, not the one sampled at entry: the krea2
        // block above may have merged an adapter, and a merge reloads the model.
        warn_if_cfg_scale_ignored(
            warnings, body,
            llama_diffusion_get_params(diffusion_ctx.ctx).type, cfg_scale);

        // Decode every reference image. `refs` owns them; free_refs() is the
        // single cleanup path used by every early return below.
        std::vector<struct llama_image> refs;
        auto free_refs = [&refs]() {
            for (auto & im : refs) {
                llama_image_free(&im);
            }
            refs.clear();
        };
        for (size_t ri = 0; ri < images_b64.size(); ri++) {
            std::string b64 = images_b64[ri];
            std::vector<uint8_t> image_bytes;
            try {
                // Handle data URL format
                if (b64.find("base64,") != std::string::npos) {
                    b64 = b64.substr(b64.find("base64,") + 7);
                }
                std::string decoded = base64::decode(b64);
                image_bytes.assign(decoded.begin(), decoded.end());
            } catch (const std::exception & e) {
                free_refs();
                return make_error("Failed to decode image base64 (index " + std::to_string(ri) + ")", 400);
            }

            struct llama_image img = llama_image_load_from_memory_channels(
                image_bytes.data(), image_bytes.size(), is_qwen21_edit ? 4 : 3);
            if (img.data == nullptr) {
                free_refs();
                return make_error("Failed to decode input image (index " + std::to_string(ri) + ")", 400);
            }
            refs.push_back(img);
        }

        // Krea-2 reference conditioning copies the reference's scene
        // composition into the render (the 2026-09-25 split-background
        // diagnosis): matte each reference's background before it is encoded
        // as in-context tokens. Runs on the RESIDENT type read below, so a
        // request that merged the in-context adapter on a plain Krea file is
        // covered the same as a fused checkpoint.
        if (is_krea2 && isolate_subject && !refs.empty()) {
            for (size_t i = 0; i < refs.size(); i++) {
                if (isolate_indices.empty() || isolate_indices.count((int) i))
                    krea2_isolate_reference_subject(refs[i]);
            }
        }

        // The first reference is the init image for the img2img/inpaint paths.
        // References-only requests (video pipeline) skip the img2img sizing
        // entirely: krea2 reference conditioning takes no init image.
        struct llama_image * init_ptr = refs.empty() ? nullptr : &refs[0];
        const int original_width = init_ptr ? init_ptr->width : 0;
        const int original_height = init_ptr ? init_ptr->height : 0;
        // Keep the img2img code paths readable: init_image aliases refs[0]
        // when there is one, and every use below is guarded by is_inpainting
        // or by a path that only runs when refs exist.
        static struct llama_image empty_image = {0, 0, 0, LLAMA_PIXEL_FORMAT_UNKNOWN, nullptr};
        struct llama_image & init_image = refs.empty() ? empty_image : refs[0];
        // Diffusion VAEs require dimensions divisible by eight. Resize the
        // working reference while retaining the client's original geometry.
        const int work_width = std::max(8, (original_width / 8) * 8);
        const int work_height = std::max(8, (original_height / 8) * 8);
        if (!is_qwen21_edit && init_ptr && (work_width != original_width || work_height != original_height)) {
            struct llama_image aligned = resize_rgb_image(*init_ptr, work_width, work_height);
            if (!aligned.data) {
                free_refs();
                return make_error("Failed to resize input image", 500);
            }
            llama_image_free(init_ptr);
            *init_ptr = aligned;
        }

        // Decode mask if present
        struct llama_image mask_image = {0, 0, 0, LLAMA_PIXEL_FORMAT_UNKNOWN, nullptr};
        if (is_inpainting) {
            std::vector<uint8_t> mask_bytes;
            try {
                if (mask_b64.find("base64,") != std::string::npos) {
                    mask_b64 = mask_b64.substr(mask_b64.find("base64,") + 7);
                }
                std::string decoded = base64::decode(mask_b64);
                mask_bytes.assign(decoded.begin(), decoded.end());
            } catch (const std::exception & e) {
                free_refs();
                return make_error("Failed to decode mask base64", 400);
            }

            mask_image = llama_image_load_from_memory_channels(
                mask_bytes.data(), mask_bytes.size(), 1);  // grayscale mask
            if (mask_image.data == nullptr) {
                free_refs();
                return make_error("Failed to decode mask image", 400);
            }

            // Verify mask dimensions match image
            if (mask_image.width != init_image.width || mask_image.height != init_image.height) {
                if (mask_image.width != original_width || mask_image.height != original_height) {
                    free_refs();
                    llama_image_free(&mask_image);
                    return make_error("Mask dimensions must match image dimensions", 400);
                }
                struct llama_image aligned_mask = resize_rgb_image(mask_image, work_width, work_height);
                llama_image_free(&mask_image);
                mask_image = aligned_mask;
            }
        }

        // ── Krea-2: refuse what cannot run, BEFORE the render starts ────────
        //
        // The library refuses an over-capacity grounded prompt on stderr, deep
        // inside the encode, which reaches a client as a bare 500. The same
        // check runs here so the numbers -- rows needed, rows available -- are
        // in the 400 the caller actually sees.
        int krea2_out_w = 0, krea2_out_h = 0;
        if (is_krea2) {
            if (is_inpainting) {
                free_refs();
                llama_image_free(&mask_image);
                auto res = std::make_unique<server_http_res>();
                res->status = 400;
                res->data = safe_json_to_str(json{{"error", {
                    {"message", std::string(llama_diffusion_type_name(model_type)) +
                                " has no inpainting path: its references are in-context "
                                "conditioning, not a masked repaint. Send the request without "
                                "'mask'."},
                    {"type",    "invalid_request_error"},
                    {"code",    "unsupported_operation"},
                }}});
                return res;
            }

            // Output geometry is INDEPENDENT of the references (they are fitted
            // to the target, never the other way round), so it comes from
            // `size` or from the model's own recommendation -- not from the
            // first reference's dimensions the way the Klein path takes them.
            llama_diffusion_get_recommended_size(model_type, &krea2_out_w, &krea2_out_h);
            const std::string size_str = json_value(body, "size", std::string());
            if (!size_str.empty()) {
                int sw = 0, sh = 0;
                if (!parse_size(size_str, sw, sh)) {
                    free_refs();
                    return make_error("Invalid 'size' format, expected 'WxH' (e.g., '1024x1024')", 400);
                }
                krea2_out_w = sw;
                krea2_out_h = sh;
            }

            char err[512] = {0};
            if (llama_diffusion_krea2_reference_preflight(
                    diffusion_ctx.ctx, prompt.c_str(), refs.data(), (int) refs.size(),
                    grounding_px, err, (int) sizeof(err)) != 0) {
                free_refs();
                return make_error(err[0] ? std::string(err)
                                         : std::string("the grounded reference prompt was refused"),
                                  400);
            }
        }

        // Set up progress tracking - initialize values before callback registration
        diffusion_ctx.current_step.store(0);
        diffusion_ctx.total_steps.store(steps > 0 ? steps : 20);

        // Set progress callback before marking as generating
        llama_diffusion_set_progress_callback(diffusion_ctx.ctx, progress_callback, &diffusion_ctx);

        // Preserve cancellation received during adapter reload or image preparation.
        diffusion_ctx.is_generating.store(true);
        admission.preparation_complete();

        // Generate images
        json data = json::array();
        int64_t created = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();

        // Persist generation to database
        std::string edit_gen_id = "img-" + random_string();
        std::shared_ptr<image_artifact_run> artifact_run;
        {
            json gen_params = {
                {"type", is_inpainting ? "inpaint" : "img2img"},
                {"steps", steps}, {"cfg_scale", cfg_scale}, {"seed", seed},
                {"n", n}, {"strength", strength},
                {"width", init_image.width}, {"height", init_image.height}
            };
            if (is_qwen21_edit) {
                gen_params["type"] = "reference_edit";
                gen_params["width"] = qwen21_out_w ? qwen21_out_w : original_width;
                gen_params["height"] = qwen21_out_h ? qwen21_out_h : original_height;
                gen_params.erase("strength");
            }
            gen_params["lora"] = lora_params_record(registry, diffusion_ctx.get_lora_path(),
                                                    diffusion_ctx.get_lora_scale());
            gen_params["image_conditioned"] = true;
            artifact_run = std::make_shared<image_artifact_run>(image_artifacts,
                image_artifacts->begin(edit_gen_id, diffusion_ctx.get_model_path(), created,
                                       prompt, negative_prompt, gen_params));
            db_generation_create(this->db, edit_gen_id, "image",
                                 diffusion_ctx.get_model_path(), created,
                                 prompt, negative_prompt, gen_params);
        }

        {
            std::lock_guard<std::mutex> lock(diffusion_ctx.mtx);

            for (int i = 0; i < n; i++) {
                if (diffusion_ctx.cancel_requested.load()) {
                    free_refs();
                    if (is_inpainting) llama_image_free(&mask_image);
                    artifact_run->fail("Cancelled by user");
                    diffusion_ctx.is_generating.store(false);
                    db_generation_fail(this->db, edit_gen_id, "Cancelled by user");
                    return make_error("Image editing cancelled before sampling", 409);
                }
                int64_t img_seed = (seed >= 0) ? (seed + i) : -1;

                struct llama_image * result = nullptr;

                const bool is_klein_edit = !is_inpainting && model_type == LLAMA_DIFFUSION_FLUX2_KLEIN;
                const bool is_krea2_edit = !is_inpainting && is_krea2;

                if (is_qwen21_edit) {
                    if (llama_diffusion_set_reference_images(
                            diffusion_ctx.ctx, refs.data(), (int) refs.size()) != 0) {
                        free_refs();
                        artifact_run->fail("Qwen-Image-2.1 reference setup failed");
                        diffusion_ctx.is_generating.store(false);
                        db_generation_fail(this->db, edit_gen_id, "Qwen-Image-2.1 reference setup failed");
                        return make_error("Could not prepare Qwen-Image-2.1 references", 400);
                    }
                    // Native editing starts from noise. Clean references enter
                    // both Qwen3-VL and the DiT's block-causal prefix.
                    const int out_w = qwen21_out_w ? qwen21_out_w :
                        std::clamp((original_width + 16) / 32 * 32, 32, 2048);
                    const int out_h = qwen21_out_h ? qwen21_out_h :
                        std::clamp((original_height + 16) / 32 * 32, 32, 2048);
                    result = llama_diffusion_txt2img(
                        diffusion_ctx.ctx, prompt.c_str(),
                        negative_prompt.empty() ? nullptr : negative_prompt.c_str(),
                        out_w, out_h, steps, cfg_scale, img_seed);
                    llama_diffusion_set_reference_images(diffusion_ctx.ctx, nullptr, 0);
                } else if (is_krea2_edit) {
                    // Krea-2 IN-CONTEXT references (Phase F). Like Klein this
                    // is reference conditioning and not img2img -- nothing is
                    // noised, there is no `strength` -- but it differs in one
                    // way that matters here: the SAME images also go to the
                    // PROMPT encoder, which sees them through the Qwen3-VL
                    // vision tower (Task 25's grounded encode). The library
                    // routes them to both from this one call plus the
                    // grounding_px setting; the render aborts rather than
                    // quietly dropping either half.
                    llama_diffusion_krea2_set_grounding_px(diffusion_ctx.ctx, grounding_px);
                    if (llama_diffusion_set_reference_images(
                            diffusion_ctx.ctx, refs.data(), (int) refs.size()) != 0) {
                        free_refs();
                        artifact_run->fail("reference conditioning setup failed");
                        diffusion_ctx.is_generating.store(false);
                        db_generation_fail(this->db, edit_gen_id, "reference conditioning setup failed");
                        return make_error("Could not prepare the reference images for Krea-2 "
                                          "in-context conditioning", 500);
                    }
                    result = llama_diffusion_txt2img(
                        diffusion_ctx.ctx,
                        prompt.c_str(),
                        negative_prompt.empty() ? nullptr : negative_prompt.c_str(),
                        krea2_out_w,
                        krea2_out_h,
                        steps,
                        cfg_scale,
                        img_seed
                    );
                    // References persist on the context until cleared, and the
                    // NEXT request may be a plain text-to-image one on the same
                    // resident model. Clearing here is what stops one caller's
                    // references from conditioning another caller's render.
                    llama_diffusion_set_reference_images(diffusion_ctx.ctx, nullptr, 0);
                    llama_diffusion_krea2_set_grounding_px(diffusion_ctx.ctx, 0);
                } else if (is_inpainting) {
                    result = llama_diffusion_inpaint(
                        diffusion_ctx.ctx,
                        &init_image,
                        &mask_image,
                        prompt.c_str(),
                        negative_prompt.empty() ? nullptr : negative_prompt.c_str(),
                        steps,
                        cfg_scale,
                        img_seed
                    );
                } else if (is_klein_edit) {
                    // FLUX.2 Klein: REFERENCE CONDITIONING, not img2img. The
                    // image rides the DiT sequence as clean tokens the model
                    // attends to (diffusers Flux2KleinPipeline); nothing is
                    // noised and "strength" has no meaning here. Generation
                    // runs from pure noise at the reference's (16-floored)
                    // geometry. The plain img2img path is unreachable for
                    // Klein on purpose: it noised the RAW 32-ch latent into
                    // the packed/normalized space the DiT expects and decoded
                    // garbage as HTTP 200 (found 2026-08-31).
                    if (llama_diffusion_set_reference_images(
                            diffusion_ctx.ctx, refs.data(), (int) refs.size()) != 0) {
                        free_refs();
                        artifact_run->fail("reference conditioning setup failed");
                        diffusion_ctx.is_generating.store(false);
                        db_generation_fail(this->db, edit_gen_id, "reference conditioning setup failed");
                        return make_error("Could not prepare the reference image for Klein conditioning", 500);
                    }
                    const int out_w = (init_image.width  / 16) * 16;
                    const int out_h = (init_image.height / 16) * 16;
                    result = llama_diffusion_txt2img(
                        diffusion_ctx.ctx,
                        prompt.c_str(),
                        negative_prompt.empty() ? nullptr : negative_prompt.c_str(),
                        out_w > 0 ? out_w : 1024,
                        out_h > 0 ? out_h : 1024,
                        steps,
                        cfg_scale,
                        img_seed
                    );
                    llama_diffusion_set_reference_images(diffusion_ctx.ctx, nullptr, 0);
                } else {
                    result = llama_diffusion_img2img(
                        diffusion_ctx.ctx,
                        &init_image,
                        prompt.c_str(),
                        negative_prompt.empty() ? nullptr : negative_prompt.c_str(),
                        strength,
                        steps,
                        cfg_scale,
                        img_seed
                    );
                }

                if (result == nullptr || result->data == nullptr) {
                    free_refs();
                    if (is_inpainting) llama_image_free(&mask_image);
                    artifact_run->fail("Image editing failed");
                    diffusion_ctx.is_generating.store(false);
                    db_generation_fail(this->db, edit_gen_id, "Image editing failed");
                    return make_error("Image editing failed", 500);
                }

                // Restore the reference's original geometry before returning.
                struct llama_image restored = {0, 0, 0, LLAMA_PIXEL_FORMAT_UNKNOWN, nullptr};
                const struct llama_image * result_image = result;
                if (!is_krea2 && !(is_qwen21_edit && !qwen21_size.empty()) &&
                    (result->width != original_width || result->height != original_height)) {
                    restored = resize_rgb_image(*result, original_width, original_height);
                    if (!restored.data) {
                        llama_image_free(result);
                        free_refs();
                        if (is_inpainting) llama_image_free(&mask_image);
                        artifact_run->fail("Failed to restore result image dimensions");
                        diffusion_ctx.is_generating.store(false);
                        db_generation_fail(this->db, edit_gen_id, "Failed to restore result image dimensions");
                        return make_error("Failed to restore result image dimensions", 500);
                    }
                    result_image = &restored;
                }
                std::vector<uint8_t> png_data = encode_png(result_image);
                llama_image_free(&restored);
                llama_image_free(result);

                if (png_data.empty()) {
                    free_refs();
                    if (is_inpainting) llama_image_free(&mask_image);
                    artifact_run->fail("Failed to encode result image");
                    diffusion_ctx.is_generating.store(false);
                    db_generation_fail(this->db, edit_gen_id, "Failed to encode result image");
                    return make_error("Failed to encode result image", 500);
                }

                const bool retained = artifact_run->store->save_png(artifact_run->record, i, png_data);
                json img_obj;
                if (response_format == "b64_json") {
                    img_obj["b64_json"] = encode_base64(png_data);
                } else {
                    img_obj["url"] = retained
                        ? server_image_artifacts::url(artifact_run->record["id"].get<std::string>(), i)
                        : "data:image/png;base64," + encode_base64(png_data);
                }

                data.push_back(img_obj);
            }
        }

        free_refs();
        if (is_inpainting) llama_image_free(&mask_image);
        // Persist completion
        {
            int64_t completed_at = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
            db_generation_complete(this->db, edit_gen_id, completed_at,
                                   "", "", 0, "png", 0, 0);
        }

        json response = {
            {"created", created},
            {"data", data}
        };
        // Absent when empty: a client that never reads it sees the shape it
        // always saw.
        if (!warnings.empty()) response["warnings"] = warnings;
        artifact_run->complete(response);
        diffusion_ctx.is_generating.store(false);

        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->headers["X-Generation-Id"] = edit_gen_id;
        res->data = safe_json_to_str(response);
        return res;
    };

    //
    // GET /v1/images/status
    //
    // Get current generation status (Llama extension, not OpenAI API)
    //
    // Response:
    // {
    //   "is_generating": true/false,
    //   "current_step": 5,
    //   "total_steps": 20,
    //   "progress": 0.25,
    //   "eta_seconds": 15.0
    // }
    //
    this->get_images_status = [this](const server_http_req &) -> server_http_res_ptr {
        const bool preparing = diffusion_ctx.is_preparing_generation.load();
        const bool sampling = diffusion_ctx.is_generating.load();
        const bool is_gen = preparing || sampling;
        int current = preparing ? 0 : diffusion_ctx.current_step.load();
        int total = preparing ? 0 : diffusion_ctx.total_steps.load();
        // Status must stay responsive while a loader or sampler holds the model lock.
        // Never inspect a context pointer concurrently with a model replacement.
        bool model_loaded = sampling;
        bool preview_available = false;
        {
            std::unique_lock<std::mutex> model_lock(diffusion_ctx.mtx, std::try_to_lock);
            if (model_lock.owns_lock()) {
                model_loaded = diffusion_ctx.is_ready();
                preview_available = diffusion_ctx.taesd != nullptr;
            }
        }

        float progress = (total > 0) ? (float)current / total : 0.0f;

        // Simple ETA estimation (assumes constant time per step)
        // In practice, you'd track actual timing
        float eta = 0.0f;
        if (is_gen && current > 0 && total > current) {
            // Rough estimate: assume 1 second per step for now
            eta = (float)(total - current) * 1.0f;
        }

        json response = {
            {"generation_id", image_artifacts->active_id()},
            {"is_generating", is_gen},
            {"is_preparing", preparing},
            {"current_step", current},
            {"total_steps", total},
            {"progress", progress},
            {"eta_seconds", eta},
            {"model_loaded", model_loaded},
            // ── P2-9, THE REPRODUCTION'S ANSWER ─────────────────────────────
            //
            // The two reviews disagreed about whether the "Preview" checkbox
            // does anything: the functional audit saw live latent previews on
            // images, the design review saw none. BOTH WERE RIGHT, and this
            // field is why. Previews are decoded by TAESD, a ~10 MB tiny VAE
            // that is auto-discovered from the models directory at load time
            // (auto_load_taesd above). With it, `preview_callback` fires and
            // each SSE progress event carries a `preview`. Without it the
            // callback is never installed and the stream carries progress only
            // -- measured on this branch: 7 progress events, 0 previews.
            //
            // The checkbox promised a feature whose availability is a property
            // of the HOST, and the UI had no way to know. Now it does, and the
            // control says "no preview decoder installed" instead of being
            // checked by default and silently paying nothing.
            {"preview_available", preview_available},
            // P2-5. The bounds the generation handler will actually enforce, so
            // the form clamps against THIS server rather than against a constant
            // compiled into a webui bundle that may be older or newer than the
            // binary serving it. Same shape as /v1/videos/status's `frames`
            // object: a live description of what this build accepts.
            {"limits", {
                {"steps",             {{"min", MIN_STEPS},  {"max", MAX_STEPS}}},
                {"cfg_scale",         {{"min", MIN_CFG_SCALE}, {"max", MAX_CFG_SCALE}}},
                {"n",                 {{"min", 1},          {"max", MAX_IMAGES_PER_REQUEST}}},
                {"denoise_tile_size", {{"min", 0},          {"max", MAX_DENOISE_TILE}}},
                {"dimension",         {{"min", MIN_DIMENSION}, {"max", MAX_DIMENSION},
                                       {"multiple_of", DIFFUSION_BLOCK_SIZE}}}
            }}
        };

        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str(response);
        return res;
    };

    //
    // Model registry initialization
    //
    if (!params.models_dir.empty()) {
        registry.scan(params.models_dir);
    }
    // Also scan the HF cache directory (where webui downloads go)
    {
        std::string cache_dir = fs_get_cache_directory();
        // Strip trailing slashes for path comparison (cache_dir has trailing /, models_dir may not)
        auto strip_trailing = [](std::string s) {
            while (s.size() > 1 && (s.back() == '/' || s.back() == '\\')) { s.pop_back(); }
            return s;
        };
        if (!cache_dir.empty() && strip_trailing(cache_dir) != strip_trailing(params.models_dir)) {
            registry.scan(cache_dir);
        }
    }
    if (!params.diffusion_model.empty()) {
        registry.add_model(params.diffusion_model);
    }

    //
    // GET /v1/diffusion/models
    //
    // List available diffusion models from the registry
    //
    // Query params:
    //   category: optional filter (image, video, vae, lora, controlnet, ipadapter, taesd, text_encoder)
    //
    // Response:
    // {
    //   "object": "list",
    //   "data": [{ "id": "...", "path": "...", "status": "loaded"|"unloaded", ... }]
    // }
    //
    this->get_diffusion_models = [this](const server_http_req & req) -> server_http_res_ptr {
        std::string category_str = req.get_param("category");
        diffusion_model_category filter = DIFFUSION_MODEL_UNKNOWN;
        if (!category_str.empty()) {
            filter = diffusion_model_category_from_string(category_str);
        }

        auto models = registry.get_models(filter);

        const auto resident = diffusion_ctx.get_resident();
        const std::string & loaded_path = resident.model_path;
        const bool is_ready = resident.ready;
        bool is_loading = diffusion_ctx.is_loading.load();
        std::string loading_id;
        if (is_loading) {
            std::lock_guard<std::mutex> lock(diffusion_ctx.mtx);
            loading_id = diffusion_ctx.loading_model_id;
        }

        // What a LoRA row is compared against: the architecture of the model
        // the image pipeline is holding. `lora_compatible` is only meaningful
        // relative to that, so with nothing loaded it is false for every row --
        // "cannot be used right now", which is the truth.
        const std::string & merged_lora_path = resident.lora_path;
        std::string loaded_arch;
        bool loaded_merges_lora = false;
        if (!loaded_path.empty()) {
            diffusion_model_info loaded_info;
            if (registry.get_model(loaded_path, loaded_info)) {
                loaded_arch = loaded_info.architecture;
                const enum llama_diffusion_type lt =
                    loaded_info.diffusion_type >= 0
                        ? (enum llama_diffusion_type) loaded_info.diffusion_type
                        : diffusion_type_from_architecture(loaded_info.architecture);
                loaded_merges_lora = llama_diffusion_type_capabilities(lt).lora;
            }
        }

        json data = json::array();
        for (const auto & m : models) {
            json obj = m.to_json();
            if (m.category == DIFFUSION_MODEL_LORA) {
                obj["lora_compatible"] =
                    loaded_merges_lora &&
                    !m.lora_base_arch.empty() &&
                    m.lora_base_arch == loaded_arch;
            }
            if (m.category == DIFFUSION_MODEL_LORA && m.path == merged_lora_path &&
                is_ready) {
                // A merged LoRA is part of the resident model, so it is loaded
                // in the only sense this server has -- and ONLY when that model
                // is. A model that loaded partially (components missing) is not
                // reported as loaded, so reporting its adapter as loaded said
                // an adapter was merged into a model that is not there.
                obj["status"] = "loaded";
            } else if (m.path == loaded_path && is_ready) {
                obj["status"] = "loaded";
            } else if (is_loading && m.id == loading_id) {
                obj["status"] = "loading";
            } else {
                obj["status"] = "unloaded";
            }
            // Per-model capability contract, so a client knows what it may
            // send BEFORE it uploads a reference image. Video entries carry
            // their own (differently shaped) capabilities block from
            // diffusion_model_info::to_json() and are left alone.
            if (!obj.contains("capabilities")) {
                // Prefer the LOADER's own answer for this file (resolved at
                // scan time, llama_diffusion_detect_type). The
                // architecture string cannot express every distinction the
                // loader makes from tensor names: a FLUX.2 Klein GGUF says
                // `flux`, and publishing FLUX.1's capabilities for it told
                // clients max_reference_images:1 for a model the edits endpoint
                // happily takes four references for. The string table stays as
                // the fallback for files the loader could not identify.
                const enum llama_diffusion_type t =
                    m.diffusion_type >= 0
                        ? (enum llama_diffusion_type) m.diffusion_type
                        : diffusion_type_from_architecture(m.architecture);
                // THE LOADED ROW REPORTS THE RESIDENT WEIGHTS, not the file.
                // Krea-2 gains reference images from a merged in-context
                // adapter, so its capabilities move with what is merged; every
                // other type answers the same either way. Rows for files that
                // are NOT loaded keep the per-type answer, which for a krea2
                // file with no adapter merged is the truth.
                obj["capabilities"] =
                    (m.path == loaded_path && is_ready)
                        ? diffusion_context_capabilities_json(diffusion_ctx.ctx)
                        : diffusion_capabilities_json(t);
            }
            // Publish defaults only for the resident context, atomically captured
            // with its path. Registry architecture labels do not distinguish all
            // variants (for example Krea2 Base and Turbo share one label).
            if (m.category == DIFFUSION_MODEL_IMAGE && m.path == loaded_path && resident.default_steps > 0) {
                obj["generation_defaults"] = {
                    {"steps", resident.default_steps},
                    {"cfg_scale", resident.default_cfg_scale},
                    {"width", resident.default_width},
                    {"height", resident.default_height}
                };
            }
            data.push_back(obj);
        }

        json response = {
            {"object", "list"},
            {"data", data}
        };

        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str(response);
        return res;
    };

    //
    // POST /v1/diffusion/models/load
    //
    // Load (swap to) a diffusion model
    //
    // Request body:
    // { "model": "<model id or path>" }
    //
    this->post_diffusion_models_load = [this](const server_http_req & req) -> server_http_res_ptr {
        std::unique_lock<std::mutex> admission(diffusion_ctx.generation_admission_mtx, std::try_to_lock);
        if (!admission || diffusion_ctx.is_generating || diffusion_ctx.is_preparing_generation || diffusion_ctx.is_loading) {
            return make_error("Image pipeline is busy", 503);
        }
        if (const std::string tjob = diffusion_train_active_job(); !tjob.empty()) {
            return diffusion_training_busy(tjob);
        }
        json body = json::parse(req.body, nullptr, false);
        if (body.is_discarded()) {
            return make_error("Invalid JSON body", 400);
        }

        std::string model_id = json_value(body, "model", std::string());
        if (model_id.empty()) {
            return make_error("'model' field is required", 400);
        }

        // Look up model in registry
        diffusion_model_info info;
        if (!registry.get_model(model_id, info)) {
            return make_error("Model not found in registry: " + model_id, 404);
        }

        // ---- CATEGORY GUARD ------------------------------------------------
        //
        // P1-9, and it is the asymmetry that underpinned P0-3. The VIDEO loader
        // has refused a non-video GGUF since it was written
        // (resolve_and_load_video_model in server-video.cpp); this one accepted
        // anything the registry knew about, video bundles included. A video
        // GGUF loaded here goes into `server_diffusion_ctx` -- the IMAGE
        // pipeline -- and `server_video_ctx` is never touched, so the server
        // then reported `model_loaded: true` from /v1/diffusion/status and
        // `model_loaded: false` with an empty `frames.valid` from
        // /v1/videos/status at the same instant. That contradiction is what the
        // web UI's frame stepper read, and it is why it sat disabled at 1 frame
        // for every video model on every host.
        //
        // Refusing here does not remove any capability: the request has a
        // correct destination, and the 400 names it. It removes the ability to
        // put the server into a state where two of its own endpoints disagree
        // about what is loaded.
        if (info.category == DIFFUSION_MODEL_VIDEO) {
            return make_error(
                "Model '" + model_id + "' is a video model (detected category: 'video', "
                "architecture: '" + info.architecture + "'), and this endpoint loads the IMAGE "
                "pipeline. Loading it here would report success while leaving the video pipeline "
                "empty, so the frame-count constraint and the video status would contradict each "
                "other. Use POST /v1/videos/models/load instead.",
                400);
        }

        // If already loaded, return success immediately
        if (info.path == diffusion_ctx.get_model_path() && diffusion_ctx.is_ready()) {
            json response = {
                {"success", true},
                {"message", "Model already loaded"},
                {"model",   info.to_json()}
            };
            auto res = std::make_unique<server_http_res>();
            res->status = 200;
            res->data = safe_json_to_str(response);
            return res;
        }

        // Reject if already loading or generating
        if (diffusion_ctx.is_loading.load()) {
            return make_error("Another model is currently loading", 409);
        }
        if (diffusion_ctx.is_generating.load()) {
            return make_error("Cannot load model while generation is in progress", 409);
        }

        // Set loading state
        {
            std::lock_guard<std::mutex> lock(diffusion_ctx.mtx);
            diffusion_ctx.loading_model_id = info.id;
            diffusion_ctx.load_error.clear();
        }
        diffusion_ctx.is_loading.store(true);

        // Join any previous load thread
        if (diffusion_ctx.load_thread.joinable()) {
            diffusion_ctx.load_thread.join();
        }

        // Launch async load
        std::string load_path = info.path;
        std::string load_arch = info.architecture;
        diffusion_ctx.load_thread = std::thread([this, load_path, load_arch]() {
            LOG_INF("async_load: loading model from '%s'\n", load_path.c_str());

            // Pre-load: check for missing components and create symlinks from cache
            // This must run BEFORE swap_model so that components are discoverable
            json pending_downloads = auto_download_missing_components(load_path, load_arch);
            if (!pending_downloads.empty()) {
                LOG_INF("async_load: downloading %zu missing component(s)\n",
                        pending_downloads.size());
            }

            bool ok = diffusion_ctx.swap_model(load_path);

            if (ok) {
                LOG_INF("async_load: model loaded successfully\n");
            } else if (diffusion_ctx.ctx != nullptr) {
                // Partial load: model loaded but missing components (e.g. T5 downloading)
                LOG_WRN("async_load: model partially loaded from '%s' — waiting for missing components\n", load_path.c_str());

                // A PARTIAL LOAD IS STILL A FAILED LOAD FROM THE CLIENT SIDE, and
                // leaving load_error empty is what turned one of these into an
                // endless loop: status reported model_loaded=false with no reason,
                // the web UI concluded the request had simply not taken effect, and
                // it posted /models/load again every ~13 s -- forever, because each
                // attempt failed for the same reason the last one did.
                //
                // Nothing here retries or gives up on the server's behalf; the
                // partial ctx is still kept so on_component_downloaded can complete
                // it. It just stops being SILENT, so a client can tell "still
                // downloading a component" from "this will never finish".
                {
                    std::lock_guard<std::mutex> lock(diffusion_ctx.mtx);
                    diffusion_ctx.load_error =
                        "Model loaded but a required component did not. If a download is in "
                        "progress it will complete on its own; otherwise see the server log "
                        "for the component and the reason it was rejected.";
                }
            } else {
                std::lock_guard<std::mutex> lock(diffusion_ctx.mtx);
                diffusion_ctx.load_error = "Failed to load model. Check server logs for details.";
                LOG_ERR("async_load: failed to load model from '%s'\n", load_path.c_str());
            }

            diffusion_ctx.is_loading.store(false);
        });

        // Return 202 Accepted immediately
        json response = {
            {"success", true},
            {"message", "Model loading started"},
            {"model",   info.to_json()}
        };
        auto res = std::make_unique<server_http_res>();
        res->status = 202;
        res->data = safe_json_to_str(response);
        return res;
    };

    //
    // POST /v1/diffusion/models/unload
    //
    // Unload the currently loaded diffusion model
    //
    this->post_diffusion_models_unload = [this](const server_http_req &) -> server_http_res_ptr {
        std::unique_lock<std::mutex> admission(diffusion_ctx.generation_admission_mtx, std::try_to_lock);
        if (!admission || diffusion_ctx.is_generating || diffusion_ctx.is_preparing_generation || diffusion_ctx.is_loading) {
            return make_error("Image pipeline is busy", 503);
        }
        if (const std::string tjob = diffusion_train_active_job(); !tjob.empty()) {
            return diffusion_training_busy(tjob);
        }
        if (!diffusion_ctx.is_ready()) {
            return make_error("No model is currently loaded", 400);
        }

        if (diffusion_ctx.is_generating.load()) {
            return make_error("Cannot unload model while generation is in progress", 503);
        }

        diffusion_ctx.unload();

        json response = {
            {"success", true},
            {"message", "Model unloaded successfully"}
        };
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str(response);
        return res;
    };

    //
    // GET /v1/diffusion/models/status
    //
    // Get current model and generation status
    //
    this->get_diffusion_models_status = [this](const server_http_req &) -> server_http_res_ptr {
        bool is_loading = diffusion_ctx.is_loading.load();
        std::string loading_id;
        std::string load_err;
        if (is_loading) {
            std::lock_guard<std::mutex> lock(diffusion_ctx.mtx);
            loading_id = diffusion_ctx.loading_model_id;
        } else {
            std::lock_guard<std::mutex> lock(diffusion_ctx.mtx);
            load_err = diffusion_ctx.load_error;
        }
        // A model that is resident but NOT ready is the partial-load state. It
        // is reported explicitly because model_loaded=false alone is
        // indistinguishable from "nothing was ever requested", and that
        // ambiguity is what a client ends up retrying against.
        const bool partially_loaded =
            !is_loading && !diffusion_ctx.is_ready() && !diffusion_ctx.get_model_path().empty();

        json response = {
            {"model_loaded",  diffusion_ctx.is_ready()},
            {"model_path",    diffusion_ctx.get_model_path()},
            {"is_generating", diffusion_ctx.is_generating.load()},
            {"is_loading",    is_loading}
        };
        // How many times a render could not place the VAE graph on the device
        // and completed with host-resident weights instead. Those renders are
        // correct but slow, and they used to be invisible: the old code quietly
        // switched to tiled decode and returned a lower-detail image with a 200.
        // A rising count means something large (usually a video model) is
        // occupying the GPU.
        const uint64_t vae_host_fallbacks = llama_vae_host_fallback_count();
        if (vae_host_fallbacks > 0) {
            response["vae_host_fallbacks"] = vae_host_fallbacks;
        }
        if (is_loading) {
            response["loading_model"] = loading_id;
        }
        if (partially_loaded) {
            response["partially_loaded"] = true;
        }
        if (!load_err.empty()) {
            response["load_error"] = load_err;
        }

        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str(response);
        return res;
    };

    //
    // POST /v1/diffusion/models/scan
    //
    // Re-scan the models directory to discover new models
    //
    this->post_diffusion_models_scan = [this](const server_http_req &) -> server_http_res_ptr {
        bool scanned = false;

        if (!this->params.models_dir.empty()) {
            registry.scan(this->params.models_dir);
            scanned = true;
        }

        // Also rescan the HF cache directory
        std::string cache_dir = fs_get_cache_directory();
        auto strip_trailing = [](std::string s) {
            while (s.size() > 1 && (s.back() == '/' || s.back() == '\\')) { s.pop_back(); }
            return s;
        };
        if (!cache_dir.empty() && strip_trailing(cache_dir) != strip_trailing(this->params.models_dir)) {
            registry.scan(cache_dir);
            scanned = true;
        }

        if (!scanned) {
            return make_error("No models directory configured (use --models-dir)", 400);
        }

        auto models = registry.get_models();

        json response = {
            {"success", true},
            {"count",   (int)models.size()}
        };
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str(response);
        return res;
    };

    //
    // POST /v1/diffusion/lora/load
    //
    // Merge a LoRA into the RESIDENT image model.
    //
    // Merge-on-load means this RELOADS the model file with the adapter folded
    // in -- there is no cheap toggle, and there is no unmerge.
    //
    // Subsequent generation requests inherit the resident adapter unless they
    // select another adapter or the client explicitly unloads it.
    //
    // Request body:
    // { "name": "krea2-lora-retroanime.gguf", "scale": 1.0 }
    //   "path" is accepted as an alias for "name" (the registry resolves either
    //   an installed filename or a full path).
    //
    this->post_diffusion_lora_load = [this](const server_http_req & req) -> server_http_res_ptr {
        std::unique_lock<std::mutex> admission(diffusion_ctx.generation_admission_mtx, std::try_to_lock);
        if (!admission || diffusion_ctx.is_generating || diffusion_ctx.is_preparing_generation || diffusion_ctx.is_loading) {
            return make_error("Image pipeline is busy", 503);
        }
        if (const std::string tjob = diffusion_train_active_job(); !tjob.empty()) {
            return diffusion_training_busy(tjob);
        }
        json body = json::parse(req.body, nullptr, false);
        if (body.is_discarded()) {
            return make_error("Invalid JSON body", 400);
        }
        if (!body.is_object()) {
            return make_error("Request body must be a JSON object", 400);
        }

        // Normalise onto the request shape /v1/images/generations uses, so one
        // resolver decides compatibility for both and they cannot disagree.
        json entry = json::object();
        if (body.contains("name")) {
            entry["name"] = body["name"];
        } else if (body.contains("path")) {
            entry["name"] = body["path"];
        }
        if (body.contains("scale")) { entry["scale"] = body["scale"]; }
        if (!entry.contains("name")) {
            return make_error("'name' is required (the LoRA's installed filename); "
                              "GET /v1/diffusion/models?category=lora lists them", 400);
        }

        const auto resident = diffusion_ctx.get_resident();
        if (resident.model_path.empty()) {
            return make_error("No image model is loaded, so there is nothing to merge a LoRA into. "
                              "Load a model first (POST /v1/diffusion/models/load).", 503);
        }

        diffusion_model_info target_info;
        const bool have_target = registry.get_model(resident.model_path, target_info);

        lora_selection lora;
        if (auto err = resolve_lora_selection(json{{"lora", entry}},
                                              have_target ? &target_info : nullptr, lora)) {
            return err;
        }
        bool reloaded = false;
        if (auto err = apply_model_selection(resident.model_path,
                                             have_target ? target_info.id
                                                         : resident.model_path,
                                             lora, &reloaded)) {
            return err;
        }

        json response = {
            {"success", true},
            {"reloaded", reloaded},
            {"message", reloaded
                ? "LoRA merged into the loaded model (the model was reloaded)"
                : "The requested LoRA and scale are already resident; no reload was performed"},
            {"name",    lora.id},
            {"path",    lora.path},
            {"scale",   lora.scale},
            {"model",   resident.model_path}
        };
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str(response);
        return res;
    };

    //
    // POST /v1/diffusion/lora/unload
    //
    // Drop the merged LoRA by RELOADING the clean model file. There is no
    // unmerge: the adapter was folded into the weights, so the only way back is
    // to read them again. A no-op (200) when nothing is merged.
    //
    this->post_diffusion_lora_unload = [this](const server_http_req &) -> server_http_res_ptr {
        std::unique_lock<std::mutex> admission(diffusion_ctx.generation_admission_mtx, std::try_to_lock);
        if (!admission || diffusion_ctx.is_generating || diffusion_ctx.is_preparing_generation || diffusion_ctx.is_loading) {
            return make_error("Image pipeline is busy", 503);
        }
        if (const std::string tjob = diffusion_train_active_job(); !tjob.empty()) {
            return diffusion_training_busy(tjob);
        }
        const auto resident = diffusion_ctx.get_resident();
        if (resident.lora_path.empty()) {
            json response = {
                {"success", true},
                {"message", "no LoRA was merged; nothing to do"}
            };
            auto res = std::make_unique<server_http_res>();
            res->status = 200;
            res->data = safe_json_to_str(response);
            return res;
        }

        const std::string model = resident.model_path;
        LOG_INF("post_diffusion_lora_unload: reloading '%s' without its merged LoRA\n", model.c_str());
        if (auto err = apply_model_selection(model, model, lora_selection())) {
            return err;
        }

        json response = {
            {"success", true},
            {"message", "LoRA dropped (the model was reloaded from disk)"},
            {"model",   model}
        };
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str(response);
        return res;
    };

    //
    // POST /v1/diffusion/controlnet/load
    //
    // Load a ControlNet model (stub)
    //
    // Request body:
    // { "path": "/path/to/controlnet.gguf", "strength": 1.0 }
    //
    this->post_diffusion_controlnet_load = [this](const server_http_req & req) -> server_http_res_ptr {
        std::unique_lock<std::mutex> admission(diffusion_ctx.generation_admission_mtx, std::try_to_lock);
        if (!admission || diffusion_ctx.is_generating || diffusion_ctx.is_preparing_generation || diffusion_ctx.is_loading) {
            return make_error("Image pipeline is busy", 503);
        }
        if (const std::string tjob = diffusion_train_active_job(); !tjob.empty()) {
            return diffusion_training_busy(tjob);
        }
        json body = json::parse(req.body, nullptr, false);
        if (body.is_discarded()) {
            return make_error("Invalid JSON body", 400);
        }

        std::string path     = json_value(body, "path", std::string());
        float       strength = json_value(body, "strength", 1.0f);

        if (path.empty()) {
            return make_error("'path' field is required", 400);
        }

        // TODO: Connect to actual ControlNet loading when implemented
        LOG_INF("%s: stub - ControlNet load requested: path=%s strength=%.2f\n", __func__, path.c_str(), strength);

        json response = {
            {"success", true},
            {"message", "ControlNet load accepted (stub)"},
            {"path",    path},
            {"strength", strength}
        };
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str(response);
        return res;
    };

    //
    // POST /v1/diffusion/controlnet/unload
    //
    // Unload a ControlNet model (stub)
    //
    this->post_diffusion_controlnet_unload = [](const server_http_req &) -> server_http_res_ptr {
        // TODO: Connect to actual ControlNet unloading when implemented
        LOG_INF("post_diffusion_controlnet_unload: stub - ControlNet unload requested\n");

        json response = {
            {"success", true},
            {"message", "ControlNet unloaded (stub)"}
        };
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str(response);
        return res;
    };

    //
    // POST /v1/diffusion/ipadapter/load
    //
    // Load an IP-Adapter model (stub)
    //
    // Request body:
    // { "path": "/path/to/ipadapter.gguf", "scale": 1.0 }
    //
    this->post_diffusion_ipadapter_load = [this](const server_http_req & req) -> server_http_res_ptr {
        std::unique_lock<std::mutex> admission(diffusion_ctx.generation_admission_mtx, std::try_to_lock);
        if (!admission || diffusion_ctx.is_generating || diffusion_ctx.is_preparing_generation || diffusion_ctx.is_loading) {
            return make_error("Image pipeline is busy", 503);
        }
        if (const std::string tjob = diffusion_train_active_job(); !tjob.empty()) {
            return diffusion_training_busy(tjob);
        }
        json body = json::parse(req.body, nullptr, false);
        if (body.is_discarded()) {
            return make_error("Invalid JSON body", 400);
        }

        std::string path  = json_value(body, "path", std::string());
        float       scale = json_value(body, "scale", 1.0f);

        if (path.empty()) {
            return make_error("'path' field is required", 400);
        }

        // TODO: Connect to actual IP-Adapter loading when implemented
        LOG_INF("%s: stub - IP-Adapter load requested: path=%s scale=%.2f\n", __func__, path.c_str(), scale);

        json response = {
            {"success", true},
            {"message", "IP-Adapter load accepted (stub)"},
            {"path",    path},
            {"scale",   scale}
        };
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str(response);
        return res;
    };

    //
    // POST /v1/diffusion/ipadapter/unload
    //
    // Unload an IP-Adapter model (stub)
    //
    this->post_diffusion_ipadapter_unload = [](const server_http_req &) -> server_http_res_ptr {
        // TODO: Connect to actual IP-Adapter unloading when implemented
        LOG_INF("post_diffusion_ipadapter_unload: stub - IP-Adapter unload requested\n");

        json response = {
            {"success", true},
            {"message", "IP-Adapter unloaded (stub)"}
        };
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str(response);
        return res;
    };

    //
    // POST /v1/images/cancel
    //
    // Cancel in-progress image generation
    //
    this->post_images_cancel = [this](const server_http_req & req) -> server_http_res_ptr {
        (void)req;
        // The context pointer can be freed/replaced during model loading. The
        // server flag is safe then, and the progress callback observes it while sampling.
        diffusion_ctx.cancel_requested.store(true);
        json response = {{"status", "cancelled"}};
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str(response);
        return res;
    };

    //
    // POST /v1/videos/cancel
    //
    // Cancel in-progress video generation
    //
    this->post_videos_cancel = [this](const server_http_req & req) -> server_http_res_ptr {
        (void)req;
        diffusion_ctx.cancel_requested.store(true);
        if (diffusion_ctx.ctx) {
            llama_diffusion_cancel(diffusion_ctx.ctx);
        }
        json response = {{"status", "cancelled"}};
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str(response);
        return res;
    };

    this->delete_image_generation = [this](const server_http_req & req) -> server_http_res_ptr {
        const auto id = req.get_param("id");
        if (!server_image_artifacts::valid_id(id)) return make_error("Invalid generation ID", 400);
        // TWO RECORDS, ONE GENERATION. The artifact store holds the pixels and
        // its own record; the `generations` table holds a row the history route
        // also lists. Deleting only the first left the row, so a cleared image
        // came back on the next reload, and an image whose artifacts were
        // already gone (a row from another host, or an evicted artifact)
        // answered 404 and aborted the caller's clear loop (2026-09-15).
        bool gone = false;
        try {
            gone = image_artifacts->remove(id);
        } catch (const std::exception & error) { return make_error(error.what(), 409); }
        if (server_db_available(this->db) && db_generation_delete(this->db, id, "image")) {
            gone = true;
        }
        if (!gone) return make_error("Image generation not found", 404);
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = "{\"deleted\":true}";
        return res;
    };

    // DELETE /v1/images/history: forget every image generation this server
    // recorded, artifacts and rows. The gallery's "Clear images" uses this
    // rather than a delete per row: the browser cannot name rows it never
    // held, and a row whose artifacts are gone would 404 mid-loop.
    this->delete_images_history = [this](const server_http_req & req) -> server_http_res_ptr {
        // AN EXPLICIT CONFIRMATION, because this route is indistinguishable
        // from a health check by shape and deletes everything it touches. On
        // 2026-09-15 it was called on three hosts as a "does the route answer"
        // probe and removed every image generation on all of them,
        // unrecoverably (artifacts tombstoned, PNGs unlinked, rows dropped, no
        // WAL archive). A route whose only argument is its URL must not be
        // satisfiable by curiosity.
        if (req.get_param("confirm") != "delete-all") {
            return make_error("This deletes EVERY image generation on this server (artifacts and "
                              "history rows) and cannot be undone. Repeat with ?confirm=delete-all "
                              "if that is what you want. Nothing was deleted.", 400);
        }
        int n = 0;
        for (const auto & record : image_artifacts->list()) {
            const std::string id = record.value("id", "");
            if (id.empty() || record.value("deleted", false)) { continue; }
            try {
                if (image_artifacts->remove(id)) { n++; }
            } catch (const std::exception &) {
                // an active generation: left alone, reported in the count
            }
        }
        if (server_db_available(this->db)) {
            n += db_generations_delete_all(this->db, "image");
        }
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str(json{{"deleted", n}});
        return res;
    };

    this->get_image_generation = [this](const server_http_req & req) -> server_http_res_ptr {
        auto record = image_artifacts->get(req.get_param("id"));
        if (record.is_null() || record.value("deleted", false)) return make_error("Image generation not found", 404);
        // Same row shape as GET /v1/images/history: one generation fetched by
        // id must not be less honest about its adapter than the list is.
        annotate_history_lora(record);
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->headers["Cache-Control"] = "private, no-store";
        res->data = safe_json_to_str(record);
        return res;
    };
    this->get_image_artifact = [this](const server_http_req & req) -> server_http_res_ptr {
        const auto index = req.get_param("index");
        if (index.size() != 1 || index[0] < '0' || index[0] > '9')
            return make_error("Image artifact not found", 404);
        auto res = std::make_unique<server_http_res>();
        if (!image_artifacts->read_png(req.get_param("id"), index[0] - '0', res->data))
            return make_error("Image artifact not found", 404);
        res->status = 200;
        res->content_type = "image/png";
        res->headers["Cache-Control"] = "private, no-store";
        res->headers["X-Content-Type-Options"] = "nosniff";
        return res;
    };

    this->get_image_thumbnail = [this](const server_http_req & req) -> server_http_res_ptr {
        const auto index = req.get_param("index");
        if (index.size() != 1 || index[0] < '0' || index[0] > '9')
            return make_error("Image thumbnail not found", 404);
        auto res = std::make_unique<server_http_res>();
        if (!image_artifacts->thumbnail(req.get_param("id"), index[0] - '0', res->data))
            return make_error("Image thumbnail not found", 404);
        res->status = 200;
        res->content_type = "image/jpeg";
        // An image generation's artifacts are write-once, so its thumbnail
        // never changes under the same URL.
        res->headers["Cache-Control"] = "private, max-age=31536000, immutable";
        res->headers["X-Content-Type-Options"] = "nosniff";
        return res;
    };

    //
    // GET /v1/images/history
    //
    // List past image generations from the database
    //
    this->get_images_history = [this](const server_http_req & req) -> server_http_res_ptr {
        int limit  = 50;
        int offset = 0;
        {
            std::string s = req.get_param("limit");
            if (!s.empty()) { limit = std::atoi(s.c_str()); }
            s = req.get_param("offset");
            if (!s.empty()) { offset = std::atoi(s.c_str()); }
        }

        limit = std::max(1, std::min(limit, 200));
        offset = std::max(0, std::min(offset, INT_MAX - limit));
        auto gens = image_artifacts->list(size_t(offset + limit));
        if (server_db_available(this->db)) {
            // Fetch enough DB rows to preserve paging after deduplication by server ID.
            auto db_rows = db_generations_list(this->db, "image", offset + limit, 0);
            for (auto & row : db_rows) {
                auto found = std::find_if(gens.begin(), gens.end(), [&row](const json & local) {
                    return local.value("id", "") == row.value("id", "");
                });
                if (found == gens.end()) gens.push_back(std::move(row));
            }
        }
        std::sort(gens.begin(), gens.end(), [](const json & a, const json & b) {
            if (a.value("created_at", int64_t(0)) != b.value("created_at", int64_t(0)))
                return a.value("created_at", int64_t(0)) > b.value("created_at", int64_t(0));
            return a.value("id", "") > b.value("id", "");
        });
        json response = {{"object", "list"}, {"data", json::array()}};
        for (size_t i = offset; i < gens.size() && i < size_t(offset + limit); ++i) {
            // WHICH ADAPTER RENDERED IT, at the top level of the row. The merge
            // was already recorded in `params.lora`, but only as a filesystem
            // path nested two levels down, so `.lora` on a history row read
            // null on a generation that demonstrably merged one.
            annotate_history_lora(gens[i]);
            response["data"].push_back(gens[i]);
        }

        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str(response);
        return res;
    };
}

void server_diffusion_routes::set_db(server_db_ctx * db_ctx) {
    db = db_ctx;
    if (server_db_available(db)) {
        image_artifacts->set_database({
            [db_ctx](const json & record) { return db_image_record_save(db_ctx, record); },
            [db_ctx](const std::string & id) { return db_image_record_get(db_ctx, id); },
            [db_ctx](int limit) { return db_image_records_list(db_ctx, limit); },
            [db_ctx](const std::string & id, int index, const std::string & bytes) {
                return db_image_png_save(db_ctx, id, index, bytes);
            },
            [db_ctx](const std::string & id, int index, std::string & bytes) {
                return db_image_png_get(db_ctx, id, index, bytes);
            }
        });
    }
}

bool server_diffusion_routes::is_ready() const {
    return diffusion_ctx.is_ready();
}

void server_diffusion_routes::add_model(const std::string & path) {
    registry.add_model(path);
}

bool server_diffusion_routes::remove_model(const std::string & path) {
    return registry.remove_model(path);
}

// ── Per-request LoRA selection ─────────────────────────────────────────────
//
// The wire shape is `lora: {"name": "<registry id>", "scale": 1.0}`, with
// `loras: [ ... ]` accepted as an alias for exactly one element. More than one
// is refused with `unsupported_operation` rather than silently merging the
// first: merge-on-load folds the adapter into the weights, and stacking two of
// them is a different (and unbuilt) thing, not a longer list.
//
// EVERY REFUSAL NAMES WHAT IS WRONG. A LoRA that does not fit the model matches
// no tensor and merges nothing, so accepting it would render the BASE model and
// report success -- the same class of silent substitution the unknown-`model`
// 400 above exists to stop.
server_http_res_ptr server_diffusion_routes::resolve_lora_selection(
    const json & body,
    const diffusion_model_info * target,
    lora_selection & out
) {
    out = lora_selection();

    const bool has_lora  = body.contains("lora")  && !body["lora"].is_null();
    const bool has_loras = body.contains("loras") && !body["loras"].is_null();
    if (has_lora && has_loras) {
        return make_error("'lora' and 'loras' are mutually exclusive; send one of them", 400);
    }
    if (!has_lora && !has_loras) {
        return nullptr;   // no LoRA asked for -- run clean
    }

    json entry;
    if (has_lora) {
        entry = body["lora"];
    } else {
        if (!body["loras"].is_array()) {
            return make_error("'loras' must be an array of {\"name\": ..., \"scale\": ...} objects", 400);
        }
        const auto & arr = body["loras"];
        if (arr.empty()) {
            return nullptr;   // an empty list is "no LoRA", not an error
        }
        if (arr.size() > 1) {
            auto res = std::make_unique<server_http_res>();
            res->status = 400;
            res->data = safe_json_to_str(json{{"error", {
                {"message", "this server merges ONE LoRA on load; " +
                            std::to_string(arr.size()) + " were requested. Stacking adapters "
                            "is not implemented -- send a single 'lora'."},
                {"type",    "invalid_request_error"},
                {"code",    "unsupported_operation"},
            }}});
            return res;
        }
        entry = arr[0];
    }

    if (!entry.is_object()) {
        return make_error("'lora' must be an object: {\"name\": \"<registry id>\", \"scale\": 1.0}", 400);
    }
    for (const auto & item : entry.items()) {
        if (item.key() != "name" && item.key() != "scale") {
            return make_error("Unknown key '" + item.key() + "' in 'lora'. It reads: name, scale.", 400);
        }
    }
    if (!entry.contains("name") || !entry["name"].is_string() ||
        entry["name"].get<std::string>().empty()) {
        return make_error("'lora.name' is required and must be the LoRA's installed filename; "
                          "GET /v1/diffusion/models?category=lora lists them", 400);
    }
    out.id = entry["name"].get<std::string>();

    out.scale = 1.0f;
    if (entry.contains("scale") && !entry["scale"].is_null()) {
        if (!entry["scale"].is_number()) {
            return make_error("'lora.scale' must be a number", 400);
        }
        out.scale = entry["scale"].get<float>();
        if (out.scale < MIN_LORA_SCALE || out.scale > MAX_LORA_SCALE) {
            return make_error("'lora.scale' must be between " + std::to_string((int) MIN_LORA_SCALE) +
                              " and " + std::to_string((int) MAX_LORA_SCALE), 400);
        }
    }

    diffusion_model_info lora_info;
    if (!registry.get_model(out.id, lora_info)) {
        return make_error(
            "Unknown LoRA '" + out.id + "'. Request a LoRA by its installed filename "
            "(for example 'krea2-lora-retroanime.gguf'); "
            "GET /v1/diffusion/models?category=lora lists everything the server has indexed.", 400);
    }
    if (lora_info.category != DIFFUSION_MODEL_LORA) {
        return make_error("'" + out.id + "' is a " +
                          std::string(diffusion_model_category_to_string(lora_info.category)) +
                          " model, not a LoRA adapter", 400);
    }

    // Compatibility is checked against the model this request will RUN ON --
    // which may be one the request is asking to load, not the resident one.
    // With no target (nothing loaded and nothing named) the shape has been
    // validated and the handler falls through to its own "no model" answer.
    if (target != nullptr) {
        if (lora_info.lora_base_arch.empty()) {
            return make_error(
                "LoRA '" + out.id + "' records no 'lora.base_arch', so the server cannot tell "
                "which architecture it was trained against. Re-convert it with a converter that "
                "writes that key rather than merging it blind.", 400);
        }
        if (lora_info.lora_base_arch != target->architecture) {
            return make_error(
                "LoRA '" + out.id + "' was trained against '" + lora_info.lora_base_arch +
                "' but '" + target->id + "' is '" + target->architecture +
                "'. A LoRA's weight pairs are named after its base model's tensors, so merging "
                "it here would match nothing and render the base model.", 400);
        }
        const enum llama_diffusion_type t =
            target->diffusion_type >= 0
                ? (enum llama_diffusion_type) target->diffusion_type
                : diffusion_type_from_architecture(target->architecture);
        if (!llama_diffusion_type_capabilities(t).lora) {
            return make_error(
                std::string(llama_diffusion_type_name(t)) + " does not merge a LoRA at load "
                "on this server, so '" + out.id + "' would be accepted and ignored. "
                "GET /v1/diffusion/models reports this as capabilities.lora.", 400);
        }
        // AN IN-CONTEXT ADAPTER ON A FUSED IN-CONTEXT CHECKPOINT IS TWO
        // IDENTITY TRANSFORMS, and the result is noise rather than a copy.
        // The checkpoint already owns the reference-token block that makes the
        // adapter meaningful, so there is nothing for this merge to add -- and
        // it costs a ~15 GB reload besides. Refused by name so the caller
        // learns the file is already fused instead of shipping a broken still.
        // (An ORDINARY style adapter on a fused checkpoint is untouched: only
        // the reference-carrying half collides.)
        if (fused_checkpoint_rejects_in_context_adapter(target->premerged_in_context,
                                                       lora_info.lora_in_context)) {
            return make_error(
                "Checkpoint '" + target->id + "' is a PRE-MERGED in-context model: its own "
                "weights already carry the reference-token block that '" + out.id +
                "' would add. Merging the adapter here would apply the identity transform "
                "twice and render noise. Send the request without 'lora' -- this checkpoint "
                "takes reference images natively.", 400);
        }
    }

    out.present    = true;
    out.path       = lora_info.path;
    out.in_context = lora_info.lora_in_context;
    return nullptr;
}

// Make the resident model match (model, lora, scale).
//
// The compare AND the swap happen inside server_diffusion_ctx::ensure_model(),
// under the mutex that guards the triple. Doing the compare here -- with
// get_model_path() / get_lora_path() -- read three std::strings that a
// concurrent swap_model() clears and reassigns, which is a data race and can
// also observe a triple that never existed.
server_http_res_ptr server_diffusion_routes::apply_model_selection(
    const std::string & model_path,
    const std::string & model_label,
    const lora_selection & lora,
    bool * reloaded
) {
    if (reloaded) { *reloaded = false; }
    switch (diffusion_ctx.ensure_model(model_path, lora.path, lora.scale)) {
        case server_diffusion_ctx::ensure_result::unchanged:
            return nullptr;
        case server_diffusion_ctx::ensure_result::swapped:
            if (reloaded) { *reloaded = true; }
            return nullptr;
        case server_diffusion_ctx::ensure_result::failed:
            break;
    }

    // The failed load already put the previous model back (see
    // swap_model_locked), so this is a refusal of THIS request, not the end of
    // the server's usefulness.
    if (lora.present) {
        return make_error("Failed to load '" + model_label + "' with LoRA '" + lora.id +
                          "'. The model was NOT loaded without it — a base-model render "
                          "must not be returned for a LoRA request.", 500);
    }
    return make_error("Failed to load requested model: " + model_label, 500);
}

server_http_res_ptr server_diffusion_routes::make_error(const std::string & message, int status) {
    auto res = std::make_unique<server_http_res>();
    res->status = status;

    json error_obj = {
        {"error", {
            {"message", message},
            {"type", status >= 500 ? "server_error" : "invalid_request_error"},
            {"code", status}
        }}
    };

    res->data = safe_json_to_str(error_obj);
    return res;
}

std::vector<uint8_t> server_diffusion_routes::encode_png(const struct llama_image * image) {
    std::vector<uint8_t> result;

    if (image == nullptr || image->data == nullptr) {
        return result;
    }

    int len = 0;
    unsigned char * png_data = llama_image_encode_png(image, &len);

    if (png_data != nullptr && len > 0) {
        result.assign(png_data, png_data + len);
        free(png_data);  // llama_image_encode_png uses malloc
    }

    return result;
}

// Diffusion VAEs require dimensions divisible by eight. Keep the public edit
// API permissive by resizing the working image and restoring the caller's
// original geometry after generation.
static struct llama_image resize_rgb_image(const struct llama_image & src, int width, int height) {
    struct llama_image out = {0, 0, 0, LLAMA_PIXEL_FORMAT_UNKNOWN, nullptr};
    if (!src.data || src.channels <= 0 || width <= 0 || height <= 0) return out;
    const int channels = src.channels;
    const size_t bytes = (size_t) width * height * channels;
    out.data = (unsigned char *) malloc(bytes);
    if (!out.data) return out;
    out.width = width; out.height = height; out.channels = channels;
    out.format = (channels == 1) ? LLAMA_PIXEL_FORMAT_GRAY :
                 (channels == 2) ? LLAMA_PIXEL_FORMAT_GRAY_A :
                 (channels == 4) ? LLAMA_PIXEL_FORMAT_RGBA : LLAMA_PIXEL_FORMAT_RGB;
    for (int y = 0; y < height; y++) {
        const float sy = ((y + 0.5f) * src.height / height) - 0.5f;
        const int y0 = std::max(0, std::min(src.height - 1, (int) floorf(sy)));
        const int y1 = std::min(src.height - 1, y0 + 1);
        const float fy = std::max(0.0f, sy - floorf(sy));
        for (int x = 0; x < width; x++) {
            const float sx = ((x + 0.5f) * src.width / width) - 0.5f;
            const int x0 = std::max(0, std::min(src.width - 1, (int) floorf(sx)));
            const int x1 = std::min(src.width - 1, x0 + 1);
            const float fx = std::max(0.0f, sx - floorf(sx));
            unsigned char * d = out.data + ((size_t) y * width + x) * channels;
            for (int c = 0; c < channels; c++) {
                const float a = src.data[((size_t) y0 * src.width + x0) * src.channels + c] * (1.0f - fx) +
                                src.data[((size_t) y0 * src.width + x1) * src.channels + c] * fx;
                const float b = src.data[((size_t) y1 * src.width + x0) * src.channels + c] * (1.0f - fx) +
                                src.data[((size_t) y1 * src.width + x1) * src.channels + c] * fx;
                d[c] = (unsigned char) std::clamp((int) lroundf(a * (1.0f - fy) + b * fy), 0, 255);
            }
        }
    }
    return out;
}

std::string server_diffusion_routes::encode_base64(const std::vector<uint8_t> & data) {
    return base64::encode(reinterpret_cast<const char *>(data.data()), data.size());
}

bool server_diffusion_routes::parse_size(const std::string & size_str, int & width, int & height) {
    // Parse "WxH" format
    size_t x_pos = size_str.find('x');
    if (x_pos == std::string::npos) {
        x_pos = size_str.find('X');
    }
    if (x_pos == std::string::npos) {
        return false;
    }

    try {
        width = std::stoi(size_str.substr(0, x_pos));
        height = std::stoi(size_str.substr(x_pos + 1));
    } catch (const std::exception &) {
        return false;
    }

    // Validate reasonable ranges
    if (width < MIN_DIMENSION || width > MAX_DIMENSION || height < MIN_DIMENSION || height > MAX_DIMENSION) {
        return false;
    }

    return true;
}

bool server_diffusion_routes::progress_callback(int step, int total_steps, void * user_data) {
    auto * ctx = static_cast<server_diffusion_ctx *>(user_data);
    if (ctx != nullptr) {
        ctx->current_step.store(step);
        ctx->total_steps.store(total_steps);

        // Push SSE progress event if streaming (without TAESD, preview_callback won't fire)
        if (ctx->sse_queue) {
            json event = {
                {"step", step},
                {"total_steps", total_steps},
                {"progress", (total_steps > 0) ? (float)step / total_steps : 0.0f}
            };
            ctx->sse_queue->push(format_oai_sse(event));
        }

        return !ctx->cancel_requested.load();
    }
    return true;
}

void server_diffusion_routes::preview_callback(
    int step, int total_steps,
    const struct llama_image * preview,
    void * user_data
) {
    auto * ctx = static_cast<server_diffusion_ctx *>(user_data);
    if (!ctx || !ctx->sse_queue) return;

    // Update progress
    ctx->current_step.store(step);
    ctx->total_steps.store(total_steps);

    json event = {
        {"step", step},
        {"total_steps", total_steps},
        {"progress", (total_steps > 0) ? (float)step / total_steps : 0.0f}
    };

    // Encode preview image if available
    if (preview && preview->data) {
        int len = 0;
        unsigned char * png_data = llama_image_encode_png(preview, &len);
        if (png_data && len > 0) {
            std::string b64 = base64::encode(reinterpret_cast<const char *>(png_data), len);
            event["preview"] = b64;
            free(png_data);
        }
    }

    ctx->sse_queue->push(format_oai_sse(event));
}

//
// Auto-download support for missing text encoder components
//

struct component_download_info {
    std::string hf_repo;
    std::string hf_file;
    std::string local_filename;  // desired filename in models dir
    std::string description;
    std::string component;       // "text_encoder" or "text_encoder_2"
};

// Map model architecture to required HuggingFace downloads for missing components
static std::vector<component_download_info> get_required_downloads(
    const std::string & architecture,
    bool needs_text_encoder,
    bool needs_text_encoder_2,
    bool needs_vae = false,
    bool needs_taesd = false
) {
    std::vector<component_download_info> downloads;
    std::string arch = architecture;
    std::transform(arch.begin(), arch.end(), arch.begin(), ::tolower);

    bool is_sd15 = (arch.find("sd15") != std::string::npos || arch.find("sd1.5") != std::string::npos);
    bool is_sd3 = (arch.find("sd3") != std::string::npos || arch.find("sd.cpp") != std::string::npos);
    bool is_sdxl = (arch.find("sdxl") != std::string::npos || arch.find("kolors") != std::string::npos);
    bool is_flux = (arch.find("flux") != std::string::npos);
    bool is_wan = (arch.find("wan") != std::string::npos);
    bool is_pixart = (arch.find("pixart") != std::string::npos);
    bool is_hunyuan_dit = (arch.find("hunyuan_dit") != std::string::npos || arch.find("hunyuan-dit") != std::string::npos);
    bool is_z_image = (arch.find("z_image") != std::string::npos || arch.find("lumina2") != std::string::npos);
    bool is_chroma = (arch.find("chroma") != std::string::npos);
    bool is_auraflow = (arch.find("auraflow") != std::string::npos);

    // T5-XXL: needed by SD3, FLUX, PixArt, Hunyuan-DiT
    if (needs_text_encoder && (is_sd3 || is_flux || is_pixart || is_hunyuan_dit)) {
        downloads.push_back({
            "city96/t5-v1_1-xxl-encoder-gguf",
            "t5-v1_1-xxl-encoder-Q8_0.gguf",
            "t5-v1_1-xxl-encoder-Q8_0.gguf",
            "T5-XXL text encoder (4.7 GB)",
            "text_encoder",
        });
    }

    // UMT5-XXL: needed by Wan
    if (needs_text_encoder && is_wan) {
        downloads.push_back({
            "city96/umt5-xxl-encoder-gguf",
            "umt5-xxl-encoder-Q8_0.gguf",
            "umt5-xxl-encoder-Q8_0.gguf",
            "UMT5-XXL text encoder (4.7 GB)",
            "text_encoder",
        });
    }

    // Qwen3-4B: needed by Z-Image / Lumina2 (z_image variant)
    if (needs_text_encoder && is_z_image) {
        downloads.push_back({
            "unsloth/Qwen3-4B-GGUF",
            "Qwen3-4B-Q8_0.gguf",
            "Qwen3-4B-Q8_0.gguf",
            "Qwen3-4B text encoder (3.9 GB)",
            "text_encoder",
        });
    }

    // TAESD: tiny VAE for streaming previews (~10 MB each)
    if (needs_taesd) {
        // Determine which variant to download based on model architecture
        std::string taesd_file;
        std::string taesd_desc;

        if (is_flux || is_z_image || is_chroma || is_auraflow) {
            taesd_file = "taesd-flux.gguf";
            taesd_desc = "TAESD for FLUX/16ch (10 MB)";
        } else if (is_sd3) {
            taesd_file = "taesd-sd3.gguf";
            taesd_desc = "TAESD for SD3/16ch (10 MB)";
        } else if (is_sdxl) {
            taesd_file = "taesd-sdxl.gguf";
            taesd_desc = "TAESD for SDXL (10 MB)";
        } else if (is_sd15) {
            taesd_file = "taesd-sd.gguf";
            taesd_desc = "TAESD for SD1.5 (10 MB)";
        } else {
            // Default to SD variant for unknown architectures
            taesd_file = "taesd-sd.gguf";
            taesd_desc = "TAESD for SD (10 MB)";
        }

        downloads.push_back({
            "madebyollin/taesd",  // TODO: update when HF repo is created
            taesd_file,
            taesd_file,
            taesd_desc,
            "taesd",
        });
    }

    // Note: FLUX VAE (~160 MB) is needed by FLUX, Z-Image/Lumina2, and Chroma,
    // but there is no publicly hosted standalone FLUX VAE GGUF yet.
    // Users must provide flux-vae.gguf or ae-f16.gguf in the model directory.
    (void)needs_vae;

    // Note: CLIP-L and CLIP-G GGUF downloads for SD3 pooled embeddings
    // are not yet widely available in GGUF format.
    // T5-XXL provides the primary text conditioning; CLIP pooled embeddings
    // are a secondary quality enhancement.
    (void)needs_text_encoder_2;

    return downloads;
}

// Check if a file matching the expected name exists in a directory or its subdirs
static std::string find_component_file(const std::string & dir, const std::string & filename) {
    namespace fs = std::filesystem;
    std::error_code ec;

    // Check direct path
    std::string direct = dir + "/" + filename;
    if (fs::exists(direct, ec)) {
        return direct;
    }

    // Check subdirectories (one level)
    for (const auto & entry : fs::directory_iterator(dir, fs::directory_options::skip_permission_denied, ec)) {
        if (!entry.is_directory(ec)) continue;
        std::string subpath = entry.path().string() + "/" + filename;
        if (fs::exists(subpath, ec)) {
            return subpath;
        }
    }

    // Check HF download cache (files are named repo_file with slashes replaced)
    std::string cache_dir = fs_get_cache_directory();
    if (!cache_dir.empty()) {
        // Direct name in cache
        std::string cache_path = cache_dir + filename;
        if (fs::exists(cache_path, ec)) {
            return cache_path;
        }
    }

    return "";
}

json server_diffusion_routes::auto_download_missing_components(
    const std::string & model_path,
    const std::string & architecture
) {
    json downloads_json = json::array();

    if (!download_mgr) {
        return downloads_json;
    }

    // Use get_info to check what's in the file
    struct llama_diffusion_model_info minfo = llama_diffusion_get_info(model_path.c_str());

    bool needs_te = !minfo.has_text_encoder;
    bool needs_te2 = !minfo.has_text_encoder_2;

    // Also check if the text encoder exists as a separate file nearby
    std::string model_dir = std::filesystem::path(model_path).parent_path().string();

    // Build list of directories to search: model dir + server models dir
    std::vector<std::string> search_dirs = { model_dir };
    if (!this->params.models_dir.empty() && this->params.models_dir != model_dir) {
        search_dirs.push_back(this->params.models_dir);
    }

    // Helper: find a component file, and if found outside model_dir, create a symlink
    // so that load_unified can discover it in the model's directory
    auto find_and_link = [&model_dir](const std::vector<std::string> & dirs,
                                       const std::vector<std::string> & names) -> std::string {
        for (const auto & dir : dirs) {
            for (const auto & name : names) {
                std::string found = find_component_file(dir, name);
                if (!found.empty()) {
                    // If found outside model_dir, create symlink for discovery
                    std::string link_path = model_dir + "/" + name;
                    std::error_code ec;
                    if (!std::filesystem::exists(link_path, ec) && found != link_path) {
                        std::filesystem::create_symlink(found, link_path, ec);
                        if (!ec) {
                            LOG_INF("auto_download: linked %s -> %s\n", link_path.c_str(), found.c_str());
                        } else {
                            LOG_WRN("auto_download: symlink failed: %s\n", ec.message().c_str());
                        }
                    }
                    return found;
                }
            }
        }
        return "";
    };

    if (needs_te) {
        // Check if T5/UMT5/Qwen3 text encoder already exists in search directories
        std::vector<std::string> te_names = {
            "t5-v1_1-xxl-encoder-Q8_0.gguf",
            "t5-xxl-encoder-Q8_0.gguf",
            "umt5-xxl-encoder-Q8_0.gguf",
            "t5xxl.gguf",
            "Qwen3-4B-Q8_0.gguf",
            "qwen3-4b-q8_0.gguf",
            "Qwen3-4B.gguf",
            "Qwen3-4B-UD-Q8_K_XL.gguf",
            "Qwen3-4B-UD-Q4_K_XL.gguf",
            "Qwen3-4B-Q4_K_M.gguf",
            "Qwen3-4B-F16.gguf",
        };
        if (!find_and_link(search_dirs, te_names).empty()) {
            needs_te = false;
        }
    }

    // Check if VAE exists as a separate file
    bool needs_vae = !minfo.has_vae;
    if (needs_vae) {
        std::vector<std::string> vae_names = {
            "vae.gguf",
            "flux-vae.gguf",
            "ae-f16.gguf",
            "ae.gguf",
            "sdxl-vae.gguf",
            "sd15-vae-f16.gguf",
        };
        if (!find_and_link(search_dirs, vae_names).empty()) {
            needs_vae = false;
        }
    }

    // Check if TAESD exists for streaming previews
    // Link ALL taesd variants found (not just the first) so auto_load_taesd
    // can pick the correct one based on model architecture
    bool needs_taesd = true;
    {
        std::vector<std::string> taesd_names = {
            "taesd-sd.gguf", "taesd-sdxl.gguf", "taesd-sd3.gguf", "taesd-flux.gguf",
        };
        for (const auto & name : taesd_names) {
            std::vector<std::string> single = { name };
            if (!find_and_link(search_dirs, single).empty()) {
                needs_taesd = false;
            }
        }
    }

    auto required = get_required_downloads(architecture, needs_te, needs_te2, needs_vae, needs_taesd);

    std::string hf_token;
    const char * env_token = std::getenv("HF_TOKEN");
    if (!env_token) env_token = std::getenv("HUGGING_FACE_HUB_TOKEN");
    if (env_token) hf_token = env_token;

    for (const auto & comp : required) {
        // Check if already downloaded to cache
        std::string cache_filename = comp.hf_repo + "_" + comp.hf_file;
        for (auto & c : cache_filename) {
            if (c == '/' || c == '\\' || c == ':' || c == '*' || c == '?' ||
                c == '"' || c == '<'  || c == '>' || c == '|') {
                c = '_';
            }
        }
        std::string cache_path = fs_get_cache_directory() + cache_filename;
        if (std::filesystem::exists(cache_path)) {
            LOG_INF("auto_download: %s already in cache: %s\n", comp.description.c_str(), cache_path.c_str());

            // Create symlink in models dir so model discovery finds it
            std::string link_path = model_dir + "/" + comp.local_filename;
            std::error_code ec;
            if (!std::filesystem::exists(link_path, ec)) {
                std::filesystem::create_symlink(cache_path, link_path, ec);
                if (!ec) {
                    LOG_INF("auto_download: created symlink %s -> %s\n", link_path.c_str(), cache_path.c_str());
                }
            }
            continue;
        }

        LOG_INF("auto_download: starting download of %s from %s/%s\n",
                comp.description.c_str(), comp.hf_repo.c_str(), comp.hf_file.c_str());

        std::string dl_id = download_mgr->start_download(comp.hf_repo, comp.hf_file, hf_token);

        downloads_json.push_back({
            {"download_id", dl_id},
            {"component",   comp.component},
            {"description", comp.description},
            {"repo",        comp.hf_repo},
            {"file",        comp.hf_file},
        });
    }

    // Track which components are missing so on_component_downloaded can reload
    model_missing_text_encoder = needs_te;
    model_missing_text_encoder_2 = needs_te2;

    return downloads_json;
}

void server_diffusion_routes::on_component_downloaded(const std::string & path) {
    if (!diffusion_ctx.ctx) {
        return;
    }

    std::string filename = std::filesystem::path(path).filename().string();
    std::string filename_lower = filename;
    std::transform(filename_lower.begin(), filename_lower.end(), filename_lower.begin(), ::tolower);

    // Check if this is a TAESD download
    bool is_taesd = (filename_lower.find("taesd") != std::string::npos ||
                     filename_lower.find("taef") != std::string::npos);

    if (is_taesd) {
        std::string current_model = diffusion_ctx.get_model_path();
        if (current_model.empty()) return;

        // Create symlink in model directory
        std::string model_dir = std::filesystem::path(current_model).parent_path().string();
        // Extract TAESD filename from cache path (e.g. "taesd-flux.gguf")
        std::string original_filename;
        for (const auto & known : {"taesd-sd.gguf", "taesd-sdxl.gguf", "taesd-sd3.gguf", "taesd-flux.gguf"}) {
            if (filename.find(known) != std::string::npos) {
                original_filename = known;
                break;
            }
        }
        if (original_filename.empty()) {
            original_filename = filename;
        }

        std::string link_path = model_dir + "/" + original_filename;
        std::error_code ec;
        if (!std::filesystem::exists(link_path, ec)) {
            std::filesystem::create_symlink(path, link_path, ec);
            if (!ec) {
                LOG_INF("on_component_downloaded: created TAESD symlink %s -> %s\n", link_path.c_str(), path.c_str());
            }
        }

        // Auto-load the TAESD
        if (diffusion_ctx.taesd == nullptr) {
            diffusion_ctx.auto_load_taesd(current_model);
        }
        return;
    }

    // Check if the downloaded file is a text encoder we were waiting for
    if (!model_missing_text_encoder && !model_missing_text_encoder_2) {
        return;
    }

    bool is_t5 = (filename_lower.find("t5") != std::string::npos ||
                  filename_lower.find("umt5") != std::string::npos);
    bool is_qwen = (filename_lower.find("qwen3") != std::string::npos);
    bool is_clip = (filename_lower.find("clip") != std::string::npos);
    bool is_text_encoder = is_t5 || is_qwen;

    if ((model_missing_text_encoder && is_text_encoder) || (model_missing_text_encoder_2 && is_clip)) {
        // The MERGED LoRA is carried across this reload. Reloading with the
        // default (no LoRA) would silently drop an adapter the operator asked
        // for, just because a text encoder finished downloading.
        const auto resident = diffusion_ctx.get_resident();
        std::string current_model = resident.model_path;
        if (current_model.empty()) return;

        // Create symlink from model directory to the downloaded file
        std::string model_dir = std::filesystem::path(current_model).parent_path().string();
        std::string original_filename;

        // Extract original filename from the cache mangled name
        // Format: repo_file with slashes replaced by underscores
        // e.g., city96_t5-v1_1-xxl-encoder-gguf_t5-v1_1-xxl-encoder-Q8_0.gguf
        // We want: t5-v1_1-xxl-encoder-Q8_0.gguf
        // NOTE: Must use rfind() since the repo name may contain the same pattern
        //       (e.g. city96_t5-v1_1-xxl-encoder-gguf contains "t5-v1_1-xxl-encoder")
        for (const auto & known : {"t5-v1_1-xxl-encoder", "t5-xxl-encoder", "umt5-xxl-encoder", "t5xxl", "Qwen3", "qwen3", "clip"}) {
            size_t pos = filename.rfind(known);
            if (pos != std::string::npos) {
                original_filename = filename.substr(pos);
                break;
            }
        }
        if (original_filename.empty()) {
            // Fallback: use everything after last repo separator
            size_t last_underscore = filename.rfind('_');
            original_filename = (last_underscore != std::string::npos) ? filename.substr(last_underscore + 1) : filename;
        }

        std::string link_path = model_dir + "/" + original_filename;
        std::error_code ec;
        if (!std::filesystem::exists(link_path, ec)) {
            std::filesystem::create_symlink(path, link_path, ec);
            if (!ec) {
                LOG_INF("on_component_downloaded: created symlink %s -> %s\n", link_path.c_str(), path.c_str());
            } else {
                LOG_WRN("on_component_downloaded: failed to create symlink: %s\n", ec.message().c_str());
            }
        }

        // Auto-reload the model to pick up the new component
        LOG_INF("on_component_downloaded: reloading model '%s' to pick up downloaded component\n", current_model.c_str());

        if (diffusion_ctx.swap_model(current_model, resident.lora_path, resident.lora_scale)) {
            model_missing_text_encoder = false;
            model_missing_text_encoder_2 = false;
            LOG_INF("on_component_downloaded: model reloaded successfully with new component\n");
        } else {
            LOG_WRN("on_component_downloaded: failed to reload model\n");
        }
    }
}
