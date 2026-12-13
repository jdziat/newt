#pragma once

#include "server-http.h"
#include "server-diffusion-models.h"
#include "server-video-artifacts.h"
#include "llama-video-diffusion.h"
#include "llama-media.h"

#include <string>
#include <memory>
#include <mutex>
#include <thread>
#include <atomic>
#include <functional>
#include <vector>
#include <cstdint>

struct common_params;
struct server_db_ctx;

//
// Video diffusion server context
//
// Manages loaded video diffusion models and handles video generation requests
//

// Lifecycle of the video model slot, for the async load contract.
// UNLOADED -> LOADING -> READY | FAILED; FAILED is sticky until the next load
// attempt so a poller always sees the terminal error rather than a silent
// reset to "unloaded".
enum video_lifecycle_state {
    VIDEO_LIFECYCLE_UNLOADED = 0,
    VIDEO_LIFECYCLE_LOADING  = 1,
    VIDEO_LIFECYCLE_READY    = 2,
    VIDEO_LIFECYCLE_FAILED   = 3,
};

const char * video_lifecycle_name(int state);

struct server_video_ctx {
    struct llama_video_ctx * ctx = nullptr;
    std::string model_path;
    mutable std::mutex mtx; // for thread-safe access (mutable for const methods)

    // Progress tracking
    std::atomic<int>  current_frame{0};
    std::atomic<int>  total_frames{0};
    std::atomic<int>  current_step{0};
    std::atomic<int>  total_steps{0};
    std::atomic<bool> is_generating{false};

    // ── THE STATUS SNAPSHOT, DELIBERATELY OUTSIDE `mtx` ──────────────────────
    //
    // A generation holds `mtx` for its WHOLE run -- minutes to hours. Anything
    // that takes `mtx` to answer a question therefore stops answering the moment
    // a render starts, and GET /v1/videos/status did exactly that: `is_ready()`
    // locks, and the frame-constraint enumeration locks. So the one endpoint a
    // client polls FOR PROGRESS blocked until the render it was reporting on had
    // finished. Measured on this branch before the fix: /v1/videos/status
    // returned nothing at all for the duration of an LTX-2.5 render.
    //
    // These three are that endpoint's answer, published on every load/unload and
    // read without ever touching `mtx`. `meta_mtx` is held only for the
    // microseconds it takes to copy two strings, and never across a render.
    std::atomic<bool> ready_snapshot{false};
    // The resolution the loaded model renders at, which is fixed at load time.
    //
    // P1-4. `size` is discarded for a text-only request -- the render happens at
    // this geometry whatever was asked for -- so a client had no way to know
    // what it was about to get, and the UI dutifully printed back the number it
    // had sent (512x512 under a clip that is 832x480). Published here rather
    // than read from `ctx` for the same reason everything else in this block is:
    // a render owns `mtx` for its whole run. 0 when nothing is loaded.
    std::atomic<int>  width_snapshot{0};
    std::atomic<int>  height_snapshot{0};
    mutable std::mutex meta_mtx;
    std::string model_path_snapshot;      // guarded by meta_mtx
    std::string lora_path_snapshot;       // guarded by meta_mtx; empty = none
    float       lora_scale_snapshot = 0.0f; // guarded by meta_mtx; valid when lora_path is set
    std::string frames_json_snapshot;     // guarded by meta_mtx; serialised constraint

    // ── Async load lifecycle (same lock-free discipline as the block above) ──
    // A load takes minutes for LTX-2.5, so POST /v1/videos/models/load can run
    // it on a background thread and answer 202; these fields are what the
    // poll endpoint reads without ever touching `mtx`.
    std::atomic<int> lifecycle{VIDEO_LIFECYCLE_UNLOADED};
    std::string loading_model_snapshot;   // guarded by meta_mtx; id being loaded
    std::string load_error_snapshot;      // guarded by meta_mtx; terminal error text
    std::string evicting_snapshot;        // guarded by meta_mtx; id the load replaces
    std::thread loader;                   // joined before reuse and in the destructor

    void set_load_meta(const std::string & loading, const std::string & error,
                       const std::string & evicting) {
        std::lock_guard<std::mutex> lock(meta_mtx);
        loading_model_snapshot = loading;
        load_error_snapshot    = error;
        evicting_snapshot      = evicting;
    }
    void get_load_meta(std::string & loading, std::string & error,
                       std::string & evicting) const {
        std::lock_guard<std::mutex> lock(meta_mtx);
        loading  = loading_model_snapshot;
        error    = load_error_snapshot;
        evicting = evicting_snapshot;
    }

    // Recompute the snapshot from `ctx`. THE CALLER MUST HOLD `mtx`, which is
    // what makes reading `ctx` here safe; it is called from load/swap/unload.
    void publish_snapshot();

    // The published constraint, or the empty-model default. Never takes `mtx`.
    std::string frames_json() const {
        std::lock_guard<std::mutex> lock(meta_mtx);
        return frames_json_snapshot;
    }

    std::string model_path_now() const {
        std::lock_guard<std::mutex> lock(meta_mtx);
        return model_path_snapshot;
    }

    // The adapter merged into the loaded model, or an empty string when none
    // is. Reads the snapshot rather than the context, so it is safe to call
    // while a generation holds the render mutex.
    void get_lora_now(std::string & lora, float & scale) const {
        std::lock_guard<std::mutex> lock(meta_mtx);
        lora  = lora_path_snapshot;
        scale = lora_scale_snapshot;
    }

    server_video_ctx() = default;
    ~server_video_ctx();

    // Load a video diffusion model. `lora_path` empty means no adapter; an
    // adapter is merged in place and becomes part of the loaded identity.
    bool load(const std::string & path,
              const std::string & lora_path = std::string(),
              float lora_scale = 1.0f);

    // Unload the current model
    void unload();

    // Swap the currently loaded model for a different one (thread-safe)
    // Returns false if a generation is in progress or load fails
    //
    // The LoRA pair is part of the loaded identity, exactly as on the image
    // side: a merge is in place and irreversible, so "the same model with a
    // different adapter" and "the same model with no adapter" are both a
    // reload.
    bool swap_model(const std::string & path,
                    const std::string & lora_path = std::string(),
                    float lora_scale = 1.0f);

    // Get the path of the currently loaded model
    std::string get_model_path() const { return model_path; }

    // Check if a model is loaded AND has everything generation needs (thread-safe).
    //
    // `ctx != nullptr` alone is not enough: a video context can load its DiT and
    // still be missing the VAE or text encoder, in which case generation dies at
    // decode with a generic 500 instead of reporting "no model loaded". The
    // pipeline already tracks this; ask it. Mirrors server_diffusion_ctx::is_ready(),
    // which likewise defers to llama_diffusion_is_ready().
    bool is_ready() const {
        std::lock_guard<std::mutex> lock(mtx);
        return ctx != nullptr && llama_video_diffusion_is_ready(ctx);
    }

    // Try to start generation - returns false if already generating (atomic)
    bool try_start_generating() {
        bool expected = false;
        return is_generating.compare_exchange_strong(expected, true);
    }
};

// TRUE while a video operation owns the GPU, with `what` set to a phrase
// naming it -- "a video render on 'ltx2.gguf'", "a video model load of
// 'x.gguf'". FALSE with `what` cleared otherwise.
//
// The mirror of diffusion_train_active_job(): a free function over a
// process-wide latch, because the reader is the TRAINING routes, which hold no
// handle on the video routes. Training refuses to START while this is true --
// the other half of an interlock that used to be enforced in one direction
// only. A loaded-but-idle video model is deliberately NOT reported: it holds
// VRAM, but nothing is running, and refusing training for it would refuse
// training on every host that ever loaded a video model.
bool video_generation_active(std::string & what);

// ── The image model is in the way ───────────────────────────────────────────
//
// One GPU, two diffusion pipelines. MEASURED on 96 GiB GPU:
// after the chat's image tool rendered, krea2-turbo-q4_0 held 94.4 of
// 97.9 GiB, and the next LTX-2.5 render could not allocate 1014 MiB for its DiT
// forward weights. ltx2_gpu falls back to the CPU rather than failing
// (src/llama-ltx2-gpu.cpp), so the render did not error: it ran the 22B
// DiT on the host at 0% GPU and 754% CPU, for hours, with nothing in the HTTP
// response to say the request had changed character. The same request with the
// image model gone ran on the GPU and returned in about 2.5 minutes.
//
// So a video render evicts the image model first. It is cheap to undo: the
// image endpoints reload on demand (apply_model_selection), so the cost of
// being wrong is one model load, while the cost of NOT evicting is a render
// that takes a hundred times longer and says nothing.
//
// TWO CASES MUST NOT EVICT, and they are why this is a function rather than an
// `if`: an image render in flight (freeing its weights mid-sample is worse than
// a slow video render), and nothing resident (reporting an eviction that names
// no model gives a client something false to act on).
struct video_image_eviction_decision {
    bool        evict = false;
    // Why not, when `evict` is false AND something was there to evict. Empty
    // when there was simply nothing to do.
    std::string reason;
};

inline video_image_eviction_decision video_should_evict_image_model(
    bool image_model_resident, bool image_busy
) {
    video_image_eviction_decision d;
    if (!image_model_resident) return d;          // nothing to do, not a refusal
    if (image_busy) {
        d.reason = "the image pipeline is busy, so its model was left resident; "
                   "this render may fall back to the CPU if the device is short";
        return d;
    }
    d.evict = true;
    return d;
}

// The one-line account an LLM eviction rides back on. Free functions so the
// composition is testable without a routes object: an "evicted" note naming a
// count of zero, or a note that reads as two notes run together, is a lie a
// caller would act on.
inline std::string video_llm_eviction_note(int evicted, const std::string & reason) {
    if (evicted > 0) {
        return "stopped " + std::to_string(evicted) +
               (evicted == 1 ? " chat model" : " chat models") + " to free the device";
    }
    return reason;
}

// Join two device notes without inventing a separator around an empty one.
inline std::string video_device_note_join(const std::string & first, const std::string & second) {
    if (first.empty())  return second;
    if (second.empty()) return first;
    return first + "; " + second;
}

//
// Video routes handler
//

struct common_prompt_enhancer;

struct server_video_routes {
    server_video_routes(const common_params & params);
    ~server_video_routes();

    // Check if video model is loaded and ready
    bool is_ready() const;

    // POST /v1/videos/generations - Text-to-video generation (AnimateDiff)
    server_http_context::handler_t post_videos_generations;

    // POST /v1/videos/from-image - Image-to-video generation (SVD)
    server_http_context::handler_t post_videos_from_image;

    // GET /v1/videos/status - Get current generation status (progress, ETA)
    server_http_context::handler_t get_videos_status;
    // Stop the running render. Lives HERE and not on the image routes: the old
    // /v1/videos/cancel cancelled the IMAGE diffusion context and answered
    // {"status":"cancelled"} regardless, so Stop acknowledged a cancellation
    // the video loop never saw.
    server_http_context::handler_t post_videos_cancel;

    // GET /v1/videos/history - List past video generations (requires DB)
    server_http_context::handler_t get_videos_history;
    // DELETE /v1/videos/history/:id and DELETE /v1/videos/history. The server
    // holds the ROW of a video generation, never its bytes (those stay in the
    // browser that rendered it), so "clear the gallery" on the video side was
    // local-only and every cleared entry came back from the server on reload.
    // Images had a delete route; videos now have the same.
    server_http_context::handler_t delete_video_generation;
    server_http_context::handler_t delete_videos_history;

    // GET /v1/videos/generations/:id/artifacts/0 -- the retained mp4.
    //
    // The video side of the image artifact route. Without it a clip lived only
    // in the browser that rendered it, so the gallery on any other machine had
    // a record with nothing to play.
    server_http_context::handler_t get_video_artifact;
    server_http_context::handler_t get_video_checkpoint_artifact;
    server_http_context::handler_t get_video_thumbnail;
    server_http_context::handler_t get_video_checkpoint_thumbnail;

    // POST /v1/videos/models/load - Load a video model into the VIDEO context.
    //
    // THIS ROUTE EXISTS BECAUSE THERE WAS NO WAY TO ANSWER "what can this model
    // do?" WITHOUT RENDERING SOMETHING. /v1/diffusion/models/load loads into
    // server_diffusion_ctx and never touches the video context, so a client that
    // selected a video model there got model_loaded:true from the diffusion
    // status and model_loaded:false with an empty frames.valid from
    // /v1/videos/status -- two contradictory answers about the same file. The
    // web UI's frame stepper reads the second, found no valid counts, and
    // disabled itself at 1 for every video model on every host; that is the
    // whole of P0-3, and it is unfixable client-side because the constraint the
    // client needs only exists once the video context holds the model.
    //
    // Loading was previously possible only as a side effect of generating.
    // Returns the loaded model and its frame constraint, so one round trip
    // answers both "is it loaded" and "what counts will you accept".
    server_http_context::handler_t post_videos_models_load;
    // POST /v1/videos/models/unload: release the video slot without a process
    // restart. 200 whether or not anything was loaded (it is idempotent, and the
    // body says which); 409 while a load or a render holds the device.
    server_http_context::handler_t post_videos_models_unload;

    // GET /v1/videos/models/status - the poll half of the async load contract.
    // Lock-free: answers during loads AND during renders (the whole point).
    server_http_context::handler_t get_videos_models_status;

    // Staged video pipeline: durable-shaped orchestration API. The first
    // implementation keeps pipeline state in-process when no workflow backend
    // is configured; the request/response contract is identical for Semanta.
    server_http_context::handler_t post_video_pipelines;
    server_http_context::handler_t get_video_pipeline;
    server_http_context::handler_t get_video_pipelines;
    server_http_context::handler_t delete_video_pipeline;
    server_http_context::handler_t post_video_pipeline_plan;
    server_http_context::handler_t post_video_pipeline_checkpoints;
    server_http_context::handler_t post_video_pipeline_checkpoint_approve;
    // Regenerate ONE still without touching the plan. Existed only as "replan,
    // then regenerate every checkpoint" before: a single wrong still cost the
    // whole storyboard and every other approved frame on it.
    server_http_context::handler_t post_video_pipeline_checkpoint_regenerate;
    // Remove one still, or every still, keeping the plan. Each drops the PNG
    // and any segment that was rendered from it.
    server_http_context::handler_t delete_video_pipeline_checkpoint;
    server_http_context::handler_t delete_video_pipeline_checkpoints;
    server_http_context::handler_t post_video_pipeline_render;
    server_http_context::handler_t post_video_pipeline_cancel;
    server_http_context::handler_t get_video_pipeline_events;
    server_http_context::handler_t post_video_pipeline_workflow_event;
    server_http_context::handler_t post_video_pipeline_plan_generate;
    server_http_context::handler_t post_video_pipeline_plan_revise;
    server_http_context::handler_t post_video_pipeline_settings;
    server_http_context::handler_t image_generator;
    server_http_context::handler_t image_editor;
    server_http_context::handler_t video_generator;
    // The pipeline's storyboard planner borrows the chat completion route.
    server_http_context::handler_t chat_generator;

    // LTX-2.5 training is a distinct temporal worker; these routes must not
    // fall through to the Krea-2 image trainer.
    server_http_context::handler_t post_ltx2_training_asset;
    server_http_context::handler_t get_ltx2_training_assets;
    server_http_context::handler_t get_ltx2_training_asset;
    server_http_context::handler_t delete_ltx2_training_asset;
    server_http_context::handler_t post_ltx2_training_dataset;
    server_http_context::handler_t get_ltx2_training_datasets;
    server_http_context::handler_t get_ltx2_training_dataset;

    // Stable instance identity for external coordinators (leases): the same
    // machine id the DB crash-reconciliation keys on, plus the listen port.
    std::string instance_machine;
    int         instance_port = 0;

    // Set optional database context for persistence
    void set_db(server_db_ctx * db_ctx);
    void set_image_generator(server_http_context::handler_t handler) { image_generator = std::move(handler); }
    void set_image_editor(server_http_context::handler_t handler) { image_editor = std::move(handler); }
    void set_video_generator(server_http_context::handler_t handler) { video_generator = std::move(handler); }
    void set_chat_generator(server_http_context::handler_t handler) { chat_generator = std::move(handler); }

    // Share the diffusion model registry (owned by server_diffusion_routes) so
    // a request may name a video model by its installed filename and have it
    // resolved and loaded on demand. Without this, video generation only ever
    // serves whatever --video-model/--diffusion-model was passed at startup.
    // Must outlive this object.
    void set_model_registry(const server_diffusion_model_registry * reg);

    // How this routes object frees the image model's device memory before a
    // video render. See video_should_evict_image_model above for why.
    //
    // A CALLBACK, not a pointer to the image routes: server-video.h would
    // otherwise have to know server_diffusion_ctx's shape, and the one thing it
    // needs (unload if idle, say what happened) is one sentence. server.cpp
    // owns both objects and supplies it.
    //
    // The callback returns what it did: `model` names the file it unloaded (or
    // the one it left alone), `reason` is non-empty only when something was
    // resident and could not be freed. Never throws; a server built without an
    // image side has no evictor and every video path runs unchanged.
    struct image_eviction_result {
        bool        evicted = false;
        std::string model;
        std::string reason;
    };
    void set_image_model_evictor(std::function<image_eviction_result()> fn);

    // How this routes object frees the CHAT models' device memory before a
    // video render. Same shape and the same reason as the image evictor, for a
    // worse failure: a router host keeps several LLM instances resident, and on
    // 2026-09-16 at 08:09:06 a 60-second render asked for from chat placed the
    // LTX-2.5 DiT next to them and took the WHOLE SERVER down with
    // "CUDA error: the resource allocation failed" (ggml-cuda.cu:105 aborts the
    // process; it does not fail the request). Every chat on the host died with
    // it.
    //
    // Unlike the image evictor this does not wait for idle. A chat turn is
    // cheap to retry and the router reloads on the next request, where leaving
    // the weights resident is what crashes the process. `evicted` counts the
    // instances stopped.
    struct llm_eviction_result {
        int         evicted = 0;
        std::string reason;
    };
    void set_llm_model_evictor(std::function<llm_eviction_result()> fn);

    // ── THE OTHER DIRECTION ─────────────────────────────────────────────────
    //
    // Free the video model IF IT IS IDLE, so an image load can have the device.
    // Eviction used to run one way only: a video render dropped the image model
    // and every chat model, while an image render evicted nothing. On
    // 2026-09-17 an idle LTX-2.5 held enough of a 97.9 GB card that the image
    // model's text encoder could not get a 2414 MiB context.
    //
    // IDLE IS THE WHOLE CONTRACT. A render in flight is never killed to make
    // room for another; `evicted` is 0 and `reason` says why.
    struct video_eviction_result {
        int         evicted = 0;
        std::string model;
        std::string reason;
    };
    video_eviction_result evict_video_model_if_idle();

private:
    const common_params & params;
    server_video_ctx video_ctx;
    server_db_ctx * db = nullptr;
    const server_diffusion_model_registry * registry = nullptr;

    // Where a rendered clip is kept so it can be opened again. Constructed with
    // the server's artifacts directory; every operation fails honestly when it
    // could not be created, and a render still returns its bytes to the caller.
    std::shared_ptr<server_video_artifacts> video_artifacts;
    std::function<image_eviction_result()> image_evictor;
    std::function<llm_eviction_result()>   llm_evictor;
    mutable std::mutex pipeline_workers_mtx;
    std::vector<std::thread> pipeline_workers;

    // Free the image model's VRAM, if there is one and it is idle. Returns a
    // one-line account for the log and the response, or an empty string when
    // nothing was resident. Safe to call with no evictor installed.
    std::string evict_image_model_for_device();

    // Stop resident chat model instances so the video model has the device.
    // Returns a one-line account for the log and the response, empty when
    // nothing was resident or no evictor is installed.
    std::string evict_llm_models_for_device();

    // LTX-2.5 prompt enhancer (Gemma-4 E2B). Loaded LAZILY on the first request
    // that wants it, not at startup: a server started with --video-prompt-enhancer-model
    // should not pay 5 GB of RAM for an endpoint nobody calls. `enhancer_tried`
    // makes the failure sticky, so a bad path is reported once and then costs
    // nothing per request. Never fatal -- a null enhancer means "use the raw
    // prompt", which is what the server did before this existed.
    struct common_prompt_enhancer * enhancer = nullptr;
    bool enhancer_tried = false;
    mutable std::mutex enhancer_mtx;
    struct common_prompt_enhancer * get_prompt_enhancer();

    // Helper to create error responses
    static server_http_res_ptr make_error(const std::string & message, int status);

    // True for the five historical model aliases (and the empty string), which
    // name a model *family* rather than a file and must keep their pre-registry
    // meaning: metadata only, served by whatever was loaded at startup.
    static bool is_legacy_video_model_alias(const std::string & model);

    // Resolve a non-legacy model id/path through the shared registry and load it
    // into the video context if it is not already loaded.
    // Returns nullptr on success, or a populated error response to return as-is.
    server_http_res_ptr resolve_and_load_video_model(const std::string & model,
                                                    const std::string & lora = std::string(),
                                                    float lora_scale = 1.0f);

    // ── STORYBOARD PLANNING, SHARED BY /plan/generate AND /plan/revise ──────
    //
    // Read a pipeline record from the in-process map, falling back to the
    // database so a plan can be revised after a restart. Returns null JSON when
    // there is no such pipeline. Locks g_pipeline_mtx itself.
    json pipeline_snapshot(const std::string & id);

    // Turn a conversation into a validated storyboard and persist it. `history`
    // is the prior turns (may be empty for a fresh generate); the returned
    // messages are appended to whatever `replace_history` keeps. The chat model
    // is `chat_model` from the request body, then the pipeline's stored
    // `chat_model`, then the server default. Returns an error response on any
    // refusal -- the caller returns it verbatim.
    server_http_res_ptr plan_pipeline_with_chat(const std::string & id,
                                                const json & history,
                                                const json & body,
                                                const std::function<bool()> & should_stop,
                                                bool replace_history);
    // Resolve and category-check a LoRA adapter for the video pipeline.
    // Empty `lora` is valid and returns a null error with an empty lora_path:
    // "no adapter" is the default, not an error.
    server_http_res_ptr resolve_video_lora_info(const std::string & lora,
                                                std::string & lora_path);

    server_http_res_ptr resolve_video_model_info(const std::string & model,
                                                 diffusion_model_info & info);
    server_http_res_ptr videos_load_accepted(const std::string & model, const std::string & evicts);
    server_http_res_ptr videos_load_ready_response(const std::string & model);

    // Helper to encode video frames to base64
    static std::string encode_frames_base64(const struct llama_video * video);

    // Helper to encode single frame to PNG base64
    static std::string encode_frame_base64(const struct llama_image * frame);

    // Helper to encode video to MP4 (if FFmpeg available)
    //
    // `audio_ctx`, when non-NULL, is peeked for a soundtrack to mux into the
    // same container. `*audio_muxed` (when non-NULL) is set from the writer's
    // own state -- true only if an audio stream really ended up in the file --
    // and is what the response's `audio_in_container` field carries.
    static std::vector<uint8_t> encode_mp4(const struct llama_video * video,
                                           struct llama_video_ctx * audio_ctx = nullptr,
                                           bool * audio_muxed = nullptr);

    // Parse size string "WxH" into width and height
    static bool parse_size(const std::string & size_str, int & width, int & height);

    // Progress callback for video diffusion generation
    static void progress_callback(int frame, int total_frames, int step, int total_steps, void * user_data);
};
