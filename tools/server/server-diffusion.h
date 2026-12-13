#pragma once
#include "server-image-artifacts.h"

#include "server-http.h"
#include "server-diffusion-models.h"
#include "llama-diffusion.h"
#include "llama-taesd.h"
#include "llama-media.h"

#include <string>
#include <memory>
#include <mutex>
#include <atomic>
#include <functional>
#include <vector>
#include <queue>
#include <thread>
#include <condition_variable>
#include <cstdint>

struct common_params;
struct server_db_ctx;
class server_download_manager;

//
// Diffusion server context
//
// Manages loaded diffusion models and handles image generation requests
//

// Thread-safe queue for SSE preview events
struct diffusion_sse_queue {
    std::queue<std::string> events;
    std::mutex              mtx;
    std::condition_variable cv;
    bool                    done = false;

    void push(const std::string & event) {
        std::lock_guard<std::mutex> lock(mtx);
        events.push(event);
        cv.notify_one();
    }

    bool pop(std::string & out, int timeout_ms = 200) {
        std::unique_lock<std::mutex> lock(mtx);
        cv.wait_for(lock, std::chrono::milliseconds(timeout_ms),
            [this]{ return !events.empty() || done; });
        if (!events.empty()) {
            out = events.front();
            events.pop();
            return true;
        }
        return false;
    }

    void finish() {
        std::lock_guard<std::mutex> lock(mtx);
        done = true;
        cv.notify_all();
    }
};

struct server_diffusion_ctx {
    struct llama_diffusion_ctx * ctx = nullptr;
    struct llama_taesd_ctx *  taesd = nullptr;
    std::string model_path;

    // ── The LoRA currently MERGED into `ctx`, if any ────────────────────────
    //
    // Merge-on-load is the only mechanism: the adapter is folded into the
    // weights as they are read, so there is no unmerge and no per-request
    // toggle -- changing the LoRA, the scale, or dropping it means loading the
    // model file again. These two fields plus `model_path` are the identity of
    // what is resident, and the reason a request that names the SAME triple
    // does not pay for a reload.
    //
    // A REQUEST WITH NO LoRA MUST NOT INHERIT ONE. If this is non-empty and the
    // next request names no LoRA, the server swaps back to the clean model:
    // otherwise one styled render would silently style every render after it.
    // ALL THREE ARE GUARDED BY `mtx`, INCLUDING FOR READS. They are std::strings
    // that swap_model() clears and reassigns, so reading one on a request
    // thread while a swap is in flight is a data race, not merely a stale
    // read -- and reading them one getter at a time can report a triple that
    // never existed. Read them together with get_resident(), and decide
    // whether to reload with ensure_model(), which does the compare AND the
    // swap under one lock.
    std::string lora_path;
    float       lora_scale = 1.0f;

    mutable std::mutex mtx; // for thread-safe access
    std::mutex generation_admission_mtx; // serializes generation preparation, including model load

    // Progress tracking
    std::atomic<int>  current_step{0};
    std::atomic<int>  total_steps{0};
    std::atomic<bool> is_generating{false};
    std::atomic<bool> is_preparing_generation{false};
    std::atomic<bool> cancel_requested{false};

    // SSE streaming state (active during streaming generation)
    std::shared_ptr<diffusion_sse_queue> sse_queue;

    // Async model loading state
    std::atomic<bool> is_loading{false};
    std::string       loading_model_id;   // guarded by mtx
    std::string       load_error;         // guarded by mtx
    std::thread       load_thread;

    server_diffusion_ctx() = default;
    ~server_diffusion_ctx();

    // Load a diffusion model from a single GGUF file
    bool load(const std::string & path);

    // Load a diffusion model from a directory with separate GGUF files
    // model_dir: directory containing sd15-vae-f16.gguf, sd15-clip-f16.gguf, sd15-unet-f16.gguf
    // vocab_path: optional path to vocab.json for CLIP tokenization
    // merges_path: optional path to merges.txt for CLIP tokenization
    bool load_from_dir(const std::string & model_dir,
                       const std::string & vocab_path = "",
                       const std::string & merges_path = "");

    // Unload the current model
    void unload();

    // Swap the currently loaded model for a different one (thread-safe)
    // Returns false if a generation is in progress or load fails
    //
    // `lora` empty loads the clean model. A non-empty `lora` merges that
    // adapter GGUF at `scale` while the weights are read; the load FAILS
    // (returns false) rather than falling back to the base model, so a caller
    // can never be handed an unmerged model it will label a LoRA render.
    //
    // A FAILED SWAP DOES NOT COST YOU THE MODEL YOU HAD. If the new load
    // fails, the previous (model, lora, scale) is loaded again before this
    // returns false. It used to free the resident model first and load second,
    // so one refused LoRA left a production server with nothing resident and
    // every later request answering 503 until an operator intervened.
    bool swap_model(const std::string & path,
                    const std::string & lora = std::string(),
                    float lora_scale = 1.0f);

    // What ensure_model() did.
    enum class ensure_result {
        unchanged,   // the requested triple was already resident; no reload
        swapped,     // reloaded, and the requested triple is now resident
        failed,      // the load failed; the PREVIOUS triple was restored
    };

    // Compare-and-swap the resident (model, lora, scale) triple, all under one
    // lock. This is the only correct way to ask for a triple: doing the compare
    // with the getters and then calling swap_model() reads the triple outside
    // the mutex that guards it and races a concurrent swap.
    //
    // Deliberately NOT conditioned on is_ready(): a model that loaded partially
    // (components still downloading) stays as it is and the caller answers "no
    // model loaded" the way it always did, instead of this becoming a reload
    // loop.
    ensure_result ensure_model(const std::string & path,
                               const std::string & lora,
                               float lora_scale_in);

    // The resident triple, read as ONE value under the lock.
    struct resident_state {
        std::string model_path;
        std::string lora_path;
        float       lora_scale = 1.0f;
        int         default_steps = 0;
        float       default_cfg_scale = 0.0f;
        int         default_width = 0;
        int         default_height = 0;
        bool        ready = false;
    };
    resident_state get_resident() const;

    // Get the path of the currently loaded model
    std::string get_model_path() const;

    // The LoRA merged into the resident model ("" when none), and its scale.
    std::string get_lora_path() const;
    float       get_lora_scale() const;

    // Check if a model is loaded and all required components are ready
    bool is_ready() const { return ctx != nullptr && llama_diffusion_is_ready(ctx); }

    // Auto-discover and load a TAESD model for streaming previews
    // Searches the model directory for matching TAESD GGUF files
    void auto_load_taesd(const std::string & model_path);

    // ── MAKING ROOM BEFORE AN IMAGE LOADS ───────────────────────────────────
    //
    // Eviction used to run in one direction only: a video render dropped the
    // image model AND every chat model (see set_llm_model_evictor in
    // server.cpp), while an image render evicted nothing and loaded into
    // whatever was left. On 2026-09-17 that cost a render: the Qwen3-VL-4B text
    // encoder could not get a 2414 MiB context with 90.6 of 97.9 GB held by an
    // IDLE LTX-2.5 and the chat model, and the loader reported it as "the file
    // itself was rejected", which reads as corruption.
    //
    // The evictor is a callback rather than a direct call because this
    // translation unit must not know about the video or model routes. It runs
    // ONLY when a load is about to happen and only for what is idle: a busy
    // model reports zero evicted and the load proceeds as before, so a render
    // in flight is never killed to make room for another.
    struct peer_eviction_result {
        int         evicted = 0;
        std::string reason;
    };
    void set_peer_evictor(std::function<peer_eviction_result()> fn);

    // Free idle peers, if an evictor is installed. Returns a one-line account
    // for the log, empty when nothing was resident or no evictor is set.
    std::string evict_peers_for_device();

    // swap_model()'s body. THE CALLER MUST ALREADY HOLD `mtx` -- it exists so
    // ensure_model() can compare and swap without dropping the lock between
    // the two.
    bool swap_model_locked(const std::string & path,
                           const std::string & lora,
                           float lora_scale_in);

    // Put a (model, lora, scale) back after a swap that did not work out.
    // THE CALLER MUST ALREADY HOLD `mtx`.
    bool restore_locked(const std::string & model,
                        const std::string & lora,
                        float scale);

    std::function<peer_eviction_result()> peer_evictor;
};

//
// Diffusion routes handler
//

struct server_diffusion_routes {
    server_diffusion_routes(const common_params & params,
                            server_download_manager * download_mgr = nullptr);

    // Check if diffusion model is loaded and ready
    bool is_ready() const;

    // Add a model file to the registry (e.g., after a download completes)
    void add_model(const std::string & path);

    // Forget a model file the registry advertises, because it has been deleted
    // (training prunes superseded epoch checkpoints). Returns true if it was
    // registered. The mirror of add_model, and the reason a pruned checkpoint
    // does not linger in GET /v1/diffusion/models.
    bool remove_model(const std::string & path);

    // Borrow the model registry owned by these routes.
    //
    // The registry is populated once (directory scan in the constructor, plus
    // add_model() as downloads complete). Video routes resolve requested models
    // against this same instance rather than maintaining a second registry and
    // repeating the scan, so both modalities agree on which files exist and on
    // the id (installed filename) each one answers to.
    //
    // The returned reference is valid for the lifetime of this object.
    const server_diffusion_model_registry & get_registry() const { return registry; }

    // Called when a download completes — if the model was loaded partially,
    // auto-reload to pick up the newly downloaded component
    void on_component_downloaded(const std::string & path);

    // Borrow the resident diffusion context.
    //
    // Training preprocessing (server-diffusion-train.cpp) VAE-encodes and text-
    // encodes against whatever model is loaded, rather than loading a second
    // copy of a 14 GB checkpoint. The caller must take `mtx` for the duration:
    // a concurrent swap_model() frees the VAE and text encoder it is using.
    server_diffusion_ctx & get_diffusion_ctx() { return diffusion_ctx; }

    // POST /v1/images/generations - OpenAI compatible image generation
    server_http_context::handler_t post_images_generations;

    // POST /v1/images/edits - OpenAI compatible image editing (img2img + inpainting)
    server_http_context::handler_t post_images_edits;

    // GET /v1/images/status - Get current generation status (progress, ETA)
    server_http_context::handler_t get_images_status;

    // POST /v1/images/cancel - Cancel in-progress image generation
    server_http_context::handler_t post_images_cancel;

    // POST /v1/videos/cancel - Cancel in-progress video generation
    server_http_context::handler_t post_videos_cancel;

    // GET /v1/images/history - List past image generations (requires DB)
    server_http_context::handler_t get_images_history;
    server_http_context::handler_t delete_image_generation;
    server_http_context::handler_t delete_images_history;
    server_http_context::handler_t get_image_generation;
    server_http_context::handler_t get_image_artifact;
    server_http_context::handler_t get_image_thumbnail;

    // Set optional database context for persistence
    void set_db(server_db_ctx * db_ctx);

    // Model management endpoints
    server_http_context::handler_t get_diffusion_models;
    server_http_context::handler_t post_diffusion_models_load;
    server_http_context::handler_t post_diffusion_models_unload;
    server_http_context::handler_t get_diffusion_models_status;
    server_http_context::handler_t post_diffusion_models_scan;
    server_http_context::handler_t post_diffusion_lora_load;
    server_http_context::handler_t post_diffusion_lora_unload;
    server_http_context::handler_t post_diffusion_controlnet_load;
    server_http_context::handler_t post_diffusion_controlnet_unload;
    server_http_context::handler_t post_diffusion_ipadapter_load;
    server_http_context::handler_t post_diffusion_ipadapter_unload;

private:
    const common_params & params;
    server_diffusion_ctx  diffusion_ctx;
    server_diffusion_model_registry registry;
    server_download_manager * download_mgr = nullptr;
    server_db_ctx * db = nullptr;
    std::shared_ptr<server_image_artifacts> image_artifacts;

    // Track if the currently loaded model is missing components
    bool model_missing_text_encoder = false;
    bool model_missing_text_encoder_2 = false;

    // Auto-download missing components for the loaded model
    // Returns JSON array of started downloads
    json auto_download_missing_components(const std::string & model_path,
                                          const std::string & architecture);

    // Helper to create error responses
    server_http_res_ptr make_error(const std::string & message, int status);

    // ── Per-request LoRA selection ─────────────────────────────────────────
    //
    // What `lora: {"name": "<registry id>", "scale": 1.0}` on an image request
    // resolved to. `present` false means the request named none, which is a
    // real instruction ("run the clean model") and not "leave whatever is
    // resident alone" -- see server_diffusion_ctx::lora_path.
    struct lora_selection {
        bool        present = false;
        std::string id;     // as the caller wrote it
        std::string path;   // resolved GGUF path, empty when !present
        float       scale = 1.0f;

        // The registry row's `lora.in_context` (Task 21's converter writes it
        // with --in-context). An in-context adapter is what gives Krea-2 its
        // reference-image path, so /v1/images/edits reads this BEFORE merging:
        // an ordinary style LoRA would merge happily and still have nowhere for
        // the reference tokens to go.
        bool        in_context = false;
    };

    // Parse and resolve `lora` / `loras` off an image request body.
    //
    // `target` is the registry row for the model the request will run on, or
    // nullptr when the server has no model to name -- shape and registry
    // errors are still refused in that case, but the architecture and
    // merge-support checks are skipped so "no model loaded" keeps answering
    // 503 rather than being reported as a LoRA problem.
    //
    // Returns nullptr on success (with `out` filled), or the refusal to send.
    server_http_res_ptr resolve_lora_selection(const nlohmann::ordered_json & body,
                                               const diffusion_model_info * target,
                                               lora_selection & out);

    // Make the resident model match (model, lora, scale), reloading only when
    // that triple changed. `model_path` empty means "keep whatever is resident".
    // Returns nullptr on success, or the refusal to send.
    server_http_res_ptr apply_model_selection(const std::string & model_path,
                                              const std::string & model_label,
                                              const lora_selection & lora,
                                              bool * reloaded = nullptr);

    // Helper to encode image to PNG in memory
    static std::vector<uint8_t> encode_png(const struct llama_image * image);

    // Helper to encode image to base64 PNG
    static std::string encode_base64(const std::vector<uint8_t> & data);

    // Parse size string "WxH" into width and height
    static bool parse_size(const std::string & size_str, int & width, int & height);

    // Progress callback for diffusion generation
    static bool progress_callback(int step, int total_steps, void * user_data);

    // Preview callback for SSE streaming (called during denoising with TAESD preview)
    static void preview_callback(int step, int total_steps,
                                 const struct llama_image * preview, void * user_data);
};
