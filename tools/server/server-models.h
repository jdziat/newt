#pragma once

#include "common.h"
#include "preset.h"
#include "server-common.h"
#include "server-http.h"

#include <atomic>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <memory>
#include <set>

/**
 * state diagram:
 *
 * UNLOADED ──► LOADING ──► LOADED
 *  ▲            │            │
 *  └───failed───┘            │
 *  ▲                         │
 *  └────────unloaded─────────┘
 *  ▲                         │
 *  └──── CRASHED ◄───────────┘
 *           │
 *           └──► LOADING (auto-restart)
 */
enum server_model_status {
    // TODO: also add downloading state when the logic is added
    SERVER_MODEL_STATUS_UNLOADED,
    SERVER_MODEL_STATUS_LOADING,
    SERVER_MODEL_STATUS_LOADED,
    SERVER_MODEL_STATUS_CRASHED,  // child process died unexpectedly
};

static server_model_status server_model_status_from_string(const std::string & status_str) {
    if (status_str == "unloaded") {
        return SERVER_MODEL_STATUS_UNLOADED;
    }
    if (status_str == "loading") {
        return SERVER_MODEL_STATUS_LOADING;
    }
    if (status_str == "loaded") {
        return SERVER_MODEL_STATUS_LOADED;
    }
    if (status_str == "crashed") {
        return SERVER_MODEL_STATUS_CRASHED;
    }
    throw std::runtime_error("invalid server model status");
}

static std::string server_model_status_to_string(server_model_status status) {
    switch (status) {
        case SERVER_MODEL_STATUS_UNLOADED: return "unloaded";
        case SERVER_MODEL_STATUS_LOADING:  return "loading";
        case SERVER_MODEL_STATUS_LOADED:   return "loaded";
        case SERVER_MODEL_STATUS_CRASHED:  return "crashed";
        default:                           return "unknown";
    }
}

struct server_model_meta {
    common_preset preset;
    std::string name;
    int port = 0;
    server_model_status status = SERVER_MODEL_STATUS_UNLOADED;
    int64_t last_used = 0; // for LRU unloading
    std::vector<std::string> args; // args passed to the model instance, will be populated by render_args()
    int exit_code = 0; // exit code of the model instance process (only valid if status == FAILED)
    int stop_timeout = 0; // seconds to wait before force-killing the model instance during shutdown

    // crash recovery
    int crash_count = 0;           // consecutive crash counter (resets on successful load)
    int64_t last_crash_time = 0;   // timestamp of last crash (ms)
    bool auto_restart = false;     // whether to auto-restart on crash
    int max_restarts = 3;          // max consecutive restarts before giving up

    bool is_active() const {
        return status == SERVER_MODEL_STATUS_LOADED || status == SERVER_MODEL_STATUS_LOADING;
    }

    bool is_failed() const {
        return (status == SERVER_MODEL_STATUS_UNLOADED || status == SERVER_MODEL_STATUS_CRASHED)
               && exit_code != 0;
    }

    void update_args(common_preset_context & ctx_presets, std::string bin_path);
};

struct subprocess_s;

struct server_models {
private:
    struct instance_t {
        std::shared_ptr<subprocess_s> subproc; // shared between main thread and monitoring thread
        std::thread th;
        server_model_meta meta;
        FILE * stdin_file = nullptr;

        // cheap liveness check (waitpid WNOHANG on Unix, zero-wait on Windows)
        bool is_process_alive() const;
    };

    std::mutex mutex;
    std::condition_variable cv;
    std::map<std::string, instance_t> mapping;

    // for stopping models
    std::condition_variable cv_stop;
    std::set<std::string> stopping_models;

    // reaper thread for detecting dead child processes
    std::thread reaper_thread;
    std::atomic<bool> reaper_running{false};
    void reaper_loop();

    common_preset_context ctx_preset;

    common_params base_params;
    std::string bin_path;
    std::vector<std::string> base_env;
    common_preset base_preset; // base preset from llama-server CLI args
    std::string presets_ini_path; // path to the models.ini file (may be empty)
    // THE DEFAULT MODEL: what a request that names none gets. Editable from the
    // web UI (POST /v1/settings), persisted in `settings_path` (a JSON file in
    // the models dir, host-local: hosts hold different models), seeded from
    // LLAMA_DEFAULT_MODEL when the file has no value.
    std::string default_model_name;
    // THE IMAGE TOOL'S MODEL: the diffusion model (and optional adapter) the
    // chat tool renders with, so "draw me a cat" in chat has somewhere to go.
    // Same file, same route, same reasons as `default_model_name` -- one
    // settings mechanism, not two. Seeded from LLAMA_IMAGE_MODEL /
    // LLAMA_IMAGE_LORA / LLAMA_IMAGE_LORA_SCALE.
    std::string image_model_name;
    std::string image_lora_name;
    float       image_lora_scale = 1.0f;
    // THE VIDEO TOOL'S MODEL: what the chat's generate_video tool renders
    // with. SEPARATE from the image one on purpose -- a host can hold a
    // diffusion checkpoint and no LTX bundle, and the chat model must be told
    // about exactly the tools this host can run, not a superset of them.
    // Seeded from LLAMA_VIDEO_MODEL.
    std::string video_model_name;
    std::string settings_path;
    void load_settings();
    void load_image_settings(const json & from_file);
    // Read-modify-write `settings_path` with `patch` merged in. Every setter
    // goes through this so one key's write never drops another key's value.
    bool persist_settings(const json & patch, std::string & err);

    void update_meta(const std::string & name, const server_model_meta & meta);

    // unload least recently used models if the limit is reached
    void unload_lru();

    // not thread-safe, caller must hold mutex
    void add_model(server_model_meta && meta);

public:
    server_models(const common_params & params, int argc, char ** argv);

    void load_models();

    // The default model's name, or "" when none is set (or the set one is gone).
    std::string default_model();
    // Set (and persist) the default; `err` names the reason on failure. An
    // empty name clears it.
    bool set_default_model(const std::string & name, std::string & err);
    // `name` when non-empty, else the default model (which may also be empty).
    std::string resolve_model_name(const std::string & name);

    // The chat image tool's target. `model` empty means no image model is
    // configured and the tool must not be offered to the chat model at all.
    struct image_settings_t {
        std::string model;
        std::string lora;
        float       scale = 1.0f;
    };
    image_settings_t image_settings();
    // Set (and persist) the image tool's target. An empty `model` clears it.
    bool set_image_settings(const image_settings_t & s, std::string & err);

    // The chat video tool's target, or "" when this host has no video model
    // configured and the tool must not be offered.
    std::string video_model();
    // Set (and persist) it. An empty name clears it.
    bool set_video_model(const std::string & name, std::string & err);

    // check if a model instance exists (thread-safe)
    bool has_model(const std::string & name);

    // return a copy of model metadata (thread-safe)
    std::optional<server_model_meta> get_meta(const std::string & name);

    // return a copy of all model metadata (thread-safe)
    std::vector<server_model_meta> get_all_meta();

    // load and unload model instances
    // these functions are thread-safe
    void load(const std::string & name);
    void unload(const std::string & name);
    void unload_all();

    // unload all active models and wait until they are fully stopped (thread-safe)
    // returns the list of model names that were unloaded (for later restore)
    std::vector<std::string> unload_all_and_wait();

    // update the status of a model instance (thread-safe)
    void update_status(const std::string & name, server_model_status status, int exit_code);

    // wait until the model instance is fully loaded (thread-safe)
    // return when the model is loaded or failed to load
    void wait_until_loaded(const std::string & name);

    // load the model if not loaded, otherwise do nothing (thread-safe)
    // return false if model is already loaded; return true otherwise (meta may need to be refreshed)
    bool ensure_model_loaded(const std::string & name);

    // proxy an HTTP request to the model instance
    server_http_res_ptr proxy_request(const server_http_req & req, const std::string & method, const std::string & name, bool update_last_used);

    // Add or update a model preset at runtime (thread-safe)
    // The model starts in UNLOADED state. Use load() to start it.
    void add_or_update_preset(const std::string & name, const common_preset & preset);

    // Remove a model preset (unloads it first if active) (thread-safe)
    bool remove_preset(const std::string & name);

    // Write all presets to an INI file (thread-safe)
    void write_presets_ini(const std::string & path);

    // Get the presets INI path (empty if no INI was configured)
    const std::string & get_presets_ini_path() const { return presets_ini_path; }

    // start/stop the background reaper thread for detecting dead child processes
    void start_reaper();
    void stop_reaper();

    // notify the router server that a model instance is ready
    // return the monitoring thread (to be joined by the caller)
    static std::thread setup_child_server(const std::function<void(int)> & shutdown_handler);
};

struct server_models_routes {
    common_params params;
    json webui_settings = json::object();
    server_models models;
    server_models_routes(const common_params & params, int argc, char ** argv)
            : params(params), models(params, argc, argv) {
        if (!this->params.webui_config_json.empty()) {
            try {
                webui_settings = json::parse(this->params.webui_config_json);
            } catch (const std::exception & e) {
                LOG_ERR("%s: failed to parse webui config: %s\n", __func__, e.what());
                throw;
            }
        }
        init_routes();
    }

    void init_routes();
    // handlers using lambda function, so that they can capture `this` without `std::bind`
    server_http_context::handler_t get_router_props;
    server_http_context::handler_t proxy_get;
    server_http_context::handler_t proxy_post;
    server_http_context::handler_t get_router_models;
    server_http_context::handler_t get_settings;
    server_http_context::handler_t post_settings;
    server_http_context::handler_t post_router_models_load;
    server_http_context::handler_t post_router_models_unload;
    // Preset management
    server_http_context::handler_t get_presets;
    server_http_context::handler_t put_preset;
    server_http_context::handler_t delete_preset;
    // VRAM management (unload all for training, restore after)
    server_http_context::handler_t post_router_models_free_vram;
    server_http_context::handler_t post_router_models_restore_vram;
    // Training proxy handlers
    server_http_context::handler_t proxy_training_post;          // POST, model from body (create job)
    server_http_context::handler_t proxy_training_get;           // GET,  model from query (list/get/events)
    server_http_context::handler_t proxy_training_post_by_query; // POST, model from query (cancel/save)
};

/**
 * A simple HTTP proxy that forwards requests to another server
 * and relays the responses back.
 */
struct server_http_proxy : server_http_res {
    std::function<void()> cleanup = nullptr;
public:
    server_http_proxy(const std::string & method,
                      const std::string & host,
                      int port,
                      const std::string & path,
                      const std::map<std::string, std::string> & headers,
                      const std::string & body,
                      const std::function<bool()> should_stop,
                      int32_t timeout_read,
                      int32_t timeout_write
                      );
    ~server_http_proxy() {
        if (cleanup) {
            cleanup();
        }
    }
private:
    std::thread thread;
    struct msg_t {
        std::map<std::string, std::string> headers;
        int status = 0;
        std::string data;
        std::string content_type;
    };
};
