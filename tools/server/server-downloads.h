#pragma once

#include "download.h"
#include "common.h"

#include <atomic>
#include <chrono>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>

#define JSON_ASSERT GGML_ASSERT
#include <nlohmann/json.hpp>

using json = nlohmann::ordered_json;

enum class download_status {
    DOWNLOADING,
    COMPLETED,
    FAILED,
    CANCELLED,
};

struct download_state {
    std::string id;
    std::string repo;
    std::string file;
    std::string local_path;
    std::string error;

    download_status status = download_status::DOWNLOADING;

    std::atomic<int64_t> bytes_downloaded{0};
    std::atomic<int64_t> bytes_total{0};

    std::atomic<bool> cancel_requested{false};

    std::chrono::steady_clock::time_point started_at;
    std::chrono::steady_clock::time_point completed_at;

    json to_json() const {
        double progress = 0.0;
        int64_t total = bytes_total.load();
        int64_t downloaded = bytes_downloaded.load();
        if (total > 0) {
            progress = static_cast<double>(downloaded) / static_cast<double>(total);
        }

        const char * status_str = "downloading";
        switch (status) {
            case download_status::DOWNLOADING: status_str = "downloading"; break;
            case download_status::COMPLETED:   status_str = "completed";   break;
            case download_status::FAILED:      status_str = "failed";      break;
            case download_status::CANCELLED:   status_str = "cancelled";   break;
        }

        json j = {
            {"id",               id},
            {"repo",             repo},
            {"file",             file},
            {"status",           status_str},
            {"progress",         progress},
            {"bytes_downloaded", downloaded},
            {"bytes_total",      total},
        };

        if (!local_path.empty()) {
            j["local_path"] = local_path;
        }
        if (!error.empty()) {
            j["error"] = error;
        }

        return j;
    }
};

class server_download_manager {
    std::mutex mutex;
    std::map<std::string, std::shared_ptr<download_state>> downloads;
    std::function<void(const std::string &)> on_complete_cb;

    static std::string generate_id() {
        static std::atomic<int> counter{0};
        auto now = std::chrono::steady_clock::now().time_since_epoch();
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
        return "dl-" + std::to_string(ms) + "-" + std::to_string(counter.fetch_add(1));
    }

public:
    // Set callback for when a GGUF download completes (called with local file path)
    void set_on_complete(std::function<void(const std::string &)> cb) {
        on_complete_cb = std::move(cb);
    }
    // Start a download in a background thread, returns download_id
    std::string start_download(
        const std::string & repo,
        const std::string & file,
        const std::string & hf_token
    ) {
        auto state = std::make_shared<download_state>();
        state->id = generate_id();
        state->repo = repo;
        state->file = file;
        state->started_at = std::chrono::steady_clock::now();

        {
            std::lock_guard<std::mutex> lock(mutex);
            downloads[state->id] = state;
        }

        auto cb = on_complete_cb; // copy for thread safety
        std::thread([state, hf_token, cb]() {
            try {
                common_params_model pm;
                pm.hf_repo = state->repo;
                pm.hf_file = state->file;

                std::string model_endpoint = "https://huggingface.co/";
                const char * env = std::getenv("LLAMA_HF_ENDPOINT");
                if (env && *env) {
                    model_endpoint = env;
                    if (model_endpoint.back() != '/') {
                        model_endpoint += '/';
                    }
                }
                pm.url = model_endpoint + pm.hf_repo + "/resolve/main/" + pm.hf_file;

                // Build local cache path
                std::string filename = pm.hf_repo + "_" + pm.hf_file;
                for (auto & c : filename) {
                    if (c == '/' || c == '\\' || c == ':' || c == '*' || c == '?' ||
                        c == '"' || c == '<'  || c == '>' || c == '|') {
                        c = '_';
                    }
                }
                pm.path = fs_get_cache_file(filename);
                state->local_path = pm.path;

                // Try to get file size via HEAD request before downloading
                // (common_download_model will handle the actual download with retries)

                bool ok = common_download_model(pm, hf_token, false);

                if (state->cancel_requested.load()) {
                    state->status = download_status::CANCELLED;
                } else if (ok) {
                    state->status = download_status::COMPLETED;
                    // Set progress to 100% on completion
                    if (state->bytes_total.load() > 0) {
                        state->bytes_downloaded.store(state->bytes_total.load());
                    } else {
                        // If we never got total, try to read file size
                        try {
                            auto fsize = std::filesystem::file_size(pm.path);
                            state->bytes_total.store(static_cast<int64_t>(fsize));
                            state->bytes_downloaded.store(static_cast<int64_t>(fsize));
                        } catch (...) {
                            state->bytes_downloaded.store(1);
                            state->bytes_total.store(1);
                        }
                    }
                    // Notify completion (e.g., to trigger diffusion model registry rescan)
                    if (cb && pm.path.find(".gguf") != std::string::npos) {
                        try { cb(pm.path); } catch (...) {}
                    }
                } else {
                    state->status = download_status::FAILED;
                    state->error = "Download failed";
                }
            } catch (const std::exception & e) {
                state->status = download_status::FAILED;
                state->error = e.what();
            }
            state->completed_at = std::chrono::steady_clock::now();
        }).detach();

        return state->id;
    }

    // Get all downloads as JSON
    json get_all_downloads() {
        json arr = json::array();
        std::lock_guard<std::mutex> lock(mutex);
        for (const auto & [id, state] : downloads) {
            arr.push_back(state->to_json());
        }
        return arr;
    }

    // Cancel a download
    bool cancel_download(const std::string & id) {
        std::lock_guard<std::mutex> lock(mutex);
        auto it = downloads.find(id);
        if (it == downloads.end()) {
            return false;
        }
        it->second->cancel_requested.store(true);
        return true;
    }

    // Clean up completed/failed downloads older than max_age
    void cleanup(std::chrono::seconds max_age = std::chrono::seconds(3600)) {
        auto now = std::chrono::steady_clock::now();
        std::lock_guard<std::mutex> lock(mutex);
        for (auto it = downloads.begin(); it != downloads.end(); ) {
            auto & s = it->second;
            if (s->status != download_status::DOWNLOADING &&
                (now - s->completed_at) > max_age) {
                it = downloads.erase(it);
            } else {
                ++it;
            }
        }
    }
};
