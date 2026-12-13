#pragma once

#include "server-http.h"
#include <atomic>
#include <filesystem>
#include <mutex>
#include <thread>
#include <nlohmann/json.hpp>

struct server_diffusion_ctx;

// Dedicated upstream LTX jobs; never dispatches to the image trainer.
struct server_ltx2_training_routes {
    server_ltx2_training_routes(const std::string & models_dir, server_diffusion_ctx & diffusion);
    ~server_ltx2_training_routes();

    server_http_context::handler_t capabilities, post_jobs, get_jobs, get_job, cancel_job, checkpoints, events;

private:
    std::filesystem::path models_dir_, root_, profile_path_;
    std::string python_, service_script_, configuration_error_;
    server_diffusion_ctx & diffusion_;
    std::mutex mutex_;
    std::thread worker_;
    std::atomic<bool> cancel_{false};
    std::string active_;
    int controller_lock_ = -1;

    nlohmann::json read_job(const std::string & id) const;
    void run(const std::string & id) noexcept;
};
