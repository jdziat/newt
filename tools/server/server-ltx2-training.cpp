#include "server-ltx2-training.h"
#include "server-diffusion.h"
#include "server-diffusion-train.h"
#include "server-video.h"
#include "log.h"

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <random>
#include <regex>
#include <set>
#include <stdexcept>
#ifndef _WIN32
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <sys/file.h>
#include <unistd.h>
extern char ** environ;
#endif

namespace {
using job_json = nlohmann::json;
namespace fs = std::filesystem;

bool safe_id(const std::string & id) {
    return std::regex_match(id, std::regex("[A-Za-z0-9_-]{1,128}"));
}

bool terminal(const std::string & status) {
    return status == "complete" || status == "failed" || status == "cancelled";
}

job_json read_json(const fs::path & path) {
    if (fs::is_symlink(path)) { throw std::runtime_error("symlinked job record"); }
    std::ifstream stream(path);
    if (!stream) { throw std::runtime_error("job record unavailable"); }
    return job_json::parse(stream);
}

void write_json(const fs::path & path, const job_json & value) {
    const auto tmp = path.string() + ".tmp";
    std::ofstream stream;
    stream.exceptions(std::ios::badbit | std::ios::failbit);
    stream.open(tmp, std::ios::binary);
    stream << value.dump(2) << '\n';
    stream.close();
    fs::rename(tmp, path);
}

server_http_res_ptr response(int status, const job_json & body) {
    auto result = std::make_unique<server_http_res>();
    result->status = status;
    result->data = body.dump();
    return result;
}

server_http_res_ptr error(int status, const std::string & message) {
    return response(status, {{"error", {{"message", message}, {"type", "ltx2_training_error"}}}});
}
}

server_ltx2_training_routes::server_ltx2_training_routes(const std::string & models_dir,
                                                       server_diffusion_ctx & diffusion)
    : diffusion_(diffusion) {
    // NO MODELS DIRECTORY IS A DISABLED FEATURE, NOT A CRASH. fs::absolute("")
    // throws filesystem_error, and this constructor runs in main() before the
    // listener is up, where an uncaught exception is std::terminate for the
    // whole process. Every text-only deployment and every unit test that does
    // not pass --models-dir died at startup with rc -6 for that. There is
    // nowhere to keep jobs without a models directory, so the routes report
    // not_configured (the same state as a missing profile) and touch no path.
    //
    // NOT an early return: the route handlers are assigned further down this
    // constructor, and a std::function left empty is a crash on first request.
    if (models_dir.empty()) {
        configuration_error_ = "LTX training needs --models-dir, and this server was started without one";
    } else {
        models_dir_ = fs::absolute(models_dir);
        root_       = models_dir_ / "training/ltx2/jobs";
        fs::create_directories(root_);
    }
    if (!configuration_error_.empty()) {
        // fall through: no profile lookup, no lock, no recovery scan
    } else if (const char * path = std::getenv("LLAMA_LTX2_TRAINING_PROFILE")) {
        try {
            profile_path_ = fs::absolute(path);
            const auto profile = read_json(profile_path_);
            python_ = profile.at("python").get<std::string>();
            service_script_ = profile.at("service_script").get<std::string>();
            if (!fs::path(python_).is_absolute() || !fs::is_regular_file(python_) ||
                !fs::path(service_script_).is_absolute() || !fs::is_regular_file(service_script_)) {
                throw std::runtime_error("configured Python or service script unavailable");
            }
        } catch (const std::exception & ex) { configuration_error_ = ex.what(); }
    } else {
        configuration_error_ = "Set an administrator-owned LLAMA_LTX2_TRAINING_PROFILE to enable jobs";
    }
#ifdef _WIN32
    configuration_error_ = "External LTX training currently requires a POSIX server";
#else
    if (configuration_error_.empty()) {
        controller_lock_ = open((root_ / ".controller.lock").c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
        if (controller_lock_ < 0 || flock(controller_lock_, LOCK_EX | LOCK_NB) != 0) {
            if (controller_lock_ >= 0) { close(controller_lock_); controller_lock_ = -1; }
            configuration_error_ = "another server owns LTX job management for this models directory";
        }
    }
#endif
    // Never re-launch an interrupted execution. Its child notices parent death;
    // the cross-process flock prevents a replacement LTX job racing its cleanup.
    // Gated on root_ rather than on configuration_error_ alone: the iterator
    // throws on an empty path before the loop body's break could run.
    for (const auto & entry : root_.empty() ? fs::directory_iterator() : fs::directory_iterator(root_)) {
        if (!configuration_error_.empty()) { break; }
        if (!entry.is_directory() || entry.is_symlink() || !safe_id(entry.path().filename().string())) { continue; }
        try {
            auto control = read_json(entry.path() / "control.json");
            if (!terminal(control.value("status", ""))) {
                control["status"] = "failed";
                control["reason"] = "server restarted before job completion was recorded";
                write_json(entry.path() / "control.json", control);
            }
        } catch (const std::exception & ex) {
            LOG_WRN("LTX job recovery: %s\n", ex.what());
        }
    }
    capabilities = [this](const server_http_req &) {
        return response(200, {{"model_family", "ltx-2.5"}, {"training_enabled", configuration_error_.empty()},
            {"status", configuration_error_.empty() ? "appearance_training_available" : "not_configured"},
            {"training_modes", {"still_image_appearance"}}, {"reference_images", false},
            {"timestamped_keyframes", false}, {"runtime_lora_loading", false},
            {"reason", configuration_error_}});
    };
    get_jobs = [this](const server_http_req &) {
        std::lock_guard<std::mutex> guard(mutex_);
        auto data = job_json::array();
        // Disabled (no models directory): nothing was ever written, so nothing
        // is listed. directory_iterator("") would throw instead.
        if (root_.empty()) { return response(200, {{"data", data}}); }
        for (const auto & entry : fs::directory_iterator(root_)) {
            if (entry.is_symlink() || !entry.is_directory()) { continue; }
            try { data.push_back(read_job(entry.path().filename().string())); } catch (...) { }
        }
        return response(200, {{"data", data}});
    };
    get_job = [this](const server_http_req & req) {
        std::lock_guard<std::mutex> guard(mutex_);
        try { return response(200, read_job(req.get_param("id"))); }
        catch (const std::exception &) { return error(404, "job not found or unreadable"); }
    };
    cancel_job = [this](const server_http_req & req) {
        std::lock_guard<std::mutex> guard(mutex_);
        const auto id = req.get_param("id");
        try {
            auto job = read_job(id);
            if (id == active_) {
                cancel_.store(true);
                return response(202, {{"id", id}, {"status", "cancelling"}});
            }
            if (!terminal(job.value("status", ""))) { return error(409, "job is owned by another server"); }
            return response(200, job);
        } catch (const std::exception &) { return error(404, "job not found"); }
    };
    events = [this](const server_http_req & req) -> server_http_res_ptr {
        const auto id = req.get_param("id");
        {
            std::lock_guard<std::mutex> guard(mutex_);
            try { (void) read_job(id); }
            catch (const std::exception &) { return error(404, "job not found"); }
        }
        auto res = std::make_unique<server_http_res>();
        res->content_type = "text/event-stream";
        res->headers["Cache-Control"] = "no-cache";
        res->next = [this, id, stop = req.should_stop, previous = std::string()](std::string & output) mutable {
            if (stop()) { return false; }
            job_json state;
            {
                std::lock_guard<std::mutex> guard(mutex_);
                state = read_job(id);
            }
            const auto snapshot = state.dump();
            if (snapshot != previous) {
                output = "data: " + snapshot + "\n\n";
                previous = snapshot;
            } else {
                output = ": heartbeat\n\n";
                std::this_thread::sleep_for(std::chrono::milliseconds(500));
            }
            if (terminal(state.value("status", ""))) {
                output += "data: [DONE]\n\n";
                return false;
            }
            return true;
        };
        return res;
    };
    checkpoints = [this](const server_http_req & req) {
        std::lock_guard<std::mutex> guard(mutex_);
        try {
            const auto id = req.get_param("id");
            const auto job = read_job(id);
            auto data = job_json::array();
            const auto directory = root_ / id / "run/checkpoints";
            if (!fs::is_symlink(directory) && fs::is_directory(directory)) {
                for (const auto & entry : fs::directory_iterator(directory)) {
                    const auto name = entry.path().filename().string();
                    if (entry.is_symlink() || !entry.is_regular_file() ||
                        !std::regex_match(name, std::regex("lora_weights_step_[0-9]+\\.safetensors"))) { continue; }
                    job_json item = {{"filename", name}, {"bytes", entry.file_size()}, {"verified", false}};
                    if (job.contains("artifact") && job["artifact"].value("path", "") == entry.path().string()) {
                        item["verified"] = job.value("status", "") == "complete";
                        item["sha256"] = job["artifact"].value("sha256", "");
                    }
                    data.push_back(item);
                }
            }
            return response(200, {{"id", id}, {"data", data}});
        } catch (const std::exception &) { return error(404, "job not found or unreadable"); }
    };
    post_jobs = [this](const server_http_req & req) {
        if (!configuration_error_.empty()) { return error(501, configuration_error_); }
        auto request = job_json::parse(req.body, nullptr, false);
        if (!request.is_object()) { return error(400, "job request must be a JSON object"); }
        static const std::set<std::string> fields = {"dataset_id", "steps", "rank", "learning_rate", "seed",
            "width", "height", "checkpoint_interval", "idempotency_key"};
        for (const auto & item : request.items()) {
            if (!fields.count(item.key())) { return error(400, "unknown job field: " + item.key()); }
        }
        if (!request.contains("dataset_id") || !request["dataset_id"].is_string() ||
            !safe_id(request["dataset_id"].get<std::string>())) { return error(400, "invalid dataset_id"); }
        std::string key;
        if (request.contains("idempotency_key")) {
            if (!request["idempotency_key"].is_string()) { return error(400, "idempotency_key must be a string"); }
            key = request["idempotency_key"].get<std::string>();
            if (!safe_id(key)) { return error(400, "invalid idempotency_key"); }
            request.erase("idempotency_key");
        }
        std::lock_guard<std::mutex> guard(mutex_);
        if (!key.empty()) {
            for (const auto & entry : fs::directory_iterator(root_)) {
                if (entry.is_symlink() || !entry.is_directory()) { continue; }
                try {
                    const auto control = read_json(entry.path() / "control.json");
                    if (control.value("idempotency_key", "") != key) { continue; }
                    if (read_json(entry.path() / "request.json") != request) {
                        return error(409, "idempotency_key was already used for a different request");
                    }
                    return response(200, read_job(entry.path().filename().string()));
                } catch (const std::exception &) { return error(409, "cannot verify existing job idempotency"); }
            }
        }
        if (!active_.empty()) { return error(409, "LTX training job already active: " + active_); }
        std::unique_lock<std::mutex> image_admission(diffusion_.generation_admission_mtx, std::try_to_lock);
        std::unique_lock<std::mutex> image_context(diffusion_.mtx, std::try_to_lock);
        if (!image_admission || !image_context || diffusion_.is_generating || diffusion_.is_loading ||
            diffusion_.is_preparing_generation) { return error(409, "image pipeline is busy"); }
        std::random_device random;
        const auto id = "ltx_" + std::to_string(std::chrono::system_clock::now().time_since_epoch().count()) +
                        "_" + std::to_string(random());
        const auto holder = diffusion_train_try_claim_job(id);
        if (!holder.empty()) { return error(409, "training job already holds the GPU: " + holder); }
        std::string video_activity;
        if (video_generation_active(video_activity)) {
            diffusion_train_release_job(id);
            return error(409, "video pipeline is busy: " + video_activity);
        }
        try {
            if (worker_.joinable()) { worker_.join(); }
            const auto directory = root_ / id;
            if (!fs::create_directory(directory)) { throw std::runtime_error("cannot reserve job ID"); }
            write_json(directory / "request.json", request);
            write_json(directory / "control.json", {{"id", id}, {"dataset_id", request["dataset_id"]},
                {"status", "pending"}, {"idempotency_key", key}});
            active_ = id;
            cancel_.store(false);
            worker_ = std::thread(&server_ltx2_training_routes::run, this, id);
            return response(202, {{"id", id}, {"status", "pending"}});
        } catch (const std::exception & ex) {
            active_.clear();
            diffusion_train_release_job(id);
            return error(500, ex.what());
        }
    };
}

nlohmann::json server_ltx2_training_routes::read_job(const std::string & id) const {
    if (!safe_id(id) || fs::is_symlink(root_ / id)) { throw std::runtime_error("invalid job ID"); }
    auto control = read_json(root_ / id / "control.json");
    if (!terminal(control.value("status", ""))) {
        const auto state_path = root_ / id / "run/state.json";
        if (!fs::is_symlink(root_ / id / "run") && fs::is_regular_file(state_path)) {
            const auto state = read_json(state_path);
            for (const auto & item : state.items()) { control[item.key()] = item.value(); }
        }
    }
    control["id"] = id;
    return control;
}

server_ltx2_training_routes::~server_ltx2_training_routes() {
    cancel_.store(true);
    if (worker_.joinable()) { worker_.join(); }
#ifndef _WIN32
    if (controller_lock_ >= 0) { close(controller_lock_); }
#endif
}

void server_ltx2_training_routes::run(const std::string & id) noexcept {
    const auto directory = root_ / id;
    job_json result;
    try {
#ifndef _WIN32
        std::vector<std::string> args = {python_, service_script_, "--models-dir", models_dir_.string(),
            "--job-root", (directory / "run").string(), "--profile", profile_path_.string(),
            "--request", (directory / "request.json").string(), "--parent-pid", std::to_string(getpid())};
        std::vector<char *> argv;
        for (auto & arg : args) { argv.push_back(arg.data()); }
        argv.push_back(nullptr);
        posix_spawn_file_actions_t actions;
        posix_spawn_file_actions_init(&actions);
        posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, (directory / "service.log").c_str(),
                                         O_CREAT | O_WRONLY | O_TRUNC, 0600);
        posix_spawn_file_actions_adddup2(&actions, STDOUT_FILENO, STDERR_FILENO);
        pid_t pid;
        const int spawned = posix_spawn(&pid, python_.c_str(), &actions, nullptr, argv.data(), environ);
        posix_spawn_file_actions_destroy(&actions);
        if (spawned != 0) { throw std::runtime_error("cannot spawn LTX supervisor: " + std::to_string(spawned)); }
        int status = 0;
        bool signalled = false;
        for (;;) {
            const auto waited = waitpid(pid, &status, WNOHANG);
            if (waited == pid) { break; }
            if (waited < 0 && errno != EINTR) { throw std::runtime_error("cannot wait for LTX supervisor"); }
            if (cancel_.load() && !signalled) { kill(pid, SIGTERM); signalled = true; }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        std::lock_guard<std::mutex> guard(mutex_);
        result = read_job(id);
        const bool succeeded = WIFEXITED(status) && WEXITSTATUS(status) == 0;
        if (!succeeded || result.value("status", "") != "complete") {
            result["status"] = cancel_.load() ? "cancelled" : "failed";
            if (!result.contains("reason")) { result["reason"] = "supervisor did not complete; inspect service.log"; }
        }
#else
        throw std::runtime_error("POSIX required");
#endif
    } catch (const std::exception & ex) {
        result = {{"id", id}, {"status", "failed"}, {"reason", ex.what()}};
    }
    try { write_json(directory / "control.json", result); }
    catch (const std::exception & ex) { LOG_ERR("LTX terminal state persistence failed: %s\n", ex.what()); }
    diffusion_train_release_job(id);
    std::lock_guard<std::mutex> guard(mutex_);
    active_.clear();
}
