#include "server-common.h"
#include "server-models.h"

#include "preset.h"
#include "server-model-kind.h"
#include "server-video.h"
#include "download.h"

#include <cpp-httplib/httplib.h> // TODO: remove this once we use HTTP client from download.h
#include <sheredom/subprocess.h>

#include <cmath>
#include <functional>
#include <algorithm>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <cstring>
#include <atomic>
#include <chrono>
#include <queue>
#include <set>
#include <filesystem>
#include <fstream>
#include <cstring>

#ifdef _WIN32
#include <winsock2.h>
#include <windows.h>
#else
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
extern char **environ;
#endif

#if defined(__APPLE__) && defined(__MACH__)
// macOS: use _NSGetExecutablePath to get the executable path
#include <mach-o/dyld.h>
#include <limits.h>
#endif

#define DEFAULT_STOP_TIMEOUT 10 // seconds

#define CMD_ROUTER_TO_CHILD_EXIT  "cmd_router_to_child:exit"
#define CMD_CHILD_TO_ROUTER_READY "cmd_child_to_router:ready"

// address for child process, this is needed because router may run on 0.0.0.0
// ref: https://github.com/ggml-org/llama.cpp/issues/17862
#define CHILD_ADDR "127.0.0.1"

static std::filesystem::path get_server_exec_path() {
#if defined(_WIN32)
    wchar_t buf[32768] = { 0 };  // Large buffer to handle long paths
    DWORD len = GetModuleFileNameW(nullptr, buf, _countof(buf));
    if (len == 0 || len >= _countof(buf)) {
        throw std::runtime_error("GetModuleFileNameW failed or path too long");
    }
    return std::filesystem::path(buf);
#elif defined(__APPLE__) && defined(__MACH__)
    char small_path[PATH_MAX];
    uint32_t size = sizeof(small_path);

    if (_NSGetExecutablePath(small_path, &size) == 0) {
        // resolve any symlinks to get absolute path
        try {
            return std::filesystem::canonical(std::filesystem::path(small_path));
        } catch (...) {
            return std::filesystem::path(small_path);
        }
    } else {
        // buffer was too small, allocate required size and call again
        std::vector<char> buf(size);
        if (_NSGetExecutablePath(buf.data(), &size) == 0) {
            try {
                return std::filesystem::canonical(std::filesystem::path(buf.data()));
            } catch (...) {
                return std::filesystem::path(buf.data());
            }
        }
        throw std::runtime_error("_NSGetExecutablePath failed after buffer resize");
    }
#else
    char path[FILENAME_MAX];
    ssize_t count = readlink("/proc/self/exe", path, FILENAME_MAX);
    if (count <= 0) {
        throw std::runtime_error("failed to resolve /proc/self/exe");
    }
    return std::filesystem::path(std::string(path, count));
#endif
}

static void unset_reserved_args(common_preset & preset, bool unset_model_args) {
    preset.unset_option("LLAMA_ARG_SSL_KEY_FILE");
    preset.unset_option("LLAMA_ARG_SSL_CERT_FILE");
    preset.unset_option("LLAMA_API_KEY");
    preset.unset_option("LLAMA_ARG_MODELS_DIR");
    preset.unset_option("LLAMA_ARG_MODELS_MAX");
    preset.unset_option("LLAMA_ARG_MODELS_PRESET");
    preset.unset_option("LLAMA_ARG_MODELS_AUTOLOAD");
    if (unset_model_args) {
        preset.unset_option("LLAMA_ARG_MODEL");
        preset.unset_option("LLAMA_ARG_MMPROJ");
        preset.unset_option("LLAMA_ARG_HF_REPO");
    }
}

#ifdef _WIN32
static std::string wide_to_utf8(const wchar_t * ws) {
    if (!ws || !*ws) {
        return {};
    }

    const int len = static_cast<int>(std::wcslen(ws));
    const int bytes = WideCharToMultiByte(CP_UTF8, 0, ws, len, nullptr, 0, nullptr, nullptr);
    if (bytes == 0) {
        return {};
    }

    std::string utf8(bytes, '\0');
    WideCharToMultiByte(CP_UTF8, 0, ws, len, utf8.data(), bytes, nullptr, nullptr);

    return utf8;
}
#endif

static std::vector<std::string> get_environment() {
    std::vector<std::string> env;

#ifdef _WIN32
    LPWCH env_block = GetEnvironmentStringsW();
    if (!env_block) {
        return env;
    }
    for (LPWCH e = env_block; *e; e += wcslen(e) + 1) {
        env.emplace_back(wide_to_utf8(e));
    }
    FreeEnvironmentStringsW(env_block);
#else
    if (environ == nullptr) {
        return env;
    }
    for (char ** e = environ; *e != nullptr; e++) {
        env.emplace_back(*e);
    }
#endif

    return env;
}

void server_model_meta::update_args(common_preset_context & ctx_preset, std::string bin_path) {
    // update params
    unset_reserved_args(preset, false);
    preset.set_option(ctx_preset, "LLAMA_ARG_HOST",  CHILD_ADDR);
    preset.set_option(ctx_preset, "LLAMA_ARG_PORT",  std::to_string(port));
    preset.set_option(ctx_preset, "LLAMA_ARG_ALIAS", name);
    // TODO: maybe validate preset before rendering ?
    // render args
    args = preset.to_args(bin_path);
}

//
// server_models
//

server_models::server_models(
        const common_params & params,
        int argc,
        char ** argv)
            : ctx_preset(LLAMA_EXAMPLE_SERVER),
              base_params(params),
              base_env(get_environment()),
              base_preset(ctx_preset.load_from_args(argc, argv)) {
    // clean up base preset
    unset_reserved_args(base_preset, true);
    // store ini path for runtime preset management
    presets_ini_path = params.models_preset;
    // set binary path
    try {
        bin_path = get_server_exec_path().string();
    } catch (const std::exception & e) {
        bin_path = argv[0];
        LOG_WRN("failed to get server executable path: %s\n", e.what());
        LOG_WRN("using original argv[0] as fallback: %s\n", argv[0]);
    }
    load_models();
    start_reaper();
}

void server_models::add_model(server_model_meta && meta) {
    if (mapping.find(meta.name) != mapping.end()) {
        throw std::runtime_error(string_format("model '%s' appears multiple times", meta.name.c_str()));
    }
    meta.update_args(ctx_preset, bin_path); // render args
    std::string name = meta.name;
    mapping[name] = instance_t{
        /* subproc */ std::make_shared<subprocess_s>(),
        /* th      */ std::thread(),
        /* meta    */ std::move(meta)
    };
}

// TODO: allow refreshing cached model list
void server_models::load_models() {
    // loading models from 3 sources:
    // 1. cached models
    common_presets cached_models = ctx_preset.load_from_cache();
    SRV_INF("Loaded %zu cached model presets\n", cached_models.size());
    // 2. local models from --models-dir
    common_presets local_models;
    if (!base_params.models_dir.empty()) {
        settings_path = base_params.models_dir + "/.llama-router.json";
        local_models = ctx_preset.load_from_models_dir(base_params.models_dir);
        SRV_INF("Loaded %zu local model presets from %s\n", local_models.size(), base_params.models_dir.c_str());
    }
    // 3. custom-path models from presets
    common_preset global = {};
    common_presets custom_presets = {};
    if (!base_params.models_preset.empty()) {
        custom_presets = ctx_preset.load_from_ini(base_params.models_preset, global);
        SRV_INF("Loaded %zu custom model presets from %s\n", custom_presets.size(), base_params.models_preset.c_str());
    }

    // cascade, apply global preset first
    cached_models  = ctx_preset.cascade(global, cached_models);
    local_models   = ctx_preset.cascade(global, local_models);
    custom_presets = ctx_preset.cascade(global, custom_presets);

    // Remove CLI args from base_preset that are already in the INI global [*] section.
    // The cascade already propagates these correctly (global → per-model override).
    // Without this, CLI args like -ngl 99 would override per-model INI settings
    // (e.g., n-gpu-layers = 0 for vision models that must run on CPU).
    common_preset cli_preset = base_preset;
    for (const auto & [opt, val] : global.options) {
        cli_preset.options.erase(opt);
    }

    // note: if a model exists in both cached and local, local takes precedence
    common_presets final_presets;
    for (const auto & [name, preset] : cached_models) {
        final_presets[name] = preset;
    }
    for (const auto & [name, preset] : local_models) {
        final_presets[name] = preset;
    }

    // process custom presets from INI
    for (const auto & [name, custom] : custom_presets) {
        if (final_presets.find(name) != final_presets.end()) {
            // apply custom config if exists
            common_preset & target = final_presets[name];
            target.merge(custom);
        } else {
            // otherwise add directly
            final_presets[name] = custom;
        }
    }

    // server base preset from CLI args take highest precedence
    // (with INI global options already removed to avoid overriding per-model INI settings)
    for (auto & [name, preset] : final_presets) {
        preset.merge(cli_preset);
    }

    // convert presets to server_model_meta and add to mapping
    for (const auto & preset : final_presets) {
        server_model_meta meta{
            /* preset       */ preset.second,
            /* name         */ preset.first,
            /* port         */ 0,
            /* status       */ SERVER_MODEL_STATUS_UNLOADED,
            /* last_used    */ 0,
            /* args         */ std::vector<std::string>(),
            /* exit_code    */ 0,
            /* stop_timeout */ DEFAULT_STOP_TIMEOUT,
        };
        add_model(std::move(meta));
    }

    // log available models
    {
        std::unordered_set<std::string> custom_names;
        for (const auto & [name, preset] : custom_presets) {
            custom_names.insert(name);
        }
        SRV_INF("Available models (%zu) (*: custom preset)\n", mapping.size());
        for (const auto & [name, inst] : mapping) {
            bool has_custom = custom_names.find(name) != custom_names.end();
            SRV_INF("  %c %s\n", has_custom ? '*' : ' ', name.c_str());
        }
    }

    // handle custom stop-timeout option
    for (auto & [name, inst] : mapping) {
        std::string val;
        if (inst.meta.preset.get_option(COMMON_ARG_PRESET_STOP_TIMEOUT, val)) {
            try {
                inst.meta.stop_timeout = std::stoi(val);
            } catch (...) {
                SRV_WRN("invalid stop-timeout value '%s' for model '%s', using default %d seconds\n",
                    val.c_str(), name.c_str(), DEFAULT_STOP_TIMEOUT);
                inst.meta.stop_timeout = DEFAULT_STOP_TIMEOUT;
            }
        }
    }

    // handle auto-restart options
    for (auto & [name, inst] : mapping) {
        std::string val;
        if (inst.meta.preset.get_option(COMMON_ARG_PRESET_AUTO_RESTART, val)) {
            inst.meta.auto_restart = true;
        }
        if (inst.meta.preset.get_option(COMMON_ARG_PRESET_MAX_RESTARTS, val)) {
            try {
                inst.meta.max_restarts = std::stoi(val);
            } catch (...) {
                SRV_WRN("invalid max-restarts value '%s' for model '%s', using default 3\n",
                    val.c_str(), name.c_str());
                inst.meta.max_restarts = 3;
            }
        }
    }

    // load any autoload models
    std::vector<std::string> models_to_load;
    for (const auto & [name, inst] : mapping) {
        std::string val;
        if (inst.meta.preset.get_option(COMMON_ARG_PRESET_LOAD_ON_STARTUP, val)) {
            models_to_load.push_back(name);
        }
    }
    if ((int)models_to_load.size() > base_params.models_max) {
        throw std::runtime_error(string_format(
            "number of models to load on startup (%zu) exceeds models_max (%d)",
            models_to_load.size(),
            base_params.models_max
        ));
    }
    for (const auto & name : models_to_load) {
        SRV_INF("(startup) loading model %s\n", name.c_str());
        load(name);
    }
    load_settings();
}

void server_models::update_meta(const std::string & name, const server_model_meta & meta) {
    std::lock_guard<std::mutex> lk(mutex);
    auto it = mapping.find(name);
    if (it != mapping.end()) {
        it->second.meta = meta;
    }
    cv.notify_all(); // notify wait_until_loaded
}

bool server_models::has_model(const std::string & name) {
    std::lock_guard<std::mutex> lk(mutex);
    return mapping.find(name) != mapping.end();
}

std::optional<server_model_meta> server_models::get_meta(const std::string & name) {
    std::lock_guard<std::mutex> lk(mutex);
    auto it = mapping.find(name);
    if (it != mapping.end()) {
        return it->second.meta;
    }
    return std::nullopt;
}

static int get_free_port() {
#ifdef _WIN32
    WSADATA wsaData;
    if (WSAStartup(MAKEWORD(2, 2), &wsaData) != 0) {
        return -1;
    }
    typedef SOCKET native_socket_t;
#define INVALID_SOCKET_VAL INVALID_SOCKET
#define CLOSE_SOCKET(s) closesocket(s)
#else
    typedef int native_socket_t;
#define INVALID_SOCKET_VAL -1
#define CLOSE_SOCKET(s) close(s)
#endif

    native_socket_t sock = socket(AF_INET, SOCK_STREAM, 0);
    if (sock == INVALID_SOCKET_VAL) {
#ifdef _WIN32
        WSACleanup();
#endif
        return -1;
    }

    struct sockaddr_in serv_addr;
    std::memset(&serv_addr, 0, sizeof(serv_addr));
    serv_addr.sin_family = AF_INET;
    serv_addr.sin_addr.s_addr = htonl(INADDR_ANY);
    serv_addr.sin_port = htons(0);

    if (bind(sock, (struct sockaddr*)&serv_addr, sizeof(serv_addr)) != 0) {
        CLOSE_SOCKET(sock);
#ifdef _WIN32
        WSACleanup();
#endif
        return -1;
    }

#ifdef _WIN32
    int namelen = sizeof(serv_addr);
#else
    socklen_t namelen = sizeof(serv_addr);
#endif
    if (getsockname(sock, (struct sockaddr*)&serv_addr, &namelen) != 0) {
        CLOSE_SOCKET(sock);
#ifdef _WIN32
        WSACleanup();
#endif
        return -1;
    }

    int port = ntohs(serv_addr.sin_port);

    CLOSE_SOCKET(sock);
#ifdef _WIN32
    WSACleanup();
#endif

    return port;
}

// helper to convert vector<string> to char **
// pointers are only valid as long as the original vector is valid
static std::vector<char *> to_char_ptr_array(const std::vector<std::string> & vec) {
    std::vector<char *> result;
    result.reserve(vec.size() + 1);
    for (const auto & s : vec) {
        result.push_back(const_cast<char*>(s.c_str()));
    }
    result.push_back(nullptr);
    return result;
}

std::vector<server_model_meta> server_models::get_all_meta() {
    std::lock_guard<std::mutex> lk(mutex);
    std::vector<server_model_meta> result;
    result.reserve(mapping.size());
    for (const auto & [name, inst] : mapping) {
        result.push_back(inst.meta);
    }
    return result;
}

void server_models::add_or_update_preset(const std::string & name, const common_preset & preset) {
    // If model is active, unload it first (must release lock before calling unload())
    {
        std::unique_lock<std::mutex> lk(mutex);
        auto it = mapping.find(name);
        if (it != mapping.end() && it->second.meta.is_active()) {
            SRV_INF("preset '%s' has active model, unloading before update\n", name.c_str());
            stopping_models.insert(name);
            cv_stop.notify_all();
            // wait for unload to complete (same pattern as unload_lru)
            cv.wait(lk, [this, &name]() {
                auto jt = mapping.find(name);
                return jt == mapping.end() || jt->second.meta.status == SERVER_MODEL_STATUS_UNLOADED;
            });
            SRV_INF("preset '%s' model unloaded, proceeding with update\n", name.c_str());
        }
    }

    std::lock_guard<std::mutex> lk(mutex);

    auto it = mapping.find(name);
    if (it != mapping.end()) {
        it->second.meta.preset = preset;
        it->second.meta.preset.name = name;
        it->second.meta.update_args(ctx_preset, bin_path);
    } else {
        // Add new preset
        server_model_meta meta{
            /* preset       */ preset,
            /* name         */ name,
            /* port         */ 0,
            /* status       */ SERVER_MODEL_STATUS_UNLOADED,
            /* last_used    */ 0,
            /* args         */ std::vector<std::string>(),
            /* exit_code    */ 0,
            /* stop_timeout */ DEFAULT_STOP_TIMEOUT,
        };
        meta.preset.name = name;
        meta.update_args(ctx_preset, bin_path);
        mapping[name] = instance_t{
            /* subproc */ std::make_shared<subprocess_s>(),
            /* th      */ std::thread(),
            /* meta    */ std::move(meta),
        };
    }
    cv.notify_all();
    SRV_INF("preset '%s' added/updated\n", name.c_str());
}

bool server_models::remove_preset(const std::string & name) {
    {
        std::unique_lock<std::mutex> lk(mutex);
        auto it = mapping.find(name);
        if (it == mapping.end()) {
            return false;
        }
        if (it->second.meta.is_active()) {
            SRV_INF("preset '%s' has active model, unloading before removal\n", name.c_str());
            stopping_models.insert(name);
            cv_stop.notify_all();
            // wait for unload to complete before erasing
            cv.wait(lk, [this, &name]() {
                auto jt = mapping.find(name);
                return jt == mapping.end() || jt->second.meta.status == SERVER_MODEL_STATUS_UNLOADED;
            });
        }
    }

    {
        std::lock_guard<std::mutex> lk(mutex);
        mapping.erase(name);
        cv.notify_all();
    }
    SRV_INF("preset '%s' removed\n", name.c_str());
    return true;
}

void server_models::write_presets_ini(const std::string & path) {
    std::lock_guard<std::mutex> lk(mutex);

    std::ofstream ofs(path, std::ios::trunc);
    if (!ofs.is_open()) {
        throw std::runtime_error("Cannot write to INI file: " + path);
    }

    ofs << "# Llama Server Model Presets\n";
    ofs << "# Managed by Llama Server API\n\n";

    for (const auto & [name, inst] : mapping) {
        ofs << inst.meta.preset.to_ini();
    }

    ofs.close();
    SRV_INF("wrote %zu presets to %s\n", mapping.size(), path.c_str());
}

void server_models::unload_lru() {
    if (base_params.models_max <= 0) {
        return; // no limit
    }
    // remove one of the servers if we passed the models_max (least recently used - LRU)
    std::string lru_model_name = "";
    int64_t lru_last_used = ggml_time_ms();
    size_t count_active = 0;
    {
        std::unique_lock<std::mutex> lk(mutex);
        for (const auto & m : mapping) {
            if (m.second.meta.is_active()) {
                count_active++;
                if (m.second.meta.last_used < lru_last_used) {
                    lru_model_name = m.first;
                    lru_last_used = m.second.meta.last_used;
                }
            }
        }
    }
    if (!lru_model_name.empty() && count_active >= (size_t)base_params.models_max) {
        SRV_INF("models_max limit reached, removing LRU name=%s\n", lru_model_name.c_str());
        unload(lru_model_name);
        // wait for unload to complete
        {
            std::unique_lock<std::mutex> lk(mutex);
            cv.wait(lk, [this, &lru_model_name]() {
                return mapping[lru_model_name].meta.status == SERVER_MODEL_STATUS_UNLOADED;
            });
        }
    }
}

void server_models::load(const std::string & name) {
    if (!has_model(name)) {
        throw std::runtime_error("model name=" + name + " is not found");
    }
    // ── DEFER WHILE A VIDEO PIPELINE RENDER OWNS THE DEVICE ──────────────────
    //
    // A pipeline render holds one video-activity claim for its whole run (see
    // the guard in server-video.cpp's render worker). Spawning a chat or image
    // child here mid-render competes for VRAM and the render's next DiT
    // allocation hits cudaMalloc OOM (2026-09-26, vp-1195234524239137 segment
    // 11: Qwen3.8-27B reloaded during a render, whole render lost). So a model
    // load waits for the render to release the device rather than racing it.
    // Bounded so a stuck flag cannot wedge model loading forever; a render that
    // legitimately runs past the cap is unusual and the caller can retry.
    {
        std::string what;
        const auto  deadline = std::chrono::steady_clock::now() + std::chrono::minutes(30);
        bool logged = false;
        while (video_generation_active(what)) {
            if (!logged) {
                SRV_INF("deferring model %s while %s holds the device\n", name.c_str(), what.c_str());
                logged = true;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                SRV_WRN("gave up waiting for %s after 30 min; loading %s anyway\n", what.c_str(), name.c_str());
                break;
            }
            std::this_thread::sleep_for(std::chrono::seconds(2));
        }
    }
    unload_lru();

    std::lock_guard<std::mutex> lk(mutex);

    auto meta = mapping[name].meta;
    if (meta.status != SERVER_MODEL_STATUS_UNLOADED) {
        SRV_INF("model %s is not ready\n", name.c_str());
        return;
    }

    // prepare new instance info
    instance_t inst;
    inst.meta           = meta;
    inst.meta.port      = get_free_port();
    inst.meta.status    = SERVER_MODEL_STATUS_LOADING;
    inst.meta.last_used = ggml_time_ms();

    if (inst.meta.port <= 0) {
        throw std::runtime_error("failed to get a port number");
    }

    inst.subproc = std::make_shared<subprocess_s>();
    {
        SRV_INF("spawning server instance with name=%s on port %d\n", inst.meta.name.c_str(), inst.meta.port);

        inst.meta.update_args(ctx_preset, bin_path); // render args

        std::vector<std::string> child_args = inst.meta.args; // copy
        std::vector<std::string> child_env  = base_env; // copy
        child_env.push_back("LLAMA_SERVER_ROUTER_PORT=" + std::to_string(base_params.port));

        SRV_INF("%s", "spawning server instance with args:\n");
        for (const auto & arg : child_args) {
            SRV_INF("  %s\n", arg.c_str());
        }
        inst.meta.args = child_args; // save for debugging

        std::vector<char *> argv = to_char_ptr_array(child_args);
        std::vector<char *> envp = to_char_ptr_array(child_env);

        // TODO @ngxson : maybe separate stdout and stderr in the future
        //                so that we can use stdout for commands and stderr for logging
        int options = subprocess_option_no_window | subprocess_option_combined_stdout_stderr;
        int result = subprocess_create_ex(argv.data(), options, envp.data(), inst.subproc.get());
        if (result != 0) {
            throw std::runtime_error("failed to spawn server instance");
        }

        inst.stdin_file = subprocess_stdin(inst.subproc.get());
    }

    // start a thread to manage the child process
    // captured variables are guaranteed to be destroyed only after the thread is joined
    inst.th = std::thread([this, name, child_proc = inst.subproc, port = inst.meta.port, stop_timeout = inst.meta.stop_timeout]() {
        FILE * stdin_file = subprocess_stdin(child_proc.get());
        FILE * stdout_file = subprocess_stdout(child_proc.get()); // combined stdout/stderr
        std::atomic<bool> child_exited{false}; // set when child process exits (log_thread EOF)

        std::thread log_thread([&]() {
            // read stdout/stderr and forward to main server log
            // also handle status report from child process
            bool state_received = false; // true if child state received
            if (stdout_file) {
                char buffer[4096];
                while (fgets(buffer, sizeof(buffer), stdout_file) != nullptr) {
                    LOG("[%5d] %s", port, buffer);
                    if (!state_received && std::strstr(buffer, CMD_CHILD_TO_ROUTER_READY) != nullptr) {
                        // child process is ready
                        this->update_status(name, SERVER_MODEL_STATUS_LOADED, 0);
                        state_received = true;
                    }
                }
            } else {
                SRV_ERR("failed to get stdout/stderr of child process for name=%s\n", name.c_str());
            }
        });

        std::thread stopping_thread([&]() {
            // thread to monitor stopping signal
            auto is_stopping = [this, &name]() {
                return this->stopping_models.find(name) != this->stopping_models.end();
            };
            {
                std::unique_lock<std::mutex> lk(this->mutex);
                this->cv_stop.wait(lk, [&]() {
                    return is_stopping() || child_exited.load(std::memory_order_relaxed);
                });
            }
            if (child_exited.load(std::memory_order_relaxed)) {
                return; // child already exited, nothing to stop
            }
            SRV_INF("stopping model instance name=%s\n", name.c_str());
            // send interrupt to child process
            fprintf(stdin_file, "%s\n", CMD_ROUTER_TO_CHILD_EXIT);
            fflush(stdin_file);
            // wait to stop gracefully or timeout
            int64_t start_time = ggml_time_ms();
            while (true) {
                std::unique_lock<std::mutex> lk(this->mutex);
                if (!is_stopping()) {
                    return; // already stopped
                }
                int64_t elapsed = ggml_time_ms() - start_time;
                if (elapsed >= stop_timeout * 1000) {
                    // timeout, force kill
                    SRV_WRN("force-killing model instance name=%s after %d seconds timeout\n", name.c_str(), stop_timeout);
                    subprocess_terminate(child_proc.get());
                    return;
                }
                this->cv_stop.wait_for(lk, std::chrono::seconds(1));
            }
        });

        // we reach here when the child process exits
        // note: we cannot join() prior to this point because it will close stdin_file
        if (log_thread.joinable()) {
            log_thread.join();
        }

        // signal the stopping thread that the child has exited, so it can unblock
        // without this, stopping_thread deadlocks on cv_stop.wait when the child
        // crashes (exits without an explicit unload/stop request)
        child_exited.store(true, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(this->mutex);
            stopping_models.erase(name);
            cv_stop.notify_all();
        }
        if (stopping_thread.joinable()) {
            stopping_thread.join();
        }

        // get the exit code
        int exit_code = 0;
        subprocess_join(child_proc.get(), &exit_code);
        subprocess_destroy(child_proc.get());

        // determine if auto-restart is appropriate
        bool should_restart = false;
        {
            std::lock_guard<std::mutex> lk(this->mutex);
            auto it = mapping.find(name);
            if (it != mapping.end()) {
                auto & meta = it->second.meta;
                bool was_intentional = (exit_code == 0);
                if (!was_intentional && meta.auto_restart
                        && meta.crash_count < meta.max_restarts
                        && reaper_running.load()) {
                    should_restart = true;
                }
            }
        }

        if (should_restart) {
            int crash_count = 0;
            int max_restarts = 0;
            {
                std::lock_guard<std::mutex> lk(this->mutex);
                auto it = mapping.find(name);
                if (it != mapping.end()) {
                    crash_count  = it->second.meta.crash_count;
                    max_restarts = it->second.meta.max_restarts;
                }
            }
            SRV_WRN("instance name=%s crashed (exit=%d), scheduling auto-restart (%d/%d)\n",
                     name.c_str(), exit_code, crash_count, max_restarts);
            this->update_status(name, SERVER_MODEL_STATUS_UNLOADED, exit_code);
            // delay before restart to avoid tight restart loops
            std::this_thread::sleep_for(std::chrono::seconds(2));
            try {
                this->load(name);
            } catch (const std::exception & e) {
                SRV_ERR("auto-restart failed for name=%s: %s\n", name.c_str(), e.what());
            }
        } else {
            this->update_status(name, SERVER_MODEL_STATUS_UNLOADED, exit_code);
            SRV_INF("instance name=%s exited with status %d\n", name.c_str(), exit_code);
        }
    });

    // clean up old process/thread if exists
    {
        auto & old_instance = mapping[name];
        // old process should have exited already, but just in case, we clean it up here
        if (subprocess_alive(old_instance.subproc.get())) {
            SRV_WRN("old process for model name=%s is still alive, this is unexpected\n", name.c_str());
            subprocess_terminate(old_instance.subproc.get()); // force kill
        }
        if (old_instance.th.joinable()) {
            old_instance.th.join();
        }
    }

    mapping[name] = std::move(inst);
    cv.notify_all();
}

void server_models::unload(const std::string & name) {
    std::lock_guard<std::mutex> lk(mutex);
    auto it = mapping.find(name);
    if (it != mapping.end()) {
        if (it->second.meta.is_active()) {
            SRV_INF("unloading model instance name=%s\n", name.c_str());
            stopping_models.insert(name);
            cv_stop.notify_all();
            // status change will be handled by the managing thread
        } else {
            SRV_WRN("model instance name=%s is not loaded\n", name.c_str());
        }
    }
}

void server_models::unload_all() {
    stop_reaper();
    std::vector<std::thread> to_join;
    {
        std::lock_guard<std::mutex> lk(mutex);
        for (auto & [name, inst] : mapping) {
            if (inst.meta.is_active()) {
                SRV_INF("unloading model instance name=%s\n", name.c_str());
                stopping_models.insert(name);
                cv_stop.notify_all();
                // status change will be handled by the managing thread
            }
            // moving the thread to join list to avoid deadlock
            to_join.push_back(std::move(inst.th));
        }
    }
    for (auto & th : to_join) {
        if (th.joinable()) {
            th.join();
        }
    }
}

std::vector<std::string> server_models::unload_all_and_wait() {
    std::vector<std::string> unloaded_names;
    {
        std::lock_guard<std::mutex> lk(mutex);
        for (auto & [name, inst] : mapping) {
            if (inst.meta.is_active()) {
                SRV_INF("free-vram: requesting unload for model name=%s\n", name.c_str());
                unloaded_names.push_back(name);
                stopping_models.insert(name);
            }
        }
        if (!unloaded_names.empty()) {
            cv_stop.notify_all();
        }
    }

    // Wait for each model to reach UNLOADED or CRASHED
    for (const auto & name : unloaded_names) {
        std::unique_lock<std::mutex> lk(mutex);
        cv.wait(lk, [this, &name]() {
            auto it = mapping.find(name);
            if (it == mapping.end()) {
                return true;
            }
            auto st = it->second.meta.status;
            return st == SERVER_MODEL_STATUS_UNLOADED || st == SERVER_MODEL_STATUS_CRASHED;
        });
        SRV_INF("free-vram: model name=%s is now unloaded\n", name.c_str());
    }

    return unloaded_names;
}

void server_models::update_status(const std::string & name, server_model_status status, int exit_code) {
    std::unique_lock<std::mutex> lk(mutex);
    auto it = mapping.find(name);
    if (it != mapping.end()) {
        auto & meta = it->second.meta;
        meta.status    = status;
        meta.exit_code = exit_code;
        // reset consecutive crash count on successful load
        if (status == SERVER_MODEL_STATUS_LOADED) {
            meta.crash_count = 0;
        }
    }
    cv.notify_all();
}

void server_models::wait_until_loaded(const std::string & name) {
    std::unique_lock<std::mutex> lk(mutex);
    cv.wait(lk, [this, &name]() {
        auto it = mapping.find(name);
        if (it != mapping.end()) {
            return it->second.meta.status != SERVER_MODEL_STATUS_LOADING;
        }
        return false;
    });
}

bool server_models::instance_t::is_process_alive() const {
    return subproc && subprocess_alive(subproc.get());
}

void server_models::reaper_loop() {
    SRV_INF("%s", "reaper thread started\n");
    while (reaper_running.load()) {
        {
            std::lock_guard<std::mutex> lk(mutex);
            for (auto & [name, inst] : mapping) {
                if (inst.meta.status != SERVER_MODEL_STATUS_LOADED) {
                    continue;
                }
                if (!inst.is_process_alive()) {
                    SRV_WRN("reaper: child process for model '%s' is dead (was LOADED), marking as CRASHED\n", name.c_str());
                    inst.meta.status = SERVER_MODEL_STATUS_CRASHED;
                    inst.meta.crash_count++;
                    inst.meta.last_crash_time = ggml_time_ms();
                    cv.notify_all();
                    // NOTE: subprocess_join/destroy is handled by the management thread (inst.th)
                    // when its log_thread detects stdout EOF. We just update the status early
                    // so proxy_request() sees it immediately.
                }
            }
        }
        // sleep 2 seconds between checks; wake immediately on shutdown
        {
            std::unique_lock<std::mutex> lk(mutex);
            cv_stop.wait_for(lk, std::chrono::seconds(2), [this]() {
                return !reaper_running.load();
            });
        }
    }
    SRV_INF("%s", "reaper thread stopped\n");
}

void server_models::start_reaper() {
    reaper_running.store(true);
    reaper_thread = std::thread(&server_models::reaper_loop, this);
}

void server_models::stop_reaper() {
    reaper_running.store(false);
    cv_stop.notify_all();
    if (reaper_thread.joinable()) {
        reaper_thread.join();
    }
}

bool server_models::ensure_model_loaded(const std::string & name) {
    auto meta = get_meta(name);
    if (!meta.has_value()) {
        throw std::runtime_error("model name=" + name + " is not found");
    }
    if (meta->status == SERVER_MODEL_STATUS_LOADED) {
        return false; // already loaded
    }
    if (meta->status == SERVER_MODEL_STATUS_UNLOADED || meta->status == SERVER_MODEL_STATUS_CRASHED) {
        SRV_INF("model name=%s is not loaded (status=%s), loading...\n",
                name.c_str(), server_model_status_to_string(meta->status).c_str());
        load(name);
    }

    // for loading state
    SRV_INF("waiting until model name=%s is fully loaded...\n", name.c_str());
    wait_until_loaded(name);

    // check final status
    meta = get_meta(name);
    if (!meta.has_value() || meta->is_failed()) {
        throw std::runtime_error("model name=" + name + " failed to load");
    }

    return true;
}

server_http_res_ptr server_models::proxy_request(const server_http_req & req, const std::string & method, const std::string & name, bool update_last_used) {
    auto meta = get_meta(name);
    if (!meta.has_value()) {
        throw std::runtime_error("model name=" + name + " is not found");
    }
    if (meta->status == SERVER_MODEL_STATUS_CRASHED) {
        throw std::runtime_error("model name=" + name + " has crashed (exit code: " + std::to_string(meta->exit_code) + ")");
    }
    if (meta->status != SERVER_MODEL_STATUS_LOADED) {
        throw std::invalid_argument("model name=" + name + " is not loaded");
    }
    // pre-flight liveness check: catch dead processes before attempting HTTP proxy
    {
        std::lock_guard<std::mutex> lk(mutex);
        auto it = mapping.find(name);
        if (it != mapping.end() && !it->second.is_process_alive()) {
            SRV_WRN("proxy: child process for model '%s' is dead, marking as CRASHED\n", name.c_str());
            it->second.meta.status = SERVER_MODEL_STATUS_CRASHED;
            it->second.meta.crash_count++;
            it->second.meta.last_crash_time = ggml_time_ms();
            cv.notify_all();
            throw std::runtime_error("model name=" + name + " child process is no longer running");
        }
    }
    if (update_last_used) {
        std::unique_lock<std::mutex> lk(mutex);
        mapping[name].meta.last_used = ggml_time_ms();
    }
    SRV_INF("proxying request to model %s on port %d\n", name.c_str(), meta->port);

    // Use extended timeout for long-running endpoints
    int32_t timeout_read  = base_params.timeout_read;
    int32_t timeout_write = base_params.timeout_write;
    if (req.path.find("/v1/images/") != std::string::npos ||
        req.path.find("/v1/videos/") != std::string::npos) {
        // Diffusion/video: 10 minutes
        timeout_read  = std::max(timeout_read,  600);
        timeout_write = std::max(timeout_write, 600);
        SRV_INF("using extended timeout for diffusion/video endpoint: %d/%d seconds\n", timeout_read, timeout_write);
    } else if (req.path.find("/v1/fine-tuning/") != std::string::npos) {
        // Training: 24 hours (training can run for hours)
        timeout_read  = std::max(timeout_read,  86400);
        timeout_write = std::max(timeout_write, 86400);
        SRV_INF("using extended timeout for training endpoint: %d/%d seconds\n", timeout_read, timeout_write);
    }

    auto proxy = std::make_unique<server_http_proxy>(
            method,
            CHILD_ADDR,
            meta->port,
            req.path,
            req.headers,
            req.body,
            req.should_stop,
            timeout_read,
            timeout_write
            );
    return proxy;
}

std::thread server_models::setup_child_server(const std::function<void(int)> & shutdown_handler) {
    // send a notification to the router server that a model instance is ready
    common_log_pause(common_log_main());
    fflush(stdout);
    fprintf(stdout, "%s\n", CMD_CHILD_TO_ROUTER_READY);
    fflush(stdout);
    common_log_resume(common_log_main());

    // setup thread for monitoring stdin
    return std::thread([shutdown_handler]() {
        // wait for EOF on stdin
        SRV_INF("%s", "child server monitoring thread started, waiting for EOF on stdin...\n");
        bool eof = false;
        while (true) {
            std::string line;
            if (!std::getline(std::cin, line)) {
                // EOF detected, that means the router server is unexpectedly exit or killed
                eof = true;
                break;
            }
            if (line.find(CMD_ROUTER_TO_CHILD_EXIT) != std::string::npos) {
                SRV_INF("%s", "exit command received, exiting...\n");
                shutdown_handler(0);
                break;
            }
        }
        if (eof) {
            SRV_INF("%s", "EOF on stdin detected, forcing shutdown...\n");
            exit(1);
        }
    });
}



//
// server_models_routes
//

static void res_ok(std::unique_ptr<server_http_res> & res, const json & response_data) {
    res->status = 200;
    res->data = safe_json_to_str(response_data);
}

static void res_err(std::unique_ptr<server_http_res> & res, const json & error_data) {
    res->status = json_value(error_data, "code", 500);
    res->data = safe_json_to_str({{ "error", error_data }});
}

void server_models::load_settings() {
    json file_json = json::object();
    if (!settings_path.empty()) {
        std::ifstream f(settings_path);
        if (f) {
            try {
                json j = json::parse(f);
                if (j.is_object()) { file_json = j; }
            } catch (const std::exception & e) {
                SRV_WRN("router settings %s could not be parsed (%s); ignoring it\n", settings_path.c_str(), e.what());
            }
        }
    }
    load_image_settings(file_json);
    const std::string from_file = file_json.value("default_model", std::string());
    const char * seed = getenv("LLAMA_DEFAULT_MODEL");
    const std::string want = !from_file.empty() ? from_file : (seed ? std::string(seed) : std::string());
    if (want.empty()) { return; }
    if (!has_model(want)) {
        SRV_WRN("default model '%s' (%s) is not a model this router knows; no default is set\n",
                want.c_str(), !from_file.empty() ? "from the settings file" : "from LLAMA_DEFAULT_MODEL");
        return;
    }
    default_model_name = want;
    SRV_INF("default model: %s (%s)\n", want.c_str(),
            !from_file.empty() ? "from the settings file" : "from LLAMA_DEFAULT_MODEL");
}

// THE IMAGE TOOL'S TARGET IS NOT CHECKED AGAINST `mapping`.
//
// `default_model_name` names a CHILD PROCESS this router starts, so
// `has_model` can verify it. An image model names a diffusion artifact owned by
// server-diffusion.cpp's registry, which is a different namespace this class
// does not index, and which gains entries whenever an operator drops a GGUF in
// the models dir. Validating it here would mean either duplicating that
// registry or refusing names that are about to become valid. The render itself
// is the check: POST /v1/images/generations answers with the real reason, and
// the chat tool surfaces that message verbatim.
void server_models::load_image_settings(const json & from_file) {
    std::string model = from_file.value("image_model", std::string());
    std::string lora  = from_file.value("image_lora",  std::string());
    float       scale = from_file.contains("image_lora_scale") && from_file["image_lora_scale"].is_number()
                            ? from_file["image_lora_scale"].get<float>() : 1.0f;
    const char * seed_model = getenv("LLAMA_IMAGE_MODEL");
    const char * seed_lora  = getenv("LLAMA_IMAGE_LORA");
    const char * seed_scale = getenv("LLAMA_IMAGE_LORA_SCALE");
    bool from_env = false;
    if (model.empty() && seed_model) { model = seed_model; from_env = true; }
    if (lora.empty()  && seed_lora)  { lora  = seed_lora; }
    if (!from_file.contains("image_lora_scale") && seed_scale) {
        try { scale = std::stof(seed_scale); } catch (const std::exception &) { scale = 1.0f; }
    }
    image_model_name = model;
    image_lora_name  = lora;
    image_lora_scale = scale;

    std::string vmodel = from_file.value("video_model", std::string());
    bool vfrom_env = false;
    if (vmodel.empty()) {
        if (const char * seed_video = getenv("LLAMA_VIDEO_MODEL")) {
            vmodel = seed_video;
            vfrom_env = true;
        }
    }
    video_model_name = vmodel;
    if (!vmodel.empty()) {
        SRV_INF("video model for the chat tool: %s (%s)\n", vmodel.c_str(),
                vfrom_env ? "from LLAMA_VIDEO_MODEL" : "from the settings file");
    }
    if (!model.empty()) {
        SRV_INF("image model for the chat tool: %s%s%s (%s)\n", model.c_str(),
                lora.empty() ? "" : " + adapter ", lora.c_str(),
                from_env ? "from LLAMA_IMAGE_MODEL" : "from the settings file");
    }
}

// The video tool's target is not checked against `mapping` either, and for the
// same reason as the image one: it names a bundle owned by the diffusion
// registry, a namespace this class does not index. The render reports the real
// reason, and the chat tool relays it.
std::string server_models::video_model() {
    std::lock_guard<std::mutex> lk(mutex);
    return video_model_name;
}

bool server_models::set_video_model(const std::string & name, std::string & err) {
    {
        std::lock_guard<std::mutex> lk(mutex);
        video_model_name = name;
    }
    json patch = json::object();
    patch["video_model"] = name;
    return persist_settings(patch, err);
}

server_models::image_settings_t server_models::image_settings() {
    std::lock_guard<std::mutex> lk(mutex);
    image_settings_t out;
    out.model = image_model_name;
    out.lora  = image_lora_name;
    out.scale = image_lora_scale;
    return out;
}

bool server_models::set_image_settings(const image_settings_t & s, std::string & err) {
    {
        std::lock_guard<std::mutex> lk(mutex);
        image_model_name = s.model;
        // Clearing the model clears the adapter with it: an adapter without a
        // model is a setting that can never be used and would silently reattach
        // itself to whatever model is configured next.
        image_lora_name  = s.model.empty() ? std::string() : s.lora;
        image_lora_scale = s.scale;
    }
    json patch = json::object();
    patch["image_model"]      = s.model;
    patch["image_lora"]       = s.model.empty() ? std::string() : s.lora;
    patch["image_lora_scale"] = s.scale;
    return persist_settings(patch, err);
}

std::string server_models::default_model() {
    std::lock_guard<std::mutex> lk(mutex);
    if (!default_model_name.empty() && mapping.find(default_model_name) == mapping.end()) {
        return "";   // the model went away; do not route into a hole
    }
    return default_model_name;
}

bool server_models::set_default_model(const std::string & name, std::string & err) {
    if (!name.empty() && !has_model(name)) {
        err = "model not found: " + name;
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(mutex);
        default_model_name = name;
    }
    return persist_settings(json{{"default_model", name}}, err);
}

bool server_models::persist_settings(const json & patch, std::string & err) {
    if (settings_path.empty()) {
        SRV_WRN("%s", "router settings changed but there is no models dir to persist them in; they last until restart\n");
        return true;
    }
    json j = json::object();
    {
        std::ifstream f(settings_path);
        if (f) { try { j = json::parse(f); } catch (...) { j = json::object(); } }
        if (!j.is_object()) { j = json::object(); }
    }
    // Merge, never replace: `default_model` and the image keys share one file
    // and one writer, so a write of either must carry the other through.
    for (const auto & kv : patch.items()) { j[kv.key()] = kv.value(); }
    std::ofstream out(settings_path, std::ios::trunc);
    if (!out) {
        err = "could not write " + settings_path;
        return false;
    }
    out << j.dump(2) << "\n";
    return true;
}

std::string server_models::resolve_model_name(const std::string & name) {
    return name.empty() ? default_model() : name;
}

static bool router_validate_model(const std::string & name, server_models & models, bool models_autoload, std::unique_ptr<server_http_res> & res) {
    if (name.empty()) {
        res_err(res, format_error_response("model name is missing from the request and this router has no "
                                           "default model (set one with POST /v1/settings {\"default_model\": ...})",
                                           ERROR_TYPE_INVALID_REQUEST));
        return false;
    }
    auto meta = models.get_meta(name);
    if (!meta.has_value()) {
        res_err(res, format_error_response("model not found", ERROR_TYPE_INVALID_REQUEST));
        return false;
    }
    if (meta->status == SERVER_MODEL_STATUS_CRASHED) {
        if (models_autoload) {
            // model crashed but autoload is on — try to reload
            try {
                models.ensure_model_loaded(name);
            } catch (const std::exception & e) {
                res_err(res, format_error_response(
                    "model crashed and reload failed: " + std::string(e.what()),
                    ERROR_TYPE_UNAVAILABLE));
                return false;
            }
        } else {
            res_err(res, format_error_response(
                "model has crashed (exit code: " + std::to_string(meta->exit_code) + ")",
                ERROR_TYPE_UNAVAILABLE));
            return false;
        }
    } else if (models_autoload) {
        models.ensure_model_loaded(name);
    } else {
        if (meta->status != SERVER_MODEL_STATUS_LOADED) {
            res_err(res, format_error_response("model is not loaded", ERROR_TYPE_INVALID_REQUEST));
            return false;
        }
    }
    return true;
}

static bool is_autoload(const common_params & params, const server_http_req & req) {
    std::string autoload = req.get_param("autoload");
    if (autoload.empty()) {
        return params.models_autoload;
    } else {
        return autoload == "true" || autoload == "1";
    }
}

void server_models_routes::init_routes() {
    this->get_router_props = [this](const server_http_req & req) {
        std::string name = req.get_param("model");
        if (name.empty()) {
            // main instance
            auto res = std::make_unique<server_http_res>();
            res_ok(res, {
                // TODO: add support for this on web UI
                {"role",          "router"},
                {"max_instances", 4}, // dummy value for testing
                // this is a dummy response to make sure webui doesn't break
                {"model_alias", "llama-server"},
                {"model_path",  "none"},
                {"default_generation_settings", {
                    {"params", json{}},
                    {"n_ctx",  0},
                }},
                {"webui_settings", webui_settings},
                {"workspace_support", {
                    {"images", true},
                    {"videos", true},
                }},
                {"capabilities", {
                    {"images", true},
                    {"videos", true},
                    {"lora",   true},
                }},
            });
            return res;
        }
        return proxy_get(req);
    };

    this->proxy_get = [this](const server_http_req & req) {
        std::string method = "GET";
        std::string name = models.resolve_model_name(req.get_param("model"));
        bool autoload = is_autoload(params, req);
        auto error_res = std::make_unique<server_http_res>();
        if (!router_validate_model(name, models, autoload, error_res)) {
            return error_res;
        }
        return models.proxy_request(req, method, name, false);
    };

    this->proxy_post = [this](const server_http_req & req) {
        std::string method = "POST";
        json body = json::parse(req.body);
        // Try to extract model from JSON body (works for object bodies)
        std::string name;
        if (body.is_object()) {
            name = json_value(body, "model", std::string());
        }
        // Fall back to query parameter (needed for array-body endpoints like /lora-adapters)
        if (name.empty()) {
            name = req.get_param("model");
        }
        // A request that names no model gets the default (POST /v1/settings).
        name = models.resolve_model_name(name);
        bool autoload = is_autoload(params, req);
        auto error_res = std::make_unique<server_http_res>();
        if (!router_validate_model(name, models, autoload, error_res)) {
            return error_res;
        }
        return models.proxy_request(req, method, name, true); // update last usage for POST request only
    };

    this->post_router_models_load = [this](const server_http_req & req) {
        auto res = std::make_unique<server_http_res>();
        json body = json::parse(req.body);
        std::string name = json_value(body, "model", std::string());
        auto model = models.get_meta(name);
        if (!model.has_value()) {
            res_err(res, format_error_response("model is not found", ERROR_TYPE_NOT_FOUND));
            return res;
        }
        if (model->status == SERVER_MODEL_STATUS_LOADED) {
            res_err(res, format_error_response("model is already loaded", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        models.load(name);
        res_ok(res, {{"success", true}});
        return res;
    };

    // ── the router's settings (today: the default model) ──────────────────
    // One settings document, not one per feature: `default_model` is the chat
    // model a request that names none gets; `image_model` (plus an optional
    // adapter) is what the chat's generate_image tool renders with. A UI that
    // sees `image_model: null` must not offer the tool at all.
    auto settings_body = [this]() {
        const std::string d = models.default_model();
        const auto img = models.image_settings();
        const std::string vid = models.video_model();
        return json{
            {"default_model",    d.empty() ? json(nullptr) : json(d)},
            {"image_model",      img.model.empty() ? json(nullptr) : json(img.model)},
            {"image_lora",       img.lora.empty()  ? json(nullptr) : json(img.lora)},
            {"image_lora_scale", img.scale},
            {"video_model",      vid.empty() ? json(nullptr) : json(vid)},
        };
    };
    this->get_settings = [settings_body](const server_http_req &) {
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str(settings_body());
        return res;
    };
    this->post_settings = [this, settings_body](const server_http_req & req) {
        auto res = std::make_unique<server_http_res>();
        json body;
        try { body = json::parse(req.body); } catch (const std::exception &) {
            res_err(res, format_error_response("request body must be JSON", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (!body.is_object()) {
            res_err(res, format_error_response("request body must be a JSON object", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        // A PATCH, not a replace: a POST carrying only `image_model` must not
        // clear `default_model`, and the other way round. A body naming none of
        // the keys is a 400 rather than a silent no-op, so a misspelled key
        // cannot look like a successful write.
        static const char * known[] = {"default_model", "image_model", "image_lora", "image_lora_scale",
                                       "video_model"};
        bool any = false;
        for (const char * k : known) { any = any || body.contains(k); }
        if (!any) {
            res_err(res, format_error_response("request body names none of: default_model, image_model, image_lora, image_lora_scale, video_model",
                                               ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        std::string err;
        if (body.contains("default_model")) {
            if (!(body["default_model"].is_string() || body["default_model"].is_null())) {
                res_err(res, format_error_response("'default_model' must be a model name or null", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            const std::string name = body["default_model"].is_null() ? std::string() : body["default_model"].get<std::string>();
            if (!models.set_default_model(name, err)) {
                res_err(res, format_error_response(err, err.rfind("model not found", 0) == 0 ? ERROR_TYPE_NOT_FOUND : ERROR_TYPE_SERVER));
                return res;
            }
        }
        if (body.contains("image_model") || body.contains("image_lora") || body.contains("image_lora_scale")) {
            auto img = models.image_settings();
            if (body.contains("image_model")) {
                if (!(body["image_model"].is_string() || body["image_model"].is_null())) {
                    res_err(res, format_error_response("'image_model' must be a diffusion model name or null", ERROR_TYPE_INVALID_REQUEST));
                    return res;
                }
                img.model = body["image_model"].is_null() ? std::string() : body["image_model"].get<std::string>();
            }
            if (body.contains("image_lora")) {
                if (!(body["image_lora"].is_string() || body["image_lora"].is_null())) {
                    res_err(res, format_error_response("'image_lora' must be an adapter name or null", ERROR_TYPE_INVALID_REQUEST));
                    return res;
                }
                img.lora = body["image_lora"].is_null() ? std::string() : body["image_lora"].get<std::string>();
            }
            if (body.contains("image_lora_scale")) {
                if (!body["image_lora_scale"].is_number() || !std::isfinite(body["image_lora_scale"].get<double>())) {
                    res_err(res, format_error_response("'image_lora_scale' must be a finite number", ERROR_TYPE_INVALID_REQUEST));
                    return res;
                }
                img.scale = body["image_lora_scale"].get<float>();
            }
            if (!models.set_image_settings(img, err)) {
                res_err(res, format_error_response(err, ERROR_TYPE_SERVER));
                return res;
            }
        }
        if (body.contains("video_model")) {
            if (!(body["video_model"].is_string() || body["video_model"].is_null())) {
                res_err(res, format_error_response("'video_model' must be a video model name or null", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            const std::string name = body["video_model"].is_null() ? std::string() : body["video_model"].get<std::string>();
            if (!models.set_video_model(name, err)) {
                res_err(res, format_error_response(err, ERROR_TYPE_SERVER));
                return res;
            }
        }
        res->status = 200;
        res->data = safe_json_to_str(settings_body());
        return res;
    };

    this->get_router_models = [this](const server_http_req &) {
        auto res = std::make_unique<server_http_res>();
        json models_json = json::array();
        auto all_models = models.get_all_meta();
        std::time_t t = std::time(0);
        for (const auto & meta : all_models) {
            json status {
                {"value",  server_model_status_to_string(meta.status)},
                {"args",   meta.args},
            };
            if (!meta.preset.name.empty()) {
                common_preset preset_copy = meta.preset;
                unset_reserved_args(preset_copy, false);
                preset_copy.unset_option("LLAMA_ARG_HOST");
                preset_copy.unset_option("LLAMA_ARG_PORT");
                preset_copy.unset_option("LLAMA_ARG_ALIAS");
                status["preset"] = preset_copy.to_ini();
            }
            if (meta.is_failed() || meta.status == SERVER_MODEL_STATUS_CRASHED) {
                status["exit_code"]  = meta.exit_code;
                status["failed"]     = true;
                status["crash_count"] = meta.crash_count;
                if (meta.last_crash_time > 0) {
                    status["last_crash_time"] = meta.last_crash_time;
                }
                if (meta.auto_restart) {
                    status["auto_restart"] = true;
                    status["max_restarts"] = meta.max_restarts;
                }
            }
            // Phase 5, P2-7 -- the "27 raw GGUF filenames" picker. Read from
            // the artifact's own GGUF KV section and the operator's own preset,
            // never from the filename. `kind` is what a client filters on;
            // `capabilities` is the OAI-compatible spelling of the same answer;
            // `kind_reason` exists so a UI that hides a row can say why.
            status["default"] = (meta.name == models.default_model());
            const router_model_kind kind = classify_preset_model(meta.preset);

            json capabilities = json::array();
            if (kind.kind == MODEL_KIND_CHAT) {
                capabilities.push_back("completion");
            } else if (kind.kind == MODEL_KIND_EMBEDDING) {
                capabilities.push_back("embedding");
            }

            json entry {
                {"id",           meta.name},
                {"object",       "model"},       // for OAI-compat
                {"owned_by",     "llama"},   // for OAI-compat
                {"created",      t},             // for OAI-compat
                {"status",       status},
                {"kind",         kind.kind},
                {"kind_reason",  kind.reason},
                {"capabilities", capabilities},
            };
            if (!kind.architecture.empty()) {
                entry["architecture"] = kind.architecture;
            }
            models_json.push_back(std::move(entry));
        }
        res_ok(res, {
            {"data", models_json},
            {"object", "list"},
        });
        return res;
    };

    this->post_router_models_unload = [this](const server_http_req & req) {
        auto res = std::make_unique<server_http_res>();
        json body = json::parse(req.body);
        std::string name = json_value(body, "model", std::string());
        auto model = models.get_meta(name);
        if (!model.has_value()) {
            res_err(res, format_error_response("model is not found", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (!model->is_active()) {
            res_err(res, format_error_response("model is not loaded", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        models.unload(name);
        res_ok(res, {{"success", true}});
        return res;
    };

    // ========================================================================
    // POST /models/free-vram — Unload all models and wait (synchronous)
    // ========================================================================
    this->post_router_models_free_vram = [this](const server_http_req &) {
        auto res = std::make_unique<server_http_res>();
        auto unloaded = models.unload_all_and_wait();
        json names = json::array();
        for (const auto & name : unloaded) {
            names.push_back(name);
        }
        res_ok(res, {{"unloaded", names}});
        return res;
    };

    // ========================================================================
    // POST /models/restore-vram — Reload previously unloaded models
    // ========================================================================
    this->post_router_models_restore_vram = [this](const server_http_req & req) {
        auto res = std::make_unique<server_http_res>();
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception & e) {
            res_err(res, format_error_response(
                std::string("Invalid JSON: ") + e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto model_names = body.value("models", std::vector<std::string>{});
        if (model_names.empty()) {
            res_err(res, format_error_response("'models' array is required", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        json loaded = json::array();
        json failed = json::array();
        for (const auto & name : model_names) {
            auto meta = models.get_meta(name);
            if (!meta.has_value()) {
                failed.push_back(name);
                continue;
            }
            if (meta->is_active()) {
                loaded.push_back(name); // already loaded
                continue;
            }
            models.load(name);
            models.wait_until_loaded(name);
            auto after = models.get_meta(name);
            if (after.has_value() && after->status == SERVER_MODEL_STATUS_LOADED) {
                loaded.push_back(name);
            } else {
                failed.push_back(name);
            }
        }
        res_ok(res, {{"loaded", loaded}, {"failed", failed}});
        return res;
    };

    // ========================================================================
    // GET /v1/models/presets — List all model presets
    // ========================================================================
    this->get_presets = [this](const server_http_req &) {
        auto res = std::make_unique<server_http_res>();
        json presets_json = json::array();
        auto all_models = models.get_all_meta();
        for (const auto & meta : all_models) {
            json preset_json = {
                {"name",   meta.name},
                {"status", server_model_status_to_string(meta.status)},
            };
            // Include preset settings as key-value pairs
            json settings = json::object();
            for (const auto & [opt, value] : meta.preset.options) {
                std::string key = opt.args.back();
                // Strip leading dashes
                while (!key.empty() && key[0] == '-') {
                    key.erase(key.begin());
                }
                settings[key] = value;
            }
            preset_json["settings"] = settings;
            presets_json.push_back(preset_json);
        }
        res_ok(res, {
            {"object", "list"},
            {"data",   presets_json},
        });
        return res;
    };

    // ========================================================================
    // PUT /v1/models/presets — Add or update a model preset
    // ========================================================================
    this->put_preset = [this](const server_http_req & req) {
        auto res = std::make_unique<server_http_res>();
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception & e) {
            res_err(res, format_error_response(
                std::string("Invalid JSON: ") + e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        std::string name = json_value(body, "name", std::string());
        if (name.empty()) {
            res_err(res, format_error_response("'name' is required", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        // Build preset from settings
        json settings = body.value("settings", json::object());
        if (settings.empty()) {
            res_err(res, format_error_response("'settings' is required", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        // Construct a preset context to validate keys
        common_preset_context ctx(LLAMA_EXAMPLE_SERVER);
        common_preset preset;
        preset.name = name;

        for (auto & [key, value] : settings.items()) {
            std::string val_str = value.is_string() ? value.get<std::string>() : value.dump();
            try {
                preset.set_option(ctx, key, val_str);
            } catch (...) {
                // set_option expects env var keys, but we accept INI-style keys too
                // Try as INI key (the key_to_opt mapping uses the env var name)
                bool found = false;
                for (const auto & [env_name, opt] : ctx.key_to_opt) {
                    // Match against the CLI arg name (without dashes)
                    for (const auto & arg : opt.args) {
                        std::string clean_arg = arg;
                        while (!clean_arg.empty() && clean_arg[0] == '-') {
                            clean_arg.erase(clean_arg.begin());
                        }
                        if (clean_arg == key) {
                            preset.options[opt] = val_str;
                            found = true;
                            break;
                        }
                    }
                    if (found) break;
                }
                if (!found) {
                    res_err(res, format_error_response(
                        "Unknown setting: '" + key + "'", ERROR_TYPE_INVALID_REQUEST));
                    return res;
                }
            }
        }

        try {
            models.add_or_update_preset(name, preset);

            // Persist to INI file if configured
            const std::string & ini_path = models.get_presets_ini_path();
            if (!ini_path.empty()) {
                models.write_presets_ini(ini_path);
            }
        } catch (const std::exception & e) {
            res_err(res, format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        res_ok(res, {{"success", true}, {"name", name}});
        return res;
    };

    // ========================================================================
    // DELETE /v1/models/presets/:name — Remove a model preset
    // ========================================================================
    this->delete_preset = [this](const server_http_req & req) {
        auto res = std::make_unique<server_http_res>();
        std::string name = req.get_param("name");
        if (name.empty()) {
            // Try from body
            try {
                json body = json::parse(req.body);
                name = json_value(body, "name", std::string());
            } catch (...) {}
        }
        if (name.empty()) {
            res_err(res, format_error_response("'name' is required", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        if (!models.remove_preset(name)) {
            res_err(res, format_error_response(
                "Preset '" + name + "' not found", ERROR_TYPE_NOT_FOUND));
            return res;
        }

        // Persist to INI file if configured
        const std::string & ini_path = models.get_presets_ini_path();
        if (!ini_path.empty()) {
            try {
                models.write_presets_ini(ini_path);
            } catch (const std::exception & e) {
                LOG_WRN("failed to update INI file after removing preset: %s\n", e.what());
            }
        }

        res_ok(res, {{"success", true}, {"name", name}});
        return res;
    };

    // ========================================================================
    // Training proxy handlers — proxy fine-tuning requests to child instances
    // ========================================================================

    // POST proxy for training (extracts model from JSON body)
    this->proxy_training_post = [this](const server_http_req & req) {
        std::string method = "POST";
        json body = json::parse(req.body);
        std::string name = json_value(body, "model", std::string());
        bool autoload = is_autoload(params, req);
        auto error_res = std::make_unique<server_http_res>();
        if (!router_validate_model(name, models, autoload, error_res)) {
            return error_res;
        }
        return models.proxy_request(req, method, name, true);
    };

    // GET proxy for training (extracts model from query param — list/get/events)
    this->proxy_training_get = [this](const server_http_req & req) {
        std::string method = "GET";
        std::string name = req.get_param("model");
        bool autoload = is_autoload(params, req);
        auto error_res = std::make_unique<server_http_res>();
        if (!router_validate_model(name, models, autoload, error_res)) {
            return error_res;
        }
        return models.proxy_request(req, method, name, false);
    };

    // POST proxy for per-job training routes (extracts model from query param — cancel/save)
    this->proxy_training_post_by_query = [this](const server_http_req & req) {
        std::string method = "POST";
        std::string name = req.get_param("model");
        bool autoload = is_autoload(params, req);
        auto error_res = std::make_unique<server_http_res>();
        if (!router_validate_model(name, models, autoload, error_res)) {
            return error_res;
        }
        return models.proxy_request(req, method, name, true);
    };
}



//
// server_http_proxy
//

// simple implementation of a pipe
// used for streaming data between threads
template<typename T>
struct pipe_t {
    std::mutex mutex;
    std::condition_variable cv;
    std::queue<T> queue;
    std::atomic<bool> writer_closed{false};
    std::atomic<bool> reader_closed{false};
    void close_write() {
        writer_closed.store(true, std::memory_order_relaxed);
        cv.notify_all();
    }
    void close_read() {
        reader_closed.store(true, std::memory_order_relaxed);
        cv.notify_all();
    }
    bool read(T & output, const std::function<bool()> & should_stop) {
        std::unique_lock<std::mutex> lk(mutex);
        constexpr auto poll_interval = std::chrono::milliseconds(500);
        while (true) {
            if (!queue.empty()) {
                output = std::move(queue.front());
                queue.pop();
                return true;
            }
            if (writer_closed.load()) {
                return false; // clean EOF
            }
            if (should_stop()) {
                close_read(); // signal broken pipe to writer
                return false; // cancelled / reader no longer alive
            }
            cv.wait_for(lk, poll_interval);
        }
    }
    bool write(T && data) {
        std::lock_guard<std::mutex> lk(mutex);
        if (reader_closed.load()) {
            return false; // broken pipe
        }
        queue.push(std::move(data));
        cv.notify_one();
        return true;
    }
};

static std::string to_lower_copy(const std::string & value) {
    std::string lowered(value.size(), '\0');
    std::transform(value.begin(), value.end(), lowered.begin(), [](unsigned char c) { return std::tolower(c); });
    return lowered;
}

static bool should_strip_proxy_header(const std::string & header_name) {
    // Headers that get duplicated when router forwards child responses
    if (header_name == "server" ||
        header_name == "transfer-encoding" ||
        header_name == "content-length" || // quick fix for https://github.com/ggml-org/llama.cpp/issues/17710
        header_name == "keep-alive") {
        return true;
    }

    // Router injects CORS, child also sends them: duplicate
    if (header_name.rfind("access-control-", 0) == 0) {
        return true;
    }

    return false;
}

server_http_proxy::server_http_proxy(
        const std::string & method,
        const std::string & host,
        int port,
        const std::string & path,
        const std::map<std::string, std::string> & headers,
        const std::string & body,
        const std::function<bool()> should_stop,
        int32_t timeout_read,
        int32_t timeout_write
        ) {
    // shared between reader and writer threads
    auto cli  = std::make_shared<httplib::Client>(host, port);
    auto pipe = std::make_shared<pipe_t<msg_t>>();

    // setup Client
    cli->set_connection_timeout(0, 200000); // 200 milliseconds
    cli->set_write_timeout(timeout_read, 0); // reversed for cli (client) vs srv (server)
    cli->set_read_timeout(timeout_write, 0);
    this->status = 500; // to be overwritten upon response
    this->cleanup = [pipe]() {
        pipe->close_read();
        pipe->close_write();
    };

    // wire up the receive end of the pipe
    this->next = [pipe, should_stop](std::string & out) -> bool {
        msg_t msg;
        bool has_next = pipe->read(msg, should_stop);
        if (!msg.data.empty()) {
            out = std::move(msg.data);
        }
        return has_next; // false if EOF or pipe broken
    };

    // wire up the HTTP client
    // note: do NOT capture `this` pointer, as it may be destroyed before the thread ends
    httplib::ResponseHandler response_handler = [pipe, cli](const httplib::Response & response) {
        msg_t msg;
        msg.status = response.status;
        for (const auto & [key, value] : response.headers) {
            const auto lowered = to_lower_copy(key);
            if (should_strip_proxy_header(lowered)) {
                continue;
            }
            if (lowered == "content-type") {
                msg.content_type = value;
                continue;
            }
            msg.headers[key] = value;
        }
        return pipe->write(std::move(msg)); // send headers first
    };
    httplib::ContentReceiverWithProgress content_receiver = [pipe](const char * data, size_t data_length, size_t, size_t) {
        // send data chunks
        // returns false if pipe is closed / broken (signal to stop receiving)
        return pipe->write({{}, 0, std::string(data, data_length), ""});
    };

    // prepare the request to destination server
    httplib::Request req;
    {
        req.method = method;
        req.path = path;
        for (const auto & [key, value] : headers) {
            req.set_header(key, value);
        }
        req.body = body;
        req.response_handler = response_handler;
        req.content_receiver = content_receiver;
    }

    // start the proxy thread
    SRV_DBG("start proxy thread %s %s\n", req.method.c_str(), req.path.c_str());
    this->thread = std::thread([cli, pipe, req]() {
        auto result = cli->send(std::move(req));
        if (result.error() != httplib::Error::Success) {
            auto err_str = httplib::to_string(result.error());
            SRV_ERR("http client error: %s\n", err_str.c_str());
            pipe->write({{}, 500, "", ""}); // header
            pipe->write({{}, 0, "proxy error: " + err_str, ""}); // body
        }
        pipe->close_write(); // signal EOF to reader
        SRV_DBG("%s", "client request thread ended\n");
    });
    this->thread.detach();

    // wait for the first chunk (headers)
    {
        msg_t header;
        if (pipe->read(header, should_stop)) {
            SRV_DBG("%s", "received response headers\n");
            this->status  = header.status;
            this->headers = std::move(header.headers);
            if (!header.content_type.empty()) {
                this->content_type = std::move(header.content_type);
            }
        } else {
            SRV_DBG("%s", "no response headers received (request cancelled?)\n");
        }
    }
}
