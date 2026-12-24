#include "newt-config.h"
#include "newt-models.h"

#include "common.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace newt {

std::vector<std::string> model_launch_profile::to_extra_args(bool for_server) const {
    std::vector<std::string> args;
    if (ctx_size > 0) {
        args.push_back("-c");
        args.push_back(std::to_string(ctx_size));
    }
    if (n_gpu_layers >= 0) {
        args.push_back("-ngl");
        args.push_back(std::to_string(n_gpu_layers));
    }
    if (flash_attn == 0) {
        args.push_back("-fa");
        args.push_back("off");
    } else if (flash_attn == 1) {
        args.push_back("-fa");
        args.push_back("on");
    }
    if (ple_offload == 1) {
        args.push_back("-ot");
        args.push_back("per_layer_token_embd.weight=CPU");
    }
    if (spec_mode == "off") {
        args.push_back("--spec-type");
        args.push_back("none");
    } else if (spec_mode == "zaya") {
        args.push_back("--spec-type");
        args.push_back("auto");
        args.push_back("--spec-draft-n-max");
        args.push_back(std::to_string(draft_max > 0 ? draft_max : 7));
        args.push_back("--spec-draft-p-min");
        args.push_back("0");
    } else if (spec_mode == "mtp") {
        if (draft_max > 0) {
            args.push_back("--spec-draft-n-max");
            args.push_back(std::to_string(draft_max));
        }
    } else if (spec_mode == "dflash2" || spec_mode == "dflash" ||
               spec_mode == "dspark" || spec_mode == "eagle3") {
        args.push_back("--spec-type");
        args.push_back("draft-" + spec_mode);
        if (draft_max > 0) {
            args.push_back("--spec-draft-n-max");
            args.push_back(std::to_string(draft_max));
        }
    } else if (spec_mode == "ngram") {
        args.push_back("--spec-type");
        args.push_back("ngram-simple");
        args.push_back("--spec-ngram-simple-size-m");
        args.push_back(std::to_string(draft_max > 0 ? draft_max : 8));
    }
    if (reasoning_budget >= 0) {
        args.push_back("--reasoning-budget");
        args.push_back(std::to_string(reasoning_budget));
    }
    if (!for_server && std::abs(temperature - 0.7) > 0.01) {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2) << temperature;
        args.push_back("--temp");
        args.push_back(oss.str());
    }
    return args;
}

std::string get_newt_config_path() {
    return (fs::path(get_newt_home_dir()) / "config.json").string();
}

newt_config load_config(const std::string & path_override) {
    newt_config cfg;
    const std::string path = path_override.empty() ? get_newt_config_path() : path_override;
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        return cfg;
    }
    try {
        json j = json::parse(ifs);
        cfg.theme         = j.value("theme", cfg.theme);
        cfg.sort_mode     = j.value("sort_mode", cfg.sort_mode);
        cfg.default_host  = j.value("default_host", cfg.default_host);
        cfg.default_port  = j.value("default_port", cfg.default_port);
        cfg.default_ctx   = j.value("default_ctx", cfg.default_ctx);
        cfg.show_thinking = j.value("show_thinking", cfg.show_thinking);

        if (j.contains("extra_dirs") && j["extra_dirs"].is_array()) {
            for (const auto & d : j["extra_dirs"]) {
                if (d.is_string()) {
                    const std::string s = d.get<std::string>();
                    if (!s.empty() && std::find(cfg.extra_dirs.begin(), cfg.extra_dirs.end(), s) == cfg.extra_dirs.end()) {
                        cfg.extra_dirs.push_back(s);
                    }
                }
            }
        }

        if (j.contains("model_profiles") && j["model_profiles"].is_object()) {
            for (auto it = j["model_profiles"].begin(); it != j["model_profiles"].end(); ++it) {
                if (!it.value().is_object()) continue;
                const auto & o = it.value();
                model_launch_profile p;
                p.ctx_size         = o.value("ctx_size", p.ctx_size);
                p.n_gpu_layers     = o.value("n_gpu_layers", p.n_gpu_layers);
                p.flash_attn       = o.value("flash_attn", p.flash_attn);
                p.ple_offload      = o.value("ple_offload", p.ple_offload);
                p.spec_mode        = o.value("spec_mode", p.spec_mode);
                p.draft_max        = o.value("draft_max", p.draft_max);
                p.reasoning_budget = o.value("reasoning_budget", p.reasoning_budget);
                p.temperature      = o.value("temperature", p.temperature);
                p.host             = o.value("host", p.host);
                p.port             = o.value("port", p.port);
                cfg.model_profiles[it.key()] = std::move(p);
            }
        }

        if (j.contains("bench_cache") && j["bench_cache"].is_object()) {
            for (auto it = j["bench_cache"].begin(); it != j["bench_cache"].end(); ++it) {
                if (!it.value().is_object()) continue;
                const auto & o = it.value();
                bench_cache_entry b;
                b.pp_tps    = o.value("pp_tps", 0.0);
                b.tg_tps    = o.value("tg_tps", 0.0);
                b.file_size = o.value("file_size", static_cast<uint64_t>(0));
                b.timestamp = o.value("timestamp", "");
                cfg.bench_cache[it.key()] = std::move(b);
            }
        }
    } catch (...) {
        // Ignore corrupted config; return defaults cleanly.
    }
    return cfg;
}

bool save_config(const newt_config & cfg, const std::string & path_override) {
    const std::string path = path_override.empty() ? get_newt_config_path() : path_override;
    const fs::path parent = fs::path(path).parent_path();
    if (!parent.empty()) {
        std::error_code ec;
        fs::create_directories(parent, ec);
    }

    json j;
    j["theme"]         = cfg.theme;
    j["sort_mode"]     = cfg.sort_mode;
    j["default_host"]  = cfg.default_host;
    j["default_port"]  = cfg.default_port;
    j["default_ctx"]   = cfg.default_ctx;
    j["show_thinking"] = cfg.show_thinking;
    j["extra_dirs"]    = cfg.extra_dirs;

    json profiles = json::object();
    for (const auto & [k, p] : cfg.model_profiles) {
        profiles[k] = {
            { "ctx_size",         p.ctx_size },
            { "n_gpu_layers",     p.n_gpu_layers },
            { "flash_attn",       p.flash_attn },
            { "ple_offload",      p.ple_offload },
            { "spec_mode",        p.spec_mode },
            { "draft_max",        p.draft_max },
            { "reasoning_budget", p.reasoning_budget },
            { "temperature",      p.temperature },
            { "host",             p.host },
            { "port",             p.port },
        };
    }
    j["model_profiles"] = std::move(profiles);

    json cache = json::object();
    for (const auto & [k, b] : cfg.bench_cache) {
        cache[k] = {
            { "pp_tps",    b.pp_tps },
            { "tg_tps",    b.tg_tps },
            { "file_size", b.file_size },
            { "timestamp", b.timestamp },
        };
    }
    j["bench_cache"] = std::move(cache);

    static std::atomic<uint64_t> tmp_seq{ 0 };
    const uint64_t seq = tmp_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string payload = j.dump(2) + "\n";
#if defined(_WIN32)
    const std::string tmp_path = path + "." + std::to_string(GetCurrentProcessId()) + "." + std::to_string(seq) + ".tmp";
#else
    const std::string tmp_path = path + "." + std::to_string(static_cast<long long>(getpid())) + "." + std::to_string(seq) + ".tmp";
#endif

#if defined(_WIN32)
    const std::wstring w_tmp = fs::path(tmp_path).wstring();
    const std::wstring w_dst = fs::path(path).wstring();
    if (w_tmp.empty() || w_dst.empty()) {
        return false;
    }
    HANDLE h = CreateFileW(w_tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return false;
    }
    size_t written_total = 0;
    bool write_ok = true;
    while (written_total < payload.size()) {
        DWORD chunk = static_cast<DWORD>(std::min<size_t>(payload.size() - written_total, 1u << 20));
        DWORD nwritten = 0;
        if (!WriteFile(h, payload.data() + written_total, chunk, &nwritten, nullptr) || nwritten == 0) {
            write_ok = false;
            break;
        }
        written_total += nwritten;
    }
    const bool flush_ok = write_ok && (FlushFileBuffers(h) != 0);
    CloseHandle(h);
    if (!flush_ok) {
        DeleteFileW(w_tmp.c_str());
        return false;
    }
    if (!MoveFileExW(w_tmp.c_str(), w_dst.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        DeleteFileW(w_tmp.c_str());
        return false;
    }
    return true;
#else
    const int fd = open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
    if (fd < 0) {
        return false;
    }
    size_t written_total = 0;
    bool write_ok = true;
    while (written_total < payload.size()) {
        const ssize_t n = write(fd, payload.data() + written_total, payload.size() - written_total);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            write_ok = false;
            break;
        }
        written_total += static_cast<size_t>(n);
    }
    const bool sync_ok = write_ok && (fsync(fd) == 0);
    const bool close_ok = (close(fd) == 0);
    if (!sync_ok || !close_ok) {
        std::error_code rm_ec;
        fs::remove(tmp_path, rm_ec);
        return false;
    }
    std::error_code ec;
    fs::rename(tmp_path, path, ec);
    if (ec) {
        std::error_code rm_ec;
        fs::remove(tmp_path, rm_ec);
        return false;
    }
    return true;
#endif
}

} // namespace newt
