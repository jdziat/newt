#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace newt {

// Per-model saved launch configuration (edited in the Launch Configurator modal).
struct model_launch_profile {
    uint32_t ctx_size = 0;         // 0 = auto (fit report default)
    int32_t  n_gpu_layers = -1;    // -1 = auto, 0 = CPU, 999 = all GPU
    int      flash_attn = -1;      // -1 = auto, 0 = off, 1 = on
    int      ple_offload = -1;     // -1 = auto, 0 = off, 1 = on
    std::string spec_mode = "auto";// "auto", "off", "zaya", "mtp", "dflash2", "dflash", "dspark", "eagle3", "ngram"
    int32_t  draft_max = 0;        // 0 = auto
    int32_t  reasoning_budget = -1;// -1 = unrestricted, 0 = off, >0 = token budget
    double   temperature = 0.7;
    std::string host = "127.0.0.1";
    int      port = 8080;

    // Build extra CLI arguments reflecting non-default user overrides.
    std::vector<std::string> to_extra_args(bool for_server = false) const;
};

struct bench_cache_entry {
    double pp_tps = 0.0;
    double tg_tps = 0.0;
    uint64_t file_size = 0;
    std::string timestamp;
};

struct newt_config {
    std::string theme = "emerald";
    std::string sort_mode = "fit"; // "fit", "name", "size", "quant"
    std::string default_host = "127.0.0.1";
    int default_port = 8080;
    uint32_t default_ctx = 0;      // 0 = auto
    bool show_thinking = true;

    std::vector<std::string> extra_dirs;
    std::map<std::string, model_launch_profile> model_profiles;
    std::map<std::string, bench_cache_entry> bench_cache;
};

std::string get_newt_config_path();
newt_config load_config(const std::string & path_override = "");
bool save_config(const newt_config & cfg, const std::string & path_override = "");

} // namespace newt
