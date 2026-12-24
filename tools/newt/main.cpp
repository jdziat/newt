#include "newt-config.h"
#include "newt-gguf.h"
#include "newt-hardware.h"
#include "newt-models.h"
#include "newt-runner.h"
#include "newt-tui.h"
#include "tui-screen.h"

#include "build-info.h"
#include "common.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

bool parse_int64_strict(const std::string & s, int64_t min_v, int64_t max_v, int64_t & out) {
    if (s.empty()) {
        return false;
    }
    int64_t val = 0;
    const char * begin = s.data();
    const char * end = s.data() + s.size();
    const auto res = std::from_chars(begin, end, val);
    if (res.ec != std::errc{} || res.ptr != end || val < min_v || val > max_v) {
        return false;
    }
    out = val;
    return true;
}

struct cli_colors {
    std::string reset;
    std::string bold;
    std::string dim;
    std::string accent;
    std::string green;
    std::string yellow;
    std::string red;
    std::string cyan;
    std::string purple;
    std::string muted;
};

cli_colors make_colors() {
    cli_colors c;
    const auto depth = tty_can_use_colors() ? newt::detect_color_depth() : newt::color_depth::NONE;
    if (depth != newt::color_depth::NONE) {
        const auto cfg = newt::load_config();
        const auto pal = newt::make_palette(newt::parse_theme_id(cfg.theme));
        c.reset  = "\033[0m";
        c.bold   = "\033[1m";
        c.dim    = "\033[2m";
        c.accent = newt::ansi_fg(pal.accent_hi, depth);
        c.green  = newt::ansi_fg(pal.ok, depth);
        c.yellow = newt::ansi_fg(pal.warn, depth);
        c.red    = newt::ansi_fg(pal.err, depth);
        c.cyan   = newt::ansi_fg(pal.info, depth);
        c.purple = newt::ansi_fg(pal.purple, depth);
        c.muted  = newt::ansi_fg(pal.fg_muted, depth);
    }
    return c;
}

std::string verdict_col(const cli_colors & c, newt::fit_verdict v) {
    switch (v) {
        case newt::fit_verdict::FITS_GPU:        return c.green;
        case newt::fit_verdict::PARTIAL_OFFLOAD: return c.yellow;
        case newt::fit_verdict::CPU_ONLY:        return c.cyan;
        case newt::fit_verdict::WONT_FIT:
        case newt::fit_verdict::BROKEN_GGUF:     return c.red;
    }
    return c.muted;
}

bool has_flag(const std::vector<std::string> & args, const std::string & f) {
    return std::find(args.begin(), args.end(), f) != args.end();
}

std::vector<std::string> merge_extra_dirs(const std::vector<std::string> & cli_dirs) {
    auto cfg = newt::load_config();
    std::vector<std::string> out = cfg.extra_dirs;
    for (const auto & d : cli_dirs) {
        if (!d.empty() && d[0] != '-' && std::find(out.begin(), out.end(), d) == out.end()) {
            out.push_back(d);
        }
    }
    return out;
}

void print_usage() {
    const auto c = make_colors();
    std::cout
        << c.bold << c.accent << "◆ newt" << c.reset << " — World-Class TUI & Ollama-Simple CLI for Newt (llama.cpp)\n\n"
        << c.bold << "USAGE:" << c.reset << "\n"
        << "  newt                              Launch full-screen interactive 5-tab TUI\n"
        << "  newt ls [dirs...] [--json]        List local GGUFs (Newt, HF cache, Ollama, LM Studio)\n"
        << "  newt run <model> [-- args...]     Chat with a model (auto-pulls aliases & fits GPU/RAM)\n"
        << "  newt pull <model>                 Pull by alias (qwen3, llama3.2) or org/repo[:quant]\n"
        << "  newt rm <model> [--yes]           Safely remove a local model (and split shards)\n"
        << "  newt search [query]               Search Hugging Face GGUFs (or show Starter Catalog)\n"
        << "  newt check <model|path> [opts]    Check hardware fit & GGUF health (--exact --scan-weights --json)\n"
        << "  newt repair <path> [opts]         Inspect & safely repair a GGUF file (creates .bak)\n"
        << "  newt serve <model> [opts]         Start OpenAI-compatible llama-server + WebUI\n"
        << "  newt ps [--json]                  Show running Newt-managed servers\n"
        << "  newt stop <pid|--all>             Stop a running server (or all)\n"
        << "  newt bench <model>                Run a quick prompt/generation benchmark\n"
        << "  newt hw [--json]                  Show detected GPUs, VRAM, CPU, and RAM\n"
        << "  newt doctor [--json]              Run full environment, backend & model diagnostics\n"
        << "  newt theme [name]                 View or set TUI theme (emerald|midnight|amber|mono)\n\n"
        << c.bold << "EXAMPLES:" << c.reset << "\n"
        << "  newt                              # Open interactive TUI (Ctrl+K for Command Palette)\n"
        << "  newt pull qwen3                   # Download Qwen3 8B Q4_K_M\n"
        << "  newt run llama3.2                 # Auto-fit and start chatting\n"
        << "  newt check ./model.gguf --exact   # Exact VRAM fit + GGUF integrity check\n"
        << "  newt repair ./broken.gguf --chat-template auto\n"
        << "  newt doctor                       # Verify binaries, GPUs, folders, and servers\n";
}

int cmd_hw(const std::vector<std::string> & args) {
    const auto hw = newt::detect_hardware(true);
    if (has_flag(args, "--json")) {
        json j;
        j["os"] = hw.os_name;
        j["arch"] = hw.arch_name;
        j["cpu_physical_cores"] = hw.cpu_physical_cores;
        j["cpu_threads"] = hw.cpu_threads;
        j["host_ram_total"] = hw.host_ram_total;
        j["host_ram_available"] = hw.host_ram_available;
        j["total_vram"] = hw.total_vram;
        j["free_vram"] = hw.free_vram;
        j["unified_memory"] = hw.unified_memory;
        j["backend_summary"] = hw.backend_summary;
        j["devices"] = json::array();
        for (const auto & d : hw.devices) {
            j["devices"].push_back({
                { "name", d.name },
                { "description", d.description },
                { "type", d.type },
                { "is_gpu", d.is_gpu },
                { "memory_total", d.memory_total },
                { "memory_free", d.memory_free },
                { "mmap_support", d.mmap_support },
            });
        }
        std::cout << j.dump(2) << "\n";
        return 0;
    }

    const auto c = make_colors();
    std::cout << c.bold << c.accent << "◆ Hardware Summary" << c.reset << " (" << hw.os_name << " " << hw.arch_name << ")\n";
    std::cout << "  CPU:      " << hw.cpu_physical_cores << " physical cores / " << hw.cpu_threads << " logical threads\n";

    const uint64_t ram_used = hw.host_ram_total > hw.host_ram_available ? (hw.host_ram_total - hw.host_ram_available) : 0;
    const double ram_ratio = hw.host_ram_total > 0 ? static_cast<double>(ram_used) / static_cast<double>(hw.host_ram_total) : 0.0;
    std::cout << "  Host RAM: " << c.cyan << newt::make_subcell_bar(ram_ratio, 18) << c.reset << " "
              << newt::format_bytes(hw.host_ram_available) << " free / "
              << newt::format_bytes(hw.host_ram_total) << " total"
              << (hw.unified_memory ? " (Unified Memory)" : "") << "\n";

    bool any_gpu = false;
    for (const auto & d : hw.devices) {
        if (!d.is_gpu) continue;
        any_gpu = true;
        const uint64_t used = d.memory_total > d.memory_free ? (d.memory_total - d.memory_free) : 0;
        const double ratio = d.memory_total > 0 ? static_cast<double>(used) / static_cast<double>(d.memory_total) : 0.0;
        std::cout << "  " << d.type << ":      " << c.green << d.description << c.reset << "\n"
                  << "            " << (ratio > 0.85 ? c.red : c.green) << newt::make_subcell_bar(ratio, 18) << c.reset << " "
                  << newt::format_bytes(d.memory_free) << " free / "
                  << newt::format_bytes(d.memory_total) << " total"
                  << (d.mmap_support ? "" : " [no-mmap/unified]") << "\n";
    }
    if (!any_gpu) {
        std::cout << "  GPU:      " << c.yellow << "None detected (CPU inference mode)" << c.reset << "\n";
    }
    std::cout << "\n" << c.muted
              << "  Newt models dir: " << newt::get_newt_models_dir() << "\n"
              << "  Newt config:     " << newt::get_newt_config_path() << "\n"
              << "  HF cache dir:    " << fs_get_cache_directory() << c.reset << "\n";
    return 0;
}

int cmd_doctor(const std::string & argv0, const std::vector<std::string> & args) {
    const auto hw = newt::detect_hardware(true);
    const auto cfg = newt::load_config();
    const auto models = newt::discover_local_models(hw, cfg.extra_dirs, true);
    const auto servers = newt::list_servers(true);

    const std::string bin_cli    = newt::find_sibling_binary(argv0, "llama-cli");
    const std::string bin_srv    = newt::find_sibling_binary(argv0, "llama-server");
    const std::string bin_bench  = newt::find_sibling_binary(argv0, "llama-bench");
    const std::string bin_split  = newt::find_sibling_binary(argv0, "llama-gguf-split");

    size_t healthy_models = 0, warn_models = 0, broken_models = 0;
    for (const auto & m : models) {
        if (!m.info.valid()) ++broken_models;
        else if (m.info.has_warnings()) ++warn_models;
        else ++healthy_models;
    }

    if (has_flag(args, "--json")) {
        json j;
        j["os"] = hw.os_name;
        j["arch"] = hw.arch_name;
        j["has_gpu"] = hw.has_gpu();
        j["backend_summary"] = hw.backend_summary;
        j["theme"] = cfg.theme;
        j["binaries"] = {
            { "llama-cli", bin_cli },
            { "llama-server", bin_srv },
            { "llama-bench", bin_bench },
            { "llama-gguf-split", bin_split },
        };
        j["models"] = {
            { "total", models.size() },
            { "healthy", healthy_models },
            { "warnings", warn_models },
            { "broken", broken_models },
        };
        j["servers_running"] = servers.size();
        j["config_path"] = newt::get_newt_config_path();
        j["models_dir"] = newt::get_newt_models_dir();
        std::cout << j.dump(2) << "\n";
        return (bin_cli.empty() && bin_srv.empty()) ? 1 : 0;
    }

    const auto c = make_colors();
    auto check_row = [&](bool ok, bool warn, const std::string & name, const std::string & detail) {
        const std::string mark = ok ? (c.green + "✓") : (warn ? (c.yellow + "⚠") : (c.red + "✗"));
        std::cout << "  " << mark << c.reset << " " << newt::utf8_pad(name, 20) << " " << detail << "\n";
    };

    std::cout << c.bold << c.accent << "◆ Newt Doctor" << c.reset << " — System & Model Diagnostics\n\n";
    std::cout << c.bold << "Binaries:" << c.reset << "\n";
    check_row(!bin_cli.empty(),   false, "llama-cli",        bin_cli.empty()   ? "Not found next to newt or in PATH" : bin_cli);
    check_row(!bin_srv.empty(),   false, "llama-server",     bin_srv.empty()   ? "Not found next to newt or in PATH" : bin_srv);
    check_row(!bin_bench.empty(), true,  "llama-bench",      bin_bench.empty() ? "Optional (needed for `newt bench`)" : bin_bench);
    check_row(!bin_split.empty(), true,  "llama-gguf-split", bin_split.empty() ? "Optional (needed for shard merge)" : bin_split);

    std::cout << "\n" << c.bold << "Hardware & Acceleration:" << c.reset << "\n";
    check_row(hw.has_gpu(), true, "GPU Backend", hw.has_gpu() ? hw.backend_summary : "No GPU backend detected (CPU mode)");
    check_row(hw.host_ram_available >= (2ULL << 30), true, "Host RAM",
              newt::format_bytes(hw.host_ram_available) + " free / " + newt::format_bytes(hw.host_ram_total) + " total");

    std::cout << "\n" << c.bold << "Library & Servers:" << c.reset << "\n";
    check_row(broken_models == 0, warn_models > 0, "Local Models",
              std::to_string(models.size()) + " total (" + std::to_string(healthy_models) + " healthy, " +
              std::to_string(warn_models) + " warnings, " + std::to_string(broken_models) + " broken)");
    check_row(true, false, "Managed Servers", std::to_string(servers.size()) + " running");
    check_row(true, false, "Config & Theme", newt::get_newt_config_path() + " (" + cfg.theme + ")");
    return (bin_cli.empty() && bin_srv.empty()) ? 1 : 0;
}

int cmd_ls(const std::vector<std::string> & args) {
    const bool as_json = has_flag(args, "--json");
    const auto hw = newt::detect_hardware(true);
    const auto models = newt::discover_local_models(hw, merge_extra_dirs(args), true);

    if (as_json) {
        json arr = json::array();
        for (const auto & m : models) {
            const uint64_t sz = m.info.total_shards_size > 0 ? m.info.total_shards_size : m.info.file_size;
            arr.push_back({
                { "name", m.name },
                { "source", m.source },
                { "path", m.path },
                { "architecture", m.info.architecture },
                { "quant", m.info.quant_label },
                { "size_bytes", sz },
                { "valid", m.info.valid() },
                { "verdict", newt::verdict_label(m.fit.verdict) },
                { "has_zaya_diff", m.info.has_zaya_diff },
                { "mtp_draft_path", m.mtp_draft_path },
                { "draft_type", m.draft_type },
                { "mmproj_path", m.mmproj_path },
                { "mmproj_bytes", m.mmproj_bytes },
            });
        }
        std::cout << arr.dump(2) << "\n";
        return 0;
    }

    const auto c = make_colors();
    if (models.empty()) {
        std::cout << c.yellow << "No local GGUF models found." << c.reset << "\n"
                  << "Try `newt pull llama3.2` or launch `newt` to browse models.\n";
        return 0;
    }

    std::cout << c.bold
              << newt::utf8_pad("MODEL", 38) << " "
              << newt::utf8_pad("SOURCE", 9) << " "
              << newt::utf8_pad("QUANT", 8) << " "
              << newt::utf8_pad("SIZE", 10, true) << " "
              << newt::utf8_pad("FIT", 10, true)
              << c.reset << "\n";

    for (const auto & m : models) {
        const uint64_t sz = m.info.total_shards_size > 0 ? m.info.total_shards_size : m.info.file_size;
        const std::string q = m.info.quant_label.empty() ? "-" : m.info.quant_label;
        std::cout << newt::utf8_pad(m.name, 38) << " "
                  << c.muted << newt::utf8_pad(m.source, 9) << c.reset << " "
                  << newt::utf8_pad(q, 8) << " "
                  << newt::utf8_pad(newt::format_bytes(sz), 10, true) << " "
                  << verdict_col(c, m.fit.verdict) << newt::utf8_pad(newt::verdict_badge(m.fit.verdict), 10, true) << c.reset
                  << "\n";
    }
    return 0;
}

int cmd_rm(const std::vector<std::string> & args) {
    const auto c = make_colors();
    if (args.empty()) {
        std::cerr << "Usage: newt rm <model> [--yes]\n";
        return 1;
    }
    const bool yes = has_flag(args, "--yes") || has_flag(args, "-y");
    const std::string query = args[0];

    const auto hw = newt::detect_hardware(false);
    const auto models = newt::discover_local_models(hw, merge_extra_dirs({}), true);
    newt::local_model m;
    if (!newt::find_local_model(query, models, hw, m)) {
        std::cerr << c.red << "Model not found locally: " << query << c.reset << "\n";
        return 1;
    }

    const uint64_t sz = m.info.total_shards_size > 0 ? m.info.total_shards_size : m.info.file_size;
    if (!yes) {
        std::cout << "Delete " << c.bold << m.name << c.reset << " (" << newt::format_bytes(sz) << ") at " << m.path << "? [y/N] " << std::flush;
        std::string ans;
        if (!std::getline(std::cin, ans) || (ans != "y" && ans != "Y" && ans != "yes")) {
            std::cout << "Cancelled.\n";
            return 0;
        }
    }

    size_t removed = 0;
    uint64_t freed = 0;
    std::string err;
    if (!newt::remove_local_model(m, removed, freed, err)) {
        std::cerr << c.red << "✗ " << err << c.reset << "\n";
        return 1;
    }
    std::cout << c.green << "✓ Removed " << removed << " file(s), freed " << newt::format_bytes(freed) << "." << c.reset << "\n";
    return 0;
}

int cmd_theme(const std::vector<std::string> & args) {
    const auto c = make_colors();
    auto cfg = newt::load_config();
    if (args.empty()) {
        std::cout << "Current theme: " << c.accent << cfg.theme << c.reset << "\n"
                  << "Available: emerald, midnight, amber, mono\n";
        return 0;
    }
    const auto id = newt::parse_theme_id(args[0]);
    cfg.theme = newt::theme_id_name(id);
    if (!newt::save_config(cfg)) {
        std::cerr << c.red << "Failed to save theme to " << newt::get_newt_config_path() << c.reset << "\n";
        return 1;
    }
    std::cout << c.green << "✓ TUI theme set to " << cfg.theme << c.reset << "\n";
    return 0;
}

int cmd_search(const std::vector<std::string> & args) {
    const auto c = make_colors();
    const auto hw = newt::detect_hardware(true);

    if (args.empty()) {
        std::cout << c.bold << c.accent << "◆ Newt Starter Catalog" << c.reset << " (pre-checked against your hardware)\n";
        std::cout << c.muted << "Use `newt pull <alias>` or `newt search <query>` for live Hugging Face search.\n\n" << c.reset;
        std::cout << c.bold
                  << newt::utf8_pad("ALIAS", 16) << " "
                  << newt::utf8_pad("DESCRIPTION", 42) << " "
                  << newt::utf8_pad("Q4_K_M", 9, true) << " "
                  << newt::utf8_pad("FIT", 10, true) << c.reset << "\n";
        for (const auto & e : newt::builtin_catalog()) {
            const auto est = newt::estimate_fit_from_size(e.approx_bytes, hw);
            std::cout << c.cyan << newt::utf8_pad(e.alias, 16) << c.reset << " "
                      << newt::utf8_pad(e.description, 42) << " "
                      << newt::utf8_pad(newt::format_bytes(e.approx_bytes), 9, true) << " "
                      << verdict_col(c, est.verdict) << newt::utf8_pad(newt::verdict_badge(est.verdict), 10, true) << c.reset << "\n";
        }
        return 0;
    }

    std::string query;
    for (size_t i = 0; i < args.size(); ++i) {
        if (i > 0) query += " ";
        query += args[i];
    }

    if (query.find('/') != std::string::npos) {
        std::string err;
        auto files = newt::list_hf_ggufs(query, hw, err);
        if (!err.empty()) {
            std::cerr << c.red << "Error: " << err << c.reset << "\n";
            return 1;
        }
        std::cout << c.bold << "GGUF files in " << query << c.reset << "\n";
        for (const auto & f : files) {
            std::cout << newt::utf8_pad(f.filename, 52) << " "
                      << newt::utf8_pad(f.quant_label, 9) << " "
                      << newt::utf8_pad(newt::format_bytes(f.size_bytes), 10, true) << " "
                      << verdict_col(c, f.fit.verdict) << newt::verdict_badge(f.fit.verdict) << c.reset << "\n";
        }
        return 0;
    }

    std::string err;
    auto results = newt::search_hf_models(query, 20, err);
    if (!err.empty()) {
        std::cerr << c.red << "Error: " << err << c.reset << "\n";
        return 1;
    }
    if (results.empty()) {
        std::cout << "No GGUF repositories found for \"" << query << "\".\n";
        return 0;
    }
    std::cout << c.bold << newt::utf8_pad("REPOSITORY", 56) << " " << newt::utf8_pad("DOWNLOADS", 12, true) << c.reset << "\n";
    for (const auto & r : results) {
        std::cout << newt::utf8_pad(r.repo_id, 56) << " "
                  << std::setw(12) << r.downloads << "\n";
    }
    std::cout << "\n" << c.muted << "Tip: run `newt search <org/repo>` to inspect quant sizes & hardware fit before pulling." << c.reset << "\n";
    return 0;
}

int cmd_pull(const std::vector<std::string> & args) {
    const auto c = make_colors();
    if (args.empty()) {
        std::cerr << "Usage: newt pull <alias | org/repo[:quant]>\n";
        return 1;
    }
    const std::string spec = args[0];
    std::string explicit_file;
    std::string dest_dir;
    for (size_t i = 1; i < args.size(); ++i) {
        if ((args[i] == "--file" || args[i] == "-f") && i + 1 < args.size()) {
            explicit_file = args[++i];
        } else if ((args[i] == "--dir" || args[i] == "-d") && i + 1 < args.size()) {
            dest_dir = args[++i];
        }
    }

    auto res = newt::pull_model(spec, explicit_file, dest_dir, [&](const std::string & msg) {
        std::cout << c.cyan << "→ " << c.reset << msg << "\n" << std::flush;
    });
    if (!res.ok) {
        std::cerr << c.red << "✗ Pull failed: " << res.error << c.reset << "\n";
        return 1;
    }
    std::cout << c.green << "✓ Saved: " << res.local_path << c.reset << "\n";
    if (!res.mmproj_path.empty()) {
        std::cout << c.green << "✓ Vision projector: " << res.mmproj_path << c.reset << "\n";
    }
    if (!res.draft_path.empty()) {
        std::cout << c.green << "✓ Speculative draft"
                  << (res.draft_type.empty() ? "" : (" (" + res.draft_type + ")"))
                  << ": " << res.draft_path << c.reset << "\n";
    }
    return 0;
}

int cmd_check(const std::vector<std::string> & args) {
    const auto c = make_colors();
    if (args.empty()) {
        std::cerr << "Usage: newt check <model|path> [--ctx N] [--exact] [--scan-weights] [--json]\n";
        return 1;
    }
    const std::string query = args[0];
    uint32_t ctx = 0;
    bool ctx_explicit = false;
    bool exact = false;
    bool scan_weights = false;
    bool as_json = false;
    for (size_t i = 1; i < args.size(); ++i) {
        if (args[i] == "--ctx" || args[i] == "-c") {
            if (i + 1 >= args.size()) {
                std::cerr << c.red << "Missing value for " << args[i] << c.reset << "\n";
                return 1;
            }
            int64_t parsed = 0;
            if (!parse_int64_strict(args[++i], 1, std::numeric_limits<uint32_t>::max(), parsed)) {
                std::cerr << c.red << "Invalid context size: " << args[i] << c.reset << "\n";
                return 1;
            }
            ctx = static_cast<uint32_t>(parsed);
            ctx_explicit = true;
        } else if (args[i] == "--exact") {
            exact = true;
        } else if (args[i] == "--scan-weights") {
            scan_weights = true;
        } else if (args[i] == "--json") {
            as_json = true;
        }
    }

    const auto hw = newt::detect_hardware(true);
    const auto models = newt::discover_local_models(hw, merge_extra_dirs({}), true);
    newt::local_model m;
    if (!newt::find_local_model(query, models, hw, m)) {
        std::cerr << c.red << "Model not found locally: " << query << c.reset << "\n";
        return 1;
    }

    const auto info = scan_weights ? newt::inspect_gguf(m.path, true) : m.info;
    const uint32_t use_ctx = ctx_explicit ? ctx : m.fit.context_length;
    const auto fit = newt::check_model_fit(info, hw, use_ctx, exact, m.mtp_draft_path, m.mtp_draft_bytes, m.draft_type, m.mmproj_bytes);

    if (as_json) {
        json j;
        j["name"] = m.name;
        j["path"] = m.path;
        j["valid"] = info.valid();
        j["verdict"] = newt::verdict_label(fit.verdict);
        j["headline"] = fit.headline;
        j["advice"] = fit.advice;
        j["architecture"] = info.architecture;
        j["quant"] = info.quant_label;
        j["param_count"] = info.param_count;
        j["n_layers"] = info.n_layers;
        j["n_tensors"] = info.n_tensors;
        j["n_kv"] = info.n_kv;
        j["context_length"] = fit.context_length;
        j["model_bytes"] = fit.model_bytes;
        j["kv_cache_bytes"] = fit.kv_cache_bytes;
        j["overhead_bytes"] = fit.overhead_bytes;
        j["total_required_bytes"] = fit.total_required_bytes;
        j["mtp_draft_path"] = m.mtp_draft_path;
        j["draft_type"] = m.draft_type;
        j["mmproj_path"] = m.mmproj_path;
        j["mmproj_bytes"] = m.mmproj_bytes;
        j["recommended_args"] = fit.recommended_args;
        j["issues"] = json::array();
        for (const auto & iss : info.issues) {
            j["issues"].push_back({
                { "code", iss.code },
                { "message", iss.message },
                { "suggestion", iss.suggestion },
                { "auto_repairable", iss.auto_repairable },
            });
        }
        std::cout << j.dump(2) << "\n";
        return (fit.verdict == newt::fit_verdict::WONT_FIT || fit.verdict == newt::fit_verdict::BROKEN_GGUF) ? 2 : 0;
    }

    std::cout << c.bold << "Model:     " << c.reset << m.name << "\n"
              << c.bold << "Path:      " << c.reset << m.path << "\n";
    if (!m.mmproj_path.empty()) {
        std::cout << c.bold << "Vision:    " << c.reset << m.mmproj_path;
        if (m.mmproj_bytes > 0) {
            std::cout << " (" << newt::format_bytes(m.mmproj_bytes) << ")";
        }
        std::cout << "\n";
    }
    if (!m.mtp_draft_path.empty()) {
        const std::string dt = m.draft_type.empty() ? "mtp" : m.draft_type;
        std::cout << c.bold << "Draft:     " << c.reset << m.mtp_draft_path
                  << " (" << dt;
        if (m.mtp_draft_bytes > 0) {
            std::cout << ", " << newt::format_bytes(m.mtp_draft_bytes);
        }
        std::cout << ")\n";
    }
    std::cout << c.bold << "Verdict:   " << verdict_col(c, fit.verdict) << newt::verdict_badge(fit.verdict)
              << " — " << fit.headline << c.reset << "\n"
              << "Advice:    " << fit.advice << "\n\n";

    std::cout << c.bold << "GGUF Structure:" << c.reset << "\n"
              << "  Format:    GGUF v" << info.version << (info.big_endian ? " (BIG-ENDIAN)" : " (little-endian)")
              << " · align=" << info.alignment << " · " << info.n_tensors << " tensors · " << info.n_kv << " KVs\n"
              << "  Arch:      " << (info.architecture.empty() ? "(missing)" : info.architecture)
              << " · Quant: " << (info.quant_label.empty() ? "?" : info.quant_label)
              << " · Params: " << (info.param_count > 0 ? newt::format_params(info.param_count) : "?") << "\n"
              << "  Shards:    " << (info.shard_paths.empty() ? 1 : info.shard_paths.size()) << "/" << info.split_count
              << " · Chat template: " << (info.has_chat_template ? "present" : "missing") << "\n\n";

    std::cout << c.bold << "Memory Estimate (ctx=" << fit.context_length << "):" << c.reset << "\n"
              << "  Weights:   " << newt::format_bytes(fit.model_bytes) << "\n"
              << "  KV Cache:  " << newt::format_bytes(fit.kv_cache_bytes) << "\n"
              << "  Overhead:  " << newt::format_bytes(fit.overhead_bytes) << "\n"
              << "  Total:     " << c.bold << newt::format_bytes(fit.total_required_bytes) << c.reset << "\n";
    if (!fit.recommended_args.empty()) {
        std::cout << "  Flags:     " << c.green;
        for (size_t i = 0; i < fit.recommended_args.size(); ++i) {
            if (i > 0) std::cout << " ";
            std::cout << fit.recommended_args[i];
        }
        std::cout << c.reset << "\n";
    }

    if (!info.issues.empty()) {
        std::cout << "\n" << c.bold << "GGUF Diagnostics (" << info.issues.size() << "):" << c.reset << "\n";
        for (const auto & iss : info.issues) {
            std::string col = c.cyan;
            std::string sev = "INFO";
            if (iss.severity == newt::gguf_issue_severity::ERR) {
                col = c.red;
                sev = "ERR ";
            } else if (iss.severity == newt::gguf_issue_severity::WARNING) {
                col = c.yellow;
                sev = "WARN";
            }
            std::cout << "  " << col << "[" << sev << "] " << iss.code << c.reset
                      << (iss.auto_repairable ? " [auto-fix]" : "") << ": " << iss.message << "\n";
            if (!iss.suggestion.empty()) {
                std::cout << "         " << c.muted << "→ " << iss.suggestion << c.reset << "\n";
            }
        }
    }

    return (fit.verdict == newt::fit_verdict::WONT_FIT || fit.verdict == newt::fit_verdict::BROKEN_GGUF) ? 2 : 0;
}

int cmd_repair(const std::vector<std::string> & args) {
    const auto c = make_colors();
    if (args.empty()) {
        std::cerr << "Usage: newt repair <path> [--out <file>] [--no-backup] [--dry-run]\n"
                  << "                          [--chat-template auto|chatml|llama3|gemma|mistral|deepseek|<file>]\n"
                  << "                          [--set key=value] [--remove key]\n";
        return 1;
    }

    const std::string path = args[0];
    newt::gguf_repair_options opts;
    for (size_t i = 1; i < args.size(); ++i) {
        const std::string & a = args[i];
        if ((a == "--out" || a == "-o") && i + 1 < args.size()) {
            opts.output_path = args[++i];
        } else if (a == "--no-backup") {
            opts.create_backup = false;
        } else if (a == "--dry-run") {
            opts.dry_run = true;
        } else if ((a == "--chat-template" || a == "--template") && i + 1 < args.size()) {
            opts.inject_chat_template = true;
            opts.chat_template_spec = args[++i];
        } else if (a == "--set" && i + 1 < args.size()) {
            const std::string kv = args[++i];
            const size_t eq = kv.find('=');
            if (eq != std::string::npos) {
                opts.set_kv_str.push_back({ kv.substr(0, eq), kv.substr(eq + 1) });
            }
        } else if (a == "--remove" && i + 1 < args.size()) {
            opts.remove_keys.push_back(args[++i]);
        }
    }

    auto res = newt::repair_gguf(path, opts);
    if (!res.ok) {
        std::cerr << c.red << "✗ Repair failed: " << res.error << c.reset << "\n";
        return 1;
    }
    if (!res.modified) {
        std::cout << c.green << "✓ GGUF is already clean — no changes needed." << c.reset << "\n";
        return 0;
    }

    std::cout << c.green << (opts.dry_run ? "Dry-run repair plan:" : "✓ Repaired successfully:") << c.reset << "\n";
    for (const auto & act : res.actions) {
        std::cout << "  • " << act << "\n";
    }
    if (!opts.dry_run) {
        std::cout << "  Output: " << res.output_path << "\n";
        if (!res.backup_path.empty()) {
            std::cout << "  Backup: " << res.backup_path << "\n";
        }
    }
    return 0;
}

int cmd_run(const std::string & argv0, const std::vector<std::string> & args) {
    const auto c = make_colors();
    if (args.empty()) {
        std::cerr << "Usage: newt run <model> [-- extra llama-cli args...]\n";
        return 1;
    }

    const std::string query = args[0];
    std::vector<std::string> extra;
    for (size_t i = 1; i < args.size(); ++i) {
        if (args[i] == "--") continue;
        extra.push_back(args[i]);
    }

    const auto hw = newt::detect_hardware(true);
    const auto models = newt::discover_local_models(hw, merge_extra_dirs({}), true);
    newt::local_model m;
    if (!newt::find_local_model(query, models, hw, m)) {
        const std::string resolved = newt::resolve_model_alias(query);
        if (resolved.find('/') != std::string::npos) {
            std::cout << c.cyan << "Model not found locally — pulling " << resolved << "..." << c.reset << "\n";
            auto pr = newt::pull_model(query, "", "", [&](const std::string & msg) {
                std::cout << "  " << msg << "\n";
            });
            if (!pr.ok) {
                std::cerr << c.red << "✗ Pull failed: " << pr.error << c.reset << "\n";
                return 1;
            }
            m = newt::load_local_model_info(pr.local_path, hw, "newt");
            if (!pr.mmproj_path.empty() && m.mmproj_path.empty()) {
                m.mmproj_path = pr.mmproj_path;
            }
            if (!pr.draft_path.empty() && m.mtp_draft_path.empty()) {
                m.mtp_draft_path = pr.draft_path;
                m.draft_type = pr.draft_type;
            }
        } else {
            std::cerr << c.red << "Model not found: " << query << c.reset << "\n"
                      << "Run `newt ls` to see local models or `newt search` to browse the catalog.\n";
            return 1;
        }
    }

    if (!m.info.valid()) {
        std::cerr << c.red << "✗ GGUF has errors — run `newt repair \"" << m.path << "\"` first." << c.reset << "\n";
        return 1;
    }

    std::cout << c.green << "◆ Running " << m.name << c.reset
              << " (" << verdict_col(c, m.fit.verdict) << newt::verdict_badge(m.fit.verdict) << c.reset << ")\n";
    std::string err;
    const int rc = newt::run_chat(argv0, m, m.fit, extra, err);
    if (rc != 0 && !err.empty()) {
        std::cerr << c.red << "Error: " << err << c.reset << "\n";
    }
    return rc;
}

int cmd_serve(const std::string & argv0, const std::vector<std::string> & args) {
    const auto c = make_colors();
    if (args.empty()) {
        std::cerr << "Usage: newt serve <model> [--host 127.0.0.1] [--port 8080] [--fg]\n";
        return 1;
    }

    const std::string query = args[0];
    std::string host = "127.0.0.1";
    int port = 8080;
    bool fg = false;
    std::vector<std::string> extra;
    for (size_t i = 1; i < args.size(); ++i) {
        if (args[i] == "--host" && i + 1 < args.size()) {
            host = args[++i];
        } else if (args[i] == "--port" || args[i] == "-p") {
            if (i + 1 >= args.size()) {
                std::cerr << c.red << "Missing value for " << args[i] << c.reset << "\n";
                return 1;
            }
            int64_t parsed = 0;
            if (!parse_int64_strict(args[++i], 1, 65535, parsed)) {
                std::cerr << c.red << "Invalid port (must be 1..65535): " << args[i] << c.reset << "\n";
                return 1;
            }
            port = static_cast<int>(parsed);
        } else if (args[i] == "--fg" || args[i] == "--foreground") {
            fg = true;
        } else if (args[i] != "--") {
            extra.push_back(args[i]);
        }
    }

    const auto hw = newt::detect_hardware(true);
    const auto models = newt::discover_local_models(hw, merge_extra_dirs({}), true);
    newt::local_model m;
    if (!newt::find_local_model(query, models, hw, m)) {
        std::cerr << c.red << "Model not found locally: " << query << c.reset << "\n";
        return 1;
    }
    if (!m.info.valid()) {
        std::cerr << c.red << "✗ Cannot serve damaged GGUF — run `newt repair` first." << c.reset << "\n";
        return 1;
    }

    newt::server_record rec;
    std::string err;
    if (!newt::start_server(argv0, m, m.fit, host, port, extra, fg, rec, err)) {
        std::cerr << c.red << "✗ Failed to start server: " << err << c.reset << "\n";
        return 1;
    }
    if (!fg) {
        std::cout << c.green << "✓ Server started" << c.reset << "\n"
                  << "  Model:  " << rec.model_name << "\n"
                  << "  PID:    " << rec.pid << "\n"
                  << "  WebUI:  " << rec.url << "\n"
                  << "  API:    " << rec.url << "/v1/chat/completions\n"
                  << "  Logs:   " << rec.log_path << "\n";
    }
    return 0;
}

int cmd_ps(const std::vector<std::string> & args) {
    const auto servers = newt::list_servers(true);
    if (has_flag(args, "--json")) {
        json arr = json::array();
        for (const auto & s : servers) {
            arr.push_back({
                { "pid", s.pid },
                { "model_name", s.model_name },
                { "model_path", s.model_path },
                { "url", s.url },
                { "host", s.host },
                { "port", s.port },
                { "healthy", s.healthy },
                { "started_at", s.started_at },
                { "log_path", s.log_path },
            });
        }
        std::cout << arr.dump(2) << "\n";
        return 0;
    }

    const auto c = make_colors();
    if (servers.empty()) {
        std::cout << c.muted << "No Newt-managed servers running." << c.reset << "\n";
        return 0;
    }
    std::cout << c.bold
              << newt::utf8_pad("PID", 9) << " "
              << newt::utf8_pad("STATUS", 11) << " "
              << newt::utf8_pad("URL", 28) << " "
              << "MODEL" << c.reset << "\n";
    for (const auto & s : servers) {
        std::cout << newt::utf8_pad(std::to_string(s.pid), 9) << " "
                  << (s.healthy ? c.green : c.yellow)
                  << newt::utf8_pad(s.healthy ? "● Ready" : "○ Starting", 11) << c.reset << " "
                  << newt::utf8_pad(s.url, 28) << " "
                  << s.model_name << "\n";
    }
    return 0;
}

int cmd_stop(const std::vector<std::string> & args) {
    const auto c = make_colors();
    if (args.empty()) {
        std::cerr << "Usage: newt stop <pid | --all>\n";
        return 1;
    }
    int64_t pid = 0;
    if (args[0] != "--all" && args[0] != "-a") {
        if (!parse_int64_strict(args[0], 1, std::numeric_limits<int64_t>::max(), pid)) {
            std::cerr << "Usage: newt stop <pid | --all>\n";
            return 1;
        }
    }
    std::string err;
    if (!newt::stop_server(pid, err)) {
        std::cerr << c.red << err << c.reset << "\n";
        return 1;
    }
    std::cout << c.green << (pid > 0 ? ("✓ Stopped server PID " + std::to_string(pid)) : "✓ Stopped all managed servers.") << c.reset << "\n";
    return 0;
}

int cmd_bench(const std::string & argv0, const std::vector<std::string> & args) {
    const auto c = make_colors();
    if (args.empty()) {
        std::cerr << "Usage: newt bench <model>\n";
        return 1;
    }
    const auto hw = newt::detect_hardware(true);
    const auto models = newt::discover_local_models(hw, merge_extra_dirs({}), true);
    newt::local_model m;
    if (!newt::find_local_model(args[0], models, hw, m)) {
        std::cerr << c.red << "Model not found: " << args[0] << c.reset << "\n";
        return 1;
    }
    std::cout << "Benchmarking " << m.name << " (pp128 / tg64)...\n" << std::flush;
    auto br = newt::run_benchmark(argv0, m, m.fit);
    if (!br.ok) {
        std::cerr << c.red << "✗ Benchmark failed: " << br.error << c.reset << "\n";
        return 1;
    }
    std::cout << std::fixed << std::setprecision(1)
              << c.green << "✓ Prompt (pp128): " << br.pp_tps << " tok/s\n"
              << "✓ Decode (tg64):  " << br.tg_tps << " tok/s" << c.reset << "\n";
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    const std::string argv0 = (argc > 0 && argv[0]) ? std::string(argv[0]) : "newt";

    if (argc <= 1) {
        return newt::run_tui(argv0);
    }

    const std::string cmd = argv[1];
    std::vector<std::string> rest;
    for (int i = 2; i < argc; ++i) {
        rest.emplace_back(argv[i]);
    }

    if (cmd == "tui") {
        return newt::run_tui(argv0, rest);
    }
    if (cmd == "-h" || cmd == "--help" || cmd == "help") {
        print_usage();
        return 0;
    }
    if (cmd == "-v" || cmd == "--version" || cmd == "version") {
        std::cout << "newt v1.1.0 (llama.cpp build " << llama_build_number() << " " << llama_commit() << ")\n";
        return 0;
    }
    if (cmd == "ls" || cmd == "list") {
        return cmd_ls(rest);
    }
    if (cmd == "hw" || cmd == "info") {
        return cmd_hw(rest);
    }
    if (cmd == "doctor" || cmd == "diag") {
        return cmd_doctor(argv0, rest);
    }
    if (cmd == "rm" || cmd == "remove" || cmd == "delete") {
        return cmd_rm(rest);
    }
    if (cmd == "theme") {
        return cmd_theme(rest);
    }
    if (cmd == "search" || cmd == "catalog") {
        return cmd_search(rest);
    }
    if (cmd == "pull" || cmd == "download") {
        return cmd_pull(rest);
    }
    if (cmd == "check" || cmd == "fit" || cmd == "inspect") {
        return cmd_check(rest);
    }
    if (cmd == "repair" || cmd == "fix") {
        return cmd_repair(rest);
    }
    if (cmd == "run" || cmd == "chat") {
        return cmd_run(argv0, rest);
    }
    if (cmd == "serve") {
        return cmd_serve(argv0, rest);
    }
    if (cmd == "ps") {
        return cmd_ps(rest);
    }
    if (cmd == "stop") {
        return cmd_stop(rest);
    }
    if (cmd == "bench") {
        return cmd_bench(argv0, rest);
    }

    std::cerr << "Unknown command: " << cmd << "\nRun `newt --help` for usage.\n";
    return 1;
}
