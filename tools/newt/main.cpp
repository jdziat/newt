#include "newt-gguf.h"
#include "newt-hardware.h"
#include "newt-models.h"
#include "newt-runner.h"
#include "newt-tui.h"
#include "tui-screen.h"

#include "common.h"

#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct cli_colors {
    std::string reset;
    std::string bold;
    std::string green;
    std::string yellow;
    std::string red;
    std::string cyan;
    std::string muted;
};

cli_colors make_colors() {
    cli_colors c;
    const char * no_color = std::getenv("NO_COLOR");
    if ((no_color == nullptr || no_color[0] == '\0') && tty_can_use_colors()) {
        c.reset  = "\033[0m";
        c.bold   = "\033[1m";
        c.green  = "\033[38;5;78m";
        c.yellow = "\033[38;5;214m";
        c.red    = "\033[38;5;203m";
        c.cyan   = "\033[38;5;44m";
        c.muted  = "\033[38;5;245m";
    }
    return c;
}

std::string verdict_col(const cli_colors & c, newt::fit_verdict v) {
    switch (v) {
        case newt::fit_verdict::FITS_GPU:        return c.green;
        case newt::fit_verdict::PARTIAL_OFFLOAD: return c.yellow;
        case newt::fit_verdict::CPU_ONLY:        return c.cyan;
        case newt::fit_verdict::WONT_FIT:        return c.red;
        case newt::fit_verdict::BROKEN_GGUF:     return c.red;
    }
    return c.muted;
}

void print_usage() {
    const auto c = make_colors();
    std::cout
        << c.bold << c.green << "newt" << c.reset << " — Interactive TUI & Ollama-simple CLI for Newt (llama.cpp)\n\n"
        << c.bold << "USAGE:" << c.reset << "\n"
        << "  newt                            Launch full-screen interactive TUI\n"
        << "  newt ls                         List local GGUFs (Newt, HF cache, Ollama, LM Studio)\n"
        << "  newt run <model> [-- args...]   Chat with a model (auto-pulls aliases & fits to GPU/RAM)\n"
        << "  newt pull <model>               Pull by alias (qwen3, llama3.2, gemma3) or org/repo[:quant]\n"
        << "  newt search [query]             Search Hugging Face GGUFs (or show Starter Catalog)\n"
        << "  newt check <model|path>         Check if a model fits your hardware & inspect GGUF health\n"
        << "  newt repair <path> [options]    Inspect & safely repair a GGUF file (creates .bak)\n"
        << "  newt serve <model> [options]    Start OpenAI-compatible llama-server + WebUI\n"
        << "  newt ps                         Show running Newt-managed servers\n"
        << "  newt stop [pid|--all]           Stop a running server (or all)\n"
        << "  newt bench <model>              Run a quick prompt/generation benchmark\n"
        << "  newt hw                         Show detected GPUs, VRAM, CPU, and RAM\n\n"
        << c.bold << "EXAMPLES:" << c.reset << "\n"
        << "  newt                            # Open interactive TUI\n"
        << "  newt pull qwen3                 # Download Qwen3 8B Q4_K_M\n"
        << "  newt run llama3.2               # Auto-fit and start chatting\n"
        << "  newt check ./model.gguf --exact # Exact VRAM fit + GGUF integrity check\n"
        << "  newt repair ./broken.gguf --chat-template auto\n"
        << "  newt serve qwen3 --port 8080\n";
}

int cmd_hw() {
    const auto c = make_colors();
    const auto hw = newt::detect_hardware(true);
    std::cout << c.bold << "Hardware Summary (" << hw.os_name << " " << hw.arch_name << ")" << c.reset << "\n";
    std::cout << "  CPU:      " << hw.cpu_physical_cores << " physical cores / " << hw.cpu_threads << " logical threads\n";
    std::cout << "  Host RAM: " << newt::format_bytes(hw.host_ram_available) << " free / "
              << newt::format_bytes(hw.host_ram_total) << " total"
              << (hw.unified_memory ? " (Unified Memory)" : "") << "\n";

    bool any_gpu = false;
    for (const auto & d : hw.devices) {
        if (!d.is_gpu) continue;
        any_gpu = true;
        std::cout << "  " << d.type << ":      " << c.green << d.description << c.reset
                  << " — " << newt::format_bytes(d.memory_free) << " free / "
                  << newt::format_bytes(d.memory_total) << " total"
                  << (d.mmap_support ? "" : " [no-mmap/unified]") << "\n";
    }
    if (!any_gpu) {
        std::cout << "  GPU:      " << c.yellow << "None detected (CPU inference mode)" << c.reset << "\n";
    }
    std::cout << "\n" << c.muted
              << "  Newt models dir: " << newt::get_newt_models_dir() << "\n"
              << "  HF cache dir:    " << fs_get_cache_directory() << c.reset << "\n";
    return 0;
}

int cmd_ls(const std::vector<std::string> & extra_dirs) {
    const auto c = make_colors();
    const auto hw = newt::detect_hardware(true);
    const auto models = newt::discover_local_models(hw, extra_dirs, true);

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

int cmd_search(const std::vector<std::string> & args) {
    const auto c = make_colors();
    const auto hw = newt::detect_hardware(true);

    if (args.empty()) {
        std::cout << c.bold << "Newt Starter Catalog (pre-checked against your hardware)" << c.reset << "\n";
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

    // If query looks like a repo id ("org/repo"), list its quantizations with hardware fit badges.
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
    return 0;
}

int cmd_check(const std::vector<std::string> & args) {
    const auto c = make_colors();
    if (args.empty()) {
        std::cerr << "Usage: newt check <model|path> [--ctx N] [--exact] [--scan-weights]\n";
        return 1;
    }
    const std::string query = args[0];
    uint32_t ctx = 4096;
    bool exact = false;
    bool scan_weights = false;
    for (size_t i = 1; i < args.size(); ++i) {
        if ((args[i] == "--ctx" || args[i] == "-c") && i + 1 < args.size()) {
            ctx = static_cast<uint32_t>(std::stoul(args[++i]));
        } else if (args[i] == "--exact") {
            exact = true;
        } else if (args[i] == "--scan-weights") {
            scan_weights = true;
        }
    }

    const auto hw = newt::detect_hardware(true);
    const auto models = newt::discover_local_models(hw, {}, true);
    newt::local_model m;
    if (!newt::find_local_model(query, models, hw, m)) {
        std::cerr << c.red << "Model not found locally: " << query << c.reset << "\n";
        return 1;
    }

    const auto info = scan_weights ? newt::inspect_gguf(m.path, true) : m.info;
    const uint32_t use_ctx = (ctx != 4096) ? ctx : m.fit.context_length;
    const auto fit = newt::check_model_fit(info, hw, use_ctx, exact, m.mtp_draft_path, m.mtp_draft_bytes);

    std::cout << c.bold << "Model:     " << c.reset << m.name << "\n"
              << c.bold << "Path:      " << c.reset << m.path << "\n";
    if (!m.mtp_draft_path.empty()) {
        std::cout << c.bold << "MTP Draft: " << c.reset << m.mtp_draft_path << "\n";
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
              << "  Shards:    " << info.shard_paths.size() << "/" << info.split_count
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
    const auto models = newt::discover_local_models(hw, {}, true);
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
            m.mmproj_path = pr.mmproj_path;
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
        } else if ((args[i] == "--port" || args[i] == "-p") && i + 1 < args.size()) {
            port = std::stoi(args[++i]);
        } else if (args[i] == "--fg" || args[i] == "--foreground") {
            fg = true;
        } else if (args[i] != "--") {
            extra.push_back(args[i]);
        }
    }

    const auto hw = newt::detect_hardware(true);
    const auto models = newt::discover_local_models(hw, {}, true);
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

int cmd_ps() {
    const auto c = make_colors();
    const auto servers = newt::list_servers(true);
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
    int64_t pid = 0;
    if (!args.empty() && args[0] != "--all" && args[0] != "-a") {
        try {
            pid = std::stoll(args[0]);
        } catch (...) {
            std::cerr << "Usage: newt stop [pid | --all]\n";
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
    const auto models = newt::discover_local_models(hw, {}, true);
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
        std::cout << "newt (llama.cpp build " << LLAMA_BUILD_NUMBER << " " << LLAMA_COMMIT << ")\n";
        return 0;
    }
    if (cmd == "ls" || cmd == "list") {
        return cmd_ls(rest);
    }
    if (cmd == "hw" || cmd == "info") {
        return cmd_hw();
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
        return cmd_ps();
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
