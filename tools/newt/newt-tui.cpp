#include "newt-tui.h"

#include "newt-gguf.h"
#include "newt-runner.h"
#include "tui-screen.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace fs = std::filesystem;

namespace newt {

namespace {

enum class active_tab {
    MODELS = 0,
    DISCOVER = 1,
    INSPECT = 2,
    SERVER_HW = 3,
};

enum class input_mode {
    NONE,
    FILTER_MODELS,
    HF_SEARCH,
    OPEN_GGUF_PATH,
    SET_PORT,
};

std::string to_lower_str(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

std::string format_count(uint64_t n) {
    std::ostringstream oss;
    if (n >= 1000000ULL) {
        oss << std::fixed << std::setprecision(1) << (static_cast<double>(n) / 1e6) << "M";
    } else if (n >= 1000ULL) {
        oss << std::fixed << std::setprecision(1) << (static_cast<double>(n) / 1e3) << "k";
    } else {
        oss << n;
    }
    return oss.str();
}

std::string fit_color(const tui_style & st, fit_verdict v) {
    switch (v) {
        case fit_verdict::FITS_GPU:        return st.green;
        case fit_verdict::PARTIAL_OFFLOAD: return st.yellow;
        case fit_verdict::CPU_ONLY:        return st.cyan;
        case fit_verdict::WONT_FIT:        return st.red;
        case fit_verdict::BROKEN_GGUF:     return st.red;
    }
    return st.muted;
}

struct tui_app {
    std::string argv0;
    std::vector<std::string> extra_dirs;
    tui_screen screen;
    hardware_info hw;
    std::vector<local_model> models;
    std::vector<server_record> servers;

    active_tab tab = active_tab::MODELS;
    input_mode mode = input_mode::NONE;
    std::string input_buf;
    std::string status_msg;
    bool status_is_err = false;
    bool show_help = false;
    bool running = true;

    // Tab 1: Models
    std::string model_filter;
    int model_sel = 0;
    int model_scroll = 0;
    int server_port = 8080;

    // Tab 2: Discover & Pull
    bool discover_in_quants = false;
    bool discover_showing_hf = false;
    std::string hf_query;
    std::vector<hf_model_summary> hf_results;
    std::string quant_repo_id;
    std::vector<hf_gguf_file> quant_files;
    int discover_sel = 0;
    int discover_scroll = 0;
    int quant_sel = 0;
    int quant_scroll = 0;

    // Tab 3: Inspect & Repair
    std::string inspect_path;
    gguf_inspection inspect_data;
    bool inspect_loaded = false;
    int inspect_issue_scroll = 0;

    // Tab 4: Server & Hardware
    int server_sel = 0;

    void set_status(const std::string & msg, bool is_err = false) {
        status_msg = msg;
        status_is_err = is_err;
    }

    void refresh_models() {
        models = discover_local_models(hw, extra_dirs, true);
        if (model_sel >= static_cast<int>(models.size())) {
            model_sel = std::max(0, static_cast<int>(models.size()) - 1);
        }
        if (!inspect_loaded && !models.empty()) {
            load_inspector(models[static_cast<size_t>(model_sel)].path, false);
        }
    }

    void refresh_servers() {
        servers = list_servers(true);
        if (server_sel >= static_cast<int>(servers.size())) {
            server_sel = std::max(0, static_cast<int>(servers.size()) - 1);
        }
    }

    void load_inspector(const std::string & path, bool scan_weights) {
        inspect_path = path;
        inspect_data = inspect_gguf(path, scan_weights);
        inspect_loaded = true;
        inspect_issue_scroll = 0;
    }

    std::vector<int> filtered_model_indices() const {
        std::vector<int> idx;
        const std::string f = to_lower_str(model_filter);
        for (size_t i = 0; i < models.size(); ++i) {
            if (f.empty() ||
                to_lower_str(models[i].name).find(f) != std::string::npos ||
                to_lower_str(models[i].info.architecture).find(f) != std::string::npos ||
                to_lower_str(models[i].info.quant_label).find(f) != std::string::npos ||
                to_lower_str(models[i].source).find(f) != std::string::npos) {
                idx.push_back(static_cast<int>(i));
            }
        }
        return idx;
    }

    const local_model * selected_model() const {
        auto idx = filtered_model_indices();
        if (idx.empty()) {
            return nullptr;
        }
        const int clamped = std::max(0, std::min(model_sel, static_cast<int>(idx.size()) - 1));
        return &models[static_cast<size_t>(idx[static_cast<size_t>(clamped)])];
    }

    local_model * selected_model_mut() {
        auto idx = filtered_model_indices();
        if (idx.empty()) {
            return nullptr;
        }
        const int clamped = std::max(0, std::min(model_sel, static_cast<int>(idx.size()) - 1));
        return &models[static_cast<size_t>(idx[static_cast<size_t>(clamped)])];
    }

    void pause_for_enter() {
        std::cout << "\nPress Enter to return to Newt TUI..." << std::flush;
        std::string dummy;
        std::getline(std::cin, dummy);
    }

    // --- Actions ---
    void action_chat() {
        const local_model * m = selected_model();
        if (!m) {
            set_status("No model selected.", true);
            return;
        }
        if (!m->info.valid()) {
            set_status("Model GGUF has errors — press [i] to Inspect & Repair first.", true);
            return;
        }
        screen.suspend();
        std::cout << "\nStarting Newt Chat with " << m->name << " (" << verdict_label(m->fit.verdict) << ")...\n";
        std::string err;
        const int rc = run_chat(argv0, *m, m->fit, {}, err);
        if (rc != 0 && !err.empty()) {
            std::cerr << "Error: " << err << "\n";
            pause_for_enter();
        }
        screen.resume();
        if (err.empty()) {
            set_status("Chat session ended.");
        } else {
            set_status(err, true);
        }
    }

    void action_serve() {
        const local_model * m = selected_model();
        if (!m) {
            set_status("No model selected.", true);
            return;
        }
        if (!m->info.valid()) {
            set_status("Cannot serve broken GGUF — press [i] to repair first.", true);
            return;
        }
        // Pick an unused port starting at server_port
        int port = server_port;
        for (const auto & s : servers) {
            if (s.port == port) {
                port++;
            }
        }
        server_record rec;
        std::string err;
        if (start_server(argv0, *m, m->fit, "127.0.0.1", port, {}, false, rec, err)) {
            refresh_servers();
            set_status("Started server for " + m->name + " at " + rec.url + " (PID " + std::to_string(rec.pid) + ")");
        } else {
            set_status("Failed to start server: " + err, true);
        }
    }

    void action_exact_fit() {
        local_model * m = selected_model_mut();
        if (!m) {
            return;
        }
        set_status("Running exact llama_params_fit() on " + m->name + "...");
        render();
        m->fit = check_model_fit(m->info, hw, 4096, true);
        if (m->fit.used_llama_fit) {
            set_status("Exact fit complete: -ngl " + std::to_string(m->fit.n_gpu_layers)
                       + " -c " + std::to_string(m->fit.context_length));
        } else {
            set_status("Heuristic fit active (" + verdict_label(m->fit.verdict) + ").");
        }
    }

    void action_bench() {
        const local_model * m = selected_model();
        if (!m || !m->info.valid()) {
            set_status("Select a valid model to benchmark.", true);
            return;
        }
        set_status("Running quick benchmark (pp128 / tg64) on " + m->name + "...");
        render();
        bench_result br = run_benchmark(argv0, *m, m->fit);
        if (br.ok) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(1)
                << "Bench " << m->name << ": prompt " << br.pp_tps << " tok/s · gen " << br.tg_tps << " tok/s";
            set_status(oss.str());
        } else {
            set_status("Benchmark failed: " + br.error, true);
        }
    }

    void action_pull_spec(const std::string & spec, const std::string & explicit_file = "") {
        screen.suspend();
        std::cout << "\nPulling " << spec;
        if (!explicit_file.empty()) {
            std::cout << " (" << explicit_file << ")";
        }
        std::cout << "...\n" << std::flush;

        pull_result pr = pull_model(spec, explicit_file, "", [](const std::string & msg) {
            std::cout << "  " << msg << "\n" << std::flush;
        });

        if (pr.ok) {
            std::cout << "\n✓ Saved to: " << pr.local_path << "\n";
        } else {
            std::cerr << "\n✗ Pull failed: " << pr.error << "\n";
        }
        pause_for_enter();
        screen.resume();
        refresh_models();
        if (pr.ok) {
            tab = active_tab::MODELS;
            set_status("Pulled " + pr.filename + " -> ready to run!");
        } else {
            set_status("Pull failed: " + pr.error, true);
        }
    }

    void action_open_repo_quants(const std::string & repo_id) {
        set_status("Fetching quantizations for " + repo_id + "...");
        render();
        std::string err;
        auto files = list_hf_ggufs(repo_id, hw, err);
        if (!err.empty()) {
            set_status(err, true);
            return;
        }
        if (files.empty()) {
            set_status("No GGUF files found in " + repo_id, true);
            return;
        }
        quant_repo_id = repo_id;
        quant_files = std::move(files);
        quant_sel = 0;
        quant_scroll = 0;
        discover_in_quants = true;
        set_status("Loaded " + std::to_string(quant_files.size()) + " GGUF files for " + repo_id);
    }

    void action_repair(bool inject_template_only) {
        if (!inspect_loaded || inspect_path.empty()) {
            set_status("No GGUF loaded in inspector.", true);
            return;
        }
        gguf_repair_options opts;
        opts.create_backup = true;
        opts.inject_chat_template = inject_template_only || !inspect_data.has_chat_template;
        opts.chat_template_spec = "auto";

        set_status("Repairing " + fs::path(inspect_path).filename().string() + " (creating .bak backup)...");
        render();
        gguf_repair_result res = repair_gguf(inspect_path, opts);
        if (res.ok) {
            load_inspector(inspect_path, false);
            refresh_models();
            if (res.modified) {
                set_status("✓ Repaired (" + std::to_string(res.actions.size()) + " fixes). Backup: " + fs::path(res.backup_path).filename().string());
            } else {
                set_status("No changes needed — GGUF is already clean.");
            }
        } else {
            set_status("Repair failed: " + res.error, true);
        }
    }

    void action_merge_shards() {
        if (!inspect_loaded || inspect_data.split_count <= 1) {
            set_status("Selected GGUF is not a multi-part split file.", true);
            return;
        }
        if (!inspect_data.missing_shards.empty()) {
            set_status("Cannot merge: " + std::to_string(inspect_data.missing_shards.size()) + " shard(s) missing.", true);
            return;
        }
        std::string prefix;
        uint32_t idx = 0, total = 0;
        if (!parse_split_filename(inspect_path, prefix, idx, total)) {
            set_status("Could not parse split shard prefix.", true);
            return;
        }
        const std::string merged_path = prefix + "-merged.gguf";
        set_status("Merging " + std::to_string(total) + " shards into " + fs::path(merged_path).filename().string() + "...");
        render();
        std::string err;
        if (merge_gguf_shards(argv0, inspect_path, merged_path, err)) {
            refresh_models();
            load_inspector(merged_path, false);
            set_status("✓ Merged into " + merged_path);
        } else {
            set_status("Merge failed: " + err, true);
        }
    }

    // --- Rendering ---
    void draw_header() {
        const auto & st = screen.style();
        const int W = screen.width();

        screen.fill_row(1, st.header_bg);
        screen.put_clipped(1, 2, 28, "◆ NEWT  ·  Local AI Control Center", st.header_bg + st.accent, st.reset);

        std::string right = hw.backend_summary;
        if (!servers.empty()) {
            right = "● " + std::to_string(servers.size()) + " server" + (servers.size() > 1 ? "s" : "") + "  │  " + right;
        }
        const int rw = std::min(W - 38, static_cast<int>(utf8_display_width(right)));
        if (rw > 4) {
            const int col = std::max(38, W - rw);
            screen.put_clipped(1, col, rw, right, st.header_bg + st.cyan, st.reset);
        }

        // Row 2: Tab strip
        screen.fill_row(2, st.tab_inactive);
        const char * labels[4] = {
            " [1] Models ",
            " [2] Discover & Pull ",
            " [3] Inspect & Repair ",
            " [4] Server & Hardware ",
        };
        int col = 2;
        for (int i = 0; i < 4; ++i) {
            const bool active = (static_cast<int>(tab) == i);
            const std::string & bg = active ? st.tab_active : st.tab_inactive;
            const int lw = static_cast<int>(utf8_display_width(labels[i]));
            if (col + lw < W) {
                screen.put_clipped(2, col, lw, labels[i], bg, st.reset);
                col += lw + 1;
            }
        }
        const std::string help_hint = "[?] Help  [q] Quit";
        const int hw_len = static_cast<int>(utf8_display_width(help_hint));
        if (W - hw_len - 1 > col) {
            screen.put_clipped(2, W - hw_len - 1, hw_len, help_hint, st.tab_inactive + st.muted, st.reset);
        }
    }

    void draw_footer() {
        const auto & st = screen.style();
        const int W = screen.width();
        const int H = screen.height();

        // Row H-1: input prompt or status line
        screen.fill_row(H - 1, "");
        if (mode != input_mode::NONE) {
            std::string prompt;
            switch (mode) {
                case input_mode::FILTER_MODELS:  prompt = "Filter models: "; break;
                case input_mode::HF_SEARCH:      prompt = "Search Hugging Face GGUFs: "; break;
                case input_mode::OPEN_GGUF_PATH: prompt = "Inspect GGUF path: "; break;
                case input_mode::SET_PORT:       prompt = "Server port (default 8080): "; break;
                default: break;
            }
            screen.put_clipped(H - 1, 2, W - 3, prompt + input_buf + "▌", st.accent, st.reset);
        } else if (!status_msg.empty()) {
            const std::string & c = status_is_err ? st.red : st.green;
            screen.put_clipped(H - 1, 2, W - 3, status_msg, c, st.reset);
        } else {
            screen.put_clipped(H - 1, 2, W - 3, "Ready. Use Tab or 1-4 to switch views.", st.muted, st.reset);
        }

        // Row H: Context-aware keybindings
        screen.fill_row(H, st.header_bg);
        std::string keys;
        if (mode != input_mode::NONE) {
            keys = "Enter Confirm  ·  Esc Cancel  ·  Backspace Delete";
        } else if (tab == active_tab::MODELS) {
            keys = "↑/↓ Select  ·  Enter Chat  ·  s Serve  ·  i Inspect  ·  f Exact Fit  ·  b Bench  ·  / Filter  ·  R Rescan";
        } else if (tab == active_tab::DISCOVER) {
            keys = discover_in_quants
                ? "↑/↓ Select Quant  ·  Enter Pull Selected  ·  Esc Back to Repos"
                : "↑/↓ Select  ·  Enter Pull / Browse Quants  ·  v Quants  ·  / Search HF  ·  c Starter Catalog";
        } else if (tab == active_tab::INSPECT) {
            keys = "r Auto-Repair (.bak)  ·  t Inject Chat Template  ·  w Scan Weights (NaN)  ·  m Merge Shards  ·  o Open Path";
        } else {
            keys = "↑/↓ Select Server  ·  x Stop Server  ·  X Stop All  ·  R Refresh Health";
        }
        screen.put_clipped(H, 2, W - 3, keys, st.header_bg + st.muted, st.reset);
    }

    void draw_tab_models(int top, int body_h) {
        const auto & st = screen.style();
        const int W = screen.width();
        const int left_w = std::max(34, (W * 56) / 100);
        const int right_w = W - left_w - 1;
        const int right_col = left_w + 2;

        std::string left_title = "Local Models (" + std::to_string(models.size()) + ")";
        if (!model_filter.empty()) {
            left_title += "  filter: " + model_filter;
        }
        screen.draw_box(top, 1, left_w, body_h, left_title, st.accent);
        screen.draw_box(top, right_col, right_w, body_h, "Can I Run This?  ·  Details", st.cyan);

        auto idx = filtered_model_indices();
        const int list_rows = std::max(1, body_h - 4);
        if (model_sel >= static_cast<int>(idx.size())) {
            model_sel = std::max(0, static_cast<int>(idx.size()) - 1);
        }
        if (model_sel < model_scroll) {
            model_scroll = model_sel;
        }
        if (model_sel >= model_scroll + list_rows) {
            model_scroll = model_sel - list_rows + 1;
        }

        // Column header inside left box
        const int inner_w = left_w - 4;
        const int badge_w = 10;
        const int size_w = 9;
        const int quant_w = 8;
        const int name_w = std::max(10, inner_w - badge_w - size_w - quant_w - 3);

        const std::string hdr = utf8_pad("MODEL", static_cast<size_t>(name_w)) + " " +
                                utf8_pad("QUANT", static_cast<size_t>(quant_w)) + " " +
                                utf8_pad("SIZE", static_cast<size_t>(size_w), true) + " " +
                                utf8_pad("FIT", static_cast<size_t>(badge_w), true);
        screen.put_clipped(top + 1, 3, inner_w, hdr, st.dim + st.muted, st.reset);

        if (idx.empty()) {
            screen.put_clipped(top + 3, 3, inner_w, "No local GGUF models found.", st.yellow, st.reset);
            screen.put_clipped(top + 5, 3, inner_w, "Press [2] to open Discover & Pull and download", st.muted, st.reset);
            screen.put_clipped(top + 6, 3, inner_w, "a ready-to-run model like llama3.2, qwen3, or gemma3.", st.muted, st.reset);
            screen.put_clipped(top + 8, 3, inner_w, "Or drop .gguf files into: " + get_newt_models_dir(), st.muted, st.reset);
        } else {
            for (int r = 0; r < list_rows && (model_scroll + r) < static_cast<int>(idx.size()); ++r) {
                const int pos = model_scroll + r;
                const local_model & m = models[static_cast<size_t>(idx[static_cast<size_t>(pos)])];
                const bool sel = (pos == model_sel);
                const int row = top + 2 + r;

                const std::string q_lbl = m.info.quant_label.empty() ? "-" : m.info.quant_label;
                const uint64_t sz = m.info.total_shards_size > 0 ? m.info.total_shards_size : m.info.file_size;
                const std::string badge = verdict_badge(m.fit.verdict);

                const std::string prefix = sel ? "▸ " : "  ";
                const std::string name_col = utf8_pad(prefix + m.name, static_cast<size_t>(name_w));
                const std::string mid_col = " " + utf8_pad(q_lbl, static_cast<size_t>(quant_w)) + " " +
                                            utf8_pad(format_bytes(sz), static_cast<size_t>(size_w), true) + " ";

                if (sel) {
                    screen.put_clipped(row, 2, left_w - 2, std::string(static_cast<size_t>(left_w - 2), ' '), st.select_bg, st.reset);
                }
                const std::string row_pre = sel ? st.select_bg : "";
                screen.put_clipped(row, 3, name_w + quant_w + size_w + 2, name_col + mid_col, row_pre, st.reset);
                screen.put_clipped(row, 3 + name_w + quant_w + size_w + 2, badge_w,
                                   utf8_pad(badge, static_cast<size_t>(badge_w), true),
                                   row_pre + fit_color(st, m.fit.verdict), st.reset);
            }
        }

        // Right details card
        const local_model * m = selected_model();
        const int r_in = right_w - 4;
        if (!m || r_in < 16) {
            return;
        }
        int row = top + 1;
        auto line = [&](const std::string & text, const std::string & color = "") {
            if (row < top + body_h - 1) {
                screen.put_clipped(row++, right_col + 2, r_in, text, color, st.reset);
            }
        };

        line(verdict_badge(m->fit.verdict) + "  " + m->fit.headline, st.bold + fit_color(st, m->fit.verdict));
        line(m->fit.advice, st.muted);
        row++;

        // Memory bars
        const int bar_w = std::max(8, std::min(20, r_in - 22));
        if (hw.has_gpu()) {
            const double frac = std::min(1.0, m->fit.vram_usage_pct / 100.0);
            std::ostringstream oss;
            oss << "VRAM  " << make_progress_bar(frac, bar_w) << " " << std::fixed << std::setprecision(0) << m->fit.vram_usage_pct << "%";
            line(oss.str(), m->fit.vram_usage_pct > 95.0 ? st.yellow : st.green);
        }
        {
            const double frac = std::min(1.0, m->fit.ram_usage_pct / 100.0);
            std::ostringstream oss;
            oss << "RAM   " << make_progress_bar(frac, bar_w) << " " << std::fixed << std::setprecision(0) << m->fit.ram_usage_pct << "%";
            line(oss.str(), m->fit.ram_usage_pct > 90.0 ? st.yellow : st.cyan);
        }
        row++;

        line("Memory Breakdown:", st.bold);
        line("  Weights:  " + format_bytes(m->fit.model_bytes) +
             "   KV@" + std::to_string(m->fit.context_length) + ": " + format_bytes(m->fit.kv_cache_bytes));
        line("  Total:    " + format_bytes(m->fit.total_required_bytes) +
             (m->fit.est_tok_per_sec > 0.0
                  ? ("   Est: ~" + std::to_string(static_cast<int>(m->fit.est_tok_per_sec)) + " tok/s")
                  : ""));
        row++;

        line("GGUF Metadata:", st.bold);
        line("  Arch:     " + (m->info.architecture.empty() ? "unknown" : m->info.architecture) +
             "   Params: " + (m->info.param_count > 0 ? format_params(m->info.param_count) : "?"));
        line("  Layers:   " + (m->info.n_layers > 0 ? std::to_string(m->info.n_layers) : "?") +
             "   Max Ctx: " + (m->info.context_length > 0 ? std::to_string(m->info.context_length) : "?"));
        line("  Source:   " + m->source +
             "   Shards: " + std::to_string(m->info.shard_paths.size()) + "/" + std::to_string(m->info.split_count));
        line(std::string("  Template: ") + (m->info.has_chat_template ? "✓ Embedded Jinja" : "⚠ Missing (press [i] then [t])"),
             m->info.has_chat_template ? st.green : st.yellow);
        if (!m->mmproj_path.empty()) {
            line("  Vision:   ✓ mmproj paired", st.green);
        }
        if (!m->mtp_draft_path.empty()) {
            line("  MTP:      ✓ draft head paired", st.green);
        }
        row++;

        if (!m->fit.recommended_args.empty()) {
            std::string flags;
            for (const auto & a : m->fit.recommended_args) {
                if (!flags.empty()) flags += " ";
                flags += a;
            }
            line("Auto Flags: " + flags, st.accent);
        }
        if (!m->info.issues.empty()) {
            size_t errs = 0, warns = 0;
            for (const auto & iss : m->info.issues) {
                if (iss.severity == gguf_issue_severity::ERR) errs++;
                else if (iss.severity == gguf_issue_severity::WARNING) warns++;
            }
            if (errs > 0 || warns > 0) {
                line("GGUF Health: " + std::to_string(errs) + " error(s), " + std::to_string(warns) + " warning(s) — press [i]",
                     errs > 0 ? st.red : st.yellow);
            }
        }
    }

    void draw_tab_discover(int top, int body_h) {
        const auto & st = screen.style();
        const int W = screen.width();
        const int inner_w = W - 4;

        if (discover_in_quants) {
            screen.draw_box(top, 1, W, body_h, "Quantizations for " + quant_repo_id + "  (Enter to Pull · Esc Back)", st.accent);
            const int list_rows = std::max(1, body_h - 4);
            if (quant_sel < quant_scroll) quant_scroll = quant_sel;
            if (quant_sel >= quant_scroll + list_rows) quant_scroll = quant_sel - list_rows + 1;

            const int fit_w = 12;
            const int size_w = 10;
            const int quant_w = 10;
            const int file_w = std::max(16, inner_w - fit_w - size_w - quant_w - 3);

            screen.put_clipped(top + 1, 3, inner_w,
                               utf8_pad("FILE", static_cast<size_t>(file_w)) + " " +
                               utf8_pad("QUANT", static_cast<size_t>(quant_w)) + " " +
                               utf8_pad("SIZE", static_cast<size_t>(size_w), true) + " " +
                               utf8_pad("HARDWARE FIT", static_cast<size_t>(fit_w), true),
                               st.dim + st.muted, st.reset);

            for (int r = 0; r < list_rows && (quant_scroll + r) < static_cast<int>(quant_files.size()); ++r) {
                const int pos = quant_scroll + r;
                const auto & f = quant_files[static_cast<size_t>(pos)];
                const bool sel = (pos == quant_sel);
                const int row = top + 2 + r;
                if (sel) {
                    screen.put_clipped(row, 2, W - 2, std::string(static_cast<size_t>(W - 2), ' '), st.select_bg, st.reset);
                }
                const std::string pre = sel ? st.select_bg : "";
                std::string label = (sel ? "▸ " : "  ") + f.filename;
                if (f.shard_count > 1) {
                    label += " [" + std::to_string(f.shard_count) + " shards]";
                }
                screen.put_clipped(row, 3, file_w + quant_w + size_w + 2,
                                   utf8_pad(label, static_cast<size_t>(file_w)) + " " +
                                   utf8_pad(f.quant_label, static_cast<size_t>(quant_w)) + " " +
                                   utf8_pad(format_bytes(f.size_bytes), static_cast<size_t>(size_w), true),
                                   pre, st.reset);
                screen.put_clipped(row, 3 + file_w + quant_w + size_w + 3, fit_w,
                                   utf8_pad(verdict_badge(f.fit.verdict), static_cast<size_t>(fit_w), true),
                                   pre + fit_color(st, f.fit.verdict), st.reset);
            }
            return;
        }

        const std::string title = discover_showing_hf
            ? ("Hugging Face GGUF Results for \"" + hf_query + "\"  (Enter to pick quant · c Starter Catalog)")
            : "Starter Catalog — Ready-to-Run Models Pre-Checked for Your Hardware  (/ to Search Hugging Face)";
        screen.draw_box(top, 1, W, body_h, title, st.accent);

        const int list_rows = std::max(1, body_h - 4);
        const int total = discover_showing_hf
            ? static_cast<int>(hf_results.size())
            : static_cast<int>(builtin_catalog().size());
        if (discover_sel >= total) discover_sel = std::max(0, total - 1);
        if (discover_sel < discover_scroll) discover_scroll = discover_sel;
        if (discover_sel >= discover_scroll + list_rows) discover_scroll = discover_sel - list_rows + 1;

        if (discover_showing_hf) {
            const int dl_w = 12;
            const int lk_w = 8;
            const int repo_w = std::max(20, inner_w - dl_w - lk_w - 2);
            screen.put_clipped(top + 1, 3, inner_w,
                               utf8_pad("REPOSITORY", static_cast<size_t>(repo_w)) + " " +
                               utf8_pad("DOWNLOADS", static_cast<size_t>(dl_w), true) + " " +
                               utf8_pad("LIKES", static_cast<size_t>(lk_w), true),
                               st.dim + st.muted, st.reset);

            if (hf_results.empty()) {
                screen.put_clipped(top + 3, 3, inner_w, "No Hugging Face repositories matched. Press / to search again or c for Starter Catalog.", st.muted, st.reset);
                return;
            }

            for (int r = 0; r < list_rows && (discover_scroll + r) < total; ++r) {
                const int pos = discover_scroll + r;
                const auto & item = hf_results[static_cast<size_t>(pos)];
                const bool sel = (pos == discover_sel);
                const int row = top + 2 + r;
                if (sel) {
                    screen.put_clipped(row, 2, W - 2, std::string(static_cast<size_t>(W - 2), ' '), st.select_bg, st.reset);
                }
                const std::string pre = sel ? st.select_bg : "";
                screen.put_clipped(row, 3, inner_w,
                                   utf8_pad((sel ? "▸ " : "  ") + item.repo_id, static_cast<size_t>(repo_w)) + " " +
                                   utf8_pad(format_count(item.downloads), static_cast<size_t>(dl_w), true) + " " +
                                   utf8_pad(format_count(item.likes), static_cast<size_t>(lk_w), true),
                                   pre, st.reset);
            }
        } else {
            const auto & cat = builtin_catalog();
            const int alias_w = 16;
            const int size_w = 10;
            const int fit_w = 11;
            const int desc_w = std::max(16, inner_w - alias_w - size_w - fit_w - 3);
            screen.put_clipped(top + 1, 3, inner_w,
                               utf8_pad("ALIAS", static_cast<size_t>(alias_w)) + " " +
                               utf8_pad("DESCRIPTION", static_cast<size_t>(desc_w)) + " " +
                               utf8_pad("Q4_K_M", static_cast<size_t>(size_w), true) + " " +
                               utf8_pad("FIT", static_cast<size_t>(fit_w), true),
                               st.dim + st.muted, st.reset);

            for (int r = 0; r < list_rows && (discover_scroll + r) < total; ++r) {
                const int pos = discover_scroll + r;
                const auto & e = cat[static_cast<size_t>(pos)];
                const bool sel = (pos == discover_sel);
                const int row = top + 2 + r;
                const model_fit_report est = estimate_fit_from_size(e.approx_bytes, hw);

                if (sel) {
                    screen.put_clipped(row, 2, W - 2, std::string(static_cast<size_t>(W - 2), ' '), st.select_bg, st.reset);
                }
                const std::string pre = sel ? st.select_bg : "";
                screen.put_clipped(row, 3, alias_w + desc_w + size_w + 2,
                                   utf8_pad((sel ? "▸ " : "  ") + e.alias, static_cast<size_t>(alias_w)) + " " +
                                   utf8_pad(e.description, static_cast<size_t>(desc_w)) + " " +
                                   utf8_pad(format_bytes(e.approx_bytes), static_cast<size_t>(size_w), true),
                                   pre, st.reset);
                screen.put_clipped(row, 3 + alias_w + desc_w + size_w + 3, fit_w,
                                   utf8_pad(verdict_badge(est.verdict), static_cast<size_t>(fit_w), true),
                                   pre + fit_color(st, est.verdict), st.reset);
            }
        }
    }

    void draw_tab_inspect(int top, int body_h) {
        const auto & st = screen.style();
        const int W = screen.width();
        const int left_w = std::max(34, (W * 46) / 100);
        const int right_w = W - left_w - 1;
        const int right_col = left_w + 2;

        screen.draw_box(top, 1, left_w, body_h, "GGUF Structure & Metadata", st.accent);
        screen.draw_box(top, right_col, right_w, body_h, "Diagnostics & Repair Actions", st.cyan);

        if (!inspect_loaded) {
            screen.put_clipped(top + 2, 3, left_w - 4, "No GGUF loaded. Select a model in [1] or press [o] to open a path.", st.muted, st.reset);
            return;
        }

        const auto & d = inspect_data;
        int row = top + 1;
        auto lline = [&](const std::string & text, const std::string & color = "") {
            if (row < top + body_h - 1) {
                screen.put_clipped(row++, 3, left_w - 4, text, color, st.reset);
            }
        };

        lline("File:       " + fs::path(d.path).filename().string(), st.bold);
        lline("Path:       " + d.path, st.muted);
        lline("Status:     " + std::string(d.valid() ? "✓ Valid GGUF" : "✗ Invalid / Damaged GGUF"),
              d.valid() ? st.green : st.red);
        lline("Header:     GGUF v" + std::to_string(d.version) +
              (d.big_endian ? " (BIG-ENDIAN)" : " (little-endian)") +
              "  align=" + std::to_string(d.alignment));
        lline("Counts:     " + std::to_string(d.n_tensors) + " tensors  ·  " + std::to_string(d.n_kv) + " KV pairs");
        lline("Layout:     data@" + std::to_string(d.data_offset) + "  size=" + format_bytes(d.file_size));
        lline("Model:      " + (d.architecture.empty() ? "(missing)" : d.architecture) +
              "  " + (d.quant_label.empty() ? "" : d.quant_label) +
              (d.param_count > 0 ? ("  " + format_params(d.param_count)) : ""));
        lline("Shards:     " + std::to_string(d.shard_paths.size()) + " present / " + std::to_string(d.split_count) + " expected",
              d.missing_shards.empty() ? st.green : st.red);
        lline("Template:   " + std::string(d.has_chat_template ? "✓ Present" : "⚠ Missing (press [t] to inject)"),
              d.has_chat_template ? st.green : st.yellow);
        row++;
        lline("Key-Value Preview:", st.bold);
        for (const auto & [k, v] : d.kv_preview) {
            if (row >= top + body_h - 1) break;
            lline("  " + k + " = " + v, st.muted);
        }

        // Right pane: issues & fixes
        int rrow = top + 1;
        const int r_in = right_w - 4;
        auto rline = [&](const std::string & text, const std::string & color = "") {
            if (rrow < top + body_h - 1) {
                screen.put_clipped(rrow++, right_col + 2, r_in, text, color, st.reset);
            }
        };

        if (d.issues.empty()) {
            rline("✓ Zero issues found — this GGUF is clean and ready to run.", st.green);
            rrow++;
            rline("Optional checks & utilities:", st.bold);
            rline("  [w] Run deep weight scan for NaN / Inf values");
            rline("  [t] Re-inject / update Jinja chat template");
            if (d.split_count > 1) {
                rline("  [m] Merge " + std::to_string(d.split_count) + " split shards into one GGUF");
            }
        } else {
            rline("Detected Issues (" + std::to_string(d.issues.size()) + "):", st.bold);
            rrow++;
            for (size_t i = static_cast<size_t>(inspect_issue_scroll); i < d.issues.size(); ++i) {
                if (rrow >= top + body_h - 3) break;
                const auto & iss = d.issues[i];
                std::string tag = "[INFO]";
                std::string col = st.cyan;
                if (iss.severity == gguf_issue_severity::ERR) {
                    tag = "[ERR ]";
                    col = st.red;
                } else if (iss.severity == gguf_issue_severity::WARNING) {
                    tag = "[WARN]";
                    col = st.yellow;
                }
                const std::string fix_badge = iss.auto_repairable ? " [auto-fix]" : "";
                rline(tag + " " + iss.code + fix_badge, st.bold + col);
                rline("       " + iss.message);
                if (!iss.suggestion.empty()) {
                    rline("       → " + iss.suggestion, st.muted);
                }
            }
        }
    }

    void draw_tab_server_hw(int top, int body_h) {
        const auto & st = screen.style();
        const int W = screen.width();
        const int hw_h = std::max(7, std::min(10, body_h / 3));
        const int srv_h = std::max(6, (body_h - hw_h) / 2);
        const int log_h = std::max(4, body_h - hw_h - srv_h);

        // Box 1: Hardware
        screen.draw_box(top, 1, W, hw_h, "Detected Hardware (" + hw.os_name + " " + hw.arch_name + ")", st.accent);
        int row = top + 1;
        const int inner = W - 4;
        auto hline = [&](const std::string & text, const std::string & col = "") {
            if (row < top + hw_h - 1) {
                screen.put_clipped(row++, 3, inner, text, col, st.reset);
            }
        };

        const double ram_used = hw.host_ram_total > 0
            ? static_cast<double>(hw.host_ram_total - std::min(hw.host_ram_total, hw.host_ram_available)) / static_cast<double>(hw.host_ram_total)
            : 0.0;
        hline("Host RAM:  " + make_progress_bar(ram_used, 20) + "  " + format_bytes(hw.host_ram_available)
              + " free / " + format_bytes(hw.host_ram_total) + " total" +
              (hw.unified_memory ? "  (Unified Memory)" : ""), st.cyan);
        hline("CPU:       " + std::to_string(hw.cpu_physical_cores) + " physical cores / " +
              std::to_string(hw.cpu_threads) + " logical threads");

        for (const auto & d : hw.devices) {
            if (!d.is_gpu) continue;
            const double v_used = d.memory_total > 0
                ? static_cast<double>(d.memory_total - std::min(d.memory_total, d.memory_free)) / static_cast<double>(d.memory_total)
                : 0.0;
            hline(d.type + ":       " + d.description + "  " + make_progress_bar(v_used, 16) + "  " +
                  format_bytes(d.memory_free) + " free / " + format_bytes(d.memory_total), st.green);
        }
        if (!hw.has_gpu()) {
            hline("GPU:       None detected by active GGML backends (CPU mode)", st.yellow);
        }

        // Box 2: Servers
        const int srv_top = top + hw_h;
        screen.draw_box(srv_top, 1, W, srv_h, "Managed Servers (" + std::to_string(servers.size()) + ")", st.cyan);
        if (servers.empty()) {
            screen.put_clipped(srv_top + 2, 3, inner, "No running Newt servers. Select a model in [1] and press [s] to start one.", st.muted, st.reset);
        } else {
            screen.put_clipped(srv_top + 1, 3, inner,
                               utf8_pad("PID", 8) + " " + utf8_pad("STATUS", 11) + " " +
                               utf8_pad("URL", 26) + " " + utf8_pad("MODEL", 24),
                               st.dim + st.muted, st.reset);
            for (size_t i = 0; i < servers.size() && static_cast<int>(i) < srv_h - 3; ++i) {
                const auto & s = servers[i];
                const bool sel = (static_cast<int>(i) == server_sel);
                const int r = srv_top + 2 + static_cast<int>(i);
                if (sel) {
                    screen.put_clipped(r, 2, W - 2, std::string(static_cast<size_t>(W - 2), ' '), st.select_bg, st.reset);
                }
                const std::string pre = sel ? st.select_bg : "";
                const std::string status = s.healthy ? "● Ready" : "○ Starting";
                screen.put_clipped(r, 3, inner,
                                   utf8_pad((sel ? "▸ " : "  ") + std::to_string(s.pid), 8) + " " +
                                   utf8_pad(status, 11) + " " +
                                   utf8_pad(s.url, 26) + " " + s.model_name,
                                   pre + (s.healthy ? st.green : st.yellow), st.reset);
            }
        }

        // Box 3: Server Logs
        const int log_top = srv_top + srv_h;
        std::string log_title = "Server Log Tail";
        std::vector<std::string> log_lines;
        if (!servers.empty() && server_sel >= 0 && server_sel < static_cast<int>(servers.size())) {
            const auto & s = servers[static_cast<size_t>(server_sel)];
            log_title += " (" + s.log_path + ")";
            log_lines = tail_log_file(s.log_path, static_cast<size_t>(std::max(1, log_h - 2)));
        }
        screen.draw_box(log_top, 1, W, log_h, log_title, st.muted);
        if (log_lines.empty()) {
            screen.put_clipped(log_top + 1, 3, inner, "No log output yet.", st.muted, st.reset);
        } else {
            for (size_t i = 0; i < log_lines.size() && static_cast<int>(i) < log_h - 2; ++i) {
                screen.put_clipped(log_top + 1 + static_cast<int>(i), 3, inner, log_lines[i], st.muted, st.reset);
            }
        }
    }

    void draw_help_overlay() {
        const auto & st = screen.style();
        const int W = screen.width();
        const int H = screen.height();
        const int bw = std::min(68, W - 4);
        const int bh = std::min(16, H - 4);
        const int col = (W - bw) / 2 + 1;
        const int row = (H - bh) / 2 + 1;

        for (int r = row; r < row + bh; ++r) {
            screen.put_clipped(r, col, bw, std::string(static_cast<size_t>(bw), ' '), st.header_bg, st.reset);
        }
        screen.draw_box(row, col, bw, bh, "Newt TUI Quick Reference (Esc or ? to close)", st.accent);

        const std::vector<std::string> lines = {
            "Navigation:  1-4 or Tab / Shift+Tab switches views · ↑/↓ or j/k moves",
            "",
            "[1] Models:  Enter = Chat (llama-cli) · s = Start OpenAI Server",
            "             i = Inspect/Repair GGUF  · f = Exact Fit · b = Bench",
            "             / = Filter models        · R = Rescan local directories",
            "[2] Pull:    Enter = Pull alias or open repo quants with fit badges",
            "             / = Live Hugging Face GGUF search · c = Starter Catalog",
            "[3] Repair:  r = Auto-repair (.bak backup) · t = Inject Chat Template",
            "             w = Scan float weights (NaN/Inf) · m = Merge split shards",
            "[4] Server:  x = Stop selected server · X = Stop all · R = Refresh",
            "",
            "CLI shortcuts: newt ls | run | pull | search | check | repair | serve",
        };
        for (size_t i = 0; i < lines.size() && static_cast<int>(i) < bh - 2; ++i) {
            screen.put_clipped(row + 1 + static_cast<int>(i), col + 2, bw - 4, lines[i], st.header_bg, st.reset);
        }
    }

    void render() {
        screen.begin_frame();
        draw_header();

        const int top = 3;
        const int body_h = std::max(6, screen.height() - 4);
        // Clear body area
        for (int r = top; r < top + body_h; ++r) {
            screen.fill_row(r, "");
        }

        switch (tab) {
            case active_tab::MODELS:    draw_tab_models(top, body_h); break;
            case active_tab::DISCOVER:  draw_tab_discover(top, body_h); break;
            case active_tab::INSPECT:   draw_tab_inspect(top, body_h); break;
            case active_tab::SERVER_HW: draw_tab_server_hw(top, body_h); break;
        }

        if (show_help) {
            draw_help_overlay();
        }
        draw_footer();
        screen.flush();
    }

    // --- Event Handling ---
    void handle_input_mode(const tui_event & ev) {
        if (ev.key == tui_key::ESC) {
            mode = input_mode::NONE;
            input_buf.clear();
            return;
        }
        if (ev.key == tui_key::BACKSPACE) {
            if (!input_buf.empty()) {
                input_buf.pop_back();
            }
            if (mode == input_mode::FILTER_MODELS) {
                model_filter = input_buf;
                model_sel = 0;
            }
            return;
        }
        if (ev.key == tui_key::CHAR) {
            input_buf.push_back(ev.ch);
            if (mode == input_mode::FILTER_MODELS) {
                model_filter = input_buf;
                model_sel = 0;
            }
            return;
        }
        if (ev.key == tui_key::ENTER) {
            const input_mode committed = mode;
            const std::string value = input_buf;
            mode = input_mode::NONE;
            input_buf.clear();

            if (committed == input_mode::FILTER_MODELS) {
                model_filter = value;
                model_sel = 0;
            } else if (committed == input_mode::HF_SEARCH) {
                hf_query = value;
                set_status("Searching Hugging Face for \"" + value + "\"...");
                render();
                std::string err;
                auto res = search_hf_models(value, 25, err);
                if (!err.empty()) {
                    set_status(err, true);
                } else {
                    hf_results = std::move(res);
                    discover_showing_hf = true;
                    discover_in_quants = false;
                    discover_sel = 0;
                    discover_scroll = 0;
                    set_status("Found " + std::to_string(hf_results.size()) + " GGUF repos on Hugging Face.");
                }
            } else if (committed == input_mode::OPEN_GGUF_PATH) {
                if (!value.empty()) {
                    load_inspector(value, false);
                    set_status("Loaded " + value + " into GGUF Inspector.");
                }
            } else if (committed == input_mode::SET_PORT) {
                try {
                    const int p = std::stoi(value);
                    if (p > 0 && p < 65536) {
                        server_port = p;
                        set_status("Default server port set to " + std::to_string(server_port));
                    }
                } catch (...) {
                    set_status("Invalid port number.", true);
                }
            }
        }
    }

    void handle_event(const tui_event & ev) {
        if (ev.key == tui_key::NONE || ev.key == tui_key::RESIZE) {
            return;
        }
        if (ev.key == tui_key::CTRL_C) {
            running = false;
            return;
        }
        if (mode != input_mode::NONE) {
            handle_input_mode(ev);
            return;
        }
        if (show_help) {
            if (ev.key == tui_key::ESC || (ev.key == tui_key::CHAR && (ev.ch == '?' || ev.ch == 'q'))) {
                show_help = false;
            }
            return;
        }

        // Global shortcuts
        if (ev.key == tui_key::CHAR) {
            switch (ev.ch) {
                case 'q': running = false; return;
                case '?': show_help = true; return;
                case '1': tab = active_tab::MODELS; return;
                case '2': tab = active_tab::DISCOVER; return;
                case '3': tab = active_tab::INSPECT; return;
                case '4': tab = active_tab::SERVER_HW; refresh_servers(); return;
                default: break;
            }
        }
        if (ev.key == tui_key::TAB) {
            tab = static_cast<active_tab>((static_cast<int>(tab) + 1) % 4);
            if (tab == active_tab::SERVER_HW) refresh_servers();
            return;
        }
        if (ev.key == tui_key::SHIFT_TAB) {
            tab = static_cast<active_tab>((static_cast<int>(tab) + 3) % 4);
            if (tab == active_tab::SERVER_HW) refresh_servers();
            return;
        }

        // Per-tab controls
        if (tab == active_tab::MODELS) {
            const int n = static_cast<int>(filtered_model_indices().size());
            if (ev.key == tui_key::UP || (ev.key == tui_key::CHAR && ev.ch == 'k')) {
                if (model_sel > 0) model_sel--;
            } else if (ev.key == tui_key::DOWN || (ev.key == tui_key::CHAR && ev.ch == 'j')) {
                if (model_sel + 1 < n) model_sel++;
            } else if (ev.key == tui_key::ENTER) {
                action_chat();
            } else if (ev.key == tui_key::CHAR) {
                switch (ev.ch) {
                    case '/':
                        mode = input_mode::FILTER_MODELS;
                        input_buf = model_filter;
                        break;
                    case 's':
                        action_serve();
                        break;
                    case 'i':
                        if (const local_model * m = selected_model()) {
                            load_inspector(m->path, false);
                            tab = active_tab::INSPECT;
                        }
                        break;
                    case 'f':
                        action_exact_fit();
                        break;
                    case 'b':
                        action_bench();
                        break;
                    case 'R':
                        refresh_models();
                        set_status("Rescanned local directories: " + std::to_string(models.size()) + " model(s).");
                        break;
                    default:
                        break;
                }
            }
        } else if (tab == active_tab::DISCOVER) {
            if (discover_in_quants) {
                if (ev.key == tui_key::ESC || ev.key == tui_key::LEFT) {
                    discover_in_quants = false;
                } else if (ev.key == tui_key::UP || (ev.key == tui_key::CHAR && ev.ch == 'k')) {
                    if (quant_sel > 0) quant_sel--;
                } else if (ev.key == tui_key::DOWN || (ev.key == tui_key::CHAR && ev.ch == 'j')) {
                    if (quant_sel + 1 < static_cast<int>(quant_files.size())) quant_sel++;
                } else if (ev.key == tui_key::ENTER && !quant_files.empty()) {
                    const auto & f = quant_files[static_cast<size_t>(quant_sel)];
                    action_pull_spec(f.repo_id, f.filename);
                }
            } else {
                const int n = discover_showing_hf
                    ? static_cast<int>(hf_results.size())
                    : static_cast<int>(builtin_catalog().size());
                if (ev.key == tui_key::UP || (ev.key == tui_key::CHAR && ev.ch == 'k')) {
                    if (discover_sel > 0) discover_sel--;
                } else if (ev.key == tui_key::DOWN || (ev.key == tui_key::CHAR && ev.ch == 'j')) {
                    if (discover_sel + 1 < n) discover_sel++;
                } else if (ev.key == tui_key::ENTER && n > 0) {
                    if (discover_showing_hf) {
                        action_open_repo_quants(hf_results[static_cast<size_t>(discover_sel)].repo_id);
                    } else {
                        action_pull_spec(builtin_catalog()[static_cast<size_t>(discover_sel)].alias);
                    }
                } else if (ev.key == tui_key::CHAR) {
                    switch (ev.ch) {
                        case '/':
                        case 's':
                            mode = input_mode::HF_SEARCH;
                            input_buf = hf_query;
                            break;
                        case 'c':
                            discover_showing_hf = false;
                            discover_in_quants = false;
                            discover_sel = 0;
                            discover_scroll = 0;
                            break;
                        case 'v':
                            if (!discover_showing_hf && n > 0) {
                                action_open_repo_quants(builtin_catalog()[static_cast<size_t>(discover_sel)].hf_repo);
                            } else if (discover_showing_hf && n > 0) {
                                action_open_repo_quants(hf_results[static_cast<size_t>(discover_sel)].repo_id);
                            }
                            break;
                        default:
                            break;
                    }
                }
            }
        } else if (tab == active_tab::INSPECT) {
            if (ev.key == tui_key::UP || (ev.key == tui_key::CHAR && ev.ch == 'k')) {
                if (inspect_issue_scroll > 0) inspect_issue_scroll--;
            } else if (ev.key == tui_key::DOWN || (ev.key == tui_key::CHAR && ev.ch == 'j')) {
                if (inspect_issue_scroll + 1 < static_cast<int>(inspect_data.issues.size())) inspect_issue_scroll++;
            } else if (ev.key == tui_key::CHAR) {
                switch (ev.ch) {
                    case 'r':
                        action_repair(false);
                        break;
                    case 't':
                        action_repair(true);
                        break;
                    case 'w':
                        if (inspect_loaded) {
                            set_status("Scanning float tensors for NaN/Inf...");
                            render();
                            load_inspector(inspect_path, true);
                            set_status("Deep weight scan complete (" + std::to_string(inspect_data.issues.size()) + " issue(s)).");
                        }
                        break;
                    case 'm':
                        action_merge_shards();
                        break;
                    case 'o':
                        mode = input_mode::OPEN_GGUF_PATH;
                        input_buf = inspect_path;
                        break;
                    default:
                        break;
                }
            }
        } else if (tab == active_tab::SERVER_HW) {
            if (ev.key == tui_key::UP || (ev.key == tui_key::CHAR && ev.ch == 'k')) {
                if (server_sel > 0) server_sel--;
            } else if (ev.key == tui_key::DOWN || (ev.key == tui_key::CHAR && ev.ch == 'j')) {
                if (server_sel + 1 < static_cast<int>(servers.size())) server_sel++;
            } else if (ev.key == tui_key::CHAR) {
                if (ev.ch == 'x' && !servers.empty()) {
                    const int64_t pid = servers[static_cast<size_t>(server_sel)].pid;
                    std::string err;
                    if (stop_server(pid, err)) {
                        refresh_servers();
                        set_status("Stopped server PID " + std::to_string(pid));
                    } else {
                        set_status(err, true);
                    }
                } else if (ev.ch == 'X' && !servers.empty()) {
                    std::string err;
                    if (stop_server(0, err)) {
                        refresh_servers();
                        set_status("Stopped all Newt servers.");
                    } else {
                        set_status(err, true);
                    }
                } else if (ev.ch == 'R') {
                    refresh_servers();
                    set_status("Refreshed server health status.");
                }
            }
        }
    }

    int run() {
        hw = detect_hardware(true);
        refresh_models();
        refresh_servers();

        if (!screen.enter()) {
            std::cerr << "Newt TUI requires an interactive terminal (TTY).\n"
                      << "Use CLI subcommands instead, e.g. `newt ls`, `newt hw`, `newt check <model>`, `newt help`.\n";
            return 1;
        }

        set_status("Detected " + hw.backend_summary + " · " + std::to_string(models.size()) + " local model(s).");

        while (running) {
            render();
            tui_event ev = screen.poll_event(250);
            handle_event(ev);
        }

        screen.leave();
        return 0;
    }
};

} // namespace

int run_tui(const std::string & argv0, const std::vector<std::string> & extra_model_dirs) {
    tui_app app;
    app.argv0 = argv0;
    app.extra_dirs = extra_model_dirs;
    return app.run();
}

} // namespace newt
