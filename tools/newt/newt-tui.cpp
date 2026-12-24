#include "newt-tui.h"

#include "newt-chat.h"
#include "newt-config.h"
#include "newt-gguf.h"
#include "newt-hardware.h"
#include "newt-models.h"
#include "newt-runner.h"
#include "tui-screen.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <deque>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <thread>

namespace fs = std::filesystem;

namespace newt {

namespace {

enum class tui_tab {
    MODELS = 0,
    CHAT = 1,
    DISCOVER = 2,
    DOCTOR = 3,
    OPS = 4,
};

enum class doctor_view {
    OVERVIEW = 0,
    KV = 1,
    TENSORS = 2,
};

enum class modal_kind {
    NONE,
    PALETTE,
    LAUNCH_CONFIG,
    HELP,
    TEXT_INPUT,
    CONFIRM_DELETE,
    REPAIR_PREVIEW,
    TEMPLATE_PICKER,
    PULL_PROGRESS,
};

enum class toast_level {
    INFO,
    OK,
    WARN,
    ERR,
};

struct toast_item {
    toast_level level = toast_level::INFO;
    std::string message;
    std::chrono::steady_clock::time_point expires;
};

struct rect {
    int r = 0, c = 0, w = 0, h = 0;
    bool contains(int row, int col) const {
        return w > 0 && h > 0 && row >= r && row < r + h && col >= c && col < c + w;
    }
};

struct tab_hit {
    tui_tab tab = tui_tab::MODELS;
    rect bounds;
};

// Reusable UTF-8-aware editable single-line text field
struct text_field {
    std::string value;
    size_t cursor = 0;

    void clear() {
        value.clear();
        cursor = 0;
    }

    void set(const std::string & s) {
        value = s;
        cursor = value.size();
    }

    size_t prev_utf8_boundary(size_t pos) const {
        if (pos == 0) return 0;
        size_t i = std::min(pos, value.size()) - 1;
        while (i > 0 && (static_cast<unsigned char>(value[i]) & 0xC0) == 0x80) {
            --i;
        }
        return i;
    }

    size_t next_utf8_boundary(size_t pos) const {
        if (pos >= value.size()) return value.size();
        size_t i = pos + 1;
        while (i < value.size() && (static_cast<unsigned char>(value[i]) & 0xC0) == 0x80) {
            ++i;
        }
        return i;
    }

    bool handle_key(const tui_event & ev) {
        cursor = std::min(cursor, value.size());
        switch (ev.key) {
            case tui_key::LEFT:
                cursor = prev_utf8_boundary(cursor);
                return true;
            case tui_key::RIGHT:
                cursor = next_utf8_boundary(cursor);
                return true;
            case tui_key::HOME:
            case tui_key::CTRL_A:
                cursor = 0;
                return true;
            case tui_key::END:
            case tui_key::CTRL_E:
                cursor = value.size();
                return true;
            case tui_key::BACKSPACE:
                if (cursor > 0) {
                    const size_t p = prev_utf8_boundary(cursor);
                    value.erase(p, cursor - p);
                    cursor = p;
                }
                return true;
            case tui_key::DEL:
                if (cursor < value.size()) {
                    const size_t n = next_utf8_boundary(cursor);
                    value.erase(cursor, n - cursor);
                }
                return true;
            case tui_key::CTRL_U:
                value.erase(0, cursor);
                cursor = 0;
                return true;
            case tui_key::CTRL_W: {
                size_t p = cursor;
                while (p > 0 && value[p - 1] == ' ') --p;
                while (p > 0 && value[p - 1] != ' ') --p;
                value.erase(p, cursor - p);
                cursor = p;
                return true;
            }
            case tui_key::CHAR: {
                const std::string ins = !ev.utf8.empty() ? ev.utf8 : (ev.ch ? std::string(1, ev.ch) : std::string());
                if (!ins.empty()) {
                    value.insert(cursor, ins);
                    cursor += ins.size();
                }
                return true;
            }
            default:
                return false;
        }
    }
};

std::string to_lower_str(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

std::string format_number(uint64_t n) {
    if (n >= 1000000ull) {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(1) << (static_cast<double>(n) / 1e6) << "M";
        return oss.str();
    }
    if (n >= 1000ull) {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(1) << (static_cast<double>(n) / 1e3) << "K";
        return oss.str();
    }
    return std::to_string(n);
}

std::string format_tps(double tps) {
    if (tps <= 0.0) return "—";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(tps >= 100.0 ? 0 : 1) << tps << " t/s";
    return oss.str();
}

std::string format_dims(const std::vector<int64_t> & dims) {
    std::ostringstream oss;
    for (size_t i = 0; i < dims.size(); ++i) {
        if (i > 0) oss << "×";
        oss << dims[i];
    }
    return oss.str();
}

std::string now_iso_short() {
    auto now = std::chrono::system_clock::now();
    std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_buf{};
#if defined(_WIN32)
    localtime_s(&tm_buf, &tt);
#else
    localtime_r(&tt, &tm_buf);
#endif
    std::ostringstream oss;
    oss << std::put_time(&tm_buf, "%Y-%m-%d %H:%M");
    return oss.str();
}

// Simple fuzzy subsequence score (-1 = no match, higher = better match)
int fuzzy_score(const std::string & query, const std::string & text) {
    if (query.empty()) return 100;
    const std::string q = to_lower_str(query);
    const std::string t = to_lower_str(text);
    const size_t sub = t.find(q);
    if (sub != std::string::npos) {
        return 200 - static_cast<int>(std::min<size_t>(sub, 100));
    }
    size_t qi = 0;
    int score = 0;
    int streak = 0;
    for (size_t ti = 0; ti < t.size() && qi < q.size(); ++ti) {
        if (t[ti] == q[qi]) {
            ++qi;
            ++streak;
            score += 4 + streak * 3;
            if (ti == 0 || t[ti - 1] == ' ' || t[ti - 1] == '-' || t[ti - 1] == '_' || t[ti - 1] == '/' || t[ti - 1] == ':') {
                score += 8;
            }
        } else {
            streak = 0;
        }
    }
    return (qi == q.size()) ? score : -1;
}

const char * spinner_glyph(uint64_t tick) {
    static const char * kFrames[10] = { "⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏" };
    return kFrames[tick % 10];
}

int verdict_rank(fit_verdict v) {
    switch (v) {
        case fit_verdict::FITS_GPU:        return 0;
        case fit_verdict::PARTIAL_OFFLOAD: return 1;
        case fit_verdict::CPU_ONLY:        return 2;
        case fit_verdict::WONT_FIT:        return 3;
        case fit_verdict::BROKEN_GGUF:     return 4;
    }
    return 5;
}

std::string short_verdict_pill(fit_verdict v) {
    switch (v) {
        case fit_verdict::FITS_GPU:        return "✓ GPU";
        case fit_verdict::PARTIAL_OFFLOAD: return "~ Part";
        case fit_verdict::CPU_ONLY:        return "~ CPU";
        case fit_verdict::WONT_FIT:        return "✗ Big";
        case fit_verdict::BROKEN_GGUF:     return "! Bad";
    }
    return "?";
}

void verdict_colors(fit_verdict v, const tui_palette & p, tui_color & fg, tui_color & bg) {
    switch (v) {
        case fit_verdict::FITS_GPU:        fg = p.ok;   bg = p.bg_ok;   break;
        case fit_verdict::PARTIAL_OFFLOAD: fg = p.warn; bg = p.bg_warn; break;
        case fit_verdict::CPU_ONLY:        fg = p.info; bg = p.bg_info; break;
        case fit_verdict::WONT_FIT:
        case fit_verdict::BROKEN_GGUF:     fg = p.err;  bg = p.bg_err;  break;
    }
}

struct palette_entry {
    std::string category;
    std::string label;
    std::string shortcut;
    std::function<void()> action;
};

struct chat_render_line {
    std::string text;
    tui_color fg;
    tui_color bg;
    uint8_t attrs = ATTR_NONE;
    bool left_bar = false;
    tui_color bar_color;
    std::string right_meta;
};

// ============================================================================
// Main TUI Application Controller
// ============================================================================

struct bg_job_state {
    std::mutex mu;
    std::atomic<bool> running{ false };
    std::atomic<bool> finished{ false };
    std::string label;
    std::vector<std::string> logs;
    std::chrono::steady_clock::time_point started{};
};

struct telemetry_state {
    std::mutex mu;
    std::atomic<bool> running{ false };
    std::atomic<bool> finished{ false };
    hardware_info hw_pending;
    std::vector<server_record> servers_pending;
};

class newt_tui_app {
public:
    newt_tui_app(std::string argv0, std::vector<std::string> extra_dirs, bool headless = false)
        : argv0_(std::move(argv0)), cli_extra_dirs_(std::move(extra_dirs)), headless_(headless),
          bg_state_(std::make_shared<bg_job_state>()),
          telemetry_state_(std::make_shared<telemetry_state>()) {
        if (!headless_) {
            cfg_ = load_config();
            scr_.set_theme(parse_theme_id(cfg_.theme));
            show_thinking_ = cfg_.show_thinking;
            sort_mode_ = cfg_.sort_mode;
            chat_temp_ = 0.7;
        }
    }

    ~newt_tui_app() {
        stop_async_workers();
    }

    void stop_async_workers() {
        chat_cancel_.store(true);
        if (chat_thread_.joinable()) {
            chat_thread_.join();
        }
        cancel_active_child();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(400);
        if (bg_thread_.joinable()) {
            while (bg_state_->running.load(std::memory_order_acquire) &&
                   std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            if (!bg_state_->running.load(std::memory_order_acquire)) {
                bg_thread_.join();
            } else {
                // Safe to detach: worker only references its shared_ptr<bg_job_state>, never `this`.
                bg_thread_.detach();
            }
        }
        if (telemetry_thread_.joinable()) {
            while (telemetry_state_->running.load(std::memory_order_acquire) &&
                   std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            if (!telemetry_state_->running.load(std::memory_order_acquire)) {
                telemetry_thread_.join();
            } else {
                // Safe to detach: worker only references its shared_ptr<telemetry_state>, never `this`.
                telemetry_thread_.detach();
            }
        }
    }

    // Headless setup for deterministic visual/layout tests
    void init_headless(
        const tui_preview_options & opts,
        const hardware_info & hw,
        const std::vector<local_model> & models,
        const std::vector<server_record> & servers) {

        scr_.init_virtual(opts.width, opts.height, opts.depth);
        scr_.set_theme(opts.theme);
        hw_ = hw;
        models_ = models;
        servers_ = servers;
        rebuild_filtered_models();
        if (!models_.empty()) {
            inspected_ = models_[0].info;
            inspected_path_ = models_[0].path;
        }
        // Seed realistic telemetry history for Ops sparklines
        vram_history_ = { 18.0, 22.0, 31.0, 29.0, 44.0, 52.0, 48.0, 55.0, 53.0, 60.0 };
        ram_history_  = { 30.0, 31.0, 32.0, 34.0, 33.0, 35.0, 36.0, 35.0, 37.0, 36.0 };

        tab_ = static_cast<tui_tab>(std::max(0, std::min(4, opts.tab)));
        doctor_view_ = static_cast<doctor_view>(std::max(0, std::min(2, opts.doctor_subtab)));

        if (opts.open_palette) {
            open_command_palette();
        } else if (opts.open_launch_config) {
            open_launch_configurator();
        } else if (opts.open_help) {
            modal_ = modal_kind::HELP;
        }
    }

    tui_preview_result capture_frame() {
        render();
        tui_preview_result r;
        r.rows.reserve(static_cast<size_t>(scr_.height()));
        for (int row = 1; row <= scr_.height(); ++row) {
            r.rows.push_back(scr_.row_text(row));
        }
        r.ansi = scr_.last_frame_ansi();
        return r;
    }

    int run() {
        hw_ = detect_hardware(true);
        record_telemetry_sample(hw_);
        last_telemetry_at_ = std::chrono::steady_clock::now();

        if (!scr_.enter()) {
            std::cerr << "Error: `newt` TUI requires an interactive terminal (TTY).\n"
                      << "Use subcommands like `newt ls`, `newt hw`, `newt doctor`, `newt run <model>`, or `newt --help`.\n";
            return 1;
        }

        // Kick off initial model discovery & server probe asynchronously so the TUI renders immediately!
        initial_loading_ = true;
        auto init_models = std::make_shared<std::vector<local_model>>();
        auto init_servers = std::make_shared<std::vector<server_record>>();
        const hardware_info hw_copy = hw_;
        const auto dirs_copy = combined_extra_dirs();
        start_bg_job(
            "Scanning local models",
            [hw_copy, dirs_copy, init_models, init_servers]() {
                *init_models = discover_local_models(hw_copy, dirs_copy, true);
                *init_servers = list_servers(true);
            },
            [this, init_models, init_servers]() {
                initial_loading_ = false;
                models_ = std::move(*init_models);
                servers_ = std::move(*init_servers);
                rebuild_filtered_models();
                if (const local_model * m = selected_model()) {
                    inspected_ = m->info;
                    inspected_path_ = m->path;
                }
                refresh_selected_server_logs();
                auto_attach_chat_server();
                if (models_.empty()) {
                    push_toast(toast_level::INFO, "No local models yet — press [3] Discover or [a] Add Folder.");
                } else {
                    push_toast(toast_level::OK, "Loaded " + std::to_string(models_.size()) + " local models");
                }
            });

        running_ = true;
        while (running_) {
            ++tick_;
            drain_bg_completion();
            drain_chat_completion();
            drain_telemetry_completion();
            maybe_schedule_telemetry_refresh();
            expire_toasts();

            render();

            const bool animating = bg_state_->running.load(std::memory_order_acquire) ||
                                   chat_streaming_.load(std::memory_order_acquire) ||
                                   !toasts_.empty();
            const int poll_ms = animating ? 65 : 150;
            const tui_event ev = scr_.poll_event(poll_ms);
            if (ev.key != tui_key::NONE) {
                handle_event(ev);
            }
        }

        scr_.leave();
        save_config(cfg_);
        stop_async_workers();
        return 0;
    }

private:
    // ========================================================================
    // State Helpers, Config & Toasts
    // ========================================================================

    std::vector<std::string> combined_extra_dirs() const {
        std::vector<std::string> dirs = cli_extra_dirs_;
        for (const auto & d : cfg_.extra_dirs) {
            if (std::find(dirs.begin(), dirs.end(), d) == dirs.end()) {
                dirs.push_back(d);
            }
        }
        return dirs;
    }

    void push_toast(toast_level lvl, const std::string & msg) {
        toast_item t;
        t.level = lvl;
        t.message = msg;
        t.expires = std::chrono::steady_clock::now() + std::chrono::milliseconds(4800);
        toasts_.push_back(std::move(t));
        while (toasts_.size() > 3) {
            toasts_.pop_front();
        }
    }

    void expire_toasts() {
        const auto now = std::chrono::steady_clock::now();
        while (!toasts_.empty() && now >= toasts_.front().expires) {
            toasts_.pop_front();
        }
    }

    void record_telemetry_sample(const hardware_info & hw) {
        if (hw.total_vram > 0) {
            const uint64_t used = hw.total_vram > hw.free_vram ? (hw.total_vram - hw.free_vram) : 0;
            const double pct = 100.0 * static_cast<double>(used) / static_cast<double>(hw.total_vram);
            vram_history_.push_back(pct);
            if (vram_history_.size() > 60) vram_history_.erase(vram_history_.begin());
        }
        if (hw.host_ram_total > 0) {
            const uint64_t used = hw.host_ram_total > hw.host_ram_available ? (hw.host_ram_total - hw.host_ram_available) : 0;
            const double pct = 100.0 * static_cast<double>(used) / static_cast<double>(hw.host_ram_total);
            ram_history_.push_back(pct);
            if (ram_history_.size() > 60) ram_history_.erase(ram_history_.begin());
        }
    }

    void reload_models() {
        std::string prev_path;
        if (const local_model * cur = selected_model()) {
            prev_path = cur->path;
        }
        models_ = discover_local_models(hw_, combined_extra_dirs(), true);
        rebuild_filtered_models();
        if (!prev_path.empty()) {
            for (size_t i = 0; i < filtered_model_indices_.size(); ++i) {
                if (models_[filtered_model_indices_[i]].path == prev_path) {
                    model_sel_ = i;
                    break;
                }
            }
        }
        if (const local_model * m = selected_model()) {
            if (inspected_path_.empty() || inspected_path_ == m->path) {
                inspected_ = m->info;
                inspected_path_ = m->path;
            }
        }
    }

    void rebuild_filtered_models() {
        filtered_model_indices_.clear();
        const std::string q = to_lower_str(model_filter_.value);
        for (size_t i = 0; i < models_.size(); ++i) {
            const auto & m = models_[i];
            if (!q.empty()) {
                const std::string hay = to_lower_str(
                    m.name + " " + m.info.architecture + " " + m.info.quant_label + " " + m.source + " " + m.path);
                if (hay.find(q) == std::string::npos && fuzzy_score(q, hay) < 0) {
                    continue;
                }
            }
            filtered_model_indices_.push_back(i);
        }

        std::sort(filtered_model_indices_.begin(), filtered_model_indices_.end(), [&](size_t ia, size_t ib) {
            const auto & a = models_[ia];
            const auto & b = models_[ib];
            if (sort_mode_ == "size") {
                const uint64_t sa = a.info.total_shards_size > 0 ? a.info.total_shards_size : a.info.file_size;
                const uint64_t sb = b.info.total_shards_size > 0 ? b.info.total_shards_size : b.info.file_size;
                if (sa != sb) return sa > sb;
            } else if (sort_mode_ == "quant") {
                if (a.info.quant_label != b.info.quant_label) return a.info.quant_label < b.info.quant_label;
            } else if (sort_mode_ == "fit") {
                const int ra = verdict_rank(a.fit.verdict);
                const int rb = verdict_rank(b.fit.verdict);
                if (ra != rb) return ra < rb;
            }
            return to_lower_str(a.name) < to_lower_str(b.name);
        });

        if (model_sel_ >= filtered_model_indices_.size()) {
            model_sel_ = filtered_model_indices_.empty() ? 0 : filtered_model_indices_.size() - 1;
        }
    }

    local_model * selected_model() {
        if (filtered_model_indices_.empty() || model_sel_ >= filtered_model_indices_.size()) {
            return nullptr;
        }
        return &models_[filtered_model_indices_[model_sel_]];
    }

    const local_model * selected_model() const {
        if (filtered_model_indices_.empty() || model_sel_ >= filtered_model_indices_.size()) {
            return nullptr;
        }
        return &models_[filtered_model_indices_[model_sel_]];
    }

    model_launch_profile get_profile_for(const local_model & m) const {
        auto it = cfg_.model_profiles.find(m.path);
        if (it != cfg_.model_profiles.end()) {
            return it->second;
        }
        model_launch_profile p;
        p.host = cfg_.default_host;
        p.port = cfg_.default_port;
        p.ctx_size = m.fit.context_length;
        p.n_gpu_layers = m.fit.n_gpu_layers;
        p.flash_attn = m.fit.use_flash_attn ? 1 : 0;
        p.ple_offload = m.fit.offload_ple_to_cpu ? 1 : -1;
        const bool zaya_4b_quant = (m.info.quant_label == "QTIP4B" || m.info.quant_label == "FLUTE4B");
        if (m.info.has_zaya_diff && !zaya_4b_quant && m.fit.verdict == fit_verdict::FITS_GPU) {
            p.spec_mode = "zaya";
            p.draft_max = 7;
        } else if (!m.mtp_draft_path.empty()) {
            const std::string dt = m.draft_type.empty() ? "mtp" : m.draft_type;
            p.spec_mode = dt;
            if (dt == "dflash2") {
                p.draft_max = 15;
            } else if (dt == "dflash") {
                p.draft_max = 3;
            } else if (dt == "dspark" || dt == "eagle3") {
                p.draft_max = 4;
            } else {
                p.draft_max = 2;
            }
        } else if (m.info.architecture == "inkling2_loop") {
            p.spec_mode = "ngram";
            p.draft_max = 8;
        }
        return p;
    }

    void refresh_selected_server_logs() {
        if (servers_.empty()) {
            selected_logs_.clear();
            server_sel_ = 0;
            return;
        }
        if (server_sel_ >= servers_.size()) {
            server_sel_ = servers_.size() - 1;
        }
        selected_logs_ = tail_log_file(servers_[server_sel_].log_path, 200);
        if (log_follow_) {
            log_scroll_ = selected_logs_.size();
        }
    }

    void auto_attach_chat_server() {
        // Keep current chat server if still alive
        if (chat_server_pid_ > 0) {
            for (const auto & s : servers_) {
                if (s.pid == chat_server_pid_) {
                    return;
                }
            }
            chat_server_pid_ = 0;
        }
        // Prefer any healthy managed server
        for (const auto & s : servers_) {
            if (s.healthy) {
                chat_server_pid_ = s.pid;
                return;
            }
        }
        if (!servers_.empty()) {
            chat_server_pid_ = servers_[0].pid;
        }
    }

    const server_record * active_chat_server() const {
        for (const auto & s : servers_) {
            if (s.pid == chat_server_pid_) {
                return &s;
            }
        }
        return servers_.empty() ? nullptr : &servers_[0];
    }

    // ========================================================================
    // Async Background Job Runner
    // ========================================================================

    static void append_bg_log_to(const std::shared_ptr<bg_job_state> & st, const std::string & line) {
        std::lock_guard<std::mutex> lk(st->mu);
        st->logs.push_back(line);
        if (st->logs.size() > 80) {
            st->logs.erase(st->logs.begin());
        }
    }

    bool start_bg_job(
            const std::string & label,
            std::function<void(const std::shared_ptr<bg_job_state> &)> work,
            std::function<void()> on_done) {
        if (bg_state_->running.load(std::memory_order_acquire)) {
            std::string cur_label;
            {
                std::lock_guard<std::mutex> lk(bg_state_->mu);
                cur_label = bg_state_->label;
            }
            push_toast(toast_level::WARN, "Another task is already running: " + cur_label);
            return false;
        }
        // Drain any callback that finished since the last loop iteration before overwriting state.
        drain_bg_completion();
        if (bg_thread_.joinable()) {
            bg_thread_.join();
        }
        auto st = std::make_shared<bg_job_state>();
        st->label = label;
        st->started = std::chrono::steady_clock::now();
        st->running.store(true, std::memory_order_release);
        bg_state_ = st;
        bg_done_cb_ = std::move(on_done);
        bg_thread_ = std::thread([st, w = std::move(work)]() {
            try {
                w(st);
            } catch (const std::exception & e) {
                append_bg_log_to(st, std::string("Error: ") + e.what());
            } catch (...) {
                append_bg_log_to(st, "Unexpected error in background task.");
            }
            st->finished.store(true, std::memory_order_release);
            st->running.store(false, std::memory_order_release);
        });
        return true;
    }

    bool start_bg_job(const std::string & label, std::function<void()> work, std::function<void()> on_done) {
        return start_bg_job(
            label,
            [w = std::move(work)](const std::shared_ptr<bg_job_state> &) { w(); },
            std::move(on_done));
    }

    void append_bg_log(const std::string & line) {
        append_bg_log_to(bg_state_, line);
    }

    void drain_bg_completion() {
        if (!bg_state_->finished.exchange(false, std::memory_order_acq_rel)) {
            return;
        }
        if (bg_thread_.joinable()) {
            bg_thread_.join();
        }
        std::function<void()> cb = std::move(bg_done_cb_);
        if (cb) {
            cb();
        }
    }

    void maybe_schedule_telemetry_refresh() {
        if (headless_ || telemetry_state_->running.load(std::memory_order_acquire)) {
            return;
        }
        drain_telemetry_completion();
        const auto now = std::chrono::steady_clock::now();
        const int interval_ms = (tab_ == tui_tab::OPS || tab_ == tui_tab::CHAT) ? 2000 : 5000;
        if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_telemetry_at_).count() < interval_ms) {
            return;
        }
        if (telemetry_thread_.joinable()) {
            telemetry_thread_.join();
        }
        last_telemetry_at_ = now;
        auto st = std::make_shared<telemetry_state>();
        st->running.store(true, std::memory_order_release);
        telemetry_state_ = st;
        telemetry_thread_ = std::thread([st]() {
            hardware_info hw_new = detect_hardware(false);
            std::vector<server_record> srv_new = list_servers(true);
            {
                std::lock_guard<std::mutex> lk(st->mu);
                st->hw_pending = std::move(hw_new);
                st->servers_pending = std::move(srv_new);
            }
            st->finished.store(true, std::memory_order_release);
            st->running.store(false, std::memory_order_release);
        });
    }

    void drain_telemetry_completion() {
        if (!telemetry_state_->finished.exchange(false, std::memory_order_acq_rel)) {
            return;
        }
        if (telemetry_thread_.joinable()) {
            telemetry_thread_.join();
        }
        {
            std::lock_guard<std::mutex> lk(telemetry_state_->mu);
            hw_ = std::move(telemetry_state_->hw_pending);
            servers_ = std::move(telemetry_state_->servers_pending);
        }
        record_telemetry_sample(hw_);
        refresh_selected_server_logs();
        auto_attach_chat_server();
    }

    // ========================================================================
    // Actions (Models, Chat, Discover, Doctor, Ops)
    // ========================================================================

    void action_launch_cli(const local_model & m, const model_launch_profile & prof) {
        const auto extra = prof.to_extra_args(false);
        scr_.suspend();
        std::cout << "\n◆ Running " << m.name << " (" << verdict_badge(m.fit.verdict) << ")\n";
        std::string err;
        const int rc = run_chat(argv0_, m, m.fit, extra, err);
        if (!err.empty()) {
            std::cout << "\nError: " << err << "\nPress Enter to return to Newt...";
            std::string dummy;
            std::getline(std::cin, dummy);
        } else if (rc != 0 && rc != 130 && rc != 143) {
            std::cout << "\nllama-cli exited with code " << rc << ". Press Enter to return to Newt...";
            std::string dummy;
            std::getline(std::cin, dummy);
        }
        scr_.resume();
        scr_.force_full_redraw();
        hw_ = detect_hardware(false);
        record_telemetry_sample(hw_);
        push_toast(toast_level::INFO, "Returned from llama-cli chat (" + m.name + ")");
    }

    void action_start_server(const local_model & m, const model_launch_profile & prof, bool switch_to_chat) {
        // Pick an unused port if the requested port already has a managed server
        int port = prof.port > 0 ? prof.port : cfg_.default_port;
        for (int tries = 0; tries < 10; ++tries) {
            bool used = false;
            for (const auto & s : servers_) {
                if (s.port == port) { used = true; break; }
            }
            if (!used) break;
            ++port;
        }

        const auto extra = prof.to_extra_args(true);
        server_record rec;
        std::string err;
        if (start_server(argv0_, m, m.fit, prof.host, port, extra, false, rec, err)) {
            servers_ = list_servers(true);
            chat_server_pid_ = rec.pid;
            refresh_selected_server_logs();
            push_toast(toast_level::OK, "Started server for " + m.name + " on " + rec.url + " (PID " + std::to_string(rec.pid) + ")");
            if (switch_to_chat) {
                tab_ = tui_tab::CHAT;
            }
        } else {
            push_toast(toast_level::ERR, "Failed to start server: " + err);
        }
    }

    void action_exact_fit() {
        const local_model * m = selected_model();
        if (!m) {
            push_toast(toast_level::WARN, "No model selected.");
            return;
        }
        const std::string path = m->path;
        const std::string name = m->name;
        const gguf_inspection info = m->info;
        const hardware_info hw = hw_;
        const uint32_t ctx = m->fit.context_length;
        const std::string mtp = m->mtp_draft_path;
        const uint64_t mtp_sz = m->mtp_draft_bytes;
        const std::string dt = m->draft_type;
        const uint64_t mm_sz = m->mmproj_bytes;

        auto result = std::make_shared<model_fit_report>();
        start_bg_job(
            "Exact fit: " + name,
            [info, hw, ctx, mtp, mtp_sz, dt, mm_sz, result]() {
                *result = check_model_fit(info, hw, ctx, true, mtp, mtp_sz, dt, mm_sz);
            },
            [this, path, name, result]() {
                for (auto & mod : models_) {
                    if (mod.path == path) {
                        mod.fit = *result;
                        break;
                    }
                }
                rebuild_filtered_models();
                push_toast(toast_level::OK, "Exact fit (" + name + "): " + result->headline);
            });
    }

    void action_benchmark() {
        const local_model * m = selected_model();
        if (!m) {
            push_toast(toast_level::WARN, "No model selected.");
            return;
        }
        const local_model model_copy = *m;
        const std::string argv0_copy = argv0_;
        auto res = std::make_shared<bench_result>();

        start_bg_job(
            "Benchmarking " + model_copy.name,
            [argv0_copy, model_copy, res]() {
                *res = run_benchmark(argv0_copy, model_copy, model_copy.fit);
            },
            [this, model_copy, res]() {
                if (res->ok) {
                    bench_cache_entry e;
                    e.pp_tps = res->pp_tps;
                    e.tg_tps = res->tg_tps;
                    e.file_size = model_copy.info.total_shards_size > 0 ? model_copy.info.total_shards_size : model_copy.info.file_size;
                    e.timestamp = now_iso_short();
                    cfg_.bench_cache[model_copy.path] = e;
                    save_config(cfg_);
                    push_toast(toast_level::OK, model_copy.name + ": prompt " + format_tps(res->pp_tps) + " · gen " + format_tps(res->tg_tps));
                } else {
                    push_toast(toast_level::ERR, "Benchmark failed: " + res->error);
                }
            });
    }

    void action_hf_search(const std::string & query) {
        if (query.empty()) {
            discover_showing_hf_ = false;
            hf_results_.clear();
            discover_sel_ = 0;
            push_toast(toast_level::INFO, "Showing curated Starter Catalog.");
            return;
        }
        auto results = std::make_shared<std::vector<hf_model_summary>>();
        auto err = std::make_shared<std::string>();
        start_bg_job(
            "Searching HF: " + query,
            [query, results, err]() {
                *results = search_hf_models(query, 25, *err);
            },
            [this, query, results, err]() {
                if (!err->empty()) {
                    push_toast(toast_level::ERR, *err);
                    return;
                }
                hf_results_ = std::move(*results);
                discover_showing_hf_ = true;
                discover_in_quants_ = false;
                discover_sel_ = 0;
                push_toast(toast_level::OK, "Found " + std::to_string(hf_results_.size()) + " GGUF repos for '" + query + "'.");
            });
    }

    void action_open_repo_quants(const std::string & repo_id) {
        const hardware_info hw = hw_;
        auto files = std::make_shared<std::vector<hf_gguf_file>>();
        auto err = std::make_shared<std::string>();
        start_bg_job(
            "Listing quants: " + repo_id,
            [repo_id, hw, files, err]() {
                *files = list_hf_ggufs(repo_id, hw, *err);
            },
            [this, repo_id, files, err]() {
                if (!err->empty()) {
                    push_toast(toast_level::ERR, *err);
                    return;
                }
                if (files->empty()) {
                    push_toast(toast_level::WARN, "No GGUF files found in " + repo_id);
                    return;
                }
                active_repo_ = repo_id;
                repo_quants_ = std::move(*files);
                discover_in_quants_ = true;
                quant_sel_ = best_recommended_quant_index();
                push_toast(toast_level::OK, "Loaded " + std::to_string(repo_quants_.size()) + " GGUF quants for " + repo_id);
            });
    }

    size_t best_recommended_quant_index() const {
        size_t best = 0;
        bool found_gpu = false;
        for (size_t i = 0; i < repo_quants_.size(); ++i) {
            const auto & f = repo_quants_[i];
            if (f.is_mmproj || f.is_draft) continue;
            if (f.fit.verdict == fit_verdict::FITS_GPU) {
                // Prefer Q4_K_M or largest GPU-fitting quant (list is sorted ascending by size)
                if (!found_gpu || f.quant_label == "Q4_K_M" || f.quant_label == "Q5_K_M" || f.quant_label == "Q6_K" || f.quant_label == "Q8_0") {
                    best = i;
                    found_gpu = true;
                }
            }
        }
        return best;
    }

    void action_pull_in_tui(const std::string & spec, const std::string & explicit_file = "") {
        auto res = std::make_shared<pull_result>();

        const bool started = start_bg_job(
            "Pulling " + spec,
            [spec, explicit_file, res](const std::shared_ptr<bg_job_state> & st) {
                auto log_fn = [st](const std::string & msg) {
                    if (st) {
                        append_bg_log_to(st, msg);
                    }
                };
                log_fn("Target directory: " + get_newt_models_dir());
                *res = pull_model(spec, explicit_file, "", log_fn);
            },
            [this, res]() {
                if (res->ok) {
                    append_bg_log("✓ Downloaded cleanly to: " + res->local_path);
                    reload_models();
                    push_toast(toast_level::OK, "Pulled " + fs::path(res->local_path).filename().string());
                    if (modal_ == modal_kind::PULL_PROGRESS) {
                        modal_ = modal_kind::NONE;
                        tab_ = tui_tab::MODELS;
                    }
                } else {
                    append_bg_log("✗ Error: " + res->error);
                    push_toast(toast_level::ERR, "Pull failed: " + res->error);
                }
            });
        if (started) {
            pull_spec_label_ = explicit_file.empty() ? spec : (spec + " / " + explicit_file);
            modal_ = modal_kind::PULL_PROGRESS;
        }
    }

    void action_deep_scan() {
        if (inspected_path_.empty()) {
            push_toast(toast_level::WARN, "No GGUF loaded in Doctor.");
            return;
        }
        const std::string path = inspected_path_;
        auto result = std::make_shared<gguf_inspection>();
        start_bg_job(
            "Deep NaN/Inf scan",
            [path, result]() {
                *result = inspect_gguf(path, true);
            },
            [this, result]() {
                inspected_ = std::move(*result);
                if (inspected_.valid()) {
                    push_toast(toast_level::OK, "Deep scan complete: no NaN/Inf or fatal errors found.");
                } else {
                    push_toast(toast_level::ERR, "Deep scan found errors — see Doctor diagnostics.");
                }
            });
    }

    void action_open_repair_preview(bool inject_tpl, const std::string & tpl_spec) {
        if (inspected_path_.empty()) {
            push_toast(toast_level::WARN, "No GGUF loaded in Doctor.");
            return;
        }
        pending_repair_opts_ = gguf_repair_options{};
        pending_repair_opts_.dry_run = true;
        pending_repair_opts_.create_backup = true;
        if (inject_tpl) {
            pending_repair_opts_.inject_chat_template = true;
            pending_repair_opts_.chat_template_spec = tpl_spec;
        }
        repair_preview_res_ = repair_gguf(inspected_path_, pending_repair_opts_);
        modal_ = modal_kind::REPAIR_PREVIEW;
    }

    void action_execute_repair() {
        if (inspected_path_.empty()) return;
        const std::string path = inspected_path_;
        gguf_repair_options opts = pending_repair_opts_;
        opts.dry_run = false;
        modal_ = modal_kind::NONE;

        auto res = std::make_shared<gguf_repair_result>();
        start_bg_job(
            "Repairing GGUF",
            [path, opts, res]() {
                *res = repair_gguf(path, opts);
            },
            [this, path, res]() {
                if (res->ok) {
                    inspected_ = inspect_gguf(path, false);
                    reload_models();
                    if (res->modified) {
                        push_toast(toast_level::OK, "Repaired GGUF (" + std::to_string(res->actions.size()) + " action(s), backup saved).");
                    } else {
                        push_toast(toast_level::INFO, "GGUF is already healthy — no changes needed.");
                    }
                } else {
                    push_toast(toast_level::ERR, "Repair failed: " + res->error);
                }
            });
    }

    void action_merge_shards() {
        if (inspected_path_.empty() || inspected_.split_count <= 1) {
            push_toast(toast_level::WARN, "Selected model is not a split multi-shard GGUF.");
            return;
        }
        if (!inspected_.missing_shards.empty()) {
            push_toast(toast_level::ERR, "Cannot merge: missing " + std::to_string(inspected_.missing_shards.size()) + " shard(s).");
            return;
        }
        std::string prefix;
        uint32_t idx = 0, tot = 0;
        if (!parse_split_filename(inspected_path_, prefix, idx, tot)) {
            push_toast(toast_level::ERR, "Could not parse split shard filename.");
            return;
        }
        const std::string first_shard = inspected_.shard_paths.empty() ? inspected_path_ : inspected_.shard_paths[0];
        const std::string out_path = prefix + "-merged.gguf";
        const std::string argv0_copy = argv0_;
        auto ok = std::make_shared<bool>(false);
        auto err = std::make_shared<std::string>();

        start_bg_job(
            "Merging " + std::to_string(tot) + " shards",
            [argv0_copy, first_shard, out_path, ok, err]() {
                *ok = merge_gguf_shards(argv0_copy, first_shard, out_path, *err);
            },
            [this, out_path, ok, err]() {
                if (*ok) {
                    reload_models();
                    push_toast(toast_level::OK, "Merged shards -> " + fs::path(out_path).filename().string());
                } else {
                    push_toast(toast_level::ERR, "Merge failed: " + *err);
                }
            });
    }

    // ========================================================================
    // Chat Streaming Actions
    // ========================================================================

    void action_send_chat_prompt() {
        const std::string raw = chat_input_.value;
        std::string trimmed = raw;
        while (!trimmed.empty() && std::isspace(static_cast<unsigned char>(trimmed.front()))) trimmed.erase(trimmed.begin());
        while (!trimmed.empty() && std::isspace(static_cast<unsigned char>(trimmed.back()))) trimmed.pop_back();
        if (trimmed.empty()) {
            return;
        }

        chat_prompt_history_.push_back(trimmed);
        if (chat_prompt_history_.size() > 50) chat_prompt_history_.erase(chat_prompt_history_.begin());
        chat_hist_idx_ = chat_prompt_history_.size();
        chat_input_.clear();

        // Slash commands inside Chat composer
        if (trimmed == "/clear") {
            chat_messages_.clear();
            chat_scroll_ = 0;
            push_toast(toast_level::INFO, "Conversation cleared.");
            return;
        }
        if (trimmed == "/think") {
            show_thinking_ = !show_thinking_;
            cfg_.show_thinking = show_thinking_;
            push_toast(toast_level::INFO, std::string("Thinking blocks: ") + (show_thinking_ ? "visible" : "collapsed"));
            return;
        }
        if (trimmed.rfind("/temp ", 0) == 0) {
            try {
                const double t = std::stod(trimmed.substr(6));
                chat_temp_ = std::max(0.0, std::min(2.0, t));
                std::ostringstream oss;
                oss << "Temperature set to " << std::fixed << std::setprecision(2) << chat_temp_;
                push_toast(toast_level::OK, oss.str());
            } catch (...) {
                push_toast(toast_level::WARN, "Usage: /temp <0.0..2.0>");
            }
            return;
        }
        if (trimmed.rfind("/system ", 0) == 0) {
            chat_system_prompt_ = trimmed.substr(8);
            push_toast(toast_level::OK, "System prompt updated.");
            return;
        }
        if (trimmed == "/cli") {
            if (const local_model * m = selected_model()) {
                action_launch_cli(*m, get_profile_for(*m));
            }
            return;
        }

        const server_record * srv = active_chat_server();
        if (!srv) {
            push_toast(toast_level::WARN, "No managed server running. Press [s] to boot a server for the selected model.");
            return;
        }
        if (!srv->healthy) {
            push_toast(toast_level::WARN, "Server is still loading model — wait for ● Healthy then try again.");
            return;
        }
        if (chat_streaming_.load(std::memory_order_acquire)) {
            push_toast(toast_level::WARN, "Already generating — press [Esc] to stop current stream.");
            return;
        }
        // Drain a just-completed reply before appending the next user prompt.
        drain_chat_completion();

        chat_message user_msg;
        user_msg.role = "user";
        user_msg.content = trimmed;
        chat_messages_.push_back(std::move(user_msg));
        chat_follow_ = true;

        chat_stream_request req;
        req.host = srv->host;
        req.port = srv->port;
        req.system_prompt = chat_system_prompt_;
        req.history = chat_messages_;
        req.temperature = chat_temp_;
        req.max_tokens = 2048;

        if (chat_thread_.joinable()) {
            chat_thread_.join();
        }
        {
            std::lock_guard<std::mutex> lk(chat_mu_);
            chat_live_raw_.clear();
            chat_live_reasoning_.clear();
            chat_live_tokens_ = 0;
            chat_stream_started_ = std::chrono::steady_clock::now();
            chat_pending_result_ = chat_stream_result{};
        }
        chat_cancel_.store(false, std::memory_order_release);
        chat_finished_.store(false, std::memory_order_release);
        chat_streaming_.store(true, std::memory_order_release);

        chat_thread_ = std::thread([this, req]() {
            chat_stream_result res = stream_chat_completion(
                req,
                chat_cancel_,
                [this](const std::string & content_delta, const std::string & reasoning_delta) {
                    std::lock_guard<std::mutex> lk(chat_mu_);
                    chat_live_raw_ += content_delta;
                    chat_live_reasoning_ += reasoning_delta;
                    ++chat_live_tokens_;
                });
            {
                std::lock_guard<std::mutex> lk(chat_mu_);
                chat_pending_result_ = std::move(res);
            }
            chat_finished_.store(true, std::memory_order_release);
            chat_streaming_.store(false, std::memory_order_release);
        });
    }

    void drain_chat_completion() {
        if (!chat_finished_.exchange(false)) {
            return;
        }
        if (chat_thread_.joinable()) {
            chat_thread_.join();
        }
        chat_stream_result res;
        {
            std::lock_guard<std::mutex> lk(chat_mu_);
            res = std::move(chat_pending_result_);
            chat_live_raw_.clear();
            chat_live_reasoning_.clear();
        }
        if (res.ok || res.cancelled) {
            if (!res.content.empty() || !res.thinking.empty()) {
                chat_message asst;
                asst.role = "assistant";
                asst.content = res.content;
                asst.thinking = res.thinking;
                asst.tok_per_sec = res.tok_per_sec;
                asst.completion_tokens = res.completion_tokens;
                asst.elapsed_sec = res.elapsed_sec;
                chat_messages_.push_back(std::move(asst));
            }
            if (res.cancelled) {
                push_toast(toast_level::INFO, "Generation cancelled.");
            }
        } else if (!res.error.empty()) {
            push_toast(toast_level::ERR, res.error);
        }
    }

    // ========================================================================
    // Modal Builders (Command Palette, Launch Configurator)
    // ========================================================================

    void open_command_palette() {
        palette_query_.clear();
        palette_sel_ = 0;
        rebuild_palette_items();
        modal_ = modal_kind::PALETTE;
    }

    void rebuild_palette_items() {
        all_palette_.clear();
        all_palette_.push_back({ "View",   "Go to Models Hub",              "1",      [this]() { tab_ = tui_tab::MODELS; } });
        all_palette_.push_back({ "View",   "Go to Live Chat Playground",    "2",      [this]() { tab_ = tui_tab::CHAT; } });
        all_palette_.push_back({ "View",   "Go to Discover & Pull",         "3",      [this]() { tab_ = tui_tab::DISCOVER; } });
        all_palette_.push_back({ "View",   "Go to GGUF Doctor",             "4",      [this]() { tab_ = tui_tab::DOCTOR; } });
        all_palette_.push_back({ "View",   "Go to Live Ops & Telemetry",    "5",      [this]() { tab_ = tui_tab::OPS; } });

        all_palette_.push_back({ "Action", "Configure Launch Settings",     "c",      [this]() { open_launch_configurator(); } });
        all_palette_.push_back({ "Action", "Benchmark Selected Model",      "b",      [this]() { action_benchmark(); } });
        all_palette_.push_back({ "Action", "Exact Memory Fit Check",        "f",      [this]() { action_exact_fit(); } });
        all_palette_.push_back({ "Action", "Pull Model by Alias / HF Repo", "p",      [this]() { open_text_modal("Pull Model", "Alias (qwen3, llama3.2) or org/repo[:quant]", "", [this](const std::string & s) { if (!s.empty()) action_pull_in_tui(s); }); } });
        all_palette_.push_back({ "Action", "Add Model Scan Folder",         "a",      [this]() { open_add_folder_modal(); } });
        all_palette_.push_back({ "Action", "Refresh Models & Hardware",     "Ctrl+R", [this]() { hw_ = detect_hardware(false); reload_models(); servers_ = list_servers(true); push_toast(toast_level::OK, "Refreshed hardware, models & servers."); } });
        all_palette_.push_back({ "Action", "Stop All Managed Servers",      "X",      [this]() { std::string e; if (stop_server(0, e)) { servers_ = list_servers(false); push_toast(toast_level::OK, "Stopped all servers."); } else push_toast(toast_level::WARN, e); } });

        all_palette_.push_back({ "Theme",  "Switch Theme: Emerald (Default)", "",     [this]() { apply_theme(tui_theme_id::EMERALD); } });
        all_palette_.push_back({ "Theme",  "Switch Theme: Midnight Indigo",   "",     [this]() { apply_theme(tui_theme_id::MIDNIGHT); } });
        all_palette_.push_back({ "Theme",  "Switch Theme: Amber Phosphor",    "",     [this]() { apply_theme(tui_theme_id::AMBER); } });
        all_palette_.push_back({ "Theme",  "Switch Theme: High-Contrast Mono","",     [this]() { apply_theme(tui_theme_id::MONO); } });

        all_palette_.push_back({ "Help",   "Open Keyboard & Mouse Shortcuts", "?",    [this]() { modal_ = modal_kind::HELP; } });
        all_palette_.push_back({ "System", "Quit Newt",                       "q",    [this]() { running_ = false; } });

        // Add direct jump/run entries for discovered local models
        for (size_t i = 0; i < models_.size() && i < 20; ++i) {
            const std::string name = models_[i].name;
            const std::string path = models_[i].path;
            all_palette_.push_back({
                "Model",
                "Select & Inspect: " + name + " (" + models_[i].info.quant_label + ")",
                "",
                [this, path]() {
                    model_filter_.clear();
                    rebuild_filtered_models();
                    for (size_t k = 0; k < filtered_model_indices_.size(); ++k) {
                        if (models_[filtered_model_indices_[k]].path == path) {
                            model_sel_ = k;
                            inspected_ = models_[filtered_model_indices_[k]].info;
                            inspected_path_ = path;
                            tab_ = tui_tab::MODELS;
                            break;
                        }
                    }
                }
            });
        }

        filter_palette_items();
    }

    void filter_palette_items() {
        filtered_palette_.clear();
        std::vector<std::pair<int, size_t>> scored;
        for (size_t i = 0; i < all_palette_.size(); ++i) {
            const int sc = fuzzy_score(palette_query_.value, all_palette_[i].category + " " + all_palette_[i].label);
            if (sc >= 0) {
                scored.emplace_back(sc, i);
            }
        }
        std::stable_sort(scored.begin(), scored.end(), [](const auto & a, const auto & b) {
            return a.first > b.first;
        });
        for (const auto & s : scored) {
            filtered_palette_.push_back(s.second);
        }
        if (palette_sel_ >= filtered_palette_.size()) {
            palette_sel_ = filtered_palette_.empty() ? 0 : filtered_palette_.size() - 1;
        }
    }

    void apply_theme(tui_theme_id id) {
        scr_.set_theme(id);
        cfg_.theme = theme_id_name(id);
        if (!headless_) {
            save_config(cfg_);
        }
        push_toast(toast_level::OK, "Theme switched to " + scr_.palette().name);
    }

    void open_launch_configurator() {
        const local_model * m = selected_model();
        if (!m) {
            push_toast(toast_level::WARN, "Select a model first.");
            return;
        }
        launch_profile_ = get_profile_for(*m);
        launch_field_sel_ = 0;
        modal_ = modal_kind::LAUNCH_CONFIG;
    }

    void open_text_modal(
        const std::string & title,
        const std::string & subtitle,
        const std::string & initial,
        std::function<void(const std::string &)> on_submit) {

        text_modal_title_ = title;
        text_modal_subtitle_ = subtitle;
        text_modal_field_.set(initial);
        text_modal_submit_ = std::move(on_submit);
        modal_ = modal_kind::TEXT_INPUT;
    }

    void open_add_folder_modal() {
        open_text_modal(
            "Add Model Folder",
            "Enter a directory containing .gguf models (saved in ~/.newt/config.json):",
            "",
            [this](const std::string & raw) {
                std::string dir = raw;
                if (!dir.empty() && dir[0] == '~') {
                    dir = get_home_dir() + dir.substr(1);
                }
                std::error_code ec;
                if (!fs::is_directory(dir, ec)) {
                    push_toast(toast_level::ERR, "Directory not found: " + dir);
                    return;
                }
                if (std::find(cfg_.extra_dirs.begin(), cfg_.extra_dirs.end(), dir) == cfg_.extra_dirs.end()) {
                    cfg_.extra_dirs.push_back(dir);
                    save_config(cfg_);
                }
                reload_models();
                push_toast(toast_level::OK, "Added folder & scanned: " + dir);
            });
    }

    // ========================================================================
    // Input Event Routing
    // ========================================================================

    void handle_event(const tui_event & ev) {
        if (ev.key == tui_key::EXIT_SIGNAL) {
            running_ = false;
            return;
        }
        if (ev.key == tui_key::CTRL_C) {
            const auto now = std::chrono::steady_clock::now();
            if (ctrl_c_armed_ && now <= ctrl_c_armed_until_) {
                running_ = false;
                return;
            }
            if (chat_streaming_.load()) {
                chat_cancel_.store(true);
            }
            ctrl_c_armed_ = true;
            ctrl_c_armed_until_ = now + std::chrono::milliseconds(2500);
            push_toast(toast_level::WARN, "Press Ctrl+C again to quit");
            return;
        }
        if (ev.key != tui_key::RESIZE && ev.key != tui_key::NONE) {
            ctrl_c_armed_ = false;
        }
        if (ev.key == tui_key::RESIZE) {
            scr_.force_full_redraw();
            return;
        }
        if (ev.key == tui_key::CTRL_L) {
            scr_.force_full_redraw();
            return;
        }

        // Active modal owns input first
        if (modal_ != modal_kind::NONE) {
            handle_modal_event(ev);
            return;
        }

        // Global shortcuts that work anywhere (even inside Chat tab)
        if (ev.key == tui_key::CTRL_K || ev.key == tui_key::CTRL_P) {
            open_command_palette();
            return;
        }
        if (ev.key == tui_key::F1) {
            modal_ = modal_kind::HELP;
            return;
        }
        if (ev.key == tui_key::CTRL_R) {
            hw_ = detect_hardware(false);
            reload_models();
            servers_ = list_servers(true);
            refresh_selected_server_logs();
            push_toast(toast_level::OK, "Refreshed hardware, models & servers.");
            return;
        }

        // Mouse click on top navigation bar switches tabs from anywhere
        if (ev.key == tui_key::MOUSE && ev.mouse_action == tui_mouse_action::PRESS && ev.mouse_button == 0) {
            for (const auto & th : tab_hits_) {
                if (th.bounds.contains(ev.mouse_row, ev.mouse_col)) {
                    tab_ = th.tab;
                    if (tab_ == tui_tab::DOCTOR) {
                        if (const local_model * m = selected_model()) {
                            inspected_ = m->info;
                            inspected_path_ = m->path;
                        }
                    } else if (tab_ == tui_tab::OPS) {
                        servers_ = list_servers(true);
                        refresh_selected_server_logs();
                    }
                    return;
                }
            }
        }

        // Active inline filter/search bar owns typing
        if (inline_search_active_) {
            handle_inline_search_event(ev);
            return;
        }

        // Chat tab routes typing directly to composer unless empty + navigation
        if (tab_ == tui_tab::CHAT) {
            handle_chat_tab_event(ev);
            return;
        }

        // Global non-typing navigation
        if (ev.key == tui_key::TAB) {
            tab_ = static_cast<tui_tab>((static_cast<int>(tab_) + 1) % 5);
            on_tab_entered();
            return;
        }
        if (ev.key == tui_key::SHIFT_TAB) {
            tab_ = static_cast<tui_tab>((static_cast<int>(tab_) + 4) % 5);
            on_tab_entered();
            return;
        }
        if (ev.key == tui_key::CHAR) {
            if (ev.ch == 'q' || ev.ch == 'Q') { running_ = false; return; }
            if (ev.ch == '?') { modal_ = modal_kind::HELP; return; }
            if (ev.ch == ':') { open_command_palette(); return; }
            if (ev.ch == 'T') { scr_.cycle_theme(); cfg_.theme = theme_id_name(scr_.theme()); save_config(cfg_); push_toast(toast_level::OK, "Theme: " + scr_.palette().name); return; }
            if (ev.ch >= '1' && ev.ch <= '5') {
                tab_ = static_cast<tui_tab>(ev.ch - '1');
                on_tab_entered();
                return;
            }
        }

        switch (tab_) {
            case tui_tab::MODELS:   handle_models_event(ev);   break;
            case tui_tab::CHAT:     handle_chat_tab_event(ev); break;
            case tui_tab::DISCOVER: handle_discover_event(ev); break;
            case tui_tab::DOCTOR:   handle_doctor_event(ev);   break;
            case tui_tab::OPS:      handle_ops_event(ev);      break;
        }
    }

    void on_tab_entered() {
        if (tab_ == tui_tab::DOCTOR) {
            if (const local_model * m = selected_model()) {
                if (inspected_path_ != m->path) {
                    inspected_ = m->info;
                    inspected_path_ = m->path;
                    kv_scroll_ = 0;
                    tensor_scroll_ = 0;
                }
            }
        } else if (tab_ == tui_tab::OPS) {
            servers_ = list_servers(true);
            refresh_selected_server_logs();
        } else if (tab_ == tui_tab::CHAT) {
            auto_attach_chat_server();
        }
    }

    void handle_inline_search_event(const tui_event & ev) {
        if (ev.key == tui_key::ESC) {
            inline_search_active_ = false;
            return;
        }
        if (ev.key == tui_key::ENTER) {
            inline_search_active_ = false;
            if (tab_ == tui_tab::DISCOVER) {
                action_hf_search(discover_search_.value);
            }
            return;
        }
        if (tab_ == tui_tab::MODELS) {
            model_filter_.handle_key(ev);
            rebuild_filtered_models();
        } else if (tab_ == tui_tab::DISCOVER) {
            discover_search_.handle_key(ev);
        } else if (tab_ == tui_tab::DOCTOR) {
            doctor_filter_.handle_key(ev);
            kv_scroll_ = 0;
            tensor_scroll_ = 0;
        } else if (tab_ == tui_tab::OPS) {
            log_filter_.handle_key(ev);
        }
    }

    void handle_models_event(const tui_event & ev) {
        // Mouse wheel & list click
        if (ev.key == tui_key::MOUSE) {
            if (ev.mouse_action == tui_mouse_action::SCROLL_UP && model_sel_ > 0) {
                --model_sel_;
            } else if (ev.mouse_action == tui_mouse_action::SCROLL_DOWN && model_sel_ + 1 < filtered_model_indices_.size()) {
                ++model_sel_;
            } else if (ev.mouse_action == tui_mouse_action::PRESS && ev.mouse_button == 0 && left_list_rect_.contains(ev.mouse_row, ev.mouse_col)) {
                const int rel = ev.mouse_row - left_list_rect_.r;
                const size_t idx = model_scroll_ + static_cast<size_t>(rel);
                if (idx < filtered_model_indices_.size()) {
                    if (idx == model_sel_) {
                        // Second click opens Launch Configurator
                        open_launch_configurator();
                    } else {
                        model_sel_ = idx;
                    }
                }
            }
            return;
        }

        const size_t n = filtered_model_indices_.size();
        switch (ev.key) {
            case tui_key::UP:
                if (model_sel_ > 0) --model_sel_;
                return;
            case tui_key::DOWN:
                if (model_sel_ + 1 < n) ++model_sel_;
                return;
            case tui_key::PAGE_UP:
                model_sel_ = model_sel_ > 8 ? (model_sel_ - 8) : 0;
                return;
            case tui_key::PAGE_DOWN:
                model_sel_ = n > 0 ? std::min(n - 1, model_sel_ + 8) : 0;
                return;
            case tui_key::HOME:
                model_sel_ = 0;
                return;
            case tui_key::END:
                if (n > 0) model_sel_ = n - 1;
                return;
            case tui_key::ENTER:
                if (const local_model * m = selected_model()) {
                    action_launch_cli(*m, get_profile_for(*m));
                } else {
                    tab_ = tui_tab::DISCOVER;
                }
                return;
            default:
                break;
        }

        if (ev.key == tui_key::CHAR) {
            switch (ev.ch) {
                case 'j': if (model_sel_ + 1 < n) ++model_sel_; return;
                case 'k': if (model_sel_ > 0) --model_sel_; return;
                case 'g': model_sel_ = 0; return;
                case 'G': if (n > 0) model_sel_ = n - 1; return;
                case '/': inline_search_active_ = true; return;
                case 'o': {
                    static const char * kSorts[4] = { "fit", "name", "size", "quant" };
                    int cur = 0;
                    for (int i = 0; i < 4; ++i) if (sort_mode_ == kSorts[i]) cur = i;
                    sort_mode_ = kSorts[(cur + 1) % 4];
                    cfg_.sort_mode = sort_mode_;
                    rebuild_filtered_models();
                    push_toast(toast_level::INFO, "Sorted models by: " + sort_mode_);
                    return;
                }
                case 'c': open_launch_configurator(); return;
                case ' ':
                    if (const local_model * m = selected_model()) {
                        // Quick TUI Chat: connect or start server and jump to Tab 2
                        const server_record * existing = nullptr;
                        for (const auto & s : servers_) {
                            if (s.model_path == m->path) { existing = &s; break; }
                        }
                        if (existing) {
                            chat_server_pid_ = existing->pid;
                            tab_ = tui_tab::CHAT;
                        } else {
                            action_start_server(*m, get_profile_for(*m), true);
                        }
                    }
                    return;
                case 's':
                    if (const local_model * m = selected_model()) {
                        action_start_server(*m, get_profile_for(*m), false);
                    }
                    return;
                case 'b': action_benchmark(); return;
                case 'f': action_exact_fit(); return;
                case 'i':
                    if (const local_model * m = selected_model()) {
                        inspected_ = m->info;
                        inspected_path_ = m->path;
                        tab_ = tui_tab::DOCTOR;
                    }
                    return;
                case 'd':
                    if (selected_model()) {
                        modal_ = modal_kind::CONFIRM_DELETE;
                    }
                    return;
                case 'a': open_add_folder_modal(); return;
                case 'p':
                    open_text_modal("Pull Model", "Alias (qwen3, llama3.2, gemma3) or org/repo[:quant]:", "",
                        [this](const std::string & s) { if (!s.empty()) action_pull_in_tui(s); });
                    return;
                case 'r':
                    hw_ = detect_hardware(false);
                    reload_models();
                    push_toast(toast_level::OK, "Rescanned " + std::to_string(models_.size()) + " models.");
                    return;
                default: break;
            }
        }
    }

    void handle_chat_tab_event(const tui_event & ev) {
        if (ev.key == tui_key::MOUSE) {
            if (ev.mouse_action == tui_mouse_action::SCROLL_UP) {
                chat_follow_ = false;
                chat_scroll_ = chat_scroll_ > 3 ? (chat_scroll_ - 3) : 0;
            } else if (ev.mouse_action == tui_mouse_action::SCROLL_DOWN) {
                chat_scroll_ += 3;
            }
            return;
        }
        if (ev.key == tui_key::CTRL_T) {
            show_thinking_ = !show_thinking_;
            cfg_.show_thinking = show_thinking_;
            push_toast(toast_level::INFO, std::string("Thinking display: ") + (show_thinking_ ? "Expanded" : "Collapsed"));
            return;
        }
        if (ev.key == tui_key::TAB) {
            tab_ = tui_tab::DISCOVER;
            on_tab_entered();
            return;
        }
        if (ev.key == tui_key::SHIFT_TAB) {
            tab_ = tui_tab::MODELS;
            on_tab_entered();
            return;
        }
        if (ev.key == tui_key::ESC) {
            if (chat_streaming_.load()) {
                chat_cancel_.store(true);
            } else if (!chat_input_.value.empty()) {
                chat_input_.clear();
            } else {
                tab_ = tui_tab::MODELS;
            }
            return;
        }
        if (ev.key == tui_key::PAGE_UP) {
            chat_follow_ = false;
            chat_scroll_ = chat_scroll_ > 8 ? (chat_scroll_ - 8) : 0;
            return;
        }
        if (ev.key == tui_key::PAGE_DOWN) {
            chat_scroll_ += 8;
            return;
        }

        // When no server is attached and composer is empty, offer instant 1-key boot
        if (!active_chat_server() && chat_input_.value.empty()) {
            if (ev.key == tui_key::ENTER || (ev.key == tui_key::CHAR && (ev.ch == 's' || ev.ch == 'S'))) {
                if (const local_model * m = selected_model()) {
                    action_start_server(*m, get_profile_for(*m), true);
                } else {
                    push_toast(toast_level::WARN, "No local models yet — pull one from [3] Discover.");
                }
                return;
            }
            if (ev.key == tui_key::CHAR && (ev.ch == 'r' || ev.ch == 'R')) {
                if (const local_model * m = selected_model()) {
                    action_launch_cli(*m, get_profile_for(*m));
                }
                return;
            }
            if (ev.key == tui_key::CHAR && ev.ch == 'q') {
                running_ = false;
                return;
            }
            if (ev.key == tui_key::CHAR && ev.ch >= '1' && ev.ch <= '5') {
                tab_ = static_cast<tui_tab>(ev.ch - '1');
                on_tab_entered();
                return;
            }
        }

        if (ev.key == tui_key::ENTER) {
            action_send_chat_prompt();
            return;
        }
        if (ev.key == tui_key::UP) {
            if (!chat_prompt_history_.empty() && chat_hist_idx_ > 0) {
                --chat_hist_idx_;
                chat_input_.set(chat_prompt_history_[chat_hist_idx_]);
            }
            return;
        }
        if (ev.key == tui_key::DOWN) {
            if (chat_hist_idx_ + 1 < chat_prompt_history_.size()) {
                ++chat_hist_idx_;
                chat_input_.set(chat_prompt_history_[chat_hist_idx_]);
            } else {
                chat_hist_idx_ = chat_prompt_history_.size();
                chat_input_.clear();
            }
            return;
        }

        chat_input_.handle_key(ev);
    }

    void handle_discover_event(const tui_event & ev) {
        if (ev.key == tui_key::MOUSE) {
            if (discover_in_quants_) {
                if (ev.mouse_action == tui_mouse_action::SCROLL_UP && quant_sel_ > 0) --quant_sel_;
                if (ev.mouse_action == tui_mouse_action::SCROLL_DOWN && quant_sel_ + 1 < repo_quants_.size()) ++quant_sel_;
                if (ev.mouse_action == tui_mouse_action::PRESS && ev.mouse_button == 0 && left_list_rect_.contains(ev.mouse_row, ev.mouse_col)) {
                    const size_t idx = quant_scroll_ + static_cast<size_t>(ev.mouse_row - left_list_rect_.r);
                    if (idx < repo_quants_.size()) quant_sel_ = idx;
                }
            } else {
                const size_t total = discover_showing_hf_ ? hf_results_.size() : builtin_catalog().size();
                if (ev.mouse_action == tui_mouse_action::SCROLL_UP && discover_sel_ > 0) --discover_sel_;
                if (ev.mouse_action == tui_mouse_action::SCROLL_DOWN && discover_sel_ + 1 < total) ++discover_sel_;
                if (ev.mouse_action == tui_mouse_action::PRESS && ev.mouse_button == 0 && left_list_rect_.contains(ev.mouse_row, ev.mouse_col)) {
                    const size_t idx = discover_scroll_ + static_cast<size_t>(ev.mouse_row - left_list_rect_.r);
                    if (idx < total) discover_sel_ = idx;
                }
            }
            return;
        }

        if (discover_in_quants_) {
            const size_t n = repo_quants_.size();
            if (ev.key == tui_key::ESC || ev.key == tui_key::BACKSPACE || ev.key == tui_key::LEFT) {
                discover_in_quants_ = false;
                return;
            }
            if (ev.key == tui_key::UP || (ev.key == tui_key::CHAR && ev.ch == 'k')) {
                if (quant_sel_ > 0) --quant_sel_;
                return;
            }
            if (ev.key == tui_key::DOWN || (ev.key == tui_key::CHAR && ev.ch == 'j')) {
                if (quant_sel_ + 1 < n) ++quant_sel_;
                return;
            }
            if (ev.key == tui_key::ENTER && quant_sel_ < n) {
                const auto & f = repo_quants_[quant_sel_];
                action_pull_in_tui(f.repo_id, f.filename);
                return;
            }
            return;
        }

        const size_t total = discover_showing_hf_ ? hf_results_.size() : builtin_catalog().size();
        if (ev.key == tui_key::UP || (ev.key == tui_key::CHAR && ev.ch == 'k')) {
            if (discover_sel_ > 0) --discover_sel_;
            return;
        }
        if (ev.key == tui_key::DOWN || (ev.key == tui_key::CHAR && ev.ch == 'j')) {
            if (discover_sel_ + 1 < total) ++discover_sel_;
            return;
        }
        if (ev.key == tui_key::PAGE_UP) {
            discover_sel_ = discover_sel_ > 8 ? (discover_sel_ - 8) : 0;
            return;
        }
        if (ev.key == tui_key::PAGE_DOWN && total > 0) {
            discover_sel_ = std::min(total - 1, discover_sel_ + 8);
            return;
        }
        if (ev.key == tui_key::ENTER && discover_sel_ < total) {
            const std::string repo = discover_showing_hf_
                ? hf_results_[discover_sel_].repo_id
                : builtin_catalog()[discover_sel_].hf_repo;
            action_open_repo_quants(repo);
            return;
        }
        if (ev.key == tui_key::CHAR) {
            if (ev.ch == '/') { inline_search_active_ = true; return; }
            if (ev.ch == 'c' && discover_showing_hf_) {
                discover_showing_hf_ = false;
                discover_search_.clear();
                discover_sel_ = 0;
                return;
            }
            if (ev.ch == 'p') {
                std::string def;
                if (!discover_showing_hf_ && discover_sel_ < builtin_catalog().size()) {
                    def = builtin_catalog()[discover_sel_].alias;
                } else if (discover_showing_hf_ && discover_sel_ < hf_results_.size()) {
                    def = hf_results_[discover_sel_].repo_id;
                }
                open_text_modal("Quick Pull Model", "Enter catalog alias or org/repo[:quant]:", def,
                    [this](const std::string & s) { if (!s.empty()) action_pull_in_tui(s); });
                return;
            }
        }
    }

    void handle_doctor_event(const tui_event & ev) {
        if (ev.key == tui_key::LEFT || (ev.key == tui_key::CHAR && ev.ch == 'h')) {
            doctor_view_ = static_cast<doctor_view>((static_cast<int>(doctor_view_) + 2) % 3);
            return;
        }
        if (ev.key == tui_key::RIGHT || (ev.key == tui_key::CHAR && ev.ch == 'l')) {
            doctor_view_ = static_cast<doctor_view>((static_cast<int>(doctor_view_) + 1) % 3);
            return;
        }

        if (ev.key == tui_key::MOUSE) {
            if (ev.mouse_action == tui_mouse_action::SCROLL_UP) {
                if (doctor_view_ == doctor_view::KV && kv_sel_ > 0) --kv_sel_;
                if (doctor_view_ == doctor_view::TENSORS && tensor_sel_ > 0) --tensor_sel_;
            } else if (ev.mouse_action == tui_mouse_action::SCROLL_DOWN) {
                if (doctor_view_ == doctor_view::KV) ++kv_sel_;
                if (doctor_view_ == doctor_view::TENSORS) ++tensor_sel_;
            }
            return;
        }

        if (doctor_view_ == doctor_view::KV) {
            if (ev.key == tui_key::UP || (ev.key == tui_key::CHAR && ev.ch == 'k')) { if (kv_sel_ > 0) --kv_sel_; return; }
            if (ev.key == tui_key::DOWN || (ev.key == tui_key::CHAR && ev.ch == 'j')) { ++kv_sel_; return; }
            if (ev.key == tui_key::PAGE_UP) { kv_sel_ = kv_sel_ > 10 ? kv_sel_ - 10 : 0; return; }
            if (ev.key == tui_key::PAGE_DOWN) { kv_sel_ += 10; return; }
            if (ev.key == tui_key::CHAR && ev.ch == '/') { inline_search_active_ = true; return; }
        } else if (doctor_view_ == doctor_view::TENSORS) {
            if (ev.key == tui_key::UP || (ev.key == tui_key::CHAR && ev.ch == 'k')) { if (tensor_sel_ > 0) --tensor_sel_; return; }
            if (ev.key == tui_key::DOWN || (ev.key == tui_key::CHAR && ev.ch == 'j')) { ++tensor_sel_; return; }
            if (ev.key == tui_key::PAGE_UP) { tensor_sel_ = tensor_sel_ > 12 ? tensor_sel_ - 12 : 0; return; }
            if (ev.key == tui_key::PAGE_DOWN) { tensor_sel_ += 12; return; }
            if (ev.key == tui_key::CHAR && ev.ch == '/') { inline_search_active_ = true; return; }
            if (ev.key == tui_key::CHAR && ev.ch == 'o') {
                tensor_sort_mode_ = (tensor_sort_mode_ + 1) % 3;
                static const char * kNames[3] = { "Size ↓", "Name ↑", "Type" };
                push_toast(toast_level::INFO, std::string("Tensors sorted by: ") + kNames[tensor_sort_mode_]);
                return;
            }
        }

        if (ev.key == tui_key::CHAR) {
            switch (ev.ch) {
                case 'r': action_open_repair_preview(false, ""); return;
                case 't':
                    template_sel_ = 0;
                    modal_ = modal_kind::TEMPLATE_PICKER;
                    return;
                case 'w': action_deep_scan(); return;
                case 'm': action_merge_shards(); return;
                case 'o':
                    if (doctor_view_ == doctor_view::OVERVIEW) {
                        open_text_modal("Inspect GGUF File", "Enter path to any local .gguf file:", inspected_path_,
                            [this](const std::string & p) {
                                if (!p.empty()) {
                                    inspected_ = inspect_gguf(p, false);
                                    inspected_path_ = p;
                                    kv_sel_ = 0;
                                    tensor_sel_ = 0;
                                    push_toast(inspected_.valid() ? toast_level::OK : toast_level::WARN, "Inspected " + fs::path(p).filename().string());
                                }
                            });
                    }
                    return;
                default: break;
            }
        }
    }

    void handle_ops_event(const tui_event & ev) {
        if (ev.key == tui_key::MOUSE) {
            if (ev.mouse_action == tui_mouse_action::SCROLL_UP) {
                log_follow_ = false;
                log_scroll_ = log_scroll_ > 3 ? (log_scroll_ - 3) : 0;
            } else if (ev.mouse_action == tui_mouse_action::SCROLL_DOWN) {
                log_scroll_ += 3;
            }
            return;
        }
        if (ev.key == tui_key::UP || (ev.key == tui_key::CHAR && ev.ch == 'k')) {
            if (server_sel_ > 0) { --server_sel_; refresh_selected_server_logs(); }
            return;
        }
        if (ev.key == tui_key::DOWN || (ev.key == tui_key::CHAR && ev.ch == 'j')) {
            if (server_sel_ + 1 < servers_.size()) { ++server_sel_; refresh_selected_server_logs(); }
            return;
        }
        if (ev.key == tui_key::PAGE_UP) {
            log_follow_ = false;
            log_scroll_ = log_scroll_ > 10 ? (log_scroll_ - 10) : 0;
            return;
        }
        if (ev.key == tui_key::PAGE_DOWN) {
            log_scroll_ += 10;
            return;
        }
        if (ev.key == tui_key::CHAR) {
            switch (ev.ch) {
                case 'f':
                    log_follow_ = !log_follow_;
                    if (log_follow_) log_scroll_ = selected_logs_.size();
                    push_toast(toast_level::INFO, std::string("Log auto-follow: ") + (log_follow_ ? "ON" : "OFF"));
                    return;
                case '/': inline_search_active_ = true; return;
                case 'c':
                    if (server_sel_ < servers_.size()) {
                        chat_server_pid_ = servers_[server_sel_].pid;
                        tab_ = tui_tab::CHAT;
                    }
                    return;
                case 's': open_launch_configurator(); return;
                case 'x':
                    if (server_sel_ < servers_.size()) {
                        const int64_t pid = servers_[server_sel_].pid;
                        std::string err;
                        if (stop_server(pid, err)) {
                            servers_ = list_servers(true);
                            refresh_selected_server_logs();
                            push_toast(toast_level::OK, "Stopped server PID " + std::to_string(pid));
                        } else {
                            push_toast(toast_level::ERR, err);
                        }
                    }
                    return;
                case 'X': {
                    std::string err;
                    if (stop_server(0, err)) {
                        servers_ = list_servers(false);
                        refresh_selected_server_logs();
                        push_toast(toast_level::OK, "Stopped all managed Newt servers.");
                    } else {
                        push_toast(toast_level::WARN, err);
                    }
                    return;
                }
                case 'r':
                    hw_ = detect_hardware(false);
                    record_telemetry_sample(hw_);
                    servers_ = list_servers(true);
                    refresh_selected_server_logs();
                    push_toast(toast_level::OK, "Refreshed hardware & server status.");
                    return;
                default: break;
            }
        }
    }

    void handle_modal_event(const tui_event & ev) {
        switch (modal_) {
            case modal_kind::HELP:
                if (ev.key == tui_key::ESC || ev.key == tui_key::ENTER ||
                    (ev.key == tui_key::CHAR && (ev.ch == '?' || ev.ch == 'q'))) {
                    modal_ = modal_kind::NONE;
                }
                return;

            case modal_kind::PALETTE:
                if (ev.key == tui_key::ESC) { modal_ = modal_kind::NONE; return; }
                if (ev.key == tui_key::UP) { if (palette_sel_ > 0) --palette_sel_; return; }
                if (ev.key == tui_key::DOWN) { if (palette_sel_ + 1 < filtered_palette_.size()) ++palette_sel_; return; }
                if (ev.key == tui_key::ENTER) {
                    if (palette_sel_ < filtered_palette_.size()) {
                        auto act = all_palette_[filtered_palette_[palette_sel_]].action;
                        modal_ = modal_kind::NONE;
                        if (act) act();
                    } else {
                        modal_ = modal_kind::NONE;
                    }
                    return;
                }
                if (palette_query_.handle_key(ev)) {
                    filter_palette_items();
                }
                return;

            case modal_kind::TEXT_INPUT:
                if (ev.key == tui_key::ESC) { modal_ = modal_kind::NONE; return; }
                if (ev.key == tui_key::ENTER) {
                    const std::string val = text_modal_field_.value;
                    auto cb = std::move(text_modal_submit_);
                    modal_ = modal_kind::NONE;
                    if (cb) cb(val);
                    return;
                }
                text_modal_field_.handle_key(ev);
                return;

            case modal_kind::CONFIRM_DELETE:
                if (ev.key == tui_key::ESC || (ev.key == tui_key::CHAR && (ev.ch == 'n' || ev.ch == 'N'))) {
                    modal_ = modal_kind::NONE;
                    return;
                }
                if (ev.key == tui_key::CHAR && (ev.ch == 'y' || ev.ch == 'Y')) {
                    if (const local_model * m = selected_model()) {
                        size_t n_files = 0;
                        uint64_t freed = 0;
                        std::string err;
                        if (remove_local_model(*m, n_files, freed, err)) {
                            push_toast(toast_level::OK, "Deleted " + std::to_string(n_files) + " file(s), freed " + format_bytes(freed));
                            reload_models();
                        } else {
                            push_toast(toast_level::ERR, err);
                        }
                    }
                    modal_ = modal_kind::NONE;
                }
                return;

            case modal_kind::REPAIR_PREVIEW:
                if (ev.key == tui_key::ESC || (ev.key == tui_key::CHAR && (ev.ch == 'n' || ev.ch == 'N'))) {
                    modal_ = modal_kind::NONE;
                    return;
                }
                if (ev.key == tui_key::ENTER || (ev.key == tui_key::CHAR && (ev.ch == 'y' || ev.ch == 'Y'))) {
                    if (repair_preview_res_.ok && repair_preview_res_.modified) {
                        action_execute_repair();
                    } else {
                        modal_ = modal_kind::NONE;
                    }
                }
                return;

            case modal_kind::TEMPLATE_PICKER: {
                static const char * kPresets[6] = { "auto", "chatml", "llama3", "gemma", "mistral", "deepseek" };
                if (ev.key == tui_key::ESC) { modal_ = modal_kind::NONE; return; }
                if (ev.key == tui_key::UP || (ev.key == tui_key::CHAR && ev.ch == 'k')) { if (template_sel_ > 0) --template_sel_; return; }
                if (ev.key == tui_key::DOWN || (ev.key == tui_key::CHAR && ev.ch == 'j')) { if (template_sel_ < 5) ++template_sel_; return; }
                if (ev.key == tui_key::ENTER) {
                    action_open_repair_preview(true, kPresets[template_sel_]);
                }
                return;
            }

            case modal_kind::PULL_PROGRESS:
                if (!bg_state_->running.load(std::memory_order_acquire) && (ev.key == tui_key::ESC || ev.key == tui_key::ENTER)) {
                    modal_ = modal_kind::NONE;
                }
                return;

            case modal_kind::LAUNCH_CONFIG:
                handle_launch_config_event(ev);
                return;

            case modal_kind::NONE:
                return;
        }
    }

    void handle_launch_config_event(const tui_event & ev) {
        const local_model * m = selected_model();
        if (!m || ev.key == tui_key::ESC) {
            modal_ = modal_kind::NONE;
            return;
        }
        constexpr int kNumFields = 8;
        if (ev.key == tui_key::UP || (ev.key == tui_key::CHAR && ev.ch == 'k')) {
            launch_field_sel_ = (launch_field_sel_ + kNumFields - 1) % kNumFields;
            return;
        }
        if (ev.key == tui_key::DOWN || (ev.key == tui_key::CHAR && ev.ch == 'j')) {
            launch_field_sel_ = (launch_field_sel_ + 1) % kNumFields;
            return;
        }
        const int dir = (ev.key == tui_key::RIGHT || (ev.key == tui_key::CHAR && (ev.ch == 'l' || ev.ch == ' '))) ? 1
                      : (ev.key == tui_key::LEFT  || (ev.key == tui_key::CHAR && ev.ch == 'h')) ? -1 : 0;
        if (dir != 0) {
            adjust_launch_field(*m, launch_field_sel_, dir);
            return;
        }
        if (ev.key == tui_key::CHAR && (ev.ch == 'w' || ev.ch == 'W')) {
            cfg_.model_profiles[m->path] = launch_profile_;
            save_config(cfg_);
            push_toast(toast_level::OK, "Saved launch profile for " + m->name);
            return;
        }
        if (ev.key == tui_key::ENTER) {
            cfg_.model_profiles[m->path] = launch_profile_;
            save_config(cfg_);
            const local_model copy = *m;
            const model_launch_profile prof = launch_profile_;
            modal_ = modal_kind::NONE;
            action_launch_cli(copy, prof);
            return;
        }
        if (ev.key == tui_key::CHAR && (ev.ch == 't' || ev.ch == 'T')) {
            cfg_.model_profiles[m->path] = launch_profile_;
            save_config(cfg_);
            const local_model copy = *m;
            const model_launch_profile prof = launch_profile_;
            modal_ = modal_kind::NONE;
            action_start_server(copy, prof, true);
            return;
        }
        if (ev.key == tui_key::CHAR && (ev.ch == 's' || ev.ch == 'S')) {
            cfg_.model_profiles[m->path] = launch_profile_;
            save_config(cfg_);
            const local_model copy = *m;
            const model_launch_profile prof = launch_profile_;
            modal_ = modal_kind::NONE;
            action_start_server(copy, prof, false);
            return;
        }
    }

    void adjust_launch_field(const local_model & m, int field, int dir) {
        switch (field) {
            case 0: { // Context length
                static const uint32_t kCtxs[7] = { 2048, 4096, 8192, 16384, 32768, 65536, 131072 };
                int idx = 1;
                for (int i = 0; i < 7; ++i) {
                    if (launch_profile_.ctx_size <= kCtxs[i]) { idx = i; break; }
                    idx = i;
                }
                idx = std::max(0, std::min(6, idx + dir));
                uint32_t next_ctx = kCtxs[idx];
                if (m.info.context_length > 0 && next_ctx > m.info.context_length) {
                    next_ctx = m.info.context_length;
                }
                launch_profile_.ctx_size = next_ctx;
                break;
            }
            case 1: { // GPU layers
                const int max_l = m.info.n_layers > 0 ? static_cast<int>(m.info.n_layers) : 64;
                if (launch_profile_.n_gpu_layers < 0 || launch_profile_.n_gpu_layers >= 999) {
                    launch_profile_.n_gpu_layers = (dir < 0) ? max_l : 999;
                } else {
                    int nl = launch_profile_.n_gpu_layers + dir * 4;
                    if (nl > max_l) nl = 999;
                    if (nl < 0) nl = 0;
                    launch_profile_.n_gpu_layers = nl;
                }
                break;
            }
            case 2: // Flash Attention
                launch_profile_.flash_attn = (launch_profile_.flash_attn == 1) ? 0 : 1;
                break;
            case 3: { // Speculative decoding
                static const char * kModes[6] = { "auto", "zaya", "mtp", "dflash2", "ngram", "off" };
                int idx = 0;
                for (int i = 0; i < 6; ++i) if (launch_profile_.spec_mode == kModes[i]) idx = i;
                idx = (idx + 6 + dir) % 6;
                launch_profile_.spec_mode = kModes[idx];
                break;
            }
            case 4: { // PLE Offload
                const int cur = launch_profile_.ple_offload + 1; // 0=auto, 1=off, 2=on
                launch_profile_.ple_offload = ((cur + 3 + dir) % 3) - 1;
                break;
            }
            case 5: { // Reasoning budget
                static const int32_t kBudgets[5] = { -1, 0, 512, 2048, 4096 };
                int idx = 0;
                for (int i = 0; i < 5; ++i) if (launch_profile_.reasoning_budget == kBudgets[i]) idx = i;
                idx = (idx + 5 + dir) % 5;
                launch_profile_.reasoning_budget = kBudgets[idx];
                break;
            }
            case 6: // Temperature
                launch_profile_.temperature = std::max(0.0, std::min(1.5, std::round((launch_profile_.temperature + dir * 0.1) * 10.0) / 10.0));
                break;
            case 7: // Server Port
                launch_profile_.port = std::max(1024, std::min(65535, launch_profile_.port + dir));
                break;
        }
    }

    // ========================================================================
    // Rendering Pipeline
    // ========================================================================

    void render() {
        scr_.begin_frame();
        tab_hits_.clear();
        left_list_rect_ = rect{};

        render_header();

        const int body_top = 3;
        const int body_h = std::max(6, scr_.height() - 4);
        switch (tab_) {
            case tui_tab::MODELS:   render_models_tab(body_top, body_h);   break;
            case tui_tab::CHAT:     render_chat_tab(body_top, body_h);     break;
            case tui_tab::DISCOVER: render_discover_tab(body_top, body_h); break;
            case tui_tab::DOCTOR:   render_doctor_tab(body_top, body_h);   break;
            case tui_tab::OPS:      render_ops_tab(body_top, body_h);      break;
        }

        render_footer();

        if (modal_ != modal_kind::NONE) {
            scr_.dim_backdrop();
            render_modal();
        }

        render_toasts();
        scr_.flush();
    }

    void render_header() {
        const auto & p = scr_.palette();
        const int W = scr_.width();

        // Row 1: Brand + Tab Pills + Live Hardware Pill
        scr_.fill_rect(1, 1, W, 1, { p.fg_primary, p.bg_header, ATTR_NONE });

        int col = 2;
        col += scr_.put_text(1, col, 12, "◆ newt", { p.accent_hi, p.bg_header, ATTR_BOLD });
        col += 2;

        struct tab_def { tui_tab id; const char * num; const char * label; };
        static const tab_def kTabs[5] = {
            { tui_tab::MODELS,   "1", "Models"   },
            { tui_tab::CHAT,     "2", "Chat"     },
            { tui_tab::DISCOVER, "3", "Discover" },
            { tui_tab::DOCTOR,   "4", "Doctor"   },
            { tui_tab::OPS,      "5", "Ops"      },
        };

        const bool compact_tabs = (W < 92);
        for (const auto & td : kTabs) {
            const bool active = (tab_ == td.id);
            const std::string pill = compact_tabs
                ? (std::string(td.num) + ":" + std::string(td.label).substr(0, 3))
                : (std::string(td.num) + " " + td.label);
            const tui_color fg = active ? p.fg_inverse : p.fg_secondary;
            const tui_color bg = active ? p.bg_tab_active : p.bg_tab_idle;
            const int start_c = col;
            const int used = scr_.put_badge(1, col, std::max(0, W - col - 2), pill, fg, bg, active);
            tab_hits_.push_back({ td.id, rect{ 1, start_c, used, 1 } });
            col += used + 1;
        }

        // Right-aligned live hardware + server status pill
        std::string hw_pill;
        if (hw_.has_gpu()) {
            const uint64_t used = hw_.total_vram > hw_.free_vram ? (hw_.total_vram - hw_.free_vram) : 0;
            hw_pill = "GPU " + format_bytes(used) + "/" + format_bytes(hw_.total_vram);
        } else {
            hw_pill = "CPU " + std::to_string(hw_.cpu_physical_cores) + "c · " + format_bytes(hw_.host_ram_available);
        }
        std::string srv_pill;
        if (!servers_.empty()) {
            int healthy = 0;
            for (const auto & s : servers_) if (s.healthy) ++healthy;
            srv_pill = "● " + std::to_string(healthy) + "/" + std::to_string(servers_.size()) + " srv";
        }

        int right_col = W - 1;
        if (W >= 100) {
            const std::string pal = "Ctrl+K Palette";
            const int pw = static_cast<int>(utf8_display_width(pal)) + 2;
            if (right_col - pw > col + 2) {
                right_col -= pw;
                scr_.put_badge(1, right_col, pw, pal, p.fg_muted, p.bg_tab_idle, false);
                right_col -= 1;
            }
        }
        if (!hw_pill.empty()) {
            const int hw_w = static_cast<int>(utf8_display_width(hw_pill)) + 2;
            if (right_col - hw_w > col + 1) {
                right_col -= hw_w;
                scr_.put_badge(1, right_col, hw_w, hw_pill, hw_.has_gpu() ? p.accent_hi : p.info, p.bg_panel, false);
                right_col -= 1;
            }
        }
        if (!srv_pill.empty()) {
            const int sw = static_cast<int>(utf8_display_width(srv_pill)) + 2;
            if (right_col - sw > col + 1) {
                right_col -= sw;
                scr_.put_badge(1, right_col, sw, srv_pill, p.ok, p.bg_ok, true);
            }
        }

        // Row 2: Subtle divider or active inline search bar
        if (inline_search_active_) {
            scr_.fill_rect(2, 1, W, 1, { p.fg_primary, p.bg_input, ATTR_NONE });
            const char * prompt = (tab_ == tui_tab::DISCOVER) ? " Search Hugging Face: " : " Filter: ";
            const int pw = scr_.put_text(2, 1, 26, prompt, { p.accent_hi, p.bg_input, ATTR_BOLD });
            const text_field & fld = (tab_ == tui_tab::MODELS) ? model_filter_
                                   : (tab_ == tui_tab::DISCOVER) ? discover_search_
                                   : (tab_ == tui_tab::DOCTOR) ? doctor_filter_
                                   : log_filter_;
            scr_.draw_text_input(2, 1 + pw, std::max(10, W - pw - 18), fld.value, fld.cursor, "type to filter…", true);
            scr_.put_text_right(2, W - 18, 17, "Enter apply · Esc", { p.fg_muted, p.bg_input, ATTR_NONE });
        } else {
            scr_.draw_hline(2, 1, W, p.border_muted);
        }
    }

    void render_footer() {
        const auto & p = scr_.palette();
        const int W = scr_.width();
        const int H = scr_.height();

        scr_.draw_hline(H - 1, 1, W, p.border_muted);
        scr_.fill_rect(H, 1, W, 1, { p.fg_primary, p.bg_header, ATTR_NONE });

        const bool ctrl_c_prompt = ctrl_c_armed_ && std::chrono::steady_clock::now() <= ctrl_c_armed_until_;
        const int right_reserve = ctrl_c_prompt ? 32 : (bg_state_->running.load(std::memory_order_acquire) ? 36 : (chat_streaming_.load(std::memory_order_acquire) ? 26 : 22));
        int col = 2;
        int max_left = std::max(2, W - right_reserve - 2);
        auto hint = [&](const char * k, const char * lbl) {
            const int need = static_cast<int>(utf8_display_width(k) + utf8_display_width(lbl)) + 5;
            if (col + need <= max_left) {
                col += scr_.put_key_hint(H, col, max_left - col, k, lbl);
            }
        };

        switch (tab_) {
            case tui_tab::MODELS:
                hint("Enter", "CLI Chat");
                hint("Space", "TUI Chat");
                hint("c", "Configure");
                hint("s", "Serve");
                hint("b", "Bench");
                hint("f", "Fit");
                hint("i", "Doctor");
                hint("/", "Filter");
                hint("o", "Sort");
                hint("d", "Delete");
                hint("?", "Help");
                break;
            case tui_tab::CHAT:
                hint("Enter", "Send");
                hint("Esc", chat_streaming_.load() ? "Stop" : "Back");
                hint("Ctrl+T", show_thinking_ ? "Hide Think" : "Show Think");
                hint("Tab", "Next Tab");
                hint("Ctrl+K", "Palette");
                break;
            case tui_tab::DISCOVER:
                if (discover_in_quants_) {
                    hint("Enter", "Pull Quant");
                    hint("Esc", "Back");
                    hint("↑↓", "Select");
                } else {
                    hint("Enter", "View Quants");
                    hint("/", "Search HF");
                    hint("p", "Quick Pull");
                    if (discover_showing_hf_) hint("c", "Catalog");
                    hint("?", "Help");
                }
                break;
            case tui_tab::DOCTOR:
                hint("h/l", "Sub-view");
                hint("r", "Repair Preview");
                hint("t", "Chat Template");
                hint("w", "Deep Scan");
                hint("m", "Merge Shards");
                if (doctor_view_ != doctor_view::OVERVIEW) hint("/", "Filter");
                if (doctor_view_ == doctor_view::TENSORS) hint("o", "Sort");
                break;
            case tui_tab::OPS:
                hint("s", "Start Server");
                hint("c", "Chat");
                hint("x", "Stop");
                hint("X", "Stop All");
                hint("f", log_follow_ ? "Unfollow" : "Follow");
                hint("r", "Refresh");
                break;
        }

        // Right-aligned live background job status, double-Ctrl+C warning, or theme badge
        if (ctrl_c_armed_ && std::chrono::steady_clock::now() <= ctrl_c_armed_until_) {
            scr_.put_text_right(H, std::max(2, W - 32), 31, "⚠ Press Ctrl+C again to quit", { p.warn, p.bg_header, ATTR_BOLD });
        } else if (bg_state_->running.load(std::memory_order_acquire)) {
            std::string lbl;
            double secs = 0.0;
            {
                std::lock_guard<std::mutex> lk(bg_state_->mu);
                lbl = bg_state_->label;
                secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - bg_state_->started).count();
            }
            std::ostringstream oss;
            oss << spinner_glyph(tick_) << " " << lbl << " " << std::fixed << std::setprecision(1) << secs << "s";
            scr_.put_text_right(H, std::max(2, W - 36), 35, oss.str(), { p.accent_hi, p.bg_header, ATTR_BOLD });
        } else if (chat_streaming_.load()) {
            scr_.put_text_right(H, std::max(2, W - 30), 29, std::string(spinner_glyph(tick_)) + " Streaming chat…", { p.accent_hi, p.bg_header, ATTR_BOLD });
        } else {
            const std::string right = "Theme: " + p.name + " [T]";
            scr_.put_text_right(H, std::max(2, W - 24), 23, right, { p.fg_muted, p.bg_header, ATTR_NONE });
        }
    }

    // ------------------------------------------------------------------------
    // Tab 1: Models Hub
    // ------------------------------------------------------------------------

    void render_models_tab(int top, int h) {
        const auto & p = scr_.palette();
        const int W = scr_.width();
        const bool split = (W >= 94);
        const int left_w = split ? std::max(44, (W * 54) / 100) : W;
        const int right_c = left_w + 2;
        const int right_w = split ? (W - right_c + 1) : 0;

        // Left panel title + metadata
        std::string right_meta = "Sort: " + sort_mode_;
        if (!model_filter_.value.empty()) {
            right_meta = "Filter: \"" + model_filter_.value + "\" · " + right_meta;
        }
        const std::string title = "Local Models (" + std::to_string(filtered_model_indices_.size()) + ")";
        scr_.draw_panel(top, 1, left_w, h, title, right_meta, true, false);

        const int inner_w = left_w - 3;
        const int list_top = top + 2;
        const int list_h = std::max(1, h - 3);

        // Column header strip
        scr_.put_text(top + 1, 3, 9, "FIT", { p.fg_muted, p.bg_panel, ATTR_BOLD });
        scr_.put_text(top + 1, 12, std::max(8, inner_w - 26), "MODEL", { p.fg_muted, p.bg_panel, ATTR_BOLD });
        if (inner_w >= 44) {
            scr_.put_text_right(top + 1, 2, inner_w - 11, "QUANT", { p.fg_muted, p.bg_panel, ATTR_BOLD });
            scr_.put_text_right(top + 1, 2, inner_w - 1, "SIZE", { p.fg_muted, p.bg_panel, ATTR_BOLD });
        }

        left_list_rect_ = rect{ list_top, 2, left_w - 2, list_h };

        if (filtered_model_indices_.empty()) {
            int r = list_top + 1;
            if (initial_loading_) {
                scr_.put_text(r++, 4, inner_w - 2,
                    std::string(spinner_glyph(tick_)) + " Scanning local model stores (Newt, HF cache, Ollama, LM Studio)…",
                    { p.accent_hi, p.bg_panel, ATTR_BOLD });
            } else {
                scr_.put_text(r++, 4, inner_w - 2,
                    models_.empty() ? "No local GGUF models discovered yet." : "No models match your filter.",
                    { p.fg_secondary, p.bg_panel, ATTR_BOLD });
                ++r;
                if (models_.empty()) {
                    scr_.put_text(r++, 4, inner_w - 2, "• Press [3] to browse Starter Catalog & Hugging Face", { p.fg_muted, p.bg_panel, ATTR_NONE });
                    scr_.put_text(r++, 4, inner_w - 2, "• Press [p] to pull an alias (e.g. qwen3, llama3.2)", { p.fg_muted, p.bg_panel, ATTR_NONE });
                    scr_.put_text(r++, 4, inner_w - 2, "• Press [a] to add a local model folder", { p.fg_muted, p.bg_panel, ATTR_NONE });
                } else {
                    scr_.put_text(r++, 4, inner_w - 2, "Press [/] to edit filter or clear it.", { p.fg_muted, p.bg_panel, ATTR_NONE });
                }
            }
        } else {
            if (model_sel_ < model_scroll_) model_scroll_ = model_sel_;
            if (model_sel_ >= model_scroll_ + static_cast<size_t>(list_h)) {
                model_scroll_ = model_sel_ - static_cast<size_t>(list_h) + 1;
            }

            for (int row_i = 0; row_i < list_h; ++row_i) {
                const size_t idx = model_scroll_ + static_cast<size_t>(row_i);
                if (idx >= filtered_model_indices_.size()) break;
                const auto & m = models_[filtered_model_indices_[idx]];
                const bool sel = (idx == model_sel_);
                const int r = list_top + row_i;
                const tui_color row_bg = sel ? p.bg_select : p.bg_panel;

                if (sel) {
                    scr_.fill_rect(r, 2, left_w - 3, 1, { p.fg_primary, row_bg, ATTR_BOLD });
                    scr_.put_text(r, 2, 1, "▸", { p.accent_hi, row_bg, ATTR_BOLD });
                }

                tui_color vfg, vbg;
                verdict_colors(m.fit.verdict, p, vfg, vbg);
                scr_.put_text(r, 3, 8, short_verdict_pill(m.fit.verdict), { vfg, sel ? row_bg : vbg, ATTR_BOLD });

                // Right columns: Size & Quant
                const uint64_t sz = m.info.total_shards_size > 0 ? m.info.total_shards_size : m.info.file_size;
                const std::string sz_str = format_bytes(sz);
                const std::string q_str = m.info.quant_label.empty() ? "GGUF" : m.info.quant_label;

                // Optional inline badge (benchmarked t/s or ZAYA/MTP/VLM)
                std::string tag;
                tui_color tag_fg = p.info;
                auto bit = cfg_.bench_cache.find(m.path);
                if (bit != cfg_.bench_cache.end() && bit->second.tg_tps > 0.0) {
                    tag = format_tps(bit->second.tg_tps);
                    tag_fg = p.ok;
                } else if (m.info.has_zaya_diff) {
                    tag = "◈ZAYA";
                    tag_fg = p.purple;
                } else if (!m.mtp_draft_path.empty()) {
                    if (m.draft_type == "dflash2") tag = "⚡DF2";
                    else if (m.draft_type == "dflash") tag = "⚡DF";
                    else if (m.draft_type == "dspark") tag = "⚡DSP";
                    else if (m.draft_type == "eagle3") tag = "⚡EG3";
                    else tag = "⚡MTP";
                    tag_fg = p.accent_hi;
                } else if (!m.mmproj_path.empty()) {
                    tag = "●VLM";
                    tag_fg = p.info;
                }

                int name_w = inner_w - 11;
                if (inner_w >= 44) {
                    scr_.put_text_right(r, 2, inner_w - 1, sz_str, { sel ? p.fg_primary : p.fg_secondary, row_bg, ATTR_NONE });
                    scr_.put_text_right(r, 2, inner_w - 11, q_str, { p.fg_muted, row_bg, ATTR_NONE });
                    name_w = inner_w - 30;
                    if (!tag.empty() && name_w > 18) {
                        const int tw = static_cast<int>(utf8_display_width(tag));
                        scr_.put_text(r, 12 + name_w - tw - 1, tw, tag, { tag_fg, row_bg, ATTR_BOLD });
                        name_w -= (tw + 2);
                    }
                }
                scr_.put_text(r, 12, std::max(6, name_w), m.name, { sel ? p.fg_primary : p.fg_secondary, row_bg, sel ? ATTR_BOLD : ATTR_NONE });
            }

            scr_.draw_scrollbar(list_top, left_w, list_h,
                static_cast<int>(model_scroll_), list_h, static_cast<int>(filtered_model_indices_.size()));
        }

        // Right Inspector Card
        if (!split || right_w < 24) {
            return;
        }
        const local_model * m = selected_model();
        scr_.draw_panel(top, right_c, right_w, h, "Inspector", m ? m->source : "", false, false);
        if (!m) {
            scr_.put_text(top + 2, right_c + 2, right_w - 4, "Select a model to inspect memory fit, specs & actions.", { p.fg_muted, p.bg_panel, ATTR_NONE });
            return;
        }

        int r = top + 1;
        const int x = right_c + 2;
        const int iw = right_w - 4;

        // Model title & subtitle
        scr_.put_text(r++, x, iw, m->name, { p.fg_primary, p.bg_panel, ATTR_BOLD });
        std::string sub = (m->info.architecture.empty() ? "unknown" : m->info.architecture) +
                          " · " + format_params(m->info.param_count) +
                          " · " + (m->info.quant_label.empty() ? "GGUF" : m->info.quant_label);
        if (m->info.expert_count > 0) {
            sub += " · MoE " + std::to_string(m->info.expert_used_count) + "/" + std::to_string(m->info.expert_count);
        }
        scr_.put_text(r++, x, iw, sub, { p.fg_muted, p.bg_panel, ATTR_NONE });
        ++r;

        // Verdict pill banner
        tui_color vfg, vbg;
        verdict_colors(m->fit.verdict, p, vfg, vbg);
        scr_.fill_rect(r, x, iw, 1, { vfg, vbg, ATTR_BOLD });
        scr_.put_text(r, x + 1, iw - 2, verdict_badge(m->fit.verdict) + "  " + m->fit.headline, { vfg, vbg, ATTR_BOLD });
        r += 2;

        // Memory meters (sub-cell precision)
        if (r + 3 < top + h) {
            const int bar_w = std::max(8, std::min(16, iw - 28));
            if (hw_.total_vram > 0) {
                const double vr = std::min(1.0, static_cast<double>(m->fit.total_required_bytes) / static_cast<double>(std::max<uint64_t>(1, hw_.total_vram)));
                const tui_color mc = vr > 0.95 ? p.err : (vr > 0.78 ? p.warn : p.ok);
                scr_.put_text(r, x, 6, "VRAM", { p.fg_muted, p.bg_panel, ATTR_BOLD });
                scr_.draw_meter(r, x + 6, bar_w, vr, mc);
                scr_.put_text(r, x + 7 + bar_w, iw - 7 - bar_w,
                    format_bytes(m->fit.total_required_bytes) + " / " + format_bytes(hw_.total_vram),
                    { p.fg_secondary, p.bg_panel, ATTR_NONE });
                ++r;
            }
            const double rr = std::min(1.0, static_cast<double>(m->fit.total_required_bytes) / static_cast<double>(std::max<uint64_t>(1, hw_.host_ram_total)));
            scr_.put_text(r, x, 6, "RAM ", { p.fg_muted, p.bg_panel, ATTR_BOLD });
            scr_.draw_meter(r, x + 6, bar_w, rr, p.info);
            scr_.put_text(r, x + 7 + bar_w, iw - 7 - bar_w,
                format_bytes(hw_.host_ram_available) + " / " + format_bytes(hw_.host_ram_total) + " free",
                { p.fg_secondary, p.bg_panel, ATTR_NONE });
            ++r;

            scr_.put_text(r++, x, iw,
                "Wts " + format_bytes(m->fit.model_bytes) +
                " · KV " + format_bytes(m->fit.kv_cache_bytes) +
                " · Sys " + format_bytes(m->fit.overhead_bytes),
                { p.fg_dim, p.bg_panel, ATTR_NONE });
            ++r;
        }

        // Specs & Benchmarks
        auto kv_row = [&](const std::string & k, const std::string & v, const tui_color & vc = tui_color::none()) {
            if (r >= top + h - 2) return;
            scr_.put_text(r, x, 13, k, { p.fg_muted, p.bg_panel, ATTR_NONE });
            scr_.put_text(r, x + 13, iw - 13, v, { vc.is_default ? p.fg_primary : vc, p.bg_panel, ATTR_NONE });
            ++r;
        };

        auto bit = cfg_.bench_cache.find(m->path);
        if (bit != cfg_.bench_cache.end() && bit->second.tg_tps > 0.0) {
            kv_row("Measured", "pp " + format_tps(bit->second.pp_tps) + " · tg " + format_tps(bit->second.tg_tps) + " (" + bit->second.timestamp + ")", p.ok);
        } else {
            kv_row("Est. Speed", "~" + format_tps(m->fit.est_tok_per_sec) + (m->fit.used_llama_fit ? " (exact fit)" : " (press b to bench)"), p.accent_hi);
        }
        kv_row("Context", std::to_string(m->fit.context_length) + " active / " +
                          (m->info.context_length > 0 ? std::to_string(m->info.context_length) : "?") + " max");
        kv_row("Layers", std::to_string(m->info.n_layers) + " blocks · " +
                         (m->fit.n_gpu_layers >= 999 ? "all GPU" : (std::to_string(m->fit.n_gpu_layers) + " GPU")) +
                         (m->fit.use_flash_attn ? " · FA on" : ""));

        // Paired capabilities
        std::string caps;
        if (m->info.has_zaya_diff) caps += "◈ ZAYA Diffusion Spec  ";
        if (m->info.architecture == "inkling2_loop") caps += "⚡ Inkling Snapshot Spec  ";
        if (!m->mtp_draft_path.empty()) {
            std::string dlabel = "MTP Draft";
            if (m->draft_type == "dflash2") dlabel = "DFlash2 Draft";
            else if (m->draft_type == "dflash") dlabel = "DFlash Draft";
            else if (m->draft_type == "dspark") dlabel = "DSpark Draft";
            else if (m->draft_type == "eagle3") dlabel = "Eagle3 Draft";
            caps += "⚡ " + dlabel + " (" + format_bytes(m->mtp_draft_bytes) + ")  ";
        }
        if (!m->mmproj_path.empty()) {
            caps += "● Vision mmproj" + (m->mmproj_bytes > 0 ? (" (" + format_bytes(m->mmproj_bytes) + ")") : "") + "  ";
        }
        if (m->fit.offload_ple_to_cpu) caps += "PLE->CPU  ";
        if (!caps.empty()) {
            kv_row("Features", caps, p.purple);
        }

        // Health summary
        const std::string health = !m->info.valid()
            ? ("✗ Broken (" + std::to_string(m->info.issues.size()) + " issue(s) — press i)")
            : (m->info.has_warnings()
                ? ("⚠ Valid with warnings (press i to Doctor)")
                : ("✓ Healthy GGUF v" + std::to_string(m->info.version) + (m->info.has_chat_template ? " · chat template OK" : "")));
        kv_row("GGUF Health", health, !m->info.valid() ? p.err : (m->info.has_warnings() ? p.warn : p.ok));
        kv_row("Path", m->path, p.fg_dim);

        if (r + 2 < top + h) {
            ++r;
            scr_.draw_hline(r++, x, iw, p.border_muted);
            std::string flags;
            for (const auto & a : m->fit.recommended_args) {
                if (!flags.empty()) flags += " ";
                flags += a;
            }
            scr_.put_text(r++, x, iw, "Auto flags: " + flags, { p.fg_muted, p.bg_panel, ATTR_NONE });
        }

        // Advice / Launch footer
        if (r + 1 < top + h) {
            const auto lines = wrap_text_lines(m->fit.advice, static_cast<size_t>(std::max(10, iw)));
            for (size_t i = 0; i < lines.size() && r < top + h - 1; ++i) {
                scr_.put_text(r++, x, iw, lines[i], { p.fg_secondary, p.bg_panel, ATTR_ITALIC });
            }
        }
    }

    // ------------------------------------------------------------------------
    // Tab 2: Live Chat Playground
    // ------------------------------------------------------------------------

    std::vector<chat_render_line> build_chat_lines(int wrap_w) {
        const auto & p = scr_.palette();
        std::vector<chat_render_line> out;

        auto append_markdown_body = [&](const std::string & text, const tui_color & base_fg) {
            bool in_code = false;
            size_t pos = 0;
            while (pos <= text.size()) {
                const size_t nl = text.find('\n', pos);
                std::string raw_line = (nl == std::string::npos) ? text.substr(pos) : text.substr(pos, nl - pos);
                if (!raw_line.empty() && raw_line.back() == '\r') raw_line.pop_back();

                if (raw_line.rfind("```", 0) == 0) {
                    in_code = !in_code;
                    if (in_code) {
                        const std::string lang = raw_line.size() > 3 ? raw_line.substr(3) : "code";
                        out.push_back({ "── " + lang + " ──", p.fg_muted, p.bg_code, ATTR_DIM, true, p.border_muted, "" });
                    }
                } else if (in_code) {
                    const auto wrapped = wrap_text_lines(raw_line, static_cast<size_t>(std::max(10, wrap_w - 4)));
                    for (const auto & wl : wrapped) {
                        out.push_back({ " " + wl, p.accent_hi, p.bg_code, ATTR_NONE, true, p.border_muted, "" });
                    }
                } else if (raw_line.rfind("### ", 0) == 0 || raw_line.rfind("## ", 0) == 0 || raw_line.rfind("# ", 0) == 0) {
                    const size_t sp = raw_line.find(' ');
                    const auto wrapped = wrap_text_lines(raw_line.substr(sp + 1), static_cast<size_t>(std::max(10, wrap_w - 2)));
                    for (const auto & wl : wrapped) {
                        out.push_back({ wl, p.accent_hi, p.bg_panel, ATTR_BOLD, false, tui_color::none(), "" });
                    }
                } else if (raw_line.rfind("- ", 0) == 0 || raw_line.rfind("* ", 0) == 0) {
                    const auto wrapped = wrap_text_lines("• " + raw_line.substr(2), static_cast<size_t>(std::max(10, wrap_w - 2)));
                    for (const auto & wl : wrapped) {
                        out.push_back({ wl, base_fg, p.bg_panel, ATTR_NONE, false, tui_color::none(), "" });
                    }
                } else {
                    const auto wrapped = wrap_text_lines(raw_line, static_cast<size_t>(std::max(10, wrap_w - 2)));
                    for (const auto & wl : wrapped) {
                        out.push_back({ wl, base_fg, p.bg_panel, ATTR_NONE, false, tui_color::none(), "" });
                    }
                }
                if (nl == std::string::npos) break;
                pos = nl + 1;
            }
        };

        auto emit_msg = [&](const chat_message & msg, bool is_live) {
            if (msg.role == "user") {
                out.push_back({ "◆ You", p.info, p.bg_panel, ATTR_BOLD, false, tui_color::none(), "" });
                append_markdown_body(msg.content, p.fg_primary);
                out.push_back({ "", p.fg_primary, p.bg_panel, ATTR_NONE, false, tui_color::none(), "" });
                return;
            }
            std::string meta;
            if (is_live) {
                meta = std::string(spinner_glyph(tick_)) + " streaming…";
            } else if (msg.tok_per_sec > 0.0) {
                std::ostringstream oss;
                oss << format_tps(msg.tok_per_sec) << " · " << msg.completion_tokens << " tok · "
                    << std::fixed << std::setprecision(1) << msg.elapsed_sec << "s";
                meta = oss.str();
            }
            out.push_back({ "◈ Assistant", p.accent_hi, p.bg_panel, ATTR_BOLD, false, tui_color::none(), meta });

            if (!msg.thinking.empty()) {
                if (show_thinking_) {
                    out.push_back({ " ⋯ Thinking", p.purple, p.bg_panel, ATTR_ITALIC, true, p.purple, "" });
                    const auto tlines = wrap_text_lines(msg.thinking, static_cast<size_t>(std::max(10, wrap_w - 4)));
                    for (const auto & tl : tlines) {
                        out.push_back({ " " + tl, p.fg_muted, p.bg_panel, ATTR_DIM | ATTR_ITALIC, true, p.border_muted, "" });
                    }
                } else {
                    out.push_back({ "▸ Thinking hidden (" + std::to_string(msg.thinking.size()) + " chars · Ctrl+T to expand)",
                                    p.fg_dim, p.bg_panel, ATTR_ITALIC, false, tui_color::none(), "" });
                }
            }
            if (!msg.content.empty()) {
                append_markdown_body(msg.content, p.fg_primary);
            }
            out.push_back({ "", p.fg_primary, p.bg_panel, ATTR_NONE, false, tui_color::none(), "" });
        };

        for (const auto & m : chat_messages_) {
            emit_msg(m, false);
        }

        if (chat_streaming_.load()) {
            std::string raw, reas;
            {
                std::lock_guard<std::mutex> lk(chat_mu_);
                raw = chat_live_raw_;
                reas = chat_live_reasoning_;
            }
            chat_message live;
            live.role = "assistant";
            if (reas.empty()) {
                split_inline_think_tags(raw, live.thinking, live.content);
            } else {
                live.thinking = reas;
                live.content = raw;
            }
            emit_msg(live, true);
        }

        return out;
    }

    void render_chat_tab(int top, int h) {
        const auto & p = scr_.palette();
        const int W = scr_.width();
        const server_record * srv = active_chat_server();

        const int composer_h = 3;
        const int transcript_h = std::max(5, h - composer_h);

        std::string title = "Live Chat Playground";
        std::string right_meta;
        if (srv) {
            title = "Chat · " + srv->model_name;
            right_meta = (srv->healthy ? "● Healthy · " : "◌ Loading… · ") + srv->url;
        } else {
            right_meta = "No server connected";
        }
        scr_.draw_panel(top, 1, W, transcript_h, title, right_meta, false, false);

        const int inner_top = top + 1;
        const int inner_h = std::max(1, transcript_h - 2);
        const int inner_w = std::max(16, W - 4);

        if (!srv) {
            int r = inner_top + std::max(0, inner_h / 2 - 3);
            scr_.put_text(r++, 4, inner_w - 2, "◆ Start a managed llama-server to chat right inside Newt", { p.accent_hi, p.bg_panel, ATTR_BOLD });
            ++r;
            if (const local_model * m = selected_model()) {
                scr_.put_text(r++, 4, inner_w - 2, "Selected model: " + m->name + " (" + verdict_badge(m->fit.verdict) + ")", { p.fg_primary, p.bg_panel, ATTR_NONE });
                scr_.put_text(r++, 4, inner_w - 2, "• Press [Enter] or [s] to start managed server & connect automatically", { p.fg_secondary, p.bg_panel, ATTR_NONE });
                scr_.put_text(r++, 4, inner_w - 2, "• Press [r] to launch full-terminal llama-cli directly", { p.fg_muted, p.bg_panel, ATTR_NONE });
            } else {
                scr_.put_text(r++, 4, inner_w - 2, "No local models available. Press [3] to Discover & Pull a starter model.", { p.fg_muted, p.bg_panel, ATTR_NONE });
            }
        } else if (chat_messages_.empty() && !chat_streaming_.load()) {
            int r = inner_top + 1;
            scr_.put_text(r++, 4, inner_w - 2,
                srv->healthy ? ("● Connected to " + srv->model_name + " at " + srv->url)
                             : (std::string(spinner_glyph(tick_)) + " Waiting for " + srv->model_name + " to finish loading…"),
                { srv->healthy ? p.ok : p.warn, p.bg_panel, ATTR_BOLD });
            ++r;
            scr_.put_text(r++, 4, inner_w - 2, "Type a message below and press [Enter] to stream a response.", { p.fg_secondary, p.bg_panel, ATTR_NONE });
            scr_.put_text(r++, 4, inner_w - 2, "Commands: /clear · /think · /temp 0.5 · /system <prompt> · /cli", { p.fg_muted, p.bg_panel, ATTR_NONE });
        } else {
            const auto lines = build_chat_lines(inner_w - 2);
            const size_t total = lines.size();
            const size_t vis = static_cast<size_t>(inner_h);
            const size_t max_scroll = total > vis ? (total - vis) : 0;
            if (chat_follow_ || chat_scroll_ > max_scroll) {
                chat_scroll_ = max_scroll;
            }

            for (int i = 0; i < inner_h; ++i) {
                const size_t idx = chat_scroll_ + static_cast<size_t>(i);
                if (idx >= total) break;
                const auto & ln = lines[idx];
                const int r = inner_top + i;
                int x = 3;
                if (ln.bg != p.bg_panel && !ln.bg.is_default) {
                    scr_.fill_rect(r, 3, inner_w - 2, 1, { ln.fg, ln.bg, ln.attrs });
                }
                if (ln.left_bar) {
                    scr_.put_text(r, x, 1, "┃", { ln.bar_color, ln.bg, ATTR_NONE });
                    x += 2;
                }
                scr_.put_text(r, x, inner_w - (x - 2), ln.text, { ln.fg, ln.bg, ln.attrs });
                if (!ln.right_meta.empty()) {
                    scr_.put_text_right(r, 3, inner_w - 2, ln.right_meta, { p.fg_muted, ln.bg, ATTR_NONE });
                }
            }
            scr_.draw_scrollbar(inner_top, W, inner_h, static_cast<int>(chat_scroll_), inner_h, static_cast<int>(total));
        }

        // Bottom Composer Box
        const int comp_top = top + transcript_h;
        std::ostringstream comp_meta;
        comp_meta << "temp " << std::fixed << std::setprecision(1) << chat_temp_
                  << " · think:" << (show_thinking_ ? "on" : "off");
        scr_.draw_panel(comp_top, 1, W, composer_h, "Prompt", comp_meta.str(), true, false);
        scr_.draw_text_input(comp_top + 1, 3, W - 4, chat_input_.value, chat_input_.cursor,
            srv ? "Message the model… (Enter to send, /clear, /temp, /think)" : "Start a server first [s]…",
            modal_ == modal_kind::NONE);
    }

    // ------------------------------------------------------------------------
    // Tab 3: Discover & Pull
    // ------------------------------------------------------------------------

    void render_discover_tab(int top, int h) {
        const auto & p = scr_.palette();
        const int W = scr_.width();

        if (discover_in_quants_) {
            const size_t best_idx = best_recommended_quant_index();
            scr_.draw_panel(top, 1, W, h, "Quants · " + active_repo_,
                std::to_string(repo_quants_.size()) + " GGUF files · Esc back", true, false);

            const int list_top = top + 2;
            const int list_h = std::max(1, h - 3);
            const int iw = W - 4;
            left_list_rect_ = rect{ list_top, 2, W - 2, list_h };

            scr_.put_text(top + 1, 3, 9, "FIT", { p.fg_muted, p.bg_panel, ATTR_BOLD });
            scr_.put_text(top + 1, 13, 12, "QUANT", { p.fg_muted, p.bg_panel, ATTR_BOLD });
            scr_.put_text(top + 1, 26, std::max(10, iw - 36), "FILENAME", { p.fg_muted, p.bg_panel, ATTR_BOLD });
            scr_.put_text_right(top + 1, 2, iw, "SIZE", { p.fg_muted, p.bg_panel, ATTR_BOLD });

            if (quant_sel_ < quant_scroll_) quant_scroll_ = quant_sel_;
            if (quant_sel_ >= quant_scroll_ + static_cast<size_t>(list_h)) {
                quant_scroll_ = quant_sel_ - static_cast<size_t>(list_h) + 1;
            }

            for (int i = 0; i < list_h; ++i) {
                const size_t idx = quant_scroll_ + static_cast<size_t>(i);
                if (idx >= repo_quants_.size()) break;
                const auto & f = repo_quants_[idx];
                const bool sel = (idx == quant_sel_);
                const int r = list_top + i;
                const tui_color row_bg = sel ? p.bg_select : p.bg_panel;

                if (sel) {
                    scr_.fill_rect(r, 2, W - 3, 1, { p.fg_primary, row_bg, ATTR_BOLD });
                    scr_.put_text(r, 2, 1, "▸", { p.accent_hi, row_bg, ATTR_BOLD });
                }

                tui_color vfg, vbg;
                verdict_colors(f.fit.verdict, p, vfg, vbg);
                scr_.put_text(r, 3, 8, short_verdict_pill(f.fit.verdict), { vfg, sel ? row_bg : vbg, ATTR_BOLD });
                scr_.put_text(r, 13, 12, f.quant_label, { p.accent_hi, row_bg, ATTR_BOLD });

                std::string label = f.filename;
                if (f.shard_count > 1) label += " (" + std::to_string(f.shard_count) + " shards)";
                if (idx == best_idx && !f.is_mmproj) label = "★ " + label;
                if (f.is_mmproj) label = "[vision] " + label;

                scr_.put_text(r, 26, std::max(10, iw - 38), label, { sel ? p.fg_primary : p.fg_secondary, row_bg, sel ? ATTR_BOLD : ATTR_NONE });
                scr_.put_text_right(r, 2, iw, format_bytes(f.size_bytes), { p.fg_secondary, row_bg, ATTR_NONE });
            }
            scr_.draw_scrollbar(list_top, W, list_h, static_cast<int>(quant_scroll_), list_h, static_cast<int>(repo_quants_.size()));
            return;
        }

        // Split-pane Catalog / HF Search
        const bool split = (W >= 94);
        const int left_w = split ? std::max(46, (W * 58) / 100) : W;
        const int right_c = left_w + 2;
        const int right_w = split ? (W - right_c + 1) : 0;

        const std::string title = discover_showing_hf_
            ? ("Hugging Face Search: \"" + discover_search_.value + "\"")
            : "Curated Starter Catalog";
        const std::string rmeta = discover_showing_hf_
            ? (std::to_string(hf_results_.size()) + " repos · [c] Catalog")
            : ("[/] Search Hugging Face · [p] Quick Pull");
        scr_.draw_panel(top, 1, left_w, h, title, rmeta, true, false);

        const int list_top = top + 2;
        const int list_h = std::max(1, h - 3);
        const int iw = left_w - 3;
        left_list_rect_ = rect{ list_top, 2, left_w - 2, list_h };

        if (!discover_showing_hf_) {
            const auto & cat = builtin_catalog();
            scr_.put_text(top + 1, 3, 9, "FIT", { p.fg_muted, p.bg_panel, ATTR_BOLD });
            scr_.put_text(top + 1, 13, 15, "ALIAS", { p.fg_muted, p.bg_panel, ATTR_BOLD });
            scr_.put_text(top + 1, 29, std::max(8, iw - 38), "DESCRIPTION", { p.fg_muted, p.bg_panel, ATTR_BOLD });
            scr_.put_text_right(top + 1, 2, iw - 1, "SIZE", { p.fg_muted, p.bg_panel, ATTR_BOLD });

            if (discover_sel_ < discover_scroll_) discover_scroll_ = discover_sel_;
            if (discover_sel_ >= discover_scroll_ + static_cast<size_t>(list_h)) {
                discover_scroll_ = discover_sel_ - static_cast<size_t>(list_h) + 1;
            }
            for (int i = 0; i < list_h; ++i) {
                const size_t idx = discover_scroll_ + static_cast<size_t>(i);
                if (idx >= cat.size()) break;
                const auto & e = cat[idx];
                const bool sel = (idx == discover_sel_);
                const int r = list_top + i;
                const tui_color row_bg = sel ? p.bg_select : p.bg_panel;
                if (sel) {
                    scr_.fill_rect(r, 2, left_w - 3, 1, { p.fg_primary, row_bg, ATTR_BOLD });
                    scr_.put_text(r, 2, 1, "▸", { p.accent_hi, row_bg, ATTR_BOLD });
                }
                const auto fit = estimate_fit_from_size(e.approx_bytes, hw_);
                tui_color vfg, vbg;
                verdict_colors(fit.verdict, p, vfg, vbg);
                scr_.put_text(r, 3, 8, short_verdict_pill(fit.verdict), { vfg, sel ? row_bg : vbg, ATTR_BOLD });
                scr_.put_text(r, 13, 15, e.alias, { p.accent_hi, row_bg, ATTR_BOLD });
                scr_.put_text(r, 29, std::max(8, iw - 38), e.description, { sel ? p.fg_primary : p.fg_secondary, row_bg, ATTR_NONE });
                scr_.put_text_right(r, 2, iw - 1, format_bytes(e.approx_bytes), { p.fg_muted, row_bg, ATTR_NONE });
            }
            scr_.draw_scrollbar(list_top, left_w, list_h, static_cast<int>(discover_scroll_), list_h, static_cast<int>(cat.size()));

            // Right preview card
            if (split && right_w >= 24 && discover_sel_ < cat.size()) {
                const auto & e = cat[discover_sel_];
                const auto fit = estimate_fit_from_size(e.approx_bytes, hw_);
                scr_.draw_panel(top, right_c, right_w, h, "Model Preview", e.size_hint, false, false);
                int r = top + 1;
                const int x = right_c + 2;
                const int rw = right_w - 4;
                scr_.put_text(r++, x, rw, e.alias, { p.accent_hi, p.bg_panel, ATTR_BOLD });
                scr_.put_text(r++, x, rw, e.hf_repo, { p.fg_muted, p.bg_panel, ATTR_NONE });
                ++r;
                tui_color vfg, vbg;
                verdict_colors(fit.verdict, p, vfg, vbg);
                scr_.fill_rect(r, x, rw, 1, { vfg, vbg, ATTR_BOLD });
                scr_.put_text(r++, x + 1, rw - 2, verdict_badge(fit.verdict) + "  " + fit.headline, { vfg, vbg, ATTR_BOLD });
                ++r;
                scr_.put_text(r++, x, rw, e.description, { p.fg_primary, p.bg_panel, ATTR_NONE });
                ++r;
                scr_.put_text(r++, x, rw, "Default quant: " + e.default_quant + " (~" + format_bytes(e.approx_bytes) + ")", { p.fg_secondary, p.bg_panel, ATTR_NONE });
                scr_.put_text(r++, x, rw, "Est. speed:    ~" + format_tps(fit.est_tok_per_sec), { p.fg_secondary, p.bg_panel, ATTR_NONE });
                ++r;
                scr_.draw_hline(r++, x, rw, p.border_muted);
                scr_.put_text(r++, x, rw, "CLI equivalent:", { p.fg_muted, p.bg_panel, ATTR_NONE });
                scr_.put_text(r++, x, rw, "  newt pull " + e.alias, { p.accent_hi, p.bg_panel, ATTR_BOLD });
                ++r;
                scr_.put_text(r++, x, rw, "[Enter] Inspect all quants  ·  [p] Pull now", { p.fg_muted, p.bg_panel, ATTR_NONE });
            }
        } else {
            scr_.put_text(top + 1, 3, std::max(10, iw - 20), "REPOSITORY", { p.fg_muted, p.bg_panel, ATTR_BOLD });
            scr_.put_text_right(top + 1, 2, iw - 10, "DOWNLOADS", { p.fg_muted, p.bg_panel, ATTR_BOLD });
            scr_.put_text_right(top + 1, 2, iw - 1, "LIKES", { p.fg_muted, p.bg_panel, ATTR_BOLD });

            if (discover_sel_ < discover_scroll_) discover_scroll_ = discover_sel_;
            if (discover_sel_ >= discover_scroll_ + static_cast<size_t>(list_h)) {
                discover_scroll_ = discover_sel_ - static_cast<size_t>(list_h) + 1;
            }
            for (int i = 0; i < list_h; ++i) {
                const size_t idx = discover_scroll_ + static_cast<size_t>(i);
                if (idx >= hf_results_.size()) break;
                const auto & s = hf_results_[idx];
                const bool sel = (idx == discover_sel_);
                const int r = list_top + i;
                const tui_color row_bg = sel ? p.bg_select : p.bg_panel;
                if (sel) {
                    scr_.fill_rect(r, 2, left_w - 3, 1, { p.fg_primary, row_bg, ATTR_BOLD });
                    scr_.put_text(r, 2, 1, "▸", { p.accent_hi, row_bg, ATTR_BOLD });
                }
                scr_.put_text(r, 4, std::max(10, iw - 22), s.repo_id, { sel ? p.fg_primary : p.fg_secondary, row_bg, sel ? ATTR_BOLD : ATTR_NONE });
                scr_.put_text_right(r, 2, iw - 10, format_number(s.downloads), { p.info, row_bg, ATTR_NONE });
                scr_.put_text_right(r, 2, iw - 1, "★" + format_number(s.likes), { p.warn, row_bg, ATTR_NONE });
            }
            scr_.draw_scrollbar(list_top, left_w, list_h, static_cast<int>(discover_scroll_), list_h, static_cast<int>(hf_results_.size()));

            if (split && right_w >= 24 && discover_sel_ < hf_results_.size()) {
                const auto & s = hf_results_[discover_sel_];
                scr_.draw_panel(top, right_c, right_w, h, "Repository Info", s.pipeline_tag, false, false);
                int r = top + 1;
                const int x = right_c + 2;
                const int rw = right_w - 4;
                scr_.put_text(r++, x, rw, s.repo_id, { p.accent_hi, p.bg_panel, ATTR_BOLD });
                ++r;
                scr_.put_text(r++, x, rw, "Downloads: " + format_number(s.downloads), { p.fg_secondary, p.bg_panel, ATTR_NONE });
                scr_.put_text(r++, x, rw, "Likes:     " + format_number(s.likes), { p.fg_secondary, p.bg_panel, ATTR_NONE });
                if (!s.last_modified.empty()) {
                    scr_.put_text(r++, x, rw, "Updated:   " + s.last_modified.substr(0, 10), { p.fg_muted, p.bg_panel, ATTR_NONE });
                }
                ++r;
                scr_.put_text(r++, x, rw, "Press [Enter] to list all GGUF quants with live hardware fit badges.", { p.fg_secondary, p.bg_panel, ATTR_ITALIC });
            }
        }
    }

    // ------------------------------------------------------------------------
    // Tab 4: GGUF Doctor (Overview / KV Explorer / Tensor Explorer)
    // ------------------------------------------------------------------------

    void render_doctor_tab(int top, int h) {
        const auto & p = scr_.palette();
        const int W = scr_.width();

        // Sub-view pill bar on row `top`
        scr_.fill_rect(top, 1, W, 1, { p.fg_primary, p.bg_canvas, ATTR_NONE });
        int col = 2;
        auto subpill = [&](doctor_view dv, const std::string & label) {
            const bool active = (doctor_view_ == dv);
            col += scr_.put_badge(top, col, 28, label, active ? p.fg_inverse : p.fg_secondary, active ? p.accent : p.bg_tab_idle, active) + 1;
        };
        subpill(doctor_view::OVERVIEW, "Overview & Issues (" + std::to_string(inspected_.issues.size()) + ")");
        subpill(doctor_view::KV, "KV Metadata (" + std::to_string(inspected_.kv_preview.size()) + ")");
        subpill(doctor_view::TENSORS, "Tensors (" + std::to_string(inspected_.tensors.size()) + ")");
        if (!inspected_path_.empty()) {
            scr_.put_text_right(top, col, std::max(0, W - col - 1), fs::path(inspected_path_).filename().string(), { p.fg_muted, p.bg_canvas, ATTR_NONE });
        }

        const int pt = top + 1;
        const int ph = std::max(5, h - 1);

        if (inspected_path_.empty()) {
            scr_.draw_panel(pt, 1, W, ph, "GGUF Doctor", "No file loaded", true, false);
            scr_.put_text(pt + 2, 4, W - 8, "Select a model on [1] Models and press [i], or press [o] to open any .gguf path.", { p.fg_muted, p.bg_panel, ATTR_NONE });
            return;
        }

        if (doctor_view_ == doctor_view::OVERVIEW) {
            const bool split = (W >= 96);
            const int left_w = split ? 44 : W;
            const int right_c = left_w + 2;
            const int right_w = split ? (W - right_c + 1) : 0;

            scr_.draw_panel(pt, 1, left_w, ph, "Header & Architecture",
                inspected_.magic_ok ? ("GGUF v" + std::to_string(inspected_.version)) : "INVALID", true, false);

            int r = pt + 1;
            const int x = 3;
            const int lw = left_w - 4;
            auto kv = [&](const std::string & k, const std::string & v, const tui_color & vc = tui_color::none()) {
                if (r >= pt + ph - 1) return;
                scr_.put_text(r, x, 13, k, { p.fg_muted, p.bg_panel, ATTR_NONE });
                scr_.put_text(r, x + 13, lw - 13, v, { vc.is_default ? p.fg_primary : vc, p.bg_panel, ATTR_NONE });
                ++r;
            };
            kv("Status", inspected_.valid() ? (inspected_.has_warnings() ? "⚠ Valid (warnings)" : "✓ Healthy") : "✗ Errors found",
                inspected_.valid() ? (inspected_.has_warnings() ? p.warn : p.ok) : p.err);
            kv("Endianness", inspected_.big_endian ? "Big-Endian (repairable)" : "Little-Endian");
            kv("Arch", inspected_.architecture.empty() ? "(missing)" : inspected_.architecture, p.accent_hi);
            kv("Quant", inspected_.quant_label.empty() ? "?" : inspected_.quant_label);
            kv("Params", format_params(inspected_.param_count));
            kv("File Size", format_bytes(inspected_.file_size));
            kv("Layers", std::to_string(inspected_.n_layers));
            kv("Context", std::to_string(inspected_.context_length));
            kv("Embed/Heads", std::to_string(inspected_.embedding_length) + " / " +
                std::to_string(inspected_.head_count) + " (KV " + std::to_string(inspected_.head_count_kv) + ")");
            kv("Alignment", std::to_string(inspected_.alignment) + " B");
            kv("Tensors / KV", std::to_string(inspected_.n_tensors) + " / " + std::to_string(inspected_.n_kv));
            if (inspected_.has_chat_template) {
                kv("Chat Tpl", "✓ Embedded", p.ok);
            } else if (inspected_.is_mmproj || inspected_.is_draft_only()) {
                kv("Chat Tpl", "n/a (sidecar)", p.fg_muted);
            } else {
                kv("Chat Tpl", "⚠ Missing (press t)", p.warn);
            }
            if (inspected_.split_count > 1) {
                kv("Shards", std::to_string(inspected_.shard_paths.size()) + "/" + std::to_string(inspected_.split_count) +
                    " (" + format_bytes(inspected_.total_shards_size) + ")",
                    inspected_.missing_shards.empty() ? p.info : p.err);
            }

            if (split && right_w >= 26) {
                scr_.draw_panel(pt, right_c, right_w, ph, "Diagnostics & Repair",
                    inspected_.has_auto_repairable() ? "Auto-repairable · [r] Preview" : "All checks complete", false, false);
                int dr = pt + 1;
                const int dx = right_c + 2;
                const int dw = right_w - 4;

                if (inspected_.issues.empty()) {
                    scr_.fill_rect(dr, dx, dw, 1, { p.ok, p.bg_ok, ATTR_BOLD });
                    scr_.put_text(dr++, dx + 1, dw - 2, "✓ Zero structural or metadata issues detected.", { p.ok, p.bg_ok, ATTR_BOLD });
                    ++dr;
                    scr_.put_text(dr++, dx, dw, "• Press [w] to run a deep NaN/Inf float weight scan.", { p.fg_secondary, p.bg_panel, ATTR_NONE });
                    scr_.put_text(dr++, dx, dw, "• Press [l] to explore all KV Metadata and Tensors.", { p.fg_secondary, p.bg_panel, ATTR_NONE });
                    scr_.put_text(dr++, dx, dw, "• Press [t] to preview or inject a clean Chat Template.", { p.fg_secondary, p.bg_panel, ATTR_NONE });
                } else {
                    for (const auto & iss : inspected_.issues) {
                        if (dr >= pt + ph - 1) break;
                        const bool is_err = (iss.severity == gguf_issue_severity::ERR);
                        const bool is_warn = (iss.severity == gguf_issue_severity::WARNING);
                        const tui_color fg = is_err ? p.err : (is_warn ? p.warn : p.info);
                        const tui_color bg = is_err ? p.bg_err : (is_warn ? p.bg_warn : p.bg_info);
                        const char * tag = is_err ? "ERR" : (is_warn ? "WARN" : "INFO");
                        int cx = dx;
                        cx += scr_.put_badge(dr, cx, 8, tag, fg, bg, true) + 1;
                        cx += scr_.put_text(dr, cx, dw - (cx - dx), iss.code + (iss.auto_repairable ? "  [auto-fix]" : ""), { fg, p.bg_panel, ATTR_BOLD });
                        ++dr;
                        if (dr < pt + ph - 1) {
                            scr_.put_text(dr++, dx + 2, dw - 2, iss.message, { p.fg_primary, p.bg_panel, ATTR_NONE });
                        }
                        if (dr < pt + ph - 1 && !iss.suggestion.empty()) {
                            scr_.put_text(dr++, dx + 2, dw - 2, "↳ " + iss.suggestion, { p.fg_muted, p.bg_panel, ATTR_ITALIC });
                        }
                        ++dr;
                    }
                }
            }
            return;
        }

        if (doctor_view_ == doctor_view::KV) {
            std::vector<size_t> matches;
            const std::string q = to_lower_str(doctor_filter_.value);
            for (size_t i = 0; i < inspected_.kv_preview.size(); ++i) {
                if (q.empty() || to_lower_str(inspected_.kv_preview[i].first + " " + inspected_.kv_preview[i].second).find(q) != std::string::npos) {
                    matches.push_back(i);
                }
            }
            if (kv_sel_ >= matches.size()) kv_sel_ = matches.empty() ? 0 : matches.size() - 1;

            scr_.draw_panel(pt, 1, W, ph, "KV Metadata Explorer",
                std::to_string(matches.size()) + " keys · [/] Filter", true, false);

            const int list_top = pt + 2;
            const int list_h = std::max(1, ph - 5);
            const int key_w = std::max(22, std::min(44, (W - 6) * 42 / 100));
            scr_.put_text(pt + 1, 3, key_w, "KEY", { p.fg_muted, p.bg_panel, ATTR_BOLD });
            scr_.put_text(pt + 1, 4 + key_w, W - key_w - 6, "VALUE", { p.fg_muted, p.bg_panel, ATTR_BOLD });

            if (kv_sel_ < kv_scroll_) kv_scroll_ = kv_sel_;
            if (kv_sel_ >= kv_scroll_ + static_cast<size_t>(list_h)) kv_scroll_ = kv_sel_ - static_cast<size_t>(list_h) + 1;

            for (int i = 0; i < list_h; ++i) {
                const size_t idx = kv_scroll_ + static_cast<size_t>(i);
                if (idx >= matches.size()) break;
                const auto & kvp = inspected_.kv_preview[matches[idx]];
                const bool sel = (idx == kv_sel_);
                const int r = list_top + i;
                const tui_color row_bg = sel ? p.bg_select : p.bg_panel;
                if (sel) scr_.fill_rect(r, 2, W - 3, 1, { p.fg_primary, row_bg, ATTR_BOLD });
                scr_.put_text(r, 3, key_w, kvp.first, { sel ? p.accent_hi : p.info, row_bg, sel ? ATTR_BOLD : ATTR_NONE });
                scr_.put_text(r, 4 + key_w, W - key_w - 6, kvp.second, { sel ? p.fg_primary : p.fg_secondary, row_bg, ATTR_NONE });
            }
            scr_.draw_scrollbar(list_top, W, list_h, static_cast<int>(kv_scroll_), list_h, static_cast<int>(matches.size()));

            // Selected KV full preview strip
            if (ph >= 7 && kv_sel_ < matches.size()) {
                const int det_r = pt + ph - 3;
                scr_.draw_hline(det_r, 2, W - 2, p.border_muted);
                const auto & kvp = inspected_.kv_preview[matches[kv_sel_]];
                scr_.put_text(det_r + 1, 3, W - 5, kvp.first + " = " + kvp.second, { p.fg_primary, p.bg_panel, ATTR_NONE });
            }
            return;
        }

        // Sub-view 3: Tensor Explorer
        std::vector<size_t> t_indices;
        const std::string q = to_lower_str(doctor_filter_.value);
        uint64_t total_tensor_bytes = 0;
        for (size_t i = 0; i < inspected_.tensors.size(); ++i) {
            total_tensor_bytes += inspected_.tensors[i].byte_size;
            if (q.empty() ||
                to_lower_str(inspected_.tensors[i].name + " " + gguf_tensor_type_name(inspected_.tensors[i].type)).find(q) != std::string::npos) {
                t_indices.push_back(i);
            }
        }
        std::sort(t_indices.begin(), t_indices.end(), [&](size_t a, size_t b) {
            const auto & ta = inspected_.tensors[a];
            const auto & tb = inspected_.tensors[b];
            if (tensor_sort_mode_ == 0 && ta.byte_size != tb.byte_size) return ta.byte_size > tb.byte_size;
            if (tensor_sort_mode_ == 2 && ta.type != tb.type) return ta.type < tb.type;
            return ta.name < tb.name;
        });
        if (tensor_sel_ >= t_indices.size()) tensor_sel_ = t_indices.empty() ? 0 : t_indices.size() - 1;

        static const char * kTSorts[3] = { "Size ↓", "Name ↑", "Type" };
        scr_.draw_panel(pt, 1, W, ph, "Tensor Explorer",
            std::to_string(t_indices.size()) + " tensors · Sort: " + kTSorts[tensor_sort_mode_] + " [o]", true, false);

        const int list_top = pt + 2;
        const int list_h = std::max(1, ph - 3);
        const int iw = W - 4;
        const int name_w = std::max(16, iw - 48);

        scr_.put_text(pt + 1, 3, name_w, "TENSOR NAME", { p.fg_muted, p.bg_panel, ATTR_BOLD });
        scr_.put_text(pt + 1, 4 + name_w, 15, "SHAPE", { p.fg_muted, p.bg_panel, ATTR_BOLD });
        scr_.put_text(pt + 1, 20 + name_w, 8, "TYPE", { p.fg_muted, p.bg_panel, ATTR_BOLD });
        scr_.put_text_right(pt + 1, 2, iw - 1, "SIZE / SHARE", { p.fg_muted, p.bg_panel, ATTR_BOLD });

        if (tensor_sel_ < tensor_scroll_) tensor_scroll_ = tensor_sel_;
        if (tensor_sel_ >= tensor_scroll_ + static_cast<size_t>(list_h)) tensor_scroll_ = tensor_sel_ - static_cast<size_t>(list_h) + 1;

        for (int i = 0; i < list_h; ++i) {
            const size_t idx = tensor_scroll_ + static_cast<size_t>(i);
            if (idx >= t_indices.size()) break;
            const auto & t = inspected_.tensors[t_indices[idx]];
            const bool sel = (idx == tensor_sel_);
            const int r = list_top + i;
            const tui_color row_bg = sel ? p.bg_select : p.bg_panel;
            if (sel) scr_.fill_rect(r, 2, W - 3, 1, { p.fg_primary, row_bg, ATTR_BOLD });

            scr_.put_text(r, 3, name_w, t.name, { sel ? p.fg_primary : p.fg_secondary, row_bg, sel ? ATTR_BOLD : ATTR_NONE });
            scr_.put_text(r, 4 + name_w, 15, format_dims(t.dims), { p.fg_muted, row_bg, ATTR_NONE });
            scr_.put_text(r, 20 + name_w, 8, gguf_tensor_type_name(t.type), { p.accent_hi, row_bg, ATTR_NONE });

            const double share = total_tensor_bytes > 0 ? static_cast<double>(t.byte_size) / static_cast<double>(total_tensor_bytes) : 0.0;
            const int bar_c = W - 11;
            scr_.put_text_right(r, 29 + name_w, std::max(8, bar_c - (30 + name_w)), format_bytes(t.byte_size), { sel ? p.fg_primary : p.fg_secondary, row_bg, ATTR_NONE });
            if (W >= 80) {
                scr_.draw_meter(r, bar_c, 9, std::min(1.0, share * 8.0), p.info);
            }
        }
        scr_.draw_scrollbar(list_top, W, list_h, static_cast<int>(tensor_scroll_), list_h, static_cast<int>(t_indices.size()));
    }

    // ------------------------------------------------------------------------
    // Tab 5: Live Ops (Hardware Telemetry, Managed Servers, Live Logs)
    // ------------------------------------------------------------------------

    void render_ops_tab(int top, int h) {
        const auto & p = scr_.palette();
        const int W = scr_.width();

        const int hw_h = std::min(7, std::max(5, h / 4));
        const int srv_h = std::min(8, std::max(5, (h - hw_h) / 3 + 1));
        const int log_h = std::max(4, h - hw_h - srv_h);

        // 1. Live Hardware Telemetry (2 side-by-side cards if wide)
        const bool split_hw = (W >= 88);
        const int gpu_w = split_hw ? (W / 2) : W;
        const int cpu_c = gpu_w + 2;
        const int cpu_w = split_hw ? (W - cpu_c + 1) : 0;

        scr_.draw_panel(top, 1, gpu_w, hw_h, "GPU Telemetry", hw_.unified_memory ? "Unified Memory" : (hw_.has_gpu() ? "Discrete VRAM" : "No GPU"), false, false);
        {
            int r = top + 1;
            const int x = 3;
            const int iw = gpu_w - 4;
            if (hw_.has_gpu()) {
                for (const auto & d : hw_.devices) {
                    if (!d.is_gpu || r >= top + hw_h - 1) continue;
                    const uint64_t used = d.memory_total > d.memory_free ? (d.memory_total - d.memory_free) : 0;
                    const double ratio = d.memory_total > 0 ? static_cast<double>(used) / static_cast<double>(d.memory_total) : 0.0;
                    scr_.put_text(r++, x, iw, d.description, { p.accent_hi, p.bg_panel, ATTR_BOLD });
                    if (r < top + hw_h - 1) {
                        const int bw = std::max(8, std::min(16, iw - 30));
                        scr_.draw_meter(r, x, bw, ratio, ratio > 0.88 ? p.err : (ratio > 0.70 ? p.warn : p.ok));
                        scr_.put_text(r++, x + bw + 1, iw - bw - 1,
                            format_bytes(used) + "/" + format_bytes(d.memory_total) + " (" + format_bytes(d.memory_free) + " free)",
                            { p.fg_secondary, p.bg_panel, ATTR_NONE });
                    }
                    break;
                }
                if (r < top + hw_h - 1) {
                    scr_.put_text(r, x, 9, "VRAM % ", { p.fg_muted, p.bg_panel, ATTR_NONE });
                    scr_.draw_sparkline(r, x + 9, std::max(8, iw - 10), vram_history_, p.accent_hi, 0.0, 100.0);
                }
            } else {
                scr_.put_text(r++, x, iw, "Running on CPU backend (" + hw_.os_name + " " + hw_.arch_name + ")", { p.fg_secondary, p.bg_panel, ATTR_NONE });
                scr_.put_text(r++, x, iw, "Compile with CUDA, ROCm, Vulkan, or Metal for GPU offload.", { p.fg_muted, p.bg_panel, ATTR_NONE });
            }
        }

        if (split_hw && cpu_w >= 26) {
            scr_.draw_panel(top, cpu_c, cpu_w, hw_h, "Host CPU & Memory", hw_.os_name + " · " + hw_.arch_name, false, false);
            int r = top + 1;
            const int x = cpu_c + 2;
            const int iw = cpu_w - 4;
            scr_.put_text(r++, x, iw, std::to_string(hw_.cpu_physical_cores) + " physical cores / " + std::to_string(hw_.cpu_threads) + " logical threads", { p.fg_primary, p.bg_panel, ATTR_BOLD });
            if (r < top + hw_h - 1) {
                const uint64_t used = hw_.host_ram_total > hw_.host_ram_available ? (hw_.host_ram_total - hw_.host_ram_available) : 0;
                const double ratio = hw_.host_ram_total > 0 ? static_cast<double>(used) / static_cast<double>(hw_.host_ram_total) : 0.0;
                const int bw = std::max(8, std::min(20, iw - 24));
                scr_.draw_meter(r, x, bw, ratio, p.info);
                scr_.put_text(r++, x + bw + 1, iw - bw - 1,
                    format_bytes(used) + "/" + format_bytes(hw_.host_ram_total),
                    { p.fg_secondary, p.bg_panel, ATTR_NONE });
            }
            if (r < top + hw_h - 1) {
                scr_.put_text(r, x, 9, "RAM  % ", { p.fg_muted, p.bg_panel, ATTR_NONE });
                scr_.draw_sparkline(r, x + 9, std::max(8, iw - 10), ram_history_, p.info, 0.0, 100.0);
            }
        }

        // 2. Managed Servers
        const int srv_top = top + hw_h;
        scr_.draw_panel(srv_top, 1, W, srv_h, "Managed Servers (" + std::to_string(servers_.size()) + ")",
            "[s] Start · [c] Chat · [x] Stop · [X] Stop All", true, false);
        if (servers_.empty()) {
            scr_.put_text(srv_top + 2, 4, W - 8, "No Newt-managed servers running. Press [s] to configure & start one.", { p.fg_muted, p.bg_panel, ATTR_NONE });
        } else {
            scr_.put_text(srv_top + 1, 3, 12, "STATUS", { p.fg_muted, p.bg_panel, ATTR_BOLD });
            scr_.put_text(srv_top + 1, 16, 8, "PID", { p.fg_muted, p.bg_panel, ATTR_BOLD });
            scr_.put_text(srv_top + 1, 25, 26, "ENDPOINT", { p.fg_muted, p.bg_panel, ATTR_BOLD });
            scr_.put_text(srv_top + 1, 52, std::max(10, W - 54), "MODEL", { p.fg_muted, p.bg_panel, ATTR_BOLD });

            const int vis = std::max(1, srv_h - 3);
            for (int i = 0; i < vis && static_cast<size_t>(i) < servers_.size(); ++i) {
                const auto & s = servers_[static_cast<size_t>(i)];
                const bool sel = (static_cast<size_t>(i) == server_sel_);
                const int r = srv_top + 2 + i;
                const tui_color row_bg = sel ? p.bg_select : p.bg_panel;
                if (sel) {
                    scr_.fill_rect(r, 2, W - 3, 1, { p.fg_primary, row_bg, ATTR_BOLD });
                    scr_.put_text(r, 2, 1, "▸", { p.accent_hi, row_bg, ATTR_BOLD });
                }
                scr_.put_text(r, 3, 12, s.healthy ? "● Healthy" : "◌ Starting", { s.healthy ? p.ok : p.warn, row_bg, ATTR_BOLD });
                scr_.put_text(r, 16, 8, std::to_string(s.pid), { p.fg_secondary, row_bg, ATTR_NONE });
                scr_.put_text(r, 25, 26, s.url, { p.info, row_bg, ATTR_NONE });
                scr_.put_text(r, 52, std::max(10, W - 54), s.model_name, { sel ? p.fg_primary : p.fg_secondary, row_bg, sel ? ATTR_BOLD : ATTR_NONE });
            }
        }

        // 3. Interactive Live Server Logs
        const int log_top = srv_top + srv_h;
        std::string log_meta = std::string(log_follow_ ? "● Follow" : "Paused") + " · PgUp/PgDn";
        if (!log_filter_.value.empty()) log_meta = "Filter: \"" + log_filter_.value + "\" · " + log_meta;
        scr_.draw_panel(log_top, 1, W, log_h, "Server Logs", log_meta, false, false);

        std::vector<const std::string *> lines;
        const std::string lq = to_lower_str(log_filter_.value);
        for (const auto & ln : selected_logs_) {
            if (lq.empty() || to_lower_str(ln).find(lq) != std::string::npos) {
                lines.push_back(&ln);
            }
        }
        const int vis = std::max(1, log_h - 2);
        const size_t max_sc = lines.size() > static_cast<size_t>(vis) ? (lines.size() - static_cast<size_t>(vis)) : 0;
        if (log_follow_ || log_scroll_ > max_sc) log_scroll_ = max_sc;

        if (lines.empty()) {
            scr_.put_text(log_top + 1, 3, W - 6, "No log lines available.", { p.fg_dim, p.bg_panel, ATTR_NONE });
        } else {
            for (int i = 0; i < vis; ++i) {
                const size_t idx = log_scroll_ + static_cast<size_t>(i);
                if (idx >= lines.size()) break;
                const std::string & ln = *lines[idx];
                const std::string low = to_lower_str(ln);
                tui_color fg = p.fg_secondary;
                if (low.find("error") != std::string::npos || low.find("fail") != std::string::npos) fg = p.err;
                else if (low.find("warn") != std::string::npos) fg = p.warn;
                else if (low.find("listening") != std::string::npos || low.find("200") != std::string::npos || low.find("ready") != std::string::npos) fg = p.ok;
                else if (low.find("http") != std::string::npos || low.find("slot") != std::string::npos) fg = p.info;
                scr_.put_text(log_top + 1 + i, 3, W - 5, ln, { fg, p.bg_panel, ATTR_NONE });
            }
            scr_.draw_scrollbar(log_top + 1, W, vis, static_cast<int>(log_scroll_), vis, static_cast<int>(lines.size()));
        }
    }

    // ------------------------------------------------------------------------
    // Modals & Toast Overlay
    // ------------------------------------------------------------------------

    void render_modal() {
        const auto & p = scr_.palette();
        const int W = scr_.width();
        const int H = scr_.height();

        if (modal_ == modal_kind::PALETTE) {
            const int mw = std::min(W - 4, 72);
            const int mh = std::min(H - 4, 18);
            const int mr = std::max(2, (H - mh) / 2);
            const int mc = std::max(2, (W - mw) / 2);

            scr_.draw_panel(mr, mc, mw, mh, "Command Palette", "Enter run · Esc close", true, true);
            scr_.draw_text_input(mr + 1, mc + 2, mw - 4, palette_query_.value, palette_query_.cursor, "Type a command, tab, theme, or model…", true);
            scr_.draw_hline(mr + 2, mc + 1, mw - 2, p.border_muted);

            const int list_top = mr + 3;
            const int list_h = std::max(1, mh - 4);
            size_t scroll = 0;
            if (palette_sel_ >= static_cast<size_t>(list_h)) scroll = palette_sel_ - static_cast<size_t>(list_h) + 1;

            for (int i = 0; i < list_h; ++i) {
                const size_t idx = scroll + static_cast<size_t>(i);
                if (idx >= filtered_palette_.size()) break;
                const auto & item = all_palette_[filtered_palette_[idx]];
                const bool sel = (idx == palette_sel_);
                const int r = list_top + i;
                const tui_color row_bg = sel ? p.bg_select : p.bg_elevated;
                if (sel) scr_.fill_rect(r, mc + 2, mw - 4, 1, { p.fg_primary, row_bg, ATTR_BOLD });
                scr_.put_text(r, mc + 3, 9, item.category, { p.accent_hi, row_bg, ATTR_BOLD });
                scr_.put_text(r, mc + 12, mw - 24, item.label, { sel ? p.fg_primary : p.fg_secondary, row_bg, sel ? ATTR_BOLD : ATTR_NONE });
                if (!item.shortcut.empty()) {
                    scr_.put_text_right(r, mc + 2, mw - 5, "[" + item.shortcut + "]", { p.fg_muted, row_bg, ATTR_NONE });
                }
            }
            return;
        }

        if (modal_ == modal_kind::LAUNCH_CONFIG) {
            const local_model * m = selected_model();
            if (!m) return;
            const int mw = std::min(W - 4, 78);
            const int mh = std::min(H - 2, 22);
            const int mr = std::max(2, (H - mh) / 2);
            const int mc = std::max(2, (W - mw) / 2);

            scr_.draw_panel(mr, mc, mw, mh, "Launch Configurator · " + m->name, "←/→ adjust · ↑/↓ field", true, true);

            const uint32_t eff_ctx = launch_profile_.ctx_size > 0 ? launch_profile_.ctx_size : m->fit.context_length;
            const model_fit_report live_fit = check_model_fit(m->info, hw_, eff_ctx, false, m->mtp_draft_path, m->mtp_draft_bytes);

            struct row_def { const char * label; std::string val; const char * note; };
            std::ostringstream temp_ss;
            temp_ss << std::fixed << std::setprecision(1) << launch_profile_.temperature;
            const row_def rows[8] = {
                { "Context Length (-c)",  std::to_string(eff_ctx) + " tokens",                                       "←/→ cycle 2K..128K" },
                { "GPU Layers (-ngl)",    launch_profile_.n_gpu_layers >= 999 || launch_profile_.n_gpu_layers < 0 ? "All GPU (999)" : std::to_string(launch_profile_.n_gpu_layers), "←/→ adjust layers" },
                { "Flash Attention (-fa)",launch_profile_.flash_attn == 1 ? "ON" : "OFF",                             "Space toggle" },
                { "Speculative Mode",     launch_profile_.spec_mode,                                                 "auto / zaya / mtp / ngram / off" },
                { "PLE CPU Offload (-ot)",launch_profile_.ple_offload < 0 ? "Auto" : (launch_profile_.ple_offload ? "ON" : "OFF"), "Keep dense compute on GPU" },
                { "Reasoning Budget",     launch_profile_.reasoning_budget < 0 ? "Unrestricted (-1)" : (launch_profile_.reasoning_budget == 0 ? "Off (0)" : std::to_string(launch_profile_.reasoning_budget) + " tok"), "←/→ cycle budget" },
                { "Temperature",          temp_ss.str(),                                                              "←/→ step 0.1" },
                { "Server Port",          std::to_string(launch_profile_.port) + " (" + launch_profile_.host + ")",   "←/→ adjust port" },
            };

            int r = mr + 1;
            for (int i = 0; i < 8 && r < mr + mh - 6; ++i, ++r) {
                const bool sel = (i == launch_field_sel_);
                const tui_color row_bg = sel ? p.bg_select : p.bg_elevated;
                if (sel) {
                    scr_.fill_rect(r, mc + 2, mw - 4, 1, { p.fg_primary, row_bg, ATTR_BOLD });
                    scr_.put_text(r, mc + 2, 1, "▸", { p.accent_hi, row_bg, ATTR_BOLD });
                }
                scr_.put_text(r, mc + 4, 23, rows[i].label, { sel ? p.fg_primary : p.fg_secondary, row_bg, sel ? ATTR_BOLD : ATTR_NONE });
                scr_.put_text(r, mc + 28, 22, "◂ " + rows[i].val + " ▸", { p.accent_hi, row_bg, ATTR_BOLD });
                if (mw >= 68) {
                    scr_.put_text_right(r, mc + 2, mw - 5, rows[i].note, { p.fg_muted, row_bg, ATTR_NONE });
                }
            }

            // Live recalculated VRAM / Fit preview
            scr_.draw_hline(r++, mc + 1, mw - 2, p.border_muted);
            tui_color vfg, vbg;
            verdict_colors(live_fit.verdict, p, vfg, vbg);
            scr_.fill_rect(r, mc + 2, mw - 4, 1, { vfg, vbg, ATTR_BOLD });
            scr_.put_text(r++, mc + 3, mw - 6, verdict_badge(live_fit.verdict) + "  " + live_fit.headline, { vfg, vbg, ATTR_BOLD });

            if (r < mr + mh - 3 && hw_.total_vram > 0) {
                const double vr = std::min(1.0, static_cast<double>(live_fit.total_required_bytes) / static_cast<double>(std::max<uint64_t>(1, hw_.total_vram)));
                scr_.put_text(r, mc + 2, 6, "VRAM ", { p.fg_muted, p.bg_elevated, ATTR_NONE });
                scr_.draw_meter(r, mc + 8, std::max(10, mw - 30), vr, vr > 0.95 ? p.err : (vr > 0.78 ? p.warn : p.ok));
                scr_.put_text_right(r++, mc + 2, mw - 5, format_bytes(live_fit.total_required_bytes) + "/" + format_bytes(hw_.total_vram), { p.fg_secondary, p.bg_elevated, ATTR_NONE });
            }
            if (r < mr + mh - 2) {
                std::string args_str;
                for (const auto & a : launch_profile_.to_extra_args(false)) {
                    if (!args_str.empty()) args_str += " ";
                    args_str += a;
                }
                scr_.put_text(r++, mc + 2, mw - 4, "Overrides: " + (args_str.empty() ? "(auto defaults)" : args_str), { p.fg_muted, p.bg_elevated, ATTR_NONE });
            }

            // Action strip
            const int fr = mr + mh - 2;
            int fx = mc + 2;
            fx += scr_.put_key_hint(fr, fx, mw - 4, "Enter", "CLI Chat");
            fx += scr_.put_key_hint(fr, fx, mw - (fx - mc) - 2, "t", "TUI Chat");
            fx += scr_.put_key_hint(fr, fx, mw - (fx - mc) - 2, "s", "Serve");
            fx += scr_.put_key_hint(fr, fx, mw - (fx - mc) - 2, "w", "Save");
            scr_.put_key_hint(fr, fx, mw - (fx - mc) - 2, "Esc", "Cancel");
            return;
        }

        if (modal_ == modal_kind::TEXT_INPUT) {
            const int mw = std::min(W - 4, 68);
            const int mh = 7;
            const int mr = std::max(2, (H - mh) / 2);
            const int mc = std::max(2, (W - mw) / 2);
            scr_.draw_panel(mr, mc, mw, mh, text_modal_title_, "Enter confirm · Esc cancel", true, true);
            scr_.put_text(mr + 2, mc + 2, mw - 4, text_modal_subtitle_, { p.fg_secondary, p.bg_elevated, ATTR_NONE });
            scr_.draw_text_input(mr + 4, mc + 2, mw - 4, text_modal_field_.value, text_modal_field_.cursor, "", true);
            return;
        }

        if (modal_ == modal_kind::CONFIRM_DELETE) {
            const local_model * m = selected_model();
            if (!m) return;
            const int mw = std::min(W - 4, 64);
            const int mh = 9;
            const int mr = std::max(2, (H - mh) / 2);
            const int mc = std::max(2, (W - mw) / 2);
            scr_.draw_panel(mr, mc, mw, mh, "Confirm Delete Model", "Irreversible", true, true);
            scr_.put_text(mr + 2, mc + 3, mw - 6, "Permanently delete this model from disk?", { p.err, p.bg_elevated, ATTR_BOLD });
            scr_.put_text(mr + 4, mc + 3, mw - 6, m->name + " (" + format_bytes(m->info.total_shards_size > 0 ? m->info.total_shards_size : m->info.file_size) + ")", { p.fg_primary, p.bg_elevated, ATTR_NONE });
            scr_.put_text(mr + 5, mc + 3, mw - 6, m->path, { p.fg_muted, p.bg_elevated, ATTR_NONE });
            scr_.put_text(mr + 7, mc + 3, mw - 6, "[y] Yes, Delete Permanently   ·   [n / Esc] Cancel", { p.warn, p.bg_elevated, ATTR_BOLD });
            return;
        }

        if (modal_ == modal_kind::REPAIR_PREVIEW) {
            const int mw = std::min(W - 4, 72);
            const int mh = std::min(H - 4, 16);
            const int mr = std::max(2, (H - mh) / 2);
            const int mc = std::max(2, (W - mw) / 2);
            scr_.draw_panel(mr, mc, mw, mh, "GGUF Repair Dry-Run Preview", "Non-destructive (.bak saved)", true, true);
            int r = mr + 2;
            if (!repair_preview_res_.ok) {
                scr_.put_text(r++, mc + 3, mw - 6, "✗ Cannot auto-repair:", { p.err, p.bg_elevated, ATTR_BOLD });
                for (const auto & ln : wrap_text_lines(repair_preview_res_.error, static_cast<size_t>(mw - 6))) {
                    if (r < mr + mh - 2) scr_.put_text(r++, mc + 3, mw - 6, ln, { p.fg_primary, p.bg_elevated, ATTR_NONE });
                }
            } else if (!repair_preview_res_.modified) {
                scr_.put_text(r++, mc + 3, mw - 6, "✓ File is already clean — no modifications required.", { p.ok, p.bg_elevated, ATTR_BOLD });
            } else {
                scr_.put_text(r++, mc + 3, mw - 6, "Planned repair actions:", { p.accent_hi, p.bg_elevated, ATTR_BOLD });
                for (const auto & act : repair_preview_res_.actions) {
                    if (r < mr + mh - 3) scr_.put_text(r++, mc + 4, mw - 8, "• " + act, { p.fg_primary, p.bg_elevated, ATTR_NONE });
                }
                if (r < mr + mh - 2) {
                    ++r;
                    scr_.put_text(r++, mc + 3, mw - 6, "Original file will be backed up to <model>.bak before atomic replace.", { p.fg_muted, p.bg_elevated, ATTR_ITALIC });
                }
            }
            scr_.put_text(mr + mh - 2, mc + 3, mw - 6,
                (repair_preview_res_.ok && repair_preview_res_.modified) ? "[Enter / y] Apply Repair   ·   [Esc] Cancel" : "[Enter / Esc] Close",
                { p.accent_hi, p.bg_elevated, ATTR_BOLD });
            return;
        }

        if (modal_ == modal_kind::TEMPLATE_PICKER) {
            static const char * kPresets[6] = { "auto", "chatml", "llama3", "gemma", "mistral", "deepseek" };
            static const char * kDesc[6]    = {
                "Detect best template from GGUF general.architecture",
                "Universal ChatML (<|im_start|> — Qwen, SmolLM, Phi)",
                "Meta Llama 3 (<|start_header_id|>)",
                "Google Gemma (<start_of_turn>)",
                "Mistral Instruct ([INST] ... [/INST])",
                "DeepSeek (<|User|> / <|Assistant|>)"
            };
            const int mw = std::min(W - 4, 72);
            const int mh = 15;
            const int mr = std::max(2, (H - mh) / 2);
            const int mc = std::max(2, (W - mw) / 2);
            scr_.draw_panel(mr, mc, mw, mh, "Inject Chat Template", "Enter preview · Esc cancel", true, true);
            for (int i = 0; i < 6; ++i) {
                const bool sel = (i == template_sel_);
                const int r = mr + 2 + i;
                const tui_color row_bg = sel ? p.bg_select : p.bg_elevated;
                if (sel) scr_.fill_rect(r, mc + 2, mw - 4, 1, { p.fg_primary, row_bg, ATTR_BOLD });
                scr_.put_text(r, mc + 3, 12, kPresets[i], { p.accent_hi, row_bg, ATTR_BOLD });
                scr_.put_text(r, mc + 16, mw - 19, kDesc[i], { sel ? p.fg_primary : p.fg_secondary, row_bg, ATTR_NONE });
            }
            scr_.draw_hline(mr + 9, mc + 1, mw - 2, p.border_muted);
            const std::string key = (template_sel_ == 0 && !inspected_.architecture.empty()) ? inspected_.architecture : kPresets[template_sel_];
            const std::string sample = builtin_chat_template(key);
            scr_.put_text(mr + 10, mc + 3, mw - 6, "Preview:", { p.fg_muted, p.bg_elevated, ATTR_BOLD });
            scr_.put_text(mr + 11, mc + 3, mw - 6, sample, { p.info, p.bg_elevated, ATTR_NONE });
            return;
        }

        if (modal_ == modal_kind::PULL_PROGRESS) {
            const int mw = std::min(W - 4, 74);
            const int mh = std::min(H - 4, 14);
            const int mr = std::max(2, (H - mh) / 2);
            const int mc = std::max(2, (W - mw) / 2);
            const bool active = bg_state_->running.load(std::memory_order_acquire);
            scr_.draw_panel(mr, mc, mw, mh,
                active ? (std::string(spinner_glyph(tick_)) + " Pulling Model") : "Pull Complete",
                active ? "Downloading…" : "Enter / Esc close", true, true);
            scr_.put_text(mr + 1, mc + 3, mw - 6, pull_spec_label_, { p.accent_hi, p.bg_elevated, ATTR_BOLD });
            scr_.draw_hline(mr + 2, mc + 1, mw - 2, p.border_muted);
            std::vector<std::string> logs;
            {
                std::lock_guard<std::mutex> lk(bg_state_->mu);
                logs = bg_state_->logs;
            }
            const int vis = std::max(1, mh - 5);
            const size_t start = logs.size() > static_cast<size_t>(vis) ? (logs.size() - static_cast<size_t>(vis)) : 0;
            for (int i = 0; i < vis && start + static_cast<size_t>(i) < logs.size(); ++i) {
                scr_.put_text(mr + 3 + i, mc + 3, mw - 6, logs[start + static_cast<size_t>(i)], { p.fg_secondary, p.bg_elevated, ATTR_NONE });
            }
            return;
        }

        if (modal_ == modal_kind::HELP) {
            const int mw = std::min(W - 4, 88);
            const int mh = std::min(H - 2, 20);
            const int mr = std::max(2, (H - mh) / 2);
            const int mc = std::max(2, (W - mw) / 2);
            scr_.draw_panel(mr, mc, mw, mh, "Newt Keyboard & Mouse Guide", "Esc / ? close", true, true);

            const std::vector<std::pair<const char *, const char *>> left_col = {
                { "GLOBAL", "" },
                { "1-5 / Tab",   "Switch tabs (1..5)" },
                { "Ctrl+K / :",  "Command Palette search" },
                { "T",           "Cycle 4 color themes" },
                { "Ctrl+R",      "Refresh models & hardware" },
                { "q / 2xCtrl+C", "Quit Newt cleanly" },
                { "", "" },
                { "MODELS HUB", "" },
                { "Enter",       "Launch llama-cli chat" },
                { "Space",       "Open in-TUI Live Chat" },
                { "c",           "Launch Configurator" },
                { "s / b / f",   "Serve / Bench / Exact Fit" },
                { "i / d / a",   "Doctor / Delete / Folder" },
                { "/  /  o",     "Filter / Cycle sort order" },
            };
            const std::vector<std::pair<const char *, const char *>> right_col = {
                { "LIVE CHAT", "" },
                { "Enter",       "Send & stream response" },
                { "Esc",         "Stop stream or go back" },
                { "Ctrl+T",      "Toggle <think> blocks" },
                { "/clear",      "/temp /system /think /cli" },
                { "", "" },
                { "DISCOVER & DOCTOR", "" },
                { "/  / Enter",  "Search HF / Browse quants" },
                { "h / l",       "Overview / KV / Tensors" },
                { "r / t / w",   "Repair / Template / Scan" },
                { "", "" },
                { "OPS & MOUSE", "" },
                { "x / X / f",   "Stop / Stop all / Follow" },
                { "Click/Wheel", "Click tabs, rows & scroll" },
            };

            const int mid = mc + mw / 2;
            for (size_t i = 0; i < left_col.size() && static_cast<int>(i) < mh - 3; ++i) {
                const int r = mr + 2 + static_cast<int>(i);
                if (left_col[i].second[0] == '\0') {
                    scr_.put_text(r, mc + 3, mw / 2 - 4, left_col[i].first, { p.accent_hi, p.bg_elevated, ATTR_BOLD });
                } else {
                    scr_.put_text(r, mc + 3, 12, left_col[i].first, { p.info, p.bg_elevated, ATTR_BOLD });
                    scr_.put_text(r, mc + 16, mw / 2 - 18, left_col[i].second, { p.fg_secondary, p.bg_elevated, ATTR_NONE });
                }
            }
            if (mw >= 64) {
                for (size_t i = 0; i < right_col.size() && static_cast<int>(i) < mh - 3; ++i) {
                    const int r = mr + 2 + static_cast<int>(i);
                    if (right_col[i].second[0] == '\0') {
                        scr_.put_text(r, mid + 1, mw / 2 - 4, right_col[i].first, { p.accent_hi, p.bg_elevated, ATTR_BOLD });
                    } else {
                        scr_.put_text(r, mid + 1, 12, right_col[i].first, { p.info, p.bg_elevated, ATTR_BOLD });
                        scr_.put_text(r, mid + 14, mw / 2 - 16, right_col[i].second, { p.fg_secondary, p.bg_elevated, ATTR_NONE });
                    }
                }
            }
        }
    }

    void render_toasts() {
        if (toasts_.empty() || scr_.width() < 50) return;
        const auto & p = scr_.palette();
        const int W = scr_.width();
        int r = scr_.height() - 3;
        for (auto it = toasts_.rbegin(); it != toasts_.rend() && r >= 4; ++it, r -= 2) {
            tui_color fg = p.info, bg = p.bg_elevated;
            const char * icon = "ℹ";
            switch (it->level) {
                case toast_level::OK:   fg = p.ok;   bg = p.bg_ok;   icon = "✓"; break;
                case toast_level::WARN: fg = p.warn; bg = p.bg_warn; icon = "⚠"; break;
                case toast_level::ERR:  fg = p.err;  bg = p.bg_err;  icon = "✗"; break;
                case toast_level::INFO: fg = p.info; bg = p.bg_info; icon = "◆"; break;
            }
            const int tw = std::min(52, std::max(24, static_cast<int>(utf8_display_width(it->message)) + 6));
            const int c = std::max(2, W - tw - 1);
            scr_.fill_rect(r, c, tw, 1, { fg, bg, ATTR_BOLD });
            scr_.put_text(r, c, 1, "┃", { fg, bg, ATTR_BOLD });
            scr_.put_text(r, c + 2, tw - 3, std::string(icon) + " " + it->message, { p.fg_primary, bg, ATTR_BOLD });
        }
    }

    // ========================================================================
    // Member State
    // ========================================================================

    std::string argv0_;
    std::vector<std::string> cli_extra_dirs_;
    bool headless_ = false;
    bool running_ = false;
    bool initial_loading_ = false;
    bool ctrl_c_armed_ = false;
    std::chrono::steady_clock::time_point ctrl_c_armed_until_{};
    uint64_t tick_ = 0;

    tui_screen scr_;
    newt_config cfg_;
    hardware_info hw_;
    std::vector<local_model> models_;
    std::vector<size_t> filtered_model_indices_;
    std::vector<server_record> servers_;
    std::vector<std::string> selected_logs_;

    std::vector<double> vram_history_;
    std::vector<double> ram_history_;

    tui_tab tab_ = tui_tab::MODELS;
    doctor_view doctor_view_ = doctor_view::OVERVIEW;
    modal_kind modal_ = modal_kind::NONE;
    bool inline_search_active_ = false;

    // Models Hub state
    size_t model_sel_ = 0;
    size_t model_scroll_ = 0;
    std::string sort_mode_ = "fit";
    text_field model_filter_;

    // Chat state
    int64_t chat_server_pid_ = 0;
    std::vector<chat_message> chat_messages_;
    std::vector<std::string> chat_prompt_history_;
    size_t chat_hist_idx_ = 0;
    text_field chat_input_;
    std::string chat_system_prompt_;
    double chat_temp_ = 0.7;
    bool show_thinking_ = true;
    bool chat_follow_ = true;
    size_t chat_scroll_ = 0;

    // Discover state
    text_field discover_search_;
    bool discover_showing_hf_ = false;
    bool discover_in_quants_ = false;
    std::vector<hf_model_summary> hf_results_;
    std::string active_repo_;
    std::vector<hf_gguf_file> repo_quants_;
    size_t discover_sel_ = 0;
    size_t discover_scroll_ = 0;
    size_t quant_sel_ = 0;
    size_t quant_scroll_ = 0;
    std::string pull_spec_label_;

    // Doctor state
    gguf_inspection inspected_;
    std::string inspected_path_;
    text_field doctor_filter_;
    size_t kv_sel_ = 0;
    size_t kv_scroll_ = 0;
    size_t tensor_sel_ = 0;
    size_t tensor_scroll_ = 0;
    int tensor_sort_mode_ = 0; // 0=size desc, 1=name asc, 2=type
    gguf_repair_options pending_repair_opts_;
    gguf_repair_result repair_preview_res_;
    int template_sel_ = 0;

    // Ops state
    size_t server_sel_ = 0;
    size_t log_scroll_ = 0;
    bool log_follow_ = true;
    text_field log_filter_;

    // Modal state
    text_field palette_query_;
    std::vector<palette_entry> all_palette_;
    std::vector<size_t> filtered_palette_;
    size_t palette_sel_ = 0;

    model_launch_profile launch_profile_;
    int launch_field_sel_ = 0;

    std::string text_modal_title_;
    std::string text_modal_subtitle_;
    text_field text_modal_field_;
    std::function<void(const std::string &)> text_modal_submit_;

    std::deque<toast_item> toasts_;
    std::vector<tab_hit> tab_hits_;
    rect left_list_rect_;

    // Background worker
    std::thread bg_thread_;
    std::shared_ptr<bg_job_state> bg_state_;
    std::function<void()> bg_done_cb_;

    // Streaming chat worker
    std::thread chat_thread_;
    std::mutex chat_mu_;
    std::atomic<bool> chat_streaming_{ false };
    std::atomic<bool> chat_finished_{ false };
    std::atomic<bool> chat_cancel_{ false };
    std::string chat_live_raw_;
    std::string chat_live_reasoning_;
    int chat_live_tokens_ = 0;
    std::chrono::steady_clock::time_point chat_stream_started_{};
    chat_stream_result chat_pending_result_;

    // Periodic live telemetry worker
    std::thread telemetry_thread_;
    std::shared_ptr<telemetry_state> telemetry_state_;
    std::chrono::steady_clock::time_point last_telemetry_at_{};
};

} // namespace

int run_tui(const std::string & argv0, const std::vector<std::string> & extra_model_dirs) {
    newt_tui_app app(argv0, extra_model_dirs, false);
    return app.run();
}

tui_preview_result render_tui_preview(
    const tui_preview_options & opts,
    const hardware_info & hw,
    const std::vector<local_model> & models,
    const std::vector<server_record> & servers) {

    newt_tui_app app("newt", {}, true);
    app.init_headless(opts, hw, models, servers);
    return app.capture_frame();
}

} // namespace newt
