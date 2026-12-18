#include "tui-screen.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <csignal>
#include <sys/ioctl.h>
#include <sys/select.h>
#include <termios.h>
#include <unistd.h>
#endif

namespace newt {

namespace {

#if !defined(_WIN32)
volatile sig_atomic_t g_sigwinch_received = 0;
volatile sig_atomic_t g_exit_signal = 0;
volatile sig_atomic_t g_tui_screen_active = 0;
struct termios g_orig_termios{};
bool g_termios_saved = false;
bool g_atexit_registered = false;
struct sigaction g_prev_sigint{};
struct sigaction g_prev_sigterm{};
struct sigaction g_prev_sighup{};
bool g_exit_signals_installed = false;

void handle_sigwinch(int) {
    g_sigwinch_received = 1;
}

void handle_exit_signal(int sig) {
    g_exit_signal = sig;
}

void restore_terminal_atexit() {
    if (!g_tui_screen_active) {
        return;
    }
    const char seq[] = "\033[?1000l\033[?1006l\033[0m\033[?25h\033[?1049l";
    if (write(STDOUT_FILENO, seq, sizeof(seq) - 1) < 0) {
        // best effort on exit
    }
    if (g_termios_saved) {
        tcsetattr(STDIN_FILENO, TCSAFLUSH, &g_orig_termios);
    }
    g_tui_screen_active = 0;
}
#else
DWORD g_orig_in_mode = 0;
DWORD g_orig_out_mode = 0;
UINT  g_orig_out_cp = 0;
bool  g_win_console_saved = false;
bool  g_atexit_registered = false;
volatile LONG g_win_exit_signal = 0;
volatile LONG g_tui_screen_active = 0;

BOOL WINAPI handle_win_ctrl(DWORD ctrl_type) {
    if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT) {
        InterlockedExchange(&g_win_exit_signal, 1);
        return TRUE;
    }
    if (ctrl_type == CTRL_CLOSE_EVENT) {
        InterlockedExchange(&g_win_exit_signal, 2);
        return TRUE;
    }
    return FALSE;
}

void restore_terminal_atexit() {
    if (!InterlockedCompareExchange(&g_tui_screen_active, 0, 1)) {
        return;
    }
    std::fputs("\033[?1000l\033[?1006l\033[0m\033[?25h\033[?1049l", stdout);
    std::fflush(stdout);
    if (g_win_console_saved) {
        SetConsoleMode(GetStdHandle(STD_INPUT_HANDLE), g_orig_in_mode);
        SetConsoleMode(GetStdHandle(STD_OUTPUT_HANDLE), g_orig_out_mode);
        SetConsoleOutputCP(g_orig_out_cp);
    }
}
#endif

size_t utf8_char_bytes(unsigned char c) {
    if ((c & 0x80) == 0) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1;
}

uint32_t utf8_decode_one(const std::string & s, size_t pos, size_t & bytes_consumed) {
    if (pos >= s.size()) {
        bytes_consumed = 0;
        return 0;
    }
    const unsigned char c0 = static_cast<unsigned char>(s[pos]);
    const size_t n = std::min(utf8_char_bytes(c0), s.size() - pos);
    bytes_consumed = n;
    if (n == 1) {
        return c0;
    }
    if (n == 2) {
        return ((c0 & 0x1Fu) << 6) | (static_cast<unsigned char>(s[pos + 1]) & 0x3Fu);
    }
    if (n == 3) {
        return ((c0 & 0x0Fu) << 12) |
               ((static_cast<unsigned char>(s[pos + 1]) & 0x3Fu) << 6) |
               (static_cast<unsigned char>(s[pos + 2]) & 0x3Fu);
    }
    return ((c0 & 0x07u) << 18) |
           ((static_cast<unsigned char>(s[pos + 1]) & 0x3Fu) << 12) |
           ((static_cast<unsigned char>(s[pos + 2]) & 0x3Fu) << 6) |
           (static_cast<unsigned char>(s[pos + 3]) & 0x3Fu);
}

std::string to_lower_ascii(std::string s) {
    for (char & c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

tui_color dim_color(const tui_color & c) {
    if (c.is_default) {
        return c;
    }
    tui_color out = c;
    out.r = static_cast<uint8_t>((static_cast<int>(c.r) * 45) / 100);
    out.g = static_cast<uint8_t>((static_cast<int>(c.g) * 45) / 100);
    out.b = static_cast<uint8_t>((static_cast<int>(c.b) * 45) / 100);
    out.idx256 = 238;
    return out;
}

} // namespace

// ============================================================================
// Themes & Color Helpers
// ============================================================================

color_depth detect_color_depth() {
    const char * no_color = std::getenv("NO_COLOR");
    if (no_color && no_color[0] != '\0') {
        return color_depth::NONE;
    }
    const char * term = std::getenv("TERM");
    if (term && std::strcmp(term, "dumb") == 0) {
        return color_depth::NONE;
    }
    const char * colorterm = std::getenv("COLORTERM");
    if (colorterm) {
        const std::string ct = to_lower_ascii(colorterm);
        if (ct.find("truecolor") != std::string::npos || ct.find("24bit") != std::string::npos) {
            return color_depth::TRUECOLOR;
        }
    }
    const char * wt_session = std::getenv("WT_SESSION");
    if (wt_session && wt_session[0] != '\0') {
        return color_depth::TRUECOLOR;
    }
    const char * term_prog = std::getenv("TERM_PROGRAM");
    if (term_prog) {
        const std::string tp = to_lower_ascii(term_prog);
        if (tp.find("iterm") != std::string::npos ||
            tp.find("wezterm") != std::string::npos ||
            tp.find("ghostty") != std::string::npos ||
            tp.find("vscode") != std::string::npos ||
            tp.find("warp") != std::string::npos ||
            tp.find("hyper") != std::string::npos) {
            return color_depth::TRUECOLOR;
        }
    }
    if (term) {
        const std::string t = to_lower_ascii(term);
        if (t.find("kitty") != std::string::npos ||
            t.find("wezterm") != std::string::npos ||
            t.find("alacritty") != std::string::npos ||
            t.find("ghostty") != std::string::npos ||
            t.find("foot") != std::string::npos ||
            t.find("direct") != std::string::npos ||
            t.find("truecolor") != std::string::npos) {
            return color_depth::TRUECOLOR;
        }
        if (t.find("256color") != std::string::npos || t.find("xterm") != std::string::npos ||
            t.find("screen") != std::string::npos || t.find("tmux") != std::string::npos) {
            return color_depth::ANSI256;
        }
    }
    return color_depth::ANSI256;
}

std::string ansi_fg(const tui_color & c, color_depth depth) {
    if (depth == color_depth::NONE || c.is_default) {
        return "";
    }
    if (depth == color_depth::TRUECOLOR) {
        return "\033[38;2;" + std::to_string(c.r) + ";" + std::to_string(c.g) + ";" + std::to_string(c.b) + "m";
    }
    return "\033[38;5;" + std::to_string(c.idx256) + "m";
}

std::string ansi_bg(const tui_color & c, color_depth depth) {
    if (depth == color_depth::NONE || c.is_default) {
        return "";
    }
    if (depth == color_depth::TRUECOLOR) {
        return "\033[48;2;" + std::to_string(c.r) + ";" + std::to_string(c.g) + ";" + std::to_string(c.b) + "m";
    }
    return "\033[48;5;" + std::to_string(c.idx256) + "m";
}

tui_palette make_palette(tui_theme_id id) {
    tui_palette p;
    p.id = id;
    switch (id) {
        case tui_theme_id::EMERALD:
            p.name           = "Emerald";
            p.bg_canvas      = tui_color::rgb(13, 17, 23, 233);
            p.bg_panel       = tui_color::rgb(18, 23, 31, 234);
            p.bg_elevated    = tui_color::rgb(24, 31, 42, 235);
            p.bg_header      = tui_color::rgb(16, 21, 29, 234);
            p.bg_select      = tui_color::rgb(25, 48, 43, 23);
            p.bg_input       = tui_color::rgb(14, 19, 26, 233);
            p.bg_code        = tui_color::rgb(11, 15, 21, 232);
            p.bg_tab_active  = tui_color::rgb(16, 185, 129, 36);
            p.bg_tab_idle    = tui_color::rgb(26, 33, 45, 236);
            p.bg_ok          = tui_color::rgb(17, 47, 36, 22);
            p.bg_warn        = tui_color::rgb(54, 41, 16, 58);
            p.bg_err         = tui_color::rgb(58, 22, 29, 52);
            p.bg_info        = tui_color::rgb(18, 42, 58, 24);
            p.bg_accent_soft = tui_color::rgb(17, 52, 42, 23);
            p.fg_primary     = tui_color::rgb(236, 241, 248, 255);
            p.fg_secondary   = tui_color::rgb(182, 194, 210, 250);
            p.fg_muted       = tui_color::rgb(122, 136, 156, 245);
            p.fg_dim         = tui_color::rgb(74, 86, 104, 240);
            p.fg_inverse     = tui_color::rgb(9, 14, 18, 232);
            p.accent         = tui_color::rgb(52, 211, 153, 42);
            p.accent_hi      = tui_color::rgb(110, 231, 183, 85);
            p.border_focus   = tui_color::rgb(52, 211, 153, 42);
            p.border_muted   = tui_color::rgb(46, 56, 72, 238);
            p.ok             = tui_color::rgb(52, 211, 153, 78);
            p.warn           = tui_color::rgb(251, 191, 36, 214);
            p.err            = tui_color::rgb(248, 113, 113, 203);
            p.info           = tui_color::rgb(56, 189, 248, 44);
            p.purple         = tui_color::rgb(192, 132, 252, 177);
            break;

        case tui_theme_id::MIDNIGHT:
            p.name           = "Midnight";
            p.bg_canvas      = tui_color::rgb(12, 14, 24, 233);
            p.bg_panel       = tui_color::rgb(18, 21, 35, 234);
            p.bg_elevated    = tui_color::rgb(26, 30, 48, 236);
            p.bg_header      = tui_color::rgb(15, 18, 30, 234);
            p.bg_select      = tui_color::rgb(31, 41, 74, 24);
            p.bg_input       = tui_color::rgb(14, 16, 28, 233);
            p.bg_code        = tui_color::rgb(10, 12, 20, 232);
            p.bg_tab_active  = tui_color::rgb(99, 102, 241, 63);
            p.bg_tab_idle    = tui_color::rgb(27, 31, 50, 236);
            p.bg_ok          = tui_color::rgb(16, 46, 38, 22);
            p.bg_warn        = tui_color::rgb(54, 41, 18, 58);
            p.bg_err         = tui_color::rgb(60, 22, 34, 52);
            p.bg_info        = tui_color::rgb(24, 38, 68, 24);
            p.bg_accent_soft = tui_color::rgb(34, 38, 76, 60);
            p.fg_primary     = tui_color::rgb(238, 242, 255, 255);
            p.fg_secondary   = tui_color::rgb(186, 195, 222, 250);
            p.fg_muted       = tui_color::rgb(124, 134, 166, 245);
            p.fg_dim         = tui_color::rgb(72, 80, 110, 240);
            p.fg_inverse     = tui_color::rgb(12, 14, 24, 232);
            p.accent         = tui_color::rgb(129, 140, 248, 105);
            p.accent_hi      = tui_color::rgb(165, 180, 252, 147);
            p.border_focus   = tui_color::rgb(129, 140, 248, 105);
            p.border_muted   = tui_color::rgb(48, 54, 82, 238);
            p.ok             = tui_color::rgb(74, 222, 128, 78);
            p.warn           = tui_color::rgb(250, 204, 21, 214);
            p.err            = tui_color::rgb(251, 113, 133, 203);
            p.info           = tui_color::rgb(96, 165, 250, 75);
            p.purple         = tui_color::rgb(196, 181, 253, 183);
            break;

        case tui_theme_id::AMBER:
            p.name           = "Amber";
            p.bg_canvas      = tui_color::rgb(18, 15, 12, 233);
            p.bg_panel       = tui_color::rgb(24, 20, 16, 234);
            p.bg_elevated    = tui_color::rgb(33, 27, 21, 235);
            p.bg_header      = tui_color::rgb(21, 17, 13, 234);
            p.bg_select      = tui_color::rgb(58, 42, 18, 58);
            p.bg_input       = tui_color::rgb(16, 13, 10, 232);
            p.bg_code        = tui_color::rgb(14, 11, 9, 232);
            p.bg_tab_active  = tui_color::rgb(245, 158, 11, 214);
            p.bg_tab_idle    = tui_color::rgb(35, 29, 23, 236);
            p.bg_ok          = tui_color::rgb(28, 46, 24, 22);
            p.bg_warn        = tui_color::rgb(62, 44, 14, 58);
            p.bg_err         = tui_color::rgb(62, 24, 20, 52);
            p.bg_info        = tui_color::rgb(46, 38, 22, 58);
            p.bg_accent_soft = tui_color::rgb(54, 38, 16, 58);
            p.fg_primary     = tui_color::rgb(253, 243, 224, 230);
            p.fg_secondary   = tui_color::rgb(214, 193, 160, 180);
            p.fg_muted       = tui_color::rgb(154, 133, 104, 137);
            p.fg_dim         = tui_color::rgb(92, 78, 60, 240);
            p.fg_inverse     = tui_color::rgb(18, 14, 10, 232);
            p.accent         = tui_color::rgb(251, 191, 36, 214);
            p.accent_hi      = tui_color::rgb(253, 224, 71, 227);
            p.border_focus   = tui_color::rgb(245, 158, 11, 214);
            p.border_muted   = tui_color::rgb(66, 54, 40, 238);
            p.ok             = tui_color::rgb(134, 239, 172, 114);
            p.warn           = tui_color::rgb(251, 191, 36, 214);
            p.err            = tui_color::rgb(248, 113, 113, 203);
            p.info           = tui_color::rgb(253, 186, 116, 215);
            p.purple         = tui_color::rgb(244, 114, 182, 211);
            break;

        case tui_theme_id::MONO:
            p.name           = "Mono";
            p.bg_canvas      = tui_color::rgb(14, 14, 14, 233);
            p.bg_panel       = tui_color::rgb(20, 20, 20, 234);
            p.bg_elevated    = tui_color::rgb(30, 30, 30, 236);
            p.bg_header      = tui_color::rgb(18, 18, 18, 234);
            p.bg_select      = tui_color::rgb(52, 52, 52, 239);
            p.bg_input       = tui_color::rgb(12, 12, 12, 232);
            p.bg_code        = tui_color::rgb(10, 10, 10, 232);
            p.bg_tab_active  = tui_color::rgb(235, 235, 235, 254);
            p.bg_tab_idle    = tui_color::rgb(34, 34, 34, 236);
            p.bg_ok          = tui_color::rgb(34, 34, 34, 236);
            p.bg_warn        = tui_color::rgb(44, 44, 44, 238);
            p.bg_err         = tui_color::rgb(52, 52, 52, 239);
            p.bg_info        = tui_color::rgb(34, 34, 34, 236);
            p.bg_accent_soft = tui_color::rgb(40, 40, 40, 237);
            p.fg_primary     = tui_color::rgb(245, 245, 245, 255);
            p.fg_secondary   = tui_color::rgb(200, 200, 200, 250);
            p.fg_muted       = tui_color::rgb(140, 140, 140, 245);
            p.fg_dim         = tui_color::rgb(88, 88, 88, 240);
            p.fg_inverse     = tui_color::rgb(12, 12, 12, 232);
            p.accent         = tui_color::rgb(255, 255, 255, 255);
            p.accent_hi      = tui_color::rgb(255, 255, 255, 255);
            p.border_focus   = tui_color::rgb(230, 230, 230, 253);
            p.border_muted   = tui_color::rgb(68, 68, 68, 239);
            p.ok             = tui_color::rgb(235, 235, 235, 254);
            p.warn           = tui_color::rgb(200, 200, 200, 250);
            p.err            = tui_color::rgb(255, 255, 255, 255);
            p.info           = tui_color::rgb(215, 215, 215, 252);
            p.purple         = tui_color::rgb(215, 215, 215, 252);
            break;
    }
    return p;
}

tui_theme_id parse_theme_id(const std::string & name) {
    const std::string low = to_lower_ascii(name);
    if (low == "midnight" || low == "indigo" || low == "blue") return tui_theme_id::MIDNIGHT;
    if (low == "amber" || low == "gold" || low == "warm")      return tui_theme_id::AMBER;
    if (low == "mono" || low == "high-contrast" || low == "hc") return tui_theme_id::MONO;
    return tui_theme_id::EMERALD;
}

std::string theme_id_name(tui_theme_id id) {
    switch (id) {
        case tui_theme_id::EMERALD:  return "emerald";
        case tui_theme_id::MIDNIGHT: return "midnight";
        case tui_theme_id::AMBER:    return "amber";
        case tui_theme_id::MONO:     return "mono";
    }
    return "emerald";
}

// ============================================================================
// UTF-8 Width, Truncation, Bars, Sparklines & Wrapping
// ============================================================================

int codepoint_display_width(uint32_t cp) {
    if (cp == 0) return 0;
    if (cp < 32 || (cp >= 0x7F && cp < 0xA0)) return 0;
    // Combining diacritical marks & variation selectors & zero-width joiners
    if ((cp >= 0x0300 && cp <= 0x036F) ||
        (cp >= 0x1AB0 && cp <= 0x1AFF) ||
        (cp >= 0x1DC0 && cp <= 0x1DFF) ||
        (cp >= 0x200B && cp <= 0x200F) ||
        (cp >= 0x20D0 && cp <= 0x20FF) ||
        (cp >= 0xFE00 && cp <= 0xFE0F) ||
        (cp >= 0xFE20 && cp <= 0xFE2F)) {
        return 0;
    }
    // East Asian Wide, Hangul, CJK Unified, Fullwidth Forms, and Emoji blocks
    if ((cp >= 0x1100 && cp <= 0x115F) ||
        (cp >= 0x2E80 && cp <= 0xA4CF && cp != 0x303F) ||
        (cp >= 0xAC00 && cp <= 0xD7A3) ||
        (cp >= 0xF900 && cp <= 0xFAFF) ||
        (cp >= 0xFE10 && cp <= 0xFE19) ||
        (cp >= 0xFE30 && cp <= 0xFE6F) ||
        (cp >= 0xFF00 && cp <= 0xFF60) ||
        (cp >= 0xFFE0 && cp <= 0xFFE6) ||
        (cp >= 0x1F300 && cp <= 0x1FAFF) ||
        (cp >= 0x20000 && cp <= 0x2FFFD) ||
        (cp >= 0x30000 && cp <= 0x3FFFD)) {
        return 2;
    }
    return 1;
}

size_t utf8_display_width(const std::string & s) {
    size_t cols = 0;
    for (size_t i = 0; i < s.size();) {
        if (s[i] == '\033' && i + 1 < s.size() && s[i + 1] == '[') {
            i += 2;
            while (i < s.size() && !(s[i] >= '@' && s[i] <= '~')) {
                ++i;
            }
            if (i < s.size()) {
                ++i;
            }
            continue;
        }
        size_t consumed = 0;
        const uint32_t cp = utf8_decode_one(s, i, consumed);
        i += std::max<size_t>(1, consumed);
        cols += static_cast<size_t>(codepoint_display_width(cp));
    }
    return cols;
}

std::string utf8_truncate(const std::string & s, size_t max_cols) {
    if (max_cols == 0) {
        return "";
    }
    if (utf8_display_width(s) <= max_cols) {
        return s;
    }
    std::string out;
    size_t cols = 0;
    const size_t limit = max_cols > 1 ? (max_cols - 1) : 1;
    for (size_t i = 0; i < s.size();) {
        if (s[i] == '\033' && i + 1 < s.size() && s[i + 1] == '[') {
            const size_t start = i;
            i += 2;
            while (i < s.size() && !(s[i] >= '@' && s[i] <= '~')) {
                ++i;
            }
            if (i < s.size()) {
                ++i;
            }
            out.append(s, start, i - start);
            continue;
        }
        size_t consumed = 0;
        const uint32_t cp = utf8_decode_one(s, i, consumed);
        const size_t step = std::max<size_t>(1, consumed);
        const size_t w = static_cast<size_t>(codepoint_display_width(cp));
        if (cols + w > limit) {
            break;
        }
        out.append(s, i, step);
        i += step;
        cols += w;
    }
    if (max_cols > 1) {
        out += "…";
    }
    return out;
}

std::string utf8_pad(const std::string & s, size_t cols, bool right_align) {
    const std::string trunc = utf8_truncate(s, cols);
    const size_t w = utf8_display_width(trunc);
    if (w >= cols) {
        return trunc;
    }
    const size_t pad = cols - w;
    if (right_align) {
        return std::string(pad, ' ') + trunc;
    }
    return trunc + std::string(pad, ' ');
}

std::string make_progress_bar(double ratio_0_to_1, int width) {
    if (width <= 0) {
        return "";
    }
    const double clamped = std::max(0.0, std::min(1.0, ratio_0_to_1));
    const int filled = static_cast<int>(clamped * static_cast<double>(width) + 0.5);
    std::string bar;
    bar.reserve(static_cast<size_t>(width) * 3);
    for (int i = 0; i < width; ++i) {
        bar += (i < filled) ? "█" : "░";
    }
    return bar;
}

std::string make_subcell_bar(double ratio_0_to_1, int width) {
    if (width <= 0) {
        return "";
    }
    static const char * kBlocks[9] = { "░", "▏", "▎", "▍", "▌", "▋", "▊", "▉", "█" };
    const double clamped = std::max(0.0, std::min(1.0, ratio_0_to_1));
    const double total_eighths = clamped * static_cast<double>(width) * 8.0;
    const int full = static_cast<int>(total_eighths / 8.0);
    const int rem  = static_cast<int>(std::round(total_eighths - static_cast<double>(full) * 8.0));

    std::string out;
    out.reserve(static_cast<size_t>(width) * 4);
    for (int i = 0; i < width; ++i) {
        if (i < full) {
            out += kBlocks[8];
        } else if (i == full && rem > 0) {
            out += kBlocks[std::min(8, rem)];
        } else {
            out += kBlocks[0];
        }
    }
    return out;
}

std::string make_sparkline(const std::vector<double> & values, int width, double min_val, double max_val) {
    if (width <= 0) {
        return "";
    }
    static const char * kLevels[8] = { "▁", "▂", "▃", "▄", "▅", "▆", "▇", "█" };
    std::string out;
    out.reserve(static_cast<size_t>(width) * 3);
    const size_t n = values.size();
    const double span = std::max(1e-9, max_val - min_val);
    const int pad = width > static_cast<int>(n) ? (width - static_cast<int>(n)) : 0;
    for (int i = 0; i < pad; ++i) {
        out += "·";
    }
    const size_t start = n > static_cast<size_t>(width) ? (n - static_cast<size_t>(width)) : 0;
    for (size_t i = start; i < n; ++i) {
        const double norm = std::max(0.0, std::min(1.0, (values[i] - min_val) / span));
        const int idx = std::min(7, std::max(0, static_cast<int>(std::round(norm * 7.0))));
        out += kLevels[idx];
    }
    return out;
}

std::vector<std::string> wrap_text_lines(const std::string & text, size_t max_cols) {
    std::vector<std::string> out;
    if (max_cols == 0) {
        return out;
    }
    size_t line_start = 0;
    while (line_start <= text.size()) {
        size_t nl = text.find('\n', line_start);
        std::string para = (nl == std::string::npos)
            ? text.substr(line_start)
            : text.substr(line_start, nl - line_start);
        if (!para.empty() && para.back() == '\r') {
            para.pop_back();
        }
        if (para.empty()) {
            out.emplace_back("");
        } else {
            size_t pos = 0;
            while (pos < para.size()) {
                size_t cols = 0;
                size_t cur = pos;
                size_t last_space = std::string::npos;
                while (cur < para.size()) {
                    size_t consumed = 0;
                    const uint32_t cp = utf8_decode_one(para, cur, consumed);
                    const size_t step = std::max<size_t>(1, consumed);
                    const size_t w = static_cast<size_t>(codepoint_display_width(cp));
                    if (cols + w > max_cols) {
                        break;
                    }
                    if (cp == ' ') {
                        last_space = cur;
                    }
                    cols += w;
                    cur += step;
                }
                if (cur == para.size()) {
                    out.push_back(para.substr(pos));
                    break;
                }
                if (last_space != std::string::npos && last_space > pos) {
                    out.push_back(para.substr(pos, last_space - pos));
                    pos = last_space + 1;
                } else {
                    if (cur == pos) {
                        size_t consumed = 0;
                        utf8_decode_one(para, pos, consumed);
                        cur = pos + std::max<size_t>(1, consumed);
                    }
                    out.push_back(para.substr(pos, cur - pos));
                    pos = cur;
                }
            }
        }
        if (nl == std::string::npos) {
            break;
        }
        line_start = nl + 1;
    }
    return out;
}

// ============================================================================
// Escape & SGR-1006 Mouse Sequence Parser
// ============================================================================

bool parse_escape_sequence(const std::string & seq, tui_event & ev) {
    ev = tui_event{};
    if (seq.empty()) {
        ev.key = tui_key::ESC;
        return true;
    }
    if (seq[0] == 'O') {
        if (seq.size() < 2) {
            ev.key = tui_key::ESC;
            return true;
        }
        switch (seq[1]) {
            case 'A': ev.key = tui_key::UP;    return true;
            case 'B': ev.key = tui_key::DOWN;  return true;
            case 'C': ev.key = tui_key::RIGHT; return true;
            case 'D': ev.key = tui_key::LEFT;  return true;
            case 'H': ev.key = tui_key::HOME;  return true;
            case 'F': ev.key = tui_key::END;   return true;
            case 'P': ev.key = tui_key::F1;    return true;
            default:  ev.key = tui_key::ESC;   return true;
        }
    }
    if (seq[0] != '[' || seq.size() < 2) {
        ev.key = tui_key::ESC;
        return true;
    }

    // SGR 1006 mouse: "[<btn;col;rowM" or "[<btn;col;rowm"
    if (seq[1] == '<') {
        const char tail = seq.back();
        if (tail != 'M' && tail != 'm') {
            return false;
        }
        int btn = 0, col = 0, row = 0;
        if (std::sscanf(seq.c_str() + 2, "%d;%d;%d", &btn, &col, &row) == 3) {
            ev.key = tui_key::MOUSE;
            ev.mouse_col = col;
            ev.mouse_row = row;
            if (btn == 64) {
                ev.mouse_action = tui_mouse_action::SCROLL_UP;
            } else if (btn == 65) {
                ev.mouse_action = tui_mouse_action::SCROLL_DOWN;
            } else {
                ev.mouse_button = btn & 3;
                ev.mouse_action = (tail == 'M') ? tui_mouse_action::PRESS : tui_mouse_action::RELEASE;
            }
            return true;
        }
        return false;
    }

    // Single-letter CSI
    if (seq.size() == 2) {
        switch (seq[1]) {
            case 'A': ev.key = tui_key::UP;        return true;
            case 'B': ev.key = tui_key::DOWN;      return true;
            case 'C': ev.key = tui_key::RIGHT;     return true;
            case 'D': ev.key = tui_key::LEFT;      return true;
            case 'H': ev.key = tui_key::HOME;      return true;
            case 'F': ev.key = tui_key::END;       return true;
            case 'Z': ev.key = tui_key::SHIFT_TAB; return true;
            default: break;
        }
    }

    // Numeric CSI ending with '~' or final letter (e.g. [5~, [6~, [3~, [1;5C, [11~)
    const char last = seq.back();
    if (last == '~') {
        int code = 0;
        if (std::sscanf(seq.c_str() + 1, "%d", &code) == 1) {
            switch (code) {
                case 1:
                case 7:  ev.key = tui_key::HOME;      return true;
                case 3:  ev.key = tui_key::DEL;       return true;
                case 4:
                case 8:  ev.key = tui_key::END;       return true;
                case 5:  ev.key = tui_key::PAGE_UP;   return true;
                case 6:  ev.key = tui_key::PAGE_DOWN; return true;
                case 11: ev.key = tui_key::F1;        return true;
                default: break;
            }
        }
    } else if (last == 'A' || last == 'B' || last == 'C' || last == 'D' || last == 'H' || last == 'F') {
        switch (last) {
            case 'A': ev.key = tui_key::UP;    return true;
            case 'B': ev.key = tui_key::DOWN;  return true;
            case 'C': ev.key = tui_key::RIGHT; return true;
            case 'D': ev.key = tui_key::LEFT;  return true;
            case 'H': ev.key = tui_key::HOME;  return true;
            case 'F': ev.key = tui_key::END;   return true;
            default: break;
        }
    }

    ev.key = tui_key::ESC;
    return true;
}

// ============================================================================
// tui_screen Implementation
// ============================================================================

tui_screen::tui_screen() {
    depth_ = detect_color_depth();
    palette_ = make_palette(tui_theme_id::EMERALD);
    rebuild_legacy_style();
    resize_buffers(width_, height_);
}

tui_screen::~tui_screen() {
    leave();
}

void tui_screen::rebuild_legacy_style() {
    if (depth_ == color_depth::NONE) {
        style_ = tui_style{};
        return;
    }
    style_.reset        = "\033[0m";
    style_.bold         = "\033[1m";
    style_.dim          = "\033[2m";
    style_.accent       = "\033[1m" + ansi_fg(palette_.accent, depth_);
    style_.cyan         = ansi_fg(palette_.info, depth_);
    style_.green        = ansi_fg(palette_.ok, depth_);
    style_.yellow       = ansi_fg(palette_.warn, depth_);
    style_.red          = ansi_fg(palette_.err, depth_);
    style_.muted        = ansi_fg(palette_.fg_muted, depth_);
    style_.header_bg    = ansi_bg(palette_.bg_header, depth_) + ansi_fg(palette_.fg_primary, depth_);
    style_.select_bg    = ansi_bg(palette_.bg_select, depth_) + "\033[1m" + ansi_fg(palette_.fg_primary, depth_);
    style_.tab_active   = ansi_bg(palette_.bg_tab_active, depth_) + "\033[1m" + ansi_fg(palette_.fg_inverse, depth_);
    style_.tab_inactive = ansi_bg(palette_.bg_tab_idle, depth_) + ansi_fg(palette_.fg_secondary, depth_);
}

void tui_screen::set_theme(tui_theme_id id) {
    palette_ = make_palette(id);
    rebuild_legacy_style();
    force_full_redraw_ = true;
}

void tui_screen::cycle_theme() {
    const int next = (static_cast<int>(palette_.id) + 1) % 4;
    set_theme(static_cast<tui_theme_id>(next));
}

void tui_screen::resize_buffers(int w, int h) {
    width_ = std::max(40, w);
    height_ = std::max(14, h);
    const size_t total = static_cast<size_t>(width_) * static_cast<size_t>(height_);
    front_.assign(total, tui_cell{});
    back_.assign(total, tui_cell{});
    force_full_redraw_ = true;
}

void tui_screen::init_virtual(int w, int h, color_depth depth) {
    virtual_mode_ = true;
    active_ = true;
    depth_ = depth;
    rebuild_legacy_style();
    resize_buffers(w, h);
}

bool tui_screen::enter() {
    if (virtual_mode_) {
        active_ = true;
        return true;
    }
    if (active_) {
        return true;
    }

#if defined(_WIN32)
    HANDLE hin = GetStdHandle(STD_INPUT_HANDLE);
    HANDLE hout = GetStdHandle(STD_OUTPUT_HANDLE);
    if (hin == INVALID_HANDLE_VALUE || hout == INVALID_HANDLE_VALUE) {
        return false;
    }
    if (!GetConsoleMode(hin, &g_orig_in_mode) || !GetConsoleMode(hout, &g_orig_out_mode)) {
        return false;
    }
    g_orig_out_cp = GetConsoleOutputCP();
    g_win_console_saved = true;

    SetConsoleOutputCP(CP_UTF8);
    DWORD out_mode = g_orig_out_mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING;
    SetConsoleMode(hout, out_mode);

    DWORD in_mode = ENABLE_WINDOW_INPUT | ENABLE_MOUSE_INPUT | ENABLE_EXTENDED_FLAGS;
    SetConsoleMode(hin, in_mode);
    InterlockedExchange(&g_win_exit_signal, 0);
    SetConsoleCtrlHandler(handle_win_ctrl, TRUE);
    InterlockedExchange(&g_tui_screen_active, 1);
    if (!g_atexit_registered) {
        std::atexit(restore_terminal_atexit);
        g_atexit_registered = true;
    }
#else
    if (!isatty(STDIN_FILENO) || !isatty(STDOUT_FILENO)) {
        return false;
    }
    if (tcgetattr(STDIN_FILENO, &g_orig_termios) != 0) {
        return false;
    }
    g_termios_saved = true;

    struct termios raw = g_orig_termios;
    raw.c_iflag &= ~static_cast<tcflag_t>(IXON | ICRNL);
    raw.c_lflag &= ~static_cast<tcflag_t>(ECHO | ICANON | IEXTEN | ISIG);
    raw.c_cc[VMIN] = 0;
    raw.c_cc[VTIME] = 0;
    if (tcsetattr(STDIN_FILENO, TCSAFLUSH, &raw) != 0) {
        return false;
    }

    g_exit_signal = 0;
    struct sigaction sa{};
    sa.sa_handler = handle_sigwinch;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGWINCH, &sa, nullptr);

    struct sigaction sa_exit{};
    sa_exit.sa_handler = handle_exit_signal;
    sigemptyset(&sa_exit.sa_mask);
    sa_exit.sa_flags = 0;
    sigaction(SIGINT,  &sa_exit, &g_prev_sigint);
    sigaction(SIGTERM, &sa_exit, &g_prev_sigterm);
    sigaction(SIGHUP,  &sa_exit, &g_prev_sighup);
    g_exit_signals_installed = true;
    g_tui_screen_active = 1;
    if (!g_atexit_registered) {
        std::atexit(restore_terminal_atexit);
        g_atexit_registered = true;
    }
#endif

    active_ = true;
    refresh_size();
    std::fputs("\033[?1049h\033[?25l\033[?1000h\033[?1006h\033[2J\033[H", stdout);
    std::fflush(stdout);
    force_full_redraw_ = true;
    return true;
}

void tui_screen::leave() {
    if (virtual_mode_) {
        active_ = false;
        return;
    }
    if (!active_) {
        return;
    }
    std::fputs("\033[?1000l\033[?1006l\033[0m\033[?25h\033[?1049l", stdout);
    std::fflush(stdout);

#if defined(_WIN32)
    InterlockedExchange(&g_tui_screen_active, 0);
    SetConsoleCtrlHandler(handle_win_ctrl, FALSE);
    if (g_win_console_saved) {
        SetConsoleMode(GetStdHandle(STD_INPUT_HANDLE), g_orig_in_mode);
        SetConsoleMode(GetStdHandle(STD_OUTPUT_HANDLE), g_orig_out_mode);
        SetConsoleOutputCP(g_orig_out_cp);
    }
#else
    g_tui_screen_active = 0;
    if (g_exit_signals_installed) {
        sigaction(SIGINT,  &g_prev_sigint,  nullptr);
        sigaction(SIGTERM, &g_prev_sigterm, nullptr);
        sigaction(SIGHUP,  &g_prev_sighup,  nullptr);
        g_exit_signals_installed = false;
    }
    if (g_termios_saved) {
        tcsetattr(STDIN_FILENO, TCSAFLUSH, &g_orig_termios);
    }
#endif
    active_ = false;
}

void tui_screen::suspend() {
    leave();
}

void tui_screen::resume() {
    enter();
}

void tui_screen::refresh_size() {
    if (virtual_mode_) {
        return;
    }
    int new_w = width_;
    int new_h = height_;
#if defined(_WIN32)
    CONSOLE_SCREEN_BUFFER_INFO csbi{};
    if (GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &csbi)) {
        new_w = std::max(40, static_cast<int>(csbi.srWindow.Right - csbi.srWindow.Left + 1));
        new_h = std::max(14, static_cast<int>(csbi.srWindow.Bottom - csbi.srWindow.Top + 1));
    }
#else
    struct winsize ws{};
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0 && ws.ws_row > 0) {
        new_w = std::max(40, static_cast<int>(ws.ws_col));
        new_h = std::max(14, static_cast<int>(ws.ws_row));
    }
#endif
    if (new_w != width_ || new_h != height_) {
        resize_buffers(new_w, new_h);
    }
}

tui_event tui_screen::poll_event(int timeout_ms) {
    tui_event ev;
    if (virtual_mode_) {
        return ev;
    }

#if defined(_WIN32)
    if (const LONG sig = InterlockedExchange(&g_win_exit_signal, 0)) {
        ev.key = (sig == 2) ? tui_key::EXIT_SIGNAL : tui_key::CTRL_C;
        return ev;
    }
    HANDLE hin = GetStdHandle(STD_INPUT_HANDLE);
    if (WaitForSingleObject(hin, timeout_ms < 0 ? INFINITE : static_cast<DWORD>(timeout_ms)) != WAIT_OBJECT_0) {
        if (const LONG sig = InterlockedExchange(&g_win_exit_signal, 0)) {
            ev.key = (sig == 2) ? tui_key::EXIT_SIGNAL : tui_key::CTRL_C;
        }
        return ev;
    }
    INPUT_RECORD rec{};
    DWORD nread = 0;
    if (!ReadConsoleInputA(hin, &rec, 1, &nread) || nread == 0) {
        return ev;
    }
    if (rec.EventType == WINDOW_BUFFER_SIZE_EVENT) {
        refresh_size();
        ev.key = tui_key::RESIZE;
        return ev;
    }
    if (rec.EventType == MOUSE_EVENT) {
        const auto & me = rec.Event.MouseEvent;
        ev.mouse_col = static_cast<int>(me.dwMousePosition.X) + 1;
        ev.mouse_row = static_cast<int>(me.dwMousePosition.Y) + 1;
        if (me.dwEventFlags == MOUSE_WHEELED) {
            const SHORT delta = static_cast<SHORT>(HIWORD(me.dwButtonState));
            ev.key = tui_key::MOUSE;
            ev.mouse_action = delta > 0 ? tui_mouse_action::SCROLL_UP : tui_mouse_action::SCROLL_DOWN;
            return ev;
        }
        if (me.dwEventFlags == 0 && (me.dwButtonState & FROM_LEFT_1ST_BUTTON_PRESSED)) {
            ev.key = tui_key::MOUSE;
            ev.mouse_button = 0;
            ev.mouse_action = tui_mouse_action::PRESS;
            return ev;
        }
        return ev;
    }
    if (rec.EventType != KEY_EVENT || !rec.Event.KeyEvent.bKeyDown) {
        return ev;
    }
    const auto & ke = rec.Event.KeyEvent;
    const bool ctrl = (ke.dwControlKeyState & (LEFT_CTRL_PRESSED | RIGHT_CTRL_PRESSED)) != 0;
    const bool shift = (ke.dwControlKeyState & SHIFT_PRESSED) != 0;
    if (ctrl) {
        switch (ke.wVirtualKeyCode) {
            case 'A': ev.key = tui_key::CTRL_A; return ev;
            case 'C': ev.key = tui_key::CTRL_C; return ev;
            case 'D': ev.key = tui_key::CTRL_D; return ev;
            case 'E': ev.key = tui_key::CTRL_E; return ev;
            case 'K': ev.key = tui_key::CTRL_K; return ev;
            case 'L': ev.key = tui_key::CTRL_L; return ev;
            case 'P': ev.key = tui_key::CTRL_P; return ev;
            case 'R': ev.key = tui_key::CTRL_R; return ev;
            case 'T': ev.key = tui_key::CTRL_T; return ev;
            case 'U': ev.key = tui_key::CTRL_U; return ev;
            case 'W': ev.key = tui_key::CTRL_W; return ev;
            default: break;
        }
    }
    switch (ke.wVirtualKeyCode) {
        case VK_UP:     ev.key = tui_key::UP; return ev;
        case VK_DOWN:   ev.key = tui_key::DOWN; return ev;
        case VK_LEFT:   ev.key = tui_key::LEFT; return ev;
        case VK_RIGHT:  ev.key = tui_key::RIGHT; return ev;
        case VK_PRIOR:  ev.key = tui_key::PAGE_UP; return ev;
        case VK_NEXT:   ev.key = tui_key::PAGE_DOWN; return ev;
        case VK_HOME:   ev.key = tui_key::HOME; return ev;
        case VK_END:    ev.key = tui_key::END; return ev;
        case VK_TAB:    ev.key = shift ? tui_key::SHIFT_TAB : tui_key::TAB; return ev;
        case VK_RETURN: ev.key = tui_key::ENTER; return ev;
        case VK_ESCAPE: ev.key = tui_key::ESC; return ev;
        case VK_BACK:   ev.key = tui_key::BACKSPACE; return ev;
        case VK_DELETE: ev.key = tui_key::DEL; return ev;
        case VK_F1:     ev.key = tui_key::F1; return ev;
        default: break;
    }
    if (ke.uChar.AsciiChar >= 32 && ke.uChar.AsciiChar < 127) {
        ev.key = tui_key::CHAR;
        ev.ch = ke.uChar.AsciiChar;
        ev.utf8.assign(1, ev.ch);
    }
    return ev;
#else
    if (g_exit_signal) {
        const int sig = static_cast<int>(g_exit_signal);
        g_exit_signal = 0;
        ev.key = (sig == SIGINT) ? tui_key::CTRL_C : tui_key::EXIT_SIGNAL;
        return ev;
    }
    if (g_sigwinch_received) {
        g_sigwinch_received = 0;
        refresh_size();
        ev.key = tui_key::RESIZE;
        return ev;
    }

    unsigned char c = 0;
    if (!pending_input_.empty()) {
        c = pending_input_.front();
        pending_input_.pop_front();
    } else {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(STDIN_FILENO, &rfds);
        struct timeval tv{};
        tv.tv_sec = timeout_ms / 1000;
        tv.tv_usec = (timeout_ms % 1000) * 1000;

        const int ready = select(STDIN_FILENO + 1, &rfds, nullptr, nullptr, timeout_ms < 0 ? nullptr : &tv);
        if (g_exit_signal) {
            const int sig = static_cast<int>(g_exit_signal);
            g_exit_signal = 0;
            ev.key = (sig == SIGINT) ? tui_key::CTRL_C : tui_key::EXIT_SIGNAL;
            return ev;
        }
        if (ready <= 0) {
            if (g_sigwinch_received) {
                g_sigwinch_received = 0;
                refresh_size();
                ev.key = tui_key::RESIZE;
            }
            return ev;
        }

        const ssize_t nread = read(STDIN_FILENO, &c, 1);
        if (nread == 0) {
            ev.key = tui_key::EXIT_SIGNAL;
            return ev;
        }
        if (nread != 1) {
            return ev;
        }
    }

    switch (c) {
        case 1:  ev.key = tui_key::CTRL_A; return ev;
        case 3:  ev.key = tui_key::CTRL_C; return ev;
        case 4:  ev.key = tui_key::CTRL_D; return ev;
        case 5:  ev.key = tui_key::CTRL_E; return ev;
        case 11: ev.key = tui_key::CTRL_K; return ev;
        case 12: ev.key = tui_key::CTRL_L; return ev;
        case 16: ev.key = tui_key::CTRL_P; return ev;
        case 18: ev.key = tui_key::CTRL_R; return ev;
        case 20: ev.key = tui_key::CTRL_T; return ev;
        case 21: ev.key = tui_key::CTRL_U; return ev;
        case 23: ev.key = tui_key::CTRL_W; return ev;
        case '\r':
        case '\n': ev.key = tui_key::ENTER; return ev;
        case '\t': ev.key = tui_key::TAB; return ev;
        case 127:
        case 8:    ev.key = tui_key::BACKSPACE; return ev;
        default: break;
    }

    auto wait_byte = [](unsigned char & out_b, int us_wait) -> bool {
        fd_set efds;
        FD_ZERO(&efds);
        FD_SET(STDIN_FILENO, &efds);
        struct timeval etv{ 0, us_wait };
        if (select(STDIN_FILENO + 1, &efds, nullptr, nullptr, &etv) <= 0) {
            return false;
        }
        return read(STDIN_FILENO, &out_b, 1) == 1;
    };

    if (c == 27) {
        unsigned char b0 = 0;
        if (!wait_byte(b0, 25000)) {
            ev.key = tui_key::ESC;
            return ev;
        }

        std::string seq;
        seq.push_back(static_cast<char>(b0));

        if (b0 == 'O') {
            unsigned char b1 = 0;
            if (wait_byte(b1, 15000)) {
                seq.push_back(static_cast<char>(b1));
            }
            parse_escape_sequence(seq, ev);
            return ev;
        }

        if (b0 == '[') {
            for (int i = 0; i < 32; ++i) {
                unsigned char bi = 0;
                if (!wait_byte(bi, 15000)) {
                    break;
                }
                seq.push_back(static_cast<char>(bi));
                // Final CSI byte is in 0x40..0x7E
                if (bi >= '@' && bi <= '~') {
                    break;
                }
            }
            parse_escape_sequence(seq, ev);
            return ev;
        }

        // Not a CSI/SS3 escape sequence: preserve the byte for the next poll_event call
        pending_input_.push_back(b0);
        ev.key = tui_key::ESC;
        return ev;
    }

    if (c >= 32 && c < 127) {
        ev.key = tui_key::CHAR;
        ev.ch = static_cast<char>(c);
        ev.utf8.assign(1, ev.ch);
        return ev;
    }

    // Multi-byte UTF-8 input
    if (c >= 0xC0) {
        const size_t total_bytes = utf8_char_bytes(c);
        std::string utf(1, static_cast<char>(c));
        for (size_t i = 1; i < total_bytes; ++i) {
            unsigned char cont = 0;
            if (!pending_input_.empty()) {
                cont = pending_input_.front();
                pending_input_.pop_front();
                utf.push_back(static_cast<char>(cont));
            } else if (wait_byte(cont, 20000)) {
                utf.push_back(static_cast<char>(cont));
            } else {
                break;
            }
        }
        ev.key = tui_key::CHAR;
        ev.ch = 0;
        ev.utf8 = std::move(utf);
    }
    return ev;
#endif
}

// ============================================================================
// Cell Grid Primitives
// ============================================================================

void tui_screen::begin_frame() {
    tui_cell blank;
    blank.ch = " ";
    blank.style.fg = palette_.fg_primary;
    blank.style.bg = palette_.bg_canvas;
    blank.style.attrs = ATTR_NONE;
    blank.continuation = false;
    std::fill(back_.begin(), back_.end(), blank);
}

void tui_screen::set_cell(int row, int col, const std::string & ch, const cell_style & st, bool continuation) {
    if (row < 1 || row > height_ || col < 1 || col > width_) {
        return;
    }
    const size_t idx = static_cast<size_t>(row - 1) * static_cast<size_t>(width_) + static_cast<size_t>(col - 1);

    // If we are overwriting the trailing half of a wide char, blank its leading half.
    if (back_[idx].continuation && col > 1) {
        back_[idx - 1].ch = " ";
        back_[idx - 1].continuation = false;
    }
    // If we are overwriting the leading half of a wide char, blank its trailing half.
    if (!continuation && col < width_ && back_[idx + 1].continuation) {
        back_[idx + 1].ch = " ";
        back_[idx + 1].continuation = false;
    }

    cell_style merged = st;
    if (merged.bg.is_default) {
        merged.bg = back_[idx].style.bg;
    }
    if (merged.fg.is_default) {
        merged.fg = palette_.fg_primary;
    }
    back_[idx].ch = ch;
    back_[idx].style = merged;
    back_[idx].continuation = continuation;
}

void tui_screen::fill_rect(int row, int col, int w, int h, const cell_style & st, const std::string & glyph) {
    if (w <= 0 || h <= 0) {
        return;
    }
    const int r0 = std::max(1, row);
    const int r1 = std::min(height_, row + h - 1);
    const int c0 = std::max(1, col);
    const int c1 = std::min(width_, col + w - 1);
    for (int r = r0; r <= r1; ++r) {
        for (int c = c0; c <= c1; ++c) {
            set_cell(r, c, glyph, st, false);
        }
    }
}

void tui_screen::dim_backdrop() {
    for (auto & cell : back_) {
        cell.style.fg = dim_color(cell.style.fg);
        cell.style.bg = dim_color(cell.style.bg);
        cell.style.attrs = static_cast<uint8_t>((cell.style.attrs & ~ATTR_BOLD) | ATTR_DIM);
    }
}

int tui_screen::put_text(int row, int col, int max_w, const std::string & text, const cell_style & st) {
    if (row < 1 || row > height_ || col > width_ || max_w <= 0) {
        return 0;
    }
    int start_col = col;
    int avail = max_w;
    int left_skip = 0;
    if (start_col < 1) {
        // Clip left edge gracefully by skipping leading display columns
        left_skip = 1 - start_col;
        if (left_skip >= avail) return 0;
        avail -= left_skip;
        start_col = 1;
    }
    avail = std::min(avail, width_ - start_col + 1);
    if (avail <= 0) {
        return 0;
    }

    std::string visible_text;
    if (left_skip > 0) {
        int skipped = 0;
        size_t pos = 0;
        while (pos < text.size() && skipped < left_skip) {
            if (text[pos] == '\033' && pos + 1 < text.size() && text[pos + 1] == '[') {
                pos += 2;
                while (pos < text.size() && !(text[pos] >= '@' && text[pos] <= '~')) {
                    ++pos;
                }
                if (pos < text.size()) ++pos;
                continue;
            }
            size_t consumed = 0;
            const uint32_t cp = utf8_decode_one(text, pos, consumed);
            const size_t step = std::max<size_t>(1, consumed);
            const int cw = codepoint_display_width(cp);
            pos += step;
            skipped += cw;
        }
        if (skipped > left_skip) {
            // A double-width glyph straddled the left clip boundary; pad its visible trailing cell.
            visible_text.push_back(' ');
        }
        if (pos < text.size()) {
            visible_text.append(text, pos, std::string::npos);
        }
    }

    const std::string & src_text = left_skip > 0 ? visible_text : text;
    const std::string clipped = utf8_truncate(src_text, static_cast<size_t>(avail));
    int cur_c = start_col;
    int written = 0;

    for (size_t i = 0; i < clipped.size() && written < avail;) {
        // Skip any accidental ANSI sequences in text cleanly
        if (clipped[i] == '\033' && i + 1 < clipped.size() && clipped[i + 1] == '[') {
            i += 2;
            while (i < clipped.size() && !(clipped[i] >= '@' && clipped[i] <= '~')) {
                ++i;
            }
            if (i < clipped.size()) ++i;
            continue;
        }
        size_t consumed = 0;
        const uint32_t cp = utf8_decode_one(clipped, i, consumed);
        const size_t step = std::max<size_t>(1, consumed);
        const int cw = codepoint_display_width(cp);
        if (cw == 0) {
            // Attach zero-width mark to previous cell if possible
            if (cur_c > start_col && cur_c - 1 <= width_) {
                const size_t prev_idx = static_cast<size_t>(row - 1) * static_cast<size_t>(width_) + static_cast<size_t>(cur_c - 2);
                if (!back_[prev_idx].continuation) {
                    back_[prev_idx].ch.append(clipped, i, step);
                }
            }
            i += step;
            continue;
        }
        if (written + cw > avail) {
            break;
        }
        const std::string glyph = clipped.substr(i, step);
        set_cell(row, cur_c, glyph, st, false);
        if (cw == 2 && cur_c + 1 <= width_) {
            set_cell(row, cur_c + 1, "", st, true);
        }
        cur_c += cw;
        written += cw;
        i += step;
    }
    return written;
}

int tui_screen::put_text_right(int row, int col, int max_w, const std::string & text, const cell_style & st) {
    if (max_w <= 0) return 0;
    const std::string clipped = utf8_truncate(text, static_cast<size_t>(max_w));
    const int w = static_cast<int>(utf8_display_width(clipped));
    const int x = col + std::max(0, max_w - w);
    return put_text(row, x, max_w, clipped, st);
}

int tui_screen::put_badge(int row, int col, int max_w, const std::string & text, const tui_color & fg, const tui_color & bg, bool bold) {
    if (max_w < 2) {
        return 0;
    }
    const std::string padded = " " + utf8_truncate(text, static_cast<size_t>(max_w - 2)) + " ";
    cell_style st;
    st.fg = fg;
    st.bg = bg;
    st.attrs = bold ? ATTR_BOLD : ATTR_NONE;
    return put_text(row, col, max_w, padded, st);
}

int tui_screen::put_key_hint(int row, int col, int max_w, const std::string & key, const std::string & label) {
    if (max_w <= 0) return 0;
    int used = 0;
    cell_style kst;
    kst.fg = palette_.accent_hi;
    kst.bg = palette_.bg_tab_idle;
    kst.attrs = ATTR_BOLD;
    used += put_text(row, col, max_w, " " + key + " ", kst);
    if (used < max_w && !label.empty()) {
        cell_style lst;
        lst.fg = palette_.fg_muted;
        lst.bg = tui_color::none();
        used += put_text(row, col + used, max_w - used, " " + label + "  ", lst);
    }
    return used;
}

void tui_screen::draw_panel(
    int row, int col, int w, int h,
    const std::string & title,
    const std::string & right_title,
    bool focused,
    bool elevated) {

    if (w < 4 || h < 3) {
        return;
    }

    const tui_color surface = elevated ? palette_.bg_elevated : palette_.bg_panel;
    const tui_color border  = focused ? palette_.border_focus : palette_.border_muted;

    cell_style bg_st;
    bg_st.fg = palette_.fg_primary;
    bg_st.bg = surface;
    fill_rect(row, col, w, h, bg_st);

    cell_style b_st;
    b_st.fg = border;
    b_st.bg = surface;

    // Corners
    set_cell(row,         col,         "╭", b_st);
    set_cell(row,         col + w - 1, "╮", b_st);
    set_cell(row + h - 1, col,         "╰", b_st);
    set_cell(row + h - 1, col + w - 1, "╯", b_st);

    // Top & bottom borders
    for (int c = col + 1; c < col + w - 1; ++c) {
        set_cell(row,         c, "─", b_st);
        set_cell(row + h - 1, c, "─", b_st);
    }
    // Left & right borders
    for (int r = row + 1; r < row + h - 1; ++r) {
        set_cell(r, col,         "│", b_st);
        set_cell(r, col + w - 1, "│", b_st);
    }

    // Optional top-right title/counter
    int right_reserved = 0;
    if (!right_title.empty() && w > 12) {
        const std::string rt = " " + utf8_truncate(right_title, static_cast<size_t>(std::max(4, w / 2 - 3))) + " ";
        const int rtw = static_cast<int>(utf8_display_width(rt));
        cell_style rt_st;
        rt_st.fg = palette_.fg_muted;
        rt_st.bg = surface;
        put_text(row, col + w - 2 - rtw, rtw, rt, rt_st);
        right_reserved = rtw + 2;
    }

    // Optional top-left title
    if (!title.empty() && w - right_reserved > 6) {
        const int max_t = w - right_reserved - 6;
        const std::string t = " " + utf8_truncate(title, static_cast<size_t>(max_t)) + " ";
        cell_style t_st;
        t_st.fg = focused ? palette_.accent_hi : palette_.fg_primary;
        t_st.bg = surface;
        t_st.attrs = ATTR_BOLD;
        put_text(row, col + 2, max_t + 2, t, t_st);
    }
}

void tui_screen::draw_hline(int row, int col, int len, const tui_color & fg) {
    if (row < 1 || row > height_ || len <= 0) {
        return;
    }
    cell_style st;
    st.fg = fg.is_default ? palette_.border_muted : fg;
    st.bg = tui_color::none();
    for (int i = 0; i < len && col + i <= width_; ++i) {
        if (col + i >= 1) {
            set_cell(row, col + i, "─", st);
        }
    }
}

void tui_screen::draw_vline(int row, int col, int len, const tui_color & fg) {
    if (col < 1 || col > width_ || len <= 0) {
        return;
    }
    cell_style st;
    st.fg = fg.is_default ? palette_.border_muted : fg;
    st.bg = tui_color::none();
    for (int i = 0; i < len && row + i <= height_; ++i) {
        if (row + i >= 1) {
            set_cell(row + i, col, "│", st);
        }
    }
}

void tui_screen::draw_scrollbar(int row, int col, int h, int offset, int visible, int total) {
    if (h <= 0 || total <= visible || col < 1 || col > width_) {
        return;
    }
    const int thumb_h = std::max(1, (h * visible) / std::max(1, total));
    const int max_off = std::max(1, total - visible);
    const int thumb_pos = ((h - thumb_h) * std::min(offset, max_off)) / max_off;

    cell_style track_st{ palette_.fg_dim, tui_color::none(), ATTR_NONE };
    cell_style thumb_st{ palette_.accent, tui_color::none(), ATTR_NONE };

    for (int i = 0; i < h; ++i) {
        const bool in_thumb = (i >= thumb_pos && i < thumb_pos + thumb_h);
        set_cell(row + i, col, in_thumb ? "┃" : "│", in_thumb ? thumb_st : track_st);
    }
}

void tui_screen::draw_meter(int row, int col, int w, double ratio_0_to_1, const tui_color & fill_fg, const tui_color & track_fg) {
    if (w <= 0 || row < 1 || row > height_) {
        return;
    }
    static const char * kBlocks[9] = { "░", "▏", "▎", "▍", "▌", "▋", "▊", "▉", "█" };
    const double clamped = std::max(0.0, std::min(1.0, ratio_0_to_1));
    const double total_eighths = clamped * static_cast<double>(w) * 8.0;
    const int full = static_cast<int>(total_eighths / 8.0);
    const int rem  = static_cast<int>(std::round(total_eighths - static_cast<double>(full) * 8.0));

    cell_style fst{ fill_fg.is_default ? palette_.accent : fill_fg, tui_color::none(), ATTR_NONE };
    cell_style tst{ track_fg.is_default ? palette_.fg_dim : track_fg, tui_color::none(), ATTR_NONE };

    for (int i = 0; i < w && col + i <= width_; ++i) {
        if (i < full) {
            set_cell(row, col + i, kBlocks[8], fst);
        } else if (i == full && rem > 0) {
            set_cell(row, col + i, kBlocks[std::min(8, rem)], fst);
        } else {
            set_cell(row, col + i, kBlocks[0], tst);
        }
    }
}

void tui_screen::draw_sparkline(
    int row, int col, int w,
    const std::vector<double> & values,
    const tui_color & fg,
    double min_val,
    double max_val) {

    if (w <= 0 || row < 1 || row > height_) {
        return;
    }
    const std::string spark = make_sparkline(values, w, min_val, max_val);
    cell_style st{ fg.is_default ? palette_.accent : fg, tui_color::none(), ATTR_NONE };
    put_text(row, col, w, spark, st);
}

void tui_screen::draw_text_input(
    int row, int col, int w,
    const std::string & value,
    size_t cursor_byte_pos,
    const std::string & placeholder,
    bool focused) {

    if (w < 3 || row < 1 || row > height_) {
        return;
    }
    cell_style bg_st{ palette_.fg_primary, palette_.bg_input, ATTR_NONE };
    fill_rect(row, col, w, 1, bg_st);

    const int inner_w = w - 2;
    if (value.empty() && !focused) {
        cell_style ph_st{ palette_.fg_dim, palette_.bg_input, ATTR_ITALIC };
        put_text(row, col + 1, inner_w, placeholder, ph_st);
        return;
    }
    if (value.empty() && focused) {
        cell_style cur_st{ palette_.fg_inverse, palette_.accent, ATTR_BOLD };
        set_cell(row, col + 1, " ", cur_st);
        if (inner_w > 2 && !placeholder.empty()) {
            cell_style ph_st{ palette_.fg_dim, palette_.bg_input, ATTR_ITALIC };
            put_text(row, col + 2, inner_w - 1, placeholder, ph_st);
        }
        return;
    }

    const size_t clamped_cur = std::min(cursor_byte_pos, value.size());
    const int cur_col_in_str = static_cast<int>(utf8_display_width(value.substr(0, clamped_cur)));
    int scroll_cols = 0;
    if (focused) {
        if (inner_w == 1) {
            scroll_cols = cur_col_in_str;
        } else if (cur_col_in_str >= inner_w - 1) {
            scroll_cols = cur_col_in_str - (inner_w - 2);
        }
    }

    // Walk UTF-8 codepoints and draw visible slice
    int str_col = 0;
    int screen_x = col + 1;
    bool cursor_drawn = false;

    for (size_t i = 0; i < value.size();) {
        size_t consumed = 0;
        const uint32_t cp = utf8_decode_one(value, i, consumed);
        const size_t step = std::max<size_t>(1, consumed);
        const int cw = std::max(1, codepoint_display_width(cp));
        const bool is_cur = focused && (i == clamped_cur);

        if (str_col + cw > scroll_cols && screen_x < col + 1 + inner_w) {
            cell_style cst = is_cur
                ? cell_style{ palette_.fg_inverse, palette_.accent, ATTR_BOLD }
                : cell_style{ palette_.fg_primary, palette_.bg_input, ATTR_NONE };
            set_cell(row, screen_x, value.substr(i, step), cst, false);
            if (cw == 2 && screen_x + 1 < col + 1 + inner_w) {
                set_cell(row, screen_x + 1, "", cst, true);
            }
            if (is_cur) cursor_drawn = true;
            screen_x += cw;
        }
        str_col += cw;
        i += step;
    }

    if (focused && !cursor_drawn && screen_x < col + 1 + inner_w) {
        cell_style cur_st{ palette_.fg_inverse, palette_.accent, ATTR_BOLD };
        set_cell(row, screen_x, " ", cur_st);
    }
}

// ============================================================================
// Diffed Flush with DEC Synchronized Output
// ============================================================================

void tui_screen::emit_sgr_transition(const cell_style & target, cell_style & current, bool & has_current) {
    if (depth_ == color_depth::NONE) {
        if (!has_current || target.attrs != current.attrs) {
            frame_ += "\033[0m";
            if (target.attrs & ATTR_BOLD)      frame_ += "\033[1m";
            if (target.attrs & ATTR_DIM)       frame_ += "\033[2m";
            if (target.attrs & ATTR_UNDERLINE) frame_ += "\033[4m";
            if (target.attrs & ATTR_REVERSE)   frame_ += "\033[7m";
            current = target;
            has_current = true;
        }
        return;
    }
    if (has_current && target == current) {
        return;
    }

    const bool need_reset = !has_current || ((current.attrs & ~target.attrs) != 0);
    if (need_reset) {
        frame_ += "\033[0m";
        if (target.attrs & ATTR_BOLD)      frame_ += "\033[1m";
        if (target.attrs & ATTR_DIM)       frame_ += "\033[2m";
        if (target.attrs & ATTR_ITALIC)    frame_ += "\033[3m";
        if (target.attrs & ATTR_UNDERLINE) frame_ += "\033[4m";
        if (target.attrs & ATTR_REVERSE)   frame_ += "\033[7m";
        frame_ += ansi_fg(target.fg, depth_);
        frame_ += ansi_bg(target.bg, depth_);
    } else {
        const uint8_t added = static_cast<uint8_t>(target.attrs & ~current.attrs);
        if (added & ATTR_BOLD)      frame_ += "\033[1m";
        if (added & ATTR_DIM)       frame_ += "\033[2m";
        if (added & ATTR_ITALIC)    frame_ += "\033[3m";
        if (added & ATTR_UNDERLINE) frame_ += "\033[4m";
        if (added & ATTR_REVERSE)   frame_ += "\033[7m";
        if (target.fg != current.fg) {
            frame_ += target.fg.is_default ? "\033[39m" : ansi_fg(target.fg, depth_);
        }
        if (target.bg != current.bg) {
            frame_ += target.bg.is_default ? "\033[49m" : ansi_bg(target.bg, depth_);
        }
    }
    current = target;
    has_current = true;
}

void tui_screen::flush() {
    frame_.clear();
    frame_.reserve(static_cast<size_t>(width_) * static_cast<size_t>(height_) * 2);

    // DEC Synchronized Output begin (eliminates tearing/flicker on modern terminals)
    frame_ += "\033[?2026h";

    int cur_r = -1;
    int cur_c = -1;
    cell_style cur_style{};
    bool has_style = false;

    for (int r = 0; r < height_; ++r) {
        for (int c = 0; c < width_; ++c) {
            const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(width_) + static_cast<size_t>(c);
            const tui_cell & cell = back_[idx];
            if (!force_full_redraw_ && cell == front_[idx]) {
                continue;
            }
            if (cell.continuation) {
                continue;
            }
            if (cur_r != r || cur_c != c) {
                frame_ += "\033[" + std::to_string(r + 1) + ";" + std::to_string(c + 1) + "H";
                cur_r = r;
                cur_c = c;
            }
            emit_sgr_transition(cell.style, cur_style, has_style);
            frame_ += cell.ch;

            // Advance cursor tracking by display width of written glyph
            const int adv = (c + 1 < width_ && back_[idx + 1].continuation) ? 2 : 1;
            cur_c += adv;
        }
    }

    frame_ += "\033[0m\033[?2026l";

    front_ = back_;
    force_full_redraw_ = false;

    if (!virtual_mode_) {
        std::fwrite(frame_.data(), 1, frame_.size(), stdout);
        std::fflush(stdout);
    }
}

std::string tui_screen::row_text(int row) const {
    if (row < 1 || row > height_) {
        return "";
    }
    std::string out;
    out.reserve(static_cast<size_t>(width_));
    const size_t base = static_cast<size_t>(row - 1) * static_cast<size_t>(width_);
    for (int c = 0; c < width_; ++c) {
        const auto & cell = back_[base + static_cast<size_t>(c)];
        if (!cell.continuation) {
            out += cell.ch;
        }
    }
    return out;
}

const tui_cell & tui_screen::cell_at(int row, int col) const {
    static const tui_cell kEmpty{};
    if (row < 1 || row > height_ || col < 1 || col > width_) {
        return kEmpty;
    }
    return back_[static_cast<size_t>(row - 1) * static_cast<size_t>(width_) + static_cast<size_t>(col - 1)];
}

} // namespace newt
