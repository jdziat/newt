#include "tui-screen.h"

#include <algorithm>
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
    const char seq[] = "\033[0m\033[?25h\033[?1049l";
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
    if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT || ctrl_type == CTRL_CLOSE_EVENT) {
        InterlockedExchange(&g_win_exit_signal, 1);
        return TRUE;
    }
    return FALSE;
}

void restore_terminal_atexit() {
    if (!InterlockedCompareExchange(&g_tui_screen_active, 0, 1)) {
        return;
    }
    std::fputs("\033[0m\033[?25h\033[?1049l", stdout);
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

} // namespace

size_t utf8_display_width(const std::string & s) {
    size_t cols = 0;
    for (size_t i = 0; i < s.size();) {
        if (s[i] == '\033' && i + 1 < s.size() && s[i + 1] == '[') {
            i += 2;
            while (i < s.size() && !((s[i] >= '@' && s[i] <= '~'))) {
                ++i;
            }
            if (i < s.size()) {
                ++i;
            }
            continue;
        }
        const size_t n = utf8_char_bytes(static_cast<unsigned char>(s[i]));
        i += std::min(n, s.size() - i);
        ++cols;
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
    for (size_t i = 0; i < s.size() && cols < limit;) {
        const size_t n = std::min(utf8_char_bytes(static_cast<unsigned char>(s[i])), s.size() - i);
        out.append(s, i, n);
        i += n;
        ++cols;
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

tui_screen::tui_screen() {
    const char * no_color = std::getenv("NO_COLOR");
    use_color_ = (no_color == nullptr || no_color[0] == '\0');

    if (use_color_) {
        style_.reset        = "\033[0m";
        style_.bold         = "\033[1m";
        style_.dim          = "\033[2m";
        style_.accent       = "\033[1;38;5;42m";  // Newt emerald
        style_.cyan         = "\033[38;5;44m";
        style_.green        = "\033[38;5;78m";
        style_.yellow       = "\033[38;5;214m";
        style_.red          = "\033[38;5;203m";
        style_.muted        = "\033[38;5;245m";
        style_.header_bg    = "\033[48;5;235m\033[38;5;255m";
        style_.select_bg    = "\033[48;5;237m\033[1;38;5;255m";
        style_.tab_active   = "\033[48;5;29m\033[1;38;5;255m";
        style_.tab_inactive = "\033[48;5;236m\033[38;5;250m";
    }
}

tui_screen::~tui_screen() {
    leave();
}

bool tui_screen::enter() {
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

    DWORD in_mode = ENABLE_WINDOW_INPUT | ENABLE_EXTENDED_FLAGS;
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
    std::fputs("\033[?1049h\033[?25l\033[2J\033[H", stdout);
    std::fflush(stdout);
    return true;
}

void tui_screen::leave() {
    if (!active_) {
        return;
    }
    std::fputs("\033[0m\033[?25h\033[?1049l", stdout);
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
#if defined(_WIN32)
    CONSOLE_SCREEN_BUFFER_INFO csbi{};
    if (GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &csbi)) {
        width_  = std::max(40, static_cast<int>(csbi.srWindow.Right - csbi.srWindow.Left + 1));
        height_ = std::max(14, static_cast<int>(csbi.srWindow.Bottom - csbi.srWindow.Top + 1));
    }
#else
    struct winsize ws{};
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0 && ws.ws_row > 0) {
        width_  = std::max(40, static_cast<int>(ws.ws_col));
        height_ = std::max(14, static_cast<int>(ws.ws_row));
    }
#endif
}

tui_event tui_screen::poll_event(int timeout_ms) {
    tui_event ev;

#if defined(_WIN32)
    if (InterlockedCompareExchange(&g_win_exit_signal, 0, 1)) {
        ev.key = tui_key::CTRL_C;
        return ev;
    }
    HANDLE hin = GetStdHandle(STD_INPUT_HANDLE);
    if (WaitForSingleObject(hin, timeout_ms < 0 ? INFINITE : static_cast<DWORD>(timeout_ms)) != WAIT_OBJECT_0) {
        if (InterlockedCompareExchange(&g_win_exit_signal, 0, 1)) {
            ev.key = tui_key::CTRL_C;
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
    if (rec.EventType != KEY_EVENT || !rec.Event.KeyEvent.bKeyDown) {
        return ev;
    }
    const auto & ke = rec.Event.KeyEvent;
    const bool ctrl = (ke.dwControlKeyState & (LEFT_CTRL_PRESSED | RIGHT_CTRL_PRESSED)) != 0;
    const bool shift = (ke.dwControlKeyState & SHIFT_PRESSED) != 0;
    if (ctrl && (ke.wVirtualKeyCode == 'C' || ke.uChar.AsciiChar == 3)) {
        ev.key = tui_key::CTRL_C;
        return ev;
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
        default: break;
    }
    if (ke.uChar.AsciiChar >= 32 && ke.uChar.AsciiChar < 127) {
        ev.key = tui_key::CHAR;
        ev.ch = ke.uChar.AsciiChar;
    }
    return ev;
#else
    if (g_exit_signal) {
        g_exit_signal = 0;
        ev.key = tui_key::CTRL_C;
        return ev;
    }
    if (g_sigwinch_received) {
        g_sigwinch_received = 0;
        refresh_size();
        ev.key = tui_key::RESIZE;
        return ev;
    }

    fd_set rfds;
    FD_ZERO(&rfds);
    FD_SET(STDIN_FILENO, &rfds);
    struct timeval tv{};
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;

    const int ready = select(STDIN_FILENO + 1, &rfds, nullptr, nullptr, timeout_ms < 0 ? nullptr : &tv);
    if (g_exit_signal) {
        g_exit_signal = 0;
        ev.key = tui_key::CTRL_C;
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

    unsigned char c = 0;
    const ssize_t nread = read(STDIN_FILENO, &c, 1);
    if (nread == 0) {
        // Stdin closed (EOF / detached terminal): exit TUI cleanly.
        ev.key = tui_key::CTRL_C;
        return ev;
    }
    if (nread != 1) {
        return ev;
    }

    if (c == 3) {
        ev.key = tui_key::CTRL_C;
        return ev;
    }
    if (c == '\r' || c == '\n') {
        ev.key = tui_key::ENTER;
        return ev;
    }
    if (c == '\t') {
        ev.key = tui_key::TAB;
        return ev;
    }
    if (c == 127 || c == 8) {
        ev.key = tui_key::BACKSPACE;
        return ev;
    }
    if (c == 27) {
        // Check if an escape sequence follows immediately (25ms window).
        fd_set efds;
        FD_ZERO(&efds);
        FD_SET(STDIN_FILENO, &efds);
        struct timeval etv{ 0, 25000 };
        if (select(STDIN_FILENO + 1, &efds, nullptr, nullptr, &etv) <= 0) {
            ev.key = tui_key::ESC;
            return ev;
        }
        unsigned char seq[4]{};
        if (read(STDIN_FILENO, &seq[0], 1) != 1) {
            ev.key = tui_key::ESC;
            return ev;
        }
        if (seq[0] == '[' || seq[0] == 'O') {
            if (read(STDIN_FILENO, &seq[1], 1) != 1) {
                ev.key = tui_key::ESC;
                return ev;
            }
            if (seq[0] == '[') {
                switch (seq[1]) {
                    case 'A': ev.key = tui_key::UP; return ev;
                    case 'B': ev.key = tui_key::DOWN; return ev;
                    case 'C': ev.key = tui_key::RIGHT; return ev;
                    case 'D': ev.key = tui_key::LEFT; return ev;
                    case 'H': ev.key = tui_key::HOME; return ev;
                    case 'F': ev.key = tui_key::END; return ev;
                    case 'Z': ev.key = tui_key::SHIFT_TAB; return ev;
                    case '5':
                        if (read(STDIN_FILENO, &seq[2], 1) == 1) { /* trailing '~' */ }
                        ev.key = tui_key::PAGE_UP;
                        return ev;
                    case '6':
                        if (read(STDIN_FILENO, &seq[2], 1) == 1) { /* trailing '~' */ }
                        ev.key = tui_key::PAGE_DOWN;
                        return ev;
                    case '1':
                    case '7':
                        if (read(STDIN_FILENO, &seq[2], 1) == 1) { /* trailing '~' */ }
                        ev.key = tui_key::HOME;
                        return ev;
                    case '4':
                    case '8':
                        if (read(STDIN_FILENO, &seq[2], 1) == 1) { /* trailing '~' */ }
                        ev.key = tui_key::END;
                        return ev;
                    default:
                        break;
                }
            } else if (seq[0] == 'O') {
                switch (seq[1]) {
                    case 'A': ev.key = tui_key::UP; return ev;
                    case 'B': ev.key = tui_key::DOWN; return ev;
                    case 'C': ev.key = tui_key::RIGHT; return ev;
                    case 'D': ev.key = tui_key::LEFT; return ev;
                    case 'H': ev.key = tui_key::HOME; return ev;
                    case 'F': ev.key = tui_key::END; return ev;
                    default: break;
                }
            }
        }
        ev.key = tui_key::ESC;
        return ev;
    }

    if (c >= 32 && c < 127) {
        ev.key = tui_key::CHAR;
        ev.ch = static_cast<char>(c);
    }
    return ev;
#endif
}

void tui_screen::begin_frame() {
    frame_.clear();
    frame_.reserve(static_cast<size_t>(width_) * static_cast<size_t>(height_) * 2);
    frame_ += "\033[H\033[0m";
}

void tui_screen::move_to(int row, int col) {
    if (row < 1) row = 1;
    if (col < 1) col = 1;
    frame_ += "\033[" + std::to_string(row) + ";" + std::to_string(col) + "H";
}

void tui_screen::put(const std::string & text) {
    frame_ += text;
}

void tui_screen::put_at(int row, int col, const std::string & text) {
    if (row < 1 || row > height_ || col < 1 || col > width_) {
        return;
    }
    move_to(row, col);
    frame_ += text;
}

void tui_screen::put_clipped(int row, int col, int max_w, const std::string & text, const std::string & pre, const std::string & post) {
    if (row < 1 || row > height_ || col < 1 || col > width_ || max_w <= 0) {
        return;
    }
    const int avail = std::min(max_w, width_ - col + 1);
    if (avail <= 0) {
        return;
    }
    move_to(row, col);
    if (!pre.empty()) {
        frame_ += pre;
    }
    frame_ += utf8_truncate(text, static_cast<size_t>(avail));
    if (!post.empty()) {
        frame_ += post;
    }
}

void tui_screen::fill_row(int row, const std::string & bg_style) {
    if (row < 1 || row > height_) {
        return;
    }
    move_to(row, 1);
    frame_ += bg_style;
    frame_.append(static_cast<size_t>(width_), ' ');
    frame_ += style_.reset;
}

void tui_screen::draw_hline(int row, int col, int len, const std::string & color) {
    if (row < 1 || row > height_ || col < 1 || len <= 0) {
        return;
    }
    const int clamped = std::min(len, width_ - col + 1);
    if (clamped <= 0) {
        return;
    }
    move_to(row, col);
    frame_ += color;
    for (int i = 0; i < clamped; ++i) {
        frame_ += "─";
    }
    frame_ += style_.reset;
}

void tui_screen::draw_box(int row, int col, int w, int h, const std::string & title, const std::string & border_color) {
    if (w < 4 || h < 3) {
        return;
    }
    const std::string & bc = border_color.empty() ? style_.muted : border_color;

    // Top border with optional title
    move_to(row, col);
    frame_ += bc + "╭";
    int inner = w - 2;
    if (!title.empty() && inner > 4) {
        const std::string t = " " + utf8_truncate(title, static_cast<size_t>(inner - 4)) + " ";
        const int tw = static_cast<int>(utf8_display_width(t));
        frame_ += "─" + style_.reset + style_.bold + t + style_.reset + bc;
        for (int i = 0; i < inner - tw - 1; ++i) {
            frame_ += "─";
        }
    } else {
        for (int i = 0; i < inner; ++i) {
            frame_ += "─";
        }
    }
    frame_ += "╮" + style_.reset;

    // Sides
    for (int r = row + 1; r < row + h - 1; ++r) {
        move_to(r, col);
        frame_ += bc + "│" + style_.reset;
        move_to(r, col + w - 1);
        frame_ += bc + "│" + style_.reset;
    }

    // Bottom border
    move_to(row + h - 1, col);
    frame_ += bc + "╰";
    for (int i = 0; i < inner; ++i) {
        frame_ += "─";
    }
    frame_ += "╯" + style_.reset;
}

void tui_screen::flush() {
    frame_ += "\033[0m";
    std::fwrite(frame_.data(), 1, frame_.size(), stdout);
    std::fflush(stdout);
}

} // namespace newt
