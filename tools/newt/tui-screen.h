#pragma once

#include <cstdint>
#include <deque>
#include <string>
#include <vector>

namespace newt {

enum class tui_key {
    NONE,
    UP,
    DOWN,
    LEFT,
    RIGHT,
    PAGE_UP,
    PAGE_DOWN,
    HOME,
    END,
    TAB,
    SHIFT_TAB,
    ENTER,
    ESC,
    BACKSPACE,
    DEL,
    F1,
    CHAR,
    CTRL_A,
    CTRL_C,
    CTRL_D,
    CTRL_E,
    CTRL_K,
    CTRL_L,
    CTRL_P,
    CTRL_R,
    CTRL_T,
    CTRL_U,
    CTRL_W,
    MOUSE,
    RESIZE,
    EXIT_SIGNAL,
};

enum class tui_mouse_action {
    NONE,
    PRESS,
    RELEASE,
    SCROLL_UP,
    SCROLL_DOWN,
};

struct tui_event {
    tui_key key = tui_key::NONE;
    char ch = 0;
    std::string utf8;
    tui_mouse_action mouse_action = tui_mouse_action::NONE;
    int mouse_button = 0; // 0 = left, 1 = middle, 2 = right
    int mouse_row = 0;    // 1-based terminal row
    int mouse_col = 0;    // 1-based terminal col
};

enum class color_depth {
    NONE,
    ANSI256,
    TRUECOLOR,
};

enum class tui_theme_id {
    EMERALD = 0,
    MIDNIGHT = 1,
    AMBER = 2,
    MONO = 3,
};

struct tui_color {
    uint8_t r = 0;
    uint8_t g = 0;
    uint8_t b = 0;
    uint8_t idx256 = 0;
    bool is_default = true;

    static constexpr tui_color none() { return tui_color{}; }
    static constexpr tui_color rgb(uint8_t rr, uint8_t gg, uint8_t bb, uint8_t c256) {
        return tui_color{ rr, gg, bb, c256, false };
    }

    bool operator==(const tui_color & o) const {
        if (is_default && o.is_default) return true;
        return is_default == o.is_default && r == o.r && g == o.g && b == o.b && idx256 == o.idx256;
    }
    bool operator!=(const tui_color & o) const { return !(*this == o); }
};

enum tui_attr : uint8_t {
    ATTR_NONE      = 0,
    ATTR_BOLD      = 1 << 0,
    ATTR_DIM       = 1 << 1,
    ATTR_ITALIC    = 1 << 2,
    ATTR_UNDERLINE = 1 << 3,
    ATTR_REVERSE   = 1 << 4,
};

struct cell_style {
    tui_color fg = tui_color::none();
    tui_color bg = tui_color::none();
    uint8_t attrs = ATTR_NONE;

    bool operator==(const cell_style & o) const {
        return fg == o.fg && bg == o.bg && attrs == o.attrs;
    }
    bool operator!=(const cell_style & o) const { return !(*this == o); }
};

struct tui_palette {
    tui_theme_id id = tui_theme_id::EMERALD;
    std::string name;

    // Surfaces
    tui_color bg_canvas;
    tui_color bg_panel;
    tui_color bg_elevated;
    tui_color bg_header;
    tui_color bg_select;
    tui_color bg_input;
    tui_color bg_code;
    tui_color bg_tab_active;
    tui_color bg_tab_idle;

    // Semantic pill backgrounds
    tui_color bg_ok;
    tui_color bg_warn;
    tui_color bg_err;
    tui_color bg_info;
    tui_color bg_accent_soft;

    // Ink hierarchy
    tui_color fg_primary;
    tui_color fg_secondary;
    tui_color fg_muted;
    tui_color fg_dim;
    tui_color fg_inverse;

    // Brand & semantic foregrounds
    tui_color accent;
    tui_color accent_hi;
    tui_color border_focus;
    tui_color border_muted;
    tui_color ok;
    tui_color warn;
    tui_color err;
    tui_color info;
    tui_color purple;
};

// ANSI styling tokens (used by non-TUI CLI commands and legacy helpers; suppressed when NO_COLOR is set).
struct tui_style {
    std::string reset;
    std::string bold;
    std::string dim;
    std::string accent;      // Brand accent
    std::string cyan;
    std::string green;
    std::string yellow;
    std::string red;
    std::string muted;
    std::string header_bg;
    std::string select_bg;
    std::string tab_active;
    std::string tab_inactive;
};

struct tui_cell {
    std::string ch = " ";
    cell_style style;
    bool continuation = false;

    bool operator==(const tui_cell & o) const {
        return ch == o.ch && style == o.style && continuation == o.continuation;
    }
    bool operator!=(const tui_cell & o) const { return !(*this == o); }
};

// Theme lookup helpers
tui_palette make_palette(tui_theme_id id);
tui_theme_id parse_theme_id(const std::string & name);
std::string theme_id_name(tui_theme_id id);
color_depth detect_color_depth();
std::string ansi_fg(const tui_color & c, color_depth depth);
std::string ansi_bg(const tui_color & c, color_depth depth);

// UTF-8 safe display column length, truncation, padding, bars, and sparklines.
int codepoint_display_width(uint32_t cp);
size_t utf8_display_width(const std::string & s);
std::string utf8_truncate(const std::string & s, size_t max_cols);
std::string utf8_pad(const std::string & s, size_t cols, bool right_align = false);
std::string make_progress_bar(double ratio_0_to_1, int width);
std::string make_subcell_bar(double ratio_0_to_1, int width);
std::string make_sparkline(const std::vector<double> & values, int width, double min_val = 0.0, double max_val = 100.0);
std::vector<std::string> wrap_text_lines(const std::string & text, size_t max_cols);

// Parse a raw escape/CSI/SGR-mouse sequence into a tui_event (exposed for unit tests).
bool parse_escape_sequence(const std::string & seq, tui_event & ev);

class tui_screen {
public:
    tui_screen();
    ~tui_screen();

    tui_screen(const tui_screen &) = delete;
    tui_screen & operator=(const tui_screen &) = delete;

    // Interactive terminal lifecycle
    bool enter();
    void leave();
    void suspend();
    void resume();

    // Headless virtual mode (for unit tests and layout audits without touching stdout/termios)
    void init_virtual(int w, int h, color_depth depth = color_depth::TRUECOLOR);
    bool is_virtual() const { return virtual_mode_; }

    bool active() const { return active_; }
    int width() const { return width_; }
    int height() const { return height_; }
    color_depth depth() const { return depth_; }
    const tui_palette & palette() const { return palette_; }
    const tui_style & style() const { return style_; }

    void set_theme(tui_theme_id id);
    tui_theme_id theme() const { return palette_.id; }
    void cycle_theme();
    void force_full_redraw() { force_full_redraw_ = true; }

    void refresh_size();
    tui_event poll_event(int timeout_ms);

    // Double-buffered cell-grid drawing API (all coordinates 1-based; safely clipped).
    void begin_frame();
    void fill_rect(int row, int col, int w, int h, const cell_style & st, const std::string & glyph = " ");
    void dim_backdrop();

    // Writes plain UTF-8 text; if st.bg.is_default, preserves each cell's existing background.
    int put_text(int row, int col, int max_w, const std::string & text, const cell_style & st);
    int put_text_right(int row, int col, int max_w, const std::string & text, const cell_style & st);

    // High-level visual components
    int put_badge(int row, int col, int max_w, const std::string & text, const tui_color & fg, const tui_color & bg, bool bold = true);
    int put_key_hint(int row, int col, int max_w, const std::string & key, const std::string & label);
    void draw_panel(int row, int col, int w, int h, const std::string & title = "",
                    const std::string & right_title = "", bool focused = false, bool elevated = false);
    void draw_hline(int row, int col, int len, const tui_color & fg = tui_color::none());
    void draw_vline(int row, int col, int len, const tui_color & fg = tui_color::none());
    void draw_scrollbar(int row, int col, int h, int offset, int visible, int total);
    void draw_meter(int row, int col, int w, double ratio_0_to_1, const tui_color & fill_fg,
                    const tui_color & track_fg = tui_color::none());
    void draw_sparkline(int row, int col, int w, const std::vector<double> & values,
                        const tui_color & fg, double min_val = 0.0, double max_val = 100.0);
    void draw_text_input(int row, int col, int w, const std::string & value, size_t cursor_byte_pos,
                         const std::string & placeholder, bool focused);

    // Flush diff to terminal (or capture ANSI buffer in virtual mode)
    void flush();

    // Inspection helpers (primarily for headless tests)
    const std::string & last_frame_ansi() const { return frame_; }
    std::string row_text(int row) const;
    const tui_cell & cell_at(int row, int col) const;

private:
    void resize_buffers(int w, int h);
    void rebuild_legacy_style();
    void set_cell(int row, int col, const std::string & ch, const cell_style & st, bool continuation = false);
    void emit_sgr_transition(const cell_style & target, cell_style & current, bool & has_current);

    bool active_ = false;
    bool virtual_mode_ = false;
    bool force_full_redraw_ = true;
    color_depth depth_ = color_depth::TRUECOLOR;
    int width_ = 80;
    int height_ = 24;
    tui_palette palette_;
    tui_style style_;
    std::vector<tui_cell> front_;
    std::vector<tui_cell> back_;
    std::string frame_;
    std::deque<unsigned char> pending_input_;
};

} // namespace newt
