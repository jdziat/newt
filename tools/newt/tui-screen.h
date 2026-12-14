#pragma once

#include <cstdint>
#include <string>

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
    CHAR,
    CTRL_C,
    RESIZE,
};

struct tui_event {
    tui_key key = tui_key::NONE;
    char ch = 0;
};

// ANSI styling tokens (automatically suppressed when NO_COLOR is set).
struct tui_style {
    std::string reset;
    std::string bold;
    std::string dim;
    std::string accent;      // Newt emerald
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

// UTF-8 safe display column length and truncation.
size_t utf8_display_width(const std::string & s);
std::string utf8_truncate(const std::string & s, size_t max_cols);
std::string utf8_pad(const std::string & s, size_t cols, bool right_align = false);
std::string make_progress_bar(double ratio_0_to_1, int width);

class tui_screen {
public:
    tui_screen();
    ~tui_screen();

    tui_screen(const tui_screen &) = delete;
    tui_screen & operator=(const tui_screen &) = delete;

    bool enter();
    void leave();
    void suspend();
    void resume();

    bool active() const { return active_; }
    int width() const { return width_; }
    int height() const { return height_; }
    const tui_style & style() const { return style_; }

    void refresh_size();
    tui_event poll_event(int timeout_ms);

    // Frame buffer operations (single write per flush for flicker-free rendering).
    void begin_frame();
    void move_to(int row, int col);
    void put(const std::string & text);
    void put_at(int row, int col, const std::string & text);
    void put_clipped(int row, int col, int max_w, const std::string & text, const std::string & pre = "", const std::string & post = "");
    void fill_row(int row, const std::string & bg_style = "");
    void draw_hline(int row, int col, int len, const std::string & color = "");
    void draw_box(int row, int col, int w, int h, const std::string & title, const std::string & border_color = "");
    void flush();

private:
    bool active_ = false;
    bool use_color_ = true;
    int width_ = 80;
    int height_ = 24;
    tui_style style_;
    std::string frame_;
};

} // namespace newt
