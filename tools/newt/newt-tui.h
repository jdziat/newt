#pragma once

#include "newt-hardware.h"
#include "newt-models.h"
#include "newt-runner.h"
#include "tui-screen.h"

#include <string>
#include <vector>

namespace newt {

// Launch the interactive full-screen Newt TUI.
// Returns process exit code (0 on clean quit).
int run_tui(const std::string & argv0, const std::vector<std::string> & extra_model_dirs = {});

// Headless virtual-screen render helper for automated layout/overflow verification in tests.
struct tui_preview_options {
    int width = 120;
    int height = 36;
    int tab = 0; // 0=Models, 1=Chat, 2=Discover, 3=Doctor, 4=Ops
    int doctor_subtab = 0; // 0=Overview, 1=KV, 2=Tensors
    bool open_palette = false;
    bool open_launch_config = false;
    bool open_help = false;
    tui_theme_id theme = tui_theme_id::EMERALD;
    color_depth depth = color_depth::TRUECOLOR;
};

struct tui_preview_result {
    std::vector<std::string> rows;
    std::string ansi;
};

tui_preview_result render_tui_preview(
    const tui_preview_options & opts,
    const hardware_info & hw,
    const std::vector<local_model> & models,
    const std::vector<server_record> & servers = {});

} // namespace newt
