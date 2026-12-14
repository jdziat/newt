#pragma once

#include "newt-hardware.h"
#include "newt-models.h"

#include <string>
#include <vector>

namespace newt {

// Launch the interactive full-screen Newt TUI.
// Returns process exit code (0 on clean quit).
int run_tui(const std::string & argv0, const std::vector<std::string> & extra_model_dirs = {});

} // namespace newt
