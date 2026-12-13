#pragma once

// ── WHAT KIND OF ARTIFACT IS A ROUTER PRESET POINTING AT? ───────────────────
//
// P2-7. Its own translation unit so a test can compile it directly without
// dragging in httplib, the subprocess launcher and the whole router -- the same
// arrangement `test-server-db-reconcile` uses for `server-db.cpp`, and the
// reason Phase-5 review finding 1 (a diffusion model offered as a chat model on
// the `--models-dir` path) could not be bitten before.

#include "preset.h"

#include <string>

// The artifact kind, as the /v1/models response spells it.
extern const char * const MODEL_KIND_CHAT;
extern const char * const MODEL_KIND_EMBEDDING;
extern const char * const MODEL_KIND_PROJECTOR;   // mmproj / vision tower
extern const char * const MODEL_KIND_DIFFUSION;   // image or video generator

struct router_model_kind {
    std::string kind;
    std::string architecture;   // "" when the GGUF could not be read
    // Why this kind was chosen, in one clause, so a UI that hides a row can say
    // what hid it and an operator can disagree with a specific claim.
    std::string reason;
};

// Classify one preset. Reads the GGUF's own KV section (no_alloc, no weights)
// and the operator's own preset keys; never a filename. Cached on
// path + mtime + size.
router_model_kind classify_preset_model(const common_preset & preset);

// The GGUF half on its own, for a test that wants no cache and no preset.
router_model_kind classify_gguf_artifact(const std::string & path);
