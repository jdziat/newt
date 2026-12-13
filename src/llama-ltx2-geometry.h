#pragma once

// Process configuration only: callers snapshot getenv once during model load.
// Do not reuse this for LTX-Video v1 or mutate an already-ready context.
static inline bool llama_ltx2_geometry_dimension(const char * value, int & out) {
    if (!value || !*value) return false;
    int parsed = 0;
    for (const char * p = value; *p; ++p) {
        if (*p < '0' || *p > '9') return false;
        const int digit = *p - '0';
        if (parsed > (4096 - digit) / 10) return false;
        parsed = parsed * 10 + digit;
    }
    if (parsed < 1) return false;
    out = parsed;
    return true;
}

// Atomic on failure, including a partial/empty override. Unset preserves defaults.
static inline bool llama_ltx2_geometry_override(
        const char * width_env, const char * height_env, int & width, int & height) {
    if (!width_env && !height_env) return true;
    int w = 0, h = 0;
    if (!llama_ltx2_geometry_dimension(width_env, w) ||
        !llama_ltx2_geometry_dimension(height_env, h)) return false;
    // Current LTX-2.5 requires 32-pixel cells. Revalidate against the actual
    // loaded VAE below, before publishing readiness; no assumed-VAE fallback.
    if (w % 32 != 0 || h % 32 != 0) return false;
    width = w;
    height = h;
    return true;
}

static inline bool llama_ltx2_geometry_matches_vae(int width, int height, int compression) {
    return compression > 0 && width > 0 && height > 0 &&
           width <= 4096 && height <= 4096 &&
           width % compression == 0 && height % compression == 0;
}
