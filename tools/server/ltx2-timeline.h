#pragma once

#include <cmath>
#include <set>
#include <string>
#include <vector>

struct ltx2_timeline_point {
    double requested_seconds = -1.0;
    int requested_frame = -1;
    int resolved_frame = -1;
    int latent_frame = -1;
    int effective_frame = -1;
};

struct ltx2_timeline_result {
    bool ok = false;
    std::string error;
    std::vector<ltx2_timeline_point> points;
};

// Preserve input order so each result stays associated with its reference asset.
// Use the same causal-VAE snap as native LTX inference: 0 -> 0, f>0 ->
// 1+(f-1)/T. Nonzero anchors become appended tokens at the effective pixel frame.
inline ltx2_timeline_result ltx2_validate_timeline(
        const std::vector<ltx2_timeline_point> & requested,
        int num_frames, double fps, int temporal_compression = 1) {
    ltx2_timeline_result out;
    if (num_frames <= 0 || !std::isfinite(fps) || fps <= 0 || temporal_compression <= 0) {
        out.error = "invalid timeline geometry"; return out;
    }
    out.points = requested;
    std::set<int> slots;
    for (auto & p : out.points) {
        if (!std::isfinite(p.requested_seconds) || p.requested_seconds < -1 || p.requested_frame < -1 ||
            (p.requested_frame >= 0) == (p.requested_seconds >= 0)) {
            out.error = "anchor needs exactly one finite frame or timestamp"; return out;
        }
        if (p.requested_frame >= 0) {
            p.resolved_frame = p.requested_frame;
        } else {
            const double frame = p.requested_seconds * fps;
            if (!std::isfinite(frame) || frame >= static_cast<double>(num_frames) - 0.5) {
                out.error = "anchor is outside clip frame range"; return out;
            }
            p.resolved_frame = static_cast<int>(std::floor(frame + 0.5));
        }
        if (p.resolved_frame < 0 || p.resolved_frame >= num_frames) {
            out.error = "anchor is outside clip frame range"; return out;
        }
        p.latent_frame = p.resolved_frame == 0 ? 0 : 1 + (p.resolved_frame - 1) / temporal_compression;
        p.effective_frame = p.latent_frame == 0 ? 0 : 1 + (p.latent_frame - 1) * temporal_compression;
        if (!slots.insert(p.latent_frame).second) {
            out.error = "anchors resolve to the same latent frame"; return out;
        }
    }
    out.ok = true;
    return out;
}
