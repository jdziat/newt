#pragma once
#include <cmath>
#include <string>
#include <vector>

enum class ltx2_asset_role { reference_image, conditioning_frame, evaluation_frame, target_clip, target_image };
struct ltx2_asset {
    std::string id, sha256, uri;
    ltx2_asset_role role = ltx2_asset_role::reference_image;
    int frame = -1;
    double timestamp_seconds = -1.0;
    int width = 0, height = 0;
};
struct ltx2_asset_manifest { std::string base_model_sha256, encoder_sha256, vae_sha256; std::vector<ltx2_asset> assets; };

inline bool ltx2_validate_asset_manifest(const ltx2_asset_manifest &m, std::string &err) {
    if (m.base_model_sha256.empty() || m.encoder_sha256.empty() || m.vae_sha256.empty()) { err="missing model provenance hash"; return false; }
    for (const auto &a:m.assets) {
        if (a.role != ltx2_asset_role::reference_image && a.role != ltx2_asset_role::conditioning_frame &&
            a.role != ltx2_asset_role::evaluation_frame && a.role != ltx2_asset_role::target_clip &&
            a.role != ltx2_asset_role::target_image) {
            err = "unknown asset role"; return false;
        }
        if (!std::isfinite(a.timestamp_seconds) || a.timestamp_seconds < -1 || a.frame < -1) {
            err = "invalid asset position"; return false;
        }
        if (a.id.empty() || a.sha256.empty() || a.uri.empty()) { err="asset requires id, sha256 and uri"; return false; }
        if (a.role==ltx2_asset_role::conditioning_frame || a.role==ltx2_asset_role::evaluation_frame) {
            if (a.frame < 0 && a.timestamp_seconds < 0) { err="frame asset requires frame or timestamp"; return false; }
            if (a.frame >= 0 && a.timestamp_seconds >= 0) { err="frame asset cannot specify both frame and timestamp"; return false; }
        }
    }
    return true;
}
