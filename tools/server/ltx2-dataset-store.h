#pragma once
#include "ltx2-timeline.h"
#include <nlohmann/json.hpp>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

struct ltx2_dataset_entry {
    std::string asset_id, caption;
    int frame = -1;
    double timestamp = -1;
};
struct ltx2_dataset {
    std::string id, base_hash, encoder_hash, vae_hash;
    std::vector<std::string> reference_ids;
    std::vector<ltx2_dataset_entry> targets, conditioning, evaluation;
};
inline bool ltx2_validate_dataset(const ltx2_dataset & d, int frames, double fps, std::string & error) {
    if (d.id.empty() || d.base_hash.empty() || d.encoder_hash.empty() || d.vae_hash.empty()) {
        error = "missing dataset provenance"; return false;
    }
    if (frames <= 0 || !std::isfinite(fps) || fps <= 0) {
        error = "invalid dataset frame geometry"; return false;
    }
    for (const auto * entries : {&d.targets, &d.conditioning, &d.evaluation}) {
        for (const auto & entry : *entries) {
            if (entry.asset_id.empty()) { error = "entry missing asset id"; return false; }
            if (!std::isfinite(entry.timestamp) || entry.frame < -1 || entry.timestamp < -1 ||
                (entry.frame >= 0 && entry.timestamp >= 0)) {
                error = "invalid or ambiguous entry position"; return false;
            }
            // Bound floating point values BEFORE the timeline helper casts to int.
            if (entry.timestamp >= 0 && entry.timestamp * fps >= frames - 0.5) {
                error = "entry timestamp outside clip"; return false;
            }
            if (entry.frame >= 0 || entry.timestamp >= 0) {
                if (!ltx2_validate_timeline({{entry.timestamp, entry.frame, -1}}, frames, fps).ok) {
                    error = "entry timeline invalid"; return false;
                }
            }
        }
    }
    return true;
}

class ltx2_dataset_store {
    std::filesystem::path root;
    static bool safe(const std::string & id) {
        return !id.empty() && id.size() <= 128 && std::all_of(id.begin(), id.end(), [](unsigned char c) {
            return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                   (c >= '0' && c <= '9') || c == '-' || c == '_';
        });
    }
    static nlohmann::json entries_json(const std::vector<ltx2_dataset_entry> & entries) {
        auto out = nlohmann::json::array();
        for (const auto & entry : entries) {
            out.push_back({{"asset_id", entry.asset_id}, {"caption", entry.caption},
                           {"frame", entry.frame}, {"timestamp_seconds", entry.timestamp}});
        }
        return out;
    }
public:
    explicit ltx2_dataset_store(std::filesystem::path models_dir)
        : root(std::move(models_dir) / "training/ltx2/datasets") {
        std::filesystem::create_directories(root);
    }
    bool create(const ltx2_dataset & d, int frames, double fps, std::string & error) {
        if (!ltx2_validate_dataset(d, frames, fps, error)) return false;
        if (!safe(d.id)) { error = "invalid dataset id"; return false; }
        const auto dir = root / d.id;
        // Directory creation reserves this immutable ID across store instances.
        // An interrupted publication stays reserved rather than being overwritten.
        std::error_code ec;
        if (!std::filesystem::create_directory(dir, ec)) {
            error = ec ? "cannot reserve dataset: " + ec.message() : "dataset already exists";
            return false;
        }
        try {
            const nlohmann::json record = {
                {"schema_version", 1}, {"id", d.id}, {"base_model_sha256", d.base_hash},
                {"encoder_sha256", d.encoder_hash}, {"vae_sha256", d.vae_hash},
                {"frames", frames}, {"fps", fps}, {"reference_ids", d.reference_ids},
                {"targets", entries_json(d.targets)}, {"conditioning", entries_json(d.conditioning)},
                {"evaluation", entries_json(d.evaluation)}
            };
            std::ofstream out;
            out.exceptions(std::ios::failbit | std::ios::badbit);
            out.open(dir / "manifest.json.tmp", std::ios::binary);
            out << record.dump(2) << '\n';
            out.close();
            std::filesystem::rename(dir / "manifest.json.tmp", dir / "manifest.json");
            return true;
        } catch (const std::exception & ex) {
            error = "cannot publish dataset: " + std::string(ex.what());
            return false;
        }
    }
    bool exists(const std::string & id) const {
        return safe(id) && !std::filesystem::is_symlink(root / id) &&
               !std::filesystem::is_symlink(root / id / "manifest.json") &&
               std::filesystem::is_regular_file(root / id / "manifest.json");
    }
    std::vector<std::string> list() const {
        std::vector<std::string> out;
        for (const auto & entry : std::filesystem::directory_iterator(root)) {
            const auto id = entry.path().filename().string();
            if (exists(id)) out.push_back(id);
        }
        std::sort(out.begin(), out.end());
        return out;
    }
    std::optional<std::string> read(const std::string & id) const {
        if (!exists(id)) return {};
        std::ifstream in(root / id / "manifest.json", std::ios::binary);
        if (!in) return {};
        return std::string(std::istreambuf_iterator<char>(in), {});
    }
};
