#pragma once
#include "ltx2-asset-manifest.h"
#include <algorithm>
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <optional>
#include <vector>

class ltx2_asset_store {
    std::filesystem::path root;
    static bool valid_id(const std::string &id) { return !id.empty() && id != "." && id != ".." && id.find('/') == std::string::npos && id.find('\\') == std::string::npos && id.find('\0') == std::string::npos; }
public:
    explicit ltx2_asset_store(std::filesystem::path models_dir): root(std::move(models_dir)) { root /= "training/ltx2/assets"; std::filesystem::create_directories(root); }
    bool create(const ltx2_asset &a, const ltx2_asset_manifest &m, const std::string &payload, std::string &err) {
        if (!ltx2_validate_asset_manifest(m, err) || a.id.empty() || a.sha256.empty()) return false;
        if (!valid_id(a.id)) { err="invalid asset id"; return false; }
        auto d = root / a.id;
        // Directory creation reserves the immutable ID across store instances.
        if (!std::filesystem::create_directory(d)) { err = "asset already exists"; return false; }
        try {
            std::ofstream p(d / "payload", std::ios::binary);
            p.write(payload.data(), payload.size());
            p.close();
            if (!p) { throw std::runtime_error("asset payload write failed"); }
            nlohmann::json document = {
                {"id", a.id}, {"sha256", a.sha256}, {"uri", a.uri},
                {"role", static_cast<int>(a.role)}, {"frame", a.frame},
                {"timestamp_seconds", a.timestamp_seconds}, {"width", a.width}, {"height", a.height},
                {"base_model_sha256", m.base_model_sha256},
                {"encoder_sha256", m.encoder_sha256}, {"vae_sha256", m.vae_sha256}
            };
            std::ofstream meta(d / "metadata.json.tmp");
            meta << document.dump(2) << '\n';
            meta.close();
            if (!meta) { throw std::runtime_error("asset metadata write failed"); }
            std::filesystem::rename(d / "metadata.json.tmp", d / "metadata.json");
            return true;
        } catch (const std::exception & ex) {
            err = ex.what();
            std::error_code ignored;
            std::filesystem::remove_all(d, ignored);
            return false;
        }
    }
    bool exists(const std::string &id) const { return valid_id(id) &&
        std::filesystem::is_directory(std::filesystem::symlink_status(root/id)) &&
        std::filesystem::is_regular_file(std::filesystem::symlink_status(root/id/"metadata.json")) &&
        std::filesystem::is_regular_file(std::filesystem::symlink_status(root/id/"payload")); }
    std::vector<std::string> list() const { std::vector<std::string> out; if (!std::filesystem::exists(root)) return out; for (const auto &e: std::filesystem::directory_iterator(root)) if (e.is_directory() && exists(e.path().filename().string())) out.push_back(e.path().filename().string()); std::sort(out.begin(), out.end()); return out; }
    std::optional<std::string> metadata(const std::string &id) const { if (!exists(id)) return std::nullopt; std::ifstream f(root/id/"metadata.json"); return std::string((std::istreambuf_iterator<char>(f)), {}); }
    std::optional<std::string> payload(const std::string &id) const { if (!exists(id)) return std::nullopt; std::ifstream f(root/id/"payload", std::ios::binary); return std::string((std::istreambuf_iterator<char>(f)), {}); }
    bool remove(const std::string &id) { if (!exists(id)) return false; return std::filesystem::remove_all(root/id)>0; }
};
