#pragma once

#include <nlohmann/json.hpp>
#include <filesystem>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>
#include <functional>

// Local durable image outputs. Paths are never accepted from HTTP callers.
class server_image_artifacts {
public:
    using json = nlohmann::ordered_json;
    struct database_storage {
        std::function<bool(const json &)> save_record;
        std::function<json(const std::string &)> get_record;
        std::function<std::vector<json>(int)> list_records;
        std::function<bool(const std::string &, int, const std::string &)> save_png;
        std::function<bool(const std::string &, int, std::string &)> read_png;
    };
    void set_database(database_storage storage);
    explicit server_image_artifacts(const std::string & directory);
    ~server_image_artifacts();
    json begin(const std::string & id, const std::string & model, int64_t created,
               const std::string & prompt, const std::string & negative, const json & params);
    bool save_png(json & record, int index, const std::vector<uint8_t> & bytes);
    void finish(json & record, const std::string & error = "");
    bool remove(const std::string & id);
    json get(const std::string & id) const;
    std::vector<json> list(size_t limit = 10200) const;
    bool read_png(const std::string & id, int index, std::string & bytes) const;
    std::string active_id() const;
    static bool valid_id(const std::string & id);
    static std::string url(const std::string & id, int index);
    // Cached JPEG preview of one image (see server-thumbnails.h).
    bool thumbnail(const std::string & id, int index, std::string & jpeg) const;
    static std::string thumbnail_url(const std::string & id, int index);
private:
    database_storage database;
    std::filesystem::path root;
    mutable std::mutex active_mutex;
    std::string active;
    std::string initialization_error;
    int lock_fd = -1;
    void write_record(const json & record) const;
    void retention_error(json & record, const std::string & error) const;
    std::filesystem::path directory(const std::string & id) const;
};
