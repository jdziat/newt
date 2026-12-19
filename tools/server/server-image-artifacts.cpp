#include "server-image-artifacts.h"
#include "server-thumbnails.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <map>
#include <limits>
#include <stdexcept>
#include <system_error>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <io.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
namespace {
int64_t now_seconds() {
    return std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}
void atomic_write(const fs::path & path, const char * data, size_t size) {
    static std::atomic<uint64_t> counter{0};
    const auto tmp = path.string() + ".tmp-" + std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()) + "-" + std::to_string(counter++);
    FILE * file = std::fopen(tmp.c_str(), "wbx");
    if (!file) throw std::runtime_error("Cannot create image artifact file");
    bool ok = std::fwrite(data, 1, size, file) == size && std::fflush(file) == 0;
#ifdef _WIN32
    if (ok) ok = _commit(_fileno(file)) == 0;
#else
    if (ok) ok = fsync(fileno(file)) == 0;
#endif
    if (std::fclose(file) != 0) ok = false;
    if (!ok) { fs::remove(tmp); throw std::runtime_error("Cannot write image artifact file"); }
    try {
#ifdef _WIN32
        if (!MoveFileExW(fs::path(tmp).c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
            throw std::runtime_error("Cannot replace image artifact file");
#else
        fs::rename(tmp, path);
#endif

#ifndef _WIN32
        const int fd = open(path.parent_path().c_str(), O_RDONLY | O_DIRECTORY);
        if (fd < 0) throw std::runtime_error("Cannot sync image artifact directory");
        const int result = fsync(fd);
        close(fd);
        if (result != 0) throw std::runtime_error("Cannot sync image artifact directory");
#endif
    } catch (...) { std::error_code ec; fs::remove(tmp, ec); throw; }
}
}
server_image_artifacts::server_image_artifacts(const std::string & path) : root(fs::absolute(path)) {
    try {
        fs::create_directories(root);
#ifdef _WIN32
        // Exclusive sharing protects recovery from another live server.
        const HANDLE handle = CreateFileW((root / "store.lock").c_str(), GENERIC_READ | GENERIC_WRITE,
            0, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (handle == INVALID_HANDLE_VALUE) throw std::runtime_error("Image artifact store is unavailable or already in use");
        lock_fd = _open_osfhandle(reinterpret_cast<intptr_t>(handle), 0);
        if (lock_fd < 0) { CloseHandle(handle); throw std::runtime_error("Cannot lock image artifact store"); }
#else
        lock_fd = open((root / "store.lock").c_str(), O_CREAT | O_RDWR | O_NOFOLLOW, 0600);
        if (lock_fd < 0 || flock(lock_fd, LOCK_EX | LOCK_NB) != 0)
            throw std::runtime_error("Image artifact store is unavailable or already in use");
#endif
        // Reconcile one manifest at a time while holding the exclusive store lock.
        for (const auto & entry : fs::directory_iterator(root)) {
            const auto id = entry.path().filename().string();
            if (!valid_id(id)) continue;
            auto record = get(id);
            if (!record.is_null() && record.value("status", "") == "pending") {
                record["status"] = "failed";
                record["error"] = "Server stopped before generation completed";
                record["completed_at"] = now_seconds();
                record["retention"] = {{"status", "failed"}, {"error", "Generation interrupted"}};
                write_record(record);
            }
        }
    } catch (const std::exception & e) { initialization_error = e.what(); }
}
void server_image_artifacts::set_database(database_storage storage) {
    // Import existing server files before enabling database-first reads.
    // Existing database records win, so a restart cannot resurrect deleted items.
    for (const auto & record : list(std::numeric_limits<int>::max())) {
        const auto id = record.at("id").get<std::string>();
        const auto existing = storage.get_record(id);
        if (!existing.is_null() && existing.value("deleted", false)) continue;
        const bool interrupted = !existing.is_null() && existing.value("status", "") == "pending" &&
            record.value("error", "") == "Server stopped before generation completed";
        if ((existing.is_null() || interrupted) && !storage.save_record(record))
            throw std::runtime_error("Cannot migrate image gallery record");
        for (const auto & artifact : record.at("artifacts")) {
            std::string bytes;
            const int index = artifact.at("index").get<int>();
            if (storage.read_png(id, index, bytes)) continue;
            if (read_png(id, index, bytes) && !storage.save_png(id, index, bytes))
                throw std::runtime_error("Cannot migrate image gallery PNG");
        }
    }
    database = std::move(storage);
}
server_image_artifacts::~server_image_artifacts() {
    if (lock_fd >= 0) {
#ifdef _WIN32
        _close(lock_fd);
#else
        close(lock_fd);
#endif
    }
}
bool server_image_artifacts::valid_id(const std::string & id) {
    return id.size() == 36 && id.compare(0, 4, "img-") == 0 &&
        std::all_of(id.begin() + 4, id.end(), [](unsigned char c) {
            return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
        });
}
std::string server_image_artifacts::url(const std::string & id, int index) {
    return "./v1/images/generations/" + id + "/artifacts/" + std::to_string(index);
}
fs::path server_image_artifacts::directory(const std::string & id) const {
    if (!valid_id(id)) throw std::runtime_error("Invalid image generation ID");
    const auto dir = root / id;
    if (fs::is_symlink(fs::symlink_status(dir))) throw std::runtime_error("Invalid image artifact directory");
    return dir;
}
void server_image_artifacts::retention_error(json & record, const std::string & error) const {
    record["retention"] = {{"status", "failed"}, {"error", error}};
}
void server_image_artifacts::write_record(const json & record) const {
    const auto dir = directory(record.at("id").get<std::string>());
    fs::create_directories(dir);
    auto public_record = record;
    public_record.erase("_writable");
    public_record.erase("_active");
    if (database.save_record && !database.save_record(public_record))
        throw std::runtime_error("Cannot save image generation to database");
    const std::string body = public_record.dump();
    if (body.size() > 1024 * 1024) throw std::runtime_error("Image generation manifest exceeds 1 MiB");
    atomic_write(dir / "manifest.json", body.data(), body.size());
}
server_image_artifacts::json server_image_artifacts::begin(const std::string & id, const std::string & model,
    int64_t created, const std::string & prompt, const std::string & negative, const json & params) {
    json record = {{"id", id}, {"type", "image"}, {"model", model}, {"created_at", created},
        {"prompt", prompt}, {"negative_prompt", negative}, {"params", params}, {"status", "pending"},
        {"format", "png"}, {"retention", {{"status", "pending"}}}, {"artifacts", json::array()}};
    try {
        if (!initialization_error.empty()) throw std::runtime_error(initialization_error);
        const auto dir = directory(id);
        if (!fs::create_directory(dir)) throw std::runtime_error("Image generation ID already exists");
        record["_writable"] = true;
#ifndef _WIN32
        const int fd = open(root.c_str(), O_RDONLY | O_DIRECTORY);
        if (fd < 0) throw std::runtime_error("Cannot sync image artifact root");
        const int result = fsync(fd);
        close(fd);
        if (result != 0) throw std::runtime_error("Cannot sync image artifact root");
#endif
        write_record(record);
    } catch (const std::exception & e) { retention_error(record, e.what()); }
    {
        std::lock_guard<std::mutex> lock(active_mutex);
        if (active != id) { active = id; record["_active"] = true; }
    }
    return record;
}
bool server_image_artifacts::save_png(json & record, int index, const std::vector<uint8_t> & bytes) {
    const auto previous_artifacts = record.at("artifacts");
    if (!record.value("_writable", false) || record["retention"].value("status", "") == "failed") return false;
    try {
        if (index < 0 || index >= 10 || bytes.size() < 8 || bytes.size() > 128 * 1024 * 1024 ||
            std::memcmp(bytes.data(), "\211PNG\r\n\032\n", 8) != 0) throw std::runtime_error("Invalid image artifact");
        const auto id = record.at("id").get<std::string>();
        const auto dir = directory(id);
        if (database.save_png && !database.save_png(id, index,
                std::string(reinterpret_cast<const char *>(bytes.data()), bytes.size())))
            throw std::runtime_error("Cannot save PNG to database");
        atomic_write(dir / (std::to_string(index) + ".png"), reinterpret_cast<const char *>(bytes.data()), bytes.size());
        server_thumbnail_warm(dir / (std::to_string(index) + ".png"), dir / (std::to_string(index) + ".thumb.jpg"), false);
        record["artifacts"].push_back({{"index", index}, {"url", url(id, index)}, {"mime", "image/png"}, {"bytes", bytes.size()}});
        write_record(record);
        return true;
    } catch (const std::exception & e) {
        record["artifacts"] = previous_artifacts;
        retention_error(record, e.what());
        return false;
    }
}
void server_image_artifacts::finish(json & record, const std::string & error) {
    record["status"] = error.empty() ? "completed" : "failed";
    record["completed_at"] = now_seconds();
    if (!error.empty()) record["error"] = error;
    if (record["retention"].value("status", "") != "failed") {
        if (record["artifacts"].empty()) retention_error(record, "No image artifacts were produced");
        else record["retention"]["status"] = "retained";
    }
    const bool can_write = record.value("_writable", false);
    record.erase("_writable");
    try { if (can_write) write_record(record); }
    catch (const std::exception & e) { retention_error(record, e.what()); }
    std::lock_guard<std::mutex> lock(active_mutex);
    if (record.value("_active", false) && active == record.value("id", "")) active.clear();
    record.erase("_active");
}
bool server_image_artifacts::remove(const std::string & id) {
    std::lock_guard<std::mutex> lock(active_mutex);
    if (active == id) throw std::runtime_error("Cannot delete an active generation");
    auto record = get(id);
    if (record.is_null()) return false;
    if (record.value("status", "") == "pending" || record.value("status", "") == "running")
        throw std::runtime_error("Cannot delete an active generation");
    record["deleted"] = true;
    record["artifacts"] = json::array();
    write_record(record); // A tombstone prevents an older browser/server copy returning.
    for (int i = 0; i < 10; ++i) fs::remove(directory(id) / (std::to_string(i) + ".png"));
    return true;
}
server_image_artifacts::json server_image_artifacts::get(const std::string & id) const {
    try {
        if (!valid_id(id)) return nullptr;
        if (database.get_record) {
            auto record = database.get_record(id);
            if (!record.is_null()) return record;
        }
        const auto file = directory(id) / "manifest.json";
        if (!fs::is_regular_file(fs::symlink_status(file)) || fs::file_size(file) > 1024 * 1024) return nullptr;
        std::ifstream in(file);
        std::ostringstream ss;
        ss << in.rdbuf();
        json record = json::parse(ss.str());
        if (record.value("id", "") != id || !record.contains("artifacts") || !record["artifacts"].is_array()) return nullptr;
        if (!record.contains("created_at") || !record["created_at"].is_number_integer()) return nullptr;
        return record;
    } catch (...) { return nullptr; }
}
std::vector<server_image_artifacts::json> server_image_artifacts::list(size_t limit) const {
    // Bound memory while retaining the newest rows needed by history pagination.
    std::map<std::pair<int64_t, std::string>, json> newest;
    if (database.list_records) return database.list_records((int) limit);
    std::error_code ec;
    fs::directory_iterator it(root, ec), end;
    for (; !ec && it != end; it.increment(ec)) {
        const auto id = it->path().filename().string();
        if (!valid_id(id)) continue;
        auto record = get(id);
        if (!record.is_null()) {
            newest.emplace(std::make_pair(record.at("created_at").get<int64_t>(), id), std::move(record));
            if (newest.size() > limit) newest.erase(newest.begin());
        }
    }
    std::vector<json> result;
    result.reserve(newest.size());
    for (auto it = newest.rbegin(); it != newest.rend(); ++it) result.push_back(std::move(it->second));
    return result;
}

bool server_image_artifacts::read_png(const std::string & id, int index, std::string & bytes) const {
    bytes.clear();
    try {
        if (index < 0 || index >= 10) return false;
        const auto record = get(id);
        if (record.is_null() || record.value("deleted", false)) return false;
        const auto & entries = record.at("artifacts");
        const auto found = std::find_if(entries.begin(), entries.end(), [index](const json & e) { return e.value("index", -1) == index; });
        if (found == entries.end()) return false;
        if (database.read_png && database.read_png(id, index, bytes))
            return bytes.size() == (*found).at("bytes").get<uint64_t>();
        const auto file = directory(id) / (std::to_string(index) + ".png");
        if (!fs::is_regular_file(fs::symlink_status(file))) return false;
        const auto size = fs::file_size(file);
        if (size == 0 || size > 128 * 1024 * 1024 || size != (*found).at("bytes").get<uint64_t>()) return false;
        std::ifstream in(file, std::ios::binary);
        bytes.resize(size); in.read(&bytes[0], size);
        if (!in) { bytes.clear(); return false; }
        return true;
    } catch (...) { bytes.clear(); return false; }
}
std::string server_image_artifacts::active_id() const {
    std::lock_guard<std::mutex> lock(active_mutex); return active;
}

bool server_image_artifacts::thumbnail(const std::string & id, int index, std::string & jpeg) const {
    jpeg.clear();
    try {
        if (!valid_id(id) || index < 0 || index >= 10) return false;
        const auto record = get(id);
        if (record.is_null() || record.value("deleted", false)) return false;
        const auto dir = directory(id);
        const auto png = dir / (std::to_string(index) + ".png");
        std::string error;
        if (fs::is_regular_file(png)) return server_thumbnail(png, dir / (std::to_string(index) + ".thumb.jpg"), false, jpeg, error);
        // Database-only artifact: materialize the PNG once, then thumbnail it.
        std::string bytes;
        if (!read_png(id, index, bytes)) return false;
        std::error_code ec;
        fs::create_directories(dir, ec);
        { std::ofstream out(png, std::ios::binary | std::ios::trunc); out.write(bytes.data(), (std::streamsize) bytes.size()); }
        return server_thumbnail(png, dir / (std::to_string(index) + ".thumb.jpg"), false, jpeg, error);
    } catch (...) {
        return false;
    }
}

std::string server_image_artifacts::thumbnail_url(const std::string & id, int index) {
    return url(id, index) + "/thumbnail";
}
