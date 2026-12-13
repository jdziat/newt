#include "server-video-artifacts.h"
#include "server-thumbnails.h"

#include <cstdio>
#include <fstream>
#include <system_error>
#include <array>
#include <cstdlib>

server_video_artifacts::server_video_artifacts(const std::string & directory)
    : root(directory) {
    std::error_code ec;
    std::filesystem::create_directories(root, ec);
    // A root we cannot create is not fatal: every operation below fails
    // honestly and the render still returns its bytes to the caller.
}

bool server_video_artifacts::valid_id(const std::string & id) {
    if (id.empty() || id.size() > 128) return false;
    if (id == "." || id == "..") return false;
    for (const char c : id) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '-' || c == '_';
        if (!ok) return false;
    }
    return true;
}

std::string server_video_artifacts::url(const std::string & id) {
    return "./v1/videos/generations/" + id + "/artifacts/0";
}

std::string server_video_artifacts::checkpoint_url(const std::string & id) {
    return "./v1/video-pipelines/checkpoints/" + id;
}

std::string server_video_artifacts::checkpoint_url(const std::string & id, const std::string & version) {
    std::string url = checkpoint_url(id);
    if (!version.empty()) url += "?v=" + version;
    return url;
}

std::string server_video_artifacts::thumbnail_url(const std::string & id, const std::string & version) {
    std::string u = "./v1/videos/generations/" + id + "/thumbnail";
    if (!version.empty()) u += "?v=" + version;
    return u;
}

std::string server_video_artifacts::checkpoint_thumbnail_url(const std::string & id, const std::string & version) {
    std::string u = checkpoint_url(id) + "/thumbnail";
    if (!version.empty()) u += "?v=" + version;
    return u;
}

std::filesystem::path server_video_artifacts::file_for(const std::string & id) const {
    return root / id / "video.mp4";
}

bool server_video_artifacts::save(const std::string & id, const std::vector<uint8_t> & mp4) {
    if (!valid_id(id) || mp4.empty()) return false;
    std::lock_guard<std::mutex> lock(mutex);
    const auto path = file_for(id);
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    if (ec) return false;
    // Written to a sibling and renamed, so a reader never sees a half-written
    // clip: the route can be hit while a render is still finishing.
    const auto tmp = path.parent_path() / "video.mp4.part";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) return false;
        out.write(reinterpret_cast<const char *>(mp4.data()), (std::streamsize) mp4.size());
        if (!out) return false;
    }
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        return false;
    }
    // Warm the preview now, while the render worker is the one waiting, so
    // the first page view does not pay for the decode.
    server_thumbnail_warm(path, path.parent_path() / "thumb.jpg", true);
    return true;
}

bool server_video_artifacts::save_png(const std::string & id, const std::string & png) {
    if (!valid_id(id) || png.empty()) return false;
    std::lock_guard<std::mutex> lock(mutex);
    const auto dir = root / id; std::error_code ec; std::filesystem::create_directories(dir, ec); if (ec) return false;
    const auto tmp = dir / "checkpoint.png.part", path = dir / "checkpoint.png";
    { std::ofstream out(tmp, std::ios::binary | std::ios::trunc); if (!out) return false; out.write(png.data(), (std::streamsize) png.size()); if (!out) return false; }
    std::filesystem::rename(tmp, path, ec); if (ec) { std::filesystem::remove(tmp, ec); return false; }
    server_thumbnail_warm(path, dir / "checkpoint.thumb.jpg", false);
    return true;
}

bool server_video_artifacts::thumbnail(const std::string & id, std::string & jpeg) const {
    if (!valid_id(id)) return false;
    std::string error;
    return server_thumbnail(file_for(id), root / id / "thumb.jpg", true, jpeg, error);
}

bool server_video_artifacts::checkpoint_thumbnail(const std::string & id, std::string & jpeg) const {
    if (!valid_id(id)) return false;
    std::string error;
    return server_thumbnail(root / id / "checkpoint.png", root / id / "checkpoint.thumb.jpg", false, jpeg, error);
}

std::string server_video_artifacts::video_version(const std::string & id) const {
    if (!valid_id(id)) return std::string();
    std::error_code ec;
    const auto t = std::filesystem::last_write_time(file_for(id), ec);
    if (ec) return std::string();
    const auto size = std::filesystem::file_size(file_for(id), ec);
    return std::to_string((long long) t.time_since_epoch().count()) + "-" + std::to_string(ec ? 0 : (long long) size);
}

// Concatenate clips with the ffmpeg concat demuxer and stream copy: no
// re-encode, so joining N segments costs a remux, not N decodes. All inputs
// come from this store, and the list file lives under the output's own
// directory so concurrent concats cannot race on a shared temp name.
bool server_video_artifacts::concat(const std::vector<std::string> & segment_ids, const std::string & out_id, std::string & error) const {
    error.clear();
    if (segment_ids.empty()) { error = "no segments to concatenate"; return false; }
    if (!valid_id(out_id)) { error = "invalid output id"; return false; }
    for (const auto & sid : segment_ids) if (!valid_id(sid) || bytes(sid) < 0) { error = "missing segment " + sid; return false; }
    const auto out_dir = root / out_id;
    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    if (ec) { error = "cannot create output directory"; return false; }
    const auto list_path = out_dir / "concat.txt";
    {
        std::ofstream list(list_path, std::ios::trunc);
        if (!list) { error = "cannot write concat list"; return false; }
        for (const auto & sid : segment_ids) {
            std::string s = (root / sid / "video.mp4").string();
            std::string q;
            for (const char c : s) q += (c == 0x27) ? std::string("'") + "\\'" + "'" : std::string(1, c);
            list << "file '" << q << "'\n";
        }
    }
    const auto out_path = out_dir / "video.mp4";
    const auto tmp_path = out_dir / "video.mp4.part";
    std::filesystem::remove(tmp_path, ec);
    // .part has no container mapping, so force mp4 explicitly.
    const std::string cmd = "ffmpeg -hide_banner -loglevel error -y -f concat -safe 0 -i '" + list_path.string() + "' -c copy -movflags +faststart -f mp4 '" + tmp_path.string() + "' 2>&1";
#ifdef _WIN32
    FILE * pipe = _popen(cmd.c_str(), "r");
#else
    FILE * pipe = popen(cmd.c_str(), "r");
#endif
    if (!pipe) { error = "cannot run ffmpeg"; return false; }
    std::string ffmpeg_out;
    char buf[512];
    while (fgets(buf, sizeof(buf), pipe)) ffmpeg_out += buf;
#ifdef _WIN32
    const int rc = _pclose(pipe);
#else
    const int rc = pclose(pipe);
#endif
    if (rc != 0) { error = "ffmpeg concat failed: " + ffmpeg_out.substr(0, 400); return false; }
    std::filesystem::rename(tmp_path, out_path, ec);
    if (ec) { error = "cannot finalize concatenated mp4"; return false; }
    server_thumbnail_warm(out_path, out_dir / "thumb.jpg", true);
    return true;
}

bool server_video_artifacts::read_png(const std::string & id, std::string & bytes) const {
    if (!valid_id(id)) return false;
    std::lock_guard<std::mutex> lock(mutex);
    std::ifstream in(root / id / "checkpoint.png", std::ios::binary);
    if (!in) return false;
    bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return !bytes.empty();
}

// FNV-1a over the stored bytes. Not cryptographic -- this is a cache key, not a
// signature; it only has to change whenever the file does.
std::string server_video_artifacts::png_version(const std::string & id) const {
    // Modification time and size, not a hash of the bytes: the pipeline page
    // polls every 1.5 s and each poll re-stamps every checkpoint, so hashing
    // meant reading 45 PNGs per poll. A rewrite changes the mtime, which is
    // all the immutable-cache claim needs.
    if (!valid_id(id)) return std::string();
    std::error_code ec;
    const auto path = root / id / "checkpoint.png";
    const auto t = std::filesystem::last_write_time(path, ec);
    if (ec) return std::string();
    const auto size = std::filesystem::file_size(path, ec);
    if (ec || size == 0) return std::string();
    char buf[48];
    snprintf(buf, sizeof(buf), "%llx%llx", (unsigned long long) t.time_since_epoch().count(), (unsigned long long) size);
    return buf;
}

bool server_video_artifacts::read(const std::string & id, std::string & bytes) const {
    if (!valid_id(id)) return false;
    std::lock_guard<std::mutex> lock(mutex);
    std::ifstream in(file_for(id), std::ios::binary);
    if (!in) return false;
    bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return !bytes.empty();
}

int64_t server_video_artifacts::bytes(const std::string & id) const {
    if (!valid_id(id)) return -1;
    std::lock_guard<std::mutex> lock(mutex);
    std::error_code ec;
    const auto size = std::filesystem::file_size(file_for(id), ec);
    if (ec) return -1;
    return (int64_t) size;
}

bool server_video_artifacts::remove(const std::string & id) {
    if (!valid_id(id)) return false;
    std::lock_guard<std::mutex> lock(mutex);
    std::error_code ec;
    const bool had = std::filesystem::exists(file_for(id), ec);
    std::filesystem::remove_all(root / id, ec);
    return had && !ec;
}

int server_video_artifacts::remove_all() {
    std::lock_guard<std::mutex> lock(mutex);
    std::error_code ec;
    int n = 0;
    for (const auto & entry : std::filesystem::directory_iterator(root, ec)) {
        if (ec) break;
        if (!entry.is_directory()) continue;
        std::error_code one;
        if (std::filesystem::exists(entry.path() / "video.mp4", one) && !one) n++;
        std::filesystem::remove_all(entry.path(), one);
    }
    return n;
}
