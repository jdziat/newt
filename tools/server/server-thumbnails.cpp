#include "server-thumbnails.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <mutex>
#include <system_error>

namespace fs = std::filesystem;

namespace {

// One ffmpeg at a time: a page that asks for sixteen thumbnails at once would
// otherwise start sixteen decoders on the render host.
std::mutex g_thumb_mutex;

std::string shell_quote(const std::string & s) {
    std::string q = "'";
    for (const char c : s) q += (c == '\'') ? std::string("'\\''") : std::string(1, c);
    return q + "'";
}

bool fresh(const fs::path & source, const fs::path & cache) {
    std::error_code ec1, ec2;
    const auto s = fs::last_write_time(source, ec1);
    const auto c = fs::last_write_time(cache, ec2);
    return !ec1 && !ec2 && c >= s && fs::file_size(cache, ec2) > 0 && !ec2;
}

bool build(const fs::path & source, const fs::path & cache, bool video, std::string & error) {
    std::error_code ec;
    if (!fs::is_regular_file(source, ec)) { error = "source missing"; return false; }
    fs::create_directories(cache.parent_path(), ec);
    const fs::path tmp = cache.parent_path() /
        (cache.filename().string() + ".part-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".jpg");
    // The comma inside min() must be escaped for ffmpeg's filter parser (an
    // unescaped one splits the chain: "No such filter: 'iw):-2'"), and the
    // whole filter shell-quoted so the backslash survives the shell.
    const std::string scale = shell_quote("scale=min(" + std::to_string(SERVER_THUMBNAIL_WIDTH) + "\\,iw):-2");
    auto run = [&](const std::string & seek) {
        const std::string cmd = "ffmpeg -hide_banner -loglevel error -y " + seek + "-i " + shell_quote(source.string()) +
            " -frames:v 1 -vf " + scale + " -q:v 5 " + shell_quote(tmp.string()) + " 2>/dev/null";
        return std::system(cmd.c_str()) == 0 && fs::is_regular_file(tmp, ec) && fs::file_size(tmp, ec) > 0;
    };
    // A video thumbnail comes from half a second in, past the first frame
    // (which on an image-conditioned clip is the conditioning still, and on
    // a fresh one often a fade); a clip too short for that falls back to 0.
    bool ok = video ? (run("-ss 0.5 ") || run("")) : run("");
    if (!ok) {
        fs::remove(tmp, ec);
        error = "ffmpeg could not extract a thumbnail";
        return false;
    }
    fs::rename(tmp, cache, ec);
    if (ec) { fs::remove(tmp, ec); error = "cannot finalize thumbnail"; return false; }
    return true;
}

} // namespace

bool server_thumbnail(const fs::path & source, const fs::path & cache, bool video,
                      std::string & jpeg, std::string & error) {
    jpeg.clear();
    error.clear();
    try {
        std::lock_guard<std::mutex> lock(g_thumb_mutex);
        if (!fresh(source, cache) && !build(source, cache, video, error)) return false;
        std::ifstream in(cache, std::ios::binary);
        jpeg.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        if (jpeg.empty()) { error = "empty thumbnail"; return false; }
        return true;
    } catch (const std::exception & e) {
        error = e.what();
        return false;
    }
}

void server_thumbnail_warm(const fs::path & source, const fs::path & cache, bool video) {
    try {
        std::lock_guard<std::mutex> lock(g_thumb_mutex);
        std::string error;
        if (!fresh(source, cache)) (void) build(source, cache, video, error);
    } catch (...) {
    }
}
