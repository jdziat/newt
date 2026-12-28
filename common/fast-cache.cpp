#include "fast-cache.h"

#include "log.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <regex>
#include <sstream>
#include <thread>

#if defined(__linux__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#endif

#if defined(__linux__)
#include <sys/vfs.h>
#endif

namespace fs = std::filesystem;
using json   = nlohmann::json;

namespace {

int64_t now_unix_sec() {
    return std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
}

std::string trim_ascii(std::string s) {
    auto not_space = [](unsigned char c) { return !std::isspace(c); };
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_space));
    s.erase(std::find_if(s.rbegin(), s.rend(), not_space).base(), s.end());
    return s;
}

std::string read_small_file(const fs::path & p) {
    std::ifstream f(p);
    if (!f.is_open()) {
        return {};
    }
    std::string line;
    std::getline(f, line);
    return trim_ascii(line);
}

uint64_t fnv1a_64(const std::string & s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

std::string hex_hash_64(const std::string & s) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long) fnv1a_64(s));
    return std::string(buf);
}

bool env_truthy(const char * name) {
    const char * v = std::getenv(name);
    if (!v || v[0] == '\0') {
        return false;
    }
    return std::strcmp(v, "1") == 0 ||
           std::strcmp(v, "true") == 0 ||
           std::strcmp(v, "TRUE") == 0 ||
           std::strcmp(v, "yes") == 0 ||
           std::strcmp(v, "on") == 0;
}

bool is_writable_dir(const std::string & dir) {
#if defined(__linux__) || defined(__APPLE__)
    std::error_code ec;
    if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) {
        return false;
    }
    if (::access(dir.c_str(), W_OK | X_OK) != 0) {
        return false;
    }
    return true;
#else
    std::error_code ec;
    return fs::exists(dir, ec) && fs::is_directory(dir, ec);
#endif
}

bool query_fs_space(const std::string & dir, uint64_t & out_total, uint64_t & out_free) {
    out_total = 0;
    out_free  = 0;
#if defined(__linux__) || defined(__APPLE__)
    struct statvfs st{};
    if (::statvfs(dir.c_str(), &st) != 0) {
        return false;
    }
    const uint64_t frsize = st.f_frsize ? (uint64_t) st.f_frsize : (uint64_t) st.f_bsize;
    out_total = (uint64_t) st.f_blocks * frsize;
    out_free  = (uint64_t) st.f_bavail * frsize;
    return true;
#else
    std::error_code ec;
    auto si = fs::space(dir, ec);
    if (ec) {
        return false;
    }
    out_total = si.capacity;
    out_free  = si.available;
    return true;
#endif
}

bool stat_file_meta(const std::string & path, int64_t & out_size, int64_t & out_mtime) {
#if defined(__linux__) || defined(__APPLE__)
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
        return false;
    }
    out_size  = (int64_t) st.st_size;
    out_mtime = (int64_t) st.st_mtime;
    return true;
#else
    std::error_code ec;
    if (!fs::is_regular_file(path, ec)) {
        return false;
    }
    out_size  = (int64_t) fs::file_size(path, ec);
    if (ec) return false;
    auto ftime = fs::last_write_time(path, ec);
    out_mtime  = ec ? 0 : (int64_t) ftime.time_since_epoch().count();
    return true;
#endif
}

bool is_network_fs_type(const std::string & fstype) {
    return fstype == "nfs" || fstype == "nfs4" ||
           fstype == "cifs" || fstype == "smb3" || fstype == "smbfs" ||
           fstype == "fuse.sshfs" || fstype == "fuse.rclone" || fstype == "fuse.s3fs" ||
           fstype == "9p" || fstype == "ceph" || fstype == "glusterfs" ||
           fstype == "lustre" || fstype == "virtiofs";
}

bool is_virtual_fs_type(const std::string & fstype) {
    return fstype == "proc" || fstype == "sysfs" || fstype == "tmpfs" ||
           fstype == "devtmpfs" || fstype == "devpts" || fstype == "cgroup" ||
           fstype == "cgroup2" || fstype == "pstore" || fstype == "securityfs" ||
           fstype == "debugfs" || fstype == "tracefs" || fstype == "configfs" ||
           fstype == "fusectl" || fstype == "mqueue" || fstype == "hugetlbfs" ||
           fstype == "autofs" || fstype == "efivarfs" || fstype == "squashfs" ||
           fstype == "overlay" || fstype == "nsfs" || fstype == "ramfs" ||
           fstype == "rpc_pipefs" || fstype == "binfmt_misc" || fstype == "bpf";
}

#if defined(__linux__)
std::string unescape_proc_mount_path(const std::string & raw) {
    std::string out;
    out.reserve(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '\\' && i + 3 < raw.size() &&
            raw[i + 1] >= '0' && raw[i + 1] <= '7' &&
            raw[i + 2] >= '0' && raw[i + 2] <= '7' &&
            raw[i + 3] >= '0' && raw[i + 3] <= '7') {
            int val = (raw[i + 1] - '0') * 64 + (raw[i + 2] - '0') * 8 + (raw[i + 3] - '0');
            out.push_back(static_cast<char>(val));
            i += 3;
        } else {
            out.push_back(raw[i]);
        }
    }
    return out;
}

std::string resolve_base_block_device(const std::string & dev_path) {
    if (dev_path.rfind("/dev/", 0) != 0) {
        return {};
    }
    std::error_code ec;
    fs::path resolved = fs::canonical(dev_path, ec);
    std::string name  = (ec ? fs::path(dev_path) : resolved).filename().string();

    // Strip partition suffix: nvme0n1p1 -> nvme0n1, mmcblk0p1 -> mmcblk0, sda1 -> sda
    if (name.rfind("nvme", 0) == 0 || name.rfind("mmcblk", 0) == 0) {
        const size_t ppos = name.rfind('p');
        if (ppos != std::string::npos && ppos + 1 < name.size() &&
            std::all_of(name.begin() + ppos + 1, name.end(), [](unsigned char c) { return std::isdigit(c); })) {
            name.resize(ppos);
        }
    } else {
        while (!name.empty() && std::isdigit(static_cast<unsigned char>(name.back()))) {
            name.pop_back();
        }
    }
    return name;
}

void classify_linux_block_device(
        const std::string & dev_path,
        const std::string & mount_point,
        std::string &       out_transport,
        std::string &       out_model,
        bool &              out_removable,
        bool &              out_external) {
    out_transport = "local";
    out_model.clear();
    out_removable = false;
    out_external  = false;

    const std::string base = resolve_base_block_device(dev_path);
    if (base.empty()) {
        return;
    }

    const fs::path sys_blk = fs::path("/sys/block") / base;
    std::error_code ec;
    if (!fs::exists(sys_blk, ec)) {
        return;
    }

    const std::string rem = read_small_file(sys_blk / "removable");
    out_removable = (rem == "1");
    out_model     = read_small_file(sys_blk / "device" / "model");

    fs::path dev_real = fs::canonical(sys_blk / "device", ec);
    const std::string dev_str = ec ? std::string() : dev_real.string();

    const bool has_usb = (dev_str.find("/usb") != std::string::npos);
    const bool has_tb  = (dev_str.find("/thunderbolt") != std::string::npos);
    const bool is_nvme = (base.rfind("nvme", 0) == 0);

    // Check PCIe hotplug / external flag for USB4/Thunderbolt-tunneled NVMe enclosures.
    bool pcie_external = false;
    if (is_nvme && !dev_str.empty()) {
        fs::path cur = dev_real;
        for (int depth = 0; depth < 6 && cur.has_parent_path(); ++depth) {
            const std::string ext = read_small_file(cur / "external_facing");
            if (ext == "1") {
                pcie_external = true;
                break;
            }
            const std::string rem_attr = read_small_file(cur / "removable");
            if (rem_attr == "removable") {
                pcie_external = true;
                break;
            }
            cur = cur.parent_path();
        }
    }

    if (has_tb || pcie_external) {
        out_transport = "usb4";
        out_external  = true;
    } else if (has_usb) {
        out_transport = is_nvme ? "usb4" : "usb";
        out_external  = true;
    } else if (is_nvme) {
        out_transport = "nvme";
    } else if (base.rfind("sd", 0) == 0) {
        out_transport = "sata";
    }

    if (out_removable) {
        out_external = true;
    }

    // Common external mount prefixes (/media, /run/media, /mnt) on non-root non-home devices
    if (!out_external &&
        (mount_point.rfind("/media/", 0) == 0 ||
         mount_point.rfind("/run/media/", 0) == 0 ||
         mount_point.rfind("/mnt/", 0) == 0)) {
        out_external = true;
    }
}
#endif

// Detect split GGUF paths of the form "<prefix>-00001-of-00004.gguf".
// Returns all sibling paths if matched and all exist, else just {source_path}.
std::vector<std::string> collect_split_gguf_parts(const std::string & source_path) {
    static const std::regex split_re(R"(^(.*)-(\d{5})-of-(\d{5})\.gguf$)");
    std::smatch m;
    if (!std::regex_match(source_path, m, split_re)) {
        return { source_path };
    }
    const std::string prefix  = m[1].str();
    const int         n_total = std::atoi(m[3].str().c_str());
    if (n_total <= 1 || n_total > 256) {
        return { source_path };
    }
    std::vector<std::string> parts;
    parts.reserve((size_t) n_total);
    std::error_code ec;
    for (int i = 1; i <= n_total; ++i) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "-%05d-of-%05d.gguf", i, n_total);
        const std::string candidate = prefix + buf;
        if (!fs::is_regular_file(candidate, ec)) {
            return { source_path };
        }
        parts.push_back(candidate);
    }
    return parts;
}

bool copy_file_atomic(const std::string & src, const std::string & dst, int64_t expected_size) {
    std::error_code ec;
    fs::create_directories(fs::path(dst).parent_path(), ec);
    if (ec) {
        return false;
    }

    const std::string part = dst + ".part." + std::to_string((unsigned long long) std::hash<std::thread::id>{}(std::this_thread::get_id()));

    std::ifstream in(src, std::ios::binary);
    if (!in.is_open()) {
        return false;
    }

#if defined(__linux__) || defined(__APPLE__)
    int out_fd = ::open(part.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (out_fd < 0) {
        return false;
    }
    std::vector<char> buf(4 * 1024 * 1024);
    int64_t total_written = 0;
    bool ok = true;
    while (in) {
        in.read(buf.data(), (std::streamsize) buf.size());
        std::streamsize got = in.gcount();
        if (got <= 0) {
            break;
        }
        size_t off = 0;
        while (off < (size_t) got) {
            ssize_t w = ::write(out_fd, buf.data() + off, (size_t) got - off);
            if (w < 0) {
                if (errno == EINTR) continue;
                ok = false;
                break;
            }
            off += (size_t) w;
            total_written += (int64_t) w;
        }
        if (!ok) {
            break;
        }
    }
    if (ok && expected_size > 0 && total_written != expected_size) {
        ok = false;
    }
    if (ok && ::fsync(out_fd) != 0) {
        ok = false;
    }
    ::close(out_fd);
    if (!ok) {
        ::unlink(part.c_str());
        return false;
    }
    if (::rename(part.c_str(), dst.c_str()) != 0) {
        ::unlink(part.c_str());
        return false;
    }
    return true;
#else
    std::ofstream out(part, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        return false;
    }
    std::vector<char> buf(4 * 1024 * 1024);
    int64_t total_written = 0;
    while (in) {
        in.read(buf.data(), (std::streamsize) buf.size());
        std::streamsize got = in.gcount();
        if (got <= 0) break;
        out.write(buf.data(), got);
        if (!out) {
            out.close();
            fs::remove(part, ec);
            return false;
        }
        total_written += (int64_t) got;
    }
    out.flush();
    out.close();
    if (expected_size > 0 && total_written != expected_size) {
        fs::remove(part, ec);
        return false;
    }
    fs::rename(part, dst, ec);
    if (ec) {
        fs::remove(part, ec);
        return false;
    }
    return true;
#endif
}

bool is_path_under_dir(const fs::path & candidate, const fs::path & root) {
    if (candidate.empty() || root.empty()) {
        return false;
    }
    std::error_code ec;
    const fs::path canon_root = fs::weakly_canonical(root, ec);
    if (ec || canon_root.empty()) {
        return false;
    }
    const fs::path canon_cand = fs::weakly_canonical(candidate, ec);
    if (ec || canon_cand.empty() || canon_cand == canon_root) {
        return false;
    }
    auto rit = canon_root.begin();
    auto cit = canon_cand.begin();
    for (; rit != canon_root.end(); ++rit, ++cit) {
        if (cit == canon_cand.end() || *rit != *cit) {
            return false;
        }
    }
    return cit != canon_cand.end();
}

// Safely remove a cached file only if it resolves strictly inside active_dir/models.
// Sets removed=true if a file was deleted; returns true if the file is gone (or outside cache dir).
bool remove_cached_file_safe(const std::string & local_path, const std::string & active_dir, bool & removed, std::error_code & out_ec) {
    removed = false;
    out_ec.clear();
    const fs::path models_root = fs::path(active_dir) / "models";
    if (!is_path_under_dir(local_path, models_root)) {
        LOG_WRN("fast-cache: refusing to remove path outside cache models dir: %s\n", local_path.c_str());
        return false;
    }
    std::error_code sym_ec;
    if (fs::is_symlink(local_path, sym_ec)) {
        LOG_WRN("fast-cache: refusing to remove symlink in cache models dir: %s\n", local_path.c_str());
        return false;
    }
    removed = fs::remove(local_path, out_ec);
    if (removed) {
        return true;
    }
    std::error_code ex_ec;
    return !fs::exists(local_path, ex_ec);
}

} // namespace

llama_fast_cache & llama_fast_cache::global() {
    static llama_fast_cache instance;
    return instance;
}

int64_t llama_fast_cache::gb_to_bytes(double gb) {
    if (!std::isfinite(gb) || gb <= 0.0) {
        return 0;
    }
    constexpr double kGiB   = 1024.0 * 1024.0 * 1024.0;
    constexpr double kMaxGb = static_cast<double>(std::numeric_limits<int64_t>::max() / (1LL << 30));
    if (gb >= kMaxGb) {
        return std::numeric_limits<int64_t>::max();
    }
    return static_cast<int64_t>(gb * kGiB);
}

std::string llama_fast_cache::default_node_config_path() {
    if (const char * p = std::getenv("LLAMA_FAST_CACHE_CONFIG"); p && p[0] != '\0') {
        return std::string(p);
    }
    if (const char * xdg = std::getenv("XDG_CONFIG_HOME"); xdg && xdg[0] != '\0') {
        return (fs::path(xdg) / "llama.cpp" / "fast-cache.json").string();
    }
    if (const char * home = std::getenv("HOME"); home && home[0] != '\0') {
        return (fs::path(home) / ".config" / "llama.cpp" / "fast-cache.json").string();
    }
    return "/tmp/llama-fast-cache.json";
}

bool llama_fast_cache::load_node_config(llama_fast_cache_config & out, std::string * out_path) {
    const std::string path = default_node_config_path();
    if (out_path) {
        *out_path = path;
    }
    std::ifstream f(path);
    if (!f.is_open()) {
        return false;
    }
    try {
        json j;
        f >> j;
        if (!j.is_object()) {
            return false;
        }
        if (j.contains("enabled") && j["enabled"].is_boolean()) {
            out.enabled = j["enabled"].get<bool>();
        }
        if (j.contains("dir") && j["dir"].is_string()) {
            out.dir = j["dir"].get<std::string>();
        }
        if (j.contains("max_bytes") && j["max_bytes"].is_number_integer()) {
            out.max_bytes = std::max<int64_t>(0, j["max_bytes"].get<int64_t>());
        } else if (j.contains("max_gb") && j["max_gb"].is_number()) {
            out.max_bytes = gb_to_bytes(j["max_gb"].get<double>());
        }
        if (j.contains("auto_detect") && j["auto_detect"].is_boolean()) {
            out.auto_detect = j["auto_detect"].get<bool>();
        }
        if (j.contains("stage_nas_models") && j["stage_nas_models"].is_boolean()) {
            out.stage_nas_models = j["stage_nas_models"].get<bool>();
        }
        if (j.contains("prefer_o_direct") && j["prefer_o_direct"].is_boolean()) {
            out.prefer_o_direct = j["prefer_o_direct"].get<bool>();
        }
        return true;
    } catch (const std::exception & e) {
        LOG_WRN("fast-cache: failed to parse node config %s: %s\n", path.c_str(), e.what());
        return false;
    }
}

bool llama_fast_cache::save_node_config(const llama_fast_cache_config & cfg, std::string & err, std::string * out_path) {
    const std::string path = default_node_config_path();
    if (out_path) {
        *out_path = path;
    }
    std::error_code ec;
    fs::create_directories(fs::path(path).parent_path(), ec);
    if (ec) {
        err = "failed to create config directory for " + path + ": " + ec.message();
        return false;
    }

    const json j = {
        {"enabled",          cfg.enabled},
        {"dir",              cfg.dir},
        {"max_bytes",        cfg.max_bytes},
        {"max_gb",           (double) cfg.max_bytes / (1024.0 * 1024.0 * 1024.0)},
        {"auto_detect",      cfg.auto_detect},
        {"stage_nas_models", cfg.stage_nas_models},
        {"prefer_o_direct",  cfg.prefer_o_direct},
    };

    const std::string tmp = path + ".tmp";
    {
        std::ofstream out(tmp, std::ios::trunc);
        if (!out.is_open()) {
            err = "could not write " + tmp;
            return false;
        }
        out << j.dump(2) << "\n";
        out.flush();
        if (!out.good()) {
            err = "failed writing " + tmp;
            out.close();
            fs::remove(tmp, ec);
            return false;
        }
    }
    fs::rename(tmp, path, ec);
    if (ec) {
        err = "could not atomically replace " + path + ": " + ec.message();
        fs::remove(tmp, ec);
        return false;
    }
    return true;
}

llama_fast_cache_config llama_fast_cache::resolve_initial_config(
        const std::string & cli_dir,
        int64_t             cli_max_bytes,
        bool                cli_auto_detect,
        bool                cli_dir_set,
        bool                cli_max_set,
        bool                cli_auto_set) {
    llama_fast_cache_config cfg;
    load_node_config(cfg);

    if (const char * env_dir = std::getenv("LLAMA_FAST_CACHE_DIR"); env_dir && env_dir[0] != '\0') {
        cfg.dir     = env_dir;
        cfg.enabled = true;
    }
    if (const char * env_gb = std::getenv("LLAMA_FAST_CACHE_MAX_GB"); env_gb && env_gb[0] != '\0') {
        const double gb = std::strtod(env_gb, nullptr);
        if (std::isfinite(gb) && gb >= 0.0) {
            cfg.max_bytes = gb_to_bytes(gb);
        }
    }
    if (env_truthy("LLAMA_FAST_CACHE_AUTO_DETECT")) {
        cfg.auto_detect = true;
        cfg.enabled     = true;
    }
    if (const char * env_nas = std::getenv("LLAMA_FAST_CACHE_STAGE_NAS"); env_nas && env_nas[0] != '\0') {
        cfg.stage_nas_models = env_truthy("LLAMA_FAST_CACHE_STAGE_NAS");
    }

    if (cli_dir_set) {
        cfg.dir     = cli_dir;
        cfg.enabled = !cli_dir.empty() || cfg.auto_detect;
    }
    if (cli_max_set) {
        cfg.max_bytes = std::max<int64_t>(0, cli_max_bytes);
    }
    if (cli_auto_set) {
        cfg.auto_detect = cli_auto_detect;
        if (cli_auto_detect) {
            cfg.enabled = true;
        }
    }
    return cfg;
}

bool llama_fast_cache::is_remote_or_slow_path(const std::string & path) {
    if (env_truthy("LLAMA_FAST_CACHE_STAGE_ALL")) {
        return true;
    }
#if defined(__linux__)
    struct statfs sfs{};
    if (::statfs(path.c_str(), &sfs) != 0) {
        // Try parent directory if file isn't accessible yet
        std::string parent = fs::path(path).parent_path().string();
        if (parent.empty() || ::statfs(parent.c_str(), &sfs) != 0) {
            return false;
        }
    }
    const unsigned long ft = static_cast<unsigned long>(sfs.f_type);
    // NFS, SMB, CIFS, SMB2, FUSE, 9P, CEPH, LUSTRE, VBOXSF
    constexpr unsigned long kNFS    = 0x6969UL;
    constexpr unsigned long kSMB    = 0x517BUL;
    constexpr unsigned long kCIFS   = 0xFF534D42UL;
    constexpr unsigned long kSMB2   = 0xFE534D42UL;
    constexpr unsigned long kFUSE   = 0x65735546UL;
    constexpr unsigned long kV9FS   = 0x01021997UL;
    constexpr unsigned long kCEPH   = 0x00C36400UL;
    constexpr unsigned long kLUSTRE = 0x0BD00BD0UL;
    return ft == kNFS || ft == kSMB || ft == kCIFS || ft == kSMB2 ||
           ft == kFUSE || ft == kV9FS || ft == kCEPH || ft == kLUSTRE;
#else
    (void) path;
    return false;
#endif
}

bool llama_fast_cache::probe_o_direct(const std::string & dir, uint32_t * out_align) {
    if (out_align) {
        *out_align = 4096;
    }
#if defined(__linux__) && defined(O_DIRECT)
    if (!is_writable_dir(dir)) {
        return false;
    }
    constexpr size_t kAlign = 4096;
    void * buf = nullptr;
    if (::posix_memalign(&buf, kAlign, kAlign) != 0 || !buf) {
        return false;
    }
    std::memset(buf, 0x5A, kAlign);

    const std::string probe_path = (fs::path(dir) / (".llama_odirect_probe_" +
            std::to_string((unsigned long long) ::getpid()) + "_" +
            std::to_string((unsigned long long) std::hash<std::thread::id>{}(std::this_thread::get_id())))).string();

    int fd = ::open(probe_path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_DIRECT, 0600);
    if (fd < 0) {
        std::free(buf);
        return false;
    }

    bool ok = false;
    if (::pwrite(fd, buf, kAlign, 0) == (ssize_t) kAlign) {
        std::memset(buf, 0, kAlign);
        if (::pread(fd, buf, kAlign, 0) == (ssize_t) kAlign) {
            ok = (static_cast<unsigned char *>(buf)[0] == 0x5A);
        }
    }
    ::close(fd);
    ::unlink(probe_path.c_str());
    std::free(buf);
    return ok;
#else
    (void) dir;
    return false;
#endif
}

std::vector<llama_fast_cache_mount> llama_fast_cache::discover_mounts(bool include_all_local) {
    std::vector<llama_fast_cache_mount> result;
#if defined(__linux__)
    std::ifstream f("/proc/mounts");
    if (!f.is_open()) {
        return result;
    }
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream iss(line);
        std::string dev, mp_raw, fstype, opts;
        if (!(iss >> dev >> mp_raw >> fstype >> opts)) {
            continue;
        }
        if (is_virtual_fs_type(fstype) || is_network_fs_type(fstype)) {
            continue;
        }
        if (dev.rfind("/dev/", 0) != 0) {
            continue;
        }
        const std::string mp = unescape_proc_mount_path(mp_raw);
        if (mp == "/boot" || mp == "/boot/efi" || mp.rfind("/snap/", 0) == 0) {
            continue;
        }

        llama_fast_cache_mount m;
        m.device      = dev;
        m.mount_point = mp;
        m.fs_type     = fstype;
        classify_linux_block_device(dev, mp, m.transport, m.model, m.removable, m.external);

        // Skip root / home / var unless caller asked for all local mounts
        if (!include_all_local && !m.external) {
            continue;
        }

        query_fs_space(mp, m.total_bytes, m.free_bytes);
        m.writable = is_writable_dir(mp);
        if (m.writable) {
            m.o_direct_ok = probe_o_direct(mp, nullptr);
        }
        result.push_back(std::move(m));
    }

    // Prefer writable external USB4/USB/NVMe drives with highest free capacity first
    std::sort(result.begin(), result.end(), [](const auto & a, const auto & b) {
        auto score = [](const llama_fast_cache_mount & x) -> int {
            int s = 0;
            if (x.writable)              s += 100;
            if (x.external)              s += 50;
            if (x.transport == "usb4")   s += 30;
            else if (x.transport == "nvme") s += 25;
            else if (x.transport == "usb")  s += 15;
            if (x.o_direct_ok)           s += 10;
            return s;
        };
        const int sa = score(a);
        const int sb = score(b);
        if (sa != sb) return sa > sb;
        return a.free_bytes > b.free_bytes;
    });
#else
    (void) include_all_local;
#endif
    return result;
}

bool llama_fast_cache::check_dir_online_locked(const std::string & dir, std::string & reason) const {
    if (dir.empty()) {
        reason = "no fast-cache directory configured";
        return false;
    }
    if (!is_writable_dir(dir)) {
        reason = "directory '" + dir + "' is missing or not writable (drive unplugged?)";
        return false;
    }
    if (is_remote_or_slow_path(dir)) {
        reason = "directory '" + dir + "' is on a remote/network filesystem";
        return false;
    }
    reason.clear();
    return true;
}

void llama_fast_cache::configure(const llama_fast_cache_config & cfg) {
    std::lock_guard<std::mutex> lk(mtx_);
    ++config_gen_;
    cfg_             = cfg;
    config_path_     = default_node_config_path();
    active_dir_.clear();
    fallback_reason_.clear();
    transport_.clear();
    online_          = false;
    auto_detected_   = false;
    o_direct_ok_     = false;
    o_direct_align_  = 4096;
    entries_.clear();

    if (!cfg_.enabled && cfg_.dir.empty() && !cfg_.auto_detect) {
        fallback_reason_ = "fast cache disabled";
        return;
    }

    std::string chosen_dir = cfg_.dir;
    if (chosen_dir.empty() && cfg_.auto_detect) {
        auto mounts = discover_mounts(/* include_all_local = */ false);
        for (const auto & m : mounts) {
            if (m.writable && m.free_bytes >= (4ULL << 30)) {
                chosen_dir     = (fs::path(m.mount_point) / "llama-fast-cache").string();
                transport_     = m.transport;
                auto_detected_ = true;
                break;
            }
        }
        if (chosen_dir.empty()) {
            fallback_reason_ = "auto-detect enabled, but no writable external USB4/NVMe drive with >= 4 GiB free was found";
            LOG_WRN("fast-cache: %s; falling back gracefully\n", fallback_reason_.c_str());
            return;
        }
    }

    if (!chosen_dir.empty()) {
        std::error_code mk_ec;
        if (!fs::exists(chosen_dir, mk_ec)) {
            const fs::path p(chosen_dir);
            const fs::path parent = p.parent_path();
            if (!parent.empty() && is_writable_dir(parent.string()) && !is_remote_or_slow_path(parent.string())) {
                fs::create_directories(p, mk_ec);
            }
        }
    }

    if (!check_dir_online_locked(chosen_dir, fallback_reason_)) {
        LOG_WRN("fast-cache: %s; falling back gracefully\n", fallback_reason_.c_str());
        return;
    }

    std::error_code ec;
    fs::create_directories(fs::path(chosen_dir) / "models", ec);
    fs::create_directories(fs::path(chosen_dir) / "s3", ec);
    fs::create_directories(fs::path(chosen_dir) / "hkv-l4", ec);

    active_dir_ = chosen_dir;
    online_     = true;

    if (transport_.empty()) {
        auto mounts = discover_mounts(/* include_all_local = */ true);
        size_t best_len = 0;
        for (const auto & m : mounts) {
            if (active_dir_.rfind(m.mount_point, 0) == 0 && m.mount_point.size() > best_len) {
                best_len   = m.mount_point.size();
                transport_ = m.transport;
            }
        }
        if (transport_.empty()) {
            transport_ = "local";
        }
    }

    if (cfg_.prefer_o_direct) {
        o_direct_ok_ = probe_o_direct(active_dir_, &o_direct_align_);
    }

    uint64_t fs_total = 0, fs_free = 0;
    query_fs_space(active_dir_, fs_total, fs_free);
    if (cfg_.max_bytes > 0) {
        effective_max_bytes_ = cfg_.max_bytes;
    } else if (fs_total > 0) {
        const uint64_t eighty_pct = (fs_total * 80ULL) / 100ULL;
        const uint64_t default_cap = 256ULL << 30;
        effective_max_bytes_ = (int64_t) std::min(eighty_pct, default_cap);
    } else {
        effective_max_bytes_ = (int64_t) (64ULL << 30);
    }

    load_manifest_locked();
    LOG_INF("fast-cache: ONLINE at %s (transport=%s, cap=%.1f GiB, O_DIRECT=%s, entries=%zu)\n",
            active_dir_.c_str(),
            transport_.c_str(),
            (double) effective_max_bytes_ / (1024.0 * 1024.0 * 1024.0),
            o_direct_ok_ ? "yes" : "no",
            entries_.size());
}

llama_fast_cache_config llama_fast_cache::get_config() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return cfg_;
}

llama_fast_cache_status llama_fast_cache::get_status() const {
    std::lock_guard<std::mutex> lk(mtx_);
    llama_fast_cache_status st;
    st.configured     = cfg_.enabled || !cfg_.dir.empty() || cfg_.auto_detect;
    st.config_path    = config_path_.empty() ? default_node_config_path() : config_path_;
    st.active_dir     = active_dir_;
    st.auto_detected  = auto_detected_;
    st.transport      = transport_;
    st.o_direct_align = o_direct_align_;
    st.max_bytes      = effective_max_bytes_;
    st.hits           = hits_;
    st.misses         = misses_;
    st.bytes_staged   = bytes_staged_;
    st.evictions      = evictions_;
    st.entries        = entries_;

    if (online_ && !active_dir_.empty()) {
        std::string reason;
        if (check_dir_online_locked(active_dir_, reason)) {
            st.online      = true;
            st.o_direct_ok = o_direct_ok_;
            query_fs_space(active_dir_, st.fs_total_bytes, st.fs_free_bytes);
            st.used_bytes  = used_bytes_locked();
        } else {
            st.online            = false;
            st.degraded_fallback = true;
            st.fallback_reason   = reason;
        }
    } else {
        st.online            = false;
        st.degraded_fallback = st.configured;
        st.fallback_reason   = fallback_reason_;
    }
    return st;
}

int64_t llama_fast_cache::used_bytes_locked() const {
    int64_t sum = 0;
    for (const auto & e : entries_) {
        sum += e.size_bytes;
    }
    return sum;
}

void llama_fast_cache::load_manifest_locked() {
    entries_.clear();
    if (active_dir_.empty()) {
        return;
    }
    const fs::path mpath = fs::path(active_dir_) / "manifest.json";
    std::ifstream f(mpath);
    if (!f.is_open()) {
        return;
    }
    try {
        json j;
        f >> j;
        if (!j.is_object() || !j.contains("entries") || !j["entries"].is_array()) {
            return;
        }
        std::error_code ec;
        const fs::path models_root = fs::path(active_dir_) / "models";
        for (const auto & item : j["entries"]) {
            if (!item.is_object()) continue;
            llama_fast_cache_entry e;
            e.key            = item.value("key", std::string());
            e.source_path    = item.value("source_path", std::string());
            e.local_path     = item.value("local_path", std::string());
            e.size_bytes     = item.value("size_bytes", (int64_t) 0);
            e.source_mtime   = item.value("source_mtime", (int64_t) 0);
            e.last_access_ts = item.value("last_access_ts", (int64_t) 0);
            e.kind           = item.value("kind", std::string("model"));
            if (!e.key.empty() && !e.local_path.empty() &&
                is_path_under_dir(e.local_path, models_root) &&
                !fs::is_symlink(e.local_path, ec) &&
                fs::is_regular_file(e.local_path, ec)) {
                entries_.push_back(std::move(e));
            }
        }
    } catch (const std::exception & e) {
        LOG_WRN("fast-cache: manifest parse error (%s); starting clean\n", e.what());
        entries_.clear();
    }
}

void llama_fast_cache::save_manifest_locked() const {
    if (active_dir_.empty()) {
        return;
    }
    json arr = json::array();
    for (const auto & e : entries_) {
        arr.push_back({
            {"key",            e.key},
            {"source_path",    e.source_path},
            {"local_path",     e.local_path},
            {"size_bytes",     e.size_bytes},
            {"source_mtime",   e.source_mtime},
            {"last_access_ts", e.last_access_ts},
            {"kind",           e.kind},
        });
    }
    const json doc = { {"version", 1}, {"entries", arr} };
    const fs::path mpath = fs::path(active_dir_) / "manifest.json";
    const fs::path tmp   = fs::path(active_dir_) / "manifest.json.tmp";
    std::error_code ec;
    {
        std::ofstream out(tmp, std::ios::trunc);
        if (!out.is_open()) {
            return;
        }
        out << doc.dump(2) << "\n";
        out.flush();
        if (!out.good()) {
            out.close();
            fs::remove(tmp, ec);
            return;
        }
    }
    fs::rename(tmp, mpath, ec);
    if (ec) {
        fs::remove(tmp, ec);
    }
}

bool llama_fast_cache::evict_lru_locked(int64_t bytes_needed, const std::string & protect_prefix) {
    if (effective_max_bytes_ > 0 && bytes_needed > effective_max_bytes_) {
        return false;
    }

    auto has_room = [&]() -> bool {
        const int64_t used = used_bytes_locked() + inflight_bytes_;
        if (effective_max_bytes_ > 0 && used + bytes_needed > effective_max_bytes_) {
            return false;
        }
        uint64_t fs_total = 0, fs_free = 0;
        if (query_fs_space(active_dir_, fs_total, fs_free)) {
            // Keep at least 1 GiB safety headroom on the drive
            const uint64_t headroom = 1ULL << 30;
            if ((uint64_t) (inflight_bytes_ + bytes_needed) + headroom > fs_free) {
                return false;
            }
        }
        return true;
    };

    if (has_room()) {
        return true;
    }

    std::sort(entries_.begin(), entries_.end(), [](const auto & a, const auto & b) {
        return a.last_access_ts < b.last_access_ts;
    });

    std::error_code ec;
    size_t idx = 0;
    while (idx < entries_.size() && !has_room()) {
        const auto victim = entries_[idx];
        if (!protect_prefix.empty() && victim.local_path.rfind(protect_prefix, 0) == 0) {
            ++idx;
            continue;
        }
        bool removed = false;
        if (remove_cached_file_safe(victim.local_path, active_dir_, removed, ec)) {
            entries_.erase(entries_.begin() + (ptrdiff_t) idx);
            if (removed) {
                ++evictions_;
                LOG_INF("fast-cache: evicted LRU entry %s (%.2f GiB)\n",
                        victim.local_path.c_str(),
                        (double) victim.size_bytes / (1024.0 * 1024.0 * 1024.0));
            }
        } else {
            LOG_WRN("fast-cache: failed to remove LRU entry %s: %s\n",
                    victim.local_path.c_str(), ec.message().c_str());
            ++idx;
        }
    }
    save_manifest_locked();
    return has_room();
}

std::string llama_fast_cache::stage_single_locked(
        std::unique_lock<std::mutex> & lk,
        const std::string & source_path,
        const std::string & kind,
        const std::string & rel_subdir,
        const std::string & protect_prefix,
        int64_t             src_size,
        int64_t             src_mtime,
        bool                update_stats) {
    const std::string key = hex_hash_64(source_path);
    const fs::path src_p(source_path);
    const fs::path dst_p = rel_subdir.empty()
            ? (fs::path(active_dir_) / "models" / (key + "_" + src_p.filename().string()))
            : (fs::path(active_dir_) / "models" / rel_subdir / src_p.filename());
    const std::string dst_str = dst_p.string();

    for (auto & e : entries_) {
        if (e.key == key && e.source_path == source_path) {
            int64_t loc_sz = 0, loc_mt = 0;
            if (e.size_bytes == src_size && e.source_mtime == src_mtime &&
                stat_file_meta(e.local_path, loc_sz, loc_mt) && loc_sz == src_size) {
                e.last_access_ts = now_unix_sec();
                if (update_stats) {
                    ++hits_;
                }
                save_manifest_locked();
                return e.local_path;
            }
            // Stale entry: remove old file and erase record
            std::error_code ec;
            bool removed = false;
            remove_cached_file_safe(e.local_path, active_dir_, removed, ec);
            entries_.erase(entries_.begin() + (&e - entries_.data()));
            break;
        }
    }

    if (!evict_lru_locked(src_size, protect_prefix)) {
        LOG_WRN("fast-cache: insufficient space for %s (%.2f GiB); using source directly\n",
                source_path.c_str(), (double) src_size / (1024.0 * 1024.0 * 1024.0));
        return source_path;
    }

    // Perform the potentially multi-GB copy outside mtx_ so status queries never stall
    // while a large NAS GGUF is being staged onto the external USB4/NVMe drive.
    const uint64_t cfg_gen = config_gen_;
    const std::string orig_active_dir = active_dir_;
    inflight_bytes_ += src_size;
    bool copied = false;
    {
        struct inflight_guard {
            std::unique_lock<std::mutex> & lk;
            int64_t & inflight;
            int64_t   bytes;
            ~inflight_guard() {
                if (!lk.owns_lock()) {
                    lk.lock();
                }
                inflight = std::max<int64_t>(0, inflight - bytes);
            }
        } guard{lk, inflight_bytes_, src_size};
        lk.unlock();
        copied = copy_file_atomic(source_path, dst_str, src_size);
    }

    if (!copied) {
        LOG_WRN("fast-cache: failed staging %s -> %s; falling back to source\n",
                source_path.c_str(), dst_str.c_str());
        return source_path;
    }

    // Re-check that the drive wasn't reconfigured or unplugged while copying
    std::string reason;
    if (config_gen_ != cfg_gen || !online_ || !check_dir_online_locked(active_dir_, reason)) {
        std::error_code rm_ec;
        bool rm_ok = false;
        remove_cached_file_safe(dst_str, orig_active_dir, rm_ok, rm_ec);
        return source_path;
    }

    const int64_t ts = now_unix_sec();
    bool updated_existing = false;
    for (auto & existing : entries_) {
        if (existing.key == key && existing.source_path == source_path) {
            existing.local_path     = dst_str;
            existing.size_bytes     = src_size;
            existing.source_mtime   = src_mtime;
            existing.last_access_ts = ts;
            existing.kind           = kind;
            updated_existing        = true;
            break;
        }
    }
    if (!updated_existing) {
        llama_fast_cache_entry e;
        e.key            = key;
        e.source_path    = source_path;
        e.local_path     = dst_str;
        e.size_bytes     = src_size;
        e.source_mtime   = src_mtime;
        e.last_access_ts = ts;
        e.kind           = kind;
        entries_.push_back(std::move(e));
    }
    if (update_stats) {
        ++misses_;
    }
    bytes_staged_ += (uint64_t) src_size;
    save_manifest_locked();
    return dst_str;
}

std::string llama_fast_cache::stage_file(
        const std::string & source_path,
        const std::string & kind,
        bool                force_stage) {
    if (source_path.empty()) {
        return source_path;
    }

    std::unique_lock<std::mutex> lk(mtx_);
    if (!online_ || active_dir_.empty()) {
        return source_path;
    }

    std::string reason;
    if (!check_dir_online_locked(active_dir_, reason)) {
        online_          = false;
        fallback_reason_ = reason;
        LOG_WRN("fast-cache: drive went offline (%s); falling back to %s\n",
                reason.c_str(), source_path.c_str());
        return source_path;
    }

    // Never re-stage a file that already lives inside active_dir_
    if (is_path_under_dir(source_path, active_dir_)) {
        return source_path;
    }

    if (!force_stage && (!cfg_.stage_nas_models || !is_remote_or_slow_path(source_path))) {
        return source_path;
    }

    const auto parts = collect_split_gguf_parts(source_path);
    int64_t total_size = 0;
    std::vector<std::pair<int64_t, int64_t>> metas;
    metas.reserve(parts.size());
    for (const auto & p : parts) {
        int64_t sz = 0, mt = 0;
        if (!stat_file_meta(p, sz, mt)) {
            return source_path;
        }
        total_size += sz;
        metas.emplace_back(sz, mt);
    }

    if (effective_max_bytes_ > 0 && total_size > effective_max_bytes_) {
        LOG_WRN("fast-cache: %s total size %.2f GiB exceeds cap %.2f GiB; using source directly\n",
                source_path.c_str(),
                (double) total_size / (1024.0 * 1024.0 * 1024.0),
                (double) effective_max_bytes_ / (1024.0 * 1024.0 * 1024.0));
        return source_path;
    }

    const std::string split_subdir = parts.size() > 1 ? ("split_" + hex_hash_64(parts.front())) : std::string();
    const std::string protect_prefix = split_subdir.empty()
            ? std::string()
            : ((fs::path(active_dir_) / "models" / split_subdir).string() + "/");
    if (parts.size() > 1) {
        int64_t missing_bytes = 0;
        for (size_t i = 0; i < parts.size(); ++i) {
            const std::string k = hex_hash_64(parts[i]);
            bool hit = false;
            for (const auto & e : entries_) {
                if (e.key == k && e.source_path == parts[i] &&
                    e.size_bytes == metas[i].first && e.source_mtime == metas[i].second) {
                    hit = true;
                    break;
                }
            }
            if (!hit) {
                missing_bytes += metas[i].first;
            }
        }
        if (missing_bytes > 0 && !evict_lru_locked(missing_bytes, protect_prefix)) {
            LOG_WRN("fast-cache: insufficient space for split GGUF %s (%.2f GiB needed); using source directly\n",
                    source_path.c_str(), (double) missing_bytes / (1024.0 * 1024.0 * 1024.0));
            return source_path;
        }
    }
    std::string primary_dst = source_path;
    for (size_t i = 0; i < parts.size(); ++i) {
        const std::string staged = stage_single_locked(
                lk, parts[i], kind, split_subdir, protect_prefix, metas[i].first, metas[i].second, i == 0);
        if (staged == parts[i]) {
            // One split part failed -> fall back cleanly to original source_path
            return source_path;
        }
        if (parts[i] == source_path) {
            primary_dst = staged;
        }
    }
    return primary_dst;
}

bool llama_fast_cache::evict_key(const std::string & key, std::string & err) {
    std::lock_guard<std::mutex> lk(mtx_);
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        if (it->key == key) {
            std::error_code ec;
            bool removed = false;
            if (!remove_cached_file_safe(it->local_path, active_dir_, removed, ec)) {
                err = "failed to remove cache entry " + key + ": " + ec.message();
                return false;
            }
            entries_.erase(it);
            if (removed) {
                ++evictions_;
            }
            save_manifest_locked();
            return true;
        }
    }
    err = "cache entry not found: " + key;
    return false;
}

int64_t llama_fast_cache::evict_all(std::string & err) {
    std::lock_guard<std::mutex> lk(mtx_);
    int64_t freed = 0;
    std::error_code ec;
    std::vector<llama_fast_cache_entry> remaining;
    for (const auto & e : entries_) {
        bool removed = false;
        if (remove_cached_file_safe(e.local_path, active_dir_, removed, ec)) {
            if (removed) {
                freed += e.size_bytes;
                ++evictions_;
            }
        } else {
            if (err.empty()) {
                err = "failed to remove " + e.local_path + ": " + ec.message();
            }
            remaining.push_back(e);
        }
    }
    entries_ = std::move(remaining);
    save_manifest_locked();
    return freed;
}

int64_t llama_fast_cache::evict_to_bytes(int64_t target_bytes, std::string & err) {
    std::lock_guard<std::mutex> lk(mtx_);
    target_bytes = std::max<int64_t>(0, target_bytes);
    std::sort(entries_.begin(), entries_.end(), [](const auto & a, const auto & b) {
        return a.last_access_ts < b.last_access_ts;
    });
    int64_t freed = 0;
    std::error_code ec;
    size_t idx = 0;
    while (idx < entries_.size() && used_bytes_locked() > target_bytes) {
        const auto victim = entries_[idx];
        bool removed = false;
        if (remove_cached_file_safe(victim.local_path, active_dir_, removed, ec)) {
            entries_.erase(entries_.begin() + (ptrdiff_t) idx);
            if (removed) {
                freed += victim.size_bytes;
                ++evictions_;
            }
        } else {
            if (err.empty()) {
                err = "failed to remove " + victim.local_path + ": " + ec.message();
            }
            ++idx;
        }
    }
    save_manifest_locked();
    return freed;
}

std::string llama_fast_cache::s3_cache_dir() const {
    std::lock_guard<std::mutex> lk(mtx_);
    std::string reason;
    if (!online_ || active_dir_.empty() || !check_dir_online_locked(active_dir_, reason)) {
        return {};
    }
    return (fs::path(active_dir_) / "s3").string();
}

std::string llama_fast_cache::kv_cache_dir() const {
    std::lock_guard<std::mutex> lk(mtx_);
    std::string reason;
    if (!online_ || active_dir_.empty() || !check_dir_online_locked(active_dir_, reason)) {
        return {};
    }
    return (fs::path(active_dir_) / "hkv-l4").string();
}
