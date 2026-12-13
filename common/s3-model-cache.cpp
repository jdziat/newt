#include "s3-model-cache.h"
#include "log.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>

using json = nlohmann::json;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

static int64_t unix_timestamp_now() {
    return static_cast<int64_t>(
        std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()
        ).count()
    );
}

// Expand ~ to $HOME at the start of a path.
static std::string expand_home(const std::string & path) {
    if (!path.empty() && path[0] == '~') {
        const char * home = std::getenv("HOME");
        if (home) {
            return std::string(home) + path.substr(1);
        }
    }
    return path;
}

// ---------------------------------------------------------------------------
// s3_model_cache
// ---------------------------------------------------------------------------

s3_model_cache::s3_model_cache(const s3_config & s3_cfg, const s3_cache_config & cache_cfg)
    : client(s3_cfg)
    , cfg(cache_cfg)
    , default_bucket(s3_cfg.bucket) {

    // Resolve default cache directory.
    if (cfg.cache_dir.empty()) {
        cfg.cache_dir = "~/.cache/llama/s3/";
    }
    cfg.cache_dir = expand_home(cfg.cache_dir);

    // Ensure trailing slash.
    if (!cfg.cache_dir.empty() && cfg.cache_dir.back() != '/') {
        cfg.cache_dir += '/';
    }

    // Create cache directory tree.
    try {
        std::filesystem::create_directories(cfg.cache_dir);
    } catch (const std::exception & e) {
        throw std::runtime_error(
            std::string("s3_model_cache: failed to create cache directory '")
            + cfg.cache_dir + "': " + e.what());
    }

    manifest_path = cfg.cache_dir + "manifest.json";

    load_manifest();

    LOG_INF("%s: cache initialized: dir=%s entries=%zu max_bytes=%lld\n",
            __func__, cfg.cache_dir.c_str(), entries.size(),
            (long long)cfg.max_cache_bytes);
}

// ---------------------------------------------------------------------------
// URI parsing
// ---------------------------------------------------------------------------

std::pair<std::string, std::string> s3_model_cache::parse_s3_uri(const std::string & uri) const {
    const std::string prefix = "s3://";
    if (uri.size() > prefix.size() &&
        uri.compare(0, prefix.size(), prefix) == 0) {
        // s3://bucket-name/path/to/model.gguf
        std::string remainder = uri.substr(prefix.size());
        auto slash = remainder.find('/');
        if (slash == std::string::npos) {
            // s3://bucket-name  (no key)
            return { remainder, "" };
        }
        return { remainder.substr(0, slash), remainder.substr(slash + 1) };
    }
    // Plain key — use configured default bucket.
    return { default_bucket, uri };
}

// ---------------------------------------------------------------------------
// Local path mapping
// ---------------------------------------------------------------------------

std::string s3_model_cache::local_path_for_key(const std::string & key) const {
    std::filesystem::path candidate = std::filesystem::weakly_canonical(
        std::filesystem::path(cfg.cache_dir) / key);
    std::filesystem::path cache_root = std::filesystem::weakly_canonical(cfg.cache_dir);

    // Ensure the resolved path is within the cache directory (prevent path traversal).
    auto candidate_str = candidate.string();
    auto root_str      = cache_root.string();
    if (candidate_str.size() < root_str.size() ||
        candidate_str.compare(0, root_str.size(), root_str) != 0) {
        throw std::runtime_error(
            "s3_model_cache: key '" + key + "' resolves outside cache directory");
    }
    return candidate_str;
}

// ---------------------------------------------------------------------------
// Manifest persistence
// ---------------------------------------------------------------------------

void s3_model_cache::load_manifest() {
    if (!std::filesystem::exists(manifest_path)) {
        LOG_DBG("%s: no manifest found at %s, starting fresh\n",
                __func__, manifest_path.c_str());
        return;
    }

    std::ifstream ifs(manifest_path);
    if (!ifs.is_open()) {
        LOG_WRN("%s: failed to open manifest: %s\n", __func__, manifest_path.c_str());
        return;
    }

    try {
        json j;
        ifs >> j;

        entries.clear();
        for (const auto & item : j) {
            s3_cache_entry e;
            e.key            = item.value("key",            "");
            e.local_path     = item.value("local_path",     "");
            e.size           = item.value("size",           int64_t(0));
            e.etag           = item.value("etag",           "");
            e.last_access_ts = item.value("last_access_ts", int64_t(0));
            entries.push_back(std::move(e));
        }

        LOG_DBG("%s: loaded %zu entries from manifest\n", __func__, entries.size());
    } catch (const std::exception & e) {
        LOG_WRN("%s: failed to parse manifest: %s\n", __func__, e.what());
        entries.clear();
    }
}

void s3_model_cache::save_manifest() {
    json j = json::array();
    for (const auto & e : entries) {
        j.push_back({
            {"key",            e.key},
            {"local_path",     e.local_path},
            {"size",           e.size},
            {"etag",           e.etag},
            {"last_access_ts", e.last_access_ts},
        });
    }

    std::ofstream ofs(manifest_path);
    if (!ofs.is_open()) {
        LOG_ERR("%s: failed to write manifest: %s\n", __func__, manifest_path.c_str());
        return;
    }
    ofs << j.dump(2) << "\n";
    LOG_DBG("%s: saved %zu entries to manifest\n", __func__, entries.size());
}

// ---------------------------------------------------------------------------
// resolve — main entry point
// ---------------------------------------------------------------------------

std::string s3_model_cache::resolve(const std::string & s3_uri_or_key,
                                     std::function<void(size_t, size_t)> progress_cb) {
    std::string bucket;
    std::string key;
    std::tie(bucket, key) = parse_s3_uri(s3_uri_or_key);

    if (key.empty()) {
        throw std::runtime_error("s3_model_cache::resolve: empty key from URI '" + s3_uri_or_key + "'");
    }

    // Validate that the parsed bucket matches the configured bucket.
    if (bucket != default_bucket) {
        throw std::runtime_error(
            "s3_model_cache::resolve: URI bucket '" + bucket +
            "' does not match configured bucket '" + default_bucket + "'");
    }

    std::lock_guard<std::mutex> lock(manifest_mutex);

    // Look up existing entry.
    auto it = std::find_if(entries.begin(), entries.end(),
        [&key](const s3_cache_entry & e) { return e.key == key; });

    if (it != entries.end()) {
        // Entry exists in manifest — check etag via HEAD request.
        int64_t     remote_size = 0;
        std::string remote_etag;
        bool head_ok = client.head_object(key, remote_size, remote_etag);

        if (!head_ok) {
            // S3 unreachable or HEAD failed — stale-while-error: return cached copy.
            if (std::filesystem::exists(it->local_path)) {
                LOG_WRN("%s: S3 HEAD failed for '%s', returning stale cached copy\n",
                        __func__, key.c_str());
                it->last_access_ts = unix_timestamp_now();
                save_manifest();
                return it->local_path;
            }
            // Cached file doesn't actually exist on disk — fall through to download.
            LOG_WRN("%s: S3 HEAD failed and cached file missing for '%s', will re-download\n",
                    __func__, key.c_str());
            entries.erase(it);
            it = entries.end();
        } else if (remote_etag == it->etag && std::filesystem::exists(it->local_path)) {
            // Etag matches and local file exists — cache hit.
            LOG_INF("%s: cache hit: %s (etag=%s)\n",
                    __func__, key.c_str(), remote_etag.c_str());
            it->last_access_ts = unix_timestamp_now();
            save_manifest();
            return it->local_path;
        } else {
            // Etag changed or file missing — remove old entry and re-download.
            LOG_INF("%s: cache stale for '%s' (local_etag=%s remote_etag=%s), re-downloading\n",
                    __func__, key.c_str(), it->etag.c_str(), remote_etag.c_str());
            if (std::filesystem::exists(it->local_path)) {
                std::filesystem::remove(it->local_path);
            }
            entries.erase(it);
            it = entries.end();
        }
    }

    // Not cached (or was stale) — need to download.

    // Determine remote size for cache eviction.
    int64_t     remote_size = 0;
    std::string remote_etag;
    if (!client.head_object(key, remote_size, remote_etag)) {
        throw std::runtime_error(
            "s3_model_cache::resolve: failed to HEAD object '" + key + "' from S3");
    }

    // Evict if necessary.
    if (cfg.max_cache_bytes > 0) {
        int64_t current = cache_size();
        int64_t space_needed = (current + remote_size) - cfg.max_cache_bytes;
        if (space_needed > 0) {
            LOG_INF("%s: need to free %lld bytes for '%s'\n",
                    __func__, (long long)space_needed, key.c_str());
            evict_lru(space_needed);
        }
    }

    // Prepare local path and parent directories.
    std::string local_path = local_path_for_key(key);
    std::filesystem::path parent = std::filesystem::path(local_path).parent_path();
    try {
        std::filesystem::create_directories(parent);
    } catch (const std::exception & e) {
        throw std::runtime_error(
            std::string("s3_model_cache: failed to create directory '")
            + parent.string() + "': " + e.what());
    }

    // Download.
    LOG_INF("%s: downloading '%s' (%lld bytes) to '%s'\n",
            __func__, key.c_str(), (long long)remote_size, local_path.c_str());

    if (!client.get_object(key, local_path, progress_cb)) {
        throw std::runtime_error(
            "s3_model_cache::resolve: failed to download '" + key + "' from S3");
    }

    // Determine actual file size on disk (may differ slightly from HEAD).
    int64_t actual_size = 0;
    if (std::filesystem::exists(local_path)) {
        actual_size = static_cast<int64_t>(std::filesystem::file_size(local_path));
    }

    // Add entry to manifest.
    s3_cache_entry entry;
    entry.key            = key;
    entry.local_path     = local_path;
    entry.size           = actual_size;
    entry.etag           = remote_etag;
    entry.last_access_ts = unix_timestamp_now();
    entries.push_back(std::move(entry));

    save_manifest();

    LOG_INF("%s: cached '%s' (%lld bytes)\n",
            __func__, key.c_str(), (long long)actual_size);

    return local_path;
}

// ---------------------------------------------------------------------------
// Cache management
// ---------------------------------------------------------------------------

void s3_model_cache::evict_lru(int64_t bytes_needed) {
    // Sort entries by last_access_ts ascending (oldest first).
    std::sort(entries.begin(), entries.end(),
        [](const s3_cache_entry & a, const s3_cache_entry & b) {
            return a.last_access_ts < b.last_access_ts;
        });

    int64_t freed = 0;
    auto it = entries.begin();
    while (it != entries.end() && freed < bytes_needed) {
        LOG_INF("%s: evicting '%s' (%lld bytes, last_access=%lld)\n",
                __func__, it->key.c_str(), (long long)it->size,
                (long long)it->last_access_ts);

        if (std::filesystem::exists(it->local_path)) {
            std::error_code ec;
            std::filesystem::remove(it->local_path, ec);
            if (ec) {
                LOG_WRN("%s: failed to delete '%s': %s\n",
                        __func__, it->local_path.c_str(), ec.message().c_str());
            }
        }

        freed += it->size;
        it = entries.erase(it);
    }

    save_manifest();

    LOG_INF("%s: evicted %lld bytes (needed %lld)\n",
            __func__, (long long)freed, (long long)bytes_needed);
}

int64_t s3_model_cache::cache_size() const {
    int64_t total = 0;
    for (const auto & e : entries) {
        total += e.size;
    }
    return total;
}

std::vector<s3_cache_entry> s3_model_cache::list_cached() const {
    std::lock_guard<std::mutex> lock(manifest_mutex);
    return entries;
}

void s3_model_cache::remove_entry(const std::string & key) {
    std::lock_guard<std::mutex> lock(manifest_mutex);

    auto it = std::find_if(entries.begin(), entries.end(),
        [&key](const s3_cache_entry & e) { return e.key == key; });

    if (it == entries.end()) {
        LOG_WRN("%s: key '%s' not found in cache\n", __func__, key.c_str());
        return;
    }

    if (std::filesystem::exists(it->local_path)) {
        std::error_code ec;
        std::filesystem::remove(it->local_path, ec);
        if (ec) {
            LOG_WRN("%s: failed to delete file '%s': %s\n",
                    __func__, it->local_path.c_str(), ec.message().c_str());
        }
    }

    LOG_INF("%s: removed '%s' from cache\n", __func__, key.c_str());
    entries.erase(it);
    save_manifest();
}

void s3_model_cache::clear() {
    std::lock_guard<std::mutex> lock(manifest_mutex);

    for (const auto & e : entries) {
        if (std::filesystem::exists(e.local_path)) {
            std::error_code ec;
            std::filesystem::remove(e.local_path, ec);
            if (ec) {
                LOG_WRN("%s: failed to delete file '%s': %s\n",
                        __func__, e.local_path.c_str(), ec.message().c_str());
            }
        }
    }

    LOG_INF("%s: cleared %zu entries from cache\n", __func__, entries.size());
    entries.clear();
    save_manifest();
}
