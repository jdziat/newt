#pragma once

#include "s3-client.h"

#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

struct s3_cache_config {
    std::string cache_dir;      // default: ~/.cache/llama/s3/
    int64_t max_cache_bytes;    // default: 50GB, 0 = unlimited
};

struct s3_cache_entry {
    std::string key;
    std::string local_path;
    int64_t     size;
    std::string etag;
    int64_t     last_access_ts; // unix timestamp
};

class s3_model_cache {
public:
    s3_model_cache(const s3_config & s3_cfg, const s3_cache_config & cache_cfg);

    // Main entry point: returns local path to model file.
    // Downloads from S3 if not cached or etag changed.
    // Parses s3://bucket/key URIs or plain keys (uses configured bucket).
    std::string resolve(const std::string & s3_uri_or_key,
                        std::function<void(size_t, size_t)> progress_cb = nullptr);

    // Cache management
    void evict_lru(int64_t bytes_needed);              // evict until bytes_needed is available
    int64_t cache_size() const;                        // total bytes in cache
    std::vector<s3_cache_entry> list_cached() const;   // all cached entries
    void remove_entry(const std::string & key);        // remove specific entry
    void clear();                                      // remove all cached entries

private:
    s3_client   client;
    s3_cache_config cfg;

    mutable std::mutex manifest_mutex;
    std::string manifest_path;

    // manifest.json tracks cached files
    void load_manifest();
    void save_manifest();
    std::vector<s3_cache_entry> entries;

    // Parse "s3://bucket/key" -> {bucket, key}, or just return key with configured bucket
    std::pair<std::string, std::string> parse_s3_uri(const std::string & uri) const;

    // Get local file path for a given key
    std::string local_path_for_key(const std::string & key) const;

    // The bucket from s3_config, used as default when no s3:// URI is given
    std::string default_bucket;
};
