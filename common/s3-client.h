#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

struct s3_config {
    std::string endpoint;    // e.g. "http://127.0.0.1:3900"
    std::string region;      // e.g. "garage"
    std::string bucket;      // e.g. "llm-models"
    std::string access_key;  // from env or CLI
    std::string secret_key;  // from env or CLI
    std::string key_prefix;  // optional path prefix within bucket
};

struct s3_object_info {
    std::string key;
    int64_t     size;
    std::string etag;
    std::string last_modified;
};

#if defined(LLAMA_USE_HTTPLIB)

class s3_client {
public:
    explicit s3_client(const s3_config & config);

    // Check if an object exists and retrieve its size and etag.
    // Returns true if the object exists.
    bool head_object(const std::string & key, int64_t & size_out, std::string & etag_out);

    // Download an object to a local file path.
    // Supports resume via .part files and Range headers.
    // Returns true on success.
    bool get_object(const std::string & key, const std::string & dest_path,
                    std::function<void(size_t downloaded, size_t total)> progress_cb = nullptr);

    // Upload a local file to an S3 key.
    // Files >100MB are uploaded via multipart upload with 100MB parts.
    // Returns true on success.
    bool put_object(const std::string & key, const std::string & src_path,
                    std::function<void(size_t uploaded, size_t total)> progress_cb = nullptr);

    // List objects with the given prefix.
    // Handles pagination via continuation tokens.
    std::vector<s3_object_info> list_objects(const std::string & prefix = "");

    // Delete an object. Returns true on success.
    bool delete_object(const std::string & key);

private:
    s3_config cfg;

    std::string scheme;  // "http" or "https"
    std::string host;    // "127.0.0.1:3900"

    // Resolve the full object key, prepending key_prefix if set.
    std::string full_key(const std::string & key) const;

    // Build the URL path for an object key: /<bucket>/<key>
    std::string object_path(const std::string & key) const;
};

#else

// Stub when httplib is not available
class s3_client {
public:
    explicit s3_client(const s3_config &);

    bool head_object(const std::string &, int64_t &, std::string &);
    bool get_object(const std::string &, const std::string &,
                    std::function<void(size_t, size_t)> = nullptr);
    bool put_object(const std::string &, const std::string &,
                    std::function<void(size_t, size_t)> = nullptr);
    std::vector<s3_object_info> list_objects(const std::string & = "");
    bool delete_object(const std::string &);
};

#endif // LLAMA_USE_HTTPLIB
