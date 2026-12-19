#include "s3-client.h"
#include "log.h"

#include <algorithm>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

#if defined(LLAMA_USE_HTTPLIB)

#include "http.h"

#include <openssl/evp.h>
#include <openssl/hmac.h>

// ---------------------------------------------------------------------------
// AWS Signature V4 helpers
// ---------------------------------------------------------------------------

// Hex-encode a binary buffer (lowercase).
static std::string s3_hex(const unsigned char * data, size_t len) {
    std::ostringstream ss;
    ss << std::hex << std::setfill('0');
    for (size_t i = 0; i < len; ++i) {
        ss << std::setw(2) << static_cast<unsigned>(data[i]);
    }
    return ss.str();
}

// SHA-256 hash of arbitrary data, returned as lowercase hex string.
static std::string s3_sha256_hex(const std::string & data) {
    unsigned char hash[EVP_MAX_MD_SIZE];
    unsigned int  hash_len = 0;

    EVP_MD_CTX * ctx = EVP_MD_CTX_new();
    if (!ctx) {
        LOG_ERR("%s: EVP_MD_CTX_new failed\n", __func__);
        return "";
    }

    const EVP_MD * md = EVP_sha256();
    EVP_DigestInit_ex(ctx, md, nullptr);
    EVP_DigestUpdate(ctx, data.data(), data.size());
    EVP_DigestFinal_ex(ctx, hash, &hash_len);
    EVP_MD_CTX_free(ctx);

    return s3_hex(hash, hash_len);
}

// SHA-256 hash of binary data (for streaming body hash).
static std::string s3_sha256_hex(const char * data, size_t len) {
    unsigned char hash[EVP_MAX_MD_SIZE];
    unsigned int  hash_len = 0;

    EVP_MD_CTX * ctx = EVP_MD_CTX_new();
    if (!ctx) {
        LOG_ERR("%s: EVP_MD_CTX_new failed\n", __func__);
        return "";
    }

    const EVP_MD * md = EVP_sha256();
    EVP_DigestInit_ex(ctx, md, nullptr);
    EVP_DigestUpdate(ctx, data, len);
    EVP_DigestFinal_ex(ctx, hash, &hash_len);
    EVP_MD_CTX_free(ctx);

    return s3_hex(hash, hash_len);
}

// HMAC-SHA256 producing raw binary output.
static std::string s3_hmac_sha256(const std::string & key, const std::string & data) {
    unsigned char result[EVP_MAX_MD_SIZE];
    unsigned int  result_len = 0;

    HMAC(EVP_sha256(),
         key.data(), static_cast<int>(key.size()),
         reinterpret_cast<const unsigned char *>(data.data()), data.size(),
         result, &result_len);

    return std::string(reinterpret_cast<const char *>(result), result_len);
}

// URL-encode a string component (RFC 3986 unreserved characters).
static std::string s3_uri_encode(const std::string & s, bool encode_slash = true) {
    std::ostringstream out;
    out << std::hex << std::uppercase << std::setfill('0');
    for (unsigned char c : s) {
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
            (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == '~') {
            out << c;
        } else if (c == '/' && !encode_slash) {
            out << '/';
        } else {
            out << '%' << std::setw(2) << static_cast<unsigned>(c);
        }
    }
    return out.str();
}

// Get current UTC time formatted for AWS SigV4.
struct s3_timestamp {
    std::string date;      // "YYYYMMDD"
    std::string datetime;  // "YYYYMMDD'T'HHMMSS'Z'"
};

static s3_timestamp s3_now_utc() {
    s3_timestamp ts;
    std::time_t  now = std::time(nullptr);
    std::tm      utc{};
#ifdef _WIN32
    gmtime_s(&utc, &now);
#else
    gmtime_r(&now, &utc);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y%m%d", &utc);
    ts.date = buf;
    std::strftime(buf, sizeof(buf), "%Y%m%dT%H%M%SZ", &utc);
    ts.datetime = buf;
    return ts;
}

// Build the SigV4 signing key chain:
//   HMAC(HMAC(HMAC(HMAC("AWS4"+secret, date), region), "s3"), "aws4_request")
static std::string s3_signing_key(const std::string & secret_key,
                                  const std::string & date,
                                  const std::string & region) {
    std::string k1 = s3_hmac_sha256("AWS4" + secret_key, date);
    std::string k2 = s3_hmac_sha256(k1, region);
    std::string k3 = s3_hmac_sha256(k2, "s3");
    std::string k4 = s3_hmac_sha256(k3, "aws4_request");
    return k4;
}

// Represents the headers and authorization needed for a single signed request.
struct s3_signed_headers {
    std::string authorization;
    std::string x_amz_date;
    std::string x_amz_content_sha256;
    std::string host;
};

// Sign an S3 request using AWS Signature Version 4.
//
// Parameters:
//   method       - HTTP method (GET, PUT, HEAD, DELETE, POST)
//   path         - URL path (e.g. "/bucket/key")
//   query_string - query string without leading '?' (e.g. "prefix=foo&list-type=2")
//   headers_map  - additional headers to include in signing (besides Host, x-amz-date, x-amz-content-sha256)
//   payload_hash - SHA-256 hex hash of the request body (use empty-string hash for no body)
//   config       - S3 configuration
//
// Returns populated s3_signed_headers.
static s3_signed_headers s3_sign_request(
        const std::string & method,
        const std::string & path,
        const std::string & query_string,
        const std::vector<std::pair<std::string, std::string>> & extra_headers,
        const std::string & payload_hash,
        const std::string & host,
        const s3_config & config) {

    s3_timestamp ts = s3_now_utc();

    // Collect all headers to sign (must be sorted by lowercase name).
    std::vector<std::pair<std::string, std::string>> headers_to_sign;
    headers_to_sign.emplace_back("host", host);
    headers_to_sign.emplace_back("x-amz-content-sha256", payload_hash);
    headers_to_sign.emplace_back("x-amz-date", ts.datetime);

    for (const auto & h : extra_headers) {
        std::string name = h.first;
        std::transform(name.begin(), name.end(), name.begin(), ::tolower);
        headers_to_sign.emplace_back(name, h.second);
    }

    std::sort(headers_to_sign.begin(), headers_to_sign.end(),
              [](const auto & a, const auto & b) { return a.first < b.first; });

    // Build canonical headers and signed headers list.
    std::string canonical_headers;
    std::string signed_headers;
    for (size_t i = 0; i < headers_to_sign.size(); ++i) {
        canonical_headers += headers_to_sign[i].first + ":" + headers_to_sign[i].second + "\n";
        if (i > 0) {
            signed_headers += ";";
        }
        signed_headers += headers_to_sign[i].first;
    }

    // Build canonical query string (parameters sorted by name).
    std::string canonical_query;
    if (!query_string.empty()) {
        // Parse query parameters.
        std::vector<std::pair<std::string, std::string>> params;
        std::istringstream qs(query_string);
        std::string pair;
        while (std::getline(qs, pair, '&')) {
            auto eq = pair.find('=');
            if (eq != std::string::npos) {
                params.emplace_back(pair.substr(0, eq), pair.substr(eq + 1));
            } else {
                params.emplace_back(pair, "");
            }
        }
        std::sort(params.begin(), params.end());
        for (size_t i = 0; i < params.size(); ++i) {
            if (i > 0) {
                canonical_query += "&";
            }
            canonical_query += s3_uri_encode(params[i].first, true) + "=" + s3_uri_encode(params[i].second, true);
        }
    }

    // Canonical URI: the path portion, with each segment URI-encoded.
    std::string canonical_uri = s3_uri_encode(path, false);

    // Canonical request.
    std::string canonical_request =
        method + "\n" +
        canonical_uri + "\n" +
        canonical_query + "\n" +
        canonical_headers + "\n" +
        signed_headers + "\n" +
        payload_hash;

    // Credential scope.
    std::string credential_scope = ts.date + "/" + config.region + "/s3/aws4_request";

    // String to sign.
    std::string string_to_sign =
        "AWS4-HMAC-SHA256\n" +
        ts.datetime + "\n" +
        credential_scope + "\n" +
        s3_sha256_hex(canonical_request);

    // Signing key and signature.
    std::string key = s3_signing_key(config.secret_key, ts.date, config.region);
    std::string signature_raw = s3_hmac_sha256(key, string_to_sign);
    std::string signature = s3_hex(reinterpret_cast<const unsigned char *>(signature_raw.data()),
                                   signature_raw.size());

    // Authorization header.
    std::string authorization =
        "AWS4-HMAC-SHA256 Credential=" + config.access_key + "/" + credential_scope +
        ", SignedHeaders=" + signed_headers +
        ", Signature=" + signature;

    s3_signed_headers result;
    result.authorization        = authorization;
    result.x_amz_date           = ts.datetime;
    result.x_amz_content_sha256 = payload_hash;
    result.host                 = host;
    return result;
}

// SHA-256 hash of the empty string (used for GET/HEAD/DELETE requests with no body).
static const std::string S3_EMPTY_SHA256 = s3_sha256_hex(std::string(""));

// Multipart upload part size: 100 MB.
static constexpr size_t S3_MULTIPART_PART_SIZE = 100 * 1024 * 1024;

// Threshold for multipart upload: files larger than this use multipart.
static constexpr size_t S3_MULTIPART_THRESHOLD = 100 * 1024 * 1024;

// ---------------------------------------------------------------------------
// Simple XML helpers (no XML library needed -- Garage/S3 returns simple XML)
// ---------------------------------------------------------------------------

// Extract the text content of the first occurrence of <tag>...</tag>.
static std::string s3_xml_find(const std::string & xml, const std::string & tag) {
    std::string open  = "<" + tag + ">";
    std::string close = "</" + tag + ">";
    auto start = xml.find(open);
    if (start == std::string::npos) {
        return "";
    }
    start += open.size();
    auto end = xml.find(close, start);
    if (end == std::string::npos) {
        return "";
    }
    return xml.substr(start, end - start);
}

// Extract all occurrences of <tag>...</tag> blocks as raw XML strings.
static std::vector<std::string> s3_xml_find_all(const std::string & xml, const std::string & tag) {
    std::vector<std::string> results;
    std::string open  = "<" + tag + ">";
    std::string close = "</" + tag + ">";
    size_t pos = 0;
    while (true) {
        auto start = xml.find(open, pos);
        if (start == std::string::npos) break;
        auto content_start = start + open.size();
        auto end = xml.find(close, content_start);
        if (end == std::string::npos) break;
        results.push_back(xml.substr(content_start, end - content_start));
        pos = end + close.size();
    }
    return results;
}

// ---------------------------------------------------------------------------
// s3_client implementation
// ---------------------------------------------------------------------------

s3_client::s3_client(const s3_config & config) : cfg(config) {
    common_http_url parts = common_http_parse_url(cfg.endpoint);
    scheme = parts.scheme;
    host   = common_http_format_host(parts.host);
    if ((scheme == "http" && parts.port != 80) || (scheme == "https" && parts.port != 443)) {
        host += ":" + std::to_string(parts.port);
    }

    LOG_DBG("%s: S3 client initialized: endpoint=%s bucket=%s region=%s\n",
            __func__, cfg.endpoint.c_str(), cfg.bucket.c_str(), cfg.region.c_str());
}

std::string s3_client::full_key(const std::string & key) const {
    if (cfg.key_prefix.empty()) {
        return key;
    }
    // Ensure exactly one slash between prefix and key.
    std::string prefix = cfg.key_prefix;
    if (!prefix.empty() && prefix.back() == '/') {
        prefix.pop_back();
    }
    std::string k = key;
    if (!k.empty() && k.front() == '/') {
        k = k.substr(1);
    }
    return prefix + "/" + k;
}

std::string s3_client::object_path(const std::string & key) const {
    return "/" + cfg.bucket + "/" + full_key(key);
}

// ---------------------------------------------------------------------------
// head_object
// ---------------------------------------------------------------------------

bool s3_client::head_object(const std::string & key, int64_t & size_out, std::string & etag_out) {
    std::string path = object_path(key);

    s3_signed_headers sh = s3_sign_request(
        "HEAD", path, "", {}, S3_EMPTY_SHA256, host, cfg);

    httplib::Client cli(scheme + "://" + host);
    cli.set_connection_timeout(30);
    cli.set_read_timeout(30);

    httplib::Headers headers = {
        {"Host",                 sh.host},
        {"x-amz-date",          sh.x_amz_date},
        {"x-amz-content-sha256", sh.x_amz_content_sha256},
        {"Authorization",        sh.authorization},
    };

    auto res = cli.Head(path, headers);
    if (!res) {
        LOG_ERR("%s: HEAD request failed for key '%s': %s\n",
                __func__, key.c_str(), httplib::to_string(res.error()).c_str());
        return false;
    }

    if (res->status == 404) {
        LOG_DBG("%s: object not found: %s\n", __func__, key.c_str());
        return false;
    }

    if (res->status < 200 || res->status >= 300) {
        LOG_ERR("%s: HEAD returned status %d for key '%s'\n",
                __func__, res->status, key.c_str());
        return false;
    }

    size_out = 0;
    if (res->has_header("Content-Length")) {
        try {
            size_out = std::stoll(res->get_header_value("Content-Length"));
        } catch (...) {
            LOG_WRN("%s: invalid Content-Length header\n", __func__);
        }
    }

    etag_out = "";
    if (res->has_header("ETag")) {
        etag_out = res->get_header_value("ETag");
    }

    LOG_DBG("%s: HEAD ok: key=%s size=%lld etag=%s\n",
            __func__, key.c_str(), (long long)size_out, etag_out.c_str());
    return true;
}

// ---------------------------------------------------------------------------
// get_object  (streaming download with resume support)
// ---------------------------------------------------------------------------

bool s3_client::get_object(const std::string & key, const std::string & dest_path,
                           std::function<void(size_t, size_t)> progress_cb) {
    std::string path = object_path(key);

    // Check for a .part file for resume.
    const std::string part_path = dest_path + ".part";
    size_t existing_size = 0;

    if (std::filesystem::exists(part_path)) {
        existing_size = static_cast<size_t>(std::filesystem::file_size(part_path));
        LOG_INF("%s: resuming download from %zu bytes for key '%s'\n",
                __func__, existing_size, key.c_str());
    }

    // First, HEAD the object to get the total size and check existence.
    int64_t     total_size_i64 = 0;
    std::string etag;
    if (!head_object(key, total_size_i64, etag)) {
        LOG_ERR("%s: object does not exist: %s\n", __func__, key.c_str());
        return false;
    }
    size_t total_size = static_cast<size_t>(total_size_i64);

    // If the part file is already the right size, just rename it.
    if (existing_size > 0 && existing_size >= total_size) {
        LOG_INF("%s: .part file already complete (%zu bytes), finalizing\n",
                __func__, existing_size);
        try {
            std::filesystem::rename(part_path, dest_path);
        } catch (const std::exception & e) {
            LOG_ERR("%s: failed to rename .part file: %s\n", __func__, e.what());
            return false;
        }
        if (progress_cb) {
            progress_cb(total_size, total_size);
        }
        return true;
    }

    // Build request with optional Range header.
    std::vector<std::pair<std::string, std::string>> extra_headers;
    std::string range_value;
    if (existing_size > 0) {
        range_value = "bytes=" + std::to_string(existing_size) + "-";
        extra_headers.emplace_back("Range", range_value);
    }

    s3_signed_headers sh = s3_sign_request(
        "GET", path, "", extra_headers, S3_EMPTY_SHA256, host, cfg);

    httplib::Client cli(scheme + "://" + host);
    cli.set_connection_timeout(30);
    cli.set_read_timeout(300); // large files may take a while

    httplib::Headers headers = {
        {"Host",                 sh.host},
        {"x-amz-date",          sh.x_amz_date},
        {"x-amz-content-sha256", sh.x_amz_content_sha256},
        {"Authorization",        sh.authorization},
    };
    if (!range_value.empty()) {
        headers.emplace("Range", range_value);
    }

    // Open the .part file for appending.
    std::ofstream ofs(part_path, std::ios::binary | std::ios::app);
    if (!ofs.is_open()) {
        LOG_ERR("%s: failed to open file for writing: %s\n", __func__, part_path.c_str());
        return false;
    }

    size_t downloaded = existing_size;
    bool   success = true;

    auto res = cli.Get(path, headers,
        [&](const httplib::Response & response) {
            if (existing_size > 0 && response.status != 206) {
                LOG_WRN("%s: expected 206 Partial Content for resume, got %d; restarting download\n",
                        __func__, response.status);
                // Close and truncate the part file, restart from scratch.
                ofs.close();
                ofs.open(part_path, std::ios::binary | std::ios::trunc);
                if (!ofs.is_open()) {
                    LOG_ERR("%s: failed to reopen file: %s\n", __func__, part_path.c_str());
                    success = false;
                    return false;
                }
                downloaded = 0;
            }
            if (response.status != 200 && response.status != 206) {
                LOG_ERR("%s: GET returned status %d for key '%s'\n",
                        __func__, response.status, key.c_str());
                success = false;
                return false;
            }
            return true;
        },
        [&](const char * data, size_t len) {
            ofs.write(data, len);
            if (!ofs) {
                LOG_ERR("%s: write error to %s\n", __func__, part_path.c_str());
                success = false;
                return false;
            }
            downloaded += len;
            if (progress_cb) {
                progress_cb(downloaded, total_size);
            }
            return true;
        }
    );

    ofs.close();

    if (!res || !success) {
        LOG_ERR("%s: download failed for key '%s': %s\n",
                __func__, key.c_str(),
                res ? "write error" : httplib::to_string(res.error()).c_str());
        return false;
    }

    // Rename .part to final destination.
    try {
        std::filesystem::rename(part_path, dest_path);
    } catch (const std::exception & e) {
        LOG_ERR("%s: failed to rename .part file to '%s': %s\n",
                __func__, dest_path.c_str(), e.what());
        return false;
    }

    LOG_INF("%s: download complete: %s (%zu bytes)\n", __func__, key.c_str(), downloaded);
    return true;
}

// ---------------------------------------------------------------------------
// put_object  (single or multipart upload)
// ---------------------------------------------------------------------------

// Single PUT upload for small files.
static bool s3_put_single(httplib::Client & cli,
                           const std::string & path,
                           const std::string & host,
                           const s3_config & config,
                           const std::string & src_path,
                           size_t file_size,
                           std::function<void(size_t, size_t)> progress_cb) {
    // Read the entire file into memory.
    std::ifstream ifs(src_path, std::ios::binary);
    if (!ifs.is_open()) {
        LOG_ERR("%s: failed to open file: %s\n", __func__, src_path.c_str());
        return false;
    }
    std::string body(file_size, '\0');
    ifs.read(body.data(), static_cast<std::streamsize>(file_size));
    ifs.close();

    std::string payload_hash = s3_sha256_hex(body.data(), body.size());

    s3_signed_headers sh = s3_sign_request(
        "PUT", path, "", {}, payload_hash, host, config);

    httplib::Headers headers = {
        {"Host",                 sh.host},
        {"x-amz-date",          sh.x_amz_date},
        {"x-amz-content-sha256", sh.x_amz_content_sha256},
        {"Authorization",        sh.authorization},
        {"Content-Length",       std::to_string(body.size())},
    };

    auto res = cli.Put(path, headers, body, "application/octet-stream");
    if (!res) {
        LOG_ERR("%s: PUT request failed: %s\n", __func__, httplib::to_string(res.error()).c_str());
        return false;
    }

    if (res->status < 200 || res->status >= 300) {
        LOG_ERR("%s: PUT returned status %d\n%s\n", __func__, res->status, res->body.c_str());
        return false;
    }

    if (progress_cb) {
        progress_cb(file_size, file_size);
    }

    return true;
}

// Initiate multipart upload, returns upload_id.
static std::string s3_multipart_create(httplib::Client & cli,
                                        const std::string & path,
                                        const std::string & host,
                                        const s3_config & config) {
    std::string query = "uploads";

    s3_signed_headers sh = s3_sign_request(
        "POST", path, query, {}, S3_EMPTY_SHA256, host, config);

    httplib::Headers headers = {
        {"Host",                 sh.host},
        {"x-amz-date",          sh.x_amz_date},
        {"x-amz-content-sha256", sh.x_amz_content_sha256},
        {"Authorization",        sh.authorization},
    };

    std::string full_path = path + "?" + query;
    auto res = cli.Post(full_path, headers, "", "application/octet-stream");
    if (!res) {
        LOG_ERR("%s: CreateMultipartUpload failed: %s\n",
                __func__, httplib::to_string(res.error()).c_str());
        return "";
    }

    if (res->status < 200 || res->status >= 300) {
        LOG_ERR("%s: CreateMultipartUpload returned status %d\n%s\n",
                __func__, res->status, res->body.c_str());
        return "";
    }

    std::string upload_id = s3_xml_find(res->body, "UploadId");
    if (upload_id.empty()) {
        LOG_ERR("%s: failed to parse UploadId from response:\n%s\n",
                __func__, res->body.c_str());
        return "";
    }

    LOG_DBG("%s: multipart upload created: upload_id=%s\n", __func__, upload_id.c_str());
    return upload_id;
}

// Upload a single part, returns the ETag of the part.
static std::string s3_multipart_upload_part(httplib::Client & cli,
                                             const std::string & path,
                                             const std::string & host,
                                             const s3_config & config,
                                             const std::string & upload_id,
                                             int part_number,
                                             const char * data,
                                             size_t data_len) {
    std::string query = "partNumber=" + std::to_string(part_number) + "&uploadId=" + upload_id;

    std::string payload_hash = s3_sha256_hex(data, data_len);

    s3_signed_headers sh = s3_sign_request(
        "PUT", path, query, {}, payload_hash, host, config);

    httplib::Headers headers = {
        {"Host",                 sh.host},
        {"x-amz-date",          sh.x_amz_date},
        {"x-amz-content-sha256", sh.x_amz_content_sha256},
        {"Authorization",        sh.authorization},
        {"Content-Length",       std::to_string(data_len)},
    };

    std::string full_path = path + "?" + query;
    std::string body(data, data_len);
    auto res = cli.Put(full_path, headers, body, "application/octet-stream");
    if (!res) {
        LOG_ERR("%s: UploadPart %d failed: %s\n",
                __func__, part_number, httplib::to_string(res.error()).c_str());
        return "";
    }

    if (res->status < 200 || res->status >= 300) {
        LOG_ERR("%s: UploadPart %d returned status %d\n%s\n",
                __func__, part_number, res->status, res->body.c_str());
        return "";
    }

    std::string etag;
    if (res->has_header("ETag")) {
        etag = res->get_header_value("ETag");
    }

    LOG_DBG("%s: part %d uploaded, etag=%s\n", __func__, part_number, etag.c_str());
    return etag;
}

// Complete multipart upload with the list of part ETags.
static bool s3_multipart_complete(httplib::Client & cli,
                                   const std::string & path,
                                   const std::string & host,
                                   const s3_config & config,
                                   const std::string & upload_id,
                                   const std::vector<std::string> & etags) {
    // Build the XML body for CompleteMultipartUpload.
    std::ostringstream xml;
    xml << "<CompleteMultipartUpload>";
    for (size_t i = 0; i < etags.size(); ++i) {
        xml << "<Part>"
            << "<PartNumber>" << (i + 1) << "</PartNumber>"
            << "<ETag>" << etags[i] << "</ETag>"
            << "</Part>";
    }
    xml << "</CompleteMultipartUpload>";
    std::string body = xml.str();

    std::string query = "uploadId=" + upload_id;
    std::string payload_hash = s3_sha256_hex(body.data(), body.size());

    s3_signed_headers sh = s3_sign_request(
        "POST", path, query, {}, payload_hash, host, config);

    httplib::Headers headers = {
        {"Host",                 sh.host},
        {"x-amz-date",          sh.x_amz_date},
        {"x-amz-content-sha256", sh.x_amz_content_sha256},
        {"Authorization",        sh.authorization},
        {"Content-Length",       std::to_string(body.size())},
        {"Content-Type",        "application/xml"},
    };

    std::string full_path = path + "?" + query;
    auto res = cli.Post(full_path, headers, body, "application/xml");
    if (!res) {
        LOG_ERR("%s: CompleteMultipartUpload failed: %s\n",
                __func__, httplib::to_string(res.error()).c_str());
        return false;
    }

    if (res->status < 200 || res->status >= 300) {
        LOG_ERR("%s: CompleteMultipartUpload returned status %d\n%s\n",
                __func__, res->status, res->body.c_str());
        return false;
    }

    LOG_DBG("%s: multipart upload completed\n", __func__);
    return true;
}

bool s3_client::put_object(const std::string & key, const std::string & src_path,
                           std::function<void(size_t, size_t)> progress_cb) {
    if (!std::filesystem::exists(src_path)) {
        LOG_ERR("%s: source file does not exist: %s\n", __func__, src_path.c_str());
        return false;
    }

    size_t file_size = static_cast<size_t>(std::filesystem::file_size(src_path));
    std::string path = object_path(key);

    httplib::Client cli(scheme + "://" + host);
    cli.set_connection_timeout(30);
    cli.set_read_timeout(600); // uploading large files can be slow

    if (file_size <= S3_MULTIPART_THRESHOLD) {
        LOG_INF("%s: single PUT upload: key=%s size=%zu\n", __func__, key.c_str(), file_size);
        return s3_put_single(cli, path, host, cfg, src_path, file_size, progress_cb);
    }

    // Multipart upload for large files.
    LOG_INF("%s: multipart upload: key=%s size=%zu part_size=%zu\n",
            __func__, key.c_str(), file_size, S3_MULTIPART_PART_SIZE);

    std::string upload_id = s3_multipart_create(cli, path, host, cfg);
    if (upload_id.empty()) {
        return false;
    }

    std::ifstream ifs(src_path, std::ios::binary);
    if (!ifs.is_open()) {
        LOG_ERR("%s: failed to open source file: %s\n", __func__, src_path.c_str());
        return false;
    }

    std::vector<std::string> etags;
    std::vector<char> buf(S3_MULTIPART_PART_SIZE);
    size_t uploaded = 0;
    int    part_num = 1;

    while (uploaded < file_size) {
        size_t to_read = std::min(S3_MULTIPART_PART_SIZE, file_size - uploaded);
        ifs.read(buf.data(), static_cast<std::streamsize>(to_read));
        size_t actually_read = static_cast<size_t>(ifs.gcount());

        if (actually_read == 0) {
            LOG_ERR("%s: unexpected end of file at offset %zu\n", __func__, uploaded);
            return false;
        }

        std::string etag = s3_multipart_upload_part(
            cli, path, host, cfg, upload_id, part_num, buf.data(), actually_read);
        if (etag.empty()) {
            LOG_ERR("%s: failed to upload part %d\n", __func__, part_num);
            // TODO: abort multipart upload on failure
            return false;
        }

        etags.push_back(etag);
        uploaded += actually_read;
        part_num++;

        if (progress_cb) {
            progress_cb(uploaded, file_size);
        }
    }

    ifs.close();

    if (!s3_multipart_complete(cli, path, host, cfg, upload_id, etags)) {
        return false;
    }

    LOG_INF("%s: upload complete: %s (%zu bytes, %d parts)\n",
            __func__, key.c_str(), file_size, part_num - 1);
    return true;
}

// ---------------------------------------------------------------------------
// list_objects
// ---------------------------------------------------------------------------

std::vector<s3_object_info> s3_client::list_objects(const std::string & prefix) {
    std::vector<s3_object_info> results;
    std::string continuation_token;
    std::string full_prefix = full_key(prefix);
    std::string base_path = "/" + cfg.bucket;

    httplib::Client cli(scheme + "://" + host);
    cli.set_connection_timeout(30);
    cli.set_read_timeout(60);

    bool truncated = true;
    while (truncated) {
        // Build TWO query strings for ListObjectsV2:
        //   sign_query — raw (unencoded) values, passed to s3_sign_request which
        //                will URI-encode them when building the canonical query string.
        //   req_query  — pre-encoded values, used in the actual HTTP request URL.
        //
        // IMPORTANT: s3_sign_request re-encodes query parameter values internally.
        // Passing already-encoded values would double-encode them (e.g. '/' → '%252F'),
        // causing a signature mismatch (403).  Passing raw values lets the signer
        // encode them once to the correct canonical form.
        std::string sign_query = "list-type=2";
        std::string req_query  = "list-type=2";
        if (!full_prefix.empty()) {
            sign_query += "&prefix=" + full_prefix;                         // raw for signing
            req_query  += "&prefix=" + s3_uri_encode(full_prefix, true);   // encoded for URL
        }
        if (!continuation_token.empty()) {
            sign_query += "&continuation-token=" + continuation_token;
            req_query  += "&continuation-token=" + s3_uri_encode(continuation_token, true);
        }

        s3_signed_headers sh = s3_sign_request(
            "GET", base_path, sign_query, {}, S3_EMPTY_SHA256, host, cfg);

        httplib::Headers headers = {
            {"Host",                 sh.host},
            {"x-amz-date",          sh.x_amz_date},
            {"x-amz-content-sha256", sh.x_amz_content_sha256},
            {"Authorization",        sh.authorization},
        };

        std::string full_path = base_path + "?" + req_query;
        auto res = cli.Get(full_path, headers);
        if (!res) {
            LOG_ERR("%s: ListObjectsV2 failed: %s\n",
                    __func__, httplib::to_string(res.error()).c_str());
            break;
        }

        if (res->status < 200 || res->status >= 300) {
            LOG_ERR("%s: ListObjectsV2 returned status %d\n%s\n",
                    __func__, res->status, res->body.c_str());
            break;
        }

        // Parse the XML response.
        std::string body = res->body;

        auto contents = s3_xml_find_all(body, "Contents");
        for (const auto & content : contents) {
            s3_object_info info;
            info.key           = s3_xml_find(content, "Key");
            info.etag          = s3_xml_find(content, "ETag");
            info.last_modified = s3_xml_find(content, "LastModified");
            std::string size_str = s3_xml_find(content, "Size");
            if (!size_str.empty()) {
                try {
                    info.size = std::stoll(size_str);
                } catch (...) {
                    info.size = 0;
                }
            } else {
                info.size = 0;
            }

            // Strip key_prefix from the returned key for the caller's convenience.
            if (!cfg.key_prefix.empty() && info.key.find(full_prefix) == 0 && !prefix.empty()) {
                // Keep the prefix the caller passed in, strip only the config prefix.
                std::string config_prefix = cfg.key_prefix;
                if (!config_prefix.empty() && config_prefix.back() != '/') {
                    config_prefix += "/";
                }
                if (info.key.find(config_prefix) == 0) {
                    info.key = info.key.substr(config_prefix.size());
                }
            } else if (!cfg.key_prefix.empty()) {
                std::string config_prefix = cfg.key_prefix;
                if (!config_prefix.empty() && config_prefix.back() != '/') {
                    config_prefix += "/";
                }
                if (info.key.find(config_prefix) == 0) {
                    info.key = info.key.substr(config_prefix.size());
                }
            }

            results.push_back(info);
        }

        // Check for truncation / continuation.
        std::string is_truncated = s3_xml_find(body, "IsTruncated");
        if (is_truncated == "true") {
            continuation_token = s3_xml_find(body, "NextContinuationToken");
            if (continuation_token.empty()) {
                LOG_WRN("%s: IsTruncated=true but no NextContinuationToken\n", __func__);
                truncated = false;
            }
        } else {
            truncated = false;
        }
    }

    LOG_DBG("%s: listed %zu objects with prefix '%s'\n",
            __func__, results.size(), prefix.c_str());
    return results;
}

// ---------------------------------------------------------------------------
// delete_object
// ---------------------------------------------------------------------------

bool s3_client::delete_object(const std::string & key) {
    std::string path = object_path(key);

    s3_signed_headers sh = s3_sign_request(
        "DELETE", path, "", {}, S3_EMPTY_SHA256, host, cfg);

    httplib::Client cli(scheme + "://" + host);
    cli.set_connection_timeout(30);
    cli.set_read_timeout(30);

    httplib::Headers headers = {
        {"Host",                 sh.host},
        {"x-amz-date",          sh.x_amz_date},
        {"x-amz-content-sha256", sh.x_amz_content_sha256},
        {"Authorization",        sh.authorization},
    };

    auto res = cli.Delete(path, headers);
    if (!res) {
        LOG_ERR("%s: DELETE request failed for key '%s': %s\n",
                __func__, key.c_str(), httplib::to_string(res.error()).c_str());
        return false;
    }

    if (res->status < 200 || res->status >= 300) {
        LOG_ERR("%s: DELETE returned status %d for key '%s'\n%s\n",
                __func__, res->status, key.c_str(), res->body.c_str());
        return false;
    }

    LOG_INF("%s: deleted: %s\n", __func__, key.c_str());
    return true;
}

#else // !LLAMA_USE_HTTPLIB

// Stub implementations when httplib is not available.

s3_client::s3_client(const s3_config &) {
    LOG_ERR("%s: S3 client requires httplib support; rebuild with -DLLAMA_HTTPLIB=ON\n", __func__);
}

bool s3_client::head_object(const std::string &, int64_t &, std::string &) {
    LOG_ERR("%s: S3 client not available\n", __func__);
    return false;
}

bool s3_client::get_object(const std::string &, const std::string &,
                           std::function<void(size_t, size_t)>) {
    LOG_ERR("%s: S3 client not available\n", __func__);
    return false;
}

bool s3_client::put_object(const std::string &, const std::string &,
                           std::function<void(size_t, size_t)>) {
    LOG_ERR("%s: S3 client not available\n", __func__);
    return false;
}

std::vector<s3_object_info> s3_client::list_objects(const std::string &) {
    LOG_ERR("%s: S3 client not available\n", __func__);
    return {};
}

bool s3_client::delete_object(const std::string &) {
    LOG_ERR("%s: S3 client not available\n", __func__);
    return false;
}

#endif // LLAMA_USE_HTTPLIB
