#pragma once

// Checkpoint backup to an S3-compatible object store (S3-compatible object storagecloud Object Storage, MinIO, Ceph, AWS): AWS Signature V4 signing, a small client with multipart upload,
// retries with backoff, resumable parts and checksum verification, an asynchronous uploader of checkpoint directories, and the restore path.
//
// Credentials are read from the environment or a credentials file (never from the command line, never written anywhere); every message this module logs goes through a
// redactor that replaces the secret, the access key and the session token with "***". The code is in common/ because it needs the vendored httplib (HTTPS through OpenSSL
// when the build has it).
//
// See docs/training-checkpointing.md for the S3 backup setup and for what has and has not been verified against a real endpoint.

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// ---------------------------------------------------------------------------------------------------------------------------------
// AWS Signature Version 4 (pure functions: no network, no clock)
// ---------------------------------------------------------------------------------------------------------------------------------
struct sigv4_input {
    std::string method;                                          // "GET", "PUT", ...
    std::string canonical_uri;                                   // the path as sent, already percent-encoded ("/" for none)
    std::vector<std::pair<std::string, std::string>> query;      // raw (unencoded) name / value pairs
    std::vector<std::pair<std::string, std::string>> headers;    // every header to sign (any case); "host" and "x-amz-date" must be among them
    std::string payload_hash;                                    // lowercase hex SHA-256 of the body, or "UNSIGNED-PAYLOAD"
    std::string amz_date;                                        // 20150830T123600Z
    std::string region, service;
    std::string access_key, secret_key;
};
struct sigv4_output {
    std::string canonical_request, string_to_sign, signature, signed_headers, authorization;
};
sigv4_output sigv4_sign(const sigv4_input & in);
std::string  s3_uri_encode(const std::string & s, bool encode_slash);   // RFC 3986 unreserved characters stay, everything else is %XX (uppercase)
std::string  s3_amz_date_now();

// ---------------------------------------------------------------------------------------------------------------------------------
// credentials, redaction, logging
// ---------------------------------------------------------------------------------------------------------------------------------
struct s3_credentials {
    std::string access_key, secret_key, session_token;
    bool ok() const { return !access_key.empty() && !secret_key.empty(); }
};
// Environment first (AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY / AWS_SESSION_TOKEN, then S3-compatible object storage_S3_ACCESS_KEY / S3-compatible object storage_S3_SECRET_KEY, S3-compatible object storage_ACCESS_KEY_ID / S3-compatible object storage_SECRET_ACCESS_KEY),
// else the credentials file (an AWS-style INI with [default] aws_access_key_id / aws_secret_access_key, or KEY=VALUE lines with the same names). false + *err (never contains a secret).
bool s3_load_credentials(const std::string & file, s3_credentials * out, std::string * err);

// The one logging path of this module. Everything is redacted against the registered secrets first. The sink defaults to stderr; tests install their own.
void s3_log_register_secret(const std::string & secret);
void s3_log_clear_secrets();
std::string s3_redact(const std::string & s);
void s3_set_log_sink(std::function<void(const std::string &)> sink);
#if defined(__GNUC__) || defined(__clang__)
void s3_log(const char * fmt, ...) __attribute__((format(printf, 1, 2)));
#else
void s3_log(const char * fmt, ...);
#endif

// ---------------------------------------------------------------------------------------------------------------------------------
// client
// ---------------------------------------------------------------------------------------------------------------------------------
struct s3b_config {
    std::string endpoint;            // "https://s3.example.com" or "http://127.0.0.1:9000"
    std::string region = "us-east-1";
    std::string bucket;
    bool        path_style = true;   // false: virtual-hosted (https://<bucket>.<endpoint host>/key)
    s3_credentials cred;
    size_t      part_size  = 64u << 20;   // bytes; S3 minimum 5 MiB (the last part may be smaller)
    int         max_attempts = 6;
    int         backoff_ms   = 500;       // first retry delay, doubles (with jitter) up to backoff_max_ms
    int         backoff_max_ms = 30000;
    int         timeout_s    = 120;       // connect / read / write of one request (each socket operation)
    int         max_request_s = 1800;     // the deadline of one whole request: a store that dribbles a byte per timeout_s cannot hold the uploader forever
    size_t      max_body_bytes = 64u << 20;   // the most any response is allowed to hold in memory (manifests, listings, error bodies); a download to a file is bounded by the size it expects
    // TLS (https endpoints): the server certificate AND its host name are verified against the system CA store, or against ca_file (PEM bundle) when set. Nothing but an explicit
    // `insecure` turns that off, and it says so on every start.
    std::string ca_file;
    bool        insecure = false;
    bool        sha256_header = false;    // also send x-amz-checksum-sha256 of each part / object (AWS and recent Ceph/MinIO accept it; see the docs for provider support)
    bool        verify_etag   = true;     // compare the returned ETag with the MD5 (or multipart MD5-of-MD5s) computed locally; turn off for SSE-KMS buckets
    // TEST ONLY: called before every HTTP attempt with (method, path+query, attempt); a non-empty return aborts that attempt as a network error with that text
    std::function<std::string(const std::string &, const std::string &, int)> fault_hook;
    // TEST ONLY: called after a reply arrived, with (method, path+query, attempt, status); a non-empty return DISCARDS the reply as a network error although the store
    // already acted on the request (a connection dropped after the server processed it: the case a retry of COMPLETE or DELETE must survive)
    std::function<std::string(const std::string &, const std::string &, int, int)> after_hook;
};

struct s3_result {
    bool        ok = false;
    int         status = 0;          // HTTP status of the last attempt (0 = no response)
    std::string error;               // redacted, human readable
    int         attempts = 0;
    std::string etag;
};

struct s3_object { std::string key; uint64_t size = 0; std::string etag; };

class s3b_client {
public:
    explicit s3b_client(const s3b_config & c);
    const s3b_config & config() const { return cfg_; }

    s3_result upload_file(const std::string & key, const std::string & file, const std::map<std::string, std::string> & meta = {}, uint64_t * bytes_sent = nullptr);   // picks single / multipart, resumes parts
    s3_result put_bytes(const std::string & key, const std::string & data);
    s3_result get_bytes(const std::string & key, std::string * out);
    // Downloads to `dest` resuming a partial `dest` with a Range request; verifies the size, and the MD5 when the ETag is a plain MD5.
    s3_result download_file(const std::string & key, const std::string & dest, uint64_t expect_size = 0, const std::string & expect_sha256 = "");
    s3_result head_object(const std::string & key, uint64_t * size, std::string * etag);
    s3_result delete_object(const std::string & key);
    s3_result list(const std::string & prefix, const std::string & delimiter, std::vector<s3_object> * objects, std::vector<std::string> * prefixes);   // follows continuation tokens
    // Aborts the unfinished multipart uploads under key_prefix that were started more than older_than_s seconds ago (0 = all of them), following the listing's
    // key / upload-id markers over every page (a store lists at most 1000 per page); *aborted receives how many were aborted. An upload the trainer is still
    // writing is younger than any sane older_than_s: pass at least the longest time one checkpoint upload can take.
    s3_result abort_stale_uploads(const std::string & key_prefix, int64_t older_than_s = 0, int * aborted = nullptr);

private:
    struct reply {
        int status = 0;
        std::string body;
        std::map<std::string, std::string> headers;   // lowercase names
        std::string net_error;                        // set when no HTTP response arrived
        bool        fatal = false;                    // a failure no retry can cure (certificate verification): run() gives up at once
    };
    struct request {
        std::string method;
        std::string key;                                              // "" = the bucket itself
        std::vector<std::pair<std::string, std::string>> query;
        std::map<std::string, std::string> headers;                   // extra headers (lowercase), all of them are signed
        const char * body = nullptr;
        size_t       n    = 0;
        std::string  payload_sha256;                                  // hex; "" = UNSIGNED-PAYLOAD (https only) or computed here for small bodies
        std::function<bool(const char *, size_t)> sink;               // streamed response body (downloads); null = collect into reply.body
        std::function<void(int)> on_status;                           // called with the HTTP status before the first body byte reaches the sink
        uint64_t     max_sink_bytes = 0;                              // sink: stop (and fail) after this many body bytes of one response; 0 = cfg.max_body_bytes
    };
    reply do_request(const request & r, int attempt);
    s3_result run(const char * what, const std::function<reply(int)> & once, const std::function<bool(const reply &)> & success, reply * last);
    std::string object_path(const std::string & key) const;
    s3_result put_single(const std::string & key, const char * data, size_t n, const std::map<std::string, std::string> & meta);

    s3b_config   cfg_;
    std::string scheme_, host_header_, host_;
};

// ---------------------------------------------------------------------------------------------------------------------------------
// the checkpoint uploader and the restore
// ---------------------------------------------------------------------------------------------------------------------------------
struct s3_url { std::string bucket, prefix; };   // s3://bucket/some/prefix (no trailing slash in prefix)
bool s3_parse_url(const std::string & url, s3_url * out, std::string * err);

struct ckpt_backup_options {
    s3b_config   cfg;
    std::string prefix;          // key prefix inside the bucket
    int         keep_remote = 0; // > 0: keep the newest K checkpoints at the destination
    bool        async = true;    // upload from a background thread; false = block the caller until the upload is done
    int64_t     stale_upload_age_s = 0;   // > 0: once, at the start, abort the unfinished multipart uploads under the prefix older than this (paginated); 0 = never
    int         max_pending = 2; // async: checkpoints waiting beyond this many drop the OLDEST waiting one (a newer checkpoint supersedes it); never blocks the trainer
};

class ckpt_backup {
public:
    explicit ckpt_backup(const ckpt_backup_options & o);
    ~ckpt_backup();
    // The directory of a checkpoint just written (immutable from now on). Async: returns at once. Sync: uploads before returning.
    void enqueue(const std::string & ckpt_dir);
    // true while the checkpoint directory is queued or being read by the uploader (the saver must not delete it)
    bool pinned(const std::string & dir_name);
    // wait until everything queued has been uploaded (or failed); false on timeout
    bool flush(int timeout_s);
    bool failed() const { return failed_.load(); }
    std::string last_error();
    int  uploaded() const { return uploaded_.load(); }
    // one checkpoint directory, synchronously (also what the worker calls)
    bool upload_dir(const std::string & dir, std::string * err);
private:
    void loop();
    ckpt_backup_options o_;
    s3b_client           cl_;
    std::mutex          mu_;
    std::condition_variable cv_, idle_cv_;
    std::deque<std::string> q_;
    std::string         in_flight_;
    bool                stop_ = false;
    std::atomic<bool>   failed_{false};
    std::atomic<int>    uploaded_{0};
    std::string         err_;
    std::thread         th_;
};

// The only directory names a restore creates: ckpt-<10 digits>. A name from a listing is data from the store and never becomes a path otherwise.
bool s3_valid_ckpt_name(const std::string & name);

// Downloads a checkpoint to local_root/ckpt-<step>: `spec` is the s3 URL of one checkpoint directory (.../ckpt-0000000042) or of the prefix holding them (newest one with a
// manifest wins). Every file is checked against the manifest's SHA-256 before the directory appears under its final name. *dir_out = the local directory.
bool s3_restore_checkpoint(const s3b_config & cfg, const s3_url & url, const std::string & local_root, std::string * dir_out, std::string * err);
