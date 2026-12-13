#include "s3-backup.h"

#include "llama-ckpt.h"
#include "llama-hash.h"

#if defined(LLAMA_USE_HTTPLIB)
#include "http.h"

#endif

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <sys/stat.h>
#ifdef _WIN32
#include <direct.h>
#include <io.h>
#include <process.h>
#ifndef unlink
#define unlink _unlink
#endif
#else
#include <unistd.h>
#endif

// ---------------------------------------------------------------------------------------------------------------------------------
// SigV4
// ---------------------------------------------------------------------------------------------------------------------------------
std::string s3_uri_encode(const std::string & s, bool encode_slash) {
    static const char * hex = "0123456789ABCDEF";
    std::string o;
    for (unsigned char c : s) {
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == '~' || (c == '/' && !encode_slash)) o += (char) c;
        else { o += '%'; o += hex[c >> 4]; o += hex[c & 15]; }
    }
    return o;
}

std::string s3_amz_date_now() {
    time_t t = time(nullptr); struct tm g;
#ifdef _WIN32
    gmtime_s(&g, &t);
#else
    gmtime_r(&t, &g);
#endif
    char b[32]; strftime(b, sizeof b, "%Y%m%dT%H%M%SZ", &g);
    return b;
}

static std::string lower(std::string s) { for (auto & c : s) c = (char) tolower((unsigned char) c); return s; }
static std::string trim_collapse(const std::string & v) {
    std::string o; bool sp = false;
    for (char c : v) {
        if (c == ' ' || c == '\t') { sp = !o.empty(); continue; }
        if (sp) { o += ' '; sp = false; }
        o += c;
    }
    return o;
}

sigv4_output sigv4_sign(const sigv4_input & in) {
    sigv4_output o;
    std::vector<std::pair<std::string, std::string>> q;
    for (auto & kv : in.query) q.push_back({ s3_uri_encode(kv.first, true), s3_uri_encode(kv.second, true) });
    std::sort(q.begin(), q.end());
    std::string cq;
    for (size_t i = 0; i < q.size(); ++i) cq += (i ? "&" : "") + q[i].first + "=" + q[i].second;
    std::vector<std::pair<std::string, std::string>> h;
    for (auto & kv : in.headers) h.push_back({ lower(kv.first), trim_collapse(kv.second) });
    std::sort(h.begin(), h.end());
    std::string ch, sh;
    for (size_t i = 0; i < h.size(); ++i) { ch += h[i].first + ":" + h[i].second + "\n"; sh += (i ? ";" : "") + h[i].first; }
    o.signed_headers = sh;
    o.canonical_request = in.method + "\n" + in.canonical_uri + "\n" + cq + "\n" + ch + "\n" + sh + "\n" + in.payload_hash;
    const std::string date = in.amz_date.substr(0, 8);
    const std::string scope = date + "/" + in.region + "/" + in.service + "/aws4_request";
    o.string_to_sign = "AWS4-HMAC-SHA256\n" + in.amz_date + "\n" + scope + "\n" + sal_sha256_hex(o.canonical_request);
    std::string k = sal_hmac_sha256("AWS4" + in.secret_key, date);
    k = sal_hmac_sha256(k, in.region); k = sal_hmac_sha256(k, in.service); k = sal_hmac_sha256(k, "aws4_request");
    const std::string sig = sal_hmac_sha256(k, o.string_to_sign);
    o.signature = sal_hex(sig.data(), sig.size());
    o.authorization = "AWS4-HMAC-SHA256 Credential=" + in.access_key + "/" + scope + ", SignedHeaders=" + sh + ", Signature=" + o.signature;
    return o;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// credentials, redaction, logging
// ---------------------------------------------------------------------------------------------------------------------------------
static std::mutex g_log_mu;
static std::vector<std::string> g_secrets;
static std::function<void(const std::string &)> g_sink;

void s3_log_register_secret(const std::string & s) {
    if (s.size() < 4) return;   // a one-character "secret" would redact the world
    std::lock_guard<std::mutex> l(g_log_mu);
    if (std::find(g_secrets.begin(), g_secrets.end(), s) == g_secrets.end()) g_secrets.push_back(s);
}
void s3_log_clear_secrets() { std::lock_guard<std::mutex> l(g_log_mu); g_secrets.clear(); }
static std::string redact_locked(std::string s) {
    for (const auto & sec : g_secrets) {
        // the secret as is, and the forms it can take inside a URL or a header (percent-encoded, base64 of it)
        for (const std::string & form : { sec, s3_uri_encode(sec, true), s3_uri_encode(sec, false), sal_base64(sec.data(), sec.size()) }) {
            if (form.size() < 4) continue;
            for (size_t p = 0; (p = s.find(form, p)) != std::string::npos; p += 3) s.replace(p, form.size(), "***");
        }
    }
    return s;
}
std::string s3_redact(const std::string & s) { std::lock_guard<std::mutex> l(g_log_mu); return redact_locked(s); }
void s3_set_log_sink(std::function<void(const std::string &)> sink) { std::lock_guard<std::mutex> l(g_log_mu); g_sink = std::move(sink); }
void s3_log(const char * fmt, ...) {
    // format at full length (a fixed buffer would cut a secret in half BEFORE the redactor could recognise it, leaving its first characters in the log), redact, then bound
    va_list ap, ap2; va_start(ap, fmt); va_copy(ap2, ap);
    const int n = vsnprintf(nullptr, 0, fmt, ap); va_end(ap);
    std::vector<char> raw((size_t) std::max(0, n) + 1, '\0');   // + 1: the terminating NUL
    if (n > 0) vsnprintf(raw.data(), raw.size(), fmt, ap2);
    va_end(ap2);
    std::lock_guard<std::mutex> l(g_log_mu);
    std::string m = redact_locked(std::string(raw.data(), (size_t) std::max(0, n)));
    if (m.size() > 4096) m = m.substr(0, 4096) + "...";
    if (g_sink) g_sink(m); else fprintf(stderr, "%s\n", m.c_str());
}

static std::string getenv_s(const char * n) { const char * v = getenv(n); return v ? v : ""; }

bool s3_load_credentials(const std::string & file, s3_credentials * out, std::string * err) {
    s3_credentials c;
    c.access_key    = getenv_s("AWS_ACCESS_KEY_ID");
    c.secret_key    = getenv_s("AWS_SECRET_ACCESS_KEY");
    c.session_token = getenv_s("AWS_SESSION_TOKEN");
    if (!c.ok()) { c.access_key = getenv_s("S3-compatible object storage_S3_ACCESS_KEY"); c.secret_key = getenv_s("S3-compatible object storage_S3_SECRET_KEY"); }
    if (!c.ok()) { c.access_key = getenv_s("S3-compatible object storage_ACCESS_KEY_ID"); c.secret_key = getenv_s("S3-compatible object storage_SECRET_ACCESS_KEY"); }
    if (!c.ok() && !file.empty()) {
        struct stat st;
        if (stat(file.c_str(), &st) != 0) { if (err) *err = "cannot read the credentials file " + file; return false; }
        if (st.st_mode & 077) s3_log("backup: warning: the credentials file %s is readable by other users (chmod 600 it)", file.c_str());
        std::ifstream in(file);
        std::string line, section = "default";
        while (std::getline(in, line)) {
            line = trim_collapse(line);
            if (line.empty() || line[0] == '#' || line[0] == ';') continue;
            if (line[0] == '[') { const size_t e = line.find(']'); section = e == std::string::npos ? line.substr(1) : line.substr(1, e - 1); continue; }
            if (section != "default") continue;
            const size_t eq = line.find('=');
            if (eq == std::string::npos) continue;
            std::string k = lower(trim_collapse(line.substr(0, eq))), v = trim_collapse(line.substr(eq + 1));
            if (k == "aws_access_key_id" || k == "access_key" || k == "ovh_s3_access_key") c.access_key = v;
            else if (k == "aws_secret_access_key" || k == "secret_key" || k == "ovh_s3_secret_key") c.secret_key = v;
            else if (k == "aws_session_token" || k == "session_token") c.session_token = v;
        }
    }
    if (!c.ok()) {
        if (err) *err = "no S3 credentials: set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY (or S3-compatible object storage_S3_ACCESS_KEY / S3-compatible object storage_S3_SECRET_KEY) in the environment, or pass --backup-credentials FILE";
        return false;
    }
    s3_log_register_secret(c.secret_key);
    s3_log_register_secret(c.access_key);
    if (!c.session_token.empty()) s3_log_register_secret(c.session_token);
    *out = c;
    return true;
}

bool s3_parse_url(const std::string & url, s3_url * out, std::string * err) {
    if (url.compare(0, 5, "s3://") != 0) { if (err) *err = "expected s3://bucket/prefix, got '" + url + "'"; return false; }
    std::string r = url.substr(5);
    const size_t sl = r.find('/');
    out->bucket = r.substr(0, sl);
    out->prefix = sl == std::string::npos ? "" : r.substr(sl + 1);
    while (!out->prefix.empty() && out->prefix.back() == '/') out->prefix.pop_back();
    if (out->bucket.empty()) { if (err) *err = "no bucket in '" + url + "'"; return false; }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// small XML helpers (S3's responses are flat enough for this)
// ---------------------------------------------------------------------------------------------------------------------------------
static std::string xml_unescape(std::string s) {
    static const std::pair<const char *, const char *> t[] = { { "&lt;", "<" }, { "&gt;", ">" }, { "&quot;", "\"" }, { "&apos;", "'" }, { "&amp;", "&" } };
    for (auto & e : t) for (size_t p = 0; (p = s.find(e.first, p)) != std::string::npos; ++p) s.replace(p, strlen(e.first), e.second);
    return s;
}
static std::string xml_xesc(const std::string & s) { std::string o; for (char c : s) { if (c == '&') o += "&amp;"; else if (c == '<') o += "&lt;"; else if (c == '>') o += "&gt;"; else o += c; } return o; }
static std::string xml_first(const std::string & x, const std::string & tag) {
    const size_t a = x.find("<" + tag + ">");
    if (a == std::string::npos) return "";
    const size_t b = x.find("</" + tag + ">", a);
    if (b == std::string::npos) return "";
    return xml_unescape(x.substr(a + tag.size() + 2, b - a - tag.size() - 2));
}
static std::vector<std::string> xml_all(const std::string & x, const std::string & tag) {
    std::vector<std::string> v;
    for (size_t p = 0;;) {
        const size_t a = x.find("<" + tag + ">", p);
        if (a == std::string::npos) break;
        const size_t b = x.find("</" + tag + ">", a);
        if (b == std::string::npos) break;
        v.push_back(x.substr(a + tag.size() + 2, b - a - tag.size() - 2));
        p = b + tag.size() + 3;
    }
    return v;
}
static std::string strip_quotes(std::string s) { while (!s.empty() && s.front() == '"') s.erase(0, 1); while (!s.empty() && s.back() == '"') s.pop_back(); return s; }

// ---------------------------------------------------------------------------------------------------------------------------------
// client
// ---------------------------------------------------------------------------------------------------------------------------------
#if defined(LLAMA_USE_HTTPLIB)

s3b_client::s3b_client(const s3b_config & c) : cfg_(c) {
    std::string e = cfg_.endpoint;
    scheme_ = "https";
    if (e.compare(0, 8, "https://") == 0) e = e.substr(8);
    else if (e.compare(0, 7, "http://") == 0) { e = e.substr(7); scheme_ = "http"; }
    while (!e.empty() && e.back() == '/') e.pop_back();
    host_ = e;   // host[:port]
    std::string h = e;
    // the Host header httplib / servers see: the default port is not part of it
    if (scheme_ == "https" && h.size() > 4 && h.compare(h.size() - 4, 4, ":443") == 0) h.resize(h.size() - 4);
    if (scheme_ == "http" && h.size() > 3 && h.compare(h.size() - 3, 3, ":80") == 0) h.resize(h.size() - 3);
    host_header_ = cfg_.path_style ? h : cfg_.bucket + "." + h;
    if (scheme_ == "http") {
        std::string hn = host_.substr(0, host_.find(':'));
        const bool loopback = hn == "localhost" || hn == "127.0.0.1" || hn == "[::1]";
        if (!loopback) s3_log("backup: warning: the endpoint %s is plain http: the objects (checkpoints) travel unencrypted and unauthenticated; use an https endpoint", cfg_.endpoint.c_str());
    } else if (cfg_.insecure) {
        s3_log("backup: WARNING: TLS certificate verification is OFF (--backup-insecure): anyone on the path can read and alter the checkpoints; use --backup-ca-file instead");
    }
    if (cfg_.cred.ok()) { s3_log_register_secret(cfg_.cred.secret_key); s3_log_register_secret(cfg_.cred.access_key); if (!cfg_.cred.session_token.empty()) s3_log_register_secret(cfg_.cred.session_token); }
}

std::string s3b_client::object_path(const std::string & key) const {
    std::string p = cfg_.path_style ? "/" + s3_uri_encode(cfg_.bucket, false) : "";
    if (!key.empty()) p += "/" + s3_uri_encode(key, false);
    return p.empty() ? "/" : p;
}

s3b_client::reply s3b_client::do_request(const request & r, int attempt) {
    reply out;
    const std::string path = object_path(r.key);
    std::string qs;
    {   // the query string exactly as signed
        auto q = r.query;
        std::vector<std::pair<std::string, std::string>> enc;
        for (auto & kv : q) enc.push_back({ s3_uri_encode(kv.first, true), s3_uri_encode(kv.second, true) });
        std::sort(enc.begin(), enc.end());
        for (size_t i = 0; i < enc.size(); ++i) qs += (i ? "&" : "") + enc[i].first + "=" + enc[i].second;
    }
    if (cfg_.fault_hook) {
        const std::string f = cfg_.fault_hook(r.method, path + (qs.empty() ? "" : "?" + qs), attempt);
        if (!f.empty()) { out.net_error = f; return out; }
    }
    const bool tls = scheme_ == "https";
    std::string payload = r.payload_sha256;
    if (payload.empty()) payload = tls ? "UNSIGNED-PAYLOAD" : sal_sha256_hex(r.body ? r.body : "", r.body ? r.n : 0);
    std::vector<std::pair<std::string, std::string>> hdrs = { { "host", host_header_ }, { "x-amz-content-sha256", payload }, { "x-amz-date", s3_amz_date_now() } };
    if (!cfg_.cred.session_token.empty()) hdrs.push_back({ "x-amz-security-token", cfg_.cred.session_token });
    for (auto & kv : r.headers) hdrs.push_back({ kv.first, kv.second });
    sigv4_input si;
    si.method = r.method; si.canonical_uri = path; si.query = r.query; si.headers = hdrs; si.payload_hash = payload;
    for (auto & kv : hdrs) if (kv.first == "x-amz-date") si.amz_date = kv.second;
    si.region = cfg_.region; si.service = "s3"; si.access_key = cfg_.cred.access_key; si.secret_key = cfg_.cred.secret_key;
    const sigv4_output so = sigv4_sign(si);
    httplib::Headers h;
    // content-type is signed (it is in hdrs) but httplib sends its own Content-Type from the ctype argument of Put / Post: adding it here too would put the header on the
    // wire twice, which a real store folds into "application/xml, application/xml" and then fails the signature (some S3-compatible stores: 403 SignatureDoesNotMatch on every PUT / POST)
    for (auto & kv : hdrs) if (lower(kv.first) != "content-type") h.emplace(kv.first, kv.second);
    h.emplace("Authorization", so.authorization);

    httplib::Client cli(scheme_ + "://" + host_);
    cli.set_connection_timeout(cfg_.timeout_s); cli.set_read_timeout(cfg_.timeout_s); cli.set_write_timeout(cfg_.timeout_s);
    cli.set_keep_alive(false);
    cli.set_follow_location(false);   // a redirect is never followed: it would replay the signed request (and the checkpoint bytes) at a place the store names
    cli.set_max_timeout(std::chrono::seconds(std::max(1, cfg_.max_request_s)));
    if (tls) {
        if (cfg_.insecure) { cli.enable_server_certificate_verification(false); cli.enable_server_hostname_verification(false); }
        else {
            cli.enable_server_certificate_verification(true);
            cli.enable_server_hostname_verification(true);
            if (!cfg_.ca_file.empty()) cli.set_ca_cert_path(cfg_.ca_file);
        }
    }
    const std::string target = path + (qs.empty() ? "" : "?" + qs);
    httplib::Result res(nullptr, httplib::Error::Unknown);
    auto ctype = r.headers.count("content-type") ? r.headers.at("content-type") : std::string("application/octet-stream");
    bool sink_failed = false;
    bool too_big = false;
    if (r.method == "GET") {
        // every GET is streamed: into the caller's sink (a download), or into out.body up to cfg_.max_body_bytes (manifests, listings); an error body keeps its first 4 KiB
        int st = 0;
        uint64_t got = 0;
        const uint64_t cap = r.max_sink_bytes ? r.max_sink_bytes : cfg_.max_body_bytes;
        res = cli.Get(target, h, [&](const httplib::Response & rr) { st = rr.status; if (r.on_status) r.on_status(st); for (auto & kv : rr.headers) out.headers[lower(kv.first)] = kv.second; return true; },
                      [&](const char * d, size_t n) {
                          if (st >= 200 && st < 300) {
                              got += n;
                              if (got > cap) { too_big = true; return false; }
                              if (r.sink) { if (!r.sink(d, n)) { sink_failed = true; return false; } }
                              else out.body.append(d, n);
                          } else if (out.body.size() < 4096) out.body.append(d, std::min<size_t>(n, 4096 - out.body.size()));
                          return true;
                      });
    }
    else if (r.method == "PUT")    res = cli.Put(target, h, r.body ? r.body : "", r.n, ctype);
    else if (r.method == "POST")   res = cli.Post(target, h, r.body ? r.body : "", r.n, ctype);
    else if (r.method == "HEAD")   res = cli.Head(target, h);
    else if (r.method == "DELETE") res = cli.Delete(target, h);
    if (!res) {
        const httplib::Error e = res.error();
        if (too_big) out.net_error = "the response is larger than the " + std::to_string(r.max_sink_bytes ? r.max_sink_bytes : (uint64_t) cfg_.max_body_bytes) + " bytes this request allows";
        else if (sink_failed) out.net_error = "local write failed";
        else out.net_error = httplib::to_string(e);
        if (e == httplib::Error::SSLServerVerification || e == httplib::Error::SSLServerHostnameVerification || e == httplib::Error::SSLLoadingCerts) {
            out.fatal = true;
            out.net_error = "TLS certificate verification failed (" + httplib::to_string(e) + "): the server's certificate is not signed by a trusted CA or is not for " + host_header_ +
                            "; give the CA with --backup-ca-file FILE (a PEM bundle), or --backup-insecure to turn the check off (not recommended)";
        }
        if (too_big) out.fatal = true;   // the same hostile answer would come again
        return out;
    }
    if (cfg_.after_hook) {
        const std::string f = cfg_.after_hook(r.method, path + (qs.empty() ? "" : "?" + qs), attempt, res->status);
        if (!f.empty()) { out.net_error = f; return out; }
    }
    out.status = res->status;
    if (r.method != "GET") out.body = res->body.substr(0, cfg_.max_body_bytes);   // a PUT / POST answer is a small XML document; keep at most max_body_bytes of it
    for (auto & kv : res->headers) out.headers[lower(kv.first)] = kv.second;
    return out;
}

static bool retryable_status(int st) { return st == 408 || st == 429 || st == 500 || st == 502 || st == 503 || st == 504; }

s3_result s3b_client::run(const char * what, const std::function<reply(int)> & once, const std::function<bool(const reply &)> & success, reply * last) {
    s3_result r;
    static thread_local std::mt19937 rng{ std::random_device{}() };
    for (int a = 1; a <= std::max(1, cfg_.max_attempts); ++a) {
        reply rp = once(a);
        r.attempts = a; r.status = rp.status;
        if (last) *last = rp;
        if (rp.net_error.empty() && success(rp)) { r.ok = true; r.error.clear(); r.etag = strip_quotes(rp.headers.count("etag") ? rp.headers["etag"] : ""); return r; }
        std::string code = xml_first(rp.body, "Code"), msg = xml_first(rp.body, "Message");
        bool retry = !rp.net_error.empty() || retryable_status(rp.status) || code == "RequestTimeout" || code == "SlowDown" || code == "InternalError" || code == "BadDigest" || code == "XAmzContentSHA256Mismatch" || code == "IncompleteBody" || rp.status == 200;   // a 200 that failed the checks (wrong ETag, an <Error> in the body) is retried too: it is corruption in transit until it repeats
        r.error = std::string(what) + ": " + (rp.net_error.empty() ? "HTTP " + std::to_string(rp.status) + (code.empty() ? "" : " " + code) + (msg.empty() ? "" : " (" + msg + ")") : "network error: " + rp.net_error);
        r.error = s3_redact(r.error);
        if (code == "SignatureDoesNotMatch" || code == "InvalidAccessKeyId" || rp.status == 403) r.error += " [check the credentials, the region (--backup-region) and the endpoint; the clock must be within 15 minutes]";
        if (rp.status >= 300 && rp.status < 400) r.error += " [a redirect is not followed: check --backup-endpoint (the right region / host) and --backup-addressing]";
        if (rp.fatal) retry = false;
        if (!retry || a == std::max(1, cfg_.max_attempts)) return r;
        const int base = std::min(cfg_.backoff_max_ms, cfg_.backoff_ms << std::min(a - 1, 10));
        const int sleep_ms = base / 2 + (int) (rng() % (unsigned) std::max(1, base / 2 + 1));
        s3_log("backup: %s (attempt %d of %d), retrying in %d ms", r.error.c_str(), a, cfg_.max_attempts, sleep_ms);
        std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
    }
    return r;
}

static std::string md5_b64(const void * d, size_t n) { const std::string m = sal_md5_raw(d, n); return sal_base64(m.data(), m.size()); }
static std::string md5_hex(const void * d, size_t n) { const std::string m = sal_md5_raw(d, n); return sal_hex(m.data(), m.size()); }
static std::string sha256_b64(const void * d, size_t n) { const std::string m = sal_sha256_raw(std::string((const char *) d, n)); return sal_base64(m.data(), m.size()); }

s3_result s3b_client::put_single(const std::string & key, const char * data, size_t n, const std::map<std::string, std::string> & meta) {
    request rq; rq.method = "PUT"; rq.key = key; rq.body = data; rq.n = n;
    rq.headers["content-md5"] = md5_b64(data, n);
    rq.headers["content-type"] = "application/octet-stream";
    if (cfg_.sha256_header) rq.headers["x-amz-checksum-sha256"] = sha256_b64(data, n);
    for (auto & kv : meta) rq.headers["x-amz-meta-" + kv.first] = kv.second;
    const std::string want = md5_hex(data, n);
    reply last;
    s3_result r = run(("PUT " + key).c_str(), [&](int a) { return do_request(rq, a); },
                      [&](const reply & rp) { return rp.status == 200 && (!cfg_.verify_etag || strip_quotes(rp.headers.count("etag") ? rp.headers.at("etag") : want) == want); }, &last);
    if (!r.ok && last.status == 200 && cfg_.verify_etag) r.error = "PUT " + key + ": the ETag the store returned does not match the MD5 of what was sent";
    return r;
}

s3_result s3b_client::put_bytes(const std::string & key, const std::string & data) { return put_single(key, data.data(), data.size(), {}); }

s3_result s3b_client::get_bytes(const std::string & key, std::string * out) {
    request rq; rq.method = "GET"; rq.key = key;
    reply last;
    s3_result r = run(("GET " + key).c_str(), [&](int a) { return do_request(rq, a); }, [&](const reply & rp) { return rp.status == 200; }, &last);
    if (r.ok) *out = last.body;
    return r;
}

s3_result s3b_client::head_object(const std::string & key, uint64_t * size, std::string * etag) {
    request rq; rq.method = "HEAD"; rq.key = key;
    reply last;
    s3_result r = run(("HEAD " + key).c_str(), [&](int a) { return do_request(rq, a); }, [&](const reply & rp) { return rp.status == 200; }, &last);
    if (r.ok) {
        if (size) *size = strtoull(last.headers["content-length"].c_str(), nullptr, 10);
        if (etag) *etag = strip_quotes(last.headers["etag"]);
    }
    return r;
}

s3_result s3b_client::delete_object(const std::string & key) {
    request rq; rq.method = "DELETE"; rq.key = key;
    return run(("DELETE " + key).c_str(), [&](int a) { return do_request(rq, a); }, [&](const reply & rp) { return rp.status == 204 || rp.status == 200 || rp.status == 404; }, nullptr);
}

s3_result s3b_client::list(const std::string & prefix, const std::string & delimiter, std::vector<s3_object> * objects, std::vector<std::string> * prefixes) {
    std::string token;
    s3_result r;
    for (;;) {
        request rq; rq.method = "GET";
        rq.query = { { "list-type", "2" }, { "prefix", prefix } };
        if (!delimiter.empty()) rq.query.push_back({ "delimiter", delimiter });
        if (!token.empty()) rq.query.push_back({ "continuation-token", token });
        reply last;
        r = run("LIST", [&](int a) { return do_request(rq, a); }, [&](const reply & rp) { return rp.status == 200; }, &last);
        if (!r.ok) return r;
        for (auto & c : xml_all(last.body, "Contents")) { s3_object o; o.key = xml_first(c, "Key"); o.size = strtoull(xml_first(c, "Size").c_str(), nullptr, 10); o.etag = strip_quotes(xml_first(c, "ETag")); if (objects) objects->push_back(o); }
        for (auto & c : xml_all(last.body, "CommonPrefixes")) if (prefixes) prefixes->push_back(xml_first(c, "Prefix"));
        if (xml_first(last.body, "IsTruncated") != "true") break;
        token = xml_first(last.body, "NextContinuationToken");
        if (token.empty()) break;
    }
    return r;
}

// ---- multipart ----
static bool read_range(FILE * f, uint64_t off, size_t n, std::vector<char> * buf) {
    buf->resize(n);
#ifdef _WIN32
    if (_fseeki64(f, (int64_t) off, SEEK_SET) != 0) return false;
#else
    if (fseeko(f, (off_t) off, SEEK_SET) != 0) return false;
#endif
    return fread(buf->data(), 1, n, f) == n;
}

// "2026-12-05T10:11:12.000Z" -> seconds since the epoch (UTC); -1 when it does not parse
static int64_t parse_iso8601_utc(const std::string & s) {
    int Y, M, D, h, m, sec;
    if (sscanf(s.c_str(), "%d-%d-%dT%d:%d:%d", &Y, &M, &D, &h, &m, &sec) != 6) return -1;
    struct tm t = {};
    t.tm_year = Y - 1900; t.tm_mon = M - 1; t.tm_mday = D; t.tm_hour = h; t.tm_min = m; t.tm_sec = sec;
#ifdef _WIN32
    return (int64_t) _mkgmtime(&t);
#else
    return (int64_t) timegm(&t);
#endif
}

s3_result s3b_client::abort_stale_uploads(const std::string & key_prefix, int64_t older_than_s, int * aborted) {
    s3_result result;
    if (aborted) *aborted = 0;
    std::string key_marker, id_marker;
    const int64_t now = (int64_t) time(nullptr);
    std::set<std::string> seen;   // a store that keeps answering the same page must not loop us forever
    for (int page = 0; page < 100000; ++page) {
        request rq; rq.method = "GET"; rq.query = { { "uploads", "" }, { "prefix", key_prefix } };
        if (!key_marker.empty()) rq.query.push_back({ "key-marker", key_marker });
        if (!id_marker.empty())  rq.query.push_back({ "upload-id-marker", id_marker });
        reply last;
        result = run("LIST UPLOADS", [&](int a) { return do_request(rq, a); }, [&](const reply & rp) { return rp.status == 200; }, &last);
        if (!result.ok) return result;
        for (auto & u : xml_all(last.body, "Upload")) {
            const std::string key = xml_first(u, "Key"), id = xml_first(u, "UploadId");
            if (key.empty() || id.empty()) continue;
            if (older_than_s > 0) {   // keep what may still be written: no timestamp = unknown age = keep
                const int64_t t0 = parse_iso8601_utc(xml_first(u, "Initiated"));
                if (t0 < 0 || now - t0 < older_than_s) continue;
            }
            request ab; ab.method = "DELETE"; ab.key = key; ab.query = { { "uploadId", id } };
            s3_result ar = run("ABORT", [&](int a) { return do_request(ab, a); }, [&](const reply & rp) { return rp.status == 204 || rp.status == 200 || rp.status == 404; }, nullptr);
            if (ar.ok && aborted) ++*aborted;
            else if (!ar.ok) s3_log("backup: could not abort the stale upload of %s: %s", key.c_str(), ar.error.c_str());
        }
        if (xml_first(last.body, "IsTruncated") != "true") break;
        const std::string nk = xml_first(last.body, "NextKeyMarker"), ni = xml_first(last.body, "NextUploadIdMarker");
        if ((nk.empty() && ni.empty()) || !seen.insert(nk + "\n" + ni).second) break;
        key_marker = nk; id_marker = ni;
    }
    return result;
}

s3_result s3b_client::upload_file(const std::string & key, const std::string & file, const std::map<std::string, std::string> & meta, uint64_t * bytes_sent) {
    s3_result r;
    struct stat st;
    if (stat(file.c_str(), &st) != 0) { r.error = "cannot stat " + file; return r; }
    const uint64_t size = (uint64_t) st.st_size;
    FILE * f = fopen(file.c_str(), "rb");
    if (!f) { r.error = "cannot open " + file; return r; }
    struct closer { FILE * f; ~closer() { fclose(f); } } cl{ f };
    const size_t ps = std::max<size_t>(cfg_.part_size, 5u << 20);
    if (size <= ps) {
        std::vector<char> b;
        if (!read_range(f, 0, (size_t) size, &b)) { r.error = "cannot read " + file; return r; }
        r = put_single(key, b.data(), b.size(), meta);
        if (r.ok && bytes_sent) *bytes_sent += size;
        return r;
    }
    const uint64_t n_parts = (size + ps - 1) / ps;
    if (n_parts > 10000) { r.error = "the file needs " + std::to_string(n_parts) + " parts; raise --backup-part-mb (S3 allows 10000)"; return r; }
    // 1. an unfinished upload of this key from an earlier run?
    std::string upload_id;
    std::map<int, std::string> have;   // part number -> etag already at the store
    {
        request lu; lu.method = "GET"; lu.query = { { "uploads", "" }, { "prefix", key } };
        reply last;
        s3_result lr = run("LIST UPLOADS", [&](int a) { return do_request(lu, a); }, [&](const reply & rp) { return rp.status == 200; }, &last);
        if (lr.ok) {
            for (auto & u : xml_all(last.body, "Upload")) if (xml_first(u, "Key") == key) upload_id = xml_first(u, "UploadId");   // the last one listed
        }
        if (!upload_id.empty()) {
            int marker = 0;
            for (;;) {
                request lp; lp.method = "GET"; lp.key = key; lp.query = { { "uploadId", upload_id }, { "part-number-marker", std::to_string(marker) } };
                reply l2;
                s3_result pr = run("LIST PARTS", [&](int a) { return do_request(lp, a); }, [&](const reply & rp) { return rp.status == 200; }, &l2);
                if (!pr.ok) { upload_id.clear(); have.clear(); break; }
                for (auto & p : xml_all(l2.body, "Part")) have[atoi(xml_first(p, "PartNumber").c_str())] = strip_quotes(xml_first(p, "ETag")) + "|" + xml_first(p, "Size");
                if (xml_first(l2.body, "IsTruncated") != "true") break;
                marker = atoi(xml_first(l2.body, "NextPartNumberMarker").c_str());
            }
            if (!upload_id.empty()) s3_log("backup: resuming the unfinished upload of %s (%zu part(s) already at the store)", key.c_str(), have.size());
        }
    }
    if (upload_id.empty()) {
        request cr; cr.method = "POST"; cr.key = key; cr.query = { { "uploads", "" } };
        for (auto & kv : meta) cr.headers["x-amz-meta-" + kv.first] = kv.second;
        cr.headers["content-type"] = "application/octet-stream";
        reply last;
        r = run(("CREATE MULTIPART " + key).c_str(), [&](int a) { return do_request(cr, a); }, [&](const reply & rp) { return rp.status == 200 && !xml_first(rp.body, "UploadId").empty(); }, &last);
        if (!r.ok) return r;
        upload_id = xml_first(last.body, "UploadId");
    }
    // 2. the parts
    std::vector<std::string> etags((size_t) n_parts);
    std::string concat_md5;
    std::vector<char> buf;
    for (uint64_t pn = 1; pn <= n_parts; ++pn) {
        const uint64_t off = (pn - 1) * ps;
        const size_t len = (size_t) std::min<uint64_t>(ps, size - off);
        if (!read_range(f, off, len, &buf)) { r.ok = false; r.error = "cannot read " + file + " at " + std::to_string(off); return r; }
        const std::string mh = md5_hex(buf.data(), len);
        concat_md5 += sal_md5_raw(buf.data(), len);
        etags[(size_t) pn - 1] = mh;
        auto it = have.find((int) pn);
        if (it != have.end() && it->second == mh + "|" + std::to_string(len)) continue;   // this exact part is already there
        request pr; pr.method = "PUT"; pr.key = key; pr.query = { { "partNumber", std::to_string(pn) }, { "uploadId", upload_id } };
        pr.body = buf.data(); pr.n = len;
        pr.headers["content-md5"] = md5_b64(buf.data(), len);
        pr.headers["content-type"] = "application/octet-stream";
        if (cfg_.sha256_header) pr.headers["x-amz-checksum-sha256"] = sha256_b64(buf.data(), len);
        reply last;
        r = run(("PUT part " + std::to_string(pn) + " of " + key).c_str(), [&](int a) { return do_request(pr, a); },
                [&](const reply & rp) { return rp.status == 200 && (!cfg_.verify_etag || strip_quotes(rp.headers.count("etag") ? rp.headers.at("etag") : mh) == mh); }, &last);
        if (!r.ok) {
            if (last.status == 200) r.error = "PUT part " + std::to_string(pn) + " of " + key + ": the part's ETag does not match its MD5";
            s3_log("backup: upload of %s stopped at part %llu of %llu; the finished parts stay at the store and are reused by the next attempt", key.c_str(), (unsigned long long) pn, (unsigned long long) n_parts);
            return r;
        }
        if (bytes_sent) *bytes_sent += len;
    }
    // 3. complete
    std::string xml = "<CompleteMultipartUpload>";
    for (uint64_t pn = 1; pn <= n_parts; ++pn) xml += "<Part><PartNumber>" + std::to_string(pn) + "</PartNumber><ETag>\"" + xml_xesc(etags[(size_t) pn - 1]) + "\"</ETag></Part>";
    xml += "</CompleteMultipartUpload>";
    const std::string want_etag = md5_hex(concat_md5.data(), concat_md5.size()) + "-" + std::to_string(n_parts);
    request cp; cp.method = "POST"; cp.key = key; cp.query = { { "uploadId", upload_id } }; cp.body = xml.data(); cp.n = xml.size(); cp.headers["content-type"] = "application/xml";
    reply last;
    r = run(("COMPLETE " + key).c_str(), [&](int a) { return do_request(cp, a); },
            [&](const reply & rp) {
                if (rp.status != 200 || xml_first(rp.body, "Code").size()) return false;   // S3 can answer 200 with an <Error> body
                const std::string e = strip_quotes(xml_first(rp.body, "ETag"));
                return !cfg_.verify_etag || e.empty() || e == want_etag;
            }, &last);
    if (!r.ok && last.status == 200 && xml_first(last.body, "Code").empty()) r.error = "COMPLETE " + key + ": the final ETag does not match the multipart MD5 computed locally";
    if (!r.ok && r.attempts > 1 && (last.status == 404 || last.status == 200)) {
        // an earlier COMPLETE may have taken effect although its answer was lost / garbled: a retry then finds the upload gone. The object itself is the proof.
        uint64_t rs = 0; std::string re;
        if (head_object(key, &rs, &re).ok && rs == size && (re == want_etag || !cfg_.verify_etag)) { r.ok = true; r.error.clear(); }
    }
    if (r.ok) {   // the object must be there with the right size
        uint64_t rs = 0;
        s3_result h = head_object(key, &rs, nullptr);
        if (!h.ok || rs != size) { r.ok = false; r.error = "after COMPLETE " + key + " the store reports " + (h.ok ? std::to_string(rs) + " bytes, expected " + std::to_string(size) : h.error); }
    }
    return r;
}

// ---- download ----
s3_result s3b_client::download_file(const std::string & key, const std::string & dest, uint64_t expect_size, const std::string & expect_sha256) {
    s3_result r;
    for (int round = 1; round <= std::max(1, cfg_.max_attempts); ++round) {
        struct stat st;
        uint64_t have = stat(dest.c_str(), &st) == 0 ? (uint64_t) st.st_size : 0;
        if (expect_size && have > expect_size) { unlink(dest.c_str()); have = 0; }
        request rq; rq.method = "GET"; rq.key = key;
        bool skip_get = expect_size && have == expect_size;
        reply last;
        if (!skip_get) {
            FILE * out = nullptr;
            bool truncate_on_200 = false;
            // every attempt (including the retries inside run) continues from whatever the previous one left in the file
            auto once = [&](int a) {
                struct stat s2;
                const uint64_t cur = stat(dest.c_str(), &s2) == 0 ? (uint64_t) s2.st_size : 0;
                rq.headers.erase("range");
                if (cur > 0) rq.headers["range"] = "bytes=" + std::to_string(cur) + "-";
                truncate_on_200 = cur > 0;
                out = fopen(dest.c_str(), cur > 0 ? "ab" : "wb");
                if (!out) { reply e; e.net_error = "cannot write " + dest; return e; }
                rq.on_status = [&](int status) {
                    if (status == 200 && truncate_on_200) { fclose(out); out = fopen(dest.c_str(), "wb"); truncate_on_200 = false; }   // the store ignored the Range: take the whole body
                };
                // bounded by what the manifest says this file holds (a store that sends more is lying); a manifest download (no expected size) by max_body_bytes
                rq.max_sink_bytes = expect_size ? expect_size - std::min<uint64_t>(cur, expect_size) : (uint64_t) cfg_.max_body_bytes;
                rq.sink = [&](const char * d, size_t n) { return out && fwrite(d, 1, n, out) == n; };
                reply rp = do_request(rq, a);
                if (out) { fclose(out); out = nullptr; }
                return rp;
            };
            r = run(("GET " + key).c_str(), once, [&](const reply & rp) { return rp.status == 200 || rp.status == 206; }, &last);
            if (!r.ok) {
                if (last.status == 416) {   // the partial file is longer than the object (or the object is shorter than the manifest says): start over, and say so if it repeats
                    unlink(dest.c_str());
                    r.error = "GET " + key + ": the object at the store is shorter than expected (size mismatch)";
                    continue;
                }
                return r;
            }
        }
        uint64_t got = stat(dest.c_str(), &st) == 0 ? (uint64_t) st.st_size : 0;
        if (expect_size && got != expect_size) {
            if (got > expect_size) unlink(dest.c_str());
            s3_log("backup: %s: got %llu of %llu bytes, resuming", key.c_str(), (unsigned long long) got, (unsigned long long) expect_size);
            r.ok = false; r.error = "GET " + key + ": truncated (" + std::to_string(got) + " of " + std::to_string(expect_size) + " bytes)";
            continue;
        }
        if (!expect_sha256.empty()) {
            std::string hex, e2;
            if (!sal_sha256_file(dest, &hex, nullptr, &e2) || hex != expect_sha256) {
                unlink(dest.c_str());
                r.ok = false; r.error = "GET " + key + ": the downloaded bytes do not match the expected SHA-256 (corrupted in transit or at rest)";
                s3_log("backup: %s", r.error.c_str());
                continue;
            }
        }
        r.ok = true; r.error.clear();
        return r;
    }
    return r;
}

#else   // no httplib: the module compiles, every call says so

s3b_client::s3b_client(const s3b_config & c) : cfg_(c) {}
std::string s3b_client::object_path(const std::string &) const { return ""; }
s3b_client::reply s3b_client::do_request(const request &, int) { reply r; r.net_error = "built without httplib"; return r; }
s3_result s3b_client::run(const char *, const std::function<reply(int)> &, const std::function<bool(const reply &)> &, reply *) { s3_result r; r.error = "this build has no HTTP client (LLAMA_HTTPLIB=OFF)"; return r; }
s3_result s3b_client::put_single(const std::string &, const char *, size_t, const std::map<std::string, std::string> &) { return run("", nullptr, nullptr, nullptr); }
s3_result s3b_client::put_bytes(const std::string &, const std::string &) { return run("", nullptr, nullptr, nullptr); }
s3_result s3b_client::get_bytes(const std::string &, std::string *) { return run("", nullptr, nullptr, nullptr); }
s3_result s3b_client::head_object(const std::string &, uint64_t *, std::string *) { return run("", nullptr, nullptr, nullptr); }
s3_result s3b_client::delete_object(const std::string &) { return run("", nullptr, nullptr, nullptr); }
s3_result s3b_client::list(const std::string &, const std::string &, std::vector<s3_object> *, std::vector<std::string> *) { return run("", nullptr, nullptr, nullptr); }
s3_result s3b_client::abort_stale_uploads(const std::string &, int64_t, int *) { return run("", nullptr, nullptr, nullptr); }
s3_result s3b_client::upload_file(const std::string &, const std::string &, const std::map<std::string, std::string> &, uint64_t *) { return run("", nullptr, nullptr, nullptr); }
s3_result s3b_client::download_file(const std::string &, const std::string &, uint64_t, const std::string &) { return run("", nullptr, nullptr, nullptr); }

#endif

// ---------------------------------------------------------------------------------------------------------------------------------
// uploader
// ---------------------------------------------------------------------------------------------------------------------------------
static std::string base_name(const std::string & p) { const size_t s = p.find_last_of('/'); return s == std::string::npos ? p : p.substr(s + 1); }

ckpt_backup::ckpt_backup(const ckpt_backup_options & o) : o_(o), cl_(o.cfg) {
    if (o_.stale_upload_age_s > 0) {   // unfinished multipart uploads of crashed runs are billed until aborted; only the old ones, a resumable recent one is kept
        int n = 0;
        const s3_result r = cl_.abort_stale_uploads(o_.prefix.empty() ? std::string() : o_.prefix + "/", o_.stale_upload_age_s, &n);
        if (!r.ok) s3_log("backup: could not list the stale uploads: %s", r.error.c_str());
        else if (n > 0) s3_log("backup: aborted %d unfinished multipart upload(s) older than %lld s", n, (long long) o_.stale_upload_age_s);
    }
    if (o_.async) th_ = std::thread([this] { loop(); });
}
ckpt_backup::~ckpt_backup() {
    { std::lock_guard<std::mutex> l(mu_); stop_ = true; }
    cv_.notify_all();
    if (th_.joinable()) th_.join();
}
std::string ckpt_backup::last_error() { std::lock_guard<std::mutex> l(mu_); return err_; }

bool ckpt_backup::pinned(const std::string & name) {
    std::lock_guard<std::mutex> l(mu_);
    if (in_flight_ == name) return true;
    for (auto & d : q_) if (base_name(d) == name) return true;
    return false;
}

void ckpt_backup::enqueue(const std::string & dir) {
    if (!o_.async) {
        std::string e;
        if (!upload_dir(dir, &e)) { failed_ = true; std::lock_guard<std::mutex> l(mu_); err_ = e; s3_log("backup: FAILED: %s", e.c_str()); }
        return;
    }
    {
        std::lock_guard<std::mutex> l(mu_);
        q_.push_back(dir);
        while ((int) q_.size() > std::max(1, o_.max_pending)) {   // a newer checkpoint supersedes the oldest one that has not started: drop it, never block the trainer
            s3_log("backup: the uploader is behind; %s is skipped (a newer checkpoint replaces it)", base_name(q_.front()).c_str());
            q_.pop_front();
        }
    }
    cv_.notify_one();
}

void ckpt_backup::loop() {
    for (;;) {
        std::string dir;
        {
            std::unique_lock<std::mutex> l(mu_);
            cv_.wait(l, [&] { return stop_ || !q_.empty(); });
            if (q_.empty()) { if (stop_) return; continue; }
            dir = q_.front(); q_.pop_front();
            in_flight_ = base_name(dir);
        }
        std::string e;
        const bool ok = upload_dir(dir, &e);
        {
            std::lock_guard<std::mutex> l(mu_);
            in_flight_.clear();
            if (!ok) { failed_ = true; err_ = e; }
        }
        if (!ok) s3_log("backup: FAILED: %s", e.c_str());
        idle_cv_.notify_all();
    }
}

bool ckpt_backup::flush(int timeout_s) {
    std::unique_lock<std::mutex> l(mu_);
    return idle_cv_.wait_for(l, std::chrono::seconds(timeout_s), [&] { return q_.empty() && in_flight_.empty(); });
}

bool ckpt_backup::upload_dir(const std::string & dir, std::string * err) {
    const auto t0 = std::chrono::steady_clock::now();
    sckp_manifest m; std::string e2;
    if (!sckp_manifest_read(dir, &m, &e2)) { *err = "not uploading " + dir + ": " + e2; return false; }
    const std::string name = base_name(dir);
    const std::string base = (o_.prefix.empty() ? "" : o_.prefix + "/") + name + "/";
    uint64_t total = 0;
    for (const auto & f : m.files) {   // the state files first; the manifest is the commit marker and goes last
        uint64_t sent = 0;
        s3_result r = cl_.upload_file(base + f.name, dir + "/" + f.name, { { "sha256", f.sha256 } }, &sent);
        if (!r.ok) { *err = "upload of " + name + "/" + f.name + " failed after " + std::to_string(r.attempts) + " attempt(s): " + r.error; return false; }
        total += f.size;
    }
    std::string mtxt;
    { FILE * f = fopen((dir + "/manifest.json").c_str(), "rb"); if (!f) { *err = "cannot read " + dir + "/manifest.json"; return false; } char b[4096]; size_t n; while ((n = fread(b, 1, sizeof b, f)) > 0) mtxt.append(b, n); fclose(f); }
    s3_result r = cl_.put_bytes(base + "manifest.json", mtxt);
    if (!r.ok) { *err = "upload of " + name + "/manifest.json failed: " + r.error; return false; }
    // verify what is at the store: every object there with the manifest's size
    for (const auto & f : m.files) {
        uint64_t sz = 0;
        s3_result h = cl_.head_object(base + f.name, &sz, nullptr);
        if (!h.ok || sz != f.size) { *err = "verification of " + name + "/" + f.name + " failed: " + (h.ok ? "the store has " + std::to_string(sz) + " bytes, expected " + std::to_string(f.size) : h.error); return false; }
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    s3_log("backup: uploaded %s (%.1f MB in %.1f s, %.1f MB/s)", name.c_str(), total / 1e6, secs, secs > 0 ? total / 1e6 / secs : 0.0);
    uploaded_++;
    if (o_.keep_remote > 0) {   // remote retention: oldest first; the manifest goes first so a half-deleted checkpoint is never mistaken for a whole one
        std::vector<std::string> prefixes;
        s3_result lr = cl_.list((o_.prefix.empty() ? "" : o_.prefix + "/") + "ckpt-", "/", nullptr, &prefixes);
        if (lr.ok) {
            std::sort(prefixes.begin(), prefixes.end());
            for (size_t i = 0; i + (size_t) o_.keep_remote < prefixes.size(); ++i) {
                if (prefixes[i] == base) continue;
                std::vector<s3_object> objs;
                if (!cl_.list(prefixes[i], "", &objs, nullptr).ok) continue;
                std::sort(objs.begin(), objs.end(), [](const s3_object & a, const s3_object & b) { return (a.key.find("manifest.json") != std::string::npos) > (b.key.find("manifest.json") != std::string::npos); });
                for (auto & o : objs) cl_.delete_object(o.key);
                s3_log("backup: removed %s from the store (--backup-keep %d)", prefixes[i].c_str(), o_.keep_remote);
            }
        } else s3_log("backup: remote retention skipped: %s", lr.error.c_str());
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// restore
// ---------------------------------------------------------------------------------------------------------------------------------
bool s3_valid_ckpt_name(const std::string & n) {
    return n.size() == 15 && n.compare(0, 5, "ckpt-") == 0 && n.find_first_not_of("0123456789", 5) == std::string::npos;
}

bool s3_restore_checkpoint(const s3b_config & cfg, const s3_url & url, const std::string & local_root, std::string * dir_out, std::string * err) {
    s3b_client cl(cfg);
    std::string prefix = url.prefix;
    std::string name = base_name(prefix);
    if (name.compare(0, 5, "ckpt-") != 0) {   // a prefix holding checkpoints: the newest complete one (it has a manifest)
        std::vector<std::string> prefixes;
        const std::string lp = prefix.empty() ? "ckpt-" : prefix + "/ckpt-";
        s3_result lr = cl.list(lp, "/", nullptr, &prefixes);
        if (!lr.ok) { *err = lr.error; return false; }
        // the listing is data from the store: only "<asked prefix><10 digits>/" is a checkpoint; anything else (a prefix outside the one asked for, "..", a name that is not
        // ckpt-<10 digits>) is ignored and never becomes a local path
        std::vector<std::string> good;
        const std::string head = lp.substr(0, lp.size() - 5);   // the asked prefix with its trailing "/" ("" for a bucket-level restore)
        for (auto & p : prefixes) {
            const bool ok = p.size() == head.size() + 16 && p.compare(0, head.size(), head) == 0 && p.back() == '/' && s3_valid_ckpt_name(p.substr(head.size(), 15));
            if (ok) good.push_back(p);
            else s3_log("backup: the store listed '%s' as a checkpoint; that is not a checkpoint name under the prefix, ignored", p.c_str());
        }
        std::sort(good.rbegin(), good.rend());
        std::string chosen;
        for (auto & p : good) {
            uint64_t sz = 0;
            if (cl.head_object(p + "manifest.json", &sz, nullptr).ok) { chosen = p; break; }
            s3_log("backup: %s has no manifest (an unfinished upload); skipped", p.c_str());
        }
        if (chosen.empty()) { *err = "no complete checkpoint under s3://" + cfg.bucket + "/" + prefix + (good.size() < prefixes.size() ? " (the store listed names that are not checkpoint names: not a checkpoint name, ignored)" : ""); return false; }
        while (!chosen.empty() && chosen.back() == '/') chosen.pop_back();
        prefix = chosen; name = base_name(chosen);
    }
    if (!s3_valid_ckpt_name(name)) { *err = "'" + name + "' is not a checkpoint name (expected ckpt-<10 digits>)"; return false; }
#ifdef _WIN32
    _mkdir(local_root.c_str());
    const std::string tmp = local_root + "/.tmp-restore-" + name + "-" + std::to_string((long) _getpid()) + "-" + std::to_string((long long) std::chrono::steady_clock::now().time_since_epoch().count());
    if (_mkdir(tmp.c_str()) != 0) { *err = "cannot create a staging directory under " + local_root; return false; }
#else
    mkdir(local_root.c_str(), 0755);
    // a fresh, unpredictable staging directory (mkdtemp: no pre-planted symlink or directory can be reused)
    std::string tmpl = local_root + "/.tmp-restore-" + name + "-XXXXXX";
    std::vector<char> tb(tmpl.begin(), tmpl.end()); tb.push_back('\0');
    if (!mkdtemp(tb.data())) { *err = "cannot create a staging directory under " + local_root; return false; }
    const std::string tmp = tb.data();
#endif
    auto rm_tree = [](const std::string & d) { std::error_code ec; std::filesystem::remove_all(d, ec); };   // no shell: the names come partly from the store
    auto fail = [&](const std::string & m) { *err = m; rm_tree(tmp); return false; };
    s3_result r = cl.download_file(prefix + "/manifest.json", tmp + "/manifest.json", 0, "");
    if (!r.ok) return fail("downloading the manifest: " + r.error);
    sckp_manifest m; std::string e2;
    if (!sckp_manifest_read(tmp, &m, &e2)) return fail("the manifest from the store is not valid: " + e2);
    for (const auto & f : m.files) {
        r = cl.download_file(prefix + "/" + f.name, tmp + "/" + f.name, f.size, f.sha256);
        if (!r.ok) return fail("downloading " + f.name + ": " + r.error);
    }
    if (!sckp_verify(tmp, nullptr, &e2)) return fail("the downloaded checkpoint does not verify: " + e2);
    const std::string final_dir = local_root + "/" + name;
    if (sckp_verify(final_dir, nullptr, nullptr)) { rm_tree(tmp); *dir_out = final_dir; return true; }
    rm_tree(final_dir);
    if (rename(tmp.c_str(), final_dir.c_str()) != 0) return fail("cannot move the restored checkpoint into place");
    sckp_fsync_dir(local_root);
    *dir_out = final_dir;
    return true;
}
