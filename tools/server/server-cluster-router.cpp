#include "server-cluster-router.h"

#include "base64.hpp"
#include "fast-cache.h"
#include "http.h"
#include "log.h"
#include "llama-cls-v2.h"
#include "server-db.h"

#include <cpp-httplib/httplib.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

int64_t now_epoch_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

std::string to_lower_str(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    return s;
}

std::string trim_str(const std::string & s) {
    size_t b = 0;
    while (b < s.size() && std::isspace((unsigned char) s[b])) {
        ++b;
    }
    size_t e = s.size();
    while (e > b && std::isspace((unsigned char) s[e - 1])) {
        --e;
    }
    return s.substr(b, e - b);
}

std::string env_str(const char * name, const std::string & def = "") {
    const char * v = std::getenv(name);
    return (v && v[0] != '\0') ? std::string(v) : def;
}

bool env_bool(const char * name, bool def = false) {
    const std::string v = to_lower_str(env_str(name));
    if (v.empty()) return def;
    return v == "1" || v == "true" || v == "yes" || v == "on";
}

bool cluster_router_env_enabled() {
    const char * raw = std::getenv("LLAMA_CLUSTER_ENABLED");
    if (!raw || raw[0] == '\0') {
        return true;
    }
    const std::string v = to_lower_str(trim_str(raw));
    if (v == "0" || v == "false" || v == "off" || v == "no") {
        return false;
    }
    return v == "1" || v == "true" || v == "yes" || v == "on";
}

struct parsed_url {
    std::string scheme = "http";
    std::string host;
    int         port = 80;
    std::string base_path;
    bool        valid = false;
};

parsed_url parse_http_url(const std::string & raw) {
    parsed_url out;
    std::string s = trim_str(raw);
    if (s.empty()) return out;

    size_t pos = s.find("://");
    if (pos != std::string::npos) {
        out.scheme = to_lower_str(s.substr(0, pos));
        s = s.substr(pos + 3);
    } else {
        out.scheme = "http";
    }
    if (out.scheme != "http" && out.scheme != "https") {
        return out;
    }
    out.port = (out.scheme == "https") ? 443 : 80;

    size_t slash = s.find('/');
    std::string authority = (slash == std::string::npos) ? s : s.substr(0, slash);
    if (slash != std::string::npos) {
        out.base_path = s.substr(slash);
        while (!out.base_path.empty() && out.base_path.back() == '/') {
            out.base_path.pop_back();
        }
    }

    if (authority.empty()) return out;
    if (authority.front() == '[') {
        size_t close = authority.find(']');
        if (close == std::string::npos) return out;
        out.host = authority.substr(1, close - 1);
        if (close + 1 < authority.size() && authority[close + 1] == ':') {
            try {
                out.port = std::stoi(authority.substr(close + 2));
            } catch (...) {
                return out;
            }
        }
    } else {
        size_t colon = authority.rfind(':');
        if (colon != std::string::npos) {
            out.host = authority.substr(0, colon);
            try {
                out.port = std::stoi(authority.substr(colon + 1));
            } catch (...) {
                return out;
            }
        } else {
            out.host = authority;
        }
    }

    out.valid = !out.host.empty() && out.port > 0 && out.port <= 65535;
    return out;
}

std::string normalize_url(const std::string & raw) {
    auto u = parse_http_url(raw);
    if (!u.valid) return trim_str(raw);
    std::string host_fmt = (u.host.find(':') != std::string::npos) ? ("[" + u.host + "]") : u.host;
    return u.scheme + "://" + host_fmt + ":" + std::to_string(u.port) + u.base_path;
}

bool is_safe_path_id(const std::string & s) {
    if (s.empty() || s.size() > 128) return false;
    if (s[0] == '.') return false;
    if (s.find("..") != std::string::npos) return false;
    for (unsigned char c : s) {
        if (!std::isalnum(c) && c != '-' && c != '_' && c != '.') {
            return false;
        }
    }
    return true;
}

bool parse_ipv4_literal(const std::string & host, unsigned int out[4]) {
    unsigned int a = 0, b = 0, c = 0, d = 0;
    char trailing = '\0';
    if (std::sscanf(host.c_str(), "%u.%u.%u.%u%c", &a, &b, &c, &d, &trailing) != 4) {
        return false;
    }
    if (a > 255 || b > 255 || c > 255 || d > 255) {
        return false;
    }
    // Reject leading/trailing whitespace or weird formatting
    if (std::to_string(a) + "." + std::to_string(b) + "." + std::to_string(c) + "." + std::to_string(d) != host) {
        return false;
    }
    out[0] = a; out[1] = b; out[2] = c; out[3] = d;
    return true;
}

bool is_allowed_peer_url(const parsed_url & u) {
    if (!u.valid || u.host.empty()) return false;
    const std::string h = to_lower_str(trim_str(u.host));

    // Always block cloud metadata and link-local / unspecified addresses (SSRF guard)
    if (h == "0.0.0.0" || h == "::" || h == "metadata" || h == "metadata.google.internal") {
        return false;
    }
    if (h.rfind("fe80:", 0) == 0 || h.rfind("fe80::", 0) == 0) {
        return false;
    }

    unsigned int ip[4] = {0, 0, 0, 0};
    if (parse_ipv4_literal(h, ip)) {
        // Always block link-local / cloud metadata 169.254.0.0/16 and 0.0.0.0/8
        if (ip[0] == 169 && ip[1] == 254) return false;
        if (ip[0] == 0) return false;
        // Loopback 127.0.0.0/8
        if (ip[0] == 127) return true;
        // RFC1918 private LAN ranges (class A/B/C)
        if (ip[0] == 10) return true;
        if (ip[0] == 172 && ip[1] >= 16 && ip[1] <= 31) return true;
        if (ip[0] == 192 && ip[1] == 168) return true;
        return env_bool("LLAMA_CLUSTER_ALLOW_EXTERNAL_PEERS", false);
    }

    // Loopback / ULA IPv6 literals
    if (h == "::1" || h == "localhost") return true;
    if (h.find(':') != std::string::npos) {
        if (h.rfind("fc", 0) == 0 || h.rfind("fd", 0) == 0) return true;
        return env_bool("LLAMA_CLUSTER_ALLOW_EXTERNAL_PEERS", false);
    }

    auto ends_with = [&](const std::string & sfx) {
        return h.size() >= sfx.size() && h.compare(h.size() - sfx.size(), sfx.size(), sfx) == 0;
    };
    if (ends_with(".local") || ends_with(".lan") || ends_with(".home") || ends_with(".internal")) {
        return true;
    }
    // Single-label LAN hostnames (e.g. "worker-01") without dots; reject integer/hex IPv4 shorthands
    if (h.find('.') == std::string::npos) {
        const bool is_hex_num = (h.size() > 2 && h[0] == '0' && h[1] == 'x' &&
                                 std::all_of(h.begin() + 2, h.end(), [](unsigned char c) { return std::isxdigit(c) != 0; }));
        const bool is_dec_num = (!h.empty() &&
                                 std::all_of(h.begin(), h.end(), [](unsigned char c) { return std::isdigit(c) != 0; }));
        if (h.empty() || is_hex_num || is_dec_num) {
            return false;
        }
        return true;
    }

    return env_bool("LLAMA_CLUSTER_ALLOW_EXTERNAL_PEERS", false);
}

bool atomic_write_file(const std::string & path, const std::string & content, bool mode_0600, std::string & err) {
    try {
        fs::path p(path);
        if (p.has_parent_path()) {
            fs::create_directories(p.parent_path());
        }
        const std::string tmp = path + ".tmp." + std::to_string(now_epoch_ms());
#ifndef _WIN32
        const mode_t mode = mode_0600 ? 0600 : 0644;
        int fd = ::open(tmp.c_str(), O_CREAT | O_TRUNC | O_WRONLY, mode);
        if (fd < 0) {
            err = "failed to open temp file for writing: " + tmp;
            return false;
        }
        if (mode_0600) {
            ::fchmod(fd, 0600);
        }
        size_t written = 0;
        while (written < content.size()) {
            ssize_t n = ::write(fd, content.data() + written, content.size() - written);
            if (n < 0) {
                ::close(fd);
                ::unlink(tmp.c_str());
                err = "write failed: " + tmp;
                return false;
            }
            written += (size_t) n;
        }
        ::fsync(fd);
        ::close(fd);
        if (::rename(tmp.c_str(), path.c_str()) != 0) {
            ::unlink(tmp.c_str());
            err = "rename failed: " + path;
            return false;
        }
        if (mode_0600) {
            ::chmod(path.c_str(), 0600);
        }
#else
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            err = "failed to open temp file: " + tmp;
            return false;
        }
        ofs.write(content.data(), content.size());
        ofs.close();
        fs::rename(tmp, path);
#endif
        return true;
    } catch (const std::exception & e) {
        err = e.what();
        return false;
    }
}

std::string read_file_to_str(const std::string & path) {
    std::ifstream ifs(path);
    if (!ifs) return "";
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

std::string read_secret_file(const std::string & path) {
    std::ifstream ifs(path);
    if (!ifs) return "";
    std::string line;
    std::getline(ifs, line);
    return trim_str(line);
}

bool should_strip_cluster_proxy_header(const std::string & lower) {
    return lower == "connection"
        || lower == "keep-alive"
        || lower == "proxy-authenticate"
        || lower == "proxy-authorization"
        || lower == "te"
        || lower == "trailers"
        || lower == "transfer-encoding"
        || lower == "upgrade"
        || lower == "content-length"
        || lower == "access-control-allow-origin"
        || lower == "access-control-allow-credentials"
        || lower == "access-control-allow-methods"
        || lower == "access-control-allow-headers";
}

server_http_res_ptr make_json_res(int status, const json & body, const std::map<std::string, std::string> & extra_headers = {}) {
    auto res = std::make_unique<server_http_res>();
    res->status = status;
    res->content_type = "application/json; charset=utf-8";
    res->data = safe_json_to_str(body);
    res->headers = extra_headers;
    res->headers["Access-Control-Expose-Headers"] = "X-Llama-Routed-Node, X-Llama-Route-Reason, X-Llama-Request-Id";
    return res;
}

server_http_res_ptr make_error_res(int status, const std::string & message, const std::string & code = "", const std::string & type = "") {
    const std::string err_type = !type.empty() ? type : (status >= 500 ? "server_error" : "invalid_request_error");
    json err = {
        {"message", message},
        {"type",    err_type},
        {"code",    code.empty() ? json(status) : json(code)},
    };
    return make_json_res(status, {{"error", err}});
}

std::string basename_of(const std::string & path) {
    const size_t pos = path.find_last_of("/\\");
    return (pos == std::string::npos) ? path : path.substr(pos + 1);
}

bool model_matches_fast_cache(const std::set<std::string> & cache_keys, const std::string & model_id, const std::string & model_path) {
    if (cache_keys.empty()) return false;
    if (cache_keys.count(model_id)) return true;
    const std::string id_l = to_lower_str(model_id);
    const std::string bn_l = to_lower_str(basename_of(model_path));
    for (const auto & k : cache_keys) {
        const std::string kl = to_lower_str(k);
        if (kl == id_l || (!bn_l.empty() && (kl == bn_l || kl.find(bn_l) != std::string::npos || bn_l.find(kl) != std::string::npos))) {
            return true;
        }
        if (kl.find(id_l) != std::string::npos || id_l.find(kl) != std::string::npos) {
            return true;
        }
    }
    return false;
}

std::string sanitize_id(const std::string & raw) {
    std::string out;
    out.reserve(raw.size());
    for (unsigned char c : raw) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.') {
            out.push_back((char) c);
        } else {
            out.push_back('-');
        }
    }
    return out.empty() ? "node" : out;
}

// POSIX single-quote escaping with ASCII control-char stripping for safe shell interpolation.
std::string shell_quote(const std::string & raw) {
    std::string out;
    out.reserve(raw.size() + 2);
    out.push_back('\'');
    for (unsigned char c : raw) {
        if (c < 0x20 || c == 0x7f) {
            continue; // strip control chars & newlines
        }
        if (c == '\'') {
            out.append("'\\''");
        } else {
            out.push_back((char) c);
        }
    }
    out.push_back('\'');
    return out;
}

// Streaming HTTP proxy response tailored for /cluster/v1/* peer routing.
struct cluster_stream_proxy_res : server_http_res {
    struct msg_t {
        std::map<std::string, std::string> headers;
        int         status = 0;
        std::string data;
        std::string content_type;
    };

    std::function<void()> cleanup_pipes;
    std::function<void(int, int64_t)> on_done_cb;
    std::atomic<bool> completed{false};
    int64_t started_ms = 0;

    cluster_stream_proxy_res(
        const std::string & method,
        const parsed_url & target,
        const std::string & path_with_query,
        const std::map<std::string, std::string> & req_headers,
        const std::string & req_body,
        const std::string & bearer_token,
        const std::function<bool()> & should_stop,
        int32_t timeout_read,
        int32_t timeout_write,
        const std::string & routed_node,
        const std::string & route_reason,
        std::function<void(int, int64_t)> on_done,
        bool replace_auth = false)
        : on_done_cb(std::move(on_done)), started_ms(now_epoch_ms()) {

        std::shared_ptr<httplib::ClientImpl> cli;
        if (target.scheme == "https") {
#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
            cli = std::make_shared<httplib::SSLClient>(target.host, target.port);
#else
            this->status = 502;
            this->content_type = "application/json; charset=utf-8";
            this->data = safe_json_to_str({{"error", {{"message", "HTTPS peer proxy not compiled with OpenSSL"}, {"code", 502}}}});
            this->headers["X-Llama-Routed-Node"] = routed_node;
            this->headers["X-Llama-Route-Reason"] = route_reason;
            this->headers["Access-Control-Expose-Headers"] = "X-Llama-Routed-Node, X-Llama-Route-Reason, X-Llama-Request-Id";
            return;
#endif
        } else {
            cli = std::make_shared<httplib::ClientImpl>(target.host, target.port);
        }

        auto pipe = std::make_shared<server_pipe<msg_t>>();
        cli->set_connection_timeout(10, 0);
        cli->set_read_timeout(timeout_read, 0);
        cli->set_write_timeout(timeout_write, 0);

        this->status = 502;
        this->cleanup_pipes = [pipe, cli]() {
            pipe->close_read();
            pipe->close_write();
            cli->stop();
        };

        this->next = [pipe, should_stop](std::string & out) -> bool {
            msg_t msg;
            bool has_next = pipe->read(msg, should_stop);
            if (!msg.data.empty()) {
                out = std::move(msg.data);
            }
            return has_next;
        };

        auto make_header_msg = [](const httplib::Response & response) {
            msg_t msg;
            msg.status = response.status;
            for (const auto & [k, v] : response.headers) {
                const std::string low = to_lower_str(k);
                if (should_strip_cluster_proxy_header(low)) continue;
                if (low == "content-type") {
                    msg.content_type = v;
                    continue;
                }
                msg.headers[k] = v;
            }
            return msg;
        };

        auto headers_sent = std::make_shared<std::atomic<bool>>(false);

        httplib::Request hreq;
        hreq.method = method;
        hreq.path = target.base_path + path_with_query;
        hreq.body = req_body;
        bool has_auth = false;
        for (const auto & [k, v] : req_headers) {
            const std::string low = to_lower_str(k);
            if (low == "accept-encoding" || low == "transfer-encoding" || low == "content-length" || low == "host" || low == "connection") {
                continue;
            }
            if (low == "authorization") {
                if (replace_auth) {
                    continue;
                }
                has_auth = true;
            }
            hreq.set_header(k, v);
        }
        if ((replace_auth || !has_auth) && !bearer_token.empty()) {
            hreq.set_header("Authorization", "Bearer " + bearer_token);
        }
        if (hreq.get_header_value("Content-Type").empty() && !req_body.empty()) {
            hreq.set_header("Content-Type", "application/json");
        }
        hreq.response_handler = [pipe, headers_sent, make_header_msg](const httplib::Response & response) {
            headers_sent->store(true);
            return pipe->write(make_header_msg(response));
        };
        hreq.content_receiver = [pipe](const char * data, size_t len, size_t, size_t) {
            return pipe->write({{}, 0, std::string(data, len), ""});
        };

        std::thread([cli, pipe, hreq = std::move(hreq), headers_sent, make_header_msg]() mutable {
            auto result = cli->send(std::move(hreq));
            if (result.error() != httplib::Error::Success) {
                const std::string err_str = httplib::to_string(result.error());
                if (!headers_sent->load()) {
                    pipe->write({{}, 502, "", "application/json; charset=utf-8"});
                }
                pipe->write({{}, 0, safe_json_to_str({{"error", {{"message", "cluster peer proxy error: " + err_str}, {"code", 502}}}}), ""});
            } else if (!headers_sent->load()) {
                pipe->write(make_header_msg(*result));
            }
            pipe->close_write();
        }).detach();

        msg_t header;
        if (pipe->read(header, should_stop)) {
            this->status = header.status;
            this->headers = std::move(header.headers);
            if (!header.content_type.empty()) {
                this->content_type = std::move(header.content_type);
            }
        }
        this->headers["X-Llama-Routed-Node"] = routed_node;
        this->headers["X-Llama-Route-Reason"] = route_reason;
        this->headers["Access-Control-Expose-Headers"] = "X-Llama-Routed-Node, X-Llama-Route-Reason, X-Llama-Request-Id";
    }

    void on_complete() override {
        if (!completed.exchange(true)) {
            if (cleanup_pipes) cleanup_pipes();
            if (on_done_cb) {
                on_done_cb(this->status, now_epoch_ms() - started_ms);
            }
        }
    }

    ~cluster_stream_proxy_res() override {
        on_complete();
    }
};

} // namespace

//
// cluster_node_state helpers
//

std::string cluster_node_state_to_str(cluster_node_state s) {
    switch (s) {
        case cluster_node_state::ACTIVE:   return "active";
        case cluster_node_state::DRAIN:    return "drain";
        case cluster_node_state::DISABLED: return "disabled";
    }
    return "active";
}

bool cluster_node_state_from_str(const std::string & raw, cluster_node_state & out) {
    const std::string v = to_lower_str(trim_str(raw));
    if (v == "active" || v == "enabled") {
        out = cluster_node_state::ACTIVE;
        return true;
    }
    if (v == "drain" || v == "draining") {
        out = cluster_node_state::DRAIN;
        return true;
    }
    if (v == "disabled" || v == "disable" || v == "off") {
        out = cluster_node_state::DISABLED;
        return true;
    }
    return false;
}

//
// server_cluster_router lifecycle
//

server_cluster_router::server_cluster_router(const common_params & params)
    : config_dir_(env_str("LLAMA_CLUSTER_CONFIG_DIR"))
    , self_node_id_(env_str("LLAMA_CLUSTER_NODE_ID"))
    , self_url_(env_str("LLAMA_CLUSTER_SELF_URL"))
    , cluster_token_(env_str("LLAMA_CLUSTER_TOKEN"))
    , listen_port_(params.port > 0 ? params.port : 8080)
    , timeout_read_(params.timeout_read > 0 ? params.timeout_read : 600)
    , timeout_write_(params.timeout_write > 0 ? params.timeout_write : 600)
    , cloud_dry_run_(env_bool("LLAMA_CLUSTER_CLOUD_DRY_RUN", false))
    , cloud_allow_short_ttl_(env_bool("LLAMA_CLUSTER_CLOUD_ALLOW_SHORT_TTL", false))
    , featherless_api_base_(env_str("LLAMA_FEATHERLESS_API_URL", "https://api.featherless.ai"))
    , vastai_api_base_(env_str("LLAMA_VASTAI_API_URL", "https://console.vast.ai")) {

    // Config directory (defaults beside fast-cache.json, never touches shared NAS router json)
    if (config_dir_.empty()) {
        fs::path fc_cfg(llama_fast_cache::default_node_config_path());
        config_dir_ = fc_cfg.has_parent_path() ? fc_cfg.parent_path().string() : ".";
    }
    state_path_         = (fs::path(config_dir_) / "cluster-state.json").string();
    cloud_config_path_  = (fs::path(config_dir_) / "cloud-config.json").string();
    cloud_secrets_path_ = (fs::path(config_dir_) / "cloud-secrets.json").string();

    if (self_node_id_.empty()) {
        self_node_id_ = server_db_machine_id();
    }
    if (self_node_id_.empty()) {
        char hostbuf[256] = {};
#ifndef _WIN32
        if (::gethostname(hostbuf, sizeof(hostbuf) - 1) == 0 && hostbuf[0] != '\0') {
            self_node_id_ = hostbuf;
        }
#endif
    }
    if (self_node_id_.empty()) {
        self_node_id_ = "local-node";
    }

    if (self_url_.empty()) {
        self_url_ = "http://127.0.0.1:" + std::to_string(listen_port_);
    } else {
        self_url_ = normalize_url(self_url_);
    }

    if (cluster_token_.empty() && !params.api_keys.empty()) {
        cluster_token_ = params.api_keys.front();
    }

    const std::string poll_ms_env = env_str("LLAMA_CLUSTER_POLL_MS");
    if (!poll_ms_env.empty()) {
        try {
            poll_interval_ms_ = std::max(100, std::stoi(poll_ms_env));
        } catch (...) {}
    }

    const std::string wd_ms_env = env_str("LLAMA_CLUSTER_WATCHDOG_MS");
    if (!wd_ms_env.empty()) {
        try {
            watchdog_interval_ms_ = std::max(200, std::stoi(wd_ms_env));
        } catch (...) {}
    }

    // Seed self as a symmetric peer in the mesh
    {
        cluster_peer_info self_peer;
        self_peer.node_id = self_node_id_;
        self_peer.url = self_url_;
        self_peer.is_self = true;
        self_peer.online = true;
        self_peer.last_seen_ms = now_epoch_ms();
        peers_[self_node_id_] = std::move(self_peer);
    }

    // Load persisted participation states, pins, and peers
    load_state_from_disk();
    load_cloud_config_from_disk();

    // Parse static peers from LLAMA_CLUSTER_PEERS ("id=http://...,http://...")
    const std::string peers_env = env_str("LLAMA_CLUSTER_PEERS");
    if (!peers_env.empty()) {
        std::lock_guard<std::mutex> lk(mesh_mtx_);
        int auto_idx = 1;
        for (const auto & raw_item : string_split<std::string>(peers_env, ',')) {
            const std::string item = trim_str(raw_item);
            if (item.empty()) continue;
            std::string pid;
            std::string purl;
            const size_t eq = item.find('=');
            if (eq != std::string::npos && item.find("://") > eq) {
                pid = sanitize_id(trim_str(item.substr(0, eq)));
                purl = normalize_url(item.substr(eq + 1));
            } else {
                purl = normalize_url(item);
                auto parsed = parse_http_url(purl);
                pid = parsed.valid ? sanitize_id(parsed.host + "-" + std::to_string(parsed.port))
                                   : ("peer-" + std::to_string(auto_idx++));
            }
            if (purl.empty() || purl == self_url_ || pid == self_node_id_) {
                continue;
            }
            auto & p = peers_[pid];
            p.node_id = pid;
            p.url = purl;
            p.is_self = false;
            p.ephemeral = false;
        }
    }

    // Copy S3 defaults into cloud config if unset
    if (!params.s3.endpoint.empty()) {
        std::lock_guard<std::mutex> lk(cloud_mtx_);
        if (cloud_cfg_.s3_model_endpoint.empty()) cloud_cfg_.s3_model_endpoint = params.s3.endpoint;
        if (cloud_cfg_.s3_model_bucket.empty())   cloud_cfg_.s3_model_bucket = params.s3.bucket;
    }

    SRV_INF("cluster router initialized: enabled=%s self=%s url=%s peers=%zu config_dir=%s cloud_enabled=%s\n",
            cluster_router_env_enabled() ? "true" : "false",
            self_node_id_.c_str(), self_url_.c_str(), peers_.size(), config_dir_.c_str(),
            cloud_cfg_.enabled ? "true" : "false");
}

server_cluster_router::~server_cluster_router() {
    shutdown();
}

const std::string & server_cluster_router::self_node_id() const {
    return self_node_id_;
}

const std::string & server_cluster_router::self_url() const {
    return self_url_;
}

void server_cluster_router::start() {
    if (!cluster_router_env_enabled()) {
        SRV_INF("cluster router disabled via %s=0; skipping background threads\n", "LLAMA_CLUSTER_ENABLED");
        return;
    }
    if (running_.exchange(true)) return;

    poll_thread_ = std::thread([this]() {
        // Brief initial pause so local HTTP listener finishes binding
        {
            std::unique_lock<std::mutex> lk(stop_mtx_);
            stop_cv_.wait_for(lk, std::chrono::milliseconds(150), [this]() { return !running_.load(); });
        }
        while (running_.load()) {
            poll_once();
            std::unique_lock<std::mutex> lk(stop_mtx_);
            stop_cv_.wait_for(lk, std::chrono::milliseconds(poll_interval_ms_), [this]() { return !running_.load(); });
        }
    });

    watchdog_thread_ = std::thread([this]() {
        while (running_.load()) {
            cloud_watchdog_tick();
            std::unique_lock<std::mutex> lk(stop_mtx_);
            stop_cv_.wait_for(lk, std::chrono::milliseconds(watchdog_interval_ms_), [this]() { return !running_.load(); });
        }
    });
}

void server_cluster_router::shutdown() {
    if (!running_.exchange(false)) return;
    stop_cv_.notify_all();
    if (poll_thread_.joinable()) poll_thread_.join();
    if (watchdog_thread_.joinable()) watchdog_thread_.join();
}

//
// Persistence & Secrets Hygiene
//

void server_cluster_router::load_state_from_disk() {
    const std::string raw = read_file_to_str(state_path_);
    if (raw.empty()) return;
    try {
        json j = json::parse(raw);
        if (!j.is_object()) return;
        std::lock_guard<std::mutex> lk(mesh_mtx_);
        if (j.contains("nodes") && j.at("nodes").is_object()) {
            for (const auto & [nid, nj] : j.at("nodes").items()) {
                if (!nj.is_object()) continue;
                auto & p = peers_[nid];
                p.node_id = nid;
                if (nid == self_node_id_) {
                    p.is_self = true;
                    p.url = self_url_;
                } else if (nj.contains("url") && nj.at("url").is_string() && p.url.empty()) {
                    p.url = normalize_url(nj.at("url").get<std::string>());
                }
                if (nj.contains("ephemeral") && nj.at("ephemeral").is_boolean()) {
                    p.ephemeral = nj.at("ephemeral").get<bool>();
                }
                if (nj.contains("state") && nj.at("state").is_string()) {
                    cluster_node_state st = cluster_node_state::ACTIVE;
                    if (cluster_node_state_from_str(nj.at("state").get<std::string>(), st)) {
                        p.participation = st;
                    }
                }
                p.participation_updated_ms = nj.value("state_updated_ms", (int64_t) 0);
                if (nj.contains("pinned_models") && nj.at("pinned_models").is_array()) {
                    p.pinned_models.clear();
                    for (const auto & m : nj.at("pinned_models")) {
                        if (m.is_string()) p.pinned_models.insert(m.get<std::string>());
                    }
                }
            }
        }
    } catch (const std::exception & e) {
        SRV_WRN("cluster router: failed to parse %s: %s\n", state_path_.c_str(), e.what());
    }
}

void server_cluster_router::save_state_to_disk_locked() const {
    json nodes = json::object();
    for (const auto & [nid, p] : peers_) {
        json pins = json::array();
        for (const auto & m : p.pinned_models) pins.push_back(m);
        nodes[nid] = {
            {"url",              p.url},
            {"ephemeral",        p.ephemeral},
            {"state",            cluster_node_state_to_str(p.participation)},
            {"state_updated_ms", p.participation_updated_ms},
            {"pinned_models",    pins},
        };
    }
    json doc = {
        {"version",    1},
        {"self_node",  self_node_id_},
        {"updated_ms", now_epoch_ms()},
        {"nodes",      nodes},
    };
    std::string err;
    if (!atomic_write_file(state_path_, doc.dump(2) + "\n", false, err)) {
        SRV_WRN("cluster router: failed to persist state: %s\n", err.c_str());
    }
}

void server_cluster_router::load_cloud_config_from_disk() {
    std::lock_guard<std::mutex> lk(cloud_mtx_);
    // Defaults always start with master switch OFF and US-only ON
    cloud_cfg_ = cluster_cloud_config{};
    {
        const std::string raw = read_file_to_str(cloud_config_path_);
        if (!raw.empty()) {
            try {
                json j = json::parse(raw);
                if (j.is_object()) {
                    cloud_cfg_.enabled             = j.value("enabled", false);
                    cloud_cfg_.auto_burst          = j.value("auto_burst", false);
                    cloud_cfg_.featherless_enabled = j.value("featherless_enabled", false);
                    cloud_cfg_.vastai_enabled      = j.value("vastai_enabled", false);
                    cloud_cfg_.vastai_us_only      = true; // HARD ENFORCED
                    cloud_cfg_.max_instances       = std::clamp(j.value("max_instances", 1), 0, 16);
                    cloud_cfg_.max_hourly_usd      = std::max(0.0, j.value("max_hourly_usd", 2.50));
                    const int min_ttl              = cloud_allow_short_ttl_ ? 1 : 60;
                    cloud_cfg_.idle_ttl_sec        = std::max(min_ttl, j.value("idle_ttl_sec", 900));
                    cloud_cfg_.vastai_default_gpu  = j.value("vastai_default_gpu", std::string("RTX_4090"));
                    cloud_cfg_.s3_model_endpoint   = j.value("s3_model_endpoint", std::string());
                    cloud_cfg_.s3_model_bucket     = j.value("s3_model_bucket", std::string());
                }
            } catch (const std::exception & e) {
                SRV_WRN("cluster router: failed to parse cloud config %s: %s\n", cloud_config_path_.c_str(), e.what());
            }
        }
    }
    load_cloud_secrets_from_disk_locked();
}

void server_cluster_router::load_cloud_secrets_from_disk_locked() {
    featherless_key_stored_.clear();
    vastai_key_stored_.clear();
    const std::string raw = read_file_to_str(cloud_secrets_path_);
    if (raw.empty()) return;
    try {
        json j = json::parse(raw);
        if (j.is_object()) {
            featherless_key_stored_ = j.value("featherless_api_key", std::string());
            vastai_key_stored_      = j.value("vastai_api_key", std::string());
        }
    } catch (...) {
        // Never log secret parse details
    }
}

bool server_cluster_router::save_cloud_config_to_disk_locked(std::string & err) const {
    json doc = {
        {"enabled",             cloud_cfg_.enabled},
        {"auto_burst",          cloud_cfg_.auto_burst},
        {"featherless_enabled", cloud_cfg_.featherless_enabled},
        {"vastai_enabled",      cloud_cfg_.vastai_enabled},
        {"vastai_us_only",      true},
        {"max_instances",       cloud_cfg_.max_instances},
        {"max_hourly_usd",      cloud_cfg_.max_hourly_usd},
        {"idle_ttl_sec",        cloud_cfg_.idle_ttl_sec},
        {"vastai_default_gpu",  cloud_cfg_.vastai_default_gpu},
        {"s3_model_endpoint",   cloud_cfg_.s3_model_endpoint},
        {"s3_model_bucket",     cloud_cfg_.s3_model_bucket},
    };
    return atomic_write_file(cloud_config_path_, doc.dump(2) + "\n", false, err);
}

bool server_cluster_router::save_cloud_secrets_to_disk_locked(std::string & err) const {
    json doc = {
        {"featherless_api_key", featherless_key_stored_},
        {"vastai_api_key",      vastai_key_stored_},
    };
    return atomic_write_file(cloud_secrets_path_, doc.dump(2) + "\n", /*mode_0600=*/true, err);
}

server_cluster_router::secret_lookup server_cluster_router::resolve_provider_secret_locked(const std::string & provider) const {
    const std::string agentid_dir = env_str("LLAMA_AGENTID_SECRETS_DIR");
    if (provider == "featherless") {
        if (!featherless_key_stored_.empty()) {
            return {true, "config_file", featherless_key_stored_};
        }
        std::string ev = env_str("FEATHERLESS_API_KEY");
        if (!ev.empty()) {
            return {true, "env", ev};
        }
        std::vector<std::string> paths = {
            (fs::path(config_dir_) / "secrets" / "featherless_api_key").string(),
            "/run/secrets/featherless_api_key",
        };
        if (!agentid_dir.empty()) {
            paths.insert(paths.begin() + 1, (fs::path(agentid_dir) / "featherless_api_key").string());
        }
        for (const auto & p : paths) {
            if (p.empty()) continue;
            std::string v = read_secret_file(p);
            if (!v.empty()) return {true, "secret_file", v};
        }
    } else if (provider == "vastai") {
        if (!vastai_key_stored_.empty()) {
            return {true, "config_file", vastai_key_stored_};
        }
        std::string ev = env_str("VASTAI_API_KEY");
        if (ev.empty()) ev = env_str("VAST_API_KEY");
        if (!ev.empty()) {
            return {true, "env", ev};
        }
        std::vector<std::string> paths = {
            (fs::path(config_dir_) / "secrets" / "vastai_api_key").string(),
            "/run/secrets/vastai_api_key",
        };
        if (!agentid_dir.empty()) {
            paths.insert(paths.begin() + 1, (fs::path(agentid_dir) / "vastai_api_key").string());
        }
        for (const auto & p : paths) {
            if (p.empty()) continue;
            std::string v = read_secret_file(p);
            if (!v.empty()) return {true, "secret_file", v};
        }
    }
    return {false, "missing", ""};
}

bool server_cluster_router::is_us_region(const std::string & region) {
    const std::string r = to_lower_str(trim_str(region));
    if (r.empty()) return false;
    if (r == "us" || r == "usa" || r == "united states") return true;
    if (r.rfind("us-", 0) == 0 || r.rfind("us_", 0) == 0 || r.rfind("us ", 0) == 0) return true;
    auto ends_with = [&](const std::string & suffix) {
        return r.size() >= suffix.size() &&
               r.compare(r.size() - suffix.size(), suffix.size(), suffix) == 0;
    };
    if (ends_with(", us") || ends_with(", usa") || ends_with(", united states")) return true;
    return false;
}

std::string server_cluster_router::build_worker_bootstrap_script(const std::string & model, const std::string & instance_id) const {
    std::ostringstream ss;
    ss << "#!/usr/bin/env bash\n"
       << "set -euo pipefail\n"
       << "MODEL=" << shell_quote(model) << "\n"
       << "INSTANCE_ID=" << shell_quote(instance_id) << "\n"
       << "MESH_URL=" << shell_quote(self_url_) << "\n";
    if (!cloud_cfg_.s3_model_endpoint.empty() && !cloud_cfg_.s3_model_bucket.empty()) {
        ss << "# Pull model from OVH S3 bucket\n"
           << "S3_ENDPOINT=" << shell_quote(cloud_cfg_.s3_model_endpoint) << "\n"
           << "S3_BUCKET=" << shell_quote(cloud_cfg_.s3_model_bucket) << "\n"
           << "llama-server --host 0.0.0.0 --port 8080 --s3-endpoint \"$S3_ENDPOINT\" --s3-bucket \"$S3_BUCKET\" -m \"s3://${S3_BUCKET}/${MODEL}\" &\n";
    } else {
        ss << "# Pull model from Hugging Face\n"
           << "llama-server --host 0.0.0.0 --port 8080 -hf \"$MODEL\" &\n";
    }
    ss << "SERVER_PID=$!\n"
       << "for i in $(seq 1 120); do\n"
       << "  curl -sf http://127.0.0.1:8080/health && break\n"
       << "  sleep 2\n"
       << "done\n"
       << "PUBLIC_IP=$(curl -sf https://ifconfig.me || hostname -I | awk '{print $1}')\n"
       << "curl -sf -X POST \"${MESH_URL}/cluster/v1/nodes/register\" \\\n"
       << "  -H 'Content-Type: application/json' \\\n"
       << "  -H \"Authorization: Bearer ${LLAMA_CLUSTER_TOKEN:-}\" \\\n"
       << "  -d \"{\\\"node_id\\\":\\\"cloud-${INSTANCE_ID}\\\",\\\"url\\\":\\\"http://${PUBLIC_IP}:8080\\\",\\\"backend\\\":\\\"CUDA\\\",\\\"ephemeral\\\":true,\\\"cloud_worker\\\":true,\\\"cloud_instance_id\\\":\\\"${INSTANCE_ID}\\\"}\"\n"
       << "wait $SERVER_PID\n";
    return ss.str();
}

//
// HTTP Client helpers for Peer Mesh
//

server_cluster_router::http_result server_cluster_router::peer_http_get(
    const std::string & base_url,
    const std::string & path,
    int timeout_sec) const {
    http_result out;
    const auto u = parse_http_url(base_url);
    if (!u.valid) {
        out.error = "invalid peer URL: " + base_url;
        return out;
    }

    httplib::Headers hdrs;
    if (!cluster_token_.empty()) {
        hdrs.emplace("Authorization", "Bearer " + cluster_token_);
    }

    const std::string full_path = u.base_path + path;
    try {
        httplib::Result res;
        if (u.scheme == "https") {
#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
            httplib::SSLClient cli(u.host, u.port);
            cli.set_connection_timeout(timeout_sec, 0);
            cli.set_read_timeout(timeout_sec, 0);
            res = cli.Get(full_path, hdrs);
#else
            out.error = "HTTPS client not compiled with OpenSSL";
            return out;
#endif
        } else {
            httplib::Client cli(u.host, u.port);
            cli.set_connection_timeout(timeout_sec, 0);
            cli.set_read_timeout(timeout_sec, 0);
            res = cli.Get(full_path, hdrs);
        }
        if (!res) {
            out.error = httplib::to_string(res.error());
            return out;
        }
        out.ok = (res->status >= 200 && res->status < 300);
        out.status = res->status;
        out.body = res->body;
        for (const auto & [k, v] : res->headers) {
            out.headers[k] = v;
        }
    } catch (const std::exception & e) {
        out.error = e.what();
    }
    return out;
}

server_cluster_router::http_result server_cluster_router::peer_http_post_with_token(
    const std::string & base_url,
    const std::string & path,
    const std::string & body,
    const std::string & token,
    int timeout_sec) {
    http_result out;
    const auto u = parse_http_url(base_url);
    if (!u.valid) {
        out.error = "invalid peer URL: " + base_url;
        return out;
    }

    httplib::Headers hdrs;
    if (!token.empty()) {
        hdrs.emplace("Authorization", "Bearer " + token);
    }

    const std::string full_path = u.base_path + path;
    try {
        httplib::Result res;
        if (u.scheme == "https") {
#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
            httplib::SSLClient cli(u.host, u.port);
            cli.set_connection_timeout(timeout_sec, 0);
            cli.set_read_timeout(timeout_sec, 0);
            res = cli.Post(full_path, hdrs, body, "application/json");
#else
            out.error = "HTTPS client not compiled with OpenSSL";
            return out;
#endif
        } else {
            httplib::Client cli(u.host, u.port);
            cli.set_connection_timeout(timeout_sec, 0);
            cli.set_read_timeout(timeout_sec, 0);
            res = cli.Post(full_path, hdrs, body, "application/json");
        }
        if (!res) {
            out.error = httplib::to_string(res.error());
            return out;
        }
        out.ok = (res->status >= 200 && res->status < 300);
        out.status = res->status;
        out.body = res->body;
        for (const auto & [k, v] : res->headers) {
            out.headers[k] = v;
        }
    } catch (const std::exception & e) {
        out.error = e.what();
    }
    return out;
}

server_cluster_router::http_result server_cluster_router::peer_http_post(
    const std::string & base_url,
    const std::string & path,
    const std::string & body,
    int timeout_sec) const {
    return peer_http_post_with_token(base_url, path, body, cluster_token_, timeout_sec);
}

server_cluster_router::http_result server_cluster_router::peer_http_post_bytes(
    const std::string & base_url,
    const std::string & path,
    const std::string & body,
    const std::string & content_type,
    int timeout_sec) const {
    http_result out;
    const auto u = parse_http_url(base_url);
    if (!u.valid || !is_allowed_peer_url(u)) {
        out.error = "disallowed or invalid peer URL: " + base_url;
        return out;
    }

    httplib::Headers hdrs;
    if (!cluster_token_.empty()) {
        hdrs.emplace("Authorization", "Bearer " + cluster_token_);
    }

    const std::string full_path = u.base_path + path;
    try {
        httplib::Result res;
        if (u.scheme == "https") {
#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
            httplib::SSLClient cli(u.host, u.port);
            cli.set_connection_timeout(timeout_sec, 0);
            cli.set_read_timeout(timeout_sec, 0);
            cli.set_write_timeout(timeout_sec, 0);
            res = cli.Post(full_path, hdrs, body, content_type);
#else
            out.error = "HTTPS client not compiled with OpenSSL";
            return out;
#endif
        } else {
            httplib::Client cli(u.host, u.port);
            cli.set_connection_timeout(timeout_sec, 0);
            cli.set_read_timeout(timeout_sec, 0);
            cli.set_write_timeout(timeout_sec, 0);
            res = cli.Post(full_path, hdrs, body, content_type);
        }
        if (!res) {
            out.error = httplib::to_string(res.error());
            return out;
        }
        out.ok     = (res->status >= 200 && res->status < 300);
        out.status = res->status;
        out.body   = res->body;
        for (const auto & [k, v] : res->headers) {
            out.headers[k] = v;
        }
    } catch (const std::exception & e) {
        out.error = e.what();
    }
    return out;
}

//
// Peer Mesh Heartbeat & State Sync
//

void server_cluster_router::poll_once() {
    std::vector<std::tuple<std::string, std::string, bool>> targets;
    {
        std::lock_guard<std::mutex> lk(mesh_mtx_);
        for (const auto & [nid, p] : peers_) {
            if (!p.url.empty()) {
                targets.emplace_back(nid, p.url, p.is_self);
            }
        }
    }
    for (const auto & [nid, url, is_self] : targets) {
        poll_peer(nid, url, is_self);
    }
}

void server_cluster_router::poll_peer(const std::string & node_id, const std::string & url, bool is_self) {
    const int64_t ts = now_epoch_ms();
    auto health = peer_http_get(url, "/health", 2);
    if (!health.ok && health.status == 0) {
        std::lock_guard<std::mutex> lk(mesh_mtx_);
        auto it = peers_.find(node_id);
        if (it != peers_.end()) {
            it->second.last_poll_ms = ts;
            it->second.consecutive_failures++;
            if (it->second.consecutive_failures >= 2) {
                it->second.online = false;
            }
        }
        return;
    }

    auto models_res     = peer_http_get(url, "/v1/models", 2);
    auto slots_res      = peer_http_get(url, "/slots", 2);
    auto fast_cache_res = peer_http_get(url, "/v1/fast-cache/status", 2);
    auto describe_res   = peer_http_get(url, "/v1/fleet/describe", 2);
    auto ctx_index_res  = is_self ? http_result{} : peer_http_get(url, "/cluster/v1/contexts/index", 2);

    // Parse telemetry outside lock
    std::vector<cluster_model_entry> parsed_models;
    bool has_tp_active = false;
    std::string tp_group_id;
    int tp_size = 1;
    std::string tp_active_model;

    if (models_res.ok && !models_res.body.empty()) {
        json mj = json::parse_no_throw(models_res.body);
        if (!mj.is_discarded() && mj.is_object() && mj.contains("data") && mj.at("data").is_array()) {
            for (const auto & item : mj.at("data")) {
                if (!item.is_object()) continue;
                cluster_model_entry me;
                me.id = item.value("id", std::string());
                if (me.id.empty()) continue;

                // Status can be object {"value":"loaded"} or string "loaded"
                if (item.contains("status")) {
                    if (item.at("status").is_object()) {
                        me.status = to_lower_str(item.at("status").value("value", std::string("unloaded")));
                    } else if (item.at("status").is_string()) {
                        me.status = to_lower_str(item.at("status").get<std::string>());
                    }
                } else {
                    // Single-model /v1/models often omits status when loaded
                    me.status = "loaded";
                }

                me.path = item.value("path", std::string());
                if (me.path.empty() && item.contains("meta") && item.at("meta").is_object()) {
                    me.path = item.at("meta").value("path", std::string());
                }
                me.nas_backed = item.value("nas_backed", false) ||
                                (!me.path.empty() && (me.path.find("/mnt/nas") != std::string::npos ||
                                                      me.path.find("/nfs") != std::string::npos ||
                                                      llama_fast_cache::is_remote_or_slow_path(me.path)));
                me.hot_cached = item.value("hot_cached", false);
                me.kind = item.value("kind", std::string("chat"));
                if (item.contains("size_bytes") && item.at("size_bytes").is_number_integer()) {
                    me.size_bytes = item.at("size_bytes").get<uint64_t>();
                } else if (item.contains("meta") && item.at("meta").is_object()) {
                    me.size_bytes = item.at("meta").value("size", (uint64_t) 0);
                }
                me.tp_group = item.value("tp_group", std::string());
                me.tp_size  = item.value("tp_size", 1);
                if (!me.tp_group.empty() && me.tp_size >= 3 && me.status == "loaded") {
                    has_tp_active = true;
                    tp_group_id = me.tp_group;
                    tp_size = me.tp_size;
                    tp_active_model = me.id;
                }
                if (item.contains("meta") && item.at("meta").is_object()) {
                    me.meta = item.at("meta");
                }
                if (item.contains("architecture") && item.at("architecture").is_object()) {
                    me.architecture = item.at("architecture");
                }
                parsed_models.push_back(std::move(me));
            }
        }
    }

    int slots_busy = 0;
    int slots_total = 0;
    if (slots_res.ok && !slots_res.body.empty()) {
        json sj = json::parse_no_throw(slots_res.body);
        if (!sj.is_discarded() && sj.is_array()) {
            slots_total = (int) sj.size();
            for (const auto & s : sj) {
                if (s.is_object() && s.value("is_processing", false)) {
                    slots_busy++;
                }
            }
        }
    }

    bool fc_online = false;
    std::set<std::string> fc_keys;
    if (fast_cache_res.ok && !fast_cache_res.body.empty()) {
        json fj = json::parse_no_throw(fast_cache_res.body);
        if (!fj.is_discarded() && fj.is_object()) {
            fc_online = fj.value("online", false);
            if (fj.contains("entries") && fj.at("entries").is_array()) {
                for (const auto & e : fj.at("entries")) {
                    if (!e.is_object()) continue;
                    const std::string key = e.value("key", std::string());
                    if (!key.empty()) fc_keys.insert(key);
                    const std::string src = e.value("source_path", std::string());
                    if (!src.empty()) fc_keys.insert(basename_of(src));
                }
            }
        }
    }

    std::string backend;
    std::string gpu_name;
    bool is_blackwell = false;
    bool is_apple = false;
    uint64_t vram_free = 0;
    uint64_t vram_total = 0;
    bool has_image_cap = false;
    bool has_video_cap = false;
    std::string loaded_image_model;
    std::string loaded_video_model;
    bool npu_online = false;
    double npu_tops = 0.0;
    std::string npu_active_workload;
    double npu_utilization_pct = 0.0;

    if (describe_res.ok && !describe_res.body.empty()) {
        json dj = json::parse_no_throw(describe_res.body);
        if (!dj.is_discarded() && dj.is_object()) {
            if (dj.contains("backend") && dj.at("backend").is_string()) {
                backend = dj.at("backend").get<std::string>();
            }
            gpu_name = dj.value("gpu_name", std::string());
            has_image_cap = dj.value("has_image_cap", false);
            has_video_cap = dj.value("has_video_cap", false);
            loaded_image_model = dj.value("loaded_image_model", std::string());
            loaded_video_model = dj.value("loaded_video_model", std::string());
            // XDNA2 / NPU live telemetry (accepts both flat top-level fields and nested `npu` object)
            npu_online          = dj.value("npu_online", false);
            npu_tops            = dj.value("npu_tops", 0.0);
            npu_active_workload = dj.value("npu_active_workload", std::string());
            npu_utilization_pct = dj.value("npu_utilization_pct", 0.0);
            if (dj.contains("npu") && dj.at("npu").is_object()) {
                const auto & nj = dj.at("npu");
                npu_online          = nj.value("online", nj.value("npu_online", npu_online));
                npu_tops            = nj.value("tops", nj.value("npu_tops", npu_tops));
                npu_active_workload = nj.value("active_workload", nj.value("npu_active_workload", npu_active_workload));
                npu_utilization_pct = nj.value("utilization_pct", nj.value("npu_utilization_pct", npu_utilization_pct));
            }
            if (dj.contains("tp_group") && dj.at("tp_group").is_string()) {
                std::string tg = dj.at("tp_group").get<std::string>();
                if (!tg.empty()) {
                    tp_group_id = tg;
                    tp_size = std::max(tp_size, dj.value("tp_size", 1));
                    if (dj.value("tp_group_active", false)) {
                        has_tp_active = true;
                    }
                }
            }
            if (dj.contains("devices") && dj.at("devices").is_array()) {
                for (const auto & dev : dj.at("devices")) {
                    if (!dev.is_object()) continue;
                    if (dev.value("gpu", false) || vram_total == 0) {
                        const std::string b = dev.value("backend", std::string());
                        if (!b.empty() && backend.empty()) backend = b;
                        vram_free  += dev.value("memory_free_bytes", (uint64_t) 0);
                        vram_total += dev.value("memory_total_bytes", (uint64_t) 0);
                        const std::string dn = dev.value("name", std::string());
                        if (!dn.empty() && gpu_name.empty()) gpu_name = dn;
                    }
                }
            }
        }
    }

    const std::string bl = to_lower_str(backend + " " + gpu_name + " " + node_id);
    if (bl.find("blackwell") != std::string::npos || bl.find("rtx 50") != std::string::npos ||
        bl.find("rtx pro 6000") != std::string::npos || bl.find("cuda") != std::string::npos) {
        is_blackwell = (bl.find("blackwell") != std::string::npos || bl.find("rtx pro 6000") != std::string::npos || bl.find("rtx 50") != std::string::npos);
        if (backend.empty()) backend = "CUDA";
    }
    if (bl.find("metal") != std::string::npos || bl.find("apple") != std::string::npos || bl.find("m5") != std::string::npos) {
        is_apple = true;
        if (backend.empty()) backend = "Metal";
    }

    // Mark hot-cached models using fast-cache keys
    for (auto & m : parsed_models) {
        if (!m.hot_cached && fc_online && model_matches_fast_cache(fc_keys, m.id, m.path)) {
            m.hot_cached = true;
        }
    }

    // Merge into mesh state
    {
        std::lock_guard<std::mutex> lk(mesh_mtx_);
        auto it = peers_.find(node_id);
        if (it == peers_.end()) return;
        auto & p = it->second;
        p.online = true;
        p.consecutive_failures = 0;
        p.last_seen_ms = ts;
        p.last_poll_ms = ts;
        p.slots_busy = slots_busy;
        p.slots_total = slots_total;
        p.fast_cache_online = fc_online;
        p.fast_cache_keys = std::move(fc_keys);
        if (!backend.empty()) p.backend = backend;
        if (!gpu_name.empty()) p.gpu_name = gpu_name;
        if (is_blackwell) p.is_blackwell = true;
        if (is_apple) p.is_apple_silicon = true;
        if (vram_total > 0) {
            p.vram_free_bytes = vram_free;
            p.vram_total_bytes = vram_total;
        }
        if (has_image_cap) p.has_image_cap = true;
        if (has_video_cap) p.has_video_cap = true;
        if (!loaded_image_model.empty()) p.loaded_image_model = loaded_image_model;
        if (!loaded_video_model.empty()) p.loaded_video_model = loaded_video_model;
        if (describe_res.ok) {
            p.npu_online          = npu_online;
            p.npu_tops            = npu_tops;
            p.npu_active_workload = npu_active_workload;
            p.npu_utilization_pct = npu_utilization_pct;
        }
        if (!tp_group_id.empty()) {
            p.tp_group_id = tp_group_id;
            p.tp_size = tp_size;
            p.tp_group_active = has_tp_active;
            if (!tp_active_model.empty()) p.tp_active_model = tp_active_model;
        } else {
            p.tp_group_active = has_tp_active;
        }
        if (models_res.ok) {
            p.models = std::move(parsed_models);
        }

        // Merge peer context residency index
        if (ctx_index_res.ok && !ctx_index_res.body.empty()) {
            json cj = json::parse_no_throw(ctx_index_res.body);
            if (!cj.is_discarded() && cj.is_object() && cj.contains("contexts") && cj.at("contexts").is_array()) {
                for (const auto & item : cj.at("contexts")) {
                    if (!item.is_object()) continue;
                    const std::string cid = item.value("context_id", std::string());
                    const std::string nid = item.value("node_id", node_id);
                    const int64_t upd = item.value("updated_at_ms", ts);
                    if (cid.empty()) continue;
                    auto cit = contexts_.find(cid);
                    if (cit == contexts_.end() || upd > cit->second.updated_at_ms) {
                        contexts_[cid] = {cid, nid, item.value("model", std::string()), upd};
                    }
                }
            }
        }
    }
}

json server_cluster_router::build_sync_payload_locked() const {
    json nodes = json::object();
    for (const auto & [nid, p] : peers_) {
        json pins = json::array();
        for (const auto & m : p.pinned_models) pins.push_back(m);
        nodes[nid] = {
            {"url",              p.url},
            {"ephemeral",        p.ephemeral},
            {"cloud_worker",     p.cloud_worker},
            {"cloud_instance_id",p.cloud_instance_id},
            {"state",            cluster_node_state_to_str(p.participation)},
            {"state_updated_ms", p.participation_updated_ms},
            {"pinned_models",    pins},
        };
    }
    json ctxs = json::array();
    for (const auto & [cid, loc] : contexts_) {
        ctxs.push_back({
            {"context_id",    loc.context_id},
            {"node_id",       loc.node_id},
            {"model",         loc.model},
            {"updated_at_ms", loc.updated_at_ms},
        });
    }
    return {
        {"from_node", self_node_id_},
        {"timestamp_ms", now_epoch_ms()},
        {"nodes", nodes},
        {"contexts", ctxs},
    };
}

void server_cluster_router::apply_sync_payload(const json & payload) {
    if (!payload.is_object()) return;
    std::lock_guard<std::mutex> lk(mesh_mtx_);
    bool dirty = false;

    if (payload.contains("nodes") && payload.at("nodes").is_object()) {
        for (const auto & [raw_nid, nj] : payload.at("nodes").items()) {
            if (!nj.is_object()) continue;
            const std::string nid = sanitize_id(raw_nid);
            if (nid.empty()) continue;
            auto it = peers_.find(nid);
            if (it == peers_.end()) {
                if (nid == self_node_id_) continue;
                const std::string purl = normalize_url(nj.value("url", std::string()));
                const auto parsed_peer = parse_http_url(purl);
                if (!parsed_peer.valid || !is_allowed_peer_url(parsed_peer)) {
                    SRV_WRN("cluster sync: ignoring peer '%s' with disallowed URL '%s'\n", nid.c_str(), purl.c_str());
                    continue;
                }
                cluster_peer_info np;
                np.node_id = nid;
                np.url = purl;
                np.is_self = false;
                np.ephemeral = nj.value("ephemeral", true);
                np.cloud_worker = nj.value("cloud_worker", false);
                np.cloud_instance_id = nj.value("cloud_instance_id", std::string());
                peers_[nid] = std::move(np);
                it = peers_.find(nid);
                dirty = true;
            }
            auto & p = it->second;
            const int64_t incoming_ts = nj.value("state_updated_ms", (int64_t) 0);
            if (incoming_ts > p.participation_updated_ms && nj.contains("state") && nj.at("state").is_string()) {
                cluster_node_state st = cluster_node_state::ACTIVE;
                if (cluster_node_state_from_str(nj.at("state").get<std::string>(), st)) {
                    p.participation = st;
                    p.participation_updated_ms = incoming_ts;
                    dirty = true;
                }
            }
            if (nj.contains("pinned_models") && nj.at("pinned_models").is_array() && incoming_ts >= p.participation_updated_ms) {
                std::set<std::string> incoming_pins;
                for (const auto & m : nj.at("pinned_models")) {
                    if (m.is_string()) incoming_pins.insert(m.get<std::string>());
                }
                if (incoming_pins != p.pinned_models) {
                    p.pinned_models = std::move(incoming_pins);
                    dirty = true;
                }
            }
        }
    }

    if (payload.contains("contexts") && payload.at("contexts").is_array()) {
        for (const auto & item : payload.at("contexts")) {
            if (!item.is_object()) continue;
            const std::string cid = item.value("context_id", std::string());
            const std::string nid = item.value("node_id", std::string());
            const int64_t upd = item.value("updated_at_ms", (int64_t) 0);
            if (cid.empty() || nid.empty()) continue;
            auto cit = contexts_.find(cid);
            if (cit == contexts_.end() || upd > cit->second.updated_at_ms) {
                contexts_[cid] = {cid, nid, item.value("model", std::string()), upd};
            }
        }
    }

    if (dirty) {
        save_state_to_disk_locked();
    }
}

void server_cluster_router::broadcast_sync_async() {
    std::string payload_str;
    std::vector<std::string> urls;
    {
        std::lock_guard<std::mutex> lk(mesh_mtx_);
        payload_str = safe_json_to_str(build_sync_payload_locked());
        for (const auto & [nid, p] : peers_) {
            if (!p.is_self && p.online && !p.url.empty()) {
                urls.push_back(p.url);
            }
        }
    }
    if (urls.empty()) return;
    std::string token = cluster_token_;
    std::thread([urls = std::move(urls), payload_str = std::move(payload_str), token = std::move(token)]() {
        for (const auto & u : urls) {
            peer_http_post_with_token(u, "/cluster/v1/sync", payload_str, token, 2);
        }
    }).detach();
}

//
// Pin-Safe & TP-Group-Safe Smart Placement & Routing
//

uint64_t server_cluster_router::estimate_model_size_bytes(const cluster_peer_info & peer, const std::string & model) {
    for (const auto & m : peer.models) {
        if (m.id == model && m.size_bytes > 0) {
            return m.size_bytes;
        }
    }
    // Heuristic fallback from model name (e.g., "70B", "27B", "8B") if metadata omitted size_bytes
    const std::string low = to_lower_str(model);
    if (low.find("671b") != std::string::npos || low.find("405b") != std::string::npos || low.find("235b") != std::string::npos) {
        return 140ULL * 1024ULL * 1024ULL * 1024ULL;
    }
    if (low.find("120b") != std::string::npos || low.find("123b") != std::string::npos || low.find("70b") != std::string::npos || low.find("72b") != std::string::npos) {
        return 70ULL * 1024ULL * 1024ULL * 1024ULL;
    }
    if (low.find("32b") != std::string::npos || low.find("27b") != std::string::npos || low.find("30b") != std::string::npos) {
        return 20ULL * 1024ULL * 1024ULL * 1024ULL;
    }
    if (low.find("14b") != std::string::npos || low.find("8b") != std::string::npos || low.find("7b") != std::string::npos) {
        return 8ULL * 1024ULL * 1024ULL * 1024ULL;
    }
    return 0;
}

bool server_cluster_router::can_node_load_safely_locked(
    const cluster_peer_info & peer,
    const std::string & model,
    uint64_t model_size_bytes,
    std::string & reject_reason) const {

    // 1. NEVER tear down an active TP=3 group to auto-load a different model
    if (peer.tp_group_active && peer.tp_size >= 3 && !peer.tp_active_model.empty() && peer.tp_active_model != model) {
        reject_reason = "node belongs to active TP=3 group (" + peer.tp_group_id + ")";
        return false;
    }

    // 2. Check VRAM fit + pin protection:
    // If peer reports VRAM and model_size_bytes > vram_free_bytes, check whether unpinned non-TP loaded models
    // could free enough VRAM. NEVER evict pinned models!
    if (peer.vram_total_bytes > 0 && model_size_bytes > 0) {
        if (model_size_bytes > peer.vram_total_bytes) {
            reject_reason = "model exceeds node total VRAM";
            return false;
        }
        if (model_size_bytes > peer.vram_free_bytes) {
            uint64_t reclaimable = 0;
            bool has_pinned_resident = false;
            for (const auto & m : peer.models) {
                if (m.status != "loaded" && m.status != "sleeping") continue;
                if (m.id == model) return true;
                if (peer.pinned_models.count(m.id)) {
                    has_pinned_resident = true;
                    continue; // PINNED: NEVER EVICT
                }
                if (m.tp_size >= 3) {
                    continue; // TP=3: NEVER TEAR DOWN
                }
                reclaimable += (m.size_bytes > 0 ? m.size_bytes : (peer.vram_total_bytes - peer.vram_free_bytes));
            }
            if (peer.vram_free_bytes + reclaimable < model_size_bytes) {
                reject_reason = has_pinned_resident
                    ? "insufficient VRAM without evicting pinned model"
                    : "insufficient free VRAM";
                return false;
            }
        }
    } else {
        // Even if VRAM numbers are unreported (e.g. lightweight mock), if the node already has a DIFFERENT
        // pinned model loaded and no spare VRAM advertised, protect the pinned model!
        if (peer.vram_free_bytes == 0 && !peer.pinned_models.empty()) {
            for (const auto & m : peer.models) {
                if (m.status == "loaded" && m.id != model && peer.pinned_models.count(m.id)) {
                    reject_reason = "node holds pinned model '" + m.id + "'";
                    return false;
                }
            }
        }
    }
    return true;
}

double server_cluster_router::score_node_for_autoload_locked(
    const cluster_peer_info & peer,
    const std::string & request_kind,
    const std::string & model,
    uint64_t model_size_bytes) const {

    constexpr uint64_t GIB = 1024ULL * 1024ULL * 1024ULL;
    double score = 100.0;

    // Penalize busy nodes
    score -= (double) (peer.inflight_requests * 80 + peer.slots_busy * 60);

    // Local USB4/NVMe fast-cache hit bonus!
    bool hot = false;
    for (const auto & m : peer.models) {
        if (m.id == model && m.hot_cached) {
            hot = true;
            break;
        }
    }
    if (!hot && peer.fast_cache_online && model_matches_fast_cache(peer.fast_cache_keys, model, "")) {
        hot = true;
    }
    if (hot) {
        score += 1000.0;
    }

    // Workload-specific hardware affinity
    if (request_kind == "image" || request_kind == "video") {
        if (peer.is_blackwell || to_lower_str(peer.backend) == "cuda") score += 900.0;
        if (request_kind == "image" && (peer.has_image_cap || !peer.loaded_image_model.empty())) score += 500.0;
        if (request_kind == "video" && (peer.has_video_cap || !peer.loaded_video_model.empty())) score += 500.0;
        // Hardware-matched LTX-2.5 quant variant affinity
        if (request_kind == "video") {
            const std::string ml = to_lower_str(model);
            const std::string gl = to_lower_str(peer.gpu_name);
            const std::string bl = to_lower_str(peer.backend);
            const bool is_bw_spark = peer.is_blackwell ||
                gl.find("blackwell") != std::string::npos ||
                gl.find("dgx spark") != std::string::npos ||
                gl.find("gb10") != std::string::npos ||
                gl.find("sm_120") != std::string::npos ||
                gl.find("sm_121") != std::string::npos;
            const bool is_strix_m5 = peer.is_apple_silicon ||
                bl == "kiln" || bl == "metal" ||
                gl.find("strix") != std::string::npos ||
                gl.find("gfx1151") != std::string::npos ||
                gl.find("m5") != std::string::npos;
            if (is_bw_spark && ml.find("nvfp4") != std::string::npos) {
                score += 650.0;
            }
            if (is_strix_m5 && (ml.find("pq4_2") != std::string::npos ||
                                ml.find("pq4-2") != std::string::npos ||
                                ml.find("convrot") != std::string::npos)) {
                score += 600.0;
            }
        }
    } else if (model_size_bytes > 60ULL * GIB) {
        // Large models (>60 GiB) -> TP=3 group or Blackwell / high-VRAM
        if (peer.tp_size >= 3 || !peer.tp_group_id.empty()) score += 800.0;
        if (peer.is_blackwell) score += 600.0;
        if (peer.vram_free_bytes >= model_size_bytes) score += 300.0;
    } else if (model_size_bytes > 0 && model_size_bytes <= 35ULL * GIB) {
        // Small/medium models (<=35 GiB) -> fast-cache hit / Apple M5 Pro / least-busy node
        if (peer.is_apple_silicon || to_lower_str(peer.backend) == "metal") score += 350.0;
        if (hot) score += 400.0;
    }

    // Prefer more free VRAM as tie-breaker
    score += std::min(200.0, (double) peer.vram_free_bytes / (double) GIB);
    // Prefer local node slightly on exact tie to save a network hop
    if (peer.is_self) score += 5.0;

    return score;
}

cluster_route_decision server_cluster_router::select_route(
    const std::string & request_kind,
    const std::string & model,
    const std::string & context_id,
    uint64_t            model_size_hint_bytes) {

    cluster_route_decision dec;
    if (!cluster_router_env_enabled()) {
        dec.ok            = false;
        dec.http_status   = 503;
        dec.error_code    = "cluster_disabled";
        dec.error_message = "cluster router disabled via LLAMA_CLUSTER_ENABLED=0";
        return dec;
    }
    std::vector<std::string> rejection_notes;

    {
        std::lock_guard<std::mutex> lk(mesh_mtx_);

        // Resolve estimated size across all peers if caller didn't pass one
        uint64_t est_size = model_size_hint_bytes;
        if (est_size == 0 && !model.empty()) {
            for (const auto & [nid, p] : peers_) {
                uint64_t s = estimate_model_size_bytes(p, model);
                if (s > est_size) est_size = s;
            }
        }

        // ------------------------------------------------------------------
        // Tier 1: Sticky Context Affinity (context_sticky)
        // ------------------------------------------------------------------
        if (!context_id.empty()) {
            auto cit = contexts_.find(context_id);
            if (cit != contexts_.end()) {
                auto pit = peers_.find(cit->second.node_id);
                if (pit != peers_.end()) {
                    const auto & p = pit->second;
                    if (p.online && p.participation == cluster_node_state::ACTIVE) {
                        bool model_ok = model.empty() || cit->second.model.empty() || cit->second.model == model;
                        if (!model_ok) {
                            for (const auto & m : p.models) {
                                if (m.id == model) { model_ok = true; break; }
                            }
                        }
                        if (model_ok) {
                            dec.ok = true;
                            dec.node_id = p.node_id;
                            dec.target_url = p.url;
                            dec.route_reason = "context_sticky";
                            return dec;
                        }
                    } else {
                        rejection_notes.push_back("sticky context node '" + p.node_id + "' is " +
                            (!p.online ? "offline" : cluster_node_state_to_str(p.participation)));
                    }
                }
            }
        }

        // ------------------------------------------------------------------
        // Tier 2: Loaded Hit on Least-Busy Active Node/TP-Group (loaded_hit)
        // ------------------------------------------------------------------
        {
            const cluster_peer_info * best = nullptr;
            int64_t best_load = std::numeric_limits<int64_t>::max();
            uint64_t best_vram = 0;

            for (const auto & [nid, p] : peers_) {
                if (!p.online || p.participation != cluster_node_state::ACTIVE) continue;

                bool is_loaded = false;
                if (request_kind == "image") {
                    if (!model.empty() && p.loaded_image_model == model) is_loaded = true;
                    else if (model.empty() && !p.loaded_image_model.empty()) is_loaded = true;
                } else if (request_kind == "video") {
                    if (!model.empty() && p.loaded_video_model == model) is_loaded = true;
                    else if (model.empty() && !p.loaded_video_model.empty()) is_loaded = true;
                }
                if (!is_loaded) {
                    for (const auto & m : p.models) {
                        if (m.status == "loaded" && (model.empty() || m.id == model)) {
                            is_loaded = true;
                            break;
                        }
                    }
                }
                // Context creation without explicit model: prefer least-busy Active node
                if (!is_loaded && request_kind == "context" && model.empty()) {
                    is_loaded = true;
                }

                if (!is_loaded) continue;

                const int64_t load = (int64_t) p.inflight_requests * 100 + (int64_t) p.slots_busy * 100;
                if (!best || load < best_load || (load == best_load && p.vram_free_bytes > best_vram)) {
                    best = &p;
                    best_load = load;
                    best_vram = p.vram_free_bytes;
                }
            }

            if (best) {
                dec.ok = true;
                dec.node_id = best->node_id;
                dec.target_url = best->url;
                dec.route_reason = "loaded_hit";
                return dec;
            }
        }

        // ------------------------------------------------------------------
        // Tier 3: Smart Auto-Load on Best-Fit Active Node (auto_loaded)
        // ------------------------------------------------------------------
        {
            const cluster_peer_info * best = nullptr;
            double best_score = -1e18;

            for (const auto & [nid, p] : peers_) {
                if (!p.online) continue;
                if (p.participation != cluster_node_state::ACTIVE) {
                    rejection_notes.push_back(nid + ":" + cluster_node_state_to_str(p.participation));
                    continue;
                }

                bool has_model = model.empty();
                if (!has_model) {
                    for (const auto & m : p.models) {
                        if (m.id == model) { has_model = true; break; }
                    }
                    if (!has_model && p.fast_cache_online && model_matches_fast_cache(p.fast_cache_keys, model, "")) {
                        has_model = true;
                    }
                    if (!has_model && (request_kind == "image" && p.has_image_cap)) has_model = true;
                    if (!has_model && (request_kind == "video" && p.has_video_cap)) has_model = true;
                }
                if (!has_model) continue;

                std::string reject_reason;
                if (!can_node_load_safely_locked(p, model, est_size, reject_reason)) {
                    rejection_notes.push_back(nid + ":" + reject_reason);
                    continue;
                }

                const double sc = score_node_for_autoload_locked(p, request_kind, model, est_size);
                if (!best || sc > best_score) {
                    best = &p;
                    best_score = sc;
                }
            }

            if (best) {
                dec.ok = true;
                dec.node_id = best->node_id;
                dec.target_url = best->url;
                dec.route_reason = "auto_loaded";
                dec.needs_load = !model.empty();
                return dec;
            }
        }
    }

    // ------------------------------------------------------------------
    // Tier 4: Opt-In Cloud Burst (cloud_burst) - ONLY if enabled + auto_burst + within caps
    // ------------------------------------------------------------------
    {
        std::unique_lock<std::mutex> clk(cloud_mtx_);
        if (cloud_cfg_.enabled && cloud_cfg_.auto_burst && !model.empty()) {
            // Check if a running cloud instance already serves this model
            for (auto & [cid, inst] : cloud_instances_) {
                if (inst.status == "running" && inst.model == model && !inst.endpoint_url.empty()) {
                    inst.last_used_at_ms = now_epoch_ms();
                    dec.ok = true;
                    dec.node_id = inst.node_id.empty() ? ("cloud-" + inst.id) : inst.node_id;
                    dec.target_url = inst.endpoint_url;
                    dec.route_reason = "cloud_burst";
                    dec.cloud_instance_id = inst.id;
                    dec.is_cloud_direct = (inst.provider == "featherless");
                    return dec;
                }
            }

            // Otherwise try auto-launching within guardrails
            std::string chosen_provider;
            if (cloud_cfg_.featherless_enabled) chosen_provider = "featherless";
            else if (cloud_cfg_.vastai_enabled) chosen_provider = "vastai";

            if (!chosen_provider.empty()) {
                cluster_cloud_instance launched;
                int status = 503;
                std::string cerr;
                if (launch_cloud_instance_locked(clk, chosen_provider, model, "US", cloud_cfg_.vastai_default_gpu, 0.0, launched, status, cerr)) {
                    dec.ok = true;
                    dec.node_id = launched.node_id.empty() ? ("cloud-" + launched.id) : launched.node_id;
                    dec.target_url = launched.endpoint_url;
                    dec.route_reason = "cloud_burst";
                    dec.cloud_instance_id = launched.id;
                    dec.is_cloud_direct = (launched.provider == "featherless");
                    return dec;
                } else {
                    rejection_notes.push_back("cloud_burst:" + cerr);
                }
            }
        }
    }

    dec.ok = false;
    dec.http_status = 503;
    dec.error_code = "no_eligible_node";
    dec.error_message = "No eligible Active cluster node available for model '" + model + "'";
    if (!rejection_notes.empty()) {
        dec.error_message += " (";
        for (size_t i = 0; i < rejection_notes.size(); ++i) {
            if (i > 0) dec.error_message += "; ";
            dec.error_message += rejection_notes[i];
        }
        dec.error_message += ")";
    }
    return dec;
}

bool server_cluster_router::trigger_peer_model_load(
    const std::string & node_id,
    const std::string & url,
    const std::string & request_kind,
    const std::string & model,
    std::string & err) {

    std::string load_path = "/models/load";
    json body = {{"model", model}};
    if (request_kind == "image") {
        load_path = "/v1/diffusion/models/load";
    } else if (request_kind == "video") {
        load_path = "/v1/videos/models/load";
    }

    auto res = peer_http_post(url, load_path, safe_json_to_str(body), 120);
    if (!res.ok) {
        err = "auto-load failed on node '" + node_id + "' (" + std::to_string(res.status) + "): " +
              (res.body.empty() ? res.error : res.body);
        return false;
    }

    // Update local cache optimistically so follow-up requests see loaded immediately
    {
        std::lock_guard<std::mutex> lk(mesh_mtx_);
        auto it = peers_.find(node_id);
        if (it != peers_.end()) {
            bool found = false;
            for (auto & m : it->second.models) {
                if (m.id == model) {
                    m.status = "loaded";
                    found = true;
                    break;
                }
            }
            if (!found) {
                cluster_model_entry me;
                me.id = model;
                me.status = "loaded";
                me.kind = request_kind;
                it->second.models.push_back(std::move(me));
            }
            if (request_kind == "image") it->second.loaded_image_model = model;
            if (request_kind == "video") it->second.loaded_video_model = model;
        }
    }
    return true;
}

void server_cluster_router::record_routing_decision(cluster_routing_record rec) {
    std::lock_guard<std::mutex> lk(mesh_mtx_);
    rec.seq = ++routing_seq_;
    if (rec.timestamp_ms == 0) rec.timestamp_ms = now_epoch_ms();
    routing_history_.push_front(std::move(rec));
    while (routing_history_.size() > MAX_ROUTING_HISTORY) {
        routing_history_.pop_back();
    }
}

void server_cluster_router::record_context_location(const std::string & context_id, const std::string & node_id, const std::string & model) {
    if (context_id.empty() || node_id.empty()) return;
    {
        std::lock_guard<std::mutex> lk(mesh_mtx_);
        contexts_[context_id] = {context_id, node_id, model, now_epoch_ms()};
    }
    broadcast_sync_async();
}

void server_cluster_router::erase_context_location(const std::string & context_id) {
    if (context_id.empty()) return;
    std::lock_guard<std::mutex> lk(mesh_mtx_);
    contexts_.erase(context_id);
}

std::string server_cluster_router::extract_context_id(const server_http_req & req, const json & body) {
    // 1. Path param :id on /cluster/v1/contexts/:id*
    const std::string pid = req.get_param("id");
    if (!pid.empty()) return pid;

    // 2. Request headers
    for (const auto & [k, v] : req.headers) {
        const std::string low = to_lower_str(k);
        if ((low == "x-llama-context-id" || low == "x-context-id") && !v.empty()) {
            return v;
        }
    }

    // 3. JSON body fields
    if (body.is_object()) {
        if (body.contains("context_id") && body.at("context_id").is_string()) {
            return body.at("context_id").get<std::string>();
        }
        if (body.contains("parent_context_id") && body.at("parent_context_id").is_string()) {
            return body.at("parent_context_id").get<std::string>();
        }
        if (body.contains("cls_context_id") && body.at("cls_context_id").is_string()) {
            return body.at("cls_context_id").get<std::string>();
        }
        if (body.contains("file_context_ids") && body.at("file_context_ids").is_array() && !body.at("file_context_ids").empty() &&
            body.at("file_context_ids")[0].is_string()) {
            return body.at("file_context_ids")[0].get<std::string>();
        }
    }
    return "";
}

std::string server_cluster_router::classify_request_kind(const std::string & path) {
    if (path.find("/images/") != std::string::npos)      return "image";
    if (path.find("/videos/") != std::string::npos)      return "video";
    if (path.find("/contexts") != std::string::npos)     return "context";
    if (path.find("/responses") != std::string::npos)    return "responses";
    if (path.find("/completions") != std::string::npos && path.find("/chat/") == std::string::npos) {
        return "completions";
    }
    return "chat";
}

server_http_res_ptr server_cluster_router::proxy_routed_request(
    const std::string & method,
    const server_http_req & req,
    const std::string & downstream_path,
    const std::string & request_kind) {

    json body = json::object();
    if (!req.body.empty()) {
        json parsed = json::parse_no_throw(req.body);
        if (!parsed.is_discarded() && parsed.is_object()) {
            body = std::move(parsed);
        }
    }

    std::string model = body.value("model", req.get_param("model", ""));
    const std::string context_id = extract_context_id(req, body);
    const bool is_stream = body.value("stream", false);

    // /cluster/v1/videos/* hardware-capability quant variant matching & taylor_profile pass-through
    std::string forward_body = req.body;
    std::string video_taylor_profile;
    std::string resolved_video_variant;
    if (request_kind == "video") {
        // 1. Validate and pass through taylor_profile (body -> header -> env)
        if (body.is_object() && body.contains("taylor_profile") && !body.at("taylor_profile").is_null()) {
            if (!body.at("taylor_profile").is_string()) {
                return make_error_res(400, "'taylor_profile' must be a string ('off', 'quality', 'balanced', 'turbo')", "invalid_request");
            }
            video_taylor_profile = to_lower_str(trim_str(body.at("taylor_profile").get<std::string>()));
        } else {
            for (const auto & [k, v] : req.headers) {
                if (to_lower_str(k) == "x-llama-taylor-profile" && !v.empty()) {
                    video_taylor_profile = to_lower_str(trim_str(v));
                    break;
                }
            }
            if (video_taylor_profile.empty()) {
                if (const char * env_tp = std::getenv("LLAMA_LTX2_TAYLOR_PROFILE")) {
                    if (env_tp[0] != '\0') {
                        video_taylor_profile = to_lower_str(trim_str(env_tp));
                    }
                }
            }
        }
        if (!video_taylor_profile.empty()) {
            if (video_taylor_profile != "off" && video_taylor_profile != "quality" &&
                video_taylor_profile != "balanced" && video_taylor_profile != "turbo") {
                return make_error_res(400,
                    "invalid 'taylor_profile' '" + video_taylor_profile +
                    "' (expected 'off', 'quality', 'balanced', or 'turbo')",
                    "invalid_request");
            }
            if (method == "POST" && body.is_object()) {
                body["taylor_profile"] = video_taylor_profile;
            }
        }

        // 2. Automatic hardware-capability variant matching when multiple LTX-2.5/video variants
        //    exist in the cluster (prefer nvfp4 on Blackwell/DGX Spark, convrot_int8/pq4_2 on
        //    Strix Halo KILN / Apple M5 Pro Metal).
        auto has_quant_suffix = [](const std::string & mid_low) -> bool {
            return mid_low.find("nvfp4") != std::string::npos ||
                   mid_low.find("convrot") != std::string::npos ||
                   mid_low.find("pq4_2") != std::string::npos ||
                   mid_low.find("pq4-2") != std::string::npos ||
                   mid_low.find("q4_k") != std::string::npos ||
                   mid_low.find("q8_0") != std::string::npos ||
                   mid_low.find("bf16") != std::string::npos;
        };
        const std::string req_low = to_lower_str(model);
        if (!model.empty() && !has_quant_suffix(req_low)) {
            std::lock_guard<std::mutex> lk(mesh_mtx_);
            bool exact_found = false;
            std::string best_variant;
            double best_vscore = -1e18;
            for (const auto & [nid, p] : peers_) {
                if (!p.online || p.participation != cluster_node_state::ACTIVE) { continue; }
                const std::string gl = to_lower_str(p.gpu_name);
                const std::string bl = to_lower_str(p.backend);
                const bool is_bw_spark = p.is_blackwell ||
                    gl.find("blackwell") != std::string::npos ||
                    gl.find("dgx spark") != std::string::npos ||
                    gl.find("gb10") != std::string::npos ||
                    gl.find("sm_120") != std::string::npos ||
                    gl.find("sm_121") != std::string::npos;
                const bool is_strix_m5 = p.is_apple_silicon ||
                    bl == "kiln" || bl == "metal" ||
                    gl.find("strix") != std::string::npos ||
                    gl.find("gfx1151") != std::string::npos ||
                    gl.find("m5") != std::string::npos;

                for (const auto & m : p.models) {
                    if (m.id == model) {
                        exact_found = true;
                        break;
                    }
                    const std::string mid_low = to_lower_str(m.id);
                    if (mid_low.find(req_low) == std::string::npos) { continue; }
                    double sc = (m.status == "loaded") ? 500.0 : 100.0;
                    if (is_bw_spark && mid_low.find("nvfp4") != std::string::npos) {
                        sc += 800.0;
                    } else if (is_strix_m5 && (mid_low.find("pq4_2") != std::string::npos ||
                                               mid_low.find("pq4-2") != std::string::npos)) {
                        sc += 750.0;
                    } else if (is_strix_m5 && mid_low.find("convrot") != std::string::npos) {
                        sc += 700.0;
                    }
                    sc -= (double) (p.inflight_requests * 50 + p.slots_busy * 30);
                    if (sc > best_vscore) {
                        best_vscore = sc;
                        best_variant = m.id;
                    }
                }
                if (exact_found) { break; }
            }
            if (!exact_found && !best_variant.empty()) {
                model = best_variant;
                resolved_video_variant = best_variant;
                if (method == "POST" && body.is_object()) {
                    body["model"] = best_variant;
                }
            }
        }
        if (method == "POST" && (!video_taylor_profile.empty() || !resolved_video_variant.empty())) {
            forward_body = safe_json_to_str(body);
        }
    }

    // Automatic P2P context migration if sticky node is DRAIN or overloaded (POST non-evict only)
    std::string migrated_from_node;
    if (method == "POST" && downstream_path.find("/evict") == std::string::npos &&
        !context_id.empty() && is_safe_path_id(context_id)) {
        std::string src_nid;
        std::string dst_nid;
        std::string ctx_model = model;
        {
            std::lock_guard<std::mutex> lk(mesh_mtx_);
            auto cit = contexts_.find(context_id);
            if (cit != contexts_.end()) {
                if (ctx_model.empty()) ctx_model = cit->second.model;
                auto pit = peers_.find(cit->second.node_id);
                if (pit != peers_.end() && pit->second.online) {
                    const bool is_draining = (pit->second.participation == cluster_node_state::DRAIN);
                    const bool is_overloaded = (pit->second.slots_total > 0 && pit->second.slots_busy >= pit->second.slots_total);
                    if (is_draining || is_overloaded) {
                        const std::string cand = pick_migration_target_locked(pit->second.node_id, ctx_model);
                        if (!cand.empty()) {
                            src_nid = pit->second.node_id;
                            dst_nid = cand;
                        }
                    }
                }
            }
        }
        if (!src_nid.empty() && !dst_nid.empty()) {
            std::string mig_err;
            if (migrate_context_p2p(context_id, src_nid, dst_nid, ctx_model, mig_err)) {
                migrated_from_node = src_nid;
            }
        }
    }

    auto dec = select_route(request_kind, model, context_id);
    if (!migrated_from_node.empty() && dec.ok) {
        dec.route_reason = "context_migrated";
    }
    if (!dec.ok) {
        record_routing_decision({
            0, now_epoch_ms(), method, req.path, model, context_id,
            "", "rejected", dec.http_status, 0, is_stream, dec.error_message
        });
        return make_error_res(dec.http_status, dec.error_message, dec.error_code, "unavailable_error");
    }

    if (dec.needs_load) {
        std::string load_err;
        if (!trigger_peer_model_load(dec.node_id, dec.target_url, request_kind, model, load_err)) {
            record_routing_decision({
                0, now_epoch_ms(), method, req.path, model, context_id,
                dec.node_id, "auto_load_failed", 503, 0, is_stream, load_err
            });
            return make_error_res(503, load_err, "auto_load_failed", "server_error");
        }
    }

    const auto target = parse_http_url(dec.target_url);
    if (!target.valid) {
        return make_error_res(502, "invalid target peer URL: " + dec.target_url, "bad_gateway", "server_error");
    }

    std::string path_with_query = downstream_path;
    if (!req.query_string.empty()) {
        path_with_query += "?" + req.query_string;
    }

    // Track in-flight count on target node (for Drain + least-busy)
    {
        std::lock_guard<std::mutex> lk(mesh_mtx_);
        auto it = peers_.find(dec.node_id);
        if (it != peers_.end()) {
            it->second.inflight_requests++;
        }
    }

    // Update cloud instance last_used_at if routed to cloud
    if (!dec.cloud_instance_id.empty()) {
        std::lock_guard<std::mutex> clk(cloud_mtx_);
        auto it = cloud_instances_.find(dec.cloud_instance_id);
        if (it != cloud_instances_.end()) {
            it->second.last_used_at_ms = now_epoch_ms();
        }
    }

    // For non-streaming context creation/update/compose/evict, inspect response body to capture new context_id!
    const bool track_context_response =
        (request_kind == "context" && !is_stream &&
         (downstream_path == "/v1/contexts/prefill_files" ||
          downstream_path == "/v1/contexts/update_diff" ||
          downstream_path == "/v1/contexts/compose" ||
          downstream_path.find("/evict") != std::string::npos));

    if (track_context_response) {
        const int64_t t0 = now_epoch_ms();
        http_result hres = (method == "GET")
            ? peer_http_get(dec.target_url, path_with_query, 30)
            : peer_http_post(dec.target_url, path_with_query, req.body, 120);
        const int64_t lat = now_epoch_ms() - t0;

        {
            std::lock_guard<std::mutex> lk(mesh_mtx_);
            auto it = peers_.find(dec.node_id);
            if (it != peers_.end() && it->second.inflight_requests > 0) {
                it->second.inflight_requests--;
            }
        }

        const int status = hres.status > 0 ? hres.status : 502;
        std::string captured_cid = context_id;
        if (hres.ok && !hres.body.empty()) {
            json rj = json::parse_no_throw(hres.body);
            if (!rj.is_discarded() && rj.is_object()) {
                const std::string new_cid = rj.value("context_id", std::string());
                if (!new_cid.empty()) {
                    captured_cid = new_cid;
                    if (downstream_path.find("/evict") != std::string::npos) {
                        erase_context_location(new_cid);
                    } else {
                        record_context_location(new_cid, dec.node_id, model);
                    }
                }
            }
        }

        record_routing_decision({
            0, now_epoch_ms(), method, req.path, model, captured_cid,
            dec.node_id, dec.route_reason, status, lat, false, ""
        });

        auto res = std::make_unique<server_http_res>();
        res->status = status;
        res->content_type = "application/json; charset=utf-8";
        res->data = hres.body.empty()
            ? safe_json_to_str({{"error", {{"message", hres.error}, {"code", status}}}})
            : hres.body;
        res->headers["X-Llama-Routed-Node"] = dec.node_id;
        res->headers["X-Llama-Route-Reason"] = dec.route_reason;
        res->headers["Access-Control-Expose-Headers"] = "X-Llama-Routed-Node, X-Llama-Route-Reason, X-Llama-Request-Id";
        return res;
    }

    // Choose token: cloud provider key for Featherless direct (never leak cluster_token_ or client auth), else cluster Bearer token
    std::string token_to_send;
    if (dec.is_cloud_direct) {
        std::lock_guard<std::mutex> clk(cloud_mtx_);
        auto sec = resolve_provider_secret_locked("featherless");
        if (sec.configured) {
            token_to_send = sec.value;
        }
    } else {
        token_to_send = cluster_token_;
    }

    // Full streaming-capable transparent proxy!
    auto on_done = [this, node_id = dec.node_id, route_reason = dec.route_reason, method, path = req.path, model, context_id, is_stream](int status, int64_t lat_ms) {
        {
            std::lock_guard<std::mutex> lk(mesh_mtx_);
            auto it = peers_.find(node_id);
            if (it != peers_.end() && it->second.inflight_requests > 0) {
                it->second.inflight_requests--;
            }
        }
        record_routing_decision({
            0, now_epoch_ms(), method, path, model, context_id,
            node_id, route_reason, status, lat_ms, is_stream, ""
        });
    };

    auto proxy_res = std::make_unique<cluster_stream_proxy_res>(
        method, target, path_with_query, req.headers, forward_body,
        token_to_send, req.should_stop, timeout_read_, timeout_write_,
        dec.node_id, dec.route_reason, std::move(on_done),
        /*replace_auth=*/dec.is_cloud_direct);
    if (!resolved_video_variant.empty()) {
        proxy_res->headers["X-Llama-Video-Quant-Variant"] = resolved_video_variant;
    }
    if (!video_taylor_profile.empty()) {
        proxy_res->headers["X-Llama-Taylor-Profile"] = video_taylor_profile;
    }
    if (!migrated_from_node.empty()) {
        proxy_res->headers["X-Llama-Migrated-From"] = migrated_from_node;
    }
    return proxy_res;
}

std::string server_cluster_router::pick_migration_target_locked(
    const std::string & exclude_node_id,
    const std::string & model) const {
    const cluster_peer_info * best = nullptr;
    double best_score = -1e18;
    for (const auto & [nid, p] : peers_) {
        if (nid == exclude_node_id) continue;
        if (!p.online || p.participation != cluster_node_state::ACTIVE) continue;
        bool has_model_loaded = false;
        bool has_model_avail  = false;
        for (const auto & m : p.models) {
            if (model.empty() || m.id == model) {
                has_model_avail = true;
                if (m.status == "loaded") {
                    has_model_loaded = true;
                    break;
                }
            }
        }
        const bool overloaded = (p.slots_total > 0 && p.slots_busy >= p.slots_total);
        double sc = 0.0;
        if (has_model_loaded) sc += 1000.0;
        else if (has_model_avail) sc += 400.0;
        if (p.is_self && p.models.empty()) sc -= 500.0;
        if (overloaded) sc -= 800.0;
        sc -= static_cast<double>(p.inflight_requests * 50 + p.slots_busy * 30);
        sc += static_cast<double>(p.vram_free_bytes) / (1024.0 * 1024.0 * 1024.0);
        if (!best || sc > best_score) {
            best = &p;
            best_score = sc;
        }
    }
    return best ? best->node_id : std::string();
}

bool server_cluster_router::migrate_context_p2p(
    const std::string & context_id,
    const std::string & src_node_id,
    const std::string & dst_node_id,
    const std::string & model,
    std::string &       err) {
    if (!is_safe_path_id(context_id)) {
        err = "invalid context_id for P2P migration";
        return false;
    }
    if (src_node_id.empty() || dst_node_id.empty() || src_node_id == dst_node_id) {
        err = "invalid source/destination nodes for P2P migration";
        return false;
    }

    std::string src_url, dst_url;
    bool src_is_self = false, dst_is_self = false;
    {
        std::lock_guard<std::mutex> lk(mesh_mtx_);
        auto sit = peers_.find(src_node_id);
        auto dit = peers_.find(dst_node_id);
        if (sit == peers_.end() || dit == peers_.end()) {
            err = "migration source or target node not found in mesh";
            return false;
        }
        src_url     = sit->second.url;
        dst_url     = dit->second.url;
        src_is_self = sit->second.is_self;
        dst_is_self = dit->second.is_self;
    }

    std::string bundle_bytes;
    if (src_is_self) {
        auto & mgr = llama_cls_context_manager::global(llama_fast_cache::global().kv_cache_dir());
        std::vector<uint8_t> raw;
        if (!mgr.export_context_bundle(context_id, raw, err)) {
            return false;
        }
        bundle_bytes.assign(reinterpret_cast<const char *>(raw.data()), raw.size());
    } else {
        const auto su = parse_http_url(src_url);
        if (!is_allowed_peer_url(su)) {
            err = "source peer URL blocked by SSRF guard";
            return false;
        }
        auto gres = peer_http_get(src_url, "/v1/contexts/" + context_id + "/bundle", 60);
        if (!gres.ok) {
            err = "failed to pull context bundle from '" + src_node_id + "' (status " + std::to_string(gres.status) + "): " + gres.error;
            return false;
        }
        bundle_bytes = std::move(gres.body);
    }

    if (bundle_bytes.empty() || bundle_bytes.size() > llama_cls_context_manager::kMaxContextBundleBytes) {
        err = "context bundle empty or exceeds 256 MiB hard cap";
        return false;
    }

    if (dst_is_self) {
        auto & mgr = llama_cls_context_manager::global(llama_fast_cache::global().kv_cache_dir());
        llama_cls_context_info info;
        if (!mgr.import_context_bundle(
                reinterpret_cast<const uint8_t *>(bundle_bytes.data()),
                bundle_bytes.size(),
                context_id,
                info,
                err)) {
            return false;
        }
    } else {
        const auto du = parse_http_url(dst_url);
        if (!is_allowed_peer_url(du)) {
            err = "destination peer URL blocked by SSRF guard";
            return false;
        }
        auto pres = peer_http_post_bytes(
            dst_url,
            "/v1/contexts/import?context_id=" + context_id,
            bundle_bytes,
            "application/octet-stream",
            60);
        if (!pres.ok) {
            err = "failed to import context bundle on '" + dst_node_id + "' (status " + std::to_string(pres.status) + "): " + pres.error;
            return false;
        }
    }

    record_context_location(context_id, dst_node_id, model);
    if (src_is_self) {
        std::string evict_err;
        llama_cls_context_manager::global(llama_fast_cache::global().kv_cache_dir()).evict_vram(context_id, evict_err);
    } else {
        const auto su = parse_http_url(src_url);
        if (is_allowed_peer_url(su)) {
            (void) peer_http_post(src_url, "/v1/contexts/" + context_id + "/evict", "{}", 10);
        }
    }
    SRV_INF("P2P L4 context migrated: %s (%zu bytes) %s -> %s\n",
            context_id.c_str(), bundle_bytes.size(), src_node_id.c_str(), dst_node_id.c_str());
    return true;
}

//
// Cloud Burst Manager (Featherless Cloud + Vast.ai US-Only) + Watchdog
//

double server_cluster_router::current_cloud_burn_locked() const {
    double sum = 0.0;
    for (const auto & [id, inst] : cloud_instances_) {
        if (inst.status == "provisioning" || inst.status == "running") {
            sum += inst.hourly_usd;
        }
    }
    return sum;
}

int server_cluster_router::active_cloud_count_locked() const {
    int n = 0;
    for (const auto & [id, inst] : cloud_instances_) {
        if (inst.status == "provisioning" || inst.status == "running") {
            n++;
        }
    }
    return n;
}

bool server_cluster_router::launch_cloud_instance_locked(
    std::unique_lock<std::mutex> & lk,
    const std::string & provider_raw,
    const std::string & model,
    const std::string & region_raw,
    const std::string & gpu_raw,
    double              hourly_usd_hint,
    cluster_cloud_instance & out,
    int & http_status,
    std::string & err) {

    const std::string provider = to_lower_str(trim_str(provider_raw));
    if (!cloud_cfg_.enabled) {
        http_status = 403;
        err = "Cloud burst master switch is OFF (enable via PUT /cluster/v1/cloud/config)";
        return false;
    }
    if (provider != "featherless" && provider != "vastai") {
        http_status = 400;
        err = "Unsupported cloud provider '" + provider_raw + "' (expected 'featherless' or 'vastai')";
        return false;
    }
    if (provider == "featherless" && !cloud_cfg_.featherless_enabled) {
        http_status = 403;
        err = "Featherless Cloud provider is disabled";
        return false;
    }
    if (provider == "vastai" && !cloud_cfg_.vastai_enabled) {
        http_status = 403;
        err = "Vast.ai provider is disabled";
        return false;
    }
    if (model.empty()) {
        http_status = 400;
        err = "'model' is required to launch a cloud burst instance";
        return false;
    }

    // HARD ENFORCEMENT: Vast.ai US-datacenter filter
    const std::string region = region_raw.empty() ? "US" : region_raw;
    if (provider == "vastai" && !is_us_region(region)) {
        http_status = 400;
        err = "Vast.ai non-US region '" + region + "' rejected: US-datacenter policy is hard-enforced";
        return false;
    }

    // Enforce max_instances
    if (active_cloud_count_locked() >= cloud_cfg_.max_instances) {
        http_status = 429;
        err = "Cloud instance limit reached (" + std::to_string(active_cloud_count_locked()) +
              "/" + std::to_string(cloud_cfg_.max_instances) + ")";
        return false;
    }

    // Compute estimated hourly cost and enforce max_hourly_usd cap
    const std::string gpu = gpu_raw.empty()
        ? (provider == "featherless" ? "serverless" : cloud_cfg_.vastai_default_gpu)
        : gpu_raw;
    double est_hourly = hourly_usd_hint;
    if (est_hourly <= 0.0) {
        if (provider == "featherless") {
            est_hourly = 0.25;
        } else {
            const std::string gl = to_lower_str(gpu);
            if (gl.find("h100") != std::string::npos || gl.find("h200") != std::string::npos) est_hourly = 2.40;
            else if (gl.find("a100") != std::string::npos) est_hourly = 1.40;
            else if (gl.find("4090") != std::string::npos) est_hourly = 0.45;
            else est_hourly = 0.65;
        }
    }

    const double projected_burn = current_cloud_burn_locked() + est_hourly;
    if (projected_burn > cloud_cfg_.max_hourly_usd + 1e-9) {
        http_status = 429;
        err = "Cloud hourly budget cap exceeded (projected $" +
              string_format("%.2f", projected_burn) + "/hr > cap $" +
              string_format("%.2f", cloud_cfg_.max_hourly_usd) + "/hr)";
        return false;
    }

    // Check credentials (unless dry_run explicitly enabled)
    const auto sec = resolve_provider_secret_locked(provider);
    const bool is_mock_url = (provider == "featherless" && featherless_api_base_.find("127.0.0.1") != std::string::npos) ||
                             (provider == "vastai"      && vastai_api_base_.find("127.0.0.1") != std::string::npos);
    if (!sec.configured && !cloud_dry_run_ && !is_mock_url) {
        http_status = 400;
        err = "Missing API credentials for provider '" + provider + "'";
        return false;
    }

    const int64_t now = now_epoch_ms();
    const std::string id = provider + "-" + std::to_string(++cloud_seq_) + "-" + std::to_string(now % 100000);

    cluster_cloud_instance inst;
    inst.id = id;
    inst.provider = provider;
    inst.model = model;
    inst.region = (provider == "vastai") ? (region.rfind("US", 0) == 0 ? region : "US") : "US-serverless";
    inst.gpu = gpu;
    inst.hourly_usd = est_hourly;
    inst.created_at_ms = now;
    inst.last_used_at_ms = now;
    inst.dry_run = cloud_dry_run_ || is_mock_url;
    inst.node_id = "cloud-" + id;

    if (provider == "featherless") {
        inst.endpoint_url = featherless_api_base_;
        inst.external_id = "fl-" + id;
        inst.status = "running";
        cloud_instances_[id] = inst;
        out = inst;
        http_status = 200;
        return true;
    }

    inst.bootstrap_script = build_worker_bootstrap_script(model, id);
    if (cloud_dry_run_) {
        inst.external_id = "vast-dry-" + id;
        inst.endpoint_url = "http://127.0.0.1:0";
        inst.status = "running";
        cloud_instances_[id] = inst;
        out = inst;
        http_status = 200;
        return true;
    }

    // Query Vast.ai API (real or mock local server) with strict US geolocation filter.
    // Reserve the slot as "provisioning" under cloud_mtx_, then release the mutex across
    // blocking network I/O so status/config/kill-switch endpoints never stall!
    const auto u = parse_http_url(vastai_api_base_);
    if (!u.valid) {
        http_status = 500;
        err = "Invalid Vast.ai API base URL";
        return false;
    }
    json offer_req = {
        {"q", {
            {"verified",      {{"eq", true}}},
            {"rentable",      {{"eq", true}}},
            {"geolocation",   {{"in", json::array({"US", "United States"})}}},
            {"dph_total",     {{"lte", cloud_cfg_.max_hourly_usd}}},
            {"gpu_name",      {{"eq", gpu}}},
        }},
        {"model", model},
        {"region", "US"},
        {"onstart", inst.bootstrap_script},
    };
    httplib::Headers hdrs;
    if (sec.configured) hdrs.emplace("Authorization", "Bearer " + sec.value);

    inst.status = "provisioning";
    cloud_instances_[id] = inst;

    auto issue_vast_delete = [&](const std::string & ext_id) {
        if (!is_safe_path_id(ext_id)) {
            SRV_WRN("cloud burst: skipping Vast.ai DELETE for unsafe instance_id '%s'\n", ext_id.c_str());
            return;
        }
        const std::string del_path = u.base_path + "/api/v0/instances/" + ext_id + "/";
        try {
            httplib::Result dres;
            if (u.scheme == "https") {
#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
                httplib::SSLClient dcli(u.host, u.port);
                dcli.set_connection_timeout(5, 0);
                dcli.set_read_timeout(10, 0);
                dres = dcli.Delete(del_path, hdrs);
#endif
            } else {
                httplib::Client dcli(u.host, u.port);
                dcli.set_connection_timeout(5, 0);
                dcli.set_read_timeout(10, 0);
                dres = dcli.Delete(del_path, hdrs);
            }
            if (!dres) {
                SRV_ERR("cloud burst: Vast.ai cleanup DELETE %s failed (no response)\n", ext_id.c_str());
            } else if (dres->status < 200 || dres->status >= 300) {
                SRV_ERR("cloud burst: Vast.ai cleanup DELETE %s returned HTTP %d: %s\n",
                        ext_id.c_str(), dres->status, dres->body.c_str());
            }
        } catch (const std::exception & e) {
            SRV_ERR("cloud burst: Vast.ai cleanup DELETE %s threw exception: %s\n", ext_id.c_str(), e.what());
        } catch (...) {
            SRV_ERR("cloud burst: Vast.ai cleanup DELETE %s threw unknown exception\n", ext_id.c_str());
        }
    };

    lk.unlock();

    httplib::Result hres;
    if (u.scheme == "https") {
#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
        httplib::SSLClient cli(u.host, u.port);
        cli.set_connection_timeout(10, 0);
        cli.set_read_timeout(15, 0);
        hres = cli.Post(u.base_path + "/api/v0/instances/launch", hdrs, safe_json_to_str(offer_req), "application/json");
#endif
    } else {
        httplib::Client cli(u.host, u.port);
        cli.set_connection_timeout(10, 0);
        cli.set_read_timeout(15, 0);
        hres = cli.Post(u.base_path + "/api/v0/instances/launch", hdrs, safe_json_to_str(offer_req), "application/json");
    }

    if (!hres || hres->status < 200 || hres->status >= 300) {
        lk.lock();
        cloud_instances_.erase(id);
        http_status = 502;
        err = "Vast.ai launch API failed" + (hres ? (" (" + std::to_string(hres->status) + "): " + hres->body) : "");
        return false;
    }

    json rj = json::parse_no_throw(hres->body);
    if (!rj.is_discarded() && rj.is_object()) {
        // Double-check returned offer region is strictly US!
        const std::string ret_region = rj.value("region", std::string());
        if (!is_us_region(ret_region)) {
            const std::string leaked_id = rj.value("instance_id", std::string());
            if (!leaked_id.empty()) {
                issue_vast_delete(leaked_id);
            }
            lk.lock();
            cloud_instances_.erase(id);
            http_status = 400;
            err = "Vast.ai returned non-US datacenter '" + ret_region + "'; aborted by US-only guard";
            return false;
        }
        const std::string raw_ext_id = rj.value("instance_id", std::string());
        inst.external_id  = is_safe_path_id(raw_ext_id) ? raw_ext_id : ("vast-" + id);
        inst.endpoint_url = rj.value("endpoint_url", std::string());
        inst.hourly_usd   = rj.value("hourly_usd", est_hourly);
        inst.region       = ret_region;
        inst.status       = rj.value("status", std::string("running"));
    } else {
        inst.external_id = "vast-" + id;
        inst.status = "running";
    }

    lk.lock();
    auto cur_it = cloud_instances_.find(id);
    if (cur_it == cloud_instances_.end() || cur_it->second.status == "destroyed") {
        // Destroyed concurrently (e.g. kill switch) while launch was in flight - clean up remote instance unlocked!
        const std::string ext_cleanup = inst.external_id;
        lk.unlock();
        issue_vast_delete(ext_cleanup);
        lk.lock();
        http_status = 409;
        err = "Cloud instance launch cancelled while provisioning";
        return false;
    }

    cur_it->second = inst;
    out = inst;
    http_status = 200;
    return true;
}

bool server_cluster_router::destroy_cloud_instance_locked(
    std::unique_lock<std::mutex> & lk,
    const std::string & id,
    const std::string & reason,
    std::string & err) {

    auto it = cloud_instances_.find(id);
    if (it == cloud_instances_.end()) {
        err = "cloud instance not found: " + id;
        return false;
    }

    auto & inst = it->second;
    if (inst.status == "destroyed") {
        return true;
    }

    const bool        need_vast_del = (inst.provider == "vastai" && !cloud_dry_run_ && is_safe_path_id(inst.external_id));
    const std::string vast_base     = vastai_api_base_;
    const auto        sec           = need_vast_del ? resolve_provider_secret_locked("vastai") : secret_lookup{};
    const std::string ext_id        = inst.external_id;
    const std::string peer_nid      = inst.node_id;

    inst.status = "destroyed";
    inst.destroy_reason = reason;

    // Release cloud_mtx_ across blocking provider HTTP DELETE and mesh_mtx_ acquisition
    lk.unlock();

    if (need_vast_del) {
        const auto u = parse_http_url(vast_base);
        if (u.valid) {
            httplib::Headers hdrs;
            if (sec.configured) hdrs.emplace("Authorization", "Bearer " + sec.value);
            const std::string del_path = u.base_path + "/api/v0/instances/" + ext_id + "/";
            try {
                if (u.scheme == "https") {
#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
                    httplib::SSLClient cli(u.host, u.port);
                    cli.set_connection_timeout(5, 0);
                    cli.set_read_timeout(10, 0);
                    cli.Delete(del_path, hdrs);
#endif
                } else {
                    httplib::Client cli(u.host, u.port);
                    cli.set_connection_timeout(5, 0);
                    cli.set_read_timeout(10, 0);
                    cli.Delete(del_path, hdrs);
                }
            } catch (...) {}
        }
    }

    // Remove ephemeral cloud worker from peer mesh
    if (!peer_nid.empty()) {
        std::lock_guard<std::mutex> mlk(mesh_mtx_);
        auto pit = peers_.find(peer_nid);
        if (pit != peers_.end() && pit->second.cloud_worker) {
            peers_.erase(pit);
        }
    }

    lk.lock();
    return true;
}

void server_cluster_router::cloud_watchdog_tick() {
    std::unique_lock<std::mutex> lk(cloud_mtx_);
    const int64_t now = now_epoch_ms();
    const int64_t ttl_ms = (int64_t) cloud_cfg_.idle_ttl_sec * 1000LL;

    // 1. Idle TTL auto-destroy (collect IDs first because destroy_cloud_instance_locked unlocks during HTTP)
    std::vector<std::string> expired_ids;
    for (const auto & [id, inst] : cloud_instances_) {
        if (inst.status != "running" && inst.status != "provisioning") continue;
        const int64_t idle_ms = now - inst.last_used_at_ms;
        if (idle_ms >= ttl_ms) {
            SRV_INF("cloud watchdog: auto-destroying idle instance %s (idle %lld ms >= TTL %lld ms)\n",
                    id.c_str(), (long long) idle_ms, (long long) ttl_ms);
            expired_ids.push_back(id);
        }
    }
    for (const auto & id : expired_ids) {
        std::string err;
        destroy_cloud_instance_locked(lk, id, "idle_ttl_expired", err);
    }

    // 2. Enforce max_hourly_usd ceiling (if cap lowered below live burn)
    while (current_cloud_burn_locked() > cloud_cfg_.max_hourly_usd + 1e-9) {
        std::string victim;
        int64_t oldest_used = std::numeric_limits<int64_t>::max();
        for (const auto & [id, inst] : cloud_instances_) {
            if (inst.status != "running" && inst.status != "provisioning") continue;
            if (inst.last_used_at_ms < oldest_used) {
                oldest_used = inst.last_used_at_ms;
                victim = id;
            }
        }
        if (victim.empty()) break;
        SRV_WRN("cloud watchdog: destroying instance %s to enforce max_hourly_usd=$%.2f\n",
                victim.c_str(), cloud_cfg_.max_hourly_usd);
        std::string err;
        destroy_cloud_instance_locked(lk, victim, "budget_cap_exceeded", err);
    }
}

//
// JSON Serializers
//

json server_cluster_router::peer_to_json_locked(const cluster_peer_info & p) const {
    json models_arr = json::array();
    json loaded_arr = json::array();
    for (const auto & m : p.models) {
        if (m.status == "loaded") loaded_arr.push_back(m.id);
        models_arr.push_back({
            {"id",         m.id},
            {"status",     m.status},
            {"kind",       m.kind},
            {"size_bytes", m.size_bytes},
            {"nas_backed", m.nas_backed},
            {"hot_cached", m.hot_cached},
            {"tp_group",   m.tp_group},
            {"tp_size",    m.tp_size},
        });
    }
    json pins = json::array();
    for (const auto & pm : p.pinned_models) pins.push_back(pm);
    json fc_keys = json::array();
    for (const auto & k : p.fast_cache_keys) fc_keys.push_back(k);

    return {
        {"node_id",                  p.node_id},
        {"url",                      p.url},
        {"is_self",                  p.is_self},
        {"ephemeral",                p.ephemeral},
        {"cloud_worker",             p.cloud_worker},
        {"cloud_instance_id",        p.cloud_instance_id},
        {"state",                    cluster_node_state_to_str(p.participation)},
        {"state_updated_ms",         p.participation_updated_ms},
        {"online",                   p.online},
        {"last_seen_ms",             p.last_seen_ms},
        {"backend",                  p.backend},
        {"gpu_name",                 p.gpu_name},
        {"is_blackwell",             p.is_blackwell},
        {"is_apple_silicon",         p.is_apple_silicon},
        {"vram_free_bytes",          p.vram_free_bytes},
        {"vram_total_bytes",         p.vram_total_bytes},
        {"slots_busy",               p.slots_busy},
        {"slots_total",              p.slots_total},
        {"inflight_requests",        p.inflight_requests},
        {"tp_group_id",              p.tp_group_id},
        {"tp_size",                  p.tp_size},
        {"tp_group_active",          p.tp_group_active},
        {"tp_active_model",          p.tp_active_model},
        {"fast_cache_online",        p.fast_cache_online},
        {"fast_cache_keys",          fc_keys},
        {"loaded_models",            loaded_arr},
        {"pinned_models",            pins},
        {"models",                   models_arr},
        {"npu_online",               p.npu_online},
        {"npu_tops",                 p.npu_tops},
        {"npu_active_workload",      p.npu_active_workload},
        {"npu_utilization_pct",      p.npu_utilization_pct},
    };
}

json server_cluster_router::cloud_config_to_json_locked() const {
    const auto fl = resolve_provider_secret_locked("featherless");
    const auto va = resolve_provider_secret_locked("vastai");
    // SECURITY INVARIANT: NEVER include raw API key values in any response!
    return {
        {"enabled",             cloud_cfg_.enabled},
        {"auto_burst",          cloud_cfg_.auto_burst},
        {"featherless_enabled", cloud_cfg_.featherless_enabled},
        {"vastai_enabled",      cloud_cfg_.vastai_enabled},
        {"vastai_us_only",      true},
        {"max_instances",       cloud_cfg_.max_instances},
        {"max_hourly_usd",      cloud_cfg_.max_hourly_usd},
        {"idle_ttl_sec",        cloud_cfg_.idle_ttl_sec},
        {"vastai_default_gpu",  cloud_cfg_.vastai_default_gpu},
        {"s3_model_endpoint",   cloud_cfg_.s3_model_endpoint},
        {"s3_model_bucket",     cloud_cfg_.s3_model_bucket},
        {"dry_run",             cloud_dry_run_},
        {"credentials", {
            {"featherless", {{"configured", fl.configured}, {"source", fl.source}}},
            {"vastai",      {{"configured", va.configured}, {"source", va.source}}},
        }},
    };
}

json server_cluster_router::cloud_instance_to_json_locked(const cluster_cloud_instance & inst, int64_t now_ms) const {
    const int64_t idle_elapsed_sec = std::max<int64_t>(0, (now_ms - inst.last_used_at_ms) / 1000);
    const int64_t idle_remaining_sec = (inst.status == "running" || inst.status == "provisioning")
        ? std::max<int64_t>(0, (int64_t) cloud_cfg_.idle_ttl_sec - idle_elapsed_sec)
        : 0;
    return {
        {"id",                 inst.id},
        {"provider",           inst.provider},
        {"external_id",        inst.external_id},
        {"model",              inst.model},
        {"region",             inst.region},
        {"gpu",                inst.gpu},
        {"hourly_usd",         inst.hourly_usd},
        {"status",             inst.status},
        {"created_at_ms",      inst.created_at_ms},
        {"last_used_at_ms",    inst.last_used_at_ms},
        {"idle_elapsed_sec",   idle_elapsed_sec},
        {"idle_remaining_sec", idle_remaining_sec},
        {"endpoint_url",       inst.endpoint_url},
        {"node_id",            inst.node_id},
        {"dry_run",            inst.dry_run},
        {"destroy_reason",     inst.destroy_reason},
    };
}

//
// Control-Plane HTTP Handlers
//

server_http_res_ptr server_cluster_router::handle_get_status(const server_http_req &) {
    json nodes_arr = json::array();
    int active_count = 0, drain_count = 0, disabled_count = 0, online_count = 0;
    size_t contexts_count = 0;

    {
        std::lock_guard<std::mutex> lk(mesh_mtx_);
        contexts_count = contexts_.size();
        for (const auto & [nid, p] : peers_) {
            if (p.online) online_count++;
            switch (p.participation) {
                case cluster_node_state::ACTIVE:   active_count++; break;
                case cluster_node_state::DRAIN:    drain_count++; break;
                case cluster_node_state::DISABLED: disabled_count++; break;
            }
            nodes_arr.push_back(peer_to_json_locked(p));
        }
    }

    json cloud_summary;
    {
        std::lock_guard<std::mutex> clk(cloud_mtx_);
        cloud_summary = {
            {"enabled",          cloud_cfg_.enabled},
            {"auto_burst",       cloud_cfg_.auto_burst},
            {"active_instances", active_cloud_count_locked()},
            {"max_instances",    cloud_cfg_.max_instances},
            {"hourly_burn_usd",  current_cloud_burn_locked()},
            {"max_hourly_usd",   cloud_cfg_.max_hourly_usd},
            {"idle_ttl_sec",     cloud_cfg_.idle_ttl_sec},
            {"vastai_us_only",   true},
        };
    }

    return make_json_res(200, {
        {"object",         "cluster_status"},
        {"self_node_id",   self_node_id_},
        {"self_url",       self_url_},
        {"timestamp_ms",   now_epoch_ms()},
        {"nodes",          nodes_arr},
        {"summary", {
            {"total_nodes",    nodes_arr.size()},
            {"online_nodes",   online_count},
            {"active_nodes",   active_count},
            {"drain_nodes",    drain_count},
            {"disabled_nodes", disabled_count},
            {"tracked_contexts", contexts_count},
        }},
        {"cloud",          cloud_summary},
    });
}

server_http_res_ptr server_cluster_router::handle_get_models(const server_http_req & req) {
    const bool include_disabled = (req.get_param("include_disabled") == "1" || req.get_param("include_disabled") == "true");

    struct agg_model {
        std::string id;
        std::string kind = "chat";
        uint64_t size_bytes = 0;
        std::set<std::string> loaded_nodes;
        std::set<std::string> loading_nodes;
        std::set<std::string> available_nodes;
        std::set<std::string> hot_cache_nodes;
        std::set<std::string> pinned_nodes;
        std::set<std::string> tp_groups;
        std::set<std::string> backends;
        bool nas_available = false;
        bool cloud_available = false;
        json meta = json::object();
        json architecture = json::object();
    };

    std::map<std::string, agg_model> agg;

    {
        std::lock_guard<std::mutex> lk(mesh_mtx_);
        for (const auto & [nid, p] : peers_) {
            if (!p.online) continue;
            if (!include_disabled && p.participation == cluster_node_state::DISABLED) continue;

            for (const auto & m : p.models) {
                auto & a = agg[m.id];
                a.id = m.id;
                if (!m.kind.empty() && a.kind == "chat") a.kind = m.kind;
                if (m.size_bytes > a.size_bytes) a.size_bytes = m.size_bytes;
                a.available_nodes.insert(nid);
                if (m.status == "loaded")       a.loaded_nodes.insert(nid);
                else if (m.status == "loading") a.loading_nodes.insert(nid);
                if (m.hot_cached)               a.hot_cache_nodes.insert(nid);
                if (m.nas_backed)               a.nas_available = true;
                if (p.cloud_worker || m.cloud_backed) a.cloud_available = true;
                if (p.pinned_models.count(m.id)) a.pinned_nodes.insert(nid);
                if (!m.tp_group.empty())        a.tp_groups.insert(m.tp_group);
                else if (!p.tp_group_id.empty() && p.tp_active_model == m.id) a.tp_groups.insert(p.tp_group_id);
                if (!p.backend.empty())         a.backends.insert(p.backend);
                if (a.meta.empty() && !m.meta.empty()) a.meta = m.meta;
                if (a.architecture.empty() && !m.architecture.empty()) a.architecture = m.architecture;
            }
        }
    }

    // Also include active cloud burst instances
    {
        std::lock_guard<std::mutex> clk(cloud_mtx_);
        for (const auto & [cid, inst] : cloud_instances_) {
            if (inst.status != "running") continue;
            auto & a = agg[inst.model];
            a.id = inst.model;
            a.cloud_available = true;
            a.loaded_nodes.insert(inst.node_id.empty() ? ("cloud-" + cid) : inst.node_id);
            a.backends.insert(inst.provider);
        }
    }

    json data = json::array();
    for (const auto & [mid, a] : agg) {
        std::string primary_state = "unloaded";
        if (!a.loaded_nodes.empty())         primary_state = "loaded";
        else if (!a.loading_nodes.empty())   primary_state = "loading";
        else if (!a.hot_cache_nodes.empty()) primary_state = "hot_cache";
        else if (a.nas_available)            primary_state = "nas";
        else if (a.cloud_available)          primary_state = "cloud";

        json entry = {
            {"id",       a.id},
            {"object",   "model"},
            {"created",  0},
            {"owned_by", "llama-cluster"},
            {"kind",     a.kind},
            {"status",   {{"value", !a.loaded_nodes.empty() ? "loaded" : (!a.loading_nodes.empty() ? "loading" : "unloaded")}}},
            {"cluster_status", {
                {"state",           primary_state},
                {"loaded_nodes",    std::vector<std::string>(a.loaded_nodes.begin(), a.loaded_nodes.end())},
                {"loading_nodes",   std::vector<std::string>(a.loading_nodes.begin(), a.loading_nodes.end())},
                {"available_nodes", std::vector<std::string>(a.available_nodes.begin(), a.available_nodes.end())},
                {"hot_cache_nodes", std::vector<std::string>(a.hot_cache_nodes.begin(), a.hot_cache_nodes.end())},
                {"pinned_nodes",    std::vector<std::string>(a.pinned_nodes.begin(), a.pinned_nodes.end())},
                {"tp_groups",       std::vector<std::string>(a.tp_groups.begin(), a.tp_groups.end())},
                {"backends",        std::vector<std::string>(a.backends.begin(), a.backends.end())},
                {"nas_available",   a.nas_available},
                {"cloud_available", a.cloud_available},
                {"size_bytes",      a.size_bytes},
            }},
        };
        if (!a.meta.empty()) entry["meta"] = a.meta;
        if (!a.architecture.empty()) entry["architecture"] = a.architecture;
        data.push_back(std::move(entry));
    }

    return make_json_res(200, {
        {"object", "list"},
        {"scope",  "cluster"},
        {"data",   data},
    });
}

server_http_res_ptr server_cluster_router::handle_get_routing_history(const server_http_req & req) {
    size_t limit = 50;
    const std::string lim_str = req.get_param("limit");
    if (!lim_str.empty()) {
        try {
            limit = std::clamp<size_t>((size_t) std::stoul(lim_str), 1, MAX_ROUTING_HISTORY);
        } catch (...) {}
    }

    json items = json::array();
    {
        std::lock_guard<std::mutex> lk(mesh_mtx_);
        for (size_t i = 0; i < routing_history_.size() && i < limit; ++i) {
            const auto & r = routing_history_[i];
            items.push_back({
                {"seq",          r.seq},
                {"timestamp_ms", r.timestamp_ms},
                {"method",       r.method},
                {"path",         r.path},
                {"model",        r.model},
                {"context_id",   r.context_id},
                {"routed_node",  r.routed_node},
                {"route_reason", r.route_reason},
                {"status",       r.status},
                {"latency_ms",   r.latency_ms},
                {"stream",       r.stream},
                {"detail",       r.detail},
            });
        }
    }
    return make_json_res(200, {{"object", "list"}, {"data", items}});
}

server_http_res_ptr server_cluster_router::handle_get_contexts_index(const server_http_req &) {
    json arr = json::array();
    {
        std::lock_guard<std::mutex> lk(mesh_mtx_);
        for (const auto & [cid, loc] : contexts_) {
            arr.push_back({
                {"context_id",    loc.context_id},
                {"node_id",       loc.node_id},
                {"model",         loc.model},
                {"updated_at_ms", loc.updated_at_ms},
            });
        }
    }
    return make_json_res(200, {{"node_id", self_node_id_}, {"contexts", arr}});
}

server_http_res_ptr server_cluster_router::handle_post_node_state(const server_http_req & req) {
    const std::string node_id = req.get_param("id");
    json body = json::parse_no_throw(req.body);
    if (body.is_discarded() || !body.is_object()) {
        return make_error_res(400, "request body must be a JSON object");
    }

    const std::string state_raw = body.value("state", std::string());
    cluster_node_state new_state = cluster_node_state::ACTIVE;
    if (!cluster_node_state_from_str(state_raw, new_state)) {
        return make_error_res(400, "invalid 'state' (expected 'active', 'drain', or 'disabled')");
    }
    const bool unload_models    = body.value("unload_models", false);
    const bool force_unload     = body.value("force", false);
    const bool migrate_contexts = body.value("migrate_contexts", new_state == cluster_node_state::DRAIN);

    std::string target_url;
    std::vector<std::string> to_unload;
    std::vector<std::tuple<std::string, std::string, std::string>> to_migrate; // (cid, dst_node_id, model)
    json node_json;

    {
        std::lock_guard<std::mutex> lk(mesh_mtx_);
        auto it = peers_.find(node_id);
        if (it == peers_.end()) {
            return make_error_res(404, "cluster node not found: " + node_id, "not_found");
        }
        auto & p = it->second;
        p.participation = new_state;
        p.participation_updated_ms = now_epoch_ms();
        target_url = p.url;
        if (unload_models) {
            for (const auto & m : p.models) {
                if (m.status == "loaded" && (force_unload || !p.pinned_models.count(m.id))) {
                    to_unload.push_back(m.id);
                }
            }
        }
        if (migrate_contexts && new_state == cluster_node_state::DRAIN) {
            for (const auto & [cid, loc] : contexts_) {
                if (loc.node_id == node_id && is_safe_path_id(cid)) {
                    const std::string dst = pick_migration_target_locked(node_id, loc.model);
                    if (!dst.empty()) {
                        to_migrate.emplace_back(cid, dst, loc.model);
                    }
                }
            }
        }
        save_state_to_disk_locked();
        node_json = peer_to_json_locked(p);
    }

    json migrated = json::array();
    for (const auto & [cid, dst_nid, cmodel] : to_migrate) {
        std::string merr;
        const bool ok = migrate_context_p2p(cid, node_id, dst_nid, cmodel, merr);
        migrated.push_back({
            {"context_id", cid},
            {"from_node",  node_id},
            {"to_node",    dst_nid},
            {"ok",         ok},
            {"error",      merr},
        });
    }

    json unloaded = json::array();
    if (unload_models && !target_url.empty()) {
        for (const auto & mid : to_unload) {
            auto r = peer_http_post(target_url, "/models/unload", safe_json_to_str({{"model", mid}}), 30);
            if (r.ok) {
                unloaded.push_back(mid);
                std::lock_guard<std::mutex> lk(mesh_mtx_);
                auto it = peers_.find(node_id);
                if (it != peers_.end()) {
                    for (auto & m : it->second.models) {
                        if (m.id == mid) m.status = "unloaded";
                    }
                }
            }
        }
    }

    broadcast_sync_async();

    return make_json_res(200, {
        {"status",            "ok"},
        {"node",              node_json},
        {"unloaded",          unloaded},
        {"migrated_contexts", migrated},
    });
}

server_http_res_ptr server_cluster_router::handle_post_node_register(const server_http_req & req) {
    json body = json::parse_no_throw(req.body);
    if (body.is_discarded() || !body.is_object()) {
        return make_error_res(400, "request body must be a JSON object");
    }
    const std::string node_id = sanitize_id(body.value("node_id", std::string()));
    const std::string url = normalize_url(body.value("url", std::string()));
    const auto parsed = parse_http_url(url);
    if (node_id.empty() || !parsed.valid) {
        return make_error_res(400, "'node_id' and valid 'url' are required");
    }
    if (!is_allowed_peer_url(parsed)) {
        return make_error_res(400, "peer URL host is blocked by SSRF guard (must be loopback or private LAN unless LLAMA_CLUSTER_ALLOW_EXTERNAL_PEERS=1)", "invalid_peer_url");
    }
    if (node_id == self_node_id_) {
        return make_error_res(400, "cannot register self node_id");
    }

    {
        std::lock_guard<std::mutex> lk(mesh_mtx_);
        auto & p = peers_[node_id];
        p.node_id = node_id;
        p.url = url;
        p.is_self = false;
        p.ephemeral = body.value("ephemeral", true);
        p.cloud_worker = body.value("cloud_worker", false);
        p.cloud_instance_id = body.value("cloud_instance_id", std::string());
        p.online = true;
        p.consecutive_failures = 0;
        p.last_seen_ms = now_epoch_ms();
        if (body.contains("backend") && body.at("backend").is_string()) {
            p.backend = body.at("backend").get<std::string>();
        }
        if (body.contains("gpu_name") && body.at("gpu_name").is_string()) {
            p.gpu_name = body.at("gpu_name").get<std::string>();
        }
        if (body.contains("vram_total_bytes") && body.at("vram_total_bytes").is_number_integer()) {
            p.vram_total_bytes = body.at("vram_total_bytes").get<uint64_t>();
            p.vram_free_bytes = body.value("vram_free_bytes", p.vram_total_bytes);
        }
        if (body.contains("tp_group_id") && body.at("tp_group_id").is_string()) {
            p.tp_group_id = body.at("tp_group_id").get<std::string>();
            p.tp_size = body.value("tp_size", 1);
            p.tp_group_active = body.value("tp_group_active", false);
        }
        save_state_to_disk_locked();
    }

    // Immediate probe so its models appear right away
    poll_peer(node_id, url, node_id == self_node_id_);
    broadcast_sync_async();

    json nj;
    {
        std::lock_guard<std::mutex> lk(mesh_mtx_);
        auto it = peers_.find(node_id);
        if (it == peers_.end()) {
            return make_error_res(404, "cluster node was removed during registration: " + node_id, "not_found");
        }
        nj = peer_to_json_locked(it->second);
    }
    return make_json_res(200, {{"status", "registered"}, {"node", nj}});
}

server_http_res_ptr server_cluster_router::handle_post_node_leave(const server_http_req & req) {
    const std::string node_id = req.get_param("id");
    if (node_id == self_node_id_) {
        return make_error_res(400, "cannot remove self node from mesh; use state='disabled' instead");
    }
    {
        std::lock_guard<std::mutex> lk(mesh_mtx_);
        auto it = peers_.find(node_id);
        if (it == peers_.end()) {
            return make_error_res(404, "cluster node not found: " + node_id, "not_found");
        }
        if (it->second.ephemeral) {
            peers_.erase(it);
        } else {
            it->second.online = false;
            it->second.participation = cluster_node_state::DRAIN;
            it->second.participation_updated_ms = now_epoch_ms();
        }
        save_state_to_disk_locked();
    }
    broadcast_sync_async();
    return make_json_res(200, {{"status", "left"}, {"node_id", node_id}});
}

server_http_res_ptr server_cluster_router::handle_post_sync(const server_http_req & req) {
    json body = json::parse_no_throw(req.body);
    if (body.is_discarded() || !body.is_object()) {
        return make_error_res(400, "invalid JSON payload");
    }
    apply_sync_payload(body);
    return make_json_res(200, {{"status", "synced"}, {"node_id", self_node_id_}});
}

server_http_res_ptr server_cluster_router::handle_post_model_load(const server_http_req & req) {
    json body = json::parse_no_throw(req.body);
    if (body.is_discarded() || !body.is_object()) {
        return make_error_res(400, "request body must be a JSON object");
    }
    const std::string model = body.value("model", std::string());
    if (model.empty()) {
        return make_error_res(400, "'model' is required");
    }
    std::string node_id = body.value("node_id", std::string());
    std::string target_url;

    if (node_id.empty()) {
        const auto dec = select_route("chat", model, "");
        if (!dec.ok) {
            return make_error_res(dec.http_status, dec.error_message, dec.error_code);
        }
        node_id = dec.node_id;
        target_url = dec.target_url;
    } else {
        std::lock_guard<std::mutex> lk(mesh_mtx_);
        auto it = peers_.find(node_id);
        if (it == peers_.end()) {
            return make_error_res(404, "cluster node not found: " + node_id, "not_found");
        }
        if (it->second.participation == cluster_node_state::DISABLED) {
            return make_error_res(409, "node '" + node_id + "' is disabled");
        }
        std::string reject;
        const uint64_t est = estimate_model_size_bytes(it->second, model);
        if (!body.value("force", false) && !can_node_load_safely_locked(it->second, model, est, reject)) {
            return make_error_res(409, "cannot safely load on '" + node_id + "': " + reject, "pin_or_tp_protected");
        }
        target_url = it->second.url;
    }

    std::string err;
    if (!trigger_peer_model_load(node_id, target_url, body.value("kind", std::string("chat")), model, err)) {
        return make_error_res(502, err);
    }

    return make_json_res(200, {
        {"status",  "loaded"},
        {"model",   model},
        {"node_id", node_id},
    });
}

server_http_res_ptr server_cluster_router::handle_post_model_unload(const server_http_req & req) {
    json body = json::parse_no_throw(req.body);
    if (body.is_discarded() || !body.is_object()) {
        return make_error_res(400, "request body must be a JSON object");
    }
    const std::string model   = body.value("model", std::string());
    const std::string node_id = body.value("node_id", std::string());
    const bool force          = body.value("force", false);
    if (model.empty() || node_id.empty()) {
        return make_error_res(400, "'model' and 'node_id' are required");
    }

    std::string target_url;
    {
        std::lock_guard<std::mutex> lk(mesh_mtx_);
        auto it = peers_.find(node_id);
        if (it == peers_.end()) {
            return make_error_res(404, "cluster node not found: " + node_id, "not_found");
        }
        if (!force && it->second.pinned_models.count(model)) {
            return make_error_res(409, "model '" + model + "' is pinned on '" + node_id + "' (unpin first or pass force=true)", "model_pinned");
        }
        if (!force && it->second.tp_group_active && it->second.tp_size >= 3 && it->second.tp_active_model == model) {
            return make_error_res(409, "model '" + model + "' is served by active TP=3 group '" + it->second.tp_group_id + "'", "tp_group_protected");
        }
        target_url = it->second.url;
    }

    auto res = peer_http_post(target_url, "/models/unload", safe_json_to_str({{"model", model}}), 30);
    if (!res.ok) {
        return make_error_res(502, "unload failed on '" + node_id + "': " + (res.body.empty() ? res.error : res.body));
    }

    {
        std::lock_guard<std::mutex> lk(mesh_mtx_);
        auto it = peers_.find(node_id);
        if (it != peers_.end()) {
            for (auto & m : it->second.models) {
                if (m.id == model) m.status = "unloaded";
            }
        }
    }

    return make_json_res(200, {{"status", "unloaded"}, {"model", model}, {"node_id", node_id}});
}

server_http_res_ptr server_cluster_router::handle_post_model_pin(const server_http_req & req) {
    json body = json::parse_no_throw(req.body);
    if (body.is_discarded() || !body.is_object()) {
        return make_error_res(400, "request body must be a JSON object");
    }
    const std::string model   = body.value("model", std::string());
    const std::string node_id = body.value("node_id", self_node_id_);
    const bool pinned         = body.value("pinned", true);
    if (model.empty()) {
        return make_error_res(400, "'model' is required");
    }

    {
        std::lock_guard<std::mutex> lk(mesh_mtx_);
        auto it = peers_.find(node_id);
        if (it == peers_.end()) {
            return make_error_res(404, "cluster node not found: " + node_id, "not_found");
        }
        if (pinned) {
            it->second.pinned_models.insert(model);
        } else {
            it->second.pinned_models.erase(model);
        }
        it->second.participation_updated_ms = now_epoch_ms();
        save_state_to_disk_locked();
    }

    broadcast_sync_async();
    return make_json_res(200, {
        {"status",  "ok"},
        {"model",   model},
        {"node_id", node_id},
        {"pinned",  pinned},
    });
}

server_http_res_ptr server_cluster_router::handle_post_model_move(const server_http_req & req) {
    json body = json::parse_no_throw(req.body);
    if (body.is_discarded() || !body.is_object()) {
        return make_error_res(400, "request body must be a JSON object");
    }
    const std::string model     = body.value("model", std::string());
    const std::string from_node = body.value("from_node", std::string());
    const std::string to_node   = body.value("to_node", std::string());
    const bool force            = body.value("force", false);
    if (model.empty() || from_node.empty() || to_node.empty()) {
        return make_error_res(400, "'model', 'from_node', and 'to_node' are required");
    }
    if (from_node == to_node) {
        return make_error_res(400, "'from_node' and 'to_node' must be different");
    }

    std::string from_url, to_url;
    bool was_pinned = false;
    {
        std::lock_guard<std::mutex> lk(mesh_mtx_);
        auto fit = peers_.find(from_node);
        auto tit = peers_.find(to_node);
        if (fit == peers_.end()) return make_error_res(404, "source node not found: " + from_node, "not_found");
        if (tit == peers_.end()) return make_error_res(404, "destination node not found: " + to_node, "not_found");
        if (tit->second.participation != cluster_node_state::ACTIVE) {
            return make_error_res(409, "destination node '" + to_node + "' is not active");
        }
        if (!force && fit->second.tp_group_active && fit->second.tp_size >= 3 && fit->second.tp_active_model == model) {
            return make_error_res(409, "cannot move active TP=3 group model without force=true", "tp_group_protected");
        }
        std::string reject;
        const uint64_t est = std::max(estimate_model_size_bytes(fit->second, model), estimate_model_size_bytes(tit->second, model));
        if (!force && !can_node_load_safely_locked(tit->second, model, est, reject)) {
            return make_error_res(409, "destination node '" + to_node + "' cannot safely load: " + reject, "pin_or_tp_protected");
        }
        from_url = fit->second.url;
        to_url = tit->second.url;
        was_pinned = fit->second.pinned_models.count(model) > 0;
    }

    // 1. Load on destination first (zero downtime)
    std::string err;
    if (!trigger_peer_model_load(to_node, to_url, "chat", model, err)) {
        return make_error_res(502, "move failed loading on destination: " + err);
    }

    // 2. Unload from source
    auto ures = peer_http_post(from_url, "/models/unload", safe_json_to_str({{"model", model}}), 30);
    {
        std::lock_guard<std::mutex> lk(mesh_mtx_);
        auto fit = peers_.find(from_node);
        auto tit = peers_.find(to_node);
        if (fit != peers_.end()) {
            if (ures.ok) {
                for (auto & m : fit->second.models) {
                    if (m.id == model) m.status = "unloaded";
                }
            }
            if (was_pinned) {
                fit->second.pinned_models.erase(model);
                if (tit != peers_.end()) tit->second.pinned_models.insert(model);
                save_state_to_disk_locked();
            }
        }
    }
    broadcast_sync_async();

    return make_json_res(200, {
        {"status",         "moved"},
        {"model",          model},
        {"from_node",      from_node},
        {"to_node",        to_node},
        {"pin_transferred",was_pinned},
        {"source_unloaded",ures.ok},
    });
}

//
// Cloud Burst HTTP Handlers
//

server_http_res_ptr server_cluster_router::handle_get_cloud_config(const server_http_req &) {
    std::lock_guard<std::mutex> lk(cloud_mtx_);
    return make_json_res(200, cloud_config_to_json_locked());
}

server_http_res_ptr server_cluster_router::handle_put_cloud_config(const server_http_req & req) {
    json body = json::parse_no_throw(req.body);
    if (body.is_discarded() || !body.is_object()) {
        return make_error_res(400, "request body must be a JSON object");
    }

    std::lock_guard<std::mutex> lk(cloud_mtx_);

    // Reject attempts to disable US-only filter on Vast.ai!
    if (body.contains("vastai_us_only") && body.at("vastai_us_only").is_boolean() && !body.at("vastai_us_only").get<bool>()) {
        return make_error_res(400, "vastai_us_only cannot be disabled: US-datacenter policy is hard-enforced", "us_only_enforced");
    }

    if (body.contains("enabled") && body.at("enabled").is_boolean()) {
        cloud_cfg_.enabled = body.at("enabled").get<bool>();
    }
    if (body.contains("auto_burst") && body.at("auto_burst").is_boolean()) {
        cloud_cfg_.auto_burst = body.at("auto_burst").get<bool>();
    }
    if (body.contains("featherless_enabled") && body.at("featherless_enabled").is_boolean()) {
        cloud_cfg_.featherless_enabled = body.at("featherless_enabled").get<bool>();
    }
    if (body.contains("vastai_enabled") && body.at("vastai_enabled").is_boolean()) {
        cloud_cfg_.vastai_enabled = body.at("vastai_enabled").get<bool>();
    }
    if (body.contains("max_instances") && body.at("max_instances").is_number_integer()) {
        cloud_cfg_.max_instances = std::clamp(body.at("max_instances").get<int>(), 0, 16);
    }
    if (body.contains("max_hourly_usd") && body.at("max_hourly_usd").is_number()) {
        cloud_cfg_.max_hourly_usd = std::max(0.0, body.at("max_hourly_usd").get<double>());
    }
    if (body.contains("idle_ttl_sec") && body.at("idle_ttl_sec").is_number_integer()) {
        const int min_ttl = cloud_allow_short_ttl_ ? 1 : 60;
        cloud_cfg_.idle_ttl_sec = std::max(min_ttl, body.at("idle_ttl_sec").get<int>());
    }
    if (body.contains("vastai_default_gpu") && body.at("vastai_default_gpu").is_string()) {
        cloud_cfg_.vastai_default_gpu = body.at("vastai_default_gpu").get<std::string>();
    }
    if (body.contains("s3_model_endpoint") && body.at("s3_model_endpoint").is_string()) {
        cloud_cfg_.s3_model_endpoint = body.at("s3_model_endpoint").get<std::string>();
    }
    if (body.contains("s3_model_bucket") && body.at("s3_model_bucket").is_string()) {
        cloud_cfg_.s3_model_bucket = body.at("s3_model_bucket").get<std::string>();
    }

    // Write-only API keys (persisted mode 0600, NEVER returned)
    bool secrets_changed = false;
    if (body.value("clear_featherless_key", false)) {
        featherless_key_stored_.clear();
        secrets_changed = true;
    } else if (body.contains("featherless_api_key") && body.at("featherless_api_key").is_string()) {
        const std::string k = trim_str(body.at("featherless_api_key").get<std::string>());
        if (!k.empty()) {
            featherless_key_stored_ = k;
            secrets_changed = true;
        }
    }

    if (body.value("clear_vastai_key", false)) {
        vastai_key_stored_.clear();
        secrets_changed = true;
    } else if (body.contains("vastai_api_key") && body.at("vastai_api_key").is_string()) {
        const std::string k = trim_str(body.at("vastai_api_key").get<std::string>());
        if (!k.empty()) {
            vastai_key_stored_ = k;
            secrets_changed = true;
        }
    }

    std::string err;
    if (!save_cloud_config_to_disk_locked(err)) {
        return make_error_res(500, "failed to save cloud config: " + err);
    }
    if (secrets_changed && !save_cloud_secrets_to_disk_locked(err)) {
        return make_error_res(500, "failed to save cloud secrets (0600): " + err);
    }

    return make_json_res(200, cloud_config_to_json_locked());
}

server_http_res_ptr server_cluster_router::handle_get_cloud_instances(const server_http_req &) {
    std::lock_guard<std::mutex> lk(cloud_mtx_);
    const int64_t now = now_epoch_ms();
    json arr = json::array();
    for (const auto & [id, inst] : cloud_instances_) {
        arr.push_back(cloud_instance_to_json_locked(inst, now));
    }
    return make_json_res(200, {
        {"object",          "list"},
        {"enabled",         cloud_cfg_.enabled},
        {"auto_burst",      cloud_cfg_.auto_burst},
        {"active_count",    active_cloud_count_locked()},
        {"max_instances",   cloud_cfg_.max_instances},
        {"hourly_burn_usd", current_cloud_burn_locked()},
        {"max_hourly_usd",  cloud_cfg_.max_hourly_usd},
        {"idle_ttl_sec",    cloud_cfg_.idle_ttl_sec},
        {"vastai_us_only",  true},
        {"instances",       arr},
    });
}

server_http_res_ptr server_cluster_router::handle_post_cloud_launch(const server_http_req & req) {
    json body = json::parse_no_throw(req.body);
    if (body.is_discarded() || !body.is_object()) {
        return make_error_res(400, "request body must be a JSON object");
    }

    const std::string provider = body.value("provider", std::string("vastai"));
    const std::string model    = body.value("model", std::string());
    const std::string region   = body.value("region", std::string("US"));
    const std::string gpu      = body.value("gpu", std::string());
    const double hourly_hint   = body.value("hourly_usd", 0.0);

    std::unique_lock<std::mutex> lk(cloud_mtx_);
    cluster_cloud_instance inst;
    int status = 500;
    std::string err;
    if (!launch_cloud_instance_locked(lk, provider, model, region, gpu, hourly_hint, inst, status, err)) {
        return make_error_res(status, err, "cloud_launch_rejected");
    }

    const int64_t now = now_epoch_ms();
    return make_json_res(200, {
        {"status",          "launched"},
        {"instance",        cloud_instance_to_json_locked(inst, now)},
        {"hourly_burn_usd", current_cloud_burn_locked()},
        {"active_count",    active_cloud_count_locked()},
    });
}

server_http_res_ptr server_cluster_router::handle_post_cloud_destroy(const server_http_req & req) {
    const std::string id = req.get_param("id");
    std::unique_lock<std::mutex> lk(cloud_mtx_);
    std::string err;
    if (!destroy_cloud_instance_locked(lk, id, "manual_destroy", err)) {
        return make_error_res(404, err, "not_found");
    }
    return make_json_res(200, {
        {"status",          "destroyed"},
        {"id",              id},
        {"active_count",    active_cloud_count_locked()},
        {"hourly_burn_usd", current_cloud_burn_locked()},
    });
}

server_http_res_ptr server_cluster_router::handle_post_cloud_destroy_all(const server_http_req &) {
    std::unique_lock<std::mutex> lk(cloud_mtx_);
    std::vector<std::string> targets;
    for (const auto & [id, inst] : cloud_instances_) {
        if (inst.status != "destroyed") {
            targets.push_back(id);
        }
    }
    json destroyed = json::array();
    for (const auto & id : targets) {
        std::string err;
        if (destroy_cloud_instance_locked(lk, id, "emergency_kill_switch", err)) {
            destroyed.push_back(id);
        }
    }
    return make_json_res(200, {
        {"status",          "destroyed_all"},
        {"destroyed",       destroyed},
        {"remaining",       active_cloud_count_locked()},
        {"hourly_burn_usd", current_cloud_burn_locked()},
    });
}

//
// Hybrid-CLS-v3 Context Compose + CRC32 Bundle Export/Import Handlers
//

static json cls_info_to_json_v3(const llama_cls_context_info & info, const llama_cls_context_manager & mgr) {
    json files = json::array();
    for (const auto & f : info.files) {
        files.push_back({
            {"path",         f.path},
            {"content_hash", f.content_hash},
            {"pool_start",   f.pool_start},
            {"pool_count",   f.pool_count},
            {"token_start",  f.token_start},
            {"token_count",  f.token_count},
            {"token_est",    f.token_est},
            {"tombstoned",   f.tombstoned},
        });
    }
    const auto hst = mgr.store_stats();
    json j = {
        {"object",            "cls_context"},
        {"context_id",        info.context_id},
        {"parent_context_id", info.parent_context_id.empty() ? json(nullptr) : json(info.parent_context_id)},
        {"segment_id",        info.segment_id},
        {"mode",              info.mode},
        {"total_pools",       info.total_pools},
        {"live_pools",        info.live_pools},
        {"tombstoned_pools",  info.tombstoned_pools},
        {"total_tokens",      info.total_tokens},
        {"total_tokens_est",  info.total_tokens_est},
        {"kvzip_applied",     info.kvzip_applied},
        {"kvzip_kept_pools",  info.kvzip_kept_pools},
        {"kvzip_pruned_pools",info.kvzip_pruned_pools},
        {"kvzip_ratio",       info.kvzip_ratio},
        {"kvzip_recon_cosine",info.kvzip_recon_cosine},
        {"files",             files},
        {"hkv_l4", {
            {"l4_online",            hst.l4_online},
            {"o_direct_active",      hst.o_direct_active},
            {"io_uring_active",      hst.io_uring_active},
            {"io_uring_batches",     hst.io_uring_batches},
            {"io_uring_ops",         hst.io_uring_ops},
            {"l2_active_vram_bytes", hst.l2_active_vram_bytes},
        }},
    };
    if (info.is_composed) {
        j["chunks_stitched"]              = info.compose_telemetry.chunks_stitched;
        j["recompute_ratio"]              = info.compose_telemetry.recompute_ratio;
        j["recompute_tokens"]             = info.compose_telemetry.recompute_tokens;
        j["deltanet_prefix_reuse_tokens"] = info.compose_telemetry.deltanet_prefix_reuse_tokens;
        j["deltanet_tail_tokens"]         = info.compose_telemetry.deltanet_tail_tokens;
        j["deltanet_chunkwise_refresh"]   = info.compose_telemetry.deltanet_chunkwise_refresh;
        j["epic_sinks_suppressed"]        = info.compose_telemetry.epic_sinks_suppressed;
        j["estimated_ttft_speedup"]       = info.compose_telemetry.estimated_ttft_speedup;
    }
    return j;
}

server_http_res_ptr server_cluster_router::handle_local_post_contexts_compose(const server_http_req & req) {
    if (req.body.size() > (4ULL << 20)) {
        return make_error_res(413, "compose request exceeds 4 MiB limit", "payload_too_large");
    }
    json body = json::parse_no_throw(req.body);
    if (body.is_discarded() || !body.is_object() ||
        !body.contains("file_context_ids") || !body.at("file_context_ids").is_array()) {
        return make_error_res(400, "'file_context_ids' array is required", "invalid_request");
    }
    const auto & arr = body.at("file_context_ids");
    if (arr.empty() || arr.size() > 256u) {
        return make_error_res(400, "'file_context_ids' must contain 1..256 entries", "invalid_request");
    }
    std::vector<std::string> cids;
    cids.reserve(arr.size());
    for (const auto & item : arr) {
        if (!item.is_string() || !is_safe_path_id(item.get<std::string>())) {
            return make_error_res(400, "invalid context id in 'file_context_ids'", "invalid_id");
        }
        cids.push_back(item.get<std::string>());
    }
    const float blend_ratio = std::clamp(body.value("blend_ratio", 0.15f), 0.01f, 1.0f);
    const bool  is_hybrid   = body.value("is_hybrid_deltanet", false);

    auto & mgr = llama_cls_context_manager::global(llama_fast_cache::global().kv_cache_dir());
    llama_cls_context_info info;
    std::string err;
    if (!mgr.compose_contexts_auto(cids, blend_ratio, is_hybrid, info, err)) {
        return make_error_res(err.find("not found") != std::string::npos ? 404 : 400, err, "compose_failed");
    }
    return make_json_res(200, cls_info_to_json_v3(info, mgr));
}

server_http_res_ptr server_cluster_router::handle_local_get_context_bundle(const server_http_req & req) {
    const std::string id = req.get_param("id");
    if (!is_safe_path_id(id)) {
        return make_error_res(400, "invalid context id", "invalid_id");
    }
    auto & mgr = llama_cls_context_manager::global(llama_fast_cache::global().kv_cache_dir());
    std::vector<uint8_t> bundle;
    std::string err;
    if (!mgr.export_context_bundle(id, bundle, err)) {
        return make_error_res(404, err, "not_found");
    }
    auto res = std::make_unique<server_http_res>();
    res->status = 200;
    res->content_type = "application/octet-stream";
    res->data.assign(reinterpret_cast<const char *>(bundle.data()), bundle.size());
    res->headers["X-Llama-Context-Id"] = id;
    return res;
}

server_http_res_ptr server_cluster_router::handle_local_post_context_import(const server_http_req & req) {
    if (req.body.empty()) {
        return make_error_res(400, "empty bundle payload", "invalid_request");
    }
    if (req.body.size() > llama_cls_context_manager::kMaxContextBundleBytes) {
        return make_error_res(413, "context bundle exceeds 256 MiB hard cap", "payload_too_large");
    }

    std::string override_cid = req.get_param("context_id");
    if (!override_cid.empty() && !is_safe_path_id(override_cid)) {
        return make_error_res(400, "invalid context_id parameter", "invalid_id");
    }

    std::string raw_bytes;
    bool is_json_envelope = false;
    for (const auto & [k, v] : req.headers) {
        if (to_lower_str(k) == "content-type" && to_lower_str(v).find("application/json") != std::string::npos) {
            is_json_envelope = true;
            break;
        }
    }
    if (is_json_envelope) {
        json body = json::parse_no_throw(req.body);
        if (body.is_discarded() || !body.is_object() || !body.contains("bundle_b64") || !body.at("bundle_b64").is_string()) {
            return make_error_res(400, "JSON import requires 'bundle_b64' string", "invalid_request");
        }
        if (override_cid.empty() && body.contains("context_id") && body.at("context_id").is_string()) {
            override_cid = body.at("context_id").get<std::string>();
            if (!override_cid.empty() && !is_safe_path_id(override_cid)) {
                return make_error_res(400, "invalid context_id", "invalid_id");
            }
        }
        try {
            raw_bytes = base64::decode(body.at("bundle_b64").get<std::string>());
        } catch (const std::exception &) {
            return make_error_res(400, "invalid base64 in 'bundle_b64'", "invalid_request");
        }
        if (raw_bytes.size() > llama_cls_context_manager::kMaxContextBundleBytes) {
            return make_error_res(413, "decoded bundle exceeds 256 MiB hard cap", "payload_too_large");
        }
    } else {
        raw_bytes = req.body;
    }

    auto & mgr = llama_cls_context_manager::global(llama_fast_cache::global().kv_cache_dir());
    llama_cls_context_info info;
    std::string err;
    if (!mgr.import_context_bundle(
            reinterpret_cast<const uint8_t *>(raw_bytes.data()),
            raw_bytes.size(),
            override_cid,
            info,
            err)) {
        return make_error_res(400, err, "invalid_bundle");
    }
    return make_json_res(200, cls_info_to_json_v3(info, mgr));
}

server_http_res_ptr server_cluster_router::handle_cluster_post_contexts_compose(const server_http_req & req) {
    if (req.body.size() > (4ULL << 20)) {
        return make_error_res(413, "compose request exceeds 4 MiB limit", "payload_too_large");
    }
    json body = json::parse_no_throw(req.body);
    if (body.is_discarded() || !body.is_object() ||
        !body.contains("file_context_ids") || !body.at("file_context_ids").is_array()) {
        return make_error_res(400, "'file_context_ids' array is required", "invalid_request");
    }
    const auto & arr = body.at("file_context_ids");
    if (arr.empty() || arr.size() > 256u) {
        return make_error_res(400, "'file_context_ids' must contain 1..256 entries", "invalid_request");
    }
    for (const auto & item : arr) {
        if (!item.is_string() || !is_safe_path_id(item.get<std::string>())) {
            return make_error_res(400, "invalid context id in 'file_context_ids'", "invalid_id");
        }
    }
    return proxy_routed_request("POST", req, "/v1/contexts/compose", "context");
}

server_http_res_ptr server_cluster_router::handle_cluster_get_context_bundle(const server_http_req & req) {
    const std::string id = req.get_param("id");
    if (!is_safe_path_id(id)) {
        return make_error_res(400, "invalid context id", "invalid_id");
    }

    std::string target_node_id;
    std::string target_url;
    bool target_is_self = false;
    {
        std::lock_guard<std::mutex> lk(mesh_mtx_);
        auto cit = contexts_.find(id);
        if (cit != contexts_.end()) {
            auto pit = peers_.find(cit->second.node_id);
            if (pit != peers_.end() && pit->second.online) {
                target_node_id = pit->second.node_id;
                target_url     = pit->second.url;
                target_is_self = pit->second.is_self;
            }
        }
    }

    if (target_node_id.empty() || target_is_self) {
        auto local_res = handle_local_get_context_bundle(req);
        local_res->headers["X-Llama-Routed-Node"] = self_node_id_;
        local_res->headers["X-Llama-Route-Reason"] = "context_sticky";
        return local_res;
    }

    const auto u = parse_http_url(target_url);
    if (!is_allowed_peer_url(u)) {
        return make_error_res(403, "peer URL blocked by SSRF guard", "invalid_peer_url");
    }

    auto gres = peer_http_get(target_url, "/v1/contexts/" + id + "/bundle", 60);
    if (!gres.ok) {
        return make_error_res(gres.status > 0 ? gres.status : 502,
            gres.body.empty() ? ("failed to fetch bundle: " + gres.error) : gres.body,
            "bundle_fetch_failed");
    }
    if (gres.body.size() > llama_cls_context_manager::kMaxContextBundleBytes) {
        return make_error_res(413, "remote context bundle exceeds 256 MiB hard cap", "payload_too_large");
    }

    auto res = std::make_unique<server_http_res>();
    res->status       = 200;
    res->content_type = "application/octet-stream";
    res->data         = std::move(gres.body);
    res->headers["X-Llama-Routed-Node"] = target_node_id;
    res->headers["X-Llama-Route-Reason"] = "context_sticky";
    res->headers["X-Llama-Context-Id"]  = id;
    return res;
}

server_http_res_ptr server_cluster_router::handle_cluster_post_context_import(const server_http_req & req) {
    if (req.body.empty()) {
        return make_error_res(400, "empty bundle payload", "invalid_request");
    }
    if (req.body.size() > llama_cls_context_manager::kMaxContextBundleBytes) {
        return make_error_res(413, "context bundle exceeds 256 MiB hard cap", "payload_too_large");
    }

    std::string target_nid = req.get_param("target_node_id");
    std::string model      = req.get_param("model");
    std::string ctx_id_param = req.get_param("context_id");
    if (!ctx_id_param.empty() && !is_safe_path_id(ctx_id_param)) {
        return make_error_res(400, "invalid context_id parameter", "invalid_id");
    }
    for (const auto & [k, v] : req.headers) {
        if (to_lower_str(k) == "x-llama-target-node" && target_nid.empty()) {
            target_nid = v;
        }
    }

    std::string target_url;
    bool target_is_self = false;
    {
        std::lock_guard<std::mutex> lk(mesh_mtx_);
        if (target_nid.empty()) {
            target_nid = pick_migration_target_locked("", model);
        }
        auto pit = peers_.find(target_nid);
        if (pit == peers_.end() || !pit->second.online || pit->second.participation != cluster_node_state::ACTIVE) {
            return make_error_res(503, "no eligible Active node for context import", "no_eligible_node");
        }
        target_url     = pit->second.url;
        target_is_self = pit->second.is_self;
    }

    if (target_is_self) {
        auto local_res = handle_local_post_context_import(req);
        if (local_res->status >= 200 && local_res->status < 300) {
            json rj = json::parse_no_throw(local_res->data);
            if (!rj.is_discarded() && rj.is_object()) {
                const std::string cid = rj.value("context_id", ctx_id_param);
                if (!cid.empty()) {
                    if (!is_safe_path_id(cid)) {
                        return make_error_res(400, "invalid imported context_id", "invalid_id");
                    }
                    record_context_location(cid, self_node_id_, model);
                }
            }
        }
        local_res->headers["X-Llama-Routed-Node"] = self_node_id_;
        return local_res;
    }

    const auto u = parse_http_url(target_url);
    if (!is_allowed_peer_url(u)) {
        return make_error_res(403, "target peer URL blocked by SSRF guard", "invalid_peer_url");
    }

    std::string ctype = "application/octet-stream";
    for (const auto & [k, v] : req.headers) {
        if (to_lower_str(k) == "content-type" && !v.empty()) {
            ctype = v;
            break;
        }
    }
    std::string dst_path = "/v1/contexts/import";
    if (!ctx_id_param.empty()) {
        dst_path += "?context_id=" + ctx_id_param;
    }
    auto pres = peer_http_post_bytes(target_url, dst_path, req.body, ctype, 60);
    if (!pres.ok) {
        return make_error_res(pres.status > 0 ? pres.status : 502,
            pres.body.empty() ? ("import failed on peer: " + pres.error) : pres.body,
            "bundle_import_failed");
    }

    json rj = json::parse_no_throw(pres.body);
    if (!rj.is_discarded() && rj.is_object()) {
        const std::string cid = rj.value("context_id", ctx_id_param);
        if (!cid.empty()) {
            if (!is_safe_path_id(cid)) {
                return make_error_res(400, "peer returned invalid context_id", "invalid_id");
            }
            record_context_location(cid, target_nid, model);
        }
    }
    auto res = std::make_unique<server_http_res>();
    res->status       = pres.status > 0 ? pres.status : 200;
    res->content_type = "application/json; charset=utf-8";
    res->data         = pres.body;
    res->headers["X-Llama-Routed-Node"] = target_nid;
    res->headers["X-Llama-Route-Reason"] = "context_import";
    return res;
}

//
// Route Registration (Exclusively under /cluster/v1/*)
//

void server_cluster_router::register_routes(
    server_http_context & ctx_http,
    const std::function<server_http_context::handler_t(server_http_context::handler_t)> & wrap) {

    if (!cluster_router_env_enabled()) {
        SRV_INF("cluster router disabled via %s=0; skipping /cluster/v1/* routes\n", "LLAMA_CLUSTER_ENABLED");
        return;
    }

    // Control plane & status
    ctx_http.get ("/cluster/v1/status",            wrap([this](const server_http_req & req) { return handle_get_status(req); }));
    ctx_http.get ("/cluster/v1/models",            wrap([this](const server_http_req & req) { return handle_get_models(req); }));
    ctx_http.get ("/cluster/v1/routing/history",   wrap([this](const server_http_req & req) { return handle_get_routing_history(req); }));
    ctx_http.get ("/cluster/v1/contexts/index",    wrap([this](const server_http_req & req) { return handle_get_contexts_index(req); }));

    // Node participation & dynamic peer mesh membership
    ctx_http.post("/cluster/v1/nodes/register",    wrap([this](const server_http_req & req) { return handle_post_node_register(req); }));
    ctx_http.post("/cluster/v1/nodes/:id/state",   wrap([this](const server_http_req & req) { return handle_post_node_state(req); }));
    ctx_http.post("/cluster/v1/nodes/:id/leave",   wrap([this](const server_http_req & req) { return handle_post_node_leave(req); }));
    ctx_http.del ("/cluster/v1/nodes/:id",         wrap([this](const server_http_req & req) { return handle_post_node_leave(req); }));
    ctx_http.post("/cluster/v1/sync",              wrap([this](const server_http_req & req) { return handle_post_sync(req); }));

    // Model lifecycle (load, unload, pin, move)
    ctx_http.post("/cluster/v1/models/load",       wrap([this](const server_http_req & req) { return handle_post_model_load(req); }));
    ctx_http.post("/cluster/v1/models/unload",     wrap([this](const server_http_req & req) { return handle_post_model_unload(req); }));
    ctx_http.post("/cluster/v1/models/pin",        wrap([this](const server_http_req & req) { return handle_post_model_pin(req); }));
    ctx_http.post("/cluster/v1/models/move",       wrap([this](const server_http_req & req) { return handle_post_model_move(req); }));

    // Cloud Burst Manager (Featherless Cloud + Vast.ai US-only)
    ctx_http.get ("/cluster/v1/cloud/config",      wrap([this](const server_http_req & req) { return handle_get_cloud_config(req); }));
    ctx_http.put ("/cluster/v1/cloud/config",      wrap([this](const server_http_req & req) { return handle_put_cloud_config(req); }));
    ctx_http.post("/cluster/v1/cloud/config",      wrap([this](const server_http_req & req) { return handle_put_cloud_config(req); }));
    ctx_http.get ("/cluster/v1/cloud/instances",   wrap([this](const server_http_req & req) { return handle_get_cloud_instances(req); }));
    ctx_http.post("/cluster/v1/cloud/launch",      wrap([this](const server_http_req & req) { return handle_post_cloud_launch(req); }));
    ctx_http.post("/cluster/v1/cloud/destroy/:id", wrap([this](const server_http_req & req) { return handle_post_cloud_destroy(req); }));
    ctx_http.post("/cluster/v1/cloud/destroy-all", wrap([this](const server_http_req & req) { return handle_post_cloud_destroy_all(req); }));

    // Routed inference & media endpoints (/cluster/v1/* -> target peer /v1/*)
    ctx_http.post("/cluster/v1/chat/completions", wrap([this](const server_http_req & req) {
        return proxy_routed_request("POST", req, "/v1/chat/completions", "chat");
    }));
    ctx_http.post("/cluster/v1/completions", wrap([this](const server_http_req & req) {
        return proxy_routed_request("POST", req, "/v1/completions", "completions");
    }));
    ctx_http.post("/cluster/v1/responses", wrap([this](const server_http_req & req) {
        return proxy_routed_request("POST", req, "/v1/responses", "responses");
    }));

    // Routed CLS-v2 / Hybrid-CLS-v3 Context endpoints
    ctx_http.post("/cluster/v1/contexts/prefill_files", wrap([this](const server_http_req & req) {
        return proxy_routed_request("POST", req, "/v1/contexts/prefill_files", "context");
    }));
    ctx_http.post("/cluster/v1/contexts/update_diff", wrap([this](const server_http_req & req) {
        return proxy_routed_request("POST", req, "/v1/contexts/update_diff", "context");
    }));
    ctx_http.post("/cluster/v1/contexts/compose", wrap([this](const server_http_req & req) {
        return handle_cluster_post_contexts_compose(req);
    }));
    ctx_http.post("/cluster/v1/contexts/import", wrap([this](const server_http_req & req) {
        return handle_cluster_post_context_import(req);
    }));
    ctx_http.post("/cluster/v1/contexts/compact", wrap([this](const server_http_req & req) {
        return proxy_routed_request("POST", req, "/v1/contexts/compact", "context");
    }));
    ctx_http.get ("/cluster/v1/contexts/:id/bundle", wrap([this](const server_http_req & req) {
        return handle_cluster_get_context_bundle(req);
    }));
    ctx_http.get ("/cluster/v1/contexts/:id", wrap([this](const server_http_req & req) {
        const std::string id = req.get_param("id");
        if (!is_safe_path_id(id)) {
            return make_error_res(400, "invalid context id", "invalid_id");
        }
        return proxy_routed_request("GET", req, "/v1/contexts/" + id, "context");
    }));
    ctx_http.post("/cluster/v1/contexts/:id/evict", wrap([this](const server_http_req & req) {
        const std::string id = req.get_param("id");
        if (!is_safe_path_id(id)) {
            return make_error_res(400, "invalid context id", "invalid_id");
        }
        return proxy_routed_request("POST", req, "/v1/contexts/" + id + "/evict", "context");
    }));

    // Routed Image & Video endpoints
    ctx_http.post("/cluster/v1/images/generations", wrap([this](const server_http_req & req) {
        return proxy_routed_request("POST", req, "/v1/images/generations", "image");
    }));
    ctx_http.post("/cluster/v1/images/edits", wrap([this](const server_http_req & req) {
        return proxy_routed_request("POST", req, "/v1/images/edits", "image");
    }));
    ctx_http.get ("/cluster/v1/images/status", wrap([this](const server_http_req & req) {
        return proxy_routed_request("GET", req, "/v1/images/status", "image");
    }));
    ctx_http.post("/cluster/v1/videos/generations", wrap([this](const server_http_req & req) {
        return proxy_routed_request("POST", req, "/v1/videos/generations", "video");
    }));
    ctx_http.post("/cluster/v1/videos/from-image", wrap([this](const server_http_req & req) {
        return proxy_routed_request("POST", req, "/v1/videos/from-image", "video");
    }));
    ctx_http.get ("/cluster/v1/videos/status", wrap([this](const server_http_req & req) {
        return proxy_routed_request("GET", req, "/v1/videos/status", "video");
    }));
}
