#pragma once

#include "common.h"
#include "server-common.h"
#include "server-http.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// Per-node participation state in the symmetric peer mesh.
//   ACTIVE   : eligible for all routed traffic and auto-placement
//   DRAIN    : finishes in-flight streams while blocking new routed traffic
//   DISABLED : excluded from all routing, auto-placement, and auto-load
enum class cluster_node_state {
    ACTIVE,
    DRAIN,
    DISABLED,
};

std::string        cluster_node_state_to_str(cluster_node_state s);
bool               cluster_node_state_from_str(const std::string & raw, cluster_node_state & out);

struct cluster_model_entry {
    std::string id;
    std::string status;         // "loaded", "loading", "sleeping", "unloaded"
    std::string path;
    std::string kind;           // "chat", "image", "video", "embedding", "rerank", "unknown"
    std::string tp_group;       // non-empty if served by a TP group (e.g. "tp3-strix")
    int         tp_size = 1;
    uint64_t    size_bytes = 0;
    bool        nas_backed = false;
    bool        hot_cached = false;
    bool        cloud_backed = false;
    json        meta = json::object();
    json        architecture = json::object();
};

struct cluster_peer_info {
    std::string        node_id;
    std::string        url;             // e.g. http://10.0.0.10:8080
    bool               is_self = false;
    bool               ephemeral = false; // dynamic join (e.g. M5 Pro or cloud worker)
    bool               cloud_worker = false;
    std::string        cloud_instance_id;
    std::string        cloud_provider;

    // Participation state (persisted + synced across peers)
    cluster_node_state participation = cluster_node_state::ACTIVE;
    int64_t            participation_updated_ms = 0;

    // Live telemetry from periodic heartbeat
    bool               online = false;
    int                consecutive_failures = 0;
    int64_t            last_seen_ms = 0;
    int64_t            last_poll_ms = 0;

    std::string        backend;          // "CUDA", "ROCm", "KILN", "Metal", "Vulkan", "CPU"
    std::string        gpu_name;         // e.g. "Blackwell RTX 6000", "Strix Halo", "Apple M5 Pro"
    bool               is_blackwell = false;
    bool               is_apple_silicon = false;
    uint64_t           vram_free_bytes = 0;
    uint64_t           vram_total_bytes = 0;
    int                slots_busy = 0;
    int                slots_total = 0;
    int                inflight_requests = 0;

    // TP group membership (active TP=3 groups must NEVER be torn down by auto-load)
    std::string        tp_group_id;
    int                tp_size = 1;
    bool               tp_group_active = false;
    std::string        tp_active_model;

    // Fast-cache status
    bool               fast_cache_online = false;
    std::set<std::string> fast_cache_keys;

    // Models reported by this peer
    std::vector<cluster_model_entry> models;

    // Pinned model IDs on this node (must NEVER be evicted by auto-load)
    std::set<std::string> pinned_models;

    // Media capabilities
    bool               has_image_cap = false;
    bool               has_video_cap = false;
    std::string        loaded_image_model;
    std::string        loaded_video_model;

    // XDNA2 / NPU telemetry from /v1/fleet/describe
    bool               npu_online = false;
    double             npu_tops = 0.0;
    std::string        npu_active_workload;
    double             npu_utilization_pct = 0.0;
};

struct cluster_context_location {
    std::string context_id;
    std::string node_id;
    std::string model;
    int64_t     updated_at_ms = 0;
};

struct cluster_routing_record {
    uint64_t    seq = 0;
    int64_t     timestamp_ms = 0;
    std::string method;
    std::string path;
    std::string model;
    std::string context_id;
    std::string routed_node;
    std::string route_reason; // "context_sticky", "loaded_hit", "auto_loaded", "cloud_burst", "rejected"
    int         status = 0;
    int64_t     latency_ms = 0;
    bool        stream = false;
    std::string detail;
};

struct cluster_cloud_config {
    bool        enabled             = false; // HARD DEFAULT: OFF
    bool        auto_burst          = false;
    bool        featherless_enabled = false;
    bool        vastai_enabled      = false;
    bool        vastai_us_only      = true;  // HARD ENFORCED: US datacenters only
    int         max_instances       = 1;     // HARD DEFAULT: 1
    double      max_hourly_usd      = 2.50;
    int         idle_ttl_sec        = 900;   // HARD DEFAULT: 15 minutes
    std::string vastai_default_gpu  = "RTX_4090";
    std::string s3_model_endpoint;
    std::string s3_model_bucket;
};

struct cluster_cloud_instance {
    std::string id;
    std::string provider;        // "featherless" | "vastai"
    std::string external_id;
    std::string model;
    std::string region;          // Always US* for Vast.ai
    std::string gpu;
    double      hourly_usd = 0.0;
    std::string status;          // "provisioning", "running", "stopping", "destroyed"
    int64_t     created_at_ms = 0;
    int64_t     last_used_at_ms = 0;
    std::string endpoint_url;
    std::string node_id;         // peer node_id when registered in mesh
    bool        dry_run = false;
    std::string bootstrap_script;
    std::string destroy_reason;
};

struct cluster_route_decision {
    bool        ok = false;
    std::string node_id;
    std::string target_url;
    std::string route_reason;    // "context_sticky", "loaded_hit", "auto_loaded", "cloud_burst"
    bool        needs_load = false;
    bool        is_cloud_direct = false; // Featherless direct OpenAI-compatible inference
    std::string cloud_instance_id;
    int         http_status = 503;
    std::string error_message;
    std::string error_code;
};

// Symmetric Peer-Mesh Cluster Router & Cloud Burst Control Plane.
// Mounts exclusively under /cluster/v1/* so single-node /v1/* routes remain untouched.
class server_cluster_router {
public:
    server_cluster_router(const common_params & params);
    ~server_cluster_router();

    // Register all /cluster/v1/* routes on ctx_http. Must be called before ctx_http.start().
    void register_routes(
        server_http_context & ctx_http,
        const std::function<server_http_context::handler_t(server_http_context::handler_t)> & wrap);

    // Start background peer-heartbeat and cloud-watchdog threads.
    void start();

    // Stop background threads cleanly.
    void shutdown();

    // Trigger an immediate poll of all peers (useful for tests & post-mutation refresh).
    void poll_once();

    // Trigger an immediate cloud watchdog check (useful for tests).
    void cloud_watchdog_tick();

    // Self identity accessors
    const std::string & self_node_id() const;
    const std::string & self_url() const;

    // Pure selection helper (public for unit testability)
    cluster_route_decision select_route(
        const std::string & request_kind, // "chat", "completions", "responses", "context", "image", "video"
        const std::string & model,
        const std::string & context_id,
        uint64_t            model_size_hint_bytes = 0);

private:
    // Config & persistence
    std::string config_dir_;
    std::string state_path_;
    std::string cloud_config_path_;
    std::string cloud_secrets_path_;

    std::string self_node_id_;
    std::string self_url_;
    std::string cluster_token_;
    int         listen_port_ = 8080;
    int         poll_interval_ms_ = 1500;
    int         watchdog_interval_ms_ = 5000;
    int32_t     timeout_read_ = 600;
    int32_t     timeout_write_ = 600;
    bool        cloud_dry_run_ = false;
    bool        cloud_allow_short_ttl_ = false;
    std::string featherless_api_base_;
    std::string vastai_api_base_;

    // Threading
    std::atomic<bool>       running_{false};
    std::mutex              stop_mtx_;
    std::condition_variable stop_cv_;
    std::thread             poll_thread_;
    std::thread             watchdog_thread_;

    // Mesh state (protected by mesh_mtx_)
    mutable std::mutex                                     mesh_mtx_;
    std::map<std::string, cluster_peer_info>               peers_; // node_id -> info
    std::unordered_map<std::string, cluster_context_location> contexts_; // context_id -> loc
    std::unordered_set<std::string>                           migrating_contexts_; // in-flight P2P migrations
    std::deque<cluster_routing_record>                     routing_history_;
    uint64_t                                               routing_seq_ = 0;
    static constexpr size_t                                MAX_ROUTING_HISTORY = 200;

    // Cloud Burst state (protected by cloud_mtx_)
    mutable std::mutex                                     cloud_mtx_;
    cluster_cloud_config                                   cloud_cfg_;
    std::string                                            featherless_key_stored_;
    std::string                                            vastai_key_stored_;
    std::map<std::string, cluster_cloud_instance>          cloud_instances_;
    uint64_t                                               cloud_seq_ = 0;

    // Helpers - persistence & secrets
    void load_state_from_disk();
    void save_state_to_disk_locked() const;
    void load_cloud_config_from_disk();
    bool save_cloud_config_to_disk_locked(std::string & err) const;
    bool save_cloud_secrets_to_disk_locked(std::string & err) const;
    void load_cloud_secrets_from_disk_locked();

    struct secret_lookup {
        bool        configured = false;
        std::string source; // "config_file" | "env" | "secret_file" | "missing"
        std::string value;
    };
    secret_lookup resolve_provider_secret_locked(const std::string & provider) const;
    static bool   is_us_region(const std::string & region);
    std::string   build_worker_bootstrap_script(const std::string & model, const std::string & instance_id) const;

    // Helpers - peer mesh polling & sync
    void poll_peer(const std::string & node_id, const std::string & url, bool is_self);
    void broadcast_sync_async();
    void apply_sync_payload(const json & payload);
    json build_sync_payload_locked() const;

    // Helpers - HTTP client to peers / cloud providers
    struct http_result {
        bool        ok = false;
        int         status = 0;
        std::string body;
        std::map<std::string, std::string> headers;
        std::string error;
    };
    http_result peer_http_get(const std::string & base_url, const std::string & path, int timeout_sec = 2) const;
    http_result peer_http_post(const std::string & base_url, const std::string & path, const std::string & body, int timeout_sec = 30) const;
    http_result peer_http_post_bytes(const std::string & base_url, const std::string & path, const std::string & body, const std::string & content_type, int timeout_sec = 60) const;
    static http_result peer_http_post_with_token(const std::string & base_url, const std::string & path, const std::string & body, const std::string & token, int timeout_sec = 30);

    // Helpers - P2P L4 context bundle migration
    std::string pick_migration_target_locked(const std::string & exclude_node_id, const std::string & model) const;
    bool        migrate_context_p2p(
        const std::string & context_id,
        const std::string & src_node_id,
        const std::string & dst_node_id,
        const std::string & model,
        std::string &       err);

    // Helpers - routing, auto-load, proxying
    bool        can_node_load_safely_locked(const cluster_peer_info & peer, const std::string & model, uint64_t model_size_bytes, std::string & reject_reason) const;
    double      score_node_for_autoload_locked(const cluster_peer_info & peer, const std::string & request_kind, const std::string & model, uint64_t model_size_bytes) const;
    bool        trigger_peer_model_load(const std::string & node_id, const std::string & url, const std::string & request_kind, const std::string & model, std::string & err);
    void        record_routing_decision(cluster_routing_record rec);
    void        record_context_location(const std::string & context_id, const std::string & node_id, const std::string & model);
    void        erase_context_location(const std::string & context_id);
    static std::string extract_context_id(const server_http_req & req, const json & body);
    static uint64_t    estimate_model_size_bytes(const cluster_peer_info & peer, const std::string & model);
    static std::string classify_request_kind(const std::string & path);

    server_http_res_ptr proxy_routed_request(
        const std::string & method,
        const server_http_req & req,
        const std::string & downstream_path,
        const std::string & request_kind);

    // Helpers - cloud launch/destroy (take unique_lock so blocking provider HTTP calls run unlocked)
    bool launch_cloud_instance_locked(
        std::unique_lock<std::mutex> & lk,
        const std::string & provider,
        const std::string & model,
        const std::string & region,
        const std::string & gpu,
        double              hourly_usd_hint,
        cluster_cloud_instance & out,
        int & http_status,
        std::string & err);
    bool destroy_cloud_instance_locked(
        std::unique_lock<std::mutex> & lk,
        const std::string & id,
        const std::string & reason,
        std::string & err);
    double current_cloud_burn_locked() const;
    int    active_cloud_count_locked() const;

    // Route handlers
    server_http_res_ptr handle_get_status(const server_http_req & req);
    server_http_res_ptr handle_get_models(const server_http_req & req);
    server_http_res_ptr handle_get_routing_history(const server_http_req & req);
    server_http_res_ptr handle_get_contexts_index(const server_http_req & req);
    server_http_res_ptr handle_local_get_context_bundle(const server_http_req & req);
    server_http_res_ptr handle_local_post_context_import(const server_http_req & req);
    server_http_res_ptr handle_cluster_post_contexts_compose(const server_http_req & req);
    server_http_res_ptr handle_cluster_get_context_bundle(const server_http_req & req);
    server_http_res_ptr handle_cluster_post_context_import(const server_http_req & req);
    server_http_res_ptr handle_post_node_state(const server_http_req & req);
    server_http_res_ptr handle_post_node_register(const server_http_req & req);
    server_http_res_ptr handle_post_node_leave(const server_http_req & req);
    server_http_res_ptr handle_post_sync(const server_http_req & req);
    server_http_res_ptr handle_post_model_load(const server_http_req & req);
    server_http_res_ptr handle_post_model_unload(const server_http_req & req);
    server_http_res_ptr handle_post_model_pin(const server_http_req & req);
    server_http_res_ptr handle_post_model_move(const server_http_req & req);
    server_http_res_ptr handle_get_cloud_config(const server_http_req & req);
    server_http_res_ptr handle_put_cloud_config(const server_http_req & req);
    server_http_res_ptr handle_get_cloud_instances(const server_http_req & req);
    server_http_res_ptr handle_post_cloud_launch(const server_http_req & req);
    server_http_res_ptr handle_post_cloud_destroy(const server_http_req & req);
    server_http_res_ptr handle_post_cloud_destroy_all(const server_http_req & req);

    // JSON serializers
    json peer_to_json_locked(const cluster_peer_info & p) const;
    json cloud_config_to_json_locked() const;
    json cloud_instance_to_json_locked(const cluster_cloud_instance & inst, int64_t now_ms) const;
};
