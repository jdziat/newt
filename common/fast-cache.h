#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

struct llama_fast_cache_config {
    bool        enabled          = false;
    std::string dir;                      // explicit mount or directory; empty => auto-detect when auto_detect=true
    int64_t     max_bytes        = 0;     // 0 => auto (80% of target filesystem up to 256 GiB)
    bool        auto_detect      = false; // scan /proc/mounts + /sys/block for external USB4/NVMe drives
    bool        stage_nas_models = true;  // stage GGUFs located on network/FUSE filesystems locally
    bool        prefer_o_direct  = true;  // probe O_DIRECT 4 KiB-aligned I/O for HKV-L4 / large reads
};

struct llama_fast_cache_mount {
    std::string device;
    std::string mount_point;
    std::string fs_type;
    std::string transport;      // usb4, thunderbolt, usb, nvme, sata, scsi, local, network
    std::string model;          // hardware model string from /sys/block/<dev>/device/model
    bool        removable       = false;
    bool        external        = false;
    bool        writable        = false;
    bool        o_direct_ok     = false;
    uint64_t    total_bytes     = 0;
    uint64_t    free_bytes      = 0;
};

struct llama_fast_cache_entry {
    std::string key;
    std::string source_path;
    std::string local_path;
    int64_t     size_bytes      = 0;
    int64_t     source_mtime    = 0;
    int64_t     last_access_ts  = 0;
    std::string kind;           // "model", "mmproj", "draft", "s3", "kv"
};

struct llama_fast_cache_status {
    bool        configured        = false;
    bool        online            = false;
    bool        degraded_fallback = false;
    bool        auto_detected     = false;
    bool        o_direct_ok       = false;
    uint32_t    o_direct_align    = 4096;
    std::string active_dir;
    std::string config_path;
    std::string fallback_reason;
    std::string transport;
    int64_t     max_bytes         = 0;
    int64_t     used_bytes        = 0;
    uint64_t    fs_free_bytes     = 0;
    uint64_t    fs_total_bytes    = 0;
    uint64_t    hits              = 0;
    uint64_t    misses            = 0;
    uint64_t    bytes_staged      = 0;
    uint64_t    evictions         = 0;
    std::vector<llama_fast_cache_entry> entries;
};

// Per-node local fast cache backed by an external USB4/NVMe drive (or explicit local directory).
// Persists its configuration in a node-local file (~/.config/llama.cpp/fast-cache.json) so
// shared NAS router settings (.llama-router.json) are never clobbered across cluster nodes.
// Gracefully falls back to the original path if the drive is unplugged, full, or unwritable.
class llama_fast_cache {
public:
    llama_fast_cache() = default;

    // Process-wide singleton configured from node-local JSON + env + CLI args.
    static llama_fast_cache & global();

    // Clamp GiB to [0, INT64_MAX] bytes safely without signed overflow.
    static int64_t gb_to_bytes(double gb);

    // Node-local config path:
    //   $LLAMA_FAST_CACHE_CONFIG, else $XDG_CONFIG_HOME/llama.cpp/fast-cache.json,
    //   else $HOME/.config/llama.cpp/fast-cache.json
    static std::string default_node_config_path();

    // Load/save node-local fast-cache config JSON.
    static bool load_node_config(llama_fast_cache_config & out, std::string * out_path = nullptr);
    static bool save_node_config(const llama_fast_cache_config & cfg, std::string & err, std::string * out_path = nullptr);

    // Build effective initial config by layering:
    //   defaults < node-local JSON < env vars < explicit CLI overrides.
    static llama_fast_cache_config resolve_initial_config(
            const std::string & cli_dir,
            int64_t             cli_max_bytes,
            bool                cli_auto_detect,
            bool                cli_dir_set,
            bool                cli_max_set,
            bool                cli_auto_set);

    // Enumerate mounted block filesystems and classify external USB4/Thunderbolt/USB/NVMe drives.
    static std::vector<llama_fast_cache_mount> discover_mounts(bool include_all_local = false);

    // True when `path` resides on a network/FUSE/remote filesystem (NFS, CIFS/SMB, 9p, Ceph, FUSE).
    static bool is_remote_or_slow_path(const std::string & path);

    // Probe real O_DIRECT support (4 KiB aligned write+read+unlink) inside `dir`.
    static bool probe_o_direct(const std::string & dir, uint32_t * out_align = nullptr);

    // Reconfigure the cache (re-runs auto-detection, directory setup, O_DIRECT probe, manifest load).
    void configure(const llama_fast_cache_config & cfg);

    llama_fast_cache_config get_config() const;
    llama_fast_cache_status get_status() const;

    // Stage `source_path` into the local fast cache if enabled, online, and either `force_stage`
    // is true or `source_path` sits on a remote/network filesystem (or LLAMA_FAST_CACHE_STAGE_ALL=1).
    // Automatically handles multi-part split GGUFs (*-00001-of-NNNNN.gguf).
    // Returns the cached local path on hit/success, or `source_path` on graceful fallback.
    std::string stage_file(
            const std::string & source_path,
            const std::string & kind        = "model",
            bool                force_stage = false);

    // Eviction controls for REST API / Web UI.
    bool    evict_key(const std::string & key, std::string & err);
    int64_t evict_all(std::string & err);
    int64_t evict_to_bytes(int64_t target_bytes, std::string & err);

    // Subdirectories for S3 staging and HKV-L4 constant-VRAM tiered KV cache.
    // Returns empty string when the cache is disabled or offline (unplugged).
    std::string s3_cache_dir() const;
    std::string kv_cache_dir() const;

private:
    mutable std::mutex mtx_;

    llama_fast_cache_config cfg_;
    std::string active_dir_;
    std::string config_path_;
    std::string fallback_reason_;
    std::string transport_;
    bool        online_         = false;
    bool        auto_detected_  = false;
    bool        o_direct_ok_    = false;
    uint32_t    o_direct_align_ = 4096;
    int64_t     effective_max_bytes_ = 0;

    uint64_t hits_         = 0;
    uint64_t misses_       = 0;
    uint64_t bytes_staged_ = 0;
    uint64_t evictions_    = 0;
    uint64_t config_gen_   = 0;
    int64_t  inflight_bytes_ = 0;

    std::vector<llama_fast_cache_entry> entries_;

    bool        check_dir_online_locked(const std::string & dir, std::string & reason) const;
    int64_t     used_bytes_locked() const;
    void        load_manifest_locked();
    void        save_manifest_locked() const;
    bool        evict_lru_locked(int64_t bytes_needed, const std::string & protect_prefix = "");
    std::string stage_single_locked(
            std::unique_lock<std::mutex> & lk,
            const std::string & source_path,
            const std::string & kind,
            const std::string & rel_subdir,
            const std::string & protect_prefix,
            int64_t             src_size,
            int64_t             src_mtime,
            bool                update_stats);
};
