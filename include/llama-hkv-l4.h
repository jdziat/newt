#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "llama-statequant.h"

static constexpr uint32_t LLAMA_HOT_STATE_MAGIC_HKL4_V1 = 0x344C4B48u; // "HKL4" legacy v1
static constexpr uint32_t LLAMA_HOT_STATE_MAGIC_SLHS    = 0x53484C53u; // "SLHS" v1/v2
static constexpr uint32_t LLAMA_HOT_STATE_VERSION_V1    = 1u;
static constexpr uint32_t LLAMA_HOT_STATE_VERSION_V2    = 2u;

//
// Llama HKV-L4: Constant-VRAM Tiered KV Store for Hybrid QSA + DeltaNet Models (Qwen4-35B-A3B)
//
// Tier hierarchy:
//   - L2 (Active GPU VRAM, < 256 MiB flat cap):
//       DeltaNet SSM state (~61.88 MiB) + sink anchors + rolling tail + fetched top-k QSA pools
//       + Level-2 DC-Box Super-Boxes (min/max bounding boxes over 16 consecutive QSA pools)
//   - L3 (Host RAM / zero-copy GTT LRU cache):
//       Hot/warm QSA KV pages evicted from L2, O(1) LRU promotion/demotion
//   - L4 (O_DIRECT 4 KiB-aligned, 256 KiB extent-coalesced NVMe / external USB4 fast-cache):
//       Cold QSA KV pages + single-read `hot_state.bin` snapshots (0 B idle repo VRAM)
//
// Supports Q8_0 (exact-parity default, KL < 0.03) and opt-in OSCAR2 / TQ2_QJL / TQ3_QJL (3-4x capacity/IO).
//

enum llama_hkv_page_dtype : uint32_t {
    LLAMA_HKV_DTYPE_Q8_0    = 0, // default exact-parity Q8_0 page codec
    LLAMA_HKV_DTYPE_F16     = 1, // uncompressed FP16 passthrough
    LLAMA_HKV_DTYPE_OSCAR2  = 2, // opt-in OSCAR2 2-bit compressed KV
    LLAMA_HKV_DTYPE_TQ2_QJL = 3, // opt-in TurboQuant 2-bit + QJL
    LLAMA_HKV_DTYPE_TQ3_QJL = 4, // opt-in TurboQuant 3-bit + QJL
};

struct llama_hkv_l4_config {
    std::string               l4_dir;                                    // backing dir (e.g. fast-cache/hkv-l4)
    size_t                    l2_vram_budget_bytes = 256ULL << 20;       // < 256 MiB flat active VRAM budget
    size_t                    l3_host_budget_bytes = 2ULL << 30;         // 2 GiB host/GTT LRU tier
    uint32_t                  pool_size_tokens     = 64;                 // Qwen4 QSA kpool = 64 tokens/pool
    uint32_t                  super_box_fanout     = 16;                 // 16 pools = 1,024 tokens per DC-Box
    uint32_t                  coalesce_extent_bytes = 256U << 10;        // 256 KiB O_DIRECT extent coalescing
    uint32_t                  page_align_bytes     = 4096;               // 4 KiB O_DIRECT alignment
    bool                       prefer_o_direct             = true;               // probe and use O_DIRECT when supported
    bool                       prefer_io_uring             = true;               // probe and use direct-syscall Linux io_uring batch I/O
    llama_hkv_page_dtype  page_dtype                  = LLAMA_HKV_DTYPE_Q8_0;
    llama_statequant_mode statequant_mode             = LLAMA_STATEQUANT_OFF;
    bool                       auto_decompress_ssm_on_load = false;
};

struct llama_hkv_l4_page_key {
    uint64_t segment_id = 0;
    uint32_t layer_idx  = 0;
    uint32_t pool_idx   = 0;

    bool operator==(const llama_hkv_l4_page_key & o) const noexcept {
        return segment_id == o.segment_id && layer_idx == o.layer_idx && pool_idx == o.pool_idx;
    }
};

struct llama_hkv_l4_page_key_hash {
    size_t operator()(const llama_hkv_l4_page_key & k) const noexcept {
        uint64_t h = k.segment_id * 0x9e3779b97f4a7c15ULL;
        h ^= (static_cast<uint64_t>(k.layer_idx) << 32) | static_cast<uint64_t>(k.pool_idx);
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 27;
        return static_cast<size_t>(h);
    }
};

// Level-2 DC-Box Super-Box: exact axis-aligned bounding box [k_min, k_max] over
// `pool_count` (default 16) consecutive QSA pooled keys of dimension `dim`.
// Guarantees: for any query q and any pool p in [pool_start, pool_start + pool_count),
//   dot(q, k_p) <= sum_d max(q[d] * k_min[d], q[d] * k_max[d])
// giving 100% mathematically sound top-k pruning with zero false negatives.
struct llama_hkv_l4_dc_box {
    uint64_t           segment_id = 0;
    uint32_t           layer_idx  = 0;
    uint32_t           box_idx    = 0;
    uint32_t           pool_start = 0;
    uint32_t           pool_count = 0;
    uint32_t           dim        = 0;
    std::vector<float> k_min;
    std::vector<float> k_max;

    // Exact interval upper bound on max_{p in box} dot(q, k_p).
    float upper_bound_score(const float * q) const noexcept;
};

struct llama_hkv_l4_hot_state {
    uint64_t                              segment_id        = 0;
    uint64_t                              parent_segment_id = 0;
    uint32_t                              n_tokens          = 0;
    uint32_t                              n_pools           = 0;
    llama_hkv_page_dtype             page_dtype        = LLAMA_HKV_DTYPE_Q8_0;
    uint32_t                              format_version    = LLAMA_HOT_STATE_VERSION_V2;
    llama_statequant_mode            statequant_mode   = LLAMA_STATEQUANT_OFF;
    uint32_t                              ssm_heads         = 0;
    uint32_t                              ssm_k_dim         = 0;
    uint32_t                              ssm_v_dim         = 0;
    uint64_t                              ssm_raw_bytes     = 0;
    uint32_t                              payload_crc32     = 0;
    std::vector<uint8_t>                  deltanet_ssm;     // raw FP32 or SLSQ StateQuant compressed DeltaNet SSM state
    std::vector<uint8_t>                  anchor_kv;        // sink anchor pools
    std::vector<uint8_t>                  tail_kv;          // rolling tail pools
    std::vector<llama_hkv_l4_dc_box> super_boxes;      // Level-2 DC-Box index
    std::vector<uint32_t>                 tombstoned_pools; // dead pools masked to -inf (0% ghosting)
};

struct llama_hkv_l4_stats {
    bool     l4_online               = false;
    bool     o_direct_active         = false;
    bool     io_uring_active         = false;
    size_t   l2_active_vram_bytes    = 0;
    size_t   l2_budget_bytes         = 0;
    size_t   l3_resident_bytes       = 0;
    size_t   l3_budget_bytes         = 0;
    size_t   l4_disk_bytes           = 0;
    size_t   l2_page_count           = 0;
    size_t   l3_page_count           = 0;
    size_t   l4_page_count           = 0;
    size_t   dc_box_count            = 0;
    size_t   tombstone_count         = 0;
    uint64_t l2_hits                 = 0;
    uint64_t l3_hits                 = 0;
    uint64_t l4_hits                 = 0;
    uint64_t l4_pread_calls          = 0;
    uint64_t l4_pages_coalesced      = 0;
    uint64_t io_uring_batches        = 0;
    uint64_t io_uring_ops            = 0;
    uint64_t l2_evictions            = 0;
    uint64_t l3_evictions            = 0;
    uint64_t dc_boxes_pruned         = 0;
    uint64_t dc_boxes_evaluated      = 0;
    uint64_t hot_state_ssm_raw_bytes  = 0;
    uint64_t hot_state_ssm_disk_bytes = 0;
};

struct llama_hkv_l4_exported_page {
    uint32_t             layer_idx = 0;
    uint32_t             pool_idx  = 0;
    std::vector<uint8_t> bytes;
};

class llama_hkv_l4_store {
public:
    explicit llama_hkv_l4_store(const llama_hkv_l4_config & cfg);
    ~llama_hkv_l4_store();

    llama_hkv_l4_store(const llama_hkv_l4_store &) = delete;
    llama_hkv_l4_store & operator=(const llama_hkv_l4_store &) = delete;

    // Q8_0 page codec helpers (exact-parity default for float KV blocks)
    static void encode_q8_0(const float * src, size_t n_floats, std::vector<uint8_t> & out);
    static void decode_q8_0(const uint8_t * src, size_t src_bytes, float * dst, size_t n_floats);

    // Segment lifecycle (immutable parent/child segments for update_diff())
    uint64_t create_segment(uint64_t parent_segment_id = 0);
    uint64_t parent_segment(uint64_t segment_id) const;
    // Release an unreferenced segment and its L2/L3/L4/DC-Box/tombstone state.
    // Returns false without mutating state if segment_id is 0 or still has live child segments.
    bool     release_segment(uint64_t segment_id);

    // Pool tombstoning (-inf mask in QSA attention, 0% ghosting on file edits)
    void tombstone_pool(uint64_t segment_id, uint32_t pool_idx);
    void tombstone_pools(uint64_t segment_id, const std::vector<uint32_t> & pools);
    bool is_tombstoned(uint64_t segment_id, uint32_t pool_idx) const;
    std::vector<uint32_t> list_tombstones(uint64_t segment_id) const;

    // Level-2 DC-Box Super-Box indexing & mathematically sound top-k candidate pruning
    void update_dc_box(uint64_t segment_id, uint32_t layer_idx, uint32_t pool_idx, const float * pooled_key, uint32_t dim);

    // Returns candidate pool indices (excluding tombstoned pools) for query `q` of dimension `dim`
    // using DC-Box upper-bound pruning over `dc_boxes_`: skips every super-box whose
    // upper_bound_score(q) < min_threshold, and returns all non-tombstoned pools in surviving boxes.
    std::vector<uint32_t> select_candidate_pools(
            uint64_t      segment_id,
            uint32_t      layer_idx,
            const float * q,
            uint32_t      dim,
            uint32_t      top_k_pools,
            float         min_threshold = -1e30f);

    // Put a KV page (already encoded in cfg.page_dtype) into L2 (evicting LRU L2 -> L3 -> L4
    // so L2 strictly stays under l2_vram_budget_bytes!).
    bool put_page(const llama_hkv_l4_page_key & key, const uint8_t * data, size_t nbytes, bool pin_l2 = false);

    // Batched KV page write: when `spill_directly_to_l4` is true (or pages spill past L2/L3),
    // submits aligned writes in a single Linux io_uring batch (with automatic pwrite fallback).
    // Returns the number of pages successfully persisted; callers must verify `ret == pages.size()`
    // before discarding source buffers.
    size_t put_pages_batch(
            const std::vector<llama_hkv_l4_page_key> & keys,
            const std::vector<std::vector<uint8_t>> &       pages,
            bool                                            spill_directly_to_l4 = false);

    // Export all live pages belonging to `segment_id` (including inherited non-tombstoned ancestor pages)
    // across L2, L3, and L4 for P2P context migration bundles.
    bool export_segment_pages(
            uint64_t                                       segment_id,
            std::vector<llama_hkv_l4_exported_page> & out_pages);

    // Fetch a single page (checks L2 -> L3 -> L4, promotes to L2 respecting budget).
    bool fetch_page(const llama_hkv_l4_page_key & key, std::vector<uint8_t> & out_data);

    // Coalesced batch fetch: resolves hits from L2/L3, then sorts remaining L4 misses by
    // disk offset and merges adjacent pages within `coalesce_extent_bytes` (256 KiB) into
    // single aligned O_DIRECT pread() calls!
    size_t fetch_pages_coalesced(
            const std::vector<llama_hkv_l4_page_key> & keys,
            std::vector<std::vector<uint8_t>> &             out_pages);

    // Account for pinned DeltaNet SSM / anchor / tail VRAM against the <256 MiB flat L2 budget.
    void set_pinned_vram_bytes(size_t bytes);

    // Evict ALL L2 VRAM pages to L3/L4 and reset pinned VRAM to 0 B (0 B idle repo VRAM!).
    void release_idle_vram();

    // Single-read contiguous 4 KiB-aligned `hot_state.bin` snapshot persistence (SLHS v2 + CRC32, backward-compat with SLHS/HKL4 v1).
    bool save_hot_state(const llama_hkv_l4_hot_state & state, std::string & err);
    bool save_hot_state_v1_compat(const llama_hkv_l4_hot_state & state, bool use_slhs_magic, std::string & err);
    bool load_hot_state(uint64_t segment_id, llama_hkv_l4_hot_state & out_state, std::string & err);

    // Decode DeltaNet SSM payload from either raw FP32 (v1/uncompressed) or StateQuant SLSQ (v2).
    static bool decode_hot_state_ssm(const llama_hkv_l4_hot_state & state, std::vector<float> & out_f32);

    llama_hkv_l4_stats   get_stats() const;
    llama_hkv_l4_config  get_config() const;

private:
    struct page_entry {
        llama_hkv_l4_page_key key;
        std::vector<uint8_t>       bytes;
        bool                       pinned_l2 = false;
    };

    struct l4_disk_loc {
        uint64_t file_offset   = 0; // 4 KiB aligned
        uint32_t payload_bytes = 0; // exact unpadded payload size
        uint32_t aligned_bytes = 0; // padded to multiple of page_align_bytes
    };

    struct io_uring_ctx;

    mutable std::mutex mtx_;
    llama_hkv_l4_config cfg_;

    int      l4_fd_           = -1;
    bool     l4_online_       = false;
    bool     o_direct_active_ = false;
    bool     io_uring_active_ = false;
    std::unique_ptr<io_uring_ctx> io_uring_;
    uint64_t l4_write_cursor_ = 0;
    uint64_t next_segment_id_ = 1;

    size_t pinned_vram_bytes_ = 0;
    size_t l2_pages_bytes_    = 0;
    size_t l3_pages_bytes_    = 0;

    // O(1) LRU lists (front = MRU, back = LRU)
    std::list<page_entry> l2_lru_;
    std::unordered_map<llama_hkv_l4_page_key, std::list<page_entry>::iterator, llama_hkv_l4_page_key_hash> l2_map_;

    std::list<page_entry> l3_lru_;
    std::unordered_map<llama_hkv_l4_page_key, std::list<page_entry>::iterator, llama_hkv_l4_page_key_hash> l3_map_;

    // L4 disk directory
    std::unordered_map<llama_hkv_l4_page_key, l4_disk_loc, llama_hkv_l4_page_key_hash> l4_dir_map_;

    // Segment hierarchy & tombstones
    std::unordered_map<uint64_t, uint64_t>                      seg_parents_;
    std::unordered_map<uint64_t, std::unordered_set<uint32_t>>  seg_tombstones_;

    // Level-2 DC-Box Super-Boxes keyed by (segment_id, layer_idx, box_idx)
    struct box_key {
        uint64_t segment_id = 0;
        uint32_t layer_idx  = 0;
        uint32_t box_idx    = 0;
        bool operator==(const box_key & o) const noexcept {
            return segment_id == o.segment_id && layer_idx == o.layer_idx && box_idx == o.box_idx;
        }
    };
    struct box_key_hash {
        size_t operator()(const box_key & k) const noexcept {
            uint64_t h = k.segment_id * 0x9e3779b97f4a7c15ULL;
            h ^= (static_cast<uint64_t>(k.layer_idx) << 32) | static_cast<uint64_t>(k.box_idx);
            return static_cast<size_t>(h ^ (h >> 33));
        }
    };
    std::unordered_map<box_key, llama_hkv_l4_dc_box, box_key_hash> dc_boxes_;

    // Telemetry counters
    uint64_t l2_hits_            = 0;
    uint64_t l3_hits_            = 0;
    uint64_t l4_hits_            = 0;
    uint64_t l4_pread_calls_     = 0;
    uint64_t l4_pages_coalesced_ = 0;
    uint64_t io_uring_batches_   = 0;
    uint64_t io_uring_ops_       = 0;
    uint64_t l2_evictions_       = 0;
    uint64_t l3_evictions_       = 0;
    uint64_t dc_boxes_pruned_    = 0;
    uint64_t dc_boxes_evaluated_ = 0;
    uint64_t hot_state_ssm_raw_bytes_  = 0;
    uint64_t hot_state_ssm_disk_bytes_ = 0;

    struct l4_io_op {
        uint8_t * buf    = nullptr;
        size_t    len    = 0;
        uint64_t  offset = 0;
    };

    void init_l4_backing_locked();
    bool spill_to_l4_locked(const llama_hkv_l4_page_key & key, const std::vector<uint8_t> & data);
    bool read_extent_from_l4_locked(uint64_t offset, size_t aligned_len, uint8_t * aligned_dst);
    bool read_extents_batch_from_l4_locked(const std::vector<l4_io_op> & ops);
    bool write_extents_batch_to_l4_locked(const std::vector<l4_io_op> & ops);
    void insert_l3_locked(page_entry && entry);
    void insert_l2_locked(page_entry && entry);
    void enforce_l2_budget_locked();
    void enforce_l3_budget_locked();
    bool is_tombstoned_locked(uint64_t segment_id, uint32_t pool_idx) const;
    bool find_page_with_ancestors_locked(const llama_hkv_l4_page_key & key, llama_hkv_l4_page_key & resolved_key) const;
};
