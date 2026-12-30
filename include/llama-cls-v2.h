#pragma once

#include "llama-cacheblend.h"
#include "llama-hkv-l4.h"
#include "llama-kvzip.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

//
// Llama CLS-v2 (adapted from hybrid-cls-v2 for Qwen4-35B-A3B):
//   1. AmbientNoiseCompactor: strips repeated build/log/progress noise while preserving code/anchors
//   2. DeltaNet 64-token static-prefix priming for recurrent state alignment across turns & diffs
//   3. Adaptive QSAIndexer top-k widening ladder (64 -> 128 -> 256 -> 512 pools)
//   4. 3-layer-ahead Lookahead Prefetcher (~21 MiB FP16 sidecar + async background L4 prefetch)
//   5. Context Manager for /v1/contexts/{prefill_files,update_diff} with immutable child segments
//      and -inf pool tombstoning (0% ghosting)
//

//
// 1. Adaptive QSAIndexer top-k widening (64 -> 128 -> 256 -> 512 pools)
//
uint32_t llama_adaptive_qsa_top_k_pools(
        uint32_t base_top_k_pools,
        uint32_t active_pools,
        uint32_t min_pools = 64,
        uint32_t max_pools = 512);

//
// 2. AmbientNoiseCompactor
//
struct llama_noise_compact_result {
    std::string compacted;
    size_t      lines_in          = 0;
    size_t      lines_out         = 0;
    size_t      lines_dropped     = 0;
    size_t      bytes_in          = 0;
    size_t      bytes_out         = 0;
    double      compression_ratio = 1.0;
};

llama_noise_compact_result llama_ambient_noise_compact(
        const std::string & input,
        size_t              max_repeat_lines = 2);

//
// 3. Transparent 64-token DeltaNet static-prefix priming
//
std::string llama_deltanet_static_prefix_64();
std::string llama_deltanet_apply_static_prefix(const std::string & prompt);

//
// 4. 3-Layer-Ahead Lookahead Prefetcher (~21 MiB FP16 sidecar)
//
// Binary sidecar format ("SLKP" v1):
//   Header: magic[4]="SLKP", version(u32=1), n_layers(u32), d_in(u32), rank(u32), d_q(u32), lead_layers(u32=3)
//   Per layer entry: src_layer(u32), dst_layer(u32), W1_f16[d_in * rank], W2_f16[rank * d_q]
//
struct llama_lookahead_layer_proj {
    uint32_t           src_layer = 0;
    uint32_t           dst_layer = 0;
    uint32_t           d_in      = 0;
    uint32_t           rank      = 0;
    uint32_t           d_q       = 0;
    std::vector<float> w1; // [rank, d_in] unpacked to F32 for fast GEMV
    std::vector<float> w2; // [d_q, rank]
};

struct llama_lookahead_stats {
    bool     loaded              = false;
    uint32_t n_layers            = 0;
    uint32_t lead_layers         = 3;
    uint64_t predictions         = 0;
    uint64_t prefetches_enqueued = 0;
    uint64_t pages_prefetched    = 0;
};

class llama_lookahead_prefetcher {
public:
    llama_lookahead_prefetcher();
    ~llama_lookahead_prefetcher();

    llama_lookahead_prefetcher(const llama_lookahead_prefetcher &) = delete;
    llama_lookahead_prefetcher & operator=(const llama_lookahead_prefetcher &) = delete;

    // Load FP16 sidecar exported by scripts/train_lookahead_prefetcher.py
    bool load_sidecar(const std::string & path, std::string & err);

    // Save FP16 sidecar (used by tests & C++ tools)
    static bool save_sidecar(
            const std::string &                                  path,
            const std::vector<llama_lookahead_layer_proj> & layers,
            uint32_t                                             lead_layers,
            std::string &                                        err);

    // Synchronous query prediction h_l -> q_hat_{l+lead}
    bool predict_query(uint32_t src_layer, const float * hidden_f32, uint32_t d_in,
                       uint32_t & out_dst_layer, std::vector<float> & out_q_hat);

    // Predict layer (l + lead)'s query from h_l, score DC-Box Super-Boxes in `store`,
    // and enqueue async coalesced L4 prefetch so NVMe/USB4 reads overlap GPU compute!
    bool predict_and_prefetch_async(
            llama_hkv_l4_store * store,
            uint64_t                  segment_id,
            uint32_t                  src_layer,
            const float *             hidden_f32,
            uint32_t                  d_in,
            uint32_t                  top_k_pools);

    void flush();
    llama_lookahead_stats get_stats() const;
    struct layer_spec {
        uint32_t src_layer = 0;
        uint32_t dst_layer = 0;
        uint32_t d_in      = 0;
        uint32_t d_q       = 0;
    };
    std::vector<layer_spec> get_layer_specs() const;

private:
    struct prefetch_job {
        llama_hkv_l4_store *                store = nullptr;
        std::vector<llama_hkv_l4_page_key>  keys;
    };

    mutable std::mutex mtx_;
    std::unordered_map<uint32_t, llama_lookahead_layer_proj> projs_;
    uint32_t lead_layers_ = 3;
    bool     loaded_      = false;

    std::atomic<uint64_t> predictions_{0};
    std::atomic<uint64_t> prefetches_enqueued_{0};
    std::atomic<uint64_t> pages_prefetched_{0};

    std::mutex              q_mtx_;
    std::condition_variable q_cv_;
    std::condition_variable done_cv_;
    std::deque<prefetch_job> jobs_;
    bool                    stop_    = false;
    bool                    busy_    = false;
    std::thread             worker_;

    void worker_loop();
};

//
// 5. Context Manager for /v1/contexts/{prefill_files,update_diff}
//
struct llama_cls_file_input {
    std::string path;
    std::string content;
};

struct llama_cls_file_span {
    std::string          path;
    std::string          content_hash;
    uint32_t             pool_start   = 0;
    uint32_t             pool_count   = 0;
    uint32_t             token_est    = 0;
    uint32_t             token_start  = 0;
    uint32_t             token_count  = 0;
    bool                 tombstoned   = false;
    std::vector<int32_t> tokens; // exact kpool-aligned tokens when GPU-prefilled
};

struct llama_cls_compose_telemetry {
    uint32_t chunks_stitched              = 0;
    uint32_t recompute_tokens             = 0;
    float    recompute_ratio              = 0.0f;
    uint32_t actual_recomputed_tokens     = 0;
    float    actual_recompute_ratio       = 0.0f;
    uint32_t deltanet_prefix_reuse_tokens = 0;
    uint32_t deltanet_tail_tokens         = 0;
    uint32_t deltanet_only_refresh_tokens = 0;
    uint32_t primer_tokens_stripped       = 0;
    bool     deltanet_chunkwise_refresh   = false;
    uint32_t epic_sinks_suppressed        = 0;
    double   estimated_ttft_speedup       = 1.0;
};

struct llama_cls_context_info {
    std::string                          context_id;
    std::string                          parent_context_id;
    uint64_t                             segment_id         = 0;
    uint64_t                             parent_segment_id  = 0;
    uint32_t                             total_pools        = 0;
    uint32_t                             live_pools         = 0;
    uint32_t                             tombstoned_pools   = 0;
    uint32_t                             total_tokens_est   = 0;
    uint32_t                             total_tokens       = 0;
    uint32_t                             kpool_size         = 64;
    bool                                 native_kpool       = false;
    bool                                 prefilled_on_gpu   = false;
    bool                                 gpu_materialized   = false;
    uint32_t                             materialized_tokens = 0;
    bool                                 compacted_noise    = false;
    bool                                 deltanet_primed    = true;
    size_t                               active_vram_bytes  = 0;
    size_t                               hot_state_bytes    = 0;
    double                               gpu_prefill_ms     = 0.0;
    std::string                          mode               = "metadata_only";
    std::vector<llama_cls_file_span> files;
    std::vector<uint32_t>                tombstone_list;

    // Hybrid-CLS-v3: KVzip query-agnostic compression telemetry
    bool                                 kvzip_applied      = false;
    uint32_t                             kvzip_kept_pools   = 0;
    uint32_t                             kvzip_pruned_pools = 0;
    float                                kvzip_ratio        = 1.0f;
    float                                kvzip_recon_cosine = 1.0f;

    // Hybrid-CLS-v3: CacheBlend + EPIC LegoLink composition telemetry
    bool                                 is_composed        = false;
    llama_cls_compose_telemetry     compose_telemetry;
};

class llama_cls_context_manager {
public:
    explicit llama_cls_context_manager(const llama_hkv_l4_config & store_cfg);

    // Process-wide singleton backed by fast-cache/hkv-l4 when available
    static llama_cls_context_manager & global(const std::string & default_l4_dir = "");

    bool prefill_files(
            const std::vector<llama_cls_file_input> & files,
            bool                                           compact_noise,
            bool                                           prime_deltanet,
            llama_cls_context_info &                  out_info,
            std::string &                                  err);

    // Creates an immutable child context/segment:
    //  - tombstones old pools of changed & deleted files (-inf mask => 0% ghosting)
    //  - appends new pools only for changed/added files (O(delta) instead of O(repo))
    //  - preserves parent context 100% immutable
    bool update_diff(
            const std::string &                            parent_context_id,
            const std::vector<llama_cls_file_input> & updated_files,
            const std::vector<std::string> &               deleted_paths,
            bool                                           compact_noise,
            llama_cls_context_info &                  out_info,
            std::string &                                  err);

    // Register a real GPU-prefilled context with exact kpool-aligned tokens and persisted hot_state.bin.
    bool register_gpu_context(
            const std::vector<llama_cls_file_span> & spans,
            const std::vector<int32_t> &                  all_tokens,
            const std::vector<uint8_t> &                  gpu_state_bytes,
            uint32_t                                      kpool_size,
            bool                                          native_kpool,
            bool                                          compact_noise,
            bool                                          prime_deltanet,
            double                                        gpu_prefill_ms,
            llama_cls_context_info &                 out_info,
            std::string &                                 err);

    // Register an immutable GPU-prefilled child context after update_diff (native QSA tombstone or universal fallback).
    bool register_gpu_diff(
            const std::string &                           parent_context_id,
            const std::vector<llama_cls_file_span> & child_spans,
            const std::vector<uint32_t> &                 tombstones,
            const std::vector<int32_t> &                  child_tokens,
            const std::vector<uint8_t> &                  gpu_state_bytes,
            uint32_t                                      kpool_size,
            bool                                          native_kpool,
            bool                                          compact_noise,
            double                                        gpu_diff_ms,
            llama_cls_context_info &                 out_info,
            std::string &                                 err);

    // Hybrid-CLS-v3: CacheBlend + EPIC LegoLink position-independent multi-file composition.
    // Produces a new immutable composed context with RoPE deltas, EPIC boundary sink suppression,
    // selective recomputation plan, and optional Hybrid DeltaNet O(N) tail refresh plan.
    bool compose_contexts(
            const std::vector<std::string> & file_context_ids,
            float                            blend_ratio,
            bool                             is_hybrid_deltanet,
            llama_cls_context_info &    out_info,
            std::string &                    err);

    // Register a real GPU-composed context created by server-context.cpp after selective/DeltaNet decode.
    bool register_gpu_composed_context(
            const std::vector<llama_cls_file_span> & spans,
            const std::vector<int32_t> &                  all_tokens,
            const std::vector<uint8_t> &                  gpu_state_bytes,
            uint32_t                                      kpool_size,
            bool                                          native_kpool,
            double                                        gpu_compose_ms,
            const llama_cls_compose_telemetry &      compose_telemetry,
            llama_cls_context_info &                 out_info,
            std::string &                                 err);

    // Synchronized hook allowing llama-server's loaded GPU context to service /v1/contexts/compose.
    using gpu_compose_handler_t = std::function<bool(
            const std::vector<std::string> & file_context_ids,
            float                            blend_ratio,
            bool                             is_hybrid_deltanet,
            llama_cls_context_info &    out_info,
            std::string &                    err)>;
    void set_gpu_compose_handler(gpu_compose_handler_t handler);
    bool compose_contexts_auto(
            const std::vector<std::string> & file_context_ids,
            float                            blend_ratio,
            bool                             is_hybrid_deltanet,
            llama_cls_context_info &    out_info,
            std::string &                    err);

    // Hybrid-CLS-v3: KVzip auto-pruning configuration (defaults from env LLAMA_KVZIP_*)
    void                    set_kvzip_config(const llama_kvzip_config & cfg);
    llama_kvzip_config kvzip_config() const;

    // Hybrid-CLS-v3: CRC32-checked binary context bundle export/import for P2P migration
    // (default cap 1024 MiB = 1 GiB, configurable via LLAMA_MAX_BUNDLE_MB in [1, 4096]).
    static constexpr size_t kMaxContextBundleBytes = 1024ULL << 20;
    static size_t max_bundle_bytes();
    bool export_context_bundle(
            const std::string &    context_id,
            std::vector<uint8_t> & out_bundle,
            std::string &          err) const;
    bool import_context_bundle(
            const uint8_t *               data,
            size_t                        nbytes,
            const std::string &           override_context_id,
            llama_cls_context_info & out_info,
            std::string &                 err);

    bool get_context(const std::string & context_id, llama_cls_context_info & out_info) const;
    bool get_context_tokens(const std::string & context_id, std::vector<int32_t> & out_tokens) const;
    bool is_hot_state_materialized(const std::string & context_id, uint32_t * out_materialized_tokens = nullptr) const;
    bool cache_materialized_hot_state(
            const std::string &          context_id,
            const std::vector<uint8_t> & gpu_state_bytes,
            uint32_t                     materialized_tokens,
            uint32_t                     decoded_suffix_tokens,
            double                       materialize_ms,
            std::string &                err);
    bool load_gpu_hot_state(uint64_t segment_id, llama_hkv_l4_hot_state & out_state, std::string & err) const;
    bool evict_vram(const std::string & context_id, std::string & err);
    void mark_vram_resident(const std::string & context_id, size_t vram_bytes);
    std::vector<std::string> list_context_ids() const;

    // 3-layer-ahead SLKP lookahead prefetcher integration
    bool load_lookahead_sidecar(const std::string & path, std::string & err);
    void trigger_lookahead_prefetch(uint64_t segment_id, uint32_t top_k_pools = 64);
    void flush_lookahead();
    llama_lookahead_stats lookahead_stats() const;

    llama_hkv_l4_stats store_stats() const;
    llama_hkv_l4_store * store() { return store_.get(); }

private:
    struct ctx_record {
        llama_cls_context_info          info;
        uint32_t                             next_pool = 0;
        std::vector<int32_t>                 tokens; // exact full prompt token prefix matching GPU state
        std::vector<std::vector<float>>      pool_signatures; // per-pool key signatures for KVzip & CacheBlend
    };

    mutable std::mutex mtx_;
    std::unique_ptr<llama_hkv_l4_store> store_;
    llama_lookahead_prefetcher          lookahead_;
    llama_kvzip_config                  kvzip_cfg_;
    gpu_compose_handler_t                    gpu_compose_handler_;
    uint64_t next_ctx_num_ = 1;
    std::unordered_map<std::string, ctx_record> contexts_;

    void apply_kvzip_locked(ctx_record & rec);

    void ingest_file_into_store_locked(
            uint64_t                  segment_id,
            const std::string &       path,
            const std::string &       content,
            uint32_t &                next_pool,
            llama_cls_file_span & out_span,
            std::vector<std::vector<float>> * out_sigs = nullptr);
};
