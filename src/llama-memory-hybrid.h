#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-kv-cache.h"
#include "llama-memory.h"
#include "llama-memory-recurrent.h"
#include "llama-statequant.h"

#include <functional>
#include <memory>
#include <vector>

//
// llama_memory_hybrid
//

// utilizes instances of llama_memory_recurrent and llama_kv_cache to
//   support models where each layer may be either attention-based or recurrent

class llama_memory_hybrid : public llama_memory_i {
public:
    llama_memory_hybrid(
        const llama_model & model,
                     bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn = nullptr,
    const layer_filter_cb & filter_recr = nullptr,
                            /* speculative rollback rows of the recurrent state (see llama_memory_recurrent::get_n_spec) */
                 uint32_t   n_spec      = 0,
    const llama_kv_compress_params * kv_compress = nullptr);

    ~llama_memory_hybrid() = default;

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    bool get_can_shift() const override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    // The recurrent part holds the state after the LAST token only, so the one prefix that can be copied exactly is the whole sequence:
    // p == the number of positions of src (which starts at 0), dst empty. Anything else is refused and nothing changes. Under tensor
    // parallelism it runs as MEM_SEQ_CP_PREFIX (every rank copies its own KV / recurrent shard locally): the server's n_cmpl > 1 copy.
    bool seq_cp_prefix(llama_seq_id src, llama_seq_id dst, llama_pos p) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0)       override;

    bool supports_checkpoint_rollback() const override { return true; }
    bool supports_multi_slot_spec()     const override { return mem_recr && mem_recr->supports_multi_slot_spec(); }

    void    set_spec_tree(const int32_t * parents, int32_t n_nodes) override;
    bool    commit_spec_tree(llama_seq_id seq_id, const int32_t * path_nodes, int32_t n_path, llama_pos pos_start) override;

    //
    // llama_memory_hybrid specific API
    //

    llama_kv_cache * get_mem_attn() const;
    llama_memory_recurrent * get_mem_recr() const;

    // speculative decoding: checkpoint/restore for rollback
    struct state_checkpoint {
        llama_memory_recurrent::state_checkpoint recr_cp;
    };

    state_checkpoint checkpoint_seq(llama_seq_id seq_id) const;
    void restore_seq(const state_checkpoint & cp);

    // rollback KV cache layers only (recurrent state handled via checkpoint/restore)
    virtual bool seq_rm_attn_only(llama_seq_id seq_id, llama_pos p0, llama_pos p1);

    // StateQuant transparent recurrent-state compression & telemetry
    struct statequant_telemetry {
        llama_statequant_mode mode                     = LLAMA_STATEQUANT_OFF;
        uint64_t              states_compressed        = 0;
        uint64_t              states_decompressed      = 0;
        uint64_t              raw_bytes_total          = 0;
        uint64_t              compressed_bytes_total   = 0;
        uint64_t              bytes_saved_total        = 0;
        uint32_t              last_total_heads         = 0;
        uint32_t              last_promoted_fp16_heads = 0;
        double                last_compression_ratio   = 1.0;
    };

    void                            set_statequant_config(const llama_statequant_config & cfg);
    const llama_statequant_config & get_statequant_config() const { return sq_cfg; }
    statequant_telemetry            get_statequant_telemetry() const { return sq_telemetry; }

    // Reusable stream wrappers for StateQuant recurrent state capture / restore
    static bool statequant_wrap_recr_write(
            const llama_hparams &                           hparams,
            const llama_statequant_config &                 cfg,
            llama_io_write_i &                              dst_io,
            const std::function<void(llama_io_write_i &)> & write_fn,
            statequant_telemetry *                          telemetry_opt = nullptr);

    static bool statequant_wrap_recr_read(
            llama_io_read_i &                              src_io,
            const std::function<void(llama_io_read_i &)> & read_fn,
            statequant_telemetry *                         telemetry_opt = nullptr);

protected:
    void state_write_recr(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const;
    void state_read_recr (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

private:
    const llama_hparams & hparams;

    const std::unique_ptr<llama_kv_cache> mem_attn;
    const std::unique_ptr<llama_memory_recurrent> mem_recr;

    llama_statequant_config sq_cfg;
    mutable statequant_telemetry sq_telemetry;
};

class llama_memory_hybrid_context : public llama_memory_context_i {
public:
    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    // init failure
    explicit llama_memory_hybrid_context(llama_memory_status status);

    // init full
    explicit llama_memory_hybrid_context(llama_memory_hybrid * mem);

    // init update
    explicit llama_memory_hybrid_context(
        llama_memory_hybrid * mem,
              llama_context * lctx,
                       bool   optimize);

    // init success
    llama_memory_hybrid_context(
              llama_memory_hybrid * mem,
                  slot_info_vec_t   sinfos_attn,
        std::vector<llama_ubatch>   ubatches);

    ~llama_memory_hybrid_context() = default;

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_memory_hybrid_context
    //

    const llama_kv_cache_context * get_attn() const;
    const llama_memory_recurrent_context * get_recr() const;

private:
    // the index of the next ubatch to process
    size_t i_next = 0;

    std::vector<llama_ubatch> ubatches;

    const llama_memory_context_ptr ctx_attn;
    const llama_memory_context_ptr ctx_recr;

    const llama_memory_status status;
};
