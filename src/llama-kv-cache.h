#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-kv-cells.h"
#include "llama-memory.h"

#include <unordered_map>
#include <vector>

struct llama_duo_attn_state;

struct llama_cparams;
struct llama_hparams;
struct llama_model;
struct llama_context;

//
// llama_kv_cache
//

class llama_kv_cache : public llama_memory_i {
public:
    struct stream_copy_info {
        bool empty() const {
            assert(ssrc.size() == sdst.size());
            return ssrc.empty();
        }

        std::vector<uint32_t> ssrc;
        std::vector<uint32_t> sdst;
    };

    // for each ubatch, create a slot_info that contains information about where the ubatch should be inserted in the
    //   KV cells. for example, cell indices for each token, such that: token[i] -> goes to cells[idxs[i]]
    struct slot_info {
        // data for ggml_set_rows
        using idx_vec_t = std::vector<uint32_t>;

        // number of streams: ns = s1 - s0 + 1
        uint32_t s0;
        uint32_t s1;

        std::vector<llama_seq_id> strm; // [ns]
        std::vector<idx_vec_t>    idxs; // [ns]

        uint32_t head() const {
            GGML_ASSERT(idxs.size() == 1);
            GGML_ASSERT(!idxs[0].empty());

            return idxs[0][0];
        }

        void resize(size_t n) {
            strm.resize(n);
            idxs.resize(n);
        }

        size_t size() const {
            GGML_ASSERT(idxs.size() == strm.size());
            GGML_ASSERT(!idxs.empty());

            return idxs[0].size();
        }

        size_t n_stream() const {
            return strm.size();
        }

        bool empty() const {
            return idxs.empty();
        }

        void clear() {
            idxs.clear();
        }

        // check if indices are contiguous starting from head()
        bool is_contiguous() const {
            if (idxs.empty() || idxs[0].empty()) {
                return true;
            }
            if (idxs.size() > 1) {
                return false;
            }
            const uint32_t h = idxs[0][0];
            for (size_t i = 0; i < idxs[0].size(); ++i) {
                if (idxs[0][i] != h + i) {
                    return false;
                }
            }
            return true;
        }
    };

    using slot_info_vec_t = std::vector<slot_info>;

    // TODO: refactor the memory instances to not depend on `llama_model`
    //       instead pass all necessary info (e.g. hparams, dev layers, arch, etc.) directly
    //       likely through `struct llama_memory_params`
    llama_kv_cache(
            const llama_model & model,
                         bool   no_alloc,
          const llama_hparams & hparams,
                    ggml_type   type_k,
                    ggml_type   type_v,
                         bool   v_trans,
                         bool   offload,
                         bool   unified,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_swa,
               llama_swa_type   swa_type,
               llama_memory_t   mem_other,
        const layer_filter_cb & filter,
        const  layer_reuse_cb & reuse,
        const  layer_share_cb & share,
        // a model can hold more than one cache, so the tensor names have to stay unique
                 const char *   name_tag = "",
        // lightning indexer keys are rotated with the indexer RoPE parameters
                       bool   is_indexer = false,
        const llama_kv_compress_params * kv_compress = nullptr);

    ~llama_kv_cache();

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
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    void set_spec_tree(const int32_t * parents, int32_t n_nodes) override;
    bool commit_spec_tree(llama_seq_id seq_id, const int32_t * path_nodes, int32_t n_path, llama_pos pos_start) override;
    const int32_t * get_spec_tree_parents() const { return spec_tree_parents.empty() ? nullptr : spec_tree_parents.data(); }
    int32_t         get_spec_tree_n()       const { return (int32_t) spec_tree_parents.size(); }

    //
    // llama_kv_cache specific API
    //

    uint32_t get_size()     const;
    uint32_t get_n_seq_max() const;
    uint32_t get_n_stream() const;

    // glm-dsa: the DSA layers read cell i as position i, so the cache must hold exactly positions 0..n-1 of seq_id in cells 0..n-1
    // and no other sequence's cells (one live sequence at a time). decode() checks this before every batch.
    bool is_dense_prefix(llama_seq_id seq_id, llama_pos n) const;

    // raw per-layer cache tensors [n_embd_k_gqa(il) | n_embd_v_gqa(il), kv_size, n_stream]; nullptr if the layer has no cache (TEST HOOK)
    ggml_tensor * get_layer_k(int32_t il) const;
    ggml_tensor * get_layer_v(int32_t il) const;

    bool get_has_shift() const;

    // When training reuses the same gb_opt graph across multiple ubatches that
    // share this KV cache, get_n_kv()'s natural growth from ubatch to ubatch
    // would mismatch the cached graph's K view + KQ mask shapes (frozen at
    // ubatch 0).  Pin n_kv to the full cache size so the cached graph covers
    // every ubatch in the period; empty cells get -inf in set_input_kq_mask
    // so attention math stays correct.
    void set_pin_n_kv(bool pin) const { n_kv_pinned_to_full = pin; }

    ggml_type type_k() const;
    ggml_type type_v() const;

    std::vector<uint32_t> get_layer_ids() const;
    ggml_tensor * get_k_storage(int32_t il) const;

    const llama_kv_cells & get_cells(llama_seq_id seq_id) const;

    // The stream holding seq_id's cells.
    uint32_t get_stream(llama_seq_id seq_id) const;

    // state_read, plus the cells the restored tokens were placed in
    void state_read_sinfo(
            llama_io_read_i & io,
               llama_seq_id   seq_id,
      llama_state_seq_flags   flags,
            slot_info_vec_t * sinfos_out,
      const slot_info_vec_t * sinfos_in);

    // undo a state_read() of seq_id (-1 for the whole cache) that another memory module failed to complete
    void state_clear(llama_seq_id seq_id);
    //
    // graph_build API
    //

    uint32_t get_n_kv(const slot_info & sinfo) const;

    // attention over the cells of each sequence of the ubatch instead of the whole cache (see ggml_flash_attn_ext_rows)
    // the ubatch splits into n_slices groups of tokens with one sequence each
    // if it cannot (f.ex. interleaved or coupled sequences), it is a single slice over the cells of all its sequences
    // TODO: allow slices with coupled sequences
    static uint32_t get_n_kv_slices(const llama_ubatch & ubatch);

    // padded length of the longest cell list of the slices; 0 if kv_rows are not used (multiple streams)
    uint32_t get_n_kv_rows(const llama_ubatch & ubatch) const;

    // get views of the current state of the cache
    //
    // `src_override`, when non-null, is used as the tensor the view is taken of,
    // instead of the raw cache tensor. It must alias the same buffer (in practice
    // it is the result of cpy_k / cpy_v for this layer, which ggml_set_rows
    // returns as the written-into destination), so every ne/nb/offset below stays
    // valid. Training passes it so that the attention read DEPENDS on the cache
    // write in the graph; otherwise the two are disconnected nodes and the
    // backward pass cannot reach the K/V projections at all. See
    // llama_cparams::kv_grad_passthrough.
    ggml_tensor * get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo,
                        ggml_tensor * src_override = nullptr) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo,
                        ggml_tensor * src_override = nullptr) const;
    // returns nullptr if the layer has no sketch cache
    ggml_tensor * get_sk(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;

    ggml_tensor * get_k_scale(int32_t il) const;
    ggml_tensor * get_v_scale(int32_t il) const;

    // store k_cur and v_cur in the cache based on the provided head location
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const;
    // store sk_cur (the sketched projection of k_cur) into the sk cache slot.
    // Returns nullptr if this layer has no sketch cache.
    ggml_tensor * cpy_sk(ggml_context * ctx, ggml_tensor * sk_cur, ggml_tensor * idxs, int32_t il, const slot_info & sinfo) const;

    // exposes the per-layer sketch dimension; 0 if not allocated.
    int get_d_sketch(int32_t il) const;

    //
    // preparation API
    //

    // find places for the provided ubatches in the cache, returns the slot infos
    // return empty vector on failure
    slot_info_vec_t prepare(const std::vector<llama_ubatch> & ubatches);

    bool update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info);

    // find a slot of kv cells that can hold the ubatch
    // if cont == true, then the slot must be continuous
    // return empty slot_info on failure
    slot_info find_slot(const llama_ubatch & ubatch, bool cont) const;

    // emplace the ubatch context into slot: [sinfo.idxs[0...ubatch.n_tokens - 1]]
    void apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch);

    //
    // input API
    //

    // `idx_i32` builds the index tensor as I32 instead of I64. Training needs
    // this: ggml's SET_ROWS backward reaches its indices via
    // ggml_cast(I64 -> I32), and the dup kernel has no I64 source case, so that
    // path aborts. set_rows accepts I32 natively on CPU and CUDA/HIP, so
    // emitting I32 up front skips the cast entirely. Inference keeps I64.
    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch,
                                     bool idx_i32 = false) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch,
                                     bool idx_i32 = false) const;

    std::vector<ggml_tensor *> get_k_rot() const;
    std::vector<ggml_tensor *> get_v_rot() const;
    std::vector<ggml_tensor *> get_v_rot_inv() const;
    bool is_rot_hadamard() const { return !oscar_rot_loaded; }

    // FP16 exact sink + recent token bypass
    bool     has_kv_exact() const { return kv_exact_cap > 0; }
    uint32_t get_kv_exact_cap() const { return kv_exact_cap; }
    ggml_tensor * get_k_exact(ggml_context * ctx, int32_t il, const slot_info & sinfo) const;
    ggml_tensor * get_v_exact(ggml_context * ctx, int32_t il, const slot_info & sinfo) const;
    ggml_tensor * cpy_k_exact(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * exact_idxs, int32_t il, const slot_info & sinfo) const;
    ggml_tensor * cpy_v_exact(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * exact_idxs, int32_t il, const slot_info & sinfo) const;
    ggml_tensor * build_input_exact_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_exact_map(ggml_context * ctx, uint32_t n_kv, const llama_ubatch & ubatch, bool unified) const;
    void set_input_exact_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;
    void set_input_exact_map(ggml_tensor * dst, uint32_t n_kv, const slot_info & sinfo) const;

    // DuoAttention per-head streaming masks
    bool has_duo_attn() const { return duo_state != nullptr; }
    // 0 = all retrieval, 1 = all streaming, 2 = mixed
    int  get_duo_layer_mode(int32_t il) const;
    ggml_tensor * get_duo_head_sel(int32_t il) const;
    void set_input_duo_stream_mask(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const;

    // 2KB Token cross-layer shared INT4 cache
    bool has_2kb() const { return codes_2kb != nullptr; }
    int32_t get_2kb_d_lat() const { return kv_2kb_d_lat; }
    int32_t get_2kb_slice_blocks() const { return kv_2kb_slice_blocks; }
    int32_t get_2kb_last_layer() const { return kv_2kb_last_layer; }
    int32_t get_2kb_sector_off(int32_t il) const;
    ggml_tensor * get_2kb_w_enc_k(int32_t il) const;
    ggml_tensor * get_2kb_w_enc_v(int32_t il) const;
    ggml_tensor * get_2kb_w_dec_k(int32_t il) const;
    ggml_tensor * get_2kb_w_dec_v(int32_t il) const;
    ggml_tensor * get_2kb_codes(ggml_context * ctx, uint32_t n_kv, const slot_info & sinfo) const;
    ggml_tensor * cpy_2kb_codes(ggml_context * ctx, ggml_tensor * z_lat, ggml_tensor * k_idxs, const slot_info & sinfo) const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;

    void set_input_k_shift(ggml_tensor * dst) const;

    void set_input_attn_mask (const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    // qwen4exp (models/qwen4exp.cpp)
    ggml_tensor * get_k_cols(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo, int64_t col0, int64_t ncols) const;
    void set_input_q4x_qsa(int32_t * blk_cells, int32_t * cell_blk, float * blk_valid, int32_t * tail, int32_t * blk_pos,
                           const llama_ubatch * ubatch, uint32_t n_kv, uint32_t n_stream, uint32_t ratio, uint32_t n_blocks) const;
    void get_q4x_prev_tokens(const llama_ubatch * ubatch, int32_t n_prev, std::vector<int32_t> & out) const;

    // inkling2_loop: relative position indices [n_kv, n_tps, 1, n_stream] I32 and valid mask F32 for hidden-conditioned rel pos bias
    void set_input_inkling_rel(ggml_tensor * rel_idx, ggml_tensor * rel_valid, const llama_ubatch * ubatch, uint32_t rel_extent) const;

    void set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
            const llama_ubatch * ubatch, const slot_info & sinfo, uint32_t kpool, uint32_t n_kv) const;
    void set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const;

    // true if llama_kv_cell_ext holds information that has to survive a state save/restore
    bool has_cell_ext() const;

    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

    // collect cell indices in [0, n_kv) for seq_id with position in [p0, p1)
    void get_cells_in_pos_range(llama_seq_id seq_id, llama_pos p0, llama_pos p1, uint32_t n_kv, std::vector<uint32_t> & res) const;
private:
    const llama_model & model;
    const llama_hparams & hparams;

    struct kv_layer {
        // layer index in the model
        // note: can be different from the layer index in the KV cache
        uint32_t il;

        ggml_tensor * k;
        ggml_tensor * v;

        ggml_tensor * k_scale;
        ggml_tensor * v_scale;

        // Sketch K-projection cache: stores `sketch_wk^T @ K` for the layer
        ggml_tensor * sk = nullptr;
        int           d_sketch = 0;

        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;
        std::vector<ggml_tensor *> sk_stream;

        ggml_tensor * k_rot     = nullptr;
        ggml_tensor * v_rot     = nullptr;
        ggml_tensor * v_rot_inv = nullptr;

        // FP16 exact sink + recent bypass storage: [n_embd_k/v_gqa, kv_exact_cap + 1, n_stream]
        ggml_tensor * k_exact = nullptr;
        ggml_tensor * v_exact = nullptr;

        // DuoAttention per-layer head selector: I32 [n_head_q] (0 = retrieval, 1 = streaming)
        int           duo_mode     = 0;
        ggml_tensor * duo_head_sel = nullptr;

        // 2KB Token per-layer encoder / direct code-space decoder weights
        int32_t       kv2kb_sector_off = 0;
        ggml_tensor * kv2kb_w_enc_k    = nullptr;
        ggml_tensor * kv2kb_w_enc_v    = nullptr;
        ggml_tensor * kv2kb_w_dec_k    = nullptr;
        ggml_tensor * kv2kb_w_dec_v    = nullptr;
    };

    bool v_trans = true;  // the value tensor is transposed

    const uint32_t n_seq_max = 1;
    const uint32_t n_stream  = 1;

    // SWA
    const uint32_t n_swa = 0;

    const bool is_indexer = false;

    // env: LLAMA_ATTN_ROT_DISABLE
    uint32_t n_rot_k = 0;
    uint32_t n_rot_v = 0;

    // if all layers participating in the cache have constant head size, the value is stored here
    // otherwise the value is -1
    int32_t n_embd_head_k_all = 0;
    int32_t n_embd_head_v_all = 0;

    // pre-computed hadamard martrices
    std::unordered_map<int64_t, std::vector<float>> attn_rot_hadamard;

    // keep constants separate from mutable KV buffers
    llama_memory_bufs attn_rot_bufs;

    bool oscar_rot_loaded = false;

    // FP16 exact sink + recent bypass state
    uint32_t kv_exact_sink   = 0;
    uint32_t kv_exact_recent = 0;
    uint32_t kv_exact_cap    = 0;
    std::vector<std::vector<int32_t>> exact_slot_cell;  // [n_stream][kv_exact_cap] -> cell id or -1
    std::vector<uint32_t>             exact_ring_head;  // [n_stream]
    std::vector<int64_t>              last_exact_slots; // [ubatch.n_tokens] global exact row idx

    // DuoAttention state
    llama_duo_attn_state * duo_state = nullptr;
    int32_t duo_sink   = 4;
    int32_t duo_window = 128;
    llama_memory_bufs duo_bufs;

    // 2KB Token cross-layer shared INT4 cache
    ggml_tensor * codes_2kb = nullptr; // I8 [(d_lat/32)*18, kv_size, n_stream]
    int32_t kv_2kb_d_lat        = 0;
    int32_t kv_2kb_slice_blocks = 0;
    int32_t kv_2kb_last_layer   = -1;
    llama_memory_bufs kv_2kb_bufs;

    void init_rotation(const char * name_tag);
    void init_oscar_rotations(const std::string & path, const char * name_tag);
    void init_duo_attn(const std::string & path, int32_t sink, int32_t window, const char * name_tag);
    void init_2kb_adapter(const std::string & path, const char * name_tag);
    void invalidate_exact_for_empty_cells(uint32_t s);

    // env: LLAMA_KV_CACHE_DEBUG
    int debug = 0;

    // see set_pin_n_kv() — flips on for the duration of training opt_epoch_iter
    // so the cached graph's KV shapes cover the worst-case extent of the period.
    mutable bool n_kv_pinned_to_full = false;

    // this is the SWA type of the cache - not to be confused with the model SWA type
    const llama_swa_type swa_type = LLAMA_SWA_TYPE_NONE;

    // ggml contexts for the KV cache along with the allocated backend buffers:
    llama_memory_bufs ctxs_bufs;

    // the current index from where we start searching for a free slot in the ring buffer of KV cells (see find_slot())
    // note: this is not part of the KV state and it's only used to speed-up the find_slot() method
    std::vector<uint32_t> v_heads;

    // TODO: temporary until we refactor to be able to share the same cells between 2 kv caches [TAG_KV_CACHE_SHARE_CELLS]
    llama_kv_cache * other;

    std::shared_ptr<llama_kv_cells_vec> v_cells_impl;

    llama_kv_cells_vec & v_cells;

    // maps from a sequence id to a stream id
    std::vector<uint32_t> seq_to_stream;

    // pending stream copies that will be applied during the next update
    stream_copy_info sc_info;

    // single-sequence speculative tree verification state
    std::vector<int32_t>  spec_tree_parents;
    std::vector<uint32_t> spec_tree_cells;
    llama_seq_id          spec_tree_seq_id = -1;
    uint32_t              spec_tree_strm   = 0;

    std::vector<kv_layer> layers;

    // model layer id -> KV cache layer id
    std::unordered_map<int32_t, int32_t> map_layer_ids;

    size_t total_size() const;

    size_t size_k_bytes() const;
    size_t size_v_bytes() const;

    ggml_tensor * build_rope_shift(
            const llama_cparams & cparams,
                   ggml_context * ctx,
                    ggml_tensor * k,
                    ggml_tensor * shift,
                    ggml_tensor * rot,
                       uint32_t   il) const;

    ggml_cgraph * build_graph_shift(
               llm_graph_result * res,
                  llama_context * lctx) const;

    struct cell_ranges_t {
        uint32_t strm;

        std::vector<std::pair<uint32_t, uint32_t>> data; // ranges, from inclusive, to exclusive
    };

    void state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id = -1) const;
    void state_write_data(llama_io_write_i & io, const cell_ranges_t & cr) const;

    // sinfo_in, when set, replaces the find_slot call: the cells are given by the caller
    bool state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count,       slot_info & sinfo, llama_seq_id dest_seq_id = -1, const slot_info * sinfo_in = nullptr);
    bool state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo);

    void state_clear(llama_seq_id seq_id, uint32_t strm, const slot_info & sinfo);
};

class llama_kv_cache_context : public llama_memory_context_i {
public:
    // some shorthands
    using slot_info_vec_t  = llama_kv_cache::slot_info_vec_t;
    using stream_copy_info = llama_kv_cache::stream_copy_info;

    // used for errors
    llama_kv_cache_context(llama_memory_status status);

    // used to create a full-cache context
    llama_kv_cache_context(
            llama_kv_cache * kv);

    // used to create an update context
    llama_kv_cache_context(
            llama_kv_cache * kv,
            llama_context * lctx,
            bool do_shift,
            stream_copy_info sc_info);

    // used to create a batch processing context from a batch
    llama_kv_cache_context(
            llama_kv_cache * kv,
            slot_info_vec_t sinfos,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_kv_cache_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_kv_cache_context specific API
    //

    uint32_t get_n_kv() const;
    uint32_t get_n_kv_rows() const;

    ggml_type type_k() const;
    ggml_type type_v() const;

    // get views of the current state of the cache
    // `src_override`: see llama_kv_cache::get_k (training gradient path)
    ggml_tensor * get_k(ggml_context * ctx, int32_t il, ggml_tensor * src_override = nullptr) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il, ggml_tensor * src_override = nullptr) const;
    // returns nullptr when the layer has no sketch cache
    ggml_tensor * get_sk(ggml_context * ctx, int32_t il) const;
    int           get_d_sketch(int32_t il) const;

    ggml_tensor * get_k_scale(int32_t il) const;
    ggml_tensor * get_v_scale(int32_t il) const;

    // store k_cur and v_cur in the cache based on the provided head location
    // note: the heads in k_cur and v_cur should be laid out contiguously in memory
    //   - k_cur  [n_embd_head_k, n_head_k, n_tokens]
    //   - k_idxs [n_tokens]
    //   - v_cur  [n_embd_head_v, n_head_v, n_tokens]
    //   - v_idxs [n_tokens] or [n_tokens*n_embd_v_gqa] depending if V cache is transposed
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const;
    // sk_cur shape: [d_sketch, n_tokens, n_head_kv] (sketch_wk^T @ k_cur).
    // returns nullptr when the layer has no sketch cache.
    ggml_tensor * cpy_sk(ggml_context * ctx, ggml_tensor * sk_cur, ggml_tensor * idxs, int32_t il) const;

    // create destination indices for each head of the current batch for where it would be written in the KV cache
    // the indices address the global KV cache (not per stream) - this is not relevant for the user of this API, but
    //   helps understand the implementation logic of cpy_k and cpy_v
    // `idx_i32` builds the index tensor as I32 instead of I64. Training needs
    // this: ggml's SET_ROWS backward reaches its indices via
    // ggml_cast(I64 -> I32), and the dup kernel has no I64 source case, so that
    // path aborts. set_rows accepts I32 natively on CPU and CUDA/HIP, so
    // emitting I32 up front skips the cast entirely. Inference keeps I64.
    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch,
                                     bool idx_i32 = false) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch,
                                     bool idx_i32 = false) const;

    std::vector<ggml_tensor *> get_k_rot() const;
    std::vector<ggml_tensor *> get_v_rot() const;
    std::vector<ggml_tensor *> get_v_rot_inv() const;
    bool is_rot_hadamard() const;

    bool     has_kv_exact() const;
    uint32_t get_kv_exact_cap() const;
    ggml_tensor * get_k_exact(ggml_context * ctx, int32_t il) const;
    ggml_tensor * get_v_exact(ggml_context * ctx, int32_t il) const;
    ggml_tensor * cpy_k_exact(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * exact_idxs, int32_t il) const;
    ggml_tensor * cpy_v_exact(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * exact_idxs, int32_t il) const;
    ggml_tensor * build_input_exact_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_exact_map(ggml_context * ctx, const llama_ubatch & ubatch, bool unified) const;
    void set_input_exact_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_exact_map(ggml_tensor * dst) const;

    bool has_duo_attn() const;
    int  get_duo_layer_mode(int32_t il) const;
    ggml_tensor * get_duo_head_sel(int32_t il) const;
    void set_input_duo_stream_mask(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const;

    bool has_2kb() const;
    int32_t get_2kb_d_lat() const;
    int32_t get_2kb_slice_blocks() const;
    int32_t get_2kb_last_layer() const;
    int32_t get_2kb_sector_off(int32_t il) const;
    ggml_tensor * get_2kb_w_enc_k(int32_t il) const;
    ggml_tensor * get_2kb_w_enc_v(int32_t il) const;
    ggml_tensor * get_2kb_w_dec_k(int32_t il) const;
    ggml_tensor * get_2kb_w_dec_v(int32_t il) const;
    ggml_tensor * get_2kb_codes(ggml_context * ctx) const;
    ggml_tensor * cpy_2kb_codes(ggml_context * ctx, ggml_tensor * z_lat, ggml_tensor * k_idxs) const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    void set_input_k_shift   (ggml_tensor * dst) const;
    void set_input_attn_mask (const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
            const llama_ubatch * ubatch, uint32_t kpool) const;
    void set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const;

    // see llama_kv_cache::get_prev_tokens()
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

    // qwen4exp, see llama_kv_cache
    ggml_tensor * get_k_cols(ggml_context * ctx, int32_t il, int64_t col0, int64_t ncols) const;
    void set_input_q4x_qsa(int32_t * blk_cells, int32_t * cell_blk, float * blk_valid, int32_t * tail, int32_t * blk_pos,
                           const llama_ubatch * ubatch, uint32_t n_stream, uint32_t ratio, uint32_t n_blocks) const;
    void get_q4x_prev_tokens(const llama_ubatch * ubatch, int32_t n_prev, std::vector<int32_t> & out) const;
    void set_input_inkling_rel(ggml_tensor * rel_idx, ggml_tensor * rel_valid, const llama_ubatch * ubatch, uint32_t rel_extent) const;

    const int32_t * get_spec_tree_parents() const;
    int32_t         get_spec_tree_n()       const;

private:
    llama_memory_status status;

    llama_kv_cache * kv;
    llama_context * lctx;

    //
    // update context
    //

    bool do_shift = false;

    stream_copy_info sc_info;

    //
    // batch processing context
    //

    // the index of the cur ubatch to process
    size_t i_cur = 0;

    slot_info_vec_t sinfos;

    std::vector<llama_ubatch> ubatches;

    //
    // data needed for building the compute graph for the current ubatch:
    //

    // a heuristic, to avoid attending the full cache if it is not yet utilized
    // as the cache gets filled, the benefit from this heuristic disappears
    int32_t n_kv;

    // see llama_kv_cache::get_n_kv_rows
    uint32_t n_kv_rows = 0;
};
