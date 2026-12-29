#pragma once

#include "llama.h"
#include "llama-ext.h"
#include "llama-embed-train.h"
#include "llama-cparams.h"
#include "llama-graph.h"
#include "llama-adapter.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-moe-cache.h"

#include "ggml-cpp.h"
#include "ggml-opt.h"

#include <array>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

struct llama_model;
// "" when llama_opt_init can train the model / configuration, else why not (see llama-context.cpp). loras may be null (use have_lora).
std::string llama_opt_unsupported_reason(const llama_model & model, const llama_adapter_loras * loras, bool have_lora, uint32_t n_ctx_train,
                                              uint32_t n_ubatch_train, uint32_t n_batch_attn);
class llama_batch_allocr;
class llama_moe_cache;

class llama_io_read_i;
class llama_io_write_i;

// "memory" as in abstract memory for the context
struct llama_memory_i;
struct llama_memory_context_i;

// stores copy of the memory in device buffer. used for fast state save/load
struct llama_memory_buffer {
    int n_tensors = 0;
    size_t total_size = 0;

    ggml_backend_buffer_ptr buf;

    ggml_context_ptr ctx;

    std::vector<ggml_tensor *> org;
    std::vector<ggml_tensor *> cpy;
};

using llama_memory_buffers = std::map<ggml_backend_buffer_type_t, llama_memory_buffer>;

struct llama_context {
    // init scheduler and compute buffers, reserve worst-case graphs
    llama_context(
            const llama_model & model,
                  llama_context_params params);

    ~llama_context();

    // reserve a new backend scheduler (if needed)
    // for example, when:
    //   - changing loras
    //   - changing samplers
    //   - changing attention type
    //   - etc.
    void sched_reserve();
    void graph_oplist_dump(const char * path, ggml_cgraph * gf, int64_t n_tokens);   // LLAMA_GRAPH_OPLIST, diagnostic

    void synchronize();

    const llama_model   & get_model()   const;
    const llama_cparams & get_cparams() const;

    bool uses_kv_rows() const { return kv_rows_active; }

    ggml_backend_sched_t get_sched() const;

    uint32_t n_ctx()     const;
    uint32_t n_ctx_seq() const;
    uint32_t n_batch()   const;
    uint32_t n_ubatch()  const;
    uint32_t n_seq_max() const;

    uint32_t n_threads()       const;
    uint32_t n_threads_batch() const;

    llama_memory_t get_memory() const;

    // return true if the memory was updated
    bool memory_update(bool optimize);

    enum llama_pooling_type pooling_type() const;

    float * get_logits();
    float * get_logits_ith(int32_t i);

    float * get_embeddings();
    float * get_embeddings_ith(int32_t i);
    float * get_embeddings_seq(llama_seq_id seq_id);
    float * get_embeddings_span(int32_t span);

    float * get_embeddings_nextn();
    float * get_embeddings_nextn_ith(int32_t i);

    float * get_embeddings_layer_inp(uint32_t lid);
    int32_t get_embeddings_layer_inp_n_tokens(uint32_t lid) const;

    ggml_tensor * get_layer_inp_dev() const { return layer_inp_dev; }
    ggml_tensor * get_h_nextn_dev()   const { return h_nextn_dev; }

    // per-token hidden input of a draft head for the next decode (llama_set_input_hidden)
    void set_input_hidden(const float * data, int32_t n_tokens);

    // ZAYA1.5 Single-Forward: mark the first n_verify tokens as causal verify rows (0 = disabled)
    void set_zaya_single_forward(int32_t n_verify) { zaya_sf_n_verify = n_verify > 0 ? n_verify : 0; }

    // Get the pre-norm hidden state (before output_norm) for the last evaluated token.
    // Used by MTP. Returns nullptr if not available (model doesn't set t_embd_raw).
    float * get_embeddings_raw_last();

    // Per-position access to t_embd_raw. Valid indices are
    // [0, get_embeddings_raw_n_tokens()). Returns nullptr if out of range
    // or if t_embd_raw is not populated. Used by Medusa speculation to
    // pick the hidden at the last-accepted draft position.
    float *  get_embeddings_raw_ith(int32_t i);
    // deepseek4 DSpark host ring (Task 16D): the tap row of position pos, nullptr if not held
    const float * dsv4_hid_row(int64_t pos, int32_t seq = 0) const;
    int32_t  get_embeddings_raw_n_tokens() const;

    // Resolve any pending t_embd_raw row i copy (lazy-init from decode()).
    void     embd_raw_materialize(int32_t i);

    // EAGLE3: configure and retrieve intermediate layer hidden states
    int32_t set_layer_output_indices(const int32_t * layer_indices, int32_t n_layers);
    float * get_layer_output(int32_t layer_idx);
    int32_t get_layer_output_n_tokens(int32_t layer_idx) const;
    void    set_layer_output_all_tokens(bool all_tokens) { layer_output_all_tokens = all_tokens; }
    void    flush_layer_output_pending();
    void set_skip_ffn_above(int32_t layer) {
        // Just update the param — no sched_need_reserve.  The FFN-skip graph
        // is SMALLER than the full graph, so the buffer reserved for the full
        // graph at init is sufficient.  Setting sched_need_reserve caused a
        // full scheduler rebuild on every toggle (~50 ms each), killing the
        // speedup from the FFN skip itself.
        cparams.skip_ffn_above = layer;
    }

    // Shortcut head logits — only populated for the primary head.
    float * get_shortcut_logits() { return get_shortcut_logits_ith(0); }
    float * get_shortcut_logits_ith(int32_t head_idx) {
        auto it = shortcut_logits_bufs.find(head_idx);
        return (it != shortcut_logits_bufs.end() && !it->second.empty()) ? it->second.data() : nullptr;
    }

    // Shortcut head hidden states — populated for ALL heads after decode.
    float * get_shortcut_hidden_ith(int32_t head_idx) {
        auto it = shortcut_hidden_bufs.find(head_idx);
        return (it != shortcut_hidden_bufs.end() && !it->second.empty()) ? it->second.data() : nullptr;
    }

    // In-graph shortcut predictions (primary head only).
    int32_t get_shortcut_token_ith(int32_t head_idx) {
        auto it = shortcut_token_buf.find(head_idx);
        return (it != shortcut_token_buf.end()) ? it->second : -1;
    }
    float get_shortcut_confidence_ith(int32_t head_idx) {
        auto it = shortcut_conf_buf.find(head_idx);
        return (it != shortcut_conf_buf.end()) ? it->second : 0.0f;
    }

    // Force graph re-reservation on next decode (e.g. after loading shortcut weights).
    void invalidate_graph() { sched_need_reserve = true; }

    llama_token * get_sampled_tokens() const;
    llama_token   get_sampled_token_ith(int32_t idx);

    float * get_sampled_logits_ith(int32_t idx);
    size_t  get_sampled_logits_count(int32_t idx);

    float * get_sampled_probs_ith(int32_t idx);
    size_t  get_sampled_probs_count(int32_t idx);

    const llama_token * get_sampled_candidates_ith(int32_t idx);
    size_t get_sampled_candidates_count(int32_t idx);

    bool get_causal_attn() const;

    void attach_threadpool(
            ggml_threadpool_t threadpool,
            ggml_threadpool_t threadpool_batch);

    void detach_threadpool();

    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);

    void set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data);

    void set_eval_callback(ggml_backend_sched_eval_callback cb_eval, void * cb_eval_user_data);

    void set_embeddings (bool value);
    void set_embeddings_nextn(bool value, bool masked);
    void set_embeddings_layer_inp(uint32_t lid, bool enable);
    void set_embeddings_layer_inp_dev(bool value);
    bool set_embeddings_layer_inp_attn(bool value);
    bool set_embeddings_layer_inp_hc_gated(bool value);

    // whether decode accepts entries whose embd is a row of ctx_other's layer input device buffer
    bool supports_embd_row() const;

    // h_nextn device buffer, see llama_set_embeddings_nextn_dev()
    bool set_embeddings_nextn_dev(bool value);
    bool get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out);
    bool set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data);

    // state rows read from the h_nextn device buffer of ctx_src, see llama_set_ctx_state_src()
    bool set_ctx_state_src(llama_context * ctx_src);
    bool supports_state_row() const;
    void set_nextn_layer_offset(int32_t offset);
    void set_causal_attn(bool value);
    void    set_inkling_max_passes(int32_t max_passes) { cparams.inkling_max_passes = max_passes > 0 ? max_passes : 0; }
    int32_t get_inkling_max_passes() const { return cparams.inkling_max_passes; }
    void set_spec_tree(const int32_t * parents, int32_t n_nodes);
    bool commit_spec_tree(llama_seq_id seq_id, const int32_t * path_nodes, int32_t n_path, llama_pos pos_start);

    // MoE expert usage tracking
    void set_expert_tracking(bool enable);
    bool get_expert_tracking() const;

    // Get accumulated expert usage counts: layer -> vector of per-expert counts
    // Thread-safe: takes a lock to copy the data
    std::map<int, std::vector<int64_t>> get_expert_usage() const;

    // Clear accumulated expert usage counts
    void clear_expert_usage();

    void set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end);

    // process a single ubatch with a specific graph type
    // if memory_context is provided, it will be applied first to the context's memory
    // ret contains the status of the graph computation
    // returns nullptr only if ret != GGML_STATUS_SUCCESS
    llm_graph_result * process_ubatch(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret);

    int encode(const llama_batch_ext & batch_inp);
    int decode(const llama_batch_ext & batch_inp);

    // compat version
    int encode(const llama_batch & batch_inp);
    int decode(const llama_batch & batch_inp);

    //
    // state save/load
    //

    size_t state_get_size();
    size_t state_get_data(      uint8_t * dst, size_t size);
    size_t state_set_data(const uint8_t * src, size_t size);

    size_t state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags);

    size_t state_seq_get_data(llama_seq_id seq_id,       uint8_t * dst, size_t size, llama_state_seq_flags flags);
    size_t state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags);

    bool state_load_file(
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    bool state_save_file(
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    size_t state_seq_load_file(
          llama_seq_id   seq_id,
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    size_t state_seq_save_file(
          llama_seq_id   seq_id,
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    //
    // perf
    //

    llama_perf_context_data perf_get_data() const;
    void perf_reset();

    llama_memory_breakdown memory_breakdown() const;

    llama_test_moe_cache_borrow_info moe_cache_borrow_info(ggml_backend_dev_t dev) const;

    size_t moe_cache_borrow_size(ggml_backend_dev_t dev) const;

    // whether this context allows sched_shared_parent, as the parent or as the child
    bool sched_shareable() const;

    //
    // training
    //

    void opt_init(struct llama_model * model, struct llama_opt_params lopt_params);
    void opt_init_common(struct llama_model * model, struct llama_opt_params lopt_params,
                         enum ggml_opt_loss_type loss_type);
    void opt_cleanup();

    // Embedding fine-tuning (InfoNCE on packed triplet bins).
    // Same optimizer setup as opt_init but with GGML_OPT_LOSS_TYPE_SUM: the loss
    // scalar comes from the llama_embd_infonce_loss subgraph appended to the
    // model forward graph, not from logits vs labels.
    void opt_embd_init(struct llama_model * model, struct llama_opt_params lopt_params,
                       struct llama_opt_embd_params embd_params);
    bool opt_embd_step(const struct llama_opt_embd_bin * bin, bool train, float * out_loss_sum);
    bool opt_embd_encode(const struct llama_opt_embd_bin * bin, float * out);

    // Snapshot/restore trainable parameters (for LR finder probe-then-discard)
    struct llama_opt_param_snapshot * opt_snapshot_params();
    static void opt_restore_params(struct llama_opt_param_snapshot * snapshot);
    static void opt_free_snapshot(struct llama_opt_param_snapshot * snapshot);

    // checkpoint resume: the next opt_epoch starts at this window (one-shot; consumed by that epoch)
    int64_t opt_epoch_skip = 0;
    int64_t opt_epoch_end  = -1;   // >= 0: the next opt_epoch stops training at this window (one-shot); below idata_split the epoch is not over, so its held-out loop is skipped
    // every tensor flagged as a trainable parameter (model tensors and LoRA A / B), in a stable order; used by the checkpoint code
    std::vector<struct ggml_tensor *> opt_trainables();

    // TODO: more flexible combinations of logical/physical batch size and context size
    void opt_epoch(
            ggml_opt_dataset_t      dataset,
            ggml_opt_result_t       result_train,
            ggml_opt_result_t       result_eval,
            int64_t                 idata_split,
            ggml_opt_epoch_callback callback_train,
            ggml_opt_epoch_callback callback_eval);

    void opt_epoch_iter(
            ggml_opt_dataset_t               dataset,
            ggml_opt_result_t                result,
            const std::vector<llama_token> & tokens,
            const std::vector<llama_token> & labels_sparse,
            llama_batch_ext                & batch,
            ggml_opt_epoch_callback          callback,
            bool                             train,
            int64_t                          idata_in_loop,
            int64_t                          ndata_in_loop,
            int64_t                          t_loop_start,
            const std::vector<int32_t>     * packed_seq_ids   = nullptr,
            const std::vector<int32_t>     * packed_positions = nullptr);

private:
    //
    // output
    //

    // Make sure enough space is available for outputs.
    // Returns max number of outputs for which space was reserved.
    uint32_t output_reserve(int32_t n_outputs);

    void output_reorder();

    // copy t_embd_span rows to embd_span, see llama_ubatch_get_spans()
    void output_embd_spans(const llama_ubatch & ubatch, ggml_tensor * t_embd_span);

    // map the output row index `i` to batch index
    int64_t output_resolve_row(int32_t i) const;

    // async-copy enabled layer-input tensors (per cparams.output_layer_inp)
    // from backend into host-side embd_layer_inp buffers
    bool extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens);

    // (re)allocate the device buffer for cparams.embeddings_layer_inp_dev
    void layer_inp_dev_alloc();

    // (re)allocate the device buffer for cparams.embeddings_nextn_dev, false if it does not fit
    bool h_nextn_dev_alloc();

    ggml_backend_t backend_from_dev(ggml_backend_dev_t dev) const;

    //
    // graph
    //

public:
    uint32_t graph_max_nodes(uint32_t n_tokens = 0) const;

    // can reuse the llm_graph_result instance of the context (for example to update a memory module)
    llm_graph_result * get_gf_res_reserve() const;

    // returns the result of ggml_backend_sched_graph_compute_async execution
    ggml_status graph_compute(ggml_cgraph * gf, bool batched, ggml_backend_sched_t sched_override = nullptr);

    // reserve a graph with a dummy ubatch of the specified size
    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr);

    bool set_sampler(llama_seq_id seq_id, llama_sampler * sampler);

    // Get optimizer context for direct manipulation (e.g. ggml_opt_reset)
    ggml_opt_context_t get_opt_ctx() const { return opt_ctx; }
    void set_zero3(bool on) { zero3_on = on; }
    void set_zero3_base(bool on) { zero3_base_on = on; }   // stage 3 shards the trainable BASE weights (full fine-tune), see llm_graph_params::zero3_base_model
    bool zero3_base() const { return zero3_base_on; }
    bool zero3() const { return zero3_on; }
    // the context's backend that runs on `dev` (null when there is none)
    ggml_backend_t backend_of_device(ggml_backend_dev_t dev) const {
        for (const auto & b : backends) { if (ggml_backend_get_device(b.get()) == dev) { return b.get(); } }
        return nullptr;
    }
    ggml_backend_t get_backend_cpu() const { return backend_cpu; }
    const llama_adapter_loras & loras_list() const { return *loras; }

private:
    llm_graph_result * get_gf_res_prev();

    llm_graph_params graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype,
                    ggml_backend_sched_t   sched_override = nullptr) const;

    void small_batch_cache_reset(bool free_scheds = false);
    ggml_backend_sched_t get_sched_active() const {
        return sched_active ? sched_active : sched.get();
    }

    llm_graph_cb graph_get_cb(ggml_backend_sched_t target_sched = nullptr) const;

    // parameters defining the backend scheduler instance
    struct sched_params {
        size_t max_nodes  = 0;
        bool   parallel   = false;
        bool   op_offload = false;

        // a scheduler grows to fit larger graphs, max_nodes only sizes a new one
        bool can_reuse(const sched_params & other) const {
            return parallel   == other.parallel
                && op_offload == other.op_offload;
        }
    };

    // create a new backend scheduler with the given parameters, unless the current one can be reused
    void sched_new(const sched_params & params);

    // reserve a small ubatch graph on a new scheduler, returns the compute buffer size it needs on each device that can lend it to the MoE cache
    std::vector<std::pair<ggml_backend_t, size_t>> moe_cache_borrow_reserve(const llama_memory_context_i * mctx);

    // ctx_parent if the scheduler can allocate its graphs in the compute buffers of the parent, see ggml_backend_sched_new_child
    llama_context * sched_shared_parent() const;

    // wait until the parent and the other children, which share the compute buffers, are done with them
    void sched_sync_family();

    // ggml_backend_sched copy callback, copies only the experts used by MUL_MAT_ID and updates the MoE cache
    static bool sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data);

    // ggml_backend_sched realloc callback, counts and traces the graph reallocations of this context
    static void sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data);

    // disable auto fused ops (Flash Attention, Gated Delta Net) whose op lands on a device
    // that differs from the layer it belongs to (usually due to missing backend support)
    // returns true if auto flash attention was resolved to disabled
    bool resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs);

    // TODO: read/write lora adapters and cvec
    size_t state_write_data(llama_io_write_i & io);
    size_t state_read_data (llama_io_read_i  & io);

    size_t state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    //
    // members
    //

    const llama_model & model;

    llama_cparams cparams;
    bool kv_rows_active = false;

    llama_adapter_cvec_ptr  cvec;
    llama_adapter_loras_ptr loras;

    llama_cross cross; // TODO: tmp for handling cross-attention - need something better probably

    llama_memory_ptr memory;
    llama_memory_params params_mem = {}; // kept to recreate the memory if auto flash attention resolves to disabled
    llama_moe_cache_ptr moe_cache;

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    buffer_view<float> logits = {nullptr, 0};

    // Per-head shortcut logits buffers - populated after decode when model
    // has shortcut weights. Indexed by head index [0, n_shortcut_heads).
    std::map<int, std::vector<float>> shortcut_logits_bufs;

    // Per-head shortcut hidden states [n_embd per output]. All heads.
    std::map<int, std::vector<float>> shortcut_hidden_bufs;

    // In-graph shortcut predictions: argmax token + Herfindahl confidence.
    std::map<int, int32_t> shortcut_token_buf;
    std::map<int, float>   shortcut_conf_buf;

    // embeddings output (2-dimensional array: [n_outputs][n_embd])
    // populated only when pooling_type == LLAMA_POOLING_TYPE_NONE
    buffer_view<float> embd = {nullptr, 0};

    // hidden state required by the nextn layers (2-dimensional array: [n_outputs][n_embd])
    buffer_view<float> embd_nextn = {nullptr, 0};

    // host buffers for output layer input embeddings, per layer
    std::vector<buffer_view<float>> embd_layer_inp;
    std::vector<size_t>             embd_layer_inp_n_tokens;
    std::vector<int32_t> embd_batch_idxs; // extracted index -> original batch index

    // pre-norm hidden state used by MTP / Medusa
    std::vector<float> embd_raw;
    int32_t            embd_raw_n_tokens = 0;
    ggml_tensor *      embd_raw_pending_tensor = nullptr;
    int32_t            embd_raw_pending_n_tokens = 0;
    std::vector<bool>  embd_raw_row_valid;

    // EAGLE3: layer output capture
    std::vector<int32_t> layer_output_indices;
    std::map<int32_t, std::vector<float>> layer_output_bufs;
    bool layer_output_all_tokens = false;

    // deepseek4 debug dump
    dsv4_dump_state dsv4_dump;

    // deepseek4 DSpark host ring
    static constexpr int64_t DSV4_HID_SLOTS = 256;
    std::vector<std::vector<float>>   dsv4_hid_ring;
    std::vector<std::vector<int64_t>> dsv4_hid_pos;
    int64_t              dsv4_hid_width = 0;
    void                 dsv4_hid_store(const llama_ubatch & ubatch, ggml_tensor * t);
    std::map<int32_t, ggml_tensor *> layer_output_pending;
    llm_graph_result * current_graph_res = nullptr;

    struct sampling_info {
        // !samplers.empty() to check if any samplers are active
        std::map<llama_seq_id, llama_sampler *> samplers;

        buffer_view<float>       logits     = {nullptr, 0};
        buffer_view<llama_token> sampled    = {nullptr, 0};
        buffer_view<float>       probs      = {nullptr, 0};
        buffer_view<llama_token> candidates = {nullptr, 0};

        std::vector<uint32_t> logits_count;
        std::vector<uint32_t> probs_count;
        std::vector<uint32_t> candidates_count;

        // optimization
        std::vector<llama_token> token_ids_full_vocab;
    };

    sampling_info sampling;

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != LLAMA_POOLING_TYPE_NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    // span embeddings output, see llama_get_embeddings_pool_span()
    std::map<int32_t, std::vector<float>> embd_span;

    // reuse the batch_allocr to avoid unnecessary memory allocations
    std::unique_ptr<llama_batch_allocr> balloc;

    uint32_t n_input_tensors = 0; // number of tensors marked as input during the last graph reserve
    uint32_t n_outputs = 0; // number of actually-used outputs in the current ubatch or last logical batch

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers

    struct swap_info {
        uint32_t i0;
        uint32_t i1;
    };

    std::vector<swap_info> output_swaps;

    ggml_backend_sched_ptr sched;

    // the context passed as llama_context_params::ctx_other, e.g. the target of a draft context, it must outlive this context
    llama_context * ctx_parent = nullptr;

    // the scheduler is a child of the scheduler of ctx_parent and allocates its graphs in the compute buffers of the parent
    bool sched_child = false;

    // the contexts whose scheduler is a child of the scheduler of this context
    std::vector<llama_context *> ctx_children;

    sched_params sched_params_cur;

    bool sched_need_reserve = true;

    // whether the reserve graph has a logits tensor, set in sched_reserve()
    // true until then, because the first output_reserve() runs before any graph is reserved
    bool graph_has_logits = true;

    // state of sched_copy_experts, reset before each graph compute
    struct copy_experts_info {
        const ggml_tensor *  ids = nullptr;
        std::vector<int32_t> ids_data;
        std::vector<bool>    used;

        void reset() {
            ids = nullptr;
            ids_data.clear();
            used.clear();
        }
    };

    copy_experts_info copy_experts;

    // graph reallocations during inference where the backend assignments did not change, split by whether the
    // graph size is the same as the previously scheduled one (unexpected) or different
    int32_t n_reallocs_same = 0;
    int32_t n_reallocs_diff = 0;

    ggml_backend_t backend_cpu = nullptr;
    std::vector<ggml_backend_ptr> backends;

    // MoE expert usage accumulator (protected by expert_usage_mutex)
    mutable std::mutex expert_usage_mutex;
    std::map<int, std::vector<int64_t>> expert_usage; // layer -> per-expert hit counts

    // training
    ggml_opt_context_t opt_ctx = nullptr;
    bool zero3_base_on = false;
    bool zero3_on = false; // ZeRO stage 3: trainable adapter tensors enter the graphs through ggml_opt_zero_param
    // tensor-parallel training: the classification of every trainable adapter tensor the optimizer's gradient-sync hooks read (lives as long as opt_ctx)
    std::shared_ptr<void> opt_tp_sync;
    bool saved_flash_attn = false; // original flash_attn setting, restored after training
    uint32_t saved_n_ubatch = 0;   // original n_ubatch, restored after training
    uint32_t saved_n_batch  = 0;   // original n_batch, restored after training

    // graph caching for training: build backward/optimizer graphs once, reuse across chunks
    bool                  opt_graph_cached    = false;
    struct ggml_context * opt_cached_ctx      = nullptr; // kept alive for backward/optimizer tensor metadata

    // embedding fine-tuning state (opt_embd_init/step/encode)
    llama_opt_embd_params  opt_embd_params_ = {};
    bool                        opt_embd_mode    = false;
    llama_embd_loss_inputs opt_embd_inputs_ = {};      // loss input leaves in the cached training graph
    ggml_tensor               * opt_embd_normed  = nullptr; // rms-normalized pooled embeddings ("embd_normed")

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;
    friend bool tp_abort_trampoline(void * data); // tensor parallelism: polls the TP failure flag, then abort_callback

    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    // pointers and buffer types used for the compute buffer of each backend
    std::vector<ggml_backend_t>             backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;
    std::vector<size_t>                     backend_buf_exp_size; // expected buffer sizes

    // Separate arenas give batches with and without outputs distinct CUDA graph cache keys.
    std::array<llm_graph_result_ptr, 2> gf_res_prev;
    llm_graph_result_ptr gf_res_reserve;

    int32_t zaya_sf_n_verify = 0;

    llm_graph_result * gf_res_prev_active = nullptr;

    // Multi-batch-size decode graph cache (n_tokens in 1..SMALL_BATCH_CACHE_MAX).
    // Each slot holds a lazily created child scheduler sharing sched's compute buffer pool
    // (zero extra GPU VRAM), eliminating CPU graph rebuilds and CUDA graph invalidations
    // across variable-length speculative verify batches (e.g. --spec-draft-p-min).
    static constexpr uint32_t SMALL_BATCH_CACHE_MAX = 8;

    struct small_batch_cache_entry {
        llm_graph_result_ptr   res;
        ggml_backend_sched_ptr sched;
        bool                   valid = false;
    };

    std::array<small_batch_cache_entry, SMALL_BATCH_CACHE_MAX> small_batch_cache;
    ggml_backend_sched_t sched_active       = nullptr;
    bool                 sched_active_dirty = false;

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_ptr buf_output;

    // device buffer with enabled layer inputs, [n_layer_inp*n_embd, n_batch], row = batch index
    ggml_context_ptr        ctx_layer_inp_dev;
    ggml_backend_buffer_ptr buf_layer_inp_dev;
    ggml_tensor *           layer_inp_dev = nullptr;
    ggml_backend_dev_t      layer_inp_dev_dev = nullptr;
    ggml_backend_t          layer_inp_backend = nullptr;

    // ordering with the reader context (no host sync):
    //   written - recorded by this context after the batch, waited on by the reader
    //   read    - recorded by the reader after it consumed the rows, waited on by this context
    ggml_backend_event_ptr ev_layer_inp_written;
    ggml_backend_event_ptr ev_layer_inp_read;
    bool ev_layer_inp_read_recorded = false;

    // device buffer with the h_nextn rows, F32 [n_embd_nextn, n_batch + n_seq_max]:
    // row r < n_batch is the token at batch index r of the last decode, row n_batch + s is set by the host for seq s
    // ordered with the reader context like the layer input buffer
    ggml_context_ptr        ctx_h_nextn_dev;
    ggml_backend_buffer_ptr buf_h_nextn_dev;
    ggml_tensor *           h_nextn_dev = nullptr;
    ggml_backend_dev_t      h_nextn_dev_dev = nullptr;
    ggml_backend_t          h_nextn_backend = nullptr;
    ggml_backend_event_ptr  ev_h_nextn_written;
    ggml_backend_event_ptr  ev_h_nextn_read;
    bool ev_h_nextn_written_recorded = false;
    bool ev_h_nextn_read_recorded    = false;

    // keep copies of the per-sequence memory on the device
    std::map<llama_seq_id, llama_memory_buffers> mem_storage;

    bool has_evaluated_once = false;

    // env: LLAMA_GRAPH_REUSE_DISABLE
    bool graph_reuse_disable = false;

    // true after the prism.hadamard coverage check passes on a reserved graph
    bool hadamard_verified = false;

    // perf
    mutable int64_t t_start_us  = 0;
    mutable int64_t t_load_us   = 0;
    mutable int64_t t_p_eval_us = 0;
    mutable int64_t t_eval_us   = 0;

    mutable int64_t t_compute_start_us = 0;
    mutable int64_t n_queued_tokens    = 0;

    mutable int32_t n_p_eval = 0; // number of tokens in eval calls for the prompt (with batch size > 1)
    mutable int32_t n_eval   = 0; // number of eval calls

    mutable int32_t n_reused = 0; // number of times the previous graph was reused
};
