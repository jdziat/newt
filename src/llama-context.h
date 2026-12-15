#pragma once

#include "llama.h"
#include "llama-embed-train.h"
#include "llama-cparams.h"
#include "llama-graph.h"
#include "llama-adapter.h"
#include "llama-impl.h"

#include "ggml-cpp.h"
#include "ggml-opt.h"

#include <map>
#include <memory>
#include <mutex>
#include <vector>

struct llama_model;
// "" when llama_opt_init can train the model / configuration, else why not (see llama-context.cpp). loras may be null (use have_lora).
std::string llama_opt_unsupported_reason(const llama_model & model, const llama_adapter_loras * loras, bool have_lora, uint32_t n_ctx_train,
                                              uint32_t n_ubatch_train, uint32_t n_batch_attn);
class llama_batch_allocr;

class llama_io_read_i;
class llama_io_write_i;

// "memory" as in abstract memory for the context
struct llama_memory_i;
struct llama_memory_context_i;

// "memory" as in physical memory for a buffer type, in bytes
struct llama_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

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

    void attach_threadpool(
            ggml_threadpool_t threadpool,
            ggml_threadpool_t threadpool_batch);

    void detach_threadpool();

    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);

    void set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data);

    void set_eval_callback(ggml_backend_sched_eval_callback cb_eval, void * cb_eval_user_data);

    void set_embeddings (bool value);
    void set_causal_attn(bool value);
    void set_warmup(bool value);

    // MoE expert usage tracking
    void set_expert_tracking(bool enable);
    bool get_expert_tracking() const;

    // Get accumulated expert usage counts: layer -> vector of per-expert counts
    // Thread-safe: takes a lock to copy the data
    std::map<int, std::vector<int64_t>> get_expert_usage() const;

    // Clear accumulated expert usage counts
    void clear_expert_usage();

    void set_adapter_lora(
            llama_adapter_lora * adapter,
            float scale);

    bool rm_adapter_lora(
            llama_adapter_lora * adapter);

    void clear_adapter_lora();

    bool apply_adapter_cvec(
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

    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> memory_breakdown() const;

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
            llama_batch                    & batch,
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

    // map the output row index `i` to batch index
    int64_t output_resolve_row(int32_t i) const;

    //
    // graph
    //

public:
    uint32_t graph_max_nodes(uint32_t n_tokens) const;

    // can reuse the llm_graph_result instance of the context (for example to update a memory module)
    llm_graph_result * get_gf_res_reserve() const;

    // returns the result of ggml_backend_sched_graph_compute_async execution
    ggml_status graph_compute(ggml_cgraph * gf, bool batched);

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
    const auto & loras_list() const { return loras; }

private:
    llm_graph_params graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const;

    llm_graph_cb graph_get_cb() const;

    // TODO: read/write lora adapters and cvec
    size_t state_write_data(llama_io_write_i & io);
    size_t state_read_data (llama_io_read_i  & io);

    size_t state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    //
    // members
    //

    const llama_model & model;

    llama_cparams       cparams;
    llama_adapter_cvec  cvec;
    llama_adapter_loras loras;

    llama_cross cross; // TODO: tmp for handling cross-attention - need something better probably

    std::unique_ptr<llama_memory_i> memory;

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    struct buffer_view<float>  logits = {nullptr, 0};

    // Per-head shortcut logits buffers — populated after decode when model
    // has shortcut weights. Indexed by head index [0, n_shortcut_heads).
    std::map<int, std::vector<float>> shortcut_logits_bufs;

    // Per-head shortcut hidden states [n_embd per output]. All heads.
    std::map<int, std::vector<float>> shortcut_hidden_bufs;

    // In-graph shortcut predictions: argmax token + Herfindahl confidence.
    std::map<int, int32_t> shortcut_token_buf;
    std::map<int, float>   shortcut_conf_buf;

    // embeddings output (2-dimensional array: [n_outputs][n_embd])
    // populated only when pooling_type == LLAMA_POOLING_TYPE_NONE
    struct buffer_view<float>  embd = {nullptr, 0};

    // pre-norm hidden state used by MTP / Medusa - only populated when the
    // model sets t_embd_raw. Stores every output position (n_tokens rows
    // for pooling=NONE, n_outputs rows when inp_out_ids filters). Shape:
    // [embd_raw_n_tokens][n_embd]. Read via get_embeddings_raw_last() or
    // get_embeddings_raw_ith(i).
    //
    // Lazy population: decode() records the pending t_embd_raw tensor and
    // its row count; the actual GPU→CPU copy is deferred to the first
    // read via get_embeddings_raw_* (inside a synchronize()). This avoids
    // a per-iteration ~50 ms blocking copy when the pre-norm hidden is
    // not needed every iteration.
    std::vector<float> embd_raw;
    int32_t            embd_raw_n_tokens = 0;
    // pending-lazy-copy state:
    ggml_tensor *      embd_raw_pending_tensor = nullptr;
    int32_t            embd_raw_pending_n_tokens = 0;
    // row-sparse materialisation: true at index i means row i of embd_raw
    // has been copied from the GPU. Lets repeat reads short-circuit.
    std::vector<bool>  embd_raw_row_valid;

    // EAGLE3: layer output capture
    // which layer indices to capture (set via llama_set_layer_output_indices)
    std::vector<int32_t> layer_output_indices;
    // layer_idx -> hidden state buffer [n_embd] (last token) or [n_embd * n_tokens] (all tokens)
    std::map<int32_t, std::vector<float>> layer_output_bufs;
    // when true, capture ALL token positions instead of just the last one
    bool layer_output_all_tokens = false;

    // deepseek4 debug dump (LLAMA_DSV4_DUMP_LAYERS): what has been written so far
    dsv4_dump_state dsv4_dump;

    // deepseek4 DSpark (Task 16D): host ring of the target hidden rows of the last DSV4_HID_SLOTS positions, filled from EVERY row of every ubatch (graph tap t_dsv4_hid).
    // Slot = position % DSV4_HID_SLOTS; dsv4_hid_pos[slot] names the position the row belongs to (-1: empty), so a stale slot can never be read as another position.
    static constexpr int64_t DSV4_HID_SLOTS = 256;     // >= window 128 + the memory's rollback capacity R = 64
    // Task DSV4-GA: one ring per sequence id (allocated on first use), so several slots can each keep their own draft; sequence 0 is the only one a one-slot context uses.
    std::vector<std::vector<float>>   dsv4_hid_ring;
    std::vector<std::vector<int64_t>> dsv4_hid_pos;
    int64_t              dsv4_hid_width = 0;
    void                 dsv4_hid_store(const llama_ubatch & ubatch, ggml_tensor * t);
    // pending captured tensors from the most recent decode — D2H copy is
    // deferred to the first get_layer_output() call to avoid forcing a sync
    // on every decode.  Cleared at the start of each decode.
    std::map<int32_t, ggml_tensor *> layer_output_pending;
    // points to whichever graph result is currently being built (for callback use)
    llm_graph_result * current_graph_res = nullptr;

    struct sampling_info {
        std::map<llama_seq_id, llama_sampler *> samplers;

        struct buffer_view<float>       logits     = {nullptr, 0};
        struct buffer_view<llama_token> sampled    = {nullptr, 0};
        struct buffer_view<float>       probs      = {nullptr, 0};
        struct buffer_view<llama_token> candidates = {nullptr, 0};

        std::vector<uint32_t> logits_count;
        std::vector<uint32_t> probs_count;
        std::vector<uint32_t> candidates_count;

        std::vector<llama_token> token_ids_full_vocab;
    };

    sampling_info sampling;

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != LLAMA_POOLING_TYPE_NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    // reuse the batch_allocr to avoid unnecessary memory allocations
    std::unique_ptr<llama_batch_allocr> balloc;

    uint32_t n_outputs = 0; // number of actually-used outputs in the current ubatch or last logical batch

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers

    struct swap_info {
        uint32_t i0;
        uint32_t i1;
    };

    std::vector<swap_info> output_swaps;

    ggml_backend_sched_ptr sched;

    bool sched_need_reserve = true;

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

    llm_graph_result_ptr gf_res_prev;
    llm_graph_result_ptr gf_res_reserve;

    int32_t zaya_sf_n_verify = 0;

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_ptr buf_output;

    bool has_evaluated_once = false;

    // env: LLAMA_GRAPH_REUSE_DISABLE
    bool graph_reuse_disable = false;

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
