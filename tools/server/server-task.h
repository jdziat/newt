#pragma once

#include "common.h"
#include "llama.h"

#include <string>
#include <unordered_set>
#include <list>
#include <map>

// TODO: prevent including the whole server-common.h as we only use server_tokens
#include "server-common.h"

using json = nlohmann::ordered_json;

enum server_task_type {
    SERVER_TASK_TYPE_COMPLETION,
    SERVER_TASK_TYPE_EMBEDDING,
    SERVER_TASK_TYPE_RERANK,
    SERVER_TASK_TYPE_INFILL,
    SERVER_TASK_TYPE_CANCEL,
    SERVER_TASK_TYPE_NEXT_RESPONSE,
    SERVER_TASK_TYPE_METRICS,
    SERVER_TASK_TYPE_SLOT_SAVE,
    SERVER_TASK_TYPE_SLOT_RESTORE,
    SERVER_TASK_TYPE_SLOT_ERASE,
    SERVER_TASK_TYPE_GET_LORA,
    SERVER_TASK_TYPE_SET_LORA,
    SERVER_TASK_TYPE_LOAD_LORA,
    SERVER_TASK_TYPE_SPEC_VERIFY_TREE,
};

// TODO: change this to more generic "response_format" to replace the "format_response_*" in server-common
enum task_response_type {
    TASK_RESPONSE_TYPE_NONE, // llama.cpp native format
    TASK_RESPONSE_TYPE_OAI_CHAT,
    TASK_RESPONSE_TYPE_OAI_CMPL,
    TASK_RESPONSE_TYPE_OAI_RESP,
    TASK_RESPONSE_TYPE_OAI_EMBD,
    TASK_RESPONSE_TYPE_ANTHROPIC,
};

enum stop_type {
    STOP_TYPE_NONE,
    STOP_TYPE_EOS,
    STOP_TYPE_WORD,
    STOP_TYPE_LIMIT,
};

struct task_params {
    bool stream          = true;
    bool include_usage   = false;
    bool cache_prompt    = true; // remember the prompt to avoid reprocessing all prompt
    bool return_tokens   = false;
    bool return_progress = false;

    int32_t n_keep    =  0; // number of tokens to keep from initial prompt
    int32_t n_discard =  0; // number of tokens after n_keep that may be discarded when shifting context, 0 defaults to half
    int32_t n_predict = -1; // new tokens to predict
    int32_t n_indent  =  0; // minimum line indentation for the generated text in number of whitespace characters
    int32_t n_cmpl    =  1; // number of completions to generate from this prompt

    int32_t n_cache_reuse = 0; // min chunk size to attempt reusing from the cache via KV shifting (0 = disabled)

    int64_t t_max_prompt_ms  = -1; // TODO: implement
    int64_t t_max_predict_ms = -1; // if positive, limit the generation phase to this time limit

    std::map<int, float> lora; // mapping adapter ID -> scale

    std::vector<std::string> antiprompt;
    std::vector<std::string> response_fields;

    bool timings_per_token   = false;
    bool post_sampling_probs = false;

    struct common_params_sampling      sampling;
    struct common_params_speculative   speculative;
    struct common_params_spec_escalate spec_escalate;

    // response formatting
    bool               verbose  = false;
    task_response_type res_type = TASK_RESPONSE_TYPE_NONE;
    std::string        oaicompat_model;
    std::string        oaicompat_cmpl_id;

    // per-request parameters for chat parsing
    common_chat_parser_params chat_parser_params;

    // Embeddings
    int32_t embd_normalize = 2; // (-1=none, 0=max absolute int16, 1=taxicab, 2=Euclidean/L2, >2=p-norm)

    json format_logit_bias(const std::vector<llama_logit_bias> & logit_bias) const;
    json to_json(bool only_metrics = false) const;
};

// struct for tracking the state of a task (e.g., for streaming)
struct task_result_state {
    // tracking diffs for partial tool calls
    std::vector<common_chat_msg_diff> diffs;
    common_chat_parser_params chat_parser_params;
    common_chat_msg chat_msg;
    std::string generated_text; // append new chunks of generated text here
    std::vector<std::string> generated_tool_call_ids;

    // ── AN EMPTY PARSE IS STILL AN ANSWER ───────────────────────────────────
    //
    // The raw generated text is the fallback for "no parser ran", and it used
    // to be the fallback for "a parser ran and produced nothing" as well. Those
    // are different. MEASURED on GPU: with
    // `tool_choice: "none"` the gemma-4 parser deliberately CONSUMES a tool call
    // the model emitted anyway, which for a message that was nothing but that
    // call leaves an empty message -- and the empty-message fallback then put
    // the call's control markup on the user's screen, which is the whole defect
    // the parser change was written to fix.
    //
    // So: when a real parser ran, its answer stands, empty or not.
    bool parser_authoritative = false;

    // for OpenAI Responses and Anthropic streaming API:
    // track output item / content block state across chunks
    bool thinking_block_started = false;
    bool text_block_started = false;

    // for OpenAI Responses streaming API
    const std::string oai_resp_id;
    const std::string oai_resp_reasoning_id;
    const std::string oai_resp_message_id;
    std::string oai_resp_fc_id; // function call ID for current args delta

    task_result_state(const common_chat_parser_params & chat_parser_params)
        : chat_parser_params(chat_parser_params)
        , oai_resp_id("resp_" + random_string())
        , oai_resp_reasoning_id("rs_" + random_string())
        , oai_resp_message_id("msg_" + random_string()) {}

    // parse partial tool calls and update the internal state
    common_chat_msg update_chat_msg(
        const std::string & text_added,
        bool is_partial,
        std::vector<common_chat_msg_diff> & diffs);
};

struct server_task {
    int id = -1; // to be filled by server_queue

    // TODO @ngxson : remove this field and implement a mapping task_id -> idx in the response_reader
    size_t index = 0; // used when there are multiple prompts (batch request)

    // used by SERVER_TASK_TYPE_CANCEL
    int id_target = -1;
    int id_slot   = -1;

    // used by parallel sampling (multiple completions from same prompt)
    int id_parent  = -1;
    // temporary store of child tasks for scheduling
    // note: accessing to elements is invalid after the task is moved to server_slot
    std::vector<server_task> child_tasks;

    // used by SERVER_TASK_TYPE_INFERENCE
    task_params   params;
    server_tokens tokens;

    // pre-computed embeddings to prepend before tokenized prompt (Visionator)
    std::vector<float> embedding_input;

    // only used by CLI, this allow tokenizing CLI inputs on server side
    // we need this because mtmd_context and vocab are not accessible outside of server_context
    bool                    cli = false;
    std::string             cli_prompt;
    std::vector<raw_buffer> cli_files;

    server_task_type type;

    // used by SERVER_TASK_TYPE_SLOT_SAVE, SERVER_TASK_TYPE_SLOT_RESTORE, SERVER_TASK_TYPE_SLOT_ERASE
    struct slot_action {
        int id_slot;
        std::string filename;
        std::string filepath;
    };
    slot_action slot_action;

    // used by SERVER_TASK_TYPE_METRICS
    bool metrics_reset_bucket = false;

    // used by SERVER_TASK_TYPE_SET_LORA
    std::map<int, float> set_lora; // mapping adapter ID -> scale

    // used by SERVER_TASK_TYPE_LOAD_LORA
    std::string load_lora_path;
    float       load_lora_scale = 1.0f;

    // used by SERVER_TASK_TYPE_SPEC_VERIFY_TREE
    struct spec_verify_action {
        std::vector<int32_t> prefix_tokens;
        std::vector<int32_t> tree_tokens;
        std::vector<int32_t> tree_parents;
        int32_t              top_k = 64;
    };
    spec_verify_action spec_verify;

    server_task() = default;

    server_task(server_task_type type) : type(type) {}

    int32_t n_tokens() const {
        return tokens.size();
    }

    bool need_embd() const {
        switch (type) {
            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_RERANK:
                return true;
            default:
                return false;
        }
    }

    bool need_logits() const {
        switch (type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
                return true;
            default:
                return false;
        }
    }

    bool need_sampling() const {
        switch (type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
                return true;
            default:
                return false;
        }
    }

    static task_params params_from_json_cmpl(
        const llama_vocab * vocab,
        const common_params & params_base,
        const int n_ctx_slot,
        const json & data);

    // utility function
    static std::unordered_set<int> get_list_id(const std::vector<server_task> & tasks) {
        std::unordered_set<int> ids(tasks.size());
        for (size_t i = 0; i < tasks.size(); i++) {
            ids.insert(tasks[i].id);
            for (auto & child : tasks[i].child_tasks) {
                ids.insert(child.id);
            }
        }
        return ids;
    }

    void add_child(int id_parent, int id_child) {
        server_task copy;

        copy.id        = id_child;
        copy.id_parent = id_parent;
        copy.params    = params;
        copy.type      = type;
        copy.tokens    = tokens.clone();
        copy.id_slot   = -1; // child tasks cannot specify slot

        // use different sampling seed for each child
        // note: https://github.com/ggml-org/llama.cpp/pull/18700#discussion_r2675115723
        if (copy.params.sampling.seed != LLAMA_DEFAULT_SEED) {
            copy.params.sampling.seed += (uint32_t)child_tasks.size() + 1;
        }

        child_tasks.push_back(std::move(copy));
    }

    // the task will be moved into queue, then onto slots
    // however, the state must be kept by caller (e.g., HTTP thread)
    task_result_state create_state() const {
        return task_result_state(params.chat_parser_params);
    }

    bool is_parent() const {
        return child_tasks.size() > 0;
    }

    bool is_child() const {
        return id_parent != -1;
    }
};

struct result_timings {
    int32_t cache_n = -1;

    int32_t prompt_n = -1;
    double prompt_ms;
    double prompt_per_token_ms;
    double prompt_per_second;

    int32_t predicted_n = -1;
    double predicted_ms;
    double predicted_per_token_ms;
    double predicted_per_second;

    // Optional speculative metrics - only included when > 0
    int32_t draft_n = 0;
    int32_t draft_n_accepted = 0;
    int32_t draft_n_skipped = 0; // tokens generated without drafting (auto-skip)

    // Optional cross-precision speculative escalation telemetry
    json spec_escalate;

    json to_json() const;
};

struct result_prompt_progress {
    int32_t total = 0;
    int32_t cache = 0;
    int32_t processed = 0;
    int64_t time_ms = 0;

    json to_json() const;
};

struct server_task_result {
    int id           = -1;
    int id_slot      = -1;

    // TODO @ngxson : remove this field and implement a mapping task_id -> idx in the response_reader
    size_t index = 0; // to be used for batched tasks

    virtual bool is_error() {
        // only used by server_task_result_error
        return false;
    }
    virtual bool is_stop() {
        // only used by server_task_result_cmpl_*
        return true;
    }
    virtual void update(task_result_state &) {
        // only used by server_task_result_cmpl_*
    }
    virtual json to_json() = 0;
    virtual ~server_task_result() = default;
};

// using shared_ptr for polymorphism of server_task_result
using server_task_result_ptr = std::unique_ptr<server_task_result>;

struct completion_token_output {
    llama_token tok;
    float prob;
    std::string text_to_send;
    struct prob_info {
        llama_token tok;
        std::string txt;
        float prob;
    };
    std::vector<prob_info> probs;

    json to_json(bool post_sampling_probs) const;

    static json probs_vector_to_json(const std::vector<completion_token_output> & probs, bool post_sampling_probs);

    static float logarithm(float x);

    static std::vector<unsigned char> str_to_bytes(const std::string & str);

};

struct server_task_result_cmpl_final : server_task_result {
    std::string content;
    llama_tokens tokens;

    bool stream;
    bool include_usage;
    result_timings timings;
    std::string prompt;

    bool truncated;
    int32_t n_decoded;
    int32_t n_prompt_tokens;
    int32_t n_tokens_cached;
    bool has_new_line;
    std::string stopping_word;
    stop_type stop = STOP_TYPE_NONE;

    bool post_sampling_probs;
    std::vector<completion_token_output> probs_output;
    std::vector<std::string>  response_fields;

    task_params generation_params;

    // response formatting
    bool               verbose  = false;
    task_response_type res_type = TASK_RESPONSE_TYPE_NONE;
    std::string        oaicompat_model;
    std::string        oaicompat_cmpl_id;
    common_chat_msg    oaicompat_msg; // to be populated by update()
    // True when a format parser produced `oaicompat_msg`. An empty message is
    // then the real answer and must not be replaced by the raw text.
    bool               oaicompat_msg_authoritative = false;

    std::vector<common_chat_msg_diff> oaicompat_msg_diffs; // to be populated by update()
    bool is_updated = false;

    // for OpenAI Responses API
    std::string oai_resp_id;
    std::string oai_resp_reasoning_id;
    std::string oai_resp_message_id;

    virtual bool is_stop() override {
        return true; // in stream mode, final responses are considered stop
    }

    virtual json to_json() override;

    virtual void update(task_result_state & state) override {
        is_updated = true;
        oaicompat_msg = state.update_chat_msg(content, false, oaicompat_msg_diffs);
        oaicompat_msg_authoritative = state.parser_authoritative;

        oai_resp_id = state.oai_resp_id;
        oai_resp_reasoning_id = state.oai_resp_reasoning_id;
        oai_resp_message_id = state.oai_resp_message_id;
    }

    json to_json_non_oaicompat();

    json to_json_oaicompat();

    json to_json_oaicompat_chat();

    json to_json_oaicompat_chat_stream();

    json to_json_oaicompat_resp();

    json to_json_oaicompat_resp_stream();

    json to_json_anthropic();

    json to_json_anthropic_stream();
};

struct server_task_result_cmpl_partial : server_task_result {
    std::string  content;
    llama_tokens tokens;

    int32_t n_decoded;
    int32_t n_prompt_tokens;

    bool post_sampling_probs;
    bool is_progress = false;
    completion_token_output prob_output;
    result_timings timings;
    result_prompt_progress progress;

    // response formatting
    bool               verbose  = false;
    task_response_type res_type = TASK_RESPONSE_TYPE_NONE;
    std::string        oaicompat_model;
    std::string        oaicompat_cmpl_id;
    std::vector<common_chat_msg_diff> oaicompat_msg_diffs; // to be populated by update()
    bool is_updated = false;

    // Streaming state copied from task_result_state for this chunk
    bool thinking_block_started = false;
    bool text_block_started     = false;

    // for OpenAI Responses API
    std::string oai_resp_id;
    std::string oai_resp_reasoning_id;
    std::string oai_resp_message_id;
    std::string oai_resp_fc_id;

    // for Anthropic API: track if any reasoning content has been generated
    bool anthropic_has_reasoning = false;

    virtual bool is_stop() override {
        return false; // in stream mode, partial responses are not considered stop
    }

    virtual void update(task_result_state & state) override;

    virtual json to_json() override;

    json to_json_non_oaicompat();

    json to_json_oaicompat();

    json to_json_oaicompat_chat();

    json to_json_oaicompat_resp();

    json to_json_anthropic();
};

struct server_task_result_embd : server_task_result {
    std::vector<std::vector<float>> embedding;

    int32_t n_tokens;

    // response formatting
    task_response_type res_type = TASK_RESPONSE_TYPE_NONE;

    virtual json to_json() override;

    json to_json_non_oaicompat();

    json to_json_oaicompat();
};

struct server_task_result_rerank : server_task_result {
    float score = -1e6;

    int32_t n_tokens;

    virtual json to_json() override;
};

struct server_task_result_error : server_task_result {
    error_type err_type = ERROR_TYPE_SERVER;
    std::string err_msg;

    // for ERROR_TYPE_EXCEED_CONTEXT_SIZE
    int32_t n_prompt_tokens = 0;
    int32_t n_ctx           = 0;

    virtual bool is_error() override {
        return true;
    }

    virtual json to_json() override;
};

struct server_task_result_metrics : server_task_result {
    int n_idle_slots;
    int n_processing_slots;
    int n_tasks_deferred;
    int64_t t_start;

    // TODO: somehow reuse server_metrics in the future, instead of duplicating the fields
    uint64_t n_prompt_tokens_processed_total = 0;
    uint64_t t_prompt_processing_total       = 0;
    uint64_t n_tokens_predicted_total        = 0;
    uint64_t t_tokens_generation_total       = 0;

    uint64_t n_tokens_max = 0;

    uint64_t n_prompt_tokens_processed = 0;
    uint64_t t_prompt_processing       = 0;

    uint64_t n_tokens_predicted  = 0;
    uint64_t t_tokens_generation = 0;

    uint64_t n_decode_total     = 0;
    uint64_t n_busy_slots_total = 0;

    // while we can also use std::vector<server_slot> this requires copying the slot object which can be quite messy
    // therefore, we use json to temporarily store the slot.to_json() result
    json slots_data = json::array();

    virtual json to_json() override;
};

struct server_task_result_slot_save_load : server_task_result {
    std::string filename;
    bool is_save; // true = save, false = load

    size_t n_tokens;
    size_t n_bytes;
    double t_ms;

    virtual json to_json() override;
};

struct server_task_result_slot_erase : server_task_result {
    size_t n_erased;

    virtual json to_json() override;
};

struct server_task_result_get_lora : server_task_result {
    struct lora {
        common_adapter_lora_info info;
        std::string  alora_invocation_string;
        llama_tokens alora_invocation_tokens;
    };
    std::vector<lora> loras;

    virtual json to_json() override;
};

struct server_task_result_apply_lora : server_task_result {
    virtual json to_json() override;
};

struct server_task_result_load_lora : server_task_result {
    int    adapter_id = -1;
    std::string path;
    float  scale = 1.0f;

    virtual json to_json() override;
};

struct server_task_result_spec_verify_tree : server_task_result {
    json payload;

    virtual json to_json() override;
};

struct server_prompt_checkpoint {
    llama_pos pos_min;
    llama_pos pos_max;

    std::vector<uint8_t> data;

    size_t size() const {
        return data.size();
    }
};

struct server_prompt {
    server_tokens tokens;

    std::list<server_prompt_checkpoint> checkpoints;

    void clear() {
        tokens.clear();
        checkpoints.clear();
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints
        };
    }
};

// the state bytes of a cached prompt - owned by the cache, never by a live slot
struct server_prompt_data {
    std::vector<uint8_t> main;

    size_t size() const {
        return main.size();
    }
};

struct server_prompt_cache_state {
    server_prompt      prompt;
    server_prompt_data data;

    size_t size() const {
        size_t res = data.size();

        for (const auto & checkpoint : prompt.checkpoints) {
            res += checkpoint.size();
        }

        return res;
    }
};

// =================================================================================================
// Unified Hybrid Radix Prefix Cache
// =================================================================================================
// 256-token block Radix tree storing typed state payloads (pinned-RAM recurrent/SWA checkpoints
// captured at 512-token & turn boundaries or full slot states) with LRU + state-cost eviction
// that deprioritizes superseded intermediate states while protecting shared repo/system prefixes.

enum server_radix_state_type {
    SERVER_RADIX_STATE_NONE           = 0,
    SERVER_RADIX_STATE_RECURRENT_CKPT = 1, // PARTIAL_ONLY recurrent r_l/s_l + SWA tail checkpoint
    SERVER_RADIX_STATE_FULL           = 2, // full sequence state blob
};

struct server_radix_kv_meta {
    llama_pos          pos_min          = 0;
    llama_pos          pos_max          = -1;
    size_t                  kv_bytes         = 0;
    bool                    is_turn_boundary = false;
    int32_t                 slot_hint        = -1;
    server_radix_state_type state_type       = SERVER_RADIX_STATE_NONE;
};

struct server_radix_match {
    size_t                        matched_tokens = 0;
    size_t                        ckpt_tokens    = 0;
    const std::vector<uint8_t> *  ckpt_blob      = nullptr;
    server_radix_kv_meta          kv_meta{};

    bool has_checkpoint() const {
        return ckpt_blob != nullptr && !ckpt_blob->empty() && ckpt_tokens > 0;
    }
};

// Hybrid RadixGraph + SuffixReplay match result.
// Owns a safe copy of `recurrent_blob` so callers face zero lifetime hazards across evictions.
struct server_radix_hybrid_match {
    bool                 found               = false;
    size_t               ckpt_pos            = 0;
    size_t               kv_matched_pos      = 0;
    size_t               suffix_replay_start = 0;
    size_t               suffix_replay_len   = 0;
    bool                 can_suffix_replay   = false;
    server_radix_kv_meta kv_meta{};
    std::vector<uint8_t> recurrent_blob;

    const std::vector<uint8_t> * recurrent_blob_ptr() const {
        return recurrent_blob.empty() ? nullptr : &recurrent_blob;
    }
};

class server_radix_prefix_cache {
public:
    static constexpr size_t BLOCK_SIZE    = 256;
    static constexpr size_t CKPT_BOUNDARY = 512;

    explicit server_radix_prefix_cache(size_t limit_bytes = 0);
    ~server_radix_prefix_cache();

    server_radix_prefix_cache(const server_radix_prefix_cache &) = delete;
    server_radix_prefix_cache & operator=(const server_radix_prefix_cache &) = delete;
    server_radix_prefix_cache(server_radix_prefix_cache &&) noexcept;
    server_radix_prefix_cache & operator=(server_radix_prefix_cache &&) noexcept;

    void set_limit_bytes(size_t limit_bytes);
    size_t limit_bytes() const { return limit_bytes_; }

    // Insert (or update) a prefix token sequence along with its checkpoint payload & KV metadata.
    // Automatically enforces `limit_bytes_` via state-cost eviction (superseded intermediate states
    // evicted before shared repo/system prefixes).
    bool insert_prefix(
        const std::vector<llama_token> & tokens,
        std::vector<uint8_t>                  ckpt_blob,
        const server_radix_kv_meta &          kv_meta = {});

    // Walk the Radix tree along `tokens` (up to `max_tokens`) and return the deepest node `<= P`
    // that holds a valid recurrent/full checkpoint blob (updating LRU & hit counts).
    server_radix_match match_longest_with_checkpoint(
        const std::vector<llama_token> & tokens,
        size_t                                max_tokens = SIZE_MAX);

    // Hybrid RadixGraph + SuffixReplay:
    // Insert or update a prefix node with coupled KV metadata and an optional SinkState-compressed
    // recurrent-state snapshot, respecting `limit_bytes_` and favoring turn boundaries during eviction.
    // Passing an empty `recurrent_blob` records KV-prefix structure only.
    // Non-empty blobs must pass strict SinkState header + CRC-32 validation (returns false otherwise).
    // Turn-boundary status is the logical OR of `is_turn_boundary` and `kv_meta.is_turn_boundary`
    // (either flag marks the node as a protected turn boundary).
    bool insert_hybrid_prefix(
        const std::vector<llama_token> & tokens,
        const server_radix_kv_meta &          kv_meta,
        std::vector<uint8_t>                  recurrent_blob,
        bool                                  is_turn_boundary = false);

    // Walk the Radix tree along `tokens`, tracking both the deepest KV prefix match
    // (`kv_matched_pos`) and the deepest valid recurrent checkpoint (`ckpt_pos`) for SuffixReplay.
    server_radix_hybrid_match match_hybrid_with_suffix_replay(
        const std::vector<llama_token> & tokens,
        size_t                                max_replay_tokens = CKPT_BOUNDARY);

    // Policy helper deciding when the server should capture a coupled hybrid recurrent checkpoint
    // (at natural turn boundaries and periodic token strides without blowing cache memory).
    static bool should_snapshot_hybrid_turn(
        size_t prev_ckpt_pos,
        size_t cur_pos,
        bool   is_turn_boundary,
        size_t stride_tokens = CKPT_BOUNDARY);

    // Evict lowest-value checkpoint payloads until `total_bytes() <= target_bytes`.
    // Returns number of checkpoint payloads evicted.
    size_t evict_to_budget(size_t target_bytes);

    void   clear();
    size_t total_bytes() const { return total_bytes_; }
    size_t num_checkpoints() const { return num_checkpoints_; }
    size_t num_nodes() const;
    uint64_t evictions() const { return evictions_; }

private:
    struct node {
        std::vector<llama_token>      block_tokens;
        size_t                             depth_tokens = 0;
        std::vector<uint8_t>               ckpt_blob;
        server_radix_kv_meta               kv_meta{};
        server_radix_kv_meta               hybrid_kv_meta{};
        bool                               has_kv_prefix        = false;
        std::vector<uint8_t>               recurrent_state_blob;
        uint32_t                           turn_boundary_depth  = 0;
        uint64_t                           lru_ts    = 0;
        uint64_t                           hit_count = 0;
        node *                             parent    = nullptr;
        std::vector<std::unique_ptr<node>> children;

        size_t recurrent_bytes() const {
            return recurrent_state_blob.size();
        }

        bool has_recurrent_ckpt() const {
            return !recurrent_state_blob.empty();
        }

        size_t payload_bytes() const {
            return ckpt_blob.size() + recurrent_state_blob.size();
        }

        bool has_any_ckpt() const {
            return !ckpt_blob.empty() || !recurrent_state_blob.empty();
        }
    };

    static constexpr size_t MAX_KV_ONLY_NODES = 4096;

    static bool     validate_recurrent_blob(const std::vector<uint8_t> & blob);
    static bool     has_descendant_ckpt(const node * n);
    static uint32_t compute_turn_boundary_depth(const node * n);
    static void     refresh_descendant_turn_depths(node * n);
    node *          insert_path(const std::vector<llama_token> & tokens);
    double          keep_score(const node * n) const;
    void            collect_ckpt_nodes(node * n, std::vector<node *> & out) const;
    void            collect_kv_only_leaves(node * n, std::vector<node *> & out) const;
    void            prune_empty_ancestors(node * n);
    void            evict_kv_only_leaves_if_needed(const node * protected_node);
    size_t          count_nodes(const node * n) const;
    size_t          evict_to_budget_internal(size_t target_bytes, const node * protected_node);

    static bool     is_kv_only_leaf(const node * n) {
        return n != nullptr && n->parent != nullptr && n->has_kv_prefix && !n->has_any_ckpt() && n->children.empty();
    }

    std::unique_ptr<node> root_;
    size_t                limit_bytes_     = 0;
    size_t                total_bytes_     = 0;
    size_t                num_checkpoints_ = 0;
    size_t                total_nodes_     = 1;
    size_t                kv_only_leaves_  = 0;
    uint64_t              clock_           = 0;
    uint64_t              evictions_       = 0;
};

struct server_prompt_cache {
    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens)
        : limit_size(1024ull * 1024ull * (limit_size_mib < 0 ? 0 : limit_size_mib))
        , limit_tokens(limit_tokens)
        , radix_cache(limit_size) {
    }

    std::list<server_prompt_cache_state> states;

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    // Unified 256-token block Radix prefix cache for hybrid/recurrent checkpoints
    server_radix_prefix_cache radix_cache;

    size_t size() const;

    size_t n_tokens() const;

    server_prompt_cache_state * alloc(const server_prompt & prompt, size_t state_size);

    bool load(server_prompt & prompt, const server_tokens & tokens_new, llama_context * ctx, int32_t id_slot);

    void update();
};
