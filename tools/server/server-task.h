#pragma once

#include "common.h"
#include "llama.h"
#include "sampling.h"

#include <atomic>
#include <condition_variable>
#include <functional>
#include <list>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

// TODO: prevent including the whole server-common.h as we only use server_tokens
#include "server-common.h"
#include "mtmd-helper.h"


enum server_task_type {
    SERVER_TASK_TYPE_COMPLETION,
    SERVER_TASK_TYPE_EMBEDDING,
    SERVER_TASK_TYPE_RERANK,
    SERVER_TASK_TYPE_DECISION,
    SERVER_TASK_TYPE_INFILL,
    SERVER_TASK_TYPE_TRANSCRIBE_RT,
    SERVER_TASK_TYPE_REALTIME, // a conversation over /v1/realtime, see server-realtime.cpp
    SERVER_TASK_TYPE_CANCEL,
    SERVER_TASK_TYPE_CONTROL,
    SERVER_TASK_TYPE_NEXT_RESPONSE,
    SERVER_TASK_TYPE_METRICS,
    SERVER_TASK_TYPE_SLOT_GET,
    SERVER_TASK_TYPE_SLOT_SAVE,
    SERVER_TASK_TYPE_SLOT_RESTORE,
    SERVER_TASK_TYPE_SLOT_ERASE,
    SERVER_TASK_TYPE_GET_LORA,
    SERVER_TASK_TYPE_SET_LORA,
    SERVER_TASK_TYPE_LOAD_LORA,
    SERVER_TASK_TYPE_SPEC_VERIFY_TREE,
    SERVER_TASK_TYPE_TTS,
    SERVER_TASK_TYPE_CLS_PREFILL,
    SERVER_TASK_TYPE_CLS_UPDATE_DIFF,
    SERVER_TASK_TYPE_CLS_EVICT,
    SERVER_TASK_TYPE_CLS_COMPOSE,
};

// TODO: change this to more generic "response_format" to replace the "format_response_*" in server-common
enum task_response_type {
    TASK_RESPONSE_TYPE_NONE, // llama.cpp native format
    TASK_RESPONSE_TYPE_OAI_CHAT,
    TASK_RESPONSE_TYPE_OAI_CMPL,
    TASK_RESPONSE_TYPE_OAI_RESP,
    TASK_RESPONSE_TYPE_OAI_ASR, // transcriptions API
    TASK_RESPONSE_TYPE_OAI_EMBD,
    TASK_RESPONSE_TYPE_ANTHROPIC,
};

enum stop_type {
    STOP_TYPE_NONE,
    STOP_TYPE_EOS,
    STOP_TYPE_WORD,
    STOP_TYPE_LIMIT_TOKEN,       // Output token budget exhausted.
    STOP_TYPE_LIMIT_CONTEXT,     // Context is full and context shifting is disabled.
    STOP_TYPE_LIMIT_INDENTATION, // A generated line does not meet the minimum indentation.
    STOP_TYPE_LIMIT_TIME,        // Generation time limit reached at a newline.
    STOP_TYPE_PRUNED,            // DeepConf online confidence pruning.
};

enum server_control_action {
    SERVER_CONTROL_ACTION_NONE,
    SERVER_CONTROL_ACTION_REASONING_END,
    SERVER_CONTROL_ACTION_AUDIO_APPEND, // push control_audio into the slot's audio stream
    SERVER_CONTROL_ACTION_AUDIO_COMMIT, // flush the audio stream, more audio can follow
    SERVER_CONTROL_ACTION_AUDIO_END,    // flush the audio stream and end it
    // realtime conversations (SERVER_TASK_TYPE_REALTIME), applied in order with the audio actions
    SERVER_CONTROL_ACTION_TEXT_APPEND,     // append control_text to the conversation
    SERVER_CONTROL_ACTION_RESPONSE_CREATE, // generate after control_text, see control_response
    SERVER_CONTROL_ACTION_RESPONSE_CANCEL, // stop the response being generated
    SERVER_CONTROL_ACTION_CLEAR,           // drop the conversation
};

// a response of a realtime conversation
struct server_control_response {
    mtmd_helper_gen_audio_out_mode out_mode  = MTMD_HELPER_GEN_AUDIO_OUT_AUTO;
    common_params_sampling         sampling;       // of the text tokens: tool call grammar and preserved tokens
    int32_t                        n_predict = -1; // text tokens and audio frames, -1: until the context is full
    std::string                    lang;           // empty: model default
    std::string                    voice;          // empty: model default
};

struct task_params {
    bool stream          = false;
    bool include_usage   = false;
    bool cache_prompt    = true; // remember the prompt to avoid reprocessing all prompt
    bool return_tokens   = false;
    bool return_progress = false;

    int32_t sse_ping_interval = 30; // seconds between SSE comment pings while the stream stays silent, -1 disables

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
    bool return_confidence   = false;

    // Hybrid-CLS-v3: Dual-Mode DeepConf reasoning compression controls
    float   deepconf_brake_threshold    = 0.0f; // 0 = disabled; opt-in via request or LLAMA_DEEPCONF_BRAKE
    int32_t deepconf_min_think_tokens   = 128;
    int32_t deepconf_convergence_window = 32;
    int32_t deepconf_branches           = 0;    // alias/override for n_cmpl when > 1

    struct common_params_sampling      sampling;
    struct common_params_speculative   speculative;
    struct common_params_spec_escalate spec_escalate;

    // response formatting
    bool               verbose  = false;
    task_response_type res_type = TASK_RESPONSE_TYPE_NONE;
    std::string        oaicompat_model;
    std::string        oaicompat_cmpl_id;

    // realtime control (SERVER_TASK_TYPE_CONTROL)
    server_control_action control_action = SERVER_CONTROL_ACTION_NONE;
    std::string           control_cmpl_id;
    std::vector<float>    control_audio; // PCM F32 samples for SERVER_CONTROL_ACTION_AUDIO_APPEND
    std::string           control_text;  // raw text, special tokens are parsed
    server_control_response control_response;

    // reported in generation_settings, parsing itself is owned by the chat session
    common_chat_format      chat_format          = COMMON_CHAT_FORMAT_CONTENT_ONLY;
    common_reasoning_format reasoning_format     = COMMON_REASONING_FORMAT_NONE;
    bool                    thinking_forced_open = false;

    // message spans for checkpointing
    common_chat_msg_spans message_spans;

    // Embeddings
    int32_t embd_normalize = 2; // (-1=none, 0=max absolute int16, 1=taxicab, 2=Euclidean/L2, >2=p-norm)

    // Hybrid-CLS-v2 context binding (per-request context_id -> L4 hot_state.bin restore + QSA pool tombstones)
    std::string           cls_context_id;
    uint64_t              cls_segment_id = 0;
    std::vector<uint32_t> cls_tombstoned_pools;
    std::vector<int32_t>  cls_prefix_tokens;

    // OpenAI `prediction` (FastApply) speculative content tokens
    bool                  has_prediction = false;
    std::string           prediction_content;
    llama_tokens          prediction_tokens;

    // Hard request cap (1 MiB -> HTTP 400) and safe tokenization cap (512 KiB) for prediction.content
    static constexpr size_t kMaxPredictionBytes      = (1u << 20);
    static constexpr size_t kMaxPredictionTokenBytes = 524288u;

    // llguidance Jump-Forward auto-enabled on OpenAI response_format (json_schema) / tool_choice
    bool                  llg_jump_forward = false;
    std::string           llg_jump_forward_schema;

    json format_logit_bias(const std::vector<llama_logit_bias> & logit_bias) const;
    json to_json(bool only_metrics = false) const;

    // Parse OpenAI `prediction: { "type": "content", "content": "..." | [...] }` with 1 MiB DoS cap.
    // Returns false and sets `out_err` (HTTP 400) if `prediction.content` exceeds `kMaxPredictionBytes`.
    static bool parse_prediction_field(
            const json  & body,
            bool        & out_has_prediction,
            std::string & out_content,
            std::string & out_err);

    // Truncate `content` safely at <= kMaxPredictionTokenBytes on a UTF-8 boundary for tokenization.
    static std::string cap_prediction_for_tokenize(const std::string & content);

    // Clamp speculative / FastApply draft length safely against ubatch and context output limits.
    static int32_t clamp_prediction_draft_len(
            int32_t n_draft_max,
            int32_t n_ubatch,
            int32_t n_outputs_max,
            int32_t n_outputs_max_per_seq,
            int32_t outputs_budget_rem = -1);

    // Parse & validate OpenAI `n` / `n_cmpl` parallel completion count (>= 1).
    static int32_t parse_n_completions(const json & body, int32_t default_n = 1);
};

// Reusable C++17 worker threadpool for parallel multi-slot sampling in batched decode
// (eliminates 15-25 ms/step serial CPU sampling stalls at 16-64 concurrent rollout slots).
class server_parallel_sampler_pool {
public:
    explicit server_parallel_sampler_pool(size_t max_threads = 0);
    ~server_parallel_sampler_pool();

    server_parallel_sampler_pool(const server_parallel_sampler_pool &) = delete;
    server_parallel_sampler_pool & operator=(const server_parallel_sampler_pool &) = delete;

    // Execute `fn(i)` for `i in [0, n_items)` across reusable worker threads + caller thread.
    // Thread-safe for caller; each item must touch only thread-local sampler state.
    void parallel_for(size_t n_items, const std::function<void(size_t)> & fn);

    size_t max_workers() const { return max_workers_; }
    size_t active_workers() const { return workers_.size(); }

private:
    void ensure_started(size_t target_workers);
    void worker_loop();

    size_t                         max_workers_ = 0;
    std::vector<std::thread>       workers_;
    std::mutex                     mu_;
    std::condition_variable        cv_work_;
    std::condition_variable        cv_done_;
    const std::function<void(size_t)> * cur_fn_ = nullptr;
    size_t                         cur_n_       = 0;
    std::atomic<size_t>            next_idx_{0};
    size_t                         generation_  = 0;
    size_t                         pending_     = 0;
    bool                           stop_        = false;
};

// Helper: check if sampling params are strictly pure greedy argmax (zero n_vocab copy fast path).
bool server_sampling_is_pure_greedy(const common_params_sampling & sp);

// Helper: sample directly from pre-synchronized read-only host logits into thread-local `scratch`
// without calling `llama_synchronize(ctx)` inside worker threads. Bit-for-bit identical to
// `common_sampler_sample()` when grammar, reasoning_control, and backend sampling are inactive.
llama_token server_sample_logits_direct(
        common_sampler                * smpl,
        const float                   * logits,
        int32_t                         n_vocab,
        bool                            is_pure_greedy,
        std::vector<llama_token_data> & scratch);

// struct for tracking the state of a task (e.g., for streaming)
struct task_result_state {
    // tracking diffs for partial tool calls
    std::vector<common_chat_msg_diff> diffs;
    common_chat_session chat_session; // owns all parsing for this generation
    common_chat_msg chat_msg;
    std::vector<std::string> generated_tool_call_ids;
    bool parser_authoritative = false;
    std::unordered_set<size_t> sent_tool_call_names;

    // for OpenAI Responses and Anthropic streaming API:
    // track output item / content block state across chunks
    bool thinking_block_started = false;
    bool text_block_started = false;

    // transcriptions API: true if a non-space char was sent
    bool asr_text_started = false;

    // for OpenAI Responses streaming API
    bool oai_resp_created = false;
    const std::string oai_resp_id;
    const std::string oai_resp_reasoning_id;
    const std::string oai_resp_message_id;
    std::string oai_resp_fc_id; // function call ID for current args delta

    task_result_state(common_chat_session session = {});

    // parse partial tool calls and update the internal state
    common_chat_msg update_chat_msg(
        const common_chat_input & added,
        bool is_partial,
        std::vector<common_chat_msg_diff> & diffs,
        bool filter_tool_calls = false);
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
    // if set on a parent, the children have their own prompt and only share its first n_tokens_shared tokens
    int32_t n_tokens_shared = 0;

    // used by SERVER_TASK_TYPE_INFERENCE
    task_params   params;
    server_tokens tokens;

    // pre-computed embeddings to prepend before tokenized prompt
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

    // used by SERVER_TASK_TYPE_DECISION
    // where to read the model output of each option, exactly one of the two lists is used
    struct decision {
        std::vector<llama_token> labels;       // logits of these tokens, at the last prompt token
        std::vector<int32_t>     label_groups; // if set, number of labels per output, the output is their max
        std::vector<int32_t>     label_pos;    // if set, prompt position of each output, else the last token
        std::vector<int32_t>     markers;      // embeddings[column] at these prompt positions
        int32_t                  column = 0;
        // if set, embeddings is [q | k], and the output is instead the scaled dot product of q[pointer] and k[marker]
        int32_t                  pointer = -1;
        // if set, the prompt must be the only sequence of its batch
        bool                     no_batching = false;

        // if set, the outputs are the pooled embeddings of the sequence, one score per class
        bool                     pooled = false;

        // first prompt position that is read, -1 if none
        int32_t pos_first() const {
            int32_t pos = pointer;
            for (const int32_t marker : markers) {
                pos = pos < 0 ? marker : std::min(pos, marker);
            }
            for (size_t i = 0; i < span.size(); i++) {
                if (span[i] != 0) {
                    return pos < 0 ? (int32_t) i : std::min(pos, (int32_t) i);
                }
            }
            return pos;
        }

        // joint head: span id of each prompt token, see llama_batch_ext_set_pool_span()
        std::vector<int32_t> span;
        // llama_pool_span_type of span k at index k - 1
        std::vector<int32_t> span_types;

        // one value per prompt token, see llama_batch_ext_set_attn_scope()
        std::vector<int32_t> attn_scope;
    };
    decision decision;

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

    // used by SERVER_TASK_TYPE_TTS
    mtmd_helper::gen_audio::inp tts_inp;

    // used by SERVER_TASK_TYPE_CLS_PREFILL / CLS_UPDATE_DIFF / CLS_EVICT / CLS_COMPOSE
    struct cls_file_item {
        std::string path;
        std::string content;
    };
    struct cls_action_t {
        std::string                context_id;
        std::string                parent_context_id;
        std::vector<cls_file_item> files;
        std::vector<std::string>   deleted_paths;
        std::vector<std::string>   file_context_ids;
        float                      blend_ratio        = 0.15f;
        bool                       is_hybrid_deltanet = false;
        bool                       compact_noise      = false;
        bool                       prime_deltanet     = true;
    };
    cls_action_t cls_action;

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
            case SERVER_TASK_TYPE_DECISION:
                return !decision.markers.empty() || !decision.span.empty() || decision.pooled;
            default:
                return false;
        }
    }

    bool need_logits() const {
        switch (type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
            case SERVER_TASK_TYPE_TRANSCRIBE_RT:
                return true;
            case SERVER_TASK_TYPE_DECISION:
                return !decision.labels.empty();
            default:
                return false;
        }
    }

    bool need_sampling() const {
        switch (type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
            case SERVER_TASK_TYPE_TTS:
            case SERVER_TASK_TYPE_TRANSCRIBE_RT:
                return true;
            default:
                return false;
        }
    }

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

    void apply_chat_session(const common_chat_session & session) {
        if (!session.has_template()) {
            return;
        }

        session.apply_sampling(params.sampling);
        params.chat_format = session.format();
        params.thinking_forced_open = !session.thinking_start_tag().empty() &&
            string_ends_with(session.prompt().str(), session.thinking_start_tag());
        params.antiprompt.insert(params.antiprompt.end(), session.additional_stops().begin(), session.additional_stops().end());
        params.message_spans = tokens.find_message_spans(session.message_delimiters());
    }

    void add_child(int id_parent, int id_child) {
        server_task copy;

        copy.id        = id_child;
        copy.id_parent = id_parent;
        copy.index     = index + child_tasks.size() + 1;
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

    bool is_parent() const {
        return child_tasks.size() > 0;
    }

    bool is_child() const {
        return id_parent != -1;
    }

    // embedding and rerank tasks always process their whole prompt, their state is never reused
    bool is_stateless() const {
        return type == SERVER_TASK_TYPE_EMBEDDING || type == SERVER_TASK_TYPE_RERANK;
    }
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
    virtual server_task_result * clone() const {
        GGML_ABORT("not implemented for this task type");
    }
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
    common_chat_input content;
    llama_tokens tokens;

    bool stream;
    bool include_usage;
    server_slot_stats stats;
    std::string prompt;

    bool truncated;
    int32_t n_decoded;
    int32_t n_prompt_tokens;
    int32_t n_prompt_tokens_cache;
    int32_t n_tokens_cached;
    bool    has_prediction             = false;
    int32_t accepted_prediction_tokens = 0;
    int32_t rejected_prediction_tokens = 0;
    bool     llg_jump_forward_active   = false;
    uint64_t llg_ff_tokens_injected    = 0;
    uint64_t llg_ff_jumps              = 0;
    bool     llg_grammar_cache_hit     = false;
    int32_t  n_batch_slots             = 1;
    double   sampling_ms               = 0.0;
    bool has_new_line;
    std::string stopping_word;
    stop_type stop = STOP_TYPE_NONE;
    llama_confidence_stats confidence;

    // Hybrid-CLS-v3: Dual-Mode DeepConf reasoning compression telemetry
    bool        deepconf_brake_enabled   = false;
    bool        deepconf_brake_triggered = false;
    std::string deepconf_brake_reason;
    int32_t     deepconf_think_tokens    = 0;
    int32_t     deepconf_tokens_saved    = 0;
    int32_t     deepconf_branches_total  = 0;
    int32_t     deepconf_branches_pruned = 0;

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

    json usage_json_oaicompat();

    json to_json_oaicompat();

    json to_json_oaicompat_chat();

    json to_json_oaicompat_chat_stream();

    json to_json_oaicompat_resp();

    json to_json_oaicompat_resp_stream();

    json to_json_oaicompat_asr();

    json to_json_anthropic();

    json to_json_anthropic_stream();
};

struct server_task_result_cmpl_partial : server_task_result {
    common_chat_input content;
    llama_tokens      tokens;

    int32_t n_decoded;
    int32_t n_prompt_tokens;
    int32_t n_prompt_tokens_cache;

    bool post_sampling_probs;
    bool is_progress = false;
    bool is_begin = false; // whether to send 200 status to HTTP client (begin of SSE stream)
                           // ref: https://github.com/ggml-org/llama.cpp/pull/23884
    bool audio_commit_drained = false; // realtime: non-final commit has fully decoded
    completion_token_output prob_output;
    server_slot_stats stats;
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
    bool asr_text_started       = false;

    // for OpenAI Responses API
    bool oai_resp_created = false;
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

    json to_json_oaicompat_asr();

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

// one event of a realtime conversation: text and audio of the response being generated, or its end
struct server_task_result_realtime : server_task_result {
    common_chat_input  content;             // the text with its token
    std::vector<float> audio;               // PCM F32 at the sample rate of mtmd_gen_audio_get_info()
    bool               response_done = false;
    bool               cancelled     = false;
    int32_t            n_decoded     = 0;

    virtual bool is_stop() override {
        return false; // the session ends when the client leaves, the task is cancelled then
    }

    virtual json to_json() override;
};

struct server_task_result_tts : server_task_result {
    std::string audio; // raw bytes for this chunk (WAV or PCM, per request's out_type)
    int32_t     sample_rate = 0;
    bool        final = false; // true for the last chunk of a request

    virtual bool is_stop() override { return final; }

    virtual json to_json() override;
};

struct server_task_result_rerank : server_task_result {
    float score = -1e6;

    int32_t n_tokens;

    virtual json to_json() override;
};

struct server_task_result_decision : server_task_result {
    std::vector<float> scores; // one raw model output per option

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

// used by /metrics API
struct server_task_result_metrics : server_task_result {
    // these are immediate stats, not accumulated (server_metrics is cumulative)
    int n_processing_slots = 0;
    int n_tasks_deferred = 0;

    server_metrics metrics;

    // all zeros when the disk prompt cache is disabled
    server_prompt_cache_disk_stats cache_disk;

    virtual json to_json() override;

    struct metric_item {
        std::string name;
        std::string description;
        double value; // prometheus values are always float64
    };
    std::string to_metrics();
};

// used by /slots API
struct server_task_result_slots : server_task_result {
    int n_idle_slots = 0;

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

struct server_task_result_slot_kv_op : server_task_result {
    json payload;

    virtual json to_json() override {
        return payload;
    }
};

struct server_task_result_control : server_task_result {
    bool        success = false;
    std::string message; // optional detail when success is false

    virtual json to_json() override {
        json out = json { { "success", success } };
        if (!message.empty()) {
            out["message"] = message;
        }
        return out;
    }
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

// used exclusively by router mode
struct server_task_result_router : server_task_result {
    json data;
    virtual json to_json() override { return data; }
    virtual server_task_result * clone() const override {
        return new server_task_result_router(*this);
    }
};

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
