#include "server-context.h"
#include "server-common.h"
#include "server-http.h"
#include "server-spec-escalate.h"
#include "server-task.h"
#include "server-queue.h"

#include "common.h"
#include "llama.h"
#include "log.h"
#include "sampling.h"
#include "speculative.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "clip.h"
#include "s3-model-cache.h"
#include "server-db.h"
#include "gguf.h"
#include "../../src/llama-tp-cmd.h" // tp_ckpt_enabled (prefix reuse under tensor parallelism)

#include <algorithm>
#include <cstddef>
#include <cinttypes>
#include <memory>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>

// fix problem with std::min and std::max
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

using json = nlohmann::ordered_json;

constexpr int HTTP_POLLING_SECONDS = 1;

// Task 23A measurement harness, OFF unless LLAMA_BENCH_ROWS_FILE names a file (read once per process).
// The file holds token streams, one per line, ids separated by spaces (continuations of unrelated prompts). While it is set, the draft of a
// speculative step is NOT the drafter's: it is `n_max` rows taken from the streams (row j of step t = stream j, token t), so one verify batch
// carries 1 + n_max rows whose MoE routing is close to that of independent sequences. The rows are nonsense as text and are rejected and rolled
// back (seq_rm) like any rejected draft, so the generated text is the plain greedy text; only the COST of a multi-row step is measured. The rows
// share one sequence's attention state (window, compressor and indexer entries): the per-sequence context cost of real batching is NOT in it.
// Every step also logs "BENCH_STEP rows=<rows of the previous step> ms=<wall time since the previous step>" (all of update_slots: decode,
// sampling, bookkeeping). Never set in production.
struct server_bench_rows {
    std::vector<std::vector<llama_token>> streams;
    size_t  t       = 0;   // step index into the streams
    int64_t t_prev  = 0;   // time of the previous step (us)
    int     n_prev  = 0;   // rows of the previous step

    static server_bench_rows * get() {
        static std::unique_ptr<server_bench_rows> inst = []() -> std::unique_ptr<server_bench_rows> {
            const char * path = getenv("LLAMA_BENCH_ROWS_FILE");
            if (!path || !*path) {
                return nullptr;
            }
            auto b = std::make_unique<server_bench_rows>();
            std::ifstream f(path);
            std::string line;
            while (std::getline(f, line)) {
                std::istringstream ss(line);
                std::vector<llama_token> s;
                for (long v; ss >> v;) {
                    s.push_back((llama_token) v);
                }
                if (!s.empty()) {
                    b->streams.push_back(std::move(s));
                }
            }
            if (b->streams.empty()) {
                GGML_ABORT("LLAMA_BENCH_ROWS_FILE=%s: no token streams", path);
            }
            SRV_WRN("BENCH ROWS MODE: %zu token streams from %s replace every speculative draft (measurement only)\n", b->streams.size(), path);
            return b;
        }();
        return inst.get();
    }

    // one generating step that will decode `rows` rows: log the previous step
    void step(int rows) {
        const int64_t now = ggml_time_us();
        if (n_prev > 0) {
            SRV_INF("BENCH_STEP rows=%d ms=%.3f\n", n_prev, (now - t_prev) / 1000.0);
        }
        t_prev = now;
        n_prev = rows;
    }

    // n rows for step t: row j from stream j % n_streams, offset by the stream's turn so streams reused for j >= n_streams give other tokens
    llama_tokens draft(int n) {
        llama_tokens d;
        for (int j = 0; j < n; ++j) {
            const auto & s = streams[(size_t) j % streams.size()];
            d.push_back(s[(t + (size_t) j / streams.size() * 7) % s.size()]);
        }
        ++t;
        return d;
    }

    // a request ended: the next step's period would include the idle gap
    void reset() { n_prev = 0; }
};

// state diagram: https://github.com/ggml-org/llama.cpp/pull/9283
enum slot_state {
    SLOT_STATE_IDLE,
    SLOT_STATE_WAIT_OTHER, // after assigning a task, but waiting for parent slot to process prompt
    SLOT_STATE_STARTED,    // after assigning a task and about to process prompt
    SLOT_STATE_PROCESSING_PROMPT,
    SLOT_STATE_DONE_PROMPT,
    SLOT_STATE_GENERATING,
};

enum server_state {
    SERVER_STATE_LOADING_MODEL,  // Server is starting up, model not fully loaded yet
    SERVER_STATE_READY,          // Server is ready and model is loaded
};

struct server_slot {
    int id;

    // TODO: change to unique_ptrs for consistency:
    llama_context * ctx = nullptr;

    // multimodal
    mtmd_context * mctx = nullptr;

    common_speculative * spec = nullptr;
    bool spec_needs_checkpoint = false; // true for recurrent/hybrid models
    int32_t spec_rollback_max  = 0;     // > 0: the memory rolls back up to this many drafts with seq_rm (recurrent snapshot rows)
    void * spec_checkpoint = nullptr;   // recurrent state checkpoint for rollback on draft rejection

    // Cross-precision speculative escalation engine session (--spec-escalate)
    std::unique_ptr<server_spec_escalate_session> spec_escalate;
    bool spec_escalate_active = false;

    // TODO: move members that belong to the task (such as `generated_text`, `has_new_line`) to task_results_state
    //       see https://github.com/ggml-org/llama.cpp/pull/18283#issuecomment-3710175837
    std::unique_ptr<const server_task> task;
    std::unique_ptr<const server_task> task_prev; // used for debugging

    // used to determine the slot that has been used the longest
    int64_t t_last_used = -1;

    // generation props
    int32_t n_ctx       = 0;  // context size per slot
    int32_t n_keep      = 0;
    int32_t n_decoded   = 0;
    int32_t n_remaining = -1;
    int32_t i_batch     = -1;

    int32_t n_prompt_tokens_cache     = 0;
    int32_t n_prompt_tokens_processed = 0;

    size_t last_nl_pos = 0;

    std::string  generated_text;
    llama_tokens generated_tokens;

    // idx of draft tokens in the main batch
    // non-empty if we went to evaluate draft tokens
    // ref: https://github.com/ggml-org/llama.cpp/pull/17808
    std::vector<int32_t> i_batch_dft;

    // ZAYA1.5 Single-Forward self-speculative state + online throughput-adaptive bs=1 <-> SF controller
    llama_tokens zaya_sf_pending_draft;
    int32_t      zaya_sf_n_verify    = 0;
    int32_t      zaya_sf_n_canvas    = 0;
    int32_t      zaya_sf_draft_len   = 0;
    bool         zaya_sf_bs1_step    = false;
    bool         zaya_sf_bypass      = false;
    int32_t      zaya_sf_bypass_rem  = 0;
    int32_t      zaya_sf_cooldown    = 32;
    int32_t      zaya_sf_steps       = 0;
    int32_t      zaya_bs1_steps      = 0;
    double       zaya_sf_ema_tps     = 0.0;
    double       zaya_bs1_ema_tps    = 0.0;

    std::vector<completion_token_output> generated_token_probs;

    bool has_next_token  = true;
    bool has_new_line    = false;
    bool truncated       = false;
    bool embd_inp_done   = false; // embedding_input already decoded

    // ── ONE RECURRENT CLEAR PER TASK, not per prefill chunk ─────────────────
    //
    // Hybrid and recurrent models get their memory fully cleared before a
    // prompt, so stale state from an earlier request cannot contaminate this
    // one. That clear belongs at the START of a prompt. It used to run every
    // time the prefill loop re-entered, which for any prompt that takes more
    // than one pass threw away the chunk just processed and started over,
    // forever: measured on Qwen3.5-35B-A3B (qwen35moe), a 600-word prompt
    // logged 124 repeats of "n_tokens = 165, memory_seq_rm [165, end)" with
    // progress frozen at 0.2437 and never completed.
    bool mem_cleared     = false; // recurrent/hybrid memory cleared for this task
    // tensor parallelism (prefix reuse): the live or just-restored recurrent state is exactly the state after the first n_past tokens of this
    // prompt, so the once-per-task clear is replaced by an attention-only truncation to n_past (see the clear block in update_slots)
    bool mem_keep        = false;

    // deepseek4 multi-sequence (Task 28): when the task was handed to this slot (the prefill order's arrival time and waiting time), and the prompt position at which this
    // slot's state is copied into the shared-prefix pool (0 = no capture planned; the prompt chunk stops there so the memory holds exactly that prefix for one step)
    int64_t t_queued_us     = 0;
    int32_t dsv4_capture_at = 0;

    stop_type stop;

    std::string stopping_word;

    // state
    slot_state state = SLOT_STATE_IDLE;

    server_prompt prompt;

    void prompt_save(server_prompt_cache & prompt_cache) const {
        const size_t cur_size = llama_state_seq_get_size_ext(ctx, id, 0);

        SRV_WRN(" - saving prompt with length %d, total state size = %.3f MiB\n",
                (int) prompt.tokens.size(), cur_size / (1024.0 * 1024.0));

        if (cur_size == 0) {
            // the context refused to serialise its state (deepseek4 under tensor parallelism has no gather / scatter checkpoint): never create a 0-byte entry,
            // prompt_cache.load() would later hand it back as a valid prefix
            SRV_WRN("%s", " - the context returned no state, prompt not cached\n");
            return;
        }

        auto * cur = prompt_cache.alloc(prompt, cur_size);
        if (cur == nullptr) {
            return;
        }

        llama_state_seq_get_data_ext(ctx, cur->data.main.data(), cur_size, id, 0);
    }

    bool prompt_load(server_prompt_cache & prompt_cache, const server_tokens & tokens) {
        bool res = prompt_cache.load(prompt, tokens, ctx, id);
        if (!res) {
            SLT_WRN(*this, "%s", "failed to load prompt from cache\n");
        }

        return res;
    }

    void prompt_clear(bool allow_processing) {
        if (!allow_processing) {
            GGML_ASSERT(!is_processing());
        }

        SLT_INF(*this, "clearing prompt with %zu tokens\n", prompt.tokens.size());

        llama_memory_seq_rm(llama_get_memory(ctx), id, -1, -1);
        prompt.clear();
    }

    std::vector<common_adapter_lora_info> lora;
    int32_t alora_invocation_start = -1;

    // sampling
    json json_schema;

    common_sampler_ptr smpl;

    llama_token  sampled; // in speculative mode, this is the last accepted token
    llama_tokens drafted;

    // stats
    size_t n_sent_text = 0; // number of sent text character

    int64_t t_start_process_prompt;
    int64_t t_start_generation;

    double t_prompt_processing; // ms
    double t_token_generation;  // ms

    std::function<void(int /* id_slot */)> callback_on_release;

    // Speculative decoding stats
    int32_t n_draft_total = 0;      // Total draft tokens generated
    int32_t n_draft_accepted = 0;   // Draft tokens actually accepted

    // Auto-skip: disable drafting when acceptance is too low
    static constexpr int    SPEC_WINDOW_SIZE  = 16;  // rolling window of recent draft rounds
    static constexpr float  SPEC_SKIP_THRESH  = 0.40f; // skip drafting below this acceptance rate
    static constexpr int    SPEC_PROBE_INTERVAL = 128; // re-probe every N tokens when skipped
    static constexpr int    SPEC_WARMUP_ROUNDS = 8;  // min rounds before auto-skip can activate
    int     spec_window_drafted[SPEC_WINDOW_SIZE]  = {};
    int     spec_window_accepted[SPEC_WINDOW_SIZE] = {};
    int     spec_window_idx    = 0;  // circular buffer index
    int     spec_window_count  = 0;  // number of filled entries (up to SPEC_WINDOW_SIZE)
    int     spec_total_rounds  = 0;  // total draft rounds in this generation (for warmup)
    bool    spec_skip_active   = false; // currently skipping drafts
    int     spec_skip_tokens   = 0;  // tokens generated since skip activated (for probe)
    int     spec_skip_total    = 0;  // total tokens generated without drafting (for stats)

    void reset() {
        SLT_DBG(*this, "%s", "\n");

        n_prompt_tokens_cache = 0;

        last_nl_pos    = 0;
        generated_text = "";
        has_new_line   = false;
        truncated      = false;
        embd_inp_done  = false;
        mem_cleared    = false;
        mem_keep       = false;
        dsv4_capture_at = 0;
        stop           = STOP_TYPE_NONE;
        stopping_word  = "";
        n_sent_text    = 0;

        drafted.clear();
        i_batch_dft.clear();
        zaya_sf_pending_draft.clear();
        zaya_sf_n_verify    = 0;
        zaya_sf_n_canvas    = 0;
        zaya_sf_draft_len   = 0;
        zaya_sf_bs1_step    = false;
        zaya_sf_bypass      = false;
        zaya_sf_bypass_rem  = 0;
        zaya_sf_cooldown    = 32;
        zaya_sf_steps       = 0;
        zaya_bs1_steps      = 0;
        zaya_sf_ema_tps     = 0.0;
        zaya_bs1_ema_tps    = 0.0;
        generated_tokens.clear();
        generated_token_probs.clear();

        if (spec_checkpoint) {
            llama_memory_checkpoint_free(spec_checkpoint);
            spec_checkpoint = nullptr;
        }

        json_schema = json();

        // clear speculative decoding stats
        n_draft_total = 0;
        n_draft_accepted = 0;

        // reset auto-skip state
        memset(spec_window_drafted,  0, sizeof(spec_window_drafted));
        memset(spec_window_accepted, 0, sizeof(spec_window_accepted));
        spec_window_idx   = 0;
        spec_window_count = 0;
        spec_total_rounds = 0;
        spec_skip_active  = false;
        spec_skip_tokens  = 0;
        spec_skip_total   = 0;
        spec_escalate_active = false;

        task_prev = std::move(task);
        task.reset();

        llama_set_sampler(ctx, id, nullptr);

        // clear alora start
        alora_invocation_start = -1;
    }

    void init_sampler() const {
        common_sampler_reset(smpl.get());

        if (!task->need_sampling()) {
            return;
        }

        const int64_t t_start = ggml_time_us();

        int n_text = 0;

        for (int i = 0; i < (int) prompt.tokens.size(); i++) {
            const llama_token id = prompt.tokens[i];

            if (id != LLAMA_TOKEN_NULL) {
                common_sampler_accept(smpl.get(), id, false);
                n_text++;
            }
        }

        if (task->params.chat_parser_params.thinking_forced_open) {
            common_sampler_set_in_think(smpl.get(), true);
        }

        SLT_INF(*this, "init sampler, took %0.2f ms, tokens: text = %d, total = %d\n",
                (ggml_time_us() - t_start) / 1000.0, n_text, (int) prompt.tokens.size());
    }

    // if the context does not have a memory module then all embeddings have to be computed within a single ubatch
    // also we cannot split if the pooling would require any past tokens
    bool can_split() const {
        GGML_ASSERT(task);

        return
            !task->need_embd() ||
            (llama_get_memory(ctx) && llama_pooling_type(ctx) == LLAMA_POOLING_TYPE_LAST);
    }

    bool can_batch_with(server_slot & other_slot) const {
        GGML_ASSERT(task);

        return task->type == other_slot.task->type && are_lora_equal(lora, other_slot.lora);
    }

    bool has_budget(const common_params & global_params) {
        GGML_ASSERT(task);

        if (task->params.n_predict == -1 && global_params.n_predict == -1) {
            return true; // limitless
        }

        n_remaining = -1;

        if (task->params.n_predict != -1) {
            n_remaining = task->params.n_predict - n_decoded;
        } else if (global_params.n_predict != -1) {
            n_remaining = global_params.n_predict - n_decoded;
        }

        return n_remaining > 0; // no budget
    }

    bool is_processing() const {
        return state != SLOT_STATE_IDLE;
    }

    bool can_speculate() const {
        return !!spec;
    }

    bool can_spec_escalate() const {
        return !!spec_escalate;
    }

    void add_token(const completion_token_output & token) {
        if (!is_processing()) {
            SLT_WRN(*this, "%s", "slot is not processing\n");
            return;
        }

        generated_token_probs.push_back(token);
    }

    int get_n_draft_max() const {
        GGML_ASSERT(task);

        if (!can_speculate()) {
            return 0;
        }

        // determine the max draft that fits the current slot state
        int n_draft_max = task->params.speculative.n_max;
        if (spec_rollback_max > 0) {
            n_draft_max = std::min(n_draft_max, (int) spec_rollback_max);
        }

        // note: slot.prompt is not yet expanded with the `id` token sampled above
        //       also, need to leave space for 1 extra token to allow context shifts
        n_draft_max = std::min(n_draft_max, n_ctx - prompt.n_tokens() - 2);

        if (n_remaining > 0) {
            n_draft_max = std::min(n_draft_max, n_remaining - 1);
        }

        SLT_DBG(*this, "max possible draft: %d\n", n_draft_max);

        if (n_draft_max < task->params.speculative.n_min) {
            SLT_DBG(*this, "the max possible draft is too small: %d < %d - skipping speculative decoding\n", n_draft_max, task->params.speculative.n_min);
            n_draft_max = 0;
        }

        return n_draft_max;
    }

    void release() {
        if (is_processing()) {
            GGML_ASSERT(task);

            SLT_INF(*this, "stop processing: n_tokens = %d, truncated = %d\n", prompt.n_tokens(), truncated);

            t_last_used        =  ggml_time_us();
            t_token_generation = (ggml_time_us() - t_start_generation) / 1e3;

            if (server_bench_rows * bench = server_bench_rows::get()) {
                bench->reset();
            }

            state = SLOT_STATE_IDLE;

            // do not keep context of the child slots - the parent's context is enough
            if (task->is_child()) {
                prompt_clear(false);
            }

            reset();

            callback_on_release(id);
        }
    }

    result_timings get_timings() const {
        result_timings timings;
        timings.cache_n = n_prompt_tokens_cache;

        timings.prompt_n            = n_prompt_tokens_processed;
        timings.prompt_ms           = t_prompt_processing;
        timings.prompt_per_token_ms = t_prompt_processing / n_prompt_tokens_processed;
        timings.prompt_per_second   = 1e3 / t_prompt_processing * n_prompt_tokens_processed;

        timings.predicted_n            = n_decoded;
        timings.predicted_ms           = t_token_generation;
        timings.predicted_per_token_ms = t_token_generation / n_decoded;
        timings.predicted_per_second   = 1e3 / t_token_generation * n_decoded;

        // Add speculative metrics
        if (n_draft_total > 0 || spec_skip_total > 0) {
            timings.draft_n          = n_draft_total;
            timings.draft_n_accepted = n_draft_accepted;
            timings.draft_n_skipped  = spec_skip_total;
        }

        if (spec_escalate && spec_escalate->stats().verify_calls > 0) {
            timings.spec_escalate = spec_escalate->stats_json();
        }

        return timings;
    }

    size_t find_stopping_strings(const std::string & text, const size_t last_token_size, bool is_full_stop) {
        GGML_ASSERT(task);

        size_t stop_pos = std::string::npos;

        for (const std::string & word : task->params.antiprompt) {
            size_t pos;

            if (is_full_stop) {
                const size_t tmp      = word.size() + last_token_size;
                const size_t from_pos = text.size() > tmp ? text.size() - tmp : 0;

                pos = text.find(word, from_pos);
            } else {
                // otherwise, partial stop
                pos = string_find_partial_stop(text, word);
            }

            if (pos != std::string::npos && (stop_pos == std::string::npos || pos < stop_pos)) {
                if (is_full_stop) {
                    stop           = STOP_TYPE_WORD;
                    stopping_word  = word;
                    has_next_token = false;
                }
                stop_pos = pos;
            }
        }

        return stop_pos;
    }

    void print_timings() const {
        const double t_prompt        =       t_prompt_processing / n_prompt_tokens_processed;
        const double n_prompt_second = 1e3 / t_prompt_processing * n_prompt_tokens_processed;

        const double t_gen        =       t_token_generation / n_decoded;
        const double n_gen_second = 1e3 / t_token_generation * n_decoded;

        SLT_INF(*this,
                "\n"
                "prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n"
                "       eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n"
                "      total time = %10.2f ms / %5d tokens\n",
                t_prompt_processing, n_prompt_tokens_processed, t_prompt, n_prompt_second,
                t_token_generation, n_decoded, t_gen, n_gen_second,
                t_prompt_processing + t_token_generation, n_prompt_tokens_processed + n_decoded);

        if (n_draft_total > 0) {
            const float draft_ratio = (float) n_draft_accepted / n_draft_total;
            SLT_CNT(*this,
                    "draft acceptance rate = %0.5f (%5d accepted / %5d generated)\n",
                    draft_ratio, n_draft_accepted, n_draft_total
            );
        }

        common_speculative_print_stats(spec);

        if (spec_escalate && spec_escalate->stats().verify_calls > 0) {
            const auto & st = spec_escalate->stats();
            SLT_CNT(*this,
                    "spec-escalate: verify_calls = %llu, accept_rate = %.4f, mean_tok/verify = %.2f, depth = %d, divergences = %llu (rescued = %llu), speedup_est = %.2fx\n",
                    (unsigned long long) st.verify_calls,
                    st.acceptance_rate,
                    st.mean_accepted_per_verify,
                    st.current_draft_depth,
                    (unsigned long long) st.divergence_events,
                    (unsigned long long) st.tree_rescued_divergences,
                    st.effective_speedup_est);
        }
    }

    json to_json(bool only_metrics = false) const {
        json res;

        res = {
            {"id",            id},
            {"n_ctx",         n_ctx},
            {"speculative",   can_speculate() || can_spec_escalate()},
            {"spec_escalate", can_spec_escalate()},
            {"is_processing", is_processing()},
        };

        if (ctx != nullptr) {
            char dynaexq_buf[512] = {};
            if (llama_model_dynaexq_stats_json(llama_get_model(ctx), dynaexq_buf, sizeof(dynaexq_buf))) {
                res["dynaexq"] = json::parse(dynaexq_buf, nullptr, false);
            }
        }

        const auto & ptask = task ? task : task_prev;

        if (ptask) {
            res["id_task"] = ptask->id;
            res["params"] = ptask->params.to_json(only_metrics);
            res["next_token"] = {
                {
                    {"has_next_token", has_next_token},
                    {"has_new_line",   has_new_line},
                    {"n_remain",       n_remaining},
                    {"n_decoded",      n_decoded},
                }
            };

            if (!only_metrics) {
                res["prompt"] = ptask->tokens.detokenize(ctx, true);
                res["generated"] = generated_text;
            }
        }

        return res;
    }

    // false: the memory could not copy the sequence (the child must not run on an empty state)
    bool copy_state_to(server_slot & other, bool tp) const {
        GGML_ASSERT(state == SLOT_STATE_DONE_PROMPT);

        llama_memory_t mem = llama_get_memory(ctx);
        llama_memory_seq_rm(mem, other.id, -1, -1);
        if (tp) {
            // tensor parallelism refuses seq_cp (a rank-0-only change); the whole-sequence copy is MEM_SEQ_CP_PREFIX: every rank copies its own
            // shard locally (qwen4exp's hybrid memory and deepseek4 implement it; a memory that refuses it fails the child instead)
            if (!llama_memory_seq_cp_prefix(mem, id, other.id, llama_memory_seq_pos_max(mem, id) + 1)) {
                return false;
            }
        } else {
            llama_memory_seq_cp(mem, id, other.id, -1, -1);
        }

        other.n_decoded   = n_decoded;
        other.n_remaining = n_remaining;
        other.i_batch     = i_batch;

        other.t_start_process_prompt    = t_start_process_prompt;
        other.t_prompt_processing       = t_prompt_processing;
        other.n_prompt_tokens_cache     = n_prompt_tokens_cache;
        other.n_prompt_tokens_processed = n_prompt_tokens_processed;

        other.prompt = prompt.clone();
        other.init_sampler();
        return true;
    }
};



//
// server_metrics
//

struct server_metrics {
    int64_t t_start = 0;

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

    void init() {
        t_start = ggml_time_us();
    }

    void on_prompt_eval(const server_slot & slot) {
        n_prompt_tokens_processed_total += slot.n_prompt_tokens_processed;
        n_prompt_tokens_processed       += slot.n_prompt_tokens_processed;
        t_prompt_processing             += slot.t_prompt_processing;
        t_prompt_processing_total       += slot.t_prompt_processing;

        n_tokens_max = std::max(n_tokens_max, (uint64_t) slot.prompt.n_tokens());
    }

    void on_prediction(const server_slot & slot) {
        n_tokens_predicted_total   += slot.n_decoded;
        n_tokens_predicted         += slot.n_decoded;
        t_tokens_generation        += slot.t_token_generation;
        t_tokens_generation_total  += slot.t_token_generation;
    }

    void on_decoded(const std::vector<server_slot> & slots) {
        n_decode_total++;
        for (const auto & slot : slots) {
            if (slot.is_processing()) {
                n_busy_slots_total++;
            }
            n_tokens_max = std::max(n_tokens_max, (uint64_t) slot.prompt.n_tokens());
        }
    }

    void reset_bucket() {
        n_prompt_tokens_processed = 0;
        t_prompt_processing       = 0;
        n_tokens_predicted        = 0;
        t_tokens_generation       = 0;
    }
};


//
// server_context_impl (private implementation)
//

struct server_context_impl {
    friend struct server_context;

public:
    // only use these pointers outside of this class:
    //  - when not in sleeping state
    //  - and, with thread-safe APIs (e.g., tokenizer calls)
    llama_model * model = nullptr;
    mtmd_context * mctx = nullptr;
    const llama_vocab * vocab = nullptr;

    server_queue    queue_tasks;
    server_response queue_results;

    // note: chat_params must not be refreshed upon existing sleeping state
    server_chat_params chat_params;

    ~server_context_impl() {
        if (!sleeping) {
            // destroy() is already called when entering sleeping state
            // we don't call it again here to avoid double free
            destroy();
        }
    }

private:
    // note: accessing these fields outside of this class is not thread-safe
    // use server_context methods instead

    common_params params_base;

    // note: keep these alive - they determine the lifetime of the model, context, etc.
    common_init_result_ptr llama_init;

    llama_context * ctx = nullptr;

    llama_batch batch {};

    llama_model_ptr model_dft;
    std::vector<llama_adapter_lora_ptr> lora_dft; // LoRA adapters for draft model

    // Shared JSONL divergence logger for --spec-escalate-divergence-log
    std::shared_ptr<server_spec_divergence_logger> spec_escalate_div_logger;

    // dynamically loaded LoRA adapters (loaded at runtime via POST /lora-adapters)
    std::vector<llama_adapter_lora_ptr> dynamic_lora_ptrs;

    bool add_bos_token  = true;

    // deepseek4 (Task 14): position-addressed memory whose rings only roll back by R, so prefix reuse is "live state when the divergence is within R of the
    // end of what the memory holds, else the newest state checkpoint at or before the divergence, else a full reprocess". LLAMA_DSV4_PREFIX_REUSE=0 turns the
    // whole feature off (the Task 13 behaviour: a refused truncation clears the memory and the prompt is reprocessed); LLAMA_DSV4_CKPT_STRIDE=N sets the
    // minimum distance in tokens between the checkpoints taken while a long prompt is prefilled (default 2048, 0 = only the end-of-prompt checkpoint).
    bool    dsv4_reuse  = false;
    int32_t dsv4_stride = 2048;
    // deepseek4 with several slots: every step decodes ONE row per generating slot
    // (all of them in one DECODE, the batched attention core), and at most one prompt chunk of ONE slot, as its own llama_decode call after the decode rows (prefill
    // and decode rows never share a ubatch). While any slot generates, the chunk is capped at dsv4_prefill_chunk tokens (LLAMA_DSV4_PREFILL_CHUNK, default 256), so a
    // long prompt stalls the generating slots by one chunk per step, never by its whole prefill. Speculative rows are drafted only while at most dsv4_spec_max_active slots
    // generate (LLAMA_DSV4_SPEC_MAX_ACTIVE, default 1). A slot whose logits are non-finite is aborted alone (error to its client, slot cleared).
    bool    dsv4_ms = false;
    // a hybrid or recurrent model (qwen3next, qwen35, qwen35moe, qwen4exp, mamba, rwkv, jamba, ...) with several slots: a slot that starts a prompt resets
    // ITS sequence only. The hybrid start of a prompt used to clear the whole memory (one slot's recurrent state is zeroed by clearing everything), which
    // wipes every other slot's KV cells and recurrent state in the middle of its generation. A freed recurrent cell is zeroed by the graph (rs_z) when a
    // sequence takes it again (test_hybrid_multiseq.py, test-qwen4exp-multiseq). One slot keeps the full clear.
    bool    hyb_per_slot_reset = false;
    bool    q4x_prefix_reuse   = false; // single-process qwen4exp: keep the recurrent state restored from a checkpoint (mem_keep), as under TP
    int32_t dsv4_prefill_chunk = 256;
    int32_t dsv4_spec_max_active = 1;
    // Task 27: while slots generate, a waiting prompt gets ONE chunk per dsv4_decode_per_chunk steps (LLAMA_DSV4_DECODE_PER_CHUNK, default 1 = a chunk every step;
    // measured: a 128-token chunk costs about 1.4 s, so with 16 generating slots a chunk every step leaves each of them 0.7 tokens/s while any prompt is prefilled).
    int32_t dsv4_decode_per_chunk = 1;
    int32_t dsv4_chunk_phase = 0;       // steps since the last chunk while slots generated
    bool    dsv4_spec_paused = false;   // last step's state of the speculation gate (logged on change)
    // Task 28, prefill order among the slots that have a prompt to process (one prompt chunk per step, see dsv4_ms): LLAMA_DSV4_PREFILL_ORDER = srpt (default:
    // the smallest  remaining prompt tokens - dsv4_aging x seconds waited  first) or fifo (the order the tasks reached their slots). The aging term bounds the wait of a
    // long prompt: it outranks a fresh prompt of r tokens after (R - r) / dsv4_aging seconds (R = its remaining tokens; a 4k prompt after about 20 min at the default).
    // LLAMA_DSV4_PREFILL_AGING sets it (tokens per second, default 3). Open-loop multi-slot soak simulation (,
    // 4 decode rounds per chunk): short-prompt TTFT p90 10.6 s at 3, 36 s at 10, 459 s at 85 (= the prefill rate, which ages every prompt of an overloaded queue into
    // fifo); longest long-prompt TTFT 1689 s at 3 (919 s at 85; 3027 s for the slot order before this change). Closed loop (16 workers): short p90 8 s at 3, 245 s at 10.
    bool    dsv4_srpt  = true;
    double  dsv4_aging = 3.0;
    // Task 28, the shared-prefix pool (design doc section 2.8): memory sequences n_parallel .. n_parallel + P - 1 that no request is ever served from. When a new prompt
    // shares at least dsv4_pool_min tokens with another slot's prompt (or a pool entry), its prefill stops at the largest multiple of dsv4_pool_align (128: a whole
    // ratio-128 block, so also whole ratio-4 blocks) not above the shared part and its state is copied into a pool sequence (llama_memory_seq_cp_prefix: every rank
    // copies its own replicated state, nothing crosses the network). A later prompt that starts with a pool entry's tokens gets that state copied into its slot and
    // prefills only the rest. LRU eviction among the P entries. LLAMA_DSV4_PREFIX_POOL = P (default 2 with several slots; 0 = off; each pool sequence costs one
    // slot's memory: 0.43 GiB per rank at 30k positions), LLAMA_DSV4_PREFIX_MIN (default 512), LLAMA_DSV4_PREFIX_ALIGN (default 128).
    struct dsv4_pool_entry {
        int32_t                       seq = -1;   // its memory sequence
        std::vector<llama_token> tokens;     // the prefix it holds (empty = free)
        int64_t                       t_used = 0;
    };
    std::vector<dsv4_pool_entry> dsv4_pool;
    int32_t dsv4_pool_min   = 512;
    int32_t dsv4_pool_align = 128;
    int64_t dsv4_pool_hits = 0, dsv4_pool_tokens_saved = 0, dsv4_pool_captures = 0;

    int32_t n_ctx; // total context for all clients / slots

    // slots / clients
    std::vector<server_slot> slots;

    int slots_debug = 0;

    std::unique_ptr<server_prompt_cache> prompt_cache;

    server_metrics metrics;

    json json_webui_settings = json::object();

    // Necessary similarity of prompt for slot selection
    float slot_prompt_similarity = 0.0f;

    std::string model_name; // name of the loaded model, to be used by API

    bool sleeping = false;

    // training mode — when true, inference slot processing is blocked
    std::atomic<bool> training_mode{false};

    void destroy() {
        // Free per-slot speculative contexts before releasing main/draft models
        for (server_slot & slot : slots) {
            common_speculative_free(slot.spec);
            slot.spec = nullptr;
            slot.spec_escalate.reset();
        }
        spec_escalate_div_logger.reset();

        llama_init.reset();
        ctx = nullptr;
        model = nullptr;

        mtmd_free(mctx);
        mctx = nullptr;

        llama_batch_free(batch);
    }

    void handle_sleeping_state(bool new_state) {
        GGML_ASSERT(sleeping != new_state);
        if (new_state) {
            SRV_INF("%s", "server is entering sleeping state\n");
            destroy();
        } else {
            SRV_INF("%s", "server is exiting sleeping state\n");
            if (!load_model(params_base)) {
                GGML_ABORT("failed to reload model after sleeping");
            }
        }
        sleeping = new_state;
    }

    // load the model and initialize llama_context
    // this may also be called to resume from sleeping state
    bool load_model(const common_params & params) {
        bool is_resume = sleeping;

        SRV_INF("loading model '%s'\n", params.model.path.c_str());

        params_base = params;

        // Resolve S3 model paths through cache
        if (!params_base.s3.endpoint.empty() && params_base.model.path.size() > 5 &&
            params_base.model.path.compare(0, 5, "s3://") == 0) {
            try {
                s3_config s3cfg;
                s3cfg.endpoint   = params_base.s3.endpoint;
                s3cfg.region     = params_base.s3.region;
                s3cfg.bucket     = params_base.s3.bucket;
                s3cfg.access_key = params_base.s3.access_key;
                s3cfg.secret_key = params_base.s3.secret_key;
                s3cfg.key_prefix = params_base.s3.key_prefix;

                s3_cache_config cache_cfg;
                cache_cfg.cache_dir       = params_base.s3.cache_dir;
                cache_cfg.max_cache_bytes  = params_base.s3.cache_max_bytes;

                s3_model_cache cache(s3cfg, cache_cfg);
                params_base.model.path = cache.resolve(params_base.model.path);
                SRV_INF("resolved S3 model to local path: '%s'\n", params_base.model.path.c_str());
            } catch (const std::exception & e) {
                SRV_ERR("failed to resolve S3 model path '%s': %s\n",
                        params_base.model.path.c_str(), e.what());
                return false;
            }
        }

        // Free the old model before loading the new one to avoid having
        // both in GPU memory simultaneously (which can cause OOM)
        llama_init.reset();
        model = nullptr;
        ctx   = nullptr;

        params_base.n_seq_pool = dsv4_pool_size_for(params_base);
        if (params_base.n_seq_pool > 0) {
            SRV_INF("deepseek4 prefix pool: %d memory sequences beyond the %d slots (each with a slot's context)\n", params_base.n_seq_pool, params_base.n_parallel);
        }

        llama_init = common_init_from_params(params_base);

        model = llama_init->model();
        ctx   = llama_init->context();

        if (model == nullptr) {
            SRV_ERR("failed to load model, '%s'\n", params_base.model.path.c_str());
            return false;
        }

        vocab = llama_model_get_vocab(model);

        n_ctx = llama_n_ctx(ctx);

        add_bos_token = llama_vocab_get_add_bos(vocab);

        if (params_base.speculative.has_dft()) {
            SRV_INF("loading draft model '%s'\n", params_base.speculative.mparams_dft.path.c_str());

            const auto & params_spec = params_base.speculative;

            auto params_dft = params_base;

            params_dft.n_parallel   = 1;
            params_dft.n_seq_pool   = 0;
            params_dft.n_ctx        = params_spec.n_ctx == 0 ? llama_n_ctx_seq(ctx) : params_spec.n_ctx;
            params_dft.n_batch      = llama_n_ctx_seq(ctx);
            if (params_spec.type == COMMON_SPECULATIVE_TYPE_MTP) {
                // The MTP head only decodes catch-up rows: the verify batch of the previous draft (<= n_max + 1 rows), and when the lag is longer
                // than n_ubatch it resets to one row (common_speculative_state_mtp_head). A 512-row ubatch bought nothing but memory: at
                // n_ctx 65536 the head's DSA attention scores are [n_kv, n_ubatch, 64] F32 = 8.6 GB. LLAMA_MTP_DRAFT_UBATCH overrides.
                uint32_t cap = (uint32_t) std::max(8, params_spec.n_max + 2);
                if (const char * e = getenv("LLAMA_MTP_DRAFT_UBATCH")) {
                    if (atoi(e) > 0) {
                        cap = (uint32_t) atoi(e);
                    }
                }
                params_dft.n_ubatch = std::min<int32_t>(params_base.n_ubatch, (int32_t) cap);
                params_dft.n_batch  = params_dft.n_ubatch;
                SRV_INF("MTP draft context: n_batch = n_ubatch = %d (target n_ubatch %d)\n", (int) params_dft.n_ubatch, (int) params_base.n_ubatch);
            }
            params_dft.devices      = params_spec.devices;
            params_dft.model        = params_spec.mparams_dft;
            params_dft.n_gpu_layers = params_spec.n_gpu_layers;
            params_dft.cache_type_k = params_spec.cache_type_k;
            params_dft.cache_type_v = params_spec.cache_type_v;

            if (params_spec.cpuparams.n_threads > 0) {
                params_dft.cpuparams.n_threads       = params_spec.cpuparams.n_threads;
                params_dft.cpuparams_batch.n_threads = params_spec.cpuparams_batch.n_threads;
            }

            params_dft.tensor_buft_overrides = params_spec.tensor_buft_overrides;

            auto mparams_dft = common_model_params_to_llama(params_dft);

            model_dft.reset(llama_model_load_from_file(params_dft.model.path.c_str(), mparams_dft));
            if (model_dft == nullptr) {
                SRV_ERR("failed to load draft model, '%s'\n", params_dft.model.path.c_str());
                return false;
            }

            params_base.speculative.model_dft = model_dft.get();
            params_base.speculative.cparams_dft = common_context_params_to_llama(params_dft);

            // Load LoRA adapters for draft model
            for (auto & la : params_base.speculative.lora_adapters_dft) {
                llama_adapter_lora * lora = llama_adapter_lora_init(model_dft.get(), la.path.c_str());
                if (lora == nullptr) {
                    SRV_ERR("failed to load draft LoRA adapter '%s'\n", la.path.c_str());
                    return false;
                }
                la.ptr = lora;
                lora_dft.emplace_back(lora);
                SRV_INF("loaded draft LoRA adapter '%s'\n", la.path.c_str());
            }
        }

        std::string & mmproj_path = params_base.mmproj.path;
        if (!mmproj_path.empty()) {
            if (!is_resume) {
                mtmd_helper_log_set(common_log_default_callback, nullptr);
            }

            mtmd_context_params mparams = mtmd_context_params_default();

            mparams.use_gpu          = params_base.mmproj_use_gpu;
            mparams.print_timings    = false;
            mparams.n_threads        = params_base.cpuparams.n_threads;
            mparams.flash_attn_type  = params_base.flash_attn_type;
            mparams.warmup           = params_base.warmup;
            mparams.image_min_tokens = params_base.image_min_tokens;
            mparams.image_max_tokens = params_base.image_max_tokens;

            mctx = mtmd_init_from_file(mmproj_path.c_str(), model, mparams);
            if (mctx == nullptr) {
                SRV_ERR("failed to load multimodal model, '%s'\n", mmproj_path.c_str());
                return false;
            }
            SRV_INF("loaded multimodal model, '%s'\n", mmproj_path.c_str());

            // Load vision LoRA adapter if specified
            if (!params_base.vision_lora.empty()) {
                struct clip_ctx * clip = mtmd_get_clip_ctx_v(mctx);
                if (!clip) {
                    SRV_ERR("failed to get clip context for vision LoRA%s\n", "");
                    return false;
                }
                if (!clip_adapter_lora_load(clip, params_base.vision_lora.c_str(), 1.0f)) {
                    SRV_ERR("failed to load vision LoRA: %s\n", params_base.vision_lora.c_str());
                    return false;
                }
                SRV_INF("loaded vision LoRA: %s\n", params_base.vision_lora.c_str());
            }

            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by multimodal, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by multimodal, it will be disabled");
            }

            if (params_base.speculative.type != COMMON_SPECULATIVE_TYPE_NONE) {
                params_base.speculative.type =  COMMON_SPECULATIVE_TYPE_NONE;
                SRV_WRN("%s\n", "speculative decoding is not supported by multimodal, it will be disabled");
            }
        }

        if (!llama_memory_can_shift(llama_get_memory(ctx))) {
            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by this context, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by this context, it will be disabled");
            }
        }

        // Necessary similarity of prompt for slot selection
        slot_prompt_similarity = params_base.slot_prompt_similarity;

        // setup slots
        SRV_INF("initializing slots, n_slots = %d\n", params_base.n_parallel);

        const int n_ctx_train = llama_model_n_ctx_train(model);

        int n_ctx_slot = llama_n_ctx_seq(ctx);
        if (n_ctx_slot > n_ctx_train) {
            SRV_WRN("the slot context (%d) exceeds the training context of the model (%d) - capping\n", n_ctx_slot, n_ctx_train);
            n_ctx_slot = n_ctx_train;
        }

        slots.clear();

        // Skip the speculative decoding compatibility check (common_speculative_is_compat) — it runs a full decode pass
        // (16K+ graph nodes) on CPU during startup, which takes 10+ minutes for 27B+ hybrid models. Speculation is set up only
        // when --spec-type is explicitly given; the rollback path is chosen per slot below.
        // A bare --model-draft does NOT enable speculation: main hard-disables it (1237a9fb75) and production host_vars
        // set model-draft (Qwen3-30B-A3B + Qwen3-0.6B) without ever having exercised draft speculation. The draft model
        // is still loaded above, exactly as on main.
        const bool can_spec = params_base.speculative.type != COMMON_SPECULATIVE_TYPE_NONE;
        SRV_INF("%s", "speculative decoding check skipped for faster startup\n");

        // Configure cross-precision speculative escalation (--spec-escalate)
        bool can_spec_escalate = params_base.spec_escalate.enabled;
        const bool spec_escalate_remote = !params_base.spec_escalate.verifier_url.empty();
        if (can_spec_escalate) {
            if (mctx != nullptr) {
                SRV_WRN("%s\n", "speculative escalation is not supported with multimodal; disabling");
                can_spec_escalate = false;
            } else if (!spec_escalate_remote && model_dft == nullptr) {
                SRV_WRN("%s\n", "--spec-escalate enabled without --spec-escalate-verifier-url or --model-draft; disabling");
                can_spec_escalate = false;
            } else if (!spec_escalate_remote && model_dft != nullptr) {
                const int32_t v_main = llama_vocab_n_tokens(vocab);
                const int32_t v_dft  = llama_vocab_n_tokens(llama_model_get_vocab(model_dft.get()));
                if (v_main != v_dft) {
                    SRV_WRN("speculative escalation vocab mismatch (main=%d vs draft=%d); disabling\n", v_main, v_dft);
                    can_spec_escalate = false;
                }
            }
        }
        spec_escalate_div_logger.reset();
        if (can_spec_escalate && !params_base.spec_escalate.divergence_log.empty()) {
            spec_escalate_div_logger = std::make_shared<server_spec_divergence_logger>(params_base.spec_escalate.divergence_log);
            SRV_INF("speculative escalation divergence JSONL log: '%s'\n", params_base.spec_escalate.divergence_log.c_str());
        }

        // initialize slots
        for (int i = 0; i < params_base.n_parallel; i++) {
            server_slot slot;

            slot.id    = i;
            slot.ctx   = ctx;
            slot.n_ctx = n_ctx_slot;

            slot.mctx                   = mctx;
            slot.prompt.tokens.has_mtmd = mctx != nullptr;

            // try cross-precision speculative escalation first (supersedes legacy slot.spec when enabled)
            if (can_spec_escalate) {
                server_spec_escalate_session_config scfg;
                scfg.n_vocab             = llama_vocab_n_tokens(vocab);
                scfg.beam_width          = params_base.spec_escalate.branch;
                scfg.max_tree_nodes      = params_base.spec_escalate.max_nodes;
                scfg.depth_min           = params_base.spec_escalate.depth_min;
                scfg.depth_max           = params_base.spec_escalate.depth_max;
                scfg.depth_init          = params_base.spec_escalate.depth_init;
                scfg.enable_aimd         = true;
                scfg.auto_measure_alpha  = true;
                scfg.latency_ratio_alpha = spec_escalate_remote ? 16.0 : 8.0;
                scfg.verifier_url        = params_base.spec_escalate.verifier_url;
                scfg.verifier_api_key    = params_base.spec_escalate.verifier_api_key;
                scfg.verifier_top_k      = params_base.spec_escalate.verifier_top_k;
                scfg.verifier_timeout_ms = params_base.spec_escalate.verifier_timeout_ms;
                scfg.slot_id             = slot.id;
                scfg.model_name          = model_name;
                scfg.divergence_logger   = spec_escalate_div_logger;

                if (spec_escalate_remote) {
                    slot.spec_escalate = server_spec_escalate_session::create_remote(scfg, slot.ctx, slot.id);
                    if (slot.spec_escalate) {
                        SLT_INF(slot, "speculative escalation initialized (remote verifier = '%s', depth=[%d..%d], init=%d, branch=%d, max_nodes=%d)\n",
                                scfg.verifier_url.c_str(), scfg.depth_min, scfg.depth_max, scfg.depth_init, scfg.beam_width, scfg.max_tree_nodes);
                    } else {
                        SLT_ERR(slot, "failed to initialize remote speculative escalation session (verifier_url = '%s')\n",
                                scfg.verifier_url.c_str());
                    }
                } else {
                    llama_context * ctx_dft = llama_init_from_model(model_dft.get(), params_base.speculative.cparams_dft);
                    if (ctx_dft != nullptr) {
                        for (const auto & la : params_base.speculative.lora_adapters_dft) {
                            if (la.ptr) {
                                llama_set_adapter_lora(ctx_dft, la.ptr, la.scale);
                            }
                        }
                        slot.spec_escalate = server_spec_escalate_session::create_local(
                                scfg, ctx_dft, /*owns_draft_ctx=*/ true, /*draft_seq_id=*/ 0, slot.ctx, slot.id);
                        if (slot.spec_escalate) {
                            SLT_INF(slot, "speculative escalation initialized (local dual-context, depth=[%d..%d], init=%d, branch=%d, max_nodes=%d)\n",
                                    scfg.depth_min, scfg.depth_max, scfg.depth_init, scfg.beam_width, scfg.max_tree_nodes);
                        }
                    } else {
                        SLT_ERR(slot, "%s\n", "failed to create draft context for speculative escalation");
                    }
                }
            }

            // try speculative decoding
            if (can_spec && !slot.spec_escalate) {
                slot.spec = common_speculative_init(params_base.speculative, slot.ctx, slot.id);
                if (slot.spec) {
                    if (mctx) {
                        SRV_ERR("%s\n", "speculative decoding is not supported with multimodal");
                        return false;
                    }
                    // recurrent memory with snapshot rows (glm-dsa, n_spec_rollback): seq_rm rolls the drafts back directly
                    slot.spec_rollback_max = llama_memory_spec_rollback_max(llama_get_memory(slot.ctx));
                    slot.spec_needs_checkpoint = slot.spec_rollback_max == 0 && llama_memory_supports_checkpoint(
                            llama_get_memory(slot.ctx));
                    if (slot.spec_needs_checkpoint && params_base.tp_enabled()) {
                        // checkpoint save / restore are refused under tensor parallelism (rank-0-only state change). qwen4exp has no snapshot rows yet
                        SRV_ERR("%s\n", "speculative decoding needs checkpoint rollback for this model, which tensor parallelism does not support (qwen4exp MTP: single process only)");
                        return false;
                    }
                    if (slot.spec_needs_checkpoint) {
                        SLT_INF(slot, "%s", "speculative decoding with checkpoint-based rollback\n");
                    } else if (slot.spec_rollback_max > 0) {
                        SLT_INF(slot, "speculative decoding with snapshot rollback (drafts <= %d)\n", slot.spec_rollback_max);
                    }
                    SLT_INF(slot, "%s", "speculative decoding context initialized\n");
                } else {
                    SLT_INF(slot, "%s", "speculative decoding context not initialized\n");
                }
            }

            SLT_INF(slot, "new slot, n_ctx = %d\n", slot.n_ctx);

            slot.callback_on_release = [this](int id_slot) {
                queue_tasks.pop_deferred_task(id_slot);
            };

            slot.reset();

            slots.push_back(std::move(slot));
        }

        {
            const char * LLAMA_SERVER_SLOTS_DEBUG = getenv("LLAMA_SERVER_SLOTS_DEBUG");
            slots_debug = LLAMA_SERVER_SLOTS_DEBUG ? atoi(LLAMA_SERVER_SLOTS_DEBUG) : 0;

            if (slots_debug) {
                SRV_WRN("slots debug = %d\n", slots_debug);
            }
        }

        // the update_slots() logic will always submit a maximum of n_batch or n_parallel tokens
        // note that n_batch can be > n_ctx (e.g. for non-causal attention models such as BERT where the KV cache is not used)
        {
            const int32_t n_batch = llama_n_batch(ctx);
            batch = llama_batch_init(std::max(n_batch, params_base.n_parallel), 0, 1);
        }

        if (params_base.cache_ram_mib != 0) {
            if (params_base.cache_ram_mib < 0) {
                SRV_WRN("prompt cache is enabled, size limit: %s\n", "no limit");
            } else {
                SRV_WRN("prompt cache is enabled, size limit: %d MiB\n", params_base.cache_ram_mib);
            }
            SRV_WRN("%s", "use `--cache-ram 0` to disable the prompt cache\n");

            prompt_cache = std::make_unique<server_prompt_cache>(params_base.cache_ram_mib, n_ctx);
        } else {
            SRV_WRN("%s", "prompt cache is disabled - use `--cache-ram N` to enable it\n");
        }
        SRV_WRN("%s", "for more info see https://github.com/ggml-org/llama.cpp/pull/16391\n");

        if (!params_base.model_alias.empty()) {
            // user explicitly specified model name
            model_name = params_base.model_alias;
        } else if (!params_base.model.name.empty()) {
            // use model name in registry format (for models in cache)
            model_name = params_base.model.name;
        } else {
            // fallback: derive model name from file name
            auto model_path = std::filesystem::path(params_base.model.path);
            model_name = model_path.filename().string();
        }

        if (!is_resume) {
            return init();
        }

        return true;
    }

    // unlike load_model(), this is only called once during initialization
    bool init() {
        GGML_ASSERT(ctx != nullptr);
        GGML_ASSERT(model != nullptr);
        GGML_ASSERT(!sleeping);

        // wiring up server queues
        queue_tasks.on_new_task([this](server_task && task) {
            process_single_task(std::move(task));
        });
        queue_tasks.on_update_slots([this]() {
            update_slots();
        });
        queue_tasks.on_sleeping_state([this](bool sleeping) {
            handle_sleeping_state(sleeping);
        });

        metrics.init();

        // populate webui settings
        {
            if (!params_base.webui_config_json.empty()) {
                try {
                    json_webui_settings = json::parse(params_base.webui_config_json);
                } catch (const std::exception & e) {
                    SRV_ERR("%s: failed to parse webui config: %s\n", __func__, e.what());
                    return false;
                }
            }
        }

        // populate chat template params
        {
            common_chat_templates_ptr chat_templates;

            try {
                chat_templates = common_chat_templates_init(model, params_base.chat_template);

                LOG_INF("%s: chat template, example_format: '%s'\n", __func__,
                    common_chat_format_example(chat_templates.get(), params_base.use_jinja, params_base.default_template_kwargs).c_str());

            } catch (const std::exception & e) {
                SRV_ERR("%s: chat template parsing error: %s\n", __func__, e.what());
                SRV_ERR("%s: please consider disabling jinja via --no-jinja, or use a custom chat template via --chat-template\n", __func__);
                SRV_ERR("%s: for example: --no-jinja --chat-template chatml\n", __func__);
                return false;
            }

            // thinking is enabled if:
            // 1. It's not explicitly disabled (reasoning_budget == 0)
            // 2. The chat template supports it
            const bool enable_thinking = params_base.use_jinja && params_base.reasoning_budget != 0 && common_chat_templates_support_enable_thinking(chat_templates.get());
            SRV_INF("%s: chat template, thinking = %d\n", __func__, enable_thinking);

            chat_params = {
                /* use_jinja             */ params_base.use_jinja,
                /* prefill_assistant     */ params_base.prefill_assistant,
                /* reasoning_format      */ params_base.reasoning_format,
                /* chat_template_kwargs  */ params_base.default_template_kwargs,
                /* tmpls                 */ std::move(chat_templates),
                /* allow_image           */ mctx ? mtmd_support_vision(mctx) : false,
                /* allow_audio           */ mctx ? mtmd_support_audio (mctx) : false,
                /* enable_thinking       */ enable_thinking,
                /* media_path            */ params_base.media_path,
            };
            chat_params.allow_video = mctx ? mtmd_support_video(mctx) : false;
            {
                char arch[64] = { 0 };
                if (model && llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch)) > 0) {
                    server_arch_chat_policy(arch, chat_params);
                    hyb_per_slot_reset = params_base.n_parallel > 1 && (llama_model_is_hybrid(model) || llama_model_is_recurrent(model));
                    {
                        const char * e = getenv("LLAMA_Q4X_PREFIX_REUSE");
                        q4x_prefix_reuse = (strcmp(arch, "qwen4exp") == 0 || strcmp(arch, "inkling2_loop") == 0) && !(e && strcmp(e, "0") == 0);
                    }
                    if (strcmp(arch, "deepseek4") == 0) {
                        const char * e = getenv("LLAMA_DSV4_PREFIX_REUSE");
                        dsv4_reuse = params_base.cache_prompt && !(e && (strcmp(e, "0") == 0 || strcmp(e, "off") == 0 || strcmp(e, "false") == 0));
                        if (const char * st = getenv("LLAMA_DSV4_CKPT_STRIDE"); st && *st) {
                            dsv4_stride = std::max(0, atoi(st));
                        }
                        SRV_INF("%s: deepseek4 prefix reuse: %s (live state within the rollback capacity, state checkpoints every >= %d tokens, up to %d checkpoints)\n", __func__,
                                dsv4_reuse ? "on" : "off", dsv4_stride, params_base.n_ctx_checkpoints);
                        if (params_base.n_parallel > 1) {
                            dsv4_ms = true;
                            if (const char * e = getenv("LLAMA_DSV4_PREFILL_CHUNK"); e && *e) {
                                dsv4_prefill_chunk = std::max(1, atoi(e));
                            }
                            if (const char * e = getenv("LLAMA_DSV4_SPEC_MAX_ACTIVE"); e && *e) {
                                dsv4_spec_max_active = std::max(0, atoi(e));
                            }
                            if (const char * e = getenv("LLAMA_DSV4_DECODE_PER_CHUNK"); e && *e) {
                                dsv4_decode_per_chunk = std::max(1, atoi(e));
                            }
                            SRV_INF("%s: deepseek4 multi-sequence: %d slots (%d positions each), one decode row per generating slot, prompt chunks of <= %d tokens while slots "
                                    "generate (%d decode round(s) per prompt chunk), speculation only while <= %d slot(s) generate\n", __func__, params_base.n_parallel,
                                    llama_n_ctx_seq(ctx), dsv4_prefill_chunk, dsv4_decode_per_chunk, dsv4_spec_max_active);
                            if (const char * e = getenv("LLAMA_DSV4_PREFILL_ORDER"); e && *e) {
                                if (strcmp(e, "fifo") == 0) {
                                    dsv4_srpt = false;
                                } else if (strcmp(e, "srpt") != 0) {
                                    SRV_ERR("%s: LLAMA_DSV4_PREFILL_ORDER=%s: expected srpt or fifo\n", __func__, e);
                                    return false;
                                }
                            }
                            if (const char * e = getenv("LLAMA_DSV4_PREFILL_AGING"); e && *e) {
                                dsv4_aging = std::max(0.0, atof(e));
                            }
                            SRV_INF("%s: deepseek4 prefill order: %s\n", __func__, dsv4_srpt ? string_format("srpt (shortest remaining prompt first, aging %.1f tokens per second waited)",
                                    dsv4_aging).c_str() : "fifo (arrival order)");
                            if (const char * e = getenv("LLAMA_DSV4_PREFIX_MIN"); e && *e) {
                                dsv4_pool_min = std::max(1, atoi(e));
                            }
                            if (const char * e = getenv("LLAMA_DSV4_PREFIX_ALIGN"); e && *e) {
                                dsv4_pool_align = std::max(1, atoi(e));
                            }
                            dsv4_pool.clear();
                            const int32_t n_mem_seq = (int32_t) llama_n_seq_max(ctx);
                            for (int32_t s = params_base.n_parallel; s < n_mem_seq && params_base.n_seq_pool > 0; ++s) {
                                dsv4_pool_entry e;
                                e.seq = s;
                                dsv4_pool.push_back(std::move(e));
                            }
                            if (dsv4_pool_on()) {
                                SRV_INF("%s: deepseek4 prefix pool: %zu pool sequences (ids %d .. %d, %d positions each), prefixes of >= %d tokens cut at multiples of %d\n", __func__,
                                        dsv4_pool.size(), dsv4_pool.front().seq, dsv4_pool.back().seq, llama_n_ctx_seq(ctx), dsv4_pool_min, dsv4_pool_align);
                            }
                        }
                    } else if (params_base.tp_enabled() && params_base.n_parallel > 1 && strcmp(arch, "qwen4exp") == 0) {
                        // qwen4exp: one KV stream per slot (the context forces kv_unified off), per-slot GDN / PLE recurrent rows sharded by head on
                        // every rank; batches, seq_rm, checkpoints and the n_cmpl copy are lockstep commands (test-qwen4exp-multiseq). The generic slot loop runs it.
                        SRV_INF("%s: qwen4exp under tensor parallelism: %d slots (%d positions each)\n", __func__, params_base.n_parallel, llama_n_ctx_seq(ctx));
                    } else if (params_base.tp_enabled() && params_base.n_parallel > 1) {
                        SRV_ERR("%s: tensor parallelism with %d slots needs a deepseek4 or qwen4exp model (this one is %s): only their memories hold several sequences "
                                "under TP\n", __func__, params_base.n_parallel, arch);
                        return false;
                    }
                    if (chat_params.refuse_tools || chat_params.explicit_enable_thinking) {
                        SRV_INF("%s: %s chat policy: tools refused = %d, enable_thinking passed explicitly = %d (default %d)\n", __func__, arch,
                            (int) chat_params.refuse_tools, (int) chat_params.explicit_enable_thinking, (int) chat_params.enable_thinking);
                    }
                }
            }
        }

        return true;
    }

    // the pool's memory sequences for a model about to be loaded: deepseek4 with several slots and prompt caching only (read from the GGUF header; 0 otherwise)
    static int32_t dsv4_pool_size_for(const common_params & p) {
        if (p.n_parallel < 2 || !p.cache_prompt || p.model.path.empty()) {
            return 0;
        }
        int32_t n = 2;
        if (const char * e = getenv("LLAMA_DSV4_PREFIX_POOL"); e && *e) {
            n = std::max(0, atoi(e));
        }
        if (n == 0) {
            return 0;
        }
        gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
        gguf_context * g = gguf_init_from_file(p.model.path.c_str(), gp);
        if (!g) {
            return 0;
        }
        const int64_t k = gguf_find_key(g, "general.architecture");
        const bool is_dsv4 = k >= 0 && gguf_get_kv_type(g, k) == GGUF_TYPE_STRING && strcmp(gguf_get_val_str(g, k), "deepseek4") == 0;
        gguf_free(g);
        if (!is_dsv4) {
            return 0;
        }
        // the deepseek4 memory holds at most 32 sequences (llama_memory_dsv4::MAX_SEQ)
        return std::min(n, std::max(0, 32 - p.n_parallel));
    }

    bool dsv4_pool_on() const { return !dsv4_pool.empty(); }

    // the largest valid shared prefix: a multiple of dsv4_pool_align, at most the shared tokens, at least one prompt token left to prefill (the last token's logits),
    // at least dsv4_pool_min tokens; 0 = none
    int32_t dsv4_pool_cut(int32_t n_shared, int32_t n_prompt) const {
        int32_t p = std::min(n_shared, n_prompt - 1);
        p -= p % dsv4_pool_align;
        return p >= dsv4_pool_min ? p : 0;
    }

    static int32_t dsv4_common_prefix(const llama_tokens & a, const server_tokens & b) {
        const size_t n = std::min(a.size(), b.size());
        size_t i = 0;
        while (i < n && a[i] == b[i]) {
            ++i;
        }
        return (int32_t) i;
    }

    // a pool entry still holds exactly its tokens' state (nothing else ever writes a pool sequence, but a memory-wide clear would empty it)
    bool dsv4_pool_valid(const dsv4_pool_entry & e) const {
        return !e.tokens.empty() && llama_memory_seq_pos_max(llama_get_memory(ctx), e.seq) + 1 == (llama_pos) e.tokens.size();
    }

    // The new prompt of `slot` starts with a pool entry that is longer than the n_past tokens its own slot can continue from: the entry's state becomes the slot's state
    // (the slot is cleared, then llama_memory_seq_cp_prefix) and the slot's cached tokens are the entry's. Returns the new n_past.
    int32_t dsv4_pool_restore(server_slot & slot, int32_t n_past) {
        const auto & tt = slot.task->tokens;
        const int32_t n_prompt = (int32_t) tt.size();
        dsv4_pool_entry * best = nullptr;
        for (auto & e : dsv4_pool) {
            const int32_t n = (int32_t) e.tokens.size();
            if (n == 0 || n <= n_past || n > n_prompt - 1 || (best && n <= (int32_t) best->tokens.size())) {
                continue;
            }
            if (dsv4_common_prefix(e.tokens, tt) != n) {
                continue;
            }
            if (!dsv4_pool_valid(e)) {
                SRV_WRN("deepseek4 prefix pool: pool sequence %d no longer holds its %d tokens: dropped\n", e.seq, n);
                e.tokens.clear();
                continue;
            }
            best = &e;
        }
        if (!best) {
            return n_past;
        }
        auto * mem = llama_get_memory(ctx);
        const int32_t n = (int32_t) best->tokens.size();
        if (!llama_memory_seq_rm(mem, slot.id, 0, -1) || !llama_memory_seq_cp_prefix(mem, best->seq, slot.id, n)) {
            // the slot's old state is gone (cleared): nothing to continue from
            SLT_ERR(slot, "deepseek4 prefix pool: restoring %d tokens from pool sequence %d failed: full re-processing\n", n, best->seq);
            best->tokens.clear();
            slot.prompt.tokens.clear();
            slot.prompt.checkpoints.clear();
            return 0;
        }
        best->t_used = ggml_time_us();
        dsv4_pool_hits++;
        dsv4_pool_tokens_saved += n - n_past;
        slot.prompt.tokens = server_tokens(best->tokens, false);
        slot.prompt.checkpoints.clear();   // they describe the slot's previous timeline
        SLT_INF(slot, "deepseek4 prefix pool: restored %d tokens from pool sequence %d (prefill %d of %d; own cache gave %d; %lld hits, %lld tokens saved)\n", n, best->seq,
                n_prompt - n, n_prompt, n_past, (long long) dsv4_pool_hits, (long long) dsv4_pool_tokens_saved);
        return n;
    }

    // Plan a capture: the longest prefix this prompt shares with another slot's prompt or a pool entry, cut to dsv4_pool_cut, when it is more than the slot starts from
    void dsv4_pool_plan_capture(server_slot & slot, int32_t n_past) {
        const auto & tt = slot.task->tokens;
        int32_t n_shared = 0;
        for (const auto & other : slots) {
            if (other.id == slot.id) {
                continue;
            }
            const server_tokens & ref = other.task ? other.task->tokens : other.prompt.tokens;
            if (!ref.empty() && !ref.has_mtmd) {
                n_shared = std::max(n_shared, (int32_t) ref.get_common_prefix(tt));
            }
        }
        for (const auto & e : dsv4_pool) {
            if (!e.tokens.empty()) {
                n_shared = std::max(n_shared, dsv4_common_prefix(e.tokens, tt));
            }
        }
        const int32_t cut = dsv4_pool_cut(n_shared, (int32_t) tt.size());
        slot.dsv4_capture_at = cut > n_past ? cut : 0;
        if (slot.dsv4_capture_at > 0) {
            SLT_INF(slot, "deepseek4 prefix pool: %d tokens shared with another prompt, the state at %d will be captured\n", n_shared, cut);
        }
    }

    // the memory of `slot` holds exactly its first dsv4_capture_at prompt tokens: copy that state into a free or the least recently used pool sequence
    void dsv4_pool_capture(server_slot & slot) {
        const int32_t n = slot.dsv4_capture_at;
        slot.dsv4_capture_at = 0;
        const llama_tokens & tt = slot.task->tokens.get_text_tokens();
        if (n <= 0 || (size_t) n > tt.size()) {
            return;   // cannot happen (the capture point is cut below the prompt length); never read past the prompt
        }
        for (auto & e : dsv4_pool) {
            if ((int32_t) e.tokens.size() == n && std::equal(e.tokens.begin(), e.tokens.end(), tt.begin()) && dsv4_pool_valid(e)) {
                e.t_used = ggml_time_us();
                return;   // already pooled (another slot captured the same prefix first)
            }
        }
        dsv4_pool_entry * v = nullptr;
        for (auto & e : dsv4_pool) {
            if (e.tokens.empty()) {
                v = &e;
                break;
            }
            if (!v || e.t_used < v->t_used) {
                v = &e;
            }
        }
        auto * mem = llama_get_memory(ctx);
        const int32_t n_evicted = (int32_t) v->tokens.size();
        v->tokens.clear();
        if (!llama_memory_seq_rm(mem, v->seq, 0, -1) || !llama_memory_seq_cp_prefix(mem, slot.id, v->seq, n)) {
            SLT_WRN(slot, "deepseek4 prefix pool: capturing %d tokens into pool sequence %d failed\n", n, v->seq);
            return;
        }
        v->tokens.assign(tt.begin(), tt.begin() + n);
        v->t_used = ggml_time_us();
        dsv4_pool_captures++;
        SLT_INF(slot, "deepseek4 prefix pool: captured %d tokens into pool sequence %d (evicted %d tokens; %lld captures)\n", n, v->seq, n_evicted, (long long) dsv4_pool_captures);
    }

    // The order in which update_slots offers the slots a prompt chunk (one chunk of one slot per step with several deepseek4 slots): slot order elsewhere; with dsv4_ms the
    // slots with a prompt left go first, by arrival (fifo) or by shortest remaining prompt, aged (srpt), and the rest keep their slot order behind them.
    std::vector<server_slot *> prompt_order() {
        std::vector<server_slot *> out;
        out.reserve(slots.size());
        for (auto & s : slots) {
            out.push_back(&s);
        }
        if (!dsv4_ms) {
            return out;
        }
        const int64_t now = ggml_time_us();
        auto has_prompt = [](const server_slot * s) { return s->task && (s->state == SLOT_STATE_STARTED || s->state == SLOT_STATE_PROCESSING_PROMPT); };
        auto key = [&](const server_slot * s) {
            if (!dsv4_srpt) {
                return (double) s->t_queued_us;
            }
            const auto & tt = s->task->tokens;
            int32_t done = s->prompt.n_tokens();
            if (s->state == SLOT_STATE_STARTED) {
                // not resolved yet: what its own cache or a pool entry would give
                done = s->task->params.cache_prompt ? (int32_t) s->prompt.tokens.get_common_prefix(tt) : 0;
                for (const auto & e : dsv4_pool) {
                    const int32_t n = (int32_t) e.tokens.size();
                    if (n > done && n < (int32_t) tt.size() && dsv4_common_prefix(e.tokens, tt) == n) {
                        done = n;
                    }
                }
            }
            const double remaining = (double) tt.size() - done;
            return remaining - dsv4_aging * (double) (now - s->t_queued_us) / 1e6;
        };
        std::vector<std::pair<double, server_slot *>> pending;
        std::vector<server_slot *> rest;
        for (server_slot * s : out) {
            if (has_prompt(s)) {
                pending.emplace_back(key(s), s);
            } else {
                rest.push_back(s);
            }
        }
        std::stable_sort(pending.begin(), pending.end(), [](const auto & a, const auto & b) {
            return a.first < b.first || (a.first == b.first && a.second->t_queued_us < b.second->t_queued_us);
        });
        out.clear();
        for (auto & [k, s] : pending) {
            out.push_back(s);
        }
        out.insert(out.end(), rest.begin(), rest.end());
        return out;
    }

    server_slot * get_slot_by_id(int id_slot) {
        // note: allow id_slot to be out of bounds (wrap around)
        id_slot = id_slot % slots.size();

        for (server_slot & slot : slots) {
            if (slot.id == id_slot) {
                return &slot;
            }
        }

        return nullptr;
    }

    server_slot * get_available_slot(const server_task & task) {
        server_slot * ret = nullptr;

        bool update_cache = false;

        // find the slot that has at least n% prompt similarity
        if (ret == nullptr && slot_prompt_similarity != 0.0f) {
            float sim_best = 0;

            for (server_slot & slot : slots) {
                // skip the slot if it is not available
                if (slot.is_processing()) {
                    continue;
                }

                const auto & tokens = slot.prompt.tokens;

                // skip the slot if it does not contains cached tokens
                if (tokens.empty()) {
                    continue;
                }

                // fraction of the Longest Common Prefix length with respect to the input prompt length
                const float sim_cur = float(tokens.get_common_prefix(task.tokens)) / task.tokens.size();

                // select the current slot if the criteria match
                if (sim_cur > sim_best && sim_cur > slot_prompt_similarity) {
                    sim_best = sim_cur;

                    ret = &slot;
                }
            }

            if (ret != nullptr) {
                const float f_keep = (sim_best*task.tokens.size()) / ret->prompt.tokens.size();

                SLT_INF(*ret, "selected slot by LCP similarity, sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                        sim_best, slot_prompt_similarity, f_keep);

                // if we are about to lose a large portion of the existing context - save it in the prompt cache
                if (f_keep < 0.5f) {
                    update_cache = true;
                }
            }
        }

        // find the slot that has been least recently used
        if (ret == nullptr) {
            int64_t t_last = -1;

            for (server_slot & slot : slots) {
                // skip the slot if it is not available
                if (slot.is_processing()) {
                    continue;
                }

                // select the current slot if the criteria match
                if (!ret || slot.t_last_used <= t_last) {
                    t_last = slot.t_last_used;
                    ret = &slot;
                }
            }

            if (ret != nullptr) {
                SLT_INF(*ret, "selected slot by LRU, t_last = %" PRId64 "\n", t_last);

                update_cache = true;
            }
        }

        if (ret) {
            const auto & tokens = ret->prompt.tokens;

            update_cache = update_cache && prompt_cache;

            // cache prompts only for completion tasks
            update_cache = update_cache && task.type == SERVER_TASK_TYPE_COMPLETION;

            // don't update the cache if the slot's context is empty
            update_cache = update_cache && tokens.size() > 0;

            // TODO: mtmd does not support prompt cache
            update_cache = update_cache && (ret->mctx == nullptr);

            if (update_cache) {
                SRV_WRN("%s", "updating prompt cache\n");

                const int64_t t_start = ggml_time_us();

                ret->prompt_save(*prompt_cache);

                if (!ret->prompt_load(*prompt_cache, task.tokens)) {
                    ret->prompt_clear(false);
                }

                prompt_cache->update();

                SRV_WRN("prompt cache update took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);
            }
        }

        return ret;
    }

    // return true if at least one slot has been cleared
    // TODO: improve logic
    //       - smarter decision which slot to clear (LRU or longest prompt?)
    //       - move slot to level 2 cache instead of removing?
    //       - instead of purging, try to store and resume later?
    bool try_clear_idle_slots() {
        bool res = false;

        if (!params_base.kv_unified) {
            return res;
        }

        for (auto & slot : slots) {
            if (slot.is_processing()) {
                continue;
            }

            if (slot.prompt.n_tokens() > 0) {
                SRV_WRN("purging slot %d with %zu tokens\n", slot.id, slot.prompt.tokens.size());

                slot.prompt_clear(false);

                res = true;

                // clear slots one by one
                break;
            }
        }

        return res;
    }

    std::vector<common_adapter_lora_info> construct_lora_list(const std::map<int, float> & config) const {
        std::vector<common_adapter_lora_info> output = params_base.lora_adapters; // copy
        for (size_t i = 0; i < output.size(); ++i) {
            auto it = config.find(i);
            if (it != config.end()) {
                output[i].scale = it->second;
            } else {
                output[i].scale = 0.0f;
            }
        }
        return output;
    }

    bool launch_slot_with_task(server_slot & slot, server_task && task) {
        slot.t_queued_us = ggml_time_us();
        // process per-request lora adapters
        if (!task.params.lora.empty()) {
            auto task_loras = construct_lora_list(task.params.lora);
            if (!are_lora_equal(task_loras, slot.lora)) {
                // if lora has changed, check to see if the cache should be cleared
                if (lora_should_clear_cache(slot.lora, task_loras)) {
                    SLT_INF(slot, "clearing cache for lora change. %zu loras -> %zu loras\n", slot.lora.size(), task.params.lora.size());
                    slot.prompt.clear();
                } else {
                    SLT_INF(slot, "keeping cache for alora. %zu target loras\n", task_loras.size());
                }
                slot.lora = task_loras;
            }
        } else {
            slot.lora = params_base.lora_adapters;
        }

        // if using alora, make sure it's only a single one requested and active
        size_t alora_invocation_start = task.tokens.size();
        if (lora_all_alora(slot.lora)) {
            const auto & enabled_ids = lora_get_enabled_ids(slot.lora);
            // TODO: This will error out if a user requests two aloras, but only
            // provides the activation string for one. We could, instead search
            // for all requested alora activation strings and then either keep
            // only the last one, or reject if multiple are found.
            if (enabled_ids.size() != 1) {
                send_error(task, "Cannot run multiple aLoRAs in a single request", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            const auto & lora = slot.lora[enabled_ids[0]].ptr;

            // get the pointer and count for the invocation tokens
            const uint64_t      n_invocation_tokens = llama_adapter_get_alora_n_invocation_tokens(lora);
            const llama_token * invocation_tokens   = llama_adapter_get_alora_invocation_tokens  (lora);

            // scan backwards through the prompt tokens to find the last
            // occurrence of the invocation sequence
            int match_idx = static_cast<int>(n_invocation_tokens) - 1;
            for (int i = task.tokens.size() - 1; i >= 0; --i) {
                // the token in this position matches the next token to find in
                // the invocation sequence
                if (task.tokens[i] == invocation_tokens[match_idx]) {
                    // if it's a full match, we've found the start
                    if (match_idx == 0) {
                        alora_invocation_start = i;
                        break;
                    }
                    // otherwise, check the next token in the sequence
                    --match_idx;
                } else {
                    // no match in this position, so start looking over again
                    match_idx = static_cast<int>(n_invocation_tokens) - 1;
                }
            }

            // if the activation string is not found, disable the alora
            if (alora_invocation_start == task.tokens.size()) {
                SLT_DBG(slot, "alora %zu requested, but not found. deactivating\n", enabled_ids[0]);
                slot.lora[enabled_ids[0]].scale = 0.0f;
            } else {
                SLT_DBG(slot, "alora %zu activated starting at %zu\n", enabled_ids[0], alora_invocation_start);
                slot.alora_invocation_start = alora_invocation_start;
            }
        }

        if (!task.tokens.validate(ctx)) {
            send_error(task, "Prompt contains invalid tokens", ERROR_TYPE_INVALID_REQUEST);
            return false;
        }

        SLT_DBG(slot, "launching slot : %s\n", safe_json_to_str(slot.to_json()).c_str());

        // initialize samplers
        if (task.need_sampling()) {
            common_params_sampling sampling = task.params.sampling;

            // auto-enable anti-repetition for DeepSeek-OCR-2
            if (slot.mctx && mtmd_is_deepseek_ocr(slot.mctx)) {
                if (sampling.no_repeat_ngram_size == 0) {
                    sampling.no_repeat_ngram_size   = 30;
                    sampling.no_repeat_ngram_window = 90;
                    SLT_INF(slot, "DeepSeek-OCR detected: auto-enabling no_repeat_ngram (size=%d, window=%d)\n",
                            sampling.no_repeat_ngram_size, sampling.no_repeat_ngram_window);

                    auto & chain = sampling.samplers;
                    if (std::find(chain.begin(), chain.end(), COMMON_SAMPLER_TYPE_NO_REPEAT_NGRAM) == chain.end()) {
                        auto it = std::find(chain.begin(), chain.end(), COMMON_SAMPLER_TYPE_DRY);
                        if (it != chain.end()) {
                            chain.insert(it, COMMON_SAMPLER_TYPE_NO_REPEAT_NGRAM);
                        } else {
                            chain.insert(chain.begin(), COMMON_SAMPLER_TYPE_NO_REPEAT_NGRAM);
                        }
                    }
                }

                if (sampling.dry_multiplier == 0.0f) {
                    sampling.dry_multiplier     = 1.0f;
                    sampling.dry_base           = 1.75f;
                    sampling.dry_allowed_length = 3;
                    sampling.dry_penalty_last_n = 256;
                    SLT_INF(slot, "DeepSeek-OCR detected: auto-enabling DRY (multiplier=%.1f, base=%.2f, allowed_len=%d, last_n=%d)\n",
                            sampling.dry_multiplier, sampling.dry_base, sampling.dry_allowed_length, sampling.dry_penalty_last_n);
                }

                // Layer 3: EOS ramp — nudge model toward stopping once content is exhausted
                if (sampling.eos_ramp_max_tokens == 0 && task.params.n_predict > 0) {
                    sampling.eos_ramp_max_tokens        = task.params.n_predict;
                    sampling.eos_ramp_strategy           = 0; // FRACTION — DeepSeek-OCR repetition is pattern-varied, not low-entropy
                    sampling.eos_ramp_threshold          = 0.50f;
                    sampling.eos_ramp_boost              = 10.0f;
                    SLT_INF(slot, "DeepSeek-OCR detected: auto-enabling EOS ramp FRACTION (max_tokens=%d, threshold=%.2f, boost=%.1f)\n",
                            sampling.eos_ramp_max_tokens, sampling.eos_ramp_threshold, sampling.eos_ramp_boost);

                    auto & chain = sampling.samplers;
                    if (std::find(chain.begin(), chain.end(), COMMON_SAMPLER_TYPE_EOS_RAMP) == chain.end()) {
                        // insert BEFORE top_k so EOS token is still in the candidate array
                        // (top_k filters to ~40 candidates, removing low-probability EOS)
                        auto it = std::find(chain.begin(), chain.end(), COMMON_SAMPLER_TYPE_TOP_K);
                        if (it != chain.end()) {
                            chain.insert(it, COMMON_SAMPLER_TYPE_EOS_RAMP);
                        } else {
                            // no top_k in chain — insert before TEMPERATURE as fallback
                            it = std::find(chain.begin(), chain.end(), COMMON_SAMPLER_TYPE_TEMPERATURE);
                            if (it != chain.end()) {
                                chain.insert(it, COMMON_SAMPLER_TYPE_EOS_RAMP);
                            } else if (!chain.empty()) {
                                chain.insert(chain.end() - 1, COMMON_SAMPLER_TYPE_EOS_RAMP);
                            } else {
                                chain.push_back(COMMON_SAMPLER_TYPE_EOS_RAMP);
                            }
                        }
                    }
                }
            }

            slot.smpl.reset(common_sampler_init(model, sampling));

            if (slot.smpl == nullptr) {
                // for now, the only error that may happen here is invalid grammar
                send_error(task, "Failed to parse grammar", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }

            if (task.params.chat_parser_params.thinking_forced_open) {
                common_sampler_set_in_think(slot.smpl.get(), true);
            }

            const bool need_logits = task.params.sampling.n_probs > 0;

            // a request that explicitly asks for backend sampling is an error under TP, not a silent downgrade
            if (const std::string why = tp_refusal(params_base, task.params.sampling.backend_sampling ? "backend_sampling" : ""); !why.empty()) {
                send_error(task, why, ERROR_TYPE_INVALID_REQUEST);
                return false;
            }

            bool backend_sampling = true;

            backend_sampling &= task.params.sampling.backend_sampling;

            // TODO: speculative decoding requires multiple samples per batch - not supported yet
            backend_sampling &= !(slot.spec && task.params.speculative.n_max > 0);
            backend_sampling &= !(slot.spec_escalate && task.params.spec_escalate.enabled);

            // TODO: getting post/pre sampling logits is not yet supported with backend sampling
            backend_sampling &= !need_logits;

            // think-branch-penalty and reasoning-budget are CPU samplers
            backend_sampling &= !(sampling.think_branch_penalty > 0.0f || sampling.reasoning_budget > 0);

            // TODO: tmp until backend sampling is fully implemented
            if (backend_sampling) {
                llama_set_sampler(ctx, slot.id, common_sampler_get(slot.smpl.get()));
            } else {
                llama_set_sampler(ctx, slot.id, nullptr);
            }

            SLT_INF(slot, "sampler chain: %s\n", common_sampler_print(slot.smpl.get()).c_str());
        } else {
            slot.smpl.reset();
        }

        slot.spec_escalate_active = (slot.spec_escalate != nullptr && task.params.spec_escalate.enabled && task.need_sampling() && !mctx);

        slot.task = std::make_unique<const server_task>(std::move(task));

        slot.state = slot.task->is_child()
            ? SLOT_STATE_WAIT_OTHER // wait for the parent to process prompt
            : SLOT_STATE_STARTED;

        SLT_INF(slot, "processing task, is_child = %d\n", slot.task->is_child());
        return true;
    }

    bool process_token(completion_token_output & result, server_slot & slot) {
        // remember which tokens were sampled - used for repetition penalties during sampling
        const std::string token_str = result.text_to_send;
        slot.sampled = result.tok;

        slot.generated_text += token_str;
        if (slot.task->params.return_tokens) {
            slot.generated_tokens.push_back(result.tok);
        }
        slot.has_next_token = true;

        // check if there is incomplete UTF-8 character at the end
        bool incomplete = validate_utf8(slot.generated_text) < slot.generated_text.size();

        // search stop word and delete it
        if (!incomplete) {
            size_t pos = std::min(slot.n_sent_text, slot.generated_text.size());

            const std::string str_test = slot.generated_text.substr(pos);
            bool send_text = true;

            size_t stop_pos = slot.find_stopping_strings(str_test, token_str.size(), true);
            if (stop_pos != std::string::npos) {
                slot.generated_text.erase(
                    slot.generated_text.begin() + pos + stop_pos,
                    slot.generated_text.end());
                pos = std::min(slot.n_sent_text, slot.generated_text.size());
            } else if (slot.has_next_token && !llama_vocab_is_eog(vocab, result.tok) ) {
                stop_pos = slot.find_stopping_strings(str_test, token_str.size(), false);
                send_text = stop_pos == std::string::npos;
            }

            // check if there is any token to predict
            if (send_text) {
                // no send the stop word in the response
                result.text_to_send = slot.generated_text.substr(pos, std::string::npos);
                slot.n_sent_text += result.text_to_send.size();
                // add the token to slot queue and cache
            } else {
                result.text_to_send = "";
            }

            slot.add_token(result);
            if (slot.task->params.stream) {
                send_partial_response(slot, result, false);
            }
        }

        if (incomplete) {
            slot.has_next_token = true;
        }

        // if context shifting is disabled, make sure that we don't run out of context
        if (!params_base.ctx_shift && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
            slot.truncated      = true;
            slot.stop           = STOP_TYPE_LIMIT;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped due to running out of context capacity, prompt.n_tokens() = %d, task.n_tokens = %d, n_decoded = %d, n_ctx = %d\n",
                    slot.prompt.n_tokens(), slot.task->n_tokens(), slot.n_decoded, slot.n_ctx);
        }

        // check the limits
        if (slot.n_decoded > 0 && slot.has_next_token && !slot.has_budget(params_base)) {
            slot.stop           = STOP_TYPE_LIMIT;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped by limit, n_decoded = %d, n_predict = %d\n", slot.n_decoded, slot.task->params.n_predict);
        }

        if (slot.has_new_line) {
            // require that each new line has a whitespace prefix (i.e. indentation) of at least slot.params.n_indent
            if (slot.task->params.n_indent > 0) {
                // check the current indentation
                // TODO: improve by not doing it more than once for each new line
                if (slot.last_nl_pos > 0) {
                    size_t pos = slot.last_nl_pos;

                    int n_indent = 0;
                    while (pos < slot.generated_text.size() && (slot.generated_text[pos] == ' ' || slot.generated_text[pos] == '\t')) {
                        n_indent++;
                        pos++;
                    }

                    if (pos < slot.generated_text.size() && n_indent < slot.task->params.n_indent) {
                        slot.stop           = STOP_TYPE_LIMIT;
                        slot.has_next_token = false;

                        // cut the last line
                        slot.generated_text.erase(pos, std::string::npos);

                        SLT_DBG(slot, "stopped by indentation limit, n_decoded = %d, n_indent = %d\n", slot.n_decoded, n_indent);
                    }
                }

                // find the next new line
                {
                    const size_t pos = slot.generated_text.find('\n', slot.last_nl_pos);

                    if (pos != std::string::npos) {
                        slot.last_nl_pos = pos + 1;
                    }
                }
            }
        }

        // check if there is a new line in the generated text
        if (result.text_to_send.find('\n') != std::string::npos) {
            slot.has_new_line = true;

            // if we have seen a new line, we stop after a certain time limit, but only upon another new line
            if (slot.task->params.t_max_predict_ms > 0 && (ggml_time_us() - slot.t_start_generation > 1000.0f*slot.task->params.t_max_predict_ms)) {
                slot.stop           = STOP_TYPE_LIMIT;
                slot.has_next_token = false;

                SLT_DBG(slot, "stopped by time limit, n_decoded = %d, t_max_predict_ms = %d ms\n", slot.n_decoded, (int) slot.task->params.t_max_predict_ms);
            }
        }

        if (llama_vocab_is_eog(vocab, result.tok)) {
            slot.stop           = STOP_TYPE_EOS;
            slot.has_next_token = false;

            SLT_DBG(slot, "%s", "stopped by EOS\n");
        }

        SLT_DBG(slot, "n_decoded = %d, n_remaining = %d, next token: %5d '%s'\n", slot.n_decoded, slot.n_remaining, result.tok, token_str.c_str());

        return slot.has_next_token; // continue
    }

    void populate_token_probs(const server_slot & slot, completion_token_output & result, bool post_sampling, bool special, int idx) const {
        const size_t n_probs_request = slot.task->params.sampling.n_probs;

        if (post_sampling) {
            const auto * cur_p = common_sampler_get_candidates(slot.smpl.get(), true);
            const size_t max_probs = cur_p->size;
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                if (cur_p->data[i].id == result.tok) {
                    result.prob = cur_p->data[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                result.probs.push_back({
                    cur_p->data[i].id,
                    common_token_to_piece(ctx, cur_p->data[i].id, special),
                    cur_p->data[i].p
                });
            }
        } else {
            // TODO: optimize this with min-p optimization
            std::vector<llama_token_data> cur = get_token_probabilities(ctx, idx);
            const size_t max_probs = cur.size();
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                // set probability for sampled token
                if (cur[i].id == result.tok) {
                    result.prob = cur[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                result.probs.push_back({
                    cur[i].id,
                    common_token_to_piece(ctx, cur[i].id, special),
                    cur[i].p
                });
            }
        }
    }

    void send_error(const server_task & task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(task.id, error, type);
    }

    void send_error(const server_slot & slot, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(slot.task->id, error, type, slot.task->n_tokens(), slot.n_ctx);
    }

    void send_error(const int id_task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER, const int32_t n_prompt_tokens = 0, const int32_t n_ctx = 0) {
        SRV_ERR("task id = %d, error: %s\n", id_task, error.c_str());

        if (type == ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
            GGML_ASSERT(n_ctx > 0 && n_prompt_tokens > 0);
        }

        auto res = std::make_unique<server_task_result_error>();
        res->id              = id_task;
        res->err_type        = type;
        res->err_msg         = error;
        res->n_prompt_tokens = n_prompt_tokens;
        res->n_ctx           = n_ctx;

        queue_results.send(std::move(res));
    }

    // if multimodal is enabled, send an error and return false
    bool check_no_mtmd(const int id_task) {
        if (mctx) {
            send_error(id_task, "This feature is not supported by multimodal", ERROR_TYPE_NOT_SUPPORTED);
            return false;
        }
        return true;
    }

    void send_partial_response(server_slot & slot, const completion_token_output & tkn, bool is_progress) {
        auto res = std::make_unique<server_task_result_cmpl_partial>();

        res->id    = slot.task->id;
        res->index = slot.task->index;

        if (is_progress) {
            res->is_progress        = true;
            res->progress.total     = slot.task->n_tokens();
            res->progress.cache     = slot.n_prompt_tokens_cache;
            res->progress.processed = slot.prompt.tokens.size();
            res->progress.time_ms   = (ggml_time_us() - slot.t_start_process_prompt) / 1000;
        } else {
            res->content = tkn.text_to_send;
            res->tokens  = { tkn.tok };
        }

        res->n_decoded           = slot.n_decoded;
        res->n_prompt_tokens     = slot.task->n_tokens();
        res->post_sampling_probs = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            res->prob_output = tkn; // copy the token probs
        }

        // populate timings if this is final response or timings_per_token is enabled
        if (slot.stop != STOP_TYPE_NONE || slot.task->params.timings_per_token) {
            res->timings = slot.get_timings();
        }

        queue_results.send(std::move(res));
    }

    void send_final_response(server_slot & slot) {
        auto res = std::make_unique<server_task_result_cmpl_final>();

        res->id      = slot.task->id;
        res->id_slot = slot.id;

        res->index           = slot.task->index;
        // in stream mode, content and tokens are already in last partial chunk
        if (slot.task->params.stream) {
            res->content     = "";
            res->tokens      = llama_tokens{};
        } else {
            res->content     = std::move(slot.generated_text);
            res->tokens      = std::move(slot.generated_tokens);
        }
        res->timings         = slot.get_timings();
        res->prompt          = slot.task->tokens.detokenize(ctx, true);
        res->response_fields = std::move(slot.task->params.response_fields);

        res->truncated           = slot.truncated;
        res->n_decoded           = slot.n_decoded;
        res->n_prompt_tokens     = slot.task->n_tokens();
        res->n_tokens_cached     = slot.prompt.n_tokens();
        res->has_new_line        = slot.has_new_line;
        res->stopping_word       = slot.stopping_word;
        res->stop                = slot.stop;
        res->post_sampling_probs = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->stream            = slot.task->params.stream;
        res->include_usage     = slot.task->params.include_usage;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            if (!slot.task->params.stream && slot.stop == STOP_TYPE_WORD) {
                const llama_tokens stop_word_toks = common_tokenize(ctx, slot.stopping_word, false);

                size_t safe_offset = std::min(slot.generated_token_probs.size(), stop_word_toks.size());
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end() - safe_offset);
            } else {
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end());
            }
        }

        res->generation_params = slot.task->params; // copy the parameters

        queue_results.send(std::move(res));
    }

    void send_embedding(const server_slot & slot, const llama_batch & batch) {
        auto res = std::make_unique<server_task_result_embd>();
        res->id        = slot.task->id;
        res->index     = slot.task->index;
        res->n_tokens  = slot.task->n_tokens();
        res->res_type  = slot.task->params.res_type;

        const int n_embd_out = llama_model_n_embd_out(model);

        std::vector<float> embd_res(n_embd_out, 0.0f);

        for (int i = 0; i < batch.n_tokens; ++i) {
            if (!batch.logits[i] || batch.seq_id[i][0] != slot.id) {
                continue;
            }

            const float * embd = nullptr;
            if (llama_pooling_type(slot.ctx) == LLAMA_POOLING_TYPE_NONE) {
                embd = llama_get_embeddings_ith(ctx, i);
            } else {
                embd = llama_get_embeddings_seq(ctx, batch.seq_id[i][0]);
            }

            if (embd == nullptr) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.token[i], batch.seq_id[i][0]);

                res->embedding.push_back(std::vector<float>(n_embd_out, 0.0f));
                continue;
            }

            // normalize only when there is pooling
            if (llama_pooling_type(slot.ctx) != LLAMA_POOLING_TYPE_NONE) {
                common_embd_normalize(embd, embd_res.data(), n_embd_out, slot.task->params.embd_normalize);
                res->embedding.push_back(embd_res);
                break;
            }

            res->embedding.emplace_back(embd, embd + n_embd_out);
        }

        SLT_DBG(slot, "%s", "sending embeddings\n");

        queue_results.send(std::move(res));
    }

    void send_rerank(const server_slot & slot, const llama_batch & batch) {
        auto res = std::make_unique<server_task_result_rerank>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        for (int i = 0; i < batch.n_tokens; ++i) {
            if (!batch.logits[i] || batch.seq_id[i][0] != slot.id) {
                continue;
            }

            const float * embd = llama_get_embeddings_seq(ctx, batch.seq_id[i][0]);
            if (embd == NULL) {
                embd = llama_get_embeddings_ith(ctx, i);
            }

            if (embd == NULL) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.token[i], batch.seq_id[i][0]);

                res->score = -1e6;
                continue;
            }

            res->score = embd[0];
        }

        SLT_DBG(slot, "sending rerank result, res.score = %f\n", res->score);

        queue_results.send(std::move(res));
    }

    //
    // Functions to process the task
    //

    // tokenize the input if it's set by CLI, return false on error
    bool tokenize_cli_input(server_task & task) {
        try {
            auto & prompt = task.cli_prompt;
            if (mctx != nullptr) {
                task.tokens = process_mtmd_prompt(mctx, prompt, task.cli_files);
            } else {
                task.tokens = std::move(tokenize_input_prompts(vocab, mctx, prompt, true, true)[0]);
            }
            task.cli_prompt.clear();
            task.cli_files.clear();
        } catch (const std::exception & e) {
            send_error(task, std::string("Failed to format input: ") + e.what(), ERROR_TYPE_INVALID_REQUEST);
            return false;
        }
        return true;
    }

    std::vector<server_slot *> get_free_slots(size_t n_slots_needed, int exclude_id_slot) {
        std::vector<server_slot *> free_slots;
        for (auto & slot : slots) {
            if (!slot.is_processing() && slot.id != exclude_id_slot) {
                free_slots.push_back(&slot);
            }
            if (free_slots.size() >= n_slots_needed) {
                break;
            }
        }
        return free_slots;
    }

    // launch multiple slots for parent + child tasks
    bool launch_slots_with_parent_task(server_slot & parent_slot, std::vector<server_slot *> & child_slots, server_task && parent_task) {
        GGML_ASSERT(!parent_slot.is_processing());
        GGML_ASSERT(parent_task.is_parent());
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());

        int id_parent = parent_task.id;

        SRV_INF("launching slots for parent task id_task = %d with %zu child tasks\n", id_parent, parent_task.child_tasks.size());

        // to be called in case of failure to release all launched slots
        auto release_slots = [this, id_parent]() {
            for (auto & slot : slots) {
                if (slot.is_processing() && (
                        slot.task->id == id_parent ||
                        slot.task->id_parent == id_parent
                )) {
                    slot.release();
                }
            }
        };

        // launch all child tasks first
        size_t idx = 0;
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());
        for (auto * slot : child_slots) {
            int id_child = parent_task.child_tasks[idx].id;
            if (!launch_slot_with_task(*slot, std::move(parent_task.child_tasks[idx]))) {
                SRV_ERR("failed to launch slot with child task, id_task = %d\n", id_child);
                release_slots();
                return false;
            }
            idx++;
        }

        // finally, launch the parent task
        if (!launch_slot_with_task(parent_slot, std::move(parent_task))) {
            SRV_ERR("failed to launch slot with task, id_task = %d\n", id_parent);
            release_slots();
            return false;
        }

        return true;
    }

    void process_single_task(server_task && task) {
        switch (task.type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_RERANK:
                {
                    // reject new inference work while training mode is active
                    if (training_mode.load()) {
                        send_error(task, "Server is in training mode, inference requests are temporarily unavailable", ERROR_TYPE_UNAVAILABLE);
                        break;
                    }

                    // special case: if input is provided via CLI, tokenize it first
                    // otherwise, no need to tokenize as it's already done inside the HTTP thread
                    if (task.cli) {
                        if (!tokenize_cli_input(task)) {
                            break;
                        }
                    }

                    const int id_slot = task.id_slot;
                    const int id_task = task.id;

                    server_slot * slot = id_slot != -1
                                            ? get_slot_by_id(id_slot)
                                            : get_available_slot(task);

                    //
                    // slot scheduling logic
                    //

                    if (slot == nullptr) {
                        // if no slot is available, we defer this task for processing later
                        SRV_DBG("no slot is available, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    if (task.is_parent()) {
                        // try getting free slots for all child tasks
                        size_t n_child_tasks = task.child_tasks.size();
                        std::vector<server_slot *> child_slots = get_free_slots(n_child_tasks, slot->id);
                        if (child_slots.size() < n_child_tasks) {
                            SRV_DBG("not enough free slots for child tasks, n_free = %zu, n_children = %zu, defer task, id_task = %d\n", child_slots.size(), n_child_tasks, id_task);
                            queue_tasks.defer(std::move(task));
                            break;
                        }
                        if (!launch_slots_with_parent_task(*slot, child_slots, std::move(task))) {
                            SRV_ERR("failed to launch slot with parent task, id_task = %d\n", id_task);
                            break; // drop the task
                        }
                    } else if (!launch_slot_with_task(*slot, std::move(task))) {
                        SRV_ERR("failed to launch slot with task, id_task = %d\n", id_task);
                        break; // drop the task
                    }
                } break;
            case SERVER_TASK_TYPE_CANCEL:
                {
                    // release slot linked with the task id
                    for (auto & slot : slots) {
                        if (slot.task && slot.task->id == task.id_target) {
                            slot.release();
                            break;
                        }
                    }
                } break;
            case SERVER_TASK_TYPE_NEXT_RESPONSE:
                {
                    // do nothing
                } break;
            case SERVER_TASK_TYPE_METRICS:
                {
                    json slots_data = json::array();

                    int n_idle_slots       = 0;
                    int n_processing_slots = 0;

                    for (server_slot & slot : slots) {
                        json slot_data = slot.to_json(slots_debug == 0);

                        if (slot.is_processing()) {
                            n_processing_slots++;
                        } else {
                            n_idle_slots++;
                        }

                        slots_data.push_back(slot_data);
                    }
                    SRV_DBG("n_idle_slots = %d, n_processing_slots = %d\n", n_idle_slots, n_processing_slots);

                    auto res = std::make_unique<server_task_result_metrics>();
                    res->id                  = task.id;
                    res->slots_data          = std::move(slots_data);
                    res->n_idle_slots        = n_idle_slots;
                    res->n_processing_slots  = n_processing_slots;
                    res->n_tasks_deferred    = queue_tasks.queue_tasks_deferred_size();
                    res->t_start             = metrics.t_start;

                    res->n_prompt_tokens_processed_total = metrics.n_prompt_tokens_processed_total;
                    res->t_prompt_processing_total       = metrics.t_prompt_processing_total;
                    res->n_tokens_predicted_total        = metrics.n_tokens_predicted_total;
                    res->t_tokens_generation_total       = metrics.t_tokens_generation_total;

                    res->n_tokens_max = metrics.n_tokens_max;

                    res->n_prompt_tokens_processed = metrics.n_prompt_tokens_processed;
                    res->t_prompt_processing       = metrics.t_prompt_processing;
                    res->n_tokens_predicted        = metrics.n_tokens_predicted;
                    res->t_tokens_generation       = metrics.t_tokens_generation;

                    res->n_decode_total          = metrics.n_decode_total;
                    res->n_busy_slots_total      = metrics.n_busy_slots_total;

                    if (task.metrics_reset_bucket) {
                        metrics.reset_bucket();
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_SAVE:
                {
                    if (const std::string why = tp_refusal(params_base, "slot_save"); !why.empty()) {
                        // the recurrent state is sharded across the TP ranks: rank 0 alone cannot save it
                        send_error(task, why, ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }
                    if (!check_no_mtmd(task.id)) {
                        break;
                    }

                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    const size_t token_count = slot->prompt.tokens.size();
                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    const llama_tokens & tokens = slot->prompt.tokens.get_text_tokens();
                    const size_t nwrite = llama_state_seq_save_file(ctx, filepath.c_str(), slot->id, tokens.data(), token_count);

                    const int64_t t_end = ggml_time_us();
                    const double t_save_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = true;
                    res->n_tokens = token_count;
                    res->n_bytes  = nwrite;
                    res->t_ms     = t_save_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_RESTORE:
                {
                    if (const std::string why = tp_refusal(params_base, "slot_restore"); !why.empty()) {
                        send_error(task, why, ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }
                    if (!check_no_mtmd(task.id)) break;
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    llama_tokens tokens;
                    tokens.resize(slot->n_ctx);
                    size_t token_count = 0;
                    size_t nread = llama_state_seq_load_file(ctx, filepath.c_str(), slot->id, tokens.data(), tokens.size(), &token_count);
                    if (nread == 0) {
                        slot->prompt.clear(); // KV may already been invalidated?
                        send_error(task, "Unable to restore slot, no available space in KV cache or invalid slot save file", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    tokens.resize(token_count);
                    slot->prompt.clear();
                    slot->prompt.tokens.insert(tokens);

                    const int64_t t_end = ggml_time_us();
                    const double t_restore_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = false;
                    res->n_tokens = token_count;
                    res->n_bytes  = nread;
                    res->t_ms     = t_restore_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_ERASE:
                {
                    if (!check_no_mtmd(task.id)) {
                        break;
                    }
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    // Erase token cache
                    const size_t n_erased = slot->prompt.tokens.size();

                    slot->prompt_clear(false);

                    auto res = std::make_unique<server_task_result_slot_erase>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->n_erased = n_erased;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_GET_LORA:
                {
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    auto & loras = params_base.lora_adapters;
                    auto res = std::make_unique<server_task_result_get_lora>();
                    res->id = task.id;
                    for (size_t i = 0; i < loras.size(); ++i) {
                        auto & lora = loras[i];
                        std::string alora_invocation_string = "";
                        const uint64_t n_alora_tokens = llama_adapter_get_alora_n_invocation_tokens(lora.ptr);
                        llama_tokens alora_invocation_tokens;
                        if (n_alora_tokens) {
                            const llama_token * alora_tokens = llama_adapter_get_alora_invocation_tokens(lora.ptr);
                            for (uint64_t j = 0; j < n_alora_tokens; ++j) {
                                alora_invocation_string += common_token_to_piece(vocab, alora_tokens[j]);
                                alora_invocation_tokens.push_back(alora_tokens[j]);
                            }
                        }
                        res->loras.push_back(server_task_result_get_lora::lora{
                            lora,
                            alora_invocation_string,
                            alora_invocation_tokens,
                        });
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SET_LORA:
                {
                    if (const std::string why = tp_refusal(params_base, "lora_adapters"); !why.empty()) {
                        send_error(task, why, ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }
                    auto new_loras = construct_lora_list(task.set_lora);
                    // logging
                    for (size_t i = 0; i < new_loras.size(); ++i) {
                        SRV_INF("set lora adapter idx=%zu scale=%f\n", i, new_loras[i].scale);
                    }
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    params_base.lora_adapters = new_loras;
                    auto res = std::make_unique<server_task_result_apply_lora>();
                    res->id = task.id;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_LOAD_LORA:
                {
                    if (const std::string why = tp_refusal(params_base, "lora_adapters"); !why.empty()) {
                        send_error(task, why, ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }
                    // Check if adapter is already loaded (by path)
                    int existing_id = -1;
                    for (size_t i = 0; i < params_base.lora_adapters.size(); ++i) {
                        if (params_base.lora_adapters[i].path == task.load_lora_path) {
                            existing_id = (int) i;
                            break;
                        }
                    }
                    if (existing_id >= 0) {
                        // Already loaded — just update scale
                        params_base.lora_adapters[existing_id].scale = task.load_lora_scale;
                        auto res = std::make_unique<server_task_result_load_lora>();
                        res->id         = task.id;
                        res->adapter_id = existing_id;
                        res->path       = task.load_lora_path;
                        res->scale      = task.load_lora_scale;
                        queue_results.send(std::move(res));
                        break;
                    }
                    // Not found — load from file
                    auto * lora_ptr = llama_adapter_lora_init(model, task.load_lora_path.c_str());
                    if (!lora_ptr) {
                        auto err = std::make_unique<server_task_result_error>();
                        err->id       = task.id;
                        err->err_type = ERROR_TYPE_INVALID_REQUEST;
                        err->err_msg  = "Failed to load LoRA adapter: " + task.load_lora_path;
                        queue_results.send(std::move(err));
                        break;
                    }
                    // Store owning pointer
                    dynamic_lora_ptrs.emplace_back(lora_ptr);
                    // Build adapter info
                    common_adapter_lora_info info;
                    info.path  = task.load_lora_path;
                    info.scale = task.load_lora_scale;
                    info.ptr   = lora_ptr;
                    char buf[1024] = {0};
                    llama_adapter_meta_val_str(lora_ptr, "adapter.lora.task_name", buf, sizeof(buf));
                    info.task_name = buf;
                    buf[0] = 0;
                    llama_adapter_meta_val_str(lora_ptr, "adapter.lora.prompt_prefix", buf, sizeof(buf));
                    info.prompt_prefix = buf;
                    int new_id = (int) params_base.lora_adapters.size();
                    params_base.lora_adapters.push_back(info);
                    SRV_INF("loaded LoRA adapter id=%d path='%s' scale=%f\n",
                            new_id, task.load_lora_path.c_str(), task.load_lora_scale);
                    auto res = std::make_unique<server_task_result_load_lora>();
                    res->id         = task.id;
                    res->adapter_id = new_id;
                    res->path       = task.load_lora_path;
                    res->scale      = task.load_lora_scale;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SPEC_VERIFY_TREE:
                {
                    if (training_mode.load()) {
                        send_error(task, "server is in training mode", ERROR_TYPE_UNAVAILABLE);
                        break;
                    }
                    if (!ctx || !model || !vocab) {
                        send_error(task, "model is not loaded", ERROR_TYPE_UNAVAILABLE);
                        break;
                    }
                    if (mctx != nullptr) {
                        send_error(task, "spec/verify-tree is not supported in multimodal mode", ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }

                    llama_spec_tree tree;
                    std::string tree_err;
                    if (!server_spec_tree_from_arrays(
                                task.spec_verify.tree_tokens,
                                task.spec_verify.tree_parents,
                                tree,
                                tree_err)) {
                        send_error(task, tree_err, ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }

                    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
                    bool tokens_valid = true;
                    for (int32_t tok : task.spec_verify.prefix_tokens) {
                        if (tok < 0 || tok >= n_vocab) {
                            tokens_valid = false;
                            break;
                        }
                    }
                    if (tokens_valid) {
                        for (int32_t tok : task.spec_verify.tree_tokens) {
                            if (tok < 0 || tok >= n_vocab) {
                                tokens_valid = false;
                                break;
                            }
                        }
                    }
                    if (!tokens_valid) {
                        send_error(task, "token id out of vocabulary range", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }

                    // Select an idle slot with the longest cached prefix match to avoid re-prefilling prompt KV
                    server_slot * best_slot = nullptr;
                    int32_t       best_lcp  = -1;
                    for (auto & s : slots) {
                        if (s.is_processing()) {
                            continue;
                        }
                        int32_t lcp = 0;
                        if (!s.prompt.tokens.has_mtmd && s.prompt.tokens.pos_base == 0) {
                            const auto & cached = s.prompt.tokens.get_text_tokens();
                            const size_t lim = std::min(cached.size(), task.spec_verify.prefix_tokens.size());
                            while ((size_t) lcp < lim && (int32_t) cached[(size_t) lcp] == task.spec_verify.prefix_tokens[(size_t) lcp]) {
                                ++lcp;
                            }
                        }
                        if (best_slot == nullptr || lcp > best_lcp) {
                            best_slot = &s;
                            best_lcp  = lcp;
                        }
                    }

                    if (best_slot == nullptr) {
                        SRV_DBG("no idle slot for spec/verify-tree, deferring task id = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    const int32_t n_past   = (int32_t) task.spec_verify.prefix_tokens.size();
                    const int32_t n_needed = n_past + tree.max_node_depth() + 1;
                    if (n_needed > best_slot->n_ctx) {
                        send_error(task.id, "prefix + speculative tree exceeds slot context size",
                                   ERROR_TYPE_EXCEED_CONTEXT_SIZE, n_needed, best_slot->n_ctx);
                        break;
                    }

                    // Sync prefix KV cache on `best_slot` incrementally from `best_lcp`
                    llama_memory_t mem = llama_get_memory(ctx);
                    common_set_adapter_lora(ctx, params_base.lora_adapters);
                    llama_set_embeddings(ctx, false);

                    if (best_lcp <= 0 || best_slot->prompt.tokens.has_mtmd || best_slot->prompt.tokens.pos_base != 0) {
                        llama_memory_seq_rm(mem, best_slot->id, -1, -1);
                        best_slot->prompt.clear();
                        best_slot->prompt.tokens.pos_base = 0;
                        best_lcp = 0;
                    } else {
                        llama_memory_seq_rm(mem, best_slot->id, (llama_pos) best_lcp, -1);
                        best_slot->prompt.tokens.keep_first((size_t) best_lcp);
                        best_slot->prompt.checkpoints.clear();
                    }

                    bool prefill_ok = true;
                    const int32_t n_batch_max = std::max<int32_t>(1, (int32_t) llama_n_batch(ctx));
                    for (int32_t pos = best_lcp; pos < n_past; ) {
                        const int32_t chunk = std::min<int32_t>(n_batch_max, n_past - pos);
                        llama_batch pbatch = llama_batch_init(chunk, 0, 1);
                        for (int32_t j = 0; j < chunk; ++j) {
                            const llama_token tok = (llama_token) task.spec_verify.prefix_tokens[(size_t) (pos + j)];
                            common_batch_add(pbatch, tok, (llama_pos) (pos + j), { best_slot->id }, false);
                            best_slot->prompt.tokens.push_back(tok);
                        }
                        const int ret = llama_decode(ctx, pbatch);
                        llama_batch_free(pbatch);
                        if (ret != 0) {
                            prefill_ok = false;
                            break;
                        }
                        pos += chunk;
                    }

                    if (!prefill_ok) {
                        best_slot->prompt_clear(true);
                        send_error(task, "failed to prefill prefix tokens for spec/verify-tree", ERROR_TYPE_SERVER);
                        break;
                    }

                    // Gather available seq_ids from idle slots with empty prompts for single-batch multi-seq tree eval
                    std::vector<llama_seq_id> avail_seqs = { best_slot->id };
                    for (auto & s : slots) {
                        if (s.id != best_slot->id && !s.is_processing() && s.prompt.tokens.empty()) {
                            avail_seqs.push_back(s.id);
                        }
                    }

                    std::vector<float> logits;
                    server_spec_tree_eval_state eval_state;
                    const bool eval_ok = server_spec_eval_tree_on_context(
                            ctx, tree, n_past, avail_seqs, n_vocab, logits, &eval_state);

                    // Always discard tree nodes >= n_past so `best_slot` retains clean prefix `[0 .. n_past - 1]`
                    server_spec_discard_tree_on_context(ctx, n_past, best_slot->id, eval_state);

                    if (!eval_ok) {
                        send_error(task, "batched speculative tree evaluation failed", ERROR_TYPE_SERVER);
                        break;
                    }

                    const server_spec_verify_tree_response vresp =
                            server_spec_pack_verify_logits(logits.data(), tree.n_nodes(), n_vocab, task.spec_verify.top_k);

                    auto res = std::make_unique<server_task_result_spec_verify_tree>();
                    res->id      = task.id;
                    res->id_slot = best_slot->id;
                    res->payload = server_spec_verify_tree_response_to_json(vresp);
                    queue_results.send(std::move(res));
                } break;
        }
    }

    // takes a context checkpoint (PARTIAL_ONLY state) of the slot's sequence as it is now; false when nothing was stored (the state could not be gathered)
    bool slot_make_checkpoint(server_slot & slot, llama_pos pos_min, llama_pos pos_max) {
        const size_t checkpoint_size = llama_state_seq_get_size_ext(ctx, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

        // size 0 = the state could not be gathered (tensor parallelism: a failed collective gather). Store nothing: an empty
        // checkpoint would later "restore" successfully (0 == 0) and silently force a full re-prefill every time.
        if (checkpoint_size == 0) {
            SLT_ERR(slot, "failed to get the context checkpoint size (pos_min = %d, pos_max = %d), no checkpoint created\n", pos_min, pos_max);
            return false;
        }

        std::vector<uint8_t> data(checkpoint_size);
        const size_t n_got = llama_state_seq_get_data_ext(ctx, data.data(), checkpoint_size, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

        if (n_got != checkpoint_size) {
            SLT_ERR(slot, "failed to read the context checkpoint (pos_min = %d, pos_max = %d, got %zu of %zu bytes), no checkpoint created\n",
                    pos_min, pos_max, n_got, checkpoint_size);
            return false;
        }

        // make room only now: a failed gather must not cost the slot its oldest (still valid) checkpoint
        while (slot.prompt.checkpoints.size() >= (size_t) params_base.n_ctx_checkpoints) {
            // make room for the new checkpoint, if needed
            const auto & cur = slot.prompt.checkpoints.front();

            SLT_WRN(slot, "erasing old context checkpoint (pos_min = %d, pos_max = %d, size = %.3f MiB)\n",
                    cur.pos_min, cur.pos_max, (float) cur.data.size() / 1024 / 1024);

            slot.prompt.checkpoints.erase(slot.prompt.checkpoints.begin());
        }

        auto & cur = slot.prompt.checkpoints.emplace_back(server_prompt_checkpoint{
            /*.pos_min = */ pos_min,
            /*.pos_max = */ pos_max,
            /*.data    = */ std::move(data),
        });

        SLT_WRN(slot, "created context checkpoint %d of %d (pos_min = %d, pos_max = %d, size = %.3f MiB)\n",
                (int) slot.prompt.checkpoints.size(), params_base.n_ctx_checkpoints, cur.pos_min, cur.pos_max, (float) cur.data.size() / 1024 / 1024);
        return true;
    }

    // deepseek4 prefix reuse (see dsv4_reuse): the number of leading prompt tokens whose state the memory can continue from, given the common prefix n_past of the
    // cached tokens and the new prompt. Checkpoints that cover tokens beyond the result are erased (they describe a timeline that is cut here).
    int32_t dsv4_resolve_prefix(server_slot & slot, int32_t n_past) {
        auto * mem = llama_get_memory(ctx);
        // tokens the memory holds: the last sampled token of the previous request is in slot.prompt.tokens but was never decoded
        const int32_t n_mem = (int32_t) llama_memory_seq_pos_max(mem, slot.id) + 1;
        const int32_t lo    = (int32_t) llama_memory_seq_min_truncate_pos(mem, slot.id);
        auto drop_beyond = [&](int32_t n) {
            for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end();) {
                if (it->pos_max + 1 > n) {
                    SLT_WRN(slot, "erased context checkpoint (pos_max = %d) beyond the reusable prefix %d\n", it->pos_max, n);
                    it = slot.prompt.checkpoints.erase(it);
                } else {
                    ++it;
                }
            }
        };
        n_past = std::min(n_past, n_mem);
        if (n_past >= lo) {
            // the live state continues exactly: the memory truncates to n_past (within the rollback capacity of what it holds)
            drop_beyond(n_past);
            SLT_INF(slot, "deepseek4 prefix reuse: live state, n_past = %d (memory holds %d, lowest exact truncation %d)\n", n_past, n_mem, lo);
            return n_past;
        }
        // the divergence is further back than the rings can roll: the newest checkpoint that ends at or before it, if there is one
        for (auto it = slot.prompt.checkpoints.rbegin(); it != slot.prompt.checkpoints.rend(); ++it) {
            if (it->pos_max + 1 > n_past) {
                continue;
            }
            const size_t n = llama_state_seq_set_data_ext(ctx, it->data.data(), it->data.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            if (it->data.empty() || n != it->data.size()) {
                SLT_ERR(slot, "failed to restore the context checkpoint (pos_max = %d, size = %.3f MiB): full re-processing\n", it->pos_max, (float) it->data.size() / 1024 / 1024);
                break;
            }
            const int32_t n_ck = it->pos_max + 1;
            SLT_WRN(slot, "deepseek4 prefix reuse: restored context checkpoint (pos_max = %d, size = %.3f MiB) for a divergence at %d (live state reaches back to %d only)\n",
                    it->pos_max, (float) it->data.size() / 1024 / 1024, n_past, lo);
            drop_beyond(n_ck);
            return n_ck;
        }
        SLT_WRN(slot, "deepseek4 prefix reuse: divergence at %d is below the live rollback bound %d and no checkpoint covers it: full re-processing\n", n_past, lo);
        slot.prompt.checkpoints.clear();
        return 0;
    }

    // the logits row of output index idx of the last decode call are all finite
    bool dsv4_logits_finite(int32_t idx) const {
        const float * lg = llama_get_logits_ith(ctx, idx);
        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        if (!lg) {
            return false;
        }
        for (int32_t k = 0; k < n_vocab; ++k) {
            if (!std::isfinite(lg[k])) {
                return false;
            }
        }
        return true;
    }

    void update_slots() {
        // if training mode is active, still process in-flight inference so active
        // slots can finish and drain to idle — but do NOT start new work.
        // (new task rejection is handled in process_single_task)

        // check if all slots are idle
        {
            bool all_idle = true;

            for (auto & slot : slots) {
                if (slot.is_processing()) {
                    all_idle = false;
                    break;
                }
            }

            if (all_idle) {
                SRV_INF("%s", "all slots are idle\n");

                return;
            }
        }

        {
            SRV_DBG("%s", "posting NEXT_RESPONSE\n");

            server_task task(SERVER_TASK_TYPE_NEXT_RESPONSE);
            task.id = queue_tasks.get_new_id();
            queue_tasks.post(std::move(task));
        }

        // apply context-shift if needed
        // TODO: simplify and improve
        for (server_slot & slot : slots) {
            if (slot.state == SLOT_STATE_GENERATING && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
                if (!params_base.ctx_shift) {
                    // this check is redundant (for good)
                    // we should never get here, because generation should already stopped in process_token()
                    send_error(slot, "context shift is disabled", ERROR_TYPE_SERVER);
                    slot.release();
                    continue;
                }

                if (mctx) {
                    // we should never reach this because params_base.ctx_shift is automatically disabled if mmproj is loaded
                    // we don't support ctx_shift because an image chunk may contains multiple tokens
                    GGML_ABORT("not supported by multimodal");
                }

                if (slot.task->is_parent() || slot.task->is_child()) {
                    send_error(slot, "context shift cannot be used for shared prompt", ERROR_TYPE_SERVER);
                    slot.release();
                    continue;
                }

                // Shift context
                int n_keep = slot.task->params.n_keep < 0 ? slot.task->n_tokens() : slot.task->params.n_keep;

                if (add_bos_token) {
                    n_keep += 1;
                }

                n_keep = std::min(slot.n_ctx - 4, n_keep);

                const int n_left    = slot.prompt.n_tokens() - n_keep;
                const int n_discard = slot.task->params.n_discard ? slot.task->params.n_discard : (n_left / 2);

                SLT_WRN(slot, "slot context shift, n_keep = %d, n_left = %d, n_discard = %d\n", n_keep, n_left, n_discard);

                llama_memory_seq_rm (llama_get_memory(ctx), slot.id, n_keep            , n_keep + n_discard);
                llama_memory_seq_add(llama_get_memory(ctx), slot.id, n_keep + n_discard, slot.prompt.n_tokens(), -n_discard);

                // add generated tokens to cache
                // ref: https://github.com/ggml-org/llama.cpp/pull/16818#discussion_r2473269481
                {
                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                    llama_tokens new_tokens = slot.prompt.tokens.get_text_tokens(); // copy
                    for (size_t i = n_keep + n_discard; i < new_tokens.size(); i++) {
                        new_tokens[i - n_discard] = new_tokens[i];
                    }

                    new_tokens.resize(slot.prompt.tokens.size() - n_discard);

                    // note: clear() also drops the checkpoints - their positions are invalid after the shift
                    slot.prompt.clear();
                    slot.prompt.tokens.insert(new_tokens);
                }

                if (slot.spec_escalate_active && slot.spec_escalate) {
                    slot.spec_escalate->on_context_shift(
                            slot.prompt.tokens.get_text_tokens(),
                            /*draft_kv_already_shifted=*/ slot.spec_escalate->is_remote_verifier());
                }

                slot.truncated = true;
            }
        }

        // start populating the batch for this iteration
        common_batch_clear(batch);

        // track if given slot can be batched with slots already in the batch
        server_slot * slot_batched = nullptr;

        auto accept_special_token = [&](server_slot & slot, llama_token token) {
            return params_base.special ||
                slot.task->params.sampling.preserved_tokens.find(token) != slot.task->params.sampling.preserved_tokens.end();
        };

        // Cross-precision speculative escalation step (--spec-escalate):
        // Each active slot runs one batched draft-tree + lossless verify + KV commit/rollback round
        // (either local dual-context `ctx_dft` + `ctx`, or remote HTTP verifier + local `ctx` as drafter).
        bool ran_spec_escalate = false;
        for (auto & slot : slots) {
            if (slot.state != SLOT_STATE_GENERATING || !slot.spec_escalate_active || !slot.spec_escalate) {
                continue;
            }

            ran_spec_escalate = true;

            common_set_adapter_lora(ctx, slot.lora);
            llama_set_embeddings(ctx, false);

            if (!slot.spec_escalate->is_remote_verifier()) {
                std::vector<llama_seq_id> avail_seqs = { slot.id };
                for (auto & other : slots) {
                    if (other.id != slot.id && !other.is_processing() && other.prompt.tokens.empty()) {
                        avail_seqs.push_back(other.id);
                    }
                }
                slot.spec_escalate->set_avail_verify_seqs(avail_seqs);
            }

            int32_t max_tokens_step = slot.n_ctx - slot.prompt.n_tokens() - 2;
            if (slot.has_budget(params_base) && slot.n_remaining > 0) {
                max_tokens_step = std::min<int32_t>(max_tokens_step, slot.n_remaining);
            }
            if (max_tokens_step <= 0) {
                slot.stop = STOP_TYPE_LIMIT;
                slot.has_next_token = false;
                slot.print_timings();
                send_final_response(slot);
                metrics.on_prediction(slot);
                slot.release();
                continue;
            }

            const int32_t eos_tok = slot.task->params.sampling.ignore_eos
                    ? -1
                    : (int32_t) llama_vocab_eos(vocab);

            const int32_t n_past_before = slot.prompt.n_tokens();
            const llama_token anchor_tok = slot.sampled;

            llama_spec_step_result sres = slot.spec_escalate->step(anchor_tok, max_tokens_step, eos_tok);
            metrics.on_decoded(slots);

            if (!sres.ok || sres.verify.accepted_tokens.empty()) {
                const std::string err_msg = slot.spec_escalate->last_error().empty()
                        ? "speculative escalation step failed"
                        : ("speculative escalation failed: " + slot.spec_escalate->last_error());
                SLT_ERR(slot, "%s\n", err_msg.c_str());
                send_error(slot, err_msg, ERROR_TYPE_SERVER);
                slot.prompt_clear(true);
                slot.release();
                continue;
            }

            const int32_t evaluated = (sres.draft_depth_used > 0)
                    ? std::min<int32_t>(sres.draft_depth_used, sres.verify.n_draft_accepted + 1)
                    : 0;
            slot.n_draft_total    += evaluated;
            slot.n_draft_accepted += sres.verify.n_draft_accepted;

            // Commit `[anchor_tok, accepted_tokens[0 .. M-2]]` into slot.prompt.tokens to match KV cache
            slot.prompt.tokens.push_back(anchor_tok);
            for (size_t j = 0; j + 1 < sres.verify.accepted_tokens.size(); ++j) {
                slot.prompt.tokens.push_back((llama_token) sres.verify.accepted_tokens[j]);
            }
            slot.sampled = (llama_token) sres.verify.accepted_tokens.back();

            const int64_t t_current = ggml_time_us();
            if (slot.t_start_generation == 0) {
                slot.t_start_generation = t_current;
                slot.t_prompt_processing = std::max<int64_t>(1, slot.t_start_generation - slot.t_start_process_prompt) / 1e3;
                metrics.on_prompt_eval(slot);
            }
            slot.t_token_generation = std::max<int64_t>(1, t_current - slot.t_start_generation) / 1e3;

            for (size_t j = 0; j < sres.verify.accepted_tokens.size(); ++j) {
                const llama_token tok = (llama_token) sres.verify.accepted_tokens[j];
                common_sampler_accept(slot.smpl.get(), tok, true);
                slot.n_decoded += 1;

                completion_token_output result;
                result.tok          = tok;
                result.text_to_send = common_token_to_piece(ctx, result.tok, accept_special_token(slot, result.tok));
                result.prob         = 1.0f;

                if (!process_token(result, slot)) {
                    const int32_t keep_len = n_past_before + 1 + (int32_t) j;
                    if (slot.prompt.n_tokens() > keep_len) {
                        slot.prompt.tokens.keep_first((size_t) keep_len);
                        slot.spec_escalate->truncate_after_stop(keep_len);
                    }
                    slot.print_timings();
                    send_final_response(slot);
                    metrics.on_prediction(slot);
                    slot.release();
                    break;
                }
            }
        }

        // deepseek4 multi-sequence: speculation only while few slots generate (a draft row is worth less than another sequence's row, design 2.5)
        bool dsv4_spec_off = false;
        if (dsv4_ms) {
            int n_gen = 0;
            for (const auto & s : slots) {
                n_gen += s.state == SLOT_STATE_GENERATING;
            }
            dsv4_spec_off = n_gen > dsv4_spec_max_active;
            if (dsv4_spec_off != dsv4_spec_paused) {
                SRV_INF("deepseek4 multi-sequence: speculative drafting %s (%d slots generating, limit %d)\n", dsv4_spec_off ? "paused" : "resumed", n_gen, dsv4_spec_max_active);
                dsv4_spec_paused = dsv4_spec_off;
            }
        }

        // first, add sampled tokens from any ongoing sequences
        int32_t batch_zaya_sf_nv = 0;
        for (auto & slot : slots) {
            if (slot.state != SLOT_STATE_GENERATING || slot.spec_escalate_active) {
                continue;
            }

            // check if we can batch this slot with the previous one
            if (!slot_batched) {
                slot_batched = &slot;
            } else if (!slot_batched->can_batch_with(slot)) {
                continue;
            }

            // generate draft tokens in speculative decoding mode
            // TODO: rework to have a single draft llama_context shared across all slots [TAG_SERVER_SPEC_REWORK]
            //       perform the speculative drafting for all sequences at the same time in a single batch
            int n_draft_max = dsv4_spec_off ? 0 : slot.get_n_draft_max();

            // checkpoint-based rollback (recurrent / hybrid memory without snapshot rows: qwen4exp) draws on one cell of the recurrent memory per slot, taken
            // before the verify batch and put back after it. With another slot decoding or processing a prompt in the same batch the cells of the slots
            // are re-placed by that batch and the saved cell can belong to another sequence by the time it is restored (measured: qwen4exp, 3 slots, a
            // 65-token prompt next to two speculating slots: GGML_ASSERT(cell.has_seq_id(seq_id)) in the recurrent memory, then wrong tokens).
            // Snapshot rows (qwen4exp, glm-dsa) are written only for a ubatch of ONE sequence, so there too a slot drafts only while it is the only busy slot.
            // The others decode plainly (the unsloth README measures MTP as a net loss at concurrency 8 anyway).
            if (n_draft_max > 0 && (slot.spec_needs_checkpoint || llama_memory_spec_rollback_single_seq(llama_get_memory(ctx)))) {
                int n_busy = 0;
                for (const auto & other : slots) {
                    n_busy += other.is_processing() ? 1 : 0;
                }
                if (n_busy > 1) {
                    n_draft_max = 0;
                    slot.zaya_sf_pending_draft.clear();
                }
            }

            // auto-skip: disable drafting when recent acceptance is too low
            if (n_draft_max > 0 && slot.spec_skip_active) {
                slot.spec_skip_tokens++;
                if (slot.spec_skip_tokens >= slot.SPEC_PROBE_INTERVAL) {
                    // re-probe: try drafting again to see if acceptance has improved
                    SLT_DBG(slot, "spec auto-skip: probing after %d tokens\n", slot.spec_skip_tokens);
                    slot.spec_skip_active = false;
                    slot.spec_skip_tokens = 0;
                } else {
                    n_draft_max = 0;
                    slot.spec_skip_total++;
                }
            }

            slot.zaya_sf_bs1_step = false;
            const bool zaya_sf_avail = (n_draft_max > 0 && common_speculative_is_zaya_sf(slot.spec) && !server_bench_rows::get() && batch.n_tokens == 0);
            static const bool zaya_sf_adaptive = []() {
                const char * e = getenv("LLAMA_ZAYA_SF_ADAPTIVE");
                return !e || e[0] != '0';
            }();
            if (zaya_sf_avail && zaya_sf_adaptive && (slot.zaya_bs1_steps < 4 || slot.zaya_sf_bypass)) {
                // Run pure bs=1 decode either to calibrate steady-state bs=1 throughput (first 4 tokens:
                // 2 warmup/graph-capture + 2 steady-state) or during an adaptive cooldown window.
                slot.zaya_sf_bs1_step = true;
                slot.zaya_sf_pending_draft.clear();
                n_draft_max = 0;
            }

            if (n_draft_max > 0 && common_speculative_is_zaya_sf(slot.spec) && !server_bench_rows::get() && batch.n_tokens == 0) {
                if (mctx) {
                    GGML_ABORT("not supported by multimodal");
                }
                const int32_t k_sf = common_speculative_zaya_sf_draft_len(slot.spec, n_draft_max);
                const int32_t n_pending = std::min<int32_t>((int32_t) slot.zaya_sf_pending_draft.size(), n_draft_max);
                const int32_t c_want = common_speculative_zaya_sf_canvas_len(slot.spec, k_sf);
                const int32_t ctx_rem = slot.n_ctx - slot.prompt.n_tokens() - (1 + n_pending) - 1;
                const int32_t c_sf = std::min<int32_t>(c_want, ctx_rem);

                if (k_sf > 0 && c_sf >= k_sf) {
                    llama_tokens draft = std::move(slot.zaya_sf_pending_draft);
                    slot.zaya_sf_pending_draft.clear();
                    if ((int32_t) draft.size() > n_draft_max) {
                        draft.resize((size_t) n_draft_max);
                    }

                    // Verify rows: [slot.sampled, draft[0..K-1]] with logits=true
                    slot.i_batch_dft.push_back(batch.n_tokens);
                    common_batch_add(batch, slot.sampled, slot.prompt.tokens.pos_next(), { slot.id }, true);
                    slot.prompt.tokens.push_back(slot.sampled);

                    slot.n_draft_total += draft.size();
                    slot.drafted = std::move(draft);

                    for (size_t i = 0; i < slot.drafted.size(); i++) {
                        slot.i_batch_dft.push_back(batch.n_tokens);
                        common_batch_add(batch, slot.drafted[i], slot.prompt.tokens.pos_next(), { slot.id }, true);
                        slot.prompt.tokens.push_back(slot.drafted[i]);
                    }

                    // Bidirectional mask canvas rows: [MASK x c_sf] with logits=false at KV pos >= pos_next
                    // (RoPE positions are remapped to P+1..P+c_sf inside llm_graph_input_pos; KV pos >= P+n_v
                    // guarantees seq_rm(P + n_accepted + 1, -1) cleanly drops all canvas KV cells in O(1)).
                    const llama_token mask_tok = common_speculative_zaya_sf_mask_token(slot.spec);
                    const llama_pos   pos_base = slot.prompt.tokens.pos_next();
                    for (int32_t c = 0; c < c_sf; ++c) {
                        common_batch_add(batch, mask_tok, pos_base + c, { slot.id }, false);
                    }

                    slot.zaya_sf_n_verify  = 1 + (int32_t) slot.drafted.size();
                    slot.zaya_sf_n_canvas  = c_sf;
                    slot.zaya_sf_draft_len = k_sf;
                    batch_zaya_sf_nv       = slot.zaya_sf_n_verify;
                    break; // Single-Forward ubatch must remain single-sequence
                }
            }

            if (n_draft_max > 0) {
                if (mctx) {
                    // we should never reach this, as speculative is automatically disabled if mmproj is loaded
                    GGML_ABORT("not supported by multimodal");
                }

                const llama_tokens & cached_text_tokens = slot.prompt.tokens.get_text_tokens();

                const auto & params_spec = slot.task->params.speculative;

                server_bench_rows * bench = server_bench_rows::get();
                llama_tokens draft = bench ? bench->draft(n_draft_max)
                                                : common_speculative_draft(slot.spec, params_spec, cached_text_tokens, slot.sampled);
                if (bench) {
                    bench->step(1 + (int) draft.size());
                }

                if (draft.size() > (size_t) n_draft_max) {
                    SLT_WRN(slot, "draft size %d exceeds max %d, truncating\n", (int) draft.size(), n_draft_max);
                    draft.resize(n_draft_max);
                }

                // add the sampled token to the batch
                slot.i_batch_dft.push_back(batch.n_tokens);
                common_batch_add(batch, slot.sampled, slot.prompt.tokens.pos_next(), { slot.id }, true);
                slot.prompt.tokens.push_back(slot.sampled);

                if (slot.task->params.speculative.n_min > (int) draft.size()) {
                    SLT_DBG(slot, "ignoring small draft: %d < %d\n", (int) draft.size(), slot.task->params.speculative.n_min);
                    slot.i_batch = slot.i_batch_dft[0];
                    slot.drafted.clear();
                    slot.i_batch_dft.clear();
                } else {
                    // keep track of total number of drafted tokens tested
                    slot.n_draft_total += draft.size();
                    slot.drafted = std::move(draft);

                    // for hybrid/recurrent models, save checkpoint before batch decode
                    // so we can restore recurrent state on draft rejection
                    if (slot.spec_needs_checkpoint) {
                        if (slot.spec_checkpoint) {
                            llama_memory_checkpoint_free(slot.spec_checkpoint);
                        }
                        slot.spec_checkpoint = llama_memory_checkpoint_save(
                                llama_get_memory(ctx), slot.id);
                    }

                    // add all drafted tokens to the batch for parallel verification
                    for (size_t i = 0; i < slot.drafted.size(); i++) {
                        slot.i_batch_dft.push_back(batch.n_tokens);
                        common_batch_add(batch, slot.drafted[i], slot.prompt.tokens.pos_next(), { slot.id }, true);
                        slot.prompt.tokens.push_back(slot.drafted[i]);
                    }
                }
            } else {
                // no speculative decoding
                if (server_bench_rows * bench = server_bench_rows::get()) {
                    bench->step(1);
                }
                slot.i_batch = batch.n_tokens;

                common_batch_add(batch, slot.sampled, slot.prompt.tokens.pos_next(), { slot.id }, true);

                slot.prompt.tokens.push_back(slot.sampled);

                SLT_DBG(slot, "slot decode token, n_ctx = %d, n_tokens = %d, truncated = %d\n",
                        slot.n_ctx, slot.prompt.n_tokens(), slot.truncated);
            }
        }

        // the decode rows of the generating slots (deepseek4 multi-sequence: they are decoded apart from the prompt chunk that follows them)
        const int32_t n_dec_rows = batch.n_tokens;

        // process in chunks of params.n_batch
        int32_t n_batch  = llama_n_batch(ctx);
        // deepseek4 multi-sequence: one prompt chunk per step, capped while slots generate (a 30k prompt stalls them by one chunk, not by its whole prefill)
        const int32_t n_prompt_lim = dsv4_ms && n_dec_rows > 0 ? std::min(n_batch, n_dec_rows + dsv4_prefill_chunk) : n_batch;
        int32_t n_ubatch = llama_n_ubatch(ctx);

        float  alora_scale       = -1.0f;
        size_t alora_disabled_id = 0;

        // next, batch any pending prompts without exceeding n_batch
        // deepseek4 multi-sequence: hold the waiting prompts back for (dsv4_decode_per_chunk - 1) steps out of dsv4_decode_per_chunk while rows are generating
        bool dsv4_hold_prompts = false;
        if (dsv4_ms && n_dec_rows > 0 && dsv4_decode_per_chunk > 1) {
            if (dsv4_chunk_phase + 1 < dsv4_decode_per_chunk) {
                dsv4_hold_prompts = true;
                dsv4_chunk_phase++;
            } else {
                dsv4_chunk_phase = 0;
            }
        } else {
            dsv4_chunk_phase = 0;
        }
        if (!dsv4_hold_prompts && batch_zaya_sf_nv == 0 && (params_base.cont_batching || batch.n_tokens == 0)) {
            for (server_slot * slot_p : prompt_order()) {
                server_slot & slot = *slot_p;
                if (!slot.is_processing()) {
                    continue;
                }

                // check if we can batch this slot with the previous one
                if (slot_batched && !slot_batched->can_batch_with(slot)) {
                    continue;
                }

                // check if this is a child slot
                if (slot.state == SLOT_STATE_WAIT_OTHER) {
                    SLT_DBG(slot, "%s", "waiting for parent slot to complete\n");
                    continue;
                }

                // this slot still has a prompt to be processed
                if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_STARTED) {
                    const auto & input_tokens = slot.task->tokens;

                    // TODO: maybe move branch to outside of this loop in the future
                    if (slot.state == SLOT_STATE_STARTED) {
                        slot.t_start_process_prompt = ggml_time_us();
                        slot.t_start_generation = 0;

                        slot.state = SLOT_STATE_PROCESSING_PROMPT;

                        SLT_INF(slot, "new prompt, n_ctx_slot = %d, n_keep = %d, task.n_tokens = %d\n",
                                slot.n_ctx, slot.task->params.n_keep, slot.task->n_tokens());

                        // print prompt tokens (for debugging)
                        /*if (1) {
                            // first 16 tokens (avoid flooding logs)
                            for (int i = 0; i < std::min<int>(16, input_tokens.size()); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx, input_tokens[i]).c_str());
                            }
                        } else {
                            // all
                            for (int i = 0; i < (int) input_tokens.size(); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx, input_tokens[i]).c_str());
                            }
                        }*/

                        // keep track how many tokens we can reuse from the previous state
                        int n_past = 0;

                        // empty prompt passed -> release the slot and send empty response
                        if (input_tokens.empty()) {
                            SLT_WRN(slot, "%s", "empty prompt - releasing slot\n");

                            slot.print_timings();
                            send_final_response(slot);
                            slot.release();

                            continue;
                        }

                        // TODO: support memory-less logits computation
                        if (slot.task->need_logits() && !llama_get_memory(ctx)) {
                            send_error(slot, "the current context does not logits computation. skipping", ERROR_TYPE_SERVER);
                            slot.release();
                            continue;
                        }

                        if (!slot.can_split()) {
                            if (slot.task->n_tokens() > n_ubatch) {
                                send_error(slot,
                                           string_format(
                                               "input (%d tokens) is too large to process. increase the physical batch "
                                               "size (current batch size: %d)",
                                               slot.task->n_tokens(), n_ubatch),
                                           ERROR_TYPE_SERVER);
                                slot.release();
                                continue;
                            }

                            if (slot.task->n_tokens() > slot.n_ctx) {
                                send_error(
                                    slot,
                                    string_format(
                                        "input (%d tokens) is larger than the max context size (%d tokens). skipping",
                                        slot.task->n_tokens(), slot.n_ctx),
                                    ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                continue;
                            }
                        } else {
                            if (slot.task->n_tokens() >= slot.n_ctx) {
                                send_error(slot,
                                           string_format("request (%d tokens) exceeds the available context size (%d "
                                                         "tokens), try increasing it",
                                                         slot.task->n_tokens(), slot.n_ctx),
                                           ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                continue;
                            }

                            if (slot.task->params.cache_prompt) {
                                // reuse any previously computed tokens that are common with the new prompt
                                n_past = slot.prompt.tokens.get_common_prefix(input_tokens);

                                // embedding prefix invalidates prompt cache (different embeddings each time)
                                if (!slot.task->embedding_input.empty()) {
                                    n_past = 0;
                                }

                                // if there is an alora invoked, don't cache after the invocation start
                                if (slot.alora_invocation_start > 0) {
                                    SLT_DBG(slot, "only caching to alora invocation start (n_past = %d, alora_invocation_start = %d)\n", n_past, slot.alora_invocation_start);
                                    n_past = std::min(n_past, slot.alora_invocation_start - 1);
                                }

                                const auto n_cache_reuse = slot.task->params.n_cache_reuse;

                                const bool can_cache_reuse =
                                    llama_memory_can_shift(llama_get_memory(ctx)) &&
                                    !slot.prompt.tokens.has_mtmd;

                                if (!can_cache_reuse && n_cache_reuse > 0) {
                                    SLT_WRN(slot, "cache reuse is not supported - ignoring n_cache_reuse = %d\n", n_cache_reuse);
                                }

                                // reuse chunks from the cached prompt by shifting their KV cache in the new position
                                if (can_cache_reuse && n_cache_reuse > 0) {
                                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                                    size_t head_c = n_past; // cache
                                    size_t head_p = n_past; // current prompt

                                    if (mctx) {
                                        // we should never reach this
                                        GGML_ABORT("not supported by multimodal");
                                    }

                                    SLT_DBG(slot, "trying to reuse chunks with size > %d, n_past = %d\n", n_cache_reuse, n_past);

                                    while (head_c < slot.prompt.tokens.size() &&
                                           head_p < input_tokens.size()) {

                                        size_t n_match = 0;
                                        while (head_c + n_match < slot.prompt.tokens.size() &&
                                               head_p + n_match < input_tokens.size()       &&
                                               slot.prompt.tokens[head_c + n_match] == input_tokens[head_p + n_match]) {
                                            n_match++;
                                        }

                                        if (n_match >= (size_t) n_cache_reuse) {
                                            SLT_INF(slot, "reusing chunk with size %zu, shifting KV cache [%zu, %zu) -> [%zu, %zu)\n", n_match, head_c, head_c + n_match, head_p, head_p + n_match);
                                            //for (size_t i = head_p; i < head_p + n_match; i++) {
                                            //    SLT_DBG(slot, "cache token %3zu: %6d '%s'\n", i, prompt_tokens[i], common_token_to_piece(ctx, prompt_tokens[i]).c_str());
                                            //}

                                            const int64_t kv_shift = (int64_t) head_p - (int64_t) head_c;

                                            llama_memory_seq_rm (llama_get_memory(ctx), slot.id, head_p, head_c);
                                            llama_memory_seq_add(llama_get_memory(ctx), slot.id, head_c, head_c + n_match, kv_shift);

                                            for (size_t i = 0; i < n_match; i++) {
                                                slot.prompt.tokens.set_token(head_p + i, slot.prompt.tokens[head_c + i]);
                                                n_past++;
                                            }

                                            head_c += n_match;
                                            head_p += n_match;
                                        } else {
                                            head_c += 1;
                                        }
                                    }

                                    SLT_DBG(slot, "after context reuse, new n_past = %d\n", n_past);
                                }
                            } else {
                                // if we don't cache the prompt, we have to remove all previous tokens
                                n_past = 0;
                            }

                            // note: when n_swa == 0, the model does not use SWA, which is equivalent to a window of 1
                            const auto n_swa = std::max(1, llama_model_n_swa(model));

                            // the largest pos_min required for a checkpoint to be useful
                            const auto pos_min_thold = std::max(0, n_past - n_swa);

                            // note: disallow with mtmd contexts for now
                            //       https://github.com/ggml-org/llama.cpp/issues/17043
                            if (!mctx && !dsv4_reuse && n_past > 0 && n_past < slot.prompt.n_tokens()) {
                                const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx), slot.id);
                                if (pos_min == -1) {
                                    SLT_ERR(slot, "n_past = %d, slot.prompt.tokens.size() = %d, seq_id = %d, pos_min = %d\n", n_past, (int) slot.prompt.tokens.size(), slot.id, pos_min);
                                    GGML_ABORT("pos_min == -1, but n_past > 0 - should not happen: https://github.com/ggml-org/llama.cpp/pull/13833#discussion_r2116181237");
                                }

                                // when the prompt prefix does not match, print the tokens around the mismatch
                                // this is useful for debugging prompt caching
                                if (slots_debug) {
                                    const int np0 = std::max<int>(n_past - 4, 0);
                                    const int np1 = std::min<int>(n_past + 6, std::min(slot.prompt.tokens.size(), slot.task->tokens.size()));

                                    std::stringstream ss0;
                                    std::stringstream ss1;

                                    std::stringstream st0;
                                    std::stringstream st1;

                                    ss0 << "old: ... ";
                                    ss1 << "new: ... ";

                                    for (int i = np0; i < np1; i++) {
                                        if (i == n_past) {
                                            ss0 << " | ";
                                            ss1 << " | ";
                                        }

                                        {
                                            const auto token = slot.prompt.tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx, token) : "[mtmd]";
                                            ss0 << piece;
                                            st0 << std::setw(8) << token;
                                        }

                                        {
                                            const auto token = slot.task->tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx, token) : "[mtmd]";
                                            ss1 << piece;
                                            st1 << std::setw(8) << token;
                                        }
                                    }

                                    SLT_WRN(slot, "%s\n", ss0.str().c_str());
                                    SLT_WRN(slot, "%s\n", ss1.str().c_str());

                                    SLT_WRN(slot, "%s\n", st0.str().c_str());
                                    SLT_WRN(slot, "%s\n", st1.str().c_str());
                                }

                                if (pos_min > pos_min_thold) {
                                    // TODO: support can be added in the future when corresponding vision models get released
                                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                                    SLT_WRN(slot, "n_past = %d, slot.prompt.tokens.size() = %d, seq_id = %d, pos_min = %d, n_swa = %d\n", n_past, (int) slot.prompt.tokens.size(), slot.id, pos_min, n_swa);

                                    // search for a context checkpoint
                                    const auto it = std::find_if(
                                        slot.prompt.checkpoints.rbegin(),
                                        slot.prompt.checkpoints.rend(),
                                        [&](const auto & cur) {
                                            // guarantee that a checkpoint will result in at least one token being processed [TAG_PROMPT_LOGITS]
                                            return cur.pos_min < pos_min_thold;
                                        }
                                    );

                                    bool do_reset = it == slot.prompt.checkpoints.rend();

                                    if (!do_reset) {
                                        // restore the context checkpoint
                                        const size_t checkpoint_size = it->data.size();
                                        const size_t n = llama_state_seq_set_data_ext(ctx, it->data.data(), checkpoint_size, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

                                        // a 0-byte checkpoint is never valid state (a failed gather): treat it as a failed restore
                                        if (checkpoint_size == 0 || n != checkpoint_size) {
                                            SLT_ERR(slot, "failed to restore context checkpoint (pos_min = %d, pos_max = %d, size = %.3f MiB)\n", it->pos_min, it->pos_max, (float) checkpoint_size / 1024 / 1024);
                                            do_reset = true;
                                            //printf("[DEBUG] `do_reset` was set to `true` after failing to restore a checkpoint");
                                        } else {
                                            n_past = std::min(n_past, std::max(it->pos_min + 1, it->pos_max));
                                            SLT_WRN(slot, "restored context checkpoint (pos_min = %d, pos_max = %d, size = %.3f MiB)\n", it->pos_min, it->pos_max, (float) checkpoint_size / 1024 / 1024);
                                        }
                                    }

                                    if (do_reset) {
                                        SLT_WRN(slot, "forcing full prompt re-processing due to lack of cache data (likely due to SWA or hybrid/recurrent memory, see %s)\n",
                                                "https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055");
                                        n_past = 0;
                                    }
                                }
                            }

                            {
                                // erase any checkpoints with pos_min > pos_min_thold
                                for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end();) {
                                    const auto & cur = *it;
                                    if (cur.pos_min > pos_min_thold) {
                                        SLT_WRN(slot, "erased invalidated context checkpoint (pos_min = %d, pos_max = %d, n_swa = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, n_swa, (float) cur.data.size() / 1024 / 1024);
                                        it = slot.prompt.checkpoints.erase(it);
                                    } else {
                                        ++it;
                                    }
                                }
                            }
                        }

                        if (dsv4_reuse && !mctx) {
                            // n_past == 0 starts a new timeline: the checkpoints of the old one describe other tokens and must go (a stale last checkpoint also
                            // suppresses the periodic ones of the new prompt)
                            n_past = n_past > 0 ? dsv4_resolve_prefix(slot, n_past) : 0;
                            if (n_past == 0) {
                                slot.prompt.checkpoints.clear();
                            }
                        }

                        // deepseek4 shared-prefix pool: a pool entry longer than what the slot's own cache gives; then plan the capture of a prefix shared with others
                        slot.dsv4_capture_at = 0;
                        if (dsv4_pool_on() && slot.task->params.cache_prompt && !mctx && !slot.prompt.tokens.has_mtmd && slot.task->embedding_input.empty() &&
                                !slot.task->need_embd()) {
                            n_past = dsv4_pool_restore(slot, n_past);
                            dsv4_pool_plan_capture(slot, n_past);
                        }

                        // [TAG_PROMPT_LOGITS]
                        if (n_past == slot.task->n_tokens() && n_past > 0) {
                            SLT_WRN(slot, "need to evaluate at least 1 token for each active slot (n_past = %d, task.n_tokens() = %d)\n", n_past, slot.task->n_tokens());
                            n_past--;
                            SLT_WRN(slot, "n_past was set to %d\n", n_past);
                        }

                        // tensor parallelism: can the recurrent state that is in memory NOW (live, or just restored from a checkpoint above) continue
                        // this prompt at n_past? Only when it is exactly the state after token n_past - 1. The last sampled token of the previous
                        // request is in slot.prompt.tokens but was never decoded, so a state one token short of n_past is the same case
                        // (n_past moves back by one). Anything else (a different prompt, a state ahead of n_past with no checkpoint to
                        // restore) keeps the clean start.
                        // A single process keeps the state it restored too, for qwen4exp (the arch the TP path was written for: GDN + PLE rows in the
                        // recurrent memory, attention cells carrying the QSA indexer keys and the token ids of the n-gram history). Without it the
                        // restored checkpoint was thrown away by the clear below and every request re-processed its whole prompt.
                        // LLAMA_Q4X_PREFIX_REUSE=0 restores the old behaviour.
                        if (((params_base.tp_enabled() && tp_ckpt_enabled()) || (!params_base.tp_enabled() && q4x_prefix_reuse)) && params_base.cache_prompt && n_past > 0 && !mctx &&
                                !slot.prompt.tokens.has_mtmd && slot.task->embedding_input.empty() &&
                                (llama_model_is_hybrid(model) || llama_model_is_recurrent(model))) {
                            const llama_pos r = llama_memory_seq_pos_min(llama_get_memory(ctx), slot.id);
                            // state after r + 1 tokens: it continues the prompt at n_past when r + 1 == n_past (as is), or one token short
                            // (r + 1 == n_past - 1: the last sampled token was never decoded, so step n_past back by one)
                            // n_past is the common prefix of slot.prompt.tokens and the new task's tokens (computed above), so the cached tokens up to
                            // n_past already match this prompt; only the position of the recurrent state has to be checked here
                            const bool state_at_n_past   = r >= 0 && r + 1 == n_past;
                            // why stepping back is sound: n_past is the common prefix of the cache and the new task (above), so tokens [0, n_past) are the
                            // same in both, and the state after n_past - 1 of them is a valid prefix state for this prompt; the token at index
                            // n_past - 1 is then decoded again from the new task. The size test is a guard only (n_past never exceeds the cache)
                            const bool state_one_short   = r >= 0 && r + 1 == n_past - 1 && n_past <= (int) slot.prompt.tokens.size();
                            if (state_one_short) {
                                n_past--;
                            }
                            slot.mem_keep = state_at_n_past || state_one_short;
                        }

                        slot.n_prompt_tokens_cache     = n_past;
                        slot.n_prompt_tokens_processed = 0;

                        slot.prompt.tokens.keep_first(n_past);

                        // send initial 0% progress update if needed
                        // this is to signal the client that the request has started processing
                        if (slot.task->params.stream && slot.task->params.return_progress) {
                            send_partial_response(slot, {}, true);
                        }
                    }

                    if (!slot.can_split()) {
                        // cannot fit the prompt in the current batch - will try next iter
                        if (batch.n_tokens + slot.task->n_tokens() > n_batch) {
                            continue;
                        }
                    }

                    // truncate any tokens that are beyond n_past for this slot
                    const llama_pos p0 = slot.prompt.tokens.pos_next();

                    SLT_INF(slot, "n_tokens = %d, memory_seq_rm [%d, end)\n", slot.prompt.n_tokens(), p0);

                    // For hybrid/recurrent models, do a full clear including buffer data
                    // to avoid stale recurrent state contaminating new requests.
                    // The graph-level rs_z zeroing is unreliable, so we zero explicitly.
                    if ((llama_model_is_hybrid(model) || llama_model_is_recurrent(model)) &&
                        !slot.mem_cleared && slot.mem_keep) {
                        // prefix reuse under tensor parallelism: the recurrent state already is the state after p0 tokens (live or restored from a
                        // checkpoint); drop only the attention cells at or after p0 (position-indexed, truncated on every rank). The recurrent
                        // part must not see this seq_rm (it would refuse a cut that includes its final position).
                        // mem_keep was set from slot.prompt.tokens, which mirrors what the memory holds (every decoded token is appended to it, a
                        // failed restore or reset leaves n_past = 0 and so no mem_keep), and n_past is that cache's common prefix with this prompt
                        // slot.prompt.checkpoints is kept on purpose: n_past is the common prefix, the checkpoints past pos_min_thold were erased
                        // above, and the rest describe exactly this prompt's prefix (the clear branch below is for an unrelated prompt).
                        if (!llama_memory_seq_rm_attn_only(llama_get_memory(ctx), slot.id, p0, -1)) {
                            SLT_WRN(slot, "failed to truncate the attention cache at %d - clearing the memory\n", p0);
                            if (hyb_per_slot_reset) {
                                llama_memory_seq_rm(llama_get_memory(ctx), slot.id, -1, -1);   // this slot only (the others are mid-generation)
                            } else {
                                llama_memory_clear(llama_get_memory(ctx), true);
                            }
                            slot.prompt.clear();
                            slot.n_prompt_tokens_cache = 0;
                        }
                        slot.mem_cleared = true;
                    } else if ((llama_model_is_hybrid(model) || llama_model_is_recurrent(model)) &&
                        !slot.mem_cleared) {
                        if (hyb_per_slot_reset) {
                            // several hybrid / recurrent slots: only this slot's sequence. A freed recurrent cell is zeroed by the graph (rs_z) when the
                            // sequence takes a cell again (test-qwen4exp-multiseq: "seq 2 removed + re-added"; test_hybrid_multiseq.py, the server pytests)
                            llama_memory_seq_rm(llama_get_memory(ctx), slot.id, -1, -1);
                        } else {
                            llama_memory_clear(llama_get_memory(ctx), true);
                        }
                        // full clear including checkpoints - stale recurrent checkpoints must never
                        // be restored against an unrelated prompt
                        slot.prompt.clear();
                        slot.n_prompt_tokens_cache = 0;
                        // ONCE. See slot::mem_cleared: re-clearing on the next
                        // prefill chunk discards the chunk just processed.
                        slot.mem_cleared = true;
                    } else if (llama_model_is_hybrid(model) || llama_model_is_recurrent(model)) {
                        // already cleared for this task; the prompt continues
                    } else if (!llama_memory_seq_rm(llama_get_memory(ctx), slot.id, p0, -1)) {
                        SLT_WRN(slot, "failed to truncate tokens with position >= %d - clearing the memory\n", p0);

                        slot.prompt_clear(true);

                        // there is no common part left
                        slot.n_prompt_tokens_cache = 0;
                    }

                    // deepseek4 shared-prefix pool: the previous chunk stopped at the capture point and has been decoded
                    if (slot.dsv4_capture_at > 0 && slot.prompt.n_tokens() >= slot.dsv4_capture_at) {
                        if (slot.prompt.n_tokens() == slot.dsv4_capture_at &&
                                llama_memory_seq_pos_max(llama_get_memory(ctx), slot.id) + 1 == slot.dsv4_capture_at) {
                            dsv4_pool_capture(slot);
                        }
                        slot.dsv4_capture_at = 0;
                    }

                    // inject pre-computed embedding prefix (Visionator)
                    if (!slot.embd_inp_done && slot.task && !slot.task->embedding_input.empty()) {
                        const int n_embd = llama_model_n_embd(model);
                        const int n_embd_tokens = (int)(slot.task->embedding_input.size() / n_embd);

                        for (int offset = 0; offset < n_embd_tokens; ) {
                            const int n_tok = std::min(n_batch, n_embd_tokens - offset);

                            std::vector<llama_pos>      pos(n_tok);
                            std::vector<int32_t>             n_seq_id(n_tok, 1);
                            std::vector<llama_seq_id>   seq_ids(n_tok, slot.id);
                            std::vector<llama_seq_id *> seq_id_ptrs(n_tok);
                            std::vector<int8_t>              logits(n_tok, 0);

                            for (int j = 0; j < n_tok; j++) {
                                pos[j] = offset + j;
                                seq_id_ptrs[j] = &seq_ids[j];
                            }

                            llama_batch embd_batch = {
                                /*n_tokens  =*/ n_tok,
                                /*token     =*/ nullptr,
                                /*embd      =*/ const_cast<float *>(slot.task->embedding_input.data()) + (size_t)offset * n_embd,
                                /*pos       =*/ pos.data(),
                                /*n_seq_id  =*/ n_seq_id.data(),
                                /*seq_id    =*/ seq_id_ptrs.data(),
                                /*logits    =*/ logits.data(),
                            };

                            const int ret = llama_decode(ctx, embd_batch);
                            if (ret != 0) {
                                SLT_ERR(slot, "embedding_input decode failed, ret = %d\n", ret);
                                send_error(slot, "failed to decode embedding_input", ERROR_TYPE_SERVER);
                                slot.release();
                                break;
                            }
                            offset += n_tok;
                        }

                        if (slot.state == SLOT_STATE_IDLE) {
                            continue; // slot was released due to error
                        }

                        slot.embd_inp_done = true;
                        slot.n_prompt_tokens_processed += n_embd_tokens;
                        // offset text token positions past the embedding prefix
                        slot.prompt.tokens.pos_base = n_embd_tokens;
                    }

                    // check if we should process the image
                    if (slot.prompt.n_tokens() < slot.task->n_tokens() && input_tokens[slot.prompt.n_tokens()] == LLAMA_TOKEN_NULL) {
                        // process the image
                        size_t n_tokens_out = 0;
                        int32_t res = input_tokens.process_chunk(ctx, mctx, slot.prompt.n_tokens(), slot.prompt.tokens.pos_next(), slot.id, n_tokens_out);
                        if (res != 0) {
                            SLT_ERR(slot, "failed to process image, res = %d\n", res);
                            send_error(slot, "failed to process image", ERROR_TYPE_SERVER);
                            slot.release();
                            // clear KV cache for this slot to prevent leaked entries
                            // from partially decoded image tiles
                            slot.prompt_clear(false);
                            continue;
                        }

                        slot.n_prompt_tokens_processed += n_tokens_out;

                        // add the image chunk to cache
                        {
                            const auto & chunk = input_tokens.find_chunk(slot.prompt.n_tokens());
                            slot.prompt.tokens.push_back(chunk.get()); // copy
                        }
                    }

                    // If using an alora, there may be uncached tokens that come
                    // before the invocation sequence. When this happens, the
                    // tokens before the invocation sequence need to be
                    // processed without the adapter in a separate batch, then
                    // the adapter needs to be enabled for the remaining tokens.
                    if (lora_all_alora(slot.lora) && slot.alora_invocation_start - 1 > slot.prompt.n_tokens()) {
                        SLT_DBG(slot, "processing pre-alora tokens without the adapter (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                        const auto & enabled_loras = lora_get_enabled_ids(slot.lora);
                        GGML_ASSERT(enabled_loras.size() == 1);
                        alora_scale = slot.lora[enabled_loras[0]].scale;
                        slot.lora[enabled_loras[0]].scale = 0.0f;
                        alora_disabled_id = enabled_loras[0];
                    }

                    bool do_checkpoint = params_base.n_ctx_checkpoints > 0;

                    // make checkpoints only for completion tasks
                    do_checkpoint = do_checkpoint && slot.task->type == SERVER_TASK_TYPE_COMPLETION;

                    // make a checkpoint of the parts of the memory that cannot be rolled back.
                    // checkpoints are created only if:
                    // - the model uses SWA and we are not using `swa_full`
                    // - the model architecture is marked as recurrent or hybrid
                    //
                    // TODO: try to make this conditional on the context or the memory module, instead of the model type
                    do_checkpoint = do_checkpoint && (
                            llama_model_is_recurrent(model) ||
                            llama_model_is_hybrid(model) ||
                            (llama_model_n_swa(model) > 0 && !params_base.swa_full) ||
                            dsv4_reuse
                            );

                    // deepseek4: a checkpoint every dsv4_stride tokens of a long prompt (the memory holds exactly slot.prompt.n_tokens() tokens here: the previous
                    // batch of this prompt has been decoded). A later request that shares a prefix with this one and diverges further back than the live rollback
                    // restores the newest of them. The distance adapts so that one prompt fills at most n_ctx_checkpoints - 1 of them.
                    if (dsv4_reuse && do_checkpoint && dsv4_stride > 0 && !slot.task->need_embd()) {
                        const int32_t n_cur  = slot.prompt.n_tokens();
                        const int32_t n_task = slot.task->n_tokens();
                        const int32_t room   = std::max(1, params_base.n_ctx_checkpoints - 1);
                        const int32_t stride = std::max(dsv4_stride, (n_task + room - 1) / room);
                        const int32_t last   = slot.prompt.checkpoints.empty() ? 0 : slot.prompt.checkpoints.back().pos_max + 1;
                        // not too close to the previous one (the end-of-prompt checkpoint below covers the last batch)
                        if (n_cur >= 64 && n_cur - last >= stride && n_task > n_cur) {
                            const llama_pos pm = llama_memory_seq_pos_min(llama_get_memory(ctx), slot.id);
                            const llama_pos px = llama_memory_seq_pos_max(llama_get_memory(ctx), slot.id);
                            if (pm >= 0 && px + 1 == n_cur) {
                                slot_make_checkpoint(slot, pm, px);
                            }
                        }
                    }

                    // add prompt tokens for processing in the current batch
                    while (slot.prompt.n_tokens() < slot.task->n_tokens() && batch.n_tokens < n_prompt_lim) {
                        if (slot.dsv4_capture_at > 0 && slot.prompt.n_tokens() == slot.dsv4_capture_at) {
                            break;   // the pool captures the state at exactly this prefix (next step)
                        }
                        // get next token to process
                        llama_token cur_tok = input_tokens[slot.prompt.n_tokens()];
                        if (cur_tok == LLAMA_TOKEN_NULL) {
                            break; // end of text chunk
                        }

                        // if this is an alora request with pre-invocation
                        // tokens that are not cached, we need to stop filling
                        // this batch at those pre-invocation tokens.
                        if (alora_scale > 0 && slot.prompt.n_tokens() == slot.alora_invocation_start - 1) {
                            SLT_DBG(slot, "stop prompt batch filling at (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                            break;
                        }

                        // embedding requires all tokens in the batch to be output
                        common_batch_add(batch,
                            cur_tok,
                            slot.prompt.tokens.pos_next(),
                            { slot.id },
                            slot.task->need_embd());
                        slot.prompt.tokens.push_back(cur_tok);

                        slot.n_prompt_tokens_processed++;

                        // process the last few tokens of the prompt separately in order to allow for a checkpoint to be created.
                        const int n_last = std::min(n_batch, 512);
                        if (do_checkpoint && slot.task->n_tokens() == slot.prompt.n_tokens() + n_last) {
                            break;
                        }
                    }

                    // SLT_INF(slot, "new slot.prompt.tokens: %s\n", slot.slot.prompt.tokens.str().c_str());

                    SLT_INF(slot, "prompt processing progress, n_tokens = %d, batch.n_tokens = %d, progress = %f\n", slot.prompt.n_tokens(), batch.n_tokens, (float) slot.prompt.n_tokens() / slot.task->n_tokens());

                    // entire prompt has been processed
                    if (slot.prompt.n_tokens() == slot.task->n_tokens()) {
                        if (batch.n_tokens == 0) {
                            // Prompt ended with a media chunk (image/audio) and no text
                            // tokens were added to the batch. Media chunk decoding does
                            // not compute next-token logits, so we cannot proceed.
                            SLT_ERR(slot, "prompt ended with a media chunk - no text tokens for logits extraction, n_tokens = %d\n", slot.task->n_tokens());
                            send_error(slot,
                                "Prompt ended with a media chunk (image/audio). The chat template "
                                "must produce at least one text token after any media content for "
                                "the model to generate from.",
                                ERROR_TYPE_SERVER);
                            slot.release();
                            slot.prompt_clear(false);
                            continue;
                        }

                        slot.state = SLOT_STATE_DONE_PROMPT;

                        // extract the logits only for the last token
                        batch.logits[batch.n_tokens - 1] = true;

                        slot.n_decoded = 0;
                        slot.i_batch   = batch.n_tokens - 1;

                        SLT_INF(slot, "prompt done, n_tokens = %d, batch.n_tokens = %d\n", slot.prompt.n_tokens(), batch.n_tokens);

                        slot.init_sampler();

                        const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx), slot.id);
                        const auto pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx), slot.id);

                        // no need for empty or small checkpoints
                        do_checkpoint = do_checkpoint && (pos_min >= 0 && pos_max >= 64);

                        // no need to create checkpoints that are too close together
                        do_checkpoint = do_checkpoint && (slot.prompt.checkpoints.empty() || pos_max > slot.prompt.checkpoints.back().pos_max + 64);

                        if (do_checkpoint) {
                            slot_make_checkpoint(slot, pos_min, pos_max);
                        }
                    }
                }

                if (!slot_batched) {
                    slot_batched = &slot;
                }

                if (batch.n_tokens >= n_batch) {
                    break;
                }
                if (dsv4_ms && batch.n_tokens > n_dec_rows) {
                    break;   // deepseek4 multi-sequence: a prompt chunk is ONE sequence (its own ubatch, the unpadded one-sequence attention)
                }
            }
        }

        SRV_DBG("decoding batch, n_tokens = %d\n", batch.n_tokens);

        if (slot_batched) {
            // apply lora, only need to do it once per batch
            common_set_adapter_lora(ctx, slot_batched->lora);

            // if the lora is temporarily disabled for an alora, re-enable it
            // for next time
            if (alora_scale > 0.0f) {
                SRV_DBG("re-enabling alora with scale %f\n", alora_scale);
                slot_batched->lora[alora_disabled_id].scale = alora_scale;
            }

            llama_set_embeddings(ctx, slot_batched->task->need_embd());
        }

        if (batch.n_tokens == 0) {
            if (!ran_spec_escalate) {
                SRV_WRN("%s", "no tokens to decode\n");
            }
        }

        int32_t i_next = 0;

        // process the created batch of tokens
        for (int32_t i = 0; i < batch.n_tokens; i = i_next) {
            int32_t n_tokens = std::min(n_batch, batch.n_tokens - i);
            if (dsv4_ms && i < n_dec_rows && i + n_tokens > n_dec_rows) {
                n_tokens = n_dec_rows - i;   // the decode rows of the generating slots, then the prompt chunk: two decode calls, never one mixed ubatch
            }

            llama_batch batch_view = {
                n_tokens,
                batch.token    + i,
                nullptr,
                batch.pos      + i,
                batch.n_seq_id + i,
                batch.seq_id   + i,
                batch.logits   + i,
            };

            const int64_t t_zaya_step_start = ggml_time_us();
            llama_set_zaya_single_forward(ctx, (batch_zaya_sf_nv > 0 && i == 0 && n_tokens == batch.n_tokens) ? batch_zaya_sf_nv : 0);
            const int ret = llama_decode(ctx, batch_view);
            if (batch_zaya_sf_nv > 0) {
                llama_set_zaya_single_forward(ctx, 0);
            }

            metrics.on_decoded(slots);

            if (ret != 0) {
                {
                    std::string err;

                    if (n_batch == 1 && ret == 1) {
                        // TODO: try to terminate only the largest active slot/sequence and continue with the rest
                        //       need to remove the tokens from the current batch too
                        err = "Context size has been exceeded.";
                    }

                    if (ret == -1) {
                        err = "Invalid input batch.";
                    }

                    if (ret < -1) {
                        // TODO: update slot state based on llama_memory_seq_pos_min() and llama_memory_seq_pos_max()
                        err = "Compute error.";
                    }

                    if (ret == -5) {
                        // tensor parallelism (Task 24): a reduction found a non-finite value (an overflow in the model arithmetic on this prompt); only this request fails
                        err = "Compute error: a non-finite value appeared in the model's arithmetic for this prompt (the request failed, the service is still up).";
                    }

                    // TODO: handle ret == 2 (abort) when we start aborting

                    if (!err.empty()) {
                        SRV_ERR("%s i = %d, n_batch = %d, ret = %d\n", err.c_str(), i, n_batch, ret);

                        for (auto & slot : slots) {
                            if (slot.is_processing()) {
                                send_error(slot, err);
                                slot.release();

                                // note: it's complicated to keep track of how much of the current batch has been
                                //       processed before the error occurred, so we simply clear the entire context
                                slot.prompt_clear(false);
                            }
                        }

                        break;
                    }
                }

                // retry with half the batch size to try to find a free slot in the KV cache
                if (!try_clear_idle_slots()) {
                    n_batch /= 2;
                }

                SRV_WRN("failed to find free space in the KV cache, retrying with smaller batch size, i = %d, n_batch = %d, ret = %d\n", i, n_batch, ret);

                continue; // continue loop of n_batch
            }

            // move the head of the batch forward with the number of tokens we just processed
            i_next = i + n_tokens;

            // on successful decode, restore the original batch size
            n_batch = llama_n_batch(ctx);

            // handle `n_cmpl > 1` tasks - when the main prompt is processed, activate all child tasks too
            for (auto & slot : slots) {
                if (slot.state == SLOT_STATE_DONE_PROMPT && slot.task->is_parent()) {
                    std::vector<server_slot *> children;
                    for (auto & other : slots) {
                        if (other.state == SLOT_STATE_WAIT_OTHER && slot.task->id == other.task->id_parent) {
                            children.push_back(&other);
                        }
                    }

                    // all children slots should already launched by launch_slots_with_parent_task()
                    // copy state to the child slots
                    for (auto & child : children) {
                        SLT_INF(slot, " - copying state to child %d\n", child->id);

                        GGML_ASSERT(child->state == SLOT_STATE_WAIT_OTHER);

                        if (!slot.copy_state_to(*child, params_base.tp_enabled())) {
                            SLT_ERR(slot, " - the memory refused to copy the state to child %d (tensor parallelism: whole-sequence copy unsupported)\n", child->id);
                            send_error(*child, "n_cmpl > 1: the prompt state could not be copied to this completion's slot", ERROR_TYPE_SERVER);
                            child->release();
                            continue;
                        }
                        child->state = SLOT_STATE_DONE_PROMPT;
                    }
                }
            }

            for (auto & slot : slots) {
                // optionally send prompt processing progress
                if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT) {
                    if (slot.task->params.stream && slot.task->params.return_progress) {
                        send_partial_response(slot, {}, true);
                    }
                }

                if (slot.i_batch < (int) i || slot.i_batch >= (int) (i + n_tokens)) {
                    continue; // continue loop of slots
                }

                if (slot.state == SLOT_STATE_DONE_PROMPT) {
                    if (slot.task->type == SERVER_TASK_TYPE_EMBEDDING) {
                        // prompt evaluated for embedding
                        send_embedding(slot, batch_view);
                        slot.release();
                        slot.i_batch = -1;
                        continue; // continue loop of slots
                    }

                    if (slot.task->type == SERVER_TASK_TYPE_RERANK) {
                        send_rerank(slot, batch_view);
                        slot.release();
                        slot.i_batch = -1;
                        continue; // continue loop of slots
                    }

                    GGML_ASSERT(slot.task->need_sampling());

                    // prompt evaluated for next-token prediction
                    slot.state = SLOT_STATE_GENERATING;

                    if (slot.spec_escalate_active && slot.spec_escalate) {
                        const float    eff_temp = (slot.task->params.sampling.temp > 0.0f) ? slot.task->params.sampling.temp : 0.0f;
                        const uint64_t eff_seed = (slot.task->params.sampling.seed == LLAMA_DEFAULT_SEED)
                                ? (uint64_t) std::random_device{}()
                                : (uint64_t) slot.task->params.sampling.seed;

                        if (slot.spec_escalate->is_remote_verifier() && slot.prompt.n_tokens() >= 1) {
                            // Remote verifier mode: roll back the last prompt token on local draft `ctx`
                            // so even token 0 is verified losslessly against the remote high-precision verifier.
                            const int32_t P = slot.prompt.n_tokens();
                            const llama_token first_anchor = slot.prompt.tokens[P - 1];
                            llama_memory_seq_rm(llama_get_memory(ctx), slot.id, P - 1, -1);
                            slot.prompt.tokens.keep_first((size_t) (P - 1));
                            slot.sampled = first_anchor;
                            slot.i_batch = -1;

                            const int64_t t_current = ggml_time_us();
                            slot.t_start_generation = t_current;
                            slot.t_prompt_processing = std::max<int64_t>(1, t_current - slot.t_start_process_prompt) / 1e3;
                            metrics.on_prompt_eval(slot);

                            if (!slot.spec_escalate->begin_sequence(
                                        slot.prompt.tokens.get_text_tokens(),
                                        eff_temp,
                                        eff_seed,
                                        /*draft_kv_already_synced=*/ true,
                                        { slot.id })) {
                                SLT_ERR(slot, "spec_escalate begin_sequence failed: %s\n",
                                        slot.spec_escalate->last_error().c_str());
                                send_error(slot, "speculative escalation initialization failed", ERROR_TYPE_SERVER);
                                slot.release();
                            }
                            continue;
                        } else {
                            // Local dual-context mode: main `ctx` is the verifier, so token 0 sampled below
                            // is exact verifier output; sync `ctx_draft` to prompt prefix `[0 .. P-1]`.
                            if (!slot.spec_escalate->begin_sequence(
                                        slot.prompt.tokens.get_text_tokens(),
                                        eff_temp,
                                        eff_seed,
                                        /*draft_kv_already_synced=*/ false,
                                        { slot.id })) {
                                SLT_WRN(slot, "spec_escalate draft prefix sync failed (%s); falling back to standard decoding\n",
                                        slot.spec_escalate->last_error().c_str());
                                slot.spec_escalate_active = false;
                            }
                        }
                    } else if (slot.can_speculate()) {
                        common_speculative_begin(slot.spec, slot.prompt.tokens.get_text_tokens());
                    }
                } else if (slot.state != SLOT_STATE_GENERATING) {
                    continue; // continue loop of slots
                }

                if (slot.i_batch_dft.size() > 0) {
                    continue; // sample using speculative decoding
                }

                const int tok_idx = slot.i_batch - i;

                if (dsv4_ms && !dsv4_logits_finite(tok_idx)) {
                    // this sequence produced NaN / inf (under tensor parallelism the F32 all-reduce passes them, in its rows only): abort it alone, the others continue
                    SLT_ERR(slot, "%s", "non-finite logits: the request is aborted and the slot cleared (the other slots continue)\n");
                    send_error(slot, "the model produced non-finite logits for this request");
                    slot.i_batch = -1;
                    slot.release();
                    slot.prompt_clear(false);
                    continue; // continue loop of slots
                }

                llama_token id = common_sampler_sample(slot.smpl.get(), ctx, tok_idx);

                slot.i_batch = -1;

                common_sampler_accept(slot.smpl.get(), id, true);

                // here we have synchronized the llama_context (due to the sampling above), so we can do time measurement
                const int64_t t_current = ggml_time_us();

                if (slot.zaya_sf_bs1_step) {
                    slot.zaya_sf_bs1_step = false;
                    // Skip steps 0..1 (warmup + one-time CUDA/HIP graph capture) when calibrating steady-state bs=1 speed.
                    if (slot.zaya_bs1_steps >= 2) {
                        const double step_tps = 1e6 / (double) std::max<int64_t>(1, t_current - t_zaya_step_start);
                        slot.zaya_bs1_ema_tps = (slot.zaya_bs1_steps == 2)
                            ? step_tps
                            : (0.25 * step_tps + 0.75 * slot.zaya_bs1_ema_tps);
                    }
                    slot.zaya_bs1_steps++;
                    if (slot.zaya_sf_bypass) {
                        if (--slot.zaya_sf_bypass_rem <= 0) {
                            slot.zaya_sf_bypass  = false;
                            slot.zaya_sf_steps   = 0;
                            slot.zaya_sf_ema_tps = 0.0;
                            SLT_DBG(slot, "zaya_sf adaptive: re-probing Single-Forward (bs1=%.1f t/s)\n", slot.zaya_bs1_ema_tps);
                        }
                    }
                }

                slot.n_decoded += 1;

                if (slot.n_decoded == 1) {
                    slot.t_start_generation = t_current;
                    slot.t_prompt_processing = (slot.t_start_generation - slot.t_start_process_prompt) / 1e3;
                    metrics.on_prompt_eval(slot);
                }

                slot.t_token_generation = std::max<int64_t>(1, t_current - slot.t_start_generation) / 1e3;

                completion_token_output result;
                result.tok          = id;
                result.text_to_send = common_token_to_piece(ctx, result.tok, accept_special_token(slot, result.tok));
                result.prob         = 1.0f; // TODO: set it here instead of doing inside populate_token_probs

                if (slot.task->params.sampling.n_probs > 0) {
                    populate_token_probs(slot, result, slot.task->params.post_sampling_probs, params_base.special, tok_idx);
                }

                if (!process_token(result, slot)) {
                    // release slot because of stop condition
                    slot.print_timings();
                    send_final_response(slot);
                    metrics.on_prediction(slot);
                    slot.release();

                    continue;
                }
            }

            // speculative decoding - batch verification
            // Phase 1: sample EVERY slot's verify rows first. The rollback of a slot (checkpoint restore + re-decode of its accepted tokens, below) calls
            // llama_decode, which replaces the logits of the batch: sampling a later slot after it read rows that were no longer there (an abort
            // "batch.logits[i] != true" with --parallel > 1 and a recurrent / hybrid model).
            std::vector<llama_tokens> spec_ids(slots.size());
            for (size_t si = 0; si < slots.size(); ++si) {
                auto & slot = slots[si];
                if (slot.state != SLOT_STATE_GENERATING || slot.i_batch_dft.empty()) {
                    continue;
                }
                spec_ids[si] = common_sampler_sample_and_accept_n(slot.smpl.get(), ctx, slot.i_batch_dft, slot.drafted);
            }
            for (size_t si = 0; si < slots.size(); ++si) {
                auto & slot = slots[si];
                if (slot.state != SLOT_STATE_GENERATING || slot.i_batch_dft.empty()) {
                    continue;
                }

                const size_t n_draft = slot.drafted.size();

                const auto ids = std::move(spec_ids[si]);
                slot.i_batch_dft.clear();
                slot.drafted.clear();

                const size_t n_accepted = ids.size() - 1;
                slot.n_draft_accepted += n_accepted;

                if (!server_bench_rows::get()) {   // bench rows bypass the drafter: it has no current implementation to tell
                    common_speculative_accept(slot.spec, n_accepted);
                }

                // rollback prompt tracking to before draft tokens, then add accepted
                slot.prompt.tokens.keep_first(slot.prompt.n_tokens() - n_draft);
                slot.prompt.tokens.insert({ids.begin(), ids.end() - 1});
                slot.sampled = ids.back();

                auto * mem = llama_get_memory(ctx);

                if (slot.spec_checkpoint) {
                    // hybrid/recurrent model: checkpoint-based rollback
                    if (n_accepted < n_draft) {
                        // rejection: restore recurrent state + attention KV rollback + re-decode accepted
                        //
                        // After checkpoint restore, memory is at the position BEFORE the sampled token
                        // was decoded (checkpoint was saved before batch decode). We need to re-decode:
                        //   1. The sampled token (at the start of this round)
                        //   2. All accepted draft tokens
                        // The correction/bonus token (ids.back()) is stored as slot.sampled for next round.
                        //
                        // prompt tracking after keep_first + insert has:
                        //   [0..P-1] = prompt + prior generation
                        //   [P]     = sampled token (this round's input)
                        //   [P+1..P+n_accepted] = accepted draft tokens
                        // where P = prompt.n_tokens() - ids.size()

                        const llama_pos re_start = slot.prompt.n_tokens() - (int)ids.size();

                        // TEST HOOK (test_qwen4exp_mtp.py RED half, never set in production): skip the recurrent-state restore
                        if (!getenv("LLAMA_SERVER_TEST_SKIP_SPEC_RESTORE")) {
                            llama_memory_checkpoint_restore(mem, slot.spec_checkpoint);
                        }
                        // remove attention KV from re_start onward (not prompt end) to avoid
                        // duplicate entries when re-decoding
                        llama_memory_seq_rm_attn_only(mem, slot.id, re_start, -1);

                        // re-decode: sampled token + accepted tokens in a single batch
                        // (uses prefill/chunked path — much faster than sequential decode)
                        const int re_count = (int)ids.size();
                        {
                            llama_batch vbatch = llama_batch_init(re_count, 0, 1);
                            for (int j = 0; j < re_count; j++) {
                                llama_token tok;
                                if (j == 0) {
                                    tok = slot.prompt.tokens[re_start];
                                } else {
                                    tok = ids[j - 1];
                                }
                                common_batch_add(vbatch, tok, re_start + j, { slot.id }, false);
                            }
                            const int ret = llama_decode(ctx, vbatch);
                            llama_batch_free(vbatch);
                            if (ret != 0) {
                                SLT_ERR(slot, "re-decode batch after rollback failed: %d\n", ret);
                            }
                        }

                        SLT_DBG(slot, "checkpoint rollback: restored + re-decoded %d tokens (sampled + %d accepted)\n", re_count, (int)n_accepted);
                    } else {
                        // full acceptance: recurrent state is correct (batch decoded all correct tokens),
                        // just remove any trailing attention KV beyond what we accepted
                        llama_memory_seq_rm_attn_only(mem, slot.id, slot.prompt.n_tokens(), -1);
                    }

                    llama_memory_checkpoint_free(slot.spec_checkpoint);
                    slot.spec_checkpoint = nullptr;
                } else {
                    // transformer model: standard KV cache rollback (recurrent snapshot rows: also the recurrent state)
                    // TEST HOOK (test_qwen4exp_mtp.py RED half, never set in production): roll the attention cache back but leave the recurrent state advanced
                    const bool red_skip = getenv("LLAMA_SERVER_TEST_SKIP_SPEC_RESTORE") != nullptr;
                    if (red_skip ? !llama_memory_seq_rm_attn_only(mem, slot.id, slot.prompt.n_tokens(), -1)
                                 : !llama_memory_seq_rm(mem, slot.id, slot.prompt.n_tokens(), -1)) {
                        // the memory still holds the rejected draft tokens (or an undefined state): continuing would decode on a state that is not the
                        // prompt's. Drop the slot's memory and prompt cache (the next request reprocesses from scratch) and end this request with an error.
                        SLT_ERR(slot, "speculative rollback to %d tokens failed; clearing the slot and ending the request\n", slot.prompt.n_tokens());
                        slot.prompt_clear(true);
                        send_error(slot, "speculative decoding rollback failed; the slot memory was cleared, retry the request", ERROR_TYPE_SERVER);
                        slot.release();
                        continue;
                    }
                }

                const int32_t sf_nv   = slot.zaya_sf_n_verify;
                const int32_t sf_nc   = slot.zaya_sf_n_canvas;
                const int32_t sf_k    = slot.zaya_sf_draft_len;
                slot.zaya_sf_n_verify = 0;
                slot.zaya_sf_n_canvas = 0;

                const int64_t t_current = ggml_time_us();

                slot.t_token_generation = std::max<int64_t>(1, t_current - slot.t_start_generation) / 1e3;

                for (size_t j = 0; j < ids.size(); ++j) {
                    // one token at a time: process_token() checks the n_predict budget against n_decoded after every token, so adding the whole
                    // accepted run first ended the request at its FIRST token whenever the run reached the limit, and dropped the rest of it
                    slot.n_decoded += 1;
                    completion_token_output result;

                    result.tok          = ids[j];
                    result.text_to_send = common_token_to_piece(ctx, result.tok, accept_special_token(slot, result.tok));
                    result.prob         = 1.0f;

                    if (!process_token(result, slot)) {
                        slot.print_timings();
                        send_final_response(slot);
                        metrics.on_prediction(slot);
                        slot.release();

                        break;
                    }
                }

                if (sf_nc > 0 && slot.state == SLOT_STATE_GENERATING && slot.task) {
                    // Draft the next block from the canvas hidden states ALREADY computed in this Single-Forward pass.
                    slot.zaya_sf_pending_draft = common_speculative_zaya_sf_draft_from_canvas(
                        slot.spec,
                        slot.task->params.speculative,
                        /*canvas_row0=*/ sf_nv,
                        /*n_canvas=*/    sf_nc,
                        /*n_accepted=*/  (int32_t) n_accepted,
                        /*id_last=*/     slot.sampled,
                        /*n_draft=*/     sf_k);

                    if (sf_nv > 1 && slot.zaya_bs1_ema_tps > 0.0) {
                        const int64_t dt_us    = std::max<int64_t>(1, ggml_time_us() - t_zaya_step_start);
                        const double  step_tps = (double) (1 + n_accepted) * 1e6 / (double) dt_us;
                        slot.zaya_sf_ema_tps = (slot.zaya_sf_steps == 0)
                            ? step_tps
                            : (0.35 * step_tps + 0.65 * slot.zaya_sf_ema_tps);
                        slot.zaya_sf_steps++;
                        if (slot.zaya_sf_steps >= 3) {
                            if (slot.zaya_sf_ema_tps < 0.96 * slot.zaya_bs1_ema_tps) {
                                slot.zaya_sf_bypass     = true;
                                slot.zaya_sf_bypass_rem = slot.zaya_sf_cooldown;
                                slot.zaya_sf_cooldown   = std::min<int32_t>(96, slot.zaya_sf_cooldown + 32);
                                slot.zaya_sf_pending_draft.clear();
                                SLT_DBG(slot, "zaya_sf adaptive: switching to bs=1 for %d tokens (sf=%.1f < bs1=%.1f t/s)\n",
                                        slot.zaya_sf_bypass_rem, slot.zaya_sf_ema_tps, slot.zaya_bs1_ema_tps);
                            } else {
                                slot.zaya_sf_cooldown = 32;
                            }
                        }
                    }
                }

                SLT_DBG(slot, "accepted %d/%d draft tokens, new n_tokens = %d\n", (int) n_accepted, (int) n_draft, slot.prompt.n_tokens());
            }
        }

        SRV_DBG("%s", "run slots completed\n");
    }

    int get_slot_n_ctx() {
        return slots.back().n_ctx;
    }

    server_response_reader get_response_reader() {
        return server_response_reader(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
    }
};

//
// server_context (public API)
//

server_context::server_context() : impl(new server_context_impl()) {}
server_context::~server_context() = default;

bool server_context::load_model(const common_params & params) {
    return impl->load_model(params);
}

void server_context::start_loop() {
    auto & params = impl->params_base;
    impl->queue_tasks.start_loop(params.sleep_idle_seconds * 1000);
}

void server_context::terminate() {
    impl->queue_tasks.terminate();
}

llama_context * server_context::get_llama_context() const {
    return impl->ctx;
}

server_response_reader server_context::get_response_reader() {
    return impl->get_response_reader();
}

server_context_meta server_context::get_meta() const {
    auto bos_id = llama_vocab_bos(impl->vocab);
    auto eos_id = llama_vocab_eos(impl->vocab);
    auto bos_token_str = bos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx, bos_id, true) : "";
    auto eos_token_str = eos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx, eos_id, true) : "";

    return server_context_meta {
        /* build_info             */ build_info,
        /* model_name             */ impl->model_name,
        /* model_path             */ impl->params_base.model.path,
        /* has_mtmd               */ impl->mctx != nullptr,
        /* has_inp_image          */ impl->chat_params.allow_image,
        /* has_inp_audio          */ impl->chat_params.allow_audio,
        /* has_inp_video          */ impl->chat_params.allow_video,
        /* json_webui_settings    */ impl->json_webui_settings,
        /* slot_n_ctx             */ impl->get_slot_n_ctx(),
        /* pooling_type           */ llama_pooling_type(impl->ctx),

        /* chat_params            */ impl->chat_params,
        /* chat_template_caps     */ common_chat_templates_get_caps(impl->chat_params.tmpls.get()),

        /* bos_token_str          */ bos_token_str,
        /* eos_token_str          */ eos_token_str,
        /* fim_pre_token          */ llama_vocab_fim_pre(impl->vocab),
        /* fim_sub_token          */ llama_vocab_fim_suf(impl->vocab),
        /* fim_mid_token          */ llama_vocab_fim_mid(impl->vocab),

        /* model_vocab_type       */ llama_vocab_type(impl->vocab),
        /* model_vocab_n_tokens   */ llama_vocab_n_tokens(impl->vocab),
        /* model_n_ctx_train      */ llama_model_n_ctx_train(impl->model),
        /* model_n_embd_inp       */ llama_model_n_embd(impl->model),
        /* model_n_params         */ llama_model_n_params(impl->model),
        /* model_size             */ llama_model_size(impl->model),
    };
}

bool server_context::try_enter_training_mode(int timeout_seconds) {
    impl->training_mode.store(true);

    // Wait for all slots to become idle
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_seconds);

    while (std::chrono::steady_clock::now() < deadline) {
        bool all_idle = true;
        for (auto & slot : impl->slots) {
            if (slot.is_processing()) {
                all_idle = false;
                break;
            }
        }
        if (all_idle) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    // Timeout — cancel training mode
    impl->training_mode.store(false);
    return false;
}

void server_context::exit_training_mode() {
    impl->training_mode.store(false);
}

llama_model * server_context::get_model() const {
    return impl->model;
}

bool server_context::is_mmap_loaded() const {
    return impl->params_base.use_mmap;
}

// generator-like API for HTTP response generation
// may have bypass_sleep = true if the task does not use ctx_server
struct server_res_generator : server_http_res {
    server_response_reader rd;
    server_res_generator(server_queue & queue_tasks, server_response & queue_results, int sleep_idle_seconds, bool bypass_sleep = false)
            : rd(queue_tasks, queue_results, HTTP_POLLING_SECONDS) {
        // fast path in case sleeping is disabled
        bypass_sleep |= sleep_idle_seconds < 0;
        if (!bypass_sleep) {
            queue_tasks.wait_until_no_sleep();
        }
    }
    void ok(const json & response_data) {
        status = 200;
        data = safe_json_to_str(response_data);
    }
    void error(const json & error_data) {
        status = json_value(error_data, "code", 500);
        data = safe_json_to_str({{ "error", error_data }});
    }
};



//
// server_routes
//

std::unique_ptr<server_res_generator> server_routes::handle_completions_impl(
            const server_http_req & req,
            server_task_type type,
            const json & data,
            const std::vector<raw_buffer> & files,
            task_response_type res_type) {
    GGML_ASSERT(type == SERVER_TASK_TYPE_COMPLETION || type == SERVER_TASK_TYPE_INFILL);

    auto res = create_response();
    auto completion_id = gen_chatcmplid();
    auto & rd = res->rd;

    try {
        std::vector<server_task> tasks;

        const auto & prompt = data.at("prompt");
        // TODO: this log can become very long, put it behind a flag or think about a more compact format
        //SRV_DBG("Prompt: %s\n", prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());

        // process prompt
        std::vector<server_tokens> inputs;

        if (res_type != TASK_RESPONSE_TYPE_NONE && ctx_server.mctx != nullptr) {
            // This is the case used by OAI compatible chat path with MTMD. TODO It can be moved to the path below.
            inputs.push_back(process_mtmd_prompt(ctx_server.mctx, prompt.get<std::string>(), files));
        } else {
            // Everything else, including multimodal completions.
            inputs = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, true, true);
        }

        // tasks.reserve(inputs.size()); // TODO: this is inaccurate due to child tasks

        for (size_t i = 0; i < inputs.size(); i++) {
            server_task task = server_task(type);

            task.id = rd.get_new_id();

            task.tokens = std::move(inputs[i]);
            task.params = server_task::params_from_json_cmpl(
                    ctx_server.vocab,
                    params,
                    meta->slot_n_ctx,
                    data);
            task.id_slot = json_value(data, "id_slot", -1);

            // pre-computed embedding input (Visionator)
            if (data.contains("embedding_input") && data["embedding_input"].is_array() && !data["embedding_input"].empty()) {
                task.embedding_input = data["embedding_input"].get<std::vector<float>>();
                const int n_embd = meta->model_n_embd_inp;
                if (task.embedding_input.size() % n_embd != 0) {
                    throw std::runtime_error(
                        "embedding_input length " + std::to_string(task.embedding_input.size()) +
                        " not divisible by model dimension " + std::to_string(n_embd));
                }
            }

            // OAI-compat
            task.params.res_type          = res_type;
            task.params.oaicompat_cmpl_id = completion_id;
            task.params.oaicompat_model   = meta->model_name;

            // prepare child tasks
            if (task.params.n_cmpl > 1) {
                int n_children = task.params.n_cmpl - 1;
                for (int j = 0; j < n_children; j++) {
                    task.add_child(task.id, rd.get_new_id());
                }
            }

            tasks.push_back(std::move(task));
        }

        rd.post_tasks(std::move(tasks));
    } catch (const std::exception & e) {
        res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool stream = json_value(data, "stream", false);

    if (!stream) {
        // non-stream, wait for the results
        auto all_results = rd.wait_for_all(req.should_stop);
        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        } else {
            json arr = json::array();
            for (auto & res : all_results.results) {
                GGML_ASSERT(dynamic_cast<server_task_result_cmpl_final*>(res.get()) != nullptr);
                arr.push_back(res->to_json());
            }
            GGML_ASSERT(!arr.empty() && "empty results");
            if (arr.size() == 1) {
                // if single request, return single object instead of array
                res->ok(arr[0]);
            } else if (res_type == TASK_RESPONSE_TYPE_OAI_CHAT || res_type == TASK_RESPONSE_TYPE_OAI_CMPL) {
                // if multiple results in OAI format, we need to re-format them
                json & choices = arr[0]["choices"];
                for (size_t i = 1; i < arr.size(); i++) {
                    choices.push_back(std::move(arr[i]["choices"][0]));
                }
                res->ok(arr[0]);
            } else {
                // multi-results, non-OAI compat
                res->ok(arr);
            }
        }
    } else {
        // in streaming mode, the first error must be treated as non-stream response
        // this is to match the OAI API behavior
        // ref: https://github.com/ggml-org/llama.cpp/pull/16486#discussion_r2419657309
        auto first_result = rd.next(req.should_stop);
        if (first_result == nullptr) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }

        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }

        GGML_ASSERT(
            dynamic_cast<server_task_result_cmpl_partial*>(first_result.get()) != nullptr ||
            dynamic_cast<server_task_result_cmpl_final*>  (first_result.get()) != nullptr
        );

        // next responses are streamed
        // to be sent immediately
        json first_result_json = first_result->to_json();
        if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
            res->data = format_anthropic_sse(first_result_json);
        } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
            res->data = format_oai_resp_sse(first_result_json);
        } else {
            res->data = format_oai_sse(first_result_json);
        }
        res->status = 200;
        res->content_type = "text/event-stream";
        res->next = [res_this = res.get(), res_type, &req](std::string & output) -> bool {
            static auto format_error = [](task_response_type res_type, const json & res_json) {
                if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                    return format_anthropic_sse({
                        {"event", "error"},
                        {"data", res_json},
                    });
                } else {
                    return format_oai_sse(json {{ "error", res_json }});
                }
            };

            try {
                if (req.should_stop()) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    return false; // should_stop condition met
                }

                if (!res_this->data.empty()) {
                    // flush the first chunk
                    output = std::move(res_this->data);
                    res_this->data.clear();
                    return true;
                }

                server_response_reader & rd = res_this->rd;

                // check if there is more data
                if (!rd.has_next()) {
                    switch (res_type) {
                        case TASK_RESPONSE_TYPE_NONE:
                        case TASK_RESPONSE_TYPE_OAI_RESP:
                        case TASK_RESPONSE_TYPE_ANTHROPIC:
                            output = "";
                            break;

                        default:
                            output = "data: [DONE]\n\n";
                            break;
                    }
                    SRV_DBG("%s", "all results received, terminating stream\n");
                    return false; // no more data, terminate
                }

                // receive subsequent results
                auto result = rd.next(req.should_stop);
                if (result == nullptr) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    GGML_ASSERT(req.should_stop());
                    return false; // should_stop condition met
                }

                // send the results
                if (result->is_error()) {
                    json res_json = result->to_json();
                    output = format_error(res_type, res_json);
                    SRV_DBG("%s", "error received during streaming, terminating stream\n");
                    return false; // terminate on error
                } else {
                    GGML_ASSERT(
                        dynamic_cast<server_task_result_cmpl_partial*>(result.get()) != nullptr
                        || dynamic_cast<server_task_result_cmpl_final*>(result.get()) != nullptr
                    );
                    json res_json = result->to_json();
                    if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                        output = format_anthropic_sse(res_json);
                    } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
                        output = format_oai_resp_sse(res_json);
                    } else {
                        output = format_oai_sse(res_json);
                    }
                }

                // has next data, continue
                return true;

            } catch (const std::exception & e) {
                json error_json = format_error_response(e.what(), ERROR_TYPE_SERVER);
                output = format_error(res_type, error_json);

                // terminate on exception
                return false;
            }
        };
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::create_response(bool bypass_sleep) {
    return std::make_unique<server_res_generator>(queue_tasks, queue_results, params.sleep_idle_seconds, bypass_sleep);
}

server_routes::server_routes(const common_params & params, server_context & ctx_server)
        : params(params),
          ctx_server(*ctx_server.impl),
          queue_tasks(ctx_server.impl->queue_tasks),
          queue_results(ctx_server.impl->queue_results) {
    init_routes();
}

void server_routes::init_routes() {
    // IMPORTANT: all lambda functions must start with create_response()
    // this is to ensure that the server_res_generator can handle sleeping case correctly

    this->get_health = [this](const server_http_req &) {
        // error and loading states are handled by middleware
        auto res = create_response(true);

        // this endpoint can be accessed during sleeping
        // the next LOC is to avoid someone accidentally use ctx_server
        bool ctx_server; // do NOT delete this line
        GGML_UNUSED(ctx_server);

        res->ok({{"status", "ok"}});
        return res;
    };

    this->get_version = [this](const server_http_req &) {
        auto res = create_response(true);

        bool ctx_server;
        GGML_UNUSED(ctx_server);

        res->ok({
            {"build_number", LLAMA_BUILD_NUMBER},
            {"commit",       LLAMA_COMMIT},
            {"compiler",     LLAMA_COMPILER},
            {"build_target", LLAMA_BUILD_TARGET},
            {"build_date",   __DATE__},
            {"build_time",   __TIME__},
            {"build_info",   build_info},
        });
        return res;
    };

    // ── WHAT THE MACHINE IS DOING ───────────────────────────────────────────
    //
    // The config sidebar could report context usage and nothing else, because
    // nothing exposed device memory: /metrics is Prometheus text about request
    // counters, and /slots describes contexts, not hardware.
    //
    // EVERY DEVICE, not just the first GPU. This fleet has CUDA, ROCm and
    // Vulkan hosts, and a machine can register a non-CUDA GPU ahead of a CUDA
    // one; reporting only device 0 would describe the wrong card. Host memory
    // and load come from /proc, which is Linux-only: on any other platform the
    // fields are absent rather than zero, because zero is a measurement and
    // absent is the truth.
    this->get_system_stats = [this](const server_http_req &) {
        auto res = create_response(true);

        bool ctx_server;
        GGML_UNUSED(ctx_server);

        json devices = json::array();
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (!dev) { continue; }
            size_t dfree = 0, dtotal = 0;
            ggml_backend_dev_memory(dev, &dfree, &dtotal);
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            const char * backend = reg ? ggml_backend_reg_name(reg) : "";
            const char * name = ggml_backend_dev_name(dev);
            const char * desc = ggml_backend_dev_description(dev);
            devices.push_back({
                {"name",        name ? name : ""},
                {"description", desc ? desc : ""},
                {"backend",     backend ? backend : ""},
                {"gpu",         ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU},
                {"memory_free_bytes",  (uint64_t) dfree},
                {"memory_total_bytes", (uint64_t) dtotal},
            });
        }

        json host = json::object();
#if defined(__linux__)
        // MemAvailable, not MemFree: free memory excludes reclaimable cache and
        // so reads as alarming on any healthy machine.
        if (FILE * f = fopen("/proc/meminfo", "r")) {
            char   line[256];
            uint64_t total_kb = 0, avail_kb = 0;
            while (fgets(line, sizeof(line), f)) {
                if (sscanf(line, "MemTotal: %lu kB", &total_kb) == 1) { continue; }
                if (sscanf(line, "MemAvailable: %lu kB", &avail_kb) == 1) { continue; }
            }
            fclose(f);
            if (total_kb) {
                host["memory_total_bytes"]     = total_kb * 1024ull;
                host["memory_available_bytes"] = avail_kb * 1024ull;
            }
        }
        // The 1/5/15 minute run queue. A load average is not a percentage and
        // is not labelled as one; the client divides by cpu_count if it wants
        // to draw a bar.
        if (FILE * f = fopen("/proc/loadavg", "r")) {
            double l1 = 0, l5 = 0, l15 = 0;
            if (fscanf(f, "%lf %lf %lf", &l1, &l5, &l15) == 3) {
                host["load_1m"]  = l1;
                host["load_5m"]  = l5;
                host["load_15m"] = l15;
            }
            fclose(f);
        }
#endif
        host["cpu_count"] = (int) std::thread::hardware_concurrency();

        res->ok({
            {"object",  "system_stats"},
            {"devices", devices},
            {"host",    host},
        });
        return res;
    };

    this->get_metrics = [this](const server_http_req & req) {
        auto res = create_response();
        if (!params.endpoint_metrics) {
            res->error(format_error_response("This server does not support metrics endpoint. Start it with `--metrics`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // request slots data using task queue
        {
            server_task task(SERVER_TASK_TYPE_METRICS);
            task.id = res->rd.get_new_id();
            res->rd.post_task(std::move(task), true); // high-priority task
        }

        // get the result
        auto result = res->rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        // TODO: get rid of this dynamic_cast
        auto res_task = dynamic_cast<server_task_result_metrics*>(result.get());
        GGML_ASSERT(res_task != nullptr);

        // metrics definition: https://prometheus.io/docs/practices/naming/#metric-names
        json all_metrics_def = json {
            {"counter", {{
                    {"name",  "prompt_tokens_total"},
                    {"help",  "Number of prompt tokens processed."},
                    {"value",  (uint64_t) res_task->n_prompt_tokens_processed_total}
            }, {
                    {"name",  "prompt_seconds_total"},
                    {"help",  "Prompt process time"},
                    {"value",  (uint64_t) res_task->t_prompt_processing_total / 1.e3}
            }, {
                    {"name",  "tokens_predicted_total"},
                    {"help",  "Number of generation tokens processed."},
                    {"value",  (uint64_t) res_task->n_tokens_predicted_total}
            }, {
                    {"name",  "tokens_predicted_seconds_total"},
                    {"help",  "Predict process time"},
                    {"value",  (uint64_t) res_task->t_tokens_generation_total / 1.e3}
            }, {
                    {"name",  "n_decode_total"},
                    {"help",  "Total number of llama_decode() calls"},
                    {"value",  res_task->n_decode_total}
            }, {
                    {"name",  "n_tokens_max"},
                    {"help",  "Largest observed n_tokens."},
                    {"value",  res_task->n_tokens_max}
            }, {
                    {"name",  "n_busy_slots_per_decode"},
                    {"help",  "Average number of busy slots per llama_decode() call"},
                    {"value",  (float) res_task->n_busy_slots_total / std::max((float) res_task->n_decode_total, 1.f)}
            }}},
            {"gauge", {{
                    {"name",  "prompt_tokens_seconds"},
                    {"help",  "Average prompt throughput in tokens/s."},
                    {"value",  res_task->n_prompt_tokens_processed ? 1.e3 / res_task->t_prompt_processing * res_task->n_prompt_tokens_processed : 0.}
            },{
                    {"name",  "predicted_tokens_seconds"},
                    {"help",  "Average generation throughput in tokens/s."},
                    {"value",  res_task->n_tokens_predicted ? 1.e3 / res_task->t_tokens_generation * res_task->n_tokens_predicted : 0.}
            },{
                    {"name",  "requests_processing"},
                    {"help",  "Number of requests processing."},
                    {"value",  (uint64_t) res_task->n_processing_slots}
            },{
                    {"name",  "requests_deferred"},
                    {"help",  "Number of requests deferred."},
                    {"value",  (uint64_t) res_task->n_tasks_deferred}
            }}}
        };

        std::stringstream prometheus;

        for (const auto & el : all_metrics_def.items()) {
            const auto & type        = el.key();
            const auto & metrics_def = el.value();

            for (const auto & metric_def : metrics_def) {
                const std::string name = metric_def.at("name");
                const std::string help = metric_def.at("help");

                auto value = json_value(metric_def, "value", 0.);
                prometheus << "# HELP llamacpp:" << name << " " << help  << "\n"
                            << "# TYPE llamacpp:" << name << " " << type  << "\n"
                            << "llamacpp:"        << name << " " << value << "\n";
            }
        }

        res->headers["Process-Start-Time-Unix"] = std::to_string(res_task->t_start);
        res->content_type = "text/plain; version=0.0.4";
        res->status = 200;
        res->data = prometheus.str();
        return res;
    };

    this->get_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (!params.endpoint_slots) {
            res->error(format_error_response("This server does not support slots endpoint. Start it with `--slots`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // request slots data using task queue
        {
            server_task task(SERVER_TASK_TYPE_METRICS);
            task.id = res->rd.get_new_id();
            res->rd.post_task(std::move(task), true); // high-priority task
        }

        // get the result
        auto result = res->rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        // TODO: get rid of this dynamic_cast
        auto * res_task = dynamic_cast<server_task_result_metrics*>(result.get());
        GGML_ASSERT(res_task != nullptr);

        // optionally return "fail_on_no_slot" error
        if (!req.get_param("fail_on_no_slot").empty()) {
            if (res_task->n_idle_slots == 0) {
                res->error(format_error_response("no slot available", ERROR_TYPE_UNAVAILABLE));
                return res;
            }
        }

        res->ok(res_task->slots_data);
        return res;
    };

    this->post_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (params.slot_save_path.empty()) {
            res->error(format_error_response("This server does not support slots action. Start it with `--slot-save-path`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::string id_slot_str = req.get_param("id_slot");

        int id_slot;
        try {
            id_slot = std::stoi(id_slot_str);
        } catch (const std::exception &) {
            res->error(format_error_response("Invalid slot ID", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        std::string action = req.get_param("action");

        if (action == "save") {
            return handle_slots_save(req, id_slot);
        }
        if (action == "restore") {
            return handle_slots_restore(req, id_slot);
        }
        if (action == "erase") {
            return handle_slots_erase(req, id_slot);
        }

        res->error(format_error_response("Invalid action", ERROR_TYPE_INVALID_REQUEST));
        return res;
    };

    this->get_props = [this](const server_http_req &) {
        auto res = create_response(true);

        // this endpoint can be accessed during sleeping
        // the next LOC is to avoid someone accidentally use ctx_server
        bool ctx_server; // do NOT delete this line
        GGML_UNUSED(ctx_server);

        task_params tparams;
        tparams.sampling = params.sampling;
        json default_generation_settings_for_props = json {
            { "params", tparams.to_json(true) },
            { "n_ctx",  meta->slot_n_ctx },
        };

        std::string tmpl_default = common_chat_templates_source(meta->chat_params.tmpls.get(), "");
        std::string tmpl_tools   = common_chat_templates_source(meta->chat_params.tmpls.get(), "tool_use");

        json props = {
            { "default_generation_settings", default_generation_settings_for_props },
            { "total_slots",                 params.n_parallel },
            { "model_alias",                 meta->model_name },
            { "model_path",                  meta->model_path },
            { "modalities",                  json {
                {"vision", meta->has_inp_image},
                {"audio",  meta->has_inp_audio},
                {"video",  meta->has_inp_video},
            } },
            // Workspace routes are available without a resident generation model.
            { "workspace_support",           json {
                {"images", true},
                {"videos", true},
            } },
            { "capabilities",                json {
                {"images", !params.diffusion_model.empty()},
                {"videos", !params.video_model.empty() || !params.diffusion_model.empty()},
                {"lora",   true},
            } },
            { "endpoint_slots",              params.endpoint_slots },
            { "endpoint_props",              params.endpoint_props },
            { "endpoint_metrics",            params.endpoint_metrics },
            { "webui",                       params.webui },
            { "webui_settings",              meta->json_webui_settings },
            { "chat_template",               tmpl_default },
            { "chat_template_caps",          meta->chat_template_caps },
            { "bos_token",                   meta->bos_token_str },
            { "eos_token",                   meta->eos_token_str },
            { "build_info",                  meta->build_info },
            { "is_sleeping",                 queue_tasks.is_sleeping() },
        };
        if (params.use_jinja) {
            if (!tmpl_tools.empty()) {
                props["chat_template_tool_use"] = tmpl_tools;
            }
        }
        res->ok(props);
        return res;
    };

    this->post_props = [this](const server_http_req &) {
        auto res = create_response();
        if (!params.endpoint_props) {
            res->error(format_error_response("This server does not support changing global properties. Start it with `--props`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }
        // update any props here

        res->ok({{ "success", true }});
        return res;
    };

    this->get_api_show = [this](const server_http_req &) {
        auto res = create_response();
        std::string tmpl_default = common_chat_templates_source(meta->chat_params.tmpls.get(), "");
        json data = {
            {
                "model_info", {
                    { "llama.context_length", meta->slot_n_ctx },
                }
            },
            {"modelfile", ""},
            {"parameters", ""},
            {"template", tmpl_default},
            {"details", {
                {"parent_model", ""},
                {"format", "gguf"},
                {"family", ""},
                {"families", {""}},
                {"parameter_size", ""},
                {"quantization_level", ""}
            }},
            {"model_info", ""},
            {"capabilities", meta->has_mtmd ? json({"completion","multimodal"}) : json({"completion"})}
        };

        res->ok(data);
        return res;
    };

    this->post_infill = [this](const server_http_req & req) {
        auto res = create_response();
        // check model compatibility
        std::string err;
        if (llama_vocab_fim_pre(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "prefix token is missing. ";
        }
        if (llama_vocab_fim_suf(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "suffix token is missing. ";
        }
        if (llama_vocab_fim_mid(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "middle token is missing. ";
        }
        if (!err.empty()) {
            res->error(format_error_response(string_format("Infill is not supported by this model: %s", err.c_str()), ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // validate input
        json data = json::parse(req.body);
        if (data.contains("prompt") && !data.at("prompt").is_string()) {
            // prompt is optional
            res->error(format_error_response("\"prompt\" must be a string", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        if (!data.contains("input_prefix")) {
            res->error(format_error_response("\"input_prefix\" is required", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        if (!data.contains("input_suffix")) {
            res->error(format_error_response("\"input_suffix\" is required", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        if (data.contains("input_extra") && !data.at("input_extra").is_array()) {
            // input_extra is optional
            res->error(format_error_response("\"input_extra\" must be an array of {\"filename\": string, \"text\": string}", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        json input_extra = json_value(data, "input_extra", json::array());
        for (const auto & chunk : input_extra) {
            // { "text": string, "filename": string }
            if (!chunk.contains("text") || !chunk.at("text").is_string()) {
                res->error(format_error_response("extra_context chunk must contain a \"text\" field with a string value", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            // filename is optional
            if (chunk.contains("filename") && !chunk.at("filename").is_string()) {
                res->error(format_error_response("extra_context chunk's \"filename\" field must be a string", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
        }
        data["input_extra"] = input_extra; // default to empty array if it's not exist

        std::string prompt = json_value(data, "prompt", std::string());
        std::vector<server_tokens> tokenized_prompts = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, false, true);
        SRV_DBG("creating infill tasks, n_prompts = %d\n", (int) tokenized_prompts.size());
        data["prompt"] = format_prompt_infill(
            ctx_server.vocab,
            data.at("input_prefix"),
            data.at("input_suffix"),
            data.at("input_extra"),
            params.n_batch,
            params.n_predict,
            meta->slot_n_ctx,
            params.spm_infill,
            tokenized_prompts[0].get_text_tokens() // TODO: this could maybe be multimodal.
        );

        std::vector<raw_buffer> files; // dummy
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_INFILL,
            data,
            files,
            TASK_RESPONSE_TYPE_NONE); // infill is not OAI compatible
    };

    this->post_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_NONE);
    };

    this->post_completions_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_OAI_CMPL);
    };

    this->post_chat_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = json::parse(req.body);
        json body_parsed = oaicompat_chat_params_parse(
            body,
            meta->chat_params,
            files);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_CHAT);
    };

    this->post_ocr = [this](const server_http_req & req) {
        json body = json::parse(req.body);

        // Extract OCR parameters
        std::string task       = body.value("task", "text");
        std::string output_fmt = body.value("output_format", "markdown");
        bool stream            = body.value("stream", false);
        int max_tokens         = body.value("max_tokens", 8192);
        std::string image_url  = body.value("image_url", "");

        if (image_url.empty()) {
            throw std::invalid_argument("image_url is required");
        }

        // Map task to prompt
        std::string prompt;
        if (task == "table") {
            prompt = "Table Recognition:";
        } else if (task == "formula") {
            prompt = "Formula Recognition:";
        } else {
            prompt = "Text Recognition:";
        }

        if (output_fmt == "json") {
            prompt += " Output as JSON.";
        }

        // Construct chat completions request
        json messages = json::array({
            {
                {"role", "user"},
                {"content", json::array({
                    {{"type", "image_url"}, {"image_url", {{"url", image_url}}}},
                    {{"type", "text"}, {"text", prompt}}
                })}
            }
        });

        json chat_body = {
            {"messages", messages},
            {"stream", stream},
            {"max_tokens", max_tokens}
        };

        std::vector<raw_buffer> files;
        json body_parsed = oaicompat_chat_params_parse(chat_body, meta->chat_params, files);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_CHAT);
    };

    this->post_responses_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = convert_responses_to_chatcmpl(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: OpenAI Responses -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        json body_parsed = oaicompat_chat_params_parse(
            body,
            meta->chat_params,
            files);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_RESP);
    };

    this->post_anthropic_messages = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = convert_anthropic_to_oai(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: Anthropic -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        json body_parsed = oaicompat_chat_params_parse(
            body,
            meta->chat_params,
            files);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_ANTHROPIC);
    };

    this->post_anthropic_count_tokens = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = convert_anthropic_to_oai(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: Anthropic -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        json body_parsed = oaicompat_chat_params_parse(
            body,
            meta->chat_params,
            files);

        json prompt = body_parsed.at("prompt");
        llama_tokens tokens = tokenize_mixed(ctx_server.vocab, prompt, true, true);
        res->ok({{"input_tokens", static_cast<int>(tokens.size())}});
        return res;
    };

    // same with handle_chat_completions, but without inference part
    this->post_apply_template = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy, unused
        json body = json::parse(req.body);
        json data = oaicompat_chat_params_parse(
            body,
            meta->chat_params,
            files);
        res->ok({{ "prompt", std::move(data.at("prompt")) }});
        return res;
    };

    this->get_models = [this](const server_http_req &) {
        auto res = create_response(true);

        // this endpoint can be accessed during sleeping
        // the next LOC is to avoid someone accidentally use ctx_server
        bool ctx_server; // do NOT delete this line
        GGML_UNUSED(ctx_server);

        json models = {
            {"models", {
                {
                    {"name",  meta->model_name},
                    {"model", meta->model_name},
                    {"modified_at", ""},
                    {"size", ""},
                    {"digest", ""}, // dummy value, llama.cpp does not support managing model file's hash
                    {"type", "model"},
                    {"description", ""},
                    {"tags", {""}},
                    {"capabilities", meta->has_mtmd ? json({"completion","multimodal"}) : json({"completion"})},
                    {"parameters", ""},
                    {"details", {
                        {"parent_model", ""},
                        {"format", "gguf"},
                        {"family", ""},
                        {"families", {""}},
                        {"parameter_size", ""},
                        {"quantization_level", ""}
                    }}
                }
            }},
            {"object", "list"},
            {"data", {
                {
                    {"id",       meta->model_name},
                    {"object",   "model"},
                    {"created",  std::time(0)},
                    {"owned_by", "llamacpp"},
                    {"meta",     {
                        {"vocab_type",  meta->model_vocab_type},
                        {"n_vocab",     meta->model_vocab_n_tokens},
                        {"n_ctx_train", meta->model_n_ctx_train},
                        {"n_embd",      meta->model_n_embd_inp},
                        {"n_params",    meta->model_n_params},
                        {"size",        meta->model_size},
                    }},
                },
            }}
        };

        res->ok(models);
        return res;
    };

    this->post_tokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        json tokens_response = json::array();
        if (body.count("content") != 0) {
            const bool add_special = json_value(body, "add_special", false);
            const bool parse_special = json_value(body, "parse_special", true);
            const bool with_pieces = json_value(body, "with_pieces", false);

            llama_tokens tokens = tokenize_mixed(ctx_server.vocab, body.at("content"), add_special, parse_special);

            if (with_pieces) {
                for (const auto& token : tokens) {
                    std::string piece = common_token_to_piece(ctx_server.vocab, token);
                    json piece_json;

                    // Check if the piece is valid UTF-8
                    if (is_valid_utf8(piece)) {
                        piece_json = piece;
                    } else {
                        // If not valid UTF-8, store as array of byte values
                        piece_json = json::array();
                        for (unsigned char c : piece) {
                            piece_json.push_back(static_cast<int>(c));
                        }
                    }

                    tokens_response.push_back({
                        {"id", token},
                        {"piece", piece_json}
                    });
                }
            } else {
                tokens_response = tokens;
            }
        }

        res->ok(json{{"tokens", std::move(tokens_response)}});
        return res;
    };

    this->post_detokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        std::string content;
        if (body.count("tokens") != 0) {
            const llama_tokens tokens = body.at("tokens");
            content = tokens_to_str(ctx_server.vocab, tokens);
        }

        res->ok(json{{"content", std::move(content)}});
        return res;
    };

    this->post_embeddings = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_NONE);
    };

    this->post_embeddings_oai = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_OAI_EMBD);
    };

    this->post_rerank = [this](const server_http_req & req) {
        auto res = create_response();
        if (!params.embedding || params.pooling_type != LLAMA_POOLING_TYPE_RANK) {
            res->error(format_error_response("This server does not support reranking. Start it with `--reranking`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        const json body = json::parse(req.body);

        // if true, use TEI API format, otherwise use Jina API format
        // Jina: https://jina.ai/reranker/
        // TEI: https://huggingface.github.io/text-embeddings-inference/#/Text%20Embeddings%20Inference/rerank
        bool is_tei_format = body.contains("texts");

        json query;
        if (body.count("query") == 1) {
            query = body.at("query");
            if (!query.is_string()) {
                res->error(format_error_response("\"query\" must be a string", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
        } else {
            res->error(format_error_response("\"query\" must be provided", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        std::vector<std::string> documents = json_value(body, "documents",
                                             json_value(body, "texts", std::vector<std::string>()));
        if (documents.empty()) {
            res->error(format_error_response("\"documents\" must be a non-empty string array", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        int top_n = json_value(body, "top_n", (int)documents.size());

        // create and queue the task
        json responses = json::array();
        auto & rd = res->rd;
        {
            std::vector<server_task> tasks;
            tasks.reserve(documents.size());
            for (size_t i = 0; i < documents.size(); i++) {
                auto tmp = format_prompt_rerank(ctx_server.model, ctx_server.vocab, ctx_server.mctx, query, documents[i]);
                server_task task = server_task(SERVER_TASK_TYPE_RERANK);
                task.id     = rd.get_new_id();
                task.tokens = std::move(tmp);
                tasks.push_back(std::move(task));
            }
            rd.post_tasks(std::move(tasks));
        }

        // wait for the results
        auto all_results = rd.wait_for_all(req.should_stop);

        // collect results
        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        } else {
            for (auto & res : all_results.results) {
                GGML_ASSERT(dynamic_cast<server_task_result_rerank*>(res.get()) != nullptr);
                responses.push_back(res->to_json());
            }
        }

        // write JSON response
        json root = format_response_rerank(
            body,
            meta->model_name,
            responses,
            is_tei_format,
            documents,
            top_n);

        res->ok(root);
        return res;
    };

    this->get_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_GET_LORA);
            task.id = rd.get_new_id();
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_get_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };

    this->post_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        if (!body.is_array()) {
            res->error(format_error_response("Request body must be an array", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;

        // Parse extended format: supports both {"id": N, "scale": F} and {"path": "...", "scale": F}
        auto entries = parse_lora_request_ext(body);

        // First, load any new adapters specified by path
        for (const auto & entry : entries) {
            if (entry.path.empty()) {
                continue;
            }
            rd.reset(); // allow reuse for next sequential task
            server_task task(SERVER_TASK_TYPE_LOAD_LORA);
            task.id = rd.get_new_id();
            task.load_lora_path  = entry.path;
            task.load_lora_scale = entry.scale;
            rd.post_task(std::move(task));

            auto result = rd.next(req.should_stop);
            if (!result) {
                GGML_ASSERT(req.should_stop());
                return res;
            }
            if (result->is_error()) {
                res->error(result->to_json());
                return res;
            }
        }

        // Then, apply scale updates for ID-based entries
        std::map<int, float> id_scales;
        for (const auto & entry : entries) {
            if (entry.id >= 0) {
                id_scales[entry.id] = entry.scale;
            }
        }
        if (!id_scales.empty()) {
            rd.reset(); // allow reuse after LOAD_LORA tasks above
            server_task task(SERVER_TASK_TYPE_SET_LORA);
            task.id = rd.get_new_id();
            task.set_lora = id_scales;
            rd.post_task(std::move(task));

            auto result = rd.next(req.should_stop);
            if (!result) {
                GGML_ASSERT(req.should_stop());
                return res;
            }
            if (result->is_error()) {
                res->error(result->to_json());
                return res;
            }
        }

        res->ok(json{{"success", true}});
        return res;
    };

    this->post_spec_verify_tree = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        server_spec_verify_tree_request vreq;
        std::string err;
        if (!server_spec_verify_tree_request_from_json(body, vreq, err)) {
            res->error(format_error_response(err, ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_SPEC_VERIFY_TREE);
            task.id = rd.get_new_id();
            task.spec_verify.prefix_tokens = std::move(vreq.prefix_tokens);
            task.spec_verify.tree_tokens   = std::move(vreq.tree_tokens);
            task.spec_verify.tree_parents  = std::move(vreq.tree_parents);
            task.spec_verify.top_k         = vreq.top_k;
            rd.post_task(std::move(task));
        }

        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res;
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        res->ok(result->to_json());
        return res;
    };
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_save(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_SAVE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_restore(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_RESTORE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_save_load*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_erase(const server_http_req & req, int id_slot) {
    auto res = create_response();
    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_ERASE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot = id_slot;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_erase*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_embeddings_impl(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    if (!params.embedding) {
        res->error(format_error_response("This server does not support embeddings. Start it with `--embeddings`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    if (res_type != TASK_RESPONSE_TYPE_NONE && meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
        res->error(format_error_response("Pooling type 'none' is not OAI compatible. Please use a different pooling type", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const json body = json::parse(req.body);

    // for the shape of input/content, see tokenize_input_prompts()
    json prompt;
    if (body.count("input") != 0) {
        prompt = body.at("input");
    } else if (body.contains("content")) {
        res_type = TASK_RESPONSE_TYPE_NONE; // "content" field is not OAI compatible
        prompt = body.at("content");
    } else {
        res->error(format_error_response("\"input\" or \"content\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool use_base64 = false;
    if (body.count("encoding_format") != 0) {
        const std::string & format = body.at("encoding_format");
        if (format == "base64") {
            use_base64 = true;
        } else if (format != "float") {
            res->error(format_error_response("The format to return the embeddings in. Can be either float or base64", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    auto tokenized_prompts = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, true, true);
    for (const auto & tokens : tokenized_prompts) {
        // this check is necessary for models that do not add BOS token to the input
        if (tokens.empty()) {
            res->error(format_error_response("Input content cannot be empty", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int embd_normalize = 2; // default to Euclidean/L2 norm
    if (body.count("embd_normalize") != 0) {
        embd_normalize = body.at("embd_normalize");
        if (meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
            SRV_DBG("embd_normalize is not supported by pooling type %d, ignoring it\n", meta->pooling_type);
        }
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        for (size_t i = 0; i < tokenized_prompts.size(); i++) {
            server_task task = server_task(SERVER_TASK_TYPE_EMBEDDING);

            task.id     = rd.get_new_id();
            task.tokens = std::move(tokenized_prompts[i]);

            // OAI-compat
            task.params.res_type = res_type;
            task.params.embd_normalize = embd_normalize;

            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_embd*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = res_type == TASK_RESPONSE_TYPE_OAI_EMBD
        ? format_embeddings_response_oaicompat(body, meta->model_name, responses, use_base64)
        : json(responses);
    res->ok(root);
    return res;
}
